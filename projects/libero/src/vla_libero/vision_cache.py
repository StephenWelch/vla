"""Cache SmolVLA vision features once, then train without the vision encoder.

With `freeze_vision_encoder` and `train_expert_only`, SigLIP and the connector
are frozen, so each frame always gives the same 64 x 960 features. They are
approximately 70% of the training FLOPs. `build` encodes every frame of a
LeRobot dataset once. `install` then makes training read those features:

- the dataset reader returns cached features in place of decoding the video,
- `SmolVLAPolicy.prepare_images` passes them through without resizing, and
- the vision encoder is skipped for them.

Cameras that attention masks out are left out, as in `vla_libero.smolvla_cameras`.
The cache does not support image augmentation, because the features are fixed.

Usage:
    python -m vla_libero.vision_cache --dataset-root DIR --dataset-repo-id ID \
        --policy lerobot/smolvla_base --output CACHE_DIR
"""

import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vla_libero.smolvla_cameras import keep_used

# Features are stored with an extra axis so that a sample is 3-D after the
# batch axis is added; LeRobot adds a batch axis to 3-D image tensors.
SAMPLE_AXIS = 1
VERSION = 1
# DataLoader workers start with `spawn`, so they do not inherit the patches.
# `install` records the cache here; a worker installs it again when it
# unpickles the dataset, which holds a `_WorkerHook`.
ENVIRONMENT = "VLA_VISION_CACHE"
_STATE = None


@dataclass
class Config:
    dataset_root: Path = Path("outputs/libero-subtasks")
    dataset_repo_id: str = "local/libero-subtasks"
    policy: str = "lerobot/smolvla_base"
    output: Path = Path("outputs/vision-cache")
    batch_size: int = 64
    # Each spawned worker holds approximately 3 GB; WSL has 24 GB.
    workers: int = 3
    # Frames per resumable chunk; a failed chunk is tried again.
    chunk: int = 8192
    attempts: int = 3
    device: str = "cuda"
    # Encode only the first frames; for tests.
    max_frames: int | None = None


def vision_digest(policy):
    """Return a SHA-256 of the frozen vision tower and connector weights."""
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    digest = hashlib.sha256()
    for module in (vlm.vision_model, vlm.connector):
        for name, tensor in sorted(module.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def encode(policy, images):
    """Encode float images in [0, 1] exactly as SmolVLA training does."""
    import torch
    from lerobot.policies.smolvla import modeling_smolvla

    width, height = policy.config.resize_imgs_with_padding
    images = modeling_smolvla.resize_with_pad(images, height, width, pad_value=0)
    with torch.no_grad():
        return policy.model.vlm_with_expert.embed_image(images * 2.0 - 1.0)


def feature_path(cache, key):
    return Path(cache) / f"{key}.bf16"


def open_features(cache, key, meta, mode="r"):
    shape = (meta["total_frames"], *meta["feature_shape"])
    return np.memmap(feature_path(cache, key), dtype=np.uint16, mode=mode, shape=shape)


def read_meta(cache):
    meta = json.loads((Path(cache) / "meta.json").read_text())
    if meta["version"] != VERSION:
        raise ValueError(f"Cache version {meta['version']} is not {VERSION}: {cache}")
    return meta


def build(config):
    """Encode every frame of the dataset; write the features and meta.json.

    The build writes `progress.json` after each chunk. Run the same command
    again to resume after a failure.
    """
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    output = config.output
    if (output / "meta.json").exists():
        raise FileExistsError(f"Choose a fresh cache: {output}")
    dataset = LeRobotDataset(config.dataset_repo_id, root=config.dataset_root)
    keys = list(dataset.meta.video_keys)
    policy = SmolVLAPolicy.from_pretrained(config.policy).to(config.device).eval()
    total = dataset.meta.total_frames
    frames = total if config.max_frames is None else min(total, config.max_frames)
    sample = encode(policy, torch.zeros(1, 3, *dataset[0][keys[0]].shape[-2:], device=config.device))
    meta = {
        "version": VERSION,
        "dataset_root": str(Path(config.dataset_root).resolve()),
        "dataset_repo_id": config.dataset_repo_id,
        "total_frames": total,
        "encoded_frames": frames,
        "keys": keys,
        "feature_shape": [SAMPLE_AXIS, *sample.shape[1:]],
        "resize_imgs_with_padding": list(policy.config.resize_imgs_with_padding),
        "vision_sha256": vision_digest(policy),
        "policy": config.policy,
    }
    progress_path = output / "progress.json"
    progress = {"meta": meta, "done": []}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["meta"] != meta:
            raise ValueError(f"The partial cache in {output} has other settings.")
    output.mkdir(parents=True, exist_ok=True)
    mode = "r+" if progress["done"] else "w+"
    stores = {key: open_features(output, key, meta, mode=mode) for key in keys}
    for start in range(0, frames, config.chunk):
        if start in progress["done"]:
            continue
        indices = range(start, min(start + config.chunk, frames))
        for attempt in range(1, config.attempts + 1):
            try:
                _encode_chunk(policy, dataset, indices, keys, stores, config)
                break
            except RuntimeError as error:
                print(f"chunk {start} attempt {attempt} failed: {error}", flush=True)
                if attempt == config.attempts:
                    raise
        for store in stores.values():
            store.flush()
        progress["done"].append(start)
        progress_path.write_text(json.dumps(progress))
        print(f"encoded {indices.stop}/{frames} frames", flush=True)
    meta["build"] = {key: str(value) for key, value in asdict(config).items()}
    (output / "meta.json").write_text(json.dumps(meta, indent=2))
    progress_path.unlink()
    return meta


def _encode_chunk(policy, dataset, indices, keys, stores, config):
    import torch

    # Spawn, as LeRobot does: forked workers inherit CUDA and decoder state.
    workers = config.workers
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, indices),
        batch_size=config.batch_size,
        num_workers=workers,
        pin_memory=config.device == "cuda",
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    for batch in loader:
        index = batch["index"].numpy()
        for key in keys:
            features = encode(policy, batch[key].to(config.device, non_blocking=True))
            stores[key][index, 0] = features.to("cpu").view(torch.uint16).numpy()


class _Cache:
    """Features of one cache, opened lazily in each process."""

    def __init__(self, cache, rename_map=None):
        self.cache = Path(cache)
        self.meta = read_meta(cache)
        self.rename_map = dict(rename_map or {})
        self.policy_keys = {self.rename_map.get(key, key) for key in self.meta["keys"]}
        self._stores = None
        self._checked = False

    def stores(self):
        if self._stores is None:
            self._stores = {key: open_features(self.cache, key, self.meta) for key in self.meta["keys"]}
        return self._stores

    def features(self, key, indices):
        import torch

        if max(indices) >= self.meta["encoded_frames"]:
            raise IndexError(f"Frame {max(indices)} is not in the cache {self.cache}")
        array = np.ascontiguousarray(self.stores()[key][indices])
        return torch.from_numpy(array).view(torch.bfloat16)

    def check(self, policy):
        if self._checked:
            return
        config = policy.config
        if list(config.resize_imgs_with_padding) != self.meta["resize_imgs_with_padding"]:
            raise ValueError("The cache was built for another image size.")
        if vision_digest(policy) != self.meta["vision_sha256"]:
            raise ValueError("The policy's vision weights differ from the cache.")
        self._checked = True


class _WorkerHook:
    """Install the cache from the environment in the process that unpickles it."""

    def __reduce__(self):
        return (_hook_from_environment, ())


def _hook_from_environment():
    settings = json.loads(os.environ[ENVIRONMENT])
    install(settings["cache"], settings["rename_map"])
    return _WorkerHook()


def install(cache, rename_map=None):
    """Make LeRobot training read features from `cache`; return the cache.

    Pass the training `rename_map` so that the policy keys of the cached
    cameras are known. Install it before LeRobot makes the dataset.
    """
    global _STATE
    if _STATE is not None:
        if _STATE.cache != Path(cache):
            raise RuntimeError(f"Another vision cache is installed: {_STATE.cache}")
        return _STATE
    from lerobot.datasets import factory
    from lerobot.datasets.dataset_reader import DatasetReader
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

    state = _Cache(cache, rename_map)
    os.environ[ENVIRONMENT] = json.dumps({"cache": str(cache), "rename_map": state.rename_map})
    make_dataset = factory.make_dataset

    def hooked_make_dataset(*args, **kwargs):
        dataset = make_dataset(*args, **kwargs)
        dataset._vla_vision_cache = _WorkerHook()
        return dataset

    query_videos = DatasetReader._query_videos

    def cached_query_videos(self, query_timestamps, ep_idx):
        cached = {k: v for k, v in query_timestamps.items() if k in state.meta["keys"]}
        rest = {k: v for k, v in query_timestamps.items() if k not in cached}
        items = query_videos(self, rest, ep_idx) if rest else {}
        start = int(self._meta.episodes[ep_idx]["dataset_from_index"])
        fps = self._meta.fps
        for key, timestamps in cached.items():
            indices = [start + round(float(t) * fps) for t in timestamps]
            features = state.features(key, indices)
            # One timestamp gives one sample, as video decoding squeezes it.
            items[key] = features[0] if len(indices) == 1 else features
        return items

    def prepare_images(self, batch):
        state.check(self)
        images, masks, padded = [], [], set()
        present = [key for key in self.config.image_features if key in batch]
        for index, key in enumerate(present):
            value = batch[key]
            if key in state.policy_keys:
                # (B, 1, tokens, dim) features; the encoder is skipped below.
                image = value[:, -1]
            else:
                image = _prepare_pixels(self, value)
            mask_key = f"{key}_padding_mask"
            if mask_key in batch:
                mask = batch[mask_key].bool()
                padded.add(index)
            else:
                mask = _ones(image)
            images.append(image)
            masks.append(mask)
        if not images:
            raise ValueError(f"No image features in the batch: {list(batch)}")
        return keep_used(images, masks, len(images), padded)

    embed_image = SmolVLMWithExpertModel.embed_image

    def cached_embed_image(self, image):
        if image.ndim == 3:
            return image
        return embed_image(self, image)

    factory.make_dataset = hooked_make_dataset
    DatasetReader._query_videos = cached_query_videos
    SmolVLAPolicy.prepare_images = prepare_images
    SmolVLMWithExpertModel.embed_image = cached_embed_image
    _STATE = state
    return state


def _prepare_pixels(policy, value):
    """Resize and normalize a live camera as `SmolVLAPolicy.prepare_images` does."""
    import torch
    from lerobot.policies.smolvla import modeling_smolvla

    image = value[:, -1] if value.ndim == 5 else value
    if image.dtype == torch.uint8:
        image = image.to(torch.float32) / 255.0
    if policy.config.resize_imgs_with_padding is not None:
        width, height = policy.config.resize_imgs_with_padding
        image = modeling_smolvla.resize_with_pad(image, height, width, pad_value=0)
    return image * 2.0 - 1.0


def _ones(image):
    import torch

    return torch.ones(image.shape[0], dtype=torch.bool, device=image.device)


def main(argv=None):
    from vla_tools.config import parse_args

    config = parse_args(Config, argv)
    meta = build(config)
    print(json.dumps({k: v for k, v in meta.items() if k != "build"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
