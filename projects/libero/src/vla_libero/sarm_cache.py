"""Cache frozen CLIP frame embeddings; keep native SARM targets and augmentation."""

import hashlib
import json
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


class FeatureDataset(Dataset):
    """In-memory temporal windows with original global frame/episode identifiers."""

    def __init__(self, source, payload, config):
        self.source = source
        self.payload = payload
        self.config = config
        self.meta = source.meta
        self.episodes = source.episodes
        self.num_frames = len(payload["index"])
        self.num_episodes = source.num_episodes
        self.hf_dataset = source.hf_dataset
        self.absolute_to_relative_idx = source.absolute_to_relative_idx
        self.bounds = {}
        for episode in self.episodes:
            selected = torch.where(payload["episode_index"] == episode)[0]
            self.bounds[episode] = (int(selected[0]), int(selected[-1]))

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        episode = int(self.payload["episode_index"][index])
        start, end = self.bounds[episode]
        indices = (index + torch.tensor(self.config.observation_delta_indices)).clamp(
            start, end
        )
        return {
            "index": self.payload["index"][index],
            "episode_index": self.payload["episode_index"][index],
            "frame_index": self.payload["frame_index"][index],
            "task": self.payload["tasks"][index],
            self.config.state_key: self.payload["state"][indices].clone(),
            # Explicit packed embedding transport; unpacked only by install_cached_encoder.
            self.config.image_key: self.payload["features"][
                indices, None, None, :
            ].clone(),
        }


def install_cached_encoder(step):
    original = step._encode_images_batch

    def encode(images):
        if images.ndim == 5 and images.shape[2:] == (1, 1, step.config.image_dim):
            return torch.from_numpy(images[:, :, 0, 0, :].copy())
        return original(images)

    step._encode_images_batch = encode


def cache_dataset(source, config, directory):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.rewards.sarm.processor_sarm import SARMEncodingProcessorStep

    if config.max_rewind_steps != 0:
        raise ValueError("Cached windows require rewind disabled")
    identity = {
        "repo_id": source.repo_id,
        "revision": source.revision,
        "episodes": source.episodes,
        "image_key": config.image_key,
        "encoder": "openai/clip-vit-base-patch32",
        "format": 1,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.pt"
    if path.exists():
        logger.info("Loading SARM frame cache %s", path)
        payload = torch.load(path, weights_only=True)
    else:
        raw = LeRobotDataset(
            source.repo_id,
            root=source.root,
            revision=source.revision,
            episodes=source.episodes,
            video_backend="pyav",
            return_uint8=True,
        )
        encoder = SARMEncodingProcessorStep(config).eval()
        parts = {
            key: []
            for key in ("index", "episode_index", "frame_index", "state", "features")
        }
        tasks = []
        for number, batch in enumerate(DataLoader(raw, batch_size=64, num_workers=0)):
            image = batch[config.image_key].numpy()[:, None]
            parts["features"].append(encoder._encode_images_batch(image)[:, 0])
            parts["state"].append(batch[config.state_key])
            for key in ("index", "episode_index", "frame_index"):
                parts[key].append(batch[key])
            tasks.extend(batch["task"])
            if number % 10 == 0:
                logger.info("SARM frame cache: %s/%s", len(tasks), len(raw))
        payload = {key: torch.cat(value) for key, value in parts.items()}
        payload["tasks"] = tasks
        payload["identity"] = identity
        if not np.isfinite(payload["features"].numpy()).all():
            raise ValueError("Nonfinite CLIP embeddings")
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        del encoder
        torch.cuda.empty_cache()
    return FeatureDataset(source, payload, config)
