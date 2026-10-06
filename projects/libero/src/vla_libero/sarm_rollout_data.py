"""Physical-label rollout windows and outcome-balanced episode sampling."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from vla_libero.inspect_rollouts import audit_episode


def cache_rollout(path, row, directory, encoder):
    import h5py

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    identity = {
        "format": 1,
        "file_sha256": digest,
        "camera": "image",
        "encoder": "openai/clip-vit-base-patch32",
        "encoder_revision": encoder.clip_model.config._commit_hash,
        "processor": encoder.clip_processor.image_processor.to_dict(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{key}.pt"
    if destination.exists():
        payload = torch.load(destination, weights_only=True)
        if any(payload["row"][key] != value for key, value in row.items()):
            raise ValueError("Manifest disagrees with cached episode metadata")
        return payload
    with h5py.File(path) as file:
        if json.loads(file.attrs["metadata"]) != row:
            raise ValueError("Manifest disagrees with episode metadata")
        audited = audit_episode(file, row)
        frames = file["observation/images/image"]
        features = []
        with torch.no_grad():
            for start in range(0, len(frames), 64):
                features.append(
                    encoder._encode_images_batch(frames[start : start + 64][:, None])[
                        :, 0
                    ]
                )
            text = encoder._encode_text_clip(row["task"], 1)[0]
        payload = {
            "identity": identity,
            "row": audited,
            "features": torch.cat(features).float(),
            "text": text.float(),
            "state": torch.from_numpy(file["observation/state"][:]).float(),
            "progress": torch.from_numpy(file["observation/progress"][:]).float(),
        }
    if not all(
        torch.isfinite(payload[key]).all()
        for key in ("features", "text", "state", "progress")
    ):
        raise ValueError("Nonfinite cached rollout features")
    temporary = destination.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    return payload


def split_rollouts(episodes, validation_resets=4):
    """Keep original ACT training resets; subdivide its held-out resets once."""
    ids = [episode["row"]["id"] for episode in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate episode IDs across archives")
    train = [ep for ep in episodes if ep["row"]["split"] == "train"]
    holdout = [ep for ep in episodes if ep["row"]["split"] == "val"]
    held_ids = sorted({ep["row"]["episode_index"] for ep in holdout})
    if not 0 < validation_resets < len(held_ids):
        raise ValueError("Need independent validation and test reset states")
    for key in ("episode_index", "source_demo", "state_sha256"):
        if {ep["row"][key] for ep in train} & {ep["row"][key] for ep in holdout}:
            raise ValueError(f"Reset leakage: {key}")
    validation = set(held_ids[:validation_resets])
    result = {
        "train": train,
        "val": [ep for ep in holdout if ep["row"]["episode_index"] in validation],
        "test": [ep for ep in holdout if ep["row"]["episode_index"] not in validation],
    }
    for key in ("source_demo", "state_sha256"):
        if {ep["row"][key] for ep in result["val"]} & {
            ep["row"][key] for ep in result["test"]
        }:
            raise ValueError(f"Validation/test reset leakage: {key}")
    return result


def progress_groups(values):
    labels = np.where(values <= 0.01, 0, np.where(values >= 0.99, 2, 1))
    return [
        indices for group in range(3) if len(indices := np.flatnonzero(labels == group))
    ]


class BalancedEpisodes:
    """Exact class-balanced batches; uniform episodes, then mixed frame sampling."""

    def __init__(
        self, episodes, failure_fraction=0.5, stratified_fraction=0.5, seed=1000
    ):
        if not 0 < failure_fraction < 1 or not 0 <= stratified_fraction <= 1:
            raise ValueError("Invalid sampling fractions")
        self.episodes = episodes
        self.failure_fraction = failure_fraction
        self.stratified_fraction = stratified_fraction
        self.rng = np.random.default_rng(seed)
        self.classes = {
            success: [
                i for i, ep in enumerate(episodes) if ep["row"]["success"] == success
            ]
            for success in (False, True)
        }
        if not all(self.classes.values()):
            raise ValueError("Training needs both successes and failures")
        self.groups = [progress_groups(ep["progress"].numpy()) for ep in episodes]

    def sample(self, batch_size):
        failures = round(batch_size * self.failure_fraction)
        if not 0 < failures < batch_size:
            raise ValueError("Batch size cannot represent both outcomes")
        outcomes = [False] * failures + [True] * (batch_size - failures)
        self.rng.shuffle(outcomes)
        selected = []
        for outcome in outcomes:
            episode = int(self.rng.choice(self.classes[outcome]))
            if self.rng.random() < self.stratified_fraction:
                groups = self.groups[episode]
                frame = int(
                    self.rng.choice(groups[int(self.rng.integers(len(groups)))])
                )
            else:
                frame = int(self.rng.integers(len(self.episodes[episode]["progress"])))
            selected.append((episode, frame))
        return selected


def window_indices(frame, length, num_frames=9, frame_gap=10):
    """History only: last element is the target; never read future frames."""
    if not 0 <= frame < length or num_frames < 1 or frame_gap < 1:
        raise ValueError("Invalid temporal window")
    return (torch.arange(1 - num_frames, 1) * frame_gap + frame).clamp(0, length - 1)


def make_batch(episodes, selections, mean, std, config):
    video, state, text, target = [], [], [], []
    for episode_index, frame in selections:
        episode = episodes[episode_index]
        indices = window_indices(
            frame, len(episode["progress"]), config.num_frames, config.frame_gap
        )
        video.append(episode["features"][indices])
        state.append(
            torch.nn.functional.pad(
                (episode["state"][indices] - mean) / std,
                (0, config.max_state_dim - len(mean)),
            )
        )
        text.append(episode["text"])
        target.append(episode["progress"][frame])
    return {
        "video_features": torch.stack(video).to(config.device),
        "state_features": torch.stack(state).to(config.device),
        "text_features": torch.stack(text).to(config.device),
        "lengths": torch.full(
            (len(selections),),
            config.num_frames,
            dtype=torch.int32,
            device=config.device,
        ),
        "target": torch.stack(target).to(config.device),
    }
