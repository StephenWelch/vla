"""Single-task SARM training with disjoint episodes and deterministic validation."""

import hashlib
import importlib.metadata
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vla_tools.config import parse_args
from vla_tools.policy import latest_checkpoint
from vla_tools.tracking import WandbConfig, install_native_logging, write_json

from vla_libero.train import (
    episode_rows,
    install_data_and_checkpoint_hooks,
    select_episodes,
)


@dataclass
class Config:
    repo_id: str = "lerobot/libero"
    revision: str = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
    instruction: str = "open the middle drawer of the cabinet"
    cache: Path = Path("outputs/libero-cache")
    output: Path = Path("outputs/libero-drawer-sarm")
    steps: int = 5000
    batch_size: int = 8
    workers: int = 0
    frame_gap: int = 10
    validation_fraction: float = 0.2
    eval_freq: int = 500
    seed: int = 1000
    device: str = "cuda"
    dry_run: bool = False
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(project="vla-libero")
    )


def native_config(config, episodes, revision, root):
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.rewards.sarm.configuration_sarm import SARMConfig

    return TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=config.repo_id,
            root=str(root),
            revision=revision,
            episodes=episodes,
            eval_split=config.validation_fraction,
            video_backend="pyav",
            use_imagenet_stats=False,
        ),
        reward_model=SARMConfig(
            device=config.device,
            push_to_hub=False,
            annotation_mode="single_stage",
            image_key="observation.images.image",
            frame_gap=config.frame_gap,
            max_rewind_steps=0,
            rewind_probability=0.0,
        ),
        output_dir=config.output.resolve(),
        job_name=config.output.name,
        steps=config.steps,
        batch_size=config.batch_size,
        num_workers=config.workers,
        seed=config.seed,
        env_eval_freq=0,
        eval_steps=config.eval_freq,
        max_eval_samples=256,
        save_freq=config.eval_freq,
        log_freq=50,
        wandb=WandBConfig(
            enable=config.wandb.enable and config.wandb.mode != "disabled",
            project=config.wandb.project,
            disable_artifact=True,
        ),
    )


def install_processor_hook(trainer):
    """Native loss evaluation disables gradients, but not processor augmentations."""
    import torch
    from lerobot.rewards.sarm.processor_sarm import SARMEncodingProcessorStep

    from vla_libero.sarm_cache import install_cached_encoder

    original = trainer.make_reward_pre_post_processors

    class ModeAwareProcessor:
        def __init__(self, processor):
            self.processor = processor

        def __call__(self, batch):
            for step in self.processor.steps:
                if isinstance(step, SARMEncodingProcessorStep):
                    step.train(torch.is_grad_enabled())
            return self.processor(batch)

        def __getattr__(self, name):
            return getattr(self.processor, name)

    def make(*args, **kwargs):
        pre, post = original(*args, **kwargs)
        for step in pre.steps:
            if isinstance(step, SARMEncodingProcessorStep):
                install_cached_encoder(step)
        return ModeAwareProcessor(pre), post

    trainer.make_reward_pre_post_processors = make


def evaluate_checkpoint(checkpoint, cfg, split, output):
    """Reload weights and training statistics, score every held-out center frame."""
    import copy

    import numpy as np
    import torch
    from lerobot.datasets.factory import make_dataset
    from lerobot.rewards import make_reward_pre_post_processors
    from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel
    from torch.utils.data import DataLoader

    from vla_libero.sarm_eval import summarize_predictions

    stats = torch.load(output / "training_stats.pt", weights_only=True)
    model = SARMRewardModel.from_pretrained(checkpoint, dataset_stats=stats).eval()
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg.dataset.episodes = split["val"]
    eval_cfg.dataset.eval_split = 0
    dataset = make_dataset(eval_cfg)
    pre, _ = make_reward_pre_post_processors(
        model.config,
        dataset_stats=stats,
        dataset_meta=dataset.meta,
    )
    for step in pre.steps:
        if hasattr(step, "eval"):
            step.eval()
    rows = []
    center = model.config.n_obs_steps // 2
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=cfg.batch_size, num_workers=0):
            ids, frames = batch["episode_index"].tolist(), batch["frame_index"].tolist()
            encoded = pre(batch)
            obs = encoded.get("observation", encoded)
            pred = model.calculate_rewards(
                obs["text_features"],
                obs["video_features"],
                obs["state_features"],
                lengths=obs["lengths"],
                frame_index=center,
            )
            target = obs["sparse_targets"][:, center].cpu().numpy()
            for episode, frame, value, label in zip(
                ids, frames, np.asarray(pred).reshape(-1), target, strict=True
            ):
                rows.append(
                    {
                        "episode_index": episode,
                        "frame_index": frame,
                        "prediction": float(value),
                        "target": float(label),
                    }
                )
    report = summarize_predictions(rows)
    write_json(output / "validation/predictions.json", rows)
    write_json(output / "validation/metrics.json", report)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 3, figsize=(12, 9), squeeze=False)
    for ax, episode in zip(axes.flat, split["val"][:9]):
        selected = sorted(
            (r for r in rows if r["episode_index"] == episode),
            key=lambda r: r["frame_index"],
        )
        ax.plot(
            [r["frame_index"] for r in selected],
            [r["target"] for r in selected],
            label="Time target",
        )
        ax.plot(
            [r["frame_index"] for r in selected],
            [r["prediction"] for r in selected],
            label="SARM",
        )
        ax.set(title=f"Episode {episode}", ylim=(-0.05, 1.05), xlabel="Frame")
    axes.flat[0].legend()
    figure.suptitle("Held-out drawer demonstrations: single-stage progress")
    figure.tight_layout()
    figure.savefig(output / "validation/progress.png", dpi=150)
    plt.close(figure)
    return report


def main(argv=None):
    config = parse_args(Config, argv)
    if (
        min(config.steps, config.batch_size, config.frame_gap, config.eval_freq) < 1
        or config.workers < 0
    ):
        raise ValueError("Budgets must be positive; workers must be nonnegative")
    if not 0 < config.validation_fraction < 1:
        raise ValueError("Require a holdout fraction between zero and one")
    record_path = config.output.with_name(config.output.name + ".experiment.json")
    if config.output.exists() or record_path.exists():
        raise FileExistsError(f"Choose a fresh output: {config.output}")
    if config.dry_run:
        print(json.dumps(asdict(config), default=str, indent=2))
        return
    if importlib.metadata.version("lerobot") != "0.6.1":
        raise RuntimeError("This workflow requires LeRobot 0.6.1")
    import torch
    from huggingface_hub import HfApi
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.scripts import lerobot_train

    torch.set_num_threads(4)
    revision = HfApi().dataset_info(config.repo_id, revision=config.revision).sha
    root = config.cache.resolve() / "datasets" / revision
    meta = LeRobotDatasetMetadata(config.repo_id, root=root, revision=revision)
    split = select_episodes(
        episode_rows(meta, root), config.instruction, config.validation_fraction
    )
    cfg = native_config(config, sorted(split["train"] + split["val"]), revision, root)
    record = {
        "status": "running",
        "config": asdict(config),
        "split": split,
        "camera_map": {cfg.reward_model.image_key: "agentview"},
        "metadata_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root / "meta").rglob("*.parquet")
        },
        "dataset": {
            "repo_id": config.repo_id,
            "revision": revision,
            "root": str(root),
            "fps": meta.fps,
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("lerobot", "torch", "transformers")
        },
    }
    write_json(record_path, record)
    get_tracker = install_native_logging(
        lerobot_train, {"wandb": asdict(config.wandb)}, record
    )
    install_data_and_checkpoint_hooks(lerobot_train, split)
    make_datasets = lerobot_train.make_train_eval_datasets

    def datasets(native_cfg):
        from vla_libero.sarm_cache import cache_dataset

        train, val = make_datasets(native_cfg)
        config.output.mkdir(parents=True, exist_ok=True)
        stats = {
            key: {name: torch.as_tensor(value) for name, value in values.items()}
            for key, values in train.meta.stats.items()
        }
        torch.save(stats, config.output / "training_stats.pt")
        cached = tuple(
            cache_dataset(data, native_cfg.reward_model, config.cache / "sarm-features")
            for data in (train, val)
        )
        # Model initialization must not depend on whether the CLIP cache was warm.
        from lerobot.utils.random_utils import set_seed

        set_seed(config.seed)
        return cached

    lerobot_train.make_train_eval_datasets = datasets
    install_processor_hook(lerobot_train)
    failed = True
    try:
        sys.argv = [sys.argv[0]]
        lerobot_train.train(cfg)
        checkpoint = latest_checkpoint(config.output)
        record["checkpoint"] = str(checkpoint)
        record["validation"] = evaluate_checkpoint(
            checkpoint, cfg, split, config.output
        )
        tracker = get_tracker()
        if tracker:
            tracker.log(
                {"val": record["validation"]},
                update=config.steps,
                reports=[config.output / "validation/metrics.json"],
            )
        failed = False
    finally:
        record["status"] = "failed_or_interrupted" if failed else "complete"
        write_json(record_path, record)
        tracker = get_tracker()
        if tracker:
            tracker.finish(failed)


if __name__ == "__main__":
    main()
