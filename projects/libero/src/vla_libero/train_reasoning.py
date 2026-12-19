"""Train the reasoning SmolVLA on LIBERO through native LeRobot; defaults < YAML < CLI.

Two recipes share this entry point:
- actions only (`text: false`): 32 VLM layers and frame history, stock SmolVLA losses;
- reasoning (`text: true`): adds the text block, read from `text_annotations`
  (stage-1 records such as `vla-annotate-import` writes), with knowledge insulation.
"""

import hashlib
import importlib.metadata
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vla_tools.config import parse_args
from vla_tools.native import require_lerobot
from vla_tools.policy import runtime_environment
from vla_tools.tracking import WandbConfig, install_native_logging, write_json


@dataclass
class Config:
    dataset_root: Path = Path("outputs/libero")
    dataset_repo_id: str = "local/libero"
    output: Path = Path("outputs/reasoning-smolvla")
    cache: Path = Path("outputs/libero-cache")
    text: bool = True
    text_annotations: Path | None = None
    knowledge_insulation: bool = True
    history_frames: int = 6
    history_stride: int = 10
    flow_samples: int = 4
    init_from: str = "lerobot/smolvla_base"
    steps: int = 60_000
    batch_size: int = 8
    gradient_accumulation: int = 4
    workers: int = 8
    lr: float = 1e-4
    warmup_steps: int = 1000
    save_freq: int = 5000
    seed: int = 1000
    device: str = "cuda"
    mixed_precision: str = "bf16"
    resume: bool = False
    dry_run: bool = False
    overrides: dict[str, str] = field(default_factory=dict)
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(project="vla-libero")
    )


def native_args(config: Config) -> list[str]:
    if config.text and (
        config.text_annotations is None
        or not any(config.text_annotations.glob("episode_*.json"))
    ):
        raise ValueError(
            "text: true needs stage-1 records (episode_*.json) in "
            f"text_annotations={config.text_annotations}"
        )
    values = {
        "policy.type": "reasoning_smolvla",
        "policy.device": config.device,
        "policy.push_to_hub": False,
        "policy.init_from": config.init_from,
        "policy.text": config.text,
        "policy.knowledge_insulation": config.text and config.knowledge_insulation,
        "policy.history_frames": config.history_frames,
        "policy.history_stride": config.history_stride,
        "policy.flow_samples": config.flow_samples,
        "policy.optimizer_lr": config.lr,
        "policy.scheduler_warmup_steps": config.warmup_steps,
        "policy.scheduler_decay_steps": config.steps,
        "dataset.repo_id": config.dataset_repo_id,
        "dataset.root": str(config.dataset_root.resolve()),
        "output_dir": str(config.output.resolve()),
        "job_name": config.output.name,
        "steps": config.steps,
        "batch_size": config.batch_size,
        "num_workers": config.workers,
        "save_freq": config.save_freq,
        "log_freq": 100,
        "seed": config.seed,
        "trackio.enable": False,
        "accelerator.mixed_precision": config.mixed_precision,
        "accelerator.gradient_accumulation.steps": config.gradient_accumulation,
    }
    if config.text_annotations is not None:
        values["policy.text_annotations"] = str(config.text_annotations.resolve())
    values.update(config.overrides)
    return [
        f"--{key}={json.dumps(value) if isinstance(value, (dict, list, bool)) else value}"
        for key, value in values.items()
        if value is not None
    ]


def resume_args(config: Config) -> list[str]:
    saved = config.output / "checkpoints/last/pretrained_model/train_config.json"
    if not saved.is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {saved}")
    return [f"--config_path={saved.resolve()}", "--resume=true"]


def main(argv=None):
    config = parse_args(Config, argv)
    if config.output.exists() and not config.resume:
        raise FileExistsError(f"Choose a fresh output: {config.output}")
    args = resume_args(config) if config.resume else native_args(config)
    if config.dry_run:
        print(
            json.dumps(
                {"config": asdict(config), "native": args}, default=str, indent=2
            )
        )
        return
    require_lerobot("reasoning SmolVLA training")
    # Set HF_HOME before anything imports huggingface_hub, which reads it once.
    os.environ.update(runtime_environment(config.cache / "hf"))
    import vla_libero.reasoning_smolvla  # noqa: F401  registers the policy type

    root = config.dataset_root.resolve()
    info = json.loads((root / "meta/info.json").read_text())
    record = {
        "status": "running",
        "config": asdict(config),
        "native_args": args,
        "dataset": {
            "repo_id": config.dataset_repo_id,
            "root": str(root),
            "fps": info["fps"],
            "episodes": info["total_episodes"],
            "tasks": info["total_tasks"],
        },
        "camera_map": {},
        "metadata_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((root / "meta").rglob("*"))
            if path.is_file()
        },
        "versions": {
            name: importlib.metadata.version(name) for name in ("lerobot", "torch")
        },
    }
    record_path = config.output.with_name(config.output.name + ".experiment.json")
    if config.resume:
        previous = json.loads(record_path.read_text())
        record = {
            **previous,
            "status": "running",
            "resumes": previous.get("resumes", []) + [args],
        }
    elif record_path.exists():
        raise FileExistsError(f"Choose a fresh experiment record: {record_path}")
    write_json(record_path, record)
    from lerobot.scripts import lerobot_train

    get_tracker = install_native_logging(
        lerobot_train, {"wandb": asdict(config.wandb)}, record
    )
    failed = True
    try:
        sys.argv = [sys.argv[0], *args]
        lerobot_train.train()
        failed = False
    finally:
        record["status"] = "failed_or_interrupted" if failed else "complete"
        write_json(record_path, record)
        tracker = get_tracker()
        if tracker:
            tracker.finish(failed)


if __name__ == "__main__":
    main()
