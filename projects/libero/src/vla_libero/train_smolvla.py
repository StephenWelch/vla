"""Multi-task SmolVLA training on LIBERO through native LeRobot; defaults < YAML < CLI.

The dataset is either `lerobot/libero` or a local copy with subtask prompts
from `vla_libero.subtask_dataset`. Simulator testing uses
`vla_libero.evaluate_smolvla`.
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

# smolvla_base expects camera1..camera3; LIBERO has two cameras.
BASE_RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


@dataclass
class Config:
    dataset_root: Path = Path("outputs/libero-subtasks")
    dataset_repo_id: str = "local/libero-subtasks"
    policy: str = "lerobot/smolvla_base"
    output: Path = Path("outputs/smolvla-libero-subtasks")
    cache: Path = Path("outputs/libero-cache")
    steps: int = 30_000
    batch_size: int = 32
    workers: int = 8
    lr: float = 1e-4
    warmup_steps: int = 1000
    save_freq: int = 5000
    seed: int = 1000
    device: str = "cuda"
    # Leave out demonstrations with more gripper phases than their plan.
    drop_past_plan: bool = True
    # Leave out cameras that attention masks out; same result, fewer FLOPs.
    skip_unused_cameras: bool = False
    # Read frozen vision features from a `vla_libero.vision_cache` directory.
    vision_cache: Path | None = None
    # Continue `output` from its last checkpoint; the saved train_config.json
    # sets every native setting, so the other training flags are ignored.
    resume: bool = False
    dry_run: bool = False
    overrides: dict[str, str] = field(default_factory=dict)
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(project="vla-libero")
    )


def native_args(config: Config) -> list[str]:
    values = {
        "policy.path": config.policy,
        "policy.device": config.device,
        "policy.push_to_hub": False,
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
    }
    if "smolvla_base" in config.policy:
        values["rename_map"] = BASE_RENAME
        values["policy.empty_cameras"] = 1
    summary = config.dataset_root / "subtasks.json"
    if config.drop_past_plan and summary.exists():
        dropped = set(json.loads(summary.read_text())["episode_ids_past_plan"])
        total = json.loads((config.dataset_root / "meta/info.json").read_text())["total_episodes"]
        values["dataset.episodes"] = [i for i in range(total) if i not in dropped]
    values.update(config.overrides)
    return [
        f"--{key}={json.dumps(value) if isinstance(value, (dict, list, bool)) else value}"
        for key, value in values.items()
    ]


def resume_args(config: Config) -> list[str]:
    saved = config.output / "checkpoints/last/pretrained_model/train_config.json"
    if not saved.is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {saved}")
    return [f"--config_path={saved.resolve()}", "--resume=true"]


def last_step(config: Config) -> int:
    state = config.output / "checkpoints/last/training_state/training_step.json"
    return json.loads(state.read_text())["step"]


def main(argv=None):
    config = parse_args(Config, argv)
    if config.output.exists() and not config.resume:
        raise FileExistsError(f"Choose a fresh output: {config.output}")
    args = resume_args(config) if config.resume else native_args(config)
    if config.dry_run:
        print(json.dumps({"config": asdict(config), "native": args}, default=str, indent=2))
        return
    require_lerobot("SmolVLA LIBERO training")
    if config.skip_unused_cameras:
        from vla_libero import smolvla_cameras

        smolvla_cameras.install()
    if config.vision_cache:
        if json.loads(config.overrides.get("dataset.image_transforms.enable", "false")):
            raise ValueError("A vision cache cannot apply image augmentation.")
        from vla_libero import vision_cache

        # The cache leaves out unused cameras too.
        vision_cache.install(
            config.vision_cache, BASE_RENAME if "smolvla_base" in config.policy else {}
        )
    os.environ.update(runtime_environment(config.cache / "hf"))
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
            "subtasks": json.loads((root / "subtasks.json").read_text())
            if (root / "subtasks.json").exists()
            else None,
        },
        "camera_map": BASE_RENAME if "smolvla_base" in config.policy else {},
        "vision_cache": json.loads((config.vision_cache / "meta.json").read_text())
        if config.vision_cache
        else None,
        "metadata_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((root / "meta").rglob("*"))
            if path.is_file()
        },
        "versions": {
            name: importlib.metadata.version(name) for name in ("lerobot", "torch")
        },
    }
    if record["dataset"]["subtasks"]:
        record["dataset"]["subtasks"].pop("frames_per_phase", None)
    record_path = config.output.with_name(config.output.name + ".experiment.json")
    if config.resume:
        previous = json.loads(record_path.read_text())
        resumes = previous.get("resumes", []) + [{"step": last_step(config), "args": args}]
        record = {**previous, "status": "running", "resumes": resumes}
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
