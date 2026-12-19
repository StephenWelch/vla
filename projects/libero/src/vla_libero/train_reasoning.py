"""Train the reasoning SmolVLA on LIBERO through native LeRobot; defaults < YAML < CLI.

`steps`, `save_freq` and `rollout_eval_freq` count micro-batches, as LeRobot does, so
one optimizer update is `gradient_accumulation` steps.

Every `rollout_eval_freq` steps LeRobot's own env evaluation (`env_eval_freq` with
`lerobot_eval.eval_policy_all`) runs the policy in the LIBERO simulator, from the
benchmark's fixed start states, on `eval_suites` x `eval_task_ids`, and logs success
to W&B under `eval/`, overall and per suite. The four trained suites test unseen start
states of seen tasks; `libero_90` tests tasks absent from training. A resumed run keeps
its saved eval settings.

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
    assets: Path = Path("outputs/libero/libero-assets")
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
    keep_every: int = 20000
    # Checkpoint and exit (code 75) when other processes take this much more GPU memory
    # than at start, or on a CUDA OOM; 0 disables. vla-libero-train-supervised resumes.
    preempt_foreign_gb: float = 3.0
    gpu_memory_source: str = "torch"
    """How to read device memory: "torch" (cudaMemGetInfo) or "nvidia-smi"."""
    resume_free_gb: float = 31.0
    """Free GPU memory the supervisor waits for before each (re)start."""
    max_stalls: int = 3
    """Besides the latest two, keep checkpoints whose step is a multiple of this."""
    # Periodic simulator evaluation through LeRobot (0 disables it).
    rollout_eval_freq: int = 5000
    eval_suites: str = "libero_spatial,libero_object,libero_goal,libero_10,libero_90"
    eval_task_ids: list[int] | None = field(default_factory=lambda: [0, 4, 8])
    """Task ids evaluated in every suite; None evaluates every task."""
    eval_episodes: int = 4
    """Episodes per task, each from its own benchmark start state."""
    eval_envs: int = 2
    """Parallel simulator processes per task."""
    eval_max_episode_steps: int | None = None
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
    if config.rollout_eval_freq < 0 or min(config.eval_episodes, config.eval_envs) < 1:
        raise ValueError("Eval budgets must be positive (rollout_eval_freq 0 disables)")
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
        "env_eval_freq": config.rollout_eval_freq,
    }
    if config.rollout_eval_freq > 0:
        values.update(
            {
                "env.type": "libero",
                "env.task": config.eval_suites,
                "env.task_ids": config.eval_task_ids,
                "env.control_mode": "relative",
                "env.observation_height": 256,
                "env.observation_width": 256,
                "env.max_parallel_tasks": 1,
                "eval.n_episodes": config.eval_episodes,
                "eval.batch_size": min(config.eval_envs, config.eval_episodes),
                "eval.use_async_envs": config.eval_envs > 1,
                "eval.max_episode_steps": config.eval_max_episode_steps,
            }
        )
    if config.text_annotations is not None:
        values["policy.text_annotations"] = str(config.text_annotations.resolve())
    values.update(config.overrides)
    return [
        f"--{key}={json.dumps(value) if isinstance(value, (dict, list, bool)) else value}"
        for key, value in values.items()
        if value is not None
    ]


def saved_train_config(config: Config) -> dict:
    return json.loads(
        (
            config.output / "checkpoints/last/pretrained_model/train_config.json"
        ).read_text()
    )


def preflight_libero(suite: str) -> None:
    """Build, reset and step one LIBERO env so rendering or asset faults surface now,
    not at the first eval hours into the run."""
    from lerobot.envs import close_envs, make_env
    from lerobot.envs.configs import LiberoEnvConfig

    envs = make_env(
        LiberoEnvConfig(
            task=suite, task_ids=[0], observation_height=256, observation_width=256
        ),
        n_envs=1,
    )
    try:
        env = next(iter(next(iter(envs.values())).values()))
        env.reset(seed=0)
        env.step(env.action_space.sample())
    finally:
        close_envs(envs)


def install_eval_hygiene(trainer) -> None:
    """Free cached GPU memory around each eval and drop the rollout's frame history."""
    import torch

    evaluate = trainer.eval_policy_all

    def wrapped(*args, policy, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return evaluate(*args, policy=policy, **kwargs)
        finally:
            policy.reset()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    trainer.eval_policy_all = wrapped


def prune_checkpoints(
    directory: Path, current: Path, keep_every: int, keep_last: int = 2
) -> None:
    """Delete numbered checkpoints except `current`, `last`'s target, the latest
    `keep_last` at or below `current`, multiples of `keep_every`, and anything above `current`."""
    import shutil

    now = int(current.name)
    steps = sorted(
        (int(path.name), path)
        for path in directory.iterdir()
        if path.is_dir() and not path.is_symlink() and path.name.isdecimal()
    )
    keep = {step for step, _ in [s for s in steps if s[0] <= now][-keep_last:]}
    keep.add(now)
    last = directory / "last"
    if last.is_symlink() and last.resolve().name.isdecimal():
        keep.add(int(last.resolve().name))
    for step, path in steps:
        if step > now:
            continue  # Another branch of the run (after a rewind): never ours to delete.
        if step not in keep and not (keep_every > 0 and step % keep_every == 0):
            shutil.rmtree(path)


def install_checkpoint_retention(trainer, keep_every: int) -> None:
    save = trainer.save_checkpoint

    def wrapped(*args, checkpoint_dir, **kwargs):
        save(*args, checkpoint_dir=checkpoint_dir, **kwargs)
        from lerobot.distributed.utils import is_main_process

        if is_main_process():
            path = Path(checkpoint_dir)
            prune_checkpoints(path.parent, path, keep_every)

    trainer.save_checkpoint = wrapped


def resume_args(config: Config) -> list[str]:
    saved = config.output / "checkpoints/last/pretrained_model/train_config.json"
    if not saved.is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {saved}")
    # The length and checkpoint cadence may change on resume (to extend a run); everything
    # else, the LR schedule included, follows the saved run.
    return [
        f"--config_path={saved.resolve()}",
        "--resume=true",
        f"--steps={config.steps}",
        f"--save_freq={config.save_freq}",
    ]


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
    # On resume LeRobot reads the saved config, so its env decides whether evals run.
    env = (
        saved_train_config(config).get("env")
        if config.resume
        else ({"task": config.eval_suites} if config.rollout_eval_freq > 0 else None)
    )
    if env:
        if sys.platform != "linux":
            raise RuntimeError("LIBERO rollouts need Linux (WSL or Docker)")
        os.environ.setdefault("MUJOCO_GL", "egl")
        from vla_libero.train import configure_libero_paths

        configure_libero_paths(config.assets, config.cache)
        preflight_libero(env["task"].split(",")[0].strip())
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

    install_eval_hygiene(lerobot_train)
    install_checkpoint_retention(lerobot_train, config.keep_every)
    watcher = None
    if config.preempt_foreign_gb > 0 and config.device.startswith("cuda"):
        from functools import partial

        from vla_libero.preemption import (
            GpuWatcher,
            device_memory,
            install_preemption,
        )

        watcher = GpuWatcher(
            config.preempt_foreign_gb,
            read=partial(device_memory, config.gpu_memory_source),
        ).start()
        install_preemption(lerobot_train, watcher, config.gradient_accumulation)

    get_tracker = install_native_logging(
        lerobot_train, {"wandb": asdict(config.wandb)}, record
    )
    failed = True
    status = "failed_or_interrupted"
    try:
        sys.argv = [sys.argv[0], *args]
        lerobot_train.train()
        failed = False
        status = "complete"
    except SystemExit as stop:
        from vla_libero.preemption import PREEMPTED

        if stop.code == PREEMPTED:
            status = "preempted"
            record["preemptions"] = record.get("preemptions", []) + [
                getattr(stop, "reason", None)
            ]
        raise
    finally:
        if watcher:
            watcher.stop()
        record["status"] = status
        write_json(record_path, record)
        tracker = get_tracker()
        if tracker:
            tracker.finish(failed)


if __name__ == "__main__":
    main()
