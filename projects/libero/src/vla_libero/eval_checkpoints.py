"""Evaluate a run's saved checkpoints with `lerobot-eval`, one 15-minute job each.

Every checkpoint under `<run>/checkpoints/` without results gets
`lerobot-eval --env.task=split:<preset>` (the code path the training loop's evals use,
through the `lerobot_policy_reasoning_smolvla` plugin), writing to
`<run>/eval/<label>/step_<N>/` and logging into the run's W&B run. `--log-only`
logs results that could not be logged when they were made.
"""

import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from vla_tools.config import parse_args
from vla_tools.policy import runtime_environment
from vla_tools.tracking import write_json

from vla_libero import sim_eval


@dataclass
class Config:
    run: Path = Path("outputs/libero/runs/reasoning-smolvla-actions")
    preset: str = "checkpoint"
    steps: list[int] = field(default_factory=list)
    """Checkpoint steps to evaluate; empty evaluates every one without results."""
    text: bool = True
    """False acts without the text block (the text ablation; label `<preset>-notext`)."""
    envs: int = 3
    """Parallel simulator processes per task (3 suits the 3-episode checkpoint preset)."""
    timeout_s: int = 900
    """A job still running then is stopped and marked, and not retried."""
    log_only: bool = False
    dry_run: bool = False


def checkpoints(run: Path) -> dict[int, Path]:
    return {
        int(path.name): path / "pretrained_model"
        for path in sorted((run / "checkpoints").iterdir())
        if path.name.isdecimal() and (path / "pretrained_model").is_dir()
    }


def command(config: Config, model: Path, output: Path) -> list[str]:
    saved = json.loads((model / "train_config.json").read_text())
    env = saved.get("env") or {}
    episodes = sim_eval.preset(config.preset).episodes
    args = {
        "policy.path": model,
        "env.type": "libero",
        "env.task": f"split:{config.preset}",
        "env.observation_height": env.get("observation_height", 256),
        "env.observation_width": env.get("observation_width", 256),
        "env.control_mode": env.get("control_mode", "relative"),
        "eval.n_episodes": episodes,
        "eval.batch_size": min(config.envs, episodes),
        "eval.use_async_envs": str(config.envs > 1).lower(),
        "seed": saved.get("seed", 1000),
        "output_dir": output,
    }
    if not config.text:
        args["policy.eval_text"] = "false"
    # The console script, not `python -m`: under -m the eval module runs as __main__
    # and the plugin's hooks would patch a second copy of it.
    return [str(Path(sys.executable).parent / "lerobot-eval")] + [
        f"--{key}={value}" for key, value in args.items()
    ]


def main(argv=None):
    config = parse_args(Config, argv)
    run = config.run.resolve()
    label = sim_eval.label(config.preset, notext=not config.text)
    if config.log_only:
        for directory in sorted((run / "eval").glob("*/step_*")):
            summary = directory / "summary.json"
            if summary.is_file() and not json.loads(summary.read_text())["logged"]:
                try:
                    result = "logged" if sim_eval.log(run, directory) else "not logged"
                except Exception as error:  # noqa: BLE001  Try the others too.
                    result = f"failed: {error!r}"
                print(directory, result)
        return
    record = json.loads(run.with_name(run.name + ".experiment.json").read_text())
    paths = record["config"]
    os.environ.update(runtime_environment(Path(paths["cache"]) / "hf"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    if not config.dry_run:
        from vla_libero.train import configure_libero_paths

        configure_libero_paths(Path(paths["assets"]), Path(paths["cache"]))
    for step, model in checkpoints(run).items():
        output = run / "eval" / label / f"step_{step:06d}"
        done = any(
            (output / name).is_file() for name in ("summary.json", "timeout.json")
        )
        if (config.steps and step not in config.steps) or done:
            continue
        args = command(config, model, output)
        print(" ".join(map(str, args)), flush=True)
        if config.dry_run:
            continue
        # Its own process group, so a timeout also stops the simulator workers.
        env = {**os.environ, sim_eval.RUN_ENV: str(run), sim_eval.STEP_ENV: str(step)}
        process = subprocess.Popen(args, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=config.timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            write_json(output / "timeout.json", {"timeout_s": config.timeout_s})
            print(
                f"step {step}: stopped after {config.timeout_s} s; delete "
                f"{output / 'timeout.json'} to retry",
                flush=True,
            )
            continue
        if code:
            print(f"step {step}: lerobot-eval failed ({code})", flush=True)


if __name__ == "__main__":
    main()
