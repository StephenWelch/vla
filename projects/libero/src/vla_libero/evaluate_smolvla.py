"""Evaluate a SmolVLA checkpoint on LIBERO suites through native `lerobot_eval`.

With `--subtasks`, each prompt gets the current subtask phase from
`vla_libero.subtasks`. The phase comes from the gripper commands that the
policy has already sent, with the rule that labelled the training data.
"""

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from vla_tools.config import parse_args
from vla_tools.native import require_lerobot
from vla_tools.policy import runtime_environment
from vla_tools.tracking import write_json

from vla_libero.subtasks import BatchPrompter
from vla_libero.train_smolvla import BASE_RENAME

SUITES = "libero_spatial,libero_object,libero_goal,libero_10"


@dataclass
class Config:
    checkpoint: Path = Path("outputs/smolvla/checkpoints/last/pretrained_model")
    output: Path = Path("outputs/smolvla-eval")
    cache: Path = Path("outputs/libero-cache")
    suites: str = SUITES
    episodes: int = 10
    batch_size: int = 10
    n_action_steps: int = 1
    subtasks: bool = False
    seed: int = 1000
    device: str = "cuda"
    async_envs: bool = True
    # lerobot_eval keeps every rendered frame in RAM; its fixed 10 videos per
    # task ran WSL out of memory on long LIBERO-10 episodes.
    videos: int = 2
    task_ids: str | None = None
    dry_run: bool = False


class PromptedPreprocessor:
    """Rewrite `task` before the policy preprocessor tokenizes it."""

    def __init__(self, inner, prompter):
        self.inner = inner
        self.prompter = prompter

    def __call__(self, observation):
        observation = dict(observation)
        observation["task"] = self.prompter.prompts(observation["task"])
        return self.inner(observation)

    def reset(self):
        self.prompter.reset()
        return self.inner.reset()

    def __getattr__(self, name):
        return getattr(self.inner, name)


class ObservedPostprocessor:
    """Give each executed policy action to the phase trackers."""

    def __init__(self, inner, prompter):
        self.inner = inner
        self.prompter = prompter

    def __call__(self, action):
        action = self.inner(action)
        self.prompter.observe_actions(action)
        return action

    def __getattr__(self, name):
        return getattr(self.inner, name)


def install_subtask_prompts(lerobot_eval):
    """Wrap the policy processors; return the prompters for phase reports."""
    original = lerobot_eval.make_pre_post_processors
    prompters = []

    def make(*args, **kwargs):
        preprocessor, postprocessor = original(*args, **kwargs)
        prompter = BatchPrompter()
        prompters.append(prompter)
        return (
            PromptedPreprocessor(preprocessor, prompter),
            ObservedPostprocessor(postprocessor, prompter),
        )

    lerobot_eval.make_pre_post_processors = make
    return prompters


def limit_videos(lerobot_eval, count):
    original = lerobot_eval.eval_policy_all

    def eval_policy_all(*args, **kwargs):
        if kwargs.get("max_episodes_rendered", 0) > 0:
            kwargs["max_episodes_rendered"] = count
        return original(*args, **kwargs)

    lerobot_eval.eval_policy_all = eval_policy_all


def native_args(config):
    values = {
        "policy.path": str(config.checkpoint),
        "policy.device": config.device,
        "policy.n_action_steps": config.n_action_steps,
        # LeRobot 0.7.1 ignores use_amp in training but runs eval under fp16
        # autocast when it is set. Turn it off so that all checkpoints use bf16.
        "policy.use_amp": False,
        "env.type": "libero",
        "env.task": config.suites,
        "env.control_mode": "relative",
        "env.observation_height": 256,
        "env.observation_width": 256,
        "env.max_parallel_tasks": 1,
        "eval.batch_size": config.batch_size,
        "eval.n_episodes": config.episodes,
        "eval.use_async_envs": config.async_envs,
        "seed": config.seed,
        "output_dir": str(config.output.resolve()),
    }
    if config.task_ids:
        values["env.task_ids"] = f"[{config.task_ids}]"
    features = json.loads((config.checkpoint / "config.json").read_text())["input_features"]
    if set(BASE_RENAME.values()) <= set(features):
        # Checkpoints trained from smolvla_base name the LIBERO cameras camera1/camera2.
        values["rename_map"] = json.dumps(BASE_RENAME)
    return [
        f"--{key}={json.dumps(value) if isinstance(value, bool) else value}"
        for key, value in values.items()
    ]


def main(argv=None):
    config = parse_args(Config, argv)
    if config.output.exists():
        raise FileExistsError(f"Choose a fresh output: {config.output}")
    args = native_args(config)
    if config.dry_run:
        print(json.dumps({"config": asdict(config), "native": args}, default=str, indent=2))
        return
    require_lerobot("SmolVLA LIBERO evaluation")
    os.environ.update(runtime_environment(config.cache / "hf"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    from lerobot.scripts import lerobot_eval

    prompters = install_subtask_prompts(lerobot_eval) if config.subtasks else []
    limit_videos(lerobot_eval, config.videos)
    sys.argv = [sys.argv[0], *args]
    lerobot_eval.main()
    for prompter in prompters:
        prompter.reset()
    report = {"config": asdict(config), "native": args}
    if prompters:
        # Final phase per episode, in rollout order (one list per vector-env batch).
        report["final_phases"] = [p for prompter in prompters for p in prompter.final_phases]
    write_json(config.output / "evaluation-config.json", report)


if __name__ == "__main__":
    main()
