"""One LIBERO simulator eval for the training loop and `lerobot-eval`.

Both paths run LeRobot's `eval_policy_all`. `setup()` makes everything around it the
same: named task splits (`--env.task=split:<preset>`), bf16 autocast, a fixed policy
RNG, at most two videos per task, the policy's text trace, and `record()`, which
writes `summary.json`, `episodes.jsonl` and `text.jsonl` and logs them to the
training's W&B run. `train_reasoning` calls `setup()`; the
`lerobot_policy_reasoning_smolvla` plugin calls it for `lerobot-eval`.
"""

import json
import math
import sys
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

from vla_tools.tracking import write_json

LEROBOT_VERSION = "0.7.1"
VIDEOS_PER_TASK = 2
SEEN_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# LeRobot's per-suite episode limits (TASK_SUITE_MAX_STEPS). A preset's worst case, every
# episode running to its limit, stays under STEP_BUDGET: about 70% of a 15-minute job at
# an assumed 70 env steps/s, leaving room for loading. Measure `eval_ep_s` and retune.
MAX_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
STEP_BUDGET = 45_000
IMAGE_SIZE = 256

# libero_90 tasks (hf-libero 0.1.6 order) by what they hold out from the four trained
# suites. 20 and 44 repeat libero_goal 7's instruction and 77 repeats libero_10 5's, in
# other scenes; SEEN_SCENE tasks are new instructions in libero_10's nine scenes.
SEEN_INSTRUCTION = (20, 44, 77)
SEEN_SCENE = (*range(18, 28), 33, 34, 38, 39, *range(46, 55), *range(65, 77))
SEEN_SCENE = tuple(i for i in SEEN_SCENE if i not in SEEN_INSTRUCTION)
HELDOUT_SPLITS = {
    "seen_instruction_new_scene": SEEN_INSTRUCTION,
    "unseen_seen_scene": SEEN_SCENE,
    "unseen_new_scene": tuple(
        i for i in range(90) if i not in SEEN_SCENE and i not in SEEN_INSTRUCTION
    ),
}


@dataclass(frozen=True)
class Preset:
    groups: tuple[tuple[str, str, tuple[int, ...]], ...]
    """(split, suite, task ids) per env group."""
    episodes: int
    """Episodes per task; episode i starts from benchmark init state i, seed + i."""

    @property
    def worst_case_steps(self) -> int:
        return sum(
            MAX_STEPS[suite] * len(ids) * self.episodes for _, suite, ids in self.groups
        )


def heldout(ids) -> tuple:
    """libero_90 groups for `ids`, one per held-out split they fall in."""
    return tuple(
        (split, "libero_90", tuple(i for i in ids if i in members))
        for split, members in HELDOUT_SPLITS.items()
        if any(i in members for i in ids)
    )


def _shards(name, suite, ids, episodes, group):
    """Consecutive tasks per preset, as many as STEP_BUDGET allows."""
    size = max(1, STEP_BUDGET // (MAX_STEPS[suite] * episodes))
    chunks = [ids[i : i + size] for i in range(0, len(ids), size)]
    return {
        f"{name}-{k}": Preset(group(chunk), episodes) for k, chunk in enumerate(chunks)
    }


def _presets() -> dict[str, Preset]:
    presets = {
        "probe": Preset(
            tuple(("seen", s, (0, 4, 8)) for s in SEEN_SUITES)
            + heldout((0, 8, 18, 33, 20)),
            episodes=4,
        ),
        "checkpoint": Preset(
            tuple(("seen", s, tuple(range(10))) for s in SEEN_SUITES)
            + heldout((0, 18, 20)),
            episodes=3,
        ),
    }
    # The published protocol (50 init states per task) and every held-out task, in shards.
    for suite in SEEN_SUITES:
        presets |= _shards(
            f"benchmark-{suite}",
            suite,
            tuple(range(10)),
            50,
            lambda ids, suite=suite: (("seen", suite, ids),),
        )
    presets |= _shards("benchmark-heldout", "libero_90", tuple(range(90)), 10, heldout)
    return presets


PRESETS = _presets()


def preset(name: str) -> Preset:
    if name not in PRESETS:
        raise ValueError(f"Unknown eval preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


def preset_name(task: str | None) -> str | None:
    """`probe` for `split:probe`; None for a plain suite list."""
    if not task or not task.startswith("split:"):
        return None
    name = task.removeprefix("split:")
    preset(name)
    return name


def label(preset_name: str | None, notext: bool) -> str:
    """Results directory and W&B prefix of an eval."""
    return (preset_name or "suites") + ("-notext" if notext else "")


def first_suite(task: str) -> str:
    name = preset_name(task)
    return PRESETS[name].groups[0][1] if name else task.split(",")[0].strip()


def heldout_instruction_leaks(instructions, language) -> list[str]:
    """Held-out libero_90 tasks (other than the seen-instruction split) whose instruction
    is a training task's; `language(suite, task_id)` gives a task's instruction."""
    seen = {" ".join(text.lower().split()) for text in instructions}
    return [
        f"libero_90[{i}]"
        for split, ids in HELDOUT_SPLITS.items()
        if split != "seen_instruction_new_scene"
        for i in ids
        if " ".join(language("libero_90", i).lower().split()) in seen
    ]


def libero_language(suite: str, task_id: int) -> str:
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite]().get_task(task_id).language


# ---------------------------------------------------------------- LeRobot hooks

_state = {"preset": None, "installed": False, "tracker": None}
RUN_ENV, STEP_ENV = "VLA_EVAL_RUN", "VLA_EVAL_STEP"
"""Set by `vla-libero-eval-checkpoints` for the `lerobot-eval` it starts."""


def make_env(stock, cfg, n_envs=1, use_async_envs=False):
    """LeRobot's `make_env`, plus `split:<preset>` tasks: one stock LIBERO env per
    (split, suite) group, keyed `<split>/<suite>`."""
    name = preset_name(getattr(cfg, "task", None))
    _state["preset"] = name
    if name is None:
        return stock(cfg, n_envs, use_async_envs)
    from lerobot.envs import close_envs

    # The preset fixes what training sees, whatever the CLI defaults are.
    spec = PRESETS[name]
    n_envs = min(n_envs, spec.episodes)
    sizes = {"observation_height": IMAGE_SIZE, "observation_width": IMAGE_SIZE}
    envs = {}
    try:
        for split, suite, ids in spec.groups:
            built = stock(
                replace(cfg, task=suite, task_ids=list(ids), **sizes),
                n_envs,
                use_async_envs,
            )
            envs[f"{split}/{suite}"] = built[suite]
    except BaseException:
        close_envs(envs)
        raise
    return envs


def run_one(stock, task_group, task_id, env, *, policy, **kwargs):
    """Tag the text the policy decoded during this task with the task."""
    trace = getattr(policy, "text_trace", None)
    start = len(trace) if trace is not None else 0
    result = stock(task_group, task_id, env, policy=policy, **kwargs)
    for row in (trace or [])[start:]:
        row.update(group=task_group, task_id=task_id)
    return result


def eval_policy_all(stock, *args, policy, **kwargs):
    """Run LeRobot's eval with the same episodes, precision, RNG and video cap on both
    paths, then record the results."""
    import torch

    name = _state["preset"]
    if name is None and getattr(policy.config, "type", None) != "reasoning_smolvla":
        return stock(*args, policy=policy, **kwargs)  # other policies: LeRobot's eval
    if name is not None:
        kwargs["n_episodes"] = PRESETS[name].episodes
    kwargs["max_episodes_rendered"] = min(
        kwargs.get("max_episodes_rendered", 0), VIDEOS_PER_TASK
    )
    cuda = torch.cuda.is_available()
    on_gpu = cuda and str(policy.config.device).startswith("cuda")
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    text = getattr(policy.config, "text", False)
    if text:
        policy.text_trace = []  # filled only during an eval
    try:
        # Seeded apart from training, so evals are repeatable and leave its RNG alone.
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if cuda else []
        ):
            torch.manual_seed(kwargs.get("start_seed") or 0)
            with (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if on_gpu
                else nullcontext()
            ):
                info = stock(*args, policy=policy, **kwargs)
    finally:
        trace = policy.text_trace if text else []
        if text:
            policy.text_trace = None
        policy.reset()
        if cuda:
            torch.cuda.empty_cache()
    info["vla"] = {
        "preset": name,
        "notext": text and not getattr(policy.config, "eval_text", True),
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0,
        "text": trace,
    }
    try:
        record(info, kwargs.get("videos_dir"), policy)
    except Exception as error:  # noqa: BLE001  Never stop a training run over bookkeeping.
        print(f"sim_eval: recording the eval failed: {error!r}", flush=True)
    return info


def setup() -> None:
    """Register the policy and wrap LeRobot's eval functions in the imported LeRobot
    script modules (run `lerobot-eval`, not `python -m`, so its module is the imported
    one). Idempotent."""
    import lerobot

    if lerobot.__version__ != LEROBOT_VERSION:
        raise RuntimeError(
            f"sim_eval patches LeRobot {LEROBOT_VERSION}, not {lerobot.__version__}"
        )
    import vla_libero.reasoning_smolvla  # noqa: F401  registers the policy type

    if _state["installed"]:
        return
    from functools import partial

    from lerobot.envs import make_env as stock_make_env
    from lerobot.scripts import lerobot_eval

    stock_eval = lerobot_eval.eval_policy_all
    lerobot_eval.run_one = partial(run_one, lerobot_eval.run_one)
    for module_name in (
        "lerobot.scripts.lerobot_eval",
        "lerobot.scripts.lerobot_train",
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        module.make_env = partial(make_env, stock_make_env)
        module.eval_policy_all = partial(eval_policy_all, stock_eval)
    _state["installed"] = True


# ---------------------------------------------------------------- results


def mcnemar(gained: int, lost: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def episode_rows(info) -> list[dict]:
    rows = []
    for task in info["per_task"]:
        split, _, suite = task["task_group"].rpartition("/")
        for episode in task["metrics"]["per_episode"]:
            rows.append(
                {
                    "split": split or "suites",
                    "suite": suite,
                    "task_id": task["task_id"],
                    "episode": episode["episode_ix"],
                    "seed": episode["seed"],
                    "success": bool(episode["success"]),
                }
            )
    return rows


def _stats(rows) -> dict:
    from lerobot.utils.eval_stats import success_summary

    stats = success_summary([row["success"] for row in rows])
    low, high = stats.pop("pc_success_ci95")  # W&B logs scalars only
    return {**stats, "ci95_low": low, "ci95_high": high}


def _key(row):
    return row["split"], row["suite"], row["task_id"], row["episode"]


def summarize(info, rows, previous=None) -> dict:
    """Success per split and suite, paired change against `previous` rows, text use."""
    metrics = {"all": _stats(rows)}
    before = {_key(row): row["success"] for row in previous or []}
    for split in sorted({row["split"] for row in rows}):
        in_split = [row for row in rows if row["split"] == split]
        metrics[split] = {"all": _stats(in_split)}
        for suite in sorted({row["suite"] for row in in_split}):
            metrics[split][suite] = _stats([r for r in in_split if r["suite"] == suite])
        paired = [
            (before[_key(r)], r["success"]) for r in in_split if _key(r) in before
        ]
        if paired:
            gained = sum(not a and b for a, b in paired)
            lost = sum(a and not b for a, b in paired)
            metrics[split]["all"]["delta_vs_prev"] = 100 * (gained - lost) / len(paired)
            metrics[split]["all"]["mcnemar_p"] = mcnemar(gained, lost)
    overall = info["overall"]
    vla = info.get("vla", {})
    metrics.update(
        eval_s=overall["eval_s"],
        eval_ep_s=overall["eval_ep_s"],
        peak_gpu_gb=vla.get("peak_gpu_gb", 0.0),
    )
    text = vla.get("text", [])
    if text:
        decode = sum(row["decode_s"] for row in text)
        metrics["text"] = {
            "chunks": len(text),
            "valid_rate": sum(bool(row["subtask"]) for row in text) / len(text),
            "tokens_mean": sum(row["tokens"] for row in text) / len(text),
            "decode_share": decode / max(overall["eval_s"], 1e-9),
        }
    return metrics


def first_episode_text(text) -> list[dict]:
    """Each task's text from its first env, until that rollout ends (its step resets)."""
    rows, last, done = [], {}, set()
    for row in text:
        task = (row.get("group"), row.get("task_id"))
        if row["env"] != 0 or task in done:
            continue
        if row["step"] < last.get(task, -1):
            done.add(task)
            continue
        last[task] = row["step"]
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, default=str) + "\n" for row in rows))
    temporary.replace(path)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _context(videos, policy) -> tuple[Path, int, Path | None] | None:
    """(run dir, step, eval dir or None for the default) of an eval.

    `vla-libero-eval-checkpoints` names them in the environment. Training writes
    videos to <run>/eval/videos_step_<N>; a CLI eval of
    <run>/checkpoints/<N>/pretrained_model writes to its output dir.
    """
    import os

    if os.environ.get(RUN_ENV):
        return Path(os.environ[RUN_ENV]), int(os.environ[STEP_ENV]), None
    if videos is None:
        return None
    videos = Path(videos)
    if videos.name.startswith("videos_step_"):
        return videos.parent.parent, int(videos.name.removeprefix("videos_step_")), None
    pretrained = getattr(policy.config, "pretrained_path", None)
    if pretrained is None:
        return None
    pretrained = Path(pretrained).resolve()  # checkpoints/last -> its step
    if not pretrained.parent.name.isdecimal():
        return None
    return pretrained.parents[2], int(pretrained.parent.name), videos.parent


def record(info, videos, policy) -> None:
    context = _context(videos, policy)
    if context is None:
        print(
            "sim_eval: no run or step for this eval; results stay in LeRobot's output",
            flush=True,
        )
        return
    run, step, directory = context
    name = label(info["vla"]["preset"], info["vla"]["notext"])
    directory = directory or run / "eval" / name / f"step_{step:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    rows = episode_rows(info)
    earlier = sorted(
        path
        for path in (run / "eval" / name).glob("step_*/episodes.jsonl")
        if int(path.parent.name.removeprefix("step_")) < step
    )
    previous = _read_jsonl(earlier[-1]) if earlier else None
    summary = {
        "label": name,
        "step": step,
        "metrics": summarize(info, rows, previous),
        "videos": {
            f"{task['task_group']}_{task['task_id']}_{i}": path
            for task in info["per_task"]
            for i, path in enumerate(task["metrics"].get("video_paths") or [])
        },
        "checkpoint": str(getattr(policy.config, "pretrained_path", "") or ""),
        "logged": False,
    }
    _write_jsonl(directory / "episodes.jsonl", rows)
    _write_jsonl(directory / "text.jsonl", info["vla"]["text"])
    write_json(directory / "summary.json", summary)
    log(run, directory)


# ---------------------------------------------------------------- W&B


def use_training_tracker(get_tracker) -> None:
    """In the training process, log through its own tracker."""
    _state["tracker"] = get_tracker


def log(run: Path, directory: Path) -> bool:
    """Log one eval directory into the run's W&B run; True once logged.

    In training, through the training's tracker. From the CLI, into the same run:
    in shared mode while a shared-mode training runs, by resuming once it has stopped,
    and not yet if it runs without shared mode (replay later with `--log-only`).
    """
    from vla_tools.tracking import credentials, wandb_payload

    summary = json.loads((directory / "summary.json").read_text())
    name, step = summary["label"], summary["step"]
    values = {f"eval/{name}": summary["metrics"]}
    tables = {
        f"eval/{name}/episodes": _read_jsonl(directory / "episodes.jsonl"),
        f"eval/{name}/text": first_episode_text(_read_jsonl(directory / "text.jsonl")),
    }
    videos = {
        f"eval/{name}/{task}/video": path
        for task, path in summary["videos"].items()
        if Path(path).is_file()
    }
    tracker = _state["tracker"]() if _state["tracker"] else None
    if tracker is not None:
        tracker.log(values, update=step, videos=videos, tables=tables)
    else:
        identity = run / "tracking.json"
        if not identity.is_file():
            return False
        state = json.loads(identity.read_text())
        live = state.get("status") == "running"
        if live and not state.get("shared"):
            print(
                f"{run.name} is training without W&B shared mode; results stay in "
                f"{directory} until `vla-libero-eval-checkpoints --log-only` after it ends.",
                flush=True,
            )
            return False
        import wandb

        wb = wandb.init(
            id=state["run_id"],
            project=state["project"],
            entity=state.get("entity"),
            resume="allow" if state["mode"] == "online" else None,
            dir=str(directory),
            # `live` implies shared mode: the training was started with it.
            mode="shared" if live else state["mode"],
            settings=wandb.Settings(
                api_key=credentials() if state["mode"] == "online" else None,
                x_primary=not live,
                x_label=f"eval-{name}",
                x_update_finish_state=not live,
            ),
        )
        wb.define_metric("train/update")
        wb.define_metric("eval/*", step_metric="train/update")
        wb.log(wandb_payload(wandb, values, step, videos, tables))
        wb.finish()
    summary["logged"] = True
    write_json(directory / "summary.json", summary)
    return True
