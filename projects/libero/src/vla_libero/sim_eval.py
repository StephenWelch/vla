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

LEROBOT_VERSION = "0.7.1"
VIDEOS_PER_TASK = 2
SEEN_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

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


def heldout(ids) -> tuple:
    """libero_90 groups for `ids`, one per held-out split they fall in."""
    return tuple(
        (split, "libero_90", tuple(i for i in ids if i in members))
        for split, members in HELDOUT_SPLITS.items()
        if any(i in members for i in ids)
    )


def _presets() -> dict[str, Preset]:
    # Each preset fits a 15-minute job at roughly 4.5 s per episode.
    presets = {
        "probe": Preset(
            tuple(("seen", s, (0, 4, 8)) for s in SEEN_SUITES)
            + heldout((0, 8, 18, 33, 20)),
            episodes=4,
        ),
        "checkpoint": Preset(
            tuple(("seen", s, tuple(range(10))) for s in SEEN_SUITES)
            + heldout((0, 8, 28, 55, 18, 33, 46, 65, 20, 77)),
            episodes=4,
        ),
    }
    # The published protocol (50 init states per task), in 15-minute shards.
    for suite in SEEN_SUITES:
        for k, ids in enumerate(((0, 1, 2, 3), (4, 5, 6), (7, 8, 9))):
            presets[f"benchmark-{suite}-{k}"] = Preset((("seen", suite, ids),), 50)
    for k in range(5):
        presets[f"benchmark-heldout-{k}"] = Preset(
            heldout(range(18 * k, 18 * k + 18)), 10
        )
    return presets


PRESETS = _presets()


def preset_name(task: str | None) -> str | None:
    """`probe` for `split:probe`; None for a plain suite list."""
    if not task or not task.startswith("split:"):
        return None
    name = task.removeprefix("split:")
    if name not in PRESETS:
        raise ValueError(f"Unknown eval preset {name!r}; choose from {sorted(PRESETS)}")
    return name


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

_state = {"preset": None, "installed": False}


def make_env(stock, cfg, n_envs=1, use_async_envs=False):
    """LeRobot's `make_env`, plus `split:<preset>` tasks: one stock LIBERO env per
    (split, suite) group, keyed `<split>/<suite>`."""
    name = preset_name(getattr(cfg, "task", None))
    _state["preset"] = name
    if name is None:
        return stock(cfg, n_envs, use_async_envs)
    from lerobot.envs import close_envs

    envs = {}
    try:
        for split, suite, ids in PRESETS[name].groups:
            built = stock(
                replace(cfg, task=suite, task_ids=list(ids)), n_envs, use_async_envs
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
    """Run LeRobot's eval with the same precision, RNG and video cap on both paths,
    then record the results."""
    import torch

    kwargs["max_episodes_rendered"] = min(
        kwargs.get("max_episodes_rendered", 0), VIDEOS_PER_TASK
    )
    cuda = torch.cuda.is_available()
    on_gpu = cuda and str(policy.config.device).startswith("cuda")
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    trace = getattr(policy, "text_trace", None)
    if trace is not None:
        trace.clear()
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
        policy.reset()
        if cuda:
            torch.cuda.empty_cache()
    info["vla"] = {
        "preset": _state["preset"],
        "text_mode": text_mode(policy),
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0,
        "text": list(trace or []),
    }
    videos = kwargs.get("videos_dir")
    if videos is not None:
        record(info, Path(videos), policy)
    return info


def text_mode(policy) -> str:
    config = policy.config
    if not getattr(config, "text", False):
        return "none"
    return "generate" if getattr(config, "eval_text", True) else "off"


def setup() -> None:
    """Register the policy and wrap LeRobot's eval functions in every imported LeRobot
    script module. Idempotent."""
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
    for name in ("lerobot.scripts.lerobot_eval", "lerobot.scripts.lerobot_train"):
        module = sys.modules.get(name)
        if module is None:
            continue
        module.make_env = partial(make_env, stock_make_env)
        module.eval_policy_all = partial(eval_policy_all, stock_eval)
    _state["installed"] = True


# ---------------------------------------------------------------- results


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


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
    n, wins = len(rows), sum(row["success"] for row in rows)
    low, high = wilson(wins, n)
    return {
        "pc_success": 100 * wins / n if n else float("nan"),
        "n_success": wins,
        "n_episodes": n,
        "ci95_low": low,
        "ci95_high": high,
    }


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
    """Each task's text from its first env, until that rollout ends."""
    rows, last = [], {}
    for row in text:
        task = (row.get("group"), row.get("task_id"))
        if row["env"] != 0 or last.get(task, -1) == float("inf"):
            continue
        if row["step"] < last.get(task, -1):
            last[task] = float("inf")
            continue
        last[task] = row["step"]
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _context(videos: Path, policy) -> tuple[Path, Path, int] | None:
    """(run dir, eval dir, step): training writes videos to <run>/eval/videos_step_<N>;
    the CLI evaluates <run>/checkpoints/<N>/pretrained_model into <output_dir>."""
    if videos.name.startswith("videos_step_"):
        run = videos.parent.parent
        return run, None, int(videos.name.removeprefix("videos_step_"))
    pretrained = getattr(policy.config, "pretrained_path", None)
    if pretrained is None or not Path(pretrained).parent.name.isdecimal():
        return None
    pretrained = Path(pretrained)
    return pretrained.parents[2], videos.parent, int(pretrained.parent.name)


def label(vla: dict) -> str:
    preset = vla["preset"] or "suites"
    return preset + ("-notext" if vla["text_mode"] == "off" else "")


def record(info, videos: Path, policy) -> None:
    context = _context(videos, policy)
    if context is None:
        return
    run, directory, step = context
    name = label(info["vla"])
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
            f"{task['task_group']}_{task['task_id']}": task["metrics"]["video_paths"][0]
            for task in info["per_task"]
            if task["metrics"].get("video_paths")
        },
        "checkpoint": str(getattr(policy.config, "pretrained_path", "") or ""),
        "logged": False,
    }
    _write_jsonl(directory / "episodes.jsonl", rows)
    _write_jsonl(directory / "text.jsonl", info["vla"]["text"])
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    try:
        log(run, directory)
    except Exception as error:  # noqa: BLE001  Results are on disk; replay with --log-only.
        print(f"W&B logging of {directory} failed: {error!r}", flush=True)


# ---------------------------------------------------------------- W&B

_tracker = {"get": None}


def use_training_tracker(get_tracker) -> None:
    """In the training process, log through its own tracker."""
    _tracker["get"] = get_tracker


def log(run: Path, directory: Path) -> bool:
    """Log one eval directory into the run's W&B run; True once logged.

    In training, through the training's tracker. From the CLI, into the same run:
    in shared mode while a shared-mode training runs, by resuming once it has stopped,
    and not yet if it runs without shared mode (replay later with `--log-only`).
    """
    from vla_tools.tracking import wandb_payload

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
    tracker = _tracker["get"]() if _tracker["get"] else None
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

        shared = live and state["mode"] == "online"
        wb = wandb.init(
            id=state["run_id"],
            project=state["project"],
            entity=state.get("entity"),
            resume="allow" if state["mode"] == "online" else None,
            dir=str(directory),
            mode="shared" if shared else state["mode"],
            settings=wandb.Settings(
                x_primary=not shared,
                x_label=f"eval-{name}",
                x_update_finish_state=not shared,
            ),
        )
        wb.define_metric("train/update")
        wb.define_metric("eval/*", step_metric="train/update")
        wb.log(wandb_payload(wandb, values, step, videos, tables))
        wb.finish()
    summary["logged"] = True
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return True
