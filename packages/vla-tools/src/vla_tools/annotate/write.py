"""Write annotation JSON into a LeRobot v3 dataset's language columns.

Uses LeRobot's own staging, validator and ``LanguageColumnsWriter``, so the
output matches ``lerobot-annotate``: each frame's ``language_persistent``
column carries a ``plan`` row at t=0, a ``subtask`` row at each segment start,
and a reasoning row (style ``reasoning`` by default) at each segment start.

``reasoning`` is a project style registered with LeRobot's documented
extension hook; call ``vla_tools.annotate.styles.register_reasoning_style()``
in any process that renders it, and bind it in a recipe as ``reasoning: "active_at(t, style=reasoning)"``. Pass
``--reasoning-style memory`` to store traces under a core style instead.

When ``vla-annotate-reason`` has written ``<annotations>/reasoning``, the
reasoning rows come from its decision points instead (one randomly chosen
trace per point, persistent until the next point), each point also gets a
``memory`` row, and every trace goes to ``meta/vla_reasoning.parquet`` with
the frame indices the annotator saw. ``vla_tools.annotate.targets`` samples
from that file during training. The observation window is recorded in
``meta/vla_annotations.json``; give the policy the same ``delta_indices``.

``--task-suffix`` also rewrites ``task_index`` so each frame's task reads
``"<task>. Subtask: <subtask>"``, the prompt format used for the LIBERO
SmolVLA subtask runs.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from vla_tools.annotate.styles import REASONING, register_reasoning_style
from vla_tools.config import parse_args

SUBTASK_SEPARATOR = ". Subtask: "
STAGING_MODULE = "plan"


@dataclass
class WriteConfig:
    """Write subtask, memory and reasoning annotations into LeRobot language columns."""

    dataset: Path
    """Source LeRobot v3 dataset root."""
    annotations: Path
    """Directory written by vla-annotate."""
    output: Path | None = None
    """New dataset root (data and meta copied, videos symlinked). Required unless --in-place."""
    in_place: bool = False
    reasoning_style: str = REASONING
    """Language style for reasoning rows: 'reasoning' (registered here), 'memory' or 'plan'."""
    plan: bool = True
    """Add a plan row listing the subtasks at the first frame."""
    trace: int | None = None
    """Use this trace index for every segment instead of each segment's random choice."""
    task_suffix: bool = False
    """Also rewrite task_index to '<task>. Subtask: <subtask>' per frame."""
    allow_missing: bool = False
    """Write even if some episodes have no annotation (they get empty columns)."""
    decision_points: bool = True
    """Use <annotations>/reasoning when it exists (stage 2); otherwise per-segment traces."""
    memory: bool = True
    """With decision points, add a memory row at each point."""
    seed: int = 0
    """Seed for the trace chosen at each decision point."""


def _prepare(config: WriteConfig) -> Path:
    if config.in_place:
        if config.output:
            raise ValueError("Pass either --output or --in-place")
        if config.task_suffix:
            raise ValueError(
                "--task-suffix rewrites every data file; write to --output instead of --in-place"
            )
        return config.dataset
    if config.output is None:
        raise ValueError("Pass --output for a new dataset root, or --in-place")
    if config.output.exists():
        raise FileExistsError(f"Choose a fresh output: {config.output}")
    config.output.mkdir(parents=True)
    shutil.copytree(config.dataset / "meta", config.output / "meta")
    shutil.copytree(config.dataset / "data", config.output / "data")
    if (config.dataset / "videos").exists():
        (config.output / "videos").symlink_to(
            (config.dataset / "videos").resolve(), target_is_directory=True
        )
    return config.output


def staged_rows(
    record: dict,
    timestamps: tuple[float, ...],
    style: str,
    plan: bool,
    trace,
    points: dict | None = None,
    memory: bool = True,
    seed: int = 0,
) -> list[dict]:
    rows = []
    if plan:
        steps = "\n".join(
            f"{i}. {step}" for i, step in enumerate(record["subtasks"], start=1)
        )
        rows.append(_row("plan", steps, timestamps[0]))
    for segment in record["segments"]:
        timestamp = timestamps[segment["start_frame"]]
        rows.append(_row("subtask", segment["subtask"], timestamp))
        if points is not None:
            continue
        traces = segment.get("reasoning") or []
        if traces:
            index = (
                segment.get("chosen", 0)
                if trace is None
                else min(trace, len(traces) - 1)
            )
            rows.append(_row(style, traces[index]["text"], timestamp))
    for point in (points or {}).get("points", []):
        timestamp = timestamps[point["frame"]]
        traces = point["traces"]
        index = (
            chosen_trace(point, seed, points["episode_index"])
            if trace is None
            else min(trace, len(traces) - 1)
        )
        rows.append(_row(style, traces[index]["text"], timestamp))
        if memory and point.get("memory") and style != "memory":
            rows.append(_row("memory", point["memory"], timestamp))
    return rows


def chosen_trace(point: dict, seed: int, episode: int) -> int:
    return random.Random(f"{seed}:{episode}:{point['frame']}").randrange(
        len(point["traces"])
    )


def _row(style: str, content: str, timestamp: float) -> dict:
    return {
        "role": "assistant",
        "content": content,
        "style": style,
        "timestamp": float(timestamp),
        "camera": None,
        "tool_calls": None,
    }


def write(config: WriteConfig) -> dict:
    from lerobot.annotations.steerable_pipeline.executor import Executor
    from lerobot.annotations.steerable_pipeline.reader import iter_episodes
    from lerobot.annotations.steerable_pipeline.staging import EpisodeStaging
    from lerobot.annotations.steerable_pipeline.validator import StagingValidator
    from lerobot.annotations.steerable_pipeline.writer import LanguageColumnsWriter
    from lerobot.datasets import PERSISTENT_STYLES

    if config.reasoning_style == REASONING:
        register_reasoning_style()
    elif config.reasoning_style not in PERSISTENT_STYLES:
        raise ValueError(
            f"--reasoning-style must be persistent; got {config.reasoning_style!r}"
        )
    if config.plan and config.reasoning_style == "plan":
        raise ValueError(
            "--reasoning-style plan conflicts with the plan row; add --no-plan"
        )

    records = {}
    for path in sorted(config.annotations.glob("episode_*.json")):
        record = json.loads(path.read_text())
        if "segments" in record:
            records[int(record["episode_index"])] = record
    reasoning = _load_reasoning(config, records) if config.decision_points else {}
    source_episodes = list(iter_episodes(config.dataset))
    missing = sorted({e.episode_index for e in source_episodes} - set(records))
    if missing and not config.allow_missing:
        raise ValueError(
            f"{len(missing)} episode(s) lack annotations (first: {missing[:10]}); "
            "annotate them or pass --allow-missing"
        )

    unreasoned = sorted(set(records) - set(reasoning)) if reasoning else []
    if unreasoned and not config.allow_missing:
        raise ValueError(
            f"{len(unreasoned)} episode(s) lack decision-point reasoning (first: {unreasoned[:10]}); "
            "run vla-annotate-reason on them, pass --allow-missing, or --no-decision-points"
        )

    with tempfile.TemporaryDirectory() as staging:
        staging_dir = Path(staging)
        for episode in source_episodes:
            record = records.get(episode.episode_index)
            if record is None:
                continue
            if record["length"] != len(episode.frame_timestamps):
                raise ValueError(
                    f"Episode {episode.episode_index} length changed since annotation"
                )
            rows = staged_rows(
                record,
                episode.frame_timestamps,
                config.reasoning_style,
                config.plan,
                config.trace,
                reasoning.get(episode.episode_index) if reasoning else None,
                config.memory,
                config.seed,
            )
            EpisodeStaging(staging_dir, episode.episode_index).write(
                STAGING_MODULE, rows
            )
        report = StagingValidator().validate(source_episodes, staging_dir)
        if not report.ok:
            raise RuntimeError(
                "Staging validation failed:\n" + "\n".join(report.errors[:20])
            )

        root = _prepare(config)
        try:
            episodes = list(iter_episodes(root))
            LanguageColumnsWriter().write_all(episodes, staging_dir, root)
            Executor._ensure_annotation_metadata_in_info(root)
            if config.task_suffix:
                _rewrite_tasks(root, records)
            if reasoning:
                _write_reasoning(root, reasoning, config.seed, config.trace)
        except BaseException:
            if not config.in_place:
                shutil.rmtree(root, ignore_errors=True)
            raise
    summary = {
        "root": str(root),
        "episodes_written": len(set(records) & {e.episode_index for e in episodes}),
        "episodes_missing": missing,
        "reasoning_style": config.reasoning_style,
        "task_suffix": config.task_suffix,
        "decision_points": bool(reasoning),
        "warnings": report.warnings,
    }
    if reasoning:
        first = next(iter(reasoning.values()))
        summary.update(
            {
                "window": first["window"],
                "cameras": first["cameras"],
                "history_cameras": first["history_cameras"],
                "reasoning_model": first["model"],
            }
        )
    (root / "meta" / "vla_annotations.json").write_text(json.dumps(summary, indent=2))
    return summary


def _load_reasoning(config: WriteConfig, stage1: dict[int, dict]) -> dict[int, dict]:
    """Stage-2 records, checked for completeness, current stage-1 segments and one window."""
    from vla_tools.annotate.reason import fingerprint

    directory = config.annotations / "reasoning"
    records = {}
    for path in sorted(directory.glob("episode_*.json")):
        record = json.loads(path.read_text())
        incomplete = [p["frame"] for p in record["points"] if "traces" not in p]
        if incomplete:
            raise ValueError(
                f"Episode {record['episode_index']} has decision points without traces "
                f"(frames {incomplete[:5]}); rerun vla-annotate-reason"
            )
        episode = int(record["episode_index"])
        source = stage1.get(episode)
        if source is None or record.get("source") != fingerprint(
            source, record["window"], record["cameras"], record["history_cameras"]
        ):
            raise ValueError(
                f"Episode {episode} reasoning was written for other stage-1 segments; "
                "rerun vla-annotate-reason"
            )
        records[episode] = record
    if records:
        keys = {
            json.dumps(
                [r["window"], r["cameras"], r["history_cameras"]], sort_keys=True
            )
            for r in records.values()
        }
        if len(keys) > 1:
            raise ValueError(
                "Reasoning records use different observation windows or cameras"
            )
    return records


def _write_reasoning(
    root: Path, reasoning: dict[int, dict], seed: int, fixed: int | None
) -> None:
    import pandas as pd

    rows = []
    for episode, record in sorted(reasoning.items()):
        for point in record["points"]:
            chosen = (
                chosen_trace(point, seed, episode)
                if fixed is None
                else min(fixed, len(point["traces"]) - 1)
            )
            for index, trace in enumerate(point["traces"]):
                rows.append(
                    {
                        "episode_index": episode,
                        "frame_index": point["frame"],
                        "segment": point["segment"],
                        "subtask_index": point["subtask_index"],
                        "subtask": point["subtask"],
                        "boundary": point["boundary"],
                        "memory": point.get("memory", ""),
                        "inferable": point.get("inferable"),
                        "visible_subtask": point.get("visible_subtask"),
                        "trace": index,
                        "style": trace["style"],
                        "text": trace["text"],
                        "chosen": index == chosen,
                        "observed_frames": json.dumps(point["observed_frames"]),
                    }
                )
    pd.DataFrame(rows).to_parquet(root / "meta" / "vla_reasoning.parquet", index=False)


def _rewrite_tasks(root: Path, records: dict[int, dict]) -> None:
    """Point each annotated frame's task_index at '<task>. Subtask: <subtask>'."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets import write_table_one_row_group_per_episode

    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    labels = {int(row.task_index): str(task) for task, row in tasks.iterrows()}
    if any(SUBTASK_SEPARATOR in label for label in labels.values()):
        raise ValueError(
            "Tasks already carry subtask suffixes; write from the original dataset"
        )
    index = {text: i for i, text in labels.items()}
    next_id = max(labels, default=-1) + 1
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        episodes = table.column("episode_index").to_pylist()
        frames = table.column("frame_index").to_pylist()
        task_index = table.column("task_index").to_pylist()
        for row, (episode, frame) in enumerate(zip(episodes, frames)):
            record = records.get(episode)
            if record is None:
                continue
            segment = next(
                s for s in reversed(record["segments"]) if s["start_frame"] <= frame
            )
            text = labels[task_index[row]] + SUBTASK_SEPARATOR + segment["subtask"]
            if text not in index:
                index[text] = next_id
                next_id += 1
            task_index[row] = index[text]
        column = table.schema.get_field_index("task_index")
        table = table.set_column(column, "task_index", pa.array(task_index, pa.int64()))
        temporary = path.with_suffix(".tmp")
        write_table_one_row_group_per_episode(table, temporary)
        temporary.replace(path)
    ordered = sorted(index.items(), key=lambda item: item[1])
    pd.DataFrame(
        {"task_index": [i for _, i in ordered]}, index=pd.Index([t for t, _ in ordered])
    ).to_parquet(root / "meta/tasks.parquet")
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_tasks"] = len(index)
    info_path.write_text(json.dumps(info, indent=4))


def main(argv=None) -> None:
    print(json.dumps(write(parse_args(WriteConfig, argv)), indent=2))


if __name__ == "__main__":
    main()
