"""Write annotation JSON into a LeRobot v3 dataset's language columns.

Uses LeRobot's own staging, validator and ``LanguageColumnsWriter``, so the
output matches ``lerobot-annotate``: each frame's ``language_persistent``
column carries a ``plan`` row at t=0, a ``subtask`` row at each segment start,
and a reasoning row (style ``reasoning`` by default) at each segment start.

``reasoning`` is a project style registered with LeRobot's documented
extension hook; call ``vla_tools.annotate.styles.register_reasoning_style()``
in any process that renders it, and bind it in a recipe as ``reasoning: "active_at(t, style=reasoning)"``. Pass
``--reasoning-style memory`` to store traces under a core style instead.

``--task-suffix`` also rewrites ``task_index`` so each frame's task reads
``"<task>. Subtask: <subtask>"``, the prompt format used for the LIBERO
SmolVLA subtask runs.
"""

from __future__ import annotations

import json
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
    """Write Gemini annotations into LeRobot language columns."""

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


def _prepare(config: WriteConfig) -> Path:
    if config.in_place:
        if config.output:
            raise ValueError("Pass either --output or --in-place")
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
    record: dict, timestamps: tuple[float, ...], style: str, plan: bool, trace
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
        traces = segment.get("reasoning") or []
        if traces:
            index = (
                segment.get("chosen", 0)
                if trace is None
                else min(trace, len(traces) - 1)
            )
            rows.append(_row(style, traces[index]["text"], timestamp))
    return rows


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
    source_episodes = list(iter_episodes(config.dataset))
    missing = sorted({e.episode_index for e in source_episodes} - set(records))
    if missing and not config.allow_missing:
        raise ValueError(
            f"{len(missing)} episode(s) lack annotations (first: {missing[:10]}); "
            "annotate them or pass --allow-missing"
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
        "warnings": report.warnings,
    }
    (root / "meta" / "vla_annotations.json").write_text(json.dumps(summary, indent=2))
    return summary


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
            task_index[row] = index.setdefault(text, len(index))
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
