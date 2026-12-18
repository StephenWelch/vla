"""Write a LIBERO LeRobot dataset copy whose task strings carry subtask phases.

Only `task_index` and `meta/tasks.parquet` change. Videos are symlinked and
statistics are copied, so the copy is small and quick to make.
"""

import argparse
import collections
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vla_libero.subtasks import (
    DEBOUNCE,
    GRIPPER_DIM,
    MIN_HOLD,
    episode_phases,
    plan_for,
    prompt,
)


def build(source: Path, output: Path, debounce: int = DEBOUNCE) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a fresh output: {output}")
    tasks = pd.read_parquet(source / "meta/tasks.parquet")
    labels = {int(row.task_index): task for task, row in tasks.iterrows()}
    lengths = {}
    for path in sorted((source / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "length"]).to_pydict()
        lengths.update(zip(table["episode_index"], table["length"]))

    new_index: dict[str, int] = {}
    phase_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    clamped = collections.Counter()
    past_plan: list[int] = []
    seen = set()
    for path in sorted((source / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        frame = table.select(["episode_index", "frame_index", "task_index", "action"]).to_pandas()
        task_index = np.empty(len(frame), dtype=np.int64)
        for episode, rows in frame.groupby("episode_index", sort=False):
            if episode in seen or len(rows) != lengths[episode]:
                raise ValueError(f"Episode {episode} is split across files or has a bad length")
            seen.add(episode)
            if rows.task_index.nunique() != 1 or not rows.frame_index.is_monotonic_increasing:
                raise ValueError(f"Episode {episode} has several tasks or unordered frames")
            task = labels[int(rows.task_index.iloc[0])]
            plan = plan_for(task)
            commands = np.stack(rows.action.values)[:, GRIPPER_DIM]
            phases = episode_phases(commands, debounce)
            if phases[-1] >= len(plan):
                clamped[task] += 1
                past_plan.append(int(episode))
            for position, phase in zip(rows.index, phases):
                text = prompt(task, int(phase))
                task_index[position] = new_index.setdefault(text, len(new_index))
            phase_counts[task].update(np.minimum(phases, len(plan) - 1).tolist())
        column = table.schema.get_field_index("task_index")
        table = table.set_column(column, "task_index", pa.array(task_index, pa.int64()))
        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)
    if seen != set(lengths):
        raise ValueError("Data files and episode metadata list different episodes")

    meta = output / "meta"
    shutil.copytree(source / "meta/episodes", meta / "episodes")
    shutil.copy2(source / "meta/stats.json", meta / "stats.json")
    pd.DataFrame(
        {"task_index": list(new_index.values())}, index=pd.Index(list(new_index), name=None)
    ).to_parquet(meta / "tasks.parquet")
    info = json.loads((source / "meta/info.json").read_text())
    info["total_tasks"] = len(new_index)
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    (output / "videos").symlink_to((source / "videos").resolve(), target_is_directory=True)

    summary = {
        "source": str(source),
        "debounce": debounce,
        "min_hold": MIN_HOLD,
        "episodes": len(seen),
        "prompts": len(new_index),
        "episodes_past_plan": dict(clamped),
        "episode_ids_past_plan": sorted(past_plan),
        "frames_per_phase": {task: dict(sorted(c.items())) for task, c in phase_counts.items()},
    }
    (output / "subtasks.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--debounce", type=int, default=DEBOUNCE)
    args = parser.parse_args(argv)
    summary = build(args.source, args.output, args.debounce)
    print(json.dumps({k: v for k, v in summary.items() if k != "frames_per_phase"}, indent=2))


if __name__ == "__main__":
    main()
