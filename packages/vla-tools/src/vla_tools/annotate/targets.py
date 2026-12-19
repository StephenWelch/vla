"""Sample reasoning targets for training from ``meta/vla_reasoning.parquet``.

Each frame takes the latest decision point at or before it, like LeRobot's
``active_at``. ``sample`` draws one of that point's traces at random, so
training sees every phrasing; ``chosen`` returns the trace written to
``language_persistent``. ``delta_indices`` is the observation window the
annotator saw, for the policy's ``image_observation_delta_indices``.
"""

from __future__ import annotations

import bisect
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Target:
    decision_frame: int
    subtask_index: int
    subtask: str
    memory: str
    reasoning: str
    style: str
    inferable: str | None
    boundary: bool


class ReasoningTargets:
    def __init__(self, root: Path, min_inferable: str | None = None):
        """``min_inferable`` ("partly" or "yes"): frames whose active point the annotator
        judged less inferable get no target (None)."""
        import pandas as pd

        root = Path(root)
        table = pd.read_parquet(root / "meta" / "vla_reasoning.parquet")
        self.allowed = (
            None
            if min_inferable is None
            else {"yes": {"yes"}, "partly": {"yes", "partly"}}[min_inferable]
        )
        meta = json.loads((root / "meta" / "vla_annotations.json").read_text())
        self.window = meta.get("window")
        self._points: dict[int, list[int]] = {}
        self._traces: dict[tuple[int, int], list[dict]] = {}
        for row in table.sort_values(["episode_index", "frame_index", "trace"]).to_dict(
            "records"
        ):
            key = (int(row["episode_index"]), int(row["frame_index"]))
            if key not in self._traces:
                self._points.setdefault(key[0], []).append(key[1])
                self._traces[key] = []
            self._traces[key].append(row)

    @property
    def delta_indices(self) -> list[int]:
        return list(self.window["delta_indices"]) if self.window else [0]

    def _point(self, episode: int, frame: int) -> list[dict] | None:
        frames = self._points.get(episode)
        if not frames:
            return None
        position = bisect.bisect_right(frames, frame) - 1
        if position < 0:
            return None
        rows = self._traces[(episode, frames[position])]
        # A filtered point yields no target; never fall back to an earlier point.
        return (
            rows
            if self.allowed is None or rows[0]["inferable"] in self.allowed
            else None
        )

    def sample(
        self, episode: int, frame: int, rng: random.Random | None = None
    ) -> Target | None:
        rows = self._point(episode, frame)
        return None if rows is None else _target((rng or random).choice(rows))

    def chosen(self, episode: int, frame: int) -> Target | None:
        rows = self._point(episode, frame)
        return None if rows is None else _target(next(r for r in rows if r["chosen"]))

    def traces(self, episode: int, frame: int) -> list[Target]:
        return [_target(r) for r in self._point(episode, frame) or []]


def _target(row: dict) -> Target:
    return Target(
        int(row["frame_index"]),
        int(row["subtask_index"]),
        str(row["subtask"]),
        str(row["memory"] or ""),
        str(row["text"]),
        str(row["style"]),
        row["inferable"],
        bool(row["boundary"]),
    )
