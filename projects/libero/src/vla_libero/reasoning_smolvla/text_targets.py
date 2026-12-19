"""Per-frame text targets from stage-1 annotation records.

Each frame takes the segment that contains it. The block is
``Reasoning: <trace>\\nSubtask: <subtask><end>``, with one of the segment's
traces drawn at random each time, so training sees every phrasing.
"""

from __future__ import annotations

import bisect
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    subtask: str
    traces: tuple[str, ...]


class TextTargets:
    def __init__(self, segments: dict[int, list[Segment]]):
        self.segments = segments
        self._starts = {e: [s.start for s in items] for e, items in segments.items()}

    @classmethod
    def load(cls, directory: str | Path) -> TextTargets:
        segments: dict[int, list[Segment]] = {}
        for path in sorted(Path(directory).glob("episode_*.json")):
            record = json.loads(path.read_text())
            items = [
                Segment(
                    int(s["start_frame"]),
                    int(s["end_frame"]),
                    s["subtask"],
                    tuple(r["text"] for r in s.get("reasoning", []) if r.get("text")),
                )
                for s in record.get("segments", [])
            ]
            segments[int(record["episode_index"])] = sorted(
                items, key=lambda s: s.start
            )
        if not segments:
            raise FileNotFoundError(f"No episode_*.json records under {directory}")
        return cls(segments)

    def at(self, episode: int, frame: int) -> Segment | None:
        starts = self._starts.get(episode)
        if not starts:
            return None
        i = bisect.bisect_right(starts, frame) - 1
        return self.segments[episode][max(i, 0)]

    def sample(
        self,
        episode: int,
        frame: int,
        rng: random.Random,
        reasoning_dropout: float = 0.0,
        subtask_dropout: float = 0.0,
    ) -> tuple[str, str]:
        """(reasoning, subtask) for one training frame; either may be empty."""
        segment = self.at(episode, frame)
        if segment is None or rng.random() < subtask_dropout:
            return "", ""
        reasoning = rng.choice(segment.traces) if segment.traces else ""
        if rng.random() < reasoning_dropout:
            reasoning = ""
        return reasoning, segment.subtask


def encode(
    tokenizer, reasoning: str, subtask: str, max_tokens: int, end_id: int
) -> tuple[list[int], list[int]]:
    """Token ids and a per-token part code (1 reasoning, 2 subtask), cut to max_tokens.

    An empty block (no reasoning, no subtask) gives no tokens. A cut keeps the
    subtask and its end token and shortens the reasoning instead.
    """
    if not reasoning and not subtask:
        return [], []
    head = (
        tokenizer.encode(f"Reasoning: {reasoning}\n", add_special_tokens=False)
        if reasoning
        else []
    )
    tail = tokenizer.encode(f"Subtask: {subtask}", add_special_tokens=False)
    tail = tail[: max(0, max_tokens - 1)] + [end_id]
    head = head[: max(0, max_tokens - len(tail))]
    return head + tail, [1] * len(head) + [2] * len(tail)


def parse(text: str) -> tuple[str, str]:
    """(reasoning, subtask) from a generated block."""
    reasoning, _, subtask = text.partition("Subtask:")
    reasoning = reasoning.strip()
    if reasoning.startswith("Reasoning:"):
        reasoning = reasoning[len("Reasoning:") :].strip()
    return reasoning, subtask.strip()
