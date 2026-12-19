"""Turn the model's time segments into contiguous frame segments."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from itertools import pairwise


@dataclass
class Segment:
    subtask_index: int  # zero-based position in the task's subtask list
    subtask: str
    start_frame: int
    end_frame: int  # inclusive
    reasoning: list[dict]  # [{"style": card id, "text": ...}]
    chosen: int = 0  # which reasoning trace the dataset uses

    def to_dict(self) -> dict:
        return asdict(self)


def normalize(
    raw: list[dict], subtasks: tuple[str, ...], length: int, fps: float
) -> tuple[list[Segment], list[str]]:
    """Snap to frames, sort, make contiguous from frame 0 to ``length - 1``.

    Returns segments and human-readable warnings about what was corrected.
    """
    warnings = []
    items = []
    for item in raw:
        if not isinstance(item, dict):
            warnings.append(f"dropped non-object segment {item!r}")
            continue
        index = int(item.get("subtask") or 0) - 1
        if not 0 <= index < len(subtasks):
            warnings.append(
                f"dropped segment with unknown subtask {item.get('subtask')!r}"
            )
            continue
        start = min(max(round(float(item.get("start_s") or 0.0) * fps), 0), length - 1)
        items.append((start, index, list(item.get("reasoning") or [])))
    if not items:
        raise ValueError("model returned no usable segments")
    items.sort(key=lambda entry: entry[0])
    if items[0][0] != 0:
        warnings.append(f"first segment started at frame {items[0][0]}; moved to 0")
        items[0] = (0, *items[0][1:])
    segments: list[Segment] = []
    for start, index, reasoning in items:
        if segments and start == segments[-1].start_frame:
            warnings.append(f"dropped zero-length segment at frame {start}")
            continue
        if segments and index == segments[-1].subtask_index:
            warnings.append(f"merged repeated subtask {index + 1} at frame {start}")
            continue
        segments.append(Segment(index, subtasks[index], start, length - 1, reasoning))
    for current, following in pairwise(segments):
        current.end_frame = following.start_frame - 1
    return segments, warnings


def choose_traces(segments: list[Segment], seed: int, episode: int) -> None:
    for position, segment in enumerate(segments):
        if segment.reasoning:
            rng = random.Random(f"{seed}:{episode}:{position}")
            segment.chosen = rng.randrange(len(segment.reasoning))
