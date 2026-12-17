"""The observation window shared by the annotator and the policy.

A window is ``frames`` observations ``stride_s`` apart ending at the current
frame, like MEM's short-term video memory. Indices before the episode start
clamp to frame 0, which is what LeRobot returns (with ``*_is_pad``) for
negative ``delta_timestamps``. ``delta_indices`` gives the matching policy
config values (``image_observation_delta_indices``), so a policy trained on
the annotations sees exactly the frames the annotator saw.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(kw_only=True)
class HistoryOptions:
    history_frames: int = 6
    """Observations per window, including the current one (MEM pre-training uses 6)."""
    history_stride_s: float = 1.0
    """Seconds between window frames."""
    history_cameras: list[str] | None = None
    """Cameras that get past frames; the others send only the current frame. Default: all."""
    decision_every_s: float = 1.0
    """Seconds between decision points inside a segment; 0 keeps segment starts only."""


@dataclass(frozen=True)
class Window:
    frames: int
    stride: int  # in dataset frames

    @classmethod
    def from_options(cls, options: HistoryOptions, fps: float) -> Window:
        if options.history_frames < 1:
            raise ValueError("history_frames must be at least 1")
        stride = round(options.history_stride_s * fps)
        if options.history_frames > 1 and stride < 1:
            raise ValueError(
                f"history_stride_s {options.history_stride_s} is below one frame at {fps} fps"
            )
        return cls(options.history_frames, max(stride, 1))

    def delta_indices(self) -> list[int]:
        return [-self.stride * k for k in reversed(range(self.frames))]

    def indices(self, frame: int) -> list[int]:
        return [max(0, frame + delta) for delta in self.delta_indices()]

    def to_dict(self, fps: float) -> dict:
        return {**asdict(self), "fps": fps, "delta_indices": self.delta_indices()}


def decision_points(
    segments: list[dict], fps: float, every_s: float
) -> list[tuple[int, int]]:
    """Return ``(frame, segment position)`` for each segment start plus every ``every_s``."""
    step = round(every_s * fps) if every_s > 0 else 0
    points = []
    for position, segment in enumerate(segments):
        start, end = segment["start_frame"], segment["end_frame"]
        frames = range(start, end + 1, step) if step > 0 else [start]
        points.extend((frame, position) for frame in frames)
    return points


def offset_label(delta: int, fps: float) -> str:
    return "now" if delta == 0 else f"{delta / fps:+.1f}s"
