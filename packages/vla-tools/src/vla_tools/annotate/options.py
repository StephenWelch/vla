"""Request options shared by the annotator and the cost estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(kw_only=True)
class RequestOptions:
    model: str = "gemini-3.8-flash"
    """Gemini model id; see vla_tools.annotate.pricing.MODELS."""
    cameras: list[str] | None = None
    """Camera feature keys to send. Default: the dataset's first camera."""
    mode: Literal["video", "frames"] = "video"
    """Send a resampled mp4 per camera, or labelled still frames."""
    sample_fps: float = 4.0
    """Frames per second sent to the model (boundary resolution is 1/sample_fps)."""
    height: int = 256
    """Frames are downscaled to at most this height before upload."""
    media_resolution: Literal["low", "medium", "high", "unspecified"] = "low"
    traces: int = 2
    """Reasoning traces per segment, each in a different random style."""
    extra_segments: int = 3
    """Segments allowed beyond the subtask count, for retries."""
    style_cards: int = 8
    """Random style cards drawn per episode."""
    thinking_level: str | None = "low"
    """Gemini 3 thinking level (minimal, low, medium, high); None leaves the model default."""
    max_output_tokens: int = 8192
    seed: int = 0
