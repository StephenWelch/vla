"""Cut one episode's camera stream out of a shared LeRobot v3 mp4 with ffmpeg."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

from vla_tools.annotate.dataset import VideoSpan

# Inline requests are limited to about 20 MB in total, after base64 encoding.
REQUEST_LIMIT_BYTES = 19_000_000


def request_bytes(media_bytes: int, prompt: str) -> int:
    return 4 * math.ceil(media_bytes / 3) + len(prompt.encode())


def sampled_frames(duration: float, sample_fps: float) -> int:
    return max(1, math.ceil(duration * sample_fps - 1e-9))


def _scale(height: int) -> str:
    return f"scale=-2:'min({height},ih)'"


def clip(span: VideoSpan, sample_fps: float, height: int) -> bytes:
    """Return an H.264 mp4 of the episode resampled to ``sample_fps``."""
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "clip.mp4"
        _ffmpeg(
            span,
            [
                "-vf",
                f"fps={sample_fps},{_scale(height)}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "28",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ],
        )
        return target.read_bytes()


def frames(
    span: VideoSpan, sample_fps: float, height: int
) -> list[tuple[float, bytes]]:
    """Return ``(seconds from episode start, jpeg)`` pairs at ``sample_fps``."""
    with tempfile.TemporaryDirectory() as directory:
        pattern = Path(directory) / "%06d.jpg"
        _ffmpeg(
            span,
            ["-vf", f"fps={sample_fps},{_scale(height)}", "-q:v", "4", str(pattern)],
        )
        paths = sorted(Path(directory).glob("*.jpg"))
        return [
            (index / sample_fps, path.read_bytes()) for index, path in enumerate(paths)
        ]


def _ffmpeg(span: VideoSpan, output: list[str]) -> None:
    duration = span.end - span.start
    if duration <= 0:
        raise ValueError(f"Empty video span {span}")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{span.start:.6f}",
        "-i",
        str(span.path),
        "-t",
        f"{duration:.6f}",
        *output,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {span.path}: {result.stderr.strip()}")
