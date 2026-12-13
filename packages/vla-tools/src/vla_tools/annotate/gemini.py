"""Thin google-genai wrapper: build media parts, call the model, read usage."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

RESOLUTIONS = {
    "low": "MEDIA_RESOLUTION_LOW",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH",
    "unspecified": "MEDIA_RESOLUTION_UNSPECIFIED",
}


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0  # visible output plus thinking
    thinking_tokens: int = 0

    @classmethod
    def from_response(cls, response) -> Usage:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return cls()
        thinking = meta.thoughts_token_count or 0
        return cls(
            meta.prompt_token_count or 0,
            (meta.candidates_token_count or 0) + thinking,
            thinking,
        )


def video_parts(clips: dict[str, bytes], sample_fps: float) -> list:
    from google.genai import types

    parts = []
    for camera, data in clips.items():
        parts.append(types.Part(text=f"Camera {camera}:"))
        parts.append(
            types.Part(
                inline_data=types.Blob(data=data, mime_type="video/mp4"),
                video_metadata=types.VideoMetadata(fps=sample_fps),
            )
        )
    return parts


def frame_parts(frames: dict[str, list[tuple[float, bytes]]]) -> list:
    from google.genai import types

    parts = []
    for camera, items in frames.items():
        parts.append(types.Part(text=f"Camera {camera}:"))
        for seconds, data in items:
            parts.append(types.Part(text=f"t={seconds:.2f}s"))
            parts.append(
                types.Part(inline_data=types.Blob(data=data, mime_type="image/jpeg"))
            )
    return parts


def generation_config(
    schema: dict,
    temperature: float,
    seed: int,
    resolution: str,
    thinking_level: str | None,
    max_output_tokens: int,
):
    from google.genai import types

    thinking = (
        types.ThinkingConfig(thinking_level=thinking_level.upper())
        if thinking_level
        else None
    )
    return types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=schema,
        temperature=temperature,
        seed=seed,
        media_resolution=RESOLUTIONS[resolution],
        thinking_config=thinking,
        max_output_tokens=max_output_tokens,
    )


def _retryable(error: Exception) -> bool:
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    return code in {408, 429, 500, 502, 503, 504} or isinstance(
        error, (TimeoutError, ConnectionError)
    )


def generate(
    client, model: str, contents: list, config, retries: int
) -> tuple[dict, str, Usage]:
    """Call the model, retrying rate limits, server errors and unparseable JSON.

    The returned usage includes every billed attempt.
    """
    total = Usage()
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(
                model=model, contents=contents, config=config
            )
            usage = Usage.from_response(response)
            total.prompt_tokens += usage.prompt_tokens
            total.output_tokens += usage.output_tokens
            total.thinking_tokens += usage.thinking_tokens
            text = response.text or ""
            return json.loads(text), text, total
        except json.JSONDecodeError:
            if attempt == retries:
                raise
        except Exception as error:  # SDK raises several error types
            if attempt == retries or not _retryable(error):
                raise
        time.sleep(min(60.0, 2.0**attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")
