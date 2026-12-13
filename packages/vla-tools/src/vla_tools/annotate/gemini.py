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


class GenerationError(RuntimeError):
    """A request failed after billed attempts; carries their usage and last text."""

    def __init__(self, message: str, attempts: list[Usage], raw: str = ""):
        super().__init__(message)
        self.attempts = attempts
        self.raw = raw


TRANSPORT_ERRORS = {"TimeoutException", "TransportError", "NetworkError"}


def _retryable(error: Exception) -> bool:
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    if code in {408, 429, 500, 502, 503, 504}:
        return True
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    # httpx-style transport errors (google-genai ships httpx or a fork of it).
    return any(cls.__name__ in TRANSPORT_ERRORS for cls in type(error).__mro__)


def _finish_reason(response) -> str:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return str(getattr(reason, "name", reason) or "")


def generate(
    client, model: str, contents: list, config, retries: int
) -> tuple[dict, str, list[Usage]]:
    """Call the model, retrying rate limits, server errors and unparseable JSON.

    Returns the parsed JSON, its text and the usage of every billed attempt.
    JSON retries use a new seed; a response cut off at ``max_output_tokens``
    is not retried with the same limit. Failures raise ``GenerationError``.
    """
    attempts: list[Usage] = []
    raw = ""
    for attempt in range(retries + 1):
        request = (
            config
            if attempt == 0 or config.seed is None
            else config.model_copy(update={"seed": config.seed + 1_000_003 * attempt})
        )
        try:
            response = client.models.generate_content(
                model=model, contents=contents, config=request
            )
        except Exception as error:  # SDK raises several error types
            if attempt == retries or not _retryable(error):
                raise GenerationError(
                    f"{type(error).__name__}: {error}", attempts, raw
                ) from error
        else:
            attempts.append(Usage.from_response(response))
            raw = response.text or ""
            try:
                return json.loads(raw), raw, attempts
            except json.JSONDecodeError as error:
                if _finish_reason(response) == "MAX_TOKENS":
                    raise GenerationError(
                        "response hit max_output_tokens; raise --max-output-tokens",
                        attempts,
                        raw,
                    ) from error
                if attempt == retries:
                    raise GenerationError(
                        "model returned invalid JSON", attempts, raw
                    ) from error
        time.sleep(min(60.0, 2.0**attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")
