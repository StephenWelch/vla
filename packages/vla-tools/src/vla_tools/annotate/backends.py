"""Gemini backend (google-genai) with a shared retry loop.

Requests are built from plain items (``Text``, ``Image``, ``Video``) so both
annotation stages share prompts, media and retries. Each backend returns the parsed JSON, its text and the usage of
every billed attempt.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from vla_tools.annotate import pricing

GEMINI_RESOLUTIONS = {
    "low": "MEDIA_RESOLUTION_LOW",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH",
    "unspecified": "MEDIA_RESOLUTION_UNSPECIFIED",
}
TRANSPORT_ERRORS = {"TimeoutException", "TransportError", "NetworkError"}


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Image:
    data: bytes
    mime: str = "image/jpeg"


@dataclass(frozen=True)
class Video:
    data: bytes
    fps: float


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0  # visible output plus thinking
    thinking_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class Reply:
    """One billed response: its text, usage and whether it was cut off."""

    text: str
    usage: Usage
    truncated: bool


class GenerationError(RuntimeError):
    """A request failed after billed attempts; carries their usage and last text."""

    def __init__(self, message: str, attempts: list[Usage], raw: str = ""):
        super().__init__(message)
        self.attempts = attempts
        self.raw = raw


def _retryable(error: Exception) -> bool:
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    if code in {408, 429, 500, 502, 503, 504}:
        return True
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    # httpx-style and SDK transport errors, matched by name across forks.
    return any(cls.__name__ in TRANSPORT_ERRORS for cls in type(error).__mro__)


def retrying(
    call: Callable[[int], Reply], retries: int
) -> tuple[dict, str, list[Usage]]:
    """Call ``call(attempt)``, retrying rate limits, server errors and bad JSON.

    A response cut off at the output limit is not retried with the same limit.
    Failures raise ``GenerationError`` with the usage of every billed attempt.
    """
    attempts: list[Usage] = []
    raw = ""
    for attempt in range(retries + 1):
        try:
            reply = call(attempt)
        except Exception as error:  # SDKs raise several error types
            if attempt == retries or not _retryable(error):
                raise GenerationError(
                    f"{type(error).__name__}: {error}", attempts, raw
                ) from error
        else:
            attempts.append(reply.usage)
            raw = reply.text
            try:
                return json.loads(raw), raw, attempts
            except json.JSONDecodeError as error:
                if reply.truncated:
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


@dataclass
class Settings:
    model: str
    media_resolution: str = "low"
    thinking_level: str | None = "low"
    max_output_tokens: int = 8192
    temperature: float = 1.0
    retries: int = 4


class GeminiBackend:
    provider = "gemini"

    def __init__(self, settings: Settings, client=None):
        if client is None:
            from google import genai

            client = genai.Client()
        self.client = client
        self.settings = settings

    def parts(self, items: list) -> list:
        from google.genai import types

        parts = []
        for item in items:
            if isinstance(item, Text):
                parts.append(types.Part(text=item.text))
            elif isinstance(item, Image):
                parts.append(
                    types.Part(
                        inline_data=types.Blob(data=item.data, mime_type=item.mime)
                    )
                )
            elif isinstance(item, Video):
                parts.append(
                    types.Part(
                        inline_data=types.Blob(data=item.data, mime_type="video/mp4"),
                        video_metadata=types.VideoMetadata(fps=item.fps),
                    )
                )
            else:
                raise TypeError(f"Unknown request item {item!r}")
        return parts

    def config(self, schema: dict, seed: int | None):
        from google.genai import types

        s = self.settings
        thinking = (
            types.ThinkingConfig(thinking_level=s.thinking_level.upper())
            if s.thinking_level
            else None
        )
        return types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=s.temperature,
            seed=seed,
            media_resolution=GEMINI_RESOLUTIONS[s.media_resolution],
            thinking_config=thinking,
            max_output_tokens=s.max_output_tokens,
        )

    def generate(
        self, items: list, schema: dict, seed: int | None
    ) -> tuple[dict, str, list[Usage]]:
        contents = self.parts(items)

        def call(attempt: int) -> Reply:
            # JSON retries use a new seed, so a deterministic bad sample is not repeated.
            attempt_seed = None if seed is None else seed + 1_000_003 * attempt
            response = self.client.models.generate_content(
                model=self.settings.model,
                contents=contents,
                config=self.config(schema, attempt_seed),
            )
            meta = getattr(response, "usage_metadata", None)
            usage = Usage()
            if meta is not None:
                thinking = meta.thoughts_token_count or 0
                usage = Usage(
                    meta.prompt_token_count or 0,
                    (meta.candidates_token_count or 0) + thinking,
                    thinking,
                    getattr(meta, "cached_content_token_count", None) or 0,
                )
            candidates = getattr(response, "candidates", None) or []
            reason = (
                getattr(candidates[0], "finish_reason", None) if candidates else None
            )
            truncated = str(getattr(reason, "name", reason) or "") == "MAX_TOKENS"
            return Reply(response.text or "", usage, truncated)

        return retrying(call, self.settings.retries)


def make_backend(settings: Settings, client=None):
    pricing.lookup(settings.model)  # fail early on an unknown model
    return GeminiBackend(settings, client)
