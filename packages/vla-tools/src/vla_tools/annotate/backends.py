"""Annotator backends for Gemini, Claude and OpenAI, with a shared retry loop.

Requests are built from plain items (``Text``, ``Image``, ``Video``) so both
annotation stages share prompts, media and retries across providers. Each
backend returns the parsed JSON, its text and the usage of every billed attempt.
``make_backend`` picks the backend from the model's provider in ``pricing.MODELS``.
"""

from __future__ import annotations

import base64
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
OPENAI_DETAIL = {"low": "low", "medium": "high", "high": "high", "unspecified": "auto"}
TRANSPORT_ERRORS = {
    "TimeoutException",
    "TransportError",
    "NetworkError",
    "APIConnectionError",
    "APITimeoutError",
}
# Keywords that strict structured-output modes reject; the parsers re-check them.
UNSUPPORTED_SCHEMA_KEYS = {
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "uniqueItems",
}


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
    """One billed response: its text, usage and whether it was cut off or refused."""

    text: str
    usage: Usage
    truncated: bool
    refused: bool = False


class GenerationError(RuntimeError):
    """A request failed after billed attempts; carries their usage and last text."""

    def __init__(self, message: str, attempts: list[Usage], raw: str = ""):
        super().__init__(message)
        self.attempts = attempts
        self.raw = raw


def _status(error: Exception) -> int | None:
    """The HTTP status of an SDK error (OpenAI's ``code`` is a string, so ints only)."""
    for attribute in ("status_code", "code", "status"):
        value = getattr(error, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _retryable(error: Exception) -> bool:
    code = _status(error)
    if code is not None and (code in {408, 409, 429} or code >= 500):
        return True  # includes Anthropic's 529 overloaded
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
            if reply.refused:
                raise GenerationError("model declined the request", attempts, raw)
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


def strict_schema(schema: dict) -> dict:
    """A copy of ``schema`` that Claude and OpenAI strict modes accept.

    Every object gets ``additionalProperties: false`` and lists all its
    properties as required; numeric, length and item-count limits are dropped
    (the stage parsers validate them after the response).
    """
    if isinstance(schema, list):
        return [strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {
        key: strict_schema(value)
        for key, value in schema.items()
        if key not in UNSUPPORTED_SCHEMA_KEYS
    }
    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out.get("properties", {}))
    return out


@dataclass
class Settings:
    model: str
    media_resolution: str = "low"
    thinking_level: str | None = "low"
    max_output_tokens: int = 8192
    temperature: float = 1.0
    retries: int = 4


class GeminiBackend:
    """Gemini via google-genai; the only backend that takes ``--mode video``."""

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
        level = pricing.lookup(s.model).effort(s.thinking_level)
        thinking = types.ThinkingConfig(thinking_level=level.upper()) if level else None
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


def _require_frames(items: list, provider: str) -> None:
    if any(isinstance(item, Video) for item in items):
        raise ValueError(f"{provider} models take still frames; use --mode frames")


def _b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


class ClaudeBackend:
    """Claude via the Anthropic Messages API with JSON structured outputs.

    Current Claude models reject ``temperature`` and seeds, so samples vary
    through the prompt's style cards only. ``thinking_level`` maps to
    ``output_config.effort``; thinking itself stays at the model default.
    """

    provider = "anthropic"

    def __init__(self, settings: Settings, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.settings = settings

    @staticmethod
    def content(items: list) -> list[dict]:
        _require_frames(items, "Claude")
        blocks = []
        for item in items:
            if isinstance(item, Text):
                blocks.append({"type": "text", "text": item.text})
            elif isinstance(item, Image):
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": item.mime,
                            "data": _b64(item.data),
                        },
                    }
                )
            else:
                raise TypeError(f"Unknown request item {item!r}")
        return blocks

    def generate(
        self, items: list, schema: dict, seed: int | None
    ) -> tuple[dict, str, list[Usage]]:
        s = self.settings
        output_config: dict = {
            "format": {"type": "json_schema", "schema": strict_schema(schema)}
        }
        effort = pricing.lookup(s.model).effort(s.thinking_level)
        if effort:
            output_config["effort"] = effort
        messages = [{"role": "user", "content": self.content(items)}]

        def call(attempt: int) -> Reply:
            response = self.client.messages.create(
                model=s.model,
                max_tokens=s.max_output_tokens,
                messages=messages,
                output_config=output_config,
            )
            meta = response.usage
            details = getattr(meta, "output_tokens_details", None)
            cached = getattr(meta, "cache_read_input_tokens", None) or 0
            written = getattr(meta, "cache_creation_input_tokens", None) or 0
            usage = Usage(
                meta.input_tokens + cached + written,
                meta.output_tokens,
                getattr(details, "thinking_tokens", 0) or 0,
                cached,
            )
            text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            return Reply(
                text,
                usage,
                response.stop_reason == "max_tokens",
                response.stop_reason == "refusal",
            )

        return retrying(call, s.retries)


class OpenAIBackend:
    """OpenAI (GPT-6 Astra, Sol, Terra, Luna) via the Responses API.

    Uses strict JSON-schema output. Reasoning models reject ``temperature``, so
    samples vary through the prompt's style cards; ``thinking_level`` maps to
    ``reasoning.effort`` and ``media_resolution`` to the image ``detail``.
    """

    provider = "openai"

    def __init__(self, settings: Settings, client=None):
        if client is None:
            import openai

            client = openai.OpenAI()
        self.client = client
        self.settings = settings

    def content(self, items: list) -> list[dict]:
        _require_frames(items, "OpenAI")
        detail = OPENAI_DETAIL[self.settings.media_resolution]
        parts = []
        for item in items:
            if isinstance(item, Text):
                parts.append({"type": "input_text", "text": item.text})
            elif isinstance(item, Image):
                parts.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{item.mime};base64,{_b64(item.data)}",
                        "detail": detail,
                    }
                )
            else:
                raise TypeError(f"Unknown request item {item!r}")
        return parts

    def generate(
        self, items: list, schema: dict, seed: int | None
    ) -> tuple[dict, str, list[Usage]]:
        s = self.settings
        request: dict = {
            "model": s.model,
            "input": [{"role": "user", "content": self.content(items)}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "annotation",
                    "schema": strict_schema(schema),
                    "strict": True,
                }
            },
            "max_output_tokens": s.max_output_tokens,
            "store": False,
        }
        effort = pricing.lookup(s.model).effort(s.thinking_level)
        if effort:
            request["reasoning"] = {"effort": effort}

        def call(attempt: int) -> Reply:
            response = self.client.responses.create(**request)
            meta = getattr(response, "usage", None)
            usage = Usage()
            if meta is not None:
                cached = getattr(meta.input_tokens_details, "cached_tokens", 0) or 0
                reasoning = (
                    getattr(meta.output_tokens_details, "reasoning_tokens", 0) or 0
                )
                usage = Usage(meta.input_tokens, meta.output_tokens, reasoning, cached)
            details = getattr(response, "incomplete_details", None)
            truncated = getattr(details, "reason", None) == "max_output_tokens"
            refused = any(
                getattr(part, "type", None) == "refusal"
                for item in getattr(response, "output", None) or []
                for part in getattr(item, "content", None) or []
            )
            return Reply(response.output_text or "", usage, truncated, refused)

        return retrying(call, s.retries)


BACKENDS = {
    "gemini": GeminiBackend,
    "anthropic": ClaudeBackend,
    "openai": OpenAIBackend,
}


def make_backend(settings: Settings, client=None):
    """The backend for ``settings.model``'s provider (fails early on unknown models)."""
    provider = pricing.lookup(settings.model).provider
    return BACKENDS[provider](settings, client)
