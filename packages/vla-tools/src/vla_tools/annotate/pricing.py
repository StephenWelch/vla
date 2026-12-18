"""Prices and media token rules for every supported annotator model.

Prices are USD per million tokens on each provider's standard paid API tier;
batch is the provider's batch rate. Thinking and reasoning tokens bill as
output. Image and video input bill at the text input rate. Check the pricing
pages below before a large run and edit ``MODELS`` when a rate changes.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

PRICES_CHECKED = "2026-12-18"
PRICE_SOURCES = (
    "https://ai.google.dev/gemini-api/docs/pricing",
    "https://ai.google.dev/gemini-api/docs/generate-content/media-resolution",
    "https://ai.google.dev/gemini-api/docs/generate-content/video-understanding",
    "https://platform.claude.com/docs/en/about-claude/pricing",
    "https://platform.claude.com/docs/en/build-with-claude/vision",
    "https://developers.openai.com/api/docs/pricing",
    "https://developers.openai.com/api/docs/guides/images-vision",
)

EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""Thinking levels from least to most; each provider supports a subset."""


@dataclass(frozen=True)
class Rate:
    input: float
    output: float
    batch_input: float
    batch_output: float
    # Prompts above this many tokens use the ``long_*`` rates when present.
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None
    long_batch_input: float | None = None
    long_batch_output: float | None = None

    def per_million(self, prompt_tokens: int, batch: bool) -> tuple[float, float]:
        long = (
            self.long_context_threshold is not None
            and prompt_tokens > self.long_context_threshold
        )
        if batch:
            if long:
                return self.long_batch_input, self.long_batch_output
            return self.batch_input, self.batch_output
        if long:
            return self.long_input, self.long_output
        return self.input, self.output


GEMINI_EFFORTS = ("minimal", "low", "medium", "high")
GEMINI_PRO_EFFORTS = ("low", "medium", "high")  # Gemini 3 Pro has no minimal
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")  # output_config.effort
# GPT-6 Astra reasoning.effort per its model page; assumed for Sol, Terra and Luna.
ASTRA_EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Model:
    id: str
    # Media token rules: "gemini-3" (Gemini 3.x and 4), "gemini-2.5", "claude"
    # (28 px patches) or "openai" (32 px patches x 1.2).
    family: str
    # (effective date, rate) in ascending order; the latest date <= today applies.
    schedule: tuple[tuple[str, Rate], ...]
    note: str = ""
    provider: str = "gemini"  # "gemini", "anthropic" or "openai"
    efforts: tuple[str, ...] = GEMINI_EFFORTS  # thinking levels this model accepts
    video: bool = True  # accepts mp4 input (``--mode video``)
    max_images: int | None = None  # images per request; None: byte limit only

    def effort(self, level: str | None) -> str | None:
        """The supported level nearest at or above ``level`` (None keeps the default)."""
        if level is None:
            return None
        if level not in EFFORT_ORDER:
            raise ValueError(
                f"Unknown thinking level {level!r}; use one of {EFFORT_ORDER}"
            )
        start = EFFORT_ORDER.index(level)
        for candidate in EFFORT_ORDER[start:]:
            if candidate in self.efforts:
                return candidate
        return self.efforts[-1]

    def rate(self, on: dt.date | None = None) -> Rate:
        on = on or today()
        current = None
        for start, rate in self.schedule:
            if dt.date.fromisoformat(start) <= on:
                current = rate
        if current is None:
            raise ValueError(f"No {self.id} price is effective on {on}")
        return current


def _claude(*rows: tuple[str, Rate, str]) -> tuple[Model, ...]:
    return tuple(
        Model(
            i,
            "claude",
            (("2000-01-01", r),),
            n,
            "anthropic",
            CLAUDE_EFFORTS,
            False,
            600,
        )
        for i, r, n in rows
    )


def _astra(*rows: tuple[str, Rate, str]) -> tuple[Model, ...]:
    return tuple(
        Model(
            i, "openai", (("2000-01-01", r),), n, "openai", ASTRA_EFFORTS, False, 1500
        )
        for i, r, n in rows
    )


_FLASH_INTRO = Rate(0.75, 3.75, 0.375, 1.875)
_FLASH_2027 = Rate(1.50, 7.50, 0.75, 3.75)

MODELS: dict[str, Model] = {
    model.id: model
    for model in (
        Model(
            "gemini-3.8-flash",
            "gemini-3",
            (("2000-01-01", _FLASH_INTRO), ("2027-01-01", _FLASH_2027)),
            "Introductory rate ends 2026-12-31; prices double on 2027-01-01.",
        ),
        Model(
            "gemini-3.6-flash",
            "gemini-3",
            (("2000-01-01", _FLASH_INTRO), ("2027-01-01", _FLASH_2027)),
            "Previous Flash generation; same schedule as 3.8 Flash.",
        ),
        Model(
            "gemini-3.5-flash-lite",
            "gemini-3",
            (("2000-01-01", Rate(0.30, 2.50, 0.15, 1.25)),),
        ),
        Model(
            "gemini-3.1-flash-lite",
            "gemini-3",
            (("2000-01-01", Rate(0.25, 1.50, 0.125, 0.75)),),
            "Reported shutdown 2027-05-07 (replacement: 3.5 Flash-Lite).",
        ),
        Model(
            "gemini-3.1-pro-preview",
            "gemini-3",
            (
                (
                    "2000-01-01",
                    Rate(2.00, 12.00, 1.00, 6.00, 200_000, 4.00, 18.00, 2.00, 9.00),
                ),
            ),
            efforts=GEMINI_PRO_EFFORTS,
        ),
        Model(
            "gemini-4-argon",
            "gemini-3",
            (
                ("2000-01-01", Rate(2.00, 10.00, 1.00, 5.00)),
                ("2026-12-01", Rate(4.00, 20.00, 2.00, 10.00)),
            ),
            "Reported to retire 2026-12-15 and reroute to gemini-4-carbon.",
        ),
        Model(
            "gemini-4-carbon",
            "gemini-3",
            (("2000-01-01", Rate(4.00, 20.00, 2.00, 10.00)),),
            "Third-party price listing only; verify on the Google pricing page.",
        ),
        Model(
            "gemini-4-hydrogen",
            "gemini-3",
            (("2000-01-01", Rate(1.50, 7.50, 0.75, 3.75)),),
            "Third-party price listing only; verify on the Google pricing page.",
        ),
        *_claude(
            ("claude-opus-5-5", Rate(4.00, 20.00, 2.00, 10.00), ""),
            ("claude-sonnet-5-5", Rate(2.00, 10.00, 1.00, 5.00), ""),
            (
                "claude-haiku-5-5",
                Rate(0.10, 0.50, 0.05, 0.25, 100_000, 0.50, 2.50, 0.25, 1.25),
                "Prompts above 100K tokens bill at $0.50 / $2.50.",
            ),
            ("claude-fable-5-2", Rate(8.00, 40.00, 4.00, 20.00), ""),
        ),
        *_astra(
            (
                "gpt-6.2-astra",
                Rate(8.00, 40.00, 4.00, 20.00, 272_000, 16.00, 60.00, 8.00, 30.00),
                "Prompts above 272K tokens bill at 2x input and 1.5x output.",
            ),
            (
                "gpt-6.3-astra",
                Rate(8.00, 40.00, 4.00, 20.00, 272_000, 16.00, 60.00, 8.00, 30.00),
                "Long-context rates assumed equal to 6.2 Astra.",
            ),
            ("gpt-6.2-sol", Rate(2.00, 10.00, 1.00, 5.00), ""),
            ("gpt-6.1-terra", Rate(1.00, 5.00, 0.50, 2.50), ""),
            ("gpt-6-luna", Rate(0.10, 0.50, 0.05, 0.25), ""),
        ),
    )
}

# Tokens per video frame and per still image, by media resolution.
# Gemini 3 and later: video LOW and MEDIUM both cost 70 tokens per frame.
VIDEO_FRAME_TOKENS = {
    "gemini-3": {"low": 70, "medium": 70, "high": 280, "unspecified": 70},
    "gemini-2.5": {"low": 64, "medium": 256, "high": 256, "unspecified": 256},
}
IMAGE_TOKENS = {
    "gemini-3": {"low": 280, "medium": 560, "high": 1120, "unspecified": 1120},
    "gemini-2.5": {"low": 64, "medium": 256, "high": 256, "unspecified": 256},
}
# Text label sent before each still frame in frames mode ("t=12.40s").
FRAME_LABEL_TOKENS = 8


# Claude 4.7 and later: ceil(w/28) * ceil(h/28), downscaled to fit 2576 px and 4784 tokens.
CLAUDE_PATCH, CLAUDE_MAX_EDGE, CLAUDE_MAX_TOKENS = 28, 2576, 4784
# OpenAI patch models: ceil(w/32) * ceil(h/32) x 1.2. "low" fits 512 x 512; other
# detail levels allow 2,500 patches.
OPENAI_PATCH, OPENAI_MULTIPLIER, OPENAI_LOW_EDGE, OPENAI_MAX_PATCHES = (
    32,
    1.2,
    512,
    2500,
)
DEFAULT_ASPECT = 4 / 3


def _patches(width: int, height: int, patch: int) -> int:
    return math.ceil(width / patch) * math.ceil(height / patch)


def _fit(
    width: int, height: int, patch: int, budget: int, edge: int
) -> tuple[int, int]:
    """Largest aspect-preserving size (never larger) within an edge and patch budget."""
    scale = min(1.0, edge / max(width, height))
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    while _patches(w, h, patch) > budget:
        scale *= 0.99
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
    return w, h


def image_tokens(
    family: str, resolution: str, size: tuple[int, int] | None = None
) -> int:
    """Input tokens for one still image of ``size`` (width, height) pixels.

    Gemini bills a fixed count per media resolution, so ``size`` only matters for
    Claude and OpenAI. Without a size, a 4:3 frame 256 pixels tall is assumed.
    """
    if family in IMAGE_TOKENS:
        return IMAGE_TOKENS[family][resolution]
    width, height = size or (round(256 * DEFAULT_ASPECT), 256)
    if family == "claude":
        w, h = _fit(width, height, CLAUDE_PATCH, CLAUDE_MAX_TOKENS, CLAUDE_MAX_EDGE)
        return _patches(w, h, CLAUDE_PATCH)
    if family == "openai":
        if resolution == "low":
            w, h = _fit(width, height, OPENAI_PATCH, 10**9, OPENAI_LOW_EDGE)
        else:
            w, h = _fit(width, height, OPENAI_PATCH, OPENAI_MAX_PATCHES, 10**9)
        return math.ceil(_patches(w, h, OPENAI_PATCH) * OPENAI_MULTIPLIER)
    raise ValueError(f"Unknown media family {family!r}")


def today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def lookup(model_id: str) -> Model:
    try:
        return MODELS[model_id]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise KeyError(f"Unknown model {model_id!r}; known models: {known}") from None


def media_tokens(
    family: str,
    mode: str,
    resolution: str,
    frames: int,
    size: tuple[int, int] | None = None,
) -> int:
    if mode == "video":
        if family not in VIDEO_FRAME_TOKENS:
            raise ValueError(f"{family} models take still frames; use --mode frames")
        return frames * VIDEO_FRAME_TOKENS[family][resolution]
    if mode == "frames":
        return frames * (image_tokens(family, resolution, size) + FRAME_LABEL_TOKENS)
    raise ValueError(f"Unknown input mode {mode!r}")


def request_cost(
    model_id: str,
    prompt_tokens: int,
    output_tokens: int,
    batch: bool = False,
    on: dt.date | None = None,
) -> float:
    rate = lookup(model_id).rate(on)
    input_rate, output_rate = rate.per_million(prompt_tokens, batch)
    return (prompt_tokens * input_rate + output_tokens * output_rate) / 1e6
