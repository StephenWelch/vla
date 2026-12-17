"""Gemini prices and media token rules used by the cost estimator.

Prices are USD per million tokens on the paid Gemini Developer API tier. Thinking tokens bill as output. Image and video input bill at the
text rate. Check the pricing pages below before a large run and edit
``MODELS`` when a rate changes.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

PRICES_CHECKED = "2026-12-13"
PRICE_SOURCES = (
    "https://ai.google.dev/gemini-api/docs/pricing",
    "https://ai.google.dev/gemini-api/docs/generate-content/media-resolution",
    "https://ai.google.dev/gemini-api/docs/generate-content/video-understanding",
)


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


@dataclass(frozen=True)
class Model:
    id: str
    family: str  # media token rules: "gemini-3" (Gemini 3.x and 4) or "gemini-2.5"
    # (effective date, rate) in ascending order; the latest date <= today applies.
    schedule: tuple[tuple[str, Rate], ...]
    note: str = ""

    def rate(self, on: dt.date | None = None) -> Rate:
        on = on or today()
        current = None
        for start, rate in self.schedule:
            if dt.date.fromisoformat(start) <= on:
                current = rate
        if current is None:
            raise ValueError(f"No {self.id} price is effective on {on}")
        return current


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


def image_tokens(family: str, resolution: str) -> int:
    return IMAGE_TOKENS[family][resolution]


def today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def lookup(model_id: str) -> Model:
    try:
        return MODELS[model_id]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise KeyError(f"Unknown model {model_id!r}; known models: {known}") from None


def media_tokens(family: str, mode: str, resolution: str, frames: int) -> int:
    if mode == "video":
        return frames * VIDEO_FRAME_TOKENS[family][resolution]
    if mode == "frames":
        return frames * (image_tokens(family, resolution) + FRAME_LABEL_TOKENS)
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
