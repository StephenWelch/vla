"""Estimate Gemini tokens and cost for annotating a LeRobot v3 dataset.

Media tokens follow Google's published per-frame counts; prompt text is
measured from the real prompt; output and thinking tokens are assumptions you
can override or calibrate from a small paid sample (``--calibrate`` reads the
usage recorded by ``vla-annotate``).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vla_tools.annotate import pricing, prompt
from vla_tools.annotate.media import sampled_frames
from vla_tools.annotate.options import RequestOptions
from vla_tools.annotate.pricing import today as _today
from vla_tools.config import parse_args

THINKING_TOKENS = {None: 1024, "minimal": 0, "low": 512, "medium": 2048, "high": 6144}
"""Assumed thinking tokens per request; calibrate on a sample for real numbers."""
SEGMENT_JSON_TOKENS = 25
TRACE_JSON_TOKENS = 12
CAMERA_LABEL_TOKENS = 6


@dataclass
class EstimateConfig(RequestOptions):
    """Estimate tokens and USD cost of Gemini annotation for a dataset."""

    dataset: Path | None = None
    """LeRobot v3 root. Without it, describe the dataset with the flags below."""
    subtasks: str | None = None
    """Subtask catalog (YAML/JSON or module:attribute) to size prompts and outputs."""
    episodes: int | None = None
    """Episode count (or a cap when --dataset is given)."""
    episode_seconds: float = 20.0
    """Mean episode duration, used without --dataset."""
    camera_count: int = 1
    """Cameras sent per episode, used without --dataset or --cameras."""
    subtask_count: int = 4
    """Subtasks per task, used without --subtasks."""
    models: list[str] | None = None
    """Models to price. Default: every model in the price table."""
    tokens_per_trace: int = 60
    """Assumed tokens per reasoning trace text."""
    thinking_tokens: int | None = None
    """Thinking tokens per request. Default depends on --thinking-level."""
    calibrate: Path | None = None
    """Annotation directory from a sample run; scales estimates to measured usage."""
    date: str | None = None
    """Price date (YYYY-MM-DD). Default: today."""
    json_output: Path | None = None


@dataclass
class Totals:
    episodes: int = 0
    frames_sent: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)


def request_tokens(
    options: RequestOptions,
    family: str,
    task: str,
    subtasks: tuple[str, ...],
    duration: float,
    cameras: list[str],
    tokens_per_trace: int,
    thinking_tokens: int,
) -> tuple[int, int, int]:
    """Return (prompt tokens, output tokens incl. thinking, frames sent) for one episode."""
    limit = prompt.max_segments(subtasks, options.extra_segments)
    cards = prompt.style_cards(options.seed, 0, options.style_cards)
    text = prompt.build(
        task, subtasks, duration, cameras, options.mode, cards, options.traces, limit
    )
    schema = json.dumps(
        prompt.response_schema(len(subtasks), options.traces, [c.id for c in cards])
    )
    frames = sampled_frames(duration, options.sample_fps)
    media = pricing.media_tokens(family, options.mode, options.media_resolution, frames)
    prompt_tokens = (len(text) + len(schema)) // 4 + len(cameras) * (
        CAMERA_LABEL_TOKENS + media
    )
    per_segment = SEGMENT_JSON_TOKENS + options.traces * (
        TRACE_JSON_TOKENS + tokens_per_trace
    )
    output_tokens = len(subtasks) * per_segment + thinking_tokens
    return prompt_tokens, output_tokens, frames * len(cameras)


def calibration(directory: Path) -> tuple[float, float]:
    """Mean measured/estimated ratios for prompt and output tokens."""
    ratios = []
    for path in sorted(Path(directory).glob("episode_*.json")):
        record = json.loads(path.read_text())
        usage, estimate = record.get("usage"), record.get("estimate")
        if (
            usage
            and estimate
            and estimate["prompt_tokens"]
            and estimate["output_tokens"]
        ):
            ratios.append(
                (
                    usage["prompt_tokens"] / estimate["prompt_tokens"],
                    usage["output_tokens"] / estimate["output_tokens"],
                )
            )
    if not ratios:
        raise ValueError(f"No annotated episodes with usage under {directory}")
    return (
        sum(r[0] for r in ratios) / len(ratios),
        sum(r[1] for r in ratios) / len(ratios),
    )


def estimate(config: EstimateConfig) -> Totals:
    from vla_tools.annotate.subtasks import SubtaskCatalog

    catalog = SubtaskCatalog.load(config.subtasks) if config.subtasks else None
    generic = tuple(
        f"step {index + 1} of the task" for index in range(config.subtask_count)
    )
    on = dt.date.fromisoformat(config.date) if config.date else _today()
    thinking = (
        config.thinking_tokens
        if config.thinking_tokens is not None
        else THINKING_TOKENS.get(config.thinking_level, THINKING_TOKENS[None])
    )
    prompt_scale, output_scale = (
        calibration(config.calibrate) if config.calibrate else (1.0, 1.0)
    )

    if config.dataset:
        from vla_tools.annotate.dataset import load

        info = load(config.dataset)
        cameras = config.cameras or list(info.cameras[:1])
        episodes = [
            (episode.task, episode.length / info.fps)
            for episode in info.episodes[: config.episodes]
        ]
    else:
        cameras = config.cameras or [f"camera_{i}" for i in range(config.camera_count)]
        episodes = [("the task", config.episode_seconds)] * (config.episodes or 1)

    models = config.models or list(pricing.MODELS)
    totals = Totals(episodes=len(episodes))
    for model_id in models:
        totals.by_model[model_id] = {"standard_usd": 0.0, "batch_usd": 0.0}
    for task, duration in episodes:
        subtasks = catalog(task) if catalog else generic
        by_family: dict[str, tuple[int, int, int]] = {}
        for model_id in models:
            family = pricing.lookup(model_id).family
            if family not in by_family:
                prompt_tokens, output_tokens, frames = request_tokens(
                    config,
                    family,
                    task,
                    subtasks,
                    duration,
                    cameras,
                    config.tokens_per_trace,
                    thinking,
                )
                by_family[family] = (
                    round(prompt_tokens * prompt_scale),
                    round(output_tokens * output_scale),
                    frames,
                )
            prompt_tokens, output_tokens, _ = by_family[family]
            cost = totals.by_model[model_id]
            cost["standard_usd"] += pricing.request_cost(
                model_id, prompt_tokens, output_tokens, False, on
            )
            cost["batch_usd"] += pricing.request_cost(
                model_id, prompt_tokens, output_tokens, True, on
            )
        prompt_tokens, output_tokens, frames = by_family.get("gemini-3") or next(
            iter(by_family.values())
        )
        totals.frames_sent += frames
        totals.prompt_tokens += prompt_tokens
        totals.output_tokens += output_tokens
    return totals


def report(config: EstimateConfig, totals: Totals) -> str:
    on = config.date or _today().isoformat()
    lines = [
        (
            f"{totals.episodes} episodes, {totals.frames_sent} frames sent "
            f"({config.mode}, {config.sample_fps:g} fps, {config.media_resolution} resolution)"
        ),
        f"Tokens (Gemini 3 rules): {totals.prompt_tokens:,} input, {totals.output_tokens:,} output incl. thinking",
        f"Prices as of {on} (table checked {pricing.PRICES_CHECKED}):",
        f"{'model':<26}{'standard':>12}{'batch':>12}  note",
    ]
    for model_id, cost in totals.by_model.items():
        note = pricing.lookup(model_id).note
        lines.append(
            f"{model_id:<26}{'$' + format(cost['standard_usd'], ',.2f'):>12}"
            f"{'$' + format(cost['batch_usd'], ',.2f'):>12}  {note}"
        )
    lines.append(
        "vla-annotate sends standard requests; batch is the Batch API rate for comparison."
    )
    return "\n".join(lines)


def main(argv=None) -> None:
    config = parse_args(EstimateConfig, argv)
    totals = estimate(config)
    print(report(config, totals))
    if config.json_output:
        config.json_output.write_text(json.dumps(asdict(totals), indent=2))


if __name__ == "__main__":
    main()
