"""Estimate Gemini tokens and cost for annotating a LeRobot v3 dataset.

Media tokens follow Google's published per-frame counts; prompt text is
measured from the real prompt; output and thinking tokens are assumptions you
can override or calibrate from a small paid sample (``--calibrate`` reads the
usage recorded by ``vla-annotate``).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from vla_tools.annotate import pricing, prompt
from vla_tools.annotate.history import HistoryOptions, Window
from vla_tools.annotate.media import sampled_frames
from vla_tools.annotate.options import RequestOptions
from vla_tools.annotate.pricing import today as _today
from vla_tools.config import parse_args

THINKING_TOKENS = {None: 1024, "minimal": 0, "low": 512, "medium": 2048, "high": 6144}
"""Assumed thinking tokens per request; calibrate on a sample for real numbers."""
SEGMENT_JSON_TOKENS = 25
TRACE_JSON_TOKENS = 12
CAMERA_LABEL_TOKENS = 6
MEMORY_TOKENS = 50


@dataclass
class EstimateConfig(RequestOptions, HistoryOptions):
    """Estimate tokens and USD cost of annotation for a dataset, per model and stage."""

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
    stages: list[Literal["segment", "reason"]] = field(
        default_factory=lambda: ["segment", "reason"]
    )
    """segment: vla-annotate (one request per episode). reason: vla-annotate-reason (one per decision point)."""
    reason_traces: int = 4
    """Traces per decision point in the reason stage."""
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
    requests: dict[str, int] = field(default_factory=dict)
    images: dict[str, int] = field(default_factory=dict)
    prompt_tokens: dict[str, int] = field(default_factory=dict)
    output_tokens: dict[str, int] = field(default_factory=dict)
    # model -> stage -> {"standard_usd", "batch_usd"}
    by_model: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)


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


def reason_tokens(
    options,
    family: str,
    subtasks,
    cameras: list[str],
    history_cameras: list[str],
    window: Window,
    thinking_tokens: int,
    tokens_per_trace: int = 60,
    traces: int | None = None,
) -> tuple[int, int]:
    """Return (prompt tokens, output tokens incl. thinking) for one decision point."""
    traces = traces or options.traces
    subtasks = tuple(subtasks)
    cards = prompt.style_cards(options.seed, 0, options.style_cards)
    ids = [c.id for c in cards]
    text = prompt.reason_instructions(
        "the task", subtasks, cameras, history_cameras, 1.0, cards, traces
    )
    text += prompt.reason_target(subtasks, 0, ids[:traces])
    schema = json.dumps(prompt.reason_schema(len(subtasks), traces, ids))
    images = sum(window.frames if c in history_cameras else 1 for c in cameras)
    per_image = pricing.media_tokens(family, "frames", options.media_resolution, 1)
    prompt_tokens = (
        (len(text) + len(schema)) // 4
        + len(cameras) * CAMERA_LABEL_TOKENS
        + images * per_image
    )
    output_tokens = (
        MEMORY_TOKENS
        + traces * (TRACE_JSON_TOKENS + tokens_per_trace)
        + thinking_tokens
    )
    return prompt_tokens, output_tokens


def decision_count(duration: float, subtask_count: int, every_s: float) -> int:
    """Approximate decision points per episode: segment starts plus periodic points."""
    if every_s <= 0:
        return subtask_count
    return math.ceil(duration / every_s) + subtask_count // 2


def calibration(directory: Path) -> tuple[float, float]:
    """Mean measured/estimated token ratios over sampled requests.

    Reads stage-1 records (``episode_*.json``) or, for a ``reasoning``
    directory, each decision point's final-attempt usage and estimate.
    """
    ratios = []
    for path in sorted(Path(directory).glob("episode_*.json")):
        record = json.loads(path.read_text())
        pairs = [(p.get("usage"), p.get("estimate")) for p in record.get("points", [])]
        if not pairs:
            pairs = [(record.get("usage"), record.get("estimate"))]
        for usage, estimate in pairs:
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
        raise ValueError(f"No annotated requests with usage under {directory}")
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
    scale = {stage: (1.0, 1.0) for stage in config.stages}
    if config.calibrate:
        if "segment" in scale and any(Path(config.calibrate).glob("episode_*.json")):
            scale["segment"] = calibration(config.calibrate)
        reasoning = Path(config.calibrate) / "reasoning"
        if "reason" in scale and any(reasoning.glob("episode_*.json")):
            scale["reason"] = calibration(reasoning)

    fps = 10.0
    if config.dataset:
        from vla_tools.annotate.dataset import load

        info = load(config.dataset)
        fps = info.fps
        cameras = config.cameras or list(info.cameras[:1])
        episodes = [
            (e.task, e.length / info.fps) for e in info.episodes[: config.episodes]
        ]
    else:
        cameras = config.cameras or [f"camera_{i}" for i in range(config.camera_count)]
        episodes = [("the task", config.episode_seconds)] * (config.episodes or 1)
    history_cameras = (
        config.history_cameras if config.history_cameras is not None else cameras
    )
    window = Window.from_options(config, fps)
    reasoning = _Traces(config, config.reason_traces)

    models = config.models or list(pricing.MODELS)
    totals = Totals(episodes=len(episodes))
    for stage in config.stages:
        for key in ("requests", "images", "prompt_tokens", "output_tokens"):
            getattr(totals, key)[stage] = 0
    for model_id in models:
        totals.by_model[model_id] = {
            stage: {"standard_usd": 0.0, "batch_usd": 0.0} for stage in config.stages
        }

    for task, duration in episodes:
        subtasks = catalog(task) if catalog else generic
        for stage in config.stages:
            per_family: dict[str, tuple[int, int, int, int]] = {}
            for model_id in models:
                family = pricing.lookup(model_id).family
                cost = totals.by_model[model_id][stage]
                if family not in per_family:
                    if stage == "segment":
                        p, o, images = request_tokens(
                            config,
                            family,
                            task,
                            subtasks,
                            duration,
                            cameras,
                            config.tokens_per_trace,
                            thinking,
                        )
                        requests = 1
                    else:
                        requests = decision_count(
                            duration, len(subtasks), config.decision_every_s
                        )
                        p, o = reason_tokens(
                            reasoning,
                            family,
                            subtasks,
                            cameras,
                            history_cameras,
                            window,
                            thinking,
                            config.tokens_per_trace,
                            config.reason_traces,
                        )
                        images = requests * sum(
                            window.frames if c in history_cameras else 1
                            for c in cameras
                        )
                    ps, os_ = scale[stage]
                    per_family[family] = (
                        round(p * ps),
                        round(o * os_),
                        images,
                        requests,
                    )
                p, o, _, requests = per_family[family]
                cost["standard_usd"] += requests * pricing.request_cost(
                    model_id, p, o, False, on
                )
                cost["batch_usd"] += requests * pricing.request_cost(
                    model_id, p, o, True, on
                )
            if per_family:
                p, o, images, requests = per_family.get("gemini-3") or next(
                    iter(per_family.values())
                )
                totals.requests[stage] += requests
                totals.images[stage] += images
                totals.prompt_tokens[stage] += p * requests
                totals.output_tokens[stage] += o * requests
    return totals


class _Traces:
    """Request options with a different trace count."""

    def __init__(self, config, traces: int):
        self.__dict__.update(vars(config))
        self.traces = traces


def report(config: EstimateConfig, totals: Totals) -> str:
    on = config.date or _today().isoformat()
    lines = [f"{totals.episodes} episodes; token counts use Gemini 3 media rules"]
    for stage in config.stages:
        lines.append(
            f"  {stage}: {totals.requests[stage]:,} requests, {totals.images[stage]:,} frames, "
            f"{totals.prompt_tokens[stage]:,} input and {totals.output_tokens[stage]:,} output tokens"
        )
    lines.append(
        f"Prices as of {on} (table checked {pricing.PRICES_CHECKED}), standard / batch USD:"
    )
    header = "".join(f"{stage:>22}" for stage in config.stages)
    lines.append(f"{'model':<24}{header}{'total':>22}  note")
    for model_id, stages in totals.by_model.items():
        cells, standard, batch = [], 0.0, 0.0
        for stage in config.stages:
            cost = stages[stage]
            standard += cost["standard_usd"]
            batch += cost["batch_usd"]
            cells.append(
                f"{_money(cost['standard_usd']) + ' / ' + _money(cost['batch_usd']):>22}"
            )
        total = f"{_money(standard) + ' / ' + _money(batch):>22}"
        lines.append(
            f"{model_id:<24}{''.join(cells)}{total}  {pricing.lookup(model_id).note}"
        )
    lines.append(
        "The annotators send standard requests; batch is the Batch API rate for comparison."
    )
    return "\n".join(lines)


def _money(value: float) -> str:
    return "$" + format(value, ",.2f")


def main(argv=None) -> None:
    config = parse_args(EstimateConfig, argv)
    totals = estimate(config)
    print(report(config, totals))
    if config.json_output:
        config.json_output.write_text(json.dumps(asdict(totals), indent=2))


if __name__ == "__main__":
    main()
