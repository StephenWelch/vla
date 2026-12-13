"""Annotate LeRobot v3 episodes with subtask segments and reasoning traces via Gemini.

Each episode's result is a JSON file in ``--annotations``; reruns skip
finished episodes; a failed episode's billed usage and last response go to
``failed_episode_*.json``. ``vla-annotate-write`` turns these files into LeRobot
language columns. The run refuses to start when the estimated cost exceeds
``--max-cost-usd`` and stops submitting once measured spend reaches it.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

from vla_tools.annotate import gemini, media, pricing, prompt
from vla_tools.annotate.dataset import Episode, load
from vla_tools.annotate.estimate import THINKING_TOKENS, request_tokens
from vla_tools.annotate.options import RequestOptions
from vla_tools.annotate.segments import choose_traces, normalize
from vla_tools.annotate.subtasks import SubtaskCatalog
from vla_tools.config import parse_args


@dataclass
class AnnotateConfig(RequestOptions):
    """Annotate subtask segments and randomized reasoning traces with Gemini."""

    dataset: Path
    """LeRobot v3 dataset root."""
    subtasks: str
    """Subtask catalog: YAML/JSON mapping or module:attribute (mapping or callable)."""
    annotations: Path
    """Directory for per-episode annotation JSON."""
    episodes: list[int] | None = None
    """Episode indices to annotate. Default: all."""
    limit: int | None = None
    """Annotate at most this many of the selected episodes (for a sample)."""
    temperature: float = 1.0
    workers: int = 4
    retries: int = 4
    overwrite: bool = False
    dry_run: bool = False
    """Build prompts and media and write request previews, without calling Gemini."""
    max_cost_usd: float = 5.0
    """Refuse to start above this estimate; stop submitting once measured spend reaches it."""


def _path(config: AnnotateConfig, episode: Episode) -> Path:
    return config.annotations / f"episode_{episode.index:06d}.json"


def _request(
    config: AnnotateConfig, episode: Episode, fps: float, cameras: list[str], catalog
):
    subtasks = catalog(episode.task)
    duration = episode.length / fps
    cards = prompt.style_cards(config.seed, episode.index, config.style_cards)
    limit = prompt.max_segments(subtasks, config.extra_segments)
    text = prompt.build(
        episode.task,
        subtasks,
        duration,
        cameras,
        config.mode,
        cards,
        config.traces,
        limit,
    )
    schema = prompt.response_schema(
        len(subtasks), config.traces, [card.id for card in cards]
    )
    return subtasks, duration, cards, text, schema


def _media(
    config: AnnotateConfig, episode: Episode, cameras: list[str]
) -> tuple[list, int]:
    missing = [camera for camera in cameras if camera not in episode.videos]
    if missing:
        raise KeyError(f"Episode {episode.index} has no video for {missing}")
    if config.mode == "video":
        clips = {
            c: media.clip(episode.videos[c], config.sample_fps, config.height)
            for c in cameras
        }
        size = sum(len(data) for data in clips.values())
        return gemini.video_parts(clips, config.sample_fps), size
    stills = {
        c: media.frames(episode.videos[c], config.sample_fps, config.height)
        for c in cameras
    }
    size = sum(len(data) for items in stills.values() for _, data in items)
    return gemini.frame_parts(stills), size


class EpisodeFailure(RuntimeError):
    """An episode failed; ``record`` keeps billed usage and the last response."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


def _estimate(
    config, episode: Episode, fps: float, cameras: list[str], subtasks
) -> tuple[int, int, int]:
    family = pricing.lookup(config.model).family
    thinking = THINKING_TOKENS.get(config.thinking_level, THINKING_TOKENS[None])
    return request_tokens(
        config,
        family,
        episode.task,
        subtasks,
        episode.length / fps,
        cameras,
        60,
        thinking,
    )


def _bill(record: dict, model: str, attempts: list[gemini.Usage]) -> None:
    """Store per-attempt usage, the final attempt and the summed cost."""
    record["attempts"] = [asdict(usage) for usage in attempts]
    record["usage"] = asdict(attempts[-1]) if attempts else None
    record["cost_usd"] = sum(
        pricing.request_cost(model, usage.prompt_tokens, usage.output_tokens)
        for usage in attempts
    )


def annotate_episode(config, client, episode, fps, cameras, catalog) -> dict:
    subtasks, _, cards, text, schema = _request(config, episode, fps, cameras, catalog)
    est_prompt, est_output, frames = _estimate(config, episode, fps, cameras, subtasks)
    parts, size = _media(config, episode, cameras)
    if media.request_bytes(size, text) > media.REQUEST_LIMIT_BYTES:
        raise ValueError(
            f"Episode {episode.index} media is {size / 1e6:.1f} MB before base64 encoding; "
            "lower --height or --sample-fps"
        )
    options = {k: getattr(config, k) for k in RequestOptions.__dataclass_fields__}
    record = {
        "episode_index": episode.index,
        "task": episode.task,
        "subtasks": list(subtasks),
        "length": episode.length,
        "fps": fps,
        "cameras": cameras,
        "model": config.model,
        "options": options,
        "style_cards": [asdict(card) for card in cards],
        "estimate": {
            "prompt_tokens": est_prompt,
            "output_tokens": est_output,
            "frames": frames,
        },
        "media_bytes": size,
    }
    if config.dry_run:
        record["prompt"] = text
        return record
    generation = gemini.generation_config(
        schema,
        config.temperature,
        config.seed + episode.index,
        config.media_resolution,
        config.thinking_level,
        config.max_output_tokens,
    )
    try:
        response, raw, attempts = gemini.generate(
            client, config.model, [*parts, text], generation, config.retries
        )
    except gemini.GenerationError as error:
        _bill(record, config.model, error.attempts)
        record["raw_response"] = error.raw
        raise EpisodeFailure(str(error), record) from error
    _bill(record, config.model, attempts)
    record["raw_response"] = raw
    try:
        segments, warnings = normalize(
            response.get("segments", []), subtasks, episode.length, fps
        )
    except ValueError as error:
        raise EpisodeFailure(str(error), record) from error
    choose_traces(segments, config.seed, episode.index)
    record["segments"] = [segment.to_dict() for segment in segments]
    record["warnings"] = warnings
    record["created"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return record


def _write_json(target: Path, record: dict) -> None:
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    temporary.replace(target)


def run(config: AnnotateConfig, client=None) -> dict:
    info = load(config.dataset)
    catalog = SubtaskCatalog.load(config.subtasks)
    cameras = config.cameras or list(info.cameras[:1])
    if not cameras:
        raise ValueError("Dataset has no video features")
    unknown = sorted(set(cameras) - set(info.cameras))
    if unknown:
        raise KeyError(f"Unknown cameras {unknown}; dataset has {list(info.cameras)}")
    indices = (
        list(dict.fromkeys(config.episodes)) if config.episodes is not None else None
    )
    selected = info.select(indices)
    for episode in selected:
        catalog(episode.task)  # fail before any request if a task has no subtask list
    pending = [e for e in selected if config.overwrite or not _path(config, e).exists()]
    pending = pending[: config.limit]

    estimates = {}
    for episode in pending:
        p, o, _ = _estimate(config, episode, info.fps, cameras, catalog(episode.task))
        estimates[episode.index] = pricing.request_cost(config.model, p, o)
    estimate = sum(estimates.values())
    print(
        f"{len(pending)} episodes to annotate with {config.model}; estimated ${estimate:.2f}"
    )
    if not config.dry_run and estimate > config.max_cost_usd:
        raise SystemExit(
            f"Estimated ${estimate:.2f} exceeds --max-cost-usd {config.max_cost_usd:g}; "
            "raise it to proceed."
        )

    config.annotations.mkdir(parents=True, exist_ok=True)
    preview = config.annotations / "dry_run" if config.dry_run else None
    if preview:
        preview.mkdir(exist_ok=True)
    if client is None and not config.dry_run:
        from google import genai

        client = genai.Client()

    lock = threading.Lock()
    budget = {"spent": 0.0, "reserved": 0.0}
    failures = {}

    def work(episode: Episode) -> float:
        reserve = 0.0 if config.dry_run else estimates[episode.index]
        with lock:
            if budget["spent"] + budget["reserved"] + reserve > config.max_cost_usd:
                raise RuntimeError("budget reached; not submitted")
            budget["reserved"] += reserve
        cost = 0.0
        try:
            record = annotate_episode(
                config, client, episode, info.fps, cameras, catalog
            )
            cost = record.get("cost_usd", 0.0)
        except EpisodeFailure as failure:
            cost = failure.record.get("cost_usd", 0.0)
            _write_json(
                config.annotations / f"failed_{_path(config, episode).name}",
                failure.record,
            )
            raise
        finally:
            with lock:
                budget["reserved"] -= reserve
                budget["spent"] += cost
        target = (
            preview / _path(config, episode).name if preview else _path(config, episode)
        )
        _write_json(target, record)
        if not preview:
            (config.annotations / f"failed_{target.name}").unlink(missing_ok=True)
        return cost

    with ThreadPoolExecutor(max_workers=max(1, config.workers)) as pool:
        futures = {pool.submit(work, episode): episode for episode in pending}
        for future in as_completed(futures):
            episode = futures[future]
            try:
                cost = future.result()
            except Exception as error:  # noqa: BLE001 - report and continue
                failures[episode.index] = f"{type(error).__name__}: {error}"
                print(f"episode {episode.index}: {failures[episode.index]}")
                continue
            if config.dry_run:
                print(f"episode {episode.index}: preview written")
            else:
                print(
                    f"episode {episode.index}: done (${cost:.4f}, total ${budget['spent']:.2f})"
                )

    summary = {
        "dataset": str(config.dataset),
        "model": config.model,
        "requested": len(pending),
        "failed": failures,
        "estimated_usd": estimate,
        "spent_usd": budget["spent"],
        "dry_run": config.dry_run,
        "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    name = "dry_run.json" if config.dry_run else "run.json"
    (config.annotations / name).write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> None:
    summary = run(parse_args(AnnotateConfig, argv))
    print(json.dumps({k: v for k, v in summary.items() if k != "failed"}, indent=2))
    if summary["failed"]:
        raise SystemExit(
            f"{len(summary['failed'])} episode(s) failed; rerun to retry them"
        )


if __name__ == "__main__":
    main()
