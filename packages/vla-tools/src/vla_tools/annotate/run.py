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

from vla_tools.annotate import backends, media, pricing, prompt
from vla_tools.annotate.dataset import Episode, load
from vla_tools.annotate.estimate import request_tokens, thinking_tokens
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
    """Gemini sampling temperature; Claude and OpenAI reasoning models take none."""
    workers: int = 4
    retries: int = 4
    overwrite: bool = False
    dry_run: bool = False
    """Build prompts and media and write request previews, without calling the model."""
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
        items = []
        for camera, data in clips.items():
            items += [
                backends.Text(f"Camera {camera}:"),
                backends.Video(data, config.sample_fps),
            ]
        return items, size
    stills = {
        c: media.frames(episode.videos[c], config.sample_fps, config.height)
        for c in cameras
    }
    size = sum(len(data) for frames in stills.values() for _, data in frames)
    items = []
    for camera, frames in stills.items():
        items.append(backends.Text(f"Camera {camera}:"))
        for seconds, data in frames:
            items += [backends.Text(f"t={seconds:.2f}s"), backends.Image(data)]
    return items, size


class EpisodeFailure(RuntimeError):
    """An episode failed; ``record`` keeps billed usage and the last response."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


def _estimate(
    config,
    episode: Episode,
    fps: float,
    cameras: list[str],
    subtasks,
    size: tuple[int, int] | None = None,
) -> tuple[int, int, int]:
    family = pricing.lookup(config.model).family
    thinking = thinking_tokens(config.model, config.thinking_level)
    return request_tokens(
        config,
        family,
        episode.task,
        subtasks,
        episode.length / fps,
        cameras,
        60,
        thinking,
        size,
    )


def _bill(record: dict, model: str, attempts: list[backends.Usage]) -> None:
    """Store per-attempt usage, the final attempt and the summed cost."""
    record["attempts"] = [asdict(usage) for usage in attempts]
    record["usage"] = asdict(attempts[-1]) if attempts else None
    record["cost_usd"] = sum(
        pricing.request_cost(model, usage.prompt_tokens, usage.output_tokens)
        for usage in attempts
    )


def settings(config) -> backends.Settings:
    return backends.Settings(
        config.model,
        config.media_resolution,
        config.thinking_level,
        config.max_output_tokens,
        config.temperature,
        config.retries,
    )


def annotate_episode(
    config, backend, episode, fps, cameras, catalog, size=None
) -> dict:
    subtasks, _, cards, text, schema = _request(config, episode, fps, cameras, catalog)
    est_prompt, est_output, frames = _estimate(
        config, episode, fps, cameras, subtasks, size
    )
    limit = pricing.lookup(config.model).max_images
    if limit is not None and config.mode == "frames" and frames > limit:
        raise ValueError(
            f"Episode {episode.index} needs {frames} images; {config.model} takes at "
            f"most {limit} per request. Lower --sample-fps or send fewer cameras"
        )
    parts, nbytes = _media(config, episode, cameras)
    if media.request_bytes(nbytes, text) > media.REQUEST_LIMIT_BYTES:
        raise ValueError(
            f"Episode {episode.index} media is {nbytes / 1e6:.1f} MB before base64 encoding; "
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
    try:
        response, raw, attempts = backend.generate(
            [*parts, backends.Text(text)], schema, config.seed + episode.index
        )
    except backends.GenerationError as error:
        _bill(record, config.model, error.attempts)
        record["raw_response"] = error.raw
        raise EpisodeFailure(str(error), record) from error
    _bill(record, config.model, attempts)
    record["raw_response"] = raw
    try:
        if not isinstance(response, dict):
            raise TypeError("response is not a JSON object")
        segments, warnings = normalize(
            response.get("segments") or [], subtasks, episode.length, fps
        )
    except Exception as error:
        raise EpisodeFailure(f"{type(error).__name__}: {error}", record) from error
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
    model = pricing.lookup(config.model)
    if config.mode == "video" and not model.video:
        raise SystemExit(
            f"{config.model} takes still frames, not video; pass --mode frames"
        )
    size = info.frame_size(cameras[0], config.height)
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
        p, o, _ = _estimate(
            config, episode, info.fps, cameras, catalog(episode.task), size
        )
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

    backend = (
        None if config.dry_run else backends.make_backend(settings(config), client)
    )
    summary = execute(
        config,
        pending,
        estimates,
        lambda episode: annotate_episode(
            config, backend, episode, info.fps, cameras, catalog, size
        ),
        lambda episode: _path(config, episode).name,
        key=lambda episode: episode.index,
    )
    summary["estimated_usd"] = estimate
    return summary


def execute(config, jobs, estimates, do, name, key) -> dict:
    """Run jobs on a thread pool under the --max-cost-usd budget.

    ``do(job)`` returns a record with ``cost_usd`` or raises ``EpisodeFailure``;
    results go to ``config.annotations / name(job)`` (``dry_run/`` previews in a
    dry run) and failures to ``failed_<name>`` with their billed usage.
    """
    config.annotations.mkdir(parents=True, exist_ok=True)
    preview = config.annotations / "dry_run" if config.dry_run else None
    if preview:
        preview.mkdir(exist_ok=True)
    lock = threading.Lock()
    budget = {"spent": 0.0, "reserved": 0.0}
    failures = {}

    def work(job) -> float:
        reserve = 0.0 if config.dry_run else estimates[key(job)]
        with lock:
            if budget["spent"] + budget["reserved"] + reserve > config.max_cost_usd:
                raise RuntimeError("budget reached; not submitted")
            budget["reserved"] += reserve
        cost = 0.0
        try:
            record = do(job)
            cost = record.get("run_cost_usd", record.get("cost_usd", 0.0))
        except EpisodeFailure as failure:
            cost = failure.record.get(
                "run_cost_usd", failure.record.get("cost_usd", 0.0)
            )
            _write_json(config.annotations / f"failed_{name(job)}", failure.record)
            raise
        finally:
            with lock:
                budget["reserved"] -= reserve
                budget["spent"] += cost
        target = (preview or config.annotations) / name(job)
        _write_json(target, record)
        if not preview:
            (config.annotations / f"failed_{name(job)}").unlink(missing_ok=True)
        return cost

    with ThreadPoolExecutor(max_workers=max(1, config.workers)) as pool:
        futures = {pool.submit(work, job): job for job in jobs}
        for future in as_completed(futures):
            label = key(futures[future])
            try:
                cost = future.result()
            except Exception as error:  # noqa: BLE001 - report and continue
                failures[label] = f"{type(error).__name__}: {error}"
                print(f"{label}: {failures[label]}")
                continue
            if config.dry_run:
                print(f"{label}: preview written")
            else:
                print(f"{label}: done (${cost:.4f}, total ${budget['spent']:.2f})")

    summary = {
        "dataset": str(config.dataset),
        "model": config.model,
        "requested": len(jobs),
        "failed": failures,
        "spent_usd": budget["spent"],
        "dry_run": config.dry_run,
        "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    stage = getattr(config, "stage_name", "run")
    file = f"{stage}_dry_run.json" if config.dry_run else f"{stage}.json"
    (config.annotations / file).write_text(json.dumps(summary, indent=2))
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
