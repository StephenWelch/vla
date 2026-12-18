"""Stage 2: reasoning traces at decision points, from the policy's own observation window.

Stage 1 (``vla-annotate``) segments each episode from the whole video. This
stage visits decision points (each segment start, plus every
``--decision-every-s`` inside a segment) and sends the annotator only the
frames the policy will see there: ``--history-frames`` observations
``--history-stride-s`` apart from ``--history-cameras`` plus the current frame
from the other cameras, decoded at the exact timestamps LeRobot loads. Given
the next subtask from stage 1, the annotator writes a progress memory and
``--traces`` reasoning traces in randomized styles, and says whether the
frames alone make that subtask the clear next step.

One request per decision point; one JSON file per episode in
``--annotations/reasoning``. Reruns only request missing points.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vla_tools.annotate import backends, media, pricing, prompt
from vla_tools.annotate.dataset import Episode, load
from vla_tools.annotate.estimate import reason_tokens, thinking_tokens
from vla_tools.annotate.history import (
    HistoryOptions,
    Window,
    decision_points,
    offset_label,
)
from vla_tools.annotate.options import RequestOptions
from vla_tools.annotate.run import EpisodeFailure, execute, settings
from vla_tools.config import parse_args

STAGE = "reasoning"


@dataclass(kw_only=True)
class ReasonConfig(RequestOptions, HistoryOptions):
    """Write reasoning traces at decision points from the policy's observation window."""

    dataset: Path
    """LeRobot v3 dataset root."""
    annotations: Path
    """Directory written by vla-annotate; results go to its reasoning/ subdirectory."""
    episodes: list[int] | None = None
    limit: int | None = None
    temperature: float = 1.0
    """Gemini sampling temperature; Claude and OpenAI reasoning models take none."""
    workers: int = 4
    retries: int = 4
    overwrite: bool = False
    dry_run: bool = False
    max_cost_usd: float = 5.0
    traces: int = 4
    """Reasoning traces per decision point, each in a different random style."""
    mode: str = "frames"
    """Fixed: decision points always send still frames."""

    def __post_init__(self):
        if self.mode != "frames":
            raise ValueError(
                "vla-annotate-reason sends still frames; leave --mode at frames"
            )
        self.stage_name = STAGE


class _Directory:
    """Adapter so the shared executor writes into annotations/reasoning."""

    def __init__(self, config: ReasonConfig):
        self.__dict__.update(vars(config))
        self.annotations = config.annotations / STAGE


def _name(episode: Episode) -> str:
    return f"episode_{episode.index:06d}.json"


def _segments(config: ReasonConfig, episode: Episode) -> dict:
    path = config.annotations / _name(episode)
    if not path.exists():
        raise FileNotFoundError(
            f"Episode {episode.index} has no stage-1 annotation at {path}"
        )
    record = json.loads(path.read_text())
    if record["length"] != episode.length:
        raise ValueError(f"Episode {episode.index} length changed since stage 1")
    return record


def _cameras(config: ReasonConfig, info) -> tuple[list[str], list[str]]:
    cameras = config.cameras or list(info.cameras[:1])
    history = config.history_cameras if config.history_cameras is not None else cameras
    unknown = sorted((set(cameras) | set(history)) - set(info.cameras))
    if unknown:
        raise KeyError(f"Unknown cameras {unknown}; dataset has {list(info.cameras)}")
    if set(history) - set(cameras):
        raise ValueError("--history-cameras must be a subset of --cameras")
    return cameras, [c for c in cameras if c in history]


def _points(config: ReasonConfig, segments: dict, fps: float) -> list[tuple[int, int]]:
    return decision_points(segments["segments"], fps, config.decision_every_s)


def annotate_points(
    config, backend, episode, fps, cameras, history_cameras, size=None
) -> dict:
    stage1 = _segments(config, episode)
    subtasks = tuple(stage1["subtasks"])
    segments = stage1["segments"]
    window = Window.from_options(config, fps)
    cards = prompt.style_cards(config.seed + 7919, episode.index, config.style_cards)
    ids = [card.id for card in cards]
    instructions = prompt.reason_instructions(
        episode.task,
        subtasks,
        cameras,
        history_cameras,
        (window.frames - 1) * window.stride / fps,
        cards,
        config.traces,
    )
    schema = prompt.reason_schema(len(subtasks), config.traces, ids)
    target = Path(config.annotations) / STAGE / _name(episode)
    previous = (
        json.loads(target.read_text())
        if target.exists() and not config.overwrite
        else {}
    )
    source = fingerprint(stage1, window.to_dict(fps), cameras, history_cameras)
    done = _done(previous, source)

    points = _points(config, stage1, fps)
    family = pricing.lookup(config.model).family
    thinking = thinking_tokens(config.model, config.thinking_level)
    est_prompt, est_output = reason_tokens(
        config, family, subtasks, cameras, history_cameras, window, thinking, size=size
    )
    needed: dict[str, set[int]] = {c: set() for c in cameras}
    for frame, _ in points:
        if frame in done:
            continue
        for camera in cameras:
            needed[camera].update(
                window.indices(frame) if camera in history_cameras else [frame]
            )
    missing = [c for c in needed if needed[c] and c not in episode.videos]
    if missing:
        raise KeyError(f"Episode {episode.index} has no video for {missing}")
    images = {
        camera: media.frames_at(
            episode.videos[camera], fps, sorted(frames), config.height
        )
        for camera, frames in needed.items()
        if frames
    }

    record = {
        "episode_index": episode.index,
        "task": episode.task,
        "subtasks": list(subtasks),
        "length": episode.length,
        "fps": fps,
        "cameras": cameras,
        "history_cameras": history_cameras,
        "window": window.to_dict(fps),
        "model": config.model,
        "options": {k: getattr(config, k) for k in RequestOptions.__dataclass_fields__},
        "style_cards": [asdict(card) for card in cards],
        "source": source,
        "points": [],
        "attempts": list(previous.get("attempts", [])),
        "cost_usd": float(previous.get("cost_usd", 0.0)),
        "run_cost_usd": 0.0,
    }
    errors = []
    for number, (frame, position) in enumerate(points):
        if frame in done:
            record["points"].append(done[frame])
            continue
        subtask = int(segments[position]["subtask_index"])
        assigned = [
            ids[(number * config.traces + j) % len(ids)] for j in range(config.traces)
        ]
        items: list = [backends.Text(instructions)]
        size = 0
        for camera in cameras:
            indices = window.indices(frame) if camera in history_cameras else [frame]
            deltas = window.delta_indices() if camera in history_cameras else [0]
            items.append(backends.Text(f"Camera {camera}:"))
            for index, delta in zip(indices, deltas, strict=True):
                data = images[camera][index]
                size += len(data)
                items += [backends.Text(offset_label(delta, fps)), backends.Image(data)]
        dynamic = prompt.reason_target(subtasks, subtask, assigned)
        items.append(backends.Text(dynamic))
        point = {
            "frame": frame,
            "timestamp_s": frame / fps,
            "segment": position,
            "subtask_index": subtask,
            "subtask": subtasks[subtask],
            "boundary": frame == segments[position]["start_frame"],
            "observed_frames": {
                camera: (
                    window.indices(frame) if camera in history_cameras else [frame]
                )
                for camera in cameras
            },
            "styles": assigned,
            "media_bytes": size,
            "estimate": {"prompt_tokens": est_prompt, "output_tokens": est_output},
        }
        if (
            media.request_bytes(size, instructions + dynamic)
            > media.REQUEST_LIMIT_BYTES
        ):
            point["error"] = "request too large; lower --height"
            errors.append(frame)
            record["points"].append(point)
            continue
        if config.dry_run:
            point["prompt"] = instructions + "\n\n" + dynamic
            record["points"].append(point)
            continue
        try:
            response, raw, attempts = backend.generate(
                items, schema, config.seed + episode.index * 100_003 + frame
            )
        except backends.GenerationError as error:
            attempts, raw, response = error.attempts, error.raw, None
            point["error"] = str(error)
        _bill(record, config.model, attempts)
        point["usage"] = asdict(attempts[-1]) if attempts else None
        point["raw_response"] = raw
        if response is not None:
            try:
                point.update(_parse(response, assigned, len(subtasks)))
            except Exception as error:  # noqa: BLE001 - a billed response of the wrong shape
                point["error"] = f"unusable response: {type(error).__name__}: {error}"
        if "traces" not in point:
            errors.append(frame)
        record["points"].append(point)
    record["created"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    if errors:
        # Keep finished points so a rerun only requests the failed ones.
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        temporary.replace(target)
        raise EpisodeFailure(
            f"{len(errors)} decision point(s) failed: {errors[:5]}", record
        )
    return record


def _bill(record: dict, model: str, attempts: list[backends.Usage]) -> None:
    for usage in attempts:
        record["attempts"].append(asdict(usage))
        cost = pricing.request_cost(model, usage.prompt_tokens, usage.output_tokens)
        record["cost_usd"] += cost
        record["run_cost_usd"] += cost


def fingerprint(
    stage1: dict, window: dict, cameras: list[str], history_cameras: list[str]
) -> str:
    """Identify the stage-1 segments and observation window that reasoning was written for."""
    import hashlib

    segments = [
        (s["subtask_index"], s["start_frame"], s["end_frame"])
        for s in stage1["segments"]
    ]
    key = [stage1["subtasks"], segments, window, cameras, history_cameras]
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _done(previous: dict, source: str) -> dict[int, dict]:
    """Finished points of an earlier run, if it used the same segments and window."""
    if previous.get("source") != source:
        return {}
    return {p["frame"]: p for p in previous.get("points", []) if "traces" in p}


def _parse(response: dict, assigned: list[str], subtask_count: int) -> dict:
    if not isinstance(response, dict):
        return {"error": "response is not a JSON object"}
    traces = [
        {"style": str(t.get("style", "")), "text": str(t.get("text", "")).strip()}
        for t in response.get("traces") or []
        if isinstance(t, dict) and str(t.get("text", "")).strip()
    ][: len(assigned)]
    if not traces:
        return {"error": "no usable traces"}
    inferable = response.get("inferable")
    visible = response.get("visible_subtask")
    return {
        "memory": str(response.get("memory", "")).strip(),
        "traces": traces,
        "inferable": inferable if inferable in prompt.INFERABLE else None,
        "visible_subtask": int(visible) - 1
        if isinstance(visible, int) and 0 < visible <= subtask_count
        else None,
    }


def run(config: ReasonConfig, client=None) -> dict:
    info = load(config.dataset)
    cameras, history_cameras = _cameras(config, info)
    size = info.frame_size(cameras[0], config.height)
    window = Window.from_options(config, info.fps)
    indices = (
        list(dict.fromkeys(config.episodes)) if config.episodes is not None else None
    )
    selected = info.select(indices)
    if indices is None:
        # Without --episodes, take every episode that stage 1 has finished.
        selected = [e for e in selected if (config.annotations / _name(e)).exists()]
        if not selected:
            raise FileNotFoundError(
                f"No stage-1 annotations in {config.annotations}; run vla-annotate first"
            )
    stage1 = {episode.index: _segments(config, episode) for episode in selected}
    out = config.annotations / STAGE

    window_dict = window.to_dict(info.fps)

    def remaining(episode: Episode) -> int:
        """Decision points still to request for this episode."""
        record = stage1[episode.index]
        points = _points(config, record, info.fps)
        path = out / _name(episode)
        if config.overwrite or not path.exists():
            return len(points)
        done = _done(
            json.loads(path.read_text()),
            fingerprint(record, window_dict, cameras, history_cameras),
        )
        return sum(frame not in done for frame, _ in points)

    counts = {e.index: remaining(e) for e in selected}
    pending = [e for e in selected if counts[e.index]][: config.limit]
    family = pricing.lookup(config.model).family
    thinking = thinking_tokens(config.model, config.thinking_level)
    estimates = {}
    for episode in pending:
        p, o = reason_tokens(
            config,
            family,
            stage1[episode.index]["subtasks"],
            cameras,
            history_cameras,
            window,
            thinking,
            size=size,
        )
        estimates[episode.index] = counts[episode.index] * pricing.request_cost(
            config.model, p, o
        )
    estimate = sum(estimates.values())
    print(
        f"{len(pending)} episodes to reason over with {config.model}; estimated ${estimate:.2f}"
    )
    if not config.dry_run and estimate > config.max_cost_usd:
        raise SystemExit(
            f"Estimated ${estimate:.2f} exceeds --max-cost-usd {config.max_cost_usd:g}; raise it to proceed."
        )
    backend = (
        None if config.dry_run else backends.make_backend(settings(config), client)
    )
    summary = execute(
        _Directory(config),
        pending,
        estimates,
        lambda episode: annotate_points(
            config, backend, episode, info.fps, cameras, history_cameras, size
        ),
        _name,
        key=lambda episode: episode.index,
    )
    summary["estimated_usd"] = estimate
    summary["window"] = window.to_dict(info.fps)
    return summary


def main(argv=None) -> None:
    summary = run(parse_args(ReasonConfig, argv))
    print(json.dumps({k: v for k, v in summary.items() if k != "failed"}, indent=2))
    if summary["failed"]:
        raise SystemExit(
            f"{len(summary['failed'])} episode(s) failed; rerun to retry them"
        )


if __name__ == "__main__":
    main()
