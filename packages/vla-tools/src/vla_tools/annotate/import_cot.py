"""Import per-frame chain-of-thought labels as stage-1 annotation records.

Some LeRobot datasets already carry reasoning per frame, for example
``Fitz135/libero_cot``: a ``reasoning`` column of PaliGemma/Gemma token ids
(openpi's format, zero-padded) holding one ``<think>...</think>`` trace that
ends with an imperative subtask ("Pick up the white mug.") or ``finish``.

``vla-annotate-import`` decodes that column, starts a segment wherever the
trace changes, and writes the same ``episode_*.json`` records ``vla-annotate``
writes, for the matching episodes of a target v3 dataset. Each segment gets the
source trace as its only reasoning trace and the final imperative as its
subtask. ``vla-annotate-write --no-decision-points`` then writes them into the
dataset's language columns, and ``vla-annotate-reason`` can add window-grounded
traces on top. No API calls are made.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vla_tools.annotate.dataset import load
from vla_tools.annotate.segments import Segment
from vla_tools.config import parse_args

THINK = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
FINISH = "finish"
FINISH_END = re.compile(r"(?:^|(?<=[\s.!?]))finish[.!]?$", re.IGNORECASE)
STYLE = "source"


@dataclass
class ImportConfig:
    """Import per-frame reasoning from another LeRobot dataset as stage-1 records."""

    source: Path
    """Root of the dataset with a per-frame reasoning column (LeRobot v2.1 or v3)."""
    dataset: Path
    """Target LeRobot v3 dataset the records describe (episode lengths are checked)."""
    annotations: Path
    """Directory to write episode_*.json records into."""
    tokenizer: Path | None = None
    """SentencePiece model for token-id columns (PaliGemma/Gemma, e.g. gemma_pytorch's
    tokenizer/tokenizer.model). Not needed when the column holds strings."""
    column: str = "reasoning"
    match: str = "auto"
    """How to pair episodes: 'index' (same episode_index), 'content' (task, length and
    first action), or 'auto' (index, falling back to content when any pair disagrees)."""
    finish_text: str = FINISH
    """Subtask text for a final trace that ends in 'finish' instead of an imperative."""
    source_name: str | None = None
    """Recorded as the records' model, e.g. 'Fitz135/libero_cot'. Default: the source dir name."""
    overwrite: bool = False
    episodes: list[int] | None = None
    """Target episode indices to import. Default: all that match."""


@dataclass
class SourceEpisode:
    index: int
    task: str
    frames: np.ndarray  # frame_index, sorted
    traces: list  # per frame: token ids (np.ndarray) or str
    first_action: tuple | None


def decoder(tokenizer: Path | None):
    """Return a function from a token-id array (or string) to text."""
    processor = None
    if tokenizer is not None:
        import sentencepiece

        processor = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))

    def decode(value) -> str:
        if isinstance(value, str):
            return value
        ids = [int(i) for i in np.asarray(value).ravel() if int(i) != 0]
        if processor is None:
            raise ValueError("The reasoning column holds token ids; pass --tokenizer")
        return processor.decode(ids)

    return decode


def parse_trace(text: str, finish_text: str = FINISH) -> tuple[str, str]:
    """Split a decoded trace into (reasoning text, subtask).

    The subtask is the last sentence, without its final period; a trailing
    ``finish`` becomes ``finish_text``. The reasoning is everything before it.
    """
    match = THINK.search(text)
    body = (match.group(1) if match else text).strip()
    body = body.replace("<bos>", "").replace("<eos>", "").strip()
    if not body:
        return "", ""
    finish = FINISH_END.search(body)
    if finish:
        return body[: finish.start()].strip(), finish_text
    sentences = SENTENCE_END.split(body)
    if len(sentences) == 1:
        return body, body.rstrip(".")
    return " ".join(sentences[:-1]).strip(), sentences[-1].strip().rstrip(".")


def _tasks(root: Path) -> dict[int, str]:
    jsonl = root / "meta/tasks.jsonl"
    if jsonl.exists():
        rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line]
        return {int(r["task_index"]): r["task"] for r in rows}
    table = pq.read_table(root / "meta/tasks.parquet").to_pandas()
    if "task" in table.columns:
        return {int(r.task_index): r.task for r in table.itertuples()}
    return {int(i): str(task) for task, i in table["task_index"].items()}


def _columns(path: Path, wanted: list[str]) -> list[str]:
    names = set(pq.read_schema(path).names)
    return [c for c in wanted if c in names]


def _values(table: pa.Table, name: str) -> list:
    """One entry per row: a str, or a numpy view of the row's list values."""
    column = table.column(name).combine_chunks()
    kind = column.type
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return column.to_pylist()
    if pa.types.is_fixed_size_list(kind):
        flat = column.flatten().to_numpy(zero_copy_only=False)
        return list(flat.reshape(len(column), -1))
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        flat = column.values.to_numpy(zero_copy_only=False)
        offsets = column.offsets.to_numpy()
        return [flat[offsets[i] : offsets[i + 1]] for i in range(len(column))]
    return list(column.to_numpy(zero_copy_only=False))


def _rounded(action) -> tuple:
    return tuple(np.round(np.asarray(action, dtype=float), 4).tolist())


def _read_rows(root: Path, column: str | None):
    """Yield (episode, frames, traces, task_index, first frame, first action) per file and episode."""
    files = sorted((Path(root) / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data parquet files under {Path(root) / 'data'}")
    for path in files:
        wanted = ["episode_index", "frame_index", "task_index", "action"]
        names = _columns(path, wanted + ([column] if column else []))
        if column and column not in names:
            raise KeyError(f"{path} has no {column!r} column")
        table = pq.read_table(path, columns=names)
        episodes = table.column("episode_index").to_numpy()
        frames = table.column("frame_index").to_numpy()
        tasks = table.column("task_index").to_numpy() if "task_index" in names else None
        traces = _values(table, column) if column else None
        actions = _values(table, "action") if "action" in names else None
        for episode in np.unique(episodes):
            rows = np.flatnonzero(episodes == episode)
            first = rows[np.argmin(frames[rows])]
            yield (
                int(episode),
                frames[rows],
                [traces[r] for r in rows] if traces is not None else None,
                int(tasks[first]) if tasks is not None else -1,
                int(frames[first]),
                _rounded(actions[first]) if actions is not None else None,
            )


def read_source(root: Path, column: str) -> dict[int, SourceEpisode]:
    """Read only index, task, action and reasoning columns from every data file."""
    tasks = _tasks(Path(root))
    parts: dict[int, list] = defaultdict(list)
    for episode, *rest in _read_rows(root, column):
        parts[episode].append(rest)
    episodes = {}
    for index, chunks in parts.items():
        frames = np.concatenate([chunk[0] for chunk in chunks])
        traces = [trace for chunk in chunks for trace in chunk[1]]
        order = np.argsort(frames, kind="stable")
        first = min(chunks, key=lambda chunk: chunk[3])
        episodes[index] = SourceEpisode(
            index,
            tasks.get(first[2], ""),
            frames[order],
            [traces[i] for i in order],
            first[4],
        )
    return episodes


def _target_first_actions(root: Path) -> dict[int, tuple]:
    actions: dict[int, tuple[int, tuple]] = {}
    for episode, _, _, _, frame, action in _read_rows(root, None):
        if action is None:
            return {}
        if episode not in actions or frame < actions[episode][0]:
            actions[episode] = (frame, action)
    return {episode: action for episode, (_, action) in actions.items()}


def _key(task: str, length: int, action: tuple | None) -> tuple:
    return (task.strip().lower(), length, action)


def pair_episodes(config: ImportConfig, info, source) -> tuple[dict[int, int], str]:
    """Map target episode index -> source episode index."""

    def agrees(target, candidate) -> bool:
        return (
            candidate is not None
            and len(candidate.frames) == target.length
            and candidate.task.strip().lower() == target.task.strip().lower()
        )

    if config.match not in ("index", "auto", "content"):
        raise ValueError(
            f"--match must be index, content or auto; got {config.match!r}"
        )
    pairs: dict[int, int] = {}
    if config.match in ("index", "auto"):
        pairs = {
            e.index: e.index for e in info.episodes if agrees(e, source.get(e.index))
        }
        if config.match == "index" or len(pairs) == len(info.episodes):
            return pairs, "index"
    # Content-match the rest; a key shared by several targets or sources stays unmatched.
    used = set(pairs.values())
    actions = _target_first_actions(config.dataset)
    by_key: dict[tuple, list[int]] = defaultdict(list)
    for episode in source.values():
        if episode.index not in used:
            by_key[
                _key(episode.task, len(episode.frames), episode.first_action)
            ].append(episode.index)
    rest = [target for target in info.episodes if target.index not in pairs]
    keys = {t.index: _key(t.task, t.length, actions.get(t.index)) for t in rest}
    counts: dict[tuple, int] = defaultdict(int)
    for key in keys.values():
        counts[key] += 1
    for target in rest:
        candidates = by_key.get(keys[target.index], [])
        if len(candidates) == 1 and counts[keys[target.index]] == 1:
            pairs[target.index] = candidates[0]
    return pairs, "content" if not used else "index+content"


def segments_from(
    traces: list[str], finish_text: str
) -> tuple[list[str], list[Segment]]:
    """Segments at every change of trace text; subtask list in order of appearance."""
    subtasks: list[str] = []
    segments: list[Segment] = []
    current = None
    for frame, text in enumerate(traces):
        if segments and text == current:
            segments[-1].end_frame = frame
            continue
        reasoning, subtask = parse_trace(text, finish_text)
        if not subtask:  # an empty trace continues the current segment
            if segments:
                segments[-1].end_frame = frame
                continue
            subtask = "unknown"
        current = text
        if subtask not in subtasks:
            subtasks.append(subtask)
        segments.append(
            Segment(
                subtasks.index(subtask),
                subtask,
                frame,
                frame,
                [{"style": STYLE, "text": reasoning}] if reasoning else [],
            )
        )
    return subtasks, segments


def _same(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return a.shape == b.shape and bool(np.array_equal(a, b))


def _decode_runs(values: list, decode) -> list[str]:
    """Decode once per run of identical values (traces only change at keyframes)."""
    texts: list[str] = []
    for i, value in enumerate(values):
        texts.append(texts[-1] if i and _same(value, values[i - 1]) else decode(value))
    return texts


def run(config: ImportConfig) -> dict:
    info = load(config.dataset)
    if config.episodes is not None:
        info = replace(
            info, episodes=tuple(info.select(list(dict.fromkeys(config.episodes))))
        )
    source = read_source(config.source, config.column)
    pairs, method = pair_episodes(config, info, source)
    decode = decoder(config.tokenizer)
    name = config.source_name or Path(config.source).name
    config.annotations.mkdir(parents=True, exist_ok=True)
    written, skipped, empty = [], [], []
    for target in info.episodes:
        path = config.annotations / f"episode_{target.index:06d}.json"
        if target.index not in pairs:
            continue
        if path.exists() and not config.overwrite:
            skipped.append(target.index)
            continue
        episode = source[pairs[target.index]]
        traces = _decode_runs(episode.traces, decode)
        subtasks, segments = segments_from(traces, config.finish_text)
        if not any(s.reasoning for s in segments):
            empty.append(target.index)
            continue
        record = {
            "episode_index": target.index,
            "task": target.task,
            "subtasks": subtasks,
            "length": target.length,
            "fps": info.fps,
            "cameras": [],
            "model": f"import:{name}",
            "options": {"source": str(config.source), "source_episode": episode.index},
            "segments": [segment.to_dict() for segment in segments],
            "warnings": [],
            "cost_usd": 0.0,
            "usage": None,
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)
        written.append(target.index)
    unmatched = sorted({e.index for e in info.episodes} - set(pairs))
    return {
        "source": str(config.source),
        "match": method,
        "written": len(written),
        "skipped_existing": len(skipped),
        "no_reasoning": empty,
        "unmatched": unmatched,
    }


def main(argv=None) -> None:
    summary = run(parse_args(ImportConfig, argv))
    print(json.dumps(summary, indent=2))
    if summary["unmatched"]:
        print(
            f"{len(summary['unmatched'])} target episodes had no matching source episode; "
            "check --match, or pass --allow-missing to vla-annotate-write"
        )


if __name__ == "__main__":
    main()
