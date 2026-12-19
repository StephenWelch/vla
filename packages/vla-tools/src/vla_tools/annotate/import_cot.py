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
from collections import Counter, defaultdict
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
    smooth: bool = True
    """Merge per-frame traces into phases: runs of similar subtasks, none shorter than
    --min-seconds. --no-smooth starts a segment at every change of trace text."""
    min_seconds: float = 1.0
    similarity: float = 0.5
    """Noun overlap (Jaccard) at which two subtasks with the same verb class are one phase."""
    traces: int = 4
    """Most frequent distinct traces kept per smoothed segment (the most frequent is chosen)."""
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


VERB_CLASSES = {
    "pick": "pick grasp grab lift acquire secure take get hold raise",
    "place": "place put set lower drop release deposit insert rest stack",
    "move": "move carry transport bring transfer position align approach reach go",
    "open": "open pull",
    "close": "close shut push",
    "turn": "turn rotate switch twist",
}
VERB = {word: verb for verb, words in VERB_CLASSES.items() for word in words.split()}
STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "it",
        "to",
        "of",
        "on",
        "in",
        "into",
        "onto",
        "from",
        "and",
        "with",
        "at",
        "its",
        "toward",
        "towards",
        "over",
        "up",
        "down",
        "above",
        "then",
        "inside",
        "that",
        "is",
        "which",
        "this",
        "next",
    ]
)


def phase_key(subtask: str) -> tuple[str, frozenset]:
    """(verb class, object words) of a subtask, so rewordings of one phase compare equal."""
    words = re.findall(r"[a-z]+", subtask.lower())
    verb = next((VERB[w] for w in words if w in VERB), words[0] if words else "")
    return verb, frozenset(w for w in words if w not in STOP and w not in VERB)


def _similar(a: tuple, b: tuple, threshold: float) -> bool:
    if a == b:
        return True
    if a[0] != b[0]:
        return False
    if not a[1] or not b[1]:
        return True
    return len(a[1] & b[1]) / len(a[1] | b[1]) >= threshold


@dataclass
class _Run:
    start: int
    end: int
    subtasks: Counter
    traces: Counter  # (subtask, reasoning) -> frames

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def subtask(self) -> str:
        return self.subtasks.most_common(1)[0][0]

    def absorb(self, other: _Run, relabel: bool = True) -> None:
        """Take in a neighbouring run; ``relabel=False`` keeps this run's wordings."""
        self.start, self.end = min(self.start, other.start), max(self.end, other.end)
        if relabel:
            self.subtasks.update(other.subtasks)
            self.traces.update(other.traces)


def smooth_segments(
    traces: list[str],
    finish_text: str,
    min_frames: int,
    similarity: float = 0.5,
    keep: int = 4,
) -> tuple[list[str], list[Segment]]:
    """Phases from per-frame traces whose wording drifts frame to frame.

    Consecutive frames with similar subtasks (same verb class, overlapping
    objects) form one run; runs shorter than ``min_frames`` join their more
    similar neighbour, except a final ``finish``. Each segment's subtask is its
    most frequent wording, and its traces are the most frequent traces with it.
    """
    parsed: list[tuple[str, str]] = []
    cache: dict[str, tuple[str, str]] = {}
    for text in traces:
        if text not in cache:
            cache[text] = parse_trace(text, finish_text)
        reasoning, subtask = cache[text]
        if not subtask:  # an empty trace continues the previous frame
            reasoning, subtask = parsed[-1] if parsed else ("", "unknown")
        parsed.append((reasoning, subtask))

    runs: list[_Run] = []
    for frame, (reasoning, subtask) in enumerate(parsed):
        if runs and _similar(
            phase_key(runs[-1].subtask), phase_key(subtask), similarity
        ):
            runs[-1].absorb(
                _Run(frame, frame, Counter([subtask]), Counter([(subtask, reasoning)]))
            )
        else:
            runs.append(
                _Run(frame, frame, Counter([subtask]), Counter([(subtask, reasoning)]))
            )

    def merge_similar() -> None:
        i = 1
        while i < len(runs):
            if _similar(
                phase_key(runs[i - 1].subtask), phase_key(runs[i].subtask), similarity
            ):
                runs[i - 1].absorb(runs.pop(i))
            else:
                i += 1

    def protected(i: int) -> bool:
        return i == len(runs) - 1 and runs[i].subtask == finish_text

    while len(runs) > 1:
        short = [
            i
            for i, run in enumerate(runs)
            if run.length < min_frames and not protected(i)
        ]
        if not short:
            break
        i = min(short, key=lambda j: (runs[j].length, j))
        key = phase_key(runs[i].subtask)
        neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(runs)]

        def score(j: int, key: tuple = key) -> tuple:
            other = phase_key(runs[j].subtask)
            overlap = len(key[1] & other[1]) / max(1, len(key[1] | other[1]))
            return (not protected(j), key[0] == other[0], overlap, runs[j].length)

        target = max(neighbours, key=score)
        runs[target].absorb(runs.pop(i), relabel=False)
        merge_similar()

    subtasks: list[str] = []
    segments: list[Segment] = []
    for run in runs:
        subtask = run.subtask
        if subtask not in subtasks:
            subtasks.append(subtask)
        texts = [
            {"style": STYLE, "text": reasoning}
            for (name, reasoning), _ in run.traces.most_common()
            if name == subtask and reasoning
        ][:keep]
        segments.append(
            Segment(subtasks.index(subtask), subtask, run.start, run.end, texts)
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
        if config.smooth:
            subtasks, segments = smooth_segments(
                traces,
                config.finish_text,
                max(1, round(config.min_seconds * info.fps)),
                config.similarity,
                config.traces,
            )
        else:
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
            "options": {
                "source": str(config.source),
                "source_episode": episode.index,
                "smooth": config.smooth,
                "min_seconds": config.min_seconds,
                "similarity": config.similarity,
            },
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
