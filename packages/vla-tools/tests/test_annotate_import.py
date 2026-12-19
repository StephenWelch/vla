"""Importing per-frame chain-of-thought labels (libero_cot style) as stage-1 records."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from vla_tools.annotate.import_cot import (
    ImportConfig,
    _decode_runs,
    _values,
    parse_trace,
    phase_key,
    run,
    segments_from,
    smooth_segments,
)

# Decoded from Fitz135/libero_cot episode 0 (shortened).
FIRST = (
    "<think>This is the initial frame. A white mug (left-middle) sits beside two plates. "
    "The first goal is to place the white mug on the left plate. "
    "Pick up the white mug.</think>"
)
SECOND = (
    "<think>The gripper now holds the white mug above the table. "
    "Place the white mug on the left plate.</think>"
)
DONE = (
    "<think>The white mug rests on the left plate. The task is complete. finish</think>"
)


def test_parse_trace_splits_reasoning_and_subtask():
    reasoning, subtask = parse_trace(FIRST)
    assert subtask == "Pick up the white mug"
    assert reasoning.startswith("This is the initial frame.")
    assert reasoning.endswith("on the left plate.")

    assert parse_trace(DONE, "done") == (
        "The white mug rests on the left plate. The task is complete.",
        "done",
    )
    assert parse_trace("<think>finish</think>") == ("", "finish")
    assert parse_trace("Pick up the mug.") == ("Pick up the mug.", "Pick up the mug")
    # 'finish' inside a word is not the finish marker.
    assert parse_trace("Let the paint refinish")[1] == "Let the paint refinish"
    assert parse_trace("<think></think>") == ("", "")


def test_segments_start_at_every_trace_change():
    traces = [FIRST] * 3 + [SECOND] * 2 + [""] + [SECOND] + [DONE] * 2
    subtasks, segments = segments_from(traces, "finish")
    assert subtasks == [
        "Pick up the white mug",
        "Place the white mug on the left plate",
        "finish",
    ]
    assert [(s.subtask_index, s.start_frame, s.end_frame) for s in segments] == [
        (0, 0, 2),
        (1, 3, 6),  # the empty frame and the repeat stay in the same segment
        (2, 7, 8),
    ]
    assert segments[0].reasoning == [{"style": "source", "text": parse_trace(FIRST)[0]}]


def _t(subtask, note="x"):
    return f"<think>Note {note}. {subtask}.</think>"


def test_smoothing_merges_reworded_and_spurious_frames_into_phases():
    traces = (
        [_t("Pick up the white mug", "a")] * 12
        + [_t("Grasp the white mug", "b")] * 8
        + [_t("Place the mug on the plate", "stray")]  # one misaligned frame
        + [_t("Grasp the white mug", "b")] * 5
        + [_t("Place the white mug on the left plate", "c")] * 15
        + [_t("Set the mug on the plate", "d")] * 3
        + ["<think>Done. finish</think>"] * 4
    )
    subtasks, segments = smooth_segments(traces, "finish", min_frames=10)
    assert [(s.subtask, s.start_frame, s.end_frame) for s in segments] == [
        ("Grasp the white mug", 0, 25),
        ("Place the white mug on the left plate", 26, 43),
        ("finish", 44, 47),  # a final finish is kept even when short
    ]
    assert subtasks == [s.subtask for s in segments]
    assert segments[0].reasoning == [{"style": "source", "text": "Note b."}]


def test_absorbed_short_runs_do_not_relabel_their_neighbour():
    traces = (
        [_t("Move to the black bowl")] * 6
        + [_t("Approach the black bowl")] * 6
        + [_t("Reach the black bowl")] * 6
        + [_t("Open the drawer")] * 7
        + [_t("Place the bowl on the plate")] * 12
    )
    _, segments = smooth_segments(traces, "finish", min_frames=10)
    assert [(s.subtask, s.start_frame, s.end_frame) for s in segments] == [
        ("Move to the black bowl", 0, 24),
        ("Place the bowl on the plate", 25, 36),
    ]


def test_phase_key_groups_verb_synonyms():
    assert phase_key("Grasp the white mug") == phase_key("Pick up the white mug")
    assert phase_key("Place the bowl")[0] != phase_key("Pick up the bowl")[0]


def test_token_id_columns_decode_once_per_run():
    table = pa.table(
        {
            "fixed": pa.array(
                [[1, 2, 0], [1, 2, 0], [3, 0, 0]], pa.list_(pa.int64(), 3)
            ),
            "ragged": pa.array([[1, 2], [1, 2], [3]], pa.list_(pa.int64())),
            "text": ["a", "a", "b"],
        }
    )
    calls = []

    def decode(value):
        calls.append(value)
        return (
            value if isinstance(value, str) else " ".join(map(str, value[value != 0]))
        )

    for column in ("fixed", "ragged", "text"):
        calls.clear()
        texts = _decode_runs(_values(table, column), decode)
        assert texts[0] == texts[1] != texts[2]
        assert len(calls) == 2


def test_real_gemma_tokenizer_round_trip():
    sentencepiece = pytest.importorskip("sentencepiece")
    from pathlib import Path

    model = Path("/tmp/gemma_pytorch/tokenizer/tokenizer.model")
    if not model.exists():
        pytest.skip("gemma tokenizer not downloaded")
    from vla_tools.annotate.import_cot import decoder

    processor = sentencepiece.SentencePieceProcessor(model_file=str(model))
    ids = processor.encode(FIRST) + [0] * 5
    assert decoder(model)(np.array(ids)) == FIRST


TASKS = [("open the drawer", 23), ("put the bowl on the plate", 31)]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    pytest.importorskip("lerobot")
    from lerobot.datasets import LeRobotDataset

    root = tmp_path_factory.mktemp("data") / "tiny"
    data = LeRobotDataset.create(
        repo_id="local/tiny",
        fps=10,
        root=root,
        features={
            "observation.images.front": {
                "dtype": "video",
                "shape": (48, 64, 3),
                "names": ["height", "width", "channels"],
            },
            "action": {"dtype": "float32", "shape": (2,), "names": None},
        },
        use_videos=True,
    )
    for episode, (task, length) in enumerate(TASKS):
        for _ in range(length):
            data.add_frame(
                {
                    "observation.images.front": np.zeros((48, 64, 3), np.uint8),
                    "action": np.full(2, episode, np.float32),
                    "task": task,
                }
            )
        data.save_episode()
    data.finalize()
    return root


def _source(root, order, indices=None):
    """A LeRobot v2.1-style source with a string reasoning column, episodes in `order`."""
    (root / "meta").mkdir(parents=True)
    (root / "meta/tasks.jsonl").write_text(
        "\n".join(
            json.dumps({"task_index": i, "task": t}) for i, (t, _) in enumerate(TASKS)
        )
    )
    for index, task_index in zip(indices or range(len(order)), order, strict=True):
        length = TASKS[task_index][1]
        split = length // 2
        traces = [FIRST] * split + [DONE] * (length - split)
        path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "episode_index": [index] * length,
                    "frame_index": list(range(length))[::-1],  # unsorted on disk
                    "task_index": [task_index] * length,
                    "action": [[float(task_index)] * 2] * length,
                    "reasoning": traces[::-1],
                }
            ),
            path,
        )
    return root


@pytest.mark.dataset
def test_import_writes_records_the_writer_accepts(dataset, tmp_path):
    from vla_tools.annotate.write import WriteConfig, write

    source = _source(tmp_path / "cot", order=[0, 1])
    annotations = tmp_path / "annotations"
    summary = run(ImportConfig(source, dataset, annotations, source_name="libero_cot"))
    assert summary["match"] == "index"
    assert summary["written"] == 2 and not summary["unmatched"]

    record = json.loads((annotations / "episode_000000.json").read_text())
    assert record["model"] == "import:libero_cot"
    assert record["length"] == 23
    assert record["subtasks"] == ["Pick up the white mug", "finish"]
    assert [(s["start_frame"], s["end_frame"]) for s in record["segments"]] == [
        (0, 10),
        (11, 22),
    ]

    again = run(ImportConfig(source, dataset, annotations))
    assert again["skipped_existing"] == 2

    output = tmp_path / "out"
    write(WriteConfig(dataset, annotations, output=output, decision_points=False))
    assert (output / "meta/info.json").exists()


@pytest.mark.dataset
def test_import_matches_by_content_when_indices_differ(dataset, tmp_path):
    source = _source(tmp_path / "cot", order=[1, 0])
    annotations = tmp_path / "annotations"
    summary = run(ImportConfig(source, dataset, annotations, episodes=[1]))
    assert summary["match"] == "content"
    assert summary["written"] == 1
    record = json.loads((annotations / "episode_000001.json").read_text())
    assert record["options"]["source_episode"] == 0
    assert record["length"] == 31


@pytest.mark.dataset
def test_load_reads_tasks_from_data_when_metadata_has_none(dataset, tmp_path):
    import shutil

    from vla_tools.annotate.dataset import load

    copy = tmp_path / "copy"
    shutil.copytree(dataset, copy, symlinks=True)
    for path in (copy / "meta/episodes").rglob("*.parquet"):
        table = pq.read_table(path)
        pq.write_table(table.drop_columns(["tasks"]), path)
    assert [e.task for e in load(copy).episodes] == [t for t, _ in TASKS]


@pytest.mark.dataset
def test_auto_match_keeps_index_pairs_and_content_matches_the_rest(dataset, tmp_path):
    source = _source(tmp_path / "cot", order=[0, 1], indices=[0, 7])
    summary = run(ImportConfig(source, dataset, tmp_path / "annotations"))
    assert summary["match"] == "index+content"
    assert summary["written"] == 2
    record = json.loads((tmp_path / "annotations/episode_000001.json").read_text())
    assert record["options"]["source_episode"] == 7


@pytest.mark.dataset
def test_ambiguous_content_keys_stay_unmatched(dataset, tmp_path):
    # Two source episodes with the same task, length and first action.
    source = _source(tmp_path / "cot", order=[1, 1], indices=[3, 4])
    summary = run(
        ImportConfig(source, dataset, tmp_path / "annotations", match="content")
    )
    assert summary["written"] == 0
    assert summary["unmatched"] == [0, 1]
