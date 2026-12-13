"""End-to-end annotation of a tiny LeRobot v3 dataset with a fake Gemini client."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.dataset
lerobot = pytest.importorskip("lerobot")

from vla_tools.annotate.dataset import load
from vla_tools.annotate.run import AnnotateConfig, run
from vla_tools.annotate.write import WriteConfig, write

TASKS = [("open the drawer", 23), ("put the bowl on the plate", 31)]
PLANS = "open the drawer: [reach for the handle, pull the drawer open]\nput the bowl on the plate: [pick up the bowl, place the bowl on the plate]\n"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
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
    for task, length in TASKS:
        for i in range(length):
            image = np.full((48, 64, 3), (i * 8) % 255, dtype=np.uint8)
            data.add_frame(
                {
                    "observation.images.front": image,
                    "action": np.zeros(2, np.float32),
                    "task": task,
                }
            )
        data.save_episode()
    data.finalize()
    return root


class FakeModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        segments = [
            {
                "subtask": 1,
                "start_s": 0.0,
                "end_s": 1.0,
                "reasoning": [
                    {"style": "S1", "text": "first a"},
                    {"style": "S2", "text": "first b"},
                ],
            },
            {
                "subtask": 2,
                "start_s": 1.0,
                "end_s": 2.0,
                "reasoning": [
                    {"style": "S3", "text": "second a"},
                    {"style": "S4", "text": "second b"},
                ],
            },
        ]
        usage = SimpleNamespace(
            prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=50
        )
        return SimpleNamespace(
            text=json.dumps({"segments": segments}), usage_metadata=usage
        )


def test_metadata(dataset):
    info = load(dataset)
    assert info.fps == 10 and info.cameras == ("observation.images.front",)
    assert [(e.task, e.length) for e in info.episodes] == TASKS
    span = info.episodes[1].videos["observation.images.front"]
    assert span.start == pytest.approx(2.3, abs=0.05) and span.path.exists()


@pytest.mark.parametrize("mode", ["video", "frames"])
def test_annotate_and_write(dataset, tmp_path, mode):
    plans = tmp_path / "plans.yaml"
    plans.write_text(PLANS)
    annotations = tmp_path / "annotations"
    client = SimpleNamespace(models=FakeModels())
    config = AnnotateConfig(
        dataset=dataset,
        subtasks=str(plans),
        annotations=annotations,
        mode=mode,
        workers=2,
    )
    summary = run(config, client=client)
    assert summary["failed"] == {} and len(client.models.calls) == 2
    record = json.loads((annotations / "episode_000001.json").read_text())
    assert [(s["start_frame"], s["end_frame"]) for s in record["segments"]] == [
        (0, 9),
        (10, 30),
    ]
    assert record["usage"] == {
        "prompt_tokens": 1000,
        "output_tokens": 250,
        "thinking_tokens": 50,
    }
    assert run(config, client=client)["requested"] == 0  # finished episodes are skipped

    output = tmp_path / "annotated"
    result = write(
        WriteConfig(
            dataset=dataset, annotations=annotations, output=output, task_suffix=True
        )
    )
    assert result["episodes_written"] == 2

    from lerobot.datasets import LeRobotDataset
    from vla_tools.annotate.styles import register_reasoning_style

    register_reasoning_style()
    frames = LeRobotDataset("local/tiny", root=output).hf_dataset
    row = frames[23 + 12]  # episode 1, frame 12 (second segment)
    persistent = row["language_persistent"]
    styles = [r["style"] for r in persistent]
    assert (
        styles.count("subtask") == 2
        and styles.count("reasoning") == 2
        and "plan" in styles
    )
    reasoning = [r["content"] for r in persistent if r["style"] == "reasoning"]
    assert reasoning[0] in {"first a", "first b"} and reasoning[1] in {
        "second a",
        "second b",
    }

    import pandas as pd

    tasks = pd.read_parquet(output / "meta/tasks.parquet")
    assert (
        "put the bowl on the plate. Subtask: place the bowl on the plate" in tasks.index
    )
    info = json.loads((output / "meta/info.json").read_text())
    assert "language_persistent" in info["features"]
    assert not (dataset / "meta/vla_annotations.json").exists()  # source untouched


class BadModels(FakeModels):
    def generate_content(self, model, contents, config):
        response = super().generate_content(model, contents, config)
        response.text = json.dumps(
            {"segments": [{"subtask": 9, "start_s": 0, "reasoning": []}]}
        )
        return response


def test_failures_are_billed_and_recorded(dataset, tmp_path):
    plans = tmp_path / "plans.yaml"
    plans.write_text(PLANS)
    annotations = tmp_path / "annotations"
    config = AnnotateConfig(
        dataset=dataset, subtasks=str(plans), annotations=annotations, episodes=[1, 1]
    )
    summary = run(config, client=SimpleNamespace(models=BadModels()))
    assert list(summary["failed"]) == [1]  # duplicate index annotated once
    failed = json.loads((annotations / "failed_episode_000001.json").read_text())
    assert failed["cost_usd"] > 0 and summary["spent_usd"] == pytest.approx(
        failed["cost_usd"]
    )
    assert not (annotations / "episode_000001.json").exists()


class CostlyModels(FakeModels):
    def generate_content(self, model, contents, config):
        response = super().generate_content(model, contents, config)
        response.usage_metadata.prompt_token_count = 1_000_000  # far above the estimate
        return response


def test_budget_stops_submitting_after_overspend(dataset, tmp_path):
    plans = tmp_path / "plans.yaml"
    plans.write_text(PLANS)
    client = SimpleNamespace(models=CostlyModels())
    config = AnnotateConfig(
        dataset=dataset,
        subtasks=str(plans),
        annotations=tmp_path / "annotations",
        workers=1,
        max_cost_usd=0.05,
    )
    summary = run(config, client=client)
    assert len(client.models.calls) == 1 and len(summary["failed"]) == 1
    assert summary["spent_usd"] > config.max_cost_usd


def test_failed_write_leaves_no_output(dataset, tmp_path):
    output = tmp_path / "annotated"
    with pytest.raises(ValueError):
        write(WriteConfig(dataset=dataset, annotations=tmp_path, output=output))
    assert not output.exists()
