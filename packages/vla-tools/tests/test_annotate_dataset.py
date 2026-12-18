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
        "cached_tokens": 0,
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


class ReasonModels:
    """Fake Gemini for decision points: echoes the image labels it was shown."""

    def __init__(self):
        self.calls = []

    def generate_content(self, model, contents, config):
        texts = [part.text for part in contents if part.text]
        images = [part for part in contents if part.inline_data is not None]
        self.calls.append((texts, len(images)))
        cards = config.response_json_schema["properties"]["traces"]["items"][
            "properties"
        ]["style"]["enum"]
        body = {
            "memory": f"memory {len(self.calls)}",
            "traces": [
                {"style": cards[i], "text": f"trace {i} of call {len(self.calls)}"}
                for i in range(3)
            ],
            "inferable": "yes",
            "visible_subtask": 1,
        }
        usage = SimpleNamespace(
            prompt_token_count=500, candidates_token_count=100, thoughts_token_count=0
        )
        return SimpleNamespace(
            text=json.dumps(body), usage_metadata=usage, candidates=[]
        )


def test_reason_sees_policy_window_and_writes_all_traces(dataset, tmp_path):
    from vla_tools.annotate.reason import ReasonConfig
    from vla_tools.annotate.reason import run as reason
    from vla_tools.annotate.targets import ReasoningTargets

    plans = tmp_path / "plans.yaml"
    plans.write_text(PLANS)
    annotations = tmp_path / "annotations"
    run(
        AnnotateConfig(
            dataset=dataset, subtasks=str(plans), annotations=annotations, mode="frames"
        ),
        client=SimpleNamespace(models=FakeModels()),
    )
    models = ReasonModels()
    config = ReasonConfig(
        dataset=dataset,
        annotations=annotations,
        traces=3,
        history_frames=3,
        history_stride_s=0.5,
        decision_every_s=0.5,
    )
    summary = reason(config, client=SimpleNamespace(models=models))
    assert summary["failed"] == {} and summary["window"]["delta_indices"] == [
        -10,
        -5,
        0,
    ]
    record = json.loads((annotations / "reasoning/episode_000001.json").read_text())
    # Segments 0-9 and 10-30 at 10 fps, a point every 5 frames.
    assert [p["frame"] for p in record["points"]] == [0, 5, 10, 15, 20, 25, 30]
    point = next(p for p in record["points"] if p["frame"] == 15)
    assert point["observed_frames"] == {"observation.images.front": [5, 10, 15]}
    assert (
        point["subtask_index"] == 1
        and not point["boundary"]
        and len(point["traces"]) == 3
    )
    texts, images = models.calls[0]
    assert images == 3 and texts[-4:-1] == ["-1.0s", "-0.5s", "now"]
    assert "Next subtask" in texts[-1]
    calls = len(models.calls)
    assert reason(config, client=SimpleNamespace(models=models))["requested"] == 0
    assert len(models.calls) == calls  # finished points are not requested again

    output = tmp_path / "annotated"
    write(WriteConfig(dataset=dataset, annotations=annotations, output=output))
    targets = ReasoningTargets(output)
    assert targets.delta_indices == [-10, -5, 0]
    assert (
        len(targets.traces(1, 17)) == 3 and targets.chosen(1, 17).decision_frame == 15
    )
    assert targets.sample(1, 17).subtask == "place the bowl on the plate"

    from lerobot.datasets import LeRobotDataset
    from vla_tools.annotate.styles import register_reasoning_style

    register_reasoning_style()
    row = LeRobotDataset("local/tiny", root=output).hf_dataset[23 + 17]
    persistent = row["language_persistent"]
    assert sum(r["style"] == "reasoning" for r in persistent) == 7
    assert sum(r["style"] == "memory" for r in persistent) == 7
    assert targets.chosen(1, 17).reasoning in {r["content"] for r in persistent}


def test_reason_frames_match_lerobot_decoding(dataset):
    """The annotator's frames are the frames LeRobot loads for the policy."""
    import io

    from lerobot.datasets import LeRobotDataset
    from PIL import Image
    from vla_tools.annotate import media
    from vla_tools.annotate.dataset import load

    info = load(dataset)
    span = info.episodes[1].videos["observation.images.front"]
    frames = media.frames_at(span, info.fps, [0, 12, 30], height=48)
    data = LeRobotDataset("local/tiny", root=dataset)
    for index, jpeg in frames.items():
        ours = np.asarray(Image.open(io.BytesIO(jpeg)), dtype=np.float32).mean()
        theirs = data[23 + index]["observation.images.front"].numpy().mean() * 255
        assert abs(ours - theirs) < 4, index


class FakeClaudeMessages:
    """Fake Anthropic Messages API returning the FakeModels segments."""

    def __init__(self):
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        gemini = FakeModels().generate_content(None, None, None)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=gemini.text)],
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=900,
                output_tokens=120,
                cache_read_input_tokens=100,
                cache_creation_input_tokens=0,
                output_tokens_details=SimpleNamespace(thinking_tokens=20),
            ),
        )


class FakeResponses:
    """Fake OpenAI Responses API for decision points."""

    def __init__(self):
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        cards = request["text"]["format"]["schema"]["properties"]["traces"]["items"][
            "properties"
        ]["style"]["enum"]
        body = {
            "memory": "m",
            "traces": [{"style": c, "text": f"trace {c}"} for c in cards[:2]],
            "inferable": "partly",
            "visible_subtask": 2,
        }
        return SimpleNamespace(
            output_text=json.dumps(body),
            output=[],
            incomplete_details=None,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=80,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=10),
            ),
        )


def test_claude_segments_and_astra_reasoning(dataset, tmp_path):
    from vla_tools.annotate.reason import ReasonConfig
    from vla_tools.annotate.reason import run as reason

    plans = tmp_path / "plans.yaml"
    plans.write_text(PLANS)
    annotations = tmp_path / "annotations"
    base = {"dataset": dataset, "subtasks": str(plans), "annotations": annotations}
    with pytest.raises(SystemExit, match="--mode frames"):
        run(AnnotateConfig(model="claude-sonnet-5-5", mode="video", **base))
    import dataclasses

    from vla_tools.annotate import pricing

    sonnet = pricing.MODELS["claude-sonnet-5-5"]
    pricing.MODELS["claude-sonnet-5-5"] = dataclasses.replace(sonnet, max_images=5)
    try:
        refused = FakeClaudeMessages()
        too_many = run(
            AnnotateConfig(model="claude-sonnet-5-5", mode="frames", **base),
            client=SimpleNamespace(messages=refused),
        )
    finally:
        pricing.MODELS["claude-sonnet-5-5"] = sonnet
    assert len(too_many["failed"]) == 2 and not refused.requests
    assert "at most 5" in json.dumps(too_many["failed"])
    for path in annotations.glob("failed_*.json"):
        path.unlink()
    messages = FakeClaudeMessages()
    summary = run(
        AnnotateConfig(model="claude-sonnet-5-5", mode="frames", **base),
        client=SimpleNamespace(messages=messages),
    )
    assert summary["failed"] == {} and len(messages.requests) == 2
    record = json.loads((annotations / "episode_000001.json").read_text())
    assert record["model"] == "claude-sonnet-5-5" and len(record["segments"]) == 2
    assert record["usage"]["prompt_tokens"] == 1000 and record["cost_usd"] > 0

    responses = FakeResponses()
    summary = reason(
        ReasonConfig(
            dataset=dataset, annotations=annotations, model="gpt-6.2-astra", traces=2
        ),
        client=SimpleNamespace(responses=responses),
    )
    assert summary["failed"] == {} and responses.requests
    point = json.loads((annotations / "reasoning/episode_000000.json").read_text())[
        "points"
    ][0]
    assert point["inferable"] == "partly" and len(point["traces"]) == 2
    output = tmp_path / "annotated"
    assert (
        write(WriteConfig(dataset=dataset, annotations=annotations, output=output))[
            "episodes_written"
        ]
        == 2
    )
