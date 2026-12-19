"""Gemini annotation: segments, catalogs, prompts, prices and cost estimates."""

import datetime as dt
import json

import pytest
from vla_tools.annotate import pricing, prompt
from vla_tools.annotate.estimate import EstimateConfig, estimate
from vla_tools.annotate.segments import choose_traces, normalize
from vla_tools.annotate.subtasks import SubtaskCatalog

STEPS = ("pick up the bowl", "place the bowl on the plate", "release and move away")
PLANS = {"Put the bowl on the plate": list(STEPS), "*": ["do the task"]}


def plan_for(task):
    return STEPS


def trace(text):
    return [{"style": "S1", "text": text}, {"style": "S2", "text": text + "!"}]


def test_segments_are_contiguous_and_cover_the_episode():
    raw = [
        {"subtask": 2, "start_s": 1.04, "end_s": 2.0, "reasoning": trace("b")},
        {"subtask": 1, "start_s": 0.3, "end_s": 1.0, "reasoning": trace("a")},
        {"subtask": 3, "start_s": 2.5, "end_s": 3.0, "reasoning": trace("c")},
    ]
    segments, warnings = normalize(raw, STEPS, length=31, fps=10)
    assert [(s.subtask_index, s.start_frame, s.end_frame) for s in segments] == [
        (0, 0, 9),
        (1, 10, 24),
        (2, 25, 30),
    ]
    assert segments[0].subtask == STEPS[0]
    assert any("moved to 0" in w for w in warnings)


def test_segments_drop_unknown_merge_repeats_and_clamp():
    raw = [
        {"subtask": 1, "start_s": 0, "end_s": 1, "reasoning": []},
        {"subtask": 1, "start_s": 0.5, "end_s": 1, "reasoning": []},
        {"subtask": 9, "start_s": 0.7, "end_s": 1, "reasoning": []},
        {"subtask": 2, "start_s": 99, "end_s": 100, "reasoning": []},
    ]
    segments, warnings = normalize(raw, STEPS, length=20, fps=10)
    assert [(s.subtask_index, s.start_frame, s.end_frame) for s in segments] == [
        (0, 0, 18),
        (1, 19, 19),
    ]
    assert len(warnings) == 2
    with pytest.raises(ValueError):
        normalize([{"subtask": 7, "start_s": 0}], STEPS, length=5, fps=10)


def test_retries_are_kept_as_separate_segments():
    raw = [
        {"subtask": 1, "start_s": 0, "reasoning": []},
        {"subtask": 2, "start_s": 1, "reasoning": []},
        {"subtask": 1, "start_s": 2, "reasoning": []},
    ]
    segments, _ = normalize(raw, STEPS, length=30, fps=10)
    assert [s.subtask_index for s in segments] == [0, 1, 0]


def test_trace_choice_is_seeded():
    raw = [{"subtask": 1, "start_s": 0, "reasoning": trace("a")}]
    first, _ = normalize(raw, STEPS, 10, 10)
    second, _ = normalize(raw, STEPS, 10, 10)
    choose_traces(first, seed=3, episode=7)
    choose_traces(second, seed=3, episode=7)
    assert first[0].chosen == second[0].chosen


def test_catalog_sources(tmp_path):
    path = tmp_path / "plans.yaml"
    path.write_text("put the bowl on the plate: [a, b]\n'*': [fallback]\n")
    catalog = SubtaskCatalog.load(path)
    assert catalog("Put_the  bowl on the plate") == ("a", "b")
    assert catalog("anything else") == ("fallback",)
    json_path = tmp_path / "plans.json"
    json_path.write_text(json.dumps({"t": ["x", "x"]}))
    assert SubtaskCatalog.load(json_path)("t") == ("x", "x")
    assert SubtaskCatalog.load(f"{__name__}:plan_for")("whatever") == STEPS
    assert (
        SubtaskCatalog.load(f"{__name__}:PLANS")("put the bowl on the plate") == STEPS
    )
    with pytest.raises(KeyError):
        SubtaskCatalog({"t": ["x"]})("other")
    with pytest.raises(ValueError):
        SubtaskCatalog({"t": []})("t")


def test_style_cards_are_deterministic_and_vary_by_episode():
    assert prompt.style_cards(0, 1, 6) == prompt.style_cards(0, 1, 6)
    assert prompt.style_cards(0, 1, 6) != prompt.style_cards(0, 2, 6)


def test_prompt_lists_subtasks_and_card_assignments():
    cards = prompt.style_cards(0, 0, 3)
    text = prompt.build(
        "put the bowl on the plate", STEPS, 3.1, ["front"], "video", cards, 2, 4
    )
    assert "1. pick up the bowl" in text and "3. release and move away" in text
    assert "- segment 1: S1, S2" in text and "- segment 2: S3, S1" in text
    schema = prompt.response_schema(3, 2, [c.id for c in cards])
    segment = schema["properties"]["segments"]["items"]
    assert segment["properties"]["subtask"]["maximum"] == 3
    assert segment["properties"]["reasoning"]["minItems"] == 2


def test_price_schedule_and_long_context():
    flash = pricing.lookup("gemini-3.8-flash")
    assert flash.rate(dt.date(2026, 12, 31)).input == 0.75
    assert flash.rate(dt.date(2027, 1, 1)).input == 1.50
    assert (
        pricing.request_cost("gemini-3.8-flash", 1_000_000, 0, on=dt.date(2026, 12, 13))
        == 0.75
    )
    assert pricing.request_cost(
        "gemini-3.8-flash", 0, 1_000_000, batch=True, on=dt.date(2026, 12, 13)
    ) == pytest.approx(1.875)
    pro = pricing.lookup("gemini-3.1-pro-preview").rate()
    assert pro.per_million(100_000, False) == (2.0, 12.0)
    assert pro.per_million(300_000, True) == (2.0, 9.0)
    with pytest.raises(KeyError):
        pricing.lookup("gemini-0")


def test_media_tokens():
    assert pricing.media_tokens("gemini-3", "video", "low", 10) == 700
    assert pricing.media_tokens("gemini-3", "video", "high", 10) == 2800
    assert pricing.media_tokens("gemini-3", "frames", "low", 10) == 10 * (280 + 8)


def test_estimate_scales_with_episodes_and_cameras():
    base = {
        "episode_seconds": 20,
        "sample_fps": 2,
        "models": ["gemini-3.8-flash"],
        "date": "2026-12-13",
        "stages": ["segment"],
    }
    one = estimate(EstimateConfig(episodes=10, camera_count=1, **base))
    more = estimate(EstimateConfig(episodes=20, camera_count=2, **base))
    assert one.images["segment"] == 10 * 40
    assert more.images["segment"] == 4 * one.images["segment"]
    cost = one.by_model["gemini-3.8-flash"]["segment"]
    assert (
        more.by_model["gemini-3.8-flash"]["segment"]["standard_usd"]
        > cost["standard_usd"]
    )
    assert cost["batch_usd"] == pytest.approx(cost["standard_usd"] / 2)
    expected = (
        one.prompt_tokens["segment"] * 0.75 + one.output_tokens["segment"] * 3.75
    ) / 1e6
    assert cost["standard_usd"] == pytest.approx(expected)


def test_estimate_calibrates_from_sample(tmp_path):
    record = {
        "usage": {"prompt_tokens": 2000, "output_tokens": 600},
        "estimate": {"prompt_tokens": 1000, "output_tokens": 1200},
    }
    (tmp_path / "episode_000000.json").write_text(json.dumps(record))
    point = {
        "usage": {"prompt_tokens": 300, "output_tokens": 300},
        "estimate": {"prompt_tokens": 100, "output_tokens": 100},
    }
    (tmp_path / "reasoning").mkdir()
    (tmp_path / "reasoning" / "episode_000000.json").write_text(
        json.dumps({"points": [point]})
    )
    base = {"episodes": 1, "models": ["gemini-3.8-flash"]}
    plain = estimate(EstimateConfig(**base))
    calibrated = estimate(EstimateConfig(calibrate=tmp_path, **base))
    assert calibrated.prompt_tokens["segment"] == pytest.approx(
        2 * plain.prompt_tokens["segment"], abs=1
    )
    assert calibrated.output_tokens["segment"] == pytest.approx(
        plain.output_tokens["segment"] / 2, abs=1
    )
    ratio = calibrated.prompt_tokens["reason"] / plain.prompt_tokens["reason"]
    assert ratio == pytest.approx(3, rel=0.01)


class Response:
    def __init__(self, text, finish="STOP"):
        from types import SimpleNamespace

        self.text = text
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=100, candidates_token_count=10, thoughts_token_count=5
        )
        self.candidates = [SimpleNamespace(finish_reason=SimpleNamespace(name=finish))]


class Models:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seeds = []

    def generate_content(self, model, contents, config):
        self.seeds.append(config.seed)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(responses):
    from types import SimpleNamespace

    return SimpleNamespace(models=Models(responses))


SCHEMA = prompt.response_schema(3, 1, ["S1"])


def _backend(client, retries):
    from vla_tools.annotate import backends

    return backends.GeminiBackend(
        backends.Settings("gemini-3.8-flash", max_output_tokens=64, retries=retries),
        client,
    )


def test_generate_retries_bad_json_with_new_seed_and_keeps_usage(monkeypatch):
    from vla_tools.annotate import backends

    monkeypatch.setattr(backends.time, "sleep", lambda _: None)
    client = _client([Response("{bad"), Response('{"segments": []}')])
    parsed, _, attempts = _backend(client, 2).generate([], SCHEMA, 7)
    assert parsed == {"segments": []} and len(attempts) == 2
    assert client.models.seeds[0] == 7 and client.models.seeds[1] != 7


def test_generate_does_not_retry_truncation(monkeypatch):
    from vla_tools.annotate import backends

    monkeypatch.setattr(backends.time, "sleep", lambda _: None)
    client = _client([Response("{cut", finish="MAX_TOKENS"), Response("{}")])
    with pytest.raises(backends.GenerationError) as error:
        _backend(client, 3).generate([], SCHEMA, 7)
    assert len(error.value.attempts) == 1 and error.value.raw == "{cut"


def test_generate_retries_transport_errors(monkeypatch):
    from vla_tools.annotate import backends

    class TransportError(Exception):
        pass

    class ReadTimeout(TransportError):
        pass

    monkeypatch.setattr(backends.time, "sleep", lambda _: None)
    client = _client([ReadTimeout("slow"), Response("{}")])
    assert _backend(client, 1).generate([], SCHEMA, 7)[0] == {}
    with pytest.raises(backends.GenerationError):
        _backend(_client([ValueError("bad request")]), 3).generate([], SCHEMA, 7)


def test_window_matches_lerobot_delta_indices():
    from vla_tools.annotate.history import HistoryOptions, Window, decision_points

    window = Window.from_options(
        HistoryOptions(history_frames=4, history_stride_s=0.5), fps=10
    )
    assert window.delta_indices() == [-15, -10, -5, 0]
    assert window.indices(7) == [
        0,
        0,
        2,
        7,
    ]  # clamped to the first frame, as LeRobot pads
    segments = [
        {"start_frame": 0, "end_frame": 24},
        {"start_frame": 25, "end_frame": 30},
    ]
    assert decision_points(segments, 10, 1.0) == [(0, 0), (10, 0), (20, 0), (25, 1)]
    assert decision_points(segments, 10, 0) == [(0, 0), (25, 1)]


def test_reason_estimate_counts_history_frames():
    base = {
        "episodes": 2,
        "episode_seconds": 10,
        "models": ["gemini-3.8-flash"],
        "stages": ["reason"],
    }
    short = estimate(EstimateConfig(history_frames=1, **base))
    long = estimate(EstimateConfig(history_frames=6, **base))
    assert long.images["reason"] == 6 * short.images["reason"]
    assert long.requests["reason"] == short.requests["reason"] == 2 * (10 + 2)
    assert (
        long.by_model["gemini-3.8-flash"]["reason"]["standard_usd"]
        > short.by_model["gemini-3.8-flash"]["reason"]["standard_usd"]
    )


def test_request_size_counts_base64_and_prompt():
    from vla_tools.annotate import media

    assert media.request_bytes(3, "ab") == 6
    assert media.request_bytes(15_000_000, "") > media.REQUEST_LIMIT_BYTES
