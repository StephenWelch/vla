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
    }
    one = estimate(EstimateConfig(episodes=10, camera_count=1, **base))
    more = estimate(EstimateConfig(episodes=20, camera_count=2, **base))
    assert one.frames_sent == 10 * 40
    assert more.frames_sent == 4 * one.frames_sent
    assert (
        more.by_model["gemini-3.8-flash"]["standard_usd"]
        > one.by_model["gemini-3.8-flash"]["standard_usd"]
    )
    cost = one.by_model["gemini-3.8-flash"]
    assert cost["batch_usd"] == pytest.approx(cost["standard_usd"] / 2)
    expected = (one.prompt_tokens * 0.75 + one.output_tokens * 3.75) / 1e6
    assert cost["standard_usd"] == pytest.approx(expected)


def test_estimate_calibrates_from_sample(tmp_path):
    record = {
        "usage": {"prompt_tokens": 2000, "output_tokens": 600},
        "estimate": {"prompt_tokens": 1000, "output_tokens": 1200},
    }
    (tmp_path / "episode_000000.json").write_text(json.dumps(record))
    base = {"episodes": 1, "models": ["gemini-3.8-flash"]}
    plain = estimate(EstimateConfig(**base))
    calibrated = estimate(EstimateConfig(calibrate=tmp_path, **base))
    assert calibrated.prompt_tokens == pytest.approx(2 * plain.prompt_tokens, abs=1)
    assert calibrated.output_tokens == pytest.approx(plain.output_tokens / 2, abs=1)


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


def _config():
    from vla_tools.annotate import gemini

    return gemini.generation_config(
        prompt.response_schema(3, 1, ["S1"]), 1.0, 7, "low", "low", 64
    )


def test_generate_retries_bad_json_with_new_seed_and_keeps_usage(monkeypatch):
    from vla_tools.annotate import gemini

    monkeypatch.setattr(gemini.time, "sleep", lambda _: None)
    client = _client([Response("{bad"), Response('{"segments": []}')])
    parsed, _, attempts = gemini.generate(client, "m", [], _config(), retries=2)
    assert parsed == {"segments": []} and len(attempts) == 2
    assert client.models.seeds[0] == 7 and client.models.seeds[1] != 7


def test_generate_does_not_retry_truncation(monkeypatch):
    from vla_tools.annotate import gemini

    monkeypatch.setattr(gemini.time, "sleep", lambda _: None)
    client = _client([Response("{cut", finish="MAX_TOKENS"), Response("{}")])
    with pytest.raises(gemini.GenerationError) as error:
        gemini.generate(client, "m", [], _config(), retries=3)
    assert len(error.value.attempts) == 1 and error.value.raw == "{cut"


def test_generate_retries_transport_errors(monkeypatch):
    from vla_tools.annotate import gemini

    class TransportError(Exception):
        pass

    class ReadTimeout(TransportError):
        pass

    monkeypatch.setattr(gemini.time, "sleep", lambda _: None)
    client = _client([ReadTimeout("slow"), Response("{}")])
    assert gemini.generate(client, "m", [], _config(), retries=1)[0] == {}
    with pytest.raises(gemini.GenerationError):
        gemini.generate(
            _client([ValueError("bad request")]), "m", [], _config(), retries=3
        )


def test_request_size_counts_base64_and_prompt():
    from vla_tools.annotate import media

    assert media.request_bytes(3, "ab") == 6
    assert media.request_bytes(15_000_000, "") > media.REQUEST_LIMIT_BYTES
