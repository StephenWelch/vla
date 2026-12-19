"""Claude and OpenAI annotator backends, provider dispatch and pixel-based prices."""

from types import SimpleNamespace

import pytest
from vla_tools.annotate import backends, pricing, prompt
from vla_tools.annotate.estimate import EstimateConfig, estimate

SCHEMA = prompt.reason_schema(3, 2, ["S1", "S2"])
ITEMS = [backends.Text("look"), backends.Image(b"\xff\xd8jpeg")]
GOOD = '{"memory": "m", "traces": [], "inferable": "yes", "visible_subtask": 1}'


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def claude_response(text, stop="end_turn", thinking=5):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking"),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop,
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=40,
            cache_read_input_tokens=20,
            cache_creation_input_tokens=0,
            output_tokens_details=SimpleNamespace(thinking_tokens=thinking),
        ),
    )


def openai_response(text, incomplete=None, refusal=False):
    part = SimpleNamespace(type="refusal" if refusal else "output_text")
    return SimpleNamespace(
        output_text=text,
        output=[SimpleNamespace(content=[part])],
        incomplete_details=SimpleNamespace(reason=incomplete) if incomplete else None,
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=50,
            input_tokens_details=SimpleNamespace(cached_tokens=10),
            output_tokens_details=SimpleNamespace(reasoning_tokens=30),
        ),
    )


def settings(model, **kwargs):
    return backends.Settings(model, max_output_tokens=256, **kwargs)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(backends.time, "sleep", lambda _: None)


def test_make_backend_dispatches_on_provider():
    fake = object()
    assert isinstance(
        backends.make_backend(settings("claude-opus-5-5"), fake), backends.ClaudeBackend
    )
    assert isinstance(
        backends.make_backend(settings("gpt-6.2-astra"), fake), backends.OpenAIBackend
    )
    assert isinstance(
        backends.make_backend(settings("gemini-3.8-flash"), fake),
        backends.GeminiBackend,
    )
    with pytest.raises(KeyError):
        backends.make_backend(settings("no-such-model"), fake)


def test_strict_schema_closes_objects_and_drops_limits():
    strict = backends.strict_schema(prompt.response_schema(3, 2, ["S1"]))
    segment = strict["properties"]["segments"]["items"]
    assert strict["additionalProperties"] is False
    assert segment["additionalProperties"] is False
    assert set(segment["required"]) == {"subtask", "start_s", "end_s", "reasoning"}
    assert "minimum" not in segment["properties"]["subtask"]
    assert "minItems" not in segment["properties"]["reasoning"]
    assert segment["properties"]["reasoning"]["items"]["additionalProperties"] is False


def test_claude_request_and_usage():
    messages = Recorder([claude_response(GOOD)])
    backend = backends.ClaudeBackend(
        settings("claude-opus-5-5", thinking_level="minimal"),
        SimpleNamespace(messages=messages),
    )
    parsed, _, attempts = backend.generate(ITEMS, SCHEMA, seed=3)
    request = messages.requests[0]
    assert parsed["memory"] == "m"
    assert request["output_config"]["effort"] == "low"  # minimal -> nearest supported
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in request and "thinking" not in request
    image = request["messages"][0]["content"][1]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/jpeg"
    assert attempts[0] == backends.Usage(120, 40, 5, 20)


def test_claude_truncation_and_refusal_are_not_retried():
    for stop, message in (("max_tokens", "max_output_tokens"), ("refusal", "declined")):
        messages = Recorder([claude_response("{cut", stop), claude_response(GOOD)])
        backend = backends.ClaudeBackend(
            settings("claude-opus-5-5", retries=3), SimpleNamespace(messages=messages)
        )
        with pytest.raises(backends.GenerationError, match=message) as error:
            backend.generate(ITEMS, SCHEMA, None)
        assert len(error.value.attempts) == 1


def test_openai_request_usage_and_retry():
    class RateLimitError(Exception):  # shaped like openai.RateLimitError
        status_code = 429
        code = "rate_limit_exceeded"

    responses = Recorder([RateLimitError("slow down"), openai_response(GOOD)])
    backend = backends.OpenAIBackend(
        settings("gpt-6.2-astra", thinking_level="medium", media_resolution="low"),
        SimpleNamespace(responses=responses),
    )
    parsed, _, attempts = backend.generate(ITEMS, SCHEMA, None)
    request = responses.requests[-1]
    assert parsed["inferable"] == "yes"
    assert request["reasoning"] == {"effort": "medium"}
    assert request["text"]["format"]["strict"] is True
    assert request["store"] is False and "temperature" not in request
    image = request["input"][0]["content"][1]
    assert image["detail"] == "low" and image["image_url"].startswith(
        "data:image/jpeg;base64,"
    )
    assert attempts == [backends.Usage(120, 50, 30, 10)]


def test_openai_truncation_and_refusal():
    for response, message in (
        (openai_response("{cut", incomplete="max_output_tokens"), "max_output_tokens"),
        (openai_response("", refusal=True), "declined"),
    ):
        backend = backends.OpenAIBackend(
            settings("gpt-6.2-astra", retries=2),
            SimpleNamespace(responses=Recorder([response, openai_response(GOOD)])),
        )
        with pytest.raises(backends.GenerationError, match=message):
            backend.generate(ITEMS, SCHEMA, None)


def test_frames_only_providers_reject_video():
    video = [backends.Video(b"mp4", 4.0)]
    for model in ("claude-sonnet-5-5", "gpt-6.2-sol"):
        backend = backends.make_backend(settings(model), object())
        with pytest.raises(ValueError, match="--mode frames"):
            backend.generate(video, SCHEMA, None)
    with pytest.raises(ValueError, match="--mode frames"):
        pricing.media_tokens("claude", "video", "low", 10)


def test_pixel_based_image_tokens():
    # Claude: 28 px patches.
    assert pricing.image_tokens("claude", "low", (256, 256)) == 100
    assert pricing.image_tokens("claude", "low", (1920, 1080)) == 69 * 39
    # OpenAI: 32 px patches x 1.2, matching the published worked examples.
    assert pricing.image_tokens("openai", "high", (1024, 1024)) == 1229
    assert pricing.image_tokens("openai", "high", (2048, 2048)) == 3000
    assert pricing.image_tokens("openai", "high", (4096, 512)) == 2458
    assert pricing.image_tokens("openai", "low", (2048, 1024)) == round(16 * 8 * 1.2)
    # Gemini ignores pixels.
    assert pricing.image_tokens("gemini-3", "low", (4000, 3000)) == 280


def test_effort_maps_to_nearest_supported_level():
    assert pricing.lookup("gemini-3.8-flash").effort("minimal") == "minimal"
    assert pricing.lookup("gemini-3.8-flash").effort("max") == "high"
    assert pricing.lookup("gpt-6.2-astra").effort("none") == "low"
    assert pricing.lookup("claude-opus-5-5").effort(None) is None
    with pytest.raises(ValueError):
        pricing.lookup("claude-opus-5-5").effort("turbo")


def test_estimate_prices_every_provider_and_frames_for_non_video_models():
    models = ["gemini-3.8-flash", "claude-haiku-5-5", "gpt-6.2-astra"]
    totals = estimate(
        EstimateConfig(
            episodes=3, episode_seconds=10, models=models, mode="video", aspect=1.0
        )
    )
    for model in models:
        for stage in ("segment", "reason"):
            assert totals.by_model[model][stage]["standard_usd"] > 0
            assert (
                totals.by_model[model][stage]["batch_usd"]
                < totals.by_model[model][stage]["standard_usd"]
            )
    # Bigger frames cost more for pixel-billed models only.
    big = estimate(
        EstimateConfig(episodes=3, episode_seconds=10, models=models, height=1024)
    )
    assert (
        big.by_model["claude-haiku-5-5"]["reason"]["standard_usd"]
        > (totals.by_model["claude-haiku-5-5"]["reason"]["standard_usd"])
    )
    assert big.by_model["gemini-3.8-flash"]["reason"]["standard_usd"] == pytest.approx(
        totals.by_model["gemini-3.8-flash"]["reason"]["standard_usd"]
    )


def test_dataset_frame_sizes(tmp_path):
    from vla_tools.annotate.dataset import _size, scaled_size

    assert _size(
        {"shape": [480, 640, 3], "names": ["height", "width", "channels"]}
    ) == (
        640,
        480,
    )
    assert _size({"shape": [3, 480, 640]}) == (640, 480)
    assert scaled_size((640, 480), 256) == (341, 256)
    assert scaled_size((128, 128), 256) == (128, 128)


def test_overloaded_and_server_errors_are_retried():
    class OverloadedError(Exception):  # Anthropic 529
        status_code = 529

    class BadRequest(Exception):
        status_code = 400
        code = "invalid_request"

    messages = Recorder([OverloadedError("busy"), claude_response(GOOD)])
    backend = backends.ClaudeBackend(
        settings("claude-haiku-5-5", retries=2), SimpleNamespace(messages=messages)
    )
    assert backend.generate(ITEMS, SCHEMA, None)[0]["memory"] == "m"
    assert backends._retryable(OverloadedError()) and not backends._retryable(
        BadRequest()
    )


def test_gemini_pro_has_no_minimal_level():
    assert pricing.lookup("gemini-3.1-pro-preview").effort("minimal") == "low"
    assert pricing.lookup("gemini-3.5-flash-lite").effort("minimal") == "minimal"


def test_calibration_applies_only_to_the_sampled_model(tmp_path):
    record = {
        "model": "claude-haiku-5-5",
        "usage": {"prompt_tokens": 2000, "output_tokens": 600},
        "estimate": {"prompt_tokens": 1000, "output_tokens": 1200},
    }
    (tmp_path / "episode_000000.json").write_text(__import__("json").dumps(record))
    base = {
        "episodes": 1,
        "models": ["claude-haiku-5-5", "gpt-6-luna"],
        "stages": ["segment"],
        "mode": "frames",
    }
    plain = estimate(EstimateConfig(**base))
    calibrated = estimate(EstimateConfig(calibrate=tmp_path, **base))
    assert calibrated.calibrated == {"segment": ["claude-haiku-5-5"]}
    haiku = calibrated.by_model["claude-haiku-5-5"]["segment"]["standard_usd"]
    assert haiku != pytest.approx(
        plain.by_model["claude-haiku-5-5"]["segment"]["standard_usd"]
    )
    assert calibrated.by_model["gpt-6-luna"]["segment"]["standard_usd"] == (
        pytest.approx(plain.by_model["gpt-6-luna"]["segment"]["standard_usd"])
    )
