"""Reasoning SmolVLA on a tiny random SmolVLM, no downloads."""

import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("lerobot")

from lerobot.configs import FeatureType, PolicyFeature
from vla_libero.reasoning_smolvla import (
    modeling_reasoning_smolvla as modeling,
)
from vla_libero.reasoning_smolvla.configuration_reasoning_smolvla import (
    ReasoningSmolVLAConfig,
)
from vla_libero.reasoning_smolvla.text_targets import (
    TextTargets,
    encode,
    parse,
)

VOCAB = 120


class Tokenizer:
    """Character tokenizer over a small vocabulary."""

    bos_token_id = 1
    eos_token_id = 2
    fake_image_token_id = 4
    global_image_token_id = 5

    def convert_tokens_to_ids(self, token):
        return 3 if token == "<end_of_utterance>" else 0

    def encode(self, text, add_special_tokens=False):
        return [10 + ord(c) % 100 for c in text]

    def decode(self, ids):
        return "".join(
            chr(i - 10 + (0 if i - 10 >= 32 else 100)) for i in ids if i >= 10
        )


class Processor:
    tokenizer = Tokenizer()


def tiny_vlm_config():
    from transformers import SmolVLMConfig

    return SmolVLMConfig(
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 8,
        },
        text_config={
            "model_type": "llama",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": VOCAB,
            "head_dim": 16,
            "max_position_embeddings": 4096,
        },
        scale_factor=2,
        vocab_size=VOCAB,
    )


@pytest.fixture
def tiny(monkeypatch):
    from lerobot.policies.smolvla import smolvlm_with_expert as swe
    from transformers import SmolVLMForConditionalGeneration

    config = tiny_vlm_config()
    monkeypatch.setattr(swe.AutoConfig, "from_pretrained", lambda *a, **k: config)
    monkeypatch.setattr(
        swe.AutoProcessor, "from_pretrained", lambda *a, **k: Processor()
    )
    monkeypatch.setattr(
        swe.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *a, **k: SmolVLMForConditionalGeneration(config),
    )
    torch.manual_seed(0)
    return config


def policy_config(tmp_path, **overrides):
    record = {
        "episode_index": 0,
        "segments": [
            {
                "start_frame": 0,
                "end_frame": 4,
                "subtask": "Pick up the mug",
                "reasoning": [{"text": "The mug is left."}, {"text": "Mug on table."}],
            },
            {
                "start_frame": 5,
                "end_frame": 9,
                "subtask": "finish",
                "reasoning": [{"text": "Done."}],
            },
        ],
    }
    (tmp_path / "episode_000000.json").write_text(json.dumps(record))
    values = {
        "num_vlm_layers": 4,
        "chunk_size": 4,
        "n_action_steps": 4,
        "history_frames": 2,
        "history_stride": 1,
        "resize_imgs_with_padding": (32, 32),
        "max_text_tokens": 24,
        "max_decode_tokens": 24,
        "init_from": None,
        "text_annotations": str(tmp_path),
        "device": "cpu",
        "input_features": {
            "observation.images.image": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
            "observation.state": PolicyFeature(FeatureType.STATE, (8,)),
        },
        "output_features": {"action": PolicyFeature(FeatureType.ACTION, (7,))},
    }
    values.update(overrides)
    return ReasoningSmolVLAConfig(**values)


def batch(steps=3, size=2):
    return {
        "observation.images.image": torch.rand(size, steps, 3, 32, 32),
        "observation.images.image_is_pad": torch.tensor([[True, False, False]] * size),
        "observation.state": torch.randn(size, steps, 8),
        "action": torch.randn(size, 4, 7),
        "action_is_pad": torch.zeros(size, 4, dtype=torch.bool),
        "observation.language.tokens": torch.randint(10, 100, (size, 5)),
        "observation.language.attention_mask": torch.ones(size, 5, dtype=torch.bool),
        "episode_index": torch.zeros(size, dtype=torch.long),
        "frame_index": torch.tensor([1, 7][:size]),
    }


def test_history_delta_indices():
    config = ReasoningSmolVLAConfig(history_frames=6, history_stride=10, init_from=None)
    assert config.observation_delta_indices == [-60, -50, -40, -30, -20, -10, 0]
    assert ReasoningSmolVLAConfig(history_frames=0).observation_delta_indices == [0]


def test_expert_layers_keep_attention_parity():
    sources = [modeling.expert_source_layer(i) for i in range(32)]
    assert sources[:6] == [0, 1, 0, 1, 2, 3]
    assert sources[-2:] == [14, 15]
    assert all(s % 2 == i % 2 for i, s in enumerate(sources))


def test_sdpa_matches_eager(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(policy_config(tmp_path))
    model = policy.model.vlm_with_expert
    q = torch.randn(2, 5, 4, 16)
    k = torch.randn(2, 7, 2, 16)
    v = torch.randn(2, 7, 2, 16)
    mask = torch.rand(2, 5, 7) > 0.3
    mask[:, :, 0] = True
    eager = model.eager_attention_forward(mask, 2, 16, q, k, v)
    sdpa = modeling.sdpa_attention(mask, 2, 16, q, k, v)
    torch.testing.assert_close(sdpa, eager, rtol=1e-4, atol=1e-5)


def test_text_targets_and_encoding(tmp_path):
    policy_config(tmp_path)  # writes the record
    targets = TextTargets.load(tmp_path)
    rng = random.Random(0)
    assert targets.at(0, 6).subtask == "finish"
    reasoning, subtask = targets.sample(0, 2, rng)
    assert subtask == "Pick up the mug" and reasoning in (
        "The mug is left.",
        "Mug on table.",
    )
    assert targets.sample(0, 2, rng, subtask_dropout=1.0) == ("", "")
    assert targets.sample(0, 2, rng, reasoning_dropout=1.0)[0] == ""
    ids, parts = encode(Tokenizer(), "long reasoning " * 10, "Pick", 20, 3)
    assert (
        len(ids) == 20 and ids[-1] == 3 and parts.count(2) == len("Subtask: Pick") + 1
    )
    ids, parts = encode(Tokenizer(), "", "Pick up the mug", 6, 3)
    assert len(ids) == 6 and ids[-1] == 3 and set(parts) == {2}
    assert parse("Reasoning: x y\nSubtask: Pick it") == ("x y", "Pick it")


@pytest.mark.parametrize("samples", [1, 3])
def test_insulation_splits_the_gradients(tiny, tmp_path, samples):
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(
            tmp_path,
            reasoning_dropout=0.0,
            subtask_dropout=0.0,
            flow_samples=samples,
        )
    )
    policy.train()
    data = batch()
    images, masks = policy.prepare_images(data)
    assert len(images) == 3 and not masks[0].any() and masks[-1].all()
    ids, mask, target, _ = policy._text_batch(data, "cpu")
    state = policy.prepare_state(data)
    actions = modeling.pad_vector(data["action"], policy.config.max_action_dim)
    args = (
        images,
        masks,
        data["observation.language.tokens"],
        data["observation.language.attention_mask"],
        state,
        actions,
    )

    def grads():
        vlm = [
            p.grad
            for n, p in policy.model.vlm_with_expert.vlm.named_parameters()
            if "text_model.layers" in n
        ]
        expert = [p.grad for p in policy.model.vlm_with_expert.lm_expert.parameters()]
        norm = lambda gs: sum(float(g.abs().sum()) for g in gs if g is not None)
        return norm(vlm), norm(expert)

    losses, hidden = policy.model.forward(*args, text_ids=ids, text_mask=mask)
    losses.mean().backward()
    vlm, expert = grads()
    assert vlm == 0 and expert > 0  # flow loss stops at the expert
    policy.zero_grad(set_to_none=True)
    losses, hidden = policy.model.forward(*args, text_ids=ids, text_mask=mask)
    logits = policy.model.text_logits(hidden)
    torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), target, ignore_index=-100
    ).backward()
    vlm, expert = grads()
    assert vlm > 0 and expert == 0  # text loss stops at the VLM


def model_inputs(policy, data):
    images, masks = policy.prepare_images(data)
    ids, mask, _, _ = policy._text_batch(data, "cpu")
    return (
        images,
        masks,
        data["observation.language.tokens"],
        data["observation.language.attention_mask"],
        policy.prepare_state(data),
        modeling.pad_vector(data["action"], policy.config.max_action_dim),
    ), {"text_ids": ids, "text_mask": mask}


@pytest.mark.parametrize("insulate", [True, False])
def test_flow_samples_match_separate_passes(tiny, tmp_path, insulate):
    torch.manual_seed(0)
    config = policy_config(
        tmp_path,
        reasoning_dropout=0.0,
        subtask_dropout=0.0,
        knowledge_insulation=insulate,
        flow_samples=3,
    )
    policy = modeling.ReasoningSmolVLAPolicy(config).eval()
    with torch.no_grad():
        nn = torch.nn
        nn.init.normal_(policy.model.state_to_expert.weight, std=0.1)
    data = batch()
    args, text = model_inputs(policy, data)
    actions = args[-1]
    noise = torch.randn(2, 3, *actions.shape[1:])
    time = torch.rand(2, 3) * 0.9 + 0.05
    with torch.no_grad():
        joint, hidden = policy.model.forward(*args, **text, noise=noise, time=time)
        policy.model.config.flow_samples = 1
        single = []
        for j in range(3):
            losses, alone = policy.model.forward(
                *args, **text, noise=noise[:, j], time=time[:, j]
            )
            single.append(losses)
    torch.testing.assert_close(joint, torch.stack(single).mean(0), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(hidden, alone, rtol=1e-4, atol=1e-5)


def test_flow_sample_draws_are_stratified_and_antithetic(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(policy_config(tmp_path))
    time = policy.model.sample_flow_time(500, 4, "cpu")
    assert time.shape == (500, 4) and (time > 0).all() and (time <= 1).all()
    strata = ((time - 0.001) / 0.999).pow(1.5).mul(4).floor().sort(dim=1).values
    assert (strata == torch.arange(4.0)).all()
    noise = policy.model.sample_flow_noise(3, 4, (5, 2), "cpu")
    assert noise.shape == (3, 4, 5, 2)
    torch.testing.assert_close(noise[:, 2:], -noise[:, :2])


def test_policy_forward_and_acting(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(policy_config(tmp_path))
    policy.train()
    loss, logs = policy.forward(batch())
    loss.backward()
    assert (
        torch.isfinite(loss) and {"flow_loss", "text_loss", "subtask_ce"} <= logs.keys()
    )

    policy.eval()
    policy.reset()
    single = {
        k: v[:, -1] if k.startswith("observation.images.image") and v.ndim == 5 else v
        for k, v in batch(size=1).items()
    }
    single.pop("observation.images.image_is_pad")
    single["observation.state"] = single["observation.state"][:, -1]
    policy.text_trace = []
    action = policy.select_action(single)
    assert action.shape == (1, 7)
    (row,) = policy.text_trace
    assert row["env"] == 0 and row["step"] == 0 and row["tokens"] >= 0
    assert {"subtask", "reasoning", "decode_s"} <= row.keys()
    assert policy.model.last_text is None
    assert len(policy._history["observation.images.image"]) == 1
    policy.select_action(single)  # from the queued chunk: no new text
    assert len(policy.text_trace) == 1

    policy.config.eval_text = False
    policy.reset()
    policy.text_trace.clear()
    assert policy.select_action(single).shape == (1, 7)
    assert policy.text_trace == []


def test_inference_history_pads_before_the_episode_start(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(policy_config(tmp_path, history_stride=2))
    frame = {"observation.images.image": torch.rand(1, 3, 32, 32)}
    first = policy._with_history(frame, store=True)
    assert first["observation.images.image"].shape == (1, 3, 3, 32, 32)
    assert first["observation.images.image_is_pad"].tolist() == [[True, True, False]]
    for _ in range(2):
        later = policy._with_history(frame, store=True)
    assert later["observation.images.image_is_pad"].tolist() == [[True, False, False]]
    peek = policy._with_history(frame, store=False)
    assert len(policy._history["observation.images.image"]) == 3
    assert peek["observation.images.image_is_pad"].tolist() == [[True, False, False]]


def test_text_batch_leaves_the_end_token_out_of_the_context(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(tmp_path, reasoning_dropout=0.0, subtask_dropout=0.0)
    )
    ids, mask, target, _ = policy._text_batch(batch(), "cpu")
    n = int(mask[0].sum())
    assert ids[0, 0] == policy.model.start_id
    assert target[0, n - 1] == policy.model.end_id and (target[0, :n] != -100).all()
    assert (ids[0, 1:n] == target[0, : n - 1]).all()


def test_text_training_without_records_fails(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(tmp_path, text_annotations=str(tmp_path / "missing"))
    )
    policy.train()
    with pytest.raises(FileNotFoundError):
        policy.forward(batch())


def test_actions_only_mode_keeps_stock_training(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(tmp_path, text=False, knowledge_insulation=False)
    )
    loss, logs = policy.forward(batch())
    loss.backward()
    assert "text_loss" not in logs
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in policy.model.vlm_with_expert.vlm.named_parameters()
        if "text_model.layers.0." in n
    )
    policy.eval()
    single = {k: v[:, -1] if v.ndim == 5 else v for k, v in batch(size=1).items()}
    single["observation.state"] = single["observation.state"][:, -1]
    assert policy.select_action(single).shape == (1, 7)


def test_base_weights_fill_the_deeper_expert(tiny, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    deep = modeling.ReasoningSmolVLAPolicy(policy_config(tmp_path))
    base = {
        "model.vlm_with_expert.lm_expert.layers.0.mlp.up_proj.weight": torch.full_like(
            deep.state_dict()[
                "model.vlm_with_expert.lm_expert.layers.0.mlp.up_proj.weight"
            ],
            7.0,
        ),
        "model.state_proj.bias": torch.full_like(
            deep.state_dict()["model.state_proj.bias"], 3.0
        ),
    }
    path = tmp_path / "model.safetensors"
    save_file(base, str(path))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name: str(path))
    report = modeling.load_base_weights(deep, "local/base")
    state = deep.state_dict()
    assert (
        report["copied"] == 3
    )  # expert layer 0 -> layers 0 and 2, plus the state projection
    for i in (0, 2):
        assert (
            state[f"model.vlm_with_expert.lm_expert.layers.{i}.mlp.up_proj.weight"] == 7
        ).all()
    assert not (
        state["model.vlm_with_expert.lm_expert.layers.1.mlp.up_proj.weight"] == 7
    ).all()


def test_checkpoint_load_skips_the_base_weights(tiny, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        modeling,
        "load_base_weights",
        lambda policy, repo: (
            calls.append(repo)
            or {
                "copied": 0,
                "skipped": [],
            }
        ),
    )
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(tmp_path, init_from="local/base")
    )
    assert calls == ["local/base"]
    policy.save_pretrained(tmp_path / "checkpoint")
    loaded = modeling.ReasoningSmolVLAPolicy.from_pretrained(tmp_path / "checkpoint")
    assert calls == ["local/base"] and loaded.config.init_from == "local/base"
    torch.testing.assert_close(
        loaded.model.state_to_expert.weight, policy.model.state_to_expert.weight
    )


def test_decoding_must_cover_the_training_block(tmp_path):
    with pytest.raises(ValueError, match="max_decode_tokens"):
        policy_config(tmp_path, max_decode_tokens=6)


def test_training_runs_lerobot_env_evals(tmp_path):
    import draccus
    from lerobot.configs.train import TrainPipelineConfig
    from vla_libero.train_reasoning import Config, native_args

    (tmp_path / "episode_000000.json").write_text("{}")
    base = {
        "dataset_root": tmp_path,
        "text_annotations": tmp_path,
        "output": tmp_path / "out",
    }
    cfg = draccus.parse(TrainPipelineConfig, args=native_args(Config(**base)))
    assert cfg.env.type == "libero" and cfg.env_eval_freq == 5000
    assert cfg.env.task == "split:probe" and cfg.env.observation_height == 256
    assert cfg.eval.n_episodes == 4 and cfg.eval.batch_size == 2
    off = native_args(Config(**base, rollout_eval_freq=0))
    assert not any(arg.startswith("--env.") for arg in off)
    with pytest.raises(ValueError, match="Eval budgets"):
        native_args(Config(**base, eval_envs=0))
    with pytest.raises(ValueError, match="Unknown eval preset"):
        native_args(Config(**base, eval_preset="nope"))


def test_batched_vision_matches_per_image_calls(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(tmp_path, vision_bfloat16=False)
    ).eval()
    data = batch()
    images, masks = policy.prepare_images(data)
    lang = (
        data["observation.language.tokens"],
        data["observation.language.attention_mask"],
    )
    state = policy.prepare_state(data)
    model = policy.model
    with torch.no_grad():
        batched = model.embed_prefix(images, masks, *lang, state=state)
        single = modeling.VLAFlowMatching.embed_prefix(
            model, images, masks, *lang, state=state
        )
    assert "embed_image" not in vars(model.vlm_with_expert)
    for a, b in zip(batched, single, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_frozen_vision_encoder_is_bfloat16(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(policy_config(tmp_path))
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    assert vlm.vision_model.embeddings.patch_embedding.weight.dtype == torch.bfloat16
    assert next(vlm.connector.parameters()).dtype == torch.float32
    assert next(vlm.text_model.parameters()).dtype == torch.float32


def test_vision_calls_group_by_shape_and_limit(tiny, tmp_path):
    policy = modeling.ReasoningSmolVLAPolicy(
        policy_config(tmp_path, vision_bfloat16=False, vision_batch=5)
    ).eval()
    calls = []
    original = policy.model.vlm_with_expert.embed_image

    def spy(image):
        calls.append(tuple(image.shape))
        return original(image)

    policy.model.vlm_with_expert.embed_image = spy
    images = [torch.rand(2, 3, 32, 32) for _ in range(3)] + [torch.rand(2, 3, 16, 16)]
    with torch.no_grad():
        out = policy.model.encode_images(images)
        alone = [original(image) for image in images]
    assert [c[0] for c in calls] == [4, 2, 2] and calls[-1][2] == 16
    for a, b in zip(out, alone, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_checkpoint_retention_keeps_recent_and_milestones(tmp_path):
    from vla_libero.train_reasoning import prune_checkpoints

    for step in (5000, 10000, 15000, 20000, 25000, 30000, 35000):
        (tmp_path / f"{step:06d}").mkdir()
    (tmp_path / "last").symlink_to(tmp_path / "035000")
    prune_checkpoints(tmp_path, tmp_path / "035000", keep_every=20000)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "020000",
        "030000",
        "035000",
        "last",
    ]
    # A rewound run keeps the checkpoint it just wrote and the abandoned later ones.
    (tmp_path / "025000").mkdir()
    (tmp_path / "last").unlink()
    (tmp_path / "last").symlink_to(tmp_path / "025000")
    prune_checkpoints(tmp_path, tmp_path / "025000", keep_every=20000)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "020000",
        "025000",
        "030000",
        "035000",
        "last",
    ]


def test_resume_can_extend_the_run(tmp_path):
    from vla_libero.train_reasoning import Config, resume_args

    saved = tmp_path / "out/checkpoints/last/pretrained_model/train_config.json"
    saved.parent.mkdir(parents=True)
    saved.write_text("{}")
    args = resume_args(Config(output=tmp_path / "out", steps=60, save_freq=20))
    assert "--resume=true" in args and "--steps=60" in args and "--save_freq=20" in args


def test_heldout_check_reads_the_dataset_tasks(tmp_path, monkeypatch):
    import pandas as pd
    from vla_libero import sim_eval
    from vla_libero.train_reasoning import check_heldout, dataset_instructions

    (tmp_path / "meta").mkdir()
    pd.DataFrame(
        {"task_index": [0, 1]}, index=["turn on the stove", "open the drawer"]
    ).to_parquet(tmp_path / "meta/tasks.parquet")
    assert dataset_instructions(tmp_path) == ["turn on the stove", "open the drawer"]
    monkeypatch.setattr(sim_eval, "libero_language", lambda suite, i: f"task {i}")
    check_heldout(tmp_path)
    monkeypatch.setattr(
        sim_eval,
        "libero_language",
        lambda suite, i: "open the drawer" if i == 0 else f"task {i}",
    )
    with pytest.raises(ValueError, match=r"libero_90\[0\]"):
        check_heldout(tmp_path)
