from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vla_libero.sarm_cache import FeatureDataset, install_cached_encoder
from vla_libero.sarm_eval import summarize_predictions
from vla_libero.train_sarm import Config, install_processor_hook, native_config


def test_sarm_config_has_no_policy_rollouts_or_rewind_padding():
    cfg = native_config(Config(), [399, 725], "revision", Path("dataset"))
    assert cfg.policy is None and cfg.env is None
    assert cfg.is_reward_model_training
    assert cfg.reward_model.annotation_mode == "single_stage"
    assert cfg.reward_model.observation_delta_indices == list(range(-40, 41, 10))
    assert cfg.reward_model.max_rewind_steps == 0
    assert cfg.env_eval_freq == 0
    assert cfg.reward_model.push_to_hub is False


def test_cached_windows_keep_global_ids_and_never_cross_episodes():
    source = SimpleNamespace(
        meta=None,
        episodes=[399, 725],
        num_episodes=2,
        hf_dataset=None,
        absolute_to_relative_idx={},
    )
    payload = {
        "index": torch.tensor([100, 101, 900, 901]),
        "episode_index": torch.tensor([399, 399, 725, 725]),
        "frame_index": torch.tensor([0, 1, 0, 1]),
        "state": torch.arange(4.0)[:, None],
        "features": torch.arange(4.0)[:, None].expand(-1, 512).clone(),
        "tasks": ["drawer"] * 4,
    }
    cfg = native_config(Config(), [], "revision", Path("dataset")).reward_model
    dataset = FeatureDataset(source, payload, cfg)
    sample = dataset[2]
    assert sample["index"] == 900 and sample["episode_index"] == 725
    assert sample[cfg.state_key][:, 0].tolist() == [2] * 5 + [3] * 4
    assert sample[cfg.image_key].shape == (9, 1, 1, 512)
    sample[cfg.state_key].zero_()
    assert dataset[2][cfg.state_key][0, 0] == 2


def test_embedding_transport_is_exact_and_raw_images_use_native_encoder():
    step = SimpleNamespace(
        config=SimpleNamespace(image_dim=512),
        _encode_images_batch=lambda value: "native",
    )
    install_cached_encoder(step)
    features = np.random.default_rng(0).normal(size=(2, 9, 512)).astype("float32")
    actual = step._encode_images_batch(features[:, :, None, None, :])
    np.testing.assert_array_equal(actual.numpy(), features)
    assert step._encode_images_batch(np.zeros((2, 9, 3, 256, 256))) == "native"


def test_validation_disables_processor_augmentation_and_training_restores_it():
    from lerobot.rewards.sarm.processor_sarm import SARMEncodingProcessorStep

    step = object.__new__(SARMEncodingProcessorStep)

    class Pipeline:
        def __init__(self):
            self.steps = [step]

        def __call__(self, batch):
            return step.training

    trainer = SimpleNamespace(
        make_reward_pre_post_processors=lambda: (Pipeline(), None)
    )
    install_processor_hook(trainer)
    pre, _ = trainer.make_reward_pre_post_processors()
    assert pre({})
    with torch.no_grad():
        assert not pre({})
    assert pre({})


def test_metrics_reject_nonfinite_and_compare_time_baseline():
    rows = [
        {"episode_index": 725, "prediction": p, "target": t}
        for p, t in [(0.1, 0), (0.9, 1)]
    ]
    result = summarize_predictions(rows)
    assert result["mae"] == pytest.approx(0.1)
    assert result["mse"] == pytest.approx(0.01)
    assert result["constant_half_mse"] == 0.25
    with pytest.raises(ValueError):
        summarize_predictions(
            [{"episode_index": 725, "prediction": float("nan"), "target": 0}]
        )
