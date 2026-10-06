import numpy as np
import pytest
import torch
from vla_libero.sarm_rollout_data import (
    BalancedEpisodes,
    split_rollouts,
    window_indices,
)
from vla_libero.sarm_rollout_eval import predict_single_stage, summarize


def episode(index, success, split="train", length=10):
    return {
        "row": {
            "id": f"{split}_{index}_{success}",
            "episode_index": index,
            "success": success,
            "split": split,
            "source_demo": str(index),
            "state_sha256": str(index),
        },
        "progress": torch.linspace(0, 1 if success else 0.5, length),
    }


def test_sampler_balances_episodes_despite_duration_and_class_imbalance():
    episodes = [episode(i, True, length=10) for i in range(9)] + [
        episode(9, False, length=300)
    ]
    sampler = BalancedEpisodes(episodes, seed=3)
    counts = np.zeros(10)
    for _ in range(1000):
        selected = sampler.sample(16)
        assert sum(episodes[i]["row"]["success"] for i, _ in selected) == 8
        for index, frame in selected:
            assert 0 <= frame < len(episodes[index]["progress"])
            counts[index] += 1
    assert counts[-1] == 8000
    assert np.max(np.abs(counts[:-1] - 8000 / 9)) < 100


def test_windows_never_use_future_or_cross_episode_boundaries():
    assert window_indices(0, 20).tolist() == [0] * 9
    assert window_indices(19, 20, frame_gap=2).tolist() == list(range(3, 20, 2))
    with pytest.raises(ValueError):
        window_indices(20, 20)


def test_split_keeps_variants_together_and_rejects_leakage():
    episodes = [episode(0, True)] + [
        episode(i, outcome, "val") for i in range(1, 4) for outcome in (True, False)
    ]
    split = split_rollouts(episodes, 1)
    assert len(split["val"]) == 2 and len(split["test"]) == 4
    assert {ep["row"]["episode_index"] for ep in split["val"]} == {1}
    with pytest.raises(ValueError, match="leakage"):
        split_rollouts(episodes + [episode(1, True)], 1)


def test_physical_loss_matches_native_single_stage_inference():
    pytest.importorskip("lerobot")
    from lerobot.rewards.sarm.configuration_sarm import SARMConfig
    from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel

    config = SARMConfig(
        device="cpu",
        hidden_dim=32,
        num_heads=4,
        num_layers=1,
        n_obs_steps=2,
        max_rewind_steps=0,
        dropout=0,
    )
    model = SARMRewardModel(config).eval()
    batch = {
        "video_features": torch.randn(2, 3, 512),
        "text_features": torch.randn(2, 512),
        "state_features": torch.randn(2, 3, 32),
        "lengths": torch.tensor([3, 3]),
    }
    with torch.no_grad():
        prediction = predict_single_stage(model, batch)
        native = model.calculate_rewards(
            batch["text_features"],
            batch["video_features"],
            batch["state_features"],
            lengths=batch["lengths"],
            frame_index=2,
        )
    np.testing.assert_allclose(prediction.numpy(), native.reshape(-1), atol=1e-6)
    # Exact completion remains target one, rather than wrapping tau to zero.
    prediction = torch.tensor([0.8], requires_grad=True)
    torch.nn.functional.mse_loss(prediction, torch.ones(1)).backward()
    assert prediction.grad.item() < 0


def test_metrics_do_not_let_long_failures_hide_success_error():
    rows = []
    for name, length, success, target in (
        ("success", 2, True, 1),
        ("failure", 20, False, 0),
    ):
        for frame in range(length):
            rows.append(
                {
                    "episode_id": name,
                    "reset_state": name,
                    "condition": "clean",
                    "success": success,
                    "frame_index": frame,
                    "timestamp": frame / 20,
                    "duration": (length - 1) / 20,
                    "target": target,
                    "prediction": 0,
                }
            )
    metrics = summarize(rows, 0)
    assert metrics["mae"] == pytest.approx(2 / 22)
    assert metrics["balanced_outcome_episode_mae"] == pytest.approx(0.5)
    assert metrics["terminal"]["false_negative"] == 1
