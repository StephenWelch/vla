import numpy as np
import pytest
from vla_libero.collect_rollouts import (
    Config,
    perturb,
    physical_progress,
    selected_resets,
)
from vla_libero.inspect_rollouts import audit_episode


def test_physical_progress_can_regress_and_does_not_force_terminal_success():
    np.testing.assert_allclose(
        physical_progress([0, -0.07, -0.035, -0.14, -0.16, 0.01], -0.14),
        [0, 0.5, 0.25, 1, 1, 0],
    )
    with pytest.raises(ValueError):
        physical_progress(0, 0.14)


def test_collection_shards_cover_each_new_reset_once():
    for split, size, skip in (("train", 34, 7), ("val", 9, 3)):
        selected = []
        for shard in range(3):
            config = Config(
                skip_train_resets=7, skip_val_resets=3, num_shards=3, shard_index=shard
            )
            selected.extend(selected_resets(list(range(size)), config, split))
        assert sorted(selected) == list(range(skip, size))


def test_pause_preserves_grip_and_has_exact_boundaries():
    config = Config(pause_start=2, pause_steps=3)
    action = np.array([0.2] * 6 + [-0.8])
    rng = np.random.default_rng(10)
    for step in (1, 5):
        result, active = perturb(action, "paused", step, rng, config)
        np.testing.assert_allclose(result, action)
        assert not active
    for step in (2, 4):
        result, active = perturb(action, "paused", step, rng, config)
        np.testing.assert_allclose(result, [0] * 6 + [-0.8])
        assert active
    np.testing.assert_allclose(action, [0.2] * 6 + [-0.8])


def test_noise_is_reproducible_clipped_and_preserves_grip():
    config = Config(noise_std=10)
    action = np.array([0.5] * 6 + [1])
    first, active = perturb(action, "noisy", 0, np.random.default_rng(9), config)
    second, _ = perturb(action, "noisy", 0, np.random.default_rng(9), config)
    np.testing.assert_array_equal(first, second)
    assert active and first[-1] == 1 and np.max(np.abs(first)) <= 1
    assert not np.allclose(first, action)


def test_audit_detects_misaligned_success_and_missing_terminal_frame(tmp_path):
    import h5py

    row = {
        "id": "test",
        "steps": 2,
        "open_threshold": -0.14,
        "control_freq": 20,
        "success": True,
        "terminated": True,
        "truncated": False,
        "final_progress": 1,
        "condition": "clean",
    }
    with h5py.File(tmp_path / "episode.h5", "w") as file:
        data = {
            "action": np.zeros((2, 7)),
            "policy_action": np.zeros((2, 7)),
            "intervention": [False, False],
            "reward": [0, 1],
            "observation/state": np.zeros((3, 8)),
            "observation/simulator_state": np.zeros((3, 11)),
            "observation/drawer_qpos": [0, -0.07, -0.15],
            "observation/success": [False, False, True],
            "observation/progress": [0, 0.5, 1],
            "observation/timestamp": [0, 0.05, 0.1],
            "observation/images/image": np.zeros((3, 256, 256, 3), dtype=np.uint8),
        }
        for key, value in data.items():
            file.create_dataset(key, data=value)
        assert audit_episode(file, row)["max_progress"] == 1
        file["observation/success"][:] = [False, True, True]
        with pytest.raises(AssertionError):
            audit_episode(file, row)
        file["observation/success"][:] = [False, False, True]
        del file["observation/state"]
        file.create_dataset("observation/state", data=np.zeros((2, 8)))
        with pytest.raises(ValueError, match="Observation alignment"):
            audit_episode(file, row)
