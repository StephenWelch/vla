"""Reference protocol sampling, batched initialization, and metric semantics."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from ocbench_mjwarp.evaluation.eval_protocol import (
    random_seeds,
    reference_metrics,
    suite,
)


def test_seed_suite_is_unique_reproducible_and_batch_independent():
    seeds = random_seeds(2027, 200)
    assert len(set(seeds)) == 200
    assert all(0 <= seed < 2**32 for seed in seeds)
    assert random_seeds(2027, 201)[:200] == seeds
    assert random_seeds(2028, 200) != seeds
    # Golden prefix from pinned upstream make_collection_seeds after actor RNG draw.
    assert seeds[:4] == [2886009545, 1829553405, 3838900491, 203640020]


def test_random_suite_never_selects_imported_validation_states(tmp_path):
    from ocbench_mjwarp.evaluation.evaluate import EvalConfig

    config = EvalConfig(checkpoint=tmp_path, output=tmp_path, dataset=tmp_path)
    rows = [{"seed": 77, "dataset_split": "val", "seed_kind": "replay_id"}]
    assert suite(config, rows) == random_seeds(2027, 200)
    assert suite(replace(config, protocol="dataset", episodes=1), rows) == [77]
    with pytest.raises(ValueError, match="unique"):
        suite(replace(config, seeds=[1] * 200), rows)


def record(success, steps, *, failure=False, healthy=True):
    return {
        "success": success,
        "failure": failure,
        "healthy": healthy,
        "episode.final_reward": float(success),
        "episode.return": float(success),
        "episode.length": steps,
        "episode.duration": steps / 100,
    }


def test_reference_metrics_use_native_outcomes_and_reference_formulas():
    rows = [record(True, 100), record(True, 200), record(False, 2500)]
    rows[0]["audited_success"] = False
    values = reference_metrics(rows, 2500)
    assert values["success"] == pytest.approx(2 / 3)
    assert values["failure"] == 0  # Timeouts are not native failure flags.
    assert values["healthy"] == 1
    assert values["mean_steps"] == pytest.approx(2800 / 3)
    assert values["mean_success_steps"] == 150
    assert values["throughput"] == pytest.approx((2 / 3) * 2500 / (2800 / 3))
    assert values["success_weighted_speed"] == pytest.approx((2 / 3) * 2500 / 150)
    zero = reference_metrics(
        [record(False, 2500), record(False, 50, failure=True, healthy=False)], 2500
    )
    assert np.isnan(zero["mean_success_steps"])
    assert zero["success_weighted_speed"] == zero["throughput"] == 0
    assert zero["failure"] == zero["healthy"] == 0.5


@pytest.mark.parametrize("batch_size", [3, 4, 8])
def test_batched_reference_evaluation_uses_all_200_fresh_resets(
    tmp_path, monkeypatch, batch_size
):
    from lerobot import envs
    from lerobot.scripts import lerobot_eval
    from ocbench_mjwarp.evaluation.evaluate import EvalConfig, evaluate_task
    from ocbench_mjwarp.sim import lerobot_env
    from ocbench_mjwarp.sim.lerobot_env import OCBenchEnvConfig

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "seed": random_seeds(2027, 200)[0],
                        "replay": "must-not-load.npz",
                        "seed_kind": "replay_id",
                        "dataset_split": "val",
                    }
                ],
                "video_materialization": "async-gpu-v1",
                "encoding": {"backend": "async", "gop": 2},
            }
        )
    )
    resets = []

    class Env:
        def __init__(self, config, n_envs):
            self.num_envs, self.config = n_envs, config
            self.initial_states, self.records = {}, []

        def reset(self, *, seed, options=None):
            assert self.initial_states == {}
            resets.append(seed)
            return None, {}

        def step(self, action):
            return None

        def observation(self):
            return None

        def close(self):
            pass

    def make_env(config, n_envs):
        assert n_envs == min(batch_size, 4) and config.native_metrics
        return Env(config, n_envs)

    def evaluate(env, *args, n_episodes, start_seed, **kwargs):
        result = []
        for offset in range(0, n_episodes, env.num_envs):
            ids = list(range(start_seed + offset, start_seed + offset + env.num_envs))
            env.reset(seed=ids)
            for alias, actual in zip(ids, resets[-1], strict=True):
                result.append({"seed": alias, "success": False})
                env.records.append(
                    record(True, 100)
                    | {
                        "seed": actual,
                        "steps": 100,
                        "task_success": True,
                        "contact_valid": False,
                        "physics_valid": True,
                        "audited_success": False,
                    }
                )
        return {"per_episode": result[:n_episodes], "aggregated": {"pc_success": 0}}

    monkeypatch.setattr(lerobot_env, "OCBenchVectorEnv", make_env)
    monkeypatch.setattr(
        envs, "make_env_pre_post_processors", lambda *args: (lambda x: x, lambda x: x)
    )
    monkeypatch.setattr(lerobot_eval, "eval_policy", evaluate)
    config = EvalConfig(
        checkpoint=tmp_path,
        output=tmp_path,
        dataset=tmp_path,
        videos=0,
        batch_size=batch_size,
        rollout_backend="lerobot",
    )
    policy = SimpleNamespace(
        config=SimpleNamespace(type="act", temporal_ensemble_coeff=None, use_amp=False),
        select_action=lambda x: x,
    )
    metrics = evaluate_task(
        config, OCBenchEnvConfig(), policy, lambda x: x, lambda x: x, 2
    )
    width = min(batch_size, 4)
    assert len(resets) == (200 + width - 1) // width
    assert [s for batch in resets for s in batch][:200] == random_seeds(
        config.seed, 200
    )
    assert metrics["ocbench"]["success"] == 1
    assert metrics["aggregated"]["pc_success"] == 100
    assert metrics["aggregated"]["pc_contact_valid"] == 0
    assert metrics["protocol"]["initialization"] == "fresh_random_reset"
    assert metrics["protocol"]["reset_seeds"] == random_seeds(config.seed, 200)


def test_periodic_config_uses_one_random_suite_with_requested_batch(
    tmp_path, monkeypatch
):
    from ocbench_mjwarp.config import ACTION
    from ocbench_mjwarp.evaluation import evaluate
    from ocbench_mjwarp.training import hooks as training
    from ocbench_mjwarp.training.train import TrainingConfig

    defaults = TrainingConfig()
    assert defaults.eval_episodes == 200 and defaults.eval_batch_size == 4
    assert defaults.eval_rollout_backend == "auto"
    captured = []
    monkeypatch.setattr(
        evaluate, "evaluate_task", lambda config, *args: captured.append(config) or {}
    )
    settings = {
        "output": str(tmp_path),
        "dataset": str(tmp_path),
        "seed": 1000,
        "eval_episodes": 200,
        "eval_batch_size": 4,
        "eval_protocol": "ocbench",
        "eval_max_steps": 2500,
        "device": "cuda",
        "action_profile": ACTION,
    }
    dataset = SimpleNamespace(
        meta=SimpleNamespace(
            features={"observation.images.front": {"shape": (3, 240, 320)}}
        )
    )
    training.evaluate_rollout(
        settings,
        dataset,
        {"env_id": "block-double-task2-v0", "task_id": 2},
        None,
        "evaluation",
        tmp_path,
        5000,
        None,
        None,
        None,
    )
    config = captured[0]
    assert config.episodes == 200 and config.batch_size == 4 and config.seeds is None
    assert config.seed == 6000 and config.protocol == "ocbench"
    assert config.rollout_backend == "auto"


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["lerobot", "chunked"])
def test_native_episode_records_match_upstream_outcomes(backend):
    import torch
    from ocbench_mjwarp.sim.device_env import DeviceEnvironment
    from ocbench_mjwarp.sim.lerobot_env import OCBenchEnvConfig, OCBenchVectorEnv

    cls = DeviceEnvironment if backend == "chunked" else OCBenchVectorEnv
    env = cls(
        OCBenchEnvConfig(native_metrics=True, max_steps=3, image_size=(240, 320)), 2
    )
    outcomes = []
    try:
        env.reset(seed=[83002, 83003])
        original = env.sim.env._finalize_step

        def capture(*args):
            result = original(*args)
            outcomes.append((result[1].copy(), result[4]))
            return result

        env.sim.env._finalize_step = capture
        # Artificially fail the contact audit; benchmark reward/outcomes stay native.
        env.valid[:] = False
        if backend == "chunked":
            env.gpu_valid[:] = False
        for _ in range(3):
            if backend == "chunked":
                env.advance(torch.zeros((2, 7), device="cuda"))
            else:
                env.step(np.zeros((2, 7), np.float32))
        assert len(outcomes) == 3 and len(env.records) == 2
        for i, row in enumerate(env.records):
            reward, info = outcomes[-1]
            for key in ("success", "failure", "healthy"):
                assert row[key] == bool(info[key][i])
            assert row["episode.return"] == sum(r[i] for r, _ in outcomes)
            assert row["episode.final_reward"] == reward[i]
            assert row["episode.length"] == 3
            assert row["episode.duration"] > 0
            assert not row["audited_success"]
    finally:
        env.close()


@pytest.mark.gpu
def test_packed_native_inputs_and_outcomes_match_reference(monkeypatch):
    """Bulk readback preserves shapes, dtypes, task arrays and numerical failures."""
    import copy

    import warp as wp
    from ocbench_mjwarp.evaluation import eval_protocol
    from ocbench_mjwarp.sim.device_env import DeviceEnvironment
    from ocbench_mjwarp.sim.lerobot_env import OCBenchEnvConfig

    env = DeviceEnvironment(OCBenchEnvConfig(native_metrics=True), 4)
    try:
        env.reset(seed=[83000, 83002, 83003, 83004])
        sim, native = env.sim, env.sim.env
        fields = native._get_arrays()
        nefc = sim.data.nefc.numpy().copy()
        flags = {
            k: getattr(native, k).copy() for k in ("_success", "_failure", "_healthy")
        }
        task_array = np.ones((4, 2), np.float32)
        monkeypatch.setattr(native, "_get_task_arrays", lambda: {"extra": task_array})
        original_step = eval_protocol.reference_step
        expected_arrays = None

        def check_inputs(sim, action, arrays=None):
            assert arrays is not None and arrays.keys() == expected_arrays.keys()
            for key, value in arrays.items():
                assert value.dtype == expected_arrays[key].dtype
                np.testing.assert_array_equal(value, expected_arrays[key])
            return original_step(sim, action, arrays)

        def reject_global_sync():
            pytest.fail("Native readback synchronized unrelated GPU work")

        monkeypatch.setattr(eval_protocol, "reference_step", check_inputs)
        for case in (
            "normal",
            "success",
            "qpos_nan",
            "qvel_inf",
            "ctrl_nan",
            "cfrc_inf",
            "capacity",
            "workspace",
            "task_nan",
        ):
            values = {k: v.copy() for k, v in fields.items()}
            task_array.fill(1)
            if case == "success":
                for i, addr in enumerate(native._object_qpos_addrs):
                    values["qpos"][0, addr : addr + 3] = [
                        0.4,
                        0,
                        native._cpu_env._cube_size * (2 * i + 1),
                    ]
            elif case in ("qpos_nan", "qvel_inf", "ctrl_nan", "cfrc_inf"):
                key = {
                    "qpos_nan": "qpos",
                    "qvel_inf": "qvel",
                    "ctrl_nan": "ctrl",
                    "cfrc_inf": "cfrc_ext",
                }[case]
                values[key].reshape(4, -1)[0, 0] = (
                    np.nan if case.endswith("nan") else np.inf
                )
            elif case == "workspace":
                values["qpos"][0, native._object_qpos_addrs[0]] = 1000
            elif case == "task_nan":
                task_array[0, 0] = np.nan
            for key, value in values.items():
                dest = getattr(sim.data, key)
                wp.copy(dest, wp.array(value, dtype=dest.dtype, device=sim.warp_device))
            count = nefc.copy()
            if case == "capacity":
                count[0] = native._njmax + 1
            wp.copy(
                sim.data.nefc,
                wp.array(count, dtype=sim.data.nefc.dtype, device=sim.warp_device),
            )
            sim.torch_stream.synchronize()
            expected_arrays = native._get_arrays()
            action = np.zeros((4, 7), np.float32)
            for key, value in flags.items():
                setattr(native, key, value.copy())
            expected = copy.deepcopy(original_step(sim, action))
            for key, value in flags.items():
                setattr(native, key, value.copy())
            with monkeypatch.context() as readback:
                readback.setattr(wp, "synchronize", reject_global_sync)
                terminated = env.reference_step(action, np.ones(4, bool))
            np.testing.assert_array_equal(env.reference_reward, expected[0])
            np.testing.assert_array_equal(terminated, expected[1])
            assert env.reference_info.keys() == expected[2].keys()
            for key, value in env.reference_info.items():
                np.testing.assert_array_equal(
                    value, expected[2][key], err_msg=f"{case}: {key}"
                )
            if case == "success":
                assert env.reference_info["success"][0]
    finally:
        env.close()
