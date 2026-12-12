"""Exact pipeline comparison on a full shared reference trajectory; no physics-equivalence claim."""

import hashlib
import os
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Literal

from vla_tools.config import parse_args


@dataclass
class VerifyConfig:
    checkpoint: Path
    dataset: Path
    output: Path
    episodes: int = 4
    max_steps: int = 2500
    protocol: Literal["dataset", "ocbench"] = "dataset"
    seed: int = 2027
    seeds: list[int] | None = None
    env: str = "block-double-task2-v0"
    task_id: int = 2
    temporal_batches: tuple[int, ...] = (1, 2, 4)


def digest(images):
    return [
        hashlib.sha256(images[camera].tobytes()).hexdigest()
        for camera in ("front", "wrist")
    ]


def verify(config: VerifyConfig):
    """Capture one reference batch, then require exact optimized outputs on it."""
    if not 1 <= config.episodes <= 4:
        raise ValueError("Verification requires one batch of 1–4 episodes")
    if not config.temporal_batches or any(
        b not in (1, 2, 4) for b in config.temporal_batches
    ):
        raise ValueError("Temporal batches must contain only 1, 2 or 4")
    if config.output.exists():
        raise FileExistsError(config.output)
    os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    import torch
    import warp as wp
    from lerobot.envs import make_env_pre_post_processors
    from lerobot.utils.random_utils import set_seed
    from ocbench.mjwarp.rendering import RENDER_FIELDS
    from vla_tools.policy import load_policy
    from vla_tools.preprocessing import policy_autocast
    from vla_tools.tracking import write_json

    from ocbench_mjwarp.evaluation.benchmark_eval import wait_for_training
    from ocbench_mjwarp.evaluation.eval_profile import EvaluationProfile
    from ocbench_mjwarp.evaluation.evaluate import (
        EvalConfig,
        evaluate_task,
        prepare_evaluation,
    )
    from ocbench_mjwarp.evaluation.rollout import (
        chunked_evaluate,
        device_postprocessor,
        resolve_backend,
    )
    from ocbench_mjwarp.sim.device_env import DeviceEnvironment
    from ocbench_mjwarp.sim.lerobot_env import OCBenchVectorEnv

    wait_for_training(None)
    fields = (*RENDER_FIELDS, "qpos", "qvel", "site_xpos", "site_xmat")
    output = config.output
    cfg = EvalConfig(
        checkpoint=config.checkpoint.resolve(),
        dataset=config.dataset,
        output=output / "reference",
        protocol=config.protocol,
        episodes=config.episodes,
        batch_size=config.episodes,
        seeds=config.seeds,
        seed=config.seed,
        max_steps=config.max_steps,
        env=config.env,
        task_ids=(config.task_id,),
        videos=0,
        rollout_backend="lerobot",
    )
    cfg.wandb.enable = False
    environment, metadata = prepare_evaluation(cfg)
    metadata["versions"] = {
        name: version(name)
        for name in (
            "torch",
            "lerobot",
            "ocbench",
            "mujoco-warp",
            "warp-lang",
            "PyNvVideoCodec",
            "av",
        )
    }
    seeds = metadata["protocol"]["reset_seeds"]
    policy, pre, post = load_policy(cfg.checkpoint, "cuda")
    resolve_backend("chunked", policy)
    output.mkdir(parents=True, exist_ok=False)
    states, hashes, agent_pos, transitions = [], [], [], []
    report = {
        "status": "capturing",
        "pid": os.getpid(),
        "max_steps": cfg.max_steps,
        "seeds": seeds,
        "cases": {},
        "scope": "Shared reference states: exact pixels, decision states and executed commands; physics transitions and termination are supplied by the reference.",
        "reference_metadata": metadata,
    }
    path = output / "report.json"
    write_json(path, report)
    original_observation, original_step = (
        OCBenchVectorEnv.observation,
        OCBenchVectorEnv.step,
    )

    def observation(env):
        obs = original_observation(env)
        states.append({k: getattr(env.sim.data, k).numpy().copy() for k in fields})
        hashes.append(digest(obs["pixels"]))
        agent_pos.append(obs["agent_pos"].copy())
        return obs

    def step(env, action):
        result = original_step(env, action)
        transitions.append(
            {
                "action": np.asarray(action).copy(),
                "reward": result[1].copy(),
                "terminated": result[2].copy(),
                "truncated": result[3].copy(),
                "done": env.done.copy(),
                "native": env.native.copy(),
                "valid": env.valid.copy(),
                "steps": env.steps.copy(),
            }
        )
        return result

    try:
        OCBenchVectorEnv.observation, OCBenchVectorEnv.step = observation, step
        try:
            set_seed(1000)
            result = evaluate_task(cfg, environment, policy, pre, post, config.task_id)
        finally:
            OCBenchVectorEnv.observation, OCBenchVectorEnv.step = (
                original_observation,
                original_step,
            )
        if len(states) != len(transitions) + 1:
            raise RuntimeError("Reference observations and transitions lost alignment")
        source = {k: np.stack([row[k] for row in states]) for k in fields}
        expected = {
            k: np.stack([row[k] for row in transitions]) for k in transitions[0]
        }
        expected_state = np.stack(agent_pos)
        np.savez_compressed(
            output / "trajectory.npz",
            **source,
            **{"transition_" + k: v for k, v in expected.items()},
            agent_pos=expected_state,
            image_hashes=np.asarray(hashes),
        )
        write_json(
            output / "reference" / "eval_info.json",
            metadata | {"status": "complete", "tasks": {str(config.task_id): result}},
        )
        report["reference"] = result
        report["status"] = "replaying"
        write_json(path, report)
        states.clear()
        transitions.clear()
        agent_pos.clear()
        # State archives are small compared with images. Upload once rather than
        # allocate and synchronize a temporary Warp buffer for every field/tick.
        source = {
            key: torch.as_tensor(value, device="cuda") for key, value in source.items()
        }
        torch.cuda.synchronize()

        class ReplayEnvironment(DeviceEnvironment):
            def restore(self, tick):
                with torch.cuda.stream(self.sim.torch_stream):
                    for key, values in source.items():
                        wp.to_torch(getattr(self.sim.data, key)).copy_(values[tick])
                self.sim.torch_stream.synchronize()
                self.cursor = tick

            def reset(self, **kwargs):
                super().reset(seed=seeds)
                # Physics is supplied by the captured trajectory, not rerun here.
                self.sim.env._use_cuda_graph = False
                self.restore(0)
                self.state_checks = 0
                return None, {}

            def state(self):
                actual = super().state()
                self.state_checks += 1
                np.testing.assert_array_equal(
                    actual,
                    expected_state[self.cursor],
                    err_msg=f"state tick {self.cursor}",
                )
                return actual

            def advance(self, action):
                tick = self.cursor
                np.testing.assert_array_equal(
                    action.cpu().numpy(),
                    expected["action"][tick],
                    err_msg=f"action tick {tick}",
                )
                self.restore(tick + 1)
                for key in ("done", "native", "valid", "steps"):
                    setattr(self, key, expected[key][tick].copy())
                return tuple(
                    expected[key][tick].copy()
                    for key in ("reward", "terminated", "truncated")
                )

        for record_all, batch in product((True, False), config.temporal_batches):
            name = ("all_rgb" if record_all else "decision_rgb") + f"-batch{batch}"
            report["current_case"] = name
            write_json(path, report)

            class HashRecorder:
                selected = {0: 0} if record_all else {}
                count = 0

                def reset(self, worlds):
                    if worlds != config.episodes:
                        raise RuntimeError("Replay world count differs from reference")
                    self.count = 0

                def append(self, images, active):
                    tick = (
                        self.count
                        if self.selected
                        else min(
                            self.count * policy.config.n_action_steps,
                            len(expected["action"]),
                        )
                    )
                    if digest(images) != hashes[tick]:
                        raise AssertionError(f"Camera pixels differ at tick {tick}")
                    self.count += 1

            recorder = HashRecorder()
            replay = ReplayEnvironment(environment, config.episodes)
            profile = EvaluationProfile()
            env_pre, env_post = make_env_pre_post_processors(environment, policy.config)
            try:
                set_seed(1000)
                with torch.inference_mode(), policy_autocast(policy):
                    chunked_evaluate(
                        replace(cfg, render_batch_frames=batch),
                        replay,
                        policy,
                        env_pre,
                        env_post,
                        pre,
                        device_postprocessor(post, "cuda"),
                        recorder,
                        profile,
                    )
                steps = len(expected["action"])
                expected_count = (
                    steps + 1
                    if record_all
                    else (steps + policy.config.n_action_steps - 1)
                    // policy.config.n_action_steps
                    + 1
                )
                if recorder.count != expected_count or replay.cursor != steps:
                    raise AssertionError("Replay did not consume the full trajectory")
                report["cases"][name] = {
                    "exact_pixels": True,
                    "exact_states": True,
                    "exact_actions": True,
                    "frames_checked": recorder.count,
                    "action_steps_checked": steps,
                    "worlds": config.episodes,
                    "decision_states_checked": replay.state_checks,
                }
                write_json(path, report)
                print(name, report["cases"][name], flush=True)
            finally:
                profile.close()
                replay.close()
        report["status"] = "complete"
        report.pop("current_case", None)
    except BaseException as exc:
        report["status"] = "stopped" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = repr(exc)
        raise
    finally:
        write_json(path, report)


if __name__ == "__main__":
    verify(parse_args(VerifyConfig))
