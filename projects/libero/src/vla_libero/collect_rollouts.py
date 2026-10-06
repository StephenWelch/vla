"""Collect paired ACT drawer rollouts with physical progress and terminal observations."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from vla_tools.config import parse_args
from vla_tools.policy import latest_checkpoint, load_policy, runtime_environment
from vla_tools.tracking import write_json

from vla_libero.evaluate_validation import prepare_states


@dataclass
class Config:
    experiment: Path = Path("outputs/libero-drawer-act.experiment.json")
    source: Path = Path(
        "outputs/libero/modified-source/libero_goal_no_noops/open_the_middle_drawer_of_the_cabinet_demo.hdf5"
    )
    output: Path = Path("outputs/libero/rollouts/drawer-act")
    conditions: str = "clean,paused,noisy"
    max_steps: int = 300
    limit_per_split: int = 0
    train_resets: int = 0
    val_resets: int = 0
    skip_train_resets: int = 0
    skip_val_resets: int = 0
    shard_index: int = 0
    num_shards: int = 1
    seed: int = 6000
    noise_std: float = 0.35
    pause_start: int = 40
    pause_steps: int = 60
    device: str = "cuda"


def physical_progress(qpos, threshold):
    """Closed joint is zero; opening threshold is negative for this cabinet."""
    if threshold >= 0:
        raise ValueError("Expected a negative drawer opening threshold")
    return np.clip(np.asarray(qpos) / threshold, 0, 1)


def selected_resets(indices, config, split):
    if config.limit_per_split:
        indices = indices[: config.limit_per_split]
    limit = config.train_resets if split == "train" else config.val_resets
    if limit:
        indices = indices[:limit]
    skip = config.skip_train_resets if split == "train" else config.skip_val_resets
    return indices[skip:][config.shard_index :: config.num_shards]


def perturb(action, condition, step, rng, config):
    result = np.array(action, dtype=np.float32, copy=True)
    active = False
    if condition == "noisy":
        result[:6] += rng.normal(0, config.noise_std, 6)
        active = True
    elif (
        condition == "paused"
        and config.pause_start <= step < config.pause_start + config.pause_steps
    ):
        result[:6] = 0
        active = True
    elif condition not in ("clean", "paused"):
        raise ValueError(condition)
    return np.clip(result, -1, 1), active


def capture_observation(raw, env_pre, base, address, buffers):
    from lerobot.envs.utils import preprocess_observation

    processed = env_pre(preprocess_observation(raw))
    sim = base._env.env.sim
    buffers["state"].append(processed["observation.state"].cpu().numpy()[0].copy())
    buffers["simulator_state"].append(sim.get_state().flatten().copy())
    buffers["drawer_qpos"].append(float(sim.data.qpos[address]))
    buffers["success"].append(bool(base._env.check_success()))
    for name, value in raw["pixels"].items():
        buffers["images"].setdefault(name, []).append(value[0].copy())
    return processed


def main():
    config = parse_args(Config)
    conditions = config.conditions.split(",")
    if (
        not conditions
        or len(set(conditions)) != len(conditions)
        or set(conditions) - {"clean", "paused", "noisy"}
    ):
        raise ValueError("Use distinct clean,paused,noisy conditions")
    if config.max_steps <= 0 or config.pause_steps < 0 or config.noise_std < 0:
        raise ValueError("Invalid collection settings")
    if (
        min(
            config.pause_start,
            config.limit_per_split,
            config.train_resets,
            config.val_resets,
            config.skip_train_resets,
            config.skip_val_resets,
            config.shard_index,
        )
        < 0
    ):
        raise ValueError("Indices and limits must be nonnegative")
    if config.num_shards < 1 or config.shard_index >= config.num_shards:
        raise ValueError("Require 0 <= shard_index < num_shards")
    record = json.loads(config.experiment.read_text())
    if record["config"]["suite"] != "libero_goal" or record["config"]["task_id"] != 0:
        raise ValueError(
            "Physical labels currently support only the middle-drawer task"
        )
    cache = Path(record["config"]["cache"])
    os.environ.update(runtime_environment(cache / "hf"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["LIBERO_CONFIG_PATH"] = str(cache / "libero-config")
    mapping, states, observations = prepare_states(record, config.source)
    if any(row.get("matching_train_initial_states") for row in mapping.values()):
        raise ValueError("Physical initial states overlap across splits")
    if {mapping[i]["source_demo"] for i in record["split"]["train"]} & {
        mapping[i]["source_demo"] for i in record["split"]["val"]
    }:
        raise ValueError("Source demonstrations overlap across splits")
    checkpoint = latest_checkpoint(Path(record["config"]["output"]))
    config.output.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output / "manifest.json"
    settings = json.loads(json.dumps(asdict(config), default=str))
    identity = {
        "config": settings,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            (checkpoint / "model.safetensors").read_bytes()
        ).hexdigest(),
        "source_sha256": hashlib.sha256(config.source.read_bytes()).hexdigest(),
        "versions": {
            name: version(name)
            for name in ("lerobot", "torch", "mujoco", "hf-libero", "robosuite")
        },
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        stored_config = {
            key: getattr(Config(), key)
            for key in (
                "skip_train_resets",
                "skip_val_resets",
                "shard_index",
                "num_shards",
            )
        }
        stored_config.update(manifest["config"])
        stored_identity = {**manifest, "config": stored_config}
        if any(stored_identity[k] != v for k, v in identity.items()):
            raise ValueError("Output belongs to a different collection configuration")
    else:
        manifest = {
            **identity,
            "episodes": [],
            "schema_version": 1,
            "progress_label": "clip(drawer_qpos / open_threshold, 0, 1); excludes approach/grasp",
            "alignment": "T actions; T+1 observations including terminal; action[t] maps obs[t] to obs[t+1]",
        }
    manifest["status"] = "running"
    write_json(manifest_path, manifest)

    import h5py
    import torch
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.envs.utils import close_envs
    from lerobot.utils.random_utils import set_seed

    set_seed(config.seed)
    policy, pre, post = load_policy(checkpoint, config.device)
    env_config = LiberoEnv(
        task="libero_goal",
        task_ids=[0],
        observation_height=256,
        observation_width=256,
        episode_length=config.max_steps,
        control_mode="relative",
    )
    env_pre, env_post = make_env_pre_post_processors(
        env_cfg=env_config, policy_cfg=policy.config
    )
    envs = make_env(env_config, n_envs=1, use_async_envs=False)
    env = envs["libero_goal"][0]
    base = env.envs[0].unwrapped
    base.num_steps_wait = 10
    completed = {row["id"] for row in manifest["episodes"]}
    try:
        for split in ("train", "val"):
            indices = selected_resets(record["split"][split], config, split)
            for index in indices:
                for condition in conditions:
                    episode_id = f"{split}_{index}_{condition}"
                    if episode_id in completed:
                        if not (config.output / f"{episode_id}.h5").exists():
                            raise ValueError(f"Missing completed episode {episode_id}")
                        continue
                    seed = config.seed + index
                    set_seed(seed)
                    rng = np.random.default_rng(seed)
                    base._init_states = states[index][None, :]
                    base.init_state_id = 0
                    raw, _ = env.reset(seed=seed)
                    policy.reset()
                    pre.reset()
                    post.reset()
                    sim_env = base._env.env
                    region = sim_env.object_sites_dict["wooden_cabinet_1_middle_region"]
                    if len(region.joints) != 1:
                        raise ValueError("Expected one middle drawer joint")
                    joint = region.joints[0]
                    address = sim_env.sim.model.get_joint_qpos_addr(joint)
                    cabinet = sim_env.get_object("wooden_cabinet_1")
                    threshold = max(
                        cabinet.object_properties["articulation"]["default_open_ranges"]
                    )
                    obs_rows, sim_rows, qpos_rows, successes, images = (
                        [],
                        [],
                        [],
                        [],
                        {},
                    )
                    buffers = {
                        "state": obs_rows,
                        "simulator_state": sim_rows,
                        "drawer_qpos": qpos_rows,
                        "success": successes,
                        "images": images,
                    }
                    actions, proposals, interventions, rewards = [], [], [], []
                    previous = np.zeros(7, dtype=np.float32)
                    previous[-1] = -1
                    terminated = truncated = False
                    processed = capture_observation(
                        raw, env_pre, base, address, buffers
                    )
                    error = float(np.max(np.abs(obs_rows[0] - observations[index])))
                    if error > 0.003 or successes[0]:
                        raise ValueError(
                            f"Invalid initial state: error={error}, success={successes[0]}"
                        )
                    for step in range(config.max_steps):
                        paused = (
                            condition == "paused"
                            and config.pause_start
                            <= step
                            < config.pause_start + config.pause_steps
                        )
                        if paused:
                            proposed = previous.copy()
                        else:
                            if (
                                condition == "paused"
                                and step == config.pause_start + config.pause_steps
                            ):
                                policy.reset()
                            processed["task"] = [base.task_description]
                            with torch.inference_mode():
                                action = post(policy.select_action(pre(processed)))
                                proposed = (
                                    env_post({"action": action})["action"]
                                    .cpu()
                                    .numpy()[0]
                                )
                        executed, active = perturb(
                            proposed, condition, step, rng, config
                        )
                        raw, reward, term, trunc, _ = env.step(executed[None, :])
                        actions.append(executed)
                        proposals.append(proposed if not paused else np.full(7, np.nan))
                        interventions.append(active)
                        rewards.append(float(reward[0]))
                        previous = executed.copy()
                        processed = capture_observation(
                            raw, env_pre, base, address, buffers
                        )
                        terminated, truncated = bool(term[0]), bool(trunc[0])
                        if terminated or truncated:
                            break
                    truncated = truncated or (
                        not terminated and len(actions) == config.max_steps
                    )
                    row = {
                        "id": episode_id,
                        **mapping[index],
                        "condition": condition,
                        "seed": seed,
                        "steps": len(actions),
                        "success": successes[-1],
                        "terminated": terminated,
                        "truncated": truncated,
                        "joint": joint,
                        "open_threshold": threshold,
                        "control_freq": base.control_freq,
                        "task": base.task_description,
                        "restored_observation_error": error,
                        "final_progress": float(
                            physical_progress(qpos_rows[-1], threshold)
                        ),
                    }
                    path = config.output / f"{episode_id}.h5"
                    temporary = path.with_suffix(".partial.h5")
                    with h5py.File(temporary, "w") as file:
                        file.attrs["metadata"] = json.dumps(row)
                        file.create_dataset("initial_source_state", data=states[index])
                        for name, values in {
                            "observation/state": obs_rows,
                            "observation/simulator_state": sim_rows,
                            "observation/drawer_qpos": qpos_rows,
                            "observation/success": successes,
                            "observation/progress": physical_progress(
                                qpos_rows, threshold
                            ),
                            "observation/timestamp": np.arange(len(obs_rows))
                            / base.control_freq,
                            "action": actions,
                            "policy_action": proposals,
                            "intervention": interventions,
                            "reward": rewards,
                        }.items():
                            file.create_dataset(
                                name, data=np.asarray(values), compression="gzip"
                            )
                        for name, values in images.items():
                            file.create_dataset(
                                f"observation/images/{name}",
                                data=np.asarray(values),
                                chunks=(1, 256, 256, 3),
                                compression="gzip",
                                compression_opts=1,
                            )
                    temporary.replace(path)
                    manifest["episodes"].append(row)
                    write_json(manifest_path, manifest)
                    print(json.dumps(row), flush=True)
        manifest["status"] = "complete"
    finally:
        close_envs(envs)
        if manifest["status"] != "complete":
            manifest["status"] = "interrupted"
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
