"""Reference OCBench reset sampling and metrics, independent of contact audits.

Matches impls/utils/evaluation{,_mjwarp}.py and impls/envs/streaming_data.py
at the installed OCBench revision (config.COMMIT).
"""

import numpy as np

from ocbench_mjwarp.config import COMMIT
from ocbench_mjwarp.provenance import simulator_source


def random_seeds(seed, count):
    if not 0 < count < 1 << 18:
        raise ValueError("Expected 1 <= episodes < 2**18")
    rng = np.random.RandomState(seed)
    rng.randint(0, 2**32)  # Upstream draws the actor RNG before the reset root.
    root = rng.randint(0, 2**32)
    mask = int(
        np.random.SeedSequence([int(root)]).generate_state(1, dtype=np.uint32)[0]
    )
    result = []
    for index in range(count):
        # Reference collection_idx=0, split_id=10; the mix is a uint32 permutation.
        value = ((10 << 18) | index) ^ mask
        value ^= value >> 16
        value = (value * 0x7FEB352D) & 0xFFFFFFFF
        value ^= value >> 15
        value = (value * 0x846CA68B) & 0xFFFFFFFF
        result.append(value ^ (value >> 16))
    return result


def suite(config, rows):
    if config.protocol == "ocbench":
        seeds = (
            config.seeds
            if config.seeds is not None
            else random_seeds(config.seed, config.episodes)
        )
    elif config.protocol == "dataset":
        imported = [r for r in rows if r.get("seed_kind") == "replay_id"]
        seeds = config.seeds
        if imported:
            if seeds is None:
                seeds = [r["seed"] for r in imported if r["dataset_split"] == "val"][
                    : config.episodes
                ]
            available = {r["seed"] for r in imported}
            if any(s not in available for s in seeds):
                raise ValueError("Imported evaluation needs recorded replay IDs")
        elif seeds is None:
            seeds = list(range(config.seed, config.seed + config.episodes))
    else:
        raise ValueError("protocol must be ocbench or dataset")
    if len(seeds) != config.episodes or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one unique evaluation seed per episode")
    if any(not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Evaluation seeds must fit uint32")
    return list(seeds)


def protocol_record(config, seeds):
    return {
        "name": config.protocol,
        "upstream_revision": COMMIT,
        "simulator": simulator_source(),
        "episodes": len(seeds),
        "reset_seeds": seeds,
        "initialization": "fresh_random_reset"
        if config.protocol == "ocbench"
        else "dataset_states",
        "max_episode_steps": config.max_steps,
        "seed": config.seed,
    }


def reference_step(sim, action, arrays=None):
    """Use upstream outcome/finite-transition checks after our joint-action step.

    This deliberately uses the reference's CPU outcome path, including its
    constraint-capacity check. Audit overflow/contact thresholds must not alter
    benchmark success, failure, reward, or termination.
    """
    _, reward, terminated, _, info = sim.env.finalize_transition(action, arrays)
    return reward, terminated, info


def reference_metrics(records, horizon):
    keys = (
        "success",
        "failure",
        "healthy",
        "episode.final_reward",
        "episode.return",
        "episode.length",
        "episode.duration",
    )
    result = {key: float(np.mean([r[key] for r in records])) for key in keys}
    success = np.asarray([r["success"] for r in records], dtype=np.float32)
    lengths = np.asarray([r["episode.length"] for r in records], dtype=np.float32)
    successful = lengths[success > 0]
    result.update(
        mean_steps=float(lengths.mean()),
        mean_success_steps=float(successful.mean())
        if len(successful)
        else float("nan"),
        throughput=float(success.mean() * horizon / lengths.mean()),
        success_weighted_speed=float(success.mean() * horizon / successful.mean())
        if len(successful)
        else 0.0,
    )
    return result
