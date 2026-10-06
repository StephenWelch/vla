"""Opt-in comparison against raw-image preprocessing using the local LIBERO cache."""

import json
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(
    not os.environ.get("SARM_SMOKE_OUTPUT"), reason="Needs local SARM smoke output"
)
def test_cached_features_match_raw_image_processor():
    from lerobot.datasets.factory import make_dataset
    from lerobot.rewards import make_reward_pre_post_processors
    from lerobot.rewards.sarm.processor_sarm import SARMEncodingProcessorStep
    from torch.utils.data import default_collate
    from vla_libero.sarm_cache import cache_dataset, install_cached_encoder
    from vla_libero.train_sarm import Config, native_config

    # Match lerobot_train's CUDA precision settings used when building the cache.
    torch.backends.cuda.matmul.allow_tf32 = True
    output = Path(os.environ["SARM_SMOKE_OUTPUT"])
    record = json.loads(output.with_name(output.name + ".experiment.json").read_text())
    cfg = native_config(
        Config(),
        record["split"]["val"],
        record["dataset"]["revision"],
        Path(record["dataset"]["root"]),
    )
    raw = make_dataset(cfg)
    cached = cache_dataset(
        raw, cfg.reward_model, Path(record["config"]["cache"]) / "sarm-features"
    )
    stats = torch.load(output / "training_stats.pt", weights_only=True)
    pre, _ = make_reward_pre_post_processors(
        cfg.reward_model, dataset_stats=stats, dataset_meta=raw.meta
    )
    for step in pre.steps:
        if isinstance(step, SARMEncodingProcessorStep):
            step.eval()
            install_cached_encoder(step)
    indices = [0, 40, len(raw) - 1]
    with torch.no_grad():
        native = pre(default_collate([raw[i] for i in indices]))
        packed = pre(default_collate([cached[i] for i in indices]))
    # TF32 convolution kernels vary with batch shape (even raw batch vs single).
    # Require near-identical embedding direction plus a bounded absolute error.
    cosine = torch.nn.functional.cosine_similarity(
        native["video_features"], packed["video_features"], dim=-1
    )
    assert cosine.min() > 0.99999
    assert (native["video_features"] - packed["video_features"]).abs().max() < 0.02
    for key in (
        "state_features",
        "text_features",
        "sparse_targets",
        "lengths",
    ):
        torch.testing.assert_close(native[key], packed[key], atol=2e-5, rtol=1e-4)
