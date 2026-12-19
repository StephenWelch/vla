"""The reasoning SmolVLA uses SmolVLA's own pre- and post-processing."""

from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from .configuration_reasoning_smolvla import ReasoningSmolVLAConfig


def make_reasoning_smolvla_pre_post_processors(
    config: ReasoningSmolVLAConfig, dataset_stats=None
):
    return make_smolvla_pre_post_processors(config, dataset_stats)
