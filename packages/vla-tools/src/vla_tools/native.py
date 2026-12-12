"""The pinned LeRobot release whose private internals the research patches use."""

import functools
import importlib.metadata

LEROBOT_VERSION = "0.7.1"
# TrainingConfig.amp_dtype to LeRobot's accelerator.mixed_precision.
MIXED_PRECISION = {"bfloat16": "bf16", "float16": "fp16"}


@functools.cache
def require_lerobot(feature):
    """Refuse to patch a LeRobot release other than the pinned one."""
    installed = importlib.metadata.version("lerobot")
    if installed != LEROBOT_VERSION:
        raise RuntimeError(
            f"{feature} requires LeRobot {LEROBOT_VERSION}, not {installed}"
        )
