"""SmolVLA on all 32 SmolVLM2 layers that writes reasoning and a subtask before acting.

Importing this package registers the ``reasoning_smolvla`` policy type with
LeRobot, so ``lerobot_train`` and ``make_policy`` can build it.
"""

from .configuration_reasoning_smolvla import ReasoningSmolVLAConfig

__all__ = ["ReasoningSmolVLAConfig"]
