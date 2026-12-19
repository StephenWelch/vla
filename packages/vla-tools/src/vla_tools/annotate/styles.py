"""Register the project's ``reasoning`` language style with LeRobot.

LeRobot's ``lerobot.datasets.language`` documents appending project styles to
``EXTENDED_STYLES`` plus ``PERSISTENT_STYLES`` or ``EVENT_ONLY_STYLES`` at import
time. Reasoning traces are persistent: each stays active until the next
segment's trace replaces it, like ``subtask``.
"""

REASONING = "reasoning"


def register_reasoning_style() -> None:
    from lerobot.datasets import language

    language.EXTENDED_STYLES.add(REASONING)
    language.PERSISTENT_STYLES.add(REASONING)
    language.STYLE_REGISTRY.add(REASONING)
