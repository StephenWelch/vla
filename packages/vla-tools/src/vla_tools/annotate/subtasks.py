"""Per-task subtask lists, defined in code or in a YAML/JSON mapping.

A catalog source is either a file path (``.yaml``/``.yml``/``.json`` mapping
task text to a list of subtask strings) or ``package.module:attribute`` where
the attribute is such a mapping or a callable ``task -> sequence of strings``.
For example ``vla_libero.subtasks:plan_for`` reuses the LIBERO gripper-phase
plans. Task text matches case-insensitively, ignoring underscores and
repeated whitespace. A mapping may hold a ``"*"`` entry used for any task
it does not list.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

WILDCARD = "*"


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


class SubtaskCatalog:
    def __init__(
        self, source: Mapping[str, Sequence[str]] | Callable[[str], Sequence[str]]
    ):
        if callable(source):
            self._lookup = source
        else:
            plans = {normalize(task): tuple(steps) for task, steps in source.items()}
            fallback = plans.pop(normalize(WILDCARD), None)

            def lookup(task: str) -> Sequence[str]:
                plan = plans.get(normalize(task), fallback)
                if plan is None:
                    raise KeyError(f"No subtask list for task {task!r}")
                return plan

            self._lookup = lookup

    def __call__(self, task: str) -> tuple[str, ...]:
        steps = tuple(str(step).strip() for step in self._lookup(task))
        if not steps or any(not step for step in steps):
            raise ValueError(f"Subtask list for {task!r} is empty or has a blank entry")
        return steps

    @classmethod
    def load(cls, source: str | Path) -> SubtaskCatalog:
        text = str(source)
        path = Path(text)
        if path.suffix.lower() in {".yaml", ".yml", ".json"}:
            if path.suffix.lower() == ".json":
                mapping = json.loads(path.read_text())
            else:
                from omegaconf import OmegaConf

                mapping = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
            if not isinstance(mapping, dict):
                raise ValueError(f"{path} must map task text to a list of subtasks")
            return cls(mapping)
        if ":" not in text:
            raise ValueError(
                f"Subtask source {text!r} is neither a .yaml/.json file nor 'module:attribute'"
            )
        module, attribute = text.split(":", 1)
        value = importlib.import_module(module)
        for part in attribute.split("."):
            value = getattr(value, part)
        if not (callable(value) or isinstance(value, Mapping)):
            raise TypeError(f"{text} must be a mapping or a callable")
        return cls(value)
