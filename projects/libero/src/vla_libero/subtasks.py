"""Subtask prompts for LIBERO from gripper command phases.

LIBERO demonstrations have no subtask labels. Each task gets a list of phase
labels. The phase index is the number of debounced gripper command flips
before the current frame. Training labels and test-time prompts use the same
rule on executed actions, so evaluation needs no simulator state. When the
gripper opens after less than `MIN_HOLD` closed frames, the phase returns to
the phase before the closure, so a missed grasp is labelled as a new attempt.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

GRIPPER_DIM = 6
DEBOUNCE = 2
# A closure shorter than this is a missed grasp. Demonstration holds last at
# least 33 frames (3.3 s at 10 Hz); most missed grasps reopen sooner.
MIN_HOLD = 30
DONE = "release and move away"
SEPARATOR = ". Subtask: "


def _pick_place(obj: str, destination: str, then: str = DONE) -> tuple[str, ...]:
    return (f"pick up the {obj}", f"place the {obj} {destination}", then)


def _pick_two(first: str, second: str, destination: str) -> tuple[str, ...]:
    return (
        f"pick up {first}",
        f"place it {destination}",
        f"pick up {second}",
        f"place it {destination}",
        DONE,
    )


def _object(name: str) -> tuple[str, ...]:
    return _pick_place(name, "in the basket")


def _spatial() -> tuple[str, ...]:
    return _pick_place("black bowl", "on the plate")


# Phases alternate: gripper open, gripper closed, gripper open, ...
# For "both X and Y" tasks the demonstrations do not fix the order, so the
# labels do not name the object.
PLANS: dict[str, tuple[str, ...]] = {
    # LIBERO-10
    "put the white mug on the left plate and put the yellow and white mug on the right plate": (
        "pick up the white mug",
        "place the white mug on the left plate",
        "pick up the yellow and white mug",
        "place the yellow and white mug on the right plate",
        DONE,
    ),
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": (
        "pick up the white mug",
        "place the white mug on the plate",
        "grasp the chocolate pudding",
        "move the chocolate pudding to the right of the plate",
        DONE,
    ),
    "put the yellow and white mug in the microwave and close it": _pick_place(
        "yellow and white mug", "in the microwave", "close the microwave door"
    ),
    "turn on the stove and put the moka pot on it": (
        "reach for the stove knob",
        "turn on the stove",
        "pick up the moka pot",
        "place the moka pot on the stove",
        DONE,
    ),
    "put both the alphabet soup and the cream cheese box in the basket": _pick_two(
        "one of the two items", "the other item", "in the basket"
    ),
    "put both the alphabet soup and the tomato sauce in the basket": _pick_two(
        "one of the two items", "the other item", "in the basket"
    ),
    "put both moka pots on the stove": _pick_two(
        "one moka pot", "the other moka pot", "on the stove"
    ),
    "put both the cream cheese box and the butter in the basket": _pick_two(
        "one of the two items", "the other item", "in the basket"
    ),
    "put the black bowl in the bottom drawer of the cabinet and close it": _pick_place(
        "black bowl", "in the bottom drawer", "close the bottom drawer"
    ),
    "pick up the book and place it in the back compartment of the caddy": _pick_place(
        "book", "in the back compartment of the caddy"
    ),
    # LIBERO-Goal
    "put the bowl on the plate": _pick_place("bowl", "on the plate"),
    "put the wine bottle on the rack": _pick_place("wine bottle", "on the rack"),
    "open the top drawer and put the bowl inside": (
        "open the top drawer, then pick up the bowl",
        "place the bowl in the top drawer",
        DONE,
    ),
    "put the cream cheese in the bowl": _pick_place("cream cheese", "in the bowl"),
    "put the wine bottle on top of the cabinet": _pick_place(
        "wine bottle", "on top of the cabinet"
    ),
    "push the plate to the front of the stove": (
        "push the plate to the front of the stove",
    ),
    "turn on the stove": ("reach for the stove knob", "turn the stove knob", DONE),
    "put the bowl on the stove": _pick_place("bowl", "on the stove"),
    "put the bowl on top of the cabinet": _pick_place("bowl", "on top of the cabinet"),
    "open the middle drawer of the cabinet": ("open the middle drawer",),
    # LIBERO-Object
    **{
        f"pick up the {name} and place it in the basket": _object(name)
        for name in (
            "orange juice",
            "ketchup",
            "cream cheese",
            "bbq sauce",
            "alphabet soup",
            "milk",
            "salad dressing",
            "butter",
            "tomato sauce",
            "chocolate pudding",
        )
    },
    # LIBERO-Spatial
    **{
        f"pick up the black bowl {where} and place it on the plate": _spatial()
        for where in (
            "next to the cookie box",
            "in the top drawer of the wooden cabinet",
            "on the ramekin",
            "on the stove",
            "between the plate and the ramekin",
            "on the cookie box",
            "next to the plate",
            "next to the ramekin",
            "from table center",
            "on the wooden cabinet",
        )
    },
}


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def plan_for(task: str) -> tuple[str, ...]:
    key = normalize(task)
    for name, plan in PLANS.items():
        if normalize(name) == key:
            return plan
    raise KeyError(f"No subtask plan for LIBERO task: {task!r}")


def prompt(task: str, phase: int) -> str:
    plan = plan_for(task)
    return f"{task}{SEPARATOR}{plan[min(phase, len(plan) - 1)]}"


class GripperPhase:
    """Track the phase from debounced flips of the gripper command sign."""

    def __init__(self, debounce: int = DEBOUNCE, min_hold: int = MIN_HOLD):
        self.debounce = debounce
        self.min_hold = min_hold
        self.reset()

    def reset(self) -> None:
        self.closed = False
        self.pending = 0
        self.phase = 0
        self.held = 0

    def update(self, gripper_command: float) -> int:
        if self.closed:
            self.held += 1
        if (gripper_command > 0) != self.closed:
            self.pending += 1
            if self.pending >= self.debounce:
                self.closed = not self.closed
                self.pending = 0
                if self.closed:
                    self.phase += 1
                    self.held = 0
                elif self.held < self.min_hold:
                    self.phase -= 1
                else:
                    self.phase += 1
        else:
            self.pending = 0
        return self.phase


def episode_phases(
    gripper_commands: Sequence[float], debounce: int = DEBOUNCE, min_hold: int = MIN_HOLD
) -> np.ndarray:
    """Return the phase for each frame, from the commands of earlier frames only."""
    tracker = GripperPhase(debounce, min_hold)
    phases = np.zeros(len(gripper_commands), dtype=np.int64)
    for index, command in enumerate(gripper_commands[:-1]):
        phases[index + 1] = tracker.update(float(command))
    return phases


class BatchPrompter:
    """Hold one phase tracker for each vectorized environment."""

    def __init__(self, debounce: int = DEBOUNCE):
        self.debounce = debounce
        self.trackers: list[GripperPhase] = []
        self.final_phases: list[list[int]] = []

    def reset(self) -> None:
        """Start new episodes, and keep the last phase that each episode reached."""
        if self.trackers:
            self.final_phases.append([t.phase for t in self.trackers])
        self.trackers = []

    def prompts(self, tasks: Iterable[str]) -> list[str]:
        tasks = list(tasks)
        if len(self.trackers) != len(tasks):
            self.trackers = [GripperPhase(self.debounce) for _ in tasks]
        return [prompt(task, t.phase) for task, t in zip(tasks, self.trackers)]

    def observe_actions(self, actions) -> None:
        values = np.asarray(actions.detach().cpu() if hasattr(actions, "detach") else actions)
        for tracker, command in zip(self.trackers, values[:, GRIPPER_DIM]):
            tracker.update(float(command))
