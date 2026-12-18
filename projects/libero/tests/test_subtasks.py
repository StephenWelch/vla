import numpy as np
import pytest
from vla_libero.evaluate_smolvla import ObservedPostprocessor, PromptedPreprocessor
from vla_libero.subtasks import (
    MIN_HOLD,
    PLANS,
    BatchPrompter,
    episode_phases,
    plan_for,
    prompt,
)

BOWL = "put the bowl on the plate"


def commands(*segments):
    return np.concatenate([np.full(length, value, float) for value, length in segments])


def test_all_forty_libero_tasks_have_plans():
    assert len(PLANS) == 40
    assert plan_for("Put The Bowl On The Plate") == PLANS[BOWL]


def test_phase_uses_only_earlier_commands():
    phases = episode_phases(commands((-1, 5), (1, 40), (-1, 5)))
    assert phases[:7].tolist() == [0] * 7
    assert phases[7] == 1  # the second closed command confirms the flip
    assert phases[-1] == 2


def test_short_closure_is_a_missed_grasp():
    phases = episode_phases(commands((-1, 5), (1, MIN_HOLD - 5), (-1, 10)))
    assert phases[-1] == 0


def test_prompt_clamps_to_last_phase():
    assert prompt(BOWL, 9).endswith("Subtask: release and move away")


def test_eval_wrappers_track_each_environment():
    prompter = BatchPrompter()
    seen = []
    pre = PromptedPreprocessor(lambda obs: seen.append(obs["task"]) or obs, prompter)
    post = ObservedPostprocessor(lambda action: action, prompter)
    closed = np.array([[0] * 6 + [1.0], [0] * 6 + [-1.0]])
    for _ in range(3):
        pre({"task": [BOWL, BOWL]})
        post(closed)
    pre({"task": [BOWL, BOWL]})
    assert seen[0] == [prompt(BOWL, 0)] * 2
    assert seen[-1] == [prompt(BOWL, 1), prompt(BOWL, 0)]


def test_unknown_task_is_rejected():
    with pytest.raises(KeyError):
        plan_for("stack the cubes")
