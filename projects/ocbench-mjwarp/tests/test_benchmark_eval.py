"""Parity diagnostics must survive different termination times and batching."""

import numpy as np
from ocbench_mjwarp.evaluation.benchmark_eval import trace_errors


def row(seeds, steps, values, done):
    values = np.asarray(values, dtype=float)[:, None]
    return {
        "seed": np.asarray(seeds),
        "step": np.asarray(steps),
        "action": values,
        "qpos": values,
        "done": np.asarray(done),
    }


def test_compare_by_episode_step_and_keep_first_terminal_sample():
    reference = [
        row([10, 20], [1, 1], [1, 4], [False, False]),
        row([10, 20], [2, 2], [2, 5], [True, False]),
        row([10, 20], [2, 3], [99, 6], [True, True]),
    ]
    actual = [
        row([20], [1], [4], [False]),
        row([20], [2], [5], [False]),
        row([20], [3], [6], [True]),
        row([10], [1], [1], [False]),
        row([10], [2], [2], [True]),
    ]
    result = trace_errors(reference, actual)
    assert result["matched_steps"] == 5
    assert result["missing_steps"] == result["extra_steps"] == 0
    assert all(r["max_error"] == 0 for r in result["errors"].values())


def test_unequal_lengths_still_report_first_divergence():
    reference = [row([10], [s], [s], [s == 3]) for s in range(1, 4)]
    actual = [row([10], [1], [1], [False]), row([10], [2], [7], [True])]
    result = trace_errors(reference, actual)
    assert result["matched_steps"] == 2
    assert result["missing_steps"] == 1
    assert result["extra_steps"] == 0
    assert result["errors"]["action"] == {
        "max_error": 5,
        "first_difference": {"seed": 10, "step": 2},
    }
    assert result["errors"]["done"]["max_error"] == 1


def test_first_divergence_uses_episode_step_before_seed():
    reference = [
        row([10, 20], [1, 1], [0, 0], [False, False]),
        row([10, 20], [2, 2], [0, 0], [False, False]),
    ]
    actual = [
        row([10, 20], [1, 1], [0, 1], [False, False]),
        row([10, 20], [2, 2], [1, 1], [False, False]),
    ]
    result = trace_errors(reference, actual)
    assert result["errors"]["action"]["first_difference"] == {"seed": 20, "step": 1}
