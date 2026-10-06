"""Unweighted physical-progress evaluation, with episode and outcome summaries."""

import numpy as np
import torch

from vla_libero.sarm_rollout_data import make_batch


def predict_single_stage(model, batch):
    """The one-class stage posterior is exactly one; regress physical tau directly."""
    video = batch["video_features"]
    stage = torch.ones(video.shape[0], 1, video.shape[1], 1, device=video.device)
    return model.subtask_model(
        video.unsqueeze(1),
        batch["text_features"],
        batch["state_features"],
        batch["lengths"],
        stage,
        scheme="sparse",
    )[:, -1]


def error_metrics(rows):
    error = np.array([row["prediction"] - row["target"] for row in rows])
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite evaluation predictions or targets")
    return {
        "frames": len(rows),
        "mae": float(np.abs(error).mean()),
        "mse": float(np.square(error).mean()),
    }


def summarize(rows, training_mean):
    episodes = {}
    for row in rows:
        episodes.setdefault(row["episode_id"], []).append(row)
    episode_rows = []
    for episode_id, values in episodes.items():
        values = sorted(values, key=lambda row: row["frame_index"])
        if [row["frame_index"] for row in values] != list(range(len(values))):
            raise ValueError("Missing evaluation frames")
        first, terminal = values[0], values[-1]
        episode_rows.append(
            {
                "episode_id": episode_id,
                "reset_state": first["reset_state"],
                "condition": first["condition"],
                "success": first["success"],
                "seconds": terminal["timestamp"],
                **error_metrics(values),
                "terminal_prediction": terminal["prediction"],
                "terminal_target": terminal["target"],
            }
        )
    per_outcome = {}
    for success in (False, True):
        subset = [row for row in rows if row["success"] == success]
        eps = [row for row in episode_rows if row["success"] == success]
        if subset:
            per_outcome["success" if success else "failure"] = {
                **error_metrics(subset),
                "episodes": len(eps),
                "episode_macro_mae": float(np.mean([row["mae"] for row in eps])),
            }
    groups = {}
    for name, predicate in {
        "closed": lambda row: row["target"] <= 0.01,
        "partial": lambda row: 0.01 < row["target"] < 0.99,
        "near_complete": lambda row: row["target"] >= 0.99,
        "short_le_7_5s": lambda row: row["duration"] <= 7.5,
        "medium_7_5_to_12s": lambda row: 7.5 < row["duration"] <= 12,
        "long_gt_12s": lambda row: row["duration"] > 12,
    }.items():
        subset = [row for row in rows if predicate(row)]
        if subset:
            groups[name] = error_metrics(subset)
    for condition in sorted({row["condition"] for row in rows}):
        groups[f"condition_{condition}"] = error_metrics(
            [row for row in rows if row["condition"] == condition]
        )
    targets = np.array([row["target"] for row in rows])
    predicted_success = np.array(
        [row["terminal_prediction"] >= 0.9 for row in episode_rows]
    )
    actual_success = np.array([row["success"] for row in episode_rows])
    return {
        **error_metrics(rows),
        "episodes": len(episodes),
        "reset_states": len({row["reset_state"] for row in rows}),
        "episode_macro_mae": float(np.mean([row["mae"] for row in episode_rows])),
        "balanced_outcome_episode_mae": float(
            np.mean([group["episode_macro_mae"] for group in per_outcome.values()])
        ),
        "outcomes": per_outcome,
        "groups": groups,
        "per_episode": episode_rows,
        "baselines": {
            "zero_mae": float(np.mean(np.abs(targets))),
            "training_mean_mae": float(np.mean(np.abs(targets - training_mean))),
            "normalized_time_mae": float(
                np.mean(
                    np.abs(
                        targets
                        - np.array([row["timestamp"] / row["duration"] for row in rows])
                    )
                )
            ),
        },
        "terminal": {
            "threshold": 0.9,
            "true_positive": int(np.sum(predicted_success & actual_success)),
            "false_positive": int(np.sum(predicted_success & ~actual_success)),
            "true_negative": int(np.sum(~predicted_success & ~actual_success)),
            "false_negative": int(np.sum(~predicted_success & actual_success)),
            "mae": float(
                np.mean(
                    [
                        abs(row["terminal_prediction"] - row["terminal_target"])
                        for row in episode_rows
                    ]
                )
            ),
        },
    }


@torch.no_grad()
def evaluate(model, episodes, mean, std, batch_size, training_mean):
    model.eval()
    selections = [
        (episode, frame)
        for episode, data in enumerate(episodes)
        for frame in range(len(data["progress"]))
    ]
    rows = []
    for start in range(0, len(selections), batch_size):
        selected = selections[start : start + batch_size]
        batch = make_batch(episodes, selected, mean, std, model.config)
        predictions = predict_single_stage(model, batch).cpu().numpy()
        for (episode, frame), prediction in zip(selected, predictions, strict=True):
            data = episodes[episode]
            metadata = data["row"]
            rows.append(
                {
                    "episode_id": metadata["id"],
                    "reset_state": metadata["episode_index"],
                    "condition": metadata["condition"],
                    "success": metadata["success"],
                    "frame_index": frame,
                    "timestamp": frame / metadata["control_freq"],
                    "duration": metadata["steps"] / metadata["control_freq"],
                    "target": float(data["progress"][frame]),
                    "prediction": float(prediction),
                }
            )
    return summarize(rows, training_mean), rows
