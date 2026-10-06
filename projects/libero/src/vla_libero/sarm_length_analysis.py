"""Describe held-out progress errors across observed episode lengths."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from vla_tools.config import parse_args
from vla_tools.tracking import write_json


@dataclass
class Config:
    experiment: Path


def episode_metrics(predictions, fps):
    if fps <= 0:
        raise ValueError("FPS must be positive")
    grouped = {}
    for row in predictions:
        grouped.setdefault(row["episode_index"], []).append(row)
    result = []
    for episode, rows in grouped.items():
        rows.sort(key=lambda row: row["frame_index"])
        if [row["frame_index"] for row in rows] != list(range(len(rows))):
            raise ValueError("Require one prediction per frame, starting at zero")
        error = np.array([row["prediction"] - row["target"] for row in rows])
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite progress error")
        result.append(
            {
                "episode_index": episode,
                "frames": len(rows),
                "duration_s": len(rows) / fps,
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.square(error).mean())),
                "bias": float(error.mean()),
                "p95_absolute_error": float(np.quantile(np.abs(error), 0.95)),
                "max_absolute_error": float(np.abs(error).max()),
            }
        )
    if not result:
        raise ValueError("No predictions")
    return sorted(result, key=lambda row: (row["duration_s"], row["episode_index"]))


def main(argv=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = parse_args(Config, argv)
    record = json.loads(config.experiment.read_text())
    output = Path(record["config"]["output"]) / "validation"
    rows = episode_metrics(
        json.loads((output / "predictions.json").read_text()), record["dataset"]["fps"]
    )
    durations = np.array([row["duration_s"] for row in rows])
    maes = np.array([row["mae"] for row in rows])
    counts = np.array([row["frames"] for row in rows])
    correlation = (
        float(np.corrcoef(durations, maes)[0, 1])
        if len(rows) > 1 and durations.std() > 0 and maes.std() > 0
        else None
    )
    summary = {
        "episodes": rows,
        "episode_count": len(rows),
        "duration_min_s": float(durations.min()),
        "duration_max_s": float(durations.max()),
        "episode_weighted_mae": float(maes.mean()),
        "frame_weighted_mae": float(np.average(maes, weights=counts)),
        "pearson_duration_mae": correlation,
        "interpretation": "Descriptive only: nine successful demonstrations of one task; reference is normalized episode time.",
    }
    write_json(output / "length_analysis.json", summary)
    with (output / "length_analysis.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.65]}
    )
    bins = np.arange(np.floor(durations.min()), np.floor(durations.max()) + 2)
    axes[0].hist(durations, bins=bins, color="#75add0", edgecolor="white", rwidth=0.86)
    axes[0].set(
        xlabel="Episode duration (seconds)",
        ylabel="Episode count",
        title="Evaluation length distribution",
    )
    axes[0].set_xticks(bins)
    axes[0].set_yticks(range(0, len(rows) + 1, 1))
    axes[0].set_ylim(0, max(np.histogram(durations, bins)[0]) + 1)
    axes[1].scatter(durations, maes * 100, s=85, color="#d87823", zorder=3)
    for row in rows:
        axes[1].annotate(
            str(row["episode_index"]),
            (row["duration_s"], row["mae"] * 100),
            xytext=(5, 7),
            textcoords="offset points",
            fontsize=9,
        )
    axes[1].axhline(
        summary["frame_weighted_mae"] * 100,
        color="#26749e",
        linestyle="--",
        label="Overall frame-weighted MAE",
    )
    axes[1].set(
        xlabel="Episode duration (seconds)",
        ylabel="MAE (percentage points of progress)",
        title="Progress error by episode length",
        ylim=(0, max(maes) * 120),
    )
    axes[1].set_xlim(durations.min() - 0.3, durations.max() + 0.55)
    axes[1].grid(alpha=0.18)
    axes[1].legend(loc="upper left", fontsize=9)
    figure.suptitle("SARM: all 9 held-out drawer demonstrations", fontsize=15)
    figure.text(
        0.5,
        0.02,
        "Labels are episode IDs. Reference is episode-time progress. This small sample does not establish a length-dependent trend.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    figure.savefig(output / "length_analysis.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
