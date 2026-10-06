"""Plot physical SARM learning curves and render held-out rollout predictions."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from vla_tools.config import parse_args
from vla_tools.tracking import Tracker, WandbConfig, write_json

from vla_libero.inspect_rollouts import render_preview


@dataclass
class Config:
    run: Path
    videos: bool = True
    log_wandb: bool = False


def main():
    config = parse_args(Config)
    import av
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record = json.loads((config.run / "experiment.json").read_text())
    if record["status"] != "complete":
        raise ValueError("Training must complete before final visualization")
    output = config.run / "visualizations"
    output.mkdir(exist_ok=True)
    history = json.loads((config.run / "history.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for key, label in (
        ("mae", "All frames"),
        ("balanced_outcome_episode_mae", "Outcome-balanced episodes"),
    ):
        axes[0].plot(
            [row["step"] for row in history],
            [row["validation"][key] for row in history],
            marker="o",
            label=label,
        )
    axes[0].axvline(
        record["best_step"], color="gray", linestyle="--", label="Selected checkpoint"
    )
    axes[0].set(xlabel="Training updates", ylabel="Validation MAE")
    axes[0].axhline(
        history[0]["validation"]["baselines"]["zero_mae"],
        color="black",
        linestyle=":",
        label="Zero baseline (frame MAE)",
    )
    axes[0].set_yscale("log")
    axes[0].legend()
    for group in ("closed", "partial", "near_complete"):
        axes[1].plot(
            [row["step"] for row in history],
            [
                row["validation"]["groups"].get(group, {}).get("mae", np.nan)
                for row in history
            ],
            marker="o",
            label=group,
        )
    axes[1].set(xlabel="Training updates", ylabel="Validation MAE by physical progress")
    axes[1].set_yscale("log")
    axes[1].legend()
    fig.savefig(output / "learning_curve.png", dpi=160)
    plt.close(fig)
    test = record["test"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for success, label in ((True, "Success"), (False, "Failure")):
        rows = [row for row in test["per_episode"] if row["success"] == success]
        axes[0].scatter(
            [row["seconds"] for row in rows], [row["mae"] for row in rows], label=label
        )
    axes[0].set(xlabel="Episode duration (seconds)", ylabel="Test episode MAE")
    axes[0].legend()
    lengths = [
        (key, value) for key, value in test["groups"].items() if key.endswith("s")
    ]
    axes[1].bar(
        [key.replace("_", " ") for key, _ in lengths],
        [value["mae"] for _, value in lengths],
    )
    axes[1].set(ylabel="Test frame MAE", xlabel="Duration group")
    fig.savefig(output / "test_lengths.png", dpi=160)
    plt.close(fig)
    files, metadata = {}, {}
    for source in record["sources"]:
        root = Path(source["path"])
        for row in json.loads((root / "manifest.json").read_text())["episodes"]:
            files[row["id"]] = root / f"{row['id']}.h5"
            metadata[row["id"]] = row
    hashes = {row["id"]: row["path_sha256"] for row in record["episodes"]}
    video_paths = {}
    for split in ("val", "test"):
        predictions = json.loads((config.run / split / "predictions.json").read_text())
        grouped = {}
        for row in predictions:
            grouped.setdefault(row["episode_id"], []).append(row)
        if set(grouped) != set(record["split"][split]):
            raise ValueError("Prediction episode coverage mismatch")
        fig, axes = plt.subplots(
            (len(grouped) + 2) // 3,
            3,
            figsize=(12, 3 * ((len(grouped) + 2) // 3)),
            squeeze=False,
            constrained_layout=True,
        )
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, (episode_id, values) in zip(
            axes.flat, sorted(grouped.items()), strict=False
        ):
            values = sorted(values, key=lambda row: row["frame_index"])
            if [row["frame_index"] for row in values] != list(range(len(values))):
                raise ValueError("Prediction frame coverage mismatch")
            truth = [row["target"] for row in values]
            estimate = [row["prediction"] for row in values]
            ax.set_visible(True)
            ax.plot(
                [row["timestamp"] for row in values], truth, label="Physical target"
            )
            ax.plot([row["timestamp"] for row in values], estimate, label="SARM")
            ax.set(title=episode_id, xlabel="Seconds", ylim=(-0.05, 1.05))
            ax.legend(fontsize=7)
            if config.videos:
                path = files[episode_id]
                if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[episode_id]:
                    raise ValueError("Rollout changed after training")
                with h5py.File(path) as file:
                    np.testing.assert_allclose(
                        truth, file["observation/progress"][:], atol=1e-7
                    )
                    video_path = output / split / f"{episode_id}.mp4"
                    render_preview(
                        file, metadata[episode_id], video_path, predictions=estimate
                    )
                with av.open(str(video_path)) as video:
                    stream = video.streams.video[0]
                    if (
                        stream.frames != len(values)
                        or float(stream.average_rate)
                        != metadata[episode_id]["control_freq"]
                    ):
                        raise ValueError("Video timing mismatch")
                video_paths[f"{split}/{episode_id}"] = video_path
                print(f"Verified {video_path.name}", flush=True)
        fig.savefig(output / f"{split}_progress.png", dpi=150)
        plt.close(fig)
    write_json(
        output / "manifest.json",
        {
            "run": str(config.run),
            "best_step": record["best_step"],
            "videos": video_paths,
        },
    )
    if config.log_wandb:
        tracker = Tracker(
            config.run,
            WandbConfig(**record["config"]["wandb"]),
            "evaluation",
            resume=True,
        )
        try:
            tracker.log(
                {},
                update=record["config"]["steps"],
                videos=video_paths,
                reports=list(output.glob("*.png")),
            )
        finally:
            tracker.finish()


if __name__ == "__main__":
    main()
