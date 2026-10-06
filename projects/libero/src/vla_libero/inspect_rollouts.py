"""Audit rollout alignment and labels, summarize outcomes, and render previews."""

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from vla_tools.config import parse_args
from vla_tools.tracking import write_json

from vla_libero.collect_rollouts import Config as CollectionConfig
from vla_libero.collect_rollouts import physical_progress, selected_resets


@dataclass
class Config:
    dataset: Path
    videos: bool = True


def audit_episode(file, row):
    steps = row["steps"]
    for name in ("action", "policy_action", "intervention", "reward"):
        if len(file[name]) != steps:
            raise ValueError(f"Transition alignment: {row['id']}/{name}")
    for name in (
        "state",
        "simulator_state",
        "drawer_qpos",
        "success",
        "progress",
        "timestamp",
    ):
        data = file[f"observation/{name}"][:]
        if len(data) != steps + 1 or not np.isfinite(data).all():
            raise ValueError(f"Observation alignment/values: {row['id']}/{name}")
    for camera in file["observation/images"].values():
        if camera.shape != (steps + 1, 256, 256, 3) or camera.dtype != np.uint8:
            raise ValueError(f"Image alignment: {row['id']}")
        # Read every image chunk to check decompression, not just metadata.
        for offset in range(0, steps + 1, 32):
            camera[offset : offset + 32]
    qpos = file["observation/drawer_qpos"][:]
    progress = file["observation/progress"][:]
    np.testing.assert_allclose(progress, physical_progress(qpos, row["open_threshold"]))
    np.testing.assert_array_equal(
        file["observation/success"][:], qpos < row["open_threshold"]
    )
    np.testing.assert_allclose(
        file["observation/timestamp"][:], np.arange(steps + 1) / row["control_freq"]
    )
    assert bool(file["observation/success"][-1]) == row["success"]
    np.testing.assert_allclose(progress[-1], row["final_progress"])
    assert not np.any(file["observation/success"][:-1])
    assert (
        np.isfinite(file["action"][:]).all() and np.max(np.abs(file["action"][:])) <= 1
    )
    assert row["terminated"] or row["truncated"]
    if row["success"]:
        assert row["terminated"]
    proposals = file["policy_action"][:]
    missing = np.isnan(proposals).all(axis=1)
    assert np.isfinite(proposals[~missing]).all()
    if row["condition"] != "paused":
        assert not missing.any()
    if missing.any():
        assert file["intervention"][:][missing].all()
        np.testing.assert_array_equal(file["action"][:][missing, :6], 0)
    return {
        **row,
        "duration_seconds": steps / row["control_freq"],
        "max_progress": float(progress.max()),
        "file_bytes": file.id.get_filesize(),
        "sha256": hashlib.sha256(Path(file.filename).read_bytes()).hexdigest(),
    }


def render_preview(file, row, output, predictions=None):
    import av
    import cv2

    progress = file["observation/progress"][:]
    if predictions is not None:
        predictions = np.asarray(predictions)
        if predictions.shape != progress.shape or not np.isfinite(predictions).all():
            raise ValueError("Predictions must align with every observation")
    times = file["observation/timestamp"][:]
    cameras = list(file["observation/images"].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(output), mode="w")
    stream = container.add_stream("libx264", rate=Fraction(row["control_freq"]))
    stream.width, stream.height, stream.pix_fmt = 1024, 640, "yuv420p"
    stream.options = {"crf": "23", "preset": "fast"}
    xs = np.linspace(55, 975, len(progress)).astype(int)
    ys = (570 - progress * 170).astype(int)
    predicted_ys = (
        None if predictions is None else (570 - predictions * 170).astype(int)
    )
    try:
        for frame in range(len(progress)):
            canvas = np.full((640, 1024, 3), (18, 25, 38), dtype=np.uint8)

            def text(value, xy, scale=0.6, color=(230, 236, 245), canvas=canvas):
                cv2.putText(
                    canvas,
                    value,
                    xy,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            text(
                f"{row['id']} | {'SUCCESS' if row['success'] else 'TIMEOUT / FAILURE'}",
                (30, 30),
                0.75,
            )
            for camera_index, camera in enumerate(cameras[:2]):
                # Rotate only the preview; stored images retain model orientation.
                rgb = camera[frame][::-1, ::-1]
                x = 145 + camera_index * 420
                canvas[60:316, x : x + 256] = rgb
                text(camera.name.rsplit("/", 1)[-1], (x, 340), 0.5)
            text(
                f"t={times[frame]:.2f}s / {times[-1]:.2f}s | drawer opening={progress[frame]:.1%}",
                (35, 375),
            )
            if predictions is not None:
                text(f"SARM={predictions[frame]:.1%}", (770, 375), color=(245, 175, 75))
            for level in (0, 0.5, 1):
                y = round(570 - level * 170)
                cv2.line(canvas, (55, y), (975, y), (55, 65, 80), 1)
                text(f"{level:.0%}", (4, y + 4), 0.35)
            cv2.polylines(canvas, [np.column_stack((xs, ys))], False, (85, 100, 115), 1)
            cv2.polylines(
                canvas,
                [np.column_stack((xs[: frame + 1], ys[: frame + 1]))],
                False,
                (100, 205, 245),
                2,
            )
            cv2.line(canvas, (xs[frame], 395), (xs[frame], 578), (220, 170, 80), 1)
            if predicted_ys is not None:
                cv2.polylines(
                    canvas,
                    [np.column_stack((xs[: frame + 1], predicted_ys[: frame + 1]))],
                    False,
                    (245, 175, 75),
                    2,
                )
            text(
                "Blue: physical ground truth | Orange: SARM, current/past observations"
                if predictions is not None
                else "Simulator ground truth: drawer displacement / opening threshold",
                (35, 610),
                0.5,
            )
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(canvas, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def validate_manifest(manifest):
    if manifest["status"] != "complete":
        raise ValueError("Collection must finish before final audit")
    experiment = json.loads(Path(manifest["config"]["experiment"]).read_text())
    expected = set()
    for split in ("train", "val"):
        indices = selected_resets(
            experiment["split"][split], CollectionConfig(**manifest["config"]), split
        )
        expected.update(
            f"{split}_{index}_{condition}"
            for index in indices
            for condition in manifest["config"]["conditions"].split(",")
        )
    actual = [row["id"] for row in manifest["episodes"]]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Missing, duplicate, or unexpected episodes")


def main():
    config = parse_args(Config)
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = json.loads((config.dataset / "manifest.json").read_text())
    validate_manifest(manifest)
    rows = []
    output = config.dataset / "inspection"
    output.mkdir(exist_ok=True)
    for row in manifest["episodes"]:
        with h5py.File(config.dataset / f"{row['id']}.h5") as file:
            assert json.loads(file.attrs["metadata"]) == row
            rows.append(audit_episode(file, row))
            if config.videos:
                render_preview(file, row, output / "videos" / f"{row['id']}.mp4")
    for key in ("source_demo", "state_sha256", "episode_index"):
        train = {row[key] for row in rows if row["split"] == "train"}
        val = {row[key] for row in rows if row["split"] == "val"}
        if train & val:
            raise ValueError(f"Split overlap: {key}")
    grouped = []
    for split in ("train", "val"):
        for condition in manifest["config"]["conditions"].split(","):
            group = [
                row
                for row in rows
                if row["split"] == split and row["condition"] == condition
            ]
            grouped.append(
                {
                    "split": split,
                    "condition": condition,
                    "episodes": len(group),
                    "successes": sum(row["success"] for row in group),
                    "failures": sum(not row["success"] for row in group),
                    "mean_seconds": float(
                        np.mean([row["duration_seconds"] for row in group])
                    ),
                }
            )
    summary = {
        "audit": "passed",
        "episodes": len(rows),
        "reset_states": len({row["episode_index"] for row in rows}),
        "successes": sum(row["success"] for row in rows),
        "failures": sum(not row["success"] for row in rows),
        "transitions": sum(row["steps"] for row in rows),
        "bytes": sum(row["file_bytes"] for row in rows),
        "duration_seconds_range": [
            min(row["duration_seconds"] for row in rows),
            max(row["duration_seconds"] for row in rows),
        ],
        "groups": grouped,
        "rows": rows,
    }
    write_json(output / "summary.json", summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for condition in manifest["config"]["conditions"].split(","):
        group = [row for row in rows if row["condition"] == condition]
        axes[0].scatter(
            [row["duration_seconds"] for row in group],
            [row["final_progress"] for row in group],
            label=condition,
            alpha=0.7,
        )
    axes[0].set(
        xlabel="Episode duration (seconds)",
        ylabel="Final drawer progress",
        ylim=(-0.05, 1.05),
    )
    axes[0].legend()
    labels = [f"{g['split']}\n{g['condition']}" for g in grouped]
    axes[1].bar(labels, [g["successes"] for g in grouped], label="Success")
    axes[1].bar(
        labels,
        [g["failures"] for g in grouped],
        bottom=[g["successes"] for g in grouped],
        label="Failure",
    )
    axes[1].set(ylabel="Episodes")
    axes[1].legend()
    fig.savefig(output / "outcomes.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "rows"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
