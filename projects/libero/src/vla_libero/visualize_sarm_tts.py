"""Compare direct/distributional scores with synchronized held-out rollout videos."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from vla_tools.tracking import write_json


def render(path, rows, other, destination):
    import av
    import cv2
    import h5py

    with h5py.File(path) as file, av.open(str(destination), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 1024, 640, "yuv420p"
        stream.options = {"crf": "23"}
        xs = np.linspace(55, 975, len(rows)).round().astype(np.int32)
        values = [
            [r["target"] for r in rows],
            [r["prediction"] for r in rows],
            [r["prediction"] for r in other],
        ]
        colors = [(100, 205, 245), (245, 175, 75), (195, 140, 245)]
        for frame, row in enumerate(rows):
            canvas = np.full((640, 1024, 3), (18, 25, 38), dtype=np.uint8)

            def text(value, xy, color=(230, 236, 245), canvas=canvas):
                cv2.putText(
                    canvas,
                    value,
                    xy,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            text(
                f"{row['episode_id']} | {'SUCCESS' if row['success'] else 'TIMEOUT'} | t={row['seconds']:.2f}s",
                (35, 30),
            )
            for k, name in enumerate(("image", "image2")):
                x = 145 + 420 * k
                canvas[60:316, x : x + 256] = file[f"observation/images/{name}"][frame][
                    ::-1, ::-1
                ]
            text(
                "Discounted time-to-success score (15-second episode budget)", (35, 365)
            )
            for level in (0, 0.5, 1):
                y = round(570 - level * 170)
                cv2.line(canvas, (55, y), (975, y), (55, 65, 80), 1)
                text(str(level), (5, y))
            for values_, color in zip(values, colors, strict=True):
                ys = np.rint(570 - np.array(values_) * 170).astype(np.int32)
                cv2.polylines(
                    canvas,
                    [np.column_stack((xs[: frame + 1], ys[: frame + 1]))],
                    False,
                    color,
                    2,
                )
            cv2.line(canvas, (xs[frame], 395), (xs[frame], 578), (200, 200, 200), 1)
            text(
                "Blue: observed return | Orange: direct | Purple: distributional",
                (35, 610),
            )
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(canvas, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(destination)) as check:
        assert check.streams.video[0].frames == len(rows)
        assert check.streams.video[0].average_rate == 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--distributional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [
        json.loads((p / "experiment.json").read_text())
        for p in (args.direct, args.distributional)
    ]
    if any(r["status"] != "complete" for r in records):
        raise ValueError("Both runs must finish")
    assert records[0]["split"] == records[1]["split"]
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for run, record, name in zip(
        (args.direct, args.distributional),
        records,
        ("Direct", "Distributional"),
        strict=True,
    ):
        history = json.loads((run / "history.json").read_text())
        axes[0].plot(
            [r["step"] for r in history],
            [r["validation"]["episode_mse"] for r in history],
            label=name,
        )
        axes[1].scatter(
            [r["duration"] for r in record["test"]["per_episode"]],
            [r["mae"] for r in record["test"]["per_episode"]],
            label=name,
            alpha=0.7,
        )
    axes[0].set(
        xlabel="Training updates", ylabel="Validation episode-macro MSE", yscale="log"
    )
    axes[1].set(
        xlabel="Held-out episode duration (seconds)", ylabel="Episode score MAE"
    )
    for ax in axes:
        ax.legend()
    fig.savefig(args.output / "comparison.png", dpi=160)
    plt.close(fig)
    predictions = [
        json.loads((p / "test/predictions.json").read_text())
        for p in (args.direct, args.distributional)
    ]
    source = json.loads(Path(records[0]["config"]["source"]).read_text())
    archives = [Path(item["path"]) for item in source["sources"]]
    identities = {r["id"]: r["path_sha256"] for r in source["episodes"]}
    fig, axes = plt.subplots(5, 3, figsize=(15, 16), constrained_layout=True)
    for ax, episode_id in zip(
        axes.flat, sorted(records[0]["split"]["test"]), strict=True
    ):
        direct, distributional = [
            [r for r in data if r["episode_id"] == episode_id] for data in predictions
        ]
        assert [(r["frame"], r["target"]) for r in direct] == [
            (r["frame"], r["target"]) for r in distributional
        ]
        for rows, key, label in (
            (direct, "target", "Observed return"),
            (direct, "prediction", "Direct"),
            (distributional, "prediction", "Distributional"),
        ):
            ax.plot([r["seconds"] for r in rows], [r[key] for r in rows], label=label)
        ax.set(title=episode_id, ylim=(-0.03, 1.03), xlabel="Seconds", ylabel="Score")
        path = next(
            directory / f"{episode_id}.h5"
            for directory in archives
            if (directory / f"{episode_id}.h5").exists()
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == identities[episode_id]
        render(path, direct, distributional, args.output / f"{episode_id}.mp4")
    axes.flat[0].legend()
    fig.savefig(args.output / "episode_curves.png", dpi=140)
    plt.close(fig)
    differences = {}
    other = {r["id"]: r for r in records[1]["test"]["per_episode"]}
    for row in records[0]["test"]["per_episode"]:
        differences.setdefault(row["id"].split("_")[1], []).append(
            other[row["id"]]["mae"] - row["mae"]
        )
    reset_diffs = np.array([np.mean(values) for values in differences.values()])
    samples = (
        np.random.default_rng(1000)
        .choice(reset_diffs, (10000, len(reset_diffs)))
        .mean(1)
    )
    write_json(
        args.output / "comparison.json",
        {
            "direct": records[0]["test"],
            "distributional": records[1]["test"],
            "distributional_minus_direct_mae": float(reset_diffs.mean()),
            "reset_cluster_bootstrap_95_percent_interval": np.quantile(
                samples, [0.025, 0.975]
            ).tolist(),
            "independent_test_resets": len(reset_diffs),
            "note": "Exploratory comparison on previously reviewed held-out resets",
        },
    )


if __name__ == "__main__":
    main()
