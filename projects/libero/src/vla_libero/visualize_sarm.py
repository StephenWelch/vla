"""Render synchronized episode videos and progress curves from saved predictions."""

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from vla_tools.config import parse_args
from vla_tools.tracking import write_json


@dataclass
class Config:
    experiment: Path
    output: Path | None = None


def validate_rows(rows, episode_lengths):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["episode_index"], []).append(row)
    if set(grouped) != set(episode_lengths):
        raise ValueError("Predictions must cover exactly the held-out episodes")
    for episode, length in episode_lengths.items():
        ordered = sorted(grouped[episode], key=lambda row: row["frame_index"])
        if [row["frame_index"] for row in ordered] != list(range(length)):
            raise ValueError(
                f"Missing or duplicate frame predictions in episode {episode}"
            )
        values = np.array([[row["prediction"], row["target"]] for row in ordered])
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"Invalid progress values in episode {episode}")
        grouped[episode] = ordered
    return grouped


def render_frame(rgb, rows, frame, fps, episode):
    """RGB dashboard: recorded camera, progressive curves, synchronized error trace."""
    import cv2

    canvas = np.full((720, 1280, 3), (16, 24, 39), dtype=np.uint8)
    white, muted = (235, 241, 249), (153, 169, 190)
    orange, blue = (255, 175, 78), (97, 186, 255)
    grid = (45, 58, 77)

    def text(value, x, y, size=0.6, color=white, thickness=1):
        cv2.putText(
            canvas,
            value,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA,
        )

    prediction = np.array([row["prediction"] for row in rows])
    target = np.array([row["target"] for row in rows])
    error = prediction - target
    duration = (len(rows) - 1) / fps
    text("SARM / HELD-OUT EVALUATION", 32, 43, 0.95, thickness=2)
    text("Open the middle drawer of the cabinet", 32, 78, 0.64, muted)
    text(f"EPISODE {episode}    MAE {np.abs(error).mean():.3f}", 859, 43, 0.66)
    text("Single-stage / offline bidirectional context", 805, 78, 0.5, muted)
    text("AGENTVIEW / MODEL INPUT", 32, 117, 0.5, muted)
    canvas[132:580, 32:480] = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_CUBIC)
    text(f"{frame / fps:05.2f}s / {duration:.2f}s", 32, 617, 0.7)
    text(f"Frame {frame} / {len(rows) - 1}   |   {fps:g} fps", 32, 648, 0.55, muted)

    x0, x1, y0, y1 = 584, 1230, 190, 478
    xs = np.linspace(x0, x1, len(rows)).round().astype(int)
    now = int(xs[frame])
    text("PROGRESS", 538, 117, 0.5, muted)
    text(f"SARM  {prediction[frame]:.1%}", 538, 151, 0.69, orange, 2)
    text(f"Time target  {target[frame]:.1%}", 858, 151, 0.69, blue, 2)
    for level in np.linspace(0, 1, 5):
        y = round(y1 - level * (y1 - y0))
        cv2.line(canvas, (x0, y), (x1, y), grid, 1)
        text(f"{level:.0%}", 535, y + 5, 0.42, muted)
    for seconds in np.linspace(0, duration, 5):
        x = round(x0 + seconds / max(duration, 1e-6) * (x1 - x0))
        cv2.line(canvas, (x, y0), (x, y1), grid, 1)
        text(f"{seconds:.1f}s", x - 15, y1 + 25, 0.43, muted)
    target_points = np.column_stack([xs, np.rint(y1 - target * (y1 - y0)).astype(int)])
    pred_points = np.column_stack(
        [xs, np.rint(y1 - prediction * (y1 - y0)).astype(int)]
    )
    cv2.polylines(canvas, [target_points], False, blue, 2, cv2.LINE_AA)
    cv2.polylines(canvas, [pred_points[: frame + 1]], False, orange, 3, cv2.LINE_AA)
    cv2.line(canvas, (now, y0), (now, y1), muted, 1, cv2.LINE_AA)
    for points, color in ((target_points, blue), (pred_points, orange)):
        cv2.circle(canvas, tuple(points[frame]), 6, color, -1, cv2.LINE_AA)

    text(f"SIGNED ERROR   {error[frame]:+.3f}", 538, 552, 0.52, muted)
    zero_y, half_height = 602, 38
    cv2.line(canvas, (x0, zero_y), (x1, zero_y), muted, 1)
    # Fixed +/-0.2 scale across all episodes; show the range explicitly.
    text("+0.2", 535, zero_y - half_height + 4, 0.38, muted)
    text("-0.2", 535, zero_y + half_height + 4, 0.38, muted)
    points = np.column_stack(
        [xs, np.rint(zero_y - error.clip(-0.2, 0.2) / 0.2 * half_height).astype(int)]
    )
    cv2.polylines(canvas, [points[: frame + 1]], False, orange, 2, cv2.LINE_AA)
    cv2.line(canvas, (now, zero_y - half_height), (now, zero_y + half_height), muted, 1)
    text(
        "Reference = normalized episode time, not an independently annotated success label.",
        32,
        697,
        0.49,
        muted,
    )
    return canvas


def main(argv=None):
    import av
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    config = parse_args(Config, argv)
    record = json.loads(config.experiment.read_text())
    run = Path(record["config"]["output"])
    output = config.output or run / "validation/videos"
    if output.exists():
        raise FileExistsError(f"Choose a fresh output: {output}")
    prediction_path = run / "validation/predictions.json"
    dataset = LeRobotDataset(
        record["dataset"]["repo_id"],
        root=record["dataset"]["root"],
        revision=record["dataset"]["revision"],
        episodes=record["split"]["val"],
        video_backend="pyav",
        return_uint8=True,
    )
    lengths = {
        episode: int(dataset.meta.episodes[episode]["length"])
        for episode in record["split"]["val"]
    }
    grouped = validate_rows(json.loads(prediction_path.read_text()), lengths)
    fps = float(dataset.meta.fps)
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    manifest = {
        "experiment": str(config.experiment.resolve()),
        "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        "checkpoint": record["checkpoint"],
        "fps": fps,
        "image_key": "observation.images.image",
        "episodes": [],
    }
    for episode, rows in grouped.items():
        path = output / f"episode_{episode}.mp4"
        start = int(dataset.meta.episodes[episode]["dataset_from_index"])
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=Fraction(str(fps)))
            stream.width, stream.height = 1280, 720
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            for frame in range(len(rows)):
                index = dataset.absolute_to_relative_idx[start + frame]
                sample = dataset[index]
                if (
                    int(sample["episode_index"]) != episode
                    or int(sample["frame_index"]) != frame
                ):
                    raise ValueError("Video and prediction frame identifiers disagree")
                rgb = sample[manifest["image_key"]].permute(1, 2, 0).numpy()
                canvas = render_frame(rgb, rows, frame, fps, episode)
                video_frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
                video_frame.pts = frame
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        with av.open(str(path)) as check:
            decoded = list(check.decode(video=0))
            if len(decoded) != len(rows) or any(
                abs(float(item.time) - i / fps) > 1e-4 for i, item in enumerate(decoded)
            ):
                raise ValueError(f"Encoded video timing mismatch: {path}")
            for name, index in (
                ("start", 0),
                ("middle", len(rows) // 2),
                ("end", len(rows) - 1),
            ):
                if episode == 772:
                    decoded[index].to_image().save(
                        output / f"episode_{episode}_{name}.png"
                    )
        manifest["episodes"].append(
            {
                "episode_index": episode,
                "frames": len(rows),
                "video": path.name,
                "duration_s": len(rows) / fps,
            }
        )
        print(f"Verified {path.name}: {len(rows)} frames at {fps:g} fps", flush=True)
    write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
