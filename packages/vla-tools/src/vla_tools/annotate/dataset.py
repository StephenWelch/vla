"""Read the LeRobotDataset v3 metadata the annotator needs, without loading frames."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import pyarrow.parquet as pq


@dataclass(frozen=True)
class VideoSpan:
    path: Path
    start: float  # seconds into the shared mp4 where the episode begins
    end: float


@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    tasks: tuple[str, ...]
    videos: dict[str, VideoSpan] = field(default_factory=dict)

    @property
    def task(self) -> str:
        return self.tasks[0] if self.tasks else ""


@dataclass(frozen=True)
class DatasetInfo:
    root: Path
    fps: float
    cameras: tuple[str, ...]
    episodes: tuple[Episode, ...]
    codebase_version: str
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)
    """Native (width, height) per camera, from ``meta/info.json``."""

    def frame_size(self, camera: str, height: int) -> tuple[int, int] | None:
        """(width, height) of ``camera`` frames after downscaling to ``height``."""
        native = self.sizes.get(camera)
        return scaled_size(native, height) if native else None

    @property
    def total_frames(self) -> int:
        return sum(episode.length for episode in self.episodes)

    def select(self, indices: list[int] | None) -> list[Episode]:
        if indices is None:
            return list(self.episodes)
        by_index = {episode.index: episode for episode in self.episodes}
        missing = sorted(set(indices) - set(by_index))
        if missing:
            raise KeyError(f"Episodes not in dataset: {missing}")
        return [by_index[index] for index in indices]


def scaled_size(native: tuple[int, int], height: int) -> tuple[int, int]:
    """Size after the annotator's resize to at most ``height`` pixels tall."""
    width, tall = native
    if tall <= height:
        return width, tall
    return max(1, round(width * height / tall)), height


def _size(feature: dict) -> tuple[int, int] | None:
    shape = feature.get("shape") or []
    names = list(feature.get("names") or [])
    if len(shape) < 2:
        return None
    if "height" in names and "width" in names:
        return int(shape[names.index("width")]), int(shape[names.index("height")])
    if len(shape) == 3 and shape[0] in (1, 3, 4):  # channels first
        return int(shape[2]), int(shape[1])
    return int(shape[1]), int(shape[0])


def _tasks_from_data(root: Path) -> dict[int, tuple[str, ...]]:
    """Task strings per episode from the data files, for metadata without a tasks column."""
    path = root / "meta/tasks.parquet"
    if not path.exists():
        return {}
    tasks = pq.read_table(path).to_pandas()
    if "task" in tasks.columns:
        labels = dict(zip(tasks["task_index"].astype(int), tasks["task"], strict=True))
    else:
        labels = {int(i): str(task) for task, i in tasks["task_index"].items()}
    found: dict[int, list[str]] = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        if "task_index" not in pq.read_schema(path).names:
            return {}
        table = pq.read_table(path, columns=["episode_index", "task_index"])
        for episode, task in zip(
            table.column("episode_index").to_pylist(),
            table.column("task_index").to_pylist(),
            strict=True,
        ):
            if episode is None or task is None:
                continue
            names = found.setdefault(int(episode), [])
            label = labels.get(int(task))
            if label is not None and label not in names:
                names.append(label)
    return {episode: tuple(names) for episode, names in found.items()}


def load(root: Path) -> DatasetInfo:
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        raise ValueError(
            f"{root} is LeRobot {version or 'unknown'}; the annotator reads v3 datasets"
        )
    cameras = tuple(
        key
        for key, feature in info["features"].items()
        if feature.get("dtype") == "video"
    )
    template = info.get("video_path")
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata under {root / 'meta/episodes'}")
    episodes = []
    for path in files:
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            videos = {}
            for camera in cameras:
                chunk = row.get(f"videos/{camera}/chunk_index")
                if chunk is None or template is None:
                    continue
                relative = template.format(
                    video_key=camera,
                    chunk_index=int(chunk),
                    file_index=int(row[f"videos/{camera}/file_index"]),
                )
                videos[camera] = VideoSpan(
                    root / relative,
                    float(row[f"videos/{camera}/from_timestamp"]),
                    float(row[f"videos/{camera}/to_timestamp"]),
                )
            tasks = row.get("tasks") or []
            if isinstance(tasks, str):
                tasks = [tasks]
            episodes.append(
                Episode(
                    int(row["episode_index"]), int(row["length"]), tuple(tasks), videos
                )
            )
    episodes.sort(key=lambda episode: episode.index)
    if any(not episode.tasks for episode in episodes):
        names = _tasks_from_data(root)
        episodes = [
            replace(episode, tasks=names.get(episode.index, ()))
            if not episode.tasks
            else episode
            for episode in episodes
        ]
    sizes = {
        camera: size
        for camera in cameras
        if (size := _size(info["features"][camera])) is not None
    }
    return DatasetInfo(
        root, float(info["fps"]), cameras, tuple(episodes), version, sizes
    )
