"""Read the LeRobotDataset v3 metadata the annotator needs, without loading frames."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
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
    return DatasetInfo(root, float(info["fps"]), cameras, tuple(episodes), version)
