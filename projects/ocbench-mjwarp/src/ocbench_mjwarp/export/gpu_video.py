"""CUDA-input video encoding used by production export."""

import time
from fractions import Fraction

import av
from lerobot.datasets.compute_stats import RunningQuantileStats

from ocbench_mjwarp.export.video_codec import create_encoder, encoder_options

KEYS = ("observation.images.front", "observation.images.wrist")


class DeviceEncoder:
    """Two CUDA-input sessions per world, with native LeRobot image statistics."""

    def __init__(
        self, root, world, sim, length, stream=None, *, write_buffer_bytes=8192, gop=2
    ):
        self.length, self.count = length, 0
        self.results = None
        self.profile = False
        self.timings = {
            "encode_seconds": 0.0,
            "write_seconds": 0.0,
            "statistics_seconds": 0.0,
        }
        self.encoders, self.files, self.stats, self.paths = {}, {}, {}, {}
        try:
            for key in KEYS:
                folder = root / "encoded" / str(world) / key
                folder.mkdir(parents=True)
                self.paths[key] = folder / "video.h264"
                self.files[key] = self.paths[key].open(
                    "wb", buffering=write_buffer_bytes
                )
                self.stats[key] = RunningQuantileStats()
                self.encoders[key] = create_encoder(
                    sim.stream.cuda_stream if stream is None else stream,
                    encoder_options(gop),
                    sim.image_size,
                )
        except BaseException:
            self.close()
            raise

    def feed(self, bgra, sampled_rgb):
        for camera, key in enumerate(KEYS):
            stamp = time.perf_counter() if self.profile else 0.0
            packets = self.encoders[key].Encode(bgra[camera])
            if self.profile:
                self.timings["encode_seconds"] += time.perf_counter() - stamp
                stamp = time.perf_counter()
            for packet in packets:
                self.files[key].write(packet["data"])
            if self.profile:
                self.timings["write_seconds"] += time.perf_counter() - stamp
                stamp = time.perf_counter()
            self.stats[key].update(sampled_rgb[camera].reshape(-1, 3))
            if self.profile:
                self.timings["statistics_seconds"] += time.perf_counter() - stamp
        self.count += 1

    def finish_episode(self):
        if self.results is not None:
            return self.results
        if self.count != self.length:
            raise ValueError(f"Frame mismatch: {self.count}/{self.length}")
        results = {}
        for key in KEYS:
            for packet in self.encoders[key].EndEncode():
                self.files[key].write(packet["data"])
            self.files[key].close()
            raw = self.paths[key]
            output = raw.with_suffix(".mp4")
            # B-frames are disabled; assign exact 50 Hz timestamps while remuxing.
            with (
                av.open(str(raw), format="h264") as src,
                av.open(str(output), "w") as dst,
            ):
                stream = dst.add_stream_from_template(src.streams.video[0])
                count = 0
                for packet in src.demux(video=0):
                    if not packet.size:
                        continue
                    packet.pts = packet.dts = count
                    packet.duration = 1
                    packet.time_base = Fraction(1, 50)
                    packet.stream = stream
                    dst.mux(packet)
                    count += 1
            if count != self.length:
                raise ValueError("Encoded packet count differs from trajectory")
            raw.unlink()
            results[key] = (output, self.stats[key].get_statistics())
        self.encoders.clear()
        self.results = results
        return results

    def close(self):
        self.encoders.clear()
        for f in self.files.values():
            f.close()
