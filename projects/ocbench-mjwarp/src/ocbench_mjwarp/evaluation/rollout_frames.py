"""Two-slot temporal rendering with one ordered camera-codec worker."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from ocbench.mjwarp.rendering import TemporalRenderer

from ocbench_mjwarp.export.video_codec import LiveVideoCodec


class RolloutFrames:
    def __init__(self, sim, batch, encoding, decoder, recorder, profile):
        self.sim, self.batch = sim, batch
        self.recorder, self.profile = recorder, profile
        self.renderer = TemporalRenderer(
            sim.env, sim.task, batch, renderer=sim.renderer, stream=sim.stream
        )
        if batch == 1:
            sim.renderer = self.renderer.renderer
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-codec")
        self.codec = None
        self.encoding, self.decoder = encoding, decoder
        self.slots = []
        try:
            for _ in range(2):
                self.slots.append(
                    self.renderer.make_slot() | {"future": None, "active": []}
                )
            self.reset()
        except BaseException:
            self.close()
            raise

    def reset(self):
        for slot in self.slots:
            self._reclaim(slot)
            slot["active"].clear()
        self.index = self.count = self.input_tick = 0
        self.last_tick = -1
        self.last_images = None
        self.pending = deque()

        def initialize():
            torch.cuda.set_device(self.sim.warp_device.ordinal)
            if self.codec is not None:
                self.codec.close()
            self.stream = torch.cuda.Stream(device=str(self.sim.warp_device))
            with torch.cuda.stream(self.stream):
                workers = 1
                if self.decoder == "pyav":
                    # More RGB work benefits from extra camera workers; otherwise
                    # leave CPU time for the simulation/action loop.
                    workers = 8 if self.recorder and self.recorder.selected else 4
                self.codec = (
                    LiveVideoCodec(
                        self.sim.worlds,
                        self.stream,
                        self.encoding,
                        self.decoder,
                        image_size=self.sim.image_size,
                        workers=workers,
                    )
                    if self.encoding
                    else None
                )

        self.pool.submit(initialize).result(timeout=120)

    @staticmethod
    def _reclaim(slot):
        if slot["future"] is not None:
            slot["future"].result(timeout=120)
            slot["future"] = None

    def capture(self, active, *, decision=False):
        # NVENC/decoder synchronization must not overlap OCBench's first CUDA
        # graph capture. Drain startup frames until the physics graph exists.
        startup = self.sim.env._use_cuda_graph and self.sim.env._step_graph is None
        drain = decision or startup
        slot = self.slots[self.index]
        if self.count == 0:
            self._reclaim(slot)
            slot["active"].clear()
        self.renderer.capture(slot, self.count)
        slot["active"].append((self.input_tick, np.asarray(active).copy()))
        self.input_tick += 1
        self.count += 1
        if self.count == self.batch or drain:
            self._submit(slot, drain)
            self.count = 0
            self.index = (self.index + 1) % len(self.slots)
        if drain:
            self._reclaim(slot)
            if self.pending or self.last_tick != self.input_tick - 1:
                raise RuntimeError("Decision observation is delayed or missing")
            if decision:
                return self.last_images
        return None

    def _submit(self, slot, decision):
        with self.profile.stage("rendering"):
            self.renderer.render(slot, self.count)
        slot["future"] = self.pool.submit(self._consume, slot, self.count, decision)

    def _consume(self, slot, count, decision):
        with (
            torch.cuda.device(str(self.sim.warp_device)),
            torch.cuda.stream(self.stream),
        ):
            self.stream.wait_event(slot["ready"])
            try:
                for tick in range(count):
                    self.pending.append(slot["active"][tick])
                    with self.profile.stage("compression"):
                        if self.codec:
                            flush = decision and tick == count - 1
                            frames = self.codec.feed(
                                slot["pixels"][tick],
                                flush=flush,
                                keep_rgb=flush
                                or bool(self.recorder and self.recorder.selected),
                            )
                        else:
                            rgb = slot["pixels"][tick, ..., :3].flip(-1)
                            frames = [
                                {
                                    name: rgb[:, i]
                                    for i, name in enumerate(("front", "wrist"))
                                }
                            ]
                    for images in frames:
                        frame_tick, active = self.pending.popleft()
                        if images is not None:
                            if self.recorder:
                                with self.profile.stage("recording"):
                                    self.recorder.append(images, active)
                            self.last_images = images
                        self.last_tick = frame_tick
            finally:
                self.stream.synchronize()

    def close(self):
        try:
            for slot in self.slots:
                self._reclaim(slot)
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
            try:
                if self.codec:
                    self.codec.close()
                    self.codec = None
            finally:
                self.renderer.close()
                self.slots.clear()
