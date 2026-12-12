"""Shared export encoding and causal compression of policy camera observations."""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait


def encoder_options(gop=2):
    # These are the actual async-gpu-v1 settings, not LeRobot's generic video metadata.
    return {
        "codec": "h264",
        "preset": "P1",
        "rc": "constqp",
        "constqp": "18",
        "fps": "50",
        "gop": str(gop),
        "bf": "0",
    }


def create_encoder(stream, options, image_size=(480, 640)):
    import PyNvVideoCodec as nvc

    return nvc.CreateEncoder(
        image_size[1], image_size[0], "ARGB", False, cudastream=stream, **options
    )


def dataset_encoding(dataset, mode="dataset"):
    if mode == "none":
        return None
    if mode != "dataset":
        raise ValueError(f"Unknown observation compression: {mode}")
    manifest = json.loads((dataset / "manifest.json").read_text())
    encoding = manifest.get("encoding", {})
    if (
        manifest.get("video_materialization") != "async-gpu-v1"
        or encoding.get("backend") != "async"
        or encoding.get("gop") != 2
    ):
        raise ValueError(
            "Dataset compression requires the async-gpu-v1 GOP-2 export; "
            "use observation_compression=none for uncompressed evaluation"
        )
    return encoder_options()


class LiveVideoCodec:
    """One persistent H.264 stream per world/camera, reset with the environment.

    EndEncode drains PyNvVideoCodec's three-frame output queue without resetting
    its reference frames. With this no-B-frame encoder, the next Encode continues
    the same I/P sequence. Require one decoded current frame on every call.
    """

    def __init__(
        self, worlds, stream, options, decoder="pyav", image_size=(480, 640), workers=1
    ):
        import av

        if decoder not in ("pyav", "nvdec"):
            raise ValueError(f"Unknown observation decoder: {decoder}")
        self.image_size = tuple(image_size)
        self.decoder_backend = decoder
        self.pending = deque()
        self.stream = stream
        self.pool = (
            ThreadPoolExecutor(
                max_workers=min(workers, worlds * 2), thread_name_prefix="camera-codec"
            )
            if workers > 1
            else None
        )
        self.encoders, self.decoders = [], []
        try:
            for _ in range(worlds * 2):
                self.encoders.append(
                    create_encoder(stream.cuda_stream, options, self.image_size)
                )
                if self.decoder_backend == "nvdec":
                    self.decoders.append(NvDecoder(stream))
                else:
                    context = av.CodecContext.create("h264", "r")
                    context.thread_count = 1
                    self.decoders.append(context)
        except BaseException:
            self.close()
            raise

    def __call__(self, bgra):
        frames = self.feed(bgra, flush=True)
        if len(frames) != 1:
            raise RuntimeError("Live compression must return exactly one current frame")
        return frames[0]

    def feed(self, bgra, *, flush=False, keep_rgb=True):
        """Preserve every codec reference frame; materialize only requested RGB."""
        import numpy as np
        import torch

        # The renderer lends its GPU output until the next render. Drain before
        # returning, so no encoder retains an outstanding read of that buffer.
        self.stream.synchronize()
        self.pending.append(keep_rgb)
        cameras = zip(bgra.flatten(0, 1), self.encoders, self.decoders, strict=True)
        # Each camera has independent codec state. Wait for all streams before
        # advancing pending flags or returning the borrowed renderer buffer.
        if self.pool:
            futures = [self.pool.submit(self._camera, *args, flush) for args in cameras]
            try:
                images = [future.result() for future in futures]
            finally:
                wait(futures)
        else:
            images = [self._camera(*args, flush) for args in cameras]
        count = len(images[0])
        if any(len(v) != count for v in images) or (
            flush and count != len(self.pending)
        ):
            raise RuntimeError("Camera codecs lost frame alignment")
        frames = []
        for tick in range(count):
            if not self.pending.popleft():
                frames.append(None)
                continue
            values = [camera[tick] for camera in images]
            rgb = (
                torch.stack(values)
                if self.decoder_backend == "nvdec"
                else np.stack(values)
            ).reshape(-1, 2, *self.image_size, 3)
            frames.append(
                {name: rgb[:, i] for i, name in enumerate(("front", "wrist"))}
            )
        return frames

    def _camera(self, pixels, encoder, decoder, flush):
        import av
        import torch

        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            packets = encoder.Encode(pixels)
            if flush:
                packets += encoder.EndEncode()
            decoded = []
            for packet in packets:
                frames = decoder.decode(
                    packet["data"]
                    if self.decoder_backend == "nvdec"
                    else av.Packet(bytes(packet["data"]))
                )
                for frame in frames:
                    decoded.append(
                        (
                            decoder.rgb(frame)
                            if self.decoder_backend == "nvdec"
                            else frame.to_ndarray(format="rgb24")
                        )
                        if self.pending[len(decoded)]
                        else None
                    )
            return decoded

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
        self.encoders.clear()
        self.decoders.clear()


class NvDecoder:
    """Hardware reconstruction with the reference's planar-YUV RGB conversion."""

    def __init__(self, stream):
        import PyNvVideoCodec as nvc

        self.stream = stream
        self.decoder = nvc.CreateDecoder(
            gpuid=stream.device.index,
            codec=nvc.cudaVideoCodec.H264,
            cudastream=stream.cuda_stream,
            usedevicememory=True,
            outputColorType=nvc.OutputColorType.NATIVE,
            latency=nvc.DisplayDecodeLatencyType.ZERO,
        )

    def decode(self, data):
        import numpy as np
        import PyNvVideoCodec as nvc
        import torch

        buffer = np.frombuffer(data, dtype=np.uint8)
        packet = nvc.PacketData()
        packet.bsl_data, packet.bsl = buffer.ctypes.data, buffer.size
        packet.decode_flag = int(nvc.VideoPacketFlag.ENDOFPICTURE)
        # Clone while the decoder surface is valid; subsequent Decode reuses it.
        return [
            torch.from_dlpack(frame).clone() for frame in self.decoder.Decode(packet)
        ]

    def rgb(self, frame):
        import av
        import numpy as np
        import torch

        # NVDEC reconstructs the same uint8 samples as FFmpeg, but its RGB
        # converter rounds differently. Only requested frames cross to CPU.
        nv12 = frame.cpu().numpy()
        height, width = nv12.shape[0] * 2 // 3, nv12.shape[1]
        planar = np.concatenate(
            (
                nv12[:height].ravel(),
                nv12[height:, ::2].ravel(),
                nv12[height:, 1::2].ravel(),
            )
        ).reshape(height * 3 // 2, width)
        rgb = av.VideoFrame.from_ndarray(planar, format="yuv420p").to_ndarray(
            format="rgb24"
        )
        return torch.from_numpy(rgb).to(self.stream.device)
