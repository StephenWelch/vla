"""Checkpoint and exit when another process claims GPU memory, then resume later.

Under WSL a game that takes VRAM does not make training fail: Windows oversubscribes
the card, spills training into shared memory and the run crawls or takes WSL down.
`GpuWatcher` polls device memory from a background thread and flags a preemption when
memory used outside this process grows past `foreign_gb` above what it saw at start.
`install_preemption` then makes LeRobot's loop save a full checkpoint at the next
optimizer-update boundary and exit with `PREEMPTED`. A CUDA out-of-memory error in a
training step does the same, after dropping that step's partial gradients.
`vla_libero.supervise` waits for the GPU and resumes from that checkpoint.
"""

import logging
import shutil
import subprocess
import threading
import time

LOGGER = logging.getLogger(__name__)
PREEMPTED = 75  # EX_TEMPFAIL: try again later.
GIB = 1024**3


def device_memory(source: str = "torch") -> tuple[float, float]:
    """(used, total) bytes on device 0, as the driver reports them for every process."""
    if source == "nvidia-smi":
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        line = subprocess.run(
            [
                smi,
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout.strip()
        used, total = (float(v) * 1024**2 for v in line.split(","))
        return used, total
    import torch

    free, total = torch.cuda.mem_get_info()
    return float(total - free), float(total)


def own_memory() -> float:
    import torch

    return float(torch.cuda.memory_reserved())


class GpuWatcher:
    """Flags a preemption once foreign GPU memory grows by `foreign_gb` over its baseline.

    Foreign memory is device use minus this process's reserved memory; the baseline,
    the most seen during `warmup_s`, absorbs our CUDA context and anything already running.
    """

    def __init__(
        self,
        foreign_gb,
        interval_s=2.0,
        warmup_s=300.0,
        read=device_memory,
        own=own_memory,
        clock=time.monotonic,
    ):
        self.limit = foreign_gb * GIB
        self.interval = interval_s
        self.read = read
        self.own = own
        self.clock = clock
        self.warm_until = clock() + warmup_s
        self.baseline = None
        self.reason = None
        self.event = threading.Event()
        self._stop = threading.Event()

    def foreign(self) -> float:
        used, _ = self.read()
        return used - self.own()

    def poll(self) -> bool:
        foreign = self.foreign()
        if self.baseline is None or self.clock() < self.warm_until:
            # While the model loads and the first steps run, this process's own
            # non-PyTorch memory (CUDA context, cuBLAS workspaces) still grows.
            self.baseline = max(foreign, self.baseline or foreign)
        elif foreign - self.baseline > self.limit:
            self.trigger(
                f"{(foreign - self.baseline) / GIB:.1f} GB of GPU memory taken by "
                "another process"
            )
        return self.event.is_set()

    def trigger(self, reason: str) -> None:
        if not self.event.is_set():
            self.reason = reason
            LOGGER.warning("Preempting training: %s", reason)
            self.event.set()

    def run(self) -> None:
        while not self._stop.is_set() and not self.event.is_set():
            try:
                self.poll()
            except Exception:  # A failed poll must never stop training.
                LOGGER.exception("GPU memory poll failed")
            self._stop.wait(self.interval)

    def start(self) -> "GpuWatcher":
        threading.Thread(target=self.run, name="gpu-watcher", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()


class Preempted(SystemExit):
    def __init__(self, reason):
        super().__init__(PREEMPTED)
        self.reason = reason


def install_preemption(trainer, watcher: GpuWatcher, accumulation: int) -> None:
    """Make lerobot_train checkpoint at the next update boundary once `watcher` fires.

    Steps count micro-batches; saving only when `step % accumulation == 0` keeps the
    resumed run's updates aligned with the original's.
    """
    should_save = trainer.should_save_checkpoint
    update_last = trainer.update_last_checkpoint
    update_policy = trainer.update_policy

    def save_now(step, save_freq, total_steps):
        if watcher.event.is_set() and step % accumulation == 0:
            return True
        return should_save(step, save_freq, total_steps)

    def mark_last(checkpoint_dir):
        update_last(checkpoint_dir)
        if watcher.event.is_set():
            raise Preempted(watcher.reason)

    def guarded_update(train_tracker, policy, batch, optimizer, *args, **kwargs):
        import torch

        try:
            return update_policy(
                train_tracker, policy, batch, optimizer, *args, **kwargs
            )
        except torch.cuda.OutOfMemoryError:
            # Skip this micro-batch: drop its partial gradients, free the cache and
            # checkpoint at the next boundary from the last complete update.
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            watcher.trigger("CUDA out of memory in a training step")
            return train_tracker, {}

    trainer.should_save_checkpoint = save_now
    trainer.update_last_checkpoint = mark_last
    trainer.update_policy = guarded_update


def wait_for_gpu(free_gb: float, source="nvidia-smi", interval_s=60.0, own=0.0):
    """Block until the device has `free_gb` free (beyond `own` bytes we will release)."""
    while True:
        used, total = device_memory(source)
        if total - used + own >= free_gb * GIB:
            return
        LOGGER.info(
            "Waiting for the GPU: %.1f of %.1f GB in use", used / GIB, total / GIB
        )
        time.sleep(interval_s)
