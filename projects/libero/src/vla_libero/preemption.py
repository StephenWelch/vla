"""Checkpoint and exit when another process claims GPU memory, then resume later.

Under WSL a game that takes VRAM does not make training fail: Windows oversubscribes
the card, spills training into shared memory and the run crawls or takes WSL down.
The driver then keeps reporting the card as full rather than counting the newcomer,
so the main signal is the spill itself: `GpuWatcher.step_time` flags a preemption when
training steps run `slow_factor` times slower than their recent median for
`slow_steps` steps in a row. Where the driver does count other processes (native
Linux), a background poll also flags memory used outside this process growing past
`foreign_gb` above its warmup baseline.
`install_preemption` makes LeRobot's loop save a full checkpoint at the next
optimizer-update boundary and exit with `PREEMPTED`; `vla_libero.supervise` waits for
the GPU and resumes. A CUDA out-of-memory error in a training step skips that
micro-batch and exits the same way with `OUT_OF_MEMORY`. SIGINT/SIGTERM also save
first, then exit with `STOPPED`, which the supervisor does not resume.
"""

import collections
import logging
import shutil
import signal
import statistics
import subprocess
import threading
import time

LOGGER = logging.getLogger(__name__)
PREEMPTED = 75  # EX_TEMPFAIL: try again later.
OUT_OF_MEMORY = 76  # Our own OOM: retried, but only a few times in a row.
STOPPED = 130  # Stopped on request: do not resume automatically.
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

    # The nested stats skip memory_reserved()'s flatten-and-sort under the GIL.
    stats = torch.cuda.memory_stats_as_nested_dict()
    return float(stats["reserved_bytes"]["all"]["current"])


class GpuWatcher:
    """Flags a preemption once foreign GPU memory grows by `foreign_gb` over its baseline.

    Foreign memory is device use minus this process's reserved memory; the baseline,
    the most seen during `warmup_s`, absorbs our CUDA context and anything already
    running. It fires after `patience` polls in a row over the limit, since device and
    allocator memory are read at slightly different moments. `pause` holds it while
    this process itself uses non-PyTorch VRAM (EGL rollouts). `trigger` can also be
    called directly (OOM, signals); a stop request overrides a preemption.
    """

    def __init__(
        self,
        foreign_gb,
        interval_s=2.0,
        warmup_s=300.0,
        read=device_memory,
        own=own_memory,
        clock=time.monotonic,
        patience=3,
        slow_factor=2.5,
        slow_steps=5,
        reference_steps=200,
        min_reference=50,
    ):
        self.limit = foreign_gb * GIB
        self.interval = interval_s
        self.read = read
        self.own = own
        self.clock = clock
        self.warm_until = clock() + warmup_s
        self.baseline = None
        self.reason = None
        self.code = PREEMPTED
        self.patience = patience
        self.over = 0
        self.paused = False
        self.slow_factor = slow_factor
        self.slow_steps = slow_steps
        self.min_reference = min_reference
        self.times = collections.deque(maxlen=reference_steps)
        self.slow = 0
        self.event = threading.Event()
        self._stop = threading.Event()

    def poll(self) -> bool:
        if self.paused:
            return self.event.is_set()
        used, _ = self.read()
        foreign = used - self.own()
        if self.baseline is None or self.clock() < self.warm_until:
            # While the model loads and the first steps run, this process's own
            # non-PyTorch memory (CUDA context, cuBLAS workspaces) still grows.
            self.baseline = (
                foreign if self.baseline is None else max(self.baseline, foreign)
            )
        else:
            self.over = self.over + 1 if foreign - self.baseline > self.limit else 0
            if self.over >= self.patience:
                self.trigger(
                    f"{(foreign - self.baseline) / GIB:.1f} GB of GPU memory taken by "
                    "another process"
                )
        return self.event.is_set()

    def trigger(self, reason: str, code: int = PREEMPTED):
        if not self.event.is_set() or code == STOPPED:
            self.reason, self.code = reason, code
            LOGGER.warning("Checkpointing and exiting: %s", reason)
            self.event.set()

    def step_time(self, seconds: float) -> None:
        """Record one training step; fire on a run of steps far slower than usual."""
        if len(self.times) >= self.min_reference:
            median = statistics.median(self.times)
            if seconds > self.slow_factor * median:
                self.slow += 1
                if self.slow >= self.slow_steps:
                    self.trigger(
                        f"{self.slow} steps in a row {seconds / median:.1f}x slower than "
                        "usual: GPU memory is likely spilling to shared memory"
                    )
                return  # Keep slow steps out of the reference.
        self.slow = 0
        self.times.append(seconds)

    def pause(self) -> None:
        self.paused = True

    def resume(self, settle_s: float = 60.0) -> None:
        """Unpause; re-baseline (max) while non-PyTorch memory from the pause settles."""
        self.over = self.slow = 0
        self.warm_until = self.clock() + settle_s
        self.paused = False

    def run(self) -> None:
        while not self._stop.is_set() and not self.event.is_set():
            try:
                self.poll()
            except Exception:  # A failed poll must never stop training.
                LOGGER.exception("GPU memory poll failed")
            self._stop.wait(self.interval)

    def start(self) -> "GpuWatcher":
        if self.limit > 0:
            threading.Thread(target=self.run, name="gpu-watcher", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()


class Preempted(SystemExit):
    def __init__(self, reason, code=PREEMPTED):
        super().__init__(code)
        self.reason = reason


def install_preemption(trainer, watcher: GpuWatcher, accumulation: int) -> None:
    """Make lerobot_train checkpoint and exit once `watcher` fires.

    Steps count micro-batches; saves wait for `step % accumulation == 0` so the resumed
    run's updates stay aligned with the original's.
    """
    import torch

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
            raise Preempted(watcher.reason, watcher.code)

    def guarded_update(train_tracker, policy, batch, optimizer, *args, **kwargs):
        start = time.perf_counter()
        try:
            result = update_policy(
                train_tracker, policy, batch, optimizer, *args, **kwargs
            )
        except torch.cuda.OutOfMemoryError:
            pass
        else:
            # update_policy reads the loss back, so its wall time includes the GPU work.
            if not watcher.paused:
                watcher.step_time(time.perf_counter() - start)
            return result
        # Outside the handler, so the failed step's frames (and activations) are freed.
        # Skip the micro-batch: drop its partial gradients but keep the LR schedule in
        # step; the update at the boundary uses the micro-batches that fit.
        optimizer.zero_grad(set_to_none=True)
        if kwargs.get("lr_scheduler") is not None:
            kwargs["lr_scheduler"].step()
        torch.cuda.empty_cache()
        if not watcher.event.is_set():
            watcher.trigger("CUDA out of memory in a training step", OUT_OF_MEMORY)
        return train_tracker, {}

    trainer.should_save_checkpoint = save_now
    trainer.update_last_checkpoint = mark_last
    trainer.update_policy = guarded_update


def install_stop_signals(watcher: GpuWatcher) -> None:
    """SIGINT/SIGTERM checkpoint at the next update boundary; a second signal kills."""

    def handle(number, frame):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        watcher.trigger(f"stopped by {signal.Signals(number).name}", code=STOPPED)

    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)


def start_preemption(trainer, config) -> GpuWatcher:
    """Watcher, signal handlers and loop hooks for a train_reasoning `config`."""
    watcher = GpuWatcher(
        config.preempt_foreign_gb if config.device.startswith("cuda") else 0,
        read=lambda: device_memory(config.gpu_memory_source),
    ).start()
    install_preemption(trainer, watcher, config.gradient_accumulation)
    install_stop_signals(watcher)
    evaluate = trainer.eval_policy_all

    def paused_eval(*args, **kwargs):
        watcher.pause()  # EGL rollouts allocate VRAM outside PyTorch.
        try:
            return evaluate(*args, **kwargs)
        finally:
            watcher.resume()

    trainer.eval_policy_all = paused_eval
    return watcher


def wait_for_gpu(free_gb: float, source="nvidia-smi", interval_s=60.0):
    """Block until the device has `free_gb` free."""
    while True:
        used, total = device_memory(source)
        if total - used >= free_gb * GIB:
            return
        LOGGER.info(
            "Waiting for the GPU: %.1f of %.1f GB in use", used / GIB, total / GIB
        )
        time.sleep(interval_s)
