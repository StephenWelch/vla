"""Run reasoning SmolVLA training, resuming after each GPU preemption.

Takes the same arguments as `vla-libero-train-reasoning`. Before each start it waits
for `resume_free_gb` of free GPU memory; a run that exits with `PREEMPTED` is resumed
from its last checkpoint. It stops after `max_stalls` preemptions in a row without a
new checkpoint, so a run that cannot fit is not retried forever.
"""

import logging
import subprocess
import sys
from pathlib import Path

from vla_tools.config import parse_args

from vla_libero.preemption import PREEMPTED, wait_for_gpu
from vla_libero.train_reasoning import Config

LOGGER = logging.getLogger(__name__)


def last_step(output: Path) -> int | None:
    last = output / "checkpoints/last"
    return int(last.resolve().name) if last.exists() else None


def main(argv=None, run=subprocess.call, wait=wait_for_gpu):
    logging.basicConfig(level=logging.INFO)
    argv = list(sys.argv[1:] if argv is None else argv)
    config = parse_args(Config, argv)
    stalls, previous = 0, last_step(config.output)
    while True:
        wait(config.resume_free_gb, config.gpu_memory_source)
        resume = last_step(config.output) is not None
        command = [sys.executable, "-m", "vla_libero.train_reasoning", *argv]
        code = run(
            [*command, "--resume"] if resume and "--resume" not in argv else command
        )
        if code != PREEMPTED:
            return code
        step = last_step(config.output)
        stalls = stalls + 1 if step == previous else 0
        previous = step
        LOGGER.warning(
            "Training preempted at step %s; resuming when the GPU frees", step
        )
        if stalls >= config.max_stalls:
            LOGGER.error("%d preemptions without progress; giving up", stalls)
            return PREEMPTED


if __name__ == "__main__":
    sys.exit(main())
