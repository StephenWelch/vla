"""LeRobot plugin: `lerobot-eval` and `lerobot-train` get the reasoning SmolVLA and the
shared LIBERO eval (`--env.task=split:<preset>`); see `vla_libero.sim_eval`."""

from vla_libero.sim_eval import setup

setup()
