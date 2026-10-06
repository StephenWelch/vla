# LIBERO drawer rollouts

Collect the trained ACT policy from the existing experiment's matched demonstration
resets. Run in the LIBERO WSL environment:

```bash
python -m vla_libero.collect_rollouts \
  --experiment /mnt/e/vla-libero/runs/libero-drawer-act-20261005.experiment.json \
  --source "$HOME/vla-libero/modified-source/libero_goal_no_noops/open_the_middle_drawer_of_the_cabinet_demo.hdf5" \
  --output "$HOME/vla-libero/rollouts/drawer-act-20261006"
```

The default collects clean, paused, and noisy executions for all 34 training and
nine validation resets (129 episodes). `--limit-per-split 1` collects a six-episode
pilot; use a separate output directory. An identical command resumes completed
episodes. Configuration, source and checkpoint hashes must match.

For a smaller first batch, `--train-resets 7 --val-resets 3` collects 30 episodes
across ten reset states. After collection, audit the archive and generate one
two-camera video with a synchronized physical-progress plot per episode:

```bash
python -m vla_libero.inspect_rollouts --dataset "$HOME/vla-libero/rollouts/drawer-act-20261006"
```

Results are under `inspection/`: `summary.json`, `outcomes.png`, and `videos/`.

Each condition uses the same reset and seed. Pauses hold zero arm motion and the
previous gripper command at steps 40–99; the policy is not advanced during the
pause and its action queue is reset afterward. Noisy executions add Gaussian
noise (standard deviation 0.35) to six normalized arm action components, clipping
to [-1, 1] and preserving the gripper command. These are controlled interventions;
their failures should be distinguished from unmodified policy failures.

Episodes end at official LIBERO success/termination or 300 actions. Simulation
runs at 20 Hz; timestamps use the actual environment frequency, rather than the
source demonstration dataset's 10 Hz metadata. All variants of an initial state
stay in the same split. These resets are held out from ACT training only in the
validation split; this collection does not introduce unseen tasks or scenes.

## Files and labels

`manifest.json` records provenance, outcomes, and reset mappings. Each episode
is an independently committed, losslessly compressed HDF5 file:

- `action`, `policy_action`, `intervention`, `reward`: T executed transitions.
  Policy proposals are NaN during pauses, when no policy inference occurs.
- `observation/state`, `simulator_state`, `drawer_qpos`, `success`, `progress`,
  `timestamp`, and `images/*`: T+1 observations, including the terminal frame.
  Action t takes observation t to observation t+1.
- `initial_source_state`: the source state before ten settling steps.
- `metadata` attribute: split, source demonstration, condition, seed, outcome,
  task text, simulation frequency, and joint threshold.

The metadata's `frames` field is the source demonstration length; `steps` is the
number of collected actions.

Images retain the simulator/model-input orientation. Physical progress is
`clip(drawer_qpos / -0.14, 0, 1)`, derived from the cabinet's opening threshold;
official success uses the strict inequality `drawer_qpos < -0.14`. Progress may
decrease and does not become one merely because an episode ends. This label
measures drawer opening, not approach or grasp progress.

These files are a rollout archive, not a native LeRobot dataset. Training SARM on
them requires a loader/exporter that preserves physical labels and terminal
outcomes; the existing single-stage time-target processor would incorrectly
assign near-complete progress to the end of a failed rollout.

## First batch: 2026-10-06

ACT checkpoint `020000`, seed 6000, seven training and three validation resets:

| Condition | Episodes | Successes | Failures |
| --- | ---: | ---: | ---: |
| Clean | 10 | 10 | 0 |
| Paused | 10 | 10 | 0 |
| Noisy | 10 | 2 | 8 |

The 21/9 episode split contains 7/3 independent reset states. There are 5,688
actions, durations range from 5.1 to 15 seconds, and the compressed archive is
918 MB. One failed training rollout reached 84% drawer opening before regressing
to 53%; a held-out failure reached 42% and ended at 14%.

Data is stored in WSL at `/home/stephen/vla-libero/rollouts/drawer-act-20261006`.
All 30 episodes passed the image, transition, terminal-label and split audit.
Videos include every terminal frame. These are controlled failures from one task,
and the existing SARM checkpoint has not been retrained on this archive.
