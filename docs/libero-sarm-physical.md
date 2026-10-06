# SARM on generated LIBERO rollouts

This recipe uses the native single-stage SARM architecture with physical drawer
opening targets from [collected rollouts](libero-rollouts.md). The original
demonstration recipe still uses elapsed-time targets and is unchanged.

```bash
export LIBERO_DATA_ROOT="$HOME/vla-libero"
export SARM_DATA_ROOT="$HOME/vla-sarm"
python -m vla_libero.train_sarm_rollouts --config configs/libero/libero-drawer-sarm-physical.yaml
python -m vla_libero.visualize_sarm_rollouts --run "$SARM_DATA_ROOT/runs/libero-drawer-sarm-physical-20261006" --log-wandb
```

Use the LIBERO environment. Each training run needs a fresh output directory.
CLIP frame features are cached by HDF5 content hash, camera, encoder revision and
image processor. Models, features, videos and rollout data remain outside Git.

## Data and sampling

The expanded corpus has 129 episodes: clean, paused and noisy variants of all 43
matched demonstration resets. It combines the first 30 episodes with three
disjoint collection shards. Generate the remaining 99 episodes by running the
collector with `--skip-train-resets 7 --skip-val-resets 3 --num-shards 3` and
`--shard-index 0`, `1`, or `2`, using a separate output directory for each shard.
The source ACT policy, seed and intervention settings stay fixed.

Training uses the original 34 ACT training reset states (102 episodes). Of the
nine original held-out states, the first four sorted IDs form validation (12
episodes), and the remaining five form test (15 episodes). All variants of each
reset stay together. Checkpoint selection sees validation only; test is scored
after selection. These splits measure generalization across resets of one task.

Each 16-sample batch contains eight successful and eight failed episodes, sampled
with replacement uniformly within outcome. This is a starting recipe, not an
established optimal ratio. Sampling whole episodes prevents 300-step timeouts
from receiving more weight just because they are longer.

Within the selected episode, half the time sample a frame uniformly; otherwise
sample uniformly among its nonempty progress groups, then uniformly within the
group. Groups are closed (≤0.01), partial (0.01–0.99), and near-complete (≥0.99).
This supplements outcome balancing: successful episodes also contain many
zero-progress approach frames. Validation and test evaluate every frame without
resampling, with separate outcome, progress and duration summaries.

## Physical supervision and causal inputs

Inputs are the agentview image, eight-dimensional robot state, and task text.
Drawer joint position, success flags, intervention names and episode duration
are excluded from inputs. Drawer position supplies only the regression label.
State normalization uses training frames only; frozen CLIP encodes images/text.

Nine observations contain the current frame and eight past frames, spaced ten
frames apart (0.5 seconds at 20 Hz). Episode starts repeat their first frame.
No future observations enter a prediction. Loss is MSE on the current frame,
so clamped context frames do not receive extra supervision.

The native single-stage processor would generate time targets, and the native
stage-plus-fraction loss would wrap an exact label of 1 to a fractional value of
zero. This trainer bypasses both and regresses the physical [0,1] target directly
with SARM's subtask head. The one-class stage posterior is identically one, so its
classifier is frozen. A test checks equivalence to native `calculate_rewards`
inference. Language perturbation and rewind augmentation are disabled.

This target measures drawer opening, including reversals. It does not assign
progress to approach or grasp. It is not directly comparable to MAE against the
original demonstration-time targets.

The collected corpus contains 91 successes and 38 failures: clean 42/1,
paused 41/2, and noisy 8/35. Training contains 72 successes and 30 failures;
validation 8/4; test 11/4. Failed episodes account for about 46% of training
frames despite being only 29% of training episodes, because they last longer.
The sampler controls episode/outcome weights explicitly rather than imposing a
quota on the files retained in the archive.

## Training and artifacts

The recipe trains from scratch for 5,000 updates with AdamW, learning rate 5e-5,
500-step warmup, cosine decay to 5e-6, weight decay 1e-3 and gradient clipping at
1. Validation runs every 500 updates. Selection minimizes mean episode MAE,
averaged equally across successful and failed validation outcomes.

`checkpoints/best/pretrained_model` and `checkpoints/last/pretrained_model` are
native SARM checkpoints. `training_stats.pt` stores state normalization;
`experiment.json` records data hashes, split IDs and the custom input/target
protocol. Inference must use this normalization and causal window construction,
rather than the native time-target processor. The saved optimizer state supports
future continuation work, but this launcher currently starts fresh runs only.

`history.json` records the learning curve. `val/` and `test/` contain predictions
and metrics, including zero, training-mean and normalized-time baselines.
`visualizations/` contains learning curves, test duration/error plots, per-episode
progress plots, and synchronized two-camera videos. Terminal completion counts
use a predeclared prediction threshold of 0.9; this is an approximate completion
decision, not a calibrated probability of eventual success.

## Results: 2026-10-06

[W&B run](https://wandb.ai/rlgoats/vla-libero/runs/od0jvv0d).
The selected checkpoint is update 2,000, with validation outcome-balanced episode
MAE 0.02349. That metric was 0.04160 at update 500 and 0.02532 at update 5,000:
longer training helped initially, then fluctuated without beating update 2,000.
The checkpoint has 119.2M parameters, of which 59.9M in the subtask model train.

Test results cover 2,871 observations in 15 episodes from five reset states:

| Subset | Drawer-progress MAE |
| --- | ---: |
| All test frames | 0.03125 |
| Successful episodes | 0.01599 |
| Failed episodes | 0.05238 |
| Partial-opening frames | 0.06523 |
| Duration ≤7.5 seconds | 0.00921 |
| Duration >7.5–12 seconds | 0.01952 |
| Duration >12 seconds | 0.05238 |

Always predicting zero gives MAE 0.05090; normalized episode time gives 0.44910.
All long test episodes are failures, so length is confounded with outcome and
condition. The terminal threshold gives 10 true positives, four true negatives,
and one false negative. These are results on one task and five test resets.

The largest episode error is `val_780_noisy` (MAE 0.18438). At frame 210 (10.5 s),
the model predicts 0.6771 while the middle drawer remains closed. Saved simulator
state confirms the top drawer is displaced -0.0976 m, the middle drawer 0 m,
and the bottom drawer 0 m. This wrong-drawer opening is a useful hard negative;
additional failure diversity is a higher priority than simply adding epochs.

The run is stored at
`/home/stephen/vla-sarm/runs/libero-drawer-sarm-physical-20261006` in WSL.
All 27 held-out videos, prediction plots and the learning curve are logged to
the W&B run. The new physical-target scores are not a like-for-like comparison
with the earlier time-target SARM scores.
