# Single-stage LIBERO SARM

The drawer recipe trains LeRobot 0.6.1's native `SARMRewardModel` on
`open the middle drawer of the cabinet`, using the same pinned dataset and
34/9 episode split as the ACT experiment. It uses the agentview camera,
robot state, and task text. It does not train an action policy.

```bash
bash projects/libero/scripts/setup-wsl.sh
export LIBERO_CACHE="$HOME/vla-libero/cache"
export LIBERO_DATA_ROOT="$HOME/vla-sarm"
python -m vla_libero.train_sarm --config configs/libero/libero-drawer-sarm.yaml
```

Activate the project environment first. The module launcher also works in an
existing environment with the project and `lerobot[sarm]==0.6.1` installed.
Use `--dry-run` to check the resolved configuration. Each run requires a fresh
output directory. Models and data stay outside Git; nothing is pushed to the Hub.

## Training and validation

The recipe uses 5,000 updates, batch 8, the default 119M-parameter SARM
architecture, and a nine-frame bidirectional window with a 10-frame gap
(one second at this dataset's 10 Hz). CLIP ViT-B/32 is frozen. Frame embeddings
are cached under `LIBERO_CACHE/sarm-features` with dataset revision, episode
selection and camera in the cache identity; temporal windows remain episode-local.
State normalization is computed only from training frames.

Single-stage targets follow normalized episode time, capped at 0.999 by the
native processor. Language perturbation uses the native implementation during
training and is disabled for validation. Rewind is disabled: LeRobot 0.6.1's
rewind placeholders and target indices differ, and its loss includes padded
positions. Setting `max_rewind_steps=0` avoids both issues.

Every 500 updates, training evaluates a fixed subset of held-out frames and
saves a native model and optimizer checkpoint, retaining only the latest one. After
training, the workflow reloads the saved model and training statistics and
scores every frame in all nine validation episodes. It explicitly selects the
center of the bidirectional window. `validation/metrics.json` reports MAE,
MSE and a constant-0.5 baseline; `predictions.json` contains frame-level results,
and `progress.png` plots predicted and target progress. The adjacent
`.experiment.json` records configuration, split, versions, checkpoint and results.

The launcher starts fresh runs; it does not expose a resume option. The
inference processor is reconstructed with `make_reward_pre_post_processors`
using the saved model config, `training_stats.pt`, and dataset metadata, as in
`evaluate_checkpoint`. The upstream saved SARM processor does not by itself
serialize its required configuration and metadata. The feature cache is a
training acceleration only; final evaluation decodes real images again.

## Interpretation

These are successful demonstrations with time-derived progress targets, not
labeled success/failure examples. Validation measures agreement with that time
proxy on held-out demonstrations, not failure detection or learned reward
reliability under policy distribution shift. The default bidirectional context
uses future frames, so this configuration is suited to offline trajectory
scoring, not causal online reward evaluation.

The [SARM guide](https://huggingface.co/docs/lerobot/en/sarm) describes the method.
LeRobot 0.6.1 uses `TrainPipelineConfig.reward_model` rather than the guide's
older `policy.type=sarm` interface.

## Completed run (2026-10-05)

The 5,000-update run used 34 training demonstrations (4,783 frames) and nine
held-out demonstrations (1,236 frames) on an RTX 5090. Training took about
six minutes with cached CLIP embeddings. The final checkpoint was reloaded
and evaluated from raw video, with these frame-weighted results:

| Metric | Value |
| --- | --- |
| Progress MAE | 0.026344 |
| Progress MSE | 0.001185 |
| Constant-0.5 MSE | 0.084549 |

Most predicted curves closely follow the time targets; episode 772 has a
larger lag and a decline near its end. Predictions are not constrained to be
monotonic. These results do not establish failure detection or online reward
quality.

The run is `libero-drawer-sarm-20261005` under
`/home/stephen/vla-sarm/runs` in Ubuntu WSL. Its model is at
`checkpoints/005000/pretrained_model`, with `training_stats.pt` at the run root.
The isolated runtime is `/home/stephen/.venvs/vla-sarm`; the dataset and feature
cache are under `/home/stephen/vla-libero/cache`. The W&B run is
[vh59ool5](https://wandb.ai/rlgoats/vla-libero/runs/vh59ool5).

All 23 LIBERO/shared tests pass, including a GPU comparison of cached versus
raw-image preprocessing. CLIP embedding cosine similarity exceeds 0.99999;
small absolute differences also occur between native TF32 batches of different
sizes. State windows and targets match. Ruff, lockfile validation, checkpoint
save/reload, and the full held-out evaluation pass.

## Synchronized videos and episode lengths

Create one 720p MP4 per held-out episode, using saved predictions without
rerunning inference, then analyze error versus episode duration:

```bash
python -m vla_libero.visualize_sarm --experiment /path/to/run.experiment.json
python -m vla_libero.sarm_length_analysis --experiment /path/to/run.experiment.json
```

Videos in `validation/videos` show the recorded agentview camera, an advancing
prediction curve, the episode-time target, and signed error. Frame IDs and
encoded timestamps are checked against every prediction at the dataset's
10 fps. The camera retains the original model-input orientation.
`length_analysis.png`, `.csv` and `.json` report MAE, RMSE, bias and tail errors
per episode. Video duration includes the final frame's display interval;
the graph's last timestamp is one frame interval earlier.

| Episode | Duration (s) | MAE (progress percentage points) |
| --- | --- | --- |
| 780 | 12.1 | 2.34 |
| 754 | 12.5 | 2.57 |
| 779 | 12.6 | 0.94 |
| 765 | 12.8 | 1.17 |
| 725 | 12.9 | 2.40 |
| 772 | 13.3 | 4.50 |
| 734 | 15.6 | 1.69 |
| 792 | 15.8 | 3.11 |
| 802 | 16.0 | 4.50 |

The episode-weighted MAE is 2.58 percentage points, versus the frame-weighted
2.63. The descriptive duration/MAE Pearson correlation is +0.41, but nine
episodes across this narrow duration range cannot establish a length trend.
Five episodes are shorter than 13 seconds; none are between 14 and 15 seconds.
The 13.3-second and 16-second episodes have the largest mean errors. Episode
772 tends to underestimate progress; episode 802 tends to overestimate it.
