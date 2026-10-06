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
