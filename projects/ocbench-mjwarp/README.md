## OCBench workflow

Native GPU demonstrations for `block-double-task2-v0` (stack anywhere), deferred batched cameras, LeRobot export and ACT training/evaluation. Native termination and randomization are preserved. Physical audits filter exports; released stable-stack status is a separate diagnostic.

```bash
sudo apt-get install ffmpeg
bash projects/ocbench-mjwarp/scripts/setup-wsl.sh
source ~/envs/ocbench/bin/activate
export MUJOCO_GL=egl
vla-ocbench-pipeline --config configs/ocbench/stack-act.yaml
```

The recipe retains 500 attempts and trains ACT on physically audited native successes. Native failures passing the same audits are exported separately. Every fifth attempt is assigned to validation before filtering. W&B logs to `vla-ocbench`; use `VLA_WANDB_NETRC_PATH` for an existing Windows netrc from WSL.

```bash
ocbench-mjwarp generate --output outputs/ocbench --episodes 32
ocbench-mjwarp export --source outputs/ocbench --output outputs/ocbench/dataset
MUJOCO_GL=glfw ocbench-mjwarp view --root outputs/ocbench --episode 0
ocbench-mjwarp replay-check --source outputs/ocbench --output outputs/replay-check --episodes 0 2 3
```

Actions are normalized joint/gripper deltas at 50 Hz. OGBench absolute-target checkpoints are incompatible. Front/wrist images default to 640×480; the policy state contains only proprioception. Raw archives retain N+1 simulator states, native outcomes, substep robot/environment penetration peaks, sampled plans and retry history. These numerical checks do not certify visual mesh or continuous-time collision freedom.

Export defaults to async NVENC with four episodes per batch, four timestamps per render, exact uint8 image statistics, 1 MiB packet buffers and GOP 2. Exports reuse render contexts, group episodes by length and overlap one batch commit with rendering. Videos go directly into LeRobot with bounded buffers and no decode/re-encode pass. Source IDs and splits are preserved; new LeRobot episode indices follow length order. Use `--encoder-backend cpu` for the software fallback. Standalone `render` is available for viewing. Generation and completed exports are reusable with the same configuration. Exports checkpoint after each batch and resume compatible partial datasets. A process watchdog restarts stalled GPU workers; older partial exports without checkpoints require a fresh output. Datasets, checkpoints and full videos remain outside Git. See the [planner comparison](../../docs/archive/ogbench/ocbench-planner-comparison.md).

The setup script installs OCBench as a regular package from an immutable commit of the [StephenWelch fork](https://github.com/StephenWelch/ocbench/tree/vla-integration-v1.0.2), including its simulator assets; no separate OCBench checkout is needed. It also installs the `gpu-video` extra required by the default exporter. Benchmarks and tuning options are recorded in the [workflow guide](../../docs/reports/ocbench-workflow.md#temporal-rendering-and-packet-buffering).

The `ocbench_mjwarp` package groups modules by stage. Shared contracts, the CLI and the pipeline stay at the package root.

- `sim`: environments and contact diagnostics
- `collect`: generation, Hub import and dataset preparation
- `export`: camera replay, video encoding and LeRobot export
- `evaluation`: policy rollouts and diagnostics
- `training`: the LeRobot worker, OCBench hooks and comparisons

Simulator stepping callbacks, absolute actuator targets, packed readback, native outcomes and GPU rendering/replay live in the fork. Contact audits, codec workers, scheduling and LeRobot workflows remain here. New collection/evaluation metadata records the installed fork revision separately from the upstream task revision. See [fork development](../../docs/reports/ocbench-workflow.md#ocbench-fork-development) for editable installs and pin updates.

Training and loss validation use TorchCodec CPU video decoding by default. Override `video_backend: pyav` in YAML (or `--video-backend pyav`) for the fallback. Policy resizing remains separate from full-resolution video decoding.

Prepare an audited combined dataset once, then reuse it across comparisons:

```bash
ocbench-mjwarp prepare-dataset --datasets outputs/stack/datasets --output outputs/stack/datasets/all
python -m ocbench_mjwarp.training.compare --config configs/ocbench/act-clean-actions-320-amp.yaml --dataset outputs/stack/datasets/all --output outputs/comparison --training-root outputs/comparison/training
python -m ocbench_mjwarp.export.benchmark_render --source outputs/stack --output outputs/export-benchmark --limit 2
```

Existing combined comparison datasets can be passed directly with `--dataset`. Comparisons retain the same unfiltered holdout and select training IDs without copying videos. Clean successes exclude pick retries and mistakes; missing annotations are rejected.

Pipeline and comparison recipes embed `training`; standalone `vla-ocbench-train` uses the same fields at the top level. Set `action_mode` to `delta`, `absolute_gripper` (delta arm), or `absolute` (joint-angle targets). Native overrides are a mapping, e.g. `overrides: {policy.chunk_size: 25, policy.n_action_steps: 25}` for open-loop 25-step chunks. Checkpoints from the image-normalization change onward remain resumable from their saved training specs. Older checkpoints and removed OGBench commands are unsupported.

Recorded-frame checks use `ocbench-mjwarp evaluate-recorded --dataset <dataset> --checkpoint <pretrained_model> --output <report.json>` and compare targets in the checkpoint's action representation. These are prediction checks, not simulator success evaluations.

## Browse episodes with Rerun

Open the whole LeRobot dataset to switch episodes in Rerun's recordings list without restarting. Run the newer viewer in an isolated environment; it does not need LeRobot's older `viz` extra:

```bash
uvx --from 'rerun-sdk==0.38.1' rerun /path/to/dataset
```

For graphics acceleration in a Windows browser while the data stays in WSL:

```bash
uvx --from 'rerun-sdk==0.38.1' rerun --web-viewer --renderer webgpu /path/to/dataset
```

Open the URL printed by Rerun in Windows Chrome or Edge (default web port 9090). Enable browser graphics acceleration and check `chrome://gpu` or `edge://gpu` for hardware-accelerated WebGPU. See [dataset browsing and WSL graphics](../../docs/reports/ocbench-workflow.md#dataset-browsing-and-wsl-graphics) for the current dataset path, split selection and native WSLg troubleshooting.

## Single-trajectory diagnostic

`vla-ocbench-train --config configs/ocbench/act-overfit-episode001.yaml` fits one clean training episode from scratch. Explicit `overfit: true` requires exactly one selected episode and `validation_fraction: 0`. Statistics, loss probes and reset-seed rollouts use only that episode; reports contain training metrics and no validation scores. The recipe uses absolute actions, 25-step open-loop chunks, 320×240 images, BF16 AMP and 5,000 updates. Override `--output` for a fresh run.

For `lerobot-dataset-viz --mode distant`, add `--display-compressed-images`: the default 1 GiB Rerun server buffer can evict early uncompressed camera frames while action curves remain visible. See [viewer instructions](../../docs/reports/ocbench-workflow.md#dataset-browsing-and-wsl-graphics) for the full command. This affects visualization only.

Training defaults to native relative arm and gripper actions (`action_mode: delta`). ACT experiments can opt into `per_timestep_normalization: true` together with `percentile_normalization: true` to fit action bounds separately at each chunk offset. Use this project's training/evaluation entrypoints to restore the chunk-decoding adapter when loading these checkpoints. The batch-32, 5k-update recipes are `configs/ocbench/act-overfit-per-timestep-{absolute,relative}.yaml`; see the workflow notes for details.

Standalone and periodic rollout evaluation default to 200 fresh random episodes, batched four at a time, with native OCBench metrics under W&B `evaluation/`. Train/validation loss probes remain separate. Use `configs/ocbench/eval-reference.yaml` for explicit LeRobot reference runs; `--protocol dataset --episodes <count>` restores recorded-state diagnostics. See the [evaluation protocol](../../docs/reports/ocbench-workflow.md#reference-ocbench-evaluation-protocol-2026-10-07).

Evaluation streams videos through a bounded queue. The ACT evaluator uses GPU actions: `vla-ocbench-eval --checkpoint <pretrained_model> --dataset <dataset> --output <output> --rollout-backend chunked`. Start with the default render batch of 1; temporal batches 2/4 are optional. `auto` selects the batched evaluator for CUDA open-loop ACT and LeRobot otherwise; `--rollout-backend lerobot` explicitly selects the reference. Acceptance requires exact images/actions on identical states, with independent rollout metrics assessed against reference variability. See [evaluation batching](../../docs/reports/ocbench-workflow.md#batched-act-evaluation) for configuration and benchmarking.

`ocbench-mjwarp verify-eval --checkpoint <pretrained_model> --dataset <dataset> --output <verification-output>` checks exact camera pixels, decision states and ACT commands on a shared reference trajectory, using temporal batches 1/2/4 with and without full-frame RGB. It supports YAML configuration and one batch of up to four episodes. Use `--max-steps 27` for a quick dataset-state check; the default is 2,500 steps. `report.json` and `trajectory.npz` preserve the evidence. Independent physics/termination comparisons remain separate (`ocbench-mjwarp benchmark-eval`).

Import the official OCBench stacking release with `vla-ocbench-pipeline --config configs/ocbench/import-stack.yaml`. This recipe keeps 100 train and 20 validation episodes of all outcomes, renders through the shared exporter, and leaves training disabled. Official splits and source provenance are preserved; imported successes have unknown contact audits and regrasp counts. See [Hub import](../../docs/reports/ocbench-workflow.md#official-ocbench-hub-import). Test direct 320×240 rendering with `configs/ocbench/import-stack-320.yaml`; evaluation uses the dataset’s recorded resolution. Run `ocbench-mjwarp benchmark-export --config configs/ocbench/benchmark-export.yaml` for the serial export comparison.
