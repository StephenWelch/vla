> Historical experiment log. Earlier benchmark commands, flat comparison configs, and OGBench references below describe the implementations used for those measurements; they are not current entrypoints. See the [OCBench README](../../projects/ocbench-mjwarp/README.md) for the consolidated workflow. The experimental GPU runner and rendered-video re-exporter were removed; `benchmark_render` now measures the production exporter.

# OCBench collection and ACT workflow

The native `block-double-task2-v0` controller replaces the planner for the new stacking collection. Its 50 Hz actions, randomization, retries and native stopping conditions are preserved. Existing OGBench planners and checkpoints remain available separately. The original installation used upstream `e2cd2f72110b66bd65afab1b855d81ebc73aeacc`; the current installation uses the fork described below.

## OCBench installation

OCBench is a regular installed library from `StephenWelch/ocbench`, pinned to an immutable fork commit in `projects/ocbench-mjwarp/pyproject.toml` and its `uv.lock`. The fork branch `vla-integration-v1.0.2` is based on upstream v1.0.2 (`ab6a2c2602b9ac2196e786aea7b7fab2fe779d98`). Earlier fork commits on `vla-integration` are based on upstream `e2cd2f72110b66bd65afab1b855d81ebc73aeacc`. Its wheel includes native controllers, MJWarp kernels and model assets. Run `bash projects/ocbench-mjwarp/scripts/setup-wsl.sh` for a fresh environment; a separate checkout is not required for normal use.

The original upstream installation and parity checks are historical evidence. New reports retain the upstream base revision and separately record the installed simulator source/commit. Existing datasets and checkpoints are not rewritten.

## OCBench fork development

Keep the fork outside this monorepo. With the simulator virtual environment active:

```bash
git clone --branch vla-integration-v1.0.2 git@github.com:StephenWelch/ocbench.git ~/code/ocbench
uv pip install --no-deps -e ~/code/ocbench
MUJOCO_GL=egl python -m pytest ~/code/ocbench/tests/test_vla_extensions.py
```

Editable runs record their checkout path, commit and dirty state. Normal Git installations record the resolved immutable commit; wheel installs without Git provenance leave the revision unknown. Update the dependency SHA and project lockfile together after publishing a tested fork commit. Update `config.COMMIT` only when the upstream task/controller base changes. Re-run action, camera, native-outcome and shared-input parity checks before changing the pin. Return to the locked installation with the setup script above (set `OCBENCH_ENVIRONMENT` if using a different environment).

The fork owns control-step callbacks, action execution, native state/outcome access and GPU rendering/replay. Callbacks enqueue capture-safe GPU work, and registration invalidates the CUDA graph; chamber/switch preserve their task-specific updates. Contact-audit policy, codec workers, scheduling, dataset handling and LeRobot orchestration stay in this monorepo. Native delta actions, 50 Hz physics, camera profiles and success semantics are unchanged. Historical collections remain readable; start a new collection when simulator provenance changes rather than mixing revisions in a resumed collection.

`ocbench.mjwarp.rendering` provides `BatchRenderer`, `TemporalRenderer` and `TrajectoryRenderer`, plus camera shape/profile helpers. The live path captures cached transforms and per-world appearance without recomputing kinematics; recorded-state replay uploads trajectories once and computes kinematics explicitly. Native OCBench rendering methods are unchanged. Evaluation, standalone episode rendering, export and previews share these APIs; CLI commands and defaults remain the same (evaluation temporal batch 1, export temporal batch 4).

GPU frames use BGRA in timestamp-major/world-minor order. A rendering slot owns its pixels and completion event; codec workers wait for the event and finish their GPU reads before the scheduler reuses it. The fork owns render contexts and replay buffers; this repository owns worker futures, codecs, videos, statistics and compatibility checks. Partial batches pad only rendering worlds, never exported episode lengths. CUDA graph replay remains restricted to temporal batch 1.

## Data contract

Each attempt retains N actions and N+1 states, including the terminal state before upstream parking. Metadata includes reset/oracle seeds, train/validation assignment, native success/health, completion reason, contact peaks, numerical/capacity validity, stable-stack diagnostics, native timing distributions and sampled keyframe plans. Plans include world poses, gripper targets, tangents, mistake flags, RNG counters and retry counts. These are planned motion annotations, not measurements of actual grasp contact points.

Exported successes require native success, native workspace health, finite physics, no capacity overflow and robot/environment penetration within 1 mm for non-pad contacts and 3 mm overall. Valid native failures use the same checks. Solver/line-search iteration-budget flags are retained separately and do not alone invalidate an attempt. The contact audit covers simulator collision geometry at physics substeps; it does not certify visual mesh, self-collision or continuous-time collision freedom. Stable released stacks are a separate diagnostic and are not required: native episodes can terminate while the gripper still holds a block.

Actions are seven normalized joint/gripper deltas with native scales, not the existing OGBench absolute targets. Dataset/checkpoint camera and action profiles must match. Policy inputs contain 18 proprioceptive values and two RGB images; privileged object state stays in replay/annotations. Images are 640x480, with native OCBench front and wrist optics. Rendering replays stored states in GPU batches, updates ray-tracing bounds, and feeds bounded queues directly into concurrent LeRobot video encoders. The writer commits encoded episodes without decoding or re-encoding; preview videos are byte copies.

## Verification

The 32-attempt integration pilot (reset seeds 82000-82031) produced 26 native successes, 23 contact-audited successes, three valid failures and six contact-invalid attempts. This pilot preceded addition of explicit capacity-overflow recording; production records that evidence as well. See [collection W&B](https://wandb.ai/rlgoats/vla-ocbench/runs/i989lbt9).

- All 32 archives passed N+1-state and non-parked terminal-state checks.
- Eleven usable attempts were rendered; front/wrist samples were visually inspected at initial, intermediate and final states.
- Four successes (7,536 frames) and one failure (2,500 frames) exported and loaded through LeRobot. Successes split into three train and one validation episode.
- A two-update ACT smoke run completed separate train/validation loss probes and one three-step rollout per split. Checkpoint reload and standalone evaluation also passed. [Training W&B](https://wandb.ai/rlgoats/vla-ocbench/runs/cr9me5mo). This verifies integration, not learned task competence.
- Shared training/contact/config/tracking regressions passed 49 tests; OCBench contract and native/instrumented GPU parity passed four. Rendering/CLI tests passed 18 initially; two resume tests exposed tuple/list config serialization and passed after canonicalizing the saved-run comparison. Ruff and lockfile checks passed.

Pilot artifacts are under `C:\Users\steph\data\vla\ocbench-integration-pilot`. The compatible existing WSL environment `/mnt/e/vla-ogbench/venv` was used for these runs to avoid duplicating large GPU dependencies on the nearly full E: drive. The new setup script creates a separate environment for a fresh installation. PyAV is used for video writing and decoding; an optional TorchCodec shared-library warning does not prevent this path.

## Production recipe

```bash
MUJOCO_GL=egl vla-ocbench-pipeline --config configs/ocbench/stack-act.yaml
```

The recipe uses 500 attempts, 32 worlds, reset seeds 83000-83499 and oracle seeds 93000-93499. Every fifth attempt is validation, assigned before outcome filtering. All raw attempts remain; only audited native successes/failures are rendered/exported. The pipeline estimates storage before rendering, checks a 4 GiB reserve between batches, and verifies exported datasets load.

ACT trains from scratch for 20,000 updates on audited native successes, with batch size eight and 40-step action chunks. Normalization statistics use training episodes only. Loss probes run every 1,000 updates; policy rollouts run every 2,000 on ten fixed train and ten fixed validation reset states, up to 2,500 steps each. Native success, audited success, contact/physics validity, truncation and stable-stack diagnostics are separate metrics. Evaluations use the policy without oracle recovery. Checkpoint retention keeps latest and best validation checkpoints.

The full pipeline was launched under a hidden Windows WSL host process: [collection W&B](https://wandb.ai/rlgoats/vla-ocbench/runs/o3voj764). Its first 32 attempts produced 28 native successes, 23 audited successes, three valid failures and six invalid attempts. Output is `C:\Users\steph\data\vla\ocbench\stack-500`; `status.json`, `pipeline.log`, `pipeline.stderr.log` and `tracking.json` report progress. ACT starts automatically after rendering/export. A launch is not a completed collection or training result.

Generation resumes committed attempts with the original batch layout; completed exports are reused. Standalone `render` remains available for viewing. Export uses the production direct encoder; compatible partial exports resume from durable checkpoints. Interrupted training resumes through `vla-ocbench-train --config <run>/train.json --resume <checkpoint>/pretrained_model`; the pipeline does not silently restart or overwrite a training run.

## Direct rendering benchmark

A matched test of 16 episodes, sampling 64 states each with two 640x480 cameras and H.264 CRF 18 encoding, measured 124 paired-camera frames/s at four worlds, 103 at eight and 97 at sixteen. Initialization was excluded; other workloads were active, and this short test is not a full-export speedup measurement. Larger batches increased encoder backpressure, so the default remains four worlds, with one encoder thread per camera and eight queued frames. Override `render_batch_size`, `encoder_threads` and `encoder_queue_size` in the pipeline YAML. Reproduce with `python -m ocbench_mjwarp.benchmark_render --source <collection> --output <benchmark>`.

The direct encoder handoff is pinned to the installed LeRobot version, now 0.7.1. Tests check frame counts, timestamps, episode boundaries, image statistics and camera identity after dataset reload. Raw attempts and previously rendered videos are retained.

The complete-episode direct-export check wrote two episodes (3,501 frames) in 32.5 seconds. Reload checks decoded every frame in both cameras and verified raw action/state alignment, timestamps and finite image statistics. Five encoder/contract/native-parity tests passed. Production resumed with batch size four; `pipeline-direct.log` and `pipeline-direct.stderr.log` record this launch.

### NVENC sweep

Production was stopped with 72 successes committed; its partial export and all raw attempts are retained. The matched sweep used 32 episodes, 128 sampled frames each, two 640x480 views, GOP 2, and the same bounded queues/statistics path. NVENC used constant QP 18; CPU x264 used CRF 18. Those settings are not equal-quality targets.

| Worlds | NVENC p1 paired frames/s | NVENC p3 paired frames/s |
| --- | ---: | ---: |
| 1 | 98.4 | 91.4 |
| 2 | 109.8 | 106.2 |
| 4 | 97.4 | 94.5 |
| 8, 16, 32 | Encoder initialization failed | Encoder initialization failed |

The four-world CPU control achieved 181.2 paired frames/s. Encoded totals were 33.5 MB for CPU, 71.5 MB for p1 and 60.3 MB for p3. Timings include encoding/drain but exclude simulator initialization and warmup. Hardware acceleration did not improve this short-clip path. Larger NVENC batches failed inside `avcodec_open2`; each world requires two concurrent sessions. This establishes tested working/failing batch sizes, not the exact driver session limit.

LeRobot 0.6.1 rejects named NVENC presets during numeric option validation; the benchmark resolves names using PyAV's codec option enumeration. Reproduce with `python -m ocbench_mjwarp.benchmark_render --source <collection> --output <fresh-output> --codec h264_nvenc --preset p1 --episodes 32 --frames 128 --batch-sizes 1 2 4 8 16 32`. Reports retain failures rather than treating them as throughput results. Artifacts are in `C:\Users\steph\data\vla\ocbench\nvenc-sweep`.

A longer-clip control used four episodes resampled to 2,048 frames each (8,192 paired frames). CPU at four worlds achieved 139.3 paired frames/s; NVENC p1 at two worlds achieved 131.6. Including simulation setup, wall times were effectively tied: 65.49 versus 65.43 seconds. Files totaled 64.6 versus 130.4 MB. NVENC reduced queue waiting (7.77 to 4.12 seconds), but replay/render time increased (49.02 to 53.93 seconds). These measurements show no end-to-end advantage for the current host-frame LeRobot encoding path; they do not measure a GPU-resident NVENC pipeline. Keep CPU encoding pending a different optimization. Production remains paused after the benchmark.

### GPU-resident export pilot

`ocbench_mjwarp.gpu_export` is an opt-in experiment, not the production exporter. It uploads trajectories once, exposes borrowed packed GPU images from the shared renderer, and feeds CUDA tensors directly to PyNvVideoCodec 2.2.3. Only the same 120x160 RGB samples used by LeRobot image statistics cross to CPU; encoded H.264 packets are remuxed into MP4 and committed with the native LeRobot writer. Two worlds use four bounded encoder sessions. This pilot does not decouple larger rendering batches from encoder concurrency or overlap rendering with asynchronous GPU encoding.

Two complete production episodes (3,587 paired-camera frames, 640x480 at 50 Hz) produced:

| Path | Export seconds | Paired frames/s | Video MB |
| --- | ---: | ---: | ---: |
| Existing replay + x264 | 22.18 | 161.7 | 33.3 |
| GPU replay + x264 | 21.88 | 163.9 | 33.3 |
| GPU replay + direct NVENC | 29.08 | 123.4 | 61.3 |
| CUDA graph replay + x264 | 31.00 | 115.7 | 33.3 |
| CUDA graph replay + direct NVENC | 42.13 | 85.1 | 61.3 |
| Existing replay + x264 veryfast | 25.01 | 143.4 | 33.9 |

Times include rendering, statistics, encoding, remux, episode commit and dataset finalization; setup and post-export validation are excluded. These are single small runs, not confidence intervals. The 1.4% GPU replay difference is too small to establish a gain. NVENC QP 18 is not x264 CRF 18; the larger GPU-encoded videos also had higher sampled PSNR. None of these synchronous-pilot results justifies replacing the current exporter.

All paths passed pixel-exact replay checks at initial/middle/final states, complete video decoding and timestamp checks, dataset reload and sampled action/state alignment. Minimum sampled decoded-image PSNR was 39.2 dB or higher. Direct-GPU and baseline image statistics were identical for both cameras. Full reports/configurations/datasets are under `C:\Users\steph\data\vla\ocbench\gpu-pilot`. Production remains paused, retaining the earlier 72 committed successes and all raw attempts.

Install the optional `gpu-video` extra to reproduce (the pilot used `/mnt/e/vla-ogbench/venv` with `PyNvVideoCodec==2.2.3`):

```bash
MUJOCO_GL=egl python -m ocbench_mjwarp.gpu_export \
  --source <collection> --output <fresh-pilot-directory> --mode device --worlds 2
```

Use `--mode host` for the existing path, `--mode replay` for GPU replay with CPU encoding, `--graph` for CUDA capture, or `--mode host --cpu-preset veryfast` for the software preset control. `--max-frames 16` provides a short smoke test. PyNvVideoCodec 2.2.3 requires uppercase preset names and returns packet dictionaries, unlike the bytes-returning examples in parts of its online documentation.

Ten GPU replay/shared-renderer regression tests passed (three native rasterizer visibility tests were deselected); Ruff and lockfile checks passed.

### Asynchronous GPU export pilot

`--mode async --buffer-frames 2` overlaps GPU replay/rendering with encoding, statistics and compressed-packet writes. Each world owns one worker and two persistent NVENC sessions on an independent CUDA stream. A bounded ring copies the renderer's reusable image storage, transfers only statistics samples to pinned CPU buffers, and records a readiness event. A slot cannot be reused until every consuming worker has finished its input stream and statistics update. Per-world queues preserve frame order; slow workers apply backpressure and failures propagate to the producer. The main thread commits finished episodes through LeRobot after workers flush/remux their videos.

This prototype supports one to four worlds (two to eight encoder sessions). Rendering batch size and session count remain coupled; it does not yet multiplex chunks across a smaller encoder pool. Full-resolution frames stay on GPU. At two worlds, a two-frame ring uses 9.4 MiB of GPU snapshots plus 0.44 MiB of pinned host samples, excluding trajectories and internal renderer/encoder allocations.

On the same two complete episodes (3,587 paired frames):

| Path | Export seconds | Paired frames/s |
| --- | ---: | ---: |
| CPU baseline | 23.96 | 149.7 |
| Synchronous GPU | 30.59 | 117.2 |
| Async GPU, two buffered frames | 18.59 | 193.0 |
| Async GPU, eight buffered frames | 18.50 | 193.9 |
| CPU baseline repeated afterward | 23.16 | 154.9 |

Async reduced elapsed export time by approximately 20–23% relative to the CPU controls and 39% relative to synchronous GPU encoding in this pilot. Increasing buffer depth did not materially improve throughput. Both async outputs were byte-for-byte identical to the synchronous GPU MP4s, and all dataset statistics matched exactly. NVENC output remained larger than the CPU baseline at the tested settings (61.3 versus 33.3 MB); QP 18 and CRF 18 are not equal-quality targets. These are small pilot measurements, not a production throughput guarantee.

```bash
MUJOCO_GL=egl python -m ocbench_mjwarp.gpu_export \
  --source <collection> --output <fresh-pilot-directory> \
  --mode async --worlds 2 --buffer-frames 2
```

The same options can be supplied through `--config <yaml>`. Artifacts are under `C:\Users\steph\data\vla\ocbench\async-pilot`. Production remains paused; the partial production dataset is preserved.

A matched four-world comparison exported 5,151 paired frames in 36.63 seconds with the CPU baseline and 22.85 seconds with async GPU encoding (140.6 versus 225.4 paired frames/s). That is 1.60x throughput, or 37.6% less export time, on this small workload. All video frames/timestamps decoded correctly, sampled action/state/image checks passed, and aggregate statistics matched the CPU dataset exactly. Encoded size was 43.9 MB for CPU and 80.8 MB for NVENC. The two-frame ring occupied 18.75 MiB of GPU snapshots and 0.88 MiB of pinned samples at four worlds.

Six targeted tests passed: delayed-consumer buffer ownership at depths one and three, injected encoder failure/cleanup, GPU replay parity with/without CUDA graphs, and native LeRobot episode handoff. Ruff passed. `async-pilot/comparison.json` contains the matched reports and byte/statistics comparisons. Four-world async is a promising production candidate; this prototype is still opt-in, preserves the eight-session ceiling, and has not been run across the full collection.

### Async statistics investigation

Profiling the same four episodes (5,151 paired frames) found that native image statistics consumed 30.68 seconds of summed worker time, versus 12.81 seconds in NVENC calls. Workers overlap, so these are not additive wall-clock costs. CUDA event intervals include launch gaps and contention, not just kernel execution. The export took 21.84 seconds, including 12.93 seconds of producer backpressure.

The opt-in `--image-stats uint8` path replaces the adaptive 5,000-bin image histogram with exact 256-bin RGB counts on CPU. It samples the same pixels, accumulates moments in float64, and computes exact linear-interpolated quantiles at episode completion. Memory stays bounded independently of episode length. Rendering, GPU buffer ownership, resolution, encoding settings and the LeRobot writer are unchanged. Moving statistics to GPU is deferred: this simpler change already removes most of their cost.

| Statistics | Export seconds | Paired frames/s |
| --- | ---: | ---: |
| Native, profiled | 21.84 | 235.9 |
| uint8 histogram, profiled | 12.90 | 399.4 |
| uint8 histogram, unprofiled repeat | 13.09 | 393.5 |
| Native, unprofiled control repeated afterward | 21.85 | 235.8 |

Summed statistics worker time fell to 4.61 seconds and producer backpressure to 4.61 seconds. These matched pilots show approximately 1.7x throughput over native statistics; they do not establish full-collection throughput. The earlier CPU baseline took 36.63 seconds on these episodes. All eight MP4 files were byte-identical between the profiled paths (80.8 MB total). Full video decoding, exact timestamps, pixel replay parity and sampled action/state alignment passed. Normalized aggregate statistics differed by at most 0.00011: the new quantiles use exact discrete counts rather than LeRobot's adaptive approximation, and moment accumulation has different numerical precision. Unit tests compare moments and quantiles directly against NumPy, including constant channels and multiple updates.

```bash
MUJOCO_GL=egl python -m ocbench_mjwarp.gpu_export \
  --source <collection> --output <fresh-pilot-directory> \
  --mode async --worlds 4 --buffer-frames 2 --image-stats uint8
```

Add `--profile` for worker encode/write/statistics timing and render/copy event intervals. This option adds measurement overhead. Reports and datasets are under `C:\Users\steph\data\vla\ocbench\async-investigation`; `comparison.json` records video hashes and statistics differences. The native statistics backend remains the default and production remains paused. Remaining measured costs are encoding, compressed-packet writes and rendering; temporal batching and renderer/session decoupling remain untested follow-ups.

Nine targeted tests passed: NumPy statistics parity/input validation, delayed-consumer ownership and profiled events, injected failure cleanup, GPU replay parity with/without graphs, and native LeRobot episode handoff. Ruff lint/format checks passed.

### Temporal rendering and packet buffering

The async pilot now accepts `--render-batch-frames`: each render call places several consecutive timestamps into separate MJWarp worlds, ordered by timestamp and then episode. Encoder concurrency stays at two sessions per episode (eight for four episodes). Each worker consumes its temporal chunk in order before releasing the ring slot. Final-state padding is rendered but never encoded as extra frames. `--buffer-frames` counts ring slots; each slot now holds an entire temporal batch. CUDA graph replay remains restricted to one timestamp per render.

`--write-buffer-bytes` controls each camera's bounded compressed-packet buffer. Increasing it from 8 KiB to 1 MiB reduced summed worker write time from 4.39 to 0.34 seconds in the matched profile. Flush/remux time remains included in the export measurement. `--gop` separately controls NVENC keyframe spacing; B-frames remain disabled and QP stays at 18.

The same four full episodes (5,151 paired frames, two 640x480 views, uint8 statistics) produced:

| Path | Export seconds | Paired frames/s | Video MB |
| --- | ---: | ---: | ---: |
| Control, 8 KiB writes | 13.44 | 383.2 | 80.8 |
| 1 MiB writes | 12.45 | 413.6 | 80.8 |
| 1 MiB writes, two timestamps/render | 10.38 | 496.5 | 80.8 |
| 1 MiB writes, four timestamps/render | 9.98 | 516.1 | 80.8 |
| Four timestamps/render, unprofiled repeat | 9.95 | 517.6 | 80.8 |
| Eight timestamps/render, unprofiled | 10.46 | 492.5 | 80.8 |
| Control, unprofiled repeat afterward | 13.10 | 393.3 | 80.8 |
| GOP 8, four timestamps/render, unprofiled | 9.80 | 525.4 | 37.8 |
| GOP 50, one timestamp/render | 11.79 | 437.0 | 25.5 |

Four timestamps per render with 1 MiB writes improved throughput by 32% over the unprofiled control, reducing export time by 24%. Rendering event intervals fell from 6.72 to 3.73 seconds in the profiled runs; these include CPU launch gaps and GPU contention. Eight timestamps did not improve throughput. The four-timestamp, two-slot ring uses 75 MiB of GPU snapshots and 3.52 MiB of pinned samples, plus up to 8 MiB of compressed-packet buffering and separate simulator/encoder allocations. Timings include render, encoding, statistics, flush/remux, dataset commits and finalization; setup and validation are excluded. These are small pilot results, not full-collection guarantees.

Use the unchanged GOP 2 for the recommended pilot:

```bash
MUJOCO_GL=egl python -m ocbench_mjwarp.gpu_export \
  --source <collection> --output <fresh-pilot-directory> \
  --mode async --worlds 4 --image-stats uint8 \
  --render-batch-frames 4 --buffer-frames 2 --write-buffer-bytes 1048576
```

All options support the existing Tyro/YAML interface. Artifacts, exact configurations and sequential sweep scripts are in `C:\Users\steph\data\vla\ocbench\async-throughput`. Production remains paused and its exporter defaults are unchanged.

Every GOP 2 candidate produced byte-identical MP4s to the control, and all candidates produced identical dataset statistics. All runs passed complete video decoding/timestamp checks, pixel-exact replay checks, dataset reload and sampled action/state alignment. Longer GOPs change the encoded video; sampled image-quality checks passed, but they are not bit-identical alternatives.

A separate downstream check used LeRobot's actual PyAV loader, one CPU thread, and the same 64 random single-frame queries on the first front-camera episode, repeated three times in alternating configuration order. Median totals were 0.637 seconds for GOP 2, 0.770 for GOP 8, and 2.036 for GOP 50. GOP 8 saved about 53% of video storage but made these reads 21% slower for only a small export gain; GOP 50 made reads 3.2x slower. Keep GOP 2 for the throughput-oriented training workflow. This is a cached-file PyAV microbenchmark, not a measurement of full training or other decoder backends. `comparison.json` records the hashes, statistics comparisons, run reports and read timings.

Thirteen targeted tests passed, covering temporal pixel parity (including padded tails and nonsequential replay), ordered encoding with unequal episode lengths, bounded-buffer reuse, injected worker failures, exact statistics, graph replay and native LeRobot episode handoff. Ruff lint and format checks passed. The tests emitted the existing MJWarp MULTICCD warnings for unsupported contact pairs; these export paths restore states and render rather than simulate contacts.

### Production defaults and restart

Production `export` and the pipeline now default to `encoder_backend: async`, four episodes per batch, `render_batch_frames: 4`, `buffer_frames: 2`, 1 MiB packet buffers, exact uint8 statistics and GOP 2. Both success and valid-failure exports use the shared GPU replay/encoder implementation. Native LeRobot commits, previews, replay states and episode randomization/audit annotations are preserved. The final partial batch is supported. Encoding settings are stored in manifests and progress reports; an existing complete export is reused only when its selection, action profile and encoding settings match. Use `--encoder-backend cpu` for the software fallback. The WSL setup script now installs the `gpu-video` extra.

Fourteen targeted tests passed, including a production export across two batches with unequal episode lengths and a partial final batch, full decoding/timestamps, replay/preview metadata, dataset reload and completed-export compatibility checks. Ruff and shell syntax checks passed.

The 500-attempt production export was restarted on 2026-10-06 using these defaults. The interrupted 72-success CPU dataset is retained at `stack-500/datasets/successes-interrupted-cpu-20261006T171023Z`; the fresh export rebuilds all 352 audited successes and 46 valid failures from raw archives. `stack-500/resume-export.json` sets `train_steps: 0` for this export-only restart. The previous pipeline configuration is archived alongside it. `async-launch.json` records the process and log; `pipeline-async.log`, `status.json` and each dataset's `materialization.json` track progress. This launch does not imply the full export has completed.

### Encoder hang recovery

The first production GPU run stopped advancing after 156 success episodes. A captured Python stack showed an encoding worker blocked inside `PyNvVideoCodec.CreateEncoder` while the main thread waited in `ThreadPoolExecutor.shutdown(wait=True)`. The future timeout did not cancel the driver call, so cleanup could wait indefinitely. The driver eventually returned; interpreter teardown then aborted in PyArrow while trying to flush buffered episode metadata. The action/state parquet remained readable, but episode metadata lacked a valid footer. This identifies the blocked call and cleanup failure; it does not establish the underlying NVIDIA driver defect.

Encoder initialization is now serialized on the owning workers; frame encoding remains concurrent. Production async export runs in a supervised child process. After 180 seconds without a stage/progress update, the supervisor kills and reaps the worker, then retries from the last durable checkpoint (up to two retries). `worker_timeout_seconds` and `worker_retries` are configurable through CLI/YAML. Killing the process bypasses thread cleanup that cannot cancel a native driver call. Ordinary worker errors fail visibly rather than silently retrying invalid data.

Each completed batch now finalizes both data and episode-metadata parquet writers before atomically writing `checkpoint.json`. The next batch uses LeRobot's native recording-resume API. Resumption checks the selection, source provenance, action profile, encoding settings, episode count and frame count; mismatches are rejected instead of overwriting committed data. Encoder scratch from an uncommitted batch is disposable. Interruptions during a partial metadata commit are not silently rolled back: count/checkpoint mismatches require inspection. The watchdog's stage marker is `worker-state.json`; timeout details are written to `<dataset>.worker-status.json`.

Validation: 16 regression tests passed, followed by all three watchdog tests including a newly added retry/preservation test (17 distinct tests total). The production integration test interrupts between batches, reopens the checkpoint and verifies that already committed MP4s remain byte-identical. Separate stress validation completed 48 consecutive batches / 384 encoder session creations and closures. Ruff checks passed. Stack evidence and tests are under `async-throughput`; the stress artifacts are under `/home/stephen/data/vla/ocbench/hang-recovery`.

Production was restarted at 18:28 UTC on 2026-10-06 with `resume-export-recovery.json`, training disabled. Both earlier partial datasets are retained, including `datasets/successes-interrupted-gpu-156-20261006T182825Z`. The old 156-episode output cannot safely be appended because its metadata was not durably finalized; this restart rebuilds from raw archives. New datasets are stored at `/home/stephen/data/vla/ocbench/stack-500/datasets` via the new `dataset_root` pipeline option, avoiding limited Windows-disk space. The original `stack-500/datasets/successes` and `failures` paths link to these locations in WSL. `recovery-launch.json`, `pipeline-recovery.log`, `status.json` and dataset progress/checkpoint files track this run. A restart is not proof that the whole collection is complete.

Post-restart check: the fresh exporter reached a durable 20-episode checkpoint. The first batch's data parquet (5,151 frames) and metadata parquet (four episodes) both had readable footers and matched the checkpoint. This confirms the new checkpoint path in the live production run; the full collection was still exporting at this check.

### ACT success-only versus all-data comparison

The completed production export contains 352 successes (483,796 frames) and 46 physically valid failures (115,000 frames). Two ACT policies use the same recorded holdout, assigned before outcome filtering:

| Policy | Training episodes | Shared validation episodes |
| --- | ---: | ---: |
| Successes only | 278 successes | 74 successes + 8 valid failures |
| All audited data | 278 successes + 38 valid failures | 74 successes + 8 valid failures |

The 102 physically invalid raw attempts are outside this comparison. Both policies use 20,000 optimizer updates, batch size eight, seed 1000, 40-step action chunks and the same cameras/architecture. Loss probes run every 1,000 updates on fixed episode-balanced samples. Rollouts run every 2,000 updates on identical ten train and ten validation seeds, with a 2,500-step limit. Training and validation reset seeds are disjoint. Normalization is fitted separately from each arm's training episodes only; native normalized loss values therefore use each arm's own scale. Held-out task-success metrics use the same reset states and task criteria. Best/latest checkpoint retention is unchanged.

`ocbench_mjwarp.compare` prepares a native LeRobot aggregate without re-encoding, preserves source IDs, outcomes, split labels, randomization annotations and replay states, writes two training configurations, then trains sequentially. For the pinned LeRobot integration (0.6.1 at the time, now 0.7.1), its module-local video-copy dependency is temporarily replaced with hardlink creation while concatenation is disabled. Immutable MP4s share storage with the sources; the aggregate must be on the same filesystem. Parquet index remapping uses LeRobot's implementation. The success-only configuration includes failure episodes solely in validation, never in its training sampler or normalization statistics.

```bash
MUJOCO_GL=egl python -m ocbench_mjwarp.compare \
  --config configs/ocbench/act-success-vs-all.yaml
```

Use fresh output paths for a new experiment. `--prepare-only` prepares without training; `--reuse-prepared` starts the existing prepared queue after checking its configuration. Shared trainer options `train_eval_seeds` and `val_eval_seeds` accept explicit CLI/YAML lists and validate their split membership. Changing these lists during checkpoint resume is rejected.

The comparison was launched on 2026-10-06. Dataset/configs, `comparison.json`, holdout hash, `validation.json`, queue status and `queue.log` are under `/home/stephen/data/vla/ocbench/act-success-vs-all-20261006`. Checkpoints and training logs are under `/mnt/e/vla-ocbench/act-success-vs-all-20261006` to distribute storage across drives. W&B project is `vla-ocbench`, group `act-success-vs-all-20261006`, run names `act-successes` and `act-all`. The second run is queued until the first finishes; a launch is not a completed training result.

Validation checked all 398 manifest episodes / 598,796 frames, equal holdouts, disjoint train/validation seeds, hardlinked video identity, boundary action/state/camera alignment across the merged sources and both training plans. Twenty-two split/training/checkpoint regression tests passed, including YAML roundtripping of explicit evaluation seeds. Ruff passed.

Startup verification: the successes-only run passed 125 optimizer updates, and its live sampler contains exactly 278 training episodes / 379,766 frames with no failures. Its live validation split hashes to the frozen shared holdout. W&B: [act-successes](https://wandb.ai/rlgoats/vla-ocbench/runs/91hk56zy). The all-data run remains queued and receives its run URL when it starts.

### Wrist-camera geometry investigation (2026-10-06)

The collection run's `examples/success/000001-wrist` is exported episode 1, raw episode 2, seed 83002. Its curved, see-through arm surfaces are reproduced in the saved preview. The upstream wrist camera is attached to `ur5e/wrist_3_link` at local position `(0, 0, -0.1)` with a 75-degree vertical field of view. That point can enter other arm links as the wrist rotates. In this example it is 20.4 mm inside the wrist-2 collision capsule at 4 seconds and 32.4 mm inside at 12 seconds. MJWarp enables backface culling by default, so a viewpoint inside the mesh can see through its outward-facing surfaces.

A CPU kinematics scan sampled every fifth raw episode and every 100th frame: the camera center was inside a robot capsule collision proxy in 390 of 1,629 poses across 100 episodes. These are geometric screening results, including invalid raw attempts, not a dataset-wide rate of visibly corrupted frames. Moving the camera to `(0, 0.08, -0.1)` produced zero capsule intersections in this sample, with 15.8 mm minimum clearance. This is a candidate mount, not a validated fix: visual meshes, the gripper, full trajectories, framing and other tasks still need checking. Larger offsets tested were not uniformly safer.

The model also specifies a 70 mm near plane. Lowering it to 5 mm changes native MuJoCo rasterization, but does not fix a camera embedded in geometry. In the installed MJWarp renderer, perspective rays start at the camera center and `znear` is used to construct ray directions; the primary intersection code does not discard near hits. Changing that value alone therefore does not address the exported artifacts.

Diagnostic scripts, `mount-scan.json`, and original/candidate contact sheets are under `/home/stephen/data/vla/ocbench/camera-audit`. `example-000001.jpg` compares the exact encoded W&B preview with native MuJoCo renders using the candidate mount and 5 mm near plane; lighting and renderer differences are intentional, so it is not a pixel-parity test. Production camera poses, datasets, training and evaluation remain unchanged. A future mount change needs a new rendering profile, re-rendered observations and matching training/evaluation cameras; existing raw simulation trajectories can be reused.

### ImageNet-normalization restart (2026-10-06)

The dataset-normalized ACT comparison was stopped at the user's request, including its queued all-data run. Its checkpoints, metrics and W&B history remain under `act-success-vs-all-20261006`. Fresh success-only and all-data policies now use ImageNet RGB mean/std with the same cameras, action representation, training episodes, shared holdout, evaluation seeds and 20,000-update budgets. The purpose is to isolate normalization; the wrist-camera mount has not changed.

The shared trainer defaults ACT to `dataset.use_imagenet_stats=true`. The split hook preserves the native factory's fixed image mean/std while computing state/action statistics exclusively from training episodes. Other policy defaults are unchanged; an explicit `image_normalization: dataset` YAML setting retains the previous ACT behavior. Checkpoints save the resulting preprocessing statistics for evaluation.

`configs/ocbench/act-imagenet.yaml` defines the restart. Prepared configs, validation record, launch and queue log are under `/home/stephen/data/vla/ocbench/act-imagenet-20261006`; success-only training artifacts are under `/mnt/e/vla-ocbench/act-imagenet-20261006/successes`. The prepared all-data config writes to `/home/stephen/data/vla/ocbench/act-imagenet-20261006/training-all` to distribute checkpoint storage across drives; this per-arm path override is recorded in `comparison.json`. Both arms run sequentially in W&B group `act-imagenet-20261006`. Holdout hash, training IDs, evaluation seeds and source manifest hashes match the stopped comparison. Videos are hardlinked without re-rendering. Twenty-four regression tests passed, including image-stat preservation and exclusion of held-out state/action statistics; Ruff passed.

### Stable-stack diagnostic and action replay

The stable-stack diagnostic now computes vertical separation from the sum of the two block geom half-heights instead of assuming 4 cm blocks. OCBench's 6 cm blocks are handled correctly. Synthetic MuJoCo tests cover both sizes, unsupported gaps, unreleased grippers, motion and insufficient history. Native collection termination and success filtering are unchanged. Existing saved diagnostic annotations are not rewritten, and already-running Python processes may retain the earlier imported diagnostic.

```bash
MUJOCO_GL=egl ocbench-mjwarp replay-check \
  --source /path/to/collection --output /path/to/fresh-replay-report \
  --episodes 0 2 3 --atol 0.001
```

The command supports the usual YAML configuration and CLI overrides. It restores recorded initial simulator states, sends the recorded normalized actions through `OCBenchVectorEnv.step`, and retains the normal observation/rendering path. It compares pre-action proprioception, post-action simulator fields, episode lengths and native/audited outcomes. `report.json` records maximum absolute errors by field and the first mismatch; `progress.json` tracks long checks. A mismatch exits nonzero. The tolerance is a numerical screening threshold in each field's native units, not a physical equivalence certificate. This checks simulator/action integration, not policy normalization or encoded-video pixel parity. It does not overwrite source data or existing reports.

The first three-world pilot on raw episodes 0, 2 and 3 is saved at `/home/stephen/data/vla/ocbench/replay-check-20261006/report.json`. Episodes 2 and 3 recovered both native and audited success; episode 0 did not recover native success within its recorded 2,159 steps. All three exceeded the strict 1e-3 trajectory threshold, first in joint velocity at frames 225, 409 and 286 respectively. Maximum qpos errors were 0.1638, 0.00698 and 0.0000785. The delayed divergence warrants investigation of contact sensitivity, batch-dependent numerics and simulator state not included in the archive; the pilot does not establish a root cause. It is a failed replay check, not proof that policy evaluation is equivalent to generation. Training was left running. Four regression tests passed, including intentionally corrupted replay actions; Ruff passed.

#### Replay divergence investigation

Follow-up scripts and JSON reports are under `/home/stephen/data/vla/ocbench/replay-investigation`. Production physics, collection, datasets and training were not changed.

- `controls.json`: restoring each recorded pre-action state and applying the native action-to-control conversion reproduced all 2,159 saved actuator-control vectors of episode 0 exactly (maximum absolute error zero). Selected single-step checks showed small position errors, including 3.18e-5 at frame 225, while velocity discrepancies could exceed the strict replay threshold. This rules out a scale/index/control-conversion mismatch for this episode; it is not a full dataset or policy-processor audit.
- `probe.json`: replay without rendering or the evaluation wrapper still diverged. Trials used one, three and the original 32 worlds, and included both native reset and explicit state restoration. Recorded initial state fields matched native reset exactly. Two otherwise identical restored single-world runs reached maximum qpos errors of 0.1356 and 0.000197 over 500 actions. Matching the original batch size did not remove divergence.
- `twins.json`: two fresh single-world simulators received identical recorded actions. Initial qpos, qvel, ctrl, mocap state, time, qacc, qacc_warmstart, applied forces, actuator state and equality activation all matched. Their velocities differed by 1.86e-9 after the first action, exceeded 1e-3 at frame 225, and differed by as much as 0.1456 over 500 actions. The maximum qpos difference was 0.000806. This reproduces nondeterminism independently of archive restoration and demonstrates amplification during constrained dynamics; the exact nondeterministic kernel was not isolated.
- `twins-20.json`: increasing only the diagnostic simulators' solver iterations from the upstream default six to twenty did not eliminate divergence (maximum twin qpos difference 0.0480 over 500 actions). This single pilot is not a statistical comparison of solver quality and does not justify changing production solver settings.

The evidence supports native floating-point/constraint-solver nondeterminism and sensitive contact dynamics as a replay limitation. Missing archived solver state is not required to reproduce it, though these checks do not prove that the archives contain every state needed for arbitrary mid-episode resumption. The generator recomputes actions from current state; replaying its frozen action sequence removes that feedback. Failed open-loop replay therefore does not alone establish an evaluation-wrapper defect or explain the learned policies' low success. Keep strict trajectory checks separate from actuator-conversion parity and repeated outcome-recovery measurements; do not silently relax tolerances until the replay is declared successful.

### 24-step open-loop comparison

At the user's request, the 40-step ImageNet run and its queued all-data run were stopped and preserved. `configs/ocbench/act-chunk24.yaml` starts fresh ACT policies with `policy.chunk_size=24` and `policy.n_action_steps=24`. Temporal ensembling remains disabled: each prediction executes open-loop for 0.48 seconds at 50 Hz. The comparison CLI now exposes `chunk_size` through Tyro/YAML, and uses it for both prediction and execution. Its default was subsequently changed to 25 for future runs; the active 24-step recipe and historical 40-step recipes remain explicit.

New comparison metadata and queue logs are under `/home/stephen/data/vla/ocbench/act-chunk24-20261006`. The success-only policy writes to `/mnt/e/vla-ocbench/act-chunk24-20261006/successes`; the prepared all-data config writes to the comparison root's `training-all` directory to distribute storage. Training IDs, shared holdout, evaluation seeds, images, ImageNet normalization and 20,000-update budgets match the previous run. The second policy remains queued until the first completes.

### Comparison with OCBench's reference training

Inspected the clean installed source checkout at commit `e2cd2f7`, particularly `impls/commands.sh`, `impls/agents/bc.py`, `impls/main.py`, `impls/envs/env_utils.py`, `impls/utils/datasets.py`, `impls/utils/evaluation_mjwarp.py` and `ocbench/envs/block_env.py`.

| Setting | Reference `block-double-task2-v0` BC command | Our current ACT comparison |
| --- | --- | --- |
| Observations | Proprioception plus privileged block positions, quaternions and yaw features | Two RGB cameras plus 18D proprioception; no object state |
| Model/loss | JAX residual MLP, eight 4096-wide layers, L2 BC | ACT, pretrained ResNet18, L1 plus VAE KL |
| Prediction/execution | 25 actions, fully open-loop | 24 actions, fully open-loop |
| Updates / batch / learning rate | 2,000,000 / 1,024 / 1e-4 | 20,000 / 8 / 1e-5 |
| Action normalization | 1st/99th-percentile scaling, normalized clipping at ±5; gripper retains ±1 | Training-only mean/std, including gripper |
| Episode-tail targets | Repeat terminal action and include it in BC loss | Padded actions masked from ACT loss |
| Evaluation | 500 episodes, native success | 10 train + 10 held-out resets per checkpoint, native and contact-audited success separately |

The reference data-generation command requests 30,000 attempts for this task; our collection contains 500 attempts. Reference BC uses successful trajectories; ours additionally applies physical audits. Its total sampled chunk-start budget is 12,800 times larger, although that is not a compute-equivalence comparison between the architectures. These reference commands do not establish results for our visual ACT setting.

The repository also supports visual agents: its encoders scale uint8 RGB by 255 and initialize their own network parameters, rather than use our ImageNet-pretrained ResNet pipeline. Keep ImageNet preprocessing for our chosen backbone. The inspected command file does not supply a matching visual `block-double-task2-v0` training recipe. The useful follow-up comparisons are action normalization and controlled state-based/visual baselines; the reference already supports the requested approximately half-second open-loop execution scheme.

### Future budget and success filtering

The selected future budget is 100,000 updates at batch eight, with 25-step prediction and open-loop execution. `configs/ocbench/act-chunk25.yaml` records this recipe with loss probes every 1,000 updates and rollouts every 5,000. The comparison defaults now use 100,000 updates and 25-step chunks. This does not restart or extend the active, explicitly configured 24-step/20,000-update comparison.

Success filtering is episode-level: `native_success and physical_valid`. Physical validity requires healthy, finite simulation without disallowed overflow and maximum robot/environment penetration within 1 mm for non-pad geometry and 3 mm overall. Native success is the upstream block-position criterion; released stable stacking is diagnostic only. Whole successful trajectories are retained, including missed grasps, retries and recovery actions before the first native success signal. Of the 352 exported successes, 143 have a recorded plan with `num_pick_retries > 0`: 106 of the 278 training successes and 37 of the 74 held-out successes. These counts describe recorded pick-retry annotations, not manually verified regrasp events. Failed actions inside an eventually successful episode are not trimmed or masked from behavior cloning.

Future comparisons now default to `exclude_pick_retries: true`: the success-only training arm requires every recorded plan's `num_pick_retries` to be zero. Missing or incomplete retry annotations are rejected. This excludes whole episodes, not individual actions; it is a recorded-pick-retry filter rather than a guarantee against every physical regrasp. The current dataset supplies 172 eligible training successes (106 excluded). The all-data arm retains 316 training episodes, and both arms retain the same 82 held-out episodes, including retries. Training normalization uses the selected training subset. `comparison.json` records the filter and excluded aggregate episode IDs. Existing exports and prepared runs are unchanged; historical recipes explicitly disable this new filter.

### Future action representation and normalization

The 25-step recipe and new comparison defaults enable `absolute_gripper` and `percentile_normalization`. Existing recipes explicitly disable both. Training builds an in-memory action view before chunk sampling: the six arm coordinates remain native normalized deltas, while the gripper target is `clip(state[16] + 0.12 * clip(action[6], -1, 1), 0, 1)`. This reconstructs the commanded opening, not the next measured joint position or a binary open/close intention. Source parquet, videos and raw archives stay unchanged. Evaluation applies the predicted absolute opening directly to the gripper actuators, with native arm control and physics.

Each arm fits exact 1st/99th percentiles for state and action from its selected training frames only; validation uses those same statistics. LeRobot's QUANTILES processors map those bounds to [-1, 1] without clipping outliers. The absolute gripper uses fixed physical [0, 1] bounds, mapped to [-1, 1]; near-constant feature ranges below 1e-6 use a unit interval to avoid epsilon amplification. Images keep ImageNet normalization and 640×480 resolution. Statistics are saved in `train_stats.json` and checkpoint processors; the versioned action profile records the gripper semantics. Resume rejects changes to either setting. These changes do not restart existing training.

Validation: nine targeted tests passed for retry filtering, train-only statistics, per-frame action conversion, absolute actuator clamping, checkpoint profiles and image normalization. A real LeRobot dataset check transformed 1,428 training frames and 2,159 validation frames without modifying source files. Reconstructed gripper actuator commands matched all 2,159 archived commands in raw episode 0 exactly. No new policy training or full absolute-control rollout has been run yet.

### Relaunch: 25-step percentile/absolute-gripper comparison

On 2026-10-06, the 24-step queue was stopped at approximately 8,425 updates and its saved checkpoints were preserved. The new comparison uses `configs/ocbench/act-chunk25.yaml`: 100,000 updates per arm, batch eight, 25-step open-loop execution, no recorded pick retries in success-only training, training-only percentile state/action statistics and absolute gripper commands. Rollouts run every 5,000 updates, loss probes every 1,000. Cameras remain 640×480 with ImageNet normalization; AMP, resizing and compilation are not enabled.

Prepared metadata, launch record, validation and queue log are under `/home/stephen/data/vla/ocbench/act-chunk25-100k`. Both arms write checkpoints beneath its `training` directory because E: had only 608 MB free. The shared 82-episode holdout hash and held-out rollout seeds match the preceding run; training counts are 172 successes and 316 all-data episodes. The success-only arm runs first, followed automatically by the all-data arm. W&B group is `act-chunk25-100k`. A native GPU simulator step verified direct absolute-gripper actuator control before launch.

Success-only W&B run: https://wandb.ai/rlgoats/vla-ocbench/runs/52suvpbo. The live loader reports 172 training episodes / 211,230 frames, and saved statistics confirm percentile state/action bounds, the fixed absolute-gripper range and ImageNet RGB statistics.

### Demonstration parity rerun with absolute gripper and percentile processors

Artifacts: `/home/stephen/data/vla/ocbench/parity-rerun-20261006` (`summary.json`, per-mode reports, `controls.json`, `images.json`, `images.jpg` and reproducible audit scripts). Replayed the original raw episodes 0, 2 and 3: episode 0 is held out and has a recorded retry; 2 and 3 are retry-free training episodes. Processor files were copied from the 15,000-update checkpoint before retention could remove them. Training continued during diagnostics.

| Replay mode | Native/audited successes | Strict trajectory passes (1e-3 tolerance) |
| --- | --- | --- |
| Native delta actions | 2/3 | 0/3 |
| Absolute-gripper targets | 3/3 | 0/3 |
| Absolute targets through saved 25-step percentile processors | 3/3 | 0/3 |

Across all 4,204 saved pre-action states, native and absolute-gripper conversion reproduced archived actuator controls exactly. Saved processor round trips differed by at most 1.788e-7 in actions and 3.815e-6 in actuator controls. All three modes still diverged from recorded trajectories; native episode 0 again lost success. These small trials do not establish comparative success rates. They support action/control conversion parity and confirm the existing simulator replay limitation; they do not explain the learned policy's low success. The diagnostic was extended with `--absolute-gripper` and `--checkpoint` (saved processor round trip, without policy predictions). Six regression tests and Ruff passed.

For both cameras at frames 0, 100, 300 and 600 of all three episodes, rendering restored archived states matched exported images closely: 24 views, mean absolute pixel difference 0.933–1.222 on the 0–255 scale. Visual inspection of paired frames found matching framing and object placement, consistent with lossy video differences. Restored proprioception differed by up to 9.356e-4; the test does not claim bitwise state/image identity. Wrist-camera arm occlusion persists in both views.

Normalization statistics are pooled over all selected training frames: one q01/q99 pair per state/action coordinate, broadcast across batches and chunk timesteps. They are not fitted separately per temporal position. Each comparison arm fits its own training statistics, and its validation/evaluation uses those saved values.

### Policy failure investigation at 15k updates

Pinned the 15,000-update success-only model and processor files under `/home/stephen/data/vla/ocbench/policy-investigation-20261006/checkpoint-015000`. `audit.py`, `report.json`, `teacher.npz`, `rollout.npz`, `rollout-analysis.json`, `replan1/` and `trajectories.png` record a controlled diagnostic on raw episodes 0 (held out), 2 and 3 (retry-free training). Production training and its 25-step execution setting were unchanged.

- Sampled every 25 frames with full 25-action chunks. The real LeRobot loader's transformed targets matched raw-archive-derived targets exactly (maximum error zero). Both training and evaluation convert RGB to [0, 1] before saved ImageNet normalization. The native ACT queue was instrumented: predictions occurred at 0, 25, 50, … with no unexpected resets.
- On demonstration observations, native arm-action MAE was 0.02724 across the three episodes versus 0.06668 for zero arm motion. Per-episode arm errors were 0.03826, 0.01593 and 0.01463. Gripper MAE was 0.04826. Images matter: blank normalized images increased arm error to 0.03380 and gripper error to 0.11658; within-batch image permutation increased them to 0.03018 and 0.07217. The blank-image test is out of distribution, and permutation mostly compares nearby frames, so these are sensitivity checks rather than attribution proofs.
- Autonomous 25-step execution achieved 0/3 native successes. Joint trajectories exceeded 0.05 rad deviation from the demonstrations at steps 36, 33 and 23, respectively. Neither block moved; minimum pinch-to-block-center distances were 0.154, 0.193 and 0.200 m. Joint 6 eventually reached approximately +2π in all three worlds. First-chunk predictions from exported versus freshly rendered initial observations differed by approximately 0.0024 MAE in native action units, consistent with the small input-image differences already measured.
- A diagnostic using the same model but executing only one action per prediction also achieved 0/3, with no block movement and joint 6 reaching +2π. Minimum distances were 0.345, 0.228 and 0.178 m. Replanning alone did not resolve this small pilot; it does not establish that all execution horizons are equivalent.
- 25 of the 172 selected successful training episodes still contain `is_mistake` plan annotations (upstream calls these potential high-level mistakes). This differs from pick retries and was not excluded by the requested retry filter. No labels or training selection were changed in this investigation.

The demonstrated failure is approach/control drift before contact, not rejection of a completed stack by the success audit. Target alignment, action inversion and tested observation processing show no clear integration defect. Prediction errors, distribution shift and ambiguity in randomized demonstrations remain plausible contributors; their individual effects are not established. A controlled tiny-dataset overfit check and an absolute-arm-target comparison are more informative next experiments than changing the success threshold or only shortening execution.

### Clean first-attempt successes: absolute versus relative arm actions

`configs/ocbench/act-clean-actions.yaml` launches the requested action-representation comparison. Here “clean, zero-shot” is an annotation-based filter: native success and physical validity, with every recorded plan having both `num_pick_retries == 0` and `is_mistake == 0`. Missing required annotations fail preparation. This leaves 147 training episodes / 183,596 frames; it is not a manual guarantee of humanlike motion or stable released stacking. The existing 82-episode holdout remains unchanged, including failures/retries, for comparable validation losses and rollout evaluation. No held-out episodes enter training statistics.

Both policies use exactly the same clean training IDs, shared holdout and reset seeds, ImageNet-normalized 640×480 images, training-only 1st/99th-percentile statistics, 100k updates, batch eight, seed 1000 and 25-step open-loop execution. Loss probes run every 1k and rollouts every 5k. Both use absolute gripper position. Only the six arm coordinates differ: normalized native deltas versus absolute commanded joint angles in radians. The latter are reconstructed as current recorded joint position plus scaled/clipped delta, then clipped to native actuator limits; these are not next measured positions. Execution applies absolute targets directly to position actuators. Profiles record the representation and limits; the simulator checks those limits against the native model. Normalized losses across action representations are not directly equivalent physical errors; use matched rollout success as the primary comparison.

Preparation and validation are under `/home/stephen/data/vla/ocbench/act-clean-actions-20261006`, with `comparison.json`, `clean-selection.json`, `validation.json`, prepared configs, `launch.json` and `queue.log`. Model artifacts go under `training/absolute` and `training/relative`. The absolute run starts first; relative follows automatically. The old 25-step success/all-data queue was stopped at the last observed update 25,000 and its checkpoints preserved.

Preflight artifacts are under `/home/stephen/data/vla/ocbench/absolute-arm-parity-20261006`: all 4,204 actuator vectors in raw episodes 0, 2 and 3 matched exactly after reconstructing absolute targets. GPU execution passed, and full absolute-action demonstration replay recovered 3/3 audited successes. Strict trajectory equality still failed, so this is not a claim of deterministic replay. Thirteen targeted regression tests passed.

Absolute-action W&B run: https://wandb.ai/rlgoats/vla-ocbench/runs/zo4fsgh2. The relative-action run is queued in the same `act-clean-actions-20261006` group.

## ACT at 320×240 with AMP

`configs/ocbench/act-clean-actions-320-amp.yaml` repeats the clean absolute-versus-relative comparison with `image_size: [240, 320]` (height, width), `use_amp: true` and `amp_dtype: bfloat16`. Both arms retain the same 147 training episodes, 82 held-out episodes, evaluation seeds, 100k updates, batch size eight and 25-step open-loop chunks. ImageNet and percentile normalization remain unchanged.

The saved LeRobot processor resizes both cameras with antialiasing before normalization during training, loss probes and rollouts. Source videos and simulator camera profiles remain 640×480; video decoding is still full resolution. Checkpoint processors carry the resize and convert predicted actions to float32 before unnormalization; `precision.json` records the evaluation autocast dtype. Resume rejects changes to resolution or precision. AMP checks the trainer's actual precision and rejects nonfinite losses/gradient norms. Native W&B metrics include throughput and peak GPU memory.

```bash
MUJOCO_GL=egl python -m ocbench_mjwarp.compare \
  --config configs/ocbench/act-clean-actions-320-amp.yaml
```

The full-resolution comparison was stopped at the user’s request to replace it with this pair. Use `--reuse-prepared` if the comparison dataset/configs have already been prepared. This comparison measures the combined resolution/precision change, not separate causal effects of each.

Preflight: 75 updates including checkpoint resume passed with finite BF16 losses/gradients, both loss probes, five-step train/validation rollouts and a fresh-process checkpoint evaluation. Twenty distinct regression tests passed, including serialized resizing and float32 action unnormalization. The preflight exposed and fixed BF16-to-NumPy conversion in rollout actions. These short rollouts verify integration, not learned success. Reports are in `/home/stephen/data/vla/ocbench/act-clean-actions-320-amp-20261006/validation.json`; [preflight W&B](https://wandb.ai/rlgoats/vla-ocbench/runs/11zpvd32).

Replacement training: [absolute ACT](https://wandb.ai/rlgoats/vla-ocbench/runs/5y066q7m) is running, with relative ACT queued in the same comparison. Startup passed 225 updates with finite BF16 losses and gradients. The old pair stopped at 15k observed absolute updates; its relative arm never started. Existing checkpoints were retained. Disposable uv download caches were pruned to leave space for the new checkpoints.

### TorchCodec decoding

OCBench training/comparisons now default to `video_backend: torchcodec`; `pyav` remains an explicit fallback. The selected backend is used by both the native training factory and the custom train/validation split loaders. This is LeRobot's cached CPU TorchCodec decoder, not GPU/NVDEC decoding. Source videos remain 640×480 and policy resizing remains 320×240.

WSL requires FFmpeg shared libraries (`sudo apt-get install ffmpeg`); the setup script checks the TorchCodec import. The shared environment uses TorchCodec 0.11.1 with FFmpeg 6.1.1. Thirty-six sampled frames across six front/wrist videos matched PyAV exactly, including timestamp checks; eleven split-loader/hook tests passed. Decoder selection can change on resume without changing actions, normalization, or data splits.

The active absolute ACT run switches at its 5,000-update checkpoint under the same W&B identity; the queued relative run also uses TorchCodec. `decoder-transition.json` and `torchcodec-parity.json` in the comparison directory record the transition and checks. Sparse multi-frame decode timings in the parity report are diagnostic, not an end-to-end training benchmark.

Update profiling (`update-profile.json`/`.txt`): a synthetic GPU-resident batch with the current ACT shapes/checkpoint took ~70 ms/update without profiling. The five-update trace recorded 10,340 CUDA runtime kernel launches and ~63 ms of operator-attributed GPU kernel time in total. This points to host dispatch/autograd/launch overhead at batch eight; profiler CPU timings are inflated and these measurements are not an isolated end-to-end benchmark. The installed ACT also requests attention weights that it discards, and synchronizes loss scalars inside forward. Compilation/CUDA graphs and avoiding unused attention weights are candidates to benchmark; neither was enabled in this run.

## Workflow consolidation (2026-10-06)

Removed the OGBench package, launchers and recipes. Its validation records are retained under `docs/archive/ogbench`; external datasets/checkpoints and the running ACT comparison were left untouched. Shared code no longer imports simulator projects. OCBench owns rendering, contact diagnostics, action views and rollout construction; LIBERO retains its independent environment and commands.

Production export is the sole dataset writer, with CPU fallback and the existing bounded queues, watchdog and durable checkpoints. The experimental runner and rendered-video re-export path are removed. `python -m ocbench_mjwarp.benchmark_render --source <raw> --output <fresh-output> --limit 2` measures the production exporter, including initialization, commit time and peak allocated GPU memory.

`prepare-dataset` combines audited exports once, links immutable videos/replays where possible, and records source fingerprints and the canonical split. Comparisons reference `--dataset`, select episode IDs, and retain a shared unfiltered holdout. Existing combined comparison datasets work directly. Preparation reuse rejects incomplete output or changed provenance.

Pipeline/comparison recipes now embed `training`; native overrides are a mapping and `action_mode` replaces the arm/gripper booleans. One adapter installs preprocessing, optimizer logging and checkpoint evaluation around the native LeRobot loop. The worker constructs a typed native config directly. Modern saved specs/checkpoints remain readable through one compatibility conversion; pre-image-normalization checkpoints are unsupported. Supported current resume and queued relative-arm settings were checked against the real experiment without launching or altering it.

Validation: 82 shared/OCBench tests passed, including GPU replay, async ownership/failure handling, native aggregation, export reload and retry recovery; all seven LIBERO tests passed in its separate environment. A final 28-test pass covered the moved GPU primitives, dataset preparation, and typed-override protection. A separate small ACT model trained for two updates with BF16 AMP, resumed for one update, saved/reloaded its processors, and completed train/validation loss probes and one-step simulator evaluations. Standalone checkpoint reload/evaluation and a two-frame recorded-action check with absolute-gripper target conversion also passed. The recorded check confirmed the removed OGBench module is not importable. This smoke test verifies integration, not policy quality or throughput.

Runtime Python shrank from approximately 5,642 to 5,258 lines across shared utilities and OCBench (including comments/blank lines), separately from removing approximately 9,126 OGBench runtime lines. Shared regression tests moved out of the removed package; preparation/configuration/resume tests were added.

## Dataset browsing and WSL graphics

Rerun 0.38.1 directly opens LeRobot v3 directories, with each episode represented by a separate recording. Switch recordings in the viewer without restarting. This differs from `lerobot-dataset-viz --episode-index ...`, which loads one episode. The isolated `uvx` command avoids changing the training environment or its older Rerun dependency constraint.

```bash
DATASET=/home/stephen/data/vla/ocbench/act-clean-actions-320-amp-20261006/dataset
uvx --from 'rerun-sdk==0.38.1' rerun "$DATASET"
```

This opens all 398 stored episodes, not just the 147 clean training episodes and 82 held-out episodes selected by the current comparison. The authoritative selections are in `training/absolute/split.json` beneath that experiment directory. Training examples include indices 1, 2, 5, 8, 9, 10 and 14; validation examples include 0, 4, 6, 11, 15 and 19. Indices refer to the combined dataset, not raw collection attempt IDs.

For a single episode with LeRobot's viewer, enable compressed image logging to avoid dropping early frames from the distant server's buffer:

```bash
lerobot-dataset-viz \
  --repo-id local/ocbench-stack-all \
  --root "$DATASET" \
  --episode-index 1 --num-workers 0 \
  --mode distant --web-port 9090 \
  --display-compressed-images
```

Open `http://localhost:9090/?url=rerun%2Bhttp%3A%2Flocalhost%3A9876%2Fproxy` and use the `frame_index` or `timestamp` timeline. The installed Rerun 0.33.1 gRPC server defaults to a 1 GiB buffer and drops the oldest logged data when full. LeRobot's default uncompressed logging can exceed it: episode 1 has 1,428 frames from two 640×480 RGB cameras (2.45 GiB before transport compression). Missing early camera images in a late-connected viewer can therefore coexist with complete action curves. `--display-compressed-images` JPEG-compresses only the viewer payload; it does not modify training images, videos, or datasets. Reload the episode with this flag; refreshing a server that already discarded frames cannot recover them. Verified the episode's two original videos each decode all 1,428 frames at 50 Hz without timestamp gaps or decoder errors.

The viewer displays stored 640×480 images and native delta actions. Training resizes images to 320×240 and applies its configured action conversion and normalization in memory; those transformations are not applied by the standalone dataset viewer.

For accelerated display, serve from WSL and open the viewer in Windows Chrome or Edge:

```bash
uvx --from 'rerun-sdk==0.38.1' rerun --web-viewer --renderer webgpu "$DATASET"
```

Use the URL printed by Rerun in the Windows browser, even if automatic browser launch from WSL fails. The default web port is 9090. Enable “Use graphics acceleration when available” in browser settings and restart the browser if needed. Check `chrome://gpu` or `edge://gpu` to verify WebGPU is hardware accelerated. `--renderer webgl` is a fallback if WebGPU is unavailable. GPU rendering and hardware video decoding are separate: Rerun's decoder defaults to `auto`; `--video-decoder prefer_hardware` is only a preference and can fail if no compatible decoder exists.

For a native WSLg window, Rerun supports `--renderer gl` as an alternative to its default Vulkan backend. WSLg can accelerate OpenGL through Mesa's D3D12 driver. Keep the Windows GPU driver current; CUDA availability alone does not confirm accelerated viewer rendering. If X11 startup reports missing `libxkbcommon-x11.so.0`, install `libxkbcommon-x11-0`. For adapter diagnostics, install `mesa-utils` and run `glxinfo -B`; a renderer such as `D3D12 (NVIDIA ...)` indicates the GPU path, while `llvmpipe` indicates software rendering. `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` can select the NVIDIA adapter when Mesa D3D12 is available. For a Wayland-specific startup failure, try `env -u WAYLAND_DISPLAY ...` after installing the X11 library.

Local checks on 2026-10-06 found `/dev/dxg`, the WSL D3D12 libraries and Mesa's D3D12 driver. Rerun 0.38.1's CLI flags were verified. A headless OpenGL probe selected llvmpipe and failed to create its render context; the X11 probe stopped at the missing `libxkbcommon-x11` library. These checks do not establish native WSLg acceleration or browser acceleration; verify the actual adapter as above. No graphics drivers, global environment settings or training dependencies were changed.

References: [Rerun LeRobot loading](https://rerun.io/docs/howto/logging-and-ingestion/lerobot), [Rerun graphics options](https://rerun.io/docs/reference/cli), [Rerun troubleshooting](https://rerun.io/docs/getting-started/install-rerun/troubleshooting), [WSLg GPU support](https://github.com/microsoft/wslg#opengl-accelerated-rendering).

## Single-trajectory fitting diagnostic (2026-10-07)

The interrupted absolute/relative comparison remains stopped. A separate fresh ACT run uses combined-dataset episode 1 (raw attempt 2, reset seed 83002): 1,428 frames at 50 Hz, native/audited success, and zero recorded pick retries or mistakes. This selection does not assert visibility or released stable completion; its archived stable-stack diagnostic is false.

Recipe: `configs/ocbench/act-overfit-episode001.yaml`. Run artifacts: `/home/stephen/data/vla/ocbench/act-overfit-episode001-20261007`; the resolved config, source episode metadata, process launch and log are retained there. Budget is 5,000 updates at batch eight, from scratch, preserving absolute arm/gripper targets, 25-step open-loop execution, 320×240 images, ImageNet vision normalization, BF16 AMP and TorchCodec. State/action quantiles are fitted only on the selected trajectory. Native ACT optimizer and KL settings remain unchanged.

The trainer now supports an explicit `overfit` mode. It rejects multiple episodes, nonzero validation fraction, and (for OCBench) episodes that are held out, unsuccessful, physically invalid, missing retry/mistake annotations, or annotated with retries/mistakes. It uses the existing dataset/action/preprocessor/checkpoint path. Loss probes cover all 1,428 frames every 250 updates; same-reset simulator evaluation runs every 1,000 updates and at completion. Reports are labeled `single_episode_overfit`, contain no validation partition metrics, and retain the latest checkpoint. Memorization loss and same-reset rollout outcomes are diagnostic, not held-out performance.

Before launch, 32 focused configuration, normalization, split, checkpoint and comparison tests passed, including a single-episode checkpoint probe with an empty validation partition and preservation of the existing train/validation behavior. The new run does not resume or modify the interrupted comparison.

W&B: https://wandb.ai/rlgoats/vla-ocbench/runs/6k0lf4wz. Live startup confirmed exactly one training episode, 1,428 frames, and an empty validation partition. The first 250-update checkpoint/probe completed: inference-mode normalized L1 was 0.08316 across all 1,428 frames. This is an early fit measurement; the first same-reset rollout is scheduled at 1,000 updates, so no rollout-success claim is made yet. Eight additional clean-selection/CPU-metric tests passed. The prior comparison's 55,000-update checkpoint passed the resumable-state integrity check and remains untouched.

### Relative-action single-trajectory overfit (2026-10-07)

Launched `configs/ocbench/act-overfit-relative-episode001.yaml` alongside the absolute-action pilot. The only modeling change is `action_mode: absolute_gripper`: relative arm actions, absolute gripper opening. Episode 1, seed 1000, reset seed 83002, 5,000 updates, batch 8, 25-step open-loop chunks, 320×240 images, BF16 AMP, TorchCodec, ImageNet image normalization and train-only percentile normalization match the absolute run. Both evaluate the same training trajectory/reset; neither provides held-out validation. Normalized probe losses use different action-space statistics, so compare rollout behavior as well as loss.

Artifacts: `/home/stephen/data/vla/ocbench/act-overfit-relative-episode001-20261007` (`train.yaml`, `episode.json`, `launch.json`, `run.log`, and `training/`). W&B group: `single-trajectory-overfit`; run name: `act-relative-episode001`. The W&B layout cleanup is deferred until after this launch.

Relative run: https://wandb.ai/rlgoats/vla-ocbench/runs/ddv5arjf. Absolute reference: https://wandb.ai/rlgoats/vla-ocbench/runs/6k0lf4wz.

### Single-trajectory failure investigation (2026-10-07)

Both absolute and relative ACT pilots completed 5,000 updates without native task success. Full-episode inference probe L1 was 0.06456 (absolute) and 0.06320 (relative); these are different normalized action spaces, not directly comparable physical errors. Diagnostics live under `/home/stephen/data/vla/ocbench/overfit-investigation-20261007`: `audit.py`, `absolute.json`, `relative.json`, per-model teacher/rollout NPZs, `analyze.py`, `analysis.json`, and `trajectory-diagnostics.png`. Original checkpoints and training configurations remain unchanged.

The audit tests the final checkpoints on 281 recorded observations, then runs three worlds from the identical recorded initial state: recorded demonstration actions, 25-step policy chunks, and policy replanning every step. Recorded actions reach native audited success at frame 1,428 with both action representations. Neither learned-policy variant lifts a block above 6.5 cm or completes the task. Replays are successful controls, not bit-exact trajectory parity: maximum qpos differences are 0.00112 (absolute) and 0.00954 (relative), with larger transient velocity differences during contact. Both recorded replays retain the known failed stable-stack diagnostic at native early termination.

Chunk targets match raw converted actions exactly; saved processor round-trip error is at most 2.4e-7. Absolute-action teacher errors average 0.015–0.062 radians per arm joint (about 0.9–3.6 degrees). Near frame 300, its 25-step rollout pinch point differs from the demonstrated point by roughly 3.9 cm; it misses the first grasp and subsequently leaves the demonstrated state distribution. One-step replanning is not a fix: the absolute model stalls near its initial posture. Relative actions also fail with either execution frequency.

Giving the VAE encoder access to demonstration actions while leaving dropout disabled barely changes teacher L1: absolute 0.06465 with zero latent versus 0.06342 with sampled posterior; relative 0.06313 versus 0.06258. Thus the zero-latent deployment path is not the leading explanation for these checkpoints. The evidence points to insufficiently accurate imitation and compounding closed-loop errors; low average normalized L1 alone does not establish successful single-trajectory overfitting.

A diagnostic continuation (`fit_deployment.py`, `deployment-fit/`) optimized the deployed zero-latent network directly for 1,000 additional updates with dropout disabled, batch 8, and LR 1e-4. Its sampled inference L1 improved from 0.06465 to 0.04442, but both 25-step and one-step rollouts still failed. This combined intervention is not a controlled attribution to learning rate, regularization, or budget; it shows that a better average probe loss is insufficient by itself. Original comparison checkpoints were preserved.

`image_parity.py` compares 15 recorded states with decoded video frames, holding policy state inputs fixed when isolating images. Average normalized prediction changes were 0.00915 (absolute) and 0.01186 (relative); average RGB differences were about 0.0044–0.0047 on [0,1]. Image differences are measurable, but smaller than existing teacher errors; their causal contribution to rollout failures has not been eliminated.

The viewer's missing early images (reported for episode 1, frames 0–290) are consistent with its 1 GiB gRPC retention limit, not missing training video. `video-coverage.json` confirms both cameras decode all 1,428 frames, with 20 ms intervals and no errors. `action-timestamps.json` confirms contiguous action frames with timestamp errors below 1 microsecond. A second viewer using `--display-compressed-images` loaded the full episode on web port 9091 / gRPC port 9877; the original viewer remains untouched.

User confirmed the compressed viewer restores the early camera frames. A capture from its gRPC server (`viewer-capture/output.rrd`) contains exactly 1,428 entries for each camera, state and action, verified with `rerun rrd stats`; the recording is about 83 MB. The viewer workaround is documented above and does not change training data.

The final control, `teacher_execution.py`, executes cached 25-step predictions while feeding only recorded observations to the model. Over the first 1,400 frames, the original absolute and relative models still fail to lift either block. The diagnostic continuation can lift both blocks when conditioned on those recorded observations (peak center heights 0.302 m and 0.259 m), yet neither live-feedback rollout succeeds. This separates two effects: the original models' imitation errors already prevent grasping even with reference observations; after improving the fit, sensitivity to states induced by execution remains. This truncated control does not establish full task completion, and its contact audit exceeds the 1 mm non-pad threshold slightly (1.099 mm).

No successful learned-policy rollout has been obtained in these diagnostics. Keep the original 25-step comparison intact. Next experiments should track first-grasp success and physical target errors alongside full-task success, and isolate tighter fitting from robustness improvements; a lower mean normalized probe loss alone is not a sufficient acceptance criterion.

### Batch-32 absolute versus native-delta overfit comparison (2026-10-07)

Relaunched both policies from scratch for **5,000 updates at batch 32**, following the revised 5k request. Current recipes are `configs/ocbench/act-overfit-episode001.yaml` and `configs/ocbench/act-overfit-relative-episode001.yaml`; their previous batch-8 versions remain in the prior run directories. Artifacts are under `/home/stephen/data/vla/ocbench/act-overfit-bs32-20261007/{absolute,relative}`; `launch.json` records both independent processes.

The absolute run uses absolute arm and gripper actuator targets (`action_mode: absolute`). The relative run now uses native deltas for **all seven actions** (`action_mode: delta`), unlike the previous relative-arm/absolute-gripper run. After action unnormalization, OCBench clips the gripper delta action to [-1,1], scales it by 0.12, adds the current measured normalized gripper position, clips the resulting target to [0,1], then maps to the actuator's [0,255] control range. It uses the existing native execution kernel; no new clipping implementation is introduced.

Both select episode 1 (raw attempt 2), use seed 1000 and reset seed 83002, 25-step open-loop chunks, 320×240 images, BF16 AMP, TorchCodec, ImageNet image normalization, train-only percentile normalization, and two loader workers. Learning rates, VAE, KL weight, and dropout remain at the previous ACT settings (the diagnostic deployment-fit continuation is not used). Probes cover all 1,428 frames every 250 updates; one same-reset rollout runs every 1,000 updates and at completion. This is an overfit comparison without held-out validation. Batch 32 gives 160,000 sampled training examples over 5k updates, four times the prior batch-8 budget. W&B group: `single-trajectory-overfit-bs32-20261007`.

W&B: [absolute batch-32 ACT](https://wandb.ai/rlgoats/vla-ocbench/runs/1e1kh0is) and [native-delta batch-32 ACT](https://wandb.ai/rlgoats/vla-ocbench/runs/4eo08u1a). Both registered online and confirmed exactly one training episode and batch size 32.

Startup verification: both workers completed optimizer updates with finite loss; combined GPU usage was about 11.8 GB of 32 GB. Initial throughput was around 6 updates/s per active trainer, varying during probes and concurrent work. No prior checkpoint was resumed or overwritten.

### Per-timestep action normalization comparison (2026-10-07)

Launched two additional fresh ACT runs using `configs/ocbench/act-overfit-per-timestep-{absolute,relative}.yaml`, under `/home/stephen/data/vla/ocbench/act-overfit-bs32-per-timestep-20261007/{absolute,relative}`. Each uses batch 32, 5,000 updates, episode 1, seed 1000, reset seed 83002, 25-step open-loop chunks, 320×240/BF16, the original ACT learning rates/VAE/dropout, and the same probe/rollout schedule as the preceding batch-32 pair. These checkpoints are not initialized from either earlier comparison or the diagnostic continuation.

`per_timestep_normalization: true` is opt-in and requires ACT with percentile normalization and no temporal ensembling. It fits separate q01/q99 action vectors for each **chunk offset**, not each absolute episode frame. Statistics use only training episodes and exclude padded targets: at offset h, the sample population contains frames h through the end of every training episode. `train_stats.json` records action bounds with shape [25,7] and `offset_count` for auditing. State/image normalization stays unchanged. Absolute gripper bounds remain [0,1] at every offset, matching the baseline; relative gripper quantiles are fitted per offset like other deltas. All-zero/constant action dimensions retain the existing unit-span fallback. Sliding chunks overlap heavily, so offset statistics can differ only modestly on a long single trajectory.

Training forward/probes use offset-normalized targets. During inference, the shared ACT adapter unnormalizes the **entire predicted chunk in float32 before queueing actions**, and the saved postprocessor uses identity action scaling to avoid a second inverse. Reload through the project training/evaluation commands or `vla_tools.policy.load_policy`, which reinstall this adapter from saved preprocessing statistics; directly loading a native ACT model without the adapter is insufficient. Checkpoints also save `action_normalization.json`; switching normalization on resume/fine-tuning is rejected. Demonstration replay explicitly inverts the saved offset statistics without a policy.

The OCBench training/comparison defaults and current general recipes now use native `action_mode: delta`, including relative gripper commands with OCBench's clipping. Action comparisons pair `absolute` with `delta`; the older `absolute_gripper` mode remains available explicitly for standalone training. Existing run configurations and datasets are unchanged.

Validation includes train-only/padding-aware quantile populations; float32 chunk decoding, repeated queue resets, execution lengths 1/2/3, and processor serialization/reload. A two-update small ACT smoke run completed checkpoints, inference probes, and two-step simulation evaluation. These checks establish integration, not policy success.

W&B: [absolute per-timestep ACT](https://wandb.ai/rlgoats/vla-ocbench/runs/qi8yuzpx) and [relative per-timestep ACT](https://wandb.ai/rlgoats/vla-ocbench/runs/1nwlnehy). Saved action bounds have shape [25,7]; valid sample counts decline from 1,428 at offset 0 to 1,404 at offset 24. A fresh-process reload of the smoke checkpoint completed simulator evaluation. The final targeted integration suite passed 21 tests, alongside five preprocessing tests and the preparation/comparison checks.

### Live camera compression parity (2026-10-07)

New standalone evaluations default to `observation_compression: dataset`; new training jobs default to `eval_observation_compression: dataset` for periodic rollouts. Both use the dataset's native 640×480 cameras, then NVENC H.264 P1 / constant QP 18 / GOP 2 / no B-frames at 50 Hz, then decoded RGB. Policy resizing to 320×240 and ImageNet normalization happen afterwards. The export and live paths share encoder construction. Only the known `async-gpu-v1` export profile is accepted; unknown/CPU export settings fail explicitly instead of silently approximating their compression. `none` selects the earlier uncompressed observation path:

```bash
python -m ocbench_mjwarp.evaluate \
  --checkpoint /path/to/pretrained_model --dataset /path/to/dataset \
  --output /path/to/new-evaluation --observation-compression none
```

Each camera/world keeps its own encoder and decoder, reset at episode boundaries. PyNvVideoCodec normally buffers three output frames; draining after each input with `EndEncode()` preserves the reference frames and I/P sequence on the installed version while returning the current image immediately. The GPU regression test checks decoded pixel equality against normal export encoding, multi-camera/world ordering, and episode resets. This behavior must be rechecked when upgrading PyNvVideoCodec. Decoding uses PyAV on CPU; there is synchronous codec overhead, but no simulated frame delay. Compressed evaluation caps each environment batch at four worlds (eight NVENC sessions), matching export. Concurrent processes still share the GPU's session budget.

Evaluation reports record `observation_encoding` and effective `environment_batch_size`, including periodic rollout reports. Running training processes retain their already-loaded evaluation code; the two existing per-timestep runs were not restarted or changed mid-run.

Validation artifacts are under `/home/stephen/data/vla/ocbench/live-compression-20261007`. Re-rendering episode 1 frames 0–15 from recorded states and passing them through live compression produced **pixel-identical RGB in both cameras** to TorchCodec-decoded dataset frames. The uncompressed images differ from the dataset by approximately one intensity level on average. This establishes parity on those checked frames, not a policy-success improvement or universal bit-exact rendering across platforms.

The two-camera encode/decode round trip averaged 9.77 ms in that concurrent-training check. All 19 targeted codec, environment, training-hook, and GPU export tests passed. A fresh-process two-step policy evaluation completed with dataset compression and recorded the encoding profile in `eval-smoke/eval_info.json`.

Useful references: [OpenPI's LIBERO evaluator](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py) explicitly matches training render resolution, orientation, and resizing, and defaults to replanning every five actions. [LeHome's dataset writer](https://github.com/IliaLarchenko/lehome_solution/blob/ca73828d82b61ad6cf60a0069f67892359a902d7/src/lehome_solution/eval/dataset_writer.py) documents a compression-quality shortcut in its success head and raises rollout-video quality to address it. Its optional [JPEG-proxy augmentation](https://github.com/IliaLarchenko/lehome_solution/blob/ca73828d82b61ad6cf60a0069f67892359a902d7/src/lehome_solution/models/train_aug_config.py) is a bilinear downsample/upsample approximation, not a matching H.264 round trip. These motivate preprocessing parity and later robustness experiments; they do not establish why our ACT pilots fail.

### Extending the batch-32 baseline comparison (2026-10-07)

The completed absolute/native-relative pair under `act-overfit-bs32-20261007` was relaunched from each `005000` checkpoint for 10,000 total updates (5,000 additional), retaining batch 32, global per-joint percentile normalization, 25-step open-loop chunks, episode 1, and optimizer state. These are the original runs, not the separate per-timestep normalization pair. Resume specifications and logs are `{absolute,relative}/resume-10000.{yaml,log}`, with launch metadata in `resume-10000.json`; the pre-resume experiment records are preserved alongside them.

W&B continues the same runs: [absolute](https://wandb.ai/rlgoats/vla-ocbench/runs/1e1kh0is) and [relative](https://wandb.ai/rlgoats/vla-ocbench/runs/4eo08u1a). Probe frequency remains 250 updates and rollout frequency 1,000. Resumed rollouts explicitly set `eval_observation_compression: dataset`; earlier rollout results used raw RGB, so changes across step 5,000 also include this evaluation-input change.

The first absolute resume attempt failed with a CUDA allocation error before completing an update while the other three jobs were active. WSL had about 3.7 GiB available host memory despite 15 GiB reported free VRAM after the failure. It was retried from the same checkpoint with `workers: 0` to reduce host-memory pressure; batch size and training semantics remain unchanged. The failed attempt log is retained, and the retry writes `absolute/resume-10000-retry.log`.

### Recovery after WSL restart: 25,000-update queue (2026-10-07)

After the user-reported WSL crash, all four ACT jobs were stopped. The previous four-way launch underestimated host-memory pressure; free VRAM alone was insufficient. Recovery uses at most two training jobs at once and `workers: 0` for all four runs, retaining batch 32 and each run's existing action/normalization settings. Every run now targets **25,000 total updates**, not 25,000 additional updates, continuing its original W&B identity and optimizer state.

The original global-normalization absolute/relative pair resumes first from steps 5,000/5,750. Only after **both** finish successfully does the per-timestep absolute/relative pair resume from steps 4,500/4,750. Saved JSON files, required optimizer/RNG files, and safetensors header/payload lengths were checked before launch. The second pair's resume configurations also receive dry-run validation. Live evaluation compression remains `dataset` for all resumed jobs.

Queue state and launcher: `/home/stephen/data/vla/ocbench/act-bs32-25000-20261007/{queue.json,run_queue.py}`. Each run has `resume-25000.yaml` and `resume-25000.log` in its existing experiment directory. The detached launcher waits for both children, verifies their step-25,000 checkpoints, and leaves the next pair queued if either fails. It does not survive another WSL shutdown or automatically replay an interrupted queue; inspect checkpoints and rebuild the resume queue after such a restart.

Recovery also found a null-byte tail in the optimizer-metric JSONL files of both relative runs. Original files were preserved as `optimizer_metrics.before-crash-repair.jsonl`; only the final all-null line was removed. Normal resume then trims valid metrics newer than the restored checkpoint. All 93 top-level experiment/metric JSON records checked across the four runs parsed successfully, and both queued per-timestep resume dry runs passed.

### Batched ACT evaluation

Current validation status (2026-10-07): the accepted criterion is exact images/actions on identical states, with independent rollout metrics assessed against reference variability. Deterministic independent trajectories are not required. The canceled 200-episode evaluation is stopped, and the bounded validation pilots have completed.

| Requirement | Evidence and remaining limitation |
| --- | --- |
| Same-input pipeline parity | Six shared-state configurations matched pixels, decision states and commands over four worlds and 2,500 steps. Physics and termination were supplied by the reference in this check. |
| Native metric semantics | Packed readback matched complete native outputs, input dtypes/shapes and failure handling, including extra task arrays; the regression rejects device-wide Warp synchronization. |
| Throughput | Earlier full-horizon comparisons measured approximately 2× throughput versus LeRobot. The latest native-readback pilot measured a further 1–3% improvement, with timing variation. Single-frame rendering and PyAV remain the measured defaults. |
| Independent rollout equivalence | Unproven. Identical actions also produce different reference trajectories. Native success matched on 16 policy/scene pairs, but only one pair succeeded; termination timing and some audit reasons differed. |
| Regression coverage | 62 checks passed across the combined run and targeted rerun. History/reset/frozen-world checks compare exact state invariants within one simulation, including the full 51-state ring and terminal audit input. Independent physics drift remains a separate diagnostic. |
| Default selection | `auto` selects the batched evaluator for CUDA open-loop ACT. CPU policies, temporal ensembling and other policy types use LeRobot. Explicit `lerobot` remains available. |

Full reports are under `/home/stephen/data/vla/ocbench/{eval-shared-trajectory-20261007,eval-full-horizon-parity-20261007,eval-native-arrays-20261007}`. Later investigation sections retain the individual experiments and rejected optimizations.

Evaluation now streams selected front/wrist videos into MP4 through a four-frame queue, including the initial and terminal observations. Both backends use this recorder; native LeRobot's episode-sized RGB accumulation is disabled. A 2,500-step, two-camera episode previously retained about 4.3 GiB of RGB before the additional stack/encode copy. Recording memory is now bounded independently of episode length, and encoder exceptions propagate to evaluation.

`rollout_backend: chunked` enables an OCBench-specific open-loop ACT loop. It preprocesses and predicts once per action chunk, retains actions on GPU through the saved postprocessor, and accumulates contact/physics diagnostics and a 51-state history ring on GPU. It preserves the saved action representation and global or per-offset normalization, native termination, fixed world membership, and the existing stable-stack diagnostic. A compact status transfer remains per step; state packing uses a compact CPU transfer at policy decisions to preserve NumPy yaw arithmetic. Simulation and renderer allocations are reused between batches.

Temporal batches snapshot the live renderer's cached transforms, rather than recomputing kinematics from the newer integrated joint positions. Two GPU slots and an ordered codec worker overlap rendering/physics with compression. Every intervening frame still enters its camera's H.264 stream, including frames between policy decisions; partial batches pad render worlds only. Codec sessions reset between episodes, and a decision cannot consume a delayed frame. Startup encoding is drained before the first physics CUDA graph capture.

```bash
vla-ocbench-eval \
  --checkpoint <pretrained_model> --dataset <dataset> --output <new-output> \
  --episodes 4 --batch-size 4 \
  --rollout-backend chunked
```

Standalone flags also accept YAML through `--config`. Periodic training evaluations expose `eval_rollout_backend`, `eval_render_batch_frames`, `eval_observation_decoder`, and `eval_profile`. Render batch sizes are 1, 2 or 4; compressed evaluation remains capped at four worlds per process. `auto` selects the batched evaluator for CUDA open-loop ACT in standalone and periodic evaluation. Explicit `lerobot` selects the reference; explicit `chunked` rejects unsupported policies/devices.

The default observation decoder is PyAV, preserving the reference RGB conversion. Camera resolution remains 640×480 with the dataset's NVENC P1, constQP 18, GOP 2, BF 0 and 50 Hz configuration, followed by the checkpoint's saved resizing/normalization. `--observation-decoder nvdec` is an experimental option for the chunked backend: hardware YUV reconstruction now uses FFmpeg's CPU RGB conversion to match reference pixels, then transfers requested images to CUDA. It has not demonstrated a throughput advantage. `--observation-compression none` remains a separate input-distribution experiment.

`eval_info.json` includes stage wall times/call counts, environment steps/s, sampled process RSS, sampled Torch allocation/reservation, and video-queue occupancy/backpressure. Torch counters exclude Warp and codec allocations. Asynchronous stages overlap, so their times must not be summed. `--profile` synchronizes stage boundaries for diagnosis and changes throughput; leave it off for performance measurements. W&B receives only throughput and memory summaries; detailed timings stay in the report.

Run the serial benchmark after training:

```bash
python -m ocbench_mjwarp.benchmark_eval \
  --checkpoint <pretrained_model> --dataset <dataset> --output <new-benchmark-output> \
  --episodes 4 --max-steps 2500 \
  --wait-for-queue /home/stephen/data/vla/ocbench/act-bs32-25000-20261007/queue.json
```

The optional queue argument waits for successful completion before loading the policy or allocating GPU resources. The benchmark also refuses to run alongside OCBench trainers. It checks repeated reference rollouts against the chunked path at 1/2/4 worlds and 1/2/4 temporal frames, then measures video-off/video-on cases serially. It records numeric errors against reference repeatability, requires identical termination/outcome diagnostics, and stops on a failed check. The default 250-step budget is a smoke test; use 2,500 for full-horizon assessment. This strict diagnostic also fails when the reference's own termination/outcome diagnostics are not repeatable. It remains an investigation tool, not the accepted default-selection gate. Use `ocbench-mjwarp verify-eval` for exact shared-input parity; compare independent outcomes separately without treating physics divergence as a pixel/action-pipeline failure.

Initial validation on 2026-10-07 (superseded by the current checks above): 19 pipeline/codec tests and 25 preprocessing, tracking, hook and comparison regressions passed. Coverage includes 2,501-frame bounded recording, encoder failure propagation, reset/frozen-world/history behavior, pixel-exact temporal batches of 1/2/4 (including post-integration transforms), NVDEC frame ownership, and real ACT comparisons for absolute/relative actions with global/per-timestep normalization. The first action chunk is checked tightly; later action tolerances are calibrated against a separate repeated reference rollout because physics itself is not bit-exact. This is correctness coverage, not a full-horizon success or throughput result.

The initial sweep's historical configuration, log and launch metadata are `act-bs32-25000-20261007/eval-benchmark.{yaml,log}` and `eval-benchmark-launch.json`; its report is `/home/stephen/data/vla/ocbench/eval-benchmark-20261007/benchmark.json`. Subsequent bounded pilots are recorded below. There is no longer a waiting benchmark or running 200-episode evaluation.

### Official OCBench Hub import

`configs/ocbench/import-stack.yaml` selects the published `block-double-task2-v0` dataset as an alternative to local generation. The pilot imports the first 100 train and 20 validation episodes from the first shard, including failures. It uses the installed OCBench library's pinned `seohongpark/ocbench` release, preserves official split membership, and renders into one combined dataset at `<output>/datasets/all`. Training is disabled in the recipe.

```bash
vla-ocbench-pipeline --config configs/ocbench/import-stack.yaml \
  --output /path/to/ocbench-hub-stack
```

To separate import from rendering:

```bash
ocbench-mjwarp import-hf --output /path/to/ocbench-hub-stack \
  --train-episodes 100 --val-episodes 20 --shards 1
ocbench-mjwarp export --source /path/to/ocbench-hub-stack \
  --output /path/to/ocbench-hub-stack/datasets/all --successes None
```

The pipeline's `source` is `generate` by default or `huggingface` for import; nested `hub` fields are `task`, `cache`, `shards`, `train_episodes`, and `val_episodes`. Standalone import exposes the same fields plus `output`. All commands use the existing Tyro/YAML precedence. Only stack-anywhere is supported initially. No upload is performed.

Downloading one shard retrieves its paired metadata and validation archive: approximately 5 GB compressed. Import extracts only the six required state/control/label arrays into temporary memory-mapped files, one shard at a time; the first training shard needs about 3.57 GiB of temporary disk space. It does not concatenate the full release in RAM. Raw selected episodes, rendered videos and checkpoints require additional storage. The importer retains source hashes, original episode IDs, segment annotations, speed, and the resolved Hub revision. Per-episode checksums detect changed archives on resume and export; incompatible import selections require a fresh output.

Published `qpos`/`qvel` describe **N pre-action states for N joint actions**, without a final simulator snapshot. Rendering restores those states directly; it does not integrate actions or invent a terminal state. Our 18-dimensional proprioception is reconstructed with forward kinematics. Rendering-only controls are initialized to zero, mocap fields use fixed stacking defaults, and timestamps use the native 50 Hz rate; these choices are recorded explicitly. They do not recover the original actuator history or certify exact physics replay. Imported joint actions and source rewards, episode boundaries, termination and truncation are retained unchanged.

The shared exporter uses the same front/wrist cameras, 640×480 resolution, temporal batches, NVENC settings, previews, and restart mechanism as local generation. Imported manifests identify `upstream-outcomes-unaudited` quality. Upstream success, health, mistakes and segment labels remain available, but `physical_valid`, contact audit, stable-stack diagnostic and regrasp counts remain unknown. Unknown is not a passed audit. Clean-success comparisons and exact demonstration-replay checks reject these imports with an explanation; ordinary training accepts them.

Training uses the existing entrypoint, for example:

```bash
vla-ocbench-train --dataset /path/to/ocbench-hub-stack/datasets/all \
  --output /path/to/ocbench-hub-stack/act \
  --validation-fraction 0.2 --percentile-normalization \
  --image-size 240 320 --use-amp \
  --overrides policy.chunk_size 25 policy.n_action_steps 25
```

The nonzero validation setting enables the split-aware loader; recorded official memberships take precedence over its nominal fraction. Normalization uses training episodes only. For an imported dataset, `--protocol dataset` selects recorded validation initial states; the default `ocbench` protocol uses fresh random resets. Explicit `--seeds` values select the manifest's replay IDs, which are labeled `seed_kind: replay_id` and are not claimed to be original reset seeds. Original reset seeds are unavailable. With `eval_protocol: dataset`, periodic train/validation evaluations use their corresponding recorded states; live rollout audits describe the new policy rollout, not the imported demonstrations.

Browse the resulting `datasets/all` directory with the Rerun commands above. `ocbench-mjwarp view --root <import-root> --episode <episode_id>` also displays the recorded simulator states before export; use the manifest's source episode ID, not its LeRobot episode index.

On 2026-10-07, the pilot import completed under `/home/stephen/data/vla/ocbench/hub-stack-pilot-20261007`: 185,832 frames, with 87 upstream successes/13 failures in train and 17 successes/3 failures in validation. All 120 initial-state fingerprints were distinct. `smoke/report.json` records pixel-exact direct-versus-temporal rendering checks on first/middle/last frames from one train and one validation episode, proprioceptive reconstruction error, and recorded initial-state restoration. Contact sheets are in the same directory.

The full 120-episode export completed in 351.96 seconds; `render-queue.json` and `render-queue.log` record it. The waiting script is `run_when_idle.py`. It waits for successful completion of the existing four-run training queue and for the queued evaluation benchmark to exit, then runs the GPU export checks and throughput sweep configured in `export-benchmark.json`. Only a successful sweep starts `pilot.json` at 640×480 with training disabled. It stops if training fails. This waiting process does not survive WSL shutdown; rerun it after checking those jobs. Existing training and benchmark configurations were not changed.

Validation passed for all seven import tests, plus the existing preparation, export/restart, replay and training-hook regressions. Checks cover source/episode integrity, missing-audit rejection, official split preservation, train-only percentile statistics, imported validation-state selection during evaluation, LeRobot video/frame alignment, and CLI/YAML overrides. Ruff and scoped whitespace checks passed. The pilot configuration also fixes nested dictionary override parsing while preserving existing generation-time defaults.


### Export resource reuse and resolution comparison (2026-10-07)

New exports reuse the simulation/render context across full batches, sort selected episodes by length, and commit one batch while rendering the next. The final partial batch gets a smaller context. Selection and `limit` are applied before sorting. Source episode IDs, timestamps, actions, and official split membership remain unchanged; LeRobot episode indices follow the new order. `<output>.schedule.json` records the input metadata and order before export starts. Existing exports retain source order; changed inputs, ordering, or resolution require a fresh output.

Only finalized encoded paths, statistics, and trajectory arrays pass to the CPU writer. There is at most one committing batch and one rendering/completed batch; full RGB trajectories are never queued. NVENC sessions close before the next batch opens. Each batch still finalizes data and metadata Parquet files before publishing its checkpoint. Separate render/commit progress records let the watchdog detect either stage hanging. A crash during a partial commit remains an explicit unsafe-resume error rather than silently skipping episodes.

Export and pipeline settings use the existing Tyro/YAML precedence:

```yaml
image_size: [480, 640]  # height, width; production default
reuse_simulation: true
episode_order: length  # source preserves selection order
overlap_commits: true
```

`configs/ocbench/import-stack-320.yaml` tests direct 320×240 rendering in a separate output. Dataset features, NVENC dimensions, live compression, and both evaluation backends use that recorded resolution. Explicit evaluation resolution conflicts are rejected. Direct low-resolution rendering is a different image distribution from rendering 640×480 and resizing in the policy; checkpoints/datasets with different rendering profiles are not interchangeable.

```bash
ocbench-mjwarp benchmark-export \
  --config configs/ocbench/benchmark-export.yaml \
  --source /home/stephen/data/vla/ocbench/hub-stack-pilot-20261007 \
  --output /home/stephen/data/vla/ocbench/export-benchmark-20261007 \
  --wait-for-queue /home/stephen/data/vla/ocbench/act-bs32-25000-20261007/queue.json
```

The sweep selects ten train and ten validation episodes evenly across trajectory lengths, preserves their source identities, and runs GPU checks before five serial ablations: baseline (all three optimizations disabled), context reuse, length grouping, commit overlap, and optimized 320×240. Each case runs three times with fresh output. `benchmark.json` reports median paired-camera frames/second, stage durations, padded frames, process wall time and sampled peak host/device memory. Device memory includes Warp/NVENC and other resident GPU allocations. Stage durations overlap and must not be added to infer wall time. Python startup is reported separately from the export's wall time.

The sweep waits for the active training queue and evaluation benchmark. The pilot waiting process was restarted as PID 3628379 with this dependency on 2026-10-07; neither trainer was restarted. Validation: 29 CPU tests passed, including real LeRobot encoding/reload, ordering/alignment, resume and partial-commit rejection, actual commit/render overlap with a single writer owner, independent watchdog stalls, and YAML/CLI resolution overrides. The queued GPU verification passed (28 tests). The completed sweep measured median paired-camera throughput of 422.0 frames/s for baseline, 486.3 frames/s for optimized 640×480 (+15.2%), and 499.9 frames/s for optimized 320×240 (+18.5%). These are export measurements; full-policy evaluator parity is separate. Production remains 640×480, four episodes/four timestamps per render, two frame buffers, and GOP 2. Temporal CUDA graphs and larger world batches are deferred.


### Reference OCBench evaluation protocol (2026-10-07)

New standalone and periodic rollout evaluations use **200 fresh randomly initialized episodes**, with a default batch of four environments. Periodic evaluation runs one 200-episode benchmark per checkpoint, not 200 episodes for each dataset split. Train/validation loss probes and training-only normalization remain separate. Existing running jobs were not restarted.

The protocol follows the installed revision's [MJWarp evaluator](https://github.com/seohongpark/ocbench/blob/e2cd2f72110b66bd65afab1b855d81ebc73aeacc/impls/utils/evaluation_mjwarp.py) and [metric definitions](https://github.com/seohongpark/ocbench/blob/e2cd2f72110b66bd65afab1b855d81ebc73aeacc/impls/utils/evaluation.py). That revision's training entrypoint defaults to 500 episodes; our requested budget is 200. It uses the full task horizon (2,500 steps for stacking), native termination, and upstream success/failure/health and finite-transition checks. Contact audits and stable-stack diagnostics never filter the benchmark success metric. `failure` is the upstream flag, **not** `1 - success`: a healthy timeout is unsuccessful without being a native failure.

All reset seeds are generated before batching with the reference uint32 seed mixer and saved in the report. Dataset replay states are never restored in this mode, even if IDs collide. Standalone runs use `seed`; periodic suites use `(training seed + checkpoint step) % 2**32`, giving new scenes each evaluation and matching scenes across policy comparisons at the same step. The seed sequence does not depend on batch size. Native success and the configured horizon determine which episodes finish; padded worlds in the final batch do not enter the metrics.

```bash
vla-ocbench-eval --config configs/ocbench/eval-reference.yaml \
  --checkpoint <pretrained_model> --dataset <dataset> --output <eval-output>
```

New training recipes use:

```yaml
eval_protocol: ocbench
eval_episodes: 200
eval_batch_size: 4
eval_max_steps: 2500
```

In pipeline/comparison recipes these fields belong under `training`. `batch_size` controls standalone evaluation; `eval_batch_size` controls periodic evaluation. Both backends batch environments and the simulation is reused across native evaluation batches. With dataset-matched compression, effective batch size is capped at four (two NVENC camera streams per world); the requested/effective sizes are recorded. The LeRobot backend remains the default while chunked-evaluator parity benchmarks are pending. Policy chunk length and open-loop execution remain checkpoint-defined.

W&B logs the same reference metric names under `evaluation/`: `success`, `failure`, `healthy`, `episode.final_reward`, `episode.return`, `episode.length`, `episode.duration`, `mean_steps`, `mean_success_steps`, `throughput`, and `success_weighted_speed`. Boolean metrics are fractions, not percentages. If `S` is success rate, `H` is the horizon, `L` is mean episode length, and `Ls` is mean successful length, throughput is `S*H/L` and success-weighted speed is `S*H/Ls`. With zero successes, `mean_success_steps` is NaN and success-weighted speed is zero, as upstream. This throughput is a task-efficiency score, not frames/second. Duration includes this implementation's rendering, instrumentation and bounded batching, so hardware timing is not directly comparable to upstream's all-worlds-at-once evaluation.

Existing contact/numerical/stable-stack diagnostics and `pc_audited_success` remain in the rollout report alongside the primary native metrics. Best-checkpoint retention uses native benchmark success, with validation loss (or training-probe loss for overfit runs) breaking ties. Videos sample the 200 evaluated episodes rather than generating additional video-only episodes.

Use standalone `--protocol dataset --episodes <count>` or training `eval_protocol: dataset` to explicitly restore the former dataset-state diagnostics and audited-success definition. Explicit train/validation replay seeds require that mode. Changing a running experiment's episode budget still requires a compatible resume configuration or a fresh run; this update does not mutate active experiment records.

Verification: 35 initial CPU regressions passed. The final 28-test pass covered additional batch sizes/partial batches, periodic hook invocation, RNG/queue restoration, best-checkpoint selection, and W&B names including the undefined-success-length NaN. Native simulator tests for both rollout backends passed in the 28-test GPU verification. The four completed 25k-step checkpoints were queued for standalone 200-episode evaluations under `/home/stephen/data/vla/ocbench/eval-reference-25000-20261007`. They share root seed 2027 and run serially, each with four environments, using the LeRobot backend and dataset-matched compression. `queue.json`, individual YAML configurations/logs, and each output’s `eval_info.json`/`tracking.json` record status, seeds, results, and W&B links. The user stopped this queue during the absolute evaluation (196/200 episodes completed, 0% running success); the remaining policy evaluations and waiting checks were canceled. No complete 200-episode result is claimed.

### Full-policy parity investigation (2026-10-07)

The original benchmark failed at one world/one temporal frame because rollout lengths and diagnostics differed. A repeated-reference check shows the strict gate also fails without changing backends: on dataset seed 83002, the same 25k-step absolute ACT checkpoint reached native termination at steps 1599 and 1637. Both runs marked the native task successful but failed the separate contact audit. The chunked run terminated at step 1637 too; all three runs agreed on native task success for all four seeds. The candidate still differed in trajectory values and one stable-stack failure reason, so strict parity has not passed. This is a repeatability failure, not evidence that the chunked backend is equivalent or uniquely responsible.

The short traced comparison used two dataset states for 100 steps each. Reference-versus-reference physics first differed at step 2 despite identical actions through step 25 (maximum joint-state difference during that first chunk: 7.23e-7). Actions diverged at step 26. The chunked candidate matched the first 50 actions exactly; its maximum action difference over the short comparison was 0.00586 versus 0.01906 between reference repeats. Small numerical differences feed back through policy decisions; exact full-trajectory/termination matching is not a reliable backend-isolation test here.

Evidence lives in `/home/stephen/data/vla/ocbench/eval-parity-investigation-20261007` and `eval-parity-full-20261007`: per-run metrics, action/state/done traces, and the short comparison report. The benchmark now saves `eval_info.json` and `trace.npz` per case, aligns comparisons by reset seed and episode step even when lengths differ, reports the first divergence, and distinguishes non-repeatable reference diagnostics from candidate failure. Two regression tests cover mismatched termination and frozen/padded batch worlds; nine targeted CPU tests passed. The strict promotion gate remains in place and the queued 200-episode evaluations use LeRobot.

Follow-up isolation found a small backend-specific rounding difference: `DeviceEnvironment.state()` divided gripper position/velocity by 0.8 in CUDA while `Simulation.state()` used NumPy. A 10,000-value arithmetic check differed for 1,435 values (maximum 5.96e-8). State packing now transfers those two raw values in the existing compact buffer and performs the division in NumPy. A synthetic 1,024-state GPU regression passed with exact equality, without running physics or allocating renderers/encoders. The existing simulated-state regression also now requires exact equality instead of a tolerance; its full GPU run is queued.

Archived-input tests loaded the actual absolute checkpoint on CPU in FP32. All eight decision observations produced exactly identical outputs on repeat and through `select_action` versus direct chunk prediction. Hybrid observations isolated image versus state perturbations: at seed 83000, step 25, only 359 wrist-image channel values differed between reference runs; replacing images alone changed normalized actions by 5.87e-5, versus 3.58e-7 for state alone. The archived GPU BF16 action difference on those inputs was 0.00391. This suggests precision may amplify small image changes, but CPU/GPU and precision are confounded; it is not yet a causal BF16 result. Evaluation precision has not been changed.

`/home/stephen/data/vla/ocbench/eval-parity-isolation-20261007` contains the scripts and reports (`fixed-inputs-cpu.json`, `precision-sensitivity.json`, `state-test.log`). `run_when_idle.py`/`gpu-checks.json` queue identical-action physics replay, fixed-input GPU FP32/BF16 comparisons, and the evaluation GPU regressions after the four 200-episode evaluations complete. The fixed-action replay includes the demonstrated seed's approach, grasp and stack, bypassing policy feedback and rendering; it compares actuator controls, state trajectories and termination against reference repeats. Those waiting jobs were subsequently canceled with the evaluation queue; later isolation and validation results are recorded below. The state-packing fix affects only the explicit chunked backend.

Further chunked isolation (2026-10-07): the no-encoder checks were run alongside the absolute evaluation rather than waiting for all four policies. `absolute/diagnostic_overlap.json` records this; that run's wall-time metrics are not an isolated throughput measurement. The native evaluation settings and checkpoint were unchanged. Encoder-dependent GPU regressions were deferred until the evaluation stopped; their follow-up results are recorded below.

- **Fixed controls:** four replays (reference twice, device backend twice) applied the same 1,599-step absolute-action sequence for seed 83002. All recorded initial state fields and every actuator command matched exactly. All four terminated at step 1599 with the same native success, audit outcome, and stable-stack failure reasons. Physics trajectories nevertheless differed within each backend as well as across backends, without policy, rendering, or compression feedback. The device state-packing equality assertion passed at every replay step.
- **Fixed policy inputs:** on the same GPU, both FP32 and BF16 returned bit-identical actions on repeat and through queued versus direct chunk inference for all eight archived observations. At seed 83000, step 25, the image perturbation produced a normalized action change of 6.32e-5 in FP32 versus 0.00390625 in BF16 (about 62×). Hybrid image/state inputs identify the image difference as the cause at this decision. This is a local sensitivity result, not evidence that FP32 always improves task success; other decisions had similar differences in both precisions.
- **Raw rendering:** three GPU tests passed for temporal batches 1/2/4, including resets and partial batches. Pixels matched exactly on identical simulator states.
- **GPU image preprocessing:** a new regression exposed a separate one-ULP discrepancy in `/ 255` scaling for 126 of the 256 uint8 values. A GPU tensor divisor now matches LeRobot's CPU division exactly, and the regression passed. This affects the uncompressed/NVDEC image path, not the original PyAV-based parity failure. No extra image transfer to CPU was added.

Reports/scripts are in `eval-parity-isolation-20261007`: `fixed-actions.json`, `fixed-inputs-fp32-cuda.json`, `fixed-inputs-bf16-cuda.json`, and the rendering/preprocessing test logs. These checks isolate component behavior; they do not establish statistical equivalence of full policy rollouts. The default remains LeRobot and evaluation AMP settings have not changed.

The actual saved action processors also passed eight fixed-input cases across all four 25k checkpoints (absolute/relative, global/per-timestep normalization): queued inference with the original CPU-output postprocessor and direct chunks with the device postprocessor produced exactly identical physical action commands. `checkpoint-actions.json` records each checkpoint and error. Validation for this follow-up: four targeted GPU tests and nine CPU regressions passed; encoder-dependent regressions were deferred to the follow-up below.


### Batched pipeline validation after stopping the evaluation (2026-10-07)

The encoder-dependent evaluation/codec suite completed with 37 passing checks and two failures in the old closed-loop ACT action comparison. Those failures appeared after the second policy decision (maximum differences 4.91e-5 and 2.80e-6); the first chunks matched. The test compared independently drifting physics using a tolerance derived from only one reference repeat. It now checks chunk execution using shared later decision inputs and a tighter 1e-7 action tolerance, while retaining live initial observations. This isolates queue/normalization behavior; it does not declare independent full trajectories equivalent. The strict benchmark promotion gate remains unchanged.

All eight ACT combinations (absolute/relative, global/per-timestep statistics, and two image resolutions) passed the revised check. A new four-environment/eight-camera-stream test matched every decoded pixel against the reference at both 320×240 and 640×480, including 25-step decision boundaries, temporal padding and a codec reset. Reference and candidate encoders run serially to respect the eight-session limit. The targeted reruns passed nine checks plus the separate 640×480 case. Logs: `batched-validation.log`, `batched-targeted.log`, and `batched-640.log` under `eval-parity-isolation-20261007`.

The saved ACT checkpoints still specify 640×480 rendering and resize to 320×240 inside the policy processor. A bounded trained-policy pilot is recorded separately under `/home/stephen/data/vla/ocbench/eval-batched-pilot-20261007`; it does not resume the canceled 200-episode queue. Its partial-batch checks use five episodes at 125 steps with four environments; the full-horizon comparison uses four shared native random resets at 2,500 steps. Each case saves native/dataset metrics, resolved seeds, performance counters and one video in `eval_info.json`; `report.json` collects all cases. Timing includes setup and video finalization, is measured without other GPU jobs, and is a single pilot rather than a repeated throughput benchmark.

The pilot completed all six cases. Partial-batch runs returned exactly five requested episodes, excluded the three padded worlds, and wrote the selected video. Full-horizon results (same four random resets, 640×480 rendering, saved BF16 ACT settings, one video):

| Backend | Temporal frames | Wall time | Environment steps/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| LeRobot | 1 | 105.94 s | 94.4 | 1.00× |
| Chunked | 1 | 58.97 s | 169.6 | 1.80× |
| Chunked | 4 | 62.36 s | 160.4 | 1.70× |

All three full-horizon runs reported 0/4 native successes, no native failures, healthy transitions, and 2,500 steps per episode. Those matching outcomes do not establish general policy equivalence on this small unsuccessful suite. Temporal batching did not improve this pilot beyond chunk-aware execution; retain `render_batch_frames: 1` for this configuration. Compression/decoding occupied about 48 seconds of the 59-second chunked run, with overlapping stage timings. `comparison.json` preserves the counters. The `auto` backend remains LeRobot; no 200-episode evaluation was restarted.

Full video decoding also passed for all six pilot cases: 126 frames for each short rollout and 2,501 for each full-horizon rollout, including initial and terminal frames. All videos are 480×1280 camera pairs with contiguous 50 Hz timestamps. See `video-audit.json` and `eval-parity-isolation-20261007/batched-validation-summary.json`.

The chunked codec now skips RGB materialization between policy decisions when the batch has no selected video. It still renders, encodes and decodes every frame to preserve compression history; recorded batches retain every RGB frame. Skipping intervening GOPs and forcing IDRs was rejected: a decision P-frame differed by up to 22 channel levels. NVDEC now reconstructs YUV and uses the same FFmpeg RGB conversion as PyAV; ten codec tests passed, including exact requested-frame equality at both resolutions and decoder-buffer ownership.

The codec profiler under `/home/stephen/data/vla/ocbench/eval-gop-sparse-20261007` replays 101 uploaded camera pairs across four worlds at 640×480. Total time was 1.78 s for all-frame PyAV RGB, 1.65 s for selective PyAV RGB, and 2.08 s for selective NVDEC with reference RGB conversion. For selective PyAV, encoding took 0.69 s, decoding 0.70 s and RGB conversion 0.005 s. These are single microbenchmark samples; encoding/decoding remain the dominant work. PyAV stays the default.

A separate four-world, 250-step trained-policy pilot without videos completed in 18.67 s for LeRobot, 8.86 s for selective PyAV chunk execution and 9.09 s for selective NVDEC. These totals include setup and do not isolate the selective-conversion speedup. Results are in `eval-codec-pilot-20261007/report.json`; they do not establish full-horizon policy equivalence or restart the canceled evaluation queue.

Follow-up validation ran the pipeline, protocol, codec and benchmark-diagnostic suites together: 46 passed and one independent-physics state comparison failed (4.42e-6 difference against a 1e-6 tolerance). That comparison passed in isolation without changing implementation or tolerance; its intermittent failure remains unresolved, consistent with the earlier repeatability findings but not proof of their cause. The strengthened four-world rendering test also passed at both resolutions, checking exact decision images and drained queues after switching from recorded to unrecorded batches across resets. The targeted rerun passed all three cases. Logs: `eval-gop-sparse-20261007/full-validation.log` and `reset-selective-validation.log`. This is component-parity evidence, not a clean single-pass suite or full closed-loop equivalence claim; `auto` still selects LeRobot.

Independent camera codecs now run concurrently in the explicit chunked PyAV backend, using up to four workers without recording and eight for batches with selected videos, capped by the camera count. Each stream retains its encoder/decoder state and frame order; the frame worker joins all cameras before advancing the queue or releasing the renderer buffer, including on exceptions. The reference and experimental NVDEC paths stay serial. Three repetitions of the uploaded-frame codec probe measured median times of 1.46 s serial, 0.97 s with two workers, 0.70 s with four, and 0.62 s with eight. Every requested RGB value matched the serial reference in all twelve cases. This is a codec measurement, not a 2.35× end-to-end evaluation claim. `eval-gop-sparse-20261007/threaded-codec.json` contains the samples.

The integrated concurrent codec passed all 38 pipeline/codec tests in one run, plus a separate test proving that a camera failure waits for other buffer readers before propagating. A warmed, alternating-order comparison ran three repetitions per setting with four environments and a 500-step limit. Median evaluation time fell from 13.39 to 11.10 s without video and from 14.75 to 12.24 s with one video (about 21% higher throughput in both cases). Initialization is included; these are short dataset-state pilots, not the native 200-episode benchmark. All six videos decoded to 501 frames with contiguous 50 Hz timestamps. Reports: `eval-threaded-codec-pilot-20261007/{report,comparison,video-audit}.json`; test log: `eval-gop-sparse-20261007/threaded-validation.log`. Parallel codec activity increased simulation/action-processing wall times, so end-to-end worker-count tuning is separate from the isolated codec result.

The follow-up worker sweep completed three repetitions per setting, again with four worlds and 500-step limits. Median seconds for 2/4/8 workers were 11.36/10.80/11.34 without video and 12.75/12.05/11.84 with one video. This motivates the four-worker unrecorded/eight-worker recorded defaults above; the isolated codec optimum alone overestimates the useful concurrency for the full loop. The worker count is chosen when codecs reset between batches. Reports are under `eval-camera-workers-pilot-20261007`; all nine videos passed full decoding/timestamp checks. After selecting these defaults, both four-world resolution tests passed exact decision-image parity across the recorded-to-unrecorded reset transition, along with the worker-failure test (three passes in `eval-gop-sparse-20261007/adaptive-workers-validation.log`). Full independent-rollout equivalence remains unproven; the default backend and strict promotion gate are unchanged.

Action processing now applies the saved stateless device/unnormalization pipeline to a complete predicted chunk. Pipelines with custom converters, subclasses, additional steps or hooks retain per-step execution; environment action processing remains per-step. Physical commands matched queued reference inference exactly for eight archived-input cases across the four saved 25k checkpoints (absolute/relative, global/per-timestep normalization). Eight GPU ACT cases and nine CPU execution/processor cases passed, including per-step hook counts and partial chunks. Reports/logs are `eval-parity-isolation-20261007/chunk-postprocessing*`.

A three-repeat, alternating-order pilot isolated whole-chunk postprocessing: median time changed from 10.73 to 10.17 s without video and 11.94 to 11.87 s with one video. Its large reduction in the action-processing counter did not translate directly to wall time, because waiting shifted into simulation/compression. `eval-chunk-postprocessing-pilot-20261007` records those results. The subsequent time-major contiguous action buffer removes the simulator's per-step copy of strided chunk slices; its combined performance is measured separately.

The combined postprocessing/layout comparison used the same four-world, 500-step setup with three repetitions per setting. Median wall time fell from 10.86 to 10.62 s without recording (about 2% higher throughput) and 12.27 to 11.44 s with one video (about 7%). This is a modest measured gain, not the much larger speedup suggested by the action-processing counter alone. `eval-contiguous-actions-pilot-20261007` includes both evaluator source variants and the results; all twelve videos across these two action-processing pilots passed full decoding and 50 Hz timestamp checks. The final layout passed all 17 selected execution/ACT tests, including contiguous per-step buffers, hook semantics, partial chunks and both resolutions (`eval-parity-isolation-20261007/contiguous-actions-tests.log`). These bounded pilots do not replace full-horizon native-policy parity validation.

The next diagnostic, `eval-full-horizon-parity-20261007/run.py`, evaluates the 25k absolute and relative checkpoints over the full 2,500-step horizon. For each policy it compares reference, repeated reference and optimized execution on replay IDs 83000/83002/83003/83004 and four fresh native resets from root seed 2039. This is a separate 12-case diagnostic, not a restart of the canceled 200-episode queue. Every case records metrics, one video and aligned action/state/termination traces; tracing adds overhead to its timing. `report.json` records the live PID/current case and completed results; `summarize.py` generates metric differences separately from trace differences without automatically declaring parity or promoting the backend.

The first completed group (absolute policy, four replay states) matched native success and every compared audit outcome across reference/repeat/optimized execution: 1/4 native successes and 0/4 audited successes. The successful seed 83002 terminated at steps 1625/1623/1639, respectively. Wall times were 125.96/118.09/59.88 s. Reference repeats themselves diverged in actions after the first chunk; exact independent-trajectory parity still did not hold. This gives a positive task-outcome comparison and roughly 1.97× throughput versus the warm reference, not statistical equivalence from four states. Fresh-reset and relative-policy cases are tracked separately in the diagnostic report.

Trace diagnostics now report the earliest episode step across worlds, rather than the lowest seed's first divergence; three diagnostic tests passed. `eval-full-horizon-parity-20261007/compare_traces.py` recomputes this ordering from saved traces into `trace-errors-by-step.json` (the running evaluator had already imported the previous diagnostic implementation). In the absolute replay group, all first-chunk action values matched exactly. Reference-repeat qpos first exceeded 1e-6 at seed 83003, step 16, while the optimized comparison stayed below 1e-6 through the entire first chunk. Both comparisons first differed in actions at step 26. This isolates initial physics variation before policy feedback; it does not certify later independent rollouts as equivalent.

The absolute-policy fresh-reset group also completed: all three cases reported 0/4 native successes, no native failures, healthy transitions and 2,500 steps per episode. Native rewards/returns and task-efficiency metrics matched; wall duration intentionally differed. At seed 3734878228 the optimized run omitted `gripper_not_released` from the separate stable-stack failure reasons; both runs still failed stable-stack validity. Reference/repeat/optimized wall times were 106.99/108.36/52.24 s, about 2.07× faster than the repeat reference. The relative-policy groups remain separate evidence; matching four unsuccessful fresh scenes alone is not a general equivalence result.

All 12 full-horizon cases subsequently completed (48 rollouts over 16 policy/scene pairs). Native success flags matched reference/repeat/optimized execution on every pair. Both relative-policy groups had 0/4 successes and no compared metric/diagnostic differences; optimized replay/native wall times were 49.27/50.63 s versus 108.68/109.00 s for their reference repeats. Across all four groups, speedups were 1.97–2.21×. The absolute replay termination offsets and the one absolute fresh-scene stable-stack reason remain the observed metric differences. Matching these outcomes is limited evidence, particularly because only one policy/scene pair succeeded and none passed the separate audit.

All twelve full-horizon videos passed complete decoding, frame-count and contiguous 50 Hz timestamp checks (`eval-full-horizon-parity-20261007/video-audit.json`). A separate prototype at `eval-shared-trajectory-20261007/check.py` records exact reference render/observation state, pixel hashes and executed commands, then feeds that trajectory through the real optimized renderer, state packing, preprocessing and ACT chunk loop. Physics transitions and termination are supplied by the reference in this test; it isolates pipeline correctness rather than independent simulation equivalence. Its 27-step/four-world smoke passed six configurations: temporal batches 1/2/4 with all-frame or decision-only RGB. Every requested image, decision state and executed command matched exactly, including the partial final chunk. The 2,500-step version is recorded separately under `eval-shared-trajectory-20261007/full`.

The full shared-state check completed successfully for all six configurations. Its reference trajectory included a native success at step 1632. Each candidate checked 2,500 action steps across four worlds and 100 decision states. All-frame modes checked every pixel in 2,501 camera-pair batches; decision-only modes checked all 101 requested batches. No pixel, state or action differences occurred. This proves exact pipeline behavior on that captured full trajectory, including grasp/contact phases, independently of the live physics variation described above.

The reusable command is `ocbench-mjwarp verify-eval --checkpoint <pretrained_model> --dataset <dataset> --output <verification-output>`. It accepts the usual `--config` YAML plus CLI overrides, records `report.json` and `trajectory.npz`, and verifies one batch of 1–4 episodes. Defaults cover temporal batches 1/2/4 and both RGB materialization modes; `--max-steps 27` gives a short dataset-state check. `--protocol ocbench` uses fresh resets and requires the native horizon. `ocbench-mjwarp benchmark-eval` retains the separate strict independent-rollout/throughput sweep. Verification supplies physics transitions and termination from the reference and therefore does not label those as independent simulation parity.

The repository command passed a two-world, 27-step smoke across all six configurations, including GPU-resident replay state and YAML/CLI precedence (YAML horizon 1 overridden to 27). An injected first-candidate camera mismatch was rejected and persisted as a failed report with the failing case; no successful case was recorded. These artifacts are `eval-shared-trajectory-20261007/cli-smoke` and `injected-mismatch`. Verification records dependency versions and the active case; it does not promote the evaluator automatically.

A fused diagnostic/history kernel was tested and rejected as a production optimization (`eval-status-kernel-20261007`). It matched independent NumPy expectations for 1/4/64 worlds, invalid states, completed worlds and history wraparound; the combined pipeline/protocol suite passed 44 tests. Although isolated bookkeeping improved from approximately 0.281 to 0.067 seconds per 500 updates, three alternating four-world/500-step rollout comparisons showed no useful end-to-end gain: median baseline/candidate times were 10.27/10.39 seconds without video and 11.58/11.57 seconds with one video. Compared outcome fields matched, and all six recordings decoded 501 frames with continuous 50 Hz timestamps. The kernel and its test remain in the experiment artifacts; production diagnostic accumulation was restored to the pre-experiment implementation.

A subsequent boundary regression found a real contact-audit mismatch: float32 values `0.0010000000474974513` and `0.003000000026077032` were accepted by the device path's rounded thresholds but rejected by the reference's float64 peak accumulator. `DeviceEnvironment` now accumulates peak depths in float64 as well. The regression exercises both limits and their preceding float32 values, NaN and infinity through both environment implementations with controlled contact inputs. It failed before the fix and passed afterward, together with reset/frozen-world/history and both native-outcome tests (four tests total).

The corresponding three-repeat, four-world/500-step timing pilot is `eval-contact-thresholds-20261007`. Median old/corrected times were 10.58/10.39 seconds without video and 11.75/11.56 seconds with one video, showing no observed slowdown; the small timing advantage is not treated as a speedup claim. All six videos decoded 501 continuous 50 Hz frames. Task-success, audited-success, physics-validity, step and truncation fields matched across paired runs. One contact-validity flag differed at seed 83004: the corrected run measured peak depths of 0.003845/0.003845 m versus 0/0.000356 m in its paired baseline. Those actual contact differences, well away from the rounding boundary, keep this independent-rollout comparison separate from the exact controlled-input audit test.

The optimized temporal-render sweep (`eval-temporal-optimized-20261007/pilot`) completed 18 cases: three rotated repetitions of batches 1/2/4, four worlds, 500 steps, with zero or one recorded episode. Median total times were 10.15/11.09/11.34 s without video and 12.00/12.73/12.49 s with video. Excluding measured initialization, the corresponding medians were 7.20/7.12/7.32 s and 8.97/8.65/8.50 s. Larger batches reduced render calls but added render-model setup; the short-run totals do not justify changing the default from 1. All nine videos decoded 501 frames with continuous 50 Hz timestamps.

A separate codec prototype in that experiment groups a camera's temporal frames into one worker task and synchronizes its input stream once per batch, preserving each camera's encoding order and decision flushes. Eighteen isolated cases (three repetitions, batches 1/2/4, all-frame or decision-only RGB) matched the current codec's requested pixels exactly over 101 inputs and eight camera streams. Batch-1/batch-4 median codec times were 0.646/0.596 s for decision RGB and 0.711/0.598 s for all RGB: approximately 8%/19% higher component throughput. This prototype remains outside production code until full-rollout timing, reset/buffer-lifetime and failure-path validation establish that the gain survives integration.

The grouped-codec integration prototype was then measured in 18 short rollout cases (`eval-temporal-optimized-20261007/grouped-codec-pilot`). Median totals for baseline single-frame / baseline four-frame / grouped four-frame execution were 10.23/11.15/10.82 s without video and 11.69/12.61/12.44 s with video. Grouping improved the four-frame path slightly but did not beat the single-frame default. Nine recordings passed full frame/timestamp checks. The prototype also passed both four-world resolution/reset tests and all three compressed temporal-batch tests (five passes), plus an injected camera-error check requiring outstanding readers to finish before returning their borrowed buffer.

A follow-up native-protocol pilot used four fresh scenes, the full 2,500-step horizon and one recorded episode, with two reversed-order repetitions (`grouped-native-pilot`). Single-frame execution took 44.25/45.88 s; grouped four-frame execution took 47.22/46.73 s. Its isolated codec gain did not improve the complete pipeline even at the native horizon, so the prototype was not integrated and the single-frame default remains unchanged. This is a bounded performance pilot, not a restart of the canceled 200-episode evaluation.

Native metric readback was optimized separately (`eval-native-arrays-20261007`). Upstream `_get_arrays()` synchronizes the entire device and copies nine arrays separately. The chunked environment now copies those same floating-point fields together on the physics stream and supplies them to the unchanged CPU outcome/finalization functions, including upstream task arrays and the constraint-capacity check. The reference backend still calls upstream `_get_arrays()`. A controlled probe showed the original reader waiting approximately 0.172 s for unrelated GPU work; both stream-local and packed readers completed in under 0.001 s while that work remained pending. Packing reduced the median isolated cost of 300 native checks from 0.296 to 0.185 s.

Eight full-horizon, four-world cases compared the original and packed readers with reversed order, with/without recording. Median times were 39.42/38.10 s without video and 44.44/43.88 s with video (approximately 3.4%/1.3% higher throughput). One unrecorded pair was slower, so the small end-to-end gain should be read with the measured variation. Compared native outcomes matched, and all four recordings decoded 2,501 continuous 50 Hz frames. The implemented regression compares all input shapes/dtypes/values and complete native outputs for normal states, success, NaNs/infinities, workspace failure, constraint overflow and an extra task-specific array; it also rejects any device-wide Warp synchronization during the packed call.

The combined evaluation/protocol suite produced 42 passes and one failure in the existing independent-physics/history comparison: state error 4.42e-6 against tolerance 1e-6. That test disables native metrics and does not exercise the changed readback. Isolated runs using both the pre-change and current device implementations passed; this does not erase the recorded full-suite failure. The final packed-input/no-global-sync regression passed separately. Logs, before/after source, timing reports and video audit are retained in `eval-native-arrays-20261007`. Default-backend promotion remains pending the parity acceptance criterion; the canceled 200-episode evaluation has not restarted.


### Accepted parity criterion and default selection (2026-10-07)

The user accepted exact shared-input images/actions with independent rollout metrics assessed against reference variability. `auto` now selects chunked evaluation for CUDA open-loop ACT, including periodic evaluations; other policy/device configurations use LeRobot. Explicit `lerobot` remains available. The strict independent-trajectory benchmark is retained as a diagnostic, not a promotion gate. Single-frame rendering, PyAV decoding and four worlds remain the measured defaults; larger temporal batches and NVDEC did not improve end-to-end performance.

The stochastic history test was replaced with exact checks of reset state, frozen worlds, state packing, the full ordered 51-state ring across wraparound, and the history passed into the terminal stable-stack audit. This tests each simulation against its own physical states rather than requiring two independent simulations to repeat. Existing shared-input camera/action and native-metric regressions remain unchanged. The combined suite had 59 passes and three reference-only mock-policy failures caused by the changed `auto` selection; those tests now explicitly request `lerobot`. All eight targeted selection/protocol checks then passed, covering all 62 checks across the two runs. Ruff and scoped whitespace checks passed.

The actual default path completed five 27-step episodes (including reuse and a partial final batch), followed by four fresh native 2,500-step episodes with one recorded video. The native case took 46.38 seconds, or 215.6 environment steps/s, including initialization and video finalization. Native success/failure/health, returns and final rewards matched the earlier pilots: no task successes, all healthy, all reaching the horizon. One stable-stack reason (`gripper_not_released`) varied in earlier reference and optimized runs; the final stack remained invalid throughout. This supports the selected criterion on the tested scenes, not statistical equivalence across tasks. The broader full-horizon comparison above remains limited to 16 policy/scene pairs with one successful pair.

Both new videos decoded completely: 28 and 2,501 frames, contiguous 50 Hz timestamps, and 1280×480 paired views. Reports, logs, reproduction script and video audit are in `/home/stephen/data/vla/ocbench/eval-auto-validation-20261007`. All diagnostic jobs completed; the canceled 200-episode queue remains stopped.


### Simulator fork migration (2026-10-08)

Simulator extensions moved to [StephenWelch/ocbench, branch `vla-integration`](https://github.com/StephenWelch/ocbench/tree/vla-integration), initially at commit `213476aa8461c62dbeb62656d34743dedb853eb9`, based on upstream `e2cd2f72110b66bd65afab1b855d81ebc73aeacc`. The local fork checkout is `/home/stephen/code/ocbench`. That migration pinned the published commit and switched `/mnt/e/vla-ogbench/venv` to a regular Git installation. The rendering migration below supersedes that pin.

The fork replaces the instance-level physics patch with graph-aware callbacks, integrates the existing absolute-target kernels into the GPU joint-action API, and owns packed native readback and transition finalization. Ordinary stepping and external GPU loops share native outcome checks. Chamber/switch retain their task-specific button/lock sequence. The adapter retains contact-audit policy, observation packing, rendering/codecs, datasets and training/evaluation orchestration. No task/action/camera contracts or datasets were migrated.

Validation passed 55 adapter/provenance checks, seven fork GPU checks and four installation/contract checks. One contact-test double was updated for the new action-mode arguments and initialized through the public control API; its exact audit-boundary check passed on rerun. All six shared-state configurations passed four worlds and 2,500 action steps with exact images, decision states and commands. The reference again succeeded on seed 83002, at step 1631; this does not establish deterministic independent trajectories. A clean install fetched the fork from GitHub, included its model assets and recorded the resolved commit without editable-checkout metadata. Lock consistency and scoped lint/whitespace checks passed.

The packaged GitHub install also completed five 27-step episodes, including reset/reuse and a partial final batch, followed by four fresh native 2,500-step episodes. The full-horizon case took 46.11 seconds (216.9 environment steps/s), versus 46.38 seconds in the pre-migration default-path check. Native success/failure/health, returns and final rewards matched the earlier pilots. All four were healthy horizon completions without task success; the previously observed variation in one stable-stack failure reason remained. Both recorded videos decoded fully with 28/2,501 frames and contiguous 50 Hz timestamps. No meaningful performance regression was observed in this bounded check.

Reproduction scripts, test logs, shared-state traces and install provenance are under `/home/stephen/data/vla/ocbench/fork-migration-20261008`. The monorepo remains uncommitted; only the separate fork branch was committed and pushed. Training and the canceled 200-episode queue were not restarted.


### Rendering fork migration (2026-10-08)

GPU rendering now lives in `ocbench.mjwarp.rendering` at fork commit [`19bfa2a`](https://github.com/StephenWelch/ocbench/commit/19bfa2ac4970b2010eabf73ac11ba02e8a04d686). The project dependency and lockfile pin this revision; the simulator environment uses its regular Git installation. Native OCBench rendering methods, camera profiles, CLI commands and batching defaults are unchanged. The adapter no longer carries a duplicate renderer or recorded-state GPU replay implementation.

The fork exposes `BatchRenderer`, `TemporalRenderer` and `TrajectoryRenderer`. Live snapshots preserve cached transforms and per-world appearance; recorded-state replay computes kinematics. Owned slots and completion events support asynchronous consumers, partial batches and unequal trajectory lengths. The adapter retains codecs, scheduling, statistics, videos, dataset field mapping and compatibility enforcement. Worker failures drain pending GPU reads before releasing slots. CUDA graph capture enters the producer stream before capture starts, including when the caller supplies a nondefault stream.

Targeted tests passed for rendering, evaluation, codecs, buffer ownership, worker failures, export restart/alignment and camera/action contracts. Old-versus-new pixels and rendering profiles matched exactly at 640×480 and 320×240. All six full shared-state configurations passed four worlds and 2,500 action steps: temporal batches 1/2/4, both all-frame and decision-only RGB. This verifies exact pixels, decision states and commands on shared inputs, not deterministic independent physics. The reference reached native task success on seed 83002 at step 1616 but failed the contact audit; it had no audited successes.

A four-episode export retained all 6,006 frames, with 12,012 decoded camera frames and timestamps exactly matching the previous implementation. Export time was 17.16 s versus 18.06 s before; render time was 10.35 s versus 10.47 s. These are single-run measurements showing comparable throughput, not evidence of a speedup. Episode metadata, action/encoding profiles and image provenance were unchanged.

The regular installed package passed a five-episode partial-batch check and four fresh native 2,500-step episodes with one video. Native evaluation took 44.94 s (222.5 environment steps/s), versus 46.11 s previously. All four remained healthy and ended at the horizon with no successes; one stable-stack diagnostic gained a gripper-release failure, consistent with the independent-physics limitation above. Videos contained 28 and 2,501 frames respectively with contiguous 50 Hz timestamps. A CPU-encoded export and standalone replay also passed, each retaining 371 frames per camera with contiguous timestamps. The installed rendering module matches the published source; online/offline lock checks and scoped lint/whitespace checks passed.

Reproduction scripts, baseline pixels, decoded-video hashes, test logs and evaluation reports are under `/home/stephen/data/vla/ocbench/render-fork-20261008`. Only the separate fork was committed and pushed; monorepo integration changes remain local. Training, production export and the canceled 200-episode evaluation were not restarted.
