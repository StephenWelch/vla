## LIBERO

Single-task ACT training through LeRobot 0.7.1, with episode-level train/validation splits, training-only normalization, periodic loss/evaluation, and W&B logging. Held-out evaluation matches entire action sequences to source HDF5 demonstrations, verifies the initial observations, and restores the matched simulator states.

From the repository root in WSL:

```bash
export LIBERO_DATA_ROOT="$HOME/vla-libero"
bash projects/libero/scripts/setup-wsl.sh
source ~/envs/libero/bin/activate
python scripts/download-libero.py "$LIBERO_DATA_ROOT"
MUJOCO_GL=egl vla-libero-train --config configs/libero/libero-drawer-act.yaml
MUJOCO_GL=egl vla-libero-eval-validation --experiment outputs/libero-drawer-act.experiment.json
```

The downloader fetches the simulator assets and the optional LIBERO SmolVLA checkpoint. ACT trains from scratch. Set `--assets` to the downloaded `libero-assets` directory; the default recipe uses `LIBERO_DATA_ROOT`. `--dry-run` prepares and validates the training configuration without training.

The CLI accepts YAML through `--config`, with explicit flags taking precedence. Store machine-specific overrides in ignored `configs/local/`. Run output includes the resolved dataset revision, episode IDs, training configuration, metrics and checkpoint paths. Keep these outputs and downloaded data outside Git.

This environment pins `hf-libero` 0.1.6 and MuJoCo 3.3.7, which LIBERO requires to preserve its reset states. It must remain separate from OCBench's MuJoCo 3.14 environment. `LIBERO_ENVIRONMENT` overrides the default `~/envs/libero` location. See the [ACT experiment report](../../docs/libero-act.md) for the drawer task, recorded results and held-out evaluation protocol.

## Reward modeling

Train single-stage SARM on the same drawer-task episode split:

```bash
python -m vla_libero.train_sarm --config configs/libero/libero-drawer-sarm.yaml
```

The run caches frozen CLIP features, trains the native LeRobot reward model, and reloads its checkpoint to score every held-out frame. Outputs include training statistics, progress plots and validation metrics. No simulator assets or subtask annotations are needed. See [SARM training](../../docs/libero-sarm.md) for configuration and interpretation.

For successful and failed policy executions, see [rollout collection](../../docs/libero-rollouts.md). The collector records paired clean, paused and noisy ACT episodes with both cameras, robot state, and simulator-derived drawer progress, preserving the demonstration reset split.

Train with outcome-balanced sampling and physical labels using the [generated-rollout SARM recipe](../../docs/libero-sarm-physical.md). It uses causal observations and separate validation/test reset states.
