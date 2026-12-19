## LIBERO

Single-task ACT training through LeRobot 0.7.1, with episode-level train/validation splits, training-only normalization, periodic loss/evaluation, and W&B logging. Held-out evaluation matches entire action sequences to source HDF5 demonstrations, verifies the initial observations, and restores the matched simulator states.

From the repository root in WSL:

```bash
export LIBERO_DATA_ROOT="$HOME/vla-libero"
bash projects/libero/scripts/setup-wsl.sh
source ~/envs/libero/bin/activate
python projects/libero/scripts/download-libero.py "$LIBERO_DATA_ROOT"
MUJOCO_GL=egl vla-libero-train --config configs/libero/libero-drawer-act.yaml
MUJOCO_GL=egl vla-libero-eval-validation --experiment outputs/libero-drawer-act.experiment.json
```

The downloader fetches the simulator assets and the optional LIBERO SmolVLA checkpoint. ACT trains from scratch. Set `--assets` to the downloaded `libero-assets` directory; the default recipe uses `LIBERO_DATA_ROOT`. `--dry-run` prepares and validates the training configuration without training.

The CLI accepts YAML through `--config`, with explicit flags taking precedence. Store machine-specific overrides in ignored `configs/local/`. Run output includes the resolved dataset revision, episode IDs, training configuration, metrics and checkpoint paths. Keep these outputs and downloaded data outside Git.

This environment pins `hf-libero` 0.1.6 and MuJoCo 3.3.7, which LIBERO requires to preserve its reset states. It must remain separate from OCBench's MuJoCo 3.14 environment. `LIBERO_ENVIRONMENT` overrides the default `~/envs/libero` location. See the [ACT experiment report](../../docs/reports/libero-act.md) for the drawer task, recorded results and held-out evaluation protocol.

The reasoning SmolVLA (`vla-libero-train-reasoning`) runs LeRobot's LIBERO eval every `rollout_eval_freq` steps on a named split from `vla_libero/sim_eval.py`: `probe` in training, `checkpoint` and `benchmark-*` shards for saved checkpoints, each sized so its worst case stays under a 15-minute job. A preset fixes the tasks, episode count, env count cap and 256-pixel images. The `lerobot_policy_reasoning_smolvla` plugin gives `lerobot-eval` the same code path, so `lerobot-eval --policy.path=<run>/checkpoints/<step>/pretrained_model --env.type=libero --env.task=split:checkpoint` matches the in-loop eval. `vla-libero-eval-checkpoints --run <run>` does that for every checkpoint without results, writing to `<run>/eval/<preset>/step_<N>/` and logging into the training's W&B run (`--text false` runs the no-text ablation, `--log-only` logs results kept while a run trained without W&B shared mode).
