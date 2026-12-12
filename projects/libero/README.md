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

### SmolVLA speed

SmolVLA freezes its SigLIP vision encoder, which uses approximately 73% of the training FLOPs. Two opt-in patches remove most of it:

- `vla_libero.smolvla_cameras.install()` leaves out cameras that attention masks out, such as the `smolvla_base` placeholder camera. The output does not change.
- `vla-libero-vision-cache` encodes each dataset frame once, for approximately 67 GB on the full LIBERO dataset. `vla_libero.vision_cache.install(cache, rename_map)` then makes training read those features. The cache refuses a policy whose vision weights differ, and it cannot apply image augmentation.

```bash
vla-libero-vision-cache --dataset-root "$DATASET" --dataset-repo-id local/libero-subtasks \
  --policy lerobot/smolvla_base --output "$LIBERO_DATA_ROOT/cache/vision-features"
```

`vla_libero.smolvla_kernels` has opt-in SDPA attention and a compiled vision tower.
