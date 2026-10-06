# Time-to-success comparison

Two causal SARM models predict the same finite-budget score: `exp(-remaining_seconds / 5)` if the rollout succeeds before its 300-action deadline, otherwise zero. This is a policy-dependent expected discounted success score, not physical drawer displacement or an estimate of eventual success with unlimited time. Timeouts are observed terminal outcomes for this objective; they are not treated as uncensored success times. An unlimited-horizon experiment would instead require censoring-aware learning.

- Direct: sigmoid scalar head trained with score MSE.
- Distributional: categorical head over 301 remaining-time values (0–15 seconds at 20 Hz), plus timeout, trained with cross entropy. The score is its expected discounted return; timeout contributes zero. Success times beyond the remaining episode budget are masked.

Both use the same frozen CLIP features, newly initialized SARM backbone, causal nine-frame windows, training-only state normalization, seed, sampled frames, batch size 16, learning rate 5e-5, and 5,000 updates. A spare state channel exposes the remaining episode budget at each history frame, never realized duration or outcome. Each batch samples episodes uniformly, then frames uniformly. This retains the training outcome prevalence instead of applying uncorrected 50/50 balancing. Both checkpoints are selected by validation episode-macro score MSE.

The 129 collected rollouts retain the physical-model split: 102 training episodes, 12 validation episodes, and 15 test episodes from five reset states. These test resets were already reviewed in earlier experiments; this is an exploratory fixed held-out comparison. All variants of a reset remain in the same split.

Run each mode with the existing audited feature cache:

```bash
python -m vla_libero.train_sarm_tts \
  --source /home/stephen/vla-sarm/runs/libero-drawer-sarm-physical-20261006/experiment.json \
  --output /home/stephen/vla-sarm/runs/libero-drawer-tts-direct-20261006 \
  --mode direct --wandb
```

Repeat with a fresh output directory and `--mode distributional`. Checkpoints are custom `TTSModel` state dictionaries in `best.pt`, with state normalization and head mode; they are not native LeRobot reward checkpoints. Load into `TTSModel` with the same single-stage SARM configuration and frame gap 10.

```bash
python -m vla_libero.visualize_sarm_tts \
  --direct /home/stephen/vla-sarm/runs/libero-drawer-tts-direct-20261006 \
  --distributional /home/stephen/vla-sarm/runs/libero-drawer-tts-distributional-20261006 \
  --output /home/stephen/vla-sarm/runs/libero-drawer-tts-comparison-20261006
```

The comparison includes learning curves, score error versus episode length, all 15 episode traces, and two-camera videos with both predictions and the observed return. The bootstrap resamples reset states, preserving paired interventions; with only five test resets its interval is descriptive. MAE against realized returns includes policy/intervention randomness and is not by itself a calibration test for the predicted distribution.

## Results

Both runs completed 5,000 updates. Validation MSE selected update 3,500 for direct prediction and 2,500 for distributional prediction. Held-out episode-macro errors:

| Group | Episodes | Direct MAE | Distributional MAE |
| --- | ---: | ---: | ---: |
| All | 15 | 0.07693 | 0.07916 |
| Success | 11 | 0.07252 | 0.06712 |
| Timeout | 4 | 0.08905 | 0.11227 |
| Duration ≤7.5 s | 5 | 0.05201 | 0.04182 |
| Duration >7.5–12 s | 6 | 0.08962 | 0.08821 |
| Duration >12 s | 4 | 0.08905 | 0.11227 |

Overall MSE was 0.01911 (direct) versus 0.02231 (distributional). Distributional prediction helped successful episodes but hurt timeouts; this single-seed, five-reset comparison does not establish a general advantage. Length and outcome are confounded here: all episodes longer than 12 seconds are timeouts. Scores use a different target from the physical-opening experiment and cannot be compared directly with its MAE.

The paired distributional-minus-direct MAE difference was +0.00223, with a descriptive reset-cluster bootstrap 95% interval of [-0.00485, 0.00896]. Both models still struggle on noisy rollouts. The direct model remains the simpler baseline; this experiment does not demonstrate a distributional advantage.

W&B: [direct](https://wandb.ai/rlgoats/vla-libero/runs/yywal9rb), [distributional](https://wandb.ai/rlgoats/vla-libero/runs/0g34iqcw). Run directories are shown above; comparison artifacts are in `/home/stephen/vla-sarm/runs/libero-drawer-tts-comparison-20261006`.
