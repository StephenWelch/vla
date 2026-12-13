# Gemini subtask and reasoning annotation

`vla_tools.annotate` labels LeRobot v3 episodes with subtask segments and
randomized reasoning traces from a Gemini model, then writes them into the
dataset's native LeRobot 0.7 language columns. It reads any v3 dataset with
video features; the subtask list for each task is defined in code or YAML and
inserted into the prompt.

```bash
uv pip install "google-genai>=1.50,<4"   # in the LIBERO or OCBench environment (LeRobot 0.7.1)
export GEMINI_API_KEY=...
vla-annotate-cost --dataset $DATA --subtasks configs/annotation/libero-goal-subtasks.yaml
vla-annotate --config configs/annotation/gemini-flash.yaml --dataset $DATA --annotations $DATA-annotations --limit 5
vla-annotate-cost --dataset $DATA --subtasks configs/annotation/libero-goal-subtasks.yaml --calibrate $DATA-annotations
vla-annotate --config configs/annotation/gemini-flash.yaml --dataset $DATA --annotations $DATA-annotations --max-cost-usd 20
vla-annotate-write --dataset $DATA --annotations $DATA-annotations --output $DATA-annotated
```

`--dry-run` builds every clip and prompt and writes request previews without
calling Gemini. Runs resume: finished episodes are skipped, and a failed
episode's billed usage and last response are kept in `failed_episode_*.json`
for a rerun. A run refuses to start when its estimate exceeds
`--max-cost-usd` (default $5) and stops submitting once measured spend reaches it.

## Subtask lists

`--subtasks` takes a YAML/JSON mapping from task text to subtask strings, or
`module:attribute` naming such a mapping or a callable `task -> list[str]`
(for example the LIBERO gripper-phase plans, `vla_libero.subtasks:plan_for`).
Matching ignores case, underscores and repeated spaces; a `"*"` key covers
unlisted tasks. Every selected episode is checked before the first request.

## Requests

Each episode is one request. In `video` mode (default) each camera's span is
cut from the shared v3 mp4, resampled to `--sample-fps` (default 4) and
downscaled to `--height` (default 256), then sent inline with matching
`VideoMetadata.fps`. `frames` mode sends labelled JPEG frames instead; it gives
the model explicit times but costs about four times as many media tokens at low
resolution. Boundary precision is one sample interval.

The response is constrained by a JSON schema: segments with a subtask number,
start and end seconds, and `--traces` reasoning traces each. Segments are
snapped to frames, sorted, made contiguous from the first to the last frame,
and repeated adjacent subtasks are merged. Retries such as a second grasp stay
separate segments.

Reasoning traces describe what is visible at the start of a segment and end
with the decision to do that subtask. Each episode draws `--style-cards`
random style cards (voice, focus, length and format), seeded by `--seed` and
episode index, and every trace is assigned a card, so phrasing varies across
traces and episodes. One trace per segment is chosen at random for the
dataset; all traces stay in the annotation JSON.

## Dataset output

`vla-annotate-write` uses LeRobot's staging, validator and
`LanguageColumnsWriter`, so the result matches `lerobot-annotate`. Each
frame's `language_persistent` holds a `plan` row (the numbered subtasks) at
the first frame, plus a `subtask` row and a `reasoning` row at each segment
start. `reasoning` is a project style registered through LeRobot's
`EXTENDED_STYLES` hook; call
`vla_tools.annotate.styles.register_reasoning_style()` before rendering it and
bind it in a recipe as `reasoning: "active_at(t, style=reasoning)"`.
`--reasoning-style memory` stores traces under a core style instead.

`--task-suffix` also rewrites `task_index` to `"<task>. Subtask: <subtask>"`,
the prompt format of the LIBERO SmolVLA subtask runs. Episode metadata keeps
the original task strings. The writer copies `data` and `meta` to `--output`
and symlinks `videos`; `--in-place` rewrites the source.

## Cost

`vla-annotate-cost` counts media tokens from Google's per-frame rates (70
tokens per video frame at low or medium resolution, 280 at high; 280 per still
image at low), measures the real prompt text, and assumes output and thinking
tokens (`--tokens-per-trace`, `--thinking-tokens`). After a small paid sample,
`--calibrate` scales both to measured usage. Prices live in
`vla_tools/annotate/pricing.py` with effective dates; `--date` prices a future
run. Gemini 3.8 and 3.6 Flash double on 2027-01-01. Check the
[pricing page](https://ai.google.dev/gemini-api/docs/pricing) before a large run.

Estimates for the 1,693-episode LeRobot LIBERO dataset (16.2 s mean, one
camera, three subtasks, 4 fps video, two traces, low thinking), uncalibrated:

| Model | Standard | Batch API rate |
| --- | --- | --- |
| `gemini-3.8-flash` | $13.53 | $6.76 |
| `gemini-3.5-flash-lite` | $7.14 | $3.57 |
| `gemini-3.1-pro-preview` | $39.52 | $19.76 |

A second camera adds about 40%; `frames` mode roughly doubles to triples the
total. `vla-annotate` sends standard requests; the batch column is for
comparison.
