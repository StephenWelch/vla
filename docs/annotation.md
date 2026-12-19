# Subtask and reasoning annotation

`vla_tools.annotate` labels LeRobot v3 episodes with subtask segments and
randomized reasoning traces from a vision-language model (Gemini, Claude or
OpenAI GPT-6 Astra and its smaller siblings), then writes them into the
dataset's native LeRobot 0.7 language columns. Stage 1 segments each episode
from its whole video. Stage 2 writes several reasoning traces per decision
point from only the frames the policy will see there. It reads any v3 dataset with
video features; the subtask list for each task is defined in code or YAML and
inserted into the prompt.

```bash
uv pip install "google-genai>=1.50,<4"   # in the LIBERO or OCBench environment (LeRobot 0.7.1)
export GEMINI_API_KEY=...
vla-annotate-cost --dataset $DATA --subtasks configs/annotation/libero-goal-subtasks.yaml
vla-annotate --config configs/annotation/gemini-flash.yaml --dataset $DATA --annotations $DATA-annotations --limit 5
vla-annotate-cost --dataset $DATA --subtasks configs/annotation/libero-goal-subtasks.yaml --calibrate $DATA-annotations
vla-annotate --config configs/annotation/gemini-flash.yaml --dataset $DATA --annotations $DATA-annotations --max-cost-usd 20
vla-annotate-reason --config configs/annotation/gemini-reason.yaml --dataset $DATA --annotations $DATA-annotations --limit 5
vla-annotate-write --dataset $DATA --annotations $DATA-annotations --output $DATA-annotated
```

`--dry-run` builds every clip and prompt and writes request previews without
calling the model. Runs resume: finished episodes are skipped, and a failed
episode's billed usage and last response are kept in `failed_episode_*.json`
for a rerun. A run refuses to start when its estimate exceeds
`--max-cost-usd` (default $5) and stops submitting once measured spend reaches it.

## Providers

`--model` picks the provider; any model in `vla_tools/annotate/pricing.py`
works for both stages. Prompts, frames, schemas, retries, budgets and output
files are the same for every provider.

| Provider | Models | SDK and key | Input | Notes |
| --- | --- | --- | --- | --- |
| Gemini | `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview`, ... | `google-genai`, `GEMINI_API_KEY` | mp4 video or still frames | Only provider with `--mode video`; honours `--temperature` and seeds. |
| Claude | `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-2` | `anthropic`, `ANTHROPIC_API_KEY` (or `ant auth login`) | still frames | JSON structured outputs; `--thinking-level` sets `output_config.effort`. |
| OpenAI | `gpt-6.2-astra`, `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna` | `openai`, `OPENAI_API_KEY` | still frames | Responses API with strict JSON schema, `store=False`; `--thinking-level` sets `reasoning.effort`, `--media-resolution low` sends `detail: low`. |

`--thinking-level` accepts `none`, `minimal`, `low`, `medium`, `high`, `xhigh`
or `max`, and each provider runs its nearest supported level at or above it
(Claude and Astra have no `minimal`, so it runs as `low`). Claude and the
OpenAI reasoning models take no temperature or seed, so traces vary through
the random style cards alone. Their strict schema modes drop numeric and
item-count limits; the parsers check those after the response. A refusal is
recorded as a failed request, not retried. Rate limits, timeouts and server
errors (including Anthropic's 529 overloaded) are retried with backoff. Stage 1
in frames mode fails an episode before sending if it needs more images than
the model accepts per request (600 for Claude, 1,500 for OpenAI); lower
`--sample-fps` for long episodes. Gemini 3.1 Pro has no `minimal` level and
runs `low`.

```bash
uv pip install anthropic   # or: openai
vla-annotate --config configs/annotation/claude-segment.yaml --dataset $DATA --annotations $DATA-annotations --limit 5
vla-annotate-reason --config configs/annotation/astra-reason.yaml --dataset $DATA --annotations $DATA-annotations --limit 5
```

Stage 1 and stage 2 can use different providers. Stage 2's records keep the
model that wrote them, and `vla-annotate-write` stores it in the summary.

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

## Decision-point reasoning

`vla-annotate-reason` reads the stage-1 segments and visits decision points:
each segment start plus every `--decision-every-s` (default 1 s) inside a
segment. At each point the model receives exactly the policy's observation
window: `--history-frames` (default 6) frames `--history-stride-s` apart
(default 1 s, as in MEM pre-training) from `--history-cameras`, and the
current frame from the other `--cameras`. Frames are decoded at the timestamps
LeRobot loads, and indices before the episode start repeat frame 0, as
LeRobot pads negative `delta_timestamps`. A test checks the decoded frames
against `LeRobotDataset`. Each image is labelled with its offset (`-2.0s`,
`now`).

The request names the next subtask from stage 1 and asks for a progress
`memory`, `--traces` (default 4) reasoning traces in randomized styles that
end by choosing that subtask, and whether the frames alone make it the clear
next step (`inferable`: yes, partly or no, plus the subtask the frames
suggest). The last two flag points where the window is too short, which is
where long-term memory is needed. Instructions and style cards come first and
stay fixed within an episode, so Gemini and OpenAI automatic prefix caching can apply (Claude requests set no cache breakpoint yet).

Results go to `<annotations>/reasoning/episode_*.json`, one request per
point. Reruns request only missing or failed points; the budget and dry-run
behave as in stage 1.

## Importing existing reasoning

`vla-annotate-import` turns a dataset that already has per-frame reasoning
into stage-1 records at no API cost. [Fitz135/libero_cot](https://huggingface.co/datasets/Fitz135/libero_cot)
(Apache-2.0) covers the same 1,693 LIBERO episodes: its `reasoning` column holds
PaliGemma/Gemma token ids for one `<think>` trace per gripper-phase step,
ending in an imperative subtask or `finish`.

```bash
hf download Fitz135/libero_cot --repo-type dataset --local-dir $COT
# tokenizer/tokenizer.model from github.com/google/gemma_pytorch
vla-annotate-import --source $COT --dataset $DATA --annotations $DATA-annotations \
  --tokenizer tokenizer.model --source-name Fitz135/libero_cot
vla-annotate-write --dataset $DATA --annotations $DATA-annotations --output $DATA-annotated --no-decision-points
```

Each trace's subtask is its last sentence (`finish` becomes `--finish-text`).
libero_cot rewords its trace at nearly every frame, so the importer smooths
them into phases: consecutive subtasks with the same verb class (pick, place,
move, open, ...) and overlapping objects join one segment, and segments shorter
than `--min-seconds` (1 s) join their closer neighbour, except a final
`finish`. A segment's subtask is its most frequent wording and its reasoning is
up to `--traces` (4) of its most frequent traces, style `source`.
`--no-smooth` starts a segment at every change of trace text instead. Subtask lists are taken from the traces, not from a
subtask YAML. Episodes pair by index when task and length agree, otherwise by
task, length and first action; an ambiguous match is left unmatched (`--match`). Existing records are kept unless
`--overwrite`. `vla-annotate-reason` can add window-grounded traces on top.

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

With stage-2 results present, reasoning rows come from the decision points
instead of segment starts: one seeded random trace per point, persistent until
the next point, plus a `memory` row at each point. Every trace also goes to
`meta/vla_reasoning.parquet` with its point, subtask, memory, `inferable` flag
and the frame indices the annotator saw. `vla_tools.annotate.targets.ReasoningTargets`
returns the active point for any frame and samples one of its traces, so
training sees every phrasing; `min_inferable` drops weak points.
`meta/vla_annotations.json` records the window; set the policy's
`image_observation_delta_indices` to its `delta_indices`.

`--task-suffix` also rewrites `task_index` to `"<task>. Subtask: <subtask>"`,
the prompt format of the LIBERO SmolVLA subtask runs. Episode metadata keeps
the original task strings. The writer copies `data` and `meta` to `--output`
and symlinks `videos`; `--in-place` rewrites the source.

## Cost

`vla-annotate-cost` prices every model in the table by default (`--models` to
pick). It counts media tokens with each provider's rules: Gemini bills a fixed
count per frame (70 per video frame at low or medium resolution, 280 at high;
280 per still image at low), Claude bills `ceil(w/28) * ceil(h/28)` per image,
and OpenAI GPT-6 models bill `ceil(w/32) * ceil(h/32) * 1.2` (fit within 512 px
at `detail: low`). Pixel-billed sizes come from the dataset's `meta/info.json`
after the `--height` resize, or `--aspect` without a dataset. Models without
video input are priced in frames mode. It measures the real prompt text, and assumes output and thinking
tokens (`--tokens-per-trace`, `--thinking-tokens`). After a small paid sample,
`--calibrate` scales both to measured usage, for the sampled model only; the
report names which rows are calibrated. Prices live in
`vla_tools/annotate/pricing.py` with effective dates; `--date` prices a future
run. Gemini 3.8 and 3.6 Flash double on 2027-01-01. Prices were checked on
2026-12-18 against the [Gemini](https://ai.google.dev/gemini-api/docs/pricing),
[Claude](https://platform.claude.com/docs/en/about-claude/pricing) and
[OpenAI](https://developers.openai.com/api/docs/pricing) pricing pages; check
them before a large run.

Estimates for the 1,693-episode LeRobot LIBERO dataset (16.2 s mean, one
camera, three subtasks, 4 fps video, two traces, low thinking), uncalibrated:

| Model | Standard | Batch API rate |
| --- | --- | --- |
| `gemini-3.8-flash` | $13.53 | $6.76 |
| `gemini-3.5-flash-lite` | $7.14 | $3.57 |
| `gemini-3.1-pro-preview` | $39.52 | $19.76 |

Stage 2 is the larger cost because it makes one request per decision point.
For the same dataset, with six 1 s history frames from one camera and four traces:

| Settings | `gemini-3.8-flash` | `gemini-3.5-flash-lite` |
| --- | --- | --- |
| Point every 1 s, low thinking | $158 | $89 |
| Point every 1 s, minimal thinking | $100 | $50 |
| Point every 2 s, minimal thinking | $55 | $28 |
| Segment starts only, minimal thinking | $17 | $8 |

Across providers, for stage 2 with the same window (256 x 256 LIBERO frames,
one camera, four traces, `--thinking-level minimal`, standard rate, uncalibrated):

| Model | Point every 1 s | Point every 2 s |
| --- | --- | --- |
| `claude-haiku-5-5` | $18 | $10 |
| `gpt-6-luna` | $17 | $10 |
| `gemini-3.5-flash-lite` | $50 | $28 |
| `gemini-3.8-flash` | $100 | $55 |
| `claude-sonnet-5-5` | $356 | $198 |
| `gpt-6.2-sol` | $347 | $193 |
| `claude-opus-5-5` | $712 | $395 |
| `gpt-6.2-astra` | $1,390 | $772 |

Claude and Astra have no minimal level, so these rows assume low effort (about
512 thinking tokens per request), which is most of their output cost.
Calibrate on a 5-episode sample before trusting any row.

For Gemini, images are about two thirds of the input tokens. A second camera adds about 40%; `frames` mode roughly doubles to triples the
total. `vla-annotate` sends standard requests; the batch column is for
comparison.
