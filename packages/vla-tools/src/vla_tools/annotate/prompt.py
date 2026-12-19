"""Prompt, randomized reasoning styles and response schema for one episode."""

from __future__ import annotations

import random
from dataclasses import dataclass

VOICES = (
    "first person, as the robot thinking to itself ('I see...', 'I need to...')",
    "third person, describing the robot ('The robot has...', 'It should...')",
    "an impersonal planner ('Gripper is empty. Next: ...')",
    "terse telegraphic notes with no full sentences",
    "a short self-questioning monologue ('Is the drawer open? Yes, so...')",
)
FOCUSES = (
    "the current scene state: where the relevant objects and the gripper are",
    "progress so far: what has already been accomplished",
    "why the upcoming subtask is the right next step",
    "a concrete visual cue that confirms the previous step finished",
    "what could go wrong in the upcoming subtask and what to watch for",
    "the spatial relation between the gripper and the target object",
)
LENGTHS = ("under 12 words", "12 to 25 words", "25 to 40 words", "40 to 60 words")
FORMATS = (
    "plain prose",
    "'Observation: ... Plan: ...'",
    "'Seen: ... Done: ... Next: ...'",
    "a single line joined with semicolons",
)


@dataclass(frozen=True)
class StyleCard:
    id: str
    voice: str
    focus: str
    length: str
    format: str

    def describe(self) -> str:
        return f"{self.id}: voice {self.voice}; focus on {self.focus}; length {self.length}; format {self.format}."


def style_cards(seed: int, episode: int, count: int) -> list[StyleCard]:
    """Draw ``count`` style cards; the draw depends only on seed and episode."""
    rng = random.Random(f"{seed}:{episode}")
    return [
        StyleCard(
            f"S{index + 1}",
            rng.choice(VOICES),
            rng.choice(FOCUSES),
            rng.choice(LENGTHS),
            rng.choice(FORMATS),
        )
        for index in range(count)
    ]


def max_segments(subtasks: tuple[str, ...], extra: int) -> int:
    return len(subtasks) + extra


def response_schema(subtask_count: int, traces: int, card_ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subtask": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": subtask_count,
                        },
                        "start_s": {"type": "number", "minimum": 0},
                        "end_s": {"type": "number", "minimum": 0},
                        "reasoning": {
                            "type": "array",
                            "minItems": traces,
                            "maxItems": traces,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "style": {"type": "string", "enum": card_ids},
                                    "text": {"type": "string"},
                                },
                                "required": ["style", "text"],
                            },
                        },
                    },
                    "required": ["subtask", "start_s", "end_s", "reasoning"],
                },
            },
        },
        "required": ["segments"],
    }


def build(
    task: str,
    subtasks: tuple[str, ...],
    duration: float,
    cameras: list[str],
    mode: str,
    cards: list[StyleCard],
    traces: int,
    segment_limit: int,
) -> str:
    steps = "\n".join(
        f"{index}. {step}" for index, step in enumerate(subtasks, start=1)
    )
    assignments = "\n".join(
        f"- segment {segment + 1}: "
        + ", ".join(
            cards[(segment * traces + trace) % len(cards)].id for trace in range(traces)
        )
        for segment in range(segment_limit)
    )
    media = (
        "one video per camera"
        if mode == "video"
        else "still frames per camera, each labelled with its time"
    )
    return f"""You are annotating a robot manipulation demonstration for training a vision-language-action policy.

Task given to the robot: "{task}"
Media: {media} ({", ".join(cameras)}). The episode lasts {duration:.2f} s; time 0 is the first frame.

Allowed subtasks, in their usual order:
{steps}

1. Segment the whole episode into consecutive, non-overlapping segments that each show one allowed subtask.
   - The first segment starts at 0 and the last ends at {duration:.2f}; each segment starts where the previous one ends.
   - A boundary is the moment the robot finishes one subtask and begins the next (for example the gripper closing on an object, or releasing it).
   - Use only subtasks from the list, by number. A subtask may repeat if the robot retries it (for example after a failed grasp).
   - If the robot never reaches later subtasks, leave them out. Use at most {segment_limit} segments.
   - Give times in seconds with two decimals.
2. For each segment, write {traces} reasoning trace(s): the robot's thinking at the instant the segment begins, ending with the decision to do that segment's subtask.
   - Use only what is visible at or before the segment's start. Do not describe how the subtask will turn out.
   - Mention concrete objects and their positions as they appear. Do not mention videos, frames, cameras, timestamps, segments or these instructions.
   - Each trace must follow its style card, and traces must read differently from each other. Set "style" to the card's id.

Style cards:
{chr(10).join(card.describe() for card in cards)}

Cards to use, in order, for each segment's traces:
{assignments}

Return JSON only."""


INFERABLE = ["yes", "partly", "no"]


def reason_schema(subtask_count: int, traces: int, card_ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "memory": {"type": "string"},
            "traces": {
                "type": "array",
                "minItems": traces,
                "maxItems": traces,
                "items": {
                    "type": "object",
                    "properties": {
                        "style": {"type": "string", "enum": card_ids},
                        "text": {"type": "string"},
                    },
                    "required": ["style", "text"],
                },
            },
            "inferable": {"type": "string", "enum": INFERABLE},
            "visible_subtask": {
                "type": "integer",
                "minimum": 0,
                "maximum": subtask_count,
            },
        },
        "required": ["memory", "traces", "inferable", "visible_subtask"],
    }


def reason_instructions(
    task: str,
    subtasks: tuple[str, ...],
    cameras: list[str],
    history_cameras: list[str],
    window_seconds: float,
    cards: list[StyleCard],
    traces: int,
) -> str:
    """Static part of a decision-point request; identical for every point of an episode."""
    steps = "\n".join(
        f"{index}. {step}" for index, step in enumerate(subtasks, start=1)
    )
    current_only = [c for c in cameras if c not in history_cameras]
    views = f"recent frames from {', '.join(history_cameras)} covering the last {window_seconds:.1f} s"
    if current_only:
        views += f", and the current frame from {', '.join(current_only)}"
    return f"""You are writing the inner reasoning of a robot policy at one decision point of a manipulation demonstration.

Task given to the robot: "{task}"
Allowed subtasks, in their usual order:
{steps}

You see exactly what the policy sees: {views}. Each image is labelled with its time relative to now; "now" is the current observation. Earlier frames repeat the first frame when the episode is younger than the window.

You are also told which subtask the robot actually performs next. Write what the robot would think now to decide on it:
1. "memory": one or two sentences on what has been accomplished so far, as far as the frames show.
2. "traces": {traces} reasoning traces. Each describes the current scene and progress, then ends by choosing the given next subtask.
   - Use only what is visible in the frames. Never mention the future, these instructions, images, frames, cameras or timestamps.
   - Mention concrete objects and their positions. Follow each trace's style card and set "style" to its id. Traces must read differently from each other.
3. "inferable": "yes" if the frames alone make the given subtask the clear next step, "partly" if they make it plausible, "no" if they suggest otherwise.
4. "visible_subtask": the subtask number the frames alone suggest is next, or 0 if none.

Style cards:
{chr(10).join(card.describe() for card in cards)}

Return JSON only."""


def reason_target(subtasks: tuple[str, ...], index: int, card_ids: list[str]) -> str:
    return (
        f'Next subtask (from the full demonstration): {index + 1}. "{subtasks[index]}". '
        f"Use style cards {', '.join(card_ids)} in that order."
    )
