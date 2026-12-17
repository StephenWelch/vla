# Reasoning VLA with frame-history memory: design notes

Status: draft, 2026-12-17. Nothing in this document is trained yet. The annotation side is implemented in `vla_tools.annotate` (see [Gemini annotation](../gemini-annotation.md)). Items marked **(guess)** are not checked by measurement. It builds on the [MEM-SmolVLA notes](mem-smolvla-design.md) and the [policy and critic design](policy-critic-vla-design.md).

## Goal

The policy factorizes as

- reasoning `r = f(H, o)`: from the frame history `H` and the current observation `o`
- subtask `s = g(r, H, o)`
- action chunk `a = h(s, r, H, o)`

The annotator and the policy see the same `(H, o)`. `vla-annotate-reason` sends Gemini exactly the window the policy loads: the same frame indices, the same padding at the episode start and the same cameras. It writes several reasoning traces per decision point, with the next subtask as the target. The window's `delta_indices` are stored in the dataset so the policy config can match them.

## What the references do

Only what the sources state. The π1 and Ora technical details are partly unpublished. The LongContextVLA paper PDF was rate-limited when I read it, so its details come from the abstract and project page.

**π1** (Physical Intelligence, 2026-12-16; [blog](https://www.pi.website/blog/pi1))

- 8B mixture of transformers: a VLM backbone, a flow-matching generation expert for actions and future video frames, and a value expert for value and Q-functions.
- Two reasoning levels at different rates. Task level writes a plan, a `<memory>` string of completed steps, and the next subgoal. Motion level writes grounded "thinking" about which gripper moves where. Actions are generated asynchronously from the latest reasoning. The page gives no rates; a third-party summary says roughly 1 to 2 s for task level and about 250 ms for motion level.
- Actions are conditioned on an advantage from the value expert (the π*0.6 method). Video prediction is a training signal only.
- Ablations, long-horizon tasks (successes per hour / progress): off-the-shelf backbone 3.4 / 58.8%, no reasoning 6.5 / 71.3%, full 9.8 / 78.7%.
- The page does not say how reasoning labels were produced.

**LongContextVLA** (Kim, Wang, Sridhar, Muppidi, Torne, Finn; [arXiv 2612.03534](https://arxiv.org/abs/2612.03534v1), [project page](https://anonymousconference123.github.io/))

- Qwen3.5-4B. Keeps every past observation at 2 Hz, over 200 images, plus current wrist images, instruction and joint state.
- Outputs memory narration, a subtask and actions. Narration supervises reasoning about task-relevant past events.
- Parallel narration: a block of reserved tokens is appended and decoded in one forward pass. Subtask and action predictions read those positions without feeding the decoded narration back. Grouped action tokens go through an "OAT decoder" to continuous actions.
- Caches attention KV and the Gated DeltaNet recurrent state, so each decision processes only new observations. Under 1 s at about 258k history tokens on an H100.
- Reasoning supervision beats subtask-only by 23.3 points on average. Shell game with 5 shuffles: subtask only 60.0%, + narration 73.3%, + latent narration 93.3%.

**Ora** (Amazon FAR with Berkeley and CMU; [repo](https://github.com/amazon-far/Ora), [site](https://ora-omni.github.io)). "Ora-Omni" is the site name; the model is Ora, a "Realtime Omni Action Model". Points marked *(repo)* were checked against the serving code in the repo on 2026-12-17; the training code and report are not released.

- 9B, built on Qwen3.5-9B. One interleaved token stream of camera frames, reasoning and actions, with a 1M-token context (5 to 10 minutes).
- Six times per second it reads three images and arm state, then either writes a short reasoning turn or emits an action chunk. The model decides when to reason.
- Discrete actions (from the press summary, not in the repo): 4,096 added vocabulary tokens and a frozen 12.6M decoder that maps 5 tokens to 5 steps for both arms.
- *(repo)* **How it decides to reason:** every turn starts with a route token, either `<think>` (a reasoning turn) or the first code of an action chunk. A constrained decoding mask allows only those at slot 0, so "reason or act" is one sampled token, not a separate head. The server allows up to 4 reasoning turns before it must get an action.
- *(repo)* **Actions:** an FSQ tokenizer. An action turn fills a fixed schedule of slots, each with its own allowed code set, and is decoded to 5 rows of a 20-D bimanual end-effector command (6D rotation, relative to the measured pose at chunk start) at 30 Hz. Chunks run asynchronously and the tail of the current plan seeds the next, so one 5-row chunk is 167 ms, which is where the 6 Hz comes from.
- *(repo)* **Memory:** each episode keeps a Gated DeltaNet recurrent state plus attention KV with eviction. An action turn's tokens leave attention after the step, while reasoning turns stay resident. Old actions therefore survive only through the recurrent state, and reasoning text is the explicit long-term memory.
- *(repo)* Text is sampled at temperature 0.1 and actions at 0.6 on the real robot.
- 13,000 hours of data, mostly teleoperation; RL in simulation. Median latency 58.6 ms per action chunk and 78.8 ms per reasoning turn on a B200. Training details and the report are "coming soon".

**MEM** (see the [MEM notes](mem-smolvla-design.md)): a video ViT with causal temporal attention every fourth layer and past tokens dropped in upper layers, plus a language memory written by a high-level policy and updated only when a subtask succeeds.

## Proposed architecture

```
history frames H (K frames, stride Δ) ─┐
current cameras o, state, task ────────┼─> prefix P (bidirectional)
                                       │
P ──> [memory m][reasoning r]  causal text, or reserved latent block
P, m, r ──> [subtask s]        short text, or a class over the task's subtask list
P, m, r, s ──> action expert (flow matching), cross-attends to all of the above
```

Attention mask: `P` is bidirectional. `m, r` attend to `P` and causally to themselves. `s` attends to `P, m, r`. The action expert attends to everything before it, which gives the requested `a = h(s, r, H, o)`.

Two sizes:

1. **SmolVLA (first, cheap).** SmolVLA keeps 16 of 32 LM layers and has no text head, so it cannot write `r`. Use the MEM notes' split: a high-level SmolVLM2-500M with LoRA writes `m, r, s` from `(H, o)`, and SmolVLA reads `(H, o)` plus that text in its prompt. History follows Option A (cached per-frame tokens in the prefix) first.
2. **Shared backbone (target).** A Qwen3.5 model of 2 to 4B with a full LM. It is the LongContextVLA and Ora base family, it fits the 5090 with LoRA or a frozen ViT, and its Gated DeltaNet layers make long history cheap to cache **(guess: not measured here)**.

## Changes suggested by the references

1. **Latent reasoning block (LongContextVLA).** Append `N` reserved tokens after `P`, train them with cross-entropy on the annotated trace, and let `s` and the action expert read their hidden states. At inference, skip autoregressive decoding; decode text only for logging. This removes the main latency cost of reasoning, and it was their best variant (93.3% vs 73.3% for text narration on 5 shuffles). Train both modes, so text decoding stays available for debugging.
2. **Two reasoning rates (π1).** Keep task-level reasoning (memory, reasoning, subtask) at decision points, about 1 Hz, which is what the annotator labels now. Add an optional motion-level line ("move the gripper left of the bowl rim") at chunk rate later. That needs a second annotation field.
3. **Decide when to reason (Ora).** Instead of a fixed 1 Hz, train a reason-or-act route token, as Ora does with its first sampled token (`<think>` or an action code). The decision points give the supervision: emit reasoning at segment starts and periodic points, act otherwise. A cheaper version re-reasons only when the predicted subtask or its confidence changes.
4. **Recurrent text memory (MEM, π1 `<memory>`).** The annotator's `memory` describes only what the window shows. For tasks longer than the window, feed the previous decision's memory as an input and update it when a subtask completes, with rule labels from stage-1 segments as the MEM notes propose. The annotator's `inferable` flag finds where this matters: points marked `no` are those the window alone cannot explain.
5. **Value conditioning (π1, π*0.6).** A value head on `[P, m, r, s]` connects this design to the prefix critic in the policy and critic design. Disagreement among the sampled traces for the same point, and among the subtasks they imply, is a cheap uncertainty signal for that critic **(guess)**.
6. **Discrete action tokens (Ora): not now.** A flow-matching expert suits SmolVLA and the critic design. Revisit if the shared backbone moves to one interleaved stream, where Ora's FSQ slots make routing and speculative decoding simple.
7. **Keep reasoning, drop actions from context (Ora).** When history is cached, keep the reasoning and memory tokens and evict past action tokens, as Ora does. That matches this pipeline, where `m` and `r` are the persistent text and actions are re-predicted each chunk.

## Training

- Loss: `λ_r CE(m, r) + λ_s CE(s) + λ_a flow(a)`. Each step samples one trace of the active decision point with `ReasoningTargets.sample`, so all phrasings are used without repeating the frame.
- Reasoning dropout: with probability about 0.3, replace `m, r` with an empty block, so actions still work when reasoning is skipped or stale **(guess)**.
- Knowledge insulation: stop gradients from the action expert into the backbone, as π0.6 and MEM do.
- Teacher-force annotated text first. Later, train on the model's own reasoning on a fraction of steps to reduce the train/test shift that MEM reports for concatenated subtasks.
- Use `min_inferable="partly"` for the reasoning loss, and keep all points for the action loss.

## Inference loop

1. Encode each new frame once and keep its tokens (Option A) or temporal-layer KV (Option B) in a ring buffer covering the window.
2. At a decision point, run the prefix plus the reasoning block once. Cache the KV for `P, m, r, s`.
3. Generate action chunks from the cached prefix until the next decision point. The latency of reasoning hides behind execution, as in π1 and Ora.

## Staged plan

GPU stages wait until the current LIBERO evals finish.

| Stage | Work | Exit check |
| --- | --- | --- |
| 0. Labels | Run stage 1 and stage 2 on 5 LIBERO episodes (well under $1), read the traces, then calibrate the cost estimate. | Traces are grounded in the frames, and `inferable` is mostly `yes` on LIBERO. |
| 1. Two-model SmolVLA | High-level SmolVLM2 LoRA writes `m, r, s` from `(H, o)`. SmolVLA reads them with K = 6 history frames (Option A). | No loss on LIBERO against the subtask-only SmolVLA from the other thread. |
| 2. Ablations | No reasoning, subtask only, reasoning; one trace vs all traces; K = 1, 6, 18. On RoboMME if converted, otherwise LIBERO-10. | Reasoning beats subtask-only, as in LongContextVLA. |
| 3. Shared backbone | Qwen3.5 2 to 4B with the latent reasoning block, history caching and the action expert. | Same success as stage 2 at lower decision latency. |
| 4. Critic | Value head on the reasoning prefix, linked to the policy and critic design. | Value predicts success on held-out rollouts. |

## Open decisions

- Backbone for stage 3: Qwen3.5-2B or 4B.
- Reasoning frequency: fixed 1 Hz (annotated now), or a learned reason-or-act token.
- Whether to add motion-level reasoning to the annotator now or after stage 2.
- Memory: window-only (annotated now), or recurrent text memory with rule labels.
