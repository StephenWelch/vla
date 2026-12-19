"""Reasoning SmolVLA: 32 SmolVLM2 layers, frame history, a text block, an insulated expert.

The prefix holds `history_frames` past frames and the current frame per camera,
the task and the state, as in SmolVLA but deeper. A causal text block follows
(``Reasoning: ...\\nSubtask: ...``), trained with cross-entropy through the
VLM's own ``lm_head``. The flow-matching expert reads the prefix and the text.
With knowledge insulation the expert reads detached VLM keys and values, so the
flow loss trains only the expert and the text loss trains only the VLM; the
state also reaches the expert directly, since its prefix token is insulated.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from lerobot.policies.common.flow_matching import (
    FlowConvention,
    euler_integrate,
    make_flow_matching_inputs,
)
from lerobot.policies.common.vla_utils import (
    make_att_2d_masks,
    pad_vector,
    resize_with_pad,
)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
from lerobot.policies.smolvla.smolvlm_with_expert import (
    SmolVLMWithExpertModel,
    apply_rope,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
)
from torch import Tensor, nn

from .configuration_reasoning_smolvla import ReasoningSmolVLAConfig
from .text_targets import TextTargets, encode, parse

LOGGER = logging.getLogger(__name__)
END_TOKEN = "<end_of_utterance>"


def sdpa_attention(attention_mask, batch_size, head_dim, query, key, value):
    """SmolVLA's eager attention, through scaled_dot_product_attention.

    Inputs are [batch, seq, heads, head_dim] with grouped key/value heads. Rows
    with no visible key (padding queries) attend to everything instead of
    producing NaN; their outputs are never read.
    """
    query, key, value = (t.transpose(1, 2) for t in (query, key, value))
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    mask = attention_mask.bool()
    mask = mask | ~mask.any(dim=-1, keepdim=True)
    value = value.to(query.dtype)
    key = key.to(query.dtype)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask[:, None])
    return out.transpose(1, 2).reshape(batch_size, -1, query.shape[1] * head_dim)


class InsulatedSmolVLMWithExpert(SmolVLMWithExpertModel):
    """SmolVLMWithExpertModel with optional insulation, SDPA and VLM-only decoding.

    Instances are converted from a built SmolVLMWithExpertModel with ``convert``.
    """

    insulate: bool = False
    use_sdpa: bool = True

    @classmethod
    def convert(cls, model: SmolVLMWithExpertModel, insulate: bool, use_sdpa: bool):
        model.__class__ = cls
        model.insulate = insulate
        model.use_sdpa = use_sdpa
        if "cross" in model.attention_mode:
            # Cross-attention expert layers project the VLM keys/values themselves;
            # detach their input so the flow loss stops at the expert.
            for index, layer in enumerate(model.lm_expert.layers):
                every = model.self_attn_every_n_layers
                if every > 0 and index % every == 0:
                    continue
                for projection in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                    projection.register_forward_pre_hook(model._detach_hook)
        return model

    def _detach_hook(self, module, args):
        if self.insulate:
            return (args[0].detach(),)
        return None

    def embed_image(self, image):
        vlm = self.get_vlm_model()
        hidden = vlm.vision_model(
            pixel_values=image.to(dtype=vlm.vision_model.dtype)
        ).last_hidden_state
        # The vision tower may be bf16 while the trained connector stays fp32.
        return vlm.connector(hidden.to(next(vlm.connector.parameters()).dtype))

    def get_attention_interface(self):
        return sdpa_attention if self.use_sdpa else self.eager_attention_forward

    def forward_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        batch_size,
        head_dim,
        use_cache: bool = True,
        past_key_values=None,
    ):
        both = (
            len(inputs_embeds) == 2
            and all(x is not None for x in inputs_embeds)
            and model_layers[1][layer_idx] is not None
        )
        if not (self.insulate and both and not use_cache):
            return super().forward_attn_layer(
                model_layers,
                inputs_embeds,
                layer_idx,
                position_ids,
                attention_mask,
                batch_size,
                head_dim,
                use_cache=use_cache,
                past_key_values=past_key_values,
            )
        queries, keys, values = [], [], []
        for i, hidden_states in enumerate(inputs_embeds):
            layer = model_layers[i][layer_idx]
            hidden_states = layer.input_layernorm(hidden_states)
            shape = (*hidden_states.shape[:-1], -1, layer.self_attn.head_dim)
            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            queries.append(layer.self_attn.q_proj(hidden_states).view(shape))
            keys.append(layer.self_attn.k_proj(hidden_states).view(shape))
            values.append(layer.self_attn.v_proj(hidden_states).view(shape))
        query = apply_rope(torch.cat(queries, dim=1), position_ids)
        key = apply_rope(torch.cat(keys, dim=1), position_ids)
        value = torch.cat(values, dim=1)
        n = inputs_embeds[0].shape[1]
        attention = self.get_attention_interface()
        prefix = attention(
            attention_mask[:, :n, :n],
            batch_size,
            head_dim,
            query[:, :n],
            key[:, :n],
            value[:, :n],
        )
        key = torch.cat([key[:, :n].detach(), key[:, n:]], dim=1)
        value = torch.cat([value[:, :n].detach(), value[:, n:]], dim=1)
        suffix = attention(
            attention_mask[:, n:], batch_size, head_dim, query[:, n:], key, value
        )
        return [torch.cat([prefix, suffix], dim=1)], past_key_values

    def forward_vlm(self, embeds, attention_mask, position_ids, cache):
        """Run only the VLM stream through every layer, appending to `cache`."""
        layers = self.get_vlm_model().text_model.layers
        head_dim = self.vlm.config.text_config.head_dim
        model_layers = [list(layers), [None] * len(layers)]
        hidden = embeds
        for index, layer in enumerate(layers):
            (attention,), cache = super().forward_attn_layer(
                model_layers,
                [hidden, None],
                index,
                position_ids,
                attention_mask,
                hidden.shape[0],
                head_dim,
                use_cache=True,
                past_key_values=cache,
            )
            attention = attention.to(layer.self_attn.o_proj.weight.dtype)
            out = layer.self_attn.o_proj(attention) + hidden
            hidden = layer.mlp(layer.post_attention_layernorm(out)) + out
        return self.get_vlm_model().text_model.norm(hidden), cache


def tile_suffix(att_2d: Tensor, positions: Tensor, n_prefix: int, k: int):
    """Repeat the suffix block of a [prefix; suffix] mask K times, block-diagonally.

    Each copy sees the prefix exactly as the single suffix did, and itself, but no other
    copy, and reuses the same positions. The prefix rows never see any suffix copy.
    """
    batch, total, _ = att_2d.shape
    n = total - n_prefix
    mask = att_2d.new_zeros(batch, n_prefix + k * n, n_prefix + k * n)
    mask[:, :n_prefix, :n_prefix] = att_2d[:, :n_prefix, :n_prefix]
    for j in range(k):
        rows = slice(n_prefix + j * n, n_prefix + (j + 1) * n)
        mask[:, rows, :n_prefix] = att_2d[:, n_prefix:, :n_prefix]
        mask[:, rows, rows] = att_2d[:, n_prefix:, n_prefix:]
    positions = torch.cat(
        [positions[:, :n_prefix], positions[:, n_prefix:].repeat(1, k)], dim=1
    )
    return mask, positions


def expert_source_layer(index: int) -> int:
    """Base (16-layer) expert layer that initialises 32-layer expert layer `index`.

    Keeps self/cross-attention parity and maps depth roughly in half.
    """
    return 2 * (index // 4) + index % 2


class ReasoningFlowMatching(VLAFlowMatching):
    def __init__(self, config: ReasoningSmolVLAConfig, rtc_processor=None):
        super().__init__(config, rtc_processor=rtc_processor)
        if config.vlm_float32:
            self.vlm_with_expert.vlm.float()
        if config.freeze_vision_encoder and config.vision_bfloat16:
            # Frozen weights miss autocast's cast cache, so fp32 ones are re-cast on every call.
            self.vlm_with_expert.get_vlm_model().vision_model.to(torch.bfloat16)
        InsulatedSmolVLMWithExpert.convert(
            self.vlm_with_expert,
            config.text and config.knowledge_insulation,
            config.sdpa,
        )
        width = self.vlm_with_expert.expert_hidden_size
        self.state_to_expert = None
        if config.state_to_expert:
            self.state_to_expert = nn.Linear(config.max_state_dim, width)
            nn.init.zeros_(self.state_to_expert.weight)
            nn.init.zeros_(self.state_to_expert.bias)
        if config.text:
            for name, parameter in self.vlm_with_expert.vlm.named_parameters():
                if "vision_model" not in name:
                    parameter.requires_grad = True
        tokenizer = self.vlm_with_expert.processor.tokenizer
        self.tokenizer = tokenizer
        end = tokenizer.convert_tokens_to_ids(END_TOKEN)
        self.end_id = (
            end if isinstance(end, int) and end >= 0 else tokenizer.eos_token_id
        )
        start = tokenizer.bos_token_id
        self.start_id = start if start is not None else self.end_id
        self._state = None

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        """SmolVLA's prefix, with every image of every frame and camera encoded in one
        vision call instead of one call per image (launch-bound with 14 images)."""
        if len(images) <= 1:
            return super().embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state
            )
        model = self.vlm_with_expert
        encoded = iter(self.encode_images(images))
        model.embed_image = lambda image: next(encoded)
        try:
            return super().embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state
            )
        finally:
            del model.embed_image

    def encode_images(self, images):
        """Per-image embeddings, from as few vision calls as `vision_batch` allows.

        Consecutive images of one shape share a call of up to `vision_batch` images.
        """
        limit = max(self.config.vision_batch, images[0].shape[0])
        out, group = [], []

        def flush():
            if group:
                sizes = [image.shape[0] for image in group]
                joined = self.vlm_with_expert.embed_image(torch.cat(group, dim=0))
                out.extend(joined.split(sizes, dim=0))
                group.clear()

        for image in images:
            count = sum(g.shape[0] for g in group)
            if group and (
                image.shape[1:] != group[0].shape[1:] or count + image.shape[0] > limit
            ):
                flush()
            group.append(image)
        flush()
        return out

    # Suffix: noisy actions + time, plus the state when `state_to_expert`.
    def embed_suffix(self, noisy_actions, timestep):
        embs, pad_masks, att_masks = super().embed_suffix(noisy_actions, timestep)
        if self.state_to_expert is not None and self._state is not None:
            embs = embs + self.state_to_expert(self._state.to(embs.dtype))[:, None, :]
        return embs, pad_masks, att_masks

    def embed_text(self, ids: Tensor) -> Tensor:
        emb = self.vlm_with_expert.embed_language_tokens(ids)
        return emb * math.sqrt(emb.shape[-1])

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        text_ids=None,
        text_mask=None,
        noise=None,
        time=None,
    ):
        """Per-element flow losses and, with text, the text block's final hidden states.

        With `flow_samples` K > 1 the chunk is noised K times and all copies run in one
        pass over a single prefix; the returned losses are averaged over the copies.
        `noise` and `time` may then carry a leading K-sample axis: (B, K, ...) / (B, K).
        """
        batch = actions.shape[0]
        k = self.config.flow_samples
        if noise is None:
            noise = self.sample_flow_noise(batch, k, actions.shape[1:], actions.device)
        if time is None:
            time = self.sample_flow_time(batch, k, actions.device)
        noise = noise.reshape(batch * k, *actions.shape[1:])
        time = time.reshape(batch * k)
        repeated = actions.repeat_interleave(k, dim=0) if k > 1 else actions
        x_t, u_t, _ = make_flow_matching_inputs(
            repeated, noise, time, convention=FlowConvention.NOISE_AT_ONE
        )
        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        n_text = 0
        if text_ids is not None:
            n_text = text_ids.shape[1]
            prefix_embs = torch.cat([prefix_embs, self.embed_text(text_ids)], dim=1)
            prefix_pad = torch.cat([prefix_pad, text_mask], dim=1)
            prefix_att = torch.cat(
                [prefix_att, torch.ones_like(text_mask, dtype=prefix_att.dtype)], dim=1
            )
        self._state = state.repeat_interleave(k, dim=0) if k > 1 else state
        try:
            suffix_embs, suffix_pad, suffix_att = self.embed_suffix(x_t, time)
        finally:
            self._state = None
        pad_masks = torch.cat([prefix_pad, suffix_pad[::k]], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att[::k].to(prefix_att.dtype)], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        if k > 1:
            suffix_embs = suffix_embs.reshape(batch, -1, suffix_embs.shape[-1])
            att_2d, position_ids = tile_suffix(
                att_2d, position_ids, prefix_embs.shape[1], k
            )
        (prefix_out, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )
        chunk = self.config.chunk_size
        suffix_out = suffix_out.reshape(batch * k, -1, suffix_out.shape[-1])
        suffix_out = suffix_out[:, -chunk:].to(torch.float32)
        losses = F.mse_loss(u_t, self.action_out_proj(suffix_out), reduction="none")
        losses = losses.reshape(batch, k, *losses.shape[1:]).mean(dim=1)
        text_hidden = prefix_out[:, -n_text:] if n_text else None
        return losses, text_hidden

    def sample_flow_time(self, batch: int, k: int, device) -> Tensor:
        """(B, K) flow times from SmolVLA's Beta(1.5, 1), stratified over the K samples."""
        if k == 1:
            return self.sample_time(batch, device)[:, None]
        strata = torch.arange(k, device=device, dtype=torch.float32)
        u = (strata + torch.rand(batch, k, device=device)) / k
        u = torch.gather(u, 1, torch.rand(batch, k, device=device).argsort(dim=1))
        # Inverse CDF of Beta(1.5, 1): F(x) = x ** 1.5.
        return u.pow(2.0 / 3.0) * 0.999 + 0.001

    def sample_flow_noise(self, batch: int, k: int, shape, device) -> Tensor:
        """(B, K, ...) noise; with even K, the second half negates the first."""
        if k == 1:
            return self.sample_noise((batch, *shape), device)[:, None]
        half = (k + 1) // 2
        noise = self.sample_noise((batch, half, *shape), device)
        return torch.cat([noise, -noise[:, : k - half]], dim=1)

    def text_logits(self, hidden: Tensor) -> Tensor:
        lm_head = self.vlm_with_expert.vlm.lm_head
        return lm_head(hidden.to(lm_head.weight.dtype)).float()

    @torch.no_grad()
    def generate_text(self, prefix_embs, prefix_pad, prefix_att):
        """Greedy decoding on the prefix cache; returns the cache, context mask and ids."""
        from transformers import DynamicCache

        model = self.vlm_with_expert
        batch = prefix_embs.shape[0]
        device = prefix_embs.device
        att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        positions = torch.cumsum(prefix_pad, dim=1) - 1
        cache = DynamicCache()
        hidden, cache = model.forward_vlm(prefix_embs, att_2d, positions, cache)
        context = prefix_pad
        position = positions[:, -1:]
        token = torch.full((batch, 1), self.start_id, dtype=torch.long, device=device)
        alive = torch.ones(batch, 1, dtype=torch.bool, device=device)
        generated = []
        for _ in range(self.config.max_decode_tokens):
            position = position + alive.long()
            context = torch.cat([context, alive], dim=1)
            hidden, cache = model.forward_vlm(
                self.embed_text(token), context[:, None, :], position, cache
            )
            token = self.text_logits(hidden[:, -1:]).argmax(-1)
            generated.append(torch.where(alive, token, self.end_id))
            alive = alive & (token != self.end_id)
            if not alive.any():
                break
        return cache, context, torch.cat(generated, dim=1)

    @torch.no_grad()
    def sample_actions(
        self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs
    ):
        if not self.config.text or not self.config.eval_text:
            self._state = state
            try:
                return super().sample_actions(
                    images,
                    img_masks,
                    lang_tokens,
                    lang_masks,
                    state,
                    noise=noise,
                    **kwargs,
                )
            finally:
                self._state = None
        batch = state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (batch, self.config.chunk_size, self.config.max_action_dim),
                state.device,
            )
        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        start = time.perf_counter()
        cache, context, ids = self.generate_text(prefix_embs, prefix_pad, prefix_att)
        rows = [row[row != self.end_id].tolist() for row in ids]  # syncs the device
        decode_s = time.perf_counter() - start
        self.last_text = [parse(self.tokenizer.decode(row)) for row in rows]
        self.last_text_stats = ([len(row) for row in rows], decode_s)
        self._state = state
        try:
            return euler_integrate(
                lambda x_t, t: self.denoise_step(
                    x_t=x_t, prefix_pad_masks=context, past_key_values=cache, timestep=t
                ),
                noise,
                self.config.num_steps,
                rtc_processor=None,
                rtc_enabled=False,
                inference_delay=None,
                prev_chunk_left_over=None,
                execution_horizon=None,
            )
        finally:
            self._state = None


def load_base_weights(policy: nn.Module, repo_id: str) -> dict:
    """Copy a 16-layer SmolVLA checkpoint into the 32-layer policy; see `expert_source_layer`."""
    import re

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    base = load_file(hf_hub_download(repo_id, "model.safetensors"))
    own = policy.state_dict()
    expert = re.compile(r"(.*lm_expert\.layers\.)(\d+)(\..*)")
    copied, skipped = 0, []
    updates = {}
    for key, value in base.items():
        match = expert.match(key)
        if match:
            targets = [
                f"{match[1]}{i}{match[3]}"
                for i in range(policy.model.vlm_with_expert.num_expert_layers)
                if expert_source_layer(i) == int(match[2])
            ]
        else:
            targets = [key]
        for target in targets:
            if target in own and own[target].shape == value.shape:
                updates[target] = value.to(own[target].dtype)
                copied += 1
            else:
                skipped.append(target)
    policy.load_state_dict(updates, strict=False)
    return {"copied": copied, "skipped": skipped}


class ReasoningSmolVLAPolicy(SmolVLAPolicy):
    config_class = ReasoningSmolVLAConfig
    name = "reasoning_smolvla"
    _from_checkpoint = False

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # The checkpoint holds every weight: skip the `init_from` base download and copy.
        previous = ReasoningSmolVLAPolicy._from_checkpoint
        ReasoningSmolVLAPolicy._from_checkpoint = True
        try:
            return super().from_pretrained(*args, **kwargs)
        finally:
            ReasoningSmolVLAPolicy._from_checkpoint = previous

    def __init__(self, config: ReasoningSmolVLAConfig, **kwargs):
        from lerobot.policies.pretrained import PreTrainedPolicy

        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = ReasoningFlowMatching(config, rtc_processor=self.rtc_processor)
        if config.init_from and not ReasoningSmolVLAPolicy._from_checkpoint:
            report = load_base_weights(self, config.init_from)
            LOGGER.info(
                "Loaded %d tensors from %s; skipped %d: %s",
                report["copied"],
                config.init_from,
                len(report["skipped"]),
                report["skipped"][:10],
            )
        self.targets = None
        if (
            config.text
            and config.text_annotations
            and Path(config.text_annotations).is_dir()
        ):
            self.targets = TextTargets.load(config.text_annotations)
        self._rng = random.Random(0)
        self.text_trace: list[dict] = []
        self.reset()

    def reset(self):
        super().reset()
        self._step = 0
        span = self.config.history_frames * self.config.history_stride + 1
        self._history = {key: deque(maxlen=span) for key in self.config.image_features}

    # Images: every history frame of every camera, oldest first, camera-minor.
    def prepare_images(self, batch):
        keys = [key for key in self.config.image_features if key in batch]
        if not keys:
            raise ValueError("All image features are missing from the batch.")
        steps = max(batch[k].shape[1] if batch[k].ndim == 5 else 1 for k in keys)
        images, masks = [], []
        for t in range(steps):
            for key in keys:
                frames = batch[key]
                img = frames[:, t] if frames.ndim == 5 else frames
                if img.dtype == torch.uint8:
                    img = img.to(torch.float32) / 255.0
                if self.config.resize_imgs_with_padding is not None:
                    width, height = self.config.resize_imgs_with_padding
                    img = resize_with_pad(img, height, width, pad_value=0)
                images.append(img * 2.0 - 1.0)
                pad = batch.get(f"{key}_is_pad")
                if pad is not None and pad.ndim == 2 and frames.ndim == 5:
                    masks.append(~pad[:, t].bool())
                else:
                    masks.append(
                        torch.ones(img.shape[0], dtype=torch.bool, device=img.device)
                    )
        return images, masks

    def _with_history(self, batch, store: bool):
        """Stack past frames like LeRobot's delta timestamps, padding before the episode start.

        Frames are stored once per control step by `select_action`; a direct
        `predict_action_chunk` call reads the stored frames without adding one.
        """
        stride = self.config.history_stride
        for key, buffer in self._history.items():
            if key not in batch or batch[key].ndim != 4:
                continue
            frames = [*buffer, batch[key]]
            if store:
                buffer.append(batch[key])
            picks, pads = [], []
            for k in range(self.config.history_frames, -1, -1):
                index = len(frames) - 1 - stride * k
                picks.append(frames[max(0, index)])
                pads.append(index < 0)
            pad = torch.tensor(pads, device=batch[key].device).expand(
                batch[key].shape[0], -1
            )
            batch = {**batch, key: torch.stack(picks, dim=1), f"{key}_is_pad": pad}
        return batch

    @torch.no_grad()
    def select_action(self, batch, *, noise=None, **kwargs):
        step = self._step
        self._step += 1
        action = super().select_action(
            self._with_history(batch, store=True), noise=noise, **kwargs
        )
        text = getattr(self.model, "last_text", None)
        if text is not None:
            # One row per env for every decoded chunk; sim_eval drains and tags them.
            tokens, decode_s = self.model.last_text_stats
            self.model.last_text = None
            for env, ((reasoning, subtask), n) in enumerate(zip(text, tokens)):
                self.text_trace.append(
                    {
                        "env": env,
                        "step": step,
                        "subtask": subtask,
                        "reasoning": reasoning,
                        "tokens": n,
                        "decode_s": decode_s / len(text),
                    }
                )
        return action

    @torch.no_grad()
    def predict_action_chunk(self, batch, *, noise=None, **kwargs):
        return super().predict_action_chunk(
            self._with_history(batch, store=False), noise=noise, **kwargs
        )

    def _text_batch(self, batch, device):
        """Teacher-forcing inputs, targets and per-token weights for the text block."""
        episodes = batch["episode_index"].reshape(-1).tolist()
        frames = batch["frame_index"].reshape(-1).tolist()
        limit = self.config.max_text_tokens
        tokenizer = self.model.tokenizer
        rows = []
        for episode, frame in zip(episodes, frames, strict=True):
            reasoning, subtask = self.targets.sample(
                int(episode),
                int(frame),
                self._rng,
                self.config.reasoning_dropout if self.training else 0.0,
                self.config.subtask_dropout if self.training else 0.0,
            )
            rows.append(encode(tokenizer, reasoning, subtask, limit, self.model.end_id))
        width = limit
        ids = torch.full((len(rows), width), self.model.end_id, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.bool)
        target = torch.full((len(rows), width), -100, dtype=torch.long)
        part = torch.zeros(len(rows), width, dtype=torch.long)
        for row, (tokens, parts) in enumerate(rows):
            if not tokens:
                continue
            # Inputs: the start token and every token but the final end token, which is
            # predicted but never read, since decoding stops before feeding it.
            n = len(tokens)
            ids[row, :n] = torch.tensor([self.model.start_id, *tokens[:-1]])
            mask[row, :n] = True
            target[row, :n] = torch.tensor(tokens)
            part[row, :n] = torch.tensor(parts)
        return ids.to(device), mask.to(device), target.to(device), part.to(device)

    def forward(self, batch, noise=None, time=None, reduction="mean"):
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        text = self.config.text and self.training
        if text and self.targets is None:
            raise FileNotFoundError(
                "text: true needs stage-1 records under "
                f"text_annotations={self.config.text_annotations!r}"
            )
        if text and reduction == "none":
            raise NotImplementedError(
                "Per-sample loss weighting does not cover the text loss yet"
            )
        ids = mask = target = part = None
        if text:
            # Built on the CPU, so which parts are present is known without a device sync.
            ids, mask, target, part = self._text_batch(batch, "cpu")
            present = {code: bool((part == code).any()) for code in (1, 2)}
            ids, mask, target, part = (
                t.to(state.device, non_blocking=True) for t in (ids, mask, target, part)
            )
        losses, hidden = self.model.forward(
            images,
            img_masks,
            batch[OBS_LANGUAGE_TOKENS],
            batch[OBS_LANGUAGE_ATTENTION_MASK],
            state,
            actions,
            text_ids=ids,
            text_mask=mask,
            noise=noise,
            time=time,
        )
        dims = self.config.action_feature.shape[0]
        losses = losses[:, :, :dims]
        pad = batch.get("action_is_pad")
        valid = (
            (~pad).unsqueeze(-1).expand_as(losses)
            if pad is not None
            else torch.ones_like(losses, dtype=torch.bool)
        )
        per_sample = (losses * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp_min(
            1
        )
        flow = per_sample.mean()
        logs = {"flow_loss": flow.detach()}
        total = flow
        if text:
            logits = self.model.text_logits(hidden)
            ce = F.cross_entropy(
                logits.transpose(1, 2), target, ignore_index=-100, reduction="none"
            )
            # Masked sums rather than boolean indexing, which would sync the device.
            weight = torch.where(part == 1, self.config.reasoning_weight, 0.0)
            weight = torch.where(part == 2, self.config.subtask_weight, weight)
            if present[1] or present[2]:
                text_loss = (ce * weight).sum() / weight.sum().clamp_min(1e-8)
                total = total + text_loss
                logs["text_loss"] = text_loss.detach()
            for name, code in (("reasoning", 1), ("subtask", 2)):
                if present[code]:
                    chosen = (part == code).float()
                    logs[f"{name}_ce"] = (ce.detach() * chosen).sum() / chosen.sum()
            if present[2]:
                subtask = part == 2
                correct = ((logits.argmax(-1) == target) | ~subtask).all(dim=1)
                rows = subtask.any(dim=1).float()
                logs["subtask_exact"] = (correct.float() * rows).sum() / rows.sum()
        logs["loss"] = total.detach()
        # One device sync for every logged value instead of one per value.
        values = torch.stack([v.float() for v in logs.values()]).tolist()
        logs = dict(zip(logs, values, strict=True))
        if reduction == "none":
            return per_sample, logs
        return total, logs
