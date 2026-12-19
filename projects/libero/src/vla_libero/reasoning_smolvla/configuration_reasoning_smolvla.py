"""Configuration for the reasoning SmolVLA (see docs and the Reasoning SmolVLA plan)."""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("reasoning_smolvla")
@dataclass
class ReasoningSmolVLAConfig(SmolVLAConfig):
    # Full SmolVLM2-500M text stack; the expert gets one layer per VLM layer.
    num_vlm_layers: int = 32
    num_expert_layers: int = -1
    load_vlm_weights: bool = True
    train_expert_only: bool = False
    freeze_vision_encoder: bool = True
    # Copy the projections, the expert and VLM layers 0-15 from this SmolVLA checkpoint
    # (expert layer j initialises layers 2*(i//4) + i % 2 == j, keeping self/cross parity).
    init_from: str | None = "lerobot/smolvla_base"

    # Frame history: `history_frames` past frames `history_stride` frames apart, plus now.
    history_frames: int = 6
    history_stride: int = 10

    # Text block between the prefix and the action expert.
    text: bool = True
    text_annotations: str | None = None
    """Directory of episode_*.json stage-1 records (e.g. from vla-annotate-import)."""
    max_text_tokens: int = 192
    reasoning_weight: float = 1.0
    subtask_weight: float = 2.0
    reasoning_dropout: float = 0.3
    """Share of samples whose reasoning is dropped (the subtask is kept)."""
    subtask_dropout: float = 0.1
    """Share of samples with no text at all, so the policy also acts without it."""
    max_decode_tokens: int = 192
    eval_text: bool = True
    """At inference, decode the text block before acting; false acts without text, the
    no-text mode `subtask_dropout` trains (for the text ablation)."""

    # Detach the VLM keys and values the action expert reads (pi0.5-style insulation),
    # so the flow loss trains only the expert and the text loss trains the VLM.
    knowledge_insulation: bool = True
    # The expert also gets the state directly, since insulation cuts the state token's
    # gradient. Zero-initialised, so the base expert's behaviour is unchanged at step 0.
    state_to_expert: bool = True
    # Action-expert samples per VLM pass: K noisy copies of the chunk share one prefix
    # (block-diagonal attention), with stratified flow times and antithetic noise.
    flow_samples: int = 1
    sdpa: bool = True
    # Keep the VLM in float32 so AdamW updates are exact; run with bf16 autocast.
    vlm_float32: bool = True
    # Keep a frozen vision encoder in bf16 (it gets no optimizer updates).
    vision_bfloat16: bool = True
    # Most images per vision-encoder call (history frames x cameras x batch are grouped).
    vision_batch: int = 64

    def __post_init__(self):
        super().__post_init__()
        if self.history_frames < 0 or self.history_stride < 1:
            raise ValueError("history_frames must be >= 0 and history_stride >= 1")
        if self.text and self.max_decode_tokens < self.max_text_tokens:
            raise ValueError(
                "max_decode_tokens must cover max_text_tokens, or decoding can stop "
                "before the subtask line"
            )
        if self.flow_samples < 1:
            raise ValueError("flow_samples must be >= 1")

    @property
    def observation_delta_indices(self) -> list:
        return [-self.history_stride * k for k in range(self.history_frames, 0, -1)] + [
            0
        ]
