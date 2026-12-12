"""Faster kernels for SmolVLA in LeRobot 0.7.1, as opt-in patches.

`install_sdpa()` replaces SmolVLA's eager attention with
`torch.nn.functional.scaled_dot_product_attention`. The eager version expands
the grouped key/value heads, upcasts to float32 and materializes the full score
matrix. SDPA reads the grouped heads directly and picks a fused kernel.

`compile_vision(policy)` compiles the frozen SigLIP tower and connector. The
image size and the batch size are fixed during training, so it compiles once.
"""

import functools

import torch
import torch.nn.functional as F

_PATCHED = "_vla_sdpa"


def sdpa_attention(attention_mask, batch_size, head_dim, query, key, value, heads, kv_heads):
    """Do eager-equivalent attention on (B, L, H, D) inputs; return (B, L, H*D).

    A query row with no allowed key gets uniform weights over all keys, as the
    eager softmax over equal masked scores does. SDPA would return NaN there.
    """
    mask = attention_mask[:, None, :, :]
    mask = mask | ~mask.any(dim=-1, keepdim=True)
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    key = key.to(query.dtype)
    value = value.to(query.dtype)
    output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, scale=head_dim**-0.5, enable_gqa=heads != kv_heads
    )
    return output.transpose(1, 2).reshape(batch_size, -1, heads * head_dim)


def install_sdpa():
    """Patch SmolVLA once in this process; return the patched class."""
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

    original = SmolVLMWithExpertModel.eager_attention_forward
    if getattr(original, _PATCHED, False):
        return SmolVLMWithExpertModel

    @functools.wraps(original)
    def attention(self, attention_mask, batch_size, head_dim, query, key, value):
        return sdpa_attention(
            attention_mask,
            batch_size,
            head_dim,
            query,
            key,
            value,
            self.num_attention_heads,
            self.num_key_value_heads,
        )

    setattr(attention, _PATCHED, True)
    SmolVLMWithExpertModel.eager_attention_forward = attention
    return SmolVLMWithExpertModel


def compile_vision(policy, mode=None):
    """Compile the frozen vision tower and connector of a SmolVLA policy in place."""
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    vlm.vision_model = torch.compile(vlm.vision_model, mode=mode, dynamic=False)
    vlm.connector = torch.compile(vlm.connector, mode=mode, dynamic=False)
    return policy
