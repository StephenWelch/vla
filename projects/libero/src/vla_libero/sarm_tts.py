"""Finite-budget discounted time-to-success heads on the causal SARM backbone."""

import torch
from torch import nn

from vla_libero.sarm_rollout_data import make_batch, window_indices
from vla_libero.sarm_rollout_eval import predict_single_stage

FPS = 20
HORIZON = 300
TAU = 5.0


def targets(episodes, selections, device="cpu"):
    labels = []
    for index, frame in selections:
        row = episodes[index]["row"]
        if row["control_freq"] != FPS or row["steps"] > HORIZON:
            raise ValueError("Expected 20 Hz rollouts with a 300-action budget")
        if not row["success"] and row["steps"] != HORIZON:
            raise ValueError("Incomplete failure cannot be labeled a timeout")
        labels.append(row["steps"] - frame if row["success"] else HORIZON + 1)
    labels = torch.tensor(labels, device=device)
    support = torch.exp(-torch.arange(HORIZON + 2, device=device) / (FPS * TAU))
    support[-1] = 0
    return labels, support[labels], support


def batch_for(episodes, selections, mean, std, config):
    if len(mean) != 8:
        raise ValueError(
            "Expected eight robot-state channels; deadline occupies channel 8"
        )
    batch = make_batch(episodes, selections, mean, std, config)
    # The deadline is observable; never expose realized episode length or outcome.
    for i, (index, frame) in enumerate(selections):
        indices = window_indices(
            frame, len(episodes[index]["progress"]), config.num_frames, config.frame_gap
        )
        batch["state_features"][i, :, len(mean)] = (HORIZON - indices).to(
            config.device
        ) / HORIZON
    return batch


class TTSModel(nn.Module):
    """Capture native fusion features before its unused sigmoid regression head."""

    def __init__(self, sarm, distributional):
        super().__init__()
        self.sarm = sarm
        self.config = sarm.config
        self.distributional = distributional
        sarm.stage_model.requires_grad_(False)
        sarm.subtask_model.heads.requires_grad_(False)
        width = sarm.subtask_model.heads["sparse"].in_features
        self.head = nn.Linear(width, HORIZON + 2 if distributional else 1).to(
            self.config.device
        )

    def forward(self, batch):
        captured = []
        handle = self.sarm.subtask_model.fusion_backbone.register_forward_hook(
            lambda module, args, output: captured.append(output[:, -1])
        )
        try:
            predict_single_stage(self.sarm, batch)
        finally:
            handle.remove()
        logits = self.head(captured[0])
        if not self.distributional:
            return logits.sigmoid().squeeze(-1), logits
        # Success cannot occur after the observed remaining episode budget.
        remaining = (batch["state_features"][:, -1, 8] * HORIZON).round().long()
        impossible = (
            torch.arange(HORIZON + 2, device=logits.device)[None] > remaining[:, None]
        )
        impossible[:, -1] = False
        logits = logits.masked_fill(impossible, -torch.inf)
        support = torch.exp(
            -torch.arange(HORIZON + 2, device=logits.device) / (FPS * TAU)
        )
        support[-1] = 0
        return logits.softmax(-1) @ support, logits
