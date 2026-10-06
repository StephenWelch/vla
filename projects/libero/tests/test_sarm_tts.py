import io

import pytest
import torch
from vla_libero.sarm_tts import targets


def test_success_and_timeout_targets():
    episodes = [
        {"row": {"control_freq": 20, "steps": 100, "success": True}},
        {"row": {"control_freq": 20, "steps": 300, "success": False}},
    ]
    labels, scores, support = targets(episodes, [(0, 0), (0, 100), (1, 0), (1, 300)])
    assert labels.tolist() == [100, 0, 301, 301]
    torch.testing.assert_close(scores, torch.tensor([1 / torch.e, 1, 0, 0]))
    assert support[-1] == 0


def test_incomplete_failure_is_not_timeout():
    with pytest.raises(ValueError, match="Incomplete failure"):
        targets(
            [{"row": {"control_freq": 20, "steps": 100, "success": False}}], [(0, 0)]
        )


def test_native_backbone_gradient_and_deadline():
    from lerobot.rewards.sarm.configuration_sarm import SARMConfig
    from lerobot.rewards.sarm.modeling_sarm import SARMRewardModel
    from vla_libero.sarm_tts import TTSModel

    config = SARMConfig(
        device="cpu",
        annotation_mode="single_stage",
        hidden_dim=24,
        num_heads=4,
        num_layers=1,
    )
    model = TTSModel(SARMRewardModel(config), True)
    batch = {
        "video_features": torch.randn(2, 9, 512),
        "text_features": torch.randn(2, 512),
        "state_features": torch.zeros(2, 9, 32),
        "lengths": torch.tensor([9, 9], dtype=torch.int32),
    }
    batch["state_features"][0, :, 8] = 0.5
    score, logits = model(batch)
    assert torch.isneginf(logits[0, 151:301]).all()
    assert torch.isneginf(logits[1, 1:301]).all()
    assert torch.isfinite(logits[:, -1]).all()
    assert ((score >= 0) & (score <= 1)).all()
    torch.nn.functional.cross_entropy(logits, torch.tensor([100, 301])).backward()
    assert model.head.weight.grad.abs().sum() > 0
    assert model.sarm.subtask_model.visual_proj.weight.grad.abs().sum() > 0
    model.eval()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = TTSModel(SARMRewardModel(config), True).eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    torch.testing.assert_close(model(batch)[0], restored(batch)[0])
