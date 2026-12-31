import pytest
import torch
from transformers import LlamaConfig, LlamaModel, LlamaPreTrainedModel

pytest.importorskip("deepspeed")

from openrlhf.models import ValueLoss
from openrlhf.models.model import _get_critic_model


@pytest.mark.parametrize("clip_eps", [None, 0.2])
def test_masked_critic_overflow_does_not_poison_value_loss(clip_eps):
    config = LlamaConfig(vocab_size=8, hidden_size=4, intermediate_size=8, num_hidden_layers=0, num_attention_heads=1)
    config.normalize_reward = False
    critic = _get_critic_model(LlamaPreTrainedModel, LlamaModel)(config).half()
    # Only the middle position overflows the fp16 projection. Its next token is an observation.
    with torch.no_grad():
        critic.model.embed_tokens.weight[:3].copy_(torch.eye(4)[:3])
        critic.score.weight.copy_(torch.tensor([[0.25, 40000.0, 0.5, 0.0]]))

    ids = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([[True, False, True]])
    values = critic(ids, action_mask=mask, attention_mask=torch.ones_like(ids))
    torch.testing.assert_close(values, torch.tensor([[0.5, 0.0, 1.0]]))

    loss = ValueLoss(clip_eps)(values, values.detach(), torch.zeros_like(values), mask)
    torch.testing.assert_close(loss, torch.tensor(0.3125))
    loss.backward()
    torch.testing.assert_close(critic.score.weight.grad.float(), torch.tensor([[0.5, 0.0, 1.0, 0.0]]))
