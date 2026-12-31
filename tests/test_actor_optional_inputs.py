import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from openrlhf.models import Actor


def _make_tiny_actor(packing_samples=False, temperature=1.0):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    cfg._attn_implementation = "eager"
    lm = LlamaForCausalLM(cfg)
    actor = Actor(lm, attn_implementation="eager", temperature=temperature)
    actor.packing_samples = packing_samples
    return actor, lm


@pytest.mark.parametrize("packing_samples", [False, True])
def test_actor_forward_accepts_none_attention_mask(packing_samples):
    actor, lm = _make_tiny_actor(packing_samples=packing_samples, temperature=0.8)
    sequences = torch.randint(0, 32, (2, 6))
    action_mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]])

    action_log_probs = actor(sequences, action_mask=action_mask, attention_mask=None)

    full_mask = torch.ones_like(sequences)
    expected_full, _ = actor(sequences, action_mask=action_mask, attention_mask=full_mask, return_output=True)
    assert torch.allclose(action_log_probs, expected_full, atol=1e-5)

    if not packing_samples:
        ref_logits = lm(sequences).logits.float() / 0.8
        ref_log_probs = torch.log_softmax(ref_logits, dim=-1)[:, :-1]
        ref_action = ref_log_probs.gather(-1, sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
        ref_action = ref_action[:, -action_mask.shape[1] :] * action_mask.float()
        assert torch.allclose(action_log_probs, ref_action, atol=1e-5)


@pytest.mark.parametrize("return_logprobs", [False, True])
def test_actor_forward_supports_top_ids_without_action_mask(return_logprobs):
    actor, lm = _make_tiny_actor(packing_samples=False, temperature=0.7)
    sequences = torch.randint(0, 32, (2, 6))
    top_ids = torch.randint(0, 32, (2, 5, 3))

    result = actor(
        sequences,
        action_mask=None,
        attention_mask=torch.ones_like(sequences),
        return_output=True,
        return_logprobs=return_logprobs,
        top_ids=top_ids,
    )

    if return_logprobs:
        log_probs, output = result
        assert log_probs.shape == (2, 5)
    else:
        output = result

    ref_log_probs = torch.log_softmax(lm(sequences).logits.float() / 0.7, dim=-1)[:, :-1]
    expected_top = ref_log_probs.gather(-1, top_ids)
    assert hasattr(output, "action_top_log_probs")
    assert output.action_top_log_probs.shape == (2, 5, 3)
    assert torch.allclose(output.action_top_log_probs, expected_top, atol=1e-5)


def test_actor_forward_top_ids_preserves_allgather_logits_when_packing():
    actor, _ = _make_tiny_actor(packing_samples=True, temperature=0.7)
    sequences = torch.randint(0, 32, (2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    top_ids = torch.randint(0, 32, (2, 5, 3))

    output = actor(
        sequences,
        action_mask=None,
        attention_mask=attention_mask,
        return_output=True,
        allgather_logits=True,
        return_logprobs=False,
        top_ids=top_ids,
    )

    assert output["logits"].shape == (2, 6, 32)
    assert output.action_top_log_probs.shape == (2, 5, 3)
