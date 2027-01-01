"""Score centering: the Actor scores the sampler's top-k ids in the same pass as the sampled tokens."""

import pytest
import torch

from tests.test_actor_entropy_temperature import Actor, _TableLM


@pytest.mark.parametrize("packing_samples", [False, True])
def test_top_ids_are_scored_under_the_temperature_scaled_policy(packing_samples):
    actor = Actor(_TableLM(), temperature=0.7)
    actor.packing_samples = packing_samples

    generator = torch.Generator().manual_seed(1)
    sequences = torch.randint(0, 11, (2, 6), generator=generator)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])  # right-padded second row
    action_mask = attention_mask[:, 1:].clone()
    top_ids = torch.randint(0, 11, (2, 5, 3), generator=generator)

    action_log_probs, output = actor(
        sequences, action_mask, attention_mask=attention_mask, return_output=True, top_ids=top_ids
    )

    log_probs = torch.log_softmax(_TableLM()(sequences).logits / 0.7, dim=-1)[:, :-1]
    steps = action_mask.bool()
    assert output.action_top_log_probs.shape == (2, 5, 3)
    assert torch.allclose(output.action_top_log_probs[steps], log_probs.gather(-1, top_ids)[steps], atol=1e-5)
    # The sampled tokens' log-probs are what they are without the extra targets.
    expected = log_probs.gather(-1, sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(action_log_probs[steps], expected[steps], atol=1e-5)
