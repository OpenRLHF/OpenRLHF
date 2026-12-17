import pytest
import torch

from tests.test_agent import agent_modules  # noqa: F401
from tests.test_experience import Experience


@pytest.mark.parametrize("coef", [0.0, 0.5, 1.0])
def test_stop_properly_penalty_never_raises_a_reward(agent_modules, coef):
    penalties = agent_modules[2]
    rewards = torch.tensor([-2.0, -0.5, 0.0, 0.5, 3.0, -2.0, 3.0])
    truncated = torch.tensor([True, True, True, True, True, False, False])
    experience = Experience(rewards=rewards.clone(), truncated=truncated)

    count = penalties.apply_stop_properly_penalty([experience], coef)

    assert count == 5
    # Positive rewards are scaled; zero and negative rewards stay put.
    expected = torch.tensor([-2.0, -0.5, 0.0, 0.5 * coef, 3.0 * coef, -2.0, 3.0])
    assert torch.equal(experience.rewards, expected)
    assert (experience.rewards <= rewards).all()


def test_stop_properly_penalty_fixed_value_is_unchanged(agent_modules):
    penalties = agent_modules[2]
    experience = Experience(rewards=torch.tensor([1.0, -2.0, 1.0]), truncated=torch.tensor([True, True, False]))

    assert penalties.apply_stop_properly_penalty([experience], -0.5) == 2
    assert experience.rewards.tolist() == [-0.5, -0.5, 1.0]
