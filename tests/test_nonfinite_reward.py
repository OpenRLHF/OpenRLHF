import asyncio
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.test_agent import agent_modules  # noqa: F401
from tests.test_experience import Experience
from tests.test_loss_aggregation import _loss_module
from tests.test_reward_shaping import maker_module  # noqa: F401


def _run(maker_module, estimator, rewards, no_std_norm=False):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = estimator
    maker.kl_ctl = SimpleNamespace(value=0.0)
    args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=len(rewards)),
        reward=SimpleNamespace(clip_range=(-1.0, 1.0)),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(estimator=estimator, gamma=1.0, lambd=1.0, no_std_norm=no_std_norm)
        ),
    )
    maker.strategy = SimpleNamespace(args=args)
    experience = Experience(
        index=list(range(len(rewards))),
        rewards=torch.tensor(rewards, dtype=torch.float32),
        action_mask=torch.ones(len(rewards), 2),
        kl=torch.zeros(len(rewards), 2),
        values=torch.zeros(len(rewards), 2),
        info={},
    )
    return maker.compute_advantages_and_returns([experience])[0]


@pytest.mark.parametrize("estimator", ["gae", "reinforce", "reinforce_baseline"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("no_std_norm", [False, True])
def test_nonfinite_reward_does_not_poison_batch(maker_module, estimator, bad, no_std_norm):
    result = _run(maker_module, estimator, [1.0, bad, 0.0, -1.0], no_std_norm=no_std_norm)
    assert torch.isfinite(result.advantages).all()
    assert torch.isfinite(result.returns).all()
    # The bad reward is treated as 0.0, so it matches the genuine 0.0 row.
    torch.testing.assert_close(result.advantages[1], result.advantages[2])


def test_compute_reward_clears_nan_before_clipping():
    utils = sys.modules[_loss_module.__package__ + ".utils"]
    reward = utils.compute_reward(
        torch.tensor([float("nan"), float("inf"), 0.5]),
        kl_coef=0.0,
        kl=torch.zeros(3, 2),
        action_mask=torch.ones(3, 2),
        reward_clip_range=(-1.0, 1.0),
    )
    assert torch.isfinite(reward).all()
    torch.testing.assert_close(reward[:, -1], torch.tensor([0.0, 1.0, 0.5]))


def test_executor_sanitizes_nonfinite_reward(agent_modules):
    agent = agent_modules[0]
    executor = agent.SingleTurnAgentExecutor(["http://reward.invalid"])
    executor.reward_func = lambda queries, prompts, labels: {"rewards": [float("nan")], "scores": [float("inf")]}

    def tokenizer(text, add_special_tokens, return_tensors):
        return {"input_ids": torch.tensor([[1, 2]])}

    tokenizer.decode = lambda ids, skip_special_tokens: "query"

    class Engine:
        async def generate(self, token_ids, params, multi_modal_data=None):
            output = SimpleNamespace(token_ids=[3], finish_reason="stop", logprobs=None)
            return SimpleNamespace(outputs=[output])

    sampling_params = SimpleNamespace(max_tokens=4, logprobs=None)
    output = asyncio.run(executor.execute("prompt", "label", sampling_params, 16, tokenizer, Engine()))
    assert output["reward"] == [0.0]
    assert output["scores"] == [0.0]
