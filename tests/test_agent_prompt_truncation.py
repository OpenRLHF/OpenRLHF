import asyncio
from types import SimpleNamespace

import pytest
import torch

from openrlhf.utils.agent import AgentInstanceBase, MultiTurnAgentExecutor, SingleTurnAgentExecutor


class _CharTokenizer:
    def __call__(self, text, **kwargs):
        ids = [ord(ch) for ch in text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(t) for t in token_ids)


class _SingleStepAgent(AgentInstanceBase):
    def __init__(self):
        pass

    async def step(self, states):
        return {
            "rewards": torch.tensor(1.0),
            "environment_feedback": "",
            "done": True,
        }


def _make_engine(generated_tokens):
    captured = []

    class _Engine:
        async def generate(self, token_ids, params, **kwargs):
            captured.append((list(token_ids), params.max_tokens))
            emitted = list(generated_tokens[: params.max_tokens])
            return SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        token_ids=emitted,
                        text="",
                        finish_reason="stop",
                        logprobs=None,
                    )
                ]
            )

    return _Engine(), captured


@pytest.mark.parametrize(
    "prompt,max_length,max_tokens",
    [
        ("hello", 5, 5),
        ("hi", 5, 10),
        ("hello world", 5, 10),
        ("hello", 1, None),
    ],
)
def test_single_turn_rejects_non_positive_prompt_budget(prompt, max_length, max_tokens):
    engine, captured = _make_engine([65, 66])
    executor = SingleTurnAgentExecutor()
    params = SimpleNamespace(max_tokens=max_tokens, logprobs=None, skip_special_tokens=False)

    with pytest.raises(ValueError, match="max_prompt_length"):
        asyncio.run(executor.execute(prompt, None, params, max_length, _CharTokenizer(), engine))

    assert captured == []


@pytest.mark.parametrize(
    "prompt,max_length,max_tokens",
    [
        ("hello", 5, 5),
        ("hello", 5, 10),
        ("hello", 1, None),
    ],
)
def test_multi_turn_rejects_non_positive_initial_budget(prompt, max_length, max_tokens):
    engine, captured = _make_engine([65, 66])
    executor = MultiTurnAgentExecutor(_SingleStepAgent)
    params = SimpleNamespace(max_tokens=max_tokens, logprobs=None, skip_special_tokens=False)

    with pytest.raises(ValueError, match="max_initial_length"):
        asyncio.run(executor.execute(prompt, None, params, max_length, _CharTokenizer(), engine))

    assert captured == []


def test_positive_prompt_budget_still_truncates_from_left():
    engine, captured = _make_engine([65, 66])
    executor = SingleTurnAgentExecutor()
    params = SimpleNamespace(max_tokens=2, logprobs=None, skip_special_tokens=False)

    response = asyncio.run(executor.execute("hello", None, params, 5, _CharTokenizer(), engine))

    prompt_ids, used_max_tokens = captured[0]
    assert prompt_ids == [ord(ch) for ch in "llo"]
    assert used_max_tokens == 2
    assert len(response["observation_tokens"]) == 5
