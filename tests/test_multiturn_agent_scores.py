import asyncio
import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from openrlhf.trainer.ppo_utils.experience import Experience, split_experience_batch


def _load_modules(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setitem(sys.modules, "openrlhf.utils.logging_utils", SimpleNamespace(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ray.vllm_engine", MagicMock())
    monkeypatch.setitem(sys.modules, "ray", MagicMock())
    monkeypatch.setitem(sys.modules, "vllm", MagicMock())

    loaded = []
    for rel_path, mod_name in (
        ("utils/agent.py", "_openrlhf_multiturn_scores_agent_test"),
        ("trainer/ppo_utils/samples_generator.py", "_openrlhf_multiturn_scores_samples_test"),
    ):
        spec = importlib.util.spec_from_file_location(mod_name, root / "openrlhf" / rel_path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, module)
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded


def _tokenizer(text, **_kwargs):
    tokens = [10 + (ord(ch) % 40) for ch in text[:4]] or [10]
    return {"input_ids": torch.tensor([tokens], dtype=torch.long)}


@pytest.mark.parametrize(
    "turn_steps,expected_reward,expected_score",
    [
        ([(0.5, "none", False), (0.5, "none", True)], 1.0, 1.0),
        ([(0.75, "omit", True)], 0.75, 0.75),
        ([(1.0, "zero_tensor", True)], 1.0, 0.0),
    ],
)
def test_multiturn_agent_scores_none_fallback_and_batching(monkeypatch, turn_steps, expected_reward, expected_score):
    agent_mod, samples_mod = _load_modules(monkeypatch)
    generator = samples_mod.SamplesGenerator.__new__(samples_mod.SamplesGenerator)

    class _Agent(agent_mod.AgentInstanceBase):
        def __init__(self):
            self.idx = 0

        async def step(self, states):
            rew, score_kind, done = turn_steps[self.idx]
            self.idx += 1
            out = {"rewards": torch.tensor(rew), "environment_feedback": "ok", "done": done}
            if score_kind == "none":
                out["scores"] = None
            elif score_kind == "zero_tensor":
                out["scores"] = torch.tensor(0.0)
            return out

    class _Engine:
        async def generate(self, prompt_token_ids, sampling_params, multi_modal_data=None):
            return SimpleNamespace(
                outputs=[SimpleNamespace(token_ids=[20], finish_reason="stop", text="a", logprobs=None)]
            )

    params = SimpleNamespace(max_tokens=8, logprobs=None, skip_special_tokens=False)
    response = asyncio.run(
        agent_mod.MultiTurnAgentExecutor(_Agent).execute("p", "l", params, 32, _tokenizer, _Engine())
    )
    exp = generator._process_response_into_experience(response, max_len=32)

    assert response["reward"] == pytest.approx(expected_reward)
    assert exp.scores.item() == pytest.approx(expected_score)
    assert exp.info["score"].item() == pytest.approx(expected_score)

    # Batching a "scores": None episode alongside an explicit-score episode must not fail concat/split.
    other = generator._process_response_into_experience(
        {**response, "reward": 1.0, "scores": torch.tensor(1.0)}, max_len=32
    )
    merged = Experience.concat_experiences([other, exp], pad_token_id=0)
    assert len(split_experience_batch(merged)) == 2
