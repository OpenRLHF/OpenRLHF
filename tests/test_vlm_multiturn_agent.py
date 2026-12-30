"""Verify the VLM multi-turn agent example keeps Experience.info aligned across rollouts."""

import asyncio
import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

Image = pytest.importorskip("PIL.Image")


def _zero_pad_sequences(sequences, side="left", value=0, stack=False):
    max_len = max(sequence.size(-1) for sequence in sequences)
    padded = []
    for sequence in sequences:
        pad_len = max_len - sequence.size(-1)
        padding = (pad_len, 0) if side == "left" else (0, pad_len)
        padded.append(F.pad(sequence, padding, value=value))
    return torch.stack(padded) if stack else torch.cat(padded)


@pytest.fixture
def vlm_agent_pipeline(monkeypatch):
    root = Path(__file__).resolve().parents[1]

    utils_mod = types.ModuleType("openrlhf.utils.utils")
    utils_mod.zero_pad_sequences = _zero_pad_sequences
    monkeypatch.setitem(sys.modules, "openrlhf.utils.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "openrlhf.utils.logging_utils", SimpleNamespace(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=object))
    monkeypatch.setitem(
        sys.modules,
        "openrlhf.trainer.ray.vllm_engine",
        SimpleNamespace(batch_vllm_engine_call=None),
    )

    def load(name, rel_path):
        spec = importlib.util.spec_from_file_location(name, root / rel_path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    exp_mod = load("openrlhf.trainer.ppo_utils.experience", "openrlhf/trainer/ppo_utils/experience.py")
    sg_mod = load("openrlhf.trainer.ppo_utils.samples_generator", "openrlhf/trainer/ppo_utils/samples_generator.py")
    load("openrlhf.utils.vlm_utils", "openrlhf/utils/vlm_utils.py")
    load("openrlhf.utils.agent", "openrlhf/utils/agent.py")
    vlm_mod = load("_openrlhf_vlm_multiturn_agent_test", "examples/python/vlm_multiturn_agent.py")
    return SimpleNamespace(vlm=vlm_mod, experience=exp_mod, samples=sg_mod)


class _FakeVLMProcessor:
    """Minimal CPU processor exposing image_processor to exercise VLM feedback paths."""

    image_processor = object()
    image_token_id = 999

    def __call__(self, text, images=None, add_special_tokens=False, return_tensors="pt"):
        del add_special_tokens, return_tensors
        raw = text[0] if isinstance(text, list) else text
        tokens = [ord(ch) % 128 for ch in raw]
        if images:
            tokens.extend([self.image_token_id] * (8 * len(images)))
            return {
                "input_ids": torch.tensor([tokens], dtype=torch.long),
                "pixel_values": torch.zeros((len(images), 3), dtype=torch.float32),
            }
        return {"input_ids": torch.tensor([tokens], dtype=torch.long)}


class _FixedEngine:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def generate(self, token_ids, params, multi_modal_data=None):
        del token_ids, multi_modal_data
        text = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        token_ids = [ord(ch) % 128 for ch in text][: params.max_tokens]
        truncated = len(text) >= params.max_tokens
        return SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    token_ids=token_ids,
                    text=text[: len(token_ids)],
                    finish_reason="length" if truncated else "stop",
                    logprobs=None,
                )
            ]
        )


@pytest.mark.parametrize("max_steps", [3, 4])
def test_step_emits_consistent_extra_logs_and_scores_across_turns(vlm_agent_pipeline, monkeypatch, max_steps):
    vlm = vlm_agent_pipeline.vlm
    monkeypatch.setattr(vlm.random, "choice", lambda _seq: max_steps)

    agent = vlm.AgentInstance()
    asyncio.run(agent.reset({"observation": "initial prompt", "label": "answer"}))

    for turn in range(1, max_steps + 1):
        action = "answer" if turn == max_steps else "thinking"
        result = asyncio.run(agent.step({"observation_text": "obs", "action_text": action, "label": "answer"}))
        assert result["done"] is (turn == max_steps)
        assert result["extra_logs"] == {"step_count": turn, "max_steps": max_steps}
        assert isinstance(result["scores"], torch.Tensor)
        assert result["scores"].item() == (1.0 if turn == max_steps else 0.0)
        if turn < max_steps and turn % 2 == 0:
            assert vlm.IMAGE_PLACEHOLDER in result["environment_feedback"]
            assert len(result["environment_images"]) == 1
            assert isinstance(result["environment_images"][0], Image.Image)


@pytest.mark.parametrize("stop_after_step", [1, 2])
def test_mixed_completed_and_budget_truncated_rollouts_batch_cleanly(vlm_agent_pipeline, monkeypatch, stop_after_step):
    vlm = vlm_agent_pipeline.vlm
    exp_mod = vlm_agent_pipeline.experience
    sg_mod = vlm_agent_pipeline.samples

    monkeypatch.setattr(vlm.random, "choice", lambda _seq: 3)

    executor = vlm.AgentExecutor()
    processor = _FakeVLMProcessor()
    generator = sg_mod.SamplesGenerator.__new__(sg_mod.SamplesGenerator)

    # Episode 0 completes all 3 turns within the token budget (done=True).
    completed_resp = asyncio.run(
        executor.execute(
            "prompt",
            "42",
            SimpleNamespace(max_tokens=None, logprobs=None),
            max_length=512,
            hf_tokenizer=processor,
            llm_engine=_FixedEngine(["step1", "step2", "answer 42"]),
        )
    )

    # Episode 1 exhausts max_length right after turn 1 (text-only) or turn 2 (screenshot overflow).
    if stop_after_step == 1:
        trunc_max_len = 80
        trunc_responses = ["x" * 74]
    else:
        trunc_max_len = 180
        trunc_responses = ["ok", "y" * 70]

    truncated_resp = asyncio.run(
        executor.execute(
            "prompt",
            "42",
            SimpleNamespace(max_tokens=None, logprobs=None),
            max_length=trunc_max_len,
            hf_tokenizer=processor,
            llm_engine=_FixedEngine(trunc_responses),
        )
    )

    assert len(completed_resp["action_ranges"]) == 3
    assert len(truncated_resp["action_ranges"]) == stop_after_step

    completed_exp = generator._process_response_into_experience(completed_resp, max_len=512)
    truncated_exp = generator._process_response_into_experience(truncated_resp, max_len=trunc_max_len)

    # Concatenation + split (RemoteExperienceMaker -> NaiveReplayBuffer.append).
    batched = exp_mod.Experience.concat_experiences([completed_exp, truncated_exp], pad_token_id=0)
    split_items = exp_mod.split_experience_batch(batched)
    assert len(split_items) == 2
    assert completed_resp["extra_logs"] == {"step_count": 3, "max_steps": 3}
    assert truncated_resp["extra_logs"] == {"step_count": stop_after_step, "max_steps": 3}
    assert batched.info["step_count"].tolist() == [3, stop_after_step]
    assert batched.info["max_steps"].tolist() == [3, 3]

    # Re-batching in either sample order (NaiveReplayBuffer.collate_fn / balance_experiences).
    for ordered in (split_items, list(reversed(split_items))):
        rebatched = exp_mod.make_experience_batch(ordered)
        assert sorted(t.item() for t in rebatched.info["step_count"]) == sorted([3, stop_after_step])
        assert [t.item() for t in rebatched.info["max_steps"]] == [3, 3]

    args = SimpleNamespace(
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        ds=SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1),
    )
    balanced = exp_mod.balance_experiences([completed_exp, truncated_exp], args)
    assert len(balanced) == 1
    assert sorted(t.item() for t in balanced[0].info["step_count"]) == sorted([3, stop_after_step])
    assert [t.item() for t in balanced[0].info["max_steps"]] == [3, 3]
