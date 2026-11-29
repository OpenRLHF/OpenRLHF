import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

_TEST_PACKAGE = "_openrlhf_actor_test"


def _load_actor_module():
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "openrlhf" / "models"

    # Keep this CPU test importable without DeepSpeed, flash-attn, or peft.
    inserted_stubs = []
    for name in (
        "deepspeed",
        "flash_attn",
        "flash_attn.bert_padding",
        "flash_attn.utils",
        "flash_attn.utils.distributed",
        "peft",
        "peft.tuners",
        "peft.tuners.lora",
    ):
        if name not in sys.modules:
            stub = MagicMock()
            stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = stub
            inserted_stubs.append(name)

    pkg = types.ModuleType(_TEST_PACKAGE)
    pkg.__path__ = [str(models_dir)]
    sys.modules[_TEST_PACKAGE] = pkg

    # compute_entropy is wrapped in torch.compile at import time; run it eagerly here.
    original_compile = torch.compile
    torch.compile = lambda fn=None, **_: fn if fn is not None else (lambda f: f)
    try:
        for name in ("utils", "ring_attn_utils", "actor"):
            spec = importlib.util.spec_from_file_location(f"{_TEST_PACKAGE}.{name}", models_dir / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[f"{_TEST_PACKAGE}.{name}"] = module
            spec.loader.exec_module(module)
    finally:
        torch.compile = original_compile
        # Drop the import-time stubs so later tests can import the real packages
        # (a lingering MagicMock "deepspeed" breaks test_deepspeed_save_model).
        for name in inserted_stubs:
            del sys.modules[name]

    return sys.modules[f"{_TEST_PACKAGE}.actor"]


Actor = _load_actor_module().Actor


class _TableLM(torch.nn.Module):
    """Logits are a fixed per-token table so the expected values are easy to recompute."""

    def __init__(self, vocab_size=11):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.table = torch.nn.Parameter(torch.randn(vocab_size, vocab_size, generator=generator))

    def forward(self, input_ids, attention_mask=None, position_ids=None, **_):
        return CausalLMOutputWithPast(logits=self.table[input_ids])


@pytest.mark.parametrize("temperature", [0.5, 1.5])
def test_entropy_matches_temperature_scaled_policy(temperature):
    actor = Actor(_TableLM(), temperature=temperature)
    actor.packing_samples = False

    generator = torch.Generator().manual_seed(1)
    sequences = torch.randint(0, 11, (2, 6), generator=generator)
    attention_mask = torch.ones_like(sequences)
    action_mask = torch.ones(2, 5, dtype=torch.long)

    action_log_probs, output = actor(
        sequences, action_mask, attention_mask=attention_mask, return_output=True, return_entropy=True
    )

    policy_logits = _TableLM()(sequences).logits / temperature
    next_tokens = torch.roll(sequences, shifts=-1, dims=1).unsqueeze(-1)
    expected_log_probs = torch.log_softmax(policy_logits, dim=-1).gather(-1, next_tokens).squeeze(-1)[:, :-1]
    expected_entropy = torch.distributions.Categorical(logits=policy_logits).entropy()[:, :-1]

    assert torch.allclose(action_log_probs, expected_log_probs, atol=1e-5)
    # The entropy bonus must describe the same policy the log probs (and the sampler) use.
    assert torch.allclose(output.entropy, expected_entropy, atol=1e-5)


@pytest.mark.parametrize(
    "batch_size, mask_row, expected_rows",
    [(1, [1, 0, 0.5], [3]), (1, [0, 0, 0], [3]), (1, [], []), (2, [1, 0, 1], [12])],
)
def test_unpacked_action_logprobs_keep_suffix_alignment_and_gradients(
    monkeypatch, batch_size, mask_row, expected_rows
):
    actor = Actor(_TableLM(), temperature=0.7)
    actor.packing_samples = False
    sequences = torch.tensor([[0, 2, 3, 5, 7, 9]]).repeat(batch_size, 1)
    action_mask = torch.tensor([mask_row], dtype=torch.float32).repeat(batch_size, 1)
    actor_module = sys.modules[Actor.__module__]
    original = actor_module.log_probs_from_logits
    rows = []

    def count_rows(logits, labels):
        rows.append(labels.numel())
        return original(logits, labels)

    monkeypatch.setattr(actor_module, "log_probs_from_logits", count_rows)
    actual, output = actor(
        sequences, action_mask, attention_mask=sequences.ne(0), return_output=True, return_logprobs=True
    )

    full_logprobs = output.logits[:, :-1].log_softmax(dim=-1).gather(-1, sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
    start = full_logprobs.shape[1] - action_mask.shape[1]
    expected = full_logprobs[:, start:] * action_mask
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), actor.model.table, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), actor.model.table)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert rows == expected_rows


def test_unpacked_full_logprobs_include_prompt_positions():
    actor = Actor(_TableLM())
    actor.packing_samples = False
    sequences = torch.tensor([[0, 2, 3, 5, 7, 9]])

    actual, output = actor(sequences, attention_mask=sequences.ne(0), return_output=True, return_logprobs=True)

    expected = output.logits[:, :-1].log_softmax(dim=-1).gather(-1, sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(actual, expected)
