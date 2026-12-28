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


def _run_score_centering_step(actor, sequences, attention, mask, ids, log_probs, advantages):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from openrlhf.trainer.ppo_utils.experience import Experience
    from openrlhf.trainer.ray.ppo_actor import ActorPPOTrainer

    trainer = ActorPPOTrainer.__new__(ActorPPOTrainer)
    trainer.actor = actor
    trainer.args = SimpleNamespace(
        algo=SimpleNamespace(score_centering_topk=32, kl=SimpleNamespace(ref="model", use_loss=False)),
        actor=SimpleNamespace(loss_agg_mode="token-mean", entropy_coef=None),
        train=SimpleNamespace(dynamic_batch_enable=False),
    )
    trainer.strategy = MagicMock(ring_attn_group=None)
    trainer.strategy.backward.side_effect = lambda loss, *_: loss.backward()
    trainer.actor_loss_fn = MagicMock(side_effect=AssertionError("PPO loss must not be used"))
    trainer.actor_optim = MagicMock()
    trainer.actor_scheduler = MagicMock()
    trainer.actor_scheduler.get_last_lr.return_value = [1e-4]
    trainer.aux_loss = False
    trainer.ema_model = None
    exp = Experience(
        sequences=sequences,
        attention_mask=attention,
        action_mask=mask,
        action_log_probs=torch.zeros_like(advantages),
        advantages=advantages,
        rollout_topk_ids=ids,
        rollout_topk_log_probs=log_probs,
    )
    actor.zero_grad()
    result = trainer.training_step(exp, 0, 0, {"dp_size": 1, "batch_num_tokens": mask.sum()})
    trainer.actor_loss_fn.assert_not_called()
    return result["metrics"], actor.model.table.grad.detach().clone()


@pytest.mark.parametrize("packing", [False, True])
def test_score_centering_cancels_constant_reward_drift(packing):
    actor = Actor(_TableLM(), temperature=1.0)
    actor.packing_samples = packing
    vocab = actor.model.table.shape[-1]
    p = actor.model.table[0].detach().softmax(-1)
    head = torch.tensor([0, 1, 2])
    q = p.clone()
    q[head] = torch.tensor([0.1, 0.2, 0.15])
    q[3:] = p[3:] * (1 - q[head].sum()) / p[3:].sum()
    sequences = torch.stack((torch.zeros(vocab, dtype=torch.long), torch.arange(vocab)), dim=1)
    mask = torch.ones(vocab, 1, dtype=torch.long)
    ids = head.view(1, -1, 1).expand(vocab, -1, -1)
    sampler_logp = q[head].log().view(1, -1, 1).expand_as(ids)
    metrics, grad = _run_score_centering_step(
        actor, sequences, torch.ones_like(sequences), mask, ids, sampler_logp, q[:, None] * vocab
    )
    assert torch.allclose(grad[0], torch.zeros(vocab), atol=2e-6)
    assert torch.allclose(metrics["score_centering_head_mass"], torch.tensor(0.45))


def test_score_centering_packing_preserves_padded_token_alignment():
    actor = Actor(_TableLM())
    sequences = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
    attention = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    mask = torch.tensor([[0, 1, 1], [1, 0, 0]])
    ids = torch.tensor([[[1, 2, 3], [4, 5, 6]], [[2, 0, 0], [7, 0, 0]]])
    q = torch.tensor([[[0.2, 0.3, 0.1], [0.1, 0.2, 0.3]], [[0.2, 0.0, 0.0], [0.3, 0.0, 0.0]]]).log()
    results = []
    for packing in (False, True):
        actor.packing_samples = packing
        results.append(_run_score_centering_step(actor, sequences, attention, mask, ids, q, mask.float()))
    assert torch.allclose(results[0][0]["policy_loss"], results[1][0]["policy_loss"], atol=1e-5)
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5)


def test_score_centering_is_noop_on_policy_at_nonunit_temperature():
    actor = Actor(_TableLM(), temperature=0.7)
    actor.packing_samples = False
    sequences = torch.tensor([[1, 2, 3]])
    mask = torch.ones(1, 2)
    ids = torch.tensor([[[0, 2], [3, 4], [5, 6]]])
    logits = actor.model.table[sequences[:, :-1]] / 0.7
    logp = logits.log_softmax(-1).gather(-1, ids.transpose(1, 2)).transpose(1, 2).detach()
    _, grad_centered = _run_score_centering_step(actor, sequences, torch.ones_like(sequences), mask, ids, logp, mask)
    action = actor(sequences, mask, attention_mask=torch.ones_like(sequences))
    grad_plain = torch.autograd.grad(-action.mean(), actor.model.table)[0]
    assert torch.allclose(grad_centered, grad_plain, atol=1e-6)
