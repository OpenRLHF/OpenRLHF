import sys
import types
from importlib import import_module
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast


@pytest.fixture(scope="module")
def table_actor_class():
    # The table model exercises the Actor on CPU without the distributed training dependencies.
    pkg = types.ModuleType("_openrlhf_actor_test")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "openrlhf" / "models")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, pkg.__name__, pkg)
        for name in ("deepspeed", "peft", "peft.tuners", "peft.tuners.lora"):
            if name not in sys.modules:
                patch.setitem(sys.modules, name, MagicMock(__spec__=ModuleSpec(name, None)))
        patch.setattr(torch, "compile", lambda fn=None, **_: fn if fn is not None else (lambda f: f))
        return import_module(f"{pkg.__name__}.actor").Actor


class _TableLM(torch.nn.Module):
    """Logits are a fixed per-token table so the expected values are easy to recompute."""

    def __init__(self, vocab_size=11):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.table = torch.nn.Parameter(torch.randn(vocab_size, vocab_size, generator=generator))

    def forward(self, input_ids, attention_mask=None, position_ids=None, **_):
        return CausalLMOutputWithPast(logits=self.table[input_ids])


class TestActorPolicyScores:
    """Shared Actor contract; implementations supply the actor fixture."""

    @pytest.fixture(autouse=True)
    def cpu_cross_entropy(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "flash_attn.ops.triton.cross_entropy", None)

    @pytest.fixture
    def actor(self, table_actor_class):
        model = table_actor_class(_TableLM())
        model.packing_samples = False
        return model

    @pytest.mark.parametrize("temperature,entropy", [(1.0, False), (0.5, True), (1.5, True)])
    def test_policy_scores_and_gradients(self, actor, temperature, entropy):
        actor.temperature = temperature
        tokens = torch.arange(16).reshape(2, 8) % 11
        attention = torch.ones_like(tokens)
        attention[0, :2] = 0
        mask = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]])
        scores, output = actor(
            tokens, mask, attention_mask=attention, return_output=True, return_logits=False, return_entropy=entropy
        )
        logits = actor.model(tokens, attention_mask=attention).logits[:, :-1].float() / temperature
        policy = torch.distributions.Categorical(logits=logits)
        expected = policy.log_prob(tokens[:, 1:])[:, -mask.size(1) :] * mask
        assert output.logits is None
        torch.testing.assert_close(scores, expected)
        if entropy:
            expected_entropy = policy.entropy()
            torch.testing.assert_close(output.entropy, expected_entropy)
            scores = scores - 0.03 * output.entropy[:, -mask.size(1) :]
            expected = expected - 0.03 * expected_entropy[:, -mask.size(1) :]
        weights = torch.linspace(-0.7, 1.2, mask.numel()).reshape_as(mask)
        params = tuple(p for p in actor.parameters() if p.requires_grad)
        actual_grad = torch.autograd.grad((scores * weights).sum(), params, allow_unused=True)
        expected_grad = torch.autograd.grad((expected * weights).sum(), params, allow_unused=True)
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=1e-4)

    @torch.no_grad()
    def test_full_logits_and_selected_scores(self, actor):
        actor.temperature = 0.5
        tokens = torch.tensor([[2, 3, 5, 7]])
        attention = torch.ones_like(tokens)
        logits = actor.model(tokens, attention_mask=attention).logits.float() / actor.temperature
        policy = torch.distributions.Categorical(logits=logits[:, :-1])
        expected = policy.log_prob(tokens[:, 1:])
        scores, output = actor(
            tokens, attention_mask=attention, return_logprobs=True, return_output=True, return_entropy=True
        )
        torch.testing.assert_close(output.logits, logits)
        torch.testing.assert_close(output.entropy, policy.entropy())
        torch.testing.assert_close(scores, expected)
        torch.testing.assert_close(actor(tokens, attention_mask=attention, return_logprobs=True), expected)
        with pytest.raises(ValueError, match="requires policy scores"):
            actor(tokens, attention_mask=attention, return_output=True, return_logits=False)


@pytest.fixture(scope="module")
def qwen_checkpoint(tmp_path_factory):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            tie_word_embeddings=True,
        ),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=32),
        tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp("qwen35")
    Qwen3_5ForConditionalGeneration(config).save_pretrained(path)
    return str(path)


class TestDenseQwen35Policy(TestActorPolicyScores):
    chunk_size = 0

    @pytest.fixture
    def actor(self, qwen_checkpoint):
        pytest.importorskip("deepspeed")
        pytest.importorskip("peft")
        from openrlhf.models import Actor as CheckpointActor

        model = CheckpointActor(qwen_checkpoint, logits_chunk_size=self.chunk_size, attn_implementation="eager")
        return model.float().eval()

    def test_native_checkpoint_and_generation(self, actor, tmp_path):
        from transformers import Qwen3_5ForConditionalGeneration

        assert actor.model.get_output_embeddings().weight is actor.model.get_input_embeddings().weight
        actor.model.save_pretrained(tmp_path)
        restored = Qwen3_5ForConditionalGeneration.from_pretrained(
            tmp_path, dtype=torch.float32, attn_implementation="eager"
        )
        assert restored.config.architectures == ["Qwen3_5ForConditionalGeneration"]
        assert restored.state_dict().keys() == actor.model.state_dict().keys()
        tokens = torch.tensor([[5, 3, 7]])
        args = dict(attention_mask=torch.ones_like(tokens), do_sample=False, max_new_tokens=2, pad_token_id=0)
        torch.testing.assert_close(actor.model.generate(tokens, **args), restored.generate(tokens, **args))


class TestChunkedQwen35Policy(TestDenseQwen35Policy):
    chunk_size = 3

    def test_projection_token_budget(self, actor, monkeypatch):
        head_weight = actor.model.get_output_embeddings().weight
        linear = torch.nn.functional.linear
        projected = []

        def record_projection(hidden, weight, bias=None):
            if weight is head_weight:
                projected.append(hidden.numel() // hidden.shape[-1])
            return linear(hidden, weight, bias)

        monkeypatch.setattr(torch.nn.functional, "linear", record_projection)
        tokens = torch.arange(16).reshape(2, 8)
        actor(tokens, attention_mask=torch.ones_like(tokens), return_logprobs=True).sum().backward()
        assert projected and max(projected) <= self.chunk_size
