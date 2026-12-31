"""Packing a padded batch into one sequence and back (openrlhf/models/ring_attn_utils.py)."""

from inspect import unwrap
from unittest.mock import patch

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from openrlhf.models import Actor
from openrlhf.models.model import get_llm_for_sequence_regression
from openrlhf.models.ring_attn_utils import gather_and_pad_tensor, packed_sequence_kwargs, unpad_and_slice_tensor


def test_unpad_then_pad_round_trip():
    sequences = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    packed, position_ids, rolled, pad_len, indices = unpad_and_slice_tensor(sequences, attention_mask, None)

    assert packed.tolist() == [[1, 2, 3, 4, 5]]
    assert position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert rolled.tolist() == [[2, 3, 0, 5, 0]]  # each token's successor within its own row
    assert pad_len == 0
    assert gather_and_pad_tensor(packed, None, pad_len, indices, batch=2, seqlen=4).tolist() == sequences.tolist()


@pytest.fixture
def qwen_config():
    return Qwen3_5TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=2,
        linear_num_value_heads=4, layer_types=["linear_attention", "full_attention"],
    )  # fmt: skip


def test_packed_linear_attention_layers_get_the_sample_boundaries(tmp_path, qwen_config):
    sequences = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = (sequences > 0).long()

    boundaries = packed_sequence_kwargs(qwen_config, attention_mask, None)
    assert boundaries["seq_idx"].tolist() == [[0, 0, 0, 1, 1]]
    assert boundaries["cu_seq_lens_q"].tolist() == boundaries["cu_seq_lens_k"].tolist() == [0, 3, 5]
    assert boundaries["max_length_q"] == boundaries["max_length_k"] == 3
    assert boundaries["seq_idx"].dtype == boundaries["cu_seq_lens_q"].dtype == torch.int32
    assert packed_sequence_kwargs(Qwen2Config(), attention_mask, None) == {}  # attention needs position_ids only

    # Actor, critic and reward model hand them to the transformer; stop each forward at that call.
    AutoModelForCausalLM.from_config(qwen_config).save_pretrained(tmp_path)
    path, packing = str(tmp_path), dict(attn_implementation="eager", packing_samples=True)
    critic = get_llm_for_sequence_regression(path, "critic", **packing)
    reward = get_llm_for_sequence_regression(path, "reward", **packing)
    for model in (Actor(path, **packing), critic, reward):
        with patch.object(model.model, "forward", side_effect=InterruptedError) as transformer:
            with pytest.raises(InterruptedError):
                model(sequences, attention_mask=attention_mask)
        assert transformer.call_args.kwargs["seq_idx"].tolist() == [[0, 0, 0, 1, 1]]


@pytest.mark.parametrize("head", ["actor", "critic", "reward"])
@torch.random.fork_rng(devices=[])
def test_packed_qwen_isolates_outputs_and_gradients(tmp_path, qwen_config, monkeypatch, head):
    """Scoring B after A must match B alone, and its loss must not reach A."""
    torch.manual_seed(42)
    AutoModelForCausalLM.from_config(qwen_config).save_pretrained(tmp_path)
    if head == "actor":
        model = Actor(str(tmp_path), attn_implementation="eager")
    else:
        model = get_llm_for_sequence_regression(str(tmp_path), head, attn_implementation="eager")
    model.float().eval()

    # On CPU, run the torch kernels per segment using the boundaries passed to the fused kernels.
    conv = unwrap(qwen.causal_conv1d_fn)
    delta = unwrap(qwen.torch_chunk_gated_delta_rule)

    def segmented_conv(x, weight, bias, activation, seq_idx=None, **kwargs):
        if seq_idx is None:
            return conv(x, weight, bias, activation)
        lengths = seq_idx.unique_consecutive(return_counts=True)[1].tolist()
        return torch.cat([conv(part, weight, bias, activation) for part in x.split(lengths, -1)], -1)

    def segmented_delta(q, k, v, g, beta, cu_seqlens=None, **kwargs):
        if cu_seqlens is None:
            return delta(q, k, v, g, beta, **kwargs)
        lengths = cu_seqlens.diff().tolist()
        segments = zip(*(t.split(lengths, 1) for t in (q, k, v, g, beta)))
        return torch.cat([delta(*segment, **kwargs)[0] for segment in segments], 1), None

    monkeypatch.setattr(qwen, "causal_conv1d_fn", segmented_conv)
    monkeypatch.setattr(qwen, "torch_chunk_gated_delta_rule", segmented_delta)
    rows = torch.tensor([[0, 1, 2, 3, 0], [4, 5, 6, 7, 8]])
    embedding = model.model.get_input_embeddings().weight

    def score(ids):
        kwargs = {"attention_mask": ids.ne(0).long()}
        if head == "actor":
            kwargs["return_logprobs"] = True
        elif head == "critic":
            kwargs["action_mask"] = torch.ones(len(ids), 4)
        return model(ids, **kwargs)[-1]

    alone = score(rows[1:])
    model.packing_samples = True
    packed = score(rows)
    torch.testing.assert_close(packed, alone)
    grad = torch.autograd.grad(packed.sum(), embedding)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(alone.sum(), embedding)[0])
    assert torch.count_nonzero(grad[4:9]) > 0
    assert torch.count_nonzero(grad[1:4]) == 0
