"""Packing a padded batch into one sequence and back (openrlhf/models/ring_attn_utils.py)."""

from inspect import unwrap

import pytest
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from openrlhf.models.actor import Actor
from openrlhf.models.model import _get_critic_model, _get_reward_model
from openrlhf.models.ring_attn_utils import gather_and_pad_tensor, unpad_and_slice_tensor


def test_unpad_then_pad_round_trip():
    sequences = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    packed, position_ids, rolled, pad_len, indices, kwargs = unpad_and_slice_tensor(
        sequences, attention_mask, None, None
    )
    assert not kwargs

    assert packed.tolist() == [[1, 2, 3, 4, 5]]
    assert position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert rolled.tolist() == [[2, 3, 0, 5, 0]]  # each token's successor within its own row
    assert pad_len == 0
    assert gather_and_pad_tensor(packed, None, pad_len, indices, batch=2, seqlen=4).tolist() == sequences.tolist()


@pytest.mark.parametrize("head", ["actor", "reward", "critic"])
@torch.random.fork_rng(devices=[])
def test_packed_qwen_preserves_outputs_and_gradients(monkeypatch, head):
    """Loss on B must not reach A, even through the causal conv or recurrence."""
    torch.manual_seed(42)
    config = qwen.Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        use_cache=True,
        tie_word_embeddings=False,
        pad_token_id=0,
        attn_implementation="eager",
    )
    config.normalize_reward = False
    if head == "actor":
        vision = {"depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 64, "out_hidden_size": 32}
        vlm = qwen.Qwen3_5Config(text_config=config, vision_config=vision)
        model = Actor(qwen.Qwen3_5ForConditionalGeneration(vlm))
        model.packing_samples = True
    else:
        build = _get_reward_model if head == "reward" else _get_critic_model
        model = build(qwen.Qwen3_5PreTrainedModel, qwen.Qwen3_5TextModel, packing_samples=True)(config)

    # Run the real torch kernels on each segment to exercise the CUDA interfaces on CPU.
    conv, delta = unwrap(qwen.causal_conv1d_fn), unwrap(qwen.torch_chunk_gated_delta_rule)

    def segmented_conv(x, weight, bias, activation, seq_idx=None, **kwargs):
        if seq_idx is None:
            return conv(x, weight, bias, activation)
        assert seq_idx.dtype == torch.int32 and seq_idx.tolist() == [[0, 0, 0, 1, 1, 1, 1, 1]]
        lengths = seq_idx.unique_consecutive(return_counts=True)[1].tolist()
        return torch.cat([conv(part, weight, bias, activation) for part in x.split(lengths, -1)], -1)

    def segmented_delta(q, k, v, g, beta, cu_seqlens=None, **kwargs):
        if cu_seqlens is None:
            return delta(q, k, v, g, beta, **kwargs)
        assert cu_seqlens.dtype == torch.int32 and cu_seqlens.tolist() == [0, 3, 8]
        assert kwargs["cu_seq_lens_k"] is cu_seqlens
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == 5
        assert not kwargs["output_final_state"]
        lengths = cu_seqlens.diff().tolist()
        chunks = zip(*(t.split(lengths, 1) for t in (q, k, v, g, beta)))
        return torch.cat([delta(*part, **kwargs)[0] for part in chunks], 1), None

    monkeypatch.setattr(qwen, "causal_conv1d_fn", segmented_conv)
    monkeypatch.setattr(qwen, "torch_chunk_gated_delta_rule", segmented_delta)
    model.eval()
    rows = torch.tensor([[0, 1, 2, 3, 0], [4, 5, 6, 7, 8]])

    def score(ids):
        kwargs = {"attention_mask": ids.ne(0).long()}
        if head == "actor":
            kwargs["return_logprobs"] = True
        elif head == "critic":
            kwargs["action_mask"] = torch.ones(len(ids), 4)
        return model(ids, **kwargs)[-1]

    expected = score(rows[1:])
    packed = score(rows)
    torch.testing.assert_close(packed, expected)
    packed.sum().backward()
    embedding = model.model.get_input_embeddings()
    assert embedding.weight.grad[4:9].abs().max() > 0
    assert torch.count_nonzero(embedding.weight.grad[1:4]) == 0


def test_qwen_ring_cannot_split_recurrent_state(monkeypatch):
    config = qwen.Qwen3_5TextConfig(num_hidden_layers=1, layer_types=["linear_attention"])
    ids = torch.tensor([[1, 2, 3]])
    # No extensions are required to unpad a single unsplit sample.
    *_, kwargs = unpad_and_slice_tensor(ids, torch.ones_like(ids), None, config)
    assert not kwargs
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    with pytest.raises(ValueError, match="ring_attn_size"):
        unpad_and_slice_tensor(ids, torch.ones_like(ids), object(), config)
