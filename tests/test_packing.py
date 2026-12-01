"""Packing a padded batch into one sequence and back (openrlhf/models/ring_attn_utils.py)."""

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel, Qwen3_5TextModel

from openrlhf.models import Actor
from openrlhf.models.model import _get_critic_model, _get_reward_model
from openrlhf.models.ring_attn_utils import gather_and_pad_tensor, unpad_and_slice_tensor, uses_qwen_gdn_packing


def test_unpad_then_pad_round_trip():
    sequences = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    packed, position_ids, rolled, pad_len, indices = unpad_and_slice_tensor(sequences, attention_mask, None)

    assert packed.tolist() == [[1, 2, 3, 4, 5]]
    assert position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert rolled.tolist() == [[2, 3, 0, 5, 0]]  # each token's successor within its own row
    assert pad_len == 0
    assert gather_and_pad_tensor(packed, None, pad_len, indices, batch=2, seqlen=4).tolist() == sequences.tolist()


@pytest.mark.parametrize("role", ["actor", "reward", "critic"])
def test_qwen_packing_passes_boundaries_to_linear_attention(role, monkeypatch, tmp_path):
    config = Qwen3_5TextConfig(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        use_cache=True,
        normalize_reward=False,
    )
    if role == "actor":
        # Qwen3.5 text-only rollouts load a multimodal checkpoint. Its text config owns the cache default.
        outer = Qwen3_5Config(
            text_config=config,
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "num_heads": 4,
                "intermediate_size": 32,
                "out_hidden_size": 32,
            },
        )
        Qwen3_5ForConditionalGeneration(outer).save_pretrained(tmp_path)
        model = Actor(str(tmp_path), attn_implementation="eager", packing_samples=True)
        backbone = model.model.model.language_model
    else:
        factory = _get_reward_model if role == "reward" else _get_critic_model
        config._attn_implementation = "eager"
        model = factory(Qwen3_5PreTrainedModel, Qwen3_5TextModel, packing_samples=True)(config)
        backbone = model.model

    received = {}

    def record_boundaries(hidden_states, **kwargs):
        received.update(kwargs)
        return hidden_states

    monkeypatch.setattr(backbone.layers[0].linear_attn, "forward", record_boundaries)
    masks = []

    def record_mask(module, args, kwargs):
        masks.append(kwargs["attention_mask"])

    backbone.layers[1].self_attn.register_forward_pre_hook(record_mask, with_kwargs=True)
    tokens = torch.tensor([[0, 1, 2], [3, 4, 5]])
    model(tokens, attention_mask=tokens.ne(0), return_output=True)
    assert received["cache_params"] is None
    # Keys 0 and 1 belong to sample A. Every query in B must mask them out.
    assert (masks[0][0, 0, 2:, :2] == torch.finfo(masks[0].dtype).min).all()
    assert masks[0][0, 0, 3, 2] == 0
    assert received["cu_seq_lens_q"].dtype == torch.int32
    assert received["cu_seq_lens_q"].tolist() == [0, 2, 5]
    assert received["cu_seq_lens_q"] is received["cu_seq_lens_k"]
    assert received["max_length_q"] == received["max_length_k"] == 3
    assert received["seq_idx"].dtype == torch.int32
    assert received["seq_idx"].tolist() == [[0, 0, 1, 1, 1]]

    # A single row has no inter-sample boundary and also works without optional kernels.
    received.clear()
    model(tokens[:1], attention_mask=tokens[:1].ne(0), return_output=True)
    assert "seq_idx" not in received
    assert "cu_seq_lens_q" not in received


def test_qwen_packing_scope(monkeypatch):
    assert uses_qwen_gdn_packing(Qwen3_5Config())
    assert not uses_qwen_gdn_packing(Qwen3_5TextConfig(num_hidden_layers=1, layer_types=["full_attention"]))
    mask = torch.ones(2, 3, dtype=torch.long)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    with pytest.raises(ValueError, match="ring attention"):
        unpad_and_slice_tensor(mask, mask, object(), gdn_kwargs={})
