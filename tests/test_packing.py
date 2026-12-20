"""Packing a padded batch into one sequence and back (openrlhf/models/ring_attn_utils.py)."""

import torch

from openrlhf.models.ring_attn_utils import gather_and_pad_tensor, unpad_and_slice_tensor


def test_unpad_then_pad_round_trip():
    sequences = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    packed, position_ids, rolled, pad_len, indices = unpad_and_slice_tensor(sequences, attention_mask, None)

    assert packed.tolist() == [[1, 2, 3, 4, 5]]
    assert position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert rolled.tolist() == [[2, 3, 0, 5, 0]]  # each token's successor within its own row
    assert pad_len == 0
    assert gather_and_pad_tensor(packed, None, pad_len, indices, batch=2, seqlen=4).tolist() == sequences.tolist()


def test_gather_and_pad_tensor_preserves_3d_logits_and_2d_logprobs_shapes(monkeypatch):
    """gather_and_pad_tensor must squeeze dim 2 (the packed batch axis), not dim -1."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    import torch

    mfau = types.ModuleType("transformers.modeling_flash_attention_utils")

    def _index_first_axis(tensor, indices):
        return tensor.reshape(-1, *tensor.shape[2:])[indices]

    def _unpad_input(query_layer, attention_mask):
        seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
        indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
        cu_seqlens = torch.nn.functional.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
        return _index_first_axis(query_layer, indices), indices, cu_seqlens, seqlens.max().item(), None

    def _pad_input(hidden_states, indices, batch, seqlen):
        out = torch.zeros(
            (batch * seqlen, *hidden_states.shape[1:]), device=hidden_states.device, dtype=hidden_states.dtype
        )
        out[indices] = hidden_states
        return out.reshape(batch, seqlen, *hidden_states.shape[1:])

    mfau._index_first_axis = _index_first_axis
    mfau._unpad_input = _unpad_input
    mfau._pad_input = _pad_input
    monkeypatch.setitem(sys.modules, "transformers.modeling_flash_attention_utils", mfau)

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_openrlhf_ring_attn_test", root / "openrlhf" / "models" / "ring_attn_utils.py"
    )
    ring_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ring_mod)

    seqs = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    amask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    packed, _, _, pad_len, indices = ring_mod.unpad_and_slice_tensor(seqs, amask, None)

    logits_3d = torch.randn(1, packed.shape[1], 16)
    padded_3d = ring_mod.gather_and_pad_tensor(logits_3d, None, pad_len, indices, batch=2, seqlen=4)
    assert padded_3d.shape == (2, 4, 16)
    assert torch.equal(padded_3d[0, :3], logits_3d[0, :3])
    assert torch.equal(padded_3d[1, :2], logits_3d[0, 3:5])

    logprobs_2d = torch.randn(1, packed.shape[1])
    padded_2d = ring_mod.gather_and_pad_tensor(logprobs_2d, None, pad_len, indices, batch=2, seqlen=4)
    assert padded_2d.shape == (2, 4)
