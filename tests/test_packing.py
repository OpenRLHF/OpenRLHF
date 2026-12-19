"""Packing a padded batch into one sequence and back (openrlhf/models/ring_attn_utils.py)."""

from unittest.mock import patch

import pytest
import torch

from openrlhf.models.ring_attn_utils import (
    gather_and_pad_tensor,
    get_tensor_in_current_ring_attn_rank,
    unpad_and_slice_tensor,
)


def test_unpad_then_pad_round_trip():
    sequences = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])

    packed, position_ids, rolled, pad_len, indices = unpad_and_slice_tensor(sequences, attention_mask, None)

    assert packed.tolist() == [[1, 2, 3, 4, 5]]
    assert position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert rolled.tolist() == [[2, 3, 0, 5, 0]]  # each token's successor within its own row
    assert pad_len == 0
    assert gather_and_pad_tensor(packed, None, pad_len, indices, batch=2, seqlen=4).tolist() == sequences.tolist()


def test_get_tensor_in_current_ring_attn_rank_batched():
    sequences = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    position_ids = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])

    with (
        patch("openrlhf.models.ring_attn_utils.dist.get_world_size", return_value=2),
        patch("openrlhf.models.ring_attn_utils.dist.get_rank", return_value=0),
    ):
        (seq_r0, pos_r0), pad_len_r0 = get_tensor_in_current_ring_attn_rank([sequences, position_ids], object(), 0)

    with (
        patch("openrlhf.models.ring_attn_utils.dist.get_world_size", return_value=2),
        patch("openrlhf.models.ring_attn_utils.dist.get_rank", return_value=1),
    ):
        (seq_r1, pos_r1), pad_len_r1 = get_tensor_in_current_ring_attn_rank([sequences, position_ids], object(), 0)

    assert pad_len_r0 == 1
    assert pad_len_r1 == 1
    assert seq_r0.tolist() == [[1, 2, 3], [6, 7, 8]]
    assert seq_r1.tolist() == [[4, 5, 0], [9, 10, 0]]
    assert pos_r0.tolist() == [[0, 1, 2], [0, 1, 2]]
    assert pos_r1.tolist() == [[3, 4, 0], [3, 4, 0]]


def test_get_tensor_in_current_ring_attn_rank_single_tensor():
    tensor = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    with (
        patch("openrlhf.models.ring_attn_utils.dist.get_world_size", return_value=2),
        patch("openrlhf.models.ring_attn_utils.dist.get_rank", return_value=1),
    ):
        sliced, pad_len = get_tensor_in_current_ring_attn_rank(tensor, object(), 0)

    assert pad_len == 0
    assert sliced.tolist() == [[3, 4], [7, 8]]


def test_get_tensor_in_current_ring_attn_rank_mismatched_seqlen_raises():
    t1 = torch.zeros((2, 4), dtype=torch.long)
    t2 = torch.zeros((4, 2), dtype=torch.long)

    with (
        patch("openrlhf.models.ring_attn_utils.dist.get_world_size", return_value=2),
        patch("openrlhf.models.ring_attn_utils.dist.get_rank", return_value=0),
        pytest.raises(ValueError),
    ):
        get_tensor_in_current_ring_attn_rank([t1, t2], object(), 0)
