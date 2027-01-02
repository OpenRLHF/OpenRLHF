"""CPU parity for packed sampler heads across differentiable ring shards."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from tests.test_actor_entropy_temperature import Actor, _TableLM
from tests.test_loss_aggregation import PolicyLoss

ring = sys.modules[f"{Actor.__module__.rsplit('.', 1)[0]}.ring_attn_utils"]


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("length", [11, 12])
@pytest.mark.parametrize(
    "trailing,dtype,value", [((), torch.long, -1), ((3,), torch.float32, 0.5), ((3, 2), torch.bool, True)]
)
def test_packed_shards_reassemble_on_sequence_axis(monkeypatch, size, length, trailing, dtype, value):
    monkeypatch.setattr(ring, "dist", SimpleNamespace(get_rank=lambda group: group, get_world_size=lambda group: size))
    shape = (2, length, *trailing)
    data = torch.arange(torch.Size(shape).numel()).view(shape).to(dtype)
    pad = -length % size
    assert ring.pad_and_slice_packed_tensor(data, None, pad) is data
    shards = [ring.pad_and_slice_packed_tensor(data, rank, pad, value) for rank in range(size)]
    assert all(s.shape == (2, (length + pad) // size, *trailing) for s in shards)
    result = torch.cat(shards, dim=1)
    torch.testing.assert_close(result[:, :length], data)
    assert (result[:, length:] == value).all()


@pytest.mark.parametrize("shape,pad", [((2, 3), 0), ((2, 3), -1), ((4,), 0)])
def test_invalid_packed_shard(monkeypatch, shape, pad):
    monkeypatch.setattr(ring, "dist", SimpleNamespace(get_rank=lambda group: 0, get_world_size=lambda group: 2))
    with pytest.raises(ValueError):
        ring.pad_and_slice_packed_tensor(torch.zeros(shape), 0, pad)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize("lengths,prompt_steps", [((6, 5), 0), ((6, 6), 2), ((5, 4), 2)])
def test_ring_matches_packed_and_unpacked_actor(monkeypatch, size, k, bypass, lengths, prompt_steps):
    # Each worker passes its rank as the group. Separate buffers keep the head and
    # sampled-token collectives independent even if the next gather starts early.
    barrier = Barrier(size, timeout=10)
    chunks = {2: [None] * size, 3: [None] * size}

    def all_gather(tensor, group):
        parts = chunks[tensor.ndim]
        parts[group] = tensor
        barrier.wait()
        return torch.cat(parts, dim=0)

    monkeypatch.setattr(ring, "dist", SimpleNamespace(get_rank=lambda group: group, get_world_size=lambda group: size))
    monkeypatch.setattr(ring, "update_ring_attn_params", lambda cu_seqlens: None)
    monkeypatch.setitem(sys.modules, "flash_attn.utils.distributed", SimpleNamespace(all_gather=all_gather))
    monkeypatch.setitem(sys.modules, "flash_attn.ops.triton.cross_entropy", None)

    actor = Actor(_TableLM(), temperature=0.7)
    sequences = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 1, 2]])
    attention = torch.arange(6) < torch.tensor(lengths)[:, None]
    sequences[~attention] = 0
    mask = attention[:, 1:].clone()
    mask[:, :prompt_steps] = False
    generator = torch.Generator().manual_seed(7)
    log_q = torch.randn(2, 5, 11, generator=generator).log_softmax(-1)
    sampler_head, ids = log_q.topk(k)
    rollout = log_q.gather(-1, sequences[:, 1:, None]).squeeze(-1)
    ids[~mask] = sampler_head[~mask] = rollout[~mask] = 0
    advantages = torch.randn(2, 5, generator=generator)

    def forward(group):
        sampled, output = actor(
            sequences, mask, attention_mask=attention, return_output=True, top_ids=ids, ring_attn_group=group
        )
        return sampled, output.action_top_log_probs

    actor.packing_samples = False
    unpacked = forward(None)
    actor.packing_samples = True
    packed = forward(None)
    with ThreadPoolExecutor(max_workers=size) as pool:
        ranks = list(pool.map(forward, range(size)))

    loss_fn = PolicyLoss(score_centering=True, score_centering_ppo_clip=bypass, dual_clip=3.0)
    results = []
    for sampled, head in [unpacked, packed, *ranks]:
        torch.testing.assert_close(sampled, unpacked[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(head[mask], unpacked[1][mask], atol=1e-5, rtol=0)
        loss, *_ = loss_fn(
            sampled,
            sampled.detach(),
            advantages,
            mask,
            rollout,
            top_log_probs=head,
            rollout_top_log_probs=sampler_head,
        )
        grad, sampled_grad, head_grad = torch.autograd.grad(
            loss, (actor.model.table, sampled, head), retain_graph=True
        )
        assert not sampled_grad[~mask].any()
        assert not head_grad[~mask].any()
        assert grad.abs().max() > 0
        results.append((loss.detach(), grad))
    for result in results[1:]:
        torch.testing.assert_close(result, results[0], atol=1e-5, rtol=0)
