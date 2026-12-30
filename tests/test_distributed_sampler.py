import pytest
from torch.utils.data.distributed import DistributedSampler as TorchSampler

from openrlhf.utils.distributed_sampler import DistributedSampler


@pytest.mark.parametrize("size,replicas", [(0, 4), (1, 8), (3, 8), (11, 4), (12, 4), (17, 1)])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
def test_shard_matches_torch_before_and_after_resume(size, replicas, shuffle, drop_last):
    for rank in range(replicas):
        args = dict(
            dataset=range(size), num_replicas=replicas, rank=rank, shuffle=shuffle, seed=13, drop_last=drop_last
        )
        reference = TorchSampler(**args)
        sampler = DistributedSampler(**args)
        for epoch in (0, 3):
            reference.set_epoch(epoch)
            expected = list(reference)
            for skip in range(len(expected) + 1):
                sampler.set_epoch(epoch, consumed_samples=skip * replicas)
                assert list(sampler) == expected[skip:]
                assert len(sampler) == len(expected) - skip
