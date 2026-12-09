import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def _load_experience_module():
    root = Path(__file__).resolve().parents[1]

    utils_module = types.ModuleType("openrlhf.utils.utils")

    def zero_pad_sequences(sequences, side="left", value=0, stack=False):
        max_len = max(sequence.size(-1) for sequence in sequences)
        padded = []
        for sequence in sequences:
            pad_len = max_len - sequence.size(-1)
            padding = (pad_len, 0) if side == "left" else (0, pad_len)
            padded.append(F.pad(sequence, padding, value=value))
        return torch.stack(padded) if stack else torch.cat(padded)

    utils_module.zero_pad_sequences = zero_pad_sequences
    original_utils_module = sys.modules.get("openrlhf.utils.utils")
    sys.modules["openrlhf.utils.utils"] = utils_module
    try:
        spec = importlib.util.spec_from_file_location(
            "_openrlhf_experience_test", root / "openrlhf" / "trainer" / "ppo_utils" / "experience.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if original_utils_module is None:
            sys.modules.pop("openrlhf.utils.utils", None)
        else:
            sys.modules["openrlhf.utils.utils"] = original_utils_module


_experience_module = _load_experience_module()
Experience = _experience_module.Experience
balance_experiences = _experience_module.balance_experiences
make_experience_batch = _experience_module.make_experience_batch
split_experience_batch = _experience_module.split_experience_batch


def _make_experience(index, length, info=None):
    return Experience(
        sequences=torch.full((1, length), index, dtype=torch.long),
        attention_mask=torch.ones((1, length), dtype=torch.long),
        action_mask=torch.ones((1, length - 1), dtype=torch.bool),
        total_length=torch.tensor([length]),
        prompts=[f"sample-{index}"],
        info=info or {},
    )


@pytest.mark.parametrize("sample_count", [4, 5, 9])
def test_balance_experiences_preserves_divisible_and_ragged_batches(sample_count):
    args = SimpleNamespace(
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=4),
        ds=SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1),
    )
    inputs = [_make_experience(index, sample_count - index + 1) for index in range(sample_count)]

    outputs = balance_experiences(inputs, args)

    output_prompts = [prompt for batch in outputs for prompt in batch.prompts]
    batch_sizes = [len(batch.sequences) for batch in outputs]
    assert len(outputs) == 4
    assert all(size > 0 for size in batch_sizes)
    assert sum(batch_sizes) == sample_count
    assert sorted(output_prompts) == sorted(f"sample-{index}" for index in range(sample_count))


def test_concat_experiences_aligns_mismatched_info_keys():
    # One sample reports an extra_logs key, the other does not (#1480).
    with_key = _make_experience(0, 4, info={"reward": torch.tensor([1.0]), "step_count": torch.tensor([3])})
    without_key = _make_experience(1, 4, info={"reward": torch.tensor([2.0])})

    batch = Experience.concat_experiences([with_key, without_key], pad_token_id=0)

    assert batch.info["reward"].tolist() == [1.0, 2.0]
    assert batch.info["step_count"].tolist() == [3, 0]
    assert batch.info["step_count"].dtype == torch.int64

    # The aligned batch survives the replay buffer round trip.
    items = split_experience_batch(batch)
    assert [item.info["step_count"].item() for item in items] == [3, 0]
    rebatched = make_experience_batch(items)
    assert [v.item() for v in rebatched.info["step_count"]] == [3, 0]


def test_concat_experiences_fills_sample_with_no_info_keys():
    empty = _make_experience(0, 4)
    with_key = _make_experience(1, 4, info={"step_count": torch.tensor([5])})

    batch = Experience.concat_experiences([empty, with_key], pad_token_id=0)

    assert batch.info["step_count"].tolist() == [0, 5]
    assert len(split_experience_batch(batch)) == 2

    # A key no sample reports stays absent.
    batch = Experience.concat_experiences([_make_experience(0, 4), _make_experience(1, 4)], pad_token_id=0)
    assert "step_count" not in batch.info


def test_concat_experiences_uniform_info_keys_unchanged():
    first = _make_experience(0, 4, info={"reward": torch.tensor([1.0]), "step_count": torch.tensor([3])})
    second = _make_experience(1, 4, info={"reward": torch.tensor([2.0]), "step_count": torch.tensor([4])})

    batch = Experience.concat_experiences([first, second], pad_token_id=0)

    assert batch.info["reward"].tolist() == [1.0, 2.0]
    assert batch.info["step_count"].tolist() == [3, 4]


def test_make_experience_batch_aligns_mismatched_info_keys():
    # Single-sample items from different steps can carry different keys.
    with_key = _make_experience(0, 4, info={"step_count": torch.tensor(3.0)})
    without_key = _make_experience(1, 4, info={"reward": torch.tensor(1.0)})

    batch = make_experience_batch([with_key, without_key])

    assert [v.item() for v in batch.info["step_count"]] == [3.0, 0.0]
    assert [v.item() for v in batch.info["reward"]] == [0.0, 1.0]
