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


def _make_experience(index, length):
    return Experience(
        sequences=torch.full((1, length), index, dtype=torch.long),
        attention_mask=torch.ones((1, length), dtype=torch.long),
        action_mask=torch.ones((1, length - 1), dtype=torch.bool),
        total_length=torch.tensor([length]),
        prompts=[f"sample-{index}"],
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


def test_sequence_last_step_fields_ride_the_padding_machinery():
    # Score centering stores the sampler's top-k per step as (B, k, A): concat, split, unpad and
    # re-batch must treat the last axis as the step axis, like the (B, A) fields.
    def sample(length):
        experience = _make_experience(length, length)
        experience.rollout_top_ids = torch.arange(3 * (length - 1)).view(1, 3, length - 1)
        return experience

    batch = Experience.concat_experiences([sample(4), sample(2)], pad_token_id=0)
    assert batch.rollout_top_ids.shape == (2, 3, 3)

    items = _experience_module.remove_padding_in_sequences(_experience_module.split_experience_batch(batch))
    assert [tuple(item.rollout_top_ids.shape) for item in items] == [(3, 3), (3, 1)]
    assert items[1].rollout_top_ids.tolist() == [[0], [1], [2]]

    assert _experience_module.make_experience_batch(items).rollout_top_ids.shape == (2, 3, 3)


def test_to_device_moves_vlm_mm_train_inputs_tensors():
    """Experience.to_device() must move tensors inside per-sample dicts nested in mm_train_inputs."""
    experience = Experience(
        sequences=torch.ones((1, 4), dtype=torch.long),
        attention_mask=torch.ones((1, 4), dtype=torch.long),
        action_mask=torch.ones((1, 3), dtype=torch.bool),
        mm_train_inputs=[
            {"pixel_values": torch.ones(3, 4, 4), "image_grid_thw": torch.tensor([[1, 2, 2]])},
            None,
        ],
        info={"kl": torch.zeros(1)},
    )

    target = torch.device("meta")
    returned = experience.to_device(target)

    assert returned is experience
    assert experience.sequences.device == target
    assert experience.info["kl"].device == target
    assert experience.mm_train_inputs[0]["pixel_values"].device == target
    assert experience.mm_train_inputs[0]["image_grid_thw"].device == target
    assert experience.mm_train_inputs[1] is None


def test_pin_memory_recurses_into_vlm_mm_train_inputs():
    """Experience.pin_memory() must pin tensors inside per-sample dicts nested in mm_train_inputs."""
    pinned = []

    class _PinnedSpyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, label):
            obj = torch.Tensor._make_subclass(cls, data)
            obj._label = label
            return obj

        def pin_memory(self):
            pinned.append(self._label)
            return self

    experience = Experience(
        sequences=_PinnedSpyTensor(torch.ones((1, 4), dtype=torch.long), "sequences"),
        attention_mask=_PinnedSpyTensor(torch.ones((1, 4), dtype=torch.long), "attention_mask"),
        action_mask=_PinnedSpyTensor(torch.ones((1, 3), dtype=torch.bool), "action_mask"),
        mm_train_inputs=[
            {
                "pixel_values": _PinnedSpyTensor(torch.ones(3, 4, 4), "pixel_values"),
                "image_grid_thw": _PinnedSpyTensor(torch.tensor([[1, 2, 2]]), "image_grid_thw"),
            },
            None,
        ],
        info={"kl": _PinnedSpyTensor(torch.zeros(1), "kl")},
    )

    returned = experience.pin_memory()

    assert returned is experience
    assert "sequences" in pinned
    assert "kl" in pinned
    assert "pixel_values" in pinned
    assert "image_grid_thw" in pinned
    assert experience.mm_train_inputs[1] is None
