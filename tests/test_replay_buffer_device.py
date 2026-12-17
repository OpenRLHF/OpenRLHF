"""Verify NaiveReplayBuffer skips CUDA device lookup when cpu_offload is False."""

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import torch


def _make_stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__path__ = []
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _load_replay_buffer(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    stubs = {
        "openrlhf.trainer.ppo_utils.experience": _make_stub(
            "openrlhf.trainer.ppo_utils.experience",
            Experience=object,
            make_experience_batch=lambda *a, **k: None,
            remove_padding_in_sequences=lambda *a, **k: None,
            split_experience_batch=lambda *a, **k: None,
        ),
        "openrlhf.utils.seqlen_balancing": _make_stub(
            "openrlhf.utils.seqlen_balancing",
            get_minimum_num_micro_batch_size=lambda *a, **k: None,
            get_seqlen_balanced_partitions=lambda *a, **k: None,
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        "_openrlhf_replay_buffer_test", root / "openrlhf" / "trainer" / "ppo_utils" / "replay_buffer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replay_buffer_skips_cuda_device_lookup_when_cpu_offload_disabled(monkeypatch):
    module = _load_replay_buffer(monkeypatch)
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: (_ for _ in ()).throw(AssertionError("torch.cuda.current_device should not be called")),
    )

    buffer = module.NaiveReplayBuffer(sample_batch_size=2, cpu_offload=False)

    assert buffer.target_device is None


def test_replay_buffer_sets_target_device_when_cpu_offload_enabled(monkeypatch):
    module = _load_replay_buffer(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    buffer = module.NaiveReplayBuffer(sample_batch_size=2, cpu_offload=True)

    assert buffer.target_device == torch.device("cuda:0")
