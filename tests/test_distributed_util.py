"""Verify distributed sync uses the active PyTorch accelerator without assuming CUDA."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


def _load_distributed_util():
    path = Path(__file__).resolve().parents[1] / "openrlhf" / "utils" / "distributed_util.py"
    spec = importlib.util.spec_from_file_location("_openrlhf_distributed_util_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


torch_dist_barrier_and_cuda_sync = _load_distributed_util().torch_dist_barrier_and_cuda_sync


def test_sync_uses_torch_accelerator_when_available(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.distributed, "barrier", lambda: calls.append("barrier"))
    monkeypatch.setattr(
        torch,
        "accelerator",
        SimpleNamespace(is_available=lambda: True, synchronize=lambda: calls.append("accelerator.synchronize")),
        raising=False,
    )
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda: (_ for _ in ()).throw(AssertionError("torch.cuda.synchronize should not be called")),
    )

    torch_dist_barrier_and_cuda_sync()

    assert calls == ["barrier", "accelerator.synchronize"]


def test_sync_falls_back_to_cuda_without_torch_accelerator(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.distributed, "barrier", lambda: calls.append("barrier"))
    monkeypatch.delattr(torch, "accelerator", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("cuda.synchronize"))

    torch_dist_barrier_and_cuda_sync()

    assert calls == ["barrier", "cuda.synchronize"]


def test_sync_is_safe_without_any_accelerator(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.distributed, "barrier", lambda: calls.append("barrier"))
    monkeypatch.setattr(
        torch,
        "accelerator",
        SimpleNamespace(is_available=lambda: False, synchronize=lambda: calls.append("accelerator.synchronize")),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    torch_dist_barrier_and_cuda_sync()

    assert calls == ["barrier"]
