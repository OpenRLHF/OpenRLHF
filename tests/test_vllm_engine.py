"""The environment the engine actor prepares for vLLM."""

import os

import pytest

for _module in ("ray", "vllm"):
    pytest.importorskip(_module)

from openrlhf.trainer.ray import vllm_engine


def test_reload_mode_reaches_vllm_through_its_environment_variable(monkeypatch):
    """--vllm.reload_mode is vLLM's VLLM_RELOAD_MODE, set in the engine actor's own process."""
    for name in ("VLLM_RELOAD_MODE", "VLLM_ALLOW_INSECURE_SERIALIZATION", "RAY_ADDRESS"):
        monkeypatch.setenv(name, "set by the test")  # restored afterwards; RAY_ADDRESS skips the Ray lookup
    actor_cls = vllm_engine.RolloutRayActor.__ray_metadata__.modified_class.__ray_actor_class__
    actor_cls.__new__(actor_cls)._configure_vllm_env(
        vllm_engine.version, vllm_engine.vllm, full_determinism=False, reload_mode="auto"
    )
    assert os.environ["VLLM_RELOAD_MODE"] == "auto"
