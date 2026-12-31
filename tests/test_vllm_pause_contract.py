"""Offline CPU tests for RolloutRayActor's weight-transfer pause contract."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock


def _load_rollout_actor_cls(monkeypatch):
    root = Path(__file__).resolve().parents[1]

    ray_mod = types.ModuleType("ray")
    ray_mod.remote = lambda obj=None, **_: (lambda cls: cls) if obj is None else obj
    ray_util = types.ModuleType("ray.util")
    ray_pg = types.ModuleType("ray.util.placement_group")
    ray_pg.placement_group = lambda *args, **kwargs: None
    ray_ss = types.ModuleType("ray.util.scheduling_strategies")
    ray_ss.PlacementGroupSchedulingStrategy = object

    vllm_mod = types.ModuleType("vllm")
    vllm_inputs = types.ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = object
    vllm_utils = types.ModuleType("vllm.utils")
    vllm_utils.random_uuid = lambda: "uuid"

    agent_mod = types.ModuleType("openrlhf.utils.agent")
    agent_mod.AgentExecutorBase = object
    agent_mod.SingleTurnAgentExecutor = object

    pkg_openrlhf = types.ModuleType("openrlhf")
    pkg_openrlhf.__path__ = [str(root / "openrlhf")]
    pkg_trainer = types.ModuleType("openrlhf.trainer")
    pkg_trainer.__path__ = [str(root / "openrlhf" / "trainer")]
    pkg_ray = types.ModuleType("openrlhf.trainer.ray")
    pkg_ray.__path__ = [str(root / "openrlhf" / "trainer" / "ray")]

    stubs = {
        "openrlhf": pkg_openrlhf,
        "openrlhf.trainer": pkg_trainer,
        "openrlhf.trainer.ray": pkg_ray,
        "openrlhf.utils.agent": agent_mod,
        "ray": ray_mod,
        "ray.util": ray_util,
        "ray.util.placement_group": ray_pg,
        "ray.util.scheduling_strategies": ray_ss,
        "vllm": vllm_mod,
        "vllm.inputs": vllm_inputs,
        "vllm.utils": vllm_utils,
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        "openrlhf.trainer.ray.vllm_engine",
        root / "openrlhf" / "trainer" / "ray" / "vllm_engine.py",
    )
    loaded = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, loaded)
    spec.loader.exec_module(loaded)

    actor_cls = loaded.RolloutRayActor
    if hasattr(actor_cls, "__ray_metadata__"):
        actor_cls = actor_cls.__ray_metadata__.modified_class.__ray_actor_class__
    return actor_cls


def test_pause_generation_accepts_mode_and_clear_cache(monkeypatch):
    """RayVLLMWeightSyncClient calls pause_generation(mode=..., clear_cache=...)."""
    actor_cls = _load_rollout_actor_cls(monkeypatch)
    actor = actor_cls.__new__(actor_cls)
    actor.llm = types.SimpleNamespace(pause_generation=AsyncMock())

    asyncio.run(actor.pause_generation(mode="abort", clear_cache=False))
    actor.llm.pause_generation.assert_awaited_once_with(mode="abort", clear_cache=False)


def test_pause_generation_defaults_to_keep_and_clear_cache(monkeypatch):
    """Zero-argument callers keep mode='keep' while matching AsyncLLM's clear_cache default."""
    actor_cls = _load_rollout_actor_cls(monkeypatch)
    actor = actor_cls.__new__(actor_cls)
    actor.llm = types.SimpleNamespace(pause_generation=AsyncMock())

    asyncio.run(actor.pause_generation())
    actor.llm.pause_generation.assert_awaited_once_with(mode="keep", clear_cache=True)


def test_is_paused_delegates_to_llm_and_handles_older_vllm(monkeypatch):
    """RayVLLMWeightSyncClient.is_paused() invokes h.is_paused.remote() on every pausable actor handle."""
    actor_cls = _load_rollout_actor_cls(monkeypatch)
    actor = actor_cls.__new__(actor_cls)

    # Modern vLLM exposing AsyncLLM.is_paused()
    actor.llm = types.SimpleNamespace(is_paused=AsyncMock(side_effect=[True, False]))
    assert hasattr(actor, "is_paused")
    assert asyncio.run(actor.is_paused()) is True
    assert asyncio.run(actor.is_paused()) is False

    # Older vLLM builds or test doubles without AsyncLLM.is_paused()
    actor.llm = types.SimpleNamespace()
    assert asyncio.run(actor.is_paused()) is False
