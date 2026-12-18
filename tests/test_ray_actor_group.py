"""Unit tests for RayActorGroup.async_run_method_batch partitioning."""

import importlib.util
import itertools
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_LAUNCHER_PATH = Path(__file__).resolve().parents[1] / "openrlhf" / "trainer" / "ray" / "launcher.py"


@pytest.fixture()
def launcher_module(monkeypatch):
    """Load launcher.py with lightweight stubs for Ray and DeepSpeed imports."""
    fake_ray = types.ModuleType("ray")
    fake_ray.put = lambda obj: obj
    fake_ray.remote = lambda *args, **kwargs: lambda cls: cls

    fake_ray_util = types.ModuleType("ray.util")
    fake_pg_mod = types.ModuleType("ray.util.placement_group")
    fake_pg_mod.PlacementGroup = object
    fake_pg_mod.placement_group = lambda *args, **kwargs: None

    fake_sched_mod = types.ModuleType("ray.util.scheduling_strategies")
    fake_sched_mod.PlacementGroupSchedulingStrategy = object

    fake_models = types.ModuleType("openrlhf.models")
    fake_models.Actor = object
    fake_models.get_llm_for_sequence_regression = lambda *args, **kwargs: None

    fake_ray_utils = types.ModuleType("openrlhf.trainer.ray.utils")
    fake_ray_utils.ray_noset_visible_devices = lambda: False

    fake_ds = types.ModuleType("openrlhf.utils.deepspeed")
    fake_ds.DeepspeedStrategy = object

    for name, mod in {
        "ray": fake_ray,
        "ray.util": fake_ray_util,
        "ray.util.placement_group": fake_pg_mod,
        "ray.util.scheduling_strategies": fake_sched_mod,
        "openrlhf.models": fake_models,
        "openrlhf.trainer.ray.utils": fake_ray_utils,
        "openrlhf.utils.deepspeed": fake_ds,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location("_test_openrlhf_launcher", _LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_actor_group(launcher_module, *, effective_actors: int, duplicate_actors: int = 1):
    base_cls = launcher_module.BaseModelActor

    class _StubRemoteActor:
        def __init__(self) -> None:
            self.strategy = SimpleNamespace(is_rank_0=lambda: False)
            self.received_calls: list[tuple[str, dict, int, int]] = []
            self.processed_items: list[tuple[int, int]] = []
            self.execute_batch = SimpleNamespace(remote=self._remote_execute_batch)

        def forward(self, x: int, y: int) -> int:
            self.processed_items.append((x, y))
            return x * 10 + y

        def _remote_execute_batch(self, method_name: str, all_data: dict, start_idx: int, end_idx: int):
            self.received_calls.append((method_name, all_data, start_idx, end_idx))
            return base_cls.execute_batch(self, method_name, all_data, start_idx, end_idx)

    group = launcher_module.RayActorGroup.__new__(launcher_module.RayActorGroup)
    group.duplicate_actors = duplicate_actors
    group._actor_handlers = [_StubRemoteActor() for _ in range(effective_actors * duplicate_actors)]
    return group


@pytest.mark.parametrize(
    "effective_actors,total_length",
    [(4, 5), (4, 6), (4, 7), (4, 8), (8, 9), (8, 12), (8, 15)],
)
def test_async_run_method_batch_balances_chunks_without_starving_actors(
    launcher_module, effective_actors: int, total_length: int
):
    group = _make_actor_group(launcher_module, effective_actors=effective_actors)
    xs = list(range(total_length))
    ys = [i + 1 for i in range(total_length)]

    results = group.async_run_method_batch("forward", x=xs, y=ys)

    counts = [len(actor.processed_items) for actor in group._actor_handlers]
    bounds = [(actor.received_calls[0][2], actor.received_calls[0][3]) for actor in group._actor_handlers]
    chunk_lens = [len(actor.received_calls[0][1]["x"]) for actor in group._actor_handlers]

    assert all(count >= 1 for count in counts), f"starved actors detected: {counts}"
    assert max(counts) - min(counts) <= 1, f"imbalanced chunk sizes: {counts}"
    assert bounds == [(0, n) for n in counts]
    assert chunk_lens == counts
    assert list(itertools.chain.from_iterable(results)) == [x * 10 + y for x, y in zip(xs, ys)]


@pytest.mark.parametrize("total_length", [5, 6, 9])
def test_async_run_method_batch_preserves_duplicate_actor_groups(launcher_module, total_length: int):
    effective_actors = 4
    duplicate_actors = 2
    group = _make_actor_group(launcher_module, effective_actors=effective_actors, duplicate_actors=duplicate_actors)
    xs = list(range(total_length))
    ys = [i * 2 for i in range(total_length)]

    results = group.async_run_method_batch("forward", x=xs, y=ys)

    assert len(results) == effective_actors * duplicate_actors
    for chunk_idx in range(effective_actors):
        first = group._actor_handlers[chunk_idx * duplicate_actors]
        second = group._actor_handlers[chunk_idx * duplicate_actors + 1]
        assert first.processed_items == second.processed_items
        assert len(first.processed_items) >= 1
        assert first.received_calls[0][2] == 0
        assert first.received_calls[0][3] == len(first.processed_items)

    deduped = list(itertools.chain.from_iterable(results[::duplicate_actors]))
    assert deduped == [x * 10 + y for x, y in zip(xs, ys)]


def test_async_run_method_batch_rejects_invalid_inputs(launcher_module):
    group = _make_actor_group(launcher_module, effective_actors=4)

    with pytest.raises(ValueError, match="Insufficient batch size"):
        group.async_run_method_batch("forward", x=[], y=[])

    with pytest.raises(ValueError, match="Insufficient batch size"):
        group.async_run_method_batch("forward", x=[0, 1, 2], y=[0, 1, 2])

    with pytest.raises(ValueError, match="must be iterable"):
        group.async_run_method_batch("forward", x=123)

    with pytest.raises(ValueError, match="same length"):
        group.async_run_method_batch("forward", x=[0, 1, 2, 3], y=[0, 1, 2])
