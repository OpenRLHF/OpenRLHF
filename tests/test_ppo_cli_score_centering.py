"""CLI validation tests for --algo.advantage.score_centering_top_k.

Rollout executors collect top-k log-probs only when SamplingParams.logprobs > 1,
so top_k=1 would pass launch and fail in PolicyLoss, while negative values would
pass a non-positive logprobs count to SamplingParams.
"""

import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]

BASE = [
    "--actor.model_name_or_path",
    "dummy-model",
    "--reward.remote_url",
    "examples/python/math_reward_func.py",
    "--algo.advantage.estimator",
    "reinforce_baseline",
    "--rollout.n_samples_per_prompt",
    "2",
    "--vllm.num_engines",
    "1",
    "--ds.attn_implementation",
    "eager",
    "--train.max_epochs",
    "1",
    "--rollout.top_p",
    "1.0",
    "--rollout.temperature",
    "1.0",
    "--ds.ring_attn_size",
    "1",
]


class _ReachedTrain(Exception):
    def __init__(self, args):
        super().__init__("validation passed")
        self.cli_args = args


def _stop_in_train(args):
    raise _ReachedTrain(args)


@pytest.fixture(autouse=True)
def _mock_heavy_modules(monkeypatch):
    for name in [
        "ray",
        "ray.util",
        "ray.util.placement_group",
        "openrlhf.trainer.ray",
        "openrlhf.trainer.ray.launcher",
        "openrlhf.trainer.ray.ppo_actor",
        "openrlhf.trainer.ray.ppo_critic",
        "openrlhf.trainer.ray.vllm_engine",
    ]:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    utils = types.ModuleType("openrlhf.utils")
    utils.__path__ = [str(ROOT / "openrlhf" / "utils")]
    utils.get_strategy = _stop_in_train
    monkeypatch.setitem(sys.modules, "openrlhf.utils", utils)
    monkeypatch.delitem(sys.modules, "openrlhf.utils.config", raising=False)
    monkeypatch.delitem(sys.modules, "openrlhf.cli.train_ppo_ray", raising=False)


def _validate(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_ppo_ray"] + argv)
    with pytest.raises(_ReachedTrain) as reached:
        runpy.run_module("openrlhf.cli.train_ppo_ray", run_name="__main__", alter_sys=True)
    return reached.value.cli_args


@pytest.mark.parametrize("top_k", [0, 2, 32])
def test_score_centering_top_k_accepts_zero_or_at_least_two(top_k, monkeypatch):
    args = _validate(BASE + ["--algo.advantage.score_centering_top_k", str(top_k)], monkeypatch)
    assert args.algo.advantage.score_centering_top_k == top_k


@pytest.mark.parametrize("top_k", [-1, 1])
def test_score_centering_top_k_rejects_invalid_nonzero_values(top_k, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_ppo_ray"] + BASE + ["--algo.advantage.score_centering_top_k", str(top_k)])
    with pytest.raises(AssertionError, match="must be 0 \\(disabled\\) or >= 2"):
        runpy.run_module("openrlhf.cli.train_ppo_ray", run_name="__main__", alter_sys=True)
