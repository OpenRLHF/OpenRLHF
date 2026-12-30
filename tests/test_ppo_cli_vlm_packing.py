"""VLM runs must not end up with packing enabled.

``train_ppo_ray`` rejects ``--ds.packing_samples`` for image runs, because the packed
actor forward passes 1-D position_ids and the model then skips M-RoPE. But
``--train.dynamic_batch_enable`` and ``--ds.ring_attn_size > 1`` also turn packing on,
so the VLM check has to see the final value of ``packing_samples``.

These tests run the real ``__main__`` argument validation of ``train_ppo_ray`` on CPU.
``ray`` and the ``openrlhf.trainer.ray`` subtree are mocked (as in test_ray_env_vars.py),
and ``train()`` is stopped at its first ``get_strategy(args)`` call, which captures the
validated args.
"""

import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]

BASE = (
    "--actor.model_name_or_path dummy-model --reward.remote_url examples/python/math_reward_func.py "
    "--algo.advantage.estimator reinforce_baseline --rollout.n_samples_per_prompt 2 "
    "--vllm.num_engines 1 --ds.attn_implementation eager"
).split()
IMAGES = "--data.image_key images --data.max_images_per_prompt 1".split()
DYNAMIC_BATCH = "--train.dynamic_batch_enable --train.max_tokens_per_gpu 16384".split()
RING = "--ds.ring_attn_size 2".split()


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
    # Keep the real openrlhf.utils.config (hierarchize) but skip the torch/transformers imports.
    utils = types.ModuleType("openrlhf.utils")
    utils.__path__ = [str(ROOT / "openrlhf" / "utils")]
    utils.get_strategy = _stop_in_train
    monkeypatch.setitem(sys.modules, "openrlhf.utils", utils)
    monkeypatch.delitem(sys.modules, "openrlhf.utils.config", raising=False)
    monkeypatch.delitem(sys.modules, "openrlhf.cli.train_ppo_ray", raising=False)


def _validate(argv, monkeypatch):
    """Run the CLI validation and return the args train() would receive."""
    monkeypatch.setattr(sys, "argv", ["train_ppo_ray"] + argv)
    with pytest.raises(_ReachedTrain) as reached:
        runpy.run_module("openrlhf.cli.train_ppo_ray", run_name="__main__", alter_sys=True)
    return reached.value.cli_args


def test_vlm_recipe_without_packing_is_accepted(monkeypatch):
    args = _validate(BASE + IMAGES, monkeypatch)
    assert args.data.max_images_per_prompt == 1
    assert not args.ds.packing_samples
    assert args.ds.attn_implementation == "eager"


def test_text_only_dynamic_batch_still_enables_packing(monkeypatch):
    args = _validate(BASE + DYNAMIC_BATCH, monkeypatch)
    assert args.ds.packing_samples
    assert args.ds.attn_implementation == "flash_attention_2"


@pytest.mark.parametrize(
    "extra",
    [["--ds.packing_samples"], DYNAMIC_BATCH, RING],
    ids=["explicit_packing", "dynamic_batch", "ring_attn"],
)
def test_vlm_rejects_every_way_of_enabling_packing(extra, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_ppo_ray"] + BASE + IMAGES + extra)
    with pytest.raises((AssertionError, _ReachedTrain)) as outcome:
        runpy.run_module("openrlhf.cli.train_ppo_ray", run_name="__main__", alter_sys=True)
    if isinstance(outcome.value, _ReachedTrain):
        args = outcome.value.cli_args
        pytest.fail(
            "VLM run passed validation with "
            f"packing_samples={args.ds.packing_samples}, attn_implementation={args.ds.attn_implementation!r}"
        )
    assert "VLM training does not support --ds.packing_samples" in str(outcome.value)
