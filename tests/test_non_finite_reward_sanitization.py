import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch


def _load_utils():
    sys.modules.setdefault("deepspeed", types.ModuleType("deepspeed"))
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("openrlhf_models_utils", root / "openrlhf" / "models" / "utils.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_experience_maker(utils_mod):
    root = Path(__file__).resolve().parents[1]
    for name in [
        "openrlhf",
        "openrlhf.models",
        "openrlhf.trainer",
        "openrlhf.trainer.ppo_utils",
        "openrlhf.trainer.ray",
        "openrlhf.utils",
    ]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(root / name.replace(".", "/"))]
        sys.modules.setdefault(name, pkg)

    sys.modules.setdefault("ray", types.ModuleType("ray"))
    sys.modules["openrlhf.models.utils"] = utils_mod

    fake_logging = types.ModuleType("openrlhf.utils.logging_utils")
    fake_logging.init_logger = lambda name: SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    sys.modules["openrlhf.utils.logging_utils"] = fake_logging

    fake_exp = types.ModuleType("openrlhf.trainer.ppo_utils.experience")
    fake_exp.Experience = object
    sys.modules["openrlhf.trainer.ppo_utils.experience"] = fake_exp

    fake_lp = types.ModuleType("openrlhf.trainer.ppo_utils.length_penalty")
    fake_lp.apply_length_penalties = lambda *a, **k: None
    sys.modules["openrlhf.trainer.ppo_utils.length_penalty"] = fake_lp

    fake_launcher = types.ModuleType("openrlhf.trainer.ray.launcher")
    fake_launcher.RayActorGroup = object
    sys.modules["openrlhf.trainer.ray.launcher"] = fake_launcher

    fake_seq = types.ModuleType("openrlhf.utils.seqlen_balancing")
    fake_seq.ceildiv = lambda a, b: (a + b - 1) // b
    fake_seq.get_minimum_num_micro_batch_size = lambda *a, **k: 1
    fake_seq.get_seqlen_balanced_partitions = lambda *a, **k: []
    sys.modules["openrlhf.utils.seqlen_balancing"] = fake_seq

    spec = importlib.util.spec_from_file_location(
        "openrlhf.trainer.ppo_utils.experience_maker",
        root / "openrlhf" / "trainer" / "ppo_utils" / "experience_maker.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RemoteExperienceMaker


def test_compute_reward_sanitizes_nan_when_clipped():
    utils_mod = _load_utils()
    r = torch.tensor([float("nan"), float("inf"), float("-inf"), 0.5])
    kl = torch.zeros(4, 3)
    action_mask = torch.ones(4, 3)
    out = utils_mod.compute_reward(r, kl_coef=0.0, kl=kl, action_mask=action_mask, reward_clip_range=(-1.0, 1.0))
    assert torch.isfinite(out).all()
    assert out[0, -1].item() == 0.0
    assert out[1, -1].item() == 1.0
    assert out[2, -1].item() == -1.0
    assert out[3, -1].item() == 0.5


def test_compute_advantages_and_returns_isolates_non_finite_advantages():
    utils_mod = _load_utils()
    RemoteExperienceMaker = _load_experience_maker(utils_mod)

    maker = RemoteExperienceMaker.__new__(RemoteExperienceMaker)
    maker.args = SimpleNamespace(
        reward=SimpleNamespace(clip_range=None),
        rollout=SimpleNamespace(n_samples_per_prompt=1),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(estimator="reinforce", gamma=1.0, lambd=1.0, no_std_norm=False),
            kl=SimpleNamespace(init_coef=0.0, use_loss=True),
        ),
    )
    maker.strategy = SimpleNamespace(args=maker.args)
    maker.advantage_estimator = "reinforce"
    maker.kl_ctl = SimpleNamespace(value=0.0)

    exp_nan = SimpleNamespace(
        index=[0],
        rewards=torch.tensor([float("nan")]),
        scores=torch.tensor([0.0]),
        kl=torch.zeros(1, 2),
        action_mask=torch.ones(1, 2),
        values=None,
        info={},
    )
    exp_ok = SimpleNamespace(
        index=[1],
        rewards=torch.tensor([2.0]),
        scores=torch.tensor([2.0]),
        kl=torch.zeros(1, 2),
        action_mask=torch.ones(1, 2),
        values=None,
        info={},
    )

    out = RemoteExperienceMaker.compute_advantages_and_returns(maker, [exp_nan, exp_ok])
    assert torch.isfinite(out[0].advantages).all()
    assert torch.isfinite(out[1].advantages).all()
    assert torch.all(out[0].advantages == 0.0)
