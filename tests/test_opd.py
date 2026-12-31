"""CPU tests for sampled on-policy distillation."""

import runpy
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.test_group_norm_advantage import Experience, RemoteExperienceMaker, _make_args, _maker_module
from tests.test_loss_aggregation import _loss_module

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def maker():
    args = _make_args(2)
    args.algo.advantage.estimator = "opd"
    args.algo.opd_teacher_coef = 2.0
    args.algo.opd_reward_coef = 0.0
    args.algo.kl = SimpleNamespace(use_loss=False, estimator="k1")
    args.ds = SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1)
    args.train = SimpleNamespace(colocate_all=False, colocate_actor_ref=False)
    return RemoteExperienceMaker(MagicMock(), None, None, MagicMock(), None, SimpleNamespace(args=args), None)


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_sampled_opd(maker, monkeypatch, weight):
    maker.args.algo.opd_reward_coef = weight
    monkeypatch.setattr(_maker_module, "ray", SimpleNamespace(put=lambda x: x, get=lambda x: x))
    old = torch.full((2, 4), -1.0)
    teacher = torch.tensor([[-3.0, -0.5, -1.5, -2.0], [-0.5, -2.0, -0.5, -3.0]])
    maker.actor_model_group.async_run_method_batch.return_value = [[old]]
    maker.initial_model_group.async_run_method_batch.return_value = [[teacher]]
    mask = torch.tensor([[False, True, True, False], [True, False, True, False]])
    rewards = torch.tensor([1.0, -2.0])
    sample = Experience(sequences=torch.ones(2, 5), action_mask=mask, rewards=rewards if weight else None)
    (exp,) = maker.compute_advantages_and_returns(maker.make_experience([sample]))
    expected = (2 * (teacher - old) + weight * rewards[:, None]) * mask
    assert torch.equal(exp.advantages, expected)
    assert torch.equal(exp.info["reward"], rewards if weight else expected.sum(-1) / mask.sum(-1))


def test_missing_teacher(maker):
    with pytest.raises(ValueError, match="base_action_log_probs"):
        maker.compute_advantages_and_returns([Experience()])


def test_policy_step_moves_sampled_log_probs_toward_teacher(maker):
    logits = torch.zeros(1, 4, 2, requires_grad=True)
    logp = logits.log_softmax(-1)[..., 0]
    teacher = torch.tensor([[-1.0, -0.2, -1.2, -0.1]])
    mask = torch.tensor([[False, True, True, False]])
    exp = Experience(action_log_probs=logp.detach(), base_action_log_probs=teacher, action_mask=mask)
    maker.compute_advantages_and_returns([exp])
    loss, *_ = _loss_module.PolicyLoss()(logp, exp.action_log_probs, exp.advantages, mask)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    updated = (logits - 0.1 * logits.grad).log_softmax(-1)[..., 0]
    assert ((updated - teacher).abs()[mask] < (logp - teacher).abs()[mask]).all()
    assert torch.equal(updated[~mask], logp[~mask])


@pytest.mark.parametrize("estimator", ["gae", "reinforce", "group_norm"])
def test_existing_estimators(maker, estimator):
    maker.advantage_estimator = maker.args.algo.advantage.estimator = estimator
    maker.args.algo.advantage.lambd = 1.0
    maker.args.algo.advantage.no_std_norm = True
    maker.kl_ctl = SimpleNamespace(value=0.0)
    exp = Experience(
        index=[0, 1],
        rewards=torch.tensor([1.0, 3.0]),
        values=torch.zeros(2, 3),
        action_mask=torch.ones(2, 3, dtype=torch.bool),
        kl=torch.zeros(2, 3),
    )
    maker.compute_advantages_and_returns([exp])
    expected = torch.tensor([-1.0, 1.0])
    if estimator == "group_norm":
        expected /= exp.rewards.std()
    assert torch.equal(exp.advantages, expected[:, None].expand(-1, 3))


@pytest.mark.parametrize(
    "override, error",
    [
        ([], None),
        (["--ref.model_name_or_path", ""], "frozen teacher"),
        (["--algo.kl.init_coef", "0.1"], "init_coef"),
        (["--algo.opd_teacher_coef", "nan"], "finite weights"),
        (["--algo.opd_reward_coef", "1"], "Hybrid OPD"),
    ],
)
def test_opd_recipe(monkeypatch, override, error):
    script = ROOT / "examples/scripts/train_opd_ray.sh"
    subprocess.run(["bash", "-n", script], check=True)
    command = shlex.split(script.read_text().split("python3 -m ")[1].replace("\\\n", ""))
    monkeypatch.setattr(sys, "argv", command[:-1] + override)  # drop "$@"
    for name in (
        "ray",
        "ray.util.placement_group",
        "openrlhf.trainer.ray",
        "openrlhf.trainer.ray.launcher",
        "openrlhf.trainer.ray.ppo_actor",
        "openrlhf.trainer.ray.ppo_critic",
        "openrlhf.trainer.ppo_trainer",
        "openrlhf.utils",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    config = runpy.run_path(str(ROOT / "openrlhf/utils/config.py"))
    monkeypatch.setitem(sys.modules, "openrlhf.utils.config", SimpleNamespace(hierarchize=config["hierarchize"]))
    path = str(ROOT / "openrlhf/cli/train_ppo_ray.py")
    if error:
        with pytest.raises(ValueError, match=error):
            runpy.run_path(path, run_name="__main__")
        return
    cli = runpy.run_path(path, run_name="__main__")
    args = cli["args"]
    assert args.algo.advantage.estimator == "opd" and args.algo.kl.init_coef == 0
    assert args.critic.model_name_or_path is None and args.algo.opd_reward_coef == 0
    assert cli["RayActorGroup"].call_count == 2
    assert (
        cli["RayActorGroup"].return_value.async_init_model_from_pretrained.call_args.args[1]
        == args.ref.model_name_or_path
    )
