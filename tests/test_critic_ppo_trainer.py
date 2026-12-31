"""Offline CPU tests for CriticPPOTrainer token-weighted values and empty-action safety."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch


def _load_pkg_module(monkeypatch, pkg_name, pkg_dir, mod_name, rel_path):
    full_name = f"{pkg_name}.{mod_name}"
    spec = importlib.util.spec_from_file_location(full_name, pkg_dir / rel_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, full_name, module)
    spec.loader.exec_module(module)
    return module


def _load_critic_trainer_module(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "openrlhf"

    pkg_models = types.ModuleType("_critic_test_models")
    pkg_models.__path__ = [str(root / "models")]
    monkeypatch.setitem(sys.modules, "_critic_test_models", pkg_models)

    # Load real models.utils (with deepspeed stubbed if absent), models.loss, and utils.loss_utils.
    ds_stub = types.ModuleType("deepspeed")
    monkeypatch.setitem(sys.modules, "deepspeed", ds_stub)
    _load_pkg_module(monkeypatch, "_critic_test_models", root / "models", "utils", "utils.py")
    loss_mod = _load_pkg_module(monkeypatch, "_critic_test_models", root / "models", "loss", "loss.py")
    pkg_utils = types.ModuleType("openrlhf.utils")
    pkg_utils.__path__ = [str(root / "utils")]
    pkg_utils.get_tokenizer = MagicMock()
    pkg_utils.logging_utils = MagicMock()
    monkeypatch.setitem(sys.modules, "openrlhf.utils", pkg_utils)
    loss_utils_mod = _load_pkg_module(monkeypatch, "openrlhf.utils", root / "utils", "loss_utils", "loss_utils.py")

    pkg_ppo = types.ModuleType("openrlhf.trainer.ppo_utils")
    pkg_ppo.__path__ = [str(root / "trainer" / "ppo_utils")]
    pkg_ppo.NaiveReplayBuffer = MagicMock()
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ppo_utils", pkg_ppo)

    for name in (
        "deepspeed",
        "ray",
        "vllm",
        "vllm.distributed",
        "vllm.distributed.weight_transfer",
        "vllm.distributed.weight_transfer.ipc_engine",
        "vllm.distributed.weight_transfer.nccl_engine",
        "vllm.utils",
        "vllm.utils.network_utils",
        "openrlhf.models",
        "openrlhf.trainer.ray",
        "openrlhf.trainer.ray.launcher",
        "openrlhf.utils.deepspeed",
        "openrlhf.utils.deepspeed.deepspeed_utils",
        "openrlhf.utils.distributed_util",
        "openrlhf.utils.logging_utils",
        "openrlhf.utils.utils",
        "openrlhf.utils.vlm_utils",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())

    sys.modules["ray"].remote.side_effect = lambda obj=None, **_: (lambda cls: cls) if obj is None else obj
    sys.modules["vllm.distributed.weight_transfer"].WeightSource = object
    sys.modules["openrlhf.trainer.ray.launcher"].BaseModelActor = object
    sys.modules["openrlhf.models"].ValueLoss = loss_mod.ValueLoss
    sys.modules["openrlhf.models"].aggregate_loss = loss_mod.aggregate_loss
    monkeypatch.setitem(sys.modules, "openrlhf.models.utils", sys.modules["_critic_test_models.utils"])
    monkeypatch.setitem(sys.modules, "openrlhf.utils.loss_utils", loss_utils_mod)

    _load_pkg_module(
        monkeypatch, "openrlhf.trainer.ppo_utils", root / "trainer" / "ppo_utils", "experience", "experience.py"
    )
    pkg_ray = types.ModuleType("openrlhf.trainer.ray")
    pkg_ray.__path__ = [str(root / "trainer" / "ray")]
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ray", pkg_ray)
    return _load_pkg_module(
        monkeypatch, "openrlhf.trainer.ray", root / "trainer" / "ray", "ppo_critic", "ppo_critic.py"
    )


class _StubReplayBuffer(list):
    sample_batch_size = 1
    collate_fn = staticmethod(lambda batch: batch[0])

    def __init__(self, experiences, *, num_tokens, global_batch_size, sample_loss_scale, optimizer_step):
        super().__init__(experiences)
        self.dynamic_batch_num_tokens = num_tokens
        self.dynamic_global_batch_size = global_batch_size
        self.dynamic_sample_loss_scale = sample_loss_scale
        self.dynamic_optimizer_step = optimizer_step

    def setup_dynamic_batch(self, strategy):
        pass


def _make_dp_loss_batch_info(dp_size):
    def get_loss_batch_info(strategy, loss_mask, *, replay_buffer=None, step=None, dynamic_batch=False, **_):
        if dynamic_batch and replay_buffer is not None and step is not None:
            batch_num_tokens = torch.tensor(float(replay_buffer.dynamic_batch_num_tokens[step]))
            global_batch_size = torch.tensor(float(replay_buffer.dynamic_global_batch_size[step]))
        else:
            batch_num_tokens = loss_mask.sum().float()
            global_batch_size = (loss_mask.reshape(loss_mask.shape[0], -1).sum(dim=-1) > 0).sum().float()
        return {
            "dp_size": dp_size,
            "batch_num_tokens": batch_num_tokens,
            "global_batch_size": global_batch_size,
        }

    return get_loss_batch_info


def _make_critic_trainer(
    module,
    experiences,
    *,
    dynamic_batch=False,
    token_level_loss=True,
    dp_size=1,
    buffer_meta=None,
    all_reduce_fn=None,
    critic_fn=None,
    max_epochs=1,
):
    trainer_cls = module.CriticPPOTrainer
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.args = types.SimpleNamespace(
        train=types.SimpleNamespace(dynamic_batch_enable=dynamic_batch),
        ds=types.SimpleNamespace(tensor_parallel_size=1),
        actor=types.SimpleNamespace(aux_loss_coef=0.0),
    )
    trainer.strategy = MagicMock(
        ring_attn_group=None,
        accumulated_gradient=1,
        ds_device_mesh=None,
    )
    trainer.strategy.is_rank_0.return_value = False
    trainer.strategy.all_reduce.side_effect = all_reduce_fn or (lambda status: status)
    trainer.strategy.get_grad_norm.return_value = 0.0
    trainer.max_epochs = max_epochs
    trainer.aux_loss = False
    trainer.dataloader_pin_memory = False

    if buffer_meta is None:
        n = len(experiences)
        buffer_meta = {
            "num_tokens": [1.0] * n,
            "global_batch_size": [1.0] * n,
            "sample_loss_scale": [1.0] * n,
            "optimizer_step": [1] * n,
        }
    trainer.replay_buffer = _StubReplayBuffer(experiences, **buffer_meta)

    if critic_fn is None:

        def critic_fn(sequences, **_):
            return sequences.clone().requires_grad_(True), types.SimpleNamespace(aux_loss=0)

    trainer.critic = MagicMock(side_effect=critic_fn)
    trainer.critic_optim = None
    trainer.critic_scheduler = MagicMock(**{"get_last_lr.return_value": [0.0]})
    trainer.critic_loss_fn = sys.modules["_critic_test_models.loss"].ValueLoss(token_level_loss=token_level_loss)
    return trainer


def _make_experience(module, values, action_mask):
    return module.Experience(
        sequences=torch.as_tensor(values, dtype=torch.float32),
        attention_mask=torch.ones_like(torch.as_tensor(values, dtype=torch.long)),
        action_mask=torch.as_tensor(action_mask, dtype=torch.float32),
        values=torch.zeros_like(torch.as_tensor(values, dtype=torch.float32)),
        returns=torch.zeros_like(torch.as_tensor(values, dtype=torch.float32)),
    )


def _run_two_dp_ranks(monkeypatch, module, exp_rank0, exp_rank1, meta):
    t0 = _make_critic_trainer(module, [exp_rank0], dynamic_batch=True, dp_size=2, buffer_meta=meta)
    t1 = _make_critic_trainer(module, [exp_rank1], dynamic_batch=True, dp_size=2, buffer_meta=meta)
    emitted = []
    for tr in (t0, t1):
        tr.strategy.all_reduce.side_effect = lambda d: (emitted.append(dict(d)), d)[1]
        tr.ppo_train()
    p0, p1 = emitted
    avg = {k: 0.5 * (p0[k] + p1[k]) for k in p0}
    for tr in (t0, t1):
        tr.strategy.all_reduce.side_effect = lambda _d, a=avg: dict(a)
    return t0.ppo_train()


@pytest.mark.parametrize("dynamic_batch", [False, True])
@pytest.mark.parametrize("token_level_loss", [True, False])
def test_values_is_token_weighted_across_micro_batches(monkeypatch, dynamic_batch, token_level_loss):
    """status['values'] must weight micro-batches by action-token count, matching critic_loss."""
    module = _load_critic_trainer_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(module, "get_loss_batch_info", _make_dp_loss_batch_info(dp_size=1))

    experiences = [
        _make_experience(module, [[1.0, 2.0, 3.0], [4.0, 0.0, 0.0]], [[1, 1, 1], [1, 0, 0]]),
        _make_experience(module, [[5.0], [0.0]], [[1], [0]]),
    ]
    trainer = _make_critic_trainer(
        module,
        experiences,
        dynamic_batch=dynamic_batch,
        token_level_loss=token_level_loss,
        buffer_meta={
            "num_tokens": [5.0, 5.0],
            "global_batch_size": [3.0, 3.0],
            "sample_loss_scale": [2 / 3, 1 / 3],
            "optimizer_step": [0, 1],
        },
    )

    status = trainer.ppo_train()

    # True mean over the 5 action tokens [1, 2, 3, 4, 5] is 3.0 (unweighted micro-batch mean was 3.75).
    assert status["values"] == pytest.approx(3.0)


def test_values_is_token_weighted_across_dp_ranks(monkeypatch):
    """status['values'] must aggregate across DP ranks weighted by token count, not equally per rank."""
    module = _load_critic_trainer_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(module, "get_loss_batch_info", _make_dp_loss_batch_info(dp_size=2))

    # Rank 0: 2 tokens @ 1.0; Rank 1: 18 tokens @ 5.0 -> true global token mean is (2*1 + 18*5) / 20 = 4.6.
    meta = {"num_tokens": [20.0], "global_batch_size": [2.0], "sample_loss_scale": [1.0], "optimizer_step": [1]}
    exp_rank0 = _make_experience(module, [[1.0, 1.0]], [[1, 1]])
    exp_rank1 = _make_experience(module, [[5.0] * 18], [[1] * 18])

    status = _run_two_dp_ranks(monkeypatch, module, exp_rank0, exp_rank1, meta)
    assert status["values"] == pytest.approx(4.6)


def test_empty_action_micro_batch_on_one_rank_does_not_poison_dp_values(monkeypatch):
    """When one DP rank has 0 action tokens, its masked_mean must not poison global status['values'] with NaN."""
    module = _load_critic_trainer_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(module, "get_loss_batch_info", _make_dp_loss_batch_info(dp_size=2))

    meta = {"num_tokens": [6.0], "global_batch_size": [1.0], "sample_loss_scale": [1.0], "optimizer_step": [1]}
    exp_empty = _make_experience(module, [[0.0, 0.0, 0.0]], [[0, 0, 0]])
    exp_valid = _make_experience(module, [[4.0, 4.0, 4.0], [4.0, 4.0, 4.0]], [[1, 1, 1], [1, 1, 1]])

    status = _run_two_dp_ranks(monkeypatch, module, exp_empty, exp_valid, meta)
    assert torch.isfinite(torch.tensor(status["values"]))
    assert status["values"] == pytest.approx(4.0)


@pytest.mark.parametrize("dynamic_batch", [False, True])
@pytest.mark.parametrize("token_level_loss", [True, False])
def test_all_empty_action_window_keeps_critic_loss_and_weights_finite(monkeypatch, dynamic_batch, token_level_loss):
    """An optimizer window with zero action tokens must not produce NaN critic loss or corrupt weights."""
    module = _load_critic_trainer_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(module, "get_loss_batch_info", _make_dp_loss_batch_info(dp_size=1))

    class _TinyCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(3, 1, bias=False)
            torch.nn.init.ones_(self.head.weight)

        def forward(self, sequences, **_):
            return self.head(sequences).squeeze(-1), types.SimpleNamespace(aux_loss=0)

    critic = _TinyCritic()
    optimizer = torch.optim.SGD(critic.parameters(), lr=0.1)
    exp_empty = _make_experience(module, [[1.0, 2.0, 3.0]], [[0, 0, 0]])

    trainer = _make_critic_trainer(
        module,
        [exp_empty],
        dynamic_batch=dynamic_batch,
        token_level_loss=token_level_loss,
        buffer_meta={
            "num_tokens": [0.0],
            "global_batch_size": [0.0],
            "sample_loss_scale": [1.0],
            "optimizer_step": [1],
        },
        critic_fn=critic,
    )
    trainer.critic_optim = optimizer
    trainer.strategy.backward.side_effect = lambda loss, model, optim: loss.backward()
    trainer.strategy.optimizer_step.side_effect = lambda optim, *a, **kw: (optim.step(), optim.zero_grad())

    status = trainer.ppo_train()

    assert torch.isfinite(torch.tensor(status["critic_loss"]))
    assert torch.isfinite(torch.tensor(status["values"]))
    assert status["critic_loss"] == pytest.approx(0.0)
    assert status["values"] == pytest.approx(0.0)
    assert torch.isfinite(critic.head.weight).all()
    trainer.strategy.optimizer_step.assert_called_once()


def test_training_step_accepts_none_normalizers_in_loss_batch_info(monkeypatch):
    """Explicit None normalizers in loss_batch_info must not fail with TypeError."""
    module = _load_critic_trainer_module(monkeypatch)
    exp = _make_experience(module, [[2.0, 4.0]], [[1, 1]])
    trainer = _make_critic_trainer(module, [exp], dynamic_batch=False, token_level_loss=True)

    status = trainer.training_step(exp, 0, {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None})

    assert torch.isfinite(torch.tensor(status["critic_loss"]))
    assert status["values"] == pytest.approx(3.0)
