import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from openrlhf.models import loss as loss_mod
from openrlhf.models import utils as model_utils_mod
from openrlhf.trainer.ppo_utils.experience import Experience, split_experience_batch
from openrlhf.trainer.ppo_utils.replay_buffer import NaiveReplayBuffer
from openrlhf.utils import loss_utils as loss_utils_mod


def _load_ppo_actor_module(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for mod_name in (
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
        "openrlhf.trainer.ppo_utils",
        "openrlhf.trainer.ray",
        "openrlhf.trainer.ray.launcher",
        "openrlhf.utils",
        "openrlhf.utils.deepspeed",
        "openrlhf.utils.deepspeed.deepspeed_utils",
        "openrlhf.utils.distributed_util",
        "openrlhf.utils.logging_utils",
        "openrlhf.utils.vlm_utils",
    ):
        monkeypatch.setitem(sys.modules, mod_name, MagicMock())
    sys.modules["ray"].remote.side_effect = lambda obj=None, **_: (lambda cls: cls) if obj is None else obj
    sys.modules["vllm.distributed.weight_transfer"].WeightSource = object
    sys.modules["openrlhf.trainer.ray.launcher"].BaseModelActor = object
    for name in ("PolicyLoss", "aggregate_loss"):
        setattr(sys.modules["openrlhf.models"], name, getattr(loss_mod, name))
    monkeypatch.setitem(sys.modules, "openrlhf.models.utils", model_utils_mod)
    monkeypatch.setitem(sys.modules, "openrlhf.utils.loss_utils", loss_utils_mod)

    mod_name = "openrlhf.trainer.ray._ppo_actor_empty_mask_test"
    spec = importlib.util.spec_from_file_location(mod_name, root / "openrlhf/trainer/ray/ppo_actor.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: "cpu")
    return module


class _FakeEngine:
    def __init__(self, lr: float = 1e-3):
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.SGD([self.weight], lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)

    def backward(self, loss):
        loss.backward()

    def step(self):
        self.optimizer.step()
        self.optimizer.zero_grad()


class _FakeActor(torch.nn.Module):
    def __init__(self, engine):
        super().__init__()
        self.model = engine

    def forward(self, sequences, action_mask, **kwargs):
        log_probs = self.model.weight * torch.full_like(action_mask, -1.0, dtype=torch.float32)
        return log_probs, SimpleNamespace(entropy=torch.ones_like(sequences, dtype=torch.float32))


def _make_trainer(
    monkeypatch, samples, *, micro_batch_size: int, gas: int, token_level_loss: bool = True, lr: float = 0.0
):
    module = _load_ppo_actor_module(monkeypatch)
    engine = _FakeEngine(lr=lr)
    trainer = module.ActorPPOTrainer.__new__(module.ActorPPOTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        ds=SimpleNamespace(tensor_parallel_size=1),
        actor=SimpleNamespace(entropy_coef=0.0, aux_loss_coef=0),
        algo=SimpleNamespace(
            kl=SimpleNamespace(use_loss=True, init_coef=0.1, estimator="k1", unbiased_gradient=False, ref="model")
        ),
    )
    trainer.strategy = SimpleNamespace(
        accumulated_gradient=gas,
        ring_attn_group=object(),
        is_rank_0=lambda: False,
        all_reduce=lambda data, op="mean": data,
        backward=lambda loss, model, optim: model.model.backward(loss),
        optimizer_step=lambda optim, model, scheduler, name="actor": model.model.step(),
        get_grad_norm=lambda model: 0.0,
    )
    trainer.actor = _FakeActor(engine)
    trainer.actor_optim = engine.optimizer
    trainer.actor_scheduler = engine.scheduler
    trainer.ema_model = None
    trainer.max_epochs = 1
    trainer.dataloader_pin_memory = False
    trainer.aux_loss = False
    trainer.actor_loss_fn = loss_mod.PolicyLoss(token_level_loss=token_level_loss)

    buf = NaiveReplayBuffer(sample_batch_size=micro_batch_size, limit=0, cpu_offload=False, dynamic_batch=False)
    buf.items = samples
    trainer.replay_buffer = buf
    return trainer


def _make_sample(
    sample_id: int, *, has_actions: bool, reward: float, advantage: float, resp_len: int = 2
) -> Experience:
    actual_len = resp_len if has_actions else 0
    batch = Experience(
        sequences=torch.tensor([[sample_id, 1, 2]], dtype=torch.long),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        action_mask=torch.tensor([[has_actions, has_actions]], dtype=torch.bool),
        action_log_probs=torch.zeros((1, 2), dtype=torch.float32),
        base_action_log_probs=torch.zeros((1, 2), dtype=torch.float32),
        advantages=torch.full((1, 2), advantage, dtype=torch.float32),
        rewards=torch.tensor([reward], dtype=torch.float32),
        response_length=torch.tensor([actual_len], dtype=torch.long),
        total_length=torch.tensor([3], dtype=torch.float32),
        info={"reward": torch.tensor([reward], dtype=torch.float32)},
    )
    return split_experience_batch(batch)[0]


@pytest.mark.parametrize("micro_batch_size,gas", [(1, 4), (2, 2)])
def test_ppo_train_handles_empty_action_mask_across_microbatch_sizes(monkeypatch, micro_batch_size, gas):
    samples = [
        _make_sample(0, has_actions=True, reward=4.0, advantage=-1.0, resp_len=10),
        _make_sample(1, has_actions=False, reward=0.0, advantage=0.0, resp_len=0),
        _make_sample(2, has_actions=True, reward=4.0, advantage=-3.0, resp_len=10),
        _make_sample(3, has_actions=True, reward=4.0, advantage=-2.0, resp_len=10),
    ]
    trainer = _make_trainer(monkeypatch, samples, micro_batch_size=micro_batch_size, gas=gas, token_level_loss=False)

    status = trainer.ppo_train(kl_ctl=0.0)

    assert status["policy_loss"] == pytest.approx((0.8 + 2.4 + 1.6) / 3)
    assert status["ppo_kl"] == pytest.approx(1.0)
    assert status["ppo_clip_ratio"] == pytest.approx(1.0)
    assert status["reward"] == pytest.approx(3.0)
    assert status["response_length"] == pytest.approx(7.5)


def test_ppo_train_empty_rank_does_not_poison_dp_all_reduce_with_nan(monkeypatch):
    rank0_empty = [_make_sample(0, has_actions=False, reward=0.0, advantage=0.0)]
    trainer = _make_trainer(monkeypatch, rank0_empty, micro_batch_size=1, gas=1)
    rank1_reduced = {
        "_num_action_tokens": 2.0,
        "_num_samples": 1.0,
        "policy_loss": 0.8 * 2.0,
        "entropy_loss": 1.0 * 2.0,
        "ppo_clip_ratio": 1.0 * 2.0,
        "ppo_kl": 1.0 * 2.0,
        "kl": -1.0 * 2.0,
        "logprobs_diff": -1.0 * 2.0,
        "reward": 2.0 * 1.0,
        "response_length": 2.0 * 1.0,
        "total_length": 3.0 * 1.0,
    }
    trainer.strategy.all_reduce = lambda data, op="mean": {
        k: (v + rank1_reduced.get(k, 0.0)) / 2.0 for k, v in data.items()
    }

    status = trainer.ppo_train(kl_ctl=0.1)

    for key in ("policy_loss", "ppo_kl", "ppo_clip_ratio", "kl", "logprobs_diff", "reward"):
        assert math.isfinite(status[key]), f"{key} became non-finite: {status[key]}"
    assert status["ppo_kl"] == pytest.approx(1.0)
    assert status["ppo_clip_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("token_level_loss", [True, False])
def test_ppo_train_all_empty_action_masks_keeps_weights_and_metrics_finite(monkeypatch, token_level_loss):
    samples = [
        _make_sample(0, has_actions=False, reward=0.0, advantage=0.0),
        _make_sample(1, has_actions=False, reward=0.0, advantage=0.0),
    ]
    trainer = _make_trainer(
        monkeypatch, samples, micro_batch_size=1, gas=2, token_level_loss=token_level_loss, lr=1e-2
    )

    status = trainer.ppo_train(kl_ctl=0.1)

    assert status["policy_loss"] == 0.0
    assert status["kl"] == 0.0
    assert status["entropy_loss"] == 0.0
    assert trainer.actor.model.weight.item() == pytest.approx(1.0)
