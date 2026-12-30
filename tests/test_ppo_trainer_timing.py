import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

import openrlhf.trainer.ppo_trainer as ppo_trainer_module
from openrlhf.trainer.ppo_trainer import BasePPOTrainer
from openrlhf.trainer.ppo_utils.experience import Experience


def _make_experience():
    return Experience(
        sequences=torch.tensor([[1, 2, 3, 4]]),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
        action_mask=torch.tensor([[0, 0, 1, 1]], dtype=torch.bool),
        rewards=torch.tensor([1.0]),
        response_length=torch.tensor([2]),
        truncated=torch.tensor([False]),
        total_length=torch.tensor([4.0]),
        info={"reward": torch.tensor([1.0])},
    )


def _make_trainer(monkeypatch, append_wait=0.0):
    """Build a BasePPOTrainer with all remote dependencies mocked out."""
    trainer = BasePPOTrainer.__new__(BasePPOTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        critic=SimpleNamespace(freezing_steps=0),
        rollout=SimpleNamespace(batch_size=1, n_samples_per_prompt=1),
    )
    trainer.kl_ctl = SimpleNamespace(value=0.0)

    trainer.experience_maker = MagicMock()
    trainer.experience_maker.make_experience_batch.return_value = [_make_experience()]

    trainer.tokenizer = MagicMock()
    trainer.tokenizer.decode.return_value = ["sample text"]

    trainer._compute_rollout_stats = lambda experiences: {"rollout/reward_mean": 1.0}

    trainer.actor_model_group = MagicMock()
    trainer.actor_model_group.async_run_method_batch.return_value = ["actor_ref"]
    trainer.critic_model_group = MagicMock()
    trainer.critic_model_group.async_run_method_batch.return_value = ["critic_ref"]

    trainer.ppo_train = MagicMock(return_value={"policy_loss": 0.5})
    trainer.broadcast_to_vllm = MagicMock()
    trainer.vllm_engines = None

    def fake_ray_get(refs):
        # Simulate the driver blocking on the actor/critic append calls.
        if append_wait:
            time.sleep(append_wait)
        return refs

    monkeypatch.setattr(ppo_trainer_module, "ray", SimpleNamespace(get=fake_ray_get))
    return trainer


def test_train_step_reports_all_phase_timings(monkeypatch):
    trainer = _make_trainer(monkeypatch)
    status, global_step = trainer.train_step([_make_experience()], 3)

    assert global_step == 4
    for key in ("timing/make_experience", "timing/append", "timing/ppo_train", "timing/broadcast"):
        assert key in status, f"missing timing key: {key}"
        assert isinstance(status[key], float)
        assert status[key] >= 0.0


def test_train_step_times_append_wait(monkeypatch):
    # The append phase must cover the blocking ray.get on the actor/critic
    # append dispatch, and must not leak into timing/ppo_train.
    trainer = _make_trainer(monkeypatch, append_wait=0.05)
    status, _ = trainer.train_step([_make_experience()], 0)

    assert status["timing/append"] >= 0.04
    assert status["timing/ppo_train"] < 0.04

    # The timed block dispatches the append method to both model groups.
    actor_call = trainer.actor_model_group.async_run_method_batch.call_args
    assert actor_call.kwargs["method_name"] == "append"
    critic_call = trainer.critic_model_group.async_run_method_batch.call_args
    assert critic_call.kwargs["method_name"] == "append"


def test_train_step_times_append_without_critic(monkeypatch):
    trainer = _make_trainer(monkeypatch)
    trainer.critic_model_group = None
    status, _ = trainer.train_step([_make_experience()], 0)

    assert "timing/append" in status
    assert status["timing/append"] >= 0.0
    trainer.critic_model_group is None
