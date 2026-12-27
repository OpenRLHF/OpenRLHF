"""CPU regression tests for default update-step inference in DPOTrainer and RewardModelTrainer."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn


def _load_trainer_module(monkeypatch, name, filename):
    monkeypatch.setitem(
        sys.modules,
        "openrlhf.models",
        SimpleNamespace(
            DPOLoss=MagicMock(),
            LogExpLoss=MagicMock(),
            PairWiseLoss=MagicMock(),
            get_llm_for_sequence_regression=MagicMock(),
        ),
    )

    class _FakeSampler:
        def __init__(self, size, calls):
            self.size = size
            self.calls = calls

        def __len__(self):
            return self.size

        def __iter__(self):
            return iter(range(self.size))

        def set_epoch(self, epoch, consumed_samples=0):
            self.calls.append((epoch, consumed_samples))

    monkeypatch.setitem(
        sys.modules,
        "openrlhf.utils.distributed_sampler",
        SimpleNamespace(DistributedSampler=_FakeSampler),
    )

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / "openrlhf" / "trainer" / filename)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "tqdm", MagicMock())
    return module, _FakeSampler


def _make_trainer(monkeypatch, trainer_name, *, num_batches, gas, epochs, consumed_calls):
    filename = "dpo_trainer.py" if trainer_name == "dpo" else "rm_trainer.py"
    module, fake_sampler_cls = _load_trainer_module(monkeypatch, f"_test_{trainer_name}_steps", filename)

    strategy = MagicMock(accumulated_gradient=gas)
    strategy.is_rank_0.return_value = False
    strategy.all_reduce.side_effect = lambda d: d
    args = strategy.args
    args.train.batch_size = 2 * gas
    args.eval.steps = -1
    args.ckpt.save_steps = -1
    args.logger.logging_steps = 100
    args.logger.wandb.key = None
    args.logger.tensorboard_dir = None
    args.model.aux_loss_coef = 0.0
    args.model.nll_loss_coef = 0.0
    args.model.label_smoothing = 0.0
    args.model.ipo_enable = False
    args.model.margin_loss_enable = False
    args.model.compute_fp32_loss_enable = False

    ids = torch.ones(num_batches, 1, 1)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(ids, ids, ids, ids, ids),
        sampler=fake_sampler_cls(num_batches, consumed_calls),
    )
    kwargs = {
        "model": nn.Linear(1, 1),
        "strategy": strategy,
        "optim": None,
        "train_dataloader": loader,
        "eval_dataloader": [1],
        "scheduler": MagicMock(),
        "tokenizer": None,
        "max_epochs": epochs,
    }
    kwargs["scheduler"].get_last_lr.return_value = [1e-4]

    if trainer_name == "dpo":
        trainer = module.DPOTrainer(**kwargs, ref_model=nn.Linear(1, 1), beta=1.0)
        trainer.concatenated_forward = lambda *_: (torch.ones(1), torch.zeros(1), None, None)
    else:
        trainer = module.RewardModelTrainer(**kwargs)
        trainer.concatenated_forward = lambda *_: (torch.ones(1), torch.zeros(1), None)

    trainer.loss_fn = lambda *_: (
        (torch.tensor(0.5), torch.tensor(1.0), torch.tensor(0.0)) if trainer_name == "dpo" else torch.tensor(0.5)
    )
    return trainer, args


@pytest.mark.parametrize("trainer_name", ["rm", "dpo"])
def test_default_eval_steps_uses_optimizer_updates_per_epoch(monkeypatch, trainer_name):
    consumed_calls = []
    trainer, args = _make_trainer(
        monkeypatch, trainer_name, num_batches=4, gas=2, epochs=2, consumed_calls=consumed_calls
    )
    eval_steps = []
    trainer.evaluate = lambda loader, steps=0: eval_steps.append(steps)

    trainer.fit(args)

    assert args.eval.steps == 2
    assert eval_steps == [2, 4]


@pytest.mark.parametrize("trainer_name", ["rm", "dpo"])
def test_resume_infers_epoch_and_sample_offset_from_update_steps(monkeypatch, trainer_name):
    consumed_calls = []
    trainer, args = _make_trainer(
        monkeypatch, trainer_name, num_batches=4, gas=2, epochs=3, consumed_calls=consumed_calls
    )
    trainer.evaluate = lambda *_, **__: None

    # batch_size=4, 2 optimizer updates/epoch => 8 samples/epoch; 12 consumed = epoch 1, offset 4.
    trainer.fit(args, consumed_samples=12)

    assert consumed_calls == [(1, 4), (2, 0)]


@pytest.mark.parametrize("trainer_name", ["rm", "dpo"])
def test_dataset_smaller_than_batch_size_raises(monkeypatch, trainer_name):
    consumed_calls = []
    trainer, args = _make_trainer(
        monkeypatch, trainer_name, num_batches=1, gas=2, epochs=1, consumed_calls=consumed_calls
    )

    with pytest.raises(ValueError, match="num_update_steps_per_epoch must be positive"):
        trainer.fit(args)
