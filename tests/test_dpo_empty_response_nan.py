from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Sequence, Split
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from openrlhf.datasets import RewardDataset
from openrlhf.models import Actor
from openrlhf.trainer.dpo_trainer import DPOTrainer


def _build_tokenizer():
    vocab = {"<pad>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4, "d": 5, "\n": 6, " ": 7}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = Sequence([Split("\n", "isolated"), Split(" ", "isolated")])
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>")


class _CpuEngineWrapper(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.global_steps = 0

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def backward(self, loss):
        loss.backward()

    def step(self):
        self.global_steps += 1


class _CpuDPOStrategy:
    ring_attn_group = None

    def __init__(self, args):
        self.args = args
        self.accumulated_gradient = 1
        self.backward_losses = []
        self.grad_norms = []

    def is_rank_0(self):
        return False

    def print(self, *args, **kwargs):
        pass

    def all_reduce(self, data, op="mean"):
        return data

    def backward(self, loss, model, optimizer):
        self.backward_losses.append(loss.item())
        loss.backward()

    def optimizer_step(self, optimizer, model, scheduler):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, "Expected non-empty gradients"
        total_sq = sum((g.float() ** 2).sum().item() for g in grads)
        self.grad_norms.append(total_sq**0.5)
        optimizer.step()
        optimizer.zero_grad()

    def get_grad_norm(self, model):
        return self.grad_norms[-1] if self.grad_norms else 0.0


def _build_dpo_dataset(tokenizer):
    raw = Dataset.from_list(
        [
            {"prompt": "a\n\n\n\n\n\n", "chosen": "\n\n", "rejected": "\n c d"},
        ]
    )
    args = SimpleNamespace(
        data=SimpleNamespace(
            prompt_key="prompt",
            chosen_key="chosen",
            rejected_key="rejected",
            apply_chat_template=False,
        )
    )
    return RewardDataset(
        raw, tokenizer, max_length=16, strategy=SimpleNamespace(args=args), is_dpo=True, num_processors=1
    )


def _make_trainer(dataset, tokenizer, *, nll_loss_coef=0.0, aux_loss_coef=0.0):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    policy_engine = _CpuEngineWrapper(LlamaForCausalLM(config).to(torch.float32))
    ref_engine = _CpuEngineWrapper(LlamaForCausalLM(config).to(torch.float32))
    model = Actor(policy_engine, packing_samples=False)
    ref_model = Actor(ref_engine, packing_samples=False)
    model.packing_samples = False
    ref_model.packing_samples = False

    args = SimpleNamespace(
        train=SimpleNamespace(batch_size=1, seed=42),
        model=SimpleNamespace(
            label_smoothing=0.0,
            ipo_enable=False,
            aux_loss_coef=aux_loss_coef,
            nll_loss_coef=nll_loss_coef,
        ),
        ds=SimpleNamespace(packing_samples=False),
        eval=SimpleNamespace(steps=-1),
        ckpt=SimpleNamespace(save_steps=-1, path="/tmp/unused", max_num=1, max_mem=100),
        logger=SimpleNamespace(
            wandb=SimpleNamespace(key=None, org=None, project="p", group="g", run_name="r"),
            tensorboard_dir=None,
        ),
    )
    strategy = _CpuDPOStrategy(args)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.0)
    scheduler.get_last_lr = lambda: [1e-2]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=dataset.collate_fn)

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        strategy=strategy,
        tokenizer=tokenizer,
        optim=optimizer,
        train_dataloader=loader,
        eval_dataloader=None,
        scheduler=scheduler,
        max_norm=1.0,
        beta=0.1,
        max_epochs=1,
    )
    return trainer, args, optimizer


def test_dpo_fit_and_forward_stay_finite_when_chosen_has_zero_response_tokens():
    tokenizer = _build_tokenizer()
    dataset = _build_dpo_dataset(tokenizer)
    chosen_ids, c_mask, _, _, prompt_lens = dataset.collate_fn([dataset[0]])
    # Trailing newlines stripped by RewardDataset leave chosen shorter than prompt_ids_len.
    assert prompt_lens == [7]
    assert chosen_ids.shape[1] < prompt_lens[0]

    for nll_coef in (0.0, 0.1):
        trainer, args, optimizer = _make_trainer(dataset, tokenizer, nll_loss_coef=nll_coef)
        captured = {}
        trainer.save_logs_and_checkpoints = (
            lambda _args, step, _bar, logs, _state, captured=captured: captured.setdefault(step, logs)
        )

        trainer.fit(args)

        assert 1 in captured
        assert torch.isfinite(torch.tensor(trainer.strategy.backward_losses[0]))
        assert torch.isfinite(torch.tensor(captured[1]["loss"]))
        assert torch.isfinite(torch.tensor(trainer.strategy.grad_norms[0]))
        for param in trainer.model.parameters():
            assert torch.isfinite(param).all()
        if nll_coef > 0.0:
            assert torch.isfinite(torch.tensor(captured[1]["nll_loss"]))
            assert captured[1]["nll_loss"] == pytest.approx(0.0)


def test_dpo_concatenated_forward_nll_loss_is_finite_for_zero_response_row():
    tokenizer = _build_tokenizer()
    dataset = _build_dpo_dataset(tokenizer)
    trainer, _, _ = _make_trainer(dataset, tokenizer, nll_loss_coef=0.1)
    chosen_ids, c_mask, reject_ids, r_mask, prompt_lens = dataset.collate_fn([dataset[0]])
    chosen_ids = chosen_ids.squeeze(1)
    c_mask = c_mask.squeeze(1)
    reject_ids = reject_ids.squeeze(1)
    r_mask = r_mask.squeeze(1)

    chosen_logps, rejected_logps, _, nll_loss = trainer.concatenated_forward(
        trainer.model, chosen_ids, c_mask, reject_ids, r_mask, prompt_lens
    )

    assert chosen_logps[0].item() == pytest.approx(0.0)
    assert torch.isfinite(rejected_logps).all()
    assert torch.isfinite(nll_loss)
    assert nll_loss.item() == pytest.approx(0.0)


def test_dpo_get_batch_logps_preserves_exact_means_for_mixed_batch():
    tokenizer = _build_tokenizer()
    trainer = DPOTrainer.__new__(DPOTrainer)
    trainer.tokenizer = tokenizer

    # Row 0 has prompt_len=4 and seq_len=3 (0 response tokens); Row 1 has 2 prompt + 3 response tokens
    # (after the [:, 1:] shift, loss_mask selects shifted logprob positions [1, 2, 3]).
    attention_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    per_token_logps = torch.tensor([[-0.1, -0.2, -0.3, -0.4], [-0.5, -1.0, -2.0, -3.0]])
    prompt_id_lens = [4, 2]

    sums, means = trainer._get_batch_logps(per_token_logps, attention_mask, prompt_id_lens)

    assert sums[0].item() == pytest.approx(0.0)
    assert means[0].item() == pytest.approx(0.0)
    assert sums[1].item() == pytest.approx(-6.0)
    assert means[1].item() == pytest.approx(-2.0)
