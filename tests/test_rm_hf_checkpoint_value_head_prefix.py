import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import openrlhf.utils.deepspeed.deepspeed as deepspeed_mod
from openrlhf.models.model import get_llm_for_sequence_regression
from openrlhf.trainer.rm_trainer import RewardModelTrainer
from openrlhf.utils.deepspeed import DeepspeedStrategy


def _build_tiny_base_model(tmp_path):
    base_dir = tmp_path / "base"
    vocab = {f"tok{i}": i for i in range(63)}
    vocab["<eos>"] = 63
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="tok0"))
    tok_obj.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok_obj, eos_token="<eos>", pad_token="<eos>")

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base_model = LlamaForCausalLM(cfg)
    base_model.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)
    return str(base_dir), tokenizer


class _DummyProgressBar:
    def __init__(self, *args, **kwargs):
        pass

    def set_postfix(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass


def _make_strategy(args):
    strategy = DeepspeedStrategy(
        seed=42,
        micro_train_batch_size=1,
        train_batch_size=1,
        zero_stage=2,
        args=args,
    )
    strategy.accumulated_gradient = 1
    return strategy


def _make_args():
    return SimpleNamespace(
        ds=SimpleNamespace(
            param_dtype="bf16",
            adam_offload=False,
            zpg=1,
            use_universal_ckpt=False,
            grad_accum_dtype=None,
            overlap_comm=False,
            deepcompile=False,
            tensor_parallel_size=1,
            ring_attn_size=1,
            zero_stage=2,
            packing_samples=False,
            value_head_prefix="value_head",
        ),
        train=SimpleNamespace(dynamic_batch_enable=False),
        model=SimpleNamespace(
            aux_loss_coef=0.0,
            margin_loss_enable=False,
            compute_fp32_loss_enable=False,
        ),
        logger=SimpleNamespace(
            wandb=SimpleNamespace(
                key=None,
                org=None,
                project="test_rm",
                group=None,
                run_name="rm_test",
            ),
            tensorboard_dir=None,
            logging_steps=1,
        ),
        ckpt=SimpleNamespace(
            path="",
            save_steps=1,
            max_num=3,
            max_mem=100,
        ),
        eval=SimpleNamespace(steps=-1),
    )


@pytest.mark.parametrize("lora_rank", [0, 2])
def test_save_hf_checkpoint_persists_value_head_prefix_for_reload(monkeypatch, tmp_path, lora_rank):
    monkeypatch.setattr(deepspeed_mod, "torch_dist_barrier_and_cuda_sync", lambda: None)
    monkeypatch.setattr("openrlhf.trainer.rm_trainer.tqdm", _DummyProgressBar)

    base_dir, tokenizer = _build_tiny_base_model(tmp_path)
    args = _make_args()
    args.ckpt.path = str(tmp_path / "ckpts")
    strategy = _make_strategy(args)

    rm = get_llm_for_sequence_regression(
        base_dir,
        "reward",
        param_dtype="bf16",
        lora_rank=lora_rank,
        lora_alpha=4,
        attn_implementation="eager",
        init_value_head=True,
        value_head_prefix="value_head",
    )
    with torch.no_grad():
        rm.value_head.weight.copy_(
            torch.linspace(-0.5, 0.5, rm.value_head.weight.numel()).reshape_as(rm.value_head.weight)
        )
    assert not hasattr(rm.config, "value_head_prefix")

    trainer = RewardModelTrainer(
        model=rm,
        strategy=strategy,
        optim=None,
        train_dataloader=None,
        eval_dataloader=None,
        scheduler=None,
        tokenizer=tokenizer,
        loss="sigmoid",
        disable_ds_ckpt=True,
        save_hf_ckpt=True,
    )
    trainer.num_update_steps_per_epoch = 1
    trainer.save_logs_and_checkpoints(
        args, global_step=1, step_bar=_DummyProgressBar(), logs_dict={}, client_states={}
    )

    hf_ckpt_dir = tmp_path / "ckpts" / "global_step1_hf"
    with open(hf_ckpt_dir / "config.json") as f:
        saved_cfg = json.load(f)
    assert saved_cfg.get("value_head_prefix") == "value_head"

    if lora_rank > 0:
        # PEFT save_pretrained writes adapter weights + config.json; AutoConfig reads value_head_prefix back.
        reloaded_cfg = AutoConfig.from_pretrained(str(hf_ckpt_dir))
        assert getattr(reloaded_cfg, "value_head_prefix", "score") == "value_head"
        return

    # Full HF checkpoint reload with default value_head_prefix="score" (e.g. serve_rm / train_ppo_ray)
    reloaded = get_llm_for_sequence_regression(
        str(hf_ckpt_dir),
        "reward",
        param_dtype="bf16",
        attn_implementation="eager",
        value_head_prefix="score",
    )
    assert hasattr(reloaded, "value_head")
    assert not hasattr(reloaded, "score")
    assert torch.allclose(reloaded.value_head.weight, rm.value_head.weight, atol=1e-6)

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    rm.eval()
    reloaded.eval()
    with torch.no_grad():
        expected_reward = rm(input_ids, attention_mask=attention_mask)
        actual_reward = reloaded(input_ids, attention_mask=attention_mask)
    assert torch.allclose(actual_reward, expected_reward, atol=1e-6)


def test_save_hf_checkpoint_falls_back_to_args_value_head_prefix(monkeypatch, tmp_path):
    monkeypatch.setattr(deepspeed_mod, "torch_dist_barrier_and_cuda_sync", lambda: None)
    monkeypatch.setattr("openrlhf.trainer.rm_trainer.tqdm", _DummyProgressBar)

    args = _make_args()
    args.ds.value_head_prefix = "custom_rm_head"
    args.ckpt.path = str(tmp_path / "ckpts")
    strategy = _make_strategy(args)

    saved_configs = []

    class _WrappedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.module = torch.nn.Linear(4, 1, bias=False)
            self.module.config = SimpleNamespace(to_dict=lambda: {})

    class _CaptureStrategy:
        accumulated_gradient = 1

        def __init__(self, inner):
            self._inner = inner
            self.args = inner.args
            self.save_calls = 0

        def is_rank_0(self):
            return True

        def print(self, *args, **kwargs):
            pass

        def _unwrap_model(self, model):
            return self._inner._unwrap_model(model)

        def save_model(self, model, tokenizer, save_path):
            self.save_calls += 1
            unwrapped = self._unwrap_model(model)
            saved_configs.append(unwrapped.config.value_head_prefix)

    trainer = RewardModelTrainer(
        model=_WrappedModel(),
        strategy=_CaptureStrategy(strategy),
        optim=None,
        train_dataloader=None,
        eval_dataloader=None,
        scheduler=None,
        tokenizer=None,
        disable_ds_ckpt=True,
        save_hf_ckpt=True,
    )
    trainer.num_update_steps_per_epoch = 1
    trainer.save_logs_and_checkpoints(
        args, global_step=2, step_bar=_DummyProgressBar(), logs_dict={}, client_states={}
    )

    assert saved_configs == ["custom_rm_head"]
