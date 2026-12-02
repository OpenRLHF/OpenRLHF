import pytest
from huggingface_hub import constants
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from openrlhf.cli.lora_combiner import apply_lora


@pytest.mark.parametrize("save_tokenizer", [True, False], ids=["training-tokenizer", "weights-only"])
@pytest.mark.parametrize("cached", [False, True], ids=["local", "hub-cache"])
def test_policy_merge_preserves_tokenizer(tmp_path, monkeypatch, save_tokenizer, cached):
    base_path, adapter_path, output_path = (tmp_path / name for name in ("base", "adapter", "merged"))
    config = LlamaConfig(vocab_size=4, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
    model = LlamaForCausalLM(config)
    model.save_pretrained(base_path)
    adapter = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"]))
    adapter.save_pretrained(adapter_path)

    vocab = {"unk": 0, "eos": 1, "base": 2, "trained": 3}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="unk")), eos_token="eos")
    tokenizer.chat_template = "{{ 'base' }}"
    tokenizer.save_pretrained(base_path)
    if save_tokenizer:
        tokenizer.chat_template = "{{ 'trained' }}"
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(adapter_path)

    adapter_id = str(adapter_path)
    if cached:
        # A PEFT checkpoint can include its tokenizer without a copy of the base model config.
        adapter_id = "test/policy-adapter"
        cache = tmp_path / "hub"
        storage = cache / "models--test--policy-adapter"
        commit = "a" * 40
        (storage / "refs").mkdir(parents=True)
        (storage / "refs" / "main").write_text(commit)
        (storage / "snapshots").mkdir()
        adapter_path.rename(storage / "snapshots" / commit)
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))

    apply_lora(str(base_path), adapter_id, str(output_path), is_rm=False, param_dtype="fp16")

    exported = AutoTokenizer.from_pretrained(output_path)
    messages = [{"role": "user", "content": "hello"}]
    expected = tokenizer.apply_chat_template(messages, tokenize=False)
    assert exported.apply_chat_template(messages, tokenize=False) == expected
    assert exported.pad_token_id == tokenizer.pad_token_id
