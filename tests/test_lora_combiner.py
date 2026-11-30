import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from openrlhf.cli.lora_combiner import apply_lora


def test_merge_vlm_lora(tmp_path):
    base, adapter, output = tmp_path / "base", tmp_path / "adapter", tmp_path / "merged"
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            layer_types=["full_attention"],
        ),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16),
    )
    model = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)
    model.save_pretrained(base)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    processor = Qwen3VLProcessor(Qwen2VLImageProcessor(), tokenizer, Qwen3VLVideoProcessor())
    processor.save_pretrained(base)

    target = "model.language_model.layers.0.self_attn.q_proj"
    weight = model.get_submodule(target).weight.detach().clone()
    peft_model = get_peft_model(model, LoraConfig(r=1, lora_alpha=1, target_modules=["q_proj"]))
    with torch.no_grad():
        layer = model.get_submodule(target)
        layer.lora_A.default.weight.fill_(0.5)
        layer.lora_B.default.weight.fill_(0.5)
    peft_model.save_pretrained(adapter)

    apply_lora(base, adapter, output, is_rm=False, param_dtype="bf16")

    merged = AutoModelForImageTextToText.from_pretrained(output)
    assert torch.equal(merged.get_submodule(target).weight, weight + 0.25)
    assert torch.equal(merged.model.visual.patch_embed.proj.weight, model.model.visual.patch_embed.proj.weight)
    assert AutoProcessor.from_pretrained(output).image_processor.to_dict() == processor.image_processor.to_dict()
