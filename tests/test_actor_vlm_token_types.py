"""VLM Actor.forward must pass the token-type argument each architecture actually accepts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers as tf
from PIL import Image
from transformers.modeling_outputs import CausalLMOutputWithPast

from tests.test_actor_entropy_temperature import Actor


class _PeftLikeWrapper(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self._base, self.config = base_model, base_model.config

    def get_base_model(self):
        return self._base

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        return self._base(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs)


class _EngineLikeWrapper(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module, self.config = module, {"zero_optimization": {"stage": 3}}

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)


def _tiny_vlm_config(arch: str):
    tk = {"vocab_size": 64, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8}  # fmt: skip
    if arch == "qwen3_5":
        vcfg = tf.Qwen3_5VisionConfig(hidden_size=16, out_hidden_size=16, depth=1, num_heads=2, intermediate_size=32)
        tcfg = tf.Qwen3_5TextConfig(**tk, layer_types=["full_attention", "full_attention"])
        return tf.Qwen3_5Config(text_config=tcfg.to_dict(), vision_config=vcfg.to_dict(), image_token_id=50, video_token_id=53)  # fmt: skip
    if arch == "gemma4":
        vcfg = tf.Gemma4VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=8, patch_size=16, pooling_kernel_size=3)  # fmt: skip
        tcfg = tf.Gemma4TextConfig(**tk, use_bidirectional_attention="vision", pad_token_id=0)
        return tf.Gemma4Config(text_config=tcfg, vision_config=vcfg, image_token_id=50, boi_token_id=51, eoi_token_id=52, video_token_id=53)  # fmt: skip
    vcfg = tf.SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    return tf.Gemma3Config(text_config=tf.Gemma3TextConfig(**tk), vision_config=vcfg, image_token_index=50)


def test_gemma4_vlm_receives_mm_token_type_ids_for_bidirectional_vision_attention():
    torch.manual_seed(0)
    processor = tf.Gemma4ImageProcessorPil(patch_size=16, max_soft_tokens=70, pooling_kernel_size=3)
    img_inputs = processor(images=[Image.new("RGB", (64, 64), color=(120, 40, 200))], return_tensors="pt")
    base = tf.AutoModelForImageTextToText.from_config(_tiny_vlm_config("gemma4"), attn_implementation="eager").eval()

    with torch.no_grad():
        feat = base.model.get_image_features(img_inputs["pixel_values"], img_inputs["image_position_ids"], return_dict=True)  # fmt: skip
        sequences = torch.tensor([[1, 51] + [50] * feat.pooler_output[0].shape[0] + [52, 7, 8, 9]], dtype=torch.long)
        attention_mask = torch.ones_like(sequences)
        action_mask = torch.ones((1, sequences.size(1) - 1), dtype=torch.bool)
        next_tokens = torch.roll(sequences, shifts=-1, dims=1).unsqueeze(-1)
        bidir_logits = base(
            sequences, attention_mask=attention_mask, mm_token_type_ids=(sequences == 50).to(torch.int32), **img_inputs
        ).logits.float()
        causal_logits = base(sequences, attention_mask=attention_mask, **img_inputs).logits.float()

    expected_log_probs = torch.log_softmax(bidir_logits, dim=-1).gather(-1, next_tokens).squeeze(-1)[:, :-1]
    causal_log_probs = torch.log_softmax(causal_logits, dim=-1).gather(-1, next_tokens).squeeze(-1)[:, :-1]
    assert not torch.allclose(expected_log_probs, causal_log_probs, atol=1e-3)

    actor = Actor(_PeftLikeWrapper(base))
    actor.is_vlm, actor.packing_samples = True, False
    actor.model = _EngineLikeWrapper(actor.model)
    with torch.no_grad():
        actual_log_probs = actor(sequences, action_mask, attention_mask=attention_mask, **dict(img_inputs))
    torch.testing.assert_close(actual_log_probs, expected_log_probs, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "arch,mm_extra,expected_key",
    [
        ("qwen3_5", {"image_grid_thw": torch.tensor([[1, 2, 2]])}, "mm_token_type_ids"),
        ("qwen3_5", {"video_grid_thw": torch.tensor([[2, 2, 2]])}, "mm_token_type_ids"),
        ("gemma4", {"image_position_ids": torch.zeros(1, 4, 2, dtype=torch.long)}, "mm_token_type_ids"),
        ("gemma3", {}, "token_type_ids"),
    ],
)
def test_vlm_architectures_receive_matching_token_type_kwarg(arch, mm_extra, expected_key):
    cfg = _tiny_vlm_config(arch)
    model = tf.AutoModelForImageTextToText.from_config(cfg, attn_implementation="eager")
    actor = Actor(_PeftLikeWrapper(model))
    actor.is_vlm, actor.packing_samples = True, False
    seq, mask = torch.tensor([[1, 50, 53, 3]], dtype=torch.long), torch.ones((1, 3), dtype=torch.bool)

    with patch.object(model, "forward", return_value=CausalLMOutputWithPast(logits=torch.zeros(1, 4, 64))) as fwd:
        actor(seq, mask, attention_mask=torch.ones_like(seq), pixel_values=torch.zeros(1, 3), **mm_extra)

    kwargs = fwd.call_args.kwargs
    other_key = "token_type_ids" if expected_key == "mm_token_type_ids" else "mm_token_type_ids"
    assert expected_key in kwargs and other_key not in kwargs
    assert kwargs[expected_key].tolist() == [[0, 1, 2 if getattr(cfg, "video_token_id", None) == 53 else 0, 0]]


def test_vlm_without_token_type_param_or_image_token_id_skips_reconstruction():
    class _PlainVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vision_config=object())

        def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None):
            del pixel_values, attention_mask, position_ids
            return CausalLMOutputWithPast(logits=torch.zeros(*input_ids.shape, 16))

    actor = Actor(_PlainVLM())
    actor.is_vlm, actor.packing_samples = True, False
    seq = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    assert actor(seq, torch.ones((1, 3), dtype=torch.bool), attention_mask=torch.ones_like(seq), pixel_values=1).shape == (1, 3)  # fmt: skip
