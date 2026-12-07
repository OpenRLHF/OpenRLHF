"""End-to-end tests for multimodal (VLM) reward and critic models (#1224)."""

import base64
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import DataLoader
from transformers import (
    LlavaConfig,
    LlavaForConditionalGeneration,
    PreTrainedTokenizerFast,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)

from openrlhf.cli.serve_rm import RewardModelProxy
from openrlhf.datasets.reward_dataset import RewardDataset
from openrlhf.models.model import get_llm_for_sequence_regression
from openrlhf.trainer.rm_trainer import RewardModelTrainer
from openrlhf.utils.utils import get_tokenizer
from openrlhf.utils.vlm_utils import get_media_token_ids, merge_mm_train_inputs, truncate_vlm_token_ids

_VOCAB = {
    "<|endoftext|>": 0,
    "<unk>": 1,
    "<|vision_start|>": 2,
    "<|image_pad|>": 3,
    "<|vision_end|>": 4,
    "<|video_pad|>": 5,
    "describe": 6,
    "red": 7,
    "blue": 8,
    "green": 9,
    "square": 10,
    "circle": 11,
    "good": 12,
    "bad": 13,
    "text": 14,
    "only": 15,
    "user": 16,
    "assistant": 17,
    "long": 18,
    "tail": 19,
}

_VLM_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }} "
    "{% if message['content'] is string %}"
    "{{ message['content'] }}"
    "{% else %}"
    "{% for item in message['content'] %}"
    "{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|> "
    "{% elif item['type'] == 'text' %}{{ item['text'] }} {% endif %}"
    "{% endfor %}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)


def _make_tiny_tokenizer() -> PreTrainedTokenizerFast:
    raw = Tokenizer(WordLevel(_VOCAB, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        additional_special_tokens=["<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"],
    )
    tok.image_token = "<|image_pad|>"
    tok.image_token_id = _VOCAB["<|image_pad|>"]
    tok.video_token = "<|video_pad|>"
    tok.video_token_id = _VOCAB["<|video_pad|>"]
    tok.chat_template = _VLM_CHAT_TEMPLATE
    return tok


def _make_tiny_qwen2_5_vl_processor() -> Qwen2_5_VLProcessor:
    tok = _make_tiny_tokenizer()
    img_proc = Qwen2VLImageProcessor(
        patch_size=14,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 28 * 28, "longest_edge": 56 * 56},
    )
    vid_proc = Qwen2VLVideoProcessor(patch_size=14, temporal_patch_size=2, merge_size=2)
    return Qwen2_5_VLProcessor(
        image_processor=img_proc,
        tokenizer=tok,
        video_processor=vid_proc,
        chat_template=_VLM_CHAT_TEMPLATE,
    )


def _make_tiny_qwen2_5_vl_config() -> Qwen2_5_VLConfig:
    return Qwen2_5_VLConfig(
        text_config={
            "vocab_size": len(_VOCAB),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_scaling": {"type": "default", "mrope_section": [2, 1, 1]},
            "head_dim": 8,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "out_hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 28,
            "fullatt_block_indexes": [1],
            "in_chans": 3,
        },
        image_token_id=_VOCAB["<|image_pad|>"],
        video_token_id=_VOCAB["<|video_pad|>"],
        vision_start_token_id=_VOCAB["<|vision_start|>"],
        vision_end_token_id=_VOCAB["<|vision_end|>"],
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )


def _make_tiny_llava_config() -> LlavaConfig:
    return LlavaConfig(
        text_config={
            "model_type": "llama",
            "vocab_size": len(_VOCAB),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "pad_token_id": 0,
        },
        vision_config={
            "model_type": "clip_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 28,
            "patch_size": 14,
        },
        image_token_index=_VOCAB["<|image_pad|>"],
    )


def _make_tiny_qwen3_5_config() -> Qwen3_5Config:
    return Qwen3_5Config(
        text_config={
            "vocab_size": len(_VOCAB),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "bos_token_id": 0,
            "eos_token_id": 0,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "out_hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_chans": 3,
        },
        image_token_id=_VOCAB["<|image_pad|>"],
        video_token_id=_VOCAB["<|video_pad|>"],
        vision_start_token_id=_VOCAB["<|vision_start|>"],
        vision_end_token_id=_VOCAB["<|vision_end|>"],
    )


def _save_tiny_qwen2_5_vl(tmp_path: Path, name: str = "tiny_qwen2_5_vl") -> str:
    ckpt_dir = tmp_path / name
    torch.manual_seed(0)
    Qwen2_5_VLForConditionalGeneration(_make_tiny_qwen2_5_vl_config()).save_pretrained(ckpt_dir)
    _make_tiny_qwen2_5_vl_processor().save_pretrained(ckpt_dir)
    return str(ckpt_dir)


def _make_strategy(
    prompt_key="prompt",
    apply_chat_template=False,
    margin_loss_enable=False,
    image_key="images",
):
    args = SimpleNamespace(
        data=SimpleNamespace(
            prompt_key=prompt_key,
            chosen_key="chosen",
            rejected_key="rejected",
            apply_chat_template=apply_chat_template,
            tokenizer_chat_template=None,
            image_key=image_key,
        ),
        model=SimpleNamespace(
            aux_loss_coef=0.0,
            margin_loss_enable=margin_loss_enable,
            compute_fp32_loss_enable=True,
        ),
        ds=SimpleNamespace(packing_samples=False),
        train=SimpleNamespace(batch_size=2, max_epochs=1),
        eval=SimpleNamespace(steps=1),
        ckpt=SimpleNamespace(save_steps=-1, path="", max_num=1, max_mem=1),
        logger=SimpleNamespace(
            logging_steps=1,
            wandb=SimpleNamespace(key=None, org=None, project="test", group=None, run_name="test"),
            tensorboard_dir=None,
        ),
    )

    class _DummyStrategy:
        ring_attn_group = None
        accumulated_gradient = 1

        def __init__(self):
            self.args = args

        def is_rank_0(self):
            return True

        def print(self, *a, **k):
            pass

        def all_reduce(self, data):
            return data

        def all_gather(self, tensor):
            return tensor

        def _unwrap_model(self, model):
            return getattr(model, "module", model)

        def backward(self, loss, model, optimizer):
            loss.backward()

        def optimizer_step(self, optimizer, model, scheduler, **kwargs):
            optimizer.step()
            optimizer.zero_grad()

        def get_grad_norm(self, model):
            return 0.0

    return _DummyStrategy()


def _encode_png_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.parametrize("family", ["qwen2_5_vl", "llava", "qwen3_5"])
def test_vlm_reward_model_weight_loading_and_forward_across_families(tmp_path, family):
    torch.manual_seed(0)
    ckpt_dir = tmp_path / family
    if family == "qwen2_5_vl":
        orig = Qwen2_5_VLForConditionalGeneration(_make_tiny_qwen2_5_vl_config())
        mm_inputs = {
            "pixel_values": torch.randn(4, 3 * 2 * 14 * 14),
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }
        input_ids = torch.tensor([[2, 3, 4, 6, 7, 0]], dtype=torch.long)
    elif family == "llava":
        orig = LlavaForConditionalGeneration(_make_tiny_llava_config())
        # CLIP 28x28 with patch_size=14 -> (2*2)=4 spatial patches (default feature strategy strips CLS)
        mm_inputs = {"pixel_values": torch.randn(1, 3, 28, 28)}
        input_ids = torch.tensor([[6, 3, 3, 3, 3, 7, 0]], dtype=torch.long)
    else:
        orig = Qwen3_5ForConditionalGeneration(_make_tiny_qwen3_5_config())
        mm_inputs = {
            "pixel_values": torch.randn(4, 3 * 2 * 14 * 14),
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }
        input_ids = torch.tensor([[2, 3, 4, 6, 7, 0]], dtype=torch.long)

    orig.bfloat16().save_pretrained(ckpt_dir)

    rm = get_llm_for_sequence_regression(
        str(ckpt_dir),
        "reward",
        param_dtype="bf16",
        attn_implementation="eager",
        init_value_head=True,
        value_head_prefix="score",
    )
    assert rm.is_vlm is True
    assert rm.score.in_features == orig.config.get_text_config().hidden_size

    # Every backbone weight (both visual and language_model) must load with 0.0 error.
    orig_sd = getattr(orig, orig.base_model_prefix).state_dict()
    rm_sd = getattr(rm, rm.base_model_prefix).state_dict()
    assert set(orig_sd.keys()) == set(rm_sd.keys())
    max_weight_diff = max((orig_sd[k] - rm_sd[k]).abs().max().item() for k in orig_sd)
    assert max_weight_diff == 0.0

    # Multimodal forward must be finite and strictly sensitive to pixel_values.
    rm = rm.float().eval()
    attn_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        r1 = rm(input_ids, attention_mask=attn_mask, **mm_inputs)
        alt_mm = {k: (v + 5.0 if k == "pixel_values" else v) for k, v in mm_inputs.items()}
        r2 = rm(input_ids, attention_mask=attn_mask, **alt_mm)
    assert r1.shape == (1,) and torch.isfinite(r1).all()
    assert (r1 - r2).abs().item() > 1e-4

    # packing_samples=True is rejected explicitly for VLM reward/critic models.
    with pytest.raises(ValueError, match="packing_samples"):
        get_llm_for_sequence_regression(
            str(ckpt_dir),
            "reward",
            param_dtype="bf16",
            attn_implementation="eager",
            packing_samples=True,
        )


@pytest.mark.parametrize("family", ["qwen2_5_vl", "llava"])
@pytest.mark.parametrize("freeze_visual", [False, True])
def test_vlm_reward_model_freeze_visual_encoder_and_gradients(tmp_path, family, freeze_visual):
    torch.manual_seed(1)
    ckpt_dir = tmp_path / f"{family}_{freeze_visual}"
    if family == "qwen2_5_vl":
        Qwen2_5_VLForConditionalGeneration(_make_tiny_qwen2_5_vl_config()).save_pretrained(ckpt_dir)
        vis_marker = "visual"
        mm_inputs = {
            "pixel_values": torch.randn(4, 3 * 2 * 14 * 14),
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
        }
        input_ids = torch.tensor([[2, 3, 4, 6, 7, 0]], dtype=torch.long)
    else:
        LlavaForConditionalGeneration(_make_tiny_llava_config()).save_pretrained(ckpt_dir)
        vis_marker = "vision_tower"
        mm_inputs = {"pixel_values": torch.randn(1, 3, 28, 28)}
        input_ids = torch.tensor([[6, 3, 3, 3, 3, 7, 0]], dtype=torch.long)

    rm = get_llm_for_sequence_regression(
        str(ckpt_dir),
        "reward",
        param_dtype="bf16",
        attn_implementation="eager",
        init_value_head=True,
        freeze_visual_encoder=freeze_visual,
    ).float()

    vis_params = [(n, p) for n, p in rm.named_parameters() if vis_marker in n]
    lang_params = [(n, p) for n, p in rm.named_parameters() if "language_model" in n]
    assert len(vis_params) > 0 and len(lang_params) > 0
    assert rm.score.weight.requires_grad is True
    assert all(p.requires_grad for _, p in lang_params)
    assert all(p.requires_grad == (not freeze_visual) for _, p in vis_params)

    reward = rm(input_ids, attention_mask=torch.ones_like(input_ids), **mm_inputs)
    reward.sum().backward()

    assert rm.score.weight.grad is not None and rm.score.weight.grad.abs().sum() > 0
    if freeze_visual:
        assert all(p.grad is None for _, p in vis_params)
    else:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in vis_params)


def test_vlm_and_text_reward_model_save_reload_and_normalize_buffers(tmp_path):
    # VLM save/reload with non-default mean/std normalization buffers
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    rm = get_llm_for_sequence_regression(
        vlm_dir, "reward", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    )
    rm.config.value_head_prefix = "score"
    rm.config.mean = 0.25
    rm.config.std = 0.5
    rm.mean.fill_(0.25)
    rm.std.fill_(0.5)

    saved_vlm = tmp_path / "saved_vlm_rm"
    rm.save_pretrained(saved_vlm)
    reloaded = get_llm_for_sequence_regression(
        str(saved_vlm),
        "reward",
        param_dtype="bf16",
        attn_implementation="eager",
        init_value_head=False,
        normalize_reward=True,
    )
    assert reloaded.mean.item() == pytest.approx(0.25, abs=1e-2)
    assert reloaded.std.item() == pytest.approx(0.5, abs=1e-2)

    rm = rm.float().eval()
    rm.normalize_reward = True
    reloaded = reloaded.float().eval()
    pv = torch.randn(4, 3 * 2 * 14 * 14)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
    ids = torch.tensor([[2, 3, 4, 6, 7, 0]], dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        r_orig = rm(ids, attention_mask=mask, pixel_values=pv, image_grid_thw=grid)
        r_reload = reloaded(ids, attention_mask=mask, pixel_values=pv, image_grid_thw=grid)
    assert torch.allclose(r_orig, r_reload, atol=1e-5, rtol=1e-5)

    # Text-only RM also restores mean/std cleanly after meta-device init
    text_dir = tmp_path / "tiny_qwen2_text"
    torch.manual_seed(0)
    text_cfg = Qwen2Config(
        vocab_size=len(_VOCAB),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    Qwen2ForCausalLM(text_cfg).save_pretrained(text_dir)
    text_rm = get_llm_for_sequence_regression(
        str(text_dir), "reward", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    )
    assert text_rm.is_vlm is False
    assert text_rm.mean.item() == 0.0 and text_rm.std.item() == 1.0

    # Explicit JSON null mean/std in config.json must default cleanly to (0.0, 1.0) on reload.
    cfg_path = saved_vlm / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["mean"] = None
    cfg_data["std"] = None
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    null_rm = get_llm_for_sequence_regression(
        str(saved_vlm), "reward", param_dtype="bf16", attn_implementation="eager", normalize_reward=True
    )
    assert null_rm.mean.item() == 0.0 and null_rm.std.item() == 1.0
    null_critic = get_llm_for_sequence_regression(
        str(saved_vlm), "critic", param_dtype="bf16", attn_implementation="eager", normalize_reward=True
    )
    assert null_critic.mean.item() == 0.0 and null_critic.std.item() == 1.0

    cfg_data["mean"] = 0.5
    cfg_data["std"] = None
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    partial_rm = get_llm_for_sequence_regression(
        str(saved_vlm), "reward", param_dtype="bf16", attn_implementation="eager", normalize_reward=True
    )
    assert partial_rm.mean.item() == pytest.approx(0.5, abs=1e-2)
    assert partial_rm.std.item() == 1.0


def test_vlm_reward_model_lora_forward_backward(tmp_path):
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    rm = get_llm_for_sequence_regression(
        vlm_dir,
        "reward",
        param_dtype="bf16",
        attn_implementation="eager",
        lora_rank=4,
        target_modules="all-linear",
        init_value_head=True,
        freeze_visual_encoder=True,
    ).float()
    assert getattr(rm, "is_vlm", False) is True

    # freeze_visual_encoder=True must keep visual base weights AND visual LoRA adapters frozen,
    # while language LoRA and value-head LoRA adapters remain trainable.
    vis_params = [(n, p) for n, p in rm.named_parameters() if "visual" in n]
    lang_lora_params = [(n, p) for n, p in rm.named_parameters() if "language_model" in n and "lora_" in n]
    score_lora_params = [(n, p) for n, p in rm.named_parameters() if ".score." in n and "lora_" in n]
    assert len(vis_params) > 0 and all(not p.requires_grad for _, p in vis_params)
    assert len(lang_lora_params) > 0 and all(p.requires_grad for _, p in lang_lora_params)
    assert len(score_lora_params) > 0 and all(p.requires_grad for _, p in score_lora_params)

    ids = torch.tensor([[2, 3, 4, 6, 7, 0]], dtype=torch.long)
    mask = torch.ones_like(ids)
    pv = torch.randn(4, 3 * 2 * 14 * 14)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.long)
    reward = rm(ids, attention_mask=mask, pixel_values=pv, image_grid_thw=grid)
    assert reward.shape == (1,) and torch.isfinite(reward).all()
    reward.sum().backward()
    assert all(p.grad is None for _, p in vis_params)
    lang_grads = [p.grad.abs().sum().item() for _, p in lang_lora_params if p.grad is not None]
    score_grads = [p.grad.abs().sum().item() for _, p in score_lora_params if p.grad is not None]
    assert len(lang_grads) > 0 and sum(lang_grads) > 0
    assert len(score_grads) > 0 and sum(score_grads) > 0


def test_vlm_sequence_regression_calls_zero3_weight_mapping_patch(tmp_path, monkeypatch):
    import openrlhf.models.actor as actor_mod
    import openrlhf.models.model as model_mod

    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    events = []
    monkeypatch.setattr(actor_mod, "_patch_zero3_weight_mapping", lambda: events.append("patch"))
    monkeypatch.setattr(model_mod, "HfDeepSpeedConfig", lambda cfg: events.append(("dschf", cfg)) or None)

    rm = get_llm_for_sequence_regression(
        vlm_dir,
        "reward",
        param_dtype="bf16",
        attn_implementation="eager",
        ds_config={"zero_optimization": {"stage": 3}},
        init_value_head=False,
    )
    assert rm.is_vlm is True
    assert events[0] == "patch"
    assert events[1][0] == "dschf"


def test_vlm_critic_model_multimodal_values_and_masking(tmp_path):
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    critic = get_llm_for_sequence_regression(
        vlm_dir,
        "critic",
        param_dtype="bf16",
        attn_implementation="eager",
        init_value_head=True,
    ).float()
    assert critic.is_vlm is True

    ids = torch.tensor([[2, 3, 4, 6, 7, 10, 0]], dtype=torch.long)
    attn_mask = torch.ones_like(ids)
    action_mask = torch.tensor([[1, 1, 0]], dtype=torch.long)
    pv = torch.randn(4, 3 * 2 * 14 * 14)
    grid = torch.tensor([[1, 2, 2]], dtype=torch.long)

    values = critic(ids, action_mask=action_mask, attention_mask=attn_mask, pixel_values=pv, image_grid_thw=grid)
    assert values.shape == (1, 3)
    assert torch.isfinite(values).all()
    assert values[0, 2].item() == 0.0  # masked action position is zeroed

    # Changing pixel_values alters critic value predictions on active action tokens.
    with torch.no_grad():
        values_alt = critic(
            ids, action_mask=action_mask, attention_mask=attn_mask, pixel_values=pv + 5.0, image_grid_thw=grid
        )
    assert (values[:, :2] - values_alt[:, :2]).abs().max().item() > 1e-4

    values.sum().backward()
    assert critic.score.weight.grad is not None and critic.score.weight.grad.abs().sum() > 0


def test_vlm_reward_dataset_mixed_variable_res_and_chat_template(tmp_path):
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    processor = get_tokenizer(vlm_dir, None, padding_side="left")
    strategy = _make_strategy(prompt_key="prompt", apply_chat_template=False)

    img_small = Image.new("RGB", (28, 28), color=(255, 0, 0))
    img_wide = Image.new("RGB", (56, 28), color=(0, 0, 255))
    img_path = tmp_path / "green.png"
    Image.new("RGB", (28, 28), color=(0, 255, 0)).save(img_path)
    data_uri = _encode_png_data_uri(img_small)

    # Mix PIL, disk path + base64 multi-image, variable resolution, and text-only None row
    rows = [
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": "red square",
            "rejected": "blue circle",
            "images": [str(img_path)],
        },
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> <|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": "good",
            "rejected": "bad",
            "images": [data_uri, str(img_path)],
        },
        {
            "prompt": "text only ",
            "chosen": "good",
            "rejected": "bad",
            "images": None,
        },
    ]
    ds = RewardDataset(Dataset.from_list(rows), processor, max_length=64, strategy=strategy, num_processors=1)
    assert ds.is_vlm is True
    assert ds._image_dataset is not None
    loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=ds.collate_fn)
    batch = next(iter(loader))
    assert len(batch) == 7
    chosen_ids, _, reject_ids, _, _, chosen_mm, reject_mm = batch
    assert chosen_ids.shape[0] == 3 and reject_ids.shape[0] == 3
    # Sample 0: 1 image (4 patches); Sample 1: 2 images (8 patches); Sample 2: None (text-only)
    assert chosen_mm[0]["pixel_values"].shape[0] == 4
    assert chosen_mm[1]["pixel_values"].shape[0] == 8
    assert chosen_mm[1]["image_grid_thw"].shape == (2, 3)
    assert chosen_mm[2] is None and reject_mm[2] is None

    # Chat template with <image> tags (both with prompt_key and without prompt_key)
    chat_strategy = _make_strategy(prompt_key="prompt", apply_chat_template=True)
    chat_rows = [
        {
            "prompt": [{"role": "user", "content": "<image>describe"}],
            "chosen": [{"role": "assistant", "content": "red square"}],
            "rejected": [{"role": "assistant", "content": "blue circle"}],
            "images": [img_wide],
        }
    ]
    chat_ds = RewardDataset(
        Dataset.from_list(chat_rows), processor, max_length=64, strategy=chat_strategy, num_processors=1
    )
    c_ids, _, _, _, _, c_mm, _ = chat_ds[0]
    assert (c_ids == _VOCAB["<|image_pad|>"]).sum().item() == 2  # 56x28 -> 2 merged image tokens
    assert c_mm["pixel_values"].shape[0] == 8

    # VLM processor on a pure text-only dataset (no "images" column) does not crash
    text_only_rows = [{"prompt": "text only ", "chosen": "good", "rejected": "bad"}]
    text_ds = RewardDataset(
        Dataset.from_list(text_only_rows), processor, max_length=32, strategy=strategy, num_processors=1
    )
    item = text_ds[0]
    assert len(item) == 7 and item[5] is None and item[6] is None

    # Non-empty image references that all fail to load raise ValueError immediately
    broken_rows = [
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": "good",
            "rejected": "bad",
            "images": [str(tmp_path / "does_not_exist.png")],
        }
    ]
    broken_ds = RewardDataset(
        Dataset.from_list(broken_rows), processor, max_length=32, strategy=strategy, num_processors=1
    )
    with pytest.raises(ValueError, match="All images failed to load"):
        _ = broken_ds[0]


def test_vlm_reward_dataset_media_safe_truncation(tmp_path):
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    processor = get_tokenizer(vlm_dir, None, padding_side="left")
    strategy = _make_strategy(prompt_key="prompt", apply_chat_template=False)
    img_wide = Image.new("RGB", (56, 28), color=(255, 0, 0))

    # Case A: long response text exceeds max_length, but image tokens fit safely in prefix
    long_rows = [
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": " ".join(["long", "tail"] * 10),
            "rejected": " ".join(["bad", "tail"] * 10),
            "images": [img_wide],
        }
    ]
    ds_ok = RewardDataset(Dataset.from_list(long_rows), processor, max_length=10, strategy=strategy, num_processors=1)
    c_ids, c_mask, _, _, _, c_mm, _ = ds_ok[0]
    assert c_ids.shape == (1, 10)
    assert c_ids[0, -1].item() == _VOCAB["<|endoftext|>"]
    assert (c_ids == _VOCAB["<|image_pad|>"]).sum().item() == 2  # image tokens intact

    # Confirm VLM forward succeeds with the truncated sequence
    rm = get_llm_for_sequence_regression(
        vlm_dir, "reward", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    ).float()
    with torch.no_grad():
        r = rm(c_ids, attention_mask=c_mask, **c_mm)
    assert torch.isfinite(r).all()

    # Case B: max_length cuts through <|image_pad|> tokens -> raises actionable ValueError
    ds_too_short = RewardDataset(
        Dataset.from_list(long_rows), processor, max_length=2, strategy=strategy, num_processors=1
    )
    with pytest.raises(ValueError, match="truncates media placeholder tokens"):
        _ = ds_too_short[0]

    # Direct helper check: exact boundary leaving no room for EOS raises too
    media_ids = get_media_token_ids(processor)
    with pytest.raises(ValueError, match="no room for EOS"):
        truncate_vlm_token_ids([2, 3, 3], max_length=3, eos_token_id=0, media_token_ids=media_ids, ensure_eos=True)


@pytest.mark.parametrize("is_dpo", [False, True])
def test_text_only_reward_dataset_backwards_compat(is_dpo):
    tok = _make_tiny_tokenizer()
    strategy = _make_strategy(prompt_key="prompt", apply_chat_template=False)
    rows = [
        {"prompt": "describe ", "chosen": "red square", "rejected": "blue"},
        {"prompt": "text only ", "chosen": "good", "rejected": "bad tail"},
    ]
    ds = RewardDataset(Dataset.from_list(rows), tok, max_length=32, strategy=strategy, is_dpo=is_dpo, num_processors=1)
    assert ds.is_vlm is False
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=ds.collate_fn)
    batch = next(iter(loader))
    assert len(batch) == 5  # legacy 5-tuple preserved for text-only RM and DPO
    chosen_ids, _, reject_ids, _, _ = batch
    assert chosen_ids.shape[0] == 2 and reject_ids.shape[0] == 2


def test_vlm_reward_trainer_fit_and_evaluate_end_to_end(tmp_path):
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    rm = get_llm_for_sequence_regression(
        vlm_dir, "reward", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    ).float()
    processor = get_tokenizer(vlm_dir, rm, padding_side="left")
    strategy = _make_strategy(prompt_key="prompt", margin_loss_enable=True)

    img_red = Image.new("RGB", (28, 28), color=(255, 0, 0))
    img_blue = Image.new("RGB", (56, 28), color=(0, 0, 255))
    rows = [
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": "red square",
            "rejected": "blue circle",
            "margin": 0.2,
            "images": [img_red],
        },
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": "blue square",
            "rejected": "red circle",
            "margin": 0.1,
            "images": [img_blue],
        },
        {
            "prompt": "text only ",
            "chosen": "good",
            "rejected": "bad",
            "margin": 0.0,
            "images": None,
        },
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|> describe ",
            "chosen": "good",
            "rejected": "bad",
            "margin": 0.15,
            "images": [img_red],
        },
    ]
    ds = RewardDataset(Dataset.from_list(rows), processor, max_length=64, strategy=strategy, num_processors=1)
    train_loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=ds.collate_fn)
    eval_loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=ds.collate_fn)

    optim = torch.optim.SGD(rm.parameters(), lr=5e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
    trainer = RewardModelTrainer(
        model=rm,
        strategy=strategy,
        optim=optim,
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
        scheduler=sched,
        tokenizer=processor,
        max_epochs=1,
    )
    score_before = rm.score.weight.detach().clone()
    trainer.fit(strategy.args, consumed_samples=0, num_update_steps_per_epoch=len(train_loader))

    assert not torch.equal(score_before, rm.score.weight)
    assert hasattr(rm.config, "mean") and hasattr(rm.config, "std")
    assert torch.isfinite(torch.tensor([rm.config.mean, rm.config.std])).all()


def test_vlm_reward_model_proxy_serving(tmp_path):
    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    rm = get_llm_for_sequence_regression(
        vlm_dir, "reward", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    )
    rm.config.value_head_prefix = "score"
    rm.config.mean = 0.0
    rm.config.std = 1.0
    rm_dir = tmp_path / "served_vlm_rm"
    rm.save_pretrained(rm_dir)
    _make_tiny_qwen2_5_vl_processor().save_pretrained(rm_dir)

    serve_args = SimpleNamespace(
        reward=SimpleNamespace(model_name_or_path=str(rm_dir), normalize_enable=True),
        ds=SimpleNamespace(
            attn_implementation="eager",
            experts_implementation=None,
            param_dtype="bf16",
            load_in_4bit=False,
            value_head_prefix="score",
            packing_samples=False,
        ),
        data=SimpleNamespace(disable_fast_tokenizer=False, max_len=64),
        batch_size=2,
    )
    proxy = RewardModelProxy(serve_args)
    proxy.reward_model = proxy.reward_model.float()

    img_red = Image.new("RGB", (28, 28), color=(255, 0, 0))
    img_green = Image.new("RGB", (28, 28), color=(0, 255, 0))
    img_blue_path = tmp_path / "blue.png"
    Image.new("RGB", (56, 28), color=(0, 0, 255)).save(img_blue_path)

    queries = [
        "<|vision_start|><|image_pad|><|vision_end|> describe red square",
        "<|vision_start|><|image_pad|><|vision_end|> describe blue square",
        "text only good",
    ]
    scores_1 = proxy.get_reward(queries, images=[[img_red], [str(img_blue_path)], None])
    scores_2 = proxy.get_reward(queries, images=[[img_green], [str(img_blue_path)], None])
    assert len(scores_1) == 3 and all(torch.isfinite(torch.tensor(scores_1)))
    assert abs(scores_1[0] - scores_2[0]) > 1e-4  # image change affects multimodal score
    assert abs(scores_1[1] - scores_2[1]) < 1e-5
    assert abs(scores_1[2] - scores_2[2]) < 1e-5

    # Text-only queries (images=None) also work on a VLM RewardModelProxy
    text_scores = proxy.get_reward(["text only good", "text only bad"], images=None)
    assert len(text_scores) == 2 and all(torch.isfinite(torch.tensor(text_scores)))

    # Mismatched images length raises ValueError
    with pytest.raises(ValueError, match="must match queries length"):
        proxy.get_reward(queries, images=[[img_red]])


def test_vlm_ppo_rm_and_critic_mm_inputs_roundtrip(tmp_path, monkeypatch):
    """Verify merged mm_train_inputs_list flows cleanly into right-padded PPO RM and Critic forwards."""
    import importlib.util
    import sys
    import types

    vlm_dir = _save_tiny_qwen2_5_vl(tmp_path)
    processor = get_tokenizer(vlm_dir, None, padding_side="right")
    rm = get_llm_for_sequence_regression(
        vlm_dir, "reward", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    ).float()
    critic = get_llm_for_sequence_regression(
        vlm_dir, "critic", param_dtype="bf16", attn_implementation="eager", init_value_head=True
    ).float()

    from openrlhf.utils.vlm_utils import process_prompt_with_images

    ids0, mm0, _ = process_prompt_with_images(
        processor,
        "<|vision_start|><|image_pad|><|vision_end|> describe red",
        [Image.new("RGB", (28, 28), (255, 0, 0))],
    )
    ids1, mm1, _ = process_prompt_with_images(
        processor,
        "<|vision_start|><|image_pad|><|vision_end|> describe blue square",
        [Image.new("RGB", (56, 28), (0, 0, 255))],
    )
    max_len = max(len(ids0), len(ids1))
    pad_id = _VOCAB["<|endoftext|>"]
    sequences = torch.tensor(
        [ids0 + [pad_id] * (max_len - len(ids0)), ids1 + [pad_id] * (max_len - len(ids1))], dtype=torch.long
    )
    attention_mask = torch.tensor(
        [[1] * len(ids0) + [0] * (max_len - len(ids0)), [1] * len(ids1) + [0] * (max_len - len(ids1))],
        dtype=torch.long,
    )
    action_mask = torch.tensor([[1, 0, 0], [1, 1, 0]], dtype=torch.long)

    mm_inputs = merge_mm_train_inputs([[mm0], [mm1]], sequences.device)
    with torch.no_grad():
        rewards = rm(sequences, attention_mask=attention_mask, **mm_inputs)
        values = critic(sequences, action_mask=action_mask, attention_mask=attention_mask, **mm_inputs)
    assert rewards.shape == (2,) and torch.isfinite(rewards).all()
    assert values.shape == (2, 3) and torch.isfinite(values).all()
    assert values[0, 1].item() == 0.0 and values[0, 2].item() == 0.0 and values[1, 2].item() == 0.0

    # Execute real RemoteExperienceMaker.make_experience_batch, RewardModelActor.forward,
    # and CriticModelActor.forward on CPU by stubbing only Ray/DeepSpeed cluster imports.
    root = Path(__file__).resolve().parents[1]
    ray_stub = types.ModuleType("ray")
    ray_stub.remote = lambda *a, **k: (lambda cls: cls)
    ray_stub.put = lambda x: x
    ray_stub.get = lambda x: x
    ray_util = types.ModuleType("ray.util")
    ray_pg = types.ModuleType("ray.util.placement_group")
    ray_pg.PlacementGroup = object
    ray_pg.placement_group = lambda *a, **k: None
    ray_ss = types.ModuleType("ray.util.scheduling_strategies")
    ray_ss.PlacementGroupSchedulingStrategy = object
    ray_stub.util = ray_util
    ray_util.placement_group = ray_pg
    ray_util.scheduling_strategies = ray_ss

    ds_pkg = types.ModuleType("openrlhf.utils.deepspeed")
    ds_pkg.DeepspeedStrategy = object
    ds_utils = types.ModuleType("openrlhf.utils.deepspeed.deepspeed_utils")
    ds_utils.offload_deepspeed_states = lambda *a, **k: None
    ds_utils.reload_deepspeed_states = lambda *a, **k: None
    ray_pkg = types.ModuleType("openrlhf.trainer.ray")
    ray_pkg.__path__ = [str(root / "openrlhf" / "trainer" / "ray")]
    ppo_utils_pkg = types.ModuleType("openrlhf.trainer.ppo_utils")
    ppo_utils_pkg.__path__ = [str(root / "openrlhf" / "trainer" / "ppo_utils")]
    ppo_utils_pkg.NaiveReplayBuffer = object
    rm_utils = types.ModuleType("openrlhf.utils.remote_rm_utils")
    rm_utils.remote_rm_fn_ray = None

    for mod_name, mod_obj in (
        ("ray", ray_stub),
        ("ray.util", ray_util),
        ("ray.util.placement_group", ray_pg),
        ("ray.util.scheduling_strategies", ray_ss),
        ("openrlhf.utils.deepspeed", ds_pkg),
        ("openrlhf.utils.deepspeed.deepspeed_utils", ds_utils),
        ("openrlhf.trainer.ray", ray_pkg),
        ("openrlhf.trainer.ppo_utils", ppo_utils_pkg),
        ("openrlhf.utils.remote_rm_utils", rm_utils),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    def _load(mod_name, rel_path):
        spec = importlib.util.spec_from_file_location(mod_name, root / rel_path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        spec.loader.exec_module(mod)
        return mod

    exp_mod = _load("openrlhf.trainer.ppo_utils.experience", "openrlhf/trainer/ppo_utils/experience.py")
    launcher_mod = _load("openrlhf.trainer.ray.launcher", "openrlhf/trainer/ray/launcher.py")
    critic_mod = _load("openrlhf.trainer.ray.ppo_critic", "openrlhf/trainer/ray/ppo_critic.py")
    maker_mod = _load("openrlhf.trainer.ppo_utils.experience_maker", "openrlhf/trainer/ppo_utils/experience_maker.py")

    dispatched = {}

    class _CaptureGroup:
        def __init__(self, name, result):
            self.name = name
            self.result = result

        def async_run_method_batch(self, method_name, **kwargs):
            dispatched[self.name] = kwargs
            return [[self.result]]

    maker = object.__new__(maker_mod.RemoteExperienceMaker)
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            ds=SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1),
            train=SimpleNamespace(colocate_all=False, colocate_actor_ref=False, colocate_critic_reward=False),
            algo=SimpleNamespace(
                kl=SimpleNamespace(use_loss=True, estimator="k1", init_coef=0.0),
                advantage=SimpleNamespace(estimator="gae"),
                gamma=1.0,
                lambd=0.95,
            ),
            reward=SimpleNamespace(remote_url=None),
        )
    )
    maker.args = maker.strategy.args
    maker.reward_model_group = _CaptureGroup("reward", rewards)
    maker.actor_model_group = _CaptureGroup("actor", torch.zeros(2, 3))
    maker.critic_model_group = _CaptureGroup("critic", values)
    maker.initial_model_group = _CaptureGroup("initial", torch.zeros(2, 3))
    maker.remote_rm_url = None
    maker.custom_reward_func = None

    vlm_exp = exp_mod.Experience(
        sequences=sequences,
        attention_mask=attention_mask,
        action_mask=action_mask,
        mm_train_inputs=[mm0, mm1],
    )
    maker.make_experience([vlm_exp])
    assert dispatched["reward"]["mm_train_inputs_list"] == [[mm0, mm1]]
    assert dispatched["critic"]["mm_train_inputs_list"] == [[mm0, mm1]]
    assert torch.equal(vlm_exp.rewards, rewards)
    assert torch.equal(vlm_exp.values, values)

    # Text-only rollout must NOT inject mm_train_inputs_list into reward/critic calls.
    dispatched.clear()
    text_exp = exp_mod.Experience(sequences=sequences, attention_mask=attention_mask, action_mask=action_mask)
    maker.make_experience([text_exp])
    assert "mm_train_inputs_list" not in dispatched["reward"]
    assert "mm_train_inputs_list" not in dispatched["critic"]

    # Execute RewardModelActor.forward, CriticModelActor.forward, and CriticPPOTrainer.training_step
    # Wrap rm/critic in a DeepSpeedEngine-like container holding `.module` without `.is_vlm` on
    # the outer wrapper to verify VLM mm_inputs are never dropped under DeepSpeed.
    class _DeepSpeedEngineStub(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *args, **kwargs):
            return self.module(*args, **kwargs)

    rm_engine = _DeepSpeedEngineStub(rm)
    critic_engine = _DeepSpeedEngineStub(critic)
    assert not hasattr(rm_engine, "is_vlm")
    assert not hasattr(critic_engine, "is_vlm")

    alt_mm0 = {**mm0, "pixel_values": mm0["pixel_values"] + 5.0}
    alt_mm1 = {**mm1, "pixel_values": mm1["pixel_values"] + 5.0}

    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    rm_actor = object.__new__(launcher_mod.RewardModelActor)
    rm_actor.model = rm_engine
    rm_actor.strategy = SimpleNamespace(ring_attn_group=None)
    actor_rewards = launcher_mod.RewardModelActor.forward(
        rm_actor, sequences, attention_mask=attention_mask, mm_train_inputs_list=[[mm0], [mm1]]
    )
    actor_rewards_alt = launcher_mod.RewardModelActor.forward(
        rm_actor, sequences, attention_mask=attention_mask, mm_train_inputs_list=[[alt_mm0], [alt_mm1]]
    )
    assert torch.allclose(actor_rewards, rewards)
    assert (actor_rewards - actor_rewards_alt).abs().max().item() > 1e-4

    critic_actor = object.__new__(critic_mod.CriticModelActor)
    critic_actor.critic = critic_engine
    critic_actor.strategy = SimpleNamespace(ring_attn_group=None)
    actor_values = critic_mod.CriticModelActor.forward(
        critic_actor,
        sequences,
        action_mask=action_mask,
        attention_mask=attention_mask,
        mm_train_inputs_list=[[mm0], [mm1]],
    )
    actor_values_alt = critic_mod.CriticModelActor.forward(
        critic_actor,
        sequences,
        action_mask=action_mask,
        attention_mask=attention_mask,
        mm_train_inputs_list=[[alt_mm0], [alt_mm1]],
    )
    assert torch.allclose(actor_values, values)
    assert (actor_values - actor_values_alt).abs().max().item() > 1e-4

    # Track visual gradients before optimizer zero_grad() to confirm mm_inputs reached critic.forward.
    vis_grad_norms = []
    critic_optim = torch.optim.SGD(critic.parameters(), lr=1e-2)
    critic_sched = torch.optim.lr_scheduler.LambdaLR(critic_optim, lambda _: 1.0)
    critic_trainer = object.__new__(critic_mod.CriticPPOTrainer)
    critic_trainer.critic = critic_engine
    critic_trainer.critic_optim = critic_optim
    critic_trainer.critic_scheduler = critic_sched
    critic_trainer.critic_loss_fn = critic_mod.ValueLoss(0.2)
    critic_trainer.aux_loss = False
    critic_trainer.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        actor=SimpleNamespace(aux_loss_coef=0.0),
    )
    critic_strategy = _make_strategy()
    orig_backward = critic_strategy.backward

    def _recording_backward(loss, model, optimizer):
        orig_backward(loss, model, optimizer)
        vis_grad_norms.append(
            sum(
                p.grad.abs().sum().item() for n, p in critic.named_parameters() if "visual" in n and p.grad is not None
            )
        )

    critic_strategy.backward = _recording_backward
    critic_trainer.strategy = critic_strategy
    train_exp = exp_mod.Experience(
        sequences=sequences,
        attention_mask=attention_mask,
        action_mask=action_mask,
        values=values.detach(),
        returns=torch.ones_like(values),
        mm_train_inputs=[mm0, mm1],
    )
    status = critic_trainer.training_step(train_exp, step=0, loss_batch_info={})
    assert torch.isfinite(torch.tensor(status["critic_loss"]))
    assert len(vis_grad_norms) == 1 and vis_grad_norms[0] > 0.0
    assert os.path.exists(vlm_dir)
