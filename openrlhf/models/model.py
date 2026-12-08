import inspect
from typing import Optional

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, BitsAndBytesConfig
from transformers.integrations.deepspeed import HfDeepSpeedConfig

from openrlhf.utils.logging_utils import init_logger

from .ring_attn_utils import gather_and_pad_tensor, unpad_and_slice_tensor
from .utils import set_z3_leaf_modules

logger = init_logger(__name__)


def _prepare_vlm_forward_kwargs(config, mm_token_type_key: Optional[str], input_ids: torch.Tensor, mm_inputs: dict):
    """Build VLM forward kwargs with reconstructed token-type masks when required."""
    if not mm_inputs or mm_token_type_key is None or mm_token_type_key in mm_inputs:
        return mm_inputs

    image_token_id = getattr(config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(config, "image_token_index", None)
    if image_token_id is None:
        return mm_inputs

    token_type_ids = (input_ids == image_token_id).to(torch.int32)
    video_token_id = getattr(config, "video_token_id", None)
    if video_token_id is not None:
        token_type_ids[input_ids == video_token_id] = 2
    return {**mm_inputs, mm_token_type_key: token_type_ids}


def _detect_mm_token_type_key(base_model: nn.Module) -> Optional[str]:
    """Detect whether a VLM backbone expects `mm_token_type_ids` (Qwen/Gemma4) or `token_type_ids` (Gemma3)."""
    params = inspect.signature(base_model.forward).parameters
    if "mm_token_type_ids" in params:
        return "mm_token_type_ids"
    if "token_type_ids" in params:
        return "token_type_ids"
    return None


def _get_vlm_key_mapping(config) -> Optional[dict[str, str]]:
    """Inherit root checkpoint key renamings from AutoModelForImageTextToText.

    Dynamic RewardModel/CriticModel subclasses are not registered under the VLM's
    `ForConditionalGeneration` class name, so transformers v5 skips class-keyed root
    conversions (e.g. `model.* -> model.language_model.*` on Qwen2-VL / Qwen2.5-VL)
    and would leave language weights randomly initialized without this mapping.
    """
    it2t_cls = AutoModelForImageTextToText._model_mapping.get(type(config), None)
    if it2t_cls is None:
        return None
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return None
    conversions = get_checkpoint_conversion_mapping(it2t_cls.__name__)
    if not conversions:
        return None
    mapping = {}
    for conv in conversions:
        src = getattr(conv, "source_patterns", None)
        dst = getattr(conv, "target_patterns", None)
        if isinstance(src, list) and isinstance(dst, list) and len(src) == 1 and len(dst) == 1:
            mapping[src[0]] = dst[0]
    return mapping or None


# Construct transformer with a value head for sequence classification.
# https://github.com/huggingface/transformers/blob/405b56269812056d9593869e22b7b264d806cb1e/src/transformers/models/llama/modeling_llama.py#L1254
def get_llm_for_sequence_regression(
    model_name_or_path: str,
    model_type: str,
    *,
    param_dtype="bf16",
    load_in_4bit=False,
    lora_rank=0,
    lora_alpha=16,
    target_modules=None,
    lora_dropout=0,
    normalize_reward=False,
    attn_implementation="flash_attention_2",
    ds_config: dict = None,
    init_value_head=False,
    value_head_prefix="score",
    device_map=None,
    packing_samples=False,
    freeze_visual_encoder=False,
    experts_implementation=None,
    **kwargs,
) -> nn.Module:
    """Retrieve a transformer model with a sequence regression head on top.

    This function loads a pretrained transformer model and attaches a linear layer for sequence regression.

    Args:
        model_name_or_path (str): Path to the pretrained model.
        model_type (str): Type of the model, either "reward" or "critic".
        param_dtype (str, optional): Model data type ("bf16", "fp16"). Defaults to "bf16".
        load_in_4bit (bool, optional): Load the model in 4-bit precision. Defaults to False.
        lora_rank (int, optional): Rank for LoRA adaptation. Defaults to 0.
        lora_alpha (int, optional): Alpha parameter for LoRA. Defaults to 16.
        target_modules (list, optional): List of target modules for LoRA. Defaults to None.
        lora_dropout (float, optional): Dropout rate for LoRA layers. Defaults to 0.
        normalize_reward (bool, optional): Normalize reward values. Defaults to False.
        use_flash_attention_2 (bool, optional): Use Flash Attention 2.0. Defaults to False.
        ds_config (dict, optional): Deepspeed configuration for model partitioning across multiple GPUs when ZeRO-3 is enabled. Defaults to None.
        init_value_head (bool, optional): Initialize the value head. Defaults to False.
        value_head_prefix (str, optional): Prefix for the value head. Defaults to "score".
        device_map (dict, optional): Map of devices for model loading. Defaults to None.
        packing_samples (bool, optional): Whether to pack samples during training. Defaults to False.

    Returns:
        nn.Module: A pretrained transformer model with a sequence regression head.
    """
    assert (
        model_type == "critic" or model_type == "reward"
    ), f"invalid model_type: {model_type}, should be critic or reward."

    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
    config.normalize_reward = normalize_reward
    config._attn_implementation = attn_implementation
    for sub_cfg_name in ("text_config", "vision_config"):
        sub_cfg = getattr(config, sub_cfg_name, None)
        if sub_cfg is not None:
            sub_cfg._attn_implementation = attn_implementation

    is_vlm = hasattr(config, "vision_config")
    if is_vlm and packing_samples:
        raise ValueError(
            "VLM reward/critic models do not support packing_samples=True: "
            "packing breaks image-token alignment and model-computed M-RoPE position_ids."
        )
    hidden_size = config.get_text_config().hidden_size

    # Prioritize using the value_head_prefix in the model configuration.
    value_head_prefix = getattr(config, "value_head_prefix", value_head_prefix)
    logger.info(f"set value_head_prefix to `{value_head_prefix}`")

    base_class = AutoModel._model_mapping[type(config)]
    base_pretrained_class = base_class.__base__
    if model_type == "reward":
        cls_class = _get_reward_model(base_pretrained_class, base_class, value_head_prefix, packing_samples)
    else:
        cls_class = _get_critic_model(base_pretrained_class, base_class, value_head_prefix, packing_samples)

    # Note: dschf is defined in function scope to avoid global effects
    # https://huggingface.co/docs/transformers/main_classes/deepspeed#nontrainer-deepspeed-integration
    if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
        from .actor import _patch_zero3_weight_mapping

        _patch_zero3_weight_mapping()
        dschf = HfDeepSpeedConfig(ds_config)
    else:
        dschf = None

    # Determine torch dtype based on param_dtype parameter, default: bf16
    from openrlhf.utils.utils import convert_to_torch_dtype

    torch_dtype = convert_to_torch_dtype(param_dtype)

    if load_in_4bit:
        assert param_dtype == "bf16", "we only support bnb_4bit_compute_dtype = bf16"
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        nf4_config = None

    if experts_implementation is not None:
        kwargs["experts_implementation"] = experts_implementation
    if is_vlm and "key_mapping" not in kwargs:
        vlm_key_mapping = _get_vlm_key_mapping(config)
        if vlm_key_mapping is not None:
            kwargs["key_mapping"] = vlm_key_mapping

    model = cls_class.from_pretrained(
        model_name_or_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch_dtype,  # default: bf16
        quantization_config=nf4_config,
        device_map=device_map,
        **kwargs,
    )

    # Restore non-persistent mean/std buffers after from_pretrained() exits meta-device
    # initialization; otherwise transformers v5 materializes them with uninitialized memory.
    mean = getattr(config, "mean", None)
    std = getattr(config, "std", None)
    model.mean.fill_(0.0 if mean is None else mean)
    model.std.fill_(1.0 if std is None else std)

    eff_experts_impl = getattr(
        model.config,
        "_experts_implementation_internal",
        getattr(model.config, "_experts_implementation", None),
    )
    if eff_experts_impl is not None:
        logger.info(f"[MoE] experts_implementation (resolved): {eff_experts_impl}")

    # LoRA
    if lora_rank > 0:
        model.enable_input_require_grads()
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
        )
        model = get_peft_model(model, lora_config)

        if load_in_4bit:
            for name, module in model.named_modules():
                if isinstance(module, LoraLayer):
                    module = module.to(torch.bfloat16)
                if "norm" in name:
                    module = module.to(torch.float32)
                if value_head_prefix in name or "embed_tokens" in name:
                    if hasattr(module, "weight"):
                        module = module.to(torch.bfloat16)

    # VLM: optionally freeze the vision encoder/projector (and any LoRA adapters attached to it)
    # while keeping the language backbone and regression head trainable.
    if is_vlm and freeze_visual_encoder:
        for name, param in model.named_parameters():
            stripped = name.removeprefix("base_model.model.")
            is_value_head = stripped == value_head_prefix or stripped.startswith(f"{value_head_prefix}.")
            if "language_model" not in name and "text_model" not in name and not is_value_head:
                param.requires_grad = False

    # MoE - balancing loss
    model_config = model.config.to_dict()
    if "output_router_logits" in model_config:
        print("[MoE] set output_router_logits as True")
        model.config.output_router_logits = True

    set_z3_leaf_modules(model, detect_hybrid=False)

    # https://github.com/huggingface/transformers/issues/26877
    model.config.use_cache = False

    # NOTE: For reward model training only, intialize value_head manually
    # because deepspeed.zero.Init() will not intialize them.
    # TODO: Find a better way to clarify reward model training.
    if init_value_head:
        value_head = getattr(model, value_head_prefix)
        if dschf is not None:
            import deepspeed

            logger.info("initialize value_head for ZeRO-3 reward model training.")
            with deepspeed.zero.GatheredParameters([value_head.weight], modifier_rank=0):
                if torch.distributed.get_rank() == 0:
                    value_head.weight.data.normal_(mean=0.0, std=1 / (hidden_size + 1))
        else:
            value_head.weight.data.normal_(mean=0.0, std=1 / (hidden_size + 1))

    return model


def _get_reward_model(base_pretrained_model, base_llm_model, value_head_prefix="score", packing_samples=False):
    class RewardModel(base_pretrained_model):
        supports_gradient_checkpointing = True

        def __init__(self, config: AutoConfig):
            super().__init__(config)
            base_model = base_llm_model(config)
            setattr(self, self.base_model_prefix, base_model)

            self.value_head_prefix = value_head_prefix
            hidden_size = config.get_text_config().hidden_size
            setattr(self, value_head_prefix, nn.Linear(hidden_size, 1, bias=False))

            self.packing_samples = packing_samples
            self.is_vlm = hasattr(config, "vision_config")
            self._vlm_config = config if self.is_vlm else None
            self._mm_token_type_key = _detect_mm_token_type_key(base_model) if self.is_vlm else None

            # mean std
            self.normalize_reward = config.normalize_reward
            self.register_buffer("mean", torch.zeros(1), persistent=False)
            self.register_buffer("std", torch.ones(1), persistent=False)

            # load mean/std from config.json
            mean = getattr(config, "mean", None)
            std = getattr(config, "std", None)
            if mean is not None:
                self.mean[0] = mean
            if std is not None:
                self.std[0] = std

            # Required by Transformers v5 to register derived model metadata such as
            # all_tied_weights_keys before from_pretrained() finalizes loading.
            self.post_init()

        def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            return_output=False,
            ring_attn_group=None,
            pad_sequence=False,
            packed_seq_lens=None,
            **mm_inputs,
        ) -> torch.Tensor:
            batch, seqlen = input_ids.size()
            eos_indices = attention_mask.size(1) - 1 - attention_mask.long().fliplr().argmax(dim=1, keepdim=True)
            forward_attention_mask = attention_mask
            if self.packing_samples:
                input_ids, position_ids, _, ring_attn_pad_len, indices = unpad_and_slice_tensor(
                    input_ids, attention_mask, ring_attn_group
                )
                forward_attention_mask = None
            elif self.is_vlm:
                # Let VLMs compute multimodal position_ids (e.g. 3D M-RoPE on Qwen2.5-VL/Qwen3.5).
                position_ids = None
                mm_inputs = _prepare_vlm_forward_kwargs(
                    self._vlm_config, self._mm_token_type_key, input_ids, mm_inputs
                )
            else:
                # https://github.com/OpenRLHF/OpenRLHF/issues/217
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)

            outputs = getattr(self, self.base_model_prefix)(
                input_ids, attention_mask=forward_attention_mask, position_ids=position_ids, **mm_inputs
            )
            last_hidden_states = outputs["last_hidden_state"]

            values = getattr(self, self.value_head_prefix)(last_hidden_states).squeeze(-1)

            if self.packing_samples:
                values = gather_and_pad_tensor(values, ring_attn_group, ring_attn_pad_len, indices, batch, seqlen)
            reward = values.gather(dim=1, index=eos_indices).squeeze(1)

            if not self.training and self.normalize_reward:
                reward = (reward - self.mean) / self.std

            return (reward, outputs) if return_output else reward

    return RewardModel


def _get_critic_model(base_pretrained_model, base_llm_model, value_head_prefix="score", packing_samples=False):
    class CriticModel(base_pretrained_model):
        supports_gradient_checkpointing = True

        def __init__(self, config: AutoConfig):
            super().__init__(config)
            base_model = base_llm_model(config)
            setattr(self, self.base_model_prefix, base_model)

            self.value_head_prefix = value_head_prefix
            hidden_size = config.get_text_config().hidden_size
            setattr(self, value_head_prefix, nn.Linear(hidden_size, 1, bias=False))

            self.packing_samples = packing_samples
            self.is_vlm = hasattr(config, "vision_config")
            self._vlm_config = config if self.is_vlm else None
            self._mm_token_type_key = _detect_mm_token_type_key(base_model) if self.is_vlm else None

            # mean std
            self.normalize_reward = config.normalize_reward
            self.register_buffer("mean", torch.zeros(1), persistent=False)
            self.register_buffer("std", torch.ones(1), persistent=False)

            # load mean/std from config.json
            mean = getattr(config, "mean", None)
            std = getattr(config, "std", None)
            if mean is not None:
                self.mean[0] = mean
            if std is not None:
                self.std[0] = std

            # Required by Transformers v5 to register derived model metadata such as
            # all_tied_weights_keys before from_pretrained() finalizes loading.
            self.post_init()

        def forward(
            self,
            input_ids: torch.LongTensor = None,
            action_mask: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            return_output=False,
            ring_attn_group=None,
            packed_seq_lens=None,
            **mm_inputs,
        ) -> torch.Tensor:
            batch, seqlen = input_ids.size()
            forward_attention_mask = attention_mask
            if self.packing_samples:
                input_ids, position_ids, _, ring_attn_pad_len, indices = unpad_and_slice_tensor(
                    input_ids, attention_mask, ring_attn_group
                )
                forward_attention_mask = None
            elif self.is_vlm:
                # Let VLMs compute multimodal position_ids (e.g. 3D M-RoPE on Qwen2.5-VL/Qwen3.5).
                position_ids = None
                mm_inputs = _prepare_vlm_forward_kwargs(
                    self._vlm_config, self._mm_token_type_key, input_ids, mm_inputs
                )
            else:
                # https://github.com/OpenRLHF/OpenRLHF/issues/217
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)

            outputs = getattr(self, self.base_model_prefix)(
                input_ids, attention_mask=forward_attention_mask, position_ids=position_ids, **mm_inputs
            )

            if action_mask is None:
                assert return_output
                return outputs

            last_hidden_states = outputs["last_hidden_state"]
            values = getattr(self, self.value_head_prefix)(last_hidden_states).squeeze(-1)  # (1, total_seqs)

            if self.packing_samples:
                values = gather_and_pad_tensor(values, ring_attn_group, ring_attn_pad_len, indices, batch, seqlen)

            values = values[:, :-1]
            # normalize reward
            if self.normalize_reward:
                values = (values - self.mean) / self.std

            action_values = values[:, -action_mask.shape[1] :] * action_mask.float()

            if return_output:
                return (action_values, outputs)
            else:
                return action_values

    return CriticModel
