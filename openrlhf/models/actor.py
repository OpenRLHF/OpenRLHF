from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig
from transformers.integrations.deepspeed import HfDeepSpeedConfig

from .ring_attn_utils import gather_and_pad_tensor, packed_sequence_kwargs, unpad_and_slice_tensor
from .utils import compute_entropy, log_probs_from_logits, set_z3_leaf_modules


# Fix https://github.com/OpenRLHF/OpenRLHF/issues/1232
def _patch_zero3_weight_mapping():
    try:
        import transformers.integrations.deepspeed as hf_deepspeed
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    except (ImportError, AttributeError):
        return

    original_fn = getattr(hf_deepspeed, "_apply_weight_conversions_to_state_dict", None)
    if original_fn is None or getattr(original_fn, "_openrlhf_patched", False):
        return

    def patched_fn(model, state_dict, weight_mapping):
        model_state_dict = model.state_dict()
        renamings = [entry for entry in weight_mapping if isinstance(entry, WeightRenaming)]
        converters = [entry for entry in weight_mapping if isinstance(entry, WeightConverter)]
        prefix = model.base_model_prefix

        metadata = getattr(state_dict, "_metadata", None)
        exact_matches = {}
        mapped_state_dict = state_dict.copy()
        if metadata is not None:
            mapped_state_dict._metadata = metadata

        for key in list(state_dict.keys()):
            renamed_key, _ = rename_source_key(key, renamings, converters, prefix, model_state_dict)
            if renamed_key not in model_state_dict and key in model_state_dict:
                exact_matches[key] = mapped_state_dict.pop(key)

        converted_state_dict = original_fn(model, mapped_state_dict, weight_mapping)
        converted_state_dict.update(exact_matches)
        if metadata is not None:
            converted_state_dict._metadata = metadata
        return converted_state_dict

    patched_fn._openrlhf_patched = True
    hf_deepspeed._apply_weight_conversions_to_state_dict = patched_fn


class Actor(nn.Module):
    """
    Base class for Actor models in reinforcement learning.

    This class serves as a foundation for implementing various actor models, which are responsible for selecting actions based on the policy learned from the environment.

    Args:
        pretrain_or_model (nn.Module): A pretrained model or a new model instance to be used as the actor.
        attn_implementation (str, optional): Attention mechanism implementation to use. Defaults to "flash_attention_2".
        param_dtype (str, optional): Model data type ("bf16", "fp16"). Defaults to "bf16".
        load_in_4bit (bool, optional): Load the model in 4-bit precision. Defaults to False.
        lora_rank (int, optional): Rank for LoRA adaptation. Defaults to 0.
        lora_alpha (int, optional): Alpha parameter for LoRA. Defaults to 16.
        lora_dropout (float, optional): Dropout rate for LoRA layers. Defaults to 0.
        target_modules (list, optional): List of target modules for applying LoRA. Defaults to None.
        ds_config (dict, optional): Configuration for DeepSpeed, enabling model partitioning across multiple GPUs. Defaults to None.
        device_map (dict, optional): Device mapping for loading the model onto specific devices. Defaults to None.
        packing_samples (bool, optional): Whether to pack samples during training. Defaults to False.
        temperature (float, optional): Temperature for action selection. Defaults to 1.0.
        use_liger_kernel (bool, optional): Whether to use Liger Kernel for the model. Defaults to False.
    """

    def __init__(
        self,
        pretrain_or_model,
        attn_implementation="flash_attention_2",
        param_dtype="bf16",
        load_in_4bit=False,
        lora_rank=0,
        lora_alpha=16,
        lora_dropout=0,
        target_modules=None,
        ds_config=None,
        device_map=None,
        packing_samples=False,
        temperature=1.0,
        use_liger_kernel=False,
        freeze_visual_encoder=False,
        experts_implementation=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.temperature = temperature

        if packing_samples:
            config = (
                AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
                if isinstance(pretrain_or_model, str)
                else getattr(pretrain_or_model, "config", None)
            )
            text_config = getattr(config, "text_config", config)
            # Position resets do not isolate recurrent or convolution state (#1421).
            if {"linear_attention", "conv"}.intersection(getattr(text_config, "layer_types", None) or []) or getattr(
                text_config, "model_type", None
            ) == "mamba2":
                raise ValueError(
                    "packing_samples is not supported for models with recurrent, convolutional, or state-space layers "
                    "(e.g. Qwen3.5, LFM2, Mamba2): state can leak across samples. Disable --ds.packing_samples and "
                    "--train.dynamic_batch_enable, and set --ds.ring_attn_size 1."
                )

        if isinstance(pretrain_or_model, str):
            # Support multiple attention mechanism implementations
            attn_impl = attn_implementation

            # Note: dschf is defined in function scope to avoid global effects
            # https://huggingface.co/docs/transformers/deepspeed#non-trainer-deepspeed-integration
            if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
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

            from openrlhf.utils.utils import is_vlm_model

            self.is_vlm = is_vlm_model(pretrain_or_model)

            if self.is_vlm and use_liger_kernel:
                raise ValueError(
                    "use_liger_kernel is not compatible with VLM models. "
                    "Liger kernel only supports CausalLM, not ImageTextToText."
                )

            if use_liger_kernel:
                from liger_kernel.transformers import AutoLigerKernelForCausalLM

                model_class = AutoLigerKernelForCausalLM
            elif self.is_vlm:
                model_class = AutoModelForImageTextToText
            else:
                model_class = AutoModelForCausalLM

            extra_from_pretrained_kwargs = {}
            if experts_implementation is not None:
                extra_from_pretrained_kwargs["experts_implementation"] = experts_implementation

            self.model = model_class.from_pretrained(
                pretrain_or_model,
                trust_remote_code=True,
                attn_implementation=attn_impl,
                quantization_config=nf4_config,
                torch_dtype=torch_dtype,  # default: bf16
                device_map=device_map,
                **extra_from_pretrained_kwargs,
            )

            eff_experts_impl = getattr(
                self.model.config,
                "_experts_implementation_internal",
                getattr(self.model.config, "_experts_implementation", None),
            )
            if eff_experts_impl is not None:
                print(f"[MoE] experts_implementation (resolved): {eff_experts_impl}")

            # VLM: optionally freeze the vision encoder so only the language
            # model backbone is trained.  Both Qwen3.5 and Gemma4 place
            # language params under "language_model.*" / "lm_head.*";
            # everything else (visual encoder, projector) gets frozen.
            if self.is_vlm and freeze_visual_encoder:
                for name, param in self.model.named_parameters():
                    if "language_model" not in name and "lm_head" not in name:
                        param.requires_grad = False

            # LoRA
            if lora_rank > 0:
                # https://github.com/huggingface/peft/issues/137
                self.model.enable_input_require_grads()
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    target_modules=target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                )
                self.model = get_peft_model(self.model, lora_config)

                if load_in_4bit:
                    for name, module in self.model.named_modules():
                        if isinstance(module, LoraLayer):
                            module = module.to(torch.bfloat16)
                        if "norm" in name:
                            module = module.to(torch.float32)
                        if "lm_head" in name or "embed_tokens" in name:
                            if hasattr(module, "weight"):
                                module = module.to(torch.bfloat16)

            # MoE - balancing loss
            model_config = self.model.config.to_dict()
            if "output_router_logits" in model_config:
                print("[MoE] set output_router_logits as True")
                self.model.config.output_router_logits = True

            set_z3_leaf_modules(self.model, detect_hybrid=False)

            # https://github.com/huggingface/transformers/issues/26877
            # Use `model.generate(use_cache=True)` instead.`
            self.model.config.use_cache = False

            # packing samples using Flash Attention 2
            self.packing_samples = packing_samples
        else:
            self.model = pretrain_or_model

        # Cache config before DeepSpeed wrapping (DS engine may expose .config as dict)
        self.config = getattr(self.model, "config", None)

    def forward(
        self,
        sequences: torch.LongTensor,
        action_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_output=False,
        allgather_logits=False,
        return_logprobs=False,
        ring_attn_group: Optional[dist.ProcessGroup] = None,
        packed_seq_lens: Optional[list[int]] = None,
        return_entropy=False,
        top_ids: Optional[torch.Tensor] = None,
        **mm_inputs,
    ) -> torch.Tensor:
        """Returns action log probs. With ``top_ids`` (score centering: the sampler's top-k ids per step,
        ``[B, S-1, k]``) the output also carries their log-probs, ``action_top_log_probs`` ``[B, A, k]``."""
        batch, seqlen = sequences.size()
        if self.packing_samples:
            mm_inputs.update(packed_sequence_kwargs(self.config, attention_mask, ring_attn_group))
            sequences, position_ids, rolled_sequences, ring_attn_pad_len, indices = unpad_and_slice_tensor(
                sequences, attention_mask, ring_attn_group
            )
            foward_attention_mask = None
        else:
            # https://github.com/OpenRLHF/OpenRLHF/issues/217
            rolled_sequences = torch.roll(sequences, shifts=-1, dims=1)
            foward_attention_mask = attention_mask

            if getattr(self, "is_vlm", False):
                # VLM: let the model compute its own position_ids
                # (Qwen3.5 uses M-RoPE 3D positions, Gemma4 uses standard positions).
                position_ids = None
                # Reconstruct token type mask (0=text, 1=image, 2=video) for
                # the full sequence including the response.  The processor only
                # produced this for the prompt.
                if mm_inputs:
                    cfg = self.config
                    token_type_ids = (sequences == cfg.image_token_id).to(torch.int32)
                    if getattr(cfg, "video_token_id", None) is not None:
                        token_type_ids[sequences == cfg.video_token_id] = 2
                    # Qwen: mm_token_type_ids (M-RoPE); Gemma: token_type_ids (bidir attn)
                    key = "mm_token_type_ids" if "image_grid_thw" in mm_inputs else "token_type_ids"
                    mm_inputs[key] = token_type_ids
            else:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)

        output = self.model(sequences, attention_mask=foward_attention_mask, position_ids=position_ids, **mm_inputs)
        # https://github.com/OpenRLHF/OpenRLHF/pull/634
        output["logits"] = output["logits"].to(torch.float32)
        # Scale once here so the entropy below and the log probs describe the same
        # temperature-scaled policy that the rollout sampled from.
        if self.temperature != 1.0:
            output["logits"].div_(self.temperature)

        if return_entropy:
            assert return_output
            entropy = compute_entropy(output["logits"])
            if self.packing_samples:
                entropy = gather_and_pad_tensor(entropy, ring_attn_group, ring_attn_pad_len, indices, batch, seqlen)
            setattr(output, "entropy", entropy[:, :-1])

        return_action_log_probs = action_mask is not None
        if not return_action_log_probs and not return_logprobs:
            assert return_output
            if allgather_logits and self.packing_samples:
                output["logits"] = gather_and_pad_tensor(
                    output["logits"], ring_attn_group, ring_attn_pad_len, indices, batch, seqlen
                )
            return output

        log_probs = log_probs_from_logits(output["logits"], rolled_sequences)

        # The top-k ids are extra targets of the same pass. They share the sampled token's normaliser,
        # so log p_v = x_v - x_y + log p_y: one gather, no second log-softmax. The ids are padded to
        # (B, S, k) like rolled_sequences (row t scores token t + 1) and packed in the labels' order.
        if top_ids is not None:
            ids = F.pad(top_ids, (0, 0, 0, 1))
            if self.packing_samples:
                ids = ids.flatten(0, 1)[indices].unsqueeze(0)
            head = output["logits"].gather(-1, torch.cat([rolled_sequences.unsqueeze(-1), ids], dim=-1))
            top_log_probs = head[..., 1:] - head[..., :1] + log_probs.unsqueeze(-1)
            if self.packing_samples:
                top_log_probs = gather_and_pad_tensor(
                    top_log_probs, ring_attn_group, ring_attn_pad_len, indices, batch, seqlen
                )
            setattr(output, "action_top_log_probs", top_log_probs[:, :-1][:, -action_mask.shape[1] :])

        if self.packing_samples:
            log_probs = gather_and_pad_tensor(log_probs, ring_attn_group, ring_attn_pad_len, indices, batch, seqlen)

        log_probs = log_probs[:, :-1]
        if not return_action_log_probs and return_logprobs:
            return (log_probs, output) if return_output else log_probs

        action_log_probs = log_probs[:, -action_mask.shape[1] :] * action_mask.float()

        return (action_log_probs, output) if return_output else action_log_probs

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs={"use_reentrant": False}):
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    def print_trainable_parameters(self):
        self.model.print_trainable_parameters()
