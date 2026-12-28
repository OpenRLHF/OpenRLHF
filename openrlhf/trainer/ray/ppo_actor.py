import math
import os
from abc import ABC
from dataclasses import fields
from functools import cached_property
from typing import Dict, Iterator, List, Optional, Tuple, Union

import deepspeed
import ray
import torch
import torch.distributed
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from vllm.distributed.weight_transfer import (
    ParamMeta,
    RayVLLMWeightSyncClient,
    WeightSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo
from vllm.utils.network_utils import get_open_port

from openrlhf.models import Actor, PolicyLoss, aggregate_loss
from openrlhf.models.utils import compute_approx_kl, log_probs_from_logits, masked_mean
from openrlhf.trainer.ppo_utils.experience import Experience
from openrlhf.utils import get_tokenizer
from openrlhf.utils.deepspeed import DeepspeedStrategy
from openrlhf.utils.deepspeed.deepspeed_utils import (
    offload_deepspeed_states,
    reload_deepspeed_states,
)
from openrlhf.utils.distributed_util import torch_dist_barrier_and_cuda_sync
from openrlhf.utils.logging_utils import init_logger
from openrlhf.utils.loss_utils import get_loss_batch_info, iter_grad_accum_global_norm
from openrlhf.utils.vlm_utils import merge_mm_train_inputs

from ..ppo_utils import NaiveReplayBuffer

logger = init_logger(__name__)

from .launcher import BaseModelActor


class ActorWeights(WeightSource):
    """The actor's weights as a weight sync sends them: full tensors under their parameter names."""

    def __init__(self, actor: Actor, ds_args):
        self.actor = actor
        self.ds_args = ds_args

    @cached_property
    def metadata(self) -> List[ParamMeta]:
        # Read off one pass over the weights, so it cannot disagree with what iter_full sends: vLLM
        # sizes its receive buffers from this list, and a disagreement hangs the transfer.
        return [ParamMeta(name, weight.dtype, tuple(weight.shape)) for name, weight in self.iter_full()]

    def iter_full(self) -> Iterator[Tuple[str, torch.Tensor]]:
        """Gathering a ZeRO-3 / AutoTP parameter is a collective, so every actor rank iterates this in step."""
        model = self.actor.model.module
        for name, param in model.named_parameters():
            # VLM: only sync trainable (language model) params — vision encoder is frozen.
            if getattr(self.actor, "is_vlm", False) and not param.requires_grad:
                continue
            if self.ds_args.tensor_parallel_size > 1:
                gathered = deepspeed.module_inject.layers.GatherReplacedLayerParams([param], model, enabled=True)
            else:
                gathered = deepspeed.zero.GatheredParameters([param], enabled=self.ds_args.zero_stage == 3)
            with gathered:
                # vLLM packs a chunk of tensors after iterating past them, when a gathered
                # parameter has been released again, so hand over a copy.
                yield name, param.data.clone()


class ActorPPOTrainer(ABC):

    def __init__(
        self,
        strategy,
        actor: Actor,
        ema_model: Actor,
        actor_optim: Optimizer,
        actor_scheduler,
        ema_beta: float = 0.992,
        micro_train_batch_size: int = 8,
        buffer_limit: int = 0,
        buffer_cpu_offload: bool = True,
        eps_clip: float = 0.2,
        tokenizer=None,
        dataloader_pin_memory: bool = True,
        vllm_engines: List = None,
        **kwargs,
    ):
        """PPOTrainer for ray.

        Args:
            vllm_engines (List, optional): vllm engines for text generation, if not specified, generate text by actor model directly. Defaults to None.
        """
        self.strategy = strategy
        self.args = strategy.args
        self.tokenizer = tokenizer
        self.generate_kwargs = kwargs
        self.dataloader_pin_memory = dataloader_pin_memory
        self.micro_train_batch_size = micro_train_batch_size
        self.ema_beta = ema_beta

        self.actor = actor
        self.ema_model = ema_model
        self.actor_optim = actor_optim
        self.actor_scheduler = actor_scheduler
        self.vllm_engines = vllm_engines
        self.max_epochs = self.args.train.max_epochs

        self.actor_loss_fn = PolicyLoss(
            clip_eps_low=self.args.actor.eps_clip_low_high[0],
            clip_eps_high=self.args.actor.eps_clip_low_high[1],
            dual_clip=self.args.actor.dual_clip,
            token_level_loss=self.args.actor.loss_agg_mode == "token-mean",
            policy_loss_type=self.args.actor.policy_loss_type,
            is_correction_level=self.args.algo.advantage.is_correction_level,
            is_correction_mode=self.args.algo.advantage.is_correction_mode,
            is_correction_gating=self.args.algo.advantage.is_correction_gating,
            is_correction_threshold=self.args.algo.advantage.is_correction_threshold,
        )

        # Mixtral 8x7b
        self.aux_loss = self.args.actor.aux_loss_coef > 1e-8

        self.replay_buffer = NaiveReplayBuffer(
            micro_train_batch_size,
            buffer_limit,
            buffer_cpu_offload,
            self.args.ds.packing_samples,
            self.args.train.dynamic_batch_enable,
        )

        if self.vllm_engines is not None:
            self._init_vllm_weight_transfer()

        torch_dist_barrier_and_cuda_sync()

    def _init_vllm_weight_transfer(self):
        """Join vLLM's weight transfer (vLLM docs: training/weight_transfer); every actor rank calls this.

        Rank 0 is the only sender, the other ranks only take part in the ZeRO-3 / AutoTP gathers.
        Engines that share GPUs with the actor (hybrid engine) read the weights over CUDA IPC.
        Otherwise rank 0 forms an NCCL group with every vLLM worker, e.g. 3 engines with TP=4:
            [    0,      1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12]
            |ds rank 0 |  engine-0  |  engine-1  |   engine-2   |
        """
        args = self.strategy.args
        rank = torch.distributed.get_rank()
        source = ActorWeights(self.actor, args.ds)
        # 512 MiB chunks: both sides hold a buffer per chunk next to the model, and vLLM's
        # default of 1 GiB is too much headroom at a high gpu_memory_utilization.
        chunk_bytes = 512 * 1024**2
        if args.train.colocate_all and not args.train.async_enable:
            # A CUDA IPC chunk is one buffer of fixed size, so it must also hold the largest tensor.
            largest = max(math.prod(meta.shape) * meta.dtype.itemsize for meta in source.metadata)
            init_info = IPCTrainerInitInfo(rank=rank, packed=True, packed_buffer_size_bytes=max(chunk_bytes, largest))
        else:
            init_info = NCCLTrainerInitInfo(
                master_address=ray.util.get_node_ip_address(),
                master_port=get_open_port(),
                world_size=1 + args.vllm.num_engines * args.vllm.tensor_parallel_size,
                rank=rank,
                packed=True,
                packed_buffer_size_bytes=chunk_bytes,
            )
        self._weight_transfer = WeightTransferTrainerFactory.trainer_init(
            init_info=init_info, client=RayVLLMWeightSyncClient(self.vllm_engines), source=source
        )

    def ppo_train(self, kl_ctl: float):
        # replay buffer may be empty at first, we should rebuild at each training
        if self.args.train.dynamic_batch_enable:
            self.replay_buffer.setup_dynamic_batch(self.strategy)

        should_shuffle = (
            self.strategy.ring_attn_group is None
            and self.args.ds.tensor_parallel_size <= 1
            and not self.args.train.dynamic_batch_enable
        )
        dataloader = DataLoader(
            self.replay_buffer,
            batch_size=self.replay_buffer.sample_batch_size,
            shuffle=should_shuffle,
            drop_last=True,
            pin_memory=self.dataloader_pin_memory,
            collate_fn=self.replay_buffer.collate_fn,
        )
        device = torch.cuda.current_device()

        status_list = []
        status_mean = {}
        for epoch in range(self.max_epochs):
            pbar = tqdm(
                dataloader,
                desc=f"Train epoch [{epoch + 1}/{self.max_epochs}]",
                disable=not self.strategy.is_rank_0(),
            )
            # Pair each experience with its loss normalization. Dynamic batching computes it
            # from the replay buffer inside training_step (loss_batch_info=None); otherwise we
            # normalize by the optimizer-step window's global action-token count.
            if self.args.train.dynamic_batch_enable:
                micro_batches = ((exp, None) for exp in pbar)
            else:
                micro_batches = iter_grad_accum_global_norm(
                    pbar, self.strategy, self.strategy.accumulated_gradient, lambda e: e.action_mask
                )
            for step, (experience, loss_batch_info) in enumerate(micro_batches):

                experience.to_device(device)
                status = self.training_step(experience, kl_ctl, step, loss_batch_info)

                metrics = status["metrics"]
                weights = status["weights"]
                n_tokens = status["num_action_tokens"]
                n_samples = status["num_samples"]

                reduced_status = {"_num_action_tokens": n_tokens, "_num_samples": n_samples}
                last_metrics = {}
                for k, value in metrics.items():
                    weight = weights[k]
                    if weight is None:
                        last_metrics[k] = value
                        continue
                    scale = n_tokens if weight == "token" else n_samples
                    reduced_status[k] = (
                        value.float().mean().item() * scale if isinstance(value, torch.Tensor) else value * scale
                    )

                reduced_status = self.strategy.all_reduce(reduced_status)

                n_tokens = reduced_status.pop("_num_action_tokens")
                n_samples = reduced_status.pop("_num_samples")
                merged_status = {}
                for k, value in reduced_status.items():
                    denom = n_tokens if weights[k] == "token" else n_samples
                    merged_status[k] = value / denom

                merged_status.update(last_metrics)
                merged_status["_num_samples"] = n_samples
                merged_status["_num_action_tokens"] = n_tokens
                merged_status["_weights"] = weights
                actor_lr = merged_status.get("actor_lr", 0)

                short_status = {
                    "act_loss": merged_status["policy_loss"],
                    "reward": merged_status.get("reward", 0),
                    "return": merged_status.get("return", 0),
                    "gen_len": merged_status.get("response_length", 0),
                    "tot_len": merged_status.get("total_length", 0),
                    "kl": merged_status.get("kl", 0),
                    "act_lr": actor_lr,
                    "grad_norm": merged_status.get("actor_grad_norm", 0),
                }
                if "entropy_loss" in merged_status:
                    short_status["ent_loss"] = merged_status["entropy_loss"]

                status_list.append(merged_status)
                pbar.set_postfix(short_status)

        if status_list:
            total_tokens = sum(s["_num_action_tokens"] for s in status_list)
            total_samples = sum(s["_num_samples"] for s in status_list)
            status_mean = {}
            for k in set().union(*(s.keys() for s in status_list)):
                if k in ("_num_samples", "_num_action_tokens", "_weights"):
                    continue
                if k in ("actor_grad_norm", "actor_lr"):
                    vals = [s[k] for s in status_list if k in s]
                    status_mean[k] = vals[-1] if vals else 0.0
                elif status_list[0].get("_weights", {}).get(k) == "token":
                    status_mean[k] = sum(s.get(k, 0) * s["_num_action_tokens"] for s in status_list) / total_tokens
                else:
                    status_mean[k] = sum(s.get(k, 0) * s["_num_samples"] for s in status_list) / total_samples
        return status_mean

    def training_step(
        self, experience: Experience, kl_ctl: float, step: int, loss_batch_info: Optional[Dict] = None
    ) -> Dict[str, float]:
        self.actor.train()

        sequences = experience.sequences
        action_mask = experience.action_mask
        attention_mask = experience.attention_mask
        packed_seq_lens = None
        old_action_log_probs = experience.action_log_probs
        advantages = experience.advantages
        # --algo.kl.ref rollout: the KL loss pulls the policy toward the log-probs vLLM sampled
        # the tokens with (REINFORCE-K) instead of toward a frozen reference model.
        if self.args.algo.kl.ref == "rollout":
            base_action_log_probs = experience.rollout_log_probs
        else:
            base_action_log_probs = experience.base_action_log_probs
        # loss_batch_info is precomputed per optimizer-step window on the non-dynamic path
        # (global token-mean over the step); the dynamic path computes it from the replay buffer.
        if loss_batch_info is None:
            loss_batch_info = get_loss_batch_info(
                self.strategy,
                action_mask,
                replay_buffer=self.replay_buffer,
                step=step,
                dynamic_batch=self.args.train.dynamic_batch_enable,
            )

        # VLM: merge pre-processed multimodal inputs for training forward
        mm_inputs = {}
        if (
            hasattr(experience, "mm_train_inputs")
            and experience.mm_train_inputs
            and getattr(self.actor, "is_vlm", False)
        ):
            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, sequences.device)

        # actor loss
        score_centering = getattr(self.args.algo, "score_centering_topk", 0)
        action_log_probs, output = self.actor(
            sequences,
            action_mask,
            attention_mask=attention_mask,
            return_output=True,
            ring_attn_group=self.strategy.ring_attn_group,
            packed_seq_lens=packed_seq_lens,
            return_entropy=self.args.actor.entropy_coef is not None,
            **mm_inputs,
        )

        # loss function
        if score_centering:
            if experience.rollout_topk_ids is None or experience.rollout_topk_log_probs is None:
                raise ValueError("Score centering requires rollout top-k probabilities")
            if self.strategy.ring_attn_group is not None:
                raise ValueError("Score centering does not yet support ring attention")
            batch, seqlen = sequences.shape
            left_pad = seqlen - 1 - action_mask.shape[1]
            # A model row predicts the next token, whose sampler head is stored with that token.
            # Pad the final row, which has no next action, before selecting packed rows.
            ids = torch.nn.functional.pad(experience.rollout_topk_ids.transpose(1, 2), (0, 0, left_pad, 1))
            sampler_logp = torch.nn.functional.pad(
                experience.rollout_topk_log_probs.transpose(1, 2), (0, 0, left_pad, 1), value=float("-inf")
            )
            if self.actor.packing_samples:
                indices = attention_mask.flatten().nonzero(as_tuple=True)[0]
                ids = ids.reshape(batch * seqlen, -1).index_select(0, indices).unsqueeze(0)
                sampler_logp = sampler_logp.reshape(batch * seqlen, -1).index_select(0, indices).unsqueeze(0)
            logits = output.logits
            ids = ids.long()
            head_logits = logits.gather(-1, ids)
            anchor_logp = log_probs_from_logits(logits, ids[..., 0]).unsqueeze(-1)
            head_logp = head_logits - head_logits[..., :1] + anchor_logp
            with torch.no_grad():
                p, q = head_logp.exp(), sampler_logp.exp()
                p_mass, q_mass = p.sum(-1), q.sum(-1)
                rho = (1 - q_mass).clamp_min(1e-6) / (1 - p_mass).clamp_min(1e-6)
                residual = q - rho.unsqueeze(-1) * p
            correction = (residual * head_logp).sum(-1)
            if self.actor.packing_samples:
                correction = (
                    correction.new_zeros(batch * seqlen).scatter(0, indices, correction.flatten()).view(batch, seqlen)
                )
                q_mass = q_mass.new_zeros(batch * seqlen).scatter(0, indices, q_mass.flatten()).view(batch, seqlen)
            correction = correction[:, :-1][:, -action_mask.shape[1] :]
            q_mass = q_mass[:, :-1][:, -action_mask.shape[1] :]
            token_loss = -advantages.detach() * (action_log_probs - correction)
            actor_loss = aggregate_loss(
                token_loss,
                action_mask,
                token_level_loss=self.args.actor.loss_agg_mode == "token-mean",
                **loss_batch_info,
            )
            experience.info["score_centering_head_mass"] = masked_mean(q_mass, action_mask).detach()
            experience.info["score_centering_correction"] = masked_mean(correction, action_mask).detach()
        else:
            actor_loss, clip_ratio, ppo_kl, vllm_kl, is_filter_ratio = self.actor_loss_fn(
                action_log_probs,
                old_action_log_probs,
                advantages,
                action_mask=experience.action_mask,
                rollout_log_probs=experience.rollout_log_probs,
                **loss_batch_info,
            )
            experience.info["ppo_clip_ratio"] = clip_ratio.detach()
            experience.info["ppo_kl"] = ppo_kl.detach()
            if vllm_kl is not None:
                experience.info["vllm_kl"] = vllm_kl.detach()
                experience.info["is_filter_ratio"] = is_filter_ratio.detach()

        if self.args.algo.kl.use_loss:
            if self.args.algo.kl.init_coef > 0:
                kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    log_probs_old=old_action_log_probs,
                    kl_estimator=self.args.algo.kl.estimator,
                    unbiased_gradient=self.args.algo.kl.unbiased_gradient,
                )
                logprobs_diff = action_log_probs.float() - base_action_log_probs.float()
            else:
                kl = torch.zeros_like(action_log_probs)
                logprobs_diff = torch.zeros_like(action_log_probs)
            kl_loss = aggregate_loss(kl, experience.action_mask, **loss_batch_info)
            logprobs_diff = masked_mean(logprobs_diff, experience.action_mask)
            experience.info["kl"] = kl_loss.detach()
            experience.info["logprobs_diff"] = logprobs_diff.detach()
        else:
            kl_loss = 0

        loss = actor_loss + kl_loss * kl_ctl
        # mixtral
        if self.aux_loss:
            aux_loss = output.aux_loss * self.args.actor.aux_loss_coef
            if self.args.train.dynamic_batch_enable:
                aux_loss = aux_loss * self.replay_buffer.dynamic_sample_loss_scale[step]
            loss += aux_loss
        # entropy loss
        if self.args.actor.entropy_coef is not None:
            entropy_loss = aggregate_loss(
                output.entropy[:, -experience.action_mask.shape[1] :],
                experience.action_mask,
                **loss_batch_info,
            )
            if self.args.actor.entropy_coef != 0:
                loss -= entropy_loss * self.args.actor.entropy_coef

        self.strategy.backward(loss, self.actor, self.actor_optim)
        if self.args.train.dynamic_batch_enable:
            if self.replay_buffer.dynamic_optimizer_step[step]:
                self.strategy.optimizer_step(self.actor_optim, self.actor, self.actor_scheduler, name="actor")
        else:
            self.strategy.optimizer_step(self.actor_optim, self.actor, self.actor_scheduler, name="actor")

        if self.ema_model:
            if self.args.train.dynamic_batch_enable:
                if self.replay_buffer.dynamic_optimizer_step[step]:
                    self.strategy.moving_average(self.actor, self.ema_model, self.ema_beta, "cuda")
            else:
                self.strategy.moving_average(self.actor, self.ema_model, self.ema_beta, "cuda")

        # Per-token losses (0-D tensors, shape carries weighting info for ppo_train)
        metrics = {"policy_loss": actor_loss.detach()}
        weights = {"policy_loss": "token"}
        if self.args.actor.entropy_coef is not None:
            metrics["entropy_loss"] = entropy_loss.detach()
            weights["entropy_loss"] = "token"

        # Non-reducible meta
        metrics["actor_lr"] = self.actor_scheduler.get_last_lr()[0]
        weights["actor_lr"] = None
        is_optimizer_step = not self.args.train.dynamic_batch_enable or self.replay_buffer.dynamic_optimizer_step[step]
        if is_optimizer_step:
            metrics["actor_grad_norm"] = self.strategy.get_grad_norm(self.actor)
            weights["actor_grad_norm"] = None

        # Merge all loggable tensors.
        # `info` keeps algorithm metrics; episode tensor fields are added explicitly below.
        for k, v in experience.info.items():
            if isinstance(v, torch.Tensor):
                metrics[k] = v
                weights[k] = "token" if v.dim() == 0 else "sample"
            elif isinstance(v, list):
                metrics[k] = torch.tensor(v, dtype=torch.float)
                weights[k] = "sample"

        for f in fields(Experience):
            if f.name in {"rewards", "scores"} or not Experience.is_episode_tensor_field(f.name):
                continue
            value = getattr(experience, f.name)
            if isinstance(value, torch.Tensor) and f.name not in metrics:
                metrics[f.name] = value
                weights[f.name] = "sample"

        return {
            "metrics": metrics,
            "weights": weights,
            "num_samples": float(experience.action_mask.shape[0]),
            "num_action_tokens": float(experience.action_mask.sum().item()),
        }

    def broadcast_to_vllm(self):
        """One weight sync, on every actor rank: rank 0 sends, the others join the gathers."""
        use_prefix_cache = getattr(self.strategy.args.vllm, "enable_prefix_caching", False)
        cache_reset_refs = []
        if use_prefix_cache and torch.distributed.get_rank() == 0:
            # clear prefix cache
            for engine in self.vllm_engines:
                cache_reset_refs.append(engine.reset_prefix_cache.remote())

        torch.cuda.empty_cache()
        self._weight_transfer.send_weights()

        if cache_reset_refs:
            ray.get(cache_reset_refs)
        torch.cuda.empty_cache()
        torch_dist_barrier_and_cuda_sync()


@ray.remote(num_gpus=1)
class PolicyModelActor(BaseModelActor):
    def init_model_from_pretrained(self, strategy: DeepspeedStrategy, pretrain, max_steps=None, vllm_engines=None):
        args = strategy.args
        self.save_hf_ckpt = args.ckpt.save_hf
        self.disable_ds_ckpt = args.ckpt.disable_ds
        self.vllm_engines = vllm_engines
        self.max_steps = max_steps

        self._setup_distributed(strategy)

        actor = Actor(
            pretrain,
            attn_implementation=strategy.args.ds.attn_implementation,
            experts_implementation=strategy.args.ds.experts_implementation,
            param_dtype=strategy.args.ds.param_dtype,  # default: bf16
            load_in_4bit=strategy.args.ds.load_in_4bit,
            lora_rank=strategy.args.ds.lora.rank,
            lora_alpha=strategy.args.ds.lora.alpha,
            target_modules=strategy.args.ds.lora.target_modules,
            lora_dropout=strategy.args.ds.lora.dropout,
            ds_config=strategy.get_ds_train_config(),
            packing_samples=strategy.args.ds.packing_samples,
            temperature=strategy.args.rollout.temperature,
            use_liger_kernel=strategy.args.ds.use_liger_kernel,
            freeze_visual_encoder=getattr(strategy.args.actor, "freeze_visual_encoder", False),
        )
        strategy.print(actor)

        # configure tokenizer
        self.tokenizer = get_tokenizer(
            pretrain, actor.model, "left", strategy, use_fast=not strategy.args.data.disable_fast_tokenizer
        )

        if args.train.enable_ema:
            ema_model = Actor(
                pretrain,
                attn_implementation=strategy.args.ds.attn_implementation,
                experts_implementation=strategy.args.ds.experts_implementation,
                param_dtype=strategy.args.ds.param_dtype,  # default: bf16
                load_in_4bit=strategy.args.ds.load_in_4bit,
                ds_config=strategy.get_ds_eval_config(offload=True),
                packing_samples=strategy.args.ds.packing_samples,
            )
        else:
            ema_model = None

        if args.actor.gradient_checkpointing_enable:
            actor.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": args.actor.gradient_checkpointing_reentrant}
            )

        actor_cfg = dict(
            optim=args.actor.optim,
            muon=vars(args.actor.muon),
            adam=vars(args.actor.adam),
            lr_scheduler=args.actor.lr_scheduler,
            lr_warmup_ratio=args.actor.lr_warmup_ratio,
            min_lr_ratio=args.actor.min_lr_ratio,
            max_norm=args.actor.max_norm,
            scheduler_steps=max_steps,
        )
        self.actor, self.actor_optim, self.actor_scheduler = strategy.prepare((actor, actor_cfg))

        if ema_model:
            ema_model._offload = True
            self.ema_model = strategy.prepare(ema_model)
        else:
            self.ema_model = None

        # load checkpoint
        self.checkpoint_states = {}
        ckpt_path = os.path.join(args.ckpt.path, "_actor")
        if args.ckpt.load_enable and os.path.exists(ckpt_path):
            strategy.print(f"Loading the checkpoint: {ckpt_path}")
            _, states = strategy.load_ckpt(self.actor.model, ckpt_path)
            self.checkpoint_states = states

        # initial offload
        if strategy.args.ds.enable_sleep:
            offload_deepspeed_states(self.actor.model)

        # configure Trainer
        self.trainer = ActorPPOTrainer(
            strategy,
            self.actor,
            ema_model=self.ema_model,
            actor_optim=self.actor_optim,
            actor_scheduler=self.actor_scheduler,
            micro_train_batch_size=args.train.micro_batch_size,
            tokenizer=self.tokenizer,
            eps_clip=args.actor.eps_clip,
            ema_beta=args.train.ema_beta,
            vllm_engines=self.vllm_engines,
        )

    def fit(self, kl_ctl: float = 0):
        """Train actor model with the replay buffer."""
        torch.cuda.empty_cache()
        self.actor.train()
        status = self.trainer.ppo_train(kl_ctl)
        self.trainer.replay_buffer.clear()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return status

    def save_model(self):
        args = self.strategy.args

        # save model checkpoint after fitting on only rank0
        self.strategy.save_model(
            self.ema_model if args.train.enable_ema else self.actor,
            self.tokenizer,
            args.ckpt.output_dir,
        )

    def forward(
        self,
        sequences: torch.LongTensor,
        action_mask: Optional[Union[int, list[int]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        packed_seq_lens=None,
        mm_train_inputs_list=None,
    ) -> torch.Tensor:
        """Generates actor values."""
        device = torch.cuda.current_device()

        # VLM: merge pre-processed multimodal inputs from all samples in batch
        mm_inputs = {}
        if mm_train_inputs_list and getattr(self.actor, "is_vlm", False):
            mm_inputs = merge_mm_train_inputs(mm_train_inputs_list, device)

        self.actor.eval()
        with torch.no_grad():
            action_log_probs = self.actor(
                sequences.to(device),
                action_mask.to(device),
                attention_mask.to(device),
                ring_attn_group=self.strategy.ring_attn_group,
                **mm_inputs,
            )
        self.actor.train()  # reset model state
        return action_log_probs.to("cpu")

    def broadcast_to_vllm(self):
        self.trainer.broadcast_to_vllm()

    def get_checkpoint_states(self):
        return self.checkpoint_states

    def append(self, experience: Experience):
        self.trainer.replay_buffer.append(experience)

    def reload_states(self):
        reload_deepspeed_states(self.actor.model)

    def offload_states(self):
        offload_deepspeed_states(self.actor.model)

    def save_checkpoint(self, tag, client_states=None, metric_value=None, metric_key=None):
        args = self.strategy.args
        client_states = client_states or {}
        if not self.disable_ds_ckpt:
            self.strategy.save_ckpt(
                self.actor.model,
                os.path.join(args.ckpt.path, "_actor"),
                tag,
                args.ckpt.max_num,
                args.ckpt.max_mem,
                client_states,
                metric_value=metric_value,
                metric_key=metric_key,
            )
        if self.save_hf_ckpt:
            save_path = os.path.join(args.ckpt.path, f"{tag}_hf")
            self.strategy.save_model(
                self.ema_model if args.train.enable_ema else self.actor,
                self.tokenizer,
                save_path,
            )
        # wait
        torch_dist_barrier_and_cuda_sync()
