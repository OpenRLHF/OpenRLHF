import itertools
import time
from datetime import timedelta
from typing import List, Tuple

import ray
import torch

from openrlhf.models.utils import compute_approx_kl, compute_reward, masked_mean
from openrlhf.trainer.ppo_utils.experience import Experience
from openrlhf.trainer.ppo_utils.length_penalty import apply_length_penalties
from openrlhf.trainer.ray.launcher import RayActorGroup
from openrlhf.utils.logging_utils import init_logger
from openrlhf.utils.seqlen_balancing import (
    ceildiv,
    get_minimum_num_micro_batch_size,
    get_seqlen_balanced_partitions,
)

logger = init_logger(__name__)


class RemoteExperienceMaker:
    def __init__(
        self,
        actor_model_group: RayActorGroup,
        critic_model_group: RayActorGroup,
        reward_model_group: RayActorGroup,
        initial_model_group: RayActorGroup,
        kl_controller,
        strategy,
        tokenizer,
        **kwargs,
    ):
        super().__init__()

        self.strategy = strategy
        self.args = strategy.args
        self.advantage_estimator = strategy.args.algo.advantage.estimator

        self.actor_model_group = actor_model_group
        self.critic_model_group = critic_model_group
        self.reward_model_group = reward_model_group
        self.initial_model_group = initial_model_group
        self.tokenizer = tokenizer
        self.kl_ctl = kl_controller

    def split_rollout_samples(self, rollout_samples):
        for i, sample in enumerate(rollout_samples):
            sample.index = [i]

        samples_list = []
        effective_actor_num = (
            self.args.actor.num_nodes
            * self.args.actor.num_gpus_per_node
            // self.args.ds.ring_attn_size
            // self.args.ds.tensor_parallel_size
        )
        if self.args.train.dynamic_batch_enable:
            total_lengths = [int(s.total_length.item()) for s in rollout_samples]
            minimum_batch_num = get_minimum_num_micro_batch_size(
                total_lengths,
                self.args.rollout.max_tokens_per_gpu,
                self.args.ds.ring_attn_size,
                self.args.ds.tensor_parallel_size,
            )
            minimum_batch_num = minimum_batch_num // effective_actor_num * effective_actor_num
            num_batch = max(minimum_batch_num, effective_actor_num)
            batch_indexes = get_seqlen_balanced_partitions(total_lengths, num_batch, False)
            for micro_index in batch_indexes:
                micro_batch = [rollout_samples[idx] for idx in micro_index]
                concat_samples = Experience.concat_experiences(micro_batch, self.tokenizer.pad_token_id)
                samples_list.append(concat_samples)
        else:
            # ZeRO-3 gathers parameters collectively, so every DP rank must run the same number
            # of forwards. Round a short (terminal) rollout up to a multiple of the actor count;
            # otherwise the last ranks get fewer micro-batches and the others block forever.
            num_samples = len(rollout_samples)
            num_batch = ceildiv(ceildiv(num_samples, self.args.rollout.micro_batch_size), effective_actor_num)
            num_batch = max(min(num_batch, num_samples // effective_actor_num) * effective_actor_num, 1)
            for i in range(num_batch):
                concat_samples = Experience.concat_experiences(
                    rollout_samples[num_samples * i // num_batch : num_samples * (i + 1) // num_batch],
                    self.tokenizer.pad_token_id,
                )
                samples_list.append(concat_samples)
        return samples_list

    @torch.no_grad()
    def make_experience_batch(self, rollout_samples) -> List[Experience]:
        """
        Make a list of experience with the micro_rollout_batch_size.

        This method will first calculate the response sequences and rewards for the given prompts.
        Then, if we need certain processing for the rewards or do certain filtering, we can process the rollout as a whole.
        After that, we will calculate the advantages and returns for each experience.
        """
        # Each batch of samples will be scheduled to a effective Ray Actor (i.e, a DP rank)
        samples_list = self.split_rollout_samples(rollout_samples)

        # Make experiences (models forward: logprobs, values, rewards, and kl divergence)
        experiences = self.make_experience(samples_list)

        # Process experiences (reward shaping, etc.)
        experiences = self.compute_advantages_and_returns(experiences)
        return experiences

    # ── Remote model dispatch helpers ──

    def _dispatch_forward(self, group, sync_condition, **kwargs):
        """Dispatch a batched forward call and optionally sync + empty cache."""
        ref = group.async_run_method_batch(method_name="forward", **kwargs)
        if sync_condition:
            ray.get(ref)
            ray.get(group.async_run_method(method_name="empty_cache"))
        return ref

    def _flatten_results(self, refs, duplicate_factor):
        """Gather ray refs and flatten results, deduplicating ring_attn/tp copies."""
        return list(itertools.chain.from_iterable(ray.get(refs)[::duplicate_factor]))

    @torch.no_grad()
    def make_experience(self, samples_list: List[Experience]) -> List[Experience]:
        """Turn samples into experience by calculating logprobs, values, rewards, and kl divergence."""
        start_time = time.time()
        logger.info(f"🚀 Starting experience making with {sum([len(s.sequences) for s in samples_list])} samples")

        args = self.strategy.args
        device = "cpu"
        duplicate_factor = args.ds.ring_attn_size * args.ds.tensor_parallel_size
        dummy_ref = ray.put([[None]] * (len(samples_list) * duplicate_factor))

        # Extract tensors for batch processing
        sequences_list = [s.sequences for s in samples_list]
        attention_mask_list = [s.attention_mask for s in samples_list]
        action_mask_list = [s.action_mask for s in samples_list]
        forward_kwargs = dict(
            sequences=sequences_list, action_mask=action_mask_list, attention_mask=attention_mask_list
        )

        # VLM: pre-processed multimodal inputs needed by actor and reference models
        vlm_forward_kwargs = dict(forward_kwargs)
        if any(s.mm_train_inputs for s in samples_list):
            vlm_forward_kwargs["mm_train_inputs_list"] = [s.mm_train_inputs for s in samples_list]

        # ── Dispatch all model forward calls ──

        # Reward model
        opd = self.advantage_estimator == "opd"
        use_reward_model = samples_list[0].rewards is None and (not opd or args.algo.opd_reward_coef > 0)
        if use_reward_model:
            if self.reward_model_group is None:
                raise ValueError("reward_model_group is required when rewards are not precomputed")
            r_refs = self._dispatch_forward(
                self.reward_model_group,
                args.train.colocate_all,
                sequences=sequences_list,
                attention_mask=attention_mask_list,
                pad_sequence=[True] * len(samples_list),
            )
        else:
            r_refs = None

        # Actor model (receives mm_train_inputs_list for VLM)
        action_log_probs_ref = self._dispatch_forward(
            self.actor_model_group,
            args.train.colocate_all or args.train.colocate_actor_ref,
            **vlm_forward_kwargs,
        )

        # Critic model
        if self.critic_model_group is not None:
            if args.train.colocate_critic_reward and r_refs is not None:
                ray.get(r_refs)
                ray.get(self.reward_model_group.async_run_method(method_name="empty_cache"))

            value_ref = self._dispatch_forward(
                self.critic_model_group,
                args.train.colocate_all or args.train.colocate_critic_reward,
                **forward_kwargs,
            )
        else:
            value_ref = dummy_ref

        # Reference model (also receives mm_train_inputs_list for VLM)
        if self.initial_model_group is not None:
            base_action_log_probs_ref = self._dispatch_forward(
                self.initial_model_group,
                args.train.colocate_all or args.train.colocate_actor_ref,
                **vlm_forward_kwargs,
            )
        else:
            base_action_log_probs_ref = dummy_ref

        # ── Gather and flatten results ──

        action_log_probs_list = self._flatten_results(action_log_probs_ref, duplicate_factor)
        base_action_log_probs_list = self._flatten_results(base_action_log_probs_ref, duplicate_factor)
        value_list = self._flatten_results(value_ref, duplicate_factor)

        if use_reward_model:
            rewards_list = self._flatten_results(r_refs, duplicate_factor)
            for i, samples in enumerate(samples_list):
                samples.rewards = rewards_list[i]
                samples.info["reward"] = rewards_list[i]

        assert (
            len(samples_list) == len(action_log_probs_list) == len(base_action_log_probs_list) == len(value_list)
        ), f"len(samples_list): {len(samples_list)}, len(action_log_probs_list): {len(action_log_probs_list)}, len(base_action_log_probs_list): {len(base_action_log_probs_list)}, len(value_list): {len(value_list)}"

        # ── Compute KL and attach results to experiences ──

        for i, (samples, action_log_probs, base_action_log_probs, value) in enumerate(
            zip(samples_list, action_log_probs_list, base_action_log_probs_list, value_list)
        ):
            if opd and base_action_log_probs is None:
                raise ValueError("OPD requires teacher log probabilities (base_action_log_probs)")
            if (self.initial_model_group is not None) and (not args.algo.kl.use_loss):
                kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    kl_estimator=self.strategy.args.algo.kl.estimator,
                )
                logprobs_diff = action_log_probs.float() - base_action_log_probs.float()
            else:
                kl = torch.zeros_like(action_log_probs, dtype=action_log_probs.dtype, device=device)
                logprobs_diff = torch.zeros_like(action_log_probs, dtype=action_log_probs.dtype, device=device)
            kl_mean = masked_mean(kl, samples.action_mask, dim=-1)
            logprobs_diff_mean = masked_mean(logprobs_diff, samples.action_mask, dim=-1)

            if not args.algo.kl.use_loss and not opd:
                base_action_log_probs = None

            # Update experience with new information
            samples.action_log_probs = action_log_probs
            samples.base_action_log_probs = base_action_log_probs
            samples.values = value
            samples.kl = kl
            samples.info["kl"] = kl_mean
            samples.info["logprobs_diff"] = logprobs_diff_mean

        end_time = time.time()
        duration = end_time - start_time
        time_str = str(timedelta(seconds=duration)).split(".")[0]
        logger.info(f"✨ Experience making completed in {time_str}")
        return samples_list

    # ── Advantage and return computation ──

    @torch.no_grad()
    def compute_advantages_and_returns(self, experiences: List[Experience]) -> List[Experience]:
        """Compute shaped rewards, advantages, and returns for a batch of experiences."""
        args = self.strategy.args

        if self.advantage_estimator == "opd":
            for exp in experiences:
                if exp.base_action_log_probs is None:
                    raise ValueError("OPD requires teacher log probabilities (base_action_log_probs)")
                # The sampled reverse-KL signal is local to each action, without a suffix sum or whitening.
                log_ratio = exp.base_action_log_probs.float() - exp.action_log_probs.float()
                advantage = args.algo.opd_teacher_coef * log_ratio
                if args.algo.opd_reward_coef:
                    if exp.rewards is None:
                        raise ValueError("Hybrid OPD requires outcome rewards")
                    advantage += args.algo.opd_reward_coef * exp.rewards.float().view(-1, 1)
                exp.advantages = advantage.masked_fill(~exp.action_mask.bool(), 0)
                exp.returns = exp.advantages
                # Rollout metrics expect one reward per response even without an outcome scorer.
                if not args.algo.opd_reward_coef:
                    exp.rewards = exp.advantages.sum(-1) / exp.action_mask.sum(-1).clamp_min(1)
                exp.info["reward"] = exp.rewards
                exp.info["return"] = exp.returns.sum(-1)
                exp.base_action_log_probs = exp.kl = None
            return experiences

        # Use at least FP32 for reward penalties and group statistics.
        for experience in experiences:
            experience.rewards = experience.rewards.to(torch.promote_types(experience.rewards.dtype, torch.float32))

        # ── Length penalties (DAPO overlong / ProRL stop properly) ──
        apply_length_penalties(experiences, args)

        # ── Reward shaping (baseline subtraction) ──
        exp_len = [len(experience.index) for experience in experiences]
        indices = torch.tensor(list(itertools.chain.from_iterable(experience.index for experience in experiences)))
        raw_rewards = torch.cat([experience.rewards for experience in experiences], dim=0)
        rewards = torch.empty_like(raw_rewards)
        rewards[indices] = raw_rewards  # sorted by original prompt order

        rewards = rewards.reshape(-1, args.rollout.n_samples_per_prompt)

        if args.rollout.n_samples_per_prompt > 1:
            group_reward_stds = (
                rewards.std(-1, keepdim=True)
                .repeat(1, args.rollout.n_samples_per_prompt)
                .reshape(-1)[indices]
                .split(exp_len)
            )
            for experience, group_reward_std in zip(experiences, group_reward_stds):
                experience.info["group_reward_std"] = group_reward_std

        if args.algo.advantage.estimator == "rloo":
            baseline = (rewards.sum(-1, keepdim=True) - rewards) / (args.rollout.n_samples_per_prompt - 1)
            rewards = rewards - baseline
        elif args.algo.advantage.estimator in ["reinforce_baseline", "dr_grpo"]:
            rewards = rewards - rewards.mean(-1, keepdim=True)
        elif args.algo.advantage.estimator == "group_norm":
            group_max = rewards.max(-1, keepdim=True).values
            group_min = rewards.min(-1, keepdim=True).values
            rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
            # A group whose rewards are all equal carries no learning signal,
            # but float32 group statistics leave a residue around 1e-8 that
            # the 1e-9 epsilon above amplifies to advantages close to +-1.
            rewards = torch.where(group_max == group_min, torch.zeros_like(rewards), rewards)
        elif args.algo.advantage.estimator == "flash_reinforce":
            # FlashREINFORCE: baseline = mean over the whole rollout batch (the single-rollout
            # regime has no prompt group), no whitening below.
            rewards = rewards - rewards.mean()

        rewards = rewards.reshape(-1)[indices].split(exp_len)

        # ── Per-token advantages and returns ──
        for experience, reward in zip(experiences, rewards):
            reward = compute_reward(
                reward,
                self.kl_ctl.value,
                experience.kl,
                action_mask=experience.action_mask,
                reward_clip_range=args.reward.clip_range,
            )

            if self.advantage_estimator == "gae":
                experience.advantages, experience.returns = self.get_advantages_and_returns(
                    experience.values,
                    reward,
                    experience.action_mask,
                    args.algo.advantage.gamma,
                    args.algo.advantage.lambd,
                )
            elif self.advantage_estimator in [
                "reinforce",
                "rloo",
                "reinforce_baseline",
                "group_norm",
                "dr_grpo",
                "flash_reinforce",
            ]:
                if args.algo.advantage.gamma != 1.0 and self.advantage_estimator != "reinforce":
                    logger.warning(f"gamma is set to 1.0 for {self.advantage_estimator}")
                    args.algo.advantage.gamma = 1.0

                experience.returns = self.get_cumulative_returns(
                    reward,
                    experience.action_mask,
                    args.algo.advantage.gamma,
                )
                experience.advantages = experience.returns.clone()
            else:
                raise Exception(f"Unkown advantage_estimator {self.advantage_estimator}")

            experience.info["return"] = reward.sum(dim=-1)
            experience.kl = None

        # ── Normalize advantages across all experiences ──
        if args.algo.advantage.estimator in ["gae", "reinforce", "reinforce_baseline"]:
            all_advantages = torch.cat([exp.advantages.flatten() for exp in experiences], dim=0).float()
            all_action_masks = torch.cat([exp.action_mask.flatten() for exp in experiences], dim=0)
            num_actions = all_action_masks.sum()

            mean = (all_advantages * all_action_masks).sum() / num_actions
            if not args.algo.advantage.no_std_norm:
                var = ((all_advantages - mean).pow(2) * all_action_masks).sum() / num_actions
                rstd = var.clamp(min=1e-8).rsqrt()
            else:
                rstd = 1

            for exp in experiences:
                exp.advantages = (exp.advantages - mean) * rstd

        return experiences

    @torch.no_grad()
    def get_advantages_and_returns(
        self,
        values: torch.Tensor,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
        lambd: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Function that computes advantages and returns from rewards and values.
        Calculated as in the original PPO paper: https://arxiv.org/abs/1707.06347
        Note that rewards may include a KL divergence loss term.

        Advantages looks like this:
        Adv1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
              - V1 + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Returns looks like this:
        Ret1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
                   + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Input:
        - values: Tensor of shape (batch_size, response_size)
        - rewards: Tensor of shape (batch_size, response_size)

        Output:
        - advantages: Tensor of shape (batch_size, response_size)
        - returns: Tensor of shape (batch_size, response_size)
        """
        masked = torch.zeros_like(values, dtype=torch.bool) if action_mask is None else ~action_mask.bool()
        values = values.to(torch.promote_types(values.dtype, rewards.dtype))
        bootstrap = values.new_zeros(values.size(0))
        weighted_values = (1 - lambd) * values
        returns_reversed = []
        for t in reversed(range(rewards.size(1))):
            ret = rewards[:, t] + gamma * bootstrap
            # The lambda-return bootstraps from (1 - lambda) * V + lambda * R
            # at the next action. Observation tokens do not advance this recurrence.
            bootstrap = torch.where(masked[:, t], bootstrap, weighted_values[:, t] + lambd * ret)
            returns_reversed.append(ret)
        returns = torch.stack(returns_reversed[::-1], dim=1)
        advantages = (returns - values).masked_fill(masked, 0)
        return advantages.detach(), returns.masked_fill(masked, 0)

    @torch.no_grad()
    def get_cumulative_returns(
        self,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Function that computes advantages and returns from rewards using REINFORCE.
        REINFORCE uses cumulative returns without the GAE (Generalized Advantage Estimation).

        Input:
        - rewards: Tensor of shape (batch_size, response_size)
        - action_mask: Tensor of shape (batch_size, response_size), binary mask
        - gamma: discount factor; with a mask, it advances only on action tokens

        Output:
        - returns: Tensor of shape (batch_size, response_size)
        """
        response_length = rewards.size(1)
        returns = torch.zeros_like(rewards)
        cumulative_return = torch.zeros(rewards.size(0), device=rewards.device)

        if action_mask is not None:
            action_mask = action_mask.bool()
            rewards = action_mask * rewards
        if gamma == 1.0:  # the suffix sum of the masked rewards, without a Python step per token
            return rewards.float().flip(1).cumsum(1).flip(1).to(rewards.dtype)
        for t in reversed(range(response_length)):
            next_return = rewards[:, t] + gamma * cumulative_return
            if action_mask is None:
                cumulative_return = next_return
            else:
                cumulative_return = torch.where(action_mask[:, t], next_return, cumulative_return)
            returns[:, t] = cumulative_return

        return returns
