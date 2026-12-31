import asyncio
import time

import ray
from ray.util.queue import Queue
from tqdm import tqdm

from openrlhf.trainer.ppo_trainer import BasePPOTrainer, compute_eval_metrics, prepare_datasets
from openrlhf.trainer.ppo_utils.samples_generator import SamplesGenerator
from openrlhf.trainer.ray.launcher import RayActorGroup
from openrlhf.trainer.ray.vllm_engine import batch_vllm_engine_call
from openrlhf.utils.deepspeed import DeepspeedStrategy
from openrlhf.utils.logging_utils import init_logger
from openrlhf.utils.utils import get_tokenizer

logger = init_logger(__name__)


@ray.remote(num_cpus=0)
class VLLMLock:
    """Cross-actor mutex for vLLM critical section.

    Ensures generation and weight broadcast do not overlap on the same vLLM engines,
    so every sample in a batch is generated with consistent weights.
    """

    def __init__(self):
        self._lock = asyncio.Lock()

    async def acquire(self):
        await self._lock.acquire()

    async def release(self):
        self._lock.release()


@ray.remote
class GenerateSamplesActor:
    def __init__(
        self,
        pretrain,
        strategy,
        vllm_engines,
        *,
        vllm_lock,
        rollout_queue,
        rollout_slots,
        **generate_kwargs,
    ):
        self.args = strategy.args

        tokenizer = get_tokenizer(
            pretrain, None, "left", strategy, use_fast=not strategy.args.data.disable_fast_tokenizer
        )
        self.prompts_dataloader, self.eval_dataloader, self.max_steps = prepare_datasets(strategy, tokenizer)
        self.generate_kwargs = generate_kwargs

        self.samples_generator = SamplesGenerator(
            strategy=strategy,
            prompts_dataloader=self.prompts_dataloader,
            eval_dataloader=self.eval_dataloader,
            tokenizer=tokenizer,
            vllm_engines=vllm_engines,
        )
        self._sample_buffer_ref = None
        self._dataloader_exhausted = False

        self.vllm_lock = vllm_lock
        self._partial_rollout = getattr(strategy.args.train, "partial_rollout_enable", False)
        self.rollout_queue = rollout_queue
        self.rollout_slots = rollout_slots
        self._last_eval_step = -1
        self._eval_just_done = False

    def get_max_steps(self):
        return self.max_steps

    def load_state_dict(self, state_dict, sample_buffer=None, dataloader_exhausted=False):
        self.prompts_dataloader.load_state_dict(state_dict)
        self.samples_generator._sample_buffer = list(sample_buffer or [])
        self.samples_generator._dataloader_iter = iter(()) if dataloader_exhausted else iter(self.prompts_dataloader)
        self._dataloader_exhausted = dataloader_exhausted
        self._sample_buffer_ref = ray.put(self.samples_generator._sample_buffer) if sample_buffer else None

    def _should_eval(self, global_step):
        return (
            self.eval_dataloader is not None
            and self.args.eval.steps != float("inf")
            and global_step > 0
            and global_step % self.args.eval.steps == 0
            and global_step != self._last_eval_step
        )

    def _run_eval(self):
        """Run evaluation and return metrics dict."""
        logger.info("Starting async evaluation...")
        eval_kwargs = self.generate_kwargs.copy()
        eval_kwargs["temperature"] = self.args.eval.temperature
        eval_kwargs["n_samples_per_prompt"] = self.args.eval.n_samples_per_prompt
        eval_kwargs["top_logprobs"] = 0  # eval never trains

        samples_list = self.samples_generator.generate_eval_samples(**eval_kwargs)
        logs = compute_eval_metrics(self.eval_dataloader, samples_list, self.args.eval.n_samples_per_prompt)
        logger.info(f"Async evaluation completed: {logs}")
        return logs

    def fit(self, episode: int, total_consumed_prompts: int) -> None:
        for episode in range(episode, self.args.train.num_episodes):
            dataset_length = len(self.prompts_dataloader)
            pbar = tqdm(
                range(dataset_length),
                desc=f"Episode [{episode + 1}/{self.args.train.num_episodes}]",
                initial=total_consumed_prompts % max(dataset_length, 1),
            )
            while True:
                # Backpressure: slot token carries trainer's latest global_step for eval timing.
                global_step = self.rollout_slots.get(block=True)

                # Run evaluation if triggered by trainer's step count.
                # _eval_just_done prevents back-to-back evals: after eval the
                # trainer returns global_step without training, so the next
                # token may hit another eval_steps multiple on the same weights.
                if self._should_eval(global_step) and not self._eval_just_done:
                    self._eval_just_done = True
                    self._last_eval_step = global_step
                    ray.get(self.vllm_lock.acquire.remote())
                    try:
                        eval_metrics = self._run_eval()
                    finally:
                        ray.get(self.vllm_lock.release.remote())
                    self.rollout_queue.put(("eval", global_step, eval_metrics), block=True)
                    continue
                self._eval_just_done = False

                if not self._partial_rollout:
                    # Normal async: hold lock so weight broadcast cannot overlap with generation.
                    ray.get(self.vllm_lock.acquire.remote())
                try:
                    t0 = time.time()
                    rollout_samples, filter_pass_rate, prompts_consumed, is_exhausted = (
                        self.samples_generator.generate_samples(**self.generate_kwargs)
                    )
                    generation_time = time.time() - t0
                    total_consumed_prompts += prompts_consumed
                finally:
                    if not self._partial_rollout:
                        ray.get(self.vllm_lock.release.remote())

                if (
                    self.samples_generator._dataloader_iter is None
                    or total_consumed_prompts >= (episode + 1) * dataset_length
                ):
                    self._dataloader_exhausted = True
                elif prompts_consumed:
                    self._dataloader_exhausted = False

                # Queue entries share one generated tail and identify its remaining suffix.
                # This avoids serializing overlapping Experience lists for every training chunk.
                if prompts_consumed and self.samples_generator._sample_buffer:
                    self._sample_buffer_ref = ray.put(self.samples_generator._sample_buffer)
                elif not self.samples_generator._sample_buffer:
                    self._sample_buffer_ref = None

                produced = bool(rollout_samples)
                if produced:
                    client_states = {
                        "episode": episode,
                        "total_consumed_prompts": total_consumed_prompts,
                        "data_loader_state_dict": self.prompts_dataloader.state_dict(),
                        "dataloader_exhausted": self._dataloader_exhausted,
                        "sample_buffer_state": (
                            (self._sample_buffer_ref, len(self.samples_generator._sample_buffer))
                            if self._sample_buffer_ref is not None
                            else None
                        ),
                    }
                    self.rollout_queue.put(
                        (rollout_samples, client_states, filter_pass_rate, generation_time), block=True
                    )
                    if prompts_consumed:
                        pbar.update(prompts_consumed)
                else:
                    # Nothing enqueued => trainer will never "consume" this slot,
                    # so we must return the token here (prevents token leak / deadlock).
                    self.rollout_slots.put(global_step, block=True)

                if is_exhausted:
                    break

            pbar.close()

        self.rollout_queue.put("done", block=True)


@ray.remote
class TrainingActor(BasePPOTrainer):
    def __init__(
        self,
        pretrain,
        strategy,
        actor_model_group,
        critic_model_group,
        reward_model_group,
        reference_model_group,
        vllm_engines,
        *,
        vllm_lock,
        rollout_queue,
        rollout_slots,
    ):
        tokenizer = get_tokenizer(
            pretrain, None, "left", strategy, use_fast=not strategy.args.data.disable_fast_tokenizer
        )

        super().__init__(
            strategy,
            actor_model_group,
            critic_model_group,
            reward_model_group,
            reference_model_group,
            vllm_engines,
            tokenizer,
        )

        self.vllm_lock = vllm_lock
        self._partial_rollout = getattr(strategy.args.train, "partial_rollout_enable", False)
        self.rollout_queue = rollout_queue
        self.rollout_slots = rollout_slots

    def fit(self, global_step: int = 0) -> None:
        step_start_time = time.time()
        self._latest_client_states = {}
        while True:
            payload = self.rollout_queue.get(block=True)
            if payload == "done":
                break

            # Handle eval results from generator.
            if payload[0] == "eval":
                _, eval_step, eval_metrics = payload
                self.rollout_slots.put(global_step, block=True)
                logger.info(f"Eval at step {eval_step}: {eval_metrics}")
                if self.wandb_logger:
                    self.wandb_logger.log_eval(eval_step, eval_metrics)
                if self.tensorboard_logger:
                    self.tensorboard_logger.log_eval(eval_step, eval_metrics)
                # Save best checkpoint if this eval metric is the best so far
                client_states = dict(self._latest_client_states)
                client_states["global_step"] = global_step
                self.save_best_checkpoint(eval_metrics, eval_step, client_states)
                # Reset so the next training step's timing excludes eval overhead.
                step_start_time = time.time()
                continue

            rollout_samples, client_states, filter_pass_rate, generation_time = payload

            # Batch consumed => free one token to allow generator to produce next batch.
            self.rollout_slots.put(global_step, block=True)

            status, global_step = self.train_step(rollout_samples, global_step)

            status["timing/generation"] = generation_time
            # Wall-clock time for the full iteration (including queue wait),
            # NOT the sum of component durations (which overlap in async mode).
            status["timing/step_total"] = time.time() - step_start_time
            step_start_time = time.time()

            if self.args.algo.dynamic_filtering_enable:
                status["dynamic_filtering_pass_rate"] = filter_pass_rate

            log_status = {k: v for k, v in status.items() if k not in ["generated_samples"]}
            logger.info(f"Global step {global_step}: {log_status}")

            client_states.update({"global_step": global_step})
            self._latest_client_states = client_states
            checkpoint_states = client_states
            if global_step % self.args.ckpt.save_steps == 0:
                checkpoint_states = dict(client_states)
                sample_buffer_state = checkpoint_states.pop("sample_buffer_state", None)
                if sample_buffer_state:
                    sample_buffer_ref, size = sample_buffer_state
                    checkpoint_states["sample_buffer"] = ray.get(sample_buffer_ref)[-size:]
            self.save_logs_and_checkpoints(global_step, status, checkpoint_states)

        if self.wandb_logger:
            self.wandb_logger.close()
        if self.tensorboard_logger:
            self.tensorboard_logger.close()

    def broadcast_to_vllm(self):
        # Lock prevents weight broadcast from overlapping with eval generation.
        ray.get(self.vllm_lock.acquire.remote())
        if self._partial_rollout:
            batch_vllm_engine_call(self.vllm_engines, "pause_generation")
        try:
            super().broadcast_to_vllm()
        finally:
            if self._partial_rollout:
                batch_vllm_engine_call(self.vllm_engines, "resume_generation")
            ray.get(self.vllm_lock.release.remote())


@ray.remote
class PPOTrainerAsync:
    def __init__(
        self,
        pretrain: str,
        strategy: DeepspeedStrategy,
        actor_model_group: RayActorGroup,
        critic_model_group: RayActorGroup,
        reward_model_group: RayActorGroup,
        reference_model_group: RayActorGroup,
        vllm_engines,
        **generate_kwargs,
    ) -> None:
        # get eval and save steps
        if strategy.args.eval.steps == -1:
            strategy.args.eval.steps = float("inf")  # do not evaluate
        if strategy.args.ckpt.save_steps == -1:
            strategy.args.ckpt.save_steps = float("inf")  # do not save ckpt

        queue_size = getattr(strategy.args.train, "async_queue_size", 1)
        if queue_size <= 0:
            raise ValueError(f"async_queue_size must be positive, got {queue_size}")
        logger.info(f"queue_size={queue_size}")

        self.rollout_queue = Queue(maxsize=queue_size)

        # Token pool (counting semaphore) for queue capacity.
        self.rollout_slots = Queue(maxsize=queue_size)
        for _ in range(queue_size):
            self.rollout_slots.put(0, block=True)

        # Lock ensures eval generation and weight broadcast never overlap.
        # In partial_rollout mode, normal generation runs without the lock
        # (pause/resume handles weight sync), but eval still needs it.
        vllm_lock = VLLMLock.remote()

        self.generator_actor = GenerateSamplesActor.remote(
            pretrain=pretrain,
            strategy=strategy,
            vllm_engines=vllm_engines,
            vllm_lock=vllm_lock,
            rollout_queue=self.rollout_queue,
            rollout_slots=self.rollout_slots,
            **generate_kwargs,
        )

        self.trainer_actor = TrainingActor.remote(
            pretrain=pretrain,
            strategy=strategy,
            actor_model_group=actor_model_group,
            critic_model_group=critic_model_group,
            reward_model_group=reward_model_group,
            reference_model_group=reference_model_group,
            vllm_engines=vllm_engines,
            vllm_lock=vllm_lock,
            rollout_queue=self.rollout_queue,
            rollout_slots=self.rollout_slots,
        )

    def fit(self) -> None:
        checkpoint_states = ray.get(self.trainer_actor.init_checkpoint_states.remote())
        ray.get(self.trainer_actor.restore_best_checkpoint_state.remote(checkpoint_states))

        # Restore step and epoch
        start_episode = checkpoint_states["episode"]
        global_step = checkpoint_states["global_step"]
        total_consumed_prompts = checkpoint_states.get("total_consumed_prompts", 0)
        # Keep vLLM weights and dataloader states in sync when resuming.
        if global_step > 0:
            ray.get(
                [
                    self.generator_actor.load_state_dict.remote(
                        checkpoint_states["data_loader_state_dict"],
                        checkpoint_states.get("sample_buffer"),
                        checkpoint_states.get("dataloader_exhausted", False),
                    ),
                    self.trainer_actor.broadcast_to_vllm.remote(),
                ]
            )

        # Launch async training
        ray.get(
            [
                self.generator_actor.fit.remote(episode=start_episode, total_consumed_prompts=total_consumed_prompts),
                self.trainer_actor.fit.remote(global_step=global_step),
            ]
        )

    def get_max_steps(self):
        return ray.get(self.generator_actor.get_max_steps.remote())
