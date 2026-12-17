#!/bin/bash
# REINFORCE-K: stable asynchronous RL with KL-regularized importance sampling
# (paper: https://www.alphaxiv.org/abs/2612.reinforce-k-asynchronous-rl).
#
# In asynchronous RL vLLM samples with older weights and other numerical kernels than the trainer's, so
# the two disagree on a token's probability. REINFORCE-K keeps the exact, unclipped importance weight
# w = pi/mu against the vLLM logprobs and adds one loss term, a reverse-KL penalty to the rollout policy,
# estimated on the sampled tokens as beta * (log w)^2 / 2. No mask and no reference model. The algorithm
# is configuration:
#   --algo.advantage.estimator dr_grpo                reward minus the mean over the responses to the same prompt
#   --algo.advantage.is_correction_level token        IS weight pi/mu against the vLLM behavior logprobs,
#   --algo.advantage.is_correction_threshold inf        unclipped: no token is masked or clamped
#   --actor.loss_agg_mode seq-mean-token-mean         reward term: every response weighs the same
#   --algo.kl.use_loss --algo.kl.estimator k2         penalty (log pi - log mu)^2 / 2, mean over all tokens,
#   --algo.kl.ref rollout                               against the vLLM logprobs: no reference model
#   --algo.kl.init_coef 1e-3                          beta, the value the paper uses in every run
# With one optimizer step per rollout batch (--train.max_epochs 1, --train.batch_size ==
# --rollout.batch_size * --rollout.n_samples_per_prompt) the PPO ratio is 1, so the clip never binds and
# the surrogate is the importance-weighted REINFORCE gradient.
# The paper's reasoning task trains DeepSeek-R1-Distill-Qwen-1.5B on sail/Sanity-Test-R1D-1.5B (1,460 MATH
# problems): 32 prompts x 8 responses per step, 8k responses, temperature 1.0, weight decay 0.01. It
# stresses the method with lr 3e-6; this script uses 1e-6. 8 GPUs: 1 actor + 7 vLLM.

SCRIPT_DIR="$(dirname "$0")"
WORK_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)

set -x

MODEL_PATH="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
DATASET_PATH="zhuzilin/dapo-math-17k"
SAVE_PATH="${WORK_DIR}/exp/reinforce-k-r1d-1.5b"
REWARD_FUNC_PATH="examples/python/math_reward_func.py"

CKPT_ARGS=(
   --actor.model_name_or_path ${MODEL_PATH}
   --ckpt.load_enable

   --ckpt.output_dir ${SAVE_PATH}
   --ckpt.path "${SAVE_PATH}/ckpt"
   --ckpt.save_hf
   --ckpt.max_num 3
   --ckpt.save_steps 50
)

ROLLOUT_ARGS=(
   --reward.remote_url ${REWARD_FUNC_PATH}

   --data.prompt_dataset ${DATASET_PATH}
   --data.input_key prompt
   --data.label_key label
   --data.apply_chat_template
   --data.max_len 9216
   --rollout.max_new_tokens 8192
   --rollout.temperature 1.0
   --rollout.top_p 1.0
   --ds.packing_samples

   --rollout.batch_size 32
   --rollout.n_samples_per_prompt 8
   --rollout.micro_batch_size 1
   --train.batch_size 256
   --train.micro_batch_size 1
   --train.max_epochs 1
   --train.num_episodes 20
   --data.max_samples 128000
)

ENGINE_ARGS=(
   --train.async_enable
   --train.async_queue_size 2

   --actor.num_nodes 1
   --actor.num_gpus_per_node 1
   --vllm.num_engines 7
   --vllm.tensor_parallel_size 1
   --vllm.gpu_memory_utilization 0.9

   --ds.zero_stage 2
   --actor.gradient_checkpointing_enable
   --ds.param_dtype bf16
)

OPTIMIZER_ARGS=(
   --algo.advantage.estimator dr_grpo
   --algo.advantage.is_correction_level token
   --algo.advantage.is_correction_threshold inf
   --actor.loss_agg_mode seq-mean-token-mean
   --algo.kl.use_loss
   --algo.kl.estimator k2
   --algo.kl.ref rollout
   --algo.kl.init_coef 1e-3
   --actor.adam.lr 1e-6
   --actor.adam.weight_decay 0.01
)

LOG_ARGS=(
   --logger.tensorboard_dir ${SAVE_PATH}/runs
   --logger.logging_steps 1
   --eval.steps -1
)

ray job submit --address="http://127.0.0.1:8265" \
   -- python3 -m openrlhf.cli.train_ppo_ray \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${ENGINE_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${LOG_ARGS[@]}
