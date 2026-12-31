#!/usr/bin/env bash
set -euo pipefail

# The teacher scores student token IDs directly. Use a shared tokenizer and vocabulary.
python3 -m openrlhf.cli.train_ppo_ray \
    --actor.model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --ref.model_name_or_path Qwen/Qwen2.5-3B-Instruct \
    --algo.advantage.estimator opd \
    --algo.kl.init_coef 0 \
    --actor.num_gpus_per_node 1 --ref.num_gpus_per_node 1 \
    --vllm.num_engines 1 --vllm.tensor_parallel_size 1 \
    --train.colocate_all --vllm.gpu_memory_utilization 0.4 \
    --vllm.enforce_eager --vllm.enable_sleep --ds.enable_sleep \
    --ds.zero_stage 3 --ds.param_dtype bf16 \
    --actor.gradient_checkpointing_enable --actor.adam.lr 5e-7 \
    --rollout.batch_size 32 --rollout.n_samples_per_prompt 1 \
    --rollout.temperature 1 --rollout.top_p 1 \
    --train.batch_size 32 --train.max_epochs 1 \
    --data.prompt_dataset OpenRLHF/prompt-collection-v0.1 \
    --data.input_key context_messages --data.apply_chat_template \
    --data.max_len 2048 --data.max_samples 1024 \
    --ckpt.output_dir ./checkpoints/opd --ckpt.save_hf "$@"
