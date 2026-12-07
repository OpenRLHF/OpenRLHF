import argparse

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from openrlhf.models import get_llm_for_sequence_regression
from openrlhf.utils import get_tokenizer
from openrlhf.utils.config import hierarchize
from openrlhf.utils.logging_utils import init_logger
from openrlhf.utils.utils import zero_pad_sequences
from openrlhf.utils.vlm_utils import (
    get_media_token_ids,
    merge_mm_train_inputs,
    process_prompt_with_images,
    truncate_vlm_token_ids,
)

logger = init_logger(__name__)


class RewardModelProxy:
    def __init__(self, args):
        self.reward_model = get_llm_for_sequence_regression(
            args.reward.model_name_or_path,
            "reward",
            normalize_reward=args.reward.normalize_enable,
            attn_implementation=args.ds.attn_implementation,
            experts_implementation=args.ds.experts_implementation,
            param_dtype=args.ds.param_dtype,  # default: bf16
            load_in_4bit=args.ds.load_in_4bit,
            value_head_prefix=args.ds.value_head_prefix,
            device_map="auto",
            packing_samples=args.ds.packing_samples,
        )
        self.reward_model.eval()

        self.tokenizer = get_tokenizer(
            args.reward.model_name_or_path,
            self.reward_model,
            "left",
            None,
            use_fast=not args.data.disable_fast_tokenizer,
        )
        self.max_length = args.data.max_len
        self.batch_size = args.batch_size
        self.is_vlm = getattr(self.reward_model, "is_vlm", False)
        self._text_tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        self._media_token_ids = get_media_token_ids(self.tokenizer) if self.is_vlm else set()

    def get_reward(self, queries, images=None):
        if self.batch_size is None:
            batch_size = len(queries)
        else:
            batch_size = self.batch_size

        if images is not None and len(images) != len(queries):
            raise ValueError(f"images length ({len(images)}) must match queries length ({len(queries)})")

        logger.info(f"queries[0]: {queries[0]}")

        scores = []
        # batch
        with torch.no_grad():
            for i in range(0, len(queries), batch_size):
                end = min(len(queries), i + batch_size)
                batch_queries = queries[i:end]
                batch_images = images[i:end] if images is not None else None
                inputs = self.tokenize_fn(batch_queries, device=self.reward_model.device, images=batch_images)
                input_ids = inputs.pop("input_ids")
                attention_mask = inputs.pop("attention_mask")
                r = self.reward_model(input_ids, attention_mask, **inputs)
                r = r.tolist()
                scores.extend(r)
        return scores

    def tokenize_fn(self, texts, device, images=None):
        if self.is_vlm:
            seq_ids = []
            seq_masks = []
            mm_list = []
            image_entries = images if images is not None else [None] * len(texts)
            for text, img in zip(texts, image_entries):
                ids_list, mm_dict, _ = process_prompt_with_images(self.tokenizer, text, img)
                ids_list = truncate_vlm_token_ids(
                    ids_list,
                    self.max_length,
                    self._text_tokenizer.eos_token_id,
                    self._media_token_ids,
                    ensure_eos=False,
                )
                t = torch.tensor([ids_list], dtype=torch.long)
                seq_ids.append(t)
                seq_masks.append(torch.ones_like(t))
                mm_list.append(mm_dict)
            input_ids = zero_pad_sequences(seq_ids, side="left", value=self._text_tokenizer.pad_token_id).to(device)
            attention_mask = zero_pad_sequences(seq_masks, side="left").to(device)
            batch = {"input_ids": input_ids, "attention_mask": attention_mask}
            batch.update(merge_mm_train_inputs(mm_list, device))
            return batch

        batch = self._text_tokenizer(
            texts,
            return_tensors="pt",
            add_special_tokens=False,
            max_length=self.max_length,
            padding=True,
            truncation=True,
        )
        return {k: v.to(device) for k, v in batch.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Reward Model
    parser.add_argument("--reward.model_name_or_path", type=str, default=None, help="HF model name or path")
    parser.add_argument(
        "--reward.normalize_enable", action="store_true", default=False, help="Enable Reward Normalization"
    )
    parser.add_argument("--ds.value_head_prefix", type=str, default="score")
    parser.add_argument("--data.max_len", type=int, default=2048)

    parser.add_argument("--port", type=int, default=5000, help="Port number for the server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="IP for the server")

    # Performance
    parser.add_argument("--ds.load_in_4bit", action="store_true", default=False)
    parser.add_argument(
        "--ds.param_dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16"],
        help="Model data type",
    )
    parser.add_argument(
        "--ds.attn_implementation",
        type=str,
        default="flash_attention_2",
        help="Attention implementation (e.g., eager, flash_attention_2, flash_attention_3, kernels-community/vllm-flash-attn3)",
    )
    parser.add_argument(
        "--ds.experts_implementation",
        type=str,
        default=None,
        choices=["eager", "batched_mm", "grouped_mm", "deepgemm"],
        help="MoE expert computation strategy passed to transformers from_pretrained (default: auto — transformers picks grouped_mm when supported, else eager)",
    )
    parser.add_argument("--data.disable_fast_tokenizer", action="store_true", default=False)
    parser.add_argument("--ds.packing_samples", action="store_true", default=False)
    parser.add_argument("--batch_size", type=int, default=None)

    # ModelScope parameters
    parser.add_argument("--use_ms", action="store_true", default=False)

    args = hierarchize(parser.parse_args())

    if args.use_ms:
        from modelscope.utils.hf_util import patch_hub

        # Patch hub to download models from modelscope to speed up.
        patch_hub()

    # server
    reward_model = RewardModelProxy(args)
    app = FastAPI()

    @app.post("/get_reward")
    async def get_reward(request: Request):
        data = await request.json()
        queries = data.get("query")
        images = data.get("images")
        rewards = reward_model.get_reward(queries, images=images)
        result = {"rewards": rewards, "scores": rewards, "extra_logs": {"dummy_scores": rewards}}
        logger.info(f"Sent JSON: {result}")
        return JSONResponse(result)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
