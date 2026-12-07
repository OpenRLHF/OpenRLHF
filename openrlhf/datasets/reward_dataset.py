import copy
from typing import Callable

import torch
from torch.utils.data import Dataset

from openrlhf.datasets.prompts_dataset import _str_to_content_list
from openrlhf.datasets.utils import exist_and_not_none
from openrlhf.utils.utils import zero_pad_sequences
from openrlhf.utils.vlm_utils import (
    get_media_token_ids,
    load_images,
    process_prompt_with_images,
    truncate_vlm_token_ids,
)


def _normalize_chat_images(messages):
    if isinstance(messages, list):
        messages = copy.deepcopy(messages)
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                msg["content"] = _str_to_content_list(msg["content"])
    return messages


def preprocess_data(
    data,
    input_template=None,
    prompt_key=None,
    chosen_key="chosen",
    rejected_key="rejected",
    apply_chat_template=None,
    is_dpo=False,
) -> str:
    if apply_chat_template:
        if prompt_key:
            prompt_chat = _normalize_chat_images(data[prompt_key])
            chosen_chat = _normalize_chat_images(data[chosen_key])
            rejected_chat = _normalize_chat_images(data[rejected_key])
            prompt = apply_chat_template(prompt_chat, tokenize=False, add_generation_prompt=True)
            chosen = apply_chat_template(prompt_chat + chosen_chat, tokenize=False)[len(prompt) :]
            rejected = apply_chat_template(prompt_chat + rejected_chat, tokenize=False)[len(prompt) :]
        else:
            prompt = ""
            chosen_chat = _normalize_chat_images(data[chosen_key])
            rejected_chat = _normalize_chat_images(data[rejected_key])
            chosen = apply_chat_template(chosen_chat, tokenize=False)
            rejected = apply_chat_template(rejected_chat, tokenize=False)

            if is_dpo:
                prompt = apply_chat_template(chosen_chat[:-1], tokenize=False, add_generation_prompt=True)
                chosen = chosen[len(prompt) :]
                rejected = rejected[len(prompt) :]
    else:
        if prompt_key:
            prompt = data[prompt_key]
            if input_template:
                prompt = input_template.format(prompt)
        else:
            prompt = ""
        chosen = data[chosen_key]
        rejected = data[rejected_key]

    # margin loss
    margin = data["margin"] if exist_and_not_none(data, "margin") else 0

    return prompt, chosen, rejected, margin


class RewardDataset(Dataset):
    """
    Dataset for reward model

    Args:
        dataset: dataset for reward model
        self.tokenizer: self.tokenizer for reward model
        self.max_length: max length of input
    """

    def __init__(
        self,
        dataset,
        tokenizer: Callable,
        max_length: int,
        strategy,
        input_template=None,
        is_dpo=False,
        num_processors=8,
    ) -> None:
        super().__init__()
        self.is_dpo = is_dpo
        self.tokenizer = tokenizer
        self.is_vlm = hasattr(tokenizer, "image_processor")
        self._text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        self._media_token_ids = get_media_token_ids(tokenizer) if self.is_vlm else set()
        self.strategy = strategy
        self.max_length = max_length

        # chat_template
        self.input_template = input_template
        self.prompt_key = getattr(self.strategy.args.data, "prompt_key", None)
        self.chosen_key = getattr(self.strategy.args.data, "chosen_key", None)
        self.rejected_key = getattr(self.strategy.args.data, "rejected_key", None)
        self.image_key = getattr(self.strategy.args.data, "image_key", "images")
        self.apply_chat_template = getattr(self.strategy.args.data, "apply_chat_template", False)

        if self.apply_chat_template:
            self.apply_chat_template = self.tokenizer.apply_chat_template
            tokenizer_chat_template = getattr(self.strategy.args.data, "tokenizer_chat_template", None)
            if tokenizer_chat_template:
                self._text_tokenizer.chat_template = tokenizer_chat_template
                if self.tokenizer is not self._text_tokenizer:
                    self.tokenizer.chat_template = tokenizer_chat_template

        # Keep the image column lazily in Arrow storage for VLM reward datasets rather
        # than eagerly decoding every PIL image into host RAM at initialization.
        keep_image_col = self.is_vlm and not self.is_dpo and self.image_key in dataset.column_names
        remove_columns = [c for c in dataset.column_names if not (keep_image_col and c == self.image_key)]
        map_kwargs = {"remove_columns": remove_columns}
        if num_processors is not None and num_processors > 1:
            map_kwargs["num_proc"] = num_processors
        processed_dataset = dataset.map(self.process_data, **map_kwargs)

        # Filter out None values if necessary
        processed_dataset = processed_dataset.filter(lambda x: x["prompt"] is not None)

        # Store the processed data in class attributes
        self.prompts = processed_dataset["prompt"]
        self.chosens = processed_dataset["chosen"]
        self.rejects = processed_dataset["reject"]
        self.extras = processed_dataset["extra"]
        self._image_dataset = processed_dataset.select_columns([self.image_key]) if keep_image_col else None

    def process_data(self, data):
        prompt, chosen, reject, margin = preprocess_data(
            data,
            self.input_template,
            self.prompt_key,
            self.chosen_key,
            self.rejected_key,
            self.apply_chat_template,
            self.is_dpo,
        )

        if self.is_dpo:
            prompt_token = self._text_tokenizer(
                prompt,
                max_length=self.max_length,
                padding=False,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            prompt_ids_len = prompt_token["attention_mask"].int().sum().item()

            # Filter the sample whose length is greater than max_length (2 for answer length)
            if prompt_ids_len >= self.max_length - 2:
                prompt = None

        return {
            "prompt": prompt,
            "chosen": chosen,
            "reject": reject,
            "extra": prompt_ids_len if self.is_dpo else margin,
        }

    def __len__(self):
        length = len(self.chosens)
        return length

    def __getitem__(self, idx):
        prompt, chosen, reject, extra = self.prompts[idx], self.chosens[idx], self.rejects[idx], self.extras[idx]
        eos_token = self._text_tokenizer.eos_token
        eos_token_id = self._text_tokenizer.eos_token_id

        chosen = (prompt + chosen).rstrip("\n")
        if eos_token and not chosen.endswith(eos_token):
            chosen += " " + eos_token

        reject = (prompt + reject).rstrip("\n")
        if eos_token and not reject.endswith(eos_token):
            reject += " " + eos_token

        if self.is_vlm and not self.is_dpo:
            images = self._image_dataset[idx][self.image_key] if self._image_dataset is not None else None
            # Decode disk/URL/base64 image references once and reuse the PIL objects for chosen & rejected.
            if images is not None:
                raw_refs = images if isinstance(images, list) else [images]
                non_none_refs = [img for img in raw_refs if img is not None]
                pil_images = load_images(non_none_refs) if non_none_refs else []
                if non_none_refs and not pil_images:
                    raise ValueError(
                        f"All images failed to load ({images!r}). The prompt likely "
                        "contains image placeholder tokens that require pixel_values."
                    )
                if len(pil_images) < len(non_none_refs):
                    import logging

                    logging.getLogger(__name__).warning(
                        f"Only {len(pil_images)}/{len(non_none_refs)} images loaded successfully. "
                        "Image placeholder tokens in the prompt may not match pixel_values."
                    )
                image_arg = pil_images if pil_images else None
            else:
                image_arg = None
            chosen_ids_list, chosen_mm, _ = process_prompt_with_images(self.tokenizer, chosen, image_arg)
            reject_ids_list, reject_mm, _ = process_prompt_with_images(self.tokenizer, reject, image_arg)
            chosen_ids_list = truncate_vlm_token_ids(
                chosen_ids_list, self.max_length, eos_token_id, self._media_token_ids
            )
            reject_ids_list = truncate_vlm_token_ids(
                reject_ids_list, self.max_length, eos_token_id, self._media_token_ids
            )
            chosen_ids = torch.tensor([chosen_ids_list], dtype=torch.long)
            chosen_mask = torch.ones_like(chosen_ids)
            reject_ids = torch.tensor([reject_ids_list], dtype=torch.long)
            reject_mask = torch.ones_like(reject_ids)
            return chosen_ids, chosen_mask, reject_ids, reject_mask, extra, chosen_mm, reject_mm

        chosen_token = self._text_tokenizer(
            chosen,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        reject_token = self._text_tokenizer(
            reject,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )

        # to avoid EOS_token truncation
        chosen_token["input_ids"][0][-1] = eos_token_id
        reject_token["input_ids"][0][-1] = eos_token_id
        chosen_token["attention_mask"][0][-1] = True
        reject_token["attention_mask"][0][-1] = True

        return (
            chosen_token["input_ids"],
            chosen_token["attention_mask"],
            reject_token["input_ids"],
            reject_token["attention_mask"],
            extra,
        )

    def collate_fn(self, item_list):
        chosen_ids = []
        chosen_masks = []
        reject_ids = []
        rejects_masks = []
        extras = []
        has_mm = len(item_list) > 0 and len(item_list[0]) == 7
        chosen_mm_inputs = []
        reject_mm_inputs = []
        for item in item_list:
            if has_mm:
                chosen_id, chosen_mask, reject_id, rejects_mask, extra, chosen_mm, reject_mm = item
                chosen_mm_inputs.append(chosen_mm)
                reject_mm_inputs.append(reject_mm)
            else:
                chosen_id, chosen_mask, reject_id, rejects_mask, extra = item
            chosen_ids.append(chosen_id)
            chosen_masks.append(chosen_mask)
            reject_ids.append(reject_id)
            rejects_masks.append(rejects_mask)
            extras.append(extra)

        if self.is_dpo:
            padding_side = "right"
        else:
            padding_side = "left"
        pad_token_id = self._text_tokenizer.pad_token_id
        chosen_ids = zero_pad_sequences(chosen_ids, side=padding_side, value=pad_token_id)
        chosen_masks = zero_pad_sequences(chosen_masks, side=padding_side)
        reject_ids = zero_pad_sequences(reject_ids, side=padding_side, value=pad_token_id)
        rejects_masks = zero_pad_sequences(rejects_masks, side=padding_side)
        if has_mm:
            return chosen_ids, chosen_masks, reject_ids, rejects_masks, extras, chosen_mm_inputs, reject_mm_inputs
        return chosen_ids, chosen_masks, reject_ids, rejects_masks, extras
