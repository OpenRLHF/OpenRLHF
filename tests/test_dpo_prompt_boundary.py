from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from openrlhf.datasets import RewardDataset
from openrlhf.trainer.dpo_trainer import DPOTrainer


@pytest.mark.parametrize("chosen,rejected,prompt_len", [("Y", "N", 1), ("1", "2", 2), ("Y", "2", 1)])
def test_dpo_scores_from_shared_prompt_boundary(chosen, rejected, prompt_len):
    vocab = {s: i for i, s in enumerate(["Q", " ", "Y", "N", " Y", " N", "1", "2", "[EOS]"])}
    bpe = models.BPE(vocab, [(" ", "Y"), (" ", "N")])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(bpe), eos_token="[EOS]", pad_token="[EOS]")
    data = SimpleNamespace(prompt_key="prompt", chosen_key="chosen", rejected_key="rejected")
    strategy = SimpleNamespace(args=SimpleNamespace(data=data))
    rows = Dataset.from_list([{"prompt": "Q", "chosen": chosen, "rejected": rejected}])
    dataset = RewardDataset(rows, tokenizer, 16, strategy, input_template="{} ", is_dpo=True, num_processors=1)
    _, chosen_mask, _, rejected_mask, lengths = dataset.collate_fn([dataset[0]])
    assert lengths == [prompt_len]

    for mask in (chosen_mask, rejected_mask):
        logps = torch.zeros(1, mask.size(-1) - 1, requires_grad=True)
        total, _ = DPOTrainer._get_batch_logps(None, logps, mask, lengths)
        total.backward()
        assert logps.grad[0, prompt_len - 1] == 1
        assert not logps.grad[0, : prompt_len - 1].any()
