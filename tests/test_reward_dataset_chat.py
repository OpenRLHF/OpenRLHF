"""Preference examples must preserve both completed chat renders."""

from types import SimpleNamespace

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from openrlhf.datasets.reward_dataset import RewardDataset


@pytest.mark.parametrize("split_prompt", [False, True])
@pytest.mark.parametrize("is_dpo", [False, True])
@pytest.mark.parametrize("generation_suffix", ["", "</think> "])
def test_chat_pair_matches_full_renders(split_prompt, is_dpo, generation_suffix):
    words = ["[UNK]", "[EOS]", "user", "question", "assistant", "<think>", "good", "poor", "</think>", "answer"]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        chat_template=(
            "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
            "{% if add_generation_prompt %}assistant <think> " + generation_suffix + "{% else %}[EOS]{% endif %}"
        ),
    )
    prompt = [{"role": "user", "content": "question"}]
    chosen = [{"role": "assistant", "content": "<think> good </think> answer"}]
    rejected = [{"role": "assistant", "content": "<think> poor </think> answer"}]
    row = {"chosen": prompt + chosen, "rejected": prompt + rejected}
    if split_prompt:
        row = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    data = SimpleNamespace(
        chosen_key="chosen",
        rejected_key="rejected",
        prompt_key="prompt" if split_prompt else None,
        apply_chat_template=True,
    )
    dataset = RewardDataset(
        Dataset.from_list([row]),
        tokenizer,
        64,
        SimpleNamespace(args=SimpleNamespace(data=data)),
        is_dpo=is_dpo,
        num_processors=None,
    )

    chosen_ids, _, rejected_ids, _, extra = dataset[0]
    for ids, completion in ((chosen_ids, chosen), (rejected_ids, rejected)):
        text = tokenizer.apply_chat_template(prompt + completion, tokenize=False)
        assert ids[0].tolist() == tokenizer.encode(text, add_special_tokens=False)
    if is_dpo:
        assert tokenizer.convert_ids_to_tokens(chosen_ids[0, extra].item()) == "good"
        assert tokenizer.convert_ids_to_tokens(rejected_ids[0, extra].item()) == "poor"


def test_nonmatching_dpo_template_scores_token_spanning_the_boundary():
    # The space after the question merges with the next word's first letter.
    words = ["[EOS]", "Q", " ", "g", "p", " g", " p"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE({word: i for i, word in enumerate(words)}, [(" ", "g"), (" ", "p")])),
        eos_token="[EOS]",
        chat_template=(
            "{{ messages[0].content }} {% if add_generation_prompt %}<closed>"
            "{% else %}{{ messages[1].content }}[EOS]{% endif %}"
        ),
    )
    prompt = [{"role": "user", "content": "Q"}]
    row = {
        "chosen": prompt + [{"role": "assistant", "content": "g"}],
        "rejected": prompt + [{"role": "assistant", "content": "p"}],
    }
    data = SimpleNamespace(chosen_key="chosen", rejected_key="rejected", apply_chat_template=True)
    strategy = SimpleNamespace(args=SimpleNamespace(data=data))
    dataset = RewardDataset(Dataset.from_list([row]), tokenizer, 64, strategy, is_dpo=True, num_processors=None)
    chosen_ids, _, rejected_ids, _, first_response = dataset[0]
    assert tokenizer.convert_ids_to_tokens(chosen_ids[0, first_response].item()) == " g"
    assert tokenizer.convert_ids_to_tokens(rejected_ids[0, first_response].item()) == " p"
