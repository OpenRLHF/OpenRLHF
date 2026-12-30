"""Check when "<image>" in a prompt is an image and when it is ordinary text."""

import importlib.util
from pathlib import Path

import pytest

source = Path(__file__).resolve().parents[1] / "openrlhf" / "datasets" / "prompts_dataset.py"
spec = importlib.util.spec_from_file_location("_prompts_dataset", source)
prompts_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompts_dataset)


def render(chat, **kwargs):
    return chat[0]["content"]


@pytest.mark.parametrize("chat", ["Solve <image>.", [{"role": "user", "content": "Solve <image>."}]])
@pytest.mark.parametrize("row", [{}, {"images": None}, {"images": []}])
def test_image_tag_stays_text_without_images(chat, row):
    prompt, _ = prompts_dataset.preprocess_data({"input": chat, **row}, apply_chat_template=render)
    assert prompt == "Solve <image>."


def test_image_tag_becomes_an_image_with_images():
    data = {"input": "<image>Find x.", "picture": ["x.png"]}
    prompt, _ = prompts_dataset.preprocess_data(data, apply_chat_template=render, image_key="picture")
    assert prompt == [{"type": "image"}, {"type": "text", "text": "Find x."}]
