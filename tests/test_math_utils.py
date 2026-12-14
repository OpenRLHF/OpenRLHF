import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "openrlhf/utils/math_utils.py"
_spec = importlib.util.spec_from_file_location("_math_utils_test", _path)
math_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(math_utils)


@pytest.mark.parametrize("response", [r"so the answer is $\boxed{7}$.", r"so the answer is $\fbox{7}$."])
def test_extract_boxed_answer_accepts_boxed_and_fbox(response):
    answer = math_utils.extract_boxed_answer(response)
    assert answer == "7"
    assert math_utils.grade_answer(answer, "7")


@pytest.mark.parametrize("command", [r"\boxed", r"\fbox"])
@pytest.mark.parametrize("gap", [" ", "\t", "\n  "])
def test_boxed_argument_allows_whitespace_after_command(command, gap):
    body = r"\frac{1}{2}"
    answer = math_utils.extract_boxed_answer(f"Answer: {command}{gap}{{{body}}}.")
    assert answer == body
    assert math_utils.grade_answer(answer, body)
    assert not math_utils.grade_answer(answer, "7")


@pytest.mark.parametrize("response", [r"\boxedfoo{7}", r"\fbox x{7}", r"\boxed {7", r"\boxed 7"])
def test_boxed_argument_requires_braces_after_whitespace(response):
    assert math_utils.extract_boxed_answer(response) is None
