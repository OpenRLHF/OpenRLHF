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


@pytest.mark.parametrize(
    "answer, target, expected",
    [
        ("1 trillion", "1000000000000", True),
        ("-2.5 trillion", "-2500000000000", True),
        ("2 million", "2000000", True),
        ("2 million", "2*1000000", True),
        ("2 million", "4*10^6/2", True),
        ("0.125 billion", "125000000", True),
        ("1 trillion", "1*10^12", True),
        ("1 trillion", "1 billion", False),
        ("9007.199254740993 trillion", "9007199254740993", True),
        ("9007.199254740993 trillion", "9007199254740992", False),
    ],
)
def test_grade_scaled_numbers(answer, target, expected):
    assert math_utils.grade_answer(answer, target) is expected
    assert math_utils.grade_answer(target, answer) is expected
