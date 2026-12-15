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
    ("prediction", "target", "expected"),
    [
        ("[0,100]", "(0,100)", False),
        ("(0,100)", "[0,100]", False),
        ("[1,234)", "[1,234]", False),
        ("(-2,999]", "(-2,999)", False),
        ("[1,234]", "[1234]", False),
        ("[0,100]", "[0.0, 100.0]", True),
        ("(1,234,567, 9)", "(1234567, 9)", True),
        ("1,234", "1234", True),
    ],
)
def test_interval_separator_before_three_digits(prediction, target, expected):
    assert math_utils.grade_answer(prediction, target) is expected
