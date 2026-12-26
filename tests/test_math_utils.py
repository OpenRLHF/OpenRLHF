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
    "prediction, label, expected",
    [
        ("101_2", "1012", False),
        ("1012", "101_{2}", False),
        ("101_{2}", "10_{12}", False),
        (" 101 _{2} ", "1012", False),
        ("101_2", "101_{2}", True),
        ("1_000", "1000", True),
        ("1,012", "1012", True),
    ],
)
def test_grade_answer_preserves_numeric_subscripts(prediction, label, expected):
    answer = math_utils.extract_boxed_answer(rf"\boxed{{{prediction}}}")
    assert math_utils.grade_answer(answer, label) is expected
