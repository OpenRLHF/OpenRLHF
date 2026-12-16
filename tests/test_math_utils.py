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
    ("answer", "equivalent", "flattened"),
    [
        (r"\frac{1+2}{4}", "3/4", "1+2/4"),
        (r"\dfrac{1}{2+3}", "1/5", "1/2+3"),
        (r"\tfrac{1}{\frac{2}{3}}", "3/2", "1/2/3"),
    ],
)
def test_grade_answer_preserves_fraction_operands(answer, equivalent, flattened):
    assert not math_utils.grade_answer(answer, flattened)
    assert math_utils.grade_answer(answer, equivalent)


@pytest.mark.parametrize("answer, expected", [(r"\frac{1}{2}", "1/2"), (r"2\frac{1}{2}", "2+1/2")])
def test_simple_fraction_normalization(answer, expected):
    assert math_utils._normalize(answer) == expected
