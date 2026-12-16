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


@pytest.mark.parametrize("comparison", ["x<=3", "x>=3", "x!=3"])
def test_comparison_is_not_a_short_assignment(comparison):
    assert not math_utils.grade_answer(comparison, "3")
    assert not math_utils.grade_answer("3", comparison)


def test_opposite_inequalities_do_not_match():
    assert not math_utils.grade_answer("x<=3", "x>=3")
    assert math_utils.grade_answer("x<=3", "x <= 3")
    assert math_utils.grade_answer("x = 3", "3")
