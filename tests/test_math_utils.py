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


@pytest.mark.parametrize("exponent", ["n+1", "n - 1", "2*n", "1/2"])
def test_compound_exponent_keeps_its_grouping(exponent):
    answer = math_utils.extract_boxed_answer(r"\boxed{x^{" + exponent + "}}")
    assert not math_utils.grade_answer(answer, f"x^{exponent}")
    assert math_utils.grade_answer(answer, f"x^({exponent})")
    assert not math_utils.should_allow_eval(math_utils._normalize(answer))


@pytest.mark.parametrize("exponent", ["2", "-2", "n"])
def test_simple_exponent_keeps_matching_unbraced_form(exponent):
    assert math_utils.grade_answer("x^{" + exponent + "}", f"x^{exponent}")
