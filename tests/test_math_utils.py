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
    "answer, expected, concatenated",
    [
        (r"\binom{5}{2}", "10", "52"),
        (r"\binom{10}{3}", "120", "103"),
        (r"\dbinom{7}{0}", "1", "70"),
        (r"\tbinom {3} {4}", "0", "34"),
    ],
)
def test_grade_binomial_coefficient(answer, expected, concatenated):
    assert math_utils.grade_answer(answer, expected)
    assert math_utils.grade_answer(expected, answer)
    assert not math_utils.grade_answer(answer, concatenated)
    assert not math_utils.grade_answer(concatenated, answer)


@pytest.mark.parametrize(
    "answer, flattened", [(r"\binom{n}{k}", "nk"), (r"\binom{999999999}{500000000}", "999999999500000000")]
)
def test_unsupported_binomials_keep_their_arguments_separate(answer, flattened):
    assert math_utils.grade_answer(answer, answer)
    assert not math_utils.grade_answer(answer, flattened)
