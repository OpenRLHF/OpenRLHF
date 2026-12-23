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


@pytest.mark.parametrize("hedge", [r"34 \text{ or } 35", r"34 \text{ and } 35"])
def test_grade_answer_rejects_hedged_text_answers(hedge):
    assert not math_utils.grade_answer(hedge, "34")


@pytest.mark.parametrize(
    "answer, ground_truth",
    [(r"6 \text{ or } -12", r"6 \text{ or } -12"), (r"5\text{ cm}^2", "5"), (r"3\text{ hours}.", "3")],
)
def test_grade_answer_keeps_text_answers_and_trailing_units(answer, ground_truth):
    assert math_utils.grade_answer(answer, ground_truth)


def test_grade_answer_requires_every_part_of_a_text_joined_ground_truth():
    assert not math_utils.grade_answer("6", r"6 \text{ or } -12")
