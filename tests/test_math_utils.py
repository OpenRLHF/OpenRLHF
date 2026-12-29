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
        (r"17\bmod 5", "175", False),
        (r"17\mod{5}", "175", False),
        (r"2\pmod{7}", "27", False),
        (r"2\pod{7}", "27", False),
        (r"1\pmod{23}", r"12\pmod{3}", False),
        (r"17\text{ mod }5", "17", False),
        (r"2\text{ (mod 7)}", "2", False),
        (r"17\bmod 5", r"17 \mod{5}", True),
        (r"2\pmod{7}", r"2 \pmod 7", True),
        (r"17\text{ cm}", "17", True),
    ],
)
def test_grade_answer_preserves_modular_notation(answer, target, expected):
    assert math_utils.grade_answer(answer, target) is expected
    assert math_utils.grade_answer(target, answer) is expected
