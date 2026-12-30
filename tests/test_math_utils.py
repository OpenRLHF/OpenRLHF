import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "openrlhf/utils/math_utils.py"
_spec = importlib.util.spec_from_file_location("_math_utils_test", _path)
math_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(math_utils)


def _build_unicode_identifier_payload(code: str) -> str:
    # Small Roman numerals are not isalpha() but NFKC-normalize to ASCII
    # letters in Python identifiers, bypassing the letter-count guard.
    roman_d, roman_c, roman_i = "\u217e", "\u217d", "\u2170"
    doc_expr = "''.__" + roman_d + "o" + roman_c + "__"
    src = str.__doc__
    inner = "exec('exec(bytes([" + ",+".join(str(b) for b in code.encode()) + "]).decode())')"
    parts, literal = [], ""
    for ch in inner:
        if ch.isalpha():
            if literal:
                parts.append(('"%s"' if "'" in literal else "'%s'") % literal)
                literal = ""
            parts.append(doc_expr + "[" + str(src.index(ch)) + "]")
        else:
            literal += ch
    if literal:
        parts.append(('"%s"' if "'" in literal else "'%s'") % literal)
    return "(1)." + roman_d + roman_i + "ff(" + "+".join(parts) + ")"


@pytest.mark.parametrize("response", [r"so the answer is $\boxed{7}$.", r"so the answer is $\fbox{7}$."])
def test_extract_boxed_answer_accepts_boxed_and_fbox(response):
    answer = math_utils.extract_boxed_answer(response)
    assert answer == "7"
    assert math_utils.grade_answer(answer, "7")


def test_grade_answer_does_not_execute_unicode_identifier_payload(tmp_path):
    marker = tmp_path / "executed"
    payload = _build_unicode_identifier_payload(f"open({str(marker)!r}, 'w').write('x')")

    assert math_utils.grade_answer(payload, r"\frac{1}{2}") is False
    assert not marker.exists()
    assert math_utils.grade_answer("0.5", payload) is False
    assert not marker.exists()


def test_grade_answer_reads_the_unicode_degree_sign_like_the_latex_one():
    assert math_utils.grade_answer("36°", "36") is True
    assert math_utils.grade_answer("36.0°", "36") is True
    assert math_utils.grade_answer(r"36^\circ", "36") is True
    assert math_utils.grade_answer("36°", "37") is False


@pytest.mark.parametrize("given,ground_truth", [("x<=3", "3"), ("x>=3", "3"), ("x!=3", "3"), ("x <= 3", "3")])
def test_grade_answer_keeps_the_operator_of_a_comparison(given, ground_truth):
    # "x<=3" split at "=" leaves the two-character "x<", which is not an assignment target.
    assert math_utils.grade_answer(given, ground_truth) is False
    assert math_utils.grade_answer("x>=3", "x<=3") is False
    assert math_utils.grade_answer("x = 3", "3") is True


@pytest.mark.parametrize(
    ("given", "ground_truth"),
    [
        ("0.5", r"\frac{1}{2}"),
        ("1.5", r"\frac{3}{2}"),
        ("0.25", r"\frac{1}{4}"),
        (r"\sqrt{2}/2", r"\frac{\sqrt{2}}{2}"),
    ],
)
def test_grade_answer_accepts_decimal_and_fraction_answers(given, ground_truth):
    assert math_utils.grade_answer(given, ground_truth) is True
