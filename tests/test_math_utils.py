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


@pytest.mark.parametrize(
    "given,expected",
    [
        (r"\sqrt[3]{2}", r"\sqrt{2}"),
        (r"\sqrt[4]{2}", r"\sqrt[3]{2}"),
        (r"\sqrt[3]{x}", r"\sqrt{x}"),
        (r"\frac{1}{\sqrt[3]{2}}", r"\frac{1}{\sqrt{2}}"),
        (r"\sqrt{1+\sqrt[3]{2}}", r"\sqrt{1+\sqrt{2}}"),
    ],
)
def test_radical_indices_distinguish_different_answers(given, expected):
    assert not math_utils.grade_answer(given, expected)
    assert not math_utils.grade_answer(expected, given)


@pytest.mark.parametrize(
    "given,expected",
    [
        (r"\sqrt[2]{2}", r"\sqrt{2}"),
        (r"\sqrt[3]{2}", r"\sqrt[6]{4}"),
        (r"\sqrt{\sqrt[3]{2}}", r"\sqrt[6]{2}"),
        (r"\sqrt[2+1]{2}", r"\sqrt[3]{2}"),
        (r"2\sqrt[3]{2}", r"\sqrt[3]{16}"),
        (r"\sqrt2", r"\sqrt{2}"),
        (r"\frac{1}{2}", "0.5"),
    ],
)
def test_equivalent_radical_expressions_keep_their_value(given, expected):
    assert math_utils.grade_answer(given, expected)
    assert math_utils.grade_answer(expected, given)


def test_math_reward_preserves_radical_indices():
    import torch

    from examples.python.math_reward_func import reward_func

    result = reward_func(
        queries=[r"Answer: \boxed{\sqrt[3]{2}}", r"Answer: \boxed{\sqrt[6]{4}}"],
        prompts=["Answer: ", "Answer: "],
        labels=[r"\sqrt{2}", r"\sqrt[3]{2}"],
    )

    torch.testing.assert_close(result["rewards"], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(result["scores"], result["rewards"])
    torch.testing.assert_close(result["extra_logs"]["math_accuracy"], torch.tensor(0.5))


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
    "answer",
    [
        "2**2**2**2**2**2",  # a tower of powers in Python notation
        "2^{-9^9}",  # ... and in LaTeX, behind a sign
        "9**100000000",  # a long exponent
        "10^{-99999999}",
        "1e9999999",
        "99999999!",  # the factorial of a large number
        "(20!)!",  # ... of a factorial
        "(9^9)!",  # ... of a power
        pytest.param("0." + "3" * 50000, id="runaway decimal"),
    ],
)
def test_answer_sympy_cannot_finish_is_not_evaluated(answer):
    # sympy does not return on any of these in useful time: the filter has to stop them before it starts.
    assert not math_utils.should_allow_eval(f"(0.5)-({math_utils._normalize(answer)})")
    assert math_utils.grade_answer(answer, "0.5") is False


@pytest.mark.parametrize(
    ("given", "ground_truth"),
    [
        ("2^{-10}", r"\frac{1}{1024}"),
        ("(1/2)**10", r"\frac{1}{1024}"),
        ("2**(1/2)", r"\sqrt{2}"),
        (r"3 \times 10^{-2}", "0.03"),
        ("2.5e-3", "0.0025"),
        (r"\frac{3!}{4!}", "0.25"),
        (r"\frac{(n+1)!}{n!}", "n+1"),
        ("(x^2+1)^2", "x^4+2x^2+1"),
    ],
)
def test_eval_filter_keeps_small_powers_and_factorials(given, ground_truth):
    assert math_utils.grade_answer(given, ground_truth) is True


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
