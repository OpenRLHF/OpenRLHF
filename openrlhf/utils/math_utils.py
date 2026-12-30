"""Utilities for checking mathematical answer equivalence.

Based on https://github.com/Freder-chen/OpenRLHF-Agent/blob/main/src/openrlhf_agent/agentkit/rewards/result_rewards/hub/math_utils.py
"""

from __future__ import annotations

import re
import signal
import threading
from decimal import Decimal
from math import isfinite

import sympy
from pylatexenc import latex2text
from sympy.parsing import sympy_parser


class _SympyTimeout(Exception):
    pass


def _sympy_timeout_handler(signum, frame):
    raise _SympyTimeout()


def _strip_string(string: str) -> str:
    def _fix_fracs(expr: str) -> str:
        substrs = expr.split("\\frac")
        new_str = substrs[0]
        if len(substrs) > 1:
            substrs = substrs[1:]
            for substr in substrs:
                new_str += "\\frac"
                if substr[0] == "{":
                    new_str += substr
                else:
                    try:
                        assert len(substr) >= 2
                    except Exception:
                        return expr
                    a = substr[0]
                    b = substr[1]
                    if b != "{":
                        if len(substr) > 2:
                            post_substr = substr[2:]
                            new_str += "{" + a + "}{" + b + "}" + post_substr
                        else:
                            new_str += "{" + a + "}{" + b + "}"
                    else:
                        if len(substr) > 2:
                            post_substr = substr[2:]
                            new_str += "{" + a + "}" + b + post_substr
                        else:
                            new_str += "{" + a + "}" + b
        return new_str

    def _fix_a_slash_b(expr: str) -> str:
        if len(expr.split("/")) != 2:
            return expr
        a = expr.split("/")[0]
        b = expr.split("/")[1]
        try:
            a = int(a)
            b = int(b)
            assert expr == f"{a}/{b}"
            return "\\frac{" + str(a) + "}{" + str(b) + "}"
        except Exception:
            return expr

    def _remove_right_units(expr: str) -> str:
        if "\\text{ " in expr:
            splits = expr.split("\\text{ ")
            assert len(splits) == 2
            return splits[0]
        return expr

    def _fix_sqrt(expr: str) -> str:
        if "\\sqrt" not in expr:
            return expr
        splits = expr.split("\\sqrt")
        new_string = splits[0]
        for split in splits[1:]:
            if split[0] != "{":
                a = split[0]
                new_substr = "\\sqrt{" + a + "}" + split[1:]
            else:
                new_substr = "\\sqrt" + split
            new_string += new_substr
        return new_string

    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("°", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    # Drop a short leading assignment such as "k = ", but keep a comparison such as "x<=3".
    parts = string.split("=")
    if len(parts) == 2 and len(parts[0]) <= 2 and not parts[0].rstrip().endswith(("<", ">", "!", "/")):
        string = parts[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def mathd_normalize_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    answer = answer.strip()
    try:
        match = re.search(r"^\\text\{(?P<text>.+?)\}$", answer)
        if match is not None:
            answer = match.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


def _sympy_parse(expr: str):
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(sympy_parser.standard_transformations + (sympy_parser.implicit_multiplication_application,)),
    )


def _parse_latex(expr: str) -> str:
    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")
    # pylatexenc's default sqrt conversion discards the optional root index.
    context = latex2text.get_default_latex_context_db()
    context.add_context_category(
        "math-roots",
        macros=[
            latex2text.MacroTextSpec(
                "sqrt",
                simplify_repl=lambda node, l2tobj: "((%s)**(1/(%s)))"
                % (
                    l2tobj.node_to_text(node.nodeargd.argnlist[1]),
                    l2tobj.node_to_text(node.nodeargd.argnlist[0]) or "2",
                ),
            )
        ],
        prepend=True,
    )
    expr = latex2text.LatexNodes2Text(latex_context=context).latex_to_text(expr)
    expr = expr.replace("√", "sqrt")
    expr = expr.replace("π", "pi")
    expr = expr.replace("∞", "inf")
    expr = expr.replace("∪", "U")
    expr = expr.replace("·", "*")
    expr = expr.replace("×", "*")
    return expr.strip()


def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


def _strip_properly_formatted_commas(expr: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?:$|\D))", "", expr)


def _str_is_int(value: str) -> bool:
    try:
        value = Decimal(_strip_properly_formatted_commas(value))
        return isfinite(value) and abs(value - value.to_integral_value()) <= Decimal("1e-7")
    except Exception:
        return False


def _str_to_int(value: str) -> int:
    return int(Decimal(value.replace(",", "")).to_integral_value())


def _inject_implicit_mixed_number(step: str) -> str:
    pattern = re.compile(r"([0-9]) +([0-9])")
    return pattern.sub(r"\1+\2", step)


def _normalize(expr: str | None) -> str | None:
    if expr is None:
        return None
    match = re.search(r"^\\text\{(?P<text>.+?)\}$", expr)
    if match is not None:
        expr = match.group("text")
    expr = expr.replace("\\%", "%")
    expr = expr.replace("\\$", "$")
    expr = expr.replace("$", "")
    expr = expr.replace("%", "")
    expr = expr.replace(" or ", " , ")
    expr = expr.replace(" and ", " , ")
    expr = expr.replace("million", "*10^6")
    expr = expr.replace("billion", "*10^9")
    expr = expr.replace("trillion", "*10^12")
    for unit in [
        "degree",
        "cm",
        "centimeter",
        "meter",
        "mile",
        "second",
        "minute",
        "hour",
        "day",
        "week",
        "month",
        "year",
        "foot",
        "feet",
        "inch",
        "yard",
    ]:
        expr = re.sub(f"{unit}(es)?(s)? *(\\^[0-9]+)?", "", expr)
    expr = re.sub(r"\^ *\\circ", "", expr)
    expr = expr.replace("°", "")
    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]
    expr = re.sub(r",\\! *", "", expr)
    if _str_is_int(expr):
        expr = str(_str_to_int(expr))
    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except Exception:
            pass
    expr = re.sub(r"- *", "-", expr)
    expr = _inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "")
    expr = expr.replace("{", "")
    expr = expr.replace("}", "")
    expr = expr.lower()
    if _str_is_int(expr):
        expr = str(_str_to_int(expr))
    return expr


BAD_SUBSTRINGS = ["^{", "^("]
# sympy computes exact numbers and has no time bound: a value with millions of digits takes minutes
# or never returns. Such an expression is not evaluated, and the answer compares as not equal.
BAD_REGEXES = [
    r"\^[0-9][0-9]+",  # a caret exponent of two digits or more
    r"(\^|\*\*)[-+]*[0-9]+!*(\^|\*\*)",  # a tower of powers, in caret or Python notation
    r"(\^|\*\*|[0-9]e)[-+]*[0-9]{3}",  # a signed, Python or float exponent of three digits or more
    r"[0-9]{6}!",  # the factorial of a number of six digits or more,
    r"[!^*][^()a-z!^*]*\)+!",  # of a factorial, of a power or of a product
    r"[0-9]{1000}",  # a number of a thousand digits or more
]
TUPLE_CHARS = "()[]"


def should_allow_eval(expr: str) -> bool:
    if count_unknown_letters_in_expr(expr) > 2:
        return False
    for bad_string in BAD_SUBSTRINGS:
        if bad_string in expr:
            return False
    for bad_regex in BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False
    return True


def count_unknown_letters_in_expr(expr: str) -> int:
    expr = expr.replace("sqrt", "")
    expr = expr.replace("frac", "")
    letters_in_expr = {x for x in expr if x.isalpha()}
    return len(letters_in_expr)


def are_equal_under_sympy(ground_truth_normalized: str, given_normalized: str, timeout: int = 120) -> bool:
    are_equal = False
    try:
        expr = f"({ground_truth_normalized})-({given_normalized})"
        # parse_expr evaluates expressions. Reject non-ASCII lookalike
        # identifiers and attribute/string/subscript syntax; the letter-count
        # guard misses Unicode identifiers that normalize into Python names.
        if not expr.isascii() or re.search(r"[\[\]'\"_]|\.(?!\d)", expr):
            return False
        if should_allow_eval(expr):
            sympy_diff = _sympy_parse(expr)

            # Use signal.alarm to enforce a hard timeout on sympy.simplify,
            # which can hang indefinitely on certain expressions.
            # signal.alarm only works in the main thread; in worker threads
            # (e.g. Ray actors) we fall back to no timeout.
            use_alarm = threading.current_thread() is threading.main_thread()
            if use_alarm:
                prev_handler = signal.signal(signal.SIGALRM, _sympy_timeout_handler)
                signal.alarm(timeout)
            try:
                simplified = sympy.simplify(sympy_diff)
            except _SympyTimeout:
                return False
            finally:
                if use_alarm:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, prev_handler)

            if simplified == 0:
                are_equal = True
    except Exception:
        pass
    return are_equal


def split_tuple(expr: str) -> list[str]:
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if (
        len(expr) > 2
        and expr[0] in TUPLE_CHARS
        and expr[-1] in TUPLE_CHARS
        and all([ch not in expr[1:-1] for ch in TUPLE_CHARS])
    ):
        elems = [elem.strip() for elem in expr[1:-1].split(",")]
    else:
        elems = [expr]
    return elems


def last_boxed_only_string(string: str) -> str | None:
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(value: str) -> str | None:
    left = "\\fbox{" if value.startswith("\\fbox") else "\\boxed{"
    try:
        assert value[: len(left)] == left
        assert value[-1] == "}"
        return value[len(left) : -1]
    except Exception:
        return None


def extract_boxed_answer(solution: str) -> str | None:
    """Extract the answer from inside a LaTeX \\boxed{} command."""
    solution = last_boxed_only_string(solution)
    solution = remove_boxed(solution) if solution is not None else None
    return solution


def grade_answer_sympy(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized = _normalize(ground_truth)
    given_normalized = _normalize(given_answer)
    if ground_truth_normalized is None:
        return False
    if ground_truth_normalized == given_normalized:
        return True
    if not given_normalized:
        return False
    ground_truth_elems = split_tuple(ground_truth_normalized)
    given_elems = split_tuple(given_normalized)
    if len(ground_truth_elems) > 1 and (
        ground_truth_normalized[0] != given_normalized[0] or ground_truth_normalized[-1] != given_normalized[-1]
    ):
        # Bracket/delimiter mismatch on a tuple answer: reject outright. Falling
        # through would let the element-wise check below silently overwrite this.
        return False
    if len(ground_truth_elems) != len(given_elems):
        is_correct = False
    else:
        is_correct = False
        for gt_elem, given_elem in zip(ground_truth_elems, given_elems, strict=False):
            if _is_frac(gt_elem) and _is_frac(given_elem):
                is_correct = gt_elem == given_elem
            elif _str_is_int(gt_elem) != _str_is_int(given_elem):
                is_correct = False
            else:
                is_correct = are_equal_under_sympy(gt_elem, given_elem)
            if not is_correct:
                break
    return is_correct


def grade_answer_mathd(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized_mathd = mathd_normalize_answer(ground_truth)
    given_answer_normalized_mathd = mathd_normalize_answer(given_answer)
    return ground_truth_normalized_mathd == given_answer_normalized_mathd


def grade_answer(given_answer: str, ground_truth: str) -> bool:
    """Grade if the given answer matches the ground truth.

    Args:
        given_answer: The extracted answer from model (already extracted from \\boxed{})
        ground_truth: The ground truth answer

    Returns:
        True if the answer is correct, False otherwise
    """
    if given_answer is None or ground_truth is None:
        return False
    ground_truth = str(ground_truth)
    given_answer = str(given_answer)
    return grade_answer_mathd(given_answer, ground_truth) or grade_answer_sympy(given_answer, ground_truth)
