"""Offline unit tests for safe AST calculator (Section 26 & 35)."""
import pytest

from app.tools.calculator import UnsafeExpression, safe_arithmetic


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("2 + 2", 4),
        ("19 * 23", 437),
        ("(10 + 5) / 3", 5.0),
        ("-7 + 3", -4),
        ("2 ** 10", 1024),
        ("17 % 5", 2),
        ("17 // 5", 3),
    ],
)
def test_valid_expressions(expr, expected):
    assert safe_arithmetic(expr) == expected


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "1 / 0",
        "10 % 0",
        "2 ** 100",
        "__import__('os').system('whoami')",
        "open('secret.txt').read()",
        "x + 1",
        "True + 1",
        "(1).__class__",
        "1 + " * 50 + "1",
        "10**12 ** 5",
    ],
)
def test_unsafe_expressions_rejected(bad_expr):
    with pytest.raises(UnsafeExpression):
        safe_arithmetic(bad_expr)
