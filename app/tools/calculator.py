"""Safe AST allowlist arithmetic evaluator (never uses eval())."""
from __future__ import annotations

import ast
import math
import operator

from app.schemas import CalculatorArgs

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

MAX_EXPR_LEN = 120
MAX_AST_NODES = 64
MAX_EXPONENT = 12
MAX_RESULT = 10**100


class UnsafeExpression(ValueError):
    """Raised when an arithmetic expression is unsafe or unsupported."""


def safe_arithmetic(expression: str) -> int | float:
    """Evaluate a basic arithmetic expression using an explicit AST allowlist."""
    if not isinstance(expression, str):
        raise UnsafeExpression("Expression must be a string")
    expr = expression.strip()
    if not expr:
        raise UnsafeExpression("Expression cannot be empty")
    if len(expr) > MAX_EXPR_LEN:
        raise UnsafeExpression(f"Expression exceeds maximum length of {MAX_EXPR_LEN}")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpression(f"Invalid arithmetic syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise UnsafeExpression("Expression is too complex")

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return visit(node.body)

        if isinstance(node, ast.Constant):
            # Reject booleans (bool is a subclass of int in Python)
            if type(node.value) in (int, float):
                val = node.value
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    raise UnsafeExpression("Non-finite numbers are not allowed")
                if abs(val) > MAX_RESULT:
                    raise UnsafeExpression("Literal value is too large")
                return val
            raise UnsafeExpression("Only numeric constants are allowed")

        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise UnsafeExpression("Division by zero is not allowed")
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT:
                    raise UnsafeExpression(f"Exponent exceeds limit of {MAX_EXPONENT}")
                if isinstance(left, (int, float)) and abs(left) > 10**12 and right > 2:
                    raise UnsafeExpression("Power base is too large")
            result = _BIN_OPS[type(node.op)](left, right)
            if isinstance(result, complex):
                raise UnsafeExpression("Complex results are not supported")
            if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
                raise UnsafeExpression("Arithmetic overflow")
            if abs(result) > MAX_RESULT:
                raise UnsafeExpression("Result exceeds safe magnitude limit")
            return result

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            val = _UNARY_OPS[type(node.op)](visit(node.operand))
            if abs(val) > MAX_RESULT:
                raise UnsafeExpression("Result exceeds safe magnitude limit")
            return val

        raise UnsafeExpression(f"Unsupported syntax node: {type(node).__name__}")

    return visit(tree)


async def calculator_tool(args: CalculatorArgs) -> dict:
    result = safe_arithmetic(args.expression)
    return {"expression": args.expression, "result": result}
