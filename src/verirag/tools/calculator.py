"""AST-safe arithmetic calculator tool with DoS guards and zero eval() usage."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

CALCULATOR_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "calculate_expression",
        "description": (
            "Evaluate a single arithmetic expression deterministically. "
            "Normalize units (e.g., all values in $ millions) before calling."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "Pure arithmetic expression, e.g. "
                        "'(12450.0 - 11020.0) / 11020.0 * 100'"
                    ),
                },
                "unit_label": {
                    "type": "string",
                    "description": "Output unit label, e.g. '%', '$M', 'ratio'",
                },
            },
            "required": ["expression"],
        },
    },
}

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)


class _CalculatorSafetyError(ValueError):
    """Raised when an expression violates AST allowlist or DoS limits."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _validate_ast(
    node: ast.AST,
    *,
    depth: int,
    max_ast_depth: int,
    inside_pow: bool,
) -> None:
    if depth > max_ast_depth:
        raise _CalculatorSafetyError(
            "max_depth_exceeded",
            f"Expression AST depth exceeded {max_ast_depth}.",
        )
    if not isinstance(node, _ALLOWED_NODE_TYPES):
        raise _CalculatorSafetyError(
            "disallowed_syntax",
            f"Disallowed AST node: {type(node).__name__}.",
        )
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _CalculatorSafetyError(
                "disallowed_constant",
                f"Only int and float literals are allowed, got {type(node.value).__name__}.",
            )
        if isinstance(node.value, float) and (math.isnan(node.value) or math.isinf(node.value)):
            raise _CalculatorSafetyError("non_finite_number", "Non-finite literal is not allowed.")
        return

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        if inside_pow:
            raise _CalculatorSafetyError(
                "nested_exponentiation",
                "Nested exponentiation is forbidden.",
            )
        _validate_ast(node.left, depth=depth + 1, max_ast_depth=max_ast_depth, inside_pow=True)
        _validate_ast(node.op, depth=depth + 1, max_ast_depth=max_ast_depth, inside_pow=True)
        _validate_ast(node.right, depth=depth + 1, max_ast_depth=max_ast_depth, inside_pow=True)
        return

    for child in ast.iter_child_nodes(node):
        _validate_ast(
            child,
            depth=depth + 1,
            max_ast_depth=max_ast_depth,
            inside_pow=inside_pow,
        )


def _eval_node(node: ast.AST, *, max_exponent: int) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, max_exponent=max_exponent)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS[type(node.op)]
        return float(op_fn(_eval_node(node.operand, max_exponent=max_exponent)))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, max_exponent=max_exponent)
        right = _eval_node(node.right, max_exponent=max_exponent)
        if isinstance(node.op, ast.Pow):
            if abs(right) > max_exponent:
                raise _CalculatorSafetyError(
                    "exponent_limit_exceeded",
                    f"Exponent {right} exceeds maximum allowed magnitude {max_exponent}.",
                )
            if left == 0 and right < 0:
                raise ZeroDivisionError("0.0 cannot be raised to a negative power")
            if left < 0 and not float(right).is_integer():
                raise _CalculatorSafetyError(
                    "complex_result",
                    "Negative base with fractional exponent is not supported.",
                )
        op_fn = _BINARY_OPS[type(node.op)]
        value = op_fn(left, right)
        if isinstance(value, complex):
            raise _CalculatorSafetyError("complex_result", "Complex results are not supported.")
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            raise OverflowError("Result overflowed finite float range.")
        return result
    raise _CalculatorSafetyError("disallowed_syntax", f"Unsupported node: {type(node).__name__}.")


def evaluate_expression(
    expression: str,
    unit_label: str | None = None,
    *,
    max_expression_length: int = 256,
    max_ast_depth: int = 16,
    max_exponent: int = 100,
) -> dict[str, Any]:
    """Deterministically evaluate a pure arithmetic expression with strict safety caps."""
    if not isinstance(expression, str) or not expression.strip():
        return {"error": "empty_expression", "expression": str(expression)}

    stripped = expression.strip()
    if len(stripped) > max_expression_length:
        return {
            "error": "expression_too_long",
            "detail": f"Length {len(stripped)} exceeds limit {max_expression_length}.",
            "expression": stripped[:64],
        }

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        return {"error": "syntax_error", "detail": str(exc.msg), "expression": stripped}

    try:
        _validate_ast(tree, depth=0, max_ast_depth=max_ast_depth, inside_pow=False)
        result = _eval_node(tree, max_exponent=max_exponent)
    except _CalculatorSafetyError as exc:
        return {"error": exc.code, "detail": str(exc), "expression": stripped}
    except ZeroDivisionError:
        return {"error": "division_by_zero", "expression": stripped}
    except OverflowError as exc:
        return {"error": "overflow", "detail": str(exc), "expression": stripped}

    payload: dict[str, Any] = {
        "result": round(result, 10),
        "expression": stripped,
    }
    if unit_label is not None:
        payload["unit_label"] = unit_label
    return payload
