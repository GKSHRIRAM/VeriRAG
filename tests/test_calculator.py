"""Unit, safety, DoS, and static repo-audit tests for the AST-safe calculator."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from verirag.tools.calculator import CALCULATOR_TOOL_SCHEMA, evaluate_expression


def test_tool_schema_matches_contract() -> None:
    fn = CALCULATOR_TOOL_SCHEMA["function"]
    assert fn["name"] == "calculate_expression"
    assert set(fn["parameters"]["properties"].keys()) == {"expression", "unit_label"}
    assert fn["parameters"]["required"] == ["expression"]


@pytest.mark.parametrize(
    ("expr", "unit", "expected"),
    [
        ("(12450.0 - 11020.0) / 11020.0 * 100", "%", 12.9764065336),
        ("(130497 - 60922) / 60922 * 100", "%", 114.203407636),
        ("81453 / 130497 * 100", "%", 62.4175268397),
        ("62753 - 3236", "$M", 59517.0),
        ("-5 + +3 * 2", None, 1.0),
        ("2 ** 10", None, 1024.0),
    ],
)
def test_valid_financial_expressions(expr: str, unit: str | None, expected: float) -> None:
    res = evaluate_expression(expr, unit_label=unit)
    assert "error" not in res
    assert res["result"] == pytest.approx(expected, rel=1e-6, abs=1e-6)
    if unit is not None:
        assert res["unit_label"] == unit


def test_division_by_zero_returns_structured_error() -> None:
    res = evaluate_expression("100 / (5 - 5)")
    assert res["error"] == "division_by_zero"
    assert res["expression"] == "100 / (5 - 5)"


@pytest.mark.parametrize(
    ("expr", "expected_error"),
    [
        ("True + 1", "disallowed_constant"),
        ("False * 5", "disallowed_constant"),
        ("'hello' + 'world'", "disallowed_constant"),
        ("__import__('os').system('echo pwn')", "disallowed_syntax"),
        ("lambda x: x + 1", "disallowed_syntax"),
        ("[x for x in (1, 2)]", "disallowed_syntax"),
        ("10 // 3", "disallowed_syntax"),
        ("10 % 3", "disallowed_syntax"),
        ("1 << 4", "disallowed_syntax"),
        ("x + 1", "disallowed_syntax"),
        ("2 ** 101", "exponent_limit_exceeded"),
        ("(9 ** 9) ** 9", "nested_exponentiation"),
        ("2 ** (2 ** 10)", "nested_exponentiation"),
        ("(-1) ** 0.5", "complex_result"),
        ("1e308 * 10", "overflow"),
        ("   ", "empty_expression"),
    ],
)
def test_safety_and_dos_guards(expr: str, expected_error: str) -> None:
    res = evaluate_expression(expr)
    assert res["error"] == expected_error


def test_expression_length_limit() -> None:
    expr = "1+" * 140 + "1"
    res = evaluate_expression(expr, max_expression_length=256)
    assert res["error"] == "expression_too_long"


def test_max_ast_depth_limit() -> None:
    expr = "1"
    for _ in range(18):
        expr = f"({expr}+1)"
    res = evaluate_expression(expr, max_ast_depth=16)
    assert res["error"] == "max_depth_exceeded"


def test_no_banned_execution_primitives_in_src() -> None:
    banned_calls = {"eval", "exec", "compile", "sympify"}
    banned_imports = {"subprocess"}
    src_root = Path("src/verirag")

    violations: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    violations.append(f"{py_file}:{node.lineno} call to {node.func.id}()")
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "sympify":
                    violations.append(f"{py_file}:{node.lineno} call to .sympify()")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in banned_imports:
                        violations.append(f"{py_file}:{node.lineno} import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.split(".")[0] in banned_imports
            ):
                violations.append(f"{py_file}:{node.lineno} from {node.module} import ...")

    assert violations == [], f"Banned primitives found: {violations}"
