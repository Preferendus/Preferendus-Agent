"""Tests for parsing LaTeX into runtime formula values."""

import json
from typing import Literal

import numpy as np
import pytest
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from src.utils.latex_to_funciton import ParsedFormula


def test_latex_validation_populates_expression_variables_and_callable() -> None:
    """Supplying LaTeX derives non-null runtime values and excludes the callable."""
    formula = ParsedFormula(latex=r"\boxed{g(x,y)=\frac{w^2+h^2}{w+h}}")

    assert formula.expression is not None
    assert tuple(str(variable) for variable in formula.variables) == ("h", "w")
    assert formula.function(w=2, h=3) == 2.6

    serialized = json.loads(formula.model_dump_json())
    schema = ParsedFormula.model_json_schema()
    assert "function" not in serialized
    assert "function" not in schema["properties"]


def test_strict_formula_schema_exposes_status_and_reason() -> None:
    """Structured responses expose the proposal status and its explanation."""
    schema = to_strict_json_schema(ParsedFormula)
    assert set(schema["required"]) == {"status", "reason", "latex"}
    assert schema["additionalProperties"] is False
    assert schema["properties"]["status"]["enum"] == [
        "model_proposed", "needs_clarification", "unsupported"
    ]


def test_empty_formula_still_has_non_null_runtime_defaults() -> None:
    """A default formula has safe non-null expression and callable values."""
    formula = ParsedFormula()

    assert formula.expression is not None
    assert formula.variables == ()
    assert formula.function() == 0.0


@pytest.mark.parametrize("status", ["needs_clarification", "unsupported"])
def test_non_proposal_requires_reason_and_no_formula(
    status: Literal["needs_clarification", "unsupported"],
) -> None:
    """A model that cannot be proposed explains why without returning a formula."""
    formula = ParsedFormula(status=status, reason="The loading is unknown.")
    assert formula.model_dump(mode="json")["reason"] == "The loading is unknown."
    with pytest.raises(ValidationError, match="A reason is required"):
        ParsedFormula(status=status)
    with pytest.raises(ValidationError, match="must not contain a LaTeX formula"):
        ParsedFormula(status=status, reason="Unknown loading", latex="x")


def test_implicit_function_call_is_rejected_before_evaluation() -> None:
    """Ambiguous multiplication must not produce a callable with an undefined D."""
    with pytest.raises(ValueError, match="Undefined function calls: D"):
        ParsedFormula(latex=r"D(1-\exp(-H/s))")


def test_explicit_multiplication_preserves_all_symbols() -> None:
    """An explicit product exposes the coefficient as an ordinary input."""
    formula = ParsedFormula(latex=r"D \cdot (1-\exp(-H/s))")

    assert tuple(str(variable) for variable in formula.variables) == ("D", "H", "s")
    assert formula.function(D=100, H=12, s=12) == pytest.approx(
        100 * (1 - np.exp(-1))
    )


def test_grouped_multi_letter_abbreviations_remain_single_symbols() -> None:
    """Multi-letter stored identifiers must not become products of letters."""
    formula = ParsedFormula(
        latex=r"\mathit{DEM} \cdot (1-\exp(-\mathit{CLR}/\mathit{SCL}))"
    )

    assert tuple(str(variable) for variable in formula.variables) == (
        "CLR", "DEM", "SCL"
    )
    assert formula.function(DEM=100, CLR=12, SCL=12) == pytest.approx(
        100 * (1 - np.exp(-1))
    )


def test_grouped_alphanumeric_identifier_preserves_crane_lift_formula() -> None:
    """The observed L0 formula must parse without another LLM request."""
    formula = ParsedFormula(latex=r"\mathit{L0}+\mathit{L0}\cdot\frac{30-Y}{20}")

    assert tuple(str(variable) for variable in formula.variables) == ("L0", "Y")
    assert formula.function(L0=200, Y=20) == 300
    assert formula.function(L0=200, Y=np.array([10, 20, 30])) == pytest.approx(
        [400, 300, 200]
    )


@pytest.mark.parametrize("identifier", ["L0", "L_0", "yard_capacity", "CRANE_1"])
def test_grouped_identifiers_preserve_digits_and_underscores(identifier: str) -> None:
    """Grouped input names remain exact callable keyword names."""
    formula = ParsedFormula(latex=rf"\mathit{{{identifier}}} * 2")

    assert tuple(str(variable) for variable in formula.variables) == (identifier,)
    assert formula.function(**{identifier: 3}) == 6


def test_identifier_aliases_do_not_collide_with_existing_symbols() -> None:
    """Temporary parser names must not merge distinct inputs."""
    formula = ParsedFormula(
        latex=r"\mathit{L0}+\mathit{FormulaInputA}+\mathit{L_0}"
    )

    assert tuple(str(variable) for variable in formula.variables) == (
        "FormulaInputA",
        "L0",
        "L_0",
    )
    assert formula.function(FormulaInputA=1, L0=2, L_0=3) == 6


def test_invalid_latex_produces_actionable_validation_error() -> None:
    """Malformed syntax is a validation failure suitable for LLM feedback."""
    latex = r"\mathit{L0}+\frac{30-Y}{"

    with pytest.raises(ValidationError, match="Invalid LaTeX formula") as caught:
        ParsedFormula(latex=latex)

    assert "L0" in str(caught.value)
    assert "30-Y" in str(caught.value)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        (r"\log_{10}(Q)", np.log10),
        (r"\log_{2}(Q)", np.log2),
        (r"\ln(Q)", np.log),
        (r"\log(Q)", np.log),
        (r"55+10\log_{10}(0.5 Q/1800)", lambda q: 55 + 10 * np.log10(0.5 * q / 1800)),
    ],
)
def test_logarithms_evaluate_on_solver_populations(latex: str, expected) -> None:
    """Based logs must not pass the base to numpy as the ``out`` array."""
    population = np.array([1.0, 3600.0, 5000.0])

    result = ParsedFormula(latex=latex).function(Q=population)

    assert result == pytest.approx(expected(population))
