"""Parse LaTeX formulas and expose them as callable Python functions."""

import re
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator
from pydantic.json_schema import SkipJsonSchema
from sympy import Expr, Integer, Symbol, lambdify
from sympy.core.function import AppliedUndef
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError


def _parse_grouped_identifiers(expression_text: str) -> Expr:
    """Shield grouped input names from SymPy's letters-only mathit grammar."""
    prefix = "FormulaInput"
    while prefix in expression_text:
        prefix += "A"
    aliases: dict[str, str] = {}

    def replace_identifier(match: re.Match[str]) -> str:
        identifier = match.group(1)
        if identifier.isalpha():
            return match.group(0)
        if identifier not in aliases:
            aliases[identifier] = prefix + "A" * (len(aliases) + 1)
        return r"\mathit{" + aliases[identifier] + "}"

    normalized = re.sub(
        r"\\mathit\s*\{\s*([A-Za-z][A-Za-z0-9_]*)\s*\}",
        replace_identifier,
        expression_text,
    )
    expression = parse_latex(normalized, strict=True)
    return expression.xreplace(
        {Symbol(alias): Symbol(identifier) for identifier, alias in aliases.items()}
    )


def _parse_latex_formula(
    latex: str,
) -> tuple[Expr, tuple[Symbol, ...], Callable[..., Any]]:
    """Parse LaTeX into a SymPy expression, ordered symbols, and callable."""
    expression_text = latex.strip()
    expression_text = re.sub(r"^\$\$", "", expression_text)
    expression_text = re.sub(r"\$\$$", "", expression_text)
    expression_text = re.sub(r"^\\\[", "", expression_text)
    expression_text = re.sub(r"\\\]$", "", expression_text)
    expression_text = expression_text.strip()

    boxed_match = re.fullmatch(r"\\boxed\{(.*)\}", expression_text, re.DOTALL)
    if boxed_match:
        expression_text = boxed_match.group(1).strip()

    if "=" in expression_text:
        _, expression_text = expression_text.split("=", 1)
        expression_text = expression_text.strip()

    try:
        expression = _parse_grouped_identifiers(expression_text)
    except LaTeXParsingError as exc:
        raise ValueError(f"Invalid LaTeX formula {latex!r}: {exc}") from exc
    undefined_functions = sorted(
        {str(call.func) for call in expression.atoms(AppliedUndef)}
    )
    if undefined_functions:
        raise ValueError(
            "Undefined function calls: "
            + ", ".join(undefined_functions)
            + r". Use explicit \cdot for multiplication before parentheses "
            "and use declared variable abbreviations."
        )
    variables = tuple(sorted(expression.free_symbols, key=lambda symbol: symbol.name))
    function = lambdify(variables, expression, modules=[{"log": _log}, "numpy"])
    return expression, variables, function


def _log(value: Any, base: Any = None) -> Any:
    """Natural log, or log in ``base``; numpy would read a second argument as ``out``."""
    if base is None:
        return np.log(value)
    return np.log(value) / np.log(base)


class ParsedFormula(BaseModel):
    """A parsed formula, its variables, and its callable representation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["model_proposed", "needs_clarification", "unsupported"] = Field(
        default="model_proposed",
        description="Whether a formula can be proposed, needs clarification, or is unsupported.",
    )
    reason: str = Field(
        default="",
        description=(
            "Explain why the formula was chosen, or what prevents a defensible formula "
            "and what information is missing."
        ),
    )
    latex: str = Field(default="", description="The original LaTeX formula text.")
    expression: SkipJsonSchema[Expr] = Field(
        default=Integer(0),
        description="The parsed SymPy expression represented by the formula.",
    )
    variables: SkipJsonSchema[tuple[Symbol, ...]] = Field(
        default_factory=tuple,
        description="The ordered SymPy symbols used as function arguments.",
    )
    function: SkipJsonSchema[Callable[..., Any]] = Field(
        default=lambda *_args: 0.0,
        exclude=True,
        description=(
            "Runtime callable for evaluating the expression; excluded from "
            "LLM schemas and JSON serialization."
        ),
    )

    @field_serializer("expression")
    def serialize_expression(self, expression: Expr) -> str:
        """Serialize the SymPy expression as its textual representation."""
        return str(expression)

    @field_serializer("variables")
    def serialize_variables(self, variables: tuple[Symbol, ...]) -> list[str]:
        """Serialize SymPy variables as their names."""
        return [str(variable) for variable in variables]

    @model_validator(mode="after")
    def populate_parsed_values(self) -> "ParsedFormula":
        """Derive runtime-only values whenever LaTeX is supplied."""
        if self.status != "model_proposed":
            if not self.reason.strip():
                raise ValueError("A reason is required when no formula can be proposed.")
            if self.latex.strip():
                raise ValueError("A non-proposal must not contain a LaTeX formula.")
            return self
        if self.latex.strip():
            expression, variables, function = _parse_latex_formula(self.latex)
            self.expression = expression
            self.variables = variables
            self.function = function
        return self


def latex_to_function(
    latex: str,
) -> ParsedFormula:
    r"""Convert a LaTeX expression into a callable Python function.

    For example, ``r"$$ \boxed{f(x) = x^2 + \sin(x)} $$"`` is parsed
    into a function and its SymPy variables.

    Args:
        latex: A LaTeX expression, optionally wrapped in display math or
            ``\boxed{}`` and optionally prefixed with a function definition.

    Returns:
        The original LaTeX, parsed expression, ordered variables, and function.

    """
    return ParsedFormula(latex=latex)


if __name__ == "__main__":
    latex = r"""
    $$
    \boxed{\left \abs{ \energy_cap-\cos(\rated_power){2} \right}}
    $$
    """

    parsed_formula = latex_to_function(latex)

    print(parsed_formula.variables)
    # (x, y)

    para = {"Hs": 2, "H": 2, "Haa": 4, "testestsetsetsetset": 5}

    print(parsed_formula.function(**para))
    # 2.6

    print(parsed_formula)

