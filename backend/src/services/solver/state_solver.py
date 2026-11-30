"""Validate collected models and rank sampled designs by stakeholder preference."""

import pydantic.config
from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import Any, Dict, List

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.domain.optimization_problem import (
    DecisionVariable,
    ObjectiveFunction,
    PreferenceCurve,
    PreferenceState,
    StaticVariable,
)
from src.services.solver.random_search.GeneralRandomSearchSolver import (
    RandomSearchSolver,
)
from src.services.solver.random_search.preferences import preference_score


class VariableAlias(BaseModel):
    """Bind an unresolved formula symbol to an existing variable abbreviation."""

    symbol: str
    abbreviation: str


class ObjectiveAlias(BaseModel):
    """Bind an existing objective-function name to an existing preference-curve id."""

    function_name: str
    curve_id: str


class SolverNameMapping(BaseModel):
    """Naming-only proposals; numerical model settings cannot be modified."""

    variables: List[VariableAlias] = Field(default_factory=list)
    objectives: List[ObjectiveAlias] = Field(default_factory=list)
    unresolved: List[str] = Field(default_factory=list)


class SolverParameters(BaseModel):
    """Bound the amount of work and make random sampling reproducible."""

    model_config = ConfigDict(extra="forbid")

    n_samples: int = Field(default=1000, ge=2, le=100000, strict=True)
    seed: int = Field(default=42, ge=0, strict=True)


@dataclass
class PreparedCurve:
    """Non-null preference inputs that have passed execution readiness checks."""

    id: str
    name: str
    weight: float
    outcomes: np.ndarray
    preferences: np.ndarray


@dataclass
class PreparedProblem:
    """Validated numerical inputs with names resolved on a private state copy."""

    state: PreferenceState
    bindings: Dict[str, str]
    constraints: List[Dict[str, Any]]
    curves: List[PreparedCurve]


@dataclass
class SolverResult:
    """Concrete best-to-worst rows and display labels for each numeric column."""

    rows: List[Dict[str, float]]
    labels: Dict[str, str]
    sampled_count: int
    feasible_count: int

    def table(self) -> str:
        """Render every ranked retained design as a plain-text table."""
        if not self.rows:
            return f"No feasible designs among {self.sampled_count} sampled designs."
        keys: list[str] = list(self.labels)
        values: list[list[str]] = [[format(row[key], ".6g") for key in keys] for row in self.rows]
        widths: list[int] = [
            max(len(self.labels[key]), *(len(row[index]) for row in values))
            for index, key in enumerate(keys)
        ]
        header = " | ".join(
            self.labels[key].ljust(width)
            for key, width in zip(keys, widths, strict=True)
        )
        body = [
            " | ".join(
                value.rjust(width) for value, width in zip(row, widths, strict=True)
            )
            for row in values
        ]
        return "\n".join([header, "-+-".join("-" * width for width in widths), *body])


def _finite(value: Any, label: str) -> float:
    """Require a finite number without accepting booleans or numeric strings."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{label} must be a known numeric value.")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a valid numeric value.") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be finite.")
    return number


def _unique_names(values: List[str | None], label: str) -> None:
    """Reject blank or duplicate identifiers rather than silently overwriting data."""
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"Every {label} must be nonempty.")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {label} values are ambiguous.")


def naming_gaps(state: PreferenceState) -> List[str]:
    """Find exact-name mismatches before considering any LLM reconciliation."""
    abbreviations: set[str] = {
        variable.abbreviation
        for variable in [*state.decision_variables, *state.static_variables]
    }
    function_names: set[str] = {objective.name for objective in state.objective_functions}
    gaps: list[str] = [
        f"Unmatched formula symbol: {symbol}"
        for symbol in sorted(
            {
                str(symbol)
                for objective in state.objective_functions
                for symbol in objective.function.variables
            }
            - abbreviations
        )
    ]
    gaps.extend(
        f"No objective function named {curve.name!r} for curve {curve.id!r}"
        for curve in state.objectives
        if curve.name not in function_names
    )
    return gaps


def prepare_problem(
    state: PreferenceState, mapping: SolverNameMapping | None = None
) -> PreparedProblem:
    """Enforce abbreviation-to-symbol and objective-name-to-curve contracts."""
    state = state.model_copy(deep=True)
    mapping = mapping or SolverNameMapping()
    if mapping.unresolved:
        raise ValueError("Unresolved names: " + "; ".join(mapping.unresolved))
    variables: list[DecisionVariable | StaticVariable] = [*state.decision_variables, *state.static_variables]
    if not state.decision_variables or not state.objectives:
        raise ValueError(
            "At least one bounded decision variable and preference curve are required."
        )
    _unique_names(
        [variable.abbreviation for variable in variables], "variable abbreviation"
    )
    _unique_names(
        [objective.name for objective in state.objective_functions],
        "objective-function name",
    )
    _unique_names([curve.id for curve in state.objectives], "curve id")
    _unique_names([curve.name for curve in state.objectives], "curve name")
    bindings: dict[str, str] = {variable.abbreviation: variable.abbreviation for variable in variables}
    abbreviations: set[str] = set(bindings)
    symbols: set[str] = {
        str(symbol)
        for objective in state.objective_functions
        for symbol in objective.function.variables
    }
    for alias in mapping.variables:
        if alias.symbol not in symbols or alias.abbreviation not in abbreviations:
            raise ValueError(
                "Variable aliases must reference existing symbols and abbreviations."
            )
        if alias.symbol in bindings and bindings[alias.symbol] != alias.abbreviation:
            raise ValueError(f"Conflicting binding for {alias.symbol!r}.")
        bindings[alias.symbol] = alias.abbreviation
    curves_by_id: dict[str | None, PreferenceCurve] = {curve.id: curve for curve in state.objectives}
    functions: dict[str, ObjectiveFunction] = {objective.name: objective for objective in state.objective_functions}
    used_functions: set[str] = set()
    renamed: dict[str, str] = {}
    for alias in mapping.objectives:
        if alias.function_name not in functions or alias.curve_id not in curves_by_id:
            raise ValueError(
                "Objective aliases must reference existing function names and curve ids."
            )
        if alias.function_name in used_functions:
            raise ValueError("An objective function cannot be renamed twice.")
        curve_name: str | None = curves_by_id[alias.curve_id].name
        if curve_name is None:
            raise ValueError("A matched curve must have a name.")
        if (
            alias.function_name in {curve.name for curve in state.objectives}
            and alias.function_name != curve_name
        ):
            raise ValueError("An exact objective-function match cannot be reassigned.")
        used_functions.add(alias.function_name)
        functions[alias.function_name].name = curve_name
        renamed[alias.function_name] = curve_name
    _unique_names(
        [objective.name for objective in state.objective_functions],
        "resolved function name",
    )
    for variable in state.decision_variables:
        lower: float = _finite(variable.minimum, f"{variable.abbreviation} minimum")
        upper: float = _finite(variable.maximum, f"{variable.abbreviation} maximum")
        if lower >= upper:
            raise ValueError(f"{variable.abbreviation} requires minimum < maximum.")
    for variable in state.static_variables:
        _finite(variable.value, f"{variable.abbreviation} fixed input")
    for objective in state.objective_functions:
        if not objective.function.latex.strip():
            raise ValueError(f"Objective {objective.name!r} has no confirmed formula.")
        missing: set[str] = {
            str(symbol) for symbol in objective.function.variables
        } - bindings.keys()
        if missing:
            raise ValueError(
                f"Objective {objective.name!r} has unresolved symbols: {sorted(missing)}"
            )
    function_names: set[str] = {objective.name for objective in state.objective_functions}
    weights: list[float] = []
    prepared_curves: list[PreparedCurve] = []
    for curve in state.objectives:
        if curve.id is None or curve.name is None:
            raise ValueError("Every curve must have an id and name.")
        if curve.name not in function_names:
            raise ValueError(f"No objective function matches curve {curve.name!r}.")
        weight: float = _finite(curve.weight, f"{curve.name} weight")
        if weight < 0:
            raise ValueError("Preference weights cannot be negative.")
        weights.append(weight)
        if curve.curve_points is None or len(curve.curve_points) < 2:
            raise ValueError(
                f"Curve {curve.name!r} requires at least two complete points."
            )
        coordinates: list[tuple[float, float]] = [
            (_finite(point.x, "Curve outcome"), _finite(point.y, "Preference score"))
            for point in curve.curve_points
        ]
        if any(not 0 <= score <= 100 for _, score in coordinates):
            raise ValueError("Preference scores must be between 0 and 100.")
        if any(
            left[0] >= right[0]
            for left, right in zip(coordinates, coordinates[1:], strict=False)
        ):
            raise ValueError("Curve outcomes must be strictly increasing.")
        prepared_curves.append(
            PreparedCurve(
                curve.id,
                curve.name,
                weight,
                np.asarray([outcome for outcome, _ in coordinates]),
                np.asarray([score for _, score in coordinates]),
            )
        )
    if not np.isclose(sum(weights), 1.0, rtol=0, atol=1e-6):
        raise ValueError(
            "Confirmed preference weights must sum to 1; no weights are invented."
        )
    constraints = []
    for name, specification in state.constraints.items():
        if not isinstance(specification, dict) or not {"objective", "operator", "value"}.issubset(specification):
            raise ValueError(f"Constraint {name!r} requires objective, operator, and numeric value.")
        objective = specification["objective"]
        operator = specification["operator"]
        if not isinstance(objective, str) or not isinstance(operator, str):
            raise ValueError(f"Constraint {name!r} needs an objective name and operator.")
        specification["objective"] = renamed.get(objective, objective)
        if specification["objective"] not in function_names:
            raise ValueError(f"Constraint {name!r} references an unknown objective function.")
        if operator not in {"<=", ">=", "<", ">", "=="}:
            raise ValueError(f"Constraint {name!r} has an unsupported operator.")
        specification["value"] = _finite(specification["value"], f"Constraint {name}")
        constraints.append(specification)
    for objective in state.objective_functions:
        if any(name not in state.constraints for name in objective.applicable_constraints):
            raise ValueError("Each applicable constraint must reference an executable state constraint by name.")
    return PreparedProblem(state, bindings, constraints, prepared_curves)


def _evaluate_objective(
    objective: ObjectiveFunction,
    bindings: Dict[str, str],
    **values: float | np.ndarray,
) -> Any:
    """Bind canonical population inputs to a parsed formula's ordered symbols."""
    return objective.function.function(
        *(values[bindings[str(symbol)]] for symbol in objective.function.variables)
    )


def solve_problem(
    problem: PreparedProblem, parameters: SolverParameters | None = None
) -> SolverResult:
    """Score sampled designs and return distinct designs in ranked order."""
    parameters = parameters or SolverParameters()
    state: PreferenceState = problem.state
    functions: dict[str, ObjectiveFunction] = {objective.name: objective for objective in state.objective_functions}
    curves: dict[str | None, PreferenceCurve] = {curve.name: curve for curve in state.objectives}
    solver = RandomSearchSolver(
        parameters=parameters.model_dump(),
        dynamic_vars=state.decision_variables,
        static_vars=state.static_variables,
        constraints=problem.constraints,
        objective_functions={
            name: partial(_evaluate_objective, objective, problem.bindings)
            for name, objective in functions.items()
        },
        preference=[
            (
                partial(_evaluate_objective, functions[curve.name], problem.bindings),
                curves[curve.name],
            )
            for curve in problem.curves
        ],
    )
    samples: list[tuple[dict[str, float], float]] = solver()
    ranked: list[tuple[dict[str, float], float]] = solver.get_top_k_samples(samples, len(samples))
    labels: dict[str, str] = {"rank": "Rank"}
    labels.update(
        {
            f"input:{variable.abbreviation}": variable.abbreviation
            for variable in [*state.decision_variables, *state.static_variables]
        }
    )
    scores = {
        curve.id: preference_score(
            curves[curve.name],
            np.asarray([values[curve.name] for values, _ in ranked]),
        )
        for curve in problem.curves
    }
    for curve in problem.curves:
        labels[f"output:{curve.id}"] = curve.name
        labels[f"preference:{curve.id}"] = f"{curve.name} preference"
    labels["aggregate"] = "Aggregate score"
    rows: list[dict[str, float]] = []
    for position, (values, aggregate) in enumerate(ranked):
        row: dict[str, float] = {"rank": float(position + 1)}
        row.update(
            {
                f"input:{variable.abbreviation}": values[variable.abbreviation]
                for variable in [*state.decision_variables, *state.static_variables]
            }
        )
        for curve in problem.curves:
            row[f"output:{curve.id}"] = values[curve.name]
            row[f"preference:{curve.id}"] = float(scores[curve.id][position])
        row["aggregate"] = aggregate
        rows.append(row)
    return SolverResult(rows, labels, solver.sampled_count, len(samples))
