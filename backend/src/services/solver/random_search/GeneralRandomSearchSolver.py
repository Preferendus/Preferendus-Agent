"""Uniform random search with population-wide preference aggregation."""

from src.domain.optimization_problem import CurvePoint
import typing
import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import numpy as np

from src.domain.optimization_problem import (
    DecisionVariable,
    PreferenceCurve,
    StaticVariable,
)
from src.services.solver.base import BaseStrategy, ScoredSample
from src.services.solver.random_search.a_fine_aggregator import a_fine_aggregator
from src.services.solver.random_search.preferences import preference_score


def call_with_kwargs(
    func: Callable[..., float], values: Mapping[str, float | np.ndarray]
) -> np.ndarray:
    """Call a performance function with its named inputs from the population."""
    signature: inspect.Signature = inspect.signature(func)
    accepts_all: bool = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    arguments: typing.Mapping[str, float | np.ndarray] | dict[str, float | np.ndarray] = (
        values if accepts_all else {name: values[name] for name in signature.parameters}
    )
    return np.asarray(func(**arguments))


def sample_population(
    parameters: dict[str, float],
    dynamic_vars: list[DecisionVariable],
    static_vars: list[StaticVariable],
) -> dict[str, np.ndarray]:
    """Sample distinct designs, including each decision variable's bounds."""
    n_samples = int(parameters["n_samples"])
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2 to include both bounds.")
    seed: float | None = parameters.get("seed")
    rng = np.random.default_rng(None if seed is None else int(seed))
    population = {}
    for variable in dynamic_vars:
        if variable.minimum is None or variable.maximum is None:
            raise ValueError(f"Input {variable.abbreviation!r} requires bounds.")
        if variable.integer:
            low, high = int(np.ceil(variable.minimum)), int(np.floor(variable.maximum))
            if low > high:
                raise ValueError(f"Input {variable.abbreviation!r} has no whole number within its bounds.")
            population[variable.abbreviation] = rng.integers(low, high + 1, n_samples).astype(float)
        else:
            low, high = variable.minimum, variable.maximum
            population[variable.abbreviation] = rng.uniform(low, high, n_samples)
        population[variable.abbreviation][:2] = [low, high]
    if dynamic_vars:
        designs = np.column_stack([population[var.abbreviation] for var in dynamic_vars])
        _, indices = np.unique(designs, axis=0, return_index=True)
        indices = np.sort(indices)
    else:
        indices = np.array([0])
    population = {name: values[indices] for name, values in population.items()}
    population.update(
        {
            variable.abbreviation: np.full(len(indices), float(variable.value))
            for variable in static_vars
        }
    )
    return population


@dataclass
class RandomSearchSolver(BaseStrategy):
    """Filter uniformly sampled designs and aggregate the retained population once."""

    name: ClassVar[str] = "random_search"
    constraints: list[dict[str, Any]] = field(default_factory=list)
    objective_functions: dict[str, Callable[..., float]] = field(default_factory=dict)
    sampled_count: int = field(default=0, init=False)

    def solve(
        self,
        parameters: dict[str, Any],
        dynamic_vars: list[DecisionVariable],
        static_vars: list[StaticVariable],
        preference: list[tuple[Callable[..., float], PreferenceCurve]],
    ) -> list[ScoredSample]:
        """Return valid, in-range designs satisfying the supplied objective limits."""
        if not preference:
            raise ValueError(
                "At least one performance function and curve are required."
            )

        population: dict[str, np.ndarray] = sample_population(parameters, dynamic_vars, static_vars)
        sample_count: int = len(next(iter(population.values()), np.empty(1)))
        self.sampled_count = sample_count
        functions, curves = self._collect_models(population, preference)
        outputs, valid_samples = self._evaluate_outputs(
            population, functions, sample_count
        )

        valid_samples &= self._constraint_mask(outputs, sample_count)
        valid_samples &= self._curve_domain_mask(outputs, curves, sample_count)
        if not np.any(valid_samples):
            return []

        aggregate_scores = self._aggregate_scores(outputs, curves, valid_samples)
        return self._format_samples(
            population, outputs, valid_samples, aggregate_scores
        )

    def _collect_models(
        self,
        population: dict[str, np.ndarray],
        preference: list[tuple[Callable[..., float], PreferenceCurve]],
    ) -> tuple[dict[str, Callable[..., float]], dict[str, PreferenceCurve]]:
        """Combine supplied functions and validate names linking them to curves."""
        functions: dict[str, Callable[[Any], float]] = dict(self.objective_functions)
        curves: dict[str, PreferenceCurve] = {}
        for function, curve in preference:
            if curve.name is None or curve.name in population or curve.name in curves:
                raise ValueError("Curve names must be unique and distinct from inputs.")
            curves[curve.name] = curve
            functions[curve.name] = function
        return functions, curves

    @staticmethod
    def _evaluate_outputs(
        population: dict[str, np.ndarray],
        functions: dict[str, Callable[..., float]],
        sample_count: int,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Evaluate each function and identify samples with finite real outputs."""
        outputs: dict[str, np.ndarray] = {}
        valid_samples = np.ones(sample_count, dtype=bool)
        for name, function in functions.items():
            with np.errstate(all="ignore"):
                raw: np.ndarray = call_with_kwargs(function, population)
            if np.iscomplexobj(raw):
                raise ValueError(f"Objective {name!r} returned complex values.")
            values: np.ndarray = np.broadcast_to(raw.astype(float), (sample_count,))
            valid_samples &= np.isfinite(values)
            outputs[name] = values
        return outputs, valid_samples

    def _constraint_mask(
        self, outputs: dict[str, np.ndarray], sample_count: int
    ) -> np.ndarray:
        """Identify samples satisfying every validated objective comparison."""
        comparisons = {
            "<=": np.less_equal,
            ">=": np.greater_equal,
            "<": np.less,
            ">": np.greater,
            "==": np.equal,
        }
        required_fields: set[str] = {"objective", "operator", "value"}
        valid_samples: np.ndarray[tuple[int]] = np.ones(sample_count, dtype=bool)
        for constraint in self.constraints:
            if not isinstance(constraint, dict) or not required_fields.issubset(
                constraint
            ):
                raise ValueError(
                    "Each constraint requires objective, operator, and value."
                )
            objective, operator = constraint["objective"], constraint["operator"]
            if not isinstance(objective, str) or objective not in outputs:
                raise ValueError("Constraint references an unknown objective function.")
            if not isinstance(operator, str) or operator not in comparisons:
                raise ValueError("Constraint has an unsupported operator.")
            if isinstance(constraint["value"], bool):
                raise ValueError("Constraint value must be a finite number.")
            limit = float(constraint["value"])
            if not np.isfinite(limit):
                raise ValueError("Constraint value must be a finite number.")
            valid_samples &= comparisons[operator](outputs[objective], limit)
        return valid_samples

    @staticmethod
    def _curve_domain_mask(
        outputs: dict[str, np.ndarray],
        curves: dict[str, PreferenceCurve],
        sample_count: int,
    ) -> np.ndarray:
        """Validate curve points and retain only outcomes within their domains."""
        valid_samples: np.ndarray[tuple[int]] = np.ones(sample_count, dtype=bool)
        for name, curve in curves.items():
            points: list[CurvePoint] | None = curve.curve_points
            if points is None or len(points) < 2:
                raise ValueError(
                    "Preference scoring requires at least two complete points."
                )
            coordinates: np.ndarray = np.asarray(
                [(point.x, point.y) for point in points], dtype=float
            )
            if not np.all(np.isfinite(coordinates)) or np.any(
                np.diff(coordinates[:, 0]) <= 0
            ):
                raise ValueError(
                    "Curve points must be finite and strictly increasing in outcome."
                )
            if np.any((coordinates[:, 1] < 0) | (coordinates[:, 1] > 100)):
                raise ValueError("Preference scores must be between 0 and 100.")
            values: np.ndarray = outputs[name]
            valid_samples &= (values >= coordinates[0, 0]) & (
                values <= coordinates[-1, 0]
            )
        return valid_samples

    @staticmethod
    def _aggregate_scores(
        outputs: dict[str, np.ndarray],
        curves: dict[str, PreferenceCurve],
        valid_samples: np.ndarray,
    ) -> np.ndarray:
        """Score each curve and aggregate the entire retained population once."""
        scores: list[np.ndarray] = [
            preference_score(curve, outputs[name][valid_samples])
            for name, curve in curves.items()
        ]
        weights: np.ndarray = np.asarray([curve.weight for curve in curves.values()], dtype=float)
        with np.errstate(all="ignore"):
            aggregate_scores: np.ndarray = -a_fine_aggregator(weights, scores)
        if not np.all(np.isfinite(aggregate_scores)):
            if np.all(~np.isfinite(aggregate_scores)):
                aggregate_scores = np.full(int(np.count_nonzero(valid_samples)), 50.0)
            else:
                raise ValueError("Aggregation produced invalid scores.")
        return aggregate_scores

    @staticmethod
    def _format_samples(
        population: dict[str, np.ndarray],
        outputs: dict[str, np.ndarray],
        valid_samples: np.ndarray,
        aggregate_scores: np.ndarray,
    ) -> list[ScoredSample]:
        """Pair each retained design's inputs and outputs with its aggregate score."""
        columns: dict[str, Any] = {
            name: values[valid_samples]
            for name, values in {**population, **outputs}.items()
        }
        return [
            (
                {name: float(values[index]) for name, values in columns.items()},
                float(score),
            )
            for index, score in enumerate(aggregate_scores)
        ]
