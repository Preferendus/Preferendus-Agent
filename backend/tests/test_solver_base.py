"""Tests for the shared solver strategy contract."""

from typing import Any, Callable

import numpy as np
import pytest

from src.domain.optimization_problem import (
    CurvePoint,
    DecisionVariable,
    PreferenceCurve,
    StaticVariable,
)
from src.services.agents.solver_agent import SolverAgentTool
from src.services.solver.base import BaseStrategy, ScoredSample
from src.services.solver.random_search.a_fine_aggregator import a_fine_aggregator
from src.services.solver.random_search.GeneralRandomSearchSolver import (
    RandomSearchSolver,
    call_with_kwargs,
    sample_population,
)
from src.services.solver.random_search.preferences import preference_score


class SampleStrategy(BaseStrategy):
    """Minimal strategy used to verify the base class behavior."""

    name = "test_strategy_base"

    def solve(
        self,
        parameters: dict[str, float],
        dynamic_vars: list[DecisionVariable],
        static_vars: list[StaticVariable],
        preference: list[tuple[Callable[..., float], PreferenceCurve]],
    ) -> list[ScoredSample]:
        """Return a sample reflecting inputs forwarded by the base class."""
        return [
            (
                {
                    "parameter_count": float(len(parameters)),
                    "dynamic_count": float(len(dynamic_vars)),
                    "static_count": float(len(static_vars)),
                    "preference_count": float(len(preference)),
                },
                1.0,
            )
        ]


def test_combined_best_rows_attach_a_fine_scores_before_sorting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each aggregate percentage stays attached to its input candidate row."""
    candidate_rows = [
        {"rank": 1.0, "preference:capacity": 10.0, "preference:cost": 90.0},
        {"rank": 2.0, "preference:capacity": 20.0, "preference:cost": 80.0},
        {"rank": 3.0, "preference:capacity": 30.0, "preference:cost": 70.0},
    ]
    best_per_objective = {
        "Capacity": candidate_rows[1],
        "Cost": candidate_rows[2],
    }
    received_preferences: list[list[list[float]]] = []

    def aggregate(weights: list[float], values: list[list[float]]) -> np.ndarray:
        received_preferences.append(values)
        return np.asarray([-10.0, -20.0, -30.0])

    monkeypatch.setattr(
        "src.services.agents.solver_agent.a_fine_aggregator", aggregate
    )
    ranked = SolverAgentTool._rank_combined_best_rows(
        [candidate_rows[0]],
        best_per_objective,
        {"preference:capacity": 0.5, "preference:cost": 0.5},
    )

    assert received_preferences == [
        [[10.0, 20.0, 30.0], [90.0, 80.0, 70.0]]
    ]
    assert [row["rank"] for row in ranked] == [1, 2, 3]
    assert [row["aggregate"] for row in ranked] == [30.0, 20.0, 10.0]
    assert ranked[0]["selected_for_objectives"] == ["Cost"]
    assert ranked[1]["selected_for_objectives"] == ["Capacity"]
    assert ranked[0]["preference:capacity"] == 30.0
    assert ranked[0]["preference:cost"] == 70.0


def test_strategy_registers_and_calls_with_stored_inputs() -> None:
    """Concrete strategies register by name and receive constructor inputs."""
    strategy = SampleStrategy(
        parameters={"seed": 3.0},
        dynamic_vars=[],
        static_vars=[],
        preference=[],
    )

    assert BaseStrategy.get_registered_solver("test_strategy_base") is strategy
    assert strategy() == [
        (
            {
                "parameter_count": 1.0,
                "dynamic_count": 0.0,
                "static_count": 0.0,
                "preference_count": 0.0,
            },
            1.0,
        )
    ]


def test_get_top_k_samples_ranks_by_descending_score() -> None:
    """Top-k selection returns the requested highest-scoring samples."""
    samples: list[ScoredSample] = [
        ({"x": 1.0}, 0.2),
        ({"x": 2.0}, 0.9),
        ({"x": 3.0}, 0.5),
    ]

    assert BaseStrategy.get_top_k_samples(samples, 2) == [
        ({"x": 2.0}, 0.9),
        ({"x": 3.0}, 0.5),
    ]


def test_population_includes_bounds_and_unique_seeded_designs() -> None:
    """Include bounds for each input and filter duplicates before evaluation."""
    variables = [
        DecisionVariable(name="Vessels", abbreviation="N", minimum=1, maximum=8, integer=True),
        DecisionVariable(name="Yard", abbreviation="Y", minimum=1, maximum=2, integer=True),
    ]
    parameters: dict[str, float] = {"n_samples": 100, "seed": 42}
    population = sample_population(parameters, variables, [])
    repeated = sample_population(parameters, variables, [])
    designs = list(zip(population["N"], population["Y"], strict=True))

    assert len(designs) == len(set(designs))
    assert (1, 1) in designs and (8, 2) in designs
    assert designs == list(zip(repeated["N"], repeated["Y"], strict=True))


def test_population_includes_continuous_and_integer_feasible_bounds() -> None:
    """Use exact real bounds and the nearest feasible integers for integer inputs."""
    variables = [
        DecisionVariable(name="Width", abbreviation="W", minimum=1.2, maximum=7.8, integer=True),
        DecisionVariable(name="Length", abbreviation="L", minimum=0.25, maximum=2.5),
    ]
    population = sample_population({"n_samples": 2, "seed": 5}, variables, [])
    np.testing.assert_array_equal(population["W"], [2, 7])
    np.testing.assert_array_equal(population["L"], [0.25, 2.5])


def test_random_search_scores_distinct_feasible_designs() -> None:
    """Remove duplicates before evaluation and still enforce constraints on bounds."""
    evaluated = []

    def performance(level: Any) -> Any:
        evaluated.extend(level.tolist())
        return level

    variable = DecisionVariable(
        name="Level", abbreviation="level", minimum=1, maximum=3, integer=True
    )
    curve = PreferenceCurve(
        name="Capacity", weight=1,
        curve_points=[CurvePoint(x=1, y=0), CurvePoint(x=3, y=100)],
    )
    solver = RandomSearchSolver(
        {"n_samples": 100, "seed": 5}, [variable], [], [(performance, curve)],
        constraints=[{"objective": "Capacity", "operator": "<=", "value": 2}],
    )
    samples = solver()

    assert len(evaluated) == len(set(evaluated)) == solver.sampled_count == 3
    assert set(evaluated) == {1, 2, 3}
    assert {values["level"] for values, _ in samples} == {1, 2}


def test_random_search_solver_uses_the_bridge_sampling_and_scoring_method() -> None:
    """General search preserves sampling and scores only in-range outcomes."""
    def performance(DEM, CLR):
        return DEM * CLR

    dynamic = [DecisionVariable(name="Clearance", abbreviation="CLR", minimum=1, maximum=3)]
    static = [StaticVariable(name="Demand", abbreviation="DEM", value=2)]
    curve = PreferenceCurve(
        id="throughput", name="Throughput", weight=1,
        curve_points=[CurvePoint(x=2, y=0), CurvePoint(x=4, y=100)],
    )
    parameters: dict[str, float] = {"n_samples": 20, "seed": 5}
    solver = RandomSearchSolver(parameters, dynamic, static, [(performance, curve)])
    population = sample_population(parameters, dynamic, static)
    outputs = call_with_kwargs(performance, population)
    valid = outputs <= 4
    expected = -a_fine_aggregator(np.asarray([1.0]), [preference_score(curve, outputs[valid])])
    samples = solver()

    assert RandomSearchSolver.name == "random_search"
    assert BaseStrategy.get_registered_solver("random_search") is solver
    assert len(samples) == int(np.count_nonzero(valid))
    assert samples == solver.solve(parameters, dynamic, static, [(performance, curve)])
    expected_population = np.random.default_rng(5).uniform(1, 3, 20)
    expected_population[:2] = [1, 3]
    np.testing.assert_allclose(population["CLR"], expected_population)
    np.testing.assert_allclose([sample[1] for sample in samples], expected)
    assert all(values["Throughput"] <= 4 for values, _ in samples)
    for index, (values, _) in enumerate(samples):
        assert values == {
            "CLR": population["CLR"][valid][index], "DEM": 2.0,
            "Throughput": outputs[valid][index],
        }


def test_random_search_aggregates_all_objectives_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All objective scores for every sampled design enter one aggregation call."""
    def capacity(level):
        return level

    def expense(level):
        return level ** 2

    curves = [
        PreferenceCurve(
            id="capacity", name="Capacity", weight=0.4,
            curve_points=[CurvePoint(x=1, y=0), CurvePoint(x=3, y=100)],
        ),
        PreferenceCurve(
            id="expense", name="Expense", weight=0.6,
            curve_points=[CurvePoint(x=1, y=100), CurvePoint(x=9, y=0)],
        ),
    ]
    calls = []

    def aggregate(weights, scores):
        calls.append((weights, np.asarray(scores)))
        return a_fine_aggregator(weights, scores)

    monkeypatch.setattr(
        "src.services.solver.random_search.GeneralRandomSearchSolver.a_fine_aggregator", aggregate
    )
    solver = RandomSearchSolver(
        {"n_samples": 20, "seed": 5},
        [DecisionVariable(name="Control level", abbreviation="level", minimum=1, maximum=3)],
        [], [(capacity, curves[0]), (expense, curves[1])],
    )
    samples = solver()

    assert len(samples) == 20
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], [0.4, 0.6])
    assert calls[0][1].shape == (2, 20)
    np.testing.assert_allclose(
        calls[0][1][0], [50 * (values["Capacity"] - 1) for values, _ in samples]
    )
    np.testing.assert_allclose(
        calls[0][1][1], [12.5 * (9 - values["Expense"]) for values, _ in samples]
    )


def test_random_search_filters_before_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nonfinite outputs, curve domains, and limits filter one seeded population."""
    def performance(level: np.ndarray) -> Any:
        return np.where(level < 1.5, np.nan, level)

    curve = PreferenceCurve(
        name="Capacity", weight=1,
        curve_points=[CurvePoint(x=1, y=0), CurvePoint(x=2.5, y=100)],
    )
    calls = []

    def aggregate(weights, scores):
        calls.append(np.asarray(scores))
        return a_fine_aggregator(weights, scores)

    monkeypatch.setattr(
        "src.services.solver.random_search.GeneralRandomSearchSolver.a_fine_aggregator", aggregate
    )
    solver = RandomSearchSolver(
        {"n_samples": 100, "seed": 5},
        [DecisionVariable(name="Control", abbreviation="level", minimum=1, maximum=3)],
        [], [(performance, curve)],
        constraints=[{"objective": "Capacity", "operator": "<=", "value": 2}],
    )
    samples = solver()
    population = np.random.default_rng(5).uniform(1, 3, 100)
    retained = population[(population >= 1.5) & (population <= 2)]
    np.testing.assert_array_equal([values["level"] for values, _ in samples], retained)
    assert len(calls) == 1
    assert calls[0].shape == (1, len(retained))
    solver.constraints[0]["value"] = 0
    assert solver() == []
    assert len(calls) == 1


@pytest.mark.parametrize("operator", ["<=", ">=", "<", ">", "=="])
def test_random_search_constraint_operators(operator: str) -> None:
    """Each comparison filters exactly the corresponding seeded designs."""
    def performance(level):
        return level

    population = np.random.default_rng(5).uniform(1, 3, 20)
    population[:2] = [1, 3]
    limit = float(population[2])
    comparisons = {
        "<=": np.less_equal, ">=": np.greater_equal,
        "<": np.less, ">": np.greater, "==": np.equal,
    }
    curve = PreferenceCurve(
        name="Capacity", weight=1,
        curve_points=[CurvePoint(x=1, y=0), CurvePoint(x=3, y=100)],
    )
    solver = RandomSearchSolver(
        {"n_samples": 20, "seed": 5},
        [DecisionVariable(name="Control", abbreviation="level", minimum=1, maximum=3)],
        [], [(performance, curve)],
        constraints=[{"objective": "Capacity", "operator": operator, "value": limit}],
    )
    samples = solver()

    np.testing.assert_array_equal(
        [values["level"] for values, _ in samples],
        population[comparisons[operator](population, limit)],
    )
