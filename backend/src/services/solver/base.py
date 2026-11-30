"""Base classes and shared types for optimization solver strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, TypeAlias

from src.domain.optimization_problem import (
    DecisionVariable,
    PreferenceCurve,
    StaticVariable,
)

# Should contain in the first dict the input vars, decision vars and static vars and the output value under the name of the preference curve
ScoredSample: TypeAlias = tuple[dict[str, float], float]


@dataclass
class BaseStrategy(ABC):
    """Reusable strategy contract for optimization solver implementations.

    Subclasses define a ``name`` and implement ``solve``. Instances register
    themselves in the shared name-to-object registry after initialization.
    """

    parameters: dict[str, float]
    dynamic_vars: list[DecisionVariable]
    static_vars: list[StaticVariable]
    preference: list[tuple[Callable[..., float], PreferenceCurve]]

    name: ClassVar[str]
    registry: ClassVar[dict[str, BaseStrategy]] = {}

    def __post_init__(self) -> None:
        """Register this strategy object under its declared name."""
        strategy_name: str = self.name
        if not isinstance(strategy_name, str) or not strategy_name.strip():
            raise ValueError("Solver strategies must define a non-empty name.")

        registered_solver: BaseStrategy | None = BaseStrategy.registry.get(strategy_name)
        if registered_solver is not None and type(registered_solver) is not type(self):
            raise ValueError(f"A solver named {strategy_name!r} is already registered.")
        BaseStrategy.registry[strategy_name] = self

    @abstractmethod
    def solve(
        self,
        parameters: dict[str, Any],
        dynamic_vars: list[DecisionVariable],
        static_vars: list[StaticVariable],
        preference: list[tuple[Callable[..., float], PreferenceCurve]],
    ) -> list[ScoredSample]:
        """Run the strategy and return candidate samples with their scores."""

    def __call__(self) -> list[ScoredSample]:
        """Run the strategy using inputs stored on this instance."""
        return self.solve(
            parameters=self.parameters,
            dynamic_vars=self.dynamic_vars,
            static_vars=self.static_vars,
            preference=self.preference,
        )

    @classmethod
    def get_registered_solver(cls, name: str) -> BaseStrategy:
        """Return the registered strategy object for ``name``."""
        try:
            return BaseStrategy.registry[name]
        except KeyError as exc:
            raise KeyError(f"No solver strategy is registered as {name!r}.") from exc

    @staticmethod
    def get_top_k_samples(
        samples: Iterable[ScoredSample],
        k: int,
    ) -> list[ScoredSample]:
        """Return up to ``k`` samples ranked by descending score."""
        if k < 0:
            raise ValueError("k must be non-negative.")
        return sorted(samples, key=lambda sample: sample[1], reverse=True)[:k]
