"""Preference scoring shared by general random search and the bridge example."""

import numpy as np
from scipy.interpolate import PchipInterpolator  # type: ignore[import-untyped]

from src.domain.optimization_problem import PreferenceCurve


def preference_score(curve: PreferenceCurve, values: float | np.ndarray) -> np.ndarray:
    """Interpolate or extrapolate supplied points and clip preferences to 0-100."""
    if curve.curve_points is None or len(curve.curve_points) < 2:
        raise ValueError("Preference scoring requires at least two complete points.")
    outcomes = [point.x for point in curve.curve_points]
    preferences = [point.y for point in curve.curve_points]
    return np.clip(PchipInterpolator(outcomes, preferences)(values), 0, 100)
