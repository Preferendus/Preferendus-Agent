"""Preference-curve values and preset curve generation."""

from __future__ import annotations

from math import exp
from typing import Any, Literal

from pydantic import BaseModel, Field


class CurvePoint(BaseModel):
    """Map an ODESYS/FIVES performance outcome to stakeholder desirability."""

    x: float | None = Field(
        default=None,
        description=(
            "Performance outcome F_i in the objective's measurement unit, such as "
            "cost or delivery time; not the underlying design-decision variable. "
            "Null when the outcome is unknown."
        ),
    )
    y: float | None = Field(
        default=None,
        description=(
            "Stakeholder preference P_k,i for this outcome on a 0-100 scale, "
            "from least to most preferred. A low score alone is not a hard "
            "feasibility violation. Null when the preference is unknown."
        ),
    )


def _curve_point_from_payload(point: Any) -> CurvePoint | None:
    """Convert one raw curve-point mapping, ignoring unsupported shapes."""
    if not isinstance(point, dict) or "x" not in point or "y" not in point:
        return None
    return CurvePoint(x=float(point["x"]), y=float(point["y"]))


PresetCurveType = Literal[
    "linear",
    "beta_pert",
    "parabolic",
    "normal",
    "exponential",
]


def _sample_x_values(lower: float, upper: float, count: int = 300) -> list[float]:
    """Return evenly spaced x-values over the closed interval [lower, upper]."""
    if count < 2:
        return [lower, upper]
    step = (upper - lower) / (count - 1)
    return [lower + index * step for index in range(count)]


def _preset_value(
    curve_type: PresetCurveType,
    x: float,
    lower: float,
    mode: float,
    upper: float,
) -> float:
    """Calculate one preference score for a preset curve."""
    if x < lower or x > upper:
        return 0.0
    if curve_type == "linear":
        if mode <= lower:
            return (100.0 * (upper - x)) / max(upper - lower, 1e-9)
        if mode >= upper:
            return (100.0 * (x - lower)) / max(upper - lower, 1e-9)
        if x <= mode:
            return (100.0 * (x - lower)) / max(mode - lower, 1e-9)
        return (100.0 * (upper - x)) / max(upper - mode, 1e-9)
    if curve_type == "parabolic":
        scale = max(mode - lower, upper - mode, 1e-9)
        return max(0.0, 100.0 * (1.0 - ((x - mode) / scale) ** 2))
    if curve_type == "normal":
        sigma = max((upper - lower) / 6.0, 1e-3)
        return 100.0 * exp(-0.5 * ((x - mode) / sigma) ** 2)
    if curve_type == "exponential":
        curvature = 5.0
        if x <= mode:
            t = (x - lower) / max(mode - lower, 1e-3)
            numerator = 1.0 - exp(-curvature * t)
            denominator = 1.0 - exp(-curvature)
            return 100.0 * (numerator / max(denominator, 1e-9))
        t = (x - mode) / max(upper - mode, 1e-3)
        numerator = exp(-curvature * t) - exp(-curvature)
        denominator = 1.0 - exp(-curvature)
        return 100.0 * (numerator / max(denominator, 1e-9))

    t = (x - lower) / max(upper - lower, 1e-9)
    alpha = 1.0 + (4.0 * (mode - lower)) / max(upper - lower, 1e-9)
    beta = 1.0 + (4.0 * (upper - mode)) / max(upper - lower, 1e-9)
    return max(t, 1e-4) ** (alpha - 1.0) * max(1.0 - t, 1e-4) ** (beta - 1.0)


def _build_ai_curve_points(
    curve_type: PresetCurveType,
    lower: float,
    mode: float,
    upper: float,
    x_values: list[float] | None = None,
) -> list[CurvePoint]:
    """Generate render/calc points for a discrete AI curve family."""
    mode = min(max(mode, lower), upper)
    if x_values is None:
        x_values = _sample_x_values(lower, upper)
    else:
        x_values = sorted({x for x in x_values if lower <= x <= upper})
        if len(x_values) < 2:
            x_values = _sample_x_values(lower, upper)
    values = [_preset_value(curve_type, x, lower, mode, upper) for x in x_values]

    if curve_type == "beta_pert":
        peak = max(values) if values else 0.0
        if peak > 0.0:
            values = [(value / peak) * 100.0 for value in values]

    return [
        CurvePoint(x=float(x), y=max(0.0, min(100.0, float(y))))
        for x, y in zip(x_values, values, strict=True)
    ]
