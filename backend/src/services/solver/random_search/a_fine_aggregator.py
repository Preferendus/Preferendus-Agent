"""A-fine population aggregation shared with the original bridge example."""

import numpy as np


def a_fine_aggregator(
    weights: list[float] | np.ndarray,
    preference_value: list[list[float | int]] | list[np.ndarray] | np.ndarray,
) -> np.ndarray:
    """Aggregate objective scores using the bridge example's affine algorithm."""
    if len(weights) != len(preference_value):
        raise ValueError("The number of weights must equal the number of objectives.")
    if round(sum(weights), 4) != 1:
        raise ValueError("The sum of the weights must equal 1.")
    p_transposed: np.ndarray = np.array(preference_value).transpose()
    m_unique: int = len(np.unique(np.array(weights) * p_transposed, axis=0))
    if m_unique == 1:
        return np.full(len(p_transposed), -50.0, dtype=float)
    std: np.ndarray = np.std(p_transposed, axis=0)
    std[std == 0] = 1e-6
    z = (p_transposed - np.mean(p_transposed, axis=0)) / std
    p_star = np.sum(weights * z, axis=1)
    return -1 * (p_star - min(p_star)) / (max(p_star) - min(p_star)) * 100
