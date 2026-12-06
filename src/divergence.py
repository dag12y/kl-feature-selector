"""Numerical divergence between discrete probability distributions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

_NORMALIZATION_ATOL = 1e-7


def _probability_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Validate and represent a probability vector in float64."""
    probabilities = np.asarray(values)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")
    if probabilities.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numerical probabilities")
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{name} must contain only finite probabilities")
    if np.any(probabilities > 1.0):
        raise ValueError(f"{name} probabilities must be at most one")
    if probabilities.dtype != np.float64:
        with np.errstate(over="ignore", under="ignore"):
            probabilities = probabilities.astype(np.float64, copy=False)
    if np.any(probabilities <= 0.0):
        raise ValueError(f"{name} must be strictly positive in float64")
    if abs(probabilities.sum() - 1.0) > _NORMALIZATION_ATOL:
        raise ValueError(f"{name} probabilities must sum to one")
    return probabilities


def symmetric_kl(p: ArrayLike, q: ArrayLike) -> float:
    """Return the Jeffreys divergence, KL(P || Q) + KL(Q || P), in nats.

    Inputs must be equal-length, non-empty, one-dimensional probability
    vectors with finite, strictly positive values. The sum of each vector
    must be within 1e-7 of one to allow for floating-point storage. Inputs
    are evaluated in float64 without normalization or smoothing.
    """
    p_values = _probability_vector(p, "p")
    q_values = _probability_vector(q, "q")
    if p_values.shape != q_values.shape:
        raise ValueError("p and q must have matching shapes")
    log_difference = np.log(p_values) - np.log(q_values)
    return float(np.sum((p_values - q_values) * log_difference))
