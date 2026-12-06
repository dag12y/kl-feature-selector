"""Estimate binary class distributions on shared empirical histogram bins."""

from numbers import Integral, Real

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

type VectorInput = ArrayLike | pd.Series | pd.Index

_STRATEGIES = ("equal_width", "quantile")
_REAL_OBJECT_KINDS = ("integer", "floating", "mixed-integer-float", "empty")


def _validate_options(n_bins: int, strategy: str, epsilon: float) -> float:
    """Validate histogram options and return epsilon as a float64 scalar."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral):
        raise TypeError("n_bins must be a positive integer")
    if n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if not isinstance(strategy, str) or strategy not in _STRATEGIES:
        raise ValueError("strategy must be 'equal_width' or 'quantile'")
    if isinstance(epsilon, bool) or not isinstance(epsilon, Real):
        raise TypeError("epsilon must be a finite, positive real number")
    try:
        smoothing = float(epsilon)
    except OverflowError:
        raise ValueError("epsilon must be finite in float64") from None
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("epsilon must be finite and positive in float64")
    return smoothing


def _real_vector(
    values: VectorInput, name: str, *, allow_bool: bool = False
) -> np.ndarray:
    """Validate a vector's shape and resolve nullable numerical inputs."""
    vector = np.asarray(values)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if vector.dtype.kind == "O":
        inferred = pd.api.types.infer_dtype(vector, skipna=True)
        allowed_object_kinds = _REAL_OBJECT_KINDS
        if allow_bool:
            allowed_object_kinds += ("boolean",)
        if inferred in allowed_object_kinds:
            vector = pd.to_numeric(vector)
    kinds = "biuf" if allow_bool else "iuf"
    if vector.dtype.kind not in kinds:
        raise TypeError(f"{name} must contain real numerical values")
    return vector


def _validate_target(
    target: VectorInput, n_samples: int, index: pd.Index | None = None
) -> NDArray[np.bool_]:
    """Check label validity and row alignment, then return the class-1 mask."""
    labels = _real_vector(target, "target", allow_bool=True)
    if labels.size != n_samples:
        raise ValueError("target length must match the number of observations")
    if isinstance(target, pd.Series) and index is not None:
        if not target.index.equals(index):
            raise ValueError(
                "target index must match the feature index in order"
            )

    class_zero = labels == 0
    class_one = labels == 1
    if not np.all(class_zero | class_one):
        raise ValueError("target labels must be 0 or 1 without missing values")
    if not class_zero.any() or not class_one.any():
        raise ValueError("target must contain both classes, 0 and 1")
    return class_one


def _wide_range_quantiles(
    values: np.ndarray, fractions: NDArray[np.float64]
) -> np.ndarray:
    """Interpolate quantiles when adjacent values can overflow a difference."""
    positions = fractions * (values.size - 1)
    left = np.floor(positions).astype(np.intp)
    right = np.ceil(positions).astype(np.intp)
    ordered = np.partition(values, np.concatenate((left, right)))
    lower, upper = ordered[left], ordered[right]
    weights = positions - left

    with np.errstate(over="ignore"):
        spans = upper - lower
    safe = np.isfinite(spans)
    edges = np.empty_like(lower)
    edges[safe] = lower[safe] + weights[safe] * spans[safe]
    # An overflowing span has endpoints of opposite signs. Their weighted
    # sum stays finite even when their difference exceeds the dtype's range.
    wide = ~safe
    weights_wide = weights[wide]
    edges[wide] = (1.0 - weights_wide) * lower[wide] + weights_wide * upper[
        wide
    ]
    return edges


def _shared_edges(
    values: np.ndarray, n_bins: int, strategy: str
) -> np.ndarray:
    """Return increasing edges from the pooled, finite observations."""
    lower, upper = values.min(), values.max()
    if lower == upper:
        return np.asarray([lower])

    with np.errstate(over="ignore"):
        wide_range = not np.isfinite(upper - lower)
    if strategy == "equal_width" and not wide_range:
        edges = np.linspace(lower, upper, n_bins + 1)
    else:
        fractions = np.linspace(0.0, 1.0, n_bins + 1)
        if strategy == "equal_width":
            edges = (1.0 - fractions) * lower + fractions * upper
        elif wide_range:
            edges = _wide_range_quantiles(values, fractions)
        else:
            edges = np.quantile(values, fractions, method="linear")
    return np.unique(edges)


def _smoothed_probabilities(
    counts: NDArray[np.intp], epsilon: float
) -> NDArray[np.float64]:
    """Smooth and renormalize the empirical probabilities for each class."""
    probabilities = counts.astype(np.float64)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    if epsilon > 1.0:
        # Divide numerator and denominator by epsilon before summing.
        probabilities /= epsilon
        probabilities += 1.0
    else:
        probabilities += epsilon
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def _estimate_validated(
    feature: np.ndarray,
    class_one: NDArray[np.bool_],
    n_bins: int,
    strategy: str,
    epsilon: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate distributions from a numerical feature and validated labels."""
    finite = np.isfinite(feature)
    if not finite.all():
        feature = feature[finite]
        if not feature.size:
            raise ValueError("no finite feature observations remain")
        class_one = class_one[finite]
        if not class_one.any() or class_one.all():
            raise ValueError(
                "both classes must have finite feature observations"
            )

    # Widen one column at a time. Extended precision preserves more distinct
    # 64-bit integer values when the platform provides it.
    dtype = np.float64
    if feature.dtype.kind in "iu" and feature.dtype.itemsize >= 8:
        dtype = np.longdouble
    values = feature.astype(np.result_type(feature.dtype, dtype), copy=False)
    edges = _shared_edges(values, n_bins, strategy)
    effective_bins = edges.size - 1
    if effective_bins <= 1:
        return np.ones(1), np.ones(1)

    # Interior edges belong to the bin on their right. The maximum belongs
    # to the last bin. Offset class 1 to count both histograms in one pass.
    bin_ids = np.searchsorted(edges[1:-1], values, side="right")
    bin_ids[class_one] += effective_bins
    counts = np.bincount(bin_ids, minlength=2 * effective_bins).reshape(2, -1)
    p, q = _smoothed_probabilities(counts, epsilon)
    return p, q


def estimate_distributions(
    feature: VectorInput,
    target: VectorInput,
    n_bins: int = 20,
    *,
    strategy: str = "equal_width",
    epsilon: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return shared-bin probabilities for class 0 (P) and class 1 (Q).

    Accept aligned, one-dimensional inputs with a real numerical feature
    and binary 0/1 labels. Two Series must have matching indexes in order.
    Both labels must be present, even before filtering. Drop missing or
    non-finite feature values with their labels and raise a ValueError if
    either class has no finite values left. Missing labels are invalid.

    Use equal-width or linear quantile edges from the pooled finite values.
    Repeated edges reduce the effective bin count. Constant features yield
    one bin with probability 1 in each class. Normalize each class's counts,
    add positive finite epsilon to each bin, and renormalize in float64.
    """
    epsilon = _validate_options(n_bins, strategy, epsilon)
    values = _real_vector(feature, "feature")
    index = feature.index if isinstance(feature, pd.Series) else None
    class_one = _validate_target(target, values.size, index)
    return _estimate_validated(
        values, class_one, int(n_bins), strategy, epsilon
    )
