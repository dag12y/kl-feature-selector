"""Rank numerical features by their class-conditional Jeffreys divergence."""

import numpy as np
import pandas as pd

from .distributions import (
    VectorInput,
    _estimate_validated,
    _real_vector,
    _validate_options,
    _validate_target,
)
from .divergence import symmetric_kl


def rank_features(
    X: pd.DataFrame | np.ndarray,
    y: VectorInput,
    n_bins: int = 20,
    *,
    strategy: str = "equal_width",
    epsilon: float = 1e-8,
) -> pd.DataFrame:
    """Return feature names, scores in nats, and one-based ranks.

    Supply training data only. Shared bin edges and scores are estimated
    from every row passed to this function. X must be a numerical DataFrame
    with unique column names or a two-dimensional NumPy array. NumPy columns
    are named feature_0000, feature_0001, and so on. Ties retain input order.

    Labels must be aligned 0/1 values containing both classes. A pandas y
    paired with a DataFrame must have the same row index in the same order.
    Missing or non-finite observations are excluded independently per feature
    with their labels. If either class has no finite observations for a
    feature, the error identifies that feature.
    """
    epsilon = _validate_options(n_bins, strategy, epsilon)
    if not isinstance(X, (pd.DataFrame, np.ndarray)):
        raise TypeError("X must be a pandas DataFrame or NumPy array")
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    n_samples, n_features = X.shape
    if n_features == 0:
        raise ValueError("X must contain at least one feature")

    is_frame = isinstance(X, pd.DataFrame)
    if is_frame:
        if not X.columns.is_unique:
            raise ValueError("X feature names must be unique")
        names = X.columns.to_list()
        index = X.index
    else:
        names = [f"feature_{i:04d}" for i in range(n_features)]
        index = None

    class_one = _validate_target(y, n_samples, index)
    scores = np.empty(n_features, dtype=np.float64)
    for i, name in enumerate(names):
        column = X.iloc[:, i] if is_frame else X[:, i]
        try:
            values = _real_vector(column, "feature")
            p, q = _estimate_validated(
                values, class_one, int(n_bins), strategy, epsilon
            )
            scores[i] = symmetric_kl(p, q)
        except (TypeError, ValueError) as error:
            raise type(error)(f"Feature {name!r}: {error}") from error

    ranking = pd.DataFrame(
        {"feature": pd.Series(names, dtype=object), "score": scores}
    )
    ranking = ranking.sort_values("score", ascending=False, kind="stable")
    ranking = ranking.reset_index(drop=True)
    ranking["rank"] = np.arange(1, n_features + 1)
    return ranking
