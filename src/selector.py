"""Rank numerical features by their class-conditional Jeffreys divergence."""

from collections.abc import Hashable
from numbers import Integral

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

type FeatureMatrix = pd.DataFrame | np.ndarray


def _validate_matrix(X: FeatureMatrix) -> None:
    if not isinstance(X, (pd.DataFrame, np.ndarray)):
        raise TypeError("X must be a pandas DataFrame or NumPy array")
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    if isinstance(X, pd.DataFrame) and not X.columns.is_unique:
        raise ValueError("X feature names must be unique")


def _array_feature_names(n_features: int) -> list[str]:
    return [f"feature_{i:04d}" for i in range(n_features)]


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
    _validate_matrix(X)
    n_samples, n_features = X.shape

    is_frame = isinstance(X, pd.DataFrame)
    if is_frame:
        names = X.columns.to_list()
        index = X.index
    else:
        names = _array_feature_names(n_features)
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


class KLFeatureSelector:
    """Fit a top-k column projection by ranking training data with KL.

    Fitted attributes include ``ranking_``, ``selected_features_``,
    ``selected_indices_``, ``selected_scores_``, ``n_features_in_``, and
    ``feature_names_in_`` (the fitted column index for DataFrames, otherwise
    None). The selected attributes are ordered by decreasing score and
    indices are zero-based positions in the fitted input.

    Transform uses only the fitted schema and projection. DataFrame columns
    may be reordered but must have the same names. Arrays must have the same
    width and positional column order. Transform preserves row indexes and
    feature values, including missing values, without scoring them.
    """

    def __init__(
        self,
        k: int,
        n_bins: int = 20,
        *,
        strategy: str = "equal_width",
        epsilon: float = 1e-8,
    ) -> None:
        self.k = k
        self.n_bins = n_bins
        self.strategy = strategy
        self.epsilon = epsilon

        self.ranking_: pd.DataFrame
        self.selected_features_: tuple[Hashable, ...]
        self.selected_indices_: tuple[int, ...]
        self.selected_scores_: tuple[float, ...]
        self.n_features_in_: int
        self.feature_names_in_: pd.Index | None

    def fit(self, X: FeatureMatrix, y: VectorInput) -> "KLFeatureSelector":
        """Rank training columns and store a projection onto the top k."""
        _validate_matrix(X)
        if isinstance(self.k, bool) or not isinstance(self.k, Integral):
            raise TypeError("k must be a positive integer")
        if not 1 <= self.k <= X.shape[1]:
            raise ValueError(f"k must be between 1 and {X.shape[1]}")

        ranking = rank_features(
            X, y, self.n_bins, strategy=self.strategy, epsilon=self.epsilon
        )
        selected = ranking.iloc[: self.k]
        names_in = (
            X.columns.copy(deep=True) if isinstance(X, pd.DataFrame) else None
        )
        fitted_columns = (
            names_in
            if names_in is not None
            else pd.Index(_array_feature_names(X.shape[1]))
        )
        positions = fitted_columns.get_indexer(selected["feature"])

        self.ranking_ = ranking
        self.selected_features_ = tuple(selected["feature"])
        self.selected_indices_ = tuple(positions.tolist())
        self.selected_scores_ = tuple(selected["score"])
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = names_in
        return self

    def transform(self, X: FeatureMatrix) -> FeatureMatrix:
        """Project new rows onto the fitted columns without using labels."""
        if not hasattr(self, "n_features_in_"):
            raise ValueError(
                "KLFeatureSelector must be fitted before transform"
            )
        _validate_matrix(X)
        names_in = self.feature_names_in_
        if isinstance(X, pd.DataFrame) != (names_in is not None):
            raise TypeError("X must use the same input type as fit")

        selected = list(self.selected_indices_)
        if names_in is not None:
            positions = X.columns.get_indexer(names_in)
            missing = names_in[positions < 0]
            if len(missing) or X.shape[1] != self.n_features_in_:
                extra = X.columns.difference(names_in, sort=False)
                raise ValueError(
                    f"X columns must match fit. Missing columns "
                    f"{missing.to_list()!r}. Unexpected columns "
                    f"{extra.to_list()!r}."
                )
            return X.iloc[:, positions[selected]]

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} columns as in fit"
            )
        return X[:, selected]

    def fit_transform(self, X: FeatureMatrix, y: VectorInput) -> FeatureMatrix:
        """Fit on training data and return its selected columns."""
        return self.fit(X, y).transform(X)
