"""Training-only ranking adapters for the comparative experiments."""

from collections.abc import Hashable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_selection import f_classif, mutual_info_classif

from .datasets import DEFAULT_SEED
from .distributions import VectorInput, _real_vector, _validate_target
from .selector import (
    FeatureMatrix,
    _array_feature_names,
    _validate_matrix,
    rank_features,
)

KL_STRATEGIES = {"kl_equal_width": "equal_width", "kl_quantile": "quantile"}
METHODS = (*KL_STRATEGIES, "mutual_information", "anova_f", "ks")


def ranking_from_scores(
    names: list[Hashable], scores: np.ndarray
) -> pd.DataFrame:
    """Check scores and rank descending, retaining input-order ties."""
    if scores.ndim != 1 or scores.size != len(names):
        raise ValueError("Each feature must have one ranking score")
    if not np.isfinite(scores).all():
        feature = names[int(np.flatnonzero(~np.isfinite(scores))[0])]
        raise ValueError(f"Non-finite ranking score for feature {feature!r}")
    order = np.argsort(-scores, kind="stable")
    return pd.DataFrame(
        {
            "feature": pd.Series([names[i] for i in order], dtype=object),
            "score": scores[order],
            "rank": np.arange(1, len(names) + 1),
        }
    )


def _finite_matrix(X: FeatureMatrix, names: list[Hashable]) -> np.ndarray:
    """Convert finite numerical input for the external estimators."""
    values = np.empty(X.shape, dtype=np.float64)
    is_frame = isinstance(X, pd.DataFrame)
    for i, name in enumerate(names):
        column = X.iloc[:, i] if is_frame else X[:, i]
        try:
            with np.errstate(over="ignore"):
                values[:, i] = _real_vector(column, "feature")
        except (TypeError, ValueError) as error:
            raise type(error)(f"Feature {name!r}: {error}") from error
        if not np.isfinite(values[:, i]).all():
            raise ValueError(f"Feature {name!r} must contain finite values")
    return values


def _anova_scores(values: np.ndarray, class_one: np.ndarray) -> np.ndarray:
    """Handle the infinite F limit for two distinct class constants."""
    if values.shape[0] <= 2:
        raise ValueError("ANOVA requires positive residual degrees of freedom")
    zero, one = values[~class_one], values[class_one]
    perfect = np.all(zero == zero[0], axis=0) & np.all(one == one[0], axis=0)
    scores = np.full(values.shape[1], np.finfo(np.float64).max)
    if (~perfect).any():
        scores[~perfect] = f_classif(values[:, ~perfect], class_one)[0]
    return scores


def rank_method(
    X: FeatureMatrix,
    y: VectorInput,
    method: str,
    *,
    seed: int = DEFAULT_SEED,
    n_bins: int = 20,
    epsilon: float = 1e-8,
) -> pd.DataFrame:
    """Return feature, score and rank columns for a training-only method.

    Non-KL adapters require finite real observations. Globally constant
    features score zero. Continuous MI uses sklearn's three-neighbor
    estimator with a seeded tie perturbation. ANOVA saturates exact perfect
    class separation at the largest finite float. KS ranks by its two-sample
    statistic. Scores are only comparable within each method.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown ranking method {method!r}")
    if method in KL_STRATEGIES:
        return rank_features(
            X, y, n_bins, strategy=KL_STRATEGIES[method], epsilon=epsilon
        )

    _validate_matrix(X)
    is_frame = isinstance(X, pd.DataFrame)
    names = (
        X.columns.to_list() if is_frame else _array_feature_names(X.shape[1])
    )
    class_one = _validate_target(y, X.shape[0], X.index if is_frame else None)
    values = _finite_matrix(X, names)
    active = np.any(values != values[0], axis=0)
    scores = np.zeros(len(names), dtype=np.float64)
    if not active.any():
        return ranking_from_scores(names, scores)

    if method == "mutual_information":
        scores[active] = mutual_info_classif(
            values[:, active],
            class_one,
            discrete_features=False,
            n_neighbors=3,
            random_state=seed,
            n_jobs=1,
        )
    elif method == "anova_f":
        scores[active] = _anova_scores(values[:, active], class_one)
    else:
        zero, one = values[~class_one], values[class_one]
        calculation = "exact" if min(len(zero), len(one)) == 1 else "asymp"
        scores[active] = [
            ks_2samp(zero[:, i], one[:, i], method=calculation).statistic
            for i in np.flatnonzero(active)
        ]

    return ranking_from_scores(names, scores)
