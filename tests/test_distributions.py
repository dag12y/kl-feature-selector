"""Check shared histograms, smoothing, and input validation."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import entropy

from src.distributions import estimate_distributions
from src.divergence import symmetric_kl


@pytest.mark.parametrize("strategy", ["equal_width", "quantile"])
def test_random_histograms_match_numpy_and_scipy(strategy: str) -> None:
    rng = np.random.default_rng(42)
    target = np.repeat([0, 1], [503, 157])
    feature = rng.normal(loc=target * 0.5, scale=1.0 + target)
    epsilon = 1e-8
    for n_bins in (5, 20, 100):
        if strategy == "quantile":
            edges = np.quantile(feature, np.linspace(0, 1, n_bins + 1))
        else:
            edges = np.linspace(feature.min(), feature.max(), n_bins + 1)

        reference = []
        for label in (0, 1):
            counts, _ = np.histogram(feature[target == label], bins=edges)
            smoothed = counts / counts.sum() + epsilon
            reference.append(smoothed / smoothed.sum())
        p, q = estimate_distributions(
            feature, target, n_bins, strategy=strategy
        )
        np.testing.assert_allclose([p, q], reference, atol=1e-15, rtol=0)
        a, b = reference
        assert symmetric_kl(p, q) == pytest.approx(
            entropy(a, b) + entropy(b, a), abs=1e-6, rel=0
        )


def test_shared_equal_width_counts_and_probability_smoothing() -> None:
    # Shared edges are [0, 2, 4]. Values on the interior edge go right.
    p, q = estimate_distributions(
        [0, 0.5, 1, 2, 3, 4], [0, 0, 0, 1, 1, 0], n_bins=2, epsilon=0.1
    )

    np.testing.assert_allclose(p, np.array([0.75 + 0.1, 0.25 + 0.1]) / 1.2)
    np.testing.assert_allclose(q, np.array([0.1, 1.0 + 0.1]) / 1.2)


def test_shared_linear_quantile_counts() -> None:
    # The pooled quartile edges are [0, 1.75, 3.5, 5.25, 30].
    feature = [0, 1, 2, 3, 4, 5, 6, 30]
    target = [0, 0, 1, 0, 0, 1, 1, 1]
    p, q = estimate_distributions(feature, target, 4, strategy="quantile")

    np.testing.assert_allclose(
        p, (np.array([0.5, 0.25, 0.25, 0]) + 1e-8) / 1.00000004
    )
    np.testing.assert_allclose(
        q, (np.array([0, 0.25, 0.25, 0.5]) + 1e-8) / 1.00000004
    )


def test_independent_bin_edges_would_hide_disjoint_classes() -> None:
    feature = np.array([0, 1, 2, 3, 100, 101, 102, 103])
    target = np.repeat([0, 1], 4)
    counts_zero, edges_zero = np.histogram(feature[:4], bins=4)
    counts_one, edges_one = np.histogram(feature[4:], bins=4)
    assert not np.array_equal(edges_zero, edges_one)
    assert symmetric_kl(counts_zero / 4, counts_one / 4) == 0.0

    p, q = estimate_distributions(feature, target, 4)
    smoothing = 1e-8
    np.testing.assert_allclose(
        [p, q],
        (np.array([[1, 0, 0, 0], [0, 0, 0, 1]]) + smoothing)
        / (1 + 4 * smoothing),
    )
    assert np.isfinite(symmetric_kl(p, q))
    assert symmetric_kl(p, q) > 30.0


def test_duplicate_quantile_edges_reduce_the_bin_count() -> None:
    p, q = estimate_distributions(
        [0, 0, 0, 0, 1, 1, 2, 2],
        [0, 0, 0, 0, 1, 1, 1, 1],
        n_bins=8,
        strategy="quantile",
        epsilon=0.1,
    )
    np.testing.assert_allclose(p, np.array([1.1, 0.1, 0.1, 0.1]) / 1.4)
    np.testing.assert_allclose(q, np.array([0.1, 0.1, 0.6, 0.6]) / 1.4)


@pytest.mark.parametrize("strategy", ["equal_width", "quantile"])
def test_constant_and_single_bin_distributions(strategy: str) -> None:
    for feature, n_bins in [([7.0] * 4, 20), ([0, 1, 4, 6], 1)]:
        p, q = estimate_distributions(
            feature, [0, 1, 1, 1], n_bins, strategy=strategy
        )
        np.testing.assert_array_equal(p, [1.0])
        np.testing.assert_array_equal(q, [1.0])


@pytest.mark.parametrize("strategy", ["equal_width", "quantile"])
def test_range_spanning_near_float64_limits_is_safe(strategy: str) -> None:
    limit = np.finfo(np.float64).max
    feature = np.array([-limit, limit])
    with np.errstate(over="raise", invalid="raise"):
        p, q = estimate_distributions(feature, [0, 1], 4, strategy=strategy)

    np.testing.assert_allclose(p, (np.array([1, 0, 0, 0]) + 1e-8) / 1.00000004)
    np.testing.assert_allclose(q, (np.array([0, 0, 0, 1]) + 1e-8) / 1.00000004)


def test_class_probabilities_ignore_class_size() -> None:
    feature = np.tile([0.0, 10.0], 51)
    target = np.repeat([0, 1], [100, 2])
    p, q = estimate_distributions(feature, target, 2)

    np.testing.assert_array_equal(p, [0.5, 0.5])
    np.testing.assert_array_equal(q, p)


@pytest.mark.parametrize("strategy", ["equal_width", "quantile"])
def test_omit_nonfinite_feature_values_and_their_labels(strategy: str) -> None:
    feature = pd.Series(
        [0.0, pd.NA, 1.0, np.inf, 3.0, -np.inf, 5.0], dtype="Float64"
    )
    target = pd.Series([0, 1, 0, 0, 1, 1, 1])
    p, q = estimate_distributions(feature, target, 3, strategy=strategy)
    expected_p, expected_q = estimate_distributions(
        [0.0, 1.0, 3.0, 5.0], [0, 0, 1, 1], 3, strategy=strategy
    )
    np.testing.assert_array_equal(p, expected_p)
    np.testing.assert_array_equal(q, expected_q)


def test_nullable_features_and_boolean_targets() -> None:
    values = pd.Series([0, None, 2, 3], dtype="Int64")
    labels = pd.Series([False, False, True, True], dtype="boolean")
    np.testing.assert_array_equal(
        estimate_distributions(values, labels, 2),
        estimate_distributions([0, None, 2, 3], [0, 0, 1, 1], 2),
    )


@pytest.mark.parametrize(
    ("feature", "message"),
    [
        ([None, np.nan, np.inf, -np.inf], "no finite"),
        ([0, 1, np.nan, np.inf], "both classes"),
    ],
)
def test_filtering_must_retain_each_class(feature, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        estimate_distributions(feature, [0, 0, 1, 1])


@pytest.mark.parametrize(
    "epsilon",
    [np.finfo(np.float64).smallest_subnormal, 1e-8, np.finfo(np.float64).max],
)
def test_probabilities_are_finite_positive_and_normalized(
    epsilon: float,
) -> None:
    p, q = estimate_distributions([0, 1, 9, 10], [0, 0, 1, 1], epsilon=epsilon)
    assert p.shape == q.shape == (20,)
    assert p.dtype == q.dtype == np.float64
    assert np.isfinite([p, q]).all()
    assert np.all(np.array([p, q]) > 0)
    np.testing.assert_allclose([p.sum(), q.sum()], 1, atol=1e-15, rtol=0)


@pytest.mark.parametrize(
    ("target", "error", "message"),
    [
        ([0, 1, 2], ValueError, "labels"),
        ([-1, 0, 1], ValueError, "labels"),
        ([0.0, 1.0, 0.5], ValueError, "labels"),
        ([0, 1, np.nan], ValueError, "labels"),
        ([0, 1, np.inf], ValueError, "labels"),
        ([0, 1, pd.NA], ValueError, "labels"),
        ([0, 0, 0], ValueError, "both classes"),
        ([1, 1, 1], ValueError, "both classes"),
        (["0", "1", "0"], TypeError, "target"),
        ([[0], [1], [0]], ValueError, "one-dimensional"),
        ([0, 1], ValueError, "length"),
    ],
)
def test_invalid_targets(target, error, message: str) -> None:
    with pytest.raises(error, match=message):
        estimate_distributions([0.0, 1.0, np.nan], target)


def test_series_indexes_must_align_in_order() -> None:
    with pytest.raises(ValueError, match="index"):
        estimate_distributions(
            pd.Series([0, 1]), pd.Series([0, 1], index=[1, 0])
        )


@pytest.mark.parametrize(
    ("feature", "error", "message"),
    [
        (1, ValueError, "one-dimensional"),
        ([[1], [2]], ValueError, "one-dimensional"),
        (["1", "2"], TypeError, "real numerical"),
        ([1j, 2j], TypeError, "real numerical"),
        ([True, False], TypeError, "real numerical"),
    ],
)
def test_invalid_features(feature, error, message: str) -> None:
    with pytest.raises(error, match=message):
        estimate_distributions(feature, [0, 1])


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"n_bins": 0}, ValueError, "n_bins"),
        ({"n_bins": -3}, ValueError, "n_bins"),
        ({"n_bins": 2.5}, TypeError, "n_bins"),
        ({"n_bins": True}, TypeError, "n_bins"),
        ({"strategy": "adaptive"}, ValueError, "strategy"),
        ({"strategy": ["quantile"]}, ValueError, "strategy"),
        ({"epsilon": 0}, ValueError, "epsilon"),
        ({"epsilon": -1e-8}, ValueError, "epsilon"),
        ({"epsilon": np.nan}, ValueError, "epsilon"),
        ({"epsilon": np.inf}, ValueError, "epsilon"),
        ({"epsilon": 10**400}, ValueError, "epsilon"),
        ({"epsilon": "0.01"}, TypeError, "epsilon"),
        ({"epsilon": True}, TypeError, "epsilon"),
    ],
)
def test_invalid_histogram_options(kwargs, error, message: str) -> None:
    with pytest.raises(error, match=message):
        estimate_distributions([0, 1], [0, 1], **kwargs)
