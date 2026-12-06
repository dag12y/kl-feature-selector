"""Verify the Jeffreys expression against analytical and SciPy references."""

import numpy as np
import pytest
from scipy.stats import entropy

from src.datasets import DEFAULT_SEED
from src.divergence import symmetric_kl


def test_identical_distributions_are_exactly_zero() -> None:
    assert symmetric_kl([1], [1]) == 0.0
    p = np.array([0.2, 0.3, 0.5])
    assert symmetric_kl(p, p.copy()) == 0.0


def test_analytical_jeffreys_divergence_in_nats() -> None:
    score = symmetric_kl([0.5, 0.5], [0.75, 0.25])
    assert isinstance(score, float)
    assert score == pytest.approx(0.25 * np.log(3.0), abs=1e-15, rel=0)


def test_symmetry_and_finiteness_at_smallest_positive_probability() -> None:
    tiny = np.finfo(np.float64).smallest_subnormal
    p, q = [1.0, tiny], [tiny, 1.0]
    score = symmetric_kl(p, q)

    assert np.isfinite(score)
    assert score > 0.0
    assert score == symmetric_kl(q, p)
    assert score == pytest.approx(-2 * np.log(tiny), abs=1e-12, rel=0)


def test_random_distributions_match_scipy() -> None:
    rng = np.random.default_rng(DEFAULT_SEED)
    for size in (1, 2, 5, 20, 100):
        for concentration in (0.1, 1.0, 10.0):
            for p, q in rng.dirichlet(
                np.full(size, concentration), size=(8, 2)
            ):
                reference = entropy(p, q) + entropy(q, p)
                score = symmetric_kl(p, q)
                assert score >= 0.0
                assert score == pytest.approx(reference, abs=1e-6, rel=0)
                assert score == pytest.approx(
                    symmetric_kl(q, p), abs=1e-12, rel=0
                )


def test_float32_distributions_allow_storage_roundoff() -> None:
    p = np.array([0.6, 0.4], dtype=np.float32)
    q = np.array([0.2, 0.8], dtype=np.float32)
    assert symmetric_kl(p, q) == pytest.approx(
        entropy(p, q) + entropy(q, p), abs=1e-6, rel=0
    )


@pytest.mark.parametrize(
    ("p", "q", "error", "message"),
    [
        ([1], [0.5, 0.5], ValueError, "matching shapes"),
        ([], [], ValueError, "non-empty"),
        (1.0, [1], ValueError, "one-dimensional"),
        ([[0.5, 0.5]], [[0.5, 0.5]], ValueError, "one-dimensional"),
        ([0, 1], [0.5, 0.5], ValueError, "strictly positive"),
        ([-0.1, 0.9, 0.2], [0.2, 0.3, 0.5], ValueError, "strictly positive"),
        ([0.5, 0.5], [np.nan, 0.5], ValueError, "finite"),
        ([0.5, np.inf], [0.5, 0.5], ValueError, "finite"),
        ([0.5, 0.5], [0.1, 0.8], ValueError, "sum to one"),
        ([0.5, 0.500001], [0.5, 0.5], ValueError, "sum to one"),
        ([1.00000001], [1.0], ValueError, "at most one"),
        (["0.2", "0.8"], [0.5, 0.5], TypeError, "real numerical"),
        ([0.5j, 0.5j], [0.5, 0.5], TypeError, "real numerical"),
    ],
)
def test_reject_invalid_distributions(p, q, error, message: str) -> None:
    with pytest.raises(error, match=message):
        symmetric_kl(p, q)
