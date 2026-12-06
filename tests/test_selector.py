"""Exercise ranking across data types, synthetic signal, and edge cases."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.datasets import generate_stress_dataset, generate_synthetic_dataset
from src.distributions import estimate_distributions
from src.divergence import symmetric_kl
from src.selector import rank_features


def test_ranking_is_sorted_and_ties_keep_dataframe_column_order() -> None:
    X = pd.DataFrame(
        {
            "z_signal": [0, 0, 2, 2],
            "constant": [1] * 4,
            "a_signal": [0, 0, 2, 2],
            "control": [0, 2, 0, 2],
        },
        index=[4, 2, 1, 3],
    )
    y = pd.Series([0, 0, 1, 1], index=X.index)
    ranking = rank_features(X, y, n_bins=2)

    assert ranking.columns.to_list() == ["feature", "score", "rank"]
    assert ranking["feature"].to_list() == [
        "z_signal",
        "a_signal",
        "constant",
        "control",
    ]
    assert ranking["rank"].to_list() == [1, 2, 3, 4]
    scores = ranking["score"].to_list()
    assert scores[0] == scores[1] > scores[2] == scores[3] == 0.0
    assert_frame_equal(
        ranking, rank_features(X, y, n_bins=2), check_exact=True
    )


def test_preserve_nonstring_dataframe_feature_labels() -> None:
    columns = pd.Index([4, 1.5, ("family", "feature")], dtype=object)
    X = pd.DataFrame(np.ones((4, 3)), columns=columns)
    result = rank_features(X, [0, 0, 1, 1])

    assert result["feature"].to_list() == list(columns)
    assert type(result.loc[0, "feature"]) is int


@pytest.mark.parametrize("strategy", ["equal_width", "quantile"])
def test_score_matches_each_distribution_and_label_swap(strategy: str) -> None:
    X = pd.DataFrame(
        {"first": [0, 1, 2, np.nan, 4, 11], "second": [np.inf, 1, 2, 3, 4, 5]}
    )
    y = pd.Series([0, 1, 0, 0, 1, 0])
    scores = rank_features(X, y, n_bins=4, strategy=strategy)
    swapped = rank_features(X, 1 - y, n_bins=4, strategy=strategy)
    assert_frame_equal(scores, swapped, check_exact=True)

    expected = {
        name: symmetric_kl(
            *estimate_distributions(X[name], y, 4, strategy=strategy)
        )
        for name in X
    }
    assert scores.set_index("feature")["score"].to_dict() == expected


def test_float32_numpy_columns_use_deterministic_names() -> None:
    X, y = generate_stress_dataset(n_samples=201, n_features=24)
    array = X.to_numpy(copy=True)
    original = array.copy()
    from_array = rank_features(array, y.to_numpy())
    from_frame = rank_features(X, y)

    assert set(from_array["feature"]) == {
        f"feature_{i:04d}" for i in range(24)
    }
    assert_frame_equal(from_array, from_frame, check_exact=True)
    np.testing.assert_array_equal(array, original)
    assert array.dtype == np.float32


@pytest.mark.parametrize("strategy", ["equal_width", "quantile"])
def test_informative_synthetic_features_generally_rank_above_noise(
    strategy: str,
) -> None:
    X, y, metadata = generate_synthetic_dataset()
    # Use a deterministic subset without consulting the omitted observations.
    ranking = rank_features(X.iloc[:8000], y.iloc[:8000], strategy=strategy)
    by_feature = ranking.set_index("feature")["score"]
    informative = metadata["expected_informative"]
    noise = metadata["family"].eq("noise")

    assert np.isfinite(by_feature).all()
    assert by_feature["constant"] == 0.0
    assert informative.loc[ranking["feature"].head(10)].sum() >= 7
    assert by_feature[informative].median() > 4 * by_feature[noise].median()


@pytest.mark.parametrize(
    ("X", "y", "error", "message"),
    [
        ([[0], [1]], [0, 1], TypeError, "DataFrame or NumPy array"),
        (np.array([0, 1]), [0, 1], ValueError, "two-dimensional"),
        (np.zeros((2, 1, 1)), [0, 1], ValueError, "two-dimensional"),
        (np.zeros((2, 0)), [0, 1], ValueError, "at least one feature"),
        (
            pd.DataFrame([[0, 0], [1, 1]], columns=["a", "a"]),
            [0, 1],
            ValueError,
            "unique",
        ),
        (np.zeros((2, 1)), [[0], [1]], ValueError, "one-dimensional"),
        (np.zeros((2, 1)), [0, 1, 1], ValueError, "length"),
        (np.zeros((2, 1)), [0, 2], ValueError, "labels"),
        (np.zeros((2, 1)), [0, 0], ValueError, "both classes"),
        (
            pd.DataFrame({"a": [0, 1]}),
            pd.Series([1, 0], index=[1, 0]),
            ValueError,
            "index",
        ),
    ],
)
def test_invalid_ranking_inputs(X, y, error, message: str) -> None:
    with pytest.raises(error, match=message):
        rank_features(X, y)


@pytest.mark.parametrize(
    ("bad_column", "error", "message"),
    [
        ([0, np.nan], ValueError, "both classes"),
        ([np.nan, np.inf], ValueError, "no finite"),
        (["0", "1"], TypeError, "real numerical"),
    ],
)
def test_errors_name_the_affected_feature(
    bad_column, error, message: str
) -> None:
    X = pd.DataFrame({"valid": [0, 1], "problem": bad_column})
    with pytest.raises(error, match=f"Feature 'problem'.*{message}"):
        rank_features(X, [0, 1])
