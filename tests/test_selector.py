"""Exercise ranking across data types, synthetic signal, and edge cases."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src import selector as selector_module
from src.datasets import generate_stress_dataset, generate_synthetic_dataset
from src.distributions import estimate_distributions
from src.divergence import symmetric_kl
from src.selector import KLFeatureSelector, rank_features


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


@pytest.fixture
def training_split() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {
            "z_signal": [0, 0, 2, 2],
            "constant": [1] * 4,
            "a_signal": [0, 0, 2, 2],
        },
        index=[9, 2, 4, 7],
    )
    return X, pd.Series([0, 0, 1, 1], index=X.index)


def test_fit_transform_uses_the_same_projection_on_train_and_test(
    training_split,
) -> None:
    X_train, y_train = training_split
    X_test = pd.DataFrame(
        {
            "constant": [2.0, 2.0],
            "a_signal": [4.0, 3.0],
            "z_signal": [np.nan, -1.0],
        },
        index=[61, 32],
    )
    selector = KLFeatureSelector(2, n_bins=2)
    selected_train = selector.fit_transform(X_train, y_train)
    names = ["z_signal", "a_signal"]

    assert selector.selected_features_ == tuple(names)
    assert selector.selected_indices_ == (0, 2)
    assert selector.selected_scores_ == tuple(
        selector.ranking_["score"].head(2)
    )
    assert selector.n_features_in_ == 3
    assert selector.feature_names_in_.equals(X_train.columns)
    assert_frame_equal(selected_train, X_train.loc[:, names])
    assert_frame_equal(selector.transform(X_test), X_test.loc[:, names])


def test_held_out_labels_and_distribution_changes_leave_fit_unchanged(
    training_split,
) -> None:
    X_train, y_train = training_split
    X_test = X_train.set_axis([10, 11, 12, 13]).copy()
    y_test = pd.Series([0, 0, 1, 1], index=X_test.index)
    selector = KLFeatureSelector(1, n_bins=2).fit(X_train, y_train)
    original_ranking = selector.ranking_.copy()
    original_names = selector.selected_features_
    original_test = selector.transform(X_test)

    # Changing these labels destroys the class separation in the held-out data.
    y_test.iloc[1:3] = [1, 0]
    reestimated = rank_features(X_test, y_test, n_bins=2)
    assert reestimated["score"].eq(0.0).all()
    assert_frame_equal(original_test, selector.transform(X_test))
    assert selector.selected_features_ == original_names
    assert_frame_equal(original_ranking, selector.ranking_, check_exact=True)

    X_test.loc[:, "z_signal"] = -1_000_000
    X_test.loc[:, "constant"] = [0, 100, 0, 100]
    assert (
        rank_features(X_test, y_test, n_bins=2).loc[0, "feature"] == "constant"
    )
    assert_frame_equal(selector.transform(X_test), X_test.loc[:, ["z_signal"]])
    assert selector.selected_features_ == original_names
    assert_frame_equal(original_ranking, selector.ranking_, check_exact=True)


def test_only_fit_calls_rank_features(training_split, monkeypatch) -> None:
    X, y = training_split
    calls = []

    def tracked_rank(*args, **kwargs):
        calls.append(args[:2])
        return rank_features(*args, **kwargs)

    monkeypatch.setattr(selector_module, "rank_features", tracked_rank)
    fitted = KLFeatureSelector(2)
    fitted.fit_transform(X, y)
    fitted.transform(X)
    fitted.transform(X.iloc[:0])
    assert len(calls) == 1
    assert calls[0][0] is X and calls[0][1] is y


def test_repeated_fits_are_deterministic_for_numpy(training_split) -> None:
    frame, labels = training_split
    X, y = frame.to_numpy(), labels.to_numpy()
    selector = KLFeatureSelector(np.int64(2), strategy="quantile")
    first = selector.fit_transform(X, y)
    ranking = selector.ranking_.copy()
    indices = selector.selected_indices_
    scores = selector.selected_scores_

    assert selector.fit(X, y) is selector
    assert selector.feature_names_in_ is None
    assert selector.selected_features_ == ("feature_0000", "feature_0002")
    assert selector.selected_indices_ == indices == (0, 2)
    assert selector.selected_scores_ == scores
    assert_frame_equal(selector.ranking_, ranking, check_exact=True)
    np.testing.assert_array_equal(first, X[:, [0, 2]])
    np.testing.assert_array_equal(selector.transform(X[:2]), X[:2, [0, 2]])


def test_fitted_selector_preserves_multi_index_columns(training_split) -> None:
    X, y = training_split
    X.columns = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)])
    selector = KLFeatureSelector(2).fit(X, y)
    result = selector.transform(X.iloc[:, [2, 1, 0]])

    assert selector.selected_features_ == (("a", 1), ("b", 1))
    assert_frame_equal(result, X.iloc[:, [0, 2]])


@pytest.mark.parametrize(
    ("k", "error"),
    [(0, ValueError), (4, ValueError), (True, TypeError), (2.0, TypeError)],
)
def test_fitted_selector_validates_k(training_split, k, error) -> None:
    with pytest.raises(error, match="k must be"):
        KLFeatureSelector(k).fit(*training_split)


def test_transform_requires_a_successful_fit() -> None:
    with pytest.raises(ValueError, match="fitted before transform"):
        KLFeatureSelector(1).transform(np.ones((4, 1)))


def test_transform_reports_incompatible_dataframe_schema(
    training_split,
) -> None:
    X, y = training_split
    fitted = KLFeatureSelector(1).fit(X, y)
    with pytest.raises(ValueError, match="Missing columns.*constant"):
        fitted.transform(X.drop(columns="constant"))
    with pytest.raises(ValueError, match="Unexpected columns.*extra"):
        fitted.transform(X.assign(extra=1))
    with pytest.raises(ValueError, match="names must be unique"):
        fitted.transform(X.set_axis(["a", "a", "b"], axis=1))
    with pytest.raises(TypeError, match="same input type"):
        fitted.transform(X.to_numpy())


def test_transform_reports_incompatible_numpy_schema(training_split) -> None:
    X, y = training_split
    fitted = KLFeatureSelector(1).fit(X.to_numpy(), y.to_numpy())
    with pytest.raises(ValueError, match="must have 3 columns"):
        fitted.transform(np.ones((2, 2)))
    with pytest.raises(ValueError, match="two-dimensional"):
        fitted.transform(np.ones(3))
    with pytest.raises(TypeError, match="same input type"):
        fitted.transform(X)
