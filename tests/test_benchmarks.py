"""Test M4 ranking adapters, split isolation, and result aggregation."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.stats import ks_2samp

from scripts import benchmark_m4
from scripts.benchmark_m4 import (
    METRICS,
    Split,
    aggregate_runs,
    benchmark_split,
    jaccard,
    spearman,
    splits,
)
from scripts.sensitivity_m4 import _controlled_examples, _diagnostic_ranking
from src.benchmarks import (
    KL_STRATEGIES,
    METHODS,
    rank_method,
    ranking_from_scores,
)
from src.selector import rank_features


@pytest.fixture
def features() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {
            "separated": [0, 1, 2, 3, 5, 6, 7, 8],
            "constant": 2.0,
            "mixed": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    return X, pd.Series([0, 0, 0, 0, 1, 1, 1, 1], index=X.index)


@pytest.mark.parametrize("method", METHODS)
def test_adapters_preserve_names_rank_finite_scores_and_zero_constants(
    features, method: str
) -> None:
    X, y = features
    ranking = rank_method(X, y, method, seed=42)
    assert ranking.columns.to_list() == ["feature", "score", "rank"]
    assert set(ranking["feature"]) == set(X.columns)
    assert ranking["rank"].to_list() == [1, 2, 3]
    assert ranking["score"].is_monotonic_decreasing
    assert np.isfinite(ranking["score"]).all()
    assert ranking.set_index("feature").loc["constant", "score"] == 0.0
    assert_frame_equal(
        ranking, rank_method(X, y, method, seed=42), check_exact=True
    )


@pytest.mark.parametrize("method", METHODS)
def test_adapters_retain_input_order_for_ties(method: str) -> None:
    X = pd.DataFrame({"z": [0.0] * 4, "a": [1.0] * 4})
    assert rank_method(X, [0, 1, 0, 1], method)["feature"].to_list() == [
        "z",
        "a",
    ]


@pytest.mark.parametrize("method", tuple(KL_STRATEGIES))
def test_kl_adapters_match_core(features, method: str) -> None:
    X, y = features
    expected = rank_features(
        X, y, 5, strategy=KL_STRATEGIES[method], epsilon=1e-4
    )
    assert_frame_equal(
        rank_method(X, y, method, n_bins=5, epsilon=1e-4), expected
    )


def test_ks_ranks_by_statistic_and_anova_preserves_perfect_separation(
    features,
) -> None:
    X, y = features
    scores = rank_method(X, y, "ks").set_index("feature")["score"]
    reference = ks_2samp(
        X.loc[y.eq(0), "separated"], X.loc[y.eq(1), "separated"]
    )
    assert scores["separated"] == reference.statistic == 1.0
    assert scores["separated"] != reference.pvalue

    X["perfect"] = y
    ranking = rank_method(X, y, "anova_f")
    assert ranking.loc[0, "feature"] == "perfect"
    assert np.isfinite(ranking["score"]).all()


def test_invalid_external_inputs_show_affected_feature(features) -> None:
    X, y = features
    with pytest.raises(ValueError, match="Unknown ranking method"):
        rank_method(X, y, "unknown")
    with pytest.raises(ValueError, match="index"):
        rank_method(X, y.iloc[::-1], "ks")
    X["mixed"] = X["mixed"].astype(float)
    X.loc[0, "mixed"] = np.inf
    with pytest.raises(ValueError, match="mixed.*finite"):
        rank_method(X, y, "anova_f")
    with pytest.raises(ValueError, match="broken"):
        ranking_from_scores(["broken"], np.array([np.nan]))


def test_spearman_aligns_features_and_accounts_for_ties() -> None:
    left = ranking_from_scores(["a", "b", "c"], np.array([1.0, 1.0, 0.0]))
    right = ranking_from_scores(["b", "c", "a"], np.array([1.0, 0.0, 1.0]))
    assert spearman(left, right) == pytest.approx(1.0)
    assert jaccard(left, right, 1) == 0.0
    assert jaccard(left, right, 2) == 1.0


def test_splits_are_reproducible_disjoint_and_stratified() -> None:
    original, repeated = list(splits()), list(splits())
    assert len(original) == len(repeated) == 10
    for a, b in zip(original, repeated, strict=True):
        assert a.dataset == b.dataset and a.seed == b.seed
        assert a.X_train.index.equals(b.X_train.index)
        assert a.X_test.index.equals(b.X_test.index)
        assert not a.X_train.index.intersection(a.X_test.index).size
        assert a.X_train.index.equals(a.y_train.index)
        assert a.X_test.index.equals(a.y_test.index)
        assert a.y_train.mean() == pytest.approx(a.y_test.mean(), abs=0.01)


def test_aggregate_random_draws_before_measuring_split_variability() -> None:
    rows = []
    for seed, draw, score in ((42, 1, 0.25), (42, 2, 0.75), (43, 1, 1.0)):
        rows.append(
            {
                "dataset": "synthetic",
                "seed": seed,
                "draw": draw,
                "method": "random",
                "k": 3,
                **dict.fromkeys(METRICS, score),
            }
        )
    by_split, aggregate = aggregate_runs(pd.DataFrame(rows))
    assert by_split["f1"].to_list() == [0.5, 1.0]
    assert aggregate.loc[0, "f1_mean"] == 0.75
    assert aggregate.loc[0, "f1_std"] == pytest.approx(
        np.std([0.5, 1.0], ddof=1)
    )
    assert aggregate.loc[0, "n_splits"] == 2


def test_held_out_changes_do_not_enter_ranking_or_model_fit(
    features, monkeypatch
) -> None:
    X, y = features
    X_test = X.set_axis(range(20, 28))
    y_test = y.set_axis(X_test.index)
    fitted = []
    calls = []

    def track_rank(values, labels, *args, **kwargs):
        calls.append((values, labels))
        return rank_method(values, labels, *args, **kwargs)

    class TrackForest:
        def __init__(self, **kwargs):
            assert kwargs["random_state"] == 42 and kwargs["n_jobs"] == 1

        def fit(self, values, labels):
            fitted.append((values.index, labels))
            return self

        def predict(self, values):
            assert values.index.equals(X_test.index)
            return (values.iloc[:, 0] > 4).astype(int)

        def predict_proba(self, values):
            one = self.predict(values)
            return np.column_stack((1 - one, one))

    monkeypatch.setattr(benchmark_m4, "rank_method", track_rank)
    monkeypatch.setattr(benchmark_m4, "RandomForestClassifier", TrackForest)
    a = Split("synthetic", 42, X, X_test, y, y_test)
    b = Split("synthetic", 42, X, X_test * -10, y, 1 - y_test)
    rankings_a, runs_a = benchmark_split(
        a, methods=("ks",), budgets=(1, 2), random_draws=2
    )
    rankings_b, runs_b = benchmark_split(
        b, methods=("ks",), budgets=(1, 2), random_draws=2
    )
    assert len(calls) == 2 and all(
        train is X and target is y for train, target in calls
    )
    assert all(
        index.equals(X.index) and target is y for index, target in fitted
    )
    assert_frame_equal(
        rankings_a["ks"].iloc[:, :3], rankings_b["ks"].iloc[:, :3]
    )
    assert [run["selected_features"] for run in runs_a] == [
        run["selected_features"] for run in runs_b
    ]
    assert sum(run["method"] == "all_features" for run in runs_a) == 1


def test_sensitivity_diagnostics_reproduce_core_and_expose_collapse(
    features,
) -> None:
    X, y = features
    ranking, _ = _diagnostic_ranking(X, y, "quantile", 20, 1e-8)
    assert_frame_equal(
        ranking.iloc[:, :3], rank_features(X, y, strategy="quantile")
    )
    assert ranking.set_index("feature").loc["constant", "effective_bins"] == 1
    repeated = {
        (row["strategy"], row["n_bins"]): row
        for row in _controlled_examples()
        if row["case"] == "rare_repeated" and row["sweep"] == "bins"
    }
    assert repeated["quantile", 20]["effective_bins"] == 1
    assert repeated["quantile", 20]["score_nats"] == 0
    assert repeated["quantile", 100]["effective_bins"] > 1
    assert repeated["quantile", 100]["score_nats"] > 0


def test_fixed_classifier_and_random_draws_reproduce_metrics(
    features, monkeypatch
) -> None:
    X, y = features
    X_test = (X + 0.3).set_axis(range(20, 28))
    split = Split("wisconsin", 42, X, X_test, y, y.set_axis(X_test.index))
    monkeypatch.setitem(benchmark_m4.FOREST, "n_estimators", 8)
    _, first = benchmark_split(
        split, methods=("ks",), budgets=(1,), random_draws=2
    )
    _, second = benchmark_split(
        split, methods=("ks",), budgets=(1,), random_draws=2
    )
    timings = ["selection_seconds", "training_seconds"]
    assert_frame_equal(
        pd.DataFrame(first).drop(columns=timings),
        pd.DataFrame(second).drop(columns=timings),
        check_exact=True,
    )
    assert all(np.isfinite(row["malignant_f1"]) for row in first)


def test_primary_checkpoint_round_trips_completed_split(
    features, monkeypatch, tmp_path
) -> None:
    X, y = features
    X_test = X.set_axis(range(20, 28))
    split = Split("synthetic", 42, X, X_test, y, y.set_axis(X_test.index))
    calls = []

    def run(candidate):
        calls.append(candidate.seed)
        return benchmark_split(
            candidate, methods=("ks",), budgets=(1,), random_draws=1
        )

    monkeypatch.setitem(benchmark_m4.FOREST, "n_estimators", 4)
    monkeypatch.setattr(benchmark_m4, "benchmark_split", run)
    original, original_runs = benchmark_m4._run_or_resume(split, tmp_path)
    retained, retained_runs = benchmark_m4._run_or_resume(split, tmp_path)
    assert calls == [42]
    assert_frame_equal(
        original["ks"], retained["ks"], check_dtype=False, check_exact=True
    )
    assert retained_runs == original_runs

    monkeypatch.setitem(benchmark_m4.FOREST, "n_estimators", 8)
    with pytest.raises(ValueError, match="Checkpoint configuration differs"):
        benchmark_m4._run_or_resume(split, tmp_path)
