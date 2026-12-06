"""Dataset contracts and population checks for the generative fixtures."""

import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_bool_dtype, is_integer_dtype
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.datasets import load_breast_cancer

from src.datasets import (
    DEFAULT_SEED,
    generate_stress_dataset,
    generate_synthetic_dataset,
    load_wisconsin_breast_cancer,
)


@pytest.fixture(scope="module")
def synthetic() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    return generate_synthetic_dataset()


@pytest.fixture(scope="module", params=[DEFAULT_SEED, 2026])
def signal_sample(
    request: pytest.FixtureRequest,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    return generate_synthetic_dataset(seed=request.param)


def test_synthetic_dimensions_and_target(synthetic) -> None:
    features, target, _ = synthetic

    assert features.shape == (10_000, 30)
    assert features.columns.is_unique
    assert features.select_dtypes(include="number").shape == features.shape
    assert np.isfinite(features.to_numpy()).all()
    assert target.shape == (10_000,)
    assert target.name == "target"
    assert target.name not in features
    assert target.index.equals(features.index)
    assert is_integer_dtype(target.dtype)
    assert target.value_counts().to_dict() == {0: 5_000, 1: 5_000}

    labels = target.to_numpy()
    adjacent_changes = np.mean(labels[:-1] != labels[1:])
    assert 0.4 < adjacent_changes < 0.6


def test_synthetic_metadata_describes_all_features(synthetic) -> None:
    features, _, metadata = synthetic

    assert metadata.index.equals(features.columns)
    assert metadata.index.name == "feature"
    assert metadata.columns.to_list() == [
        "family",
        "generation",
        "expected_informative",
    ]
    assert metadata.notna().all().all()
    assert metadata["generation"].str.strip().str.len().gt(0).all()
    assert metadata["family"].value_counts().to_dict() == {
        "mean_shift": 3,
        "variance_shift": 3,
        "shape_shift": 3,
        "skewed": 3,
        "redundant": 3,
        "outlier": 2,
        "constant": 1,
        "noise": 12,
    }
    informative = metadata["expected_informative"]
    assert is_bool_dtype(informative.dtype)
    assert informative.sum() == 16
    assert informative.loc["outlier_signal"]
    assert not informative.loc["outlier_noise"]
    assert not informative.loc[
        metadata["family"].isin({"constant", "noise"})
    ].any()


def test_synthetic_seed_reproducibility_and_odd_class_balance() -> None:
    features, target, metadata = generate_synthetic_dataset(n_samples=201)
    repeated, repeated_target, repeated_meta = generate_synthetic_dataset(
        n_samples=201, seed=DEFAULT_SEED
    )
    changed, changed_target, changed_meta = generate_synthetic_dataset(
        n_samples=201, seed=43
    )

    assert_frame_equal(features, repeated, check_exact=True)
    assert_series_equal(target, repeated_target, check_exact=True)
    assert_frame_equal(metadata, repeated_meta)
    assert_frame_equal(metadata, changed_meta)
    assert not features.equals(changed)
    assert not target.equals(changed_target)
    assert target.value_counts().to_dict() == {0: 101, 1: 100}


def test_synthetic_constant_is_identical_across_classes(synthetic) -> None:
    features, target, _ = synthetic

    assert features["constant"].eq(0.0).all()
    assert features["constant"].groupby(target).nunique().to_dict() == {
        0: 1,
        1: 1,
    }


def test_mean_and_variance_shift_features(signal_sample) -> None:
    features, target, _ = signal_sample
    mean_shift = features.filter(like="mean_shift").groupby(target)
    variance_shift = features.filter(like="variance_shift").groupby(target)

    means = mean_shift.mean()
    np.testing.assert_allclose(
        means.loc[1] - means.loc[0], [0.25, 0.60, 1.0], atol=0.08, rtol=0
    )
    np.testing.assert_allclose(mean_shift.std(), 1.0, atol=0.06, rtol=0)

    np.testing.assert_allclose(variance_shift.mean(), 0.0, atol=0.10, rtol=0)
    stds = variance_shift.std()
    np.testing.assert_allclose(stds.loc[0], 1.0, atol=0.06, rtol=0)
    np.testing.assert_allclose(
        stds.loc[1], [1.25, 1.60, 2.0], atol=0.10, rtol=0
    )


def test_shape_shifts_with_matched_first_two_moments(signal_sample) -> None:
    features, target, _ = signal_sample
    shapes = features.filter(like="shape_shift")
    grouped = shapes.groupby(target)

    np.testing.assert_allclose(grouped.mean(), 0.0, atol=0.08, rtol=0)
    np.testing.assert_allclose(grouped.var(), 1.0, atol=0.15, rtol=0)
    center_mass = shapes.abs().lt(0.5).groupby(target).mean()
    mass_change = center_mass.loc[1] - center_mass.loc[0]
    assert mass_change["shape_shift_laplace"] > 0.08
    assert mass_change["shape_shift_student_t"] > 0.02
    assert mass_change["shape_shift_mixture"] < -0.14


def test_skewed_and_redundant_features(signal_sample) -> None:
    features, target, _ = signal_sample
    skewed = features.filter(like="skewed")

    assert skewed.gt(0).all().all()
    assert skewed.groupby(target).skew().gt(0.5).all().all()
    log_stds = np.log(skewed).groupby(target).std()
    assert (log_stds.loc[1] / log_stds.loc[0]).gt(1.4).all()
    np.testing.assert_allclose(
        skewed.groupby(target).median(), 1.0, atol=0.06, rtol=0
    )

    for derived, source in (
        ("redundant_mean", "mean_shift_03"),
        ("redundant_variance", "variance_shift_03"),
        ("redundant_skew", "skewed_02"),
    ):
        residual = features[derived] - features[source]
        assert features[derived].corr(features[source]) > 0.95
        assert abs(residual.mean()) < 0.01
        assert 0.18 < residual.std() < 0.22


def test_outlier_feature_contamination(signal_sample) -> None:
    features, target, _ = signal_sample
    rates = features.filter(like="outlier").abs().gt(6).groupby(target).mean()

    assert 0.003 < rates.loc[0, "outlier_signal"] < 0.02
    assert 0.04 < rates.loc[1, "outlier_signal"] < 0.08
    assert rates["outlier_noise"].between(0.015, 0.045).all()
    assert (
        abs(rates.loc[1, "outlier_noise"] - rates.loc[0, "outlier_noise"])
        < 0.02
    )


def test_noise_columns_are_unrelated_to_class_and_each_other(
    signal_sample,
) -> None:
    features, target, _ = signal_sample
    noise = features.filter(regex=r"^noise_")
    grouped = noise.groupby(target)

    np.testing.assert_allclose(grouped.mean(), 0.0, atol=0.07, rtol=0)
    np.testing.assert_allclose(grouped.std(), 1.0, atol=0.06, rtol=0)
    correlations = noise.corr().to_numpy()
    off_diagonal = correlations[np.triu_indices(noise.shape[1], k=1)]
    assert np.abs(off_diagonal).max() < 0.05


def test_wisconsin_breast_cancer_preserves_names_and_encoding() -> None:
    features, target = load_wisconsin_breast_cancer()
    reference = load_breast_cancer(as_frame=True)

    assert features.shape == (569, 30)
    assert features.columns.to_list() == reference.feature_names.tolist()
    assert_frame_equal(features, reference.data)
    assert_series_equal(target, reference.target)
    assert target.index.equals(features.index)
    assert is_integer_dtype(target.dtype)
    assert target.value_counts().to_dict() == {0: 212, 1: 357}
    assert reference.target_names.tolist() == ["malignant", "benign"]


def test_stress_dataset_at_reduced_dimensions() -> None:
    features, target = generate_stress_dataset(n_samples=513, n_features=24)
    repeated, repeated_target = generate_stress_dataset(
        n_samples=513, n_features=24, seed=DEFAULT_SEED
    )
    changed, changed_target = generate_stress_dataset(
        n_samples=513, n_features=24, seed=43
    )

    assert features.shape == (513, 24)
    assert features.columns.is_unique
    assert features.dtypes.eq(np.dtype("float32")).all()
    assert np.isfinite(features.to_numpy()).all()
    assert target.index.equals(features.index)
    assert is_integer_dtype(target.dtype)
    assert target.value_counts().to_dict() == {0: 257, 1: 256}
    assert_frame_equal(features, repeated, check_exact=True)
    assert_series_equal(target, repeated_target, check_exact=True)
    assert not features.equals(changed)
    assert not target.equals(changed_target)

    class_means = features.groupby(target).mean()
    shifts = class_means.loc[1] - class_means.loc[0]
    np.testing.assert_allclose(shifts.iloc[:10], 0.75, atol=0.35, rtol=0)
    np.testing.assert_allclose(shifts.iloc[10:], 0.0, atol=0.35, rtol=0)


def test_stress_dataset_supports_one_feature() -> None:
    features, target = generate_stress_dataset(n_samples=2, n_features=1)

    assert features.shape == (2, 1)
    assert target.value_counts().to_dict() == {0: 1, 1: 1}


@pytest.mark.parametrize(
    "generate", [generate_synthetic_dataset, generate_stress_dataset]
)
@pytest.mark.parametrize(
    ("kwargs", "error", "argument"),
    [
        ({"n_samples": 1}, ValueError, "n_samples"),
        ({"n_samples": True}, TypeError, "n_samples"),
        ({"seed": -1}, ValueError, "seed"),
        ({"seed": None}, TypeError, "seed"),
    ],
)
def test_generators_reject_invalid_arguments(
    generate, kwargs, error, argument
) -> None:
    with pytest.raises(error, match=argument):
        generate(**kwargs)


@pytest.mark.parametrize(
    ("n_features", "error"), [(0, ValueError), (2.5, TypeError)]
)
def test_stress_dataset_rejects_invalid_feature_counts(
    n_features, error
) -> None:
    with pytest.raises(error, match="n_features"):
        generate_stress_dataset(n_samples=2, n_features=n_features)
