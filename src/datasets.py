"""In-memory datasets for feature selection development and evaluation."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

DEFAULT_SEED = 42


def _validate_integer(value: int, name: str, minimum: int) -> None:
    """Reject invalid generator arguments before allocating any arrays."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _balanced_target(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle binary labels, giving class 0 the extra row for odd sizes."""
    target = np.zeros(n_samples, dtype=np.int8)
    target[: n_samples // 2] = 1
    rng.shuffle(target)
    return target


def generate_synthetic_dataset(
    n_samples: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return 30 synthetic features, a shuffled binary target, and metadata.

    ``n_samples`` must be at least two and ``seed`` must be nonnegative. Class
    counts differ by at most one. Feature values are generated independently
    conditional on the label, except for the three noisy derived features.
    Metadata is indexed by feature name in the same order as the columns.
    ``expected_informative`` denotes marginal dependence on the target in the
    population. Redundant features inherit signal from their source features.
    """
    _validate_integer(n_samples, "n_samples", 2)
    _validate_integer(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    target = _balanced_target(n_samples, rng)
    class_one = target == 1
    class_one_size = int(class_one.sum())

    columns: dict[str, np.ndarray] = {}
    descriptions: list[tuple[str, str, bool]] = []

    def add_feature(
        name: str,
        values: np.ndarray,
        family: str,
        generation: str,
        expected_informative: bool = True,
    ) -> None:
        columns[name] = values
        descriptions.append((family, generation, expected_informative))

    for index, shift in enumerate((0.25, 0.60, 1.0), start=1):
        add_feature(
            f"mean_shift_{index:02d}",
            rng.normal(loc=shift * target, scale=1.0),
            "mean_shift",
            f"Normal with class means (0, {shift:g}) and common SD 1",
        )

    for index, scale in enumerate((1.25, 1.60, 2.0), start=1):
        add_feature(
            f"variance_shift_{index:02d}",
            rng.normal(loc=0.0, scale=np.where(class_one, scale, 1.0)),
            "variance_shift",
            f"Normal with zero class means and class SDs (1, {scale:g})",
        )

    # Each class-1 distribution has mean 0 and variance 1, as does class 0.
    laplace = rng.standard_normal(n_samples)
    laplace[class_one] = rng.laplace(
        scale=1.0 / np.sqrt(2), size=class_one_size
    )
    add_feature(
        "shape_shift_laplace",
        laplace,
        "shape_shift",
        "Standard normal in class 0, Laplace(0, 1/sqrt(2)) in class 1",
    )

    student_t = rng.standard_normal(n_samples)
    student_t[class_one] = rng.standard_t(6, class_one_size) * np.sqrt(4 / 6)
    add_feature(
        "shape_shift_student_t",
        student_t,
        "shape_shift",
        "Standard normal in class 0, t(6) scaled by sqrt(4/6) in class 1",
    )

    mixture = rng.standard_normal(n_samples)
    mode = 0.90
    component_sd = np.sqrt(1.0 - mode**2)
    mixture[class_one] = rng.normal(
        loc=rng.choice((-mode, mode), size=class_one_size), scale=component_sd
    )
    add_feature(
        "shape_shift_mixture",
        mixture,
        "shape_shift",
        "Standard normal in class 0, equal mixture of normals with means "
        "±0.9 and common variance 0.19 in class 1",
    )

    log_scales = ((0.30, 0.50), (0.45, 0.75), (0.55, 1.0))
    for index, (scale_zero, scale_one) in enumerate(log_scales, start=1):
        add_feature(
            f"skewed_{index:02d}",
            rng.lognormal(sigma=np.where(class_one, scale_one, scale_zero)),
            "skewed",
            "Lognormal with common median 1 and class log-space SDs "
            f"({scale_zero:g}, {scale_one:g})",
        )

    redundant_sources = {
        "redundant_mean": "mean_shift_03",
        "redundant_variance": "variance_shift_03",
        "redundant_skew": "skewed_02",
    }
    for name, source in redundant_sources.items():
        add_feature(
            name,
            columns[source] + rng.normal(scale=0.2, size=n_samples),
            "redundant",
            f"{source} plus independent zero-mean normal noise with SD 0.2",
        )

    for name, rate_zero, rate_one in (
        ("outlier_signal", 0.01, 0.06),
        ("outlier_noise", 0.03, 0.03),
    ):
        values = rng.standard_normal(n_samples)
        contaminated = rng.random(n_samples) < np.where(
            class_one, rate_one, rate_zero
        )
        values[contaminated] += rng.choice(
            (-12.0, 12.0), size=int(contaminated.sum())
        )
        add_feature(
            name,
            values,
            "outlier",
            "Standard normal with independent ±12 shifts of equal sign "
            f"probability and class contamination rates ({rate_zero:g}, "
            f"{rate_one:g})",
            expected_informative=rate_zero != rate_one,
        )

    add_feature(
        "constant",
        np.zeros(n_samples),
        "constant",
        "Identically zero in both classes",
        expected_informative=False,
    )

    for index in range(1, 13):
        add_feature(
            f"noise_{index:02d}",
            rng.standard_normal(n_samples),
            "noise",
            "Standard normal independent of the target and other features",
            expected_informative=False,
        )

    features = pd.DataFrame(columns, copy=False)
    metadata = pd.DataFrame(
        descriptions,
        index=features.columns.rename("feature"),
        columns=["family", "generation", "expected_informative"],
    )
    return features, pd.Series(target, name="target", copy=False), metadata


def load_wisconsin_breast_cancer() -> tuple[pd.DataFrame, pd.Series]:
    """Load scikit-learn's bundled Wisconsin Breast Cancer dataset.

    Return the original feature names and integer labels, where 0 denotes
    malignant and 1 denotes benign.
    """
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data, dataset.target


def generate_stress_dataset(
    n_samples: int = 50_000,
    n_features: int = 1_000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return float32 features and shuffled, balanced binary labels.

    The first 10 features (or all columns when fewer than 10 are requested)
    have a class-1 mean shift of 0.75. The remaining features are independent
    standard normals. The matrix uses four bytes per value, with contiguous
    columns and no second full-size allocation during generation.
    """
    _validate_integer(n_samples, "n_samples", 2)
    _validate_integer(n_features, "n_features", 1)
    _validate_integer(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    target = _balanced_target(n_samples, rng)

    values = np.empty((n_features, n_samples), dtype=np.float32)
    rng.standard_normal(dtype=np.float32, out=values)
    values[:10] += np.float32(0.75) * target

    names = [f"feature_{index:04d}" for index in range(n_features)]
    features = pd.DataFrame(values.T, columns=names, copy=False)
    return features, pd.Series(target, name="target", copy=False)
