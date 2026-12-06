"""Run the M2 training-split smoke experiment and write Markdown to stdout."""

import platform
from statistics import median
from timeit import repeat

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import entropy
from sklearn.model_selection import train_test_split

from src.datasets import (
    DEFAULT_SEED,
    generate_synthetic_dataset,
    load_wisconsin_breast_cancer,
)
from src.distributions import estimate_distributions
from src.selector import rank_features

_STRATEGIES = ("equal_width", "quantile")
_N_BINS = 20
_REPEATS = 5


def _scipy_error(
    X: pd.DataFrame, y: pd.Series, scores: pd.Series, strategy: str
) -> float:
    """Return the maximum score error on the same smoothed distributions."""
    errors = []
    for name, feature in X.items():
        p, q = estimate_distributions(feature, y, _N_BINS, strategy=strategy)
        reference = entropy(p, q) + entropy(q, p)
        errors.append(abs(scores.loc[name] - reference))
    return float(np.max(errors))


def _print_groups(
    scores: dict[str, pd.Series], metadata: pd.DataFrame | None
) -> None:
    if metadata is None:
        print("\nKnown informative and noise groups are unavailable here.")
        return

    print(
        "\nThe informative group includes redundant signals and the "
        "class-dependent outlier feature. The noise group contains the "
        "12 independent normal features.\n"
    )
    print("| Strategy | Group | Features | Median (nats) | Range (nats) |")
    print("| --- | --- | ---: | ---: | ---: |")
    groups = {
        "Informative": metadata.index[metadata["expected_informative"]],
        "Independent noise": metadata.index[metadata["family"].eq("noise")],
    }
    for strategy, by_feature in scores.items():
        for group, features in groups.items():
            values = by_feature.loc[features]
            print(
                f"| `{strategy}` | {group} | {values.size} | "
                f"{values.median():.6f} | "
                f"{values.min():.6f}–{values.max():.6f} |"
            )


def _run_dataset(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    metadata: pd.DataFrame | None = None,
) -> None:
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=DEFAULT_SEED, stratify=y
    )
    label_counts = y_train.value_counts()
    print(f"\n## {name}\n")
    print(
        f"Training rows {len(X_train):,} ({label_counts[0]:,} class 0 and "
        f"{label_counts[1]:,} class 1). Columns {X_train.shape[1]}.\n"
    )
    print(
        "| Strategy | Runtime (ms) | All scores finite | Constant scores "
        "(nats) | Max absolute SciPy error |"
    )
    print("| --- | ---: | --- | --- | ---: |")

    rankings = {}
    scores = {}
    constants = X_train.columns[X_train.nunique().eq(1)]
    for strategy in _STRATEGIES:
        ranking = rank_features(X_train, y_train, _N_BINS, strategy=strategy)
        durations = repeat(
            lambda: rank_features(
                X_train, y_train, _N_BINS, strategy=strategy
            ),
            number=1,
            repeat=_REPEATS,
        )
        by_feature = ranking.set_index("feature")["score"]
        finite = np.isfinite(by_feature).all()
        error = _scipy_error(X_train, y_train, by_feature, strategy)
        if not finite or not np.isfinite(error) or error > 1e-6:
            raise RuntimeError(
                f"Smoke verification failed for {name}, {strategy}"
            )

        constant_scores = ", ".join(
            f"`{feature}` = {by_feature.loc[feature]:.1f}"
            for feature in constants
        )
        print(
            f"| `{strategy}` | {median(durations) * 1000:.3f} | Yes | "
            f"{constant_scores or 'No constant features'} | {error:.3e} |"
        )
        rankings[strategy] = ranking
        scores[strategy] = by_feature

    print("\n| Rank | Equal width | Score (nats) | Quantile | Score (nats) |")
    print("| ---: | --- | ---: | --- | ---: |")
    for i in range(10):
        equal_width, quantile = (rankings[s].iloc[i] for s in _STRATEGIES)
        print(
            f"| {i + 1} | `{equal_width['feature']}` | "
            f"{equal_width['score']:.6f} "
            f"| `{quantile['feature']}` | {quantile['score']:.6f} |"
        )

    _print_groups(scores, metadata)


def main() -> None:
    """Evaluate both datasets with the pinned M1 seed and 20 requested bins."""
    print("# M2 preliminary KL ranking\n")
    print(
        f"Stratified 80/20 splits used seed {DEFAULT_SEED}. "
        f"Scores use only the training rows, {_N_BINS} requested bins, and "
        "`epsilon=1e-8`. For verification, the same smoothed probabilities "
        "are passed to `scipy.stats.entropy` in both directions and summed."
    )
    print(
        f"\nRuntime is the median wall time of {_REPEATS} ranking calls after "
        "one warmup, excluding data loading, the split, and SciPy checks. "
        f"Environment was {platform.system()} {platform.machine()}, Python "
        f"{platform.python_version()}, NumPy {np.__version__}, "
        f"pandas {pd.__version__}, SciPy {scipy.__version__}, and "
        f"scikit-learn {sklearn.__version__}. "
        "Timings vary by machine and load."
    )
    print("\nReproduce with `python -m scripts.smoke_m2`.")
    _run_dataset("Synthetic", *generate_synthetic_dataset())
    _run_dataset("Wisconsin Breast Cancer", *load_wisconsin_breast_cancer())


if __name__ == "__main__":
    main()
