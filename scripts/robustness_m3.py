"""Record M3 histogram edge cases and demonstrate incompatible class bins."""

import csv
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir

import numpy as np
from scipy.stats import entropy

from src.datasets import DEFAULT_SEED
from src.distributions import estimate_distributions
from src.divergence import symmetric_kl

N_BINS = 20
EPSILON = 1e-8
STRATEGIES = ("equal_width", "quantile")
RESULTS = Path("results")


@dataclass(frozen=True)
class Case:
    name: str
    feature: np.ndarray
    target: np.ndarray
    expected: str
    check: Callable[[str, float, int, int], bool] | None = None
    comparison: tuple[np.ndarray, np.ndarray] | None = None
    error_message: str | None = None


def _cases() -> list[Case]:
    rng = np.random.default_rng(DEFAULT_SEED)
    small_y = np.repeat([0, 1], 100)
    balanced_y = np.repeat([0, 1], 4000)
    normal = rng.standard_normal(balanced_y.size)
    with_signal = normal + 0.7 * balanced_y
    extreme = with_signal.copy()
    extreme[[0, -1]] = [-np.finfo(float).max, np.finfo(float).max]
    incomplete = with_signal.copy()
    incomplete[[1, 5, 4002, 4010]] = [np.nan, -np.inf, np.inf, np.nan]
    keep = np.isfinite(incomplete)

    return [
        Case(
            "constant",
            np.ones(200),
            small_y,
            "One effective bin and zero KL",
            lambda _, j, b, e: b == 1 and j == 0,
        ),
        Case(
            "nearly_constant",
            1 + 2.0**-40 * small_y,
            small_y,
            "A tiny but representable class shift produces positive KL",
            lambda _, j, b, e: b > 1 and j > 30,
        ),
        Case(
            "disjoint_classes",
            np.r_[np.linspace(-4, -3, 100), np.linspace(3, 4, 100)],
            small_y,
            "Disjoint supports give a large finite divergence after smoothing",
            lambda _, j, b, e: j > 25,
        ),
        Case(
            "class_imbalance",
            np.tile(np.arange(5.0), 1001),
            np.repeat([0, 1], [5000, 5]),
            "Identical class frequencies give zero KL at a 1000:1 ratio",
            lambda _, j, b, e: j == 0,
        ),
        Case(
            "extreme_outliers",
            extreme,
            balanced_y,
            "Finite probabilities and score across the full float64 range",
        ),
        Case(
            "high_skew",
            rng.lognormal(sigma=np.where(balanced_y == 0, 0.25, 1.2)),
            balanced_y,
            "Different lognormal shape yields detectable class divergence",
            lambda _, j, b, e: j > 0.2,
        ),
        Case(
            "repeated_values",
            np.r_[np.zeros(198), [1.0, 1.0]],
            small_y,
            "Quantiles collapse to one bin and zero KL. Equal width "
            "separates the rare value",
            lambda s, j, b, e: (
                (b == 1 and j == 0)
                if s == "quantile"
                else (b == N_BINS and j > 0)
            ),
        ),
        Case(
            "empty_bins",
            10.0 * small_y,
            small_y,
            "Equal width leaves 18 empty bins, quantiles leave none. "
            "Smoothing keeps all bins positive",
            lambda s, j, b, e: (
                (e == 0 if s == "quantile" else e == N_BINS - 2) and j > 30
            ),
        ),
        Case(
            "missing_and_infinite",
            incomplete,
            balanced_y,
            "Agrees exactly with explicit row filtering",
            comparison=(incomplete[keep], balanced_y[keep]),
        ),
        Case(
            "pure_random_noise",
            normal,
            balanced_y,
            "Independent normal draws give a small sampling divergence",
            lambda _, j, b, e: j < 0.05,
        ),
        Case(
            "swap_class_labels",
            with_signal,
            1 - balanced_y,
            "Swapping class labels preserves the score exactly",
            comparison=(with_signal, balanced_y),
        ),
        Case(
            "no_finite_observations",
            np.array([np.nan, np.inf, -np.inf, np.nan]),
            np.array([0, 0, 1, 1]),
            "ValueError when every feature observation is removed",
            error_message="no finite feature observations remain",
        ),
        Case(
            "class_removed",
            np.array([1.0, 2.0, np.inf, np.nan]),
            np.array([0, 0, 1, 1]),
            "ValueError when filtering removes a whole class",
            error_message="both classes must have finite feature observations",
        ),
        Case(
            "missing_label",
            np.array([0.0, 1.0, np.nan]),
            np.array([0, 1, np.nan]),
            "ValueError for a missing label even on an excluded feature row",
            error_message="target labels must be 0 or 1",
        ),
    ]


def _robustness_row(case: Case, strategy: str) -> dict:
    row = {
        "case": case.name,
        "strategy": strategy,
        "requested_bins": N_BINS,
        "effective_bins": None,
        "pooled_empty_bins": None,
        "score_nats": None,
        "finite": None,
        "input_valid": case.error_message is None,
        "expected": case.expected,
        "observed": None,
        "scipy_absolute_error": None,
        "comparison_score_nats": None,
        "status": "FAIL",
    }
    try:
        p, q = estimate_distributions(
            case.feature, case.target, N_BINS, strategy=strategy
        )
    except ValueError as error:
        row["observed"] = f"ValueError: {error}"
        if case.error_message and case.error_message in str(error):
            row["status"] = "PASS"
        return row

    score = symmetric_kl(p, q)
    effective = p.size
    reference = float(entropy(p, q) + entropy(q, p))
    baseline = EPSILON / (1 + effective * EPSILON)
    empty = int(
        np.count_nonzero(
            np.isclose(p, baseline, rtol=1e-12, atol=0)
            & np.isclose(q, baseline, rtol=1e-12, atol=0)
        )
    )
    finite = bool(np.isfinite(score))
    comparison = None
    if case.comparison is not None:
        comparison = symmetric_kl(
            *estimate_distributions(
                *case.comparison, N_BINS, strategy=strategy
            )
        )
    scipy_error = abs(score - reference)
    passed = (
        case.error_message is None
        and finite
        and np.all(p > 0)
        and np.all(q > 0)
        and np.allclose([p.sum(), q.sum()], 1.0, atol=1e-15, rtol=0)
        and scipy_error <= 1e-6
        and (comparison is None or score == comparison)
        and (
            case.check is None or case.check(strategy, score, effective, empty)
        )
    )
    observed = (
        f"{effective} effective bins, {empty} pooled empty, "
        f"score {score:.9g} nats"
    )
    if comparison is not None:
        observed += f", comparison {comparison:.9g} nats"
    return dict(
        row,
        effective_bins=effective,
        pooled_empty_bins=empty,
        score_nats=score,
        finite=finite,
        observed=observed,
        scipy_absolute_error=scipy_error,
        comparison_score_nats=comparison,
        status="PASS" if passed else "FAIL",
    )


def _independent_bins_example(
    case: str, zero: np.ndarray, one: np.ndarray
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Intentionally compare unequal intervals for demonstration only."""
    bins = 4
    count_zero, edges_zero = np.histogram(zero, bins=bins)
    count_one, edges_one = np.histogram(one, bins=bins)
    estimates = [
        counts / counts.sum() + EPSILON for counts in (count_zero, count_one)
    ]
    p, q = (values / values.sum() for values in estimates)
    pooled = np.concatenate((zero, one))
    labels = np.repeat([0, 1], [zero.size, one.size])
    shared = symmetric_kl(*estimate_distributions(pooled, labels, bins))
    independent = symmetric_kl(p, q)
    edges_shared = np.linspace(pooled.min(), pooled.max(), bins + 1)
    row = {
        "case": case,
        "requested_bins": bins,
        "independent_score_nats": independent,
        "shared_score_nats": shared,
        "class_0_edges": json.dumps(edges_zero.tolist()),
        "class_1_edges": json.dumps(edges_one.tolist()),
        "shared_edges": json.dumps(edges_shared.tolist()),
    }
    return row, (edges_zero, edges_one, edges_shared)


def _plot_intervals(
    examples: list[tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]],
) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(gettempdir()) / "kl-selection-mpl")
    )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.7), layout="constrained")
    for ax, (row, edge_sets) in zip(axes, examples, strict=True):
        for i, edges in enumerate(edge_sets):
            colors = ("#2D6294", "#397AAF", "#2D6294", "#397AAF")
            if i == 2:
                colors = ("#2F7668", "#409381", "#2F7668", "#409381")
            ax.barh(
                i,
                np.diff(edges),
                left=edges[:-1],
                height=0.55,
                color=colors,
                edgecolor="white",
            )
            for j, center in enumerate((edges[:-1] + edges[1:]) / 2, start=1):
                ax.text(
                    center,
                    i,
                    str(j),
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                )
        ax.set_yticks(
            range(3),
            [
                "Class 0, independent",
                "Class 1, independent",
                "Both classes, shared",
            ],
        )
        ax.invert_yaxis()
        ax.set_xlabel("Feature value")
        ax.set_title(
            f"{row['case']}   |   KL in nats   "
            f"Independent {row['independent_score_nats']:.4f}   "
            f"Shared {row['shared_score_nats']:.4f}",
            loc="left",
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(RESULTS / "figures" / "m3-misaligned-binning.png", dpi=170)
    plt.close(fig)


def _write_csv(filename: str, rows: list[dict]) -> None:
    with (RESULTS / "tables" / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run the deterministic robustness checks and write their artifacts."""
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    observations = [
        _robustness_row(case, strategy)
        for case in _cases()
        for strategy in STRATEGIES
    ]
    _write_csv("m3-robustness.csv", observations)

    rng = np.random.default_rng(DEFAULT_SEED)
    examples = [
        _independent_bins_example(
            "Pure random noise",
            rng.standard_normal(500),
            rng.standard_normal(500),
        ),
        _independent_bins_example(
            "Separated classes", np.linspace(-4, -1, 64), np.linspace(2, 5, 64)
        ),
    ]
    _write_csv("m3-misaligned-binning.csv", [row for row, _ in examples])
    _plot_intervals(examples)

    failures = [
        (row["case"], row["strategy"])
        for row in observations
        if row["status"] == "FAIL"
    ]
    if failures:
        raise RuntimeError(f"Robustness checks failed: {failures}")
    print(f"All {len(observations)} robustness checks passed")


if __name__ == "__main__":
    main()
