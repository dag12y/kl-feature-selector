"""Run training-only KL bin-count and smoothing grids in M4."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.benchmark_m4 import (
    EPSILON,
    N_BINS,
    SEEDS,
    TOP_K,
    jaccard,
    spearman,
    splits,
    write_table,
)
from src.benchmarks import KL_STRATEGIES, ranking_from_scores
from src.distributions import estimate_distributions
from src.divergence import symmetric_kl

BIN_COUNTS = (5, 10, 20, 30, 50, 75, 100)
EPSILONS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
STRATEGIES = tuple(KL_STRATEGIES.values())


def _bin_diagnostics(p: np.ndarray, q: np.ndarray, epsilon: float) -> dict:
    effective = len(p)
    floor = epsilon / (1 + effective * epsilon)
    empty_p = np.isclose(p, floor, atol=0, rtol=1e-10)
    empty_q = np.isclose(q, floor, atol=0, rtol=1e-10)
    return {
        "effective_bins": effective,
        "pooled_empty_bins": int(np.count_nonzero(empty_p & empty_q)),
        "one_class_empty_bins": int(np.count_nonzero(empty_p ^ empty_q)),
    }


def _diagnostic_ranking(
    X: pd.DataFrame, y: pd.Series, strategy: str, bins: int, epsilon: float
) -> tuple[pd.DataFrame, float]:
    started = perf_counter()
    rows, scores = [], []
    for feature, values in X.items():
        p, q = estimate_distributions(
            values, y, bins, strategy=strategy, epsilon=epsilon
        )
        scores.append(symmetric_kl(p, q))
        rows.append({"feature": feature, **_bin_diagnostics(p, q, epsilon)})
    rank = ranking_from_scores(X.columns.tolist(), np.asarray(scores))
    rank = rank.merge(
        pd.DataFrame(rows), on="feature", validate="one_to_one", sort=False
    )
    return rank, perf_counter() - started


def _summary(
    ranking: pd.DataFrame,
    baseline: pd.DataFrame,
    bins: int,
    runtime: float,
    constants: pd.Series,
    metadata: pd.DataFrame | None,
) -> dict:
    fitted = ranking.set_index("feature")
    out = {
        "ranking_seconds": runtime,
        "finite_scores": int(np.count_nonzero(np.isfinite(fitted["score"]))),
        "effective_bins_min": int(fitted["effective_bins"].min()),
        "effective_bins_mean": fitted["effective_bins"].mean(),
        "effective_bins_max": int(fitted["effective_bins"].max()),
        "nonconstant_collapsed_features": int(
            (fitted["effective_bins"].lt(bins) & ~constants).sum()
        ),
        "spearman_to_reference": spearman(ranking, baseline),
        **{
            f"jaccard_top_{k}_to_reference": jaccard(ranking, baseline, k)
            for k in TOP_K
        },
    }
    if metadata is not None:
        groups = {
            "informative": metadata["expected_informative"],
            "noise": metadata["family"].eq("noise"),
        }
        for name, mask in groups.items():
            scores = fitted.loc[mask, "score"]
            out.update(
                {
                    f"{name}_score_{stat}": getattr(scores, stat)()
                    for stat in ("mean", "median", "min", "max")
                }
            )
        out["median_score_gap"] = (
            out["informative_score_median"] - out["noise_score_median"]
        )
        noise = out["noise_score_median"]
        out["median_score_ratio"] = (
            out["informative_score_median"] / noise if noise > 0 else np.nan
        )
    return out


def _controlled_examples() -> list[dict]:
    """Isolate empty-bin smoothing and edge collapse without held-out data."""
    labeling = np.repeat([0, 1], 500)
    examples = {
        "disjoint": 4.0 * labeling,
        "sparse_overlap": np.r_[
            np.zeros(350), np.ones(150), np.zeros(350), np.full(150, 4.0)
        ],
        "rare_repeated": np.r_[np.zeros(980), np.ones(20)],
    }
    rows = []
    for name, feature in examples.items():
        configs = [("epsilon", N_BINS, value) for value in EPSILONS]
        if name == "rare_repeated":
            configs.extend(("bins", value, EPSILON) for value in BIN_COUNTS)
        for sweep, bins, epsilon in configs:
            for strategy in STRATEGIES:
                p, q = estimate_distributions(
                    feature, labeling, bins, strategy=strategy, epsilon=epsilon
                )
                score = symmetric_kl(p, q)
                rows.append(
                    {
                        "case": name,
                        "sweep": sweep,
                        "strategy": strategy,
                        "n_bins": bins,
                        "epsilon": epsilon,
                        "score_nats": score,
                        "finite": bool(np.isfinite(score)),
                        **_bin_diagnostics(p, q, epsilon),
                    }
                )
    return rows


def run_sensitivity() -> None:
    """Write full feature-level grids and split-pair stability metrics."""
    grids = {
        "bins": [(bins, EPSILON) for bins in BIN_COUNTS],
        "epsilon": [(N_BINS, epsilon) for epsilon in EPSILONS],
    }
    details = {sweep: [] for sweep in grids}
    summaries = {sweep: [] for sweep in grids}
    history = {}
    for split in splits():
        X, y = split.X_train, split.y_train
        constants = X.nunique().eq(1)
        for strategy in STRATEGIES:
            cache = {
                config: _diagnostic_ranking(X, y, strategy, *config)
                for config in dict.fromkeys(grids["bins"] + grids["epsilon"])
            }
            baseline = cache[N_BINS, EPSILON][0]
            for sweep, configs in grids.items():
                for bins, epsilon in configs:
                    rank, runtime = cache[bins, epsilon]
                    key = {
                        "dataset": split.dataset,
                        "seed": split.seed,
                        "strategy": strategy,
                        "n_bins": bins,
                        "epsilon": epsilon,
                    }
                    details[sweep].append(rank.assign(**key))
                    summaries[sweep].append(
                        {
                            **key,
                            **_summary(
                                rank,
                                baseline,
                                bins,
                                runtime,
                                constants,
                                split.metadata,
                            ),
                        }
                    )
                    history[
                        sweep,
                        split.dataset,
                        split.seed,
                        strategy,
                        bins,
                        epsilon,
                    ] = rank
        print(
            f"Sensitivity complete for {split.dataset}, seed {split.seed}",
            flush=True,
        )

    pairs = []
    for sweep, configs in grids.items():
        for dataset in ("synthetic", "wisconsin"):
            for strategy in STRATEGIES:
                for bins, epsilon in configs:
                    for a, b in combinations(SEEDS, 2):
                        left = history[
                            sweep, dataset, a, strategy, bins, epsilon
                        ]
                        right = history[
                            sweep, dataset, b, strategy, bins, epsilon
                        ]
                        pairs.append(
                            {
                                "sweep": sweep,
                                "dataset": dataset,
                                "strategy": strategy,
                                "n_bins": bins,
                                "epsilon": epsilon,
                                "seed_a": a,
                                "seed_b": b,
                                "spearman": spearman(left, right),
                                **{
                                    f"jaccard_top_{k}": jaccard(left, right, k)
                                    for k in TOP_K
                                },
                            }
                        )

    write_table(
        "bin-sensitivity-rankings",
        pd.concat(details["bins"], ignore_index=True),
    )
    write_table("bin-sensitivity-summary", summaries["bins"])
    write_table(
        "epsilon-sensitivity-results",
        pd.concat(details["epsilon"], ignore_index=True),
    )
    write_table("epsilon-sensitivity-summary", summaries["epsilon"])
    write_table("sensitivity-stability", pairs)
    write_table("sensitivity-controlled", _controlled_examples())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run_sensitivity()
