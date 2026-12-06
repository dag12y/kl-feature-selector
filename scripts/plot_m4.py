"""Render M4 figures from recorded CSV data without refitting models."""

import os
from itertools import product
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import pandas as pd

from scripts.benchmark_m4 import TABLES, TOP_K, write_table
from src.benchmarks import METHODS

FIGURES = Path("results/figures")
DATASETS = {"synthetic": "Synthetic", "wisconsin": "Wisconsin"}
STRATEGIES = {"equal_width": "Equal width", "quantile": "Quantile"}
LABELS = dict(
    zip(
        (*METHODS, "random", "all_features"),
        (
            "KL equal width",
            "KL quantile",
            "Mutual information",
            "ANOVA F",
            "KS statistic",
            "Random",
            "All features",
        ),
        strict=True,
    )
)
COLORS = dict(
    zip(
        LABELS,
        (
            "#326796",
            "#C36B14",
            "#258375",
            "#984A76",
            "#7B6B2B",
            "#636B75",
            "#171717",
        ),
        strict=True,
    )
)
REPRESENTATIVES = {
    "synthetic": (
        "mean_shift_03",
        "variance_shift_03",
        "shape_shift_mixture",
        "outlier_signal",
        "noise_01",
    ),
    "wisconsin": (
        "mean concave points",
        "worst radius",
        "worst area",
        "smoothness error",
    ),
}


def _load(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"m4-{name}.csv")


def _save(plt, fig, name: str) -> None:
    fig.savefig(FIGURES / f"m4-{name}.png", dpi=165)
    plt.close(fig)


def _line(
    ax, frame: pd.DataFrame, x: str, y: str, label: str, color: str
) -> None:
    summary = frame.groupby(x)[y].agg(["mean", "std"]).sort_index()
    center, spread = summary["mean"], summary["std"].fillna(0)
    ax.plot(
        summary.index,
        center,
        marker="o",
        label=label,
        color=color,
        linewidth=1.6,
    )
    ax.fill_between(
        summary.index,
        center - spread,
        center + spread,
        color=color,
        alpha=0.12,
    )


def _sweep_axis(ax, x: str, values) -> None:
    if x == "epsilon":
        ax.set_xscale("log")
        ax.set_xticks(
            sorted(set(values)),
            labels=[f"{value:.0e}" for value in sorted(set(values))],
        )
        ax.invert_xaxis()
        ax.set_xlabel("Additive probability smoothing (epsilon)")
    else:
        ax.set_xticks(sorted(set(values)))
        ax.set_xlabel("Requested bins")
    ax.grid(axis="y", alpha=0.22)


def _rank_heatmaps(plt, ranking: pd.DataFrame) -> None:
    for dataset, title in DATASETS.items():
        fig, axes = plt.subplots(
            1, 2, figsize=(11.5, 9), layout="constrained", sharey=True
        )
        data = ranking[ranking["dataset"].eq(dataset)]
        order = (
            data[data["n_bins"].eq(20)]
            .groupby("feature")["rank"]
            .mean()
            .sort_values(kind="stable")
            .index
        )
        for ax, (strategy, label) in zip(
            axes, STRATEGIES.items(), strict=True
        ):
            ranks = (
                data[data["strategy"].eq(strategy)]
                .pivot_table(index="feature", columns="n_bins", values="rank")
                .loc[order]
            )
            image = ax.imshow(
                ranks, aspect="auto", cmap="viridis_r", vmin=1, vmax=len(order)
            )
            ax.set_xticks(range(len(ranks.columns)), ranks.columns)
            ax.set_yticks(range(len(order)), order, fontsize=8)
            ax.set(xlabel="Requested bins", title=label)
        fig.colorbar(
            image, ax=axes, label="Mean rank across five training splits"
        )
        fig.suptitle(f"{title} feature ranks across KL histogram resolutions")
        _save(plt, fig, f"bin-rank-heatmap-{dataset}")


def _selected_scores(plt, ranking: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    for ax, (dataset, strategy) in zip(
        axes.flat, product(DATASETS, STRATEGIES), strict=True
    ):
        data = ranking[
            ranking["dataset"].eq(dataset) & ranking["strategy"].eq(strategy)
        ]
        for name, color in zip(
            REPRESENTATIVES[dataset], list(COLORS.values()), strict=False
        ):
            _line(
                ax,
                data[data["feature"].eq(name)],
                "n_bins",
                "score",
                name,
                color,
            )
        ax.set(
            title=f"{DATASETS[dataset]} · {STRATEGIES[strategy]}",
            ylabel="Jeffreys divergence (nats)",
        )
        _sweep_axis(ax, "n_bins", data["n_bins"])
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(
        "KL scores for representative features across bin counts · mean ± SD"
    )
    _save(plt, fig, "bin-selected-scores")


def _stability(
    plt, summary: pd.DataFrame, pairs: pd.DataFrame, x: str
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    for i, (dataset, name) in enumerate(DATASETS.items()):
        for strategy, label in STRATEGIES.items():
            color = COLORS[f"kl_{strategy}"]
            within = summary[
                summary["dataset"].eq(dataset)
                & summary["strategy"].eq(strategy)
            ]
            between = pairs[
                pairs["dataset"].eq(dataset) & pairs["strategy"].eq(strategy)
            ]
            _line(axes[i, 0], within, x, "spearman_to_reference", label, color)
            _line(axes[i, 1], between, x, "spearman", label, color)
        for j, caption in enumerate(
            ("Against 20 bins, epsilon 1e-8", "Between training splits")
        ):
            ax = axes[i, j]
            ax.set(
                title=f"{name} · {caption}",
                ylabel="Spearman rank correlation",
                ylim=(None, 1.04),
            )
            _sweep_axis(ax, x, summary[x])
    axes[0, 0].legend(frameon=False)
    fig.suptitle("KL ranking stability · mean ± SD")
    _save(plt, fig, f"{x}-stability")


def _separation(plt, summary: pd.DataFrame, x: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (strategy, label) in zip(axes, STRATEGIES.items(), strict=True):
        data = summary[
            summary["dataset"].eq("synthetic")
            & summary["strategy"].eq(strategy)
        ]
        for group, color in (("informative", "#258375"), ("noise", "#9D4760")):
            _line(
                ax, data, x, f"{group}_score_median", group.capitalize(), color
            )
        ax.set(title=label, ylabel="Median feature score (nats)")
        _sweep_axis(ax, x, data[x])
        ax.legend(frameon=False)
    fig.suptitle(
        "Synthetic informative and independent-noise scores · split mean ± SD"
    )
    _save(plt, fig, f"{x}-informative-noise")


def _sensitivity_extra(
    plt, summary: pd.DataFrame, controlled: pd.DataFrame
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (dataset, name) in zip(axes, DATASETS.items(), strict=True):
        for strategy, label in STRATEGIES.items():
            data = summary[
                summary["dataset"].eq(dataset)
                & summary["strategy"].eq(strategy)
            ].assign(runtime_ms=lambda rows: 1000 * rows["ranking_seconds"])
            _line(
                ax,
                data,
                "n_bins",
                "runtime_ms",
                label,
                COLORS[f"kl_{strategy}"],
            )
        ax.set(
            title=name,
            ylabel="Ranking and diagnostics time (ms)",
            ylim=(0, None),
        )
        _sweep_axis(ax, "n_bins", summary["n_bins"])
        ax.legend(frameon=False)
    fig.suptitle("KL sensitivity runtime by bin count · split mean ± SD")
    _save(plt, fig, "bin-runtime")

    data = controlled[controlled["sweep"].eq("epsilon")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for ax, (case, frame) in zip(
        axes, data.groupby("case", sort=False), strict=True
    ):
        for strategy, part in frame.groupby("strategy", sort=False):
            ax.plot(
                part["epsilon"],
                part["score_nats"],
                marker="o",
                label=STRATEGIES[strategy],
                color=COLORS[f"kl_{strategy}"],
            )
        ax.set(
            title=case.replace("_", " ").capitalize(),
            ylabel="Jeffreys divergence (nats)",
        )
        _sweep_axis(ax, "epsilon", frame["epsilon"])
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Smoothing sensitivity on controlled sparse and disjoint distributions"
    )
    _save(plt, fig, "epsilon-controlled")

    data = controlled[controlled["sweep"].eq("bins")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    for ax, metric, label in zip(
        axes,
        ("effective_bins", "score_nats"),
        ("Effective bins", "Jeffreys divergence (nats)"),
        strict=True,
    ):
        for strategy, frame in data.groupby("strategy", sort=False):
            ax.plot(
                frame["n_bins"],
                frame[metric],
                marker="o",
                label=STRATEGIES[strategy],
                color=COLORS[f"kl_{strategy}"],
            )
        ax.set_ylabel(label)
        _sweep_axis(ax, "n_bins", data["n_bins"])
    axes[0].legend(frameon=False)
    fig.suptitle("Quantile-edge collapse can hide a rare class-specific value")
    _save(plt, fig, "bin-controlled-collapse")


def _annotate_heatmap(
    ax, matrix: np.ndarray, *, precision: int, threshold: float
) -> None:
    for row, column in np.ndindex(matrix.shape):
        value = matrix[row, column]
        ax.text(
            column,
            row,
            f"{value:.{precision}f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if value < threshold else "black",
        )


def _method_heatmaps(
    plt, categories: pd.DataFrame, correlations: pd.DataFrame
) -> None:
    order = (
        "mean_shift",
        "variance_shift",
        "shape_shift",
        "skewed",
        "redundant",
        "outlier_signal",
        "outlier_noise",
        "constant",
        "noise",
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(11.9, 5.6), layout="constrained", sharey=True
    )
    for ax, statistic in zip(axes, ("mean_rank", "median_rank"), strict=True):
        ranks = categories.pivot_table(
            index="category", columns="method", values=statistic
        ).loc[list(order), list(METHODS)]
        image = ax.imshow(
            ranks, cmap="viridis", vmin=1, vmax=30, aspect="auto"
        )
        ax.set_xticks(
            range(len(METHODS)),
            [LABELS[m] for m in METHODS],
            rotation=34,
            ha="right",
        )
        ax.set_yticks(range(len(order)), [s.replace("_", " ") for s in order])
        ax.set_title(
            "Mean category ranks"
            if statistic == "mean_rank"
            else "Median category ranks"
        )
        _annotate_heatmap(ax, ranks.to_numpy(), precision=1, threshold=18.0)
    fig.colorbar(image, ax=axes, label="Average across five training splits")
    fig.suptitle(
        "Synthetic feature-category ranks by selector · lower is better"
    )
    _save(plt, fig, "feature-category-ranks")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), layout="constrained")
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        averages = (
            correlations[correlations["dataset"].eq(dataset)]
            .groupby(["method_a", "method_b"])["spearman"]
            .mean()
        )
        matrix = np.eye(len(METHODS))
        for (a, b), value in averages.items():
            i, j = METHODS.index(a), METHODS.index(b)
            matrix[i, j] = matrix[j, i] = value
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="viridis")
        ax.set_xticks(
            range(len(METHODS)),
            [LABELS[m] for m in METHODS],
            rotation=35,
            ha="right",
        )
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set_title(title)
        _annotate_heatmap(ax, matrix, precision=2, threshold=0.12)
    fig.colorbar(
        image, ax=axes, label="Mean Spearman correlation across splits"
    )
    fig.suptitle("Agreement between training feature rankings")
    _save(plt, fig, "method-correlation")


def _classifier_plots(
    plt, summary: pd.DataFrame, ranking: pd.DataFrame
) -> None:
    for metric, label in (("f1", "F1"), ("roc_auc", "ROC-AUC")):
        fig, axes = plt.subplots(
            1, 2, figsize=(11.5, 5.2), layout="constrained"
        )
        for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
            data = summary[summary["dataset"].eq(dataset)]
            for method, name in LABELS.items():
                rows = data[data["method"].eq(method)].sort_values("k")
                mean, sd = rows[f"{metric}_mean"], rows[f"{metric}_std"]
                if method == "all_features":
                    ax.axhline(
                        mean.iloc[0],
                        color=COLORS[method],
                        linestyle="--",
                        label=name,
                    )
                    ax.axhspan(
                        mean.iloc[0] - sd.iloc[0],
                        mean.iloc[0] + sd.iloc[0],
                        color=COLORS[method],
                        alpha=0.07,
                    )
                else:
                    ax.errorbar(
                        rows["k"],
                        mean,
                        yerr=sd,
                        marker="o",
                        markersize=3.5,
                        color=COLORS[method],
                        label=name,
                        linewidth=1.3,
                        capsize=2,
                    )
            ax.set(
                title=title,
                xlabel="Selected features (k)",
                ylabel=label,
                xticks=TOP_K,
                ylim=(None, 1.02),
            )
            ax.grid(axis="y", alpha=0.22)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, names, loc="outside lower center", ncols=4, frameon=False
        )
        fig.suptitle(
            f"Held-out Random Forest {label} · class 1 · split mean ± SD"
        )
        _save(plt, fig, f"classifier-{metric}")

    timings = ranking.drop_duplicates(["dataset", "seed", "method"])
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.9), layout="constrained", sharey=True, sharex=True
    )
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        stats = (
            1000
            * timings[timings["dataset"].eq(dataset)]
            .groupby("method")["selection_seconds"]
            .agg(["mean", "std"])
            .loc[list(METHODS)]
        )
        for i, method in enumerate(METHODS):
            ax.errorbar(
                stats.at[method, "mean"],
                i,
                xerr=stats.at[method, "std"],
                fmt="o",
                color=COLORS[method],
                capsize=3,
            )
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.set(
            title=title, xlabel="Ranking runtime (ms, log scale)", xscale="log"
        )
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    fig.suptitle("Training feature-ranking runtime · split mean ± SD")
    _save(plt, fig, "selection-runtime")


def _export_descriptives(
    bin_summary: pd.DataFrame,
    epsilon: pd.DataFrame,
    stability: pd.DataFrame,
    categories: pd.DataFrame,
) -> None:
    """Persist descriptive means and sample SDs alongside individual rows."""
    sweeps = pd.concat(
        [bin_summary.assign(sweep="bins"), epsilon.assign(sweep="epsilon")]
    )
    sweep_keys = ["sweep", "dataset", "strategy", "n_bins", "epsilon"]
    studies = (
        (
            "sensitivity-aggregate",
            sweeps,
            sweep_keys,
            sweeps.columns.difference([*sweep_keys, "seed"]).tolist(),
        ),
        (
            "sensitivity-stability-summary",
            stability,
            sweep_keys,
            ["spearman", *[f"jaccard_top_{k}" for k in TOP_K]],
        ),
        (
            "synthetic-category-summary",
            categories,
            ["method", "category"],
            ["mean_rank", "median_rank"],
        ),
        (
            "synthetic-top-k-summary",
            _load("synthetic-top-k"),
            ["method", "k"],
            ["informative_precision", "informative_recall", "noise_count"],
        ),
        (
            "method-stability-summary",
            _load("method-stability"),
            ["dataset", "method"],
            ["spearman", "jaccard_top_10"],
        ),
    )
    for name, frame, keys, metrics in studies:
        result = frame.groupby(keys)[metrics].agg(["mean", "std"])
        result.columns = [
            f"{metric}_{stat}" for metric, stat in result.columns
        ]
        write_table(name, result.reset_index())

    by_split = _load("classifier-split-means")
    keys, metrics = ["dataset", "seed"], ["f1", "roc_auc"]
    baseline = (
        by_split[by_split["method"].eq("all_features")]
        .set_index(keys)[metrics]
        .add_suffix("_all")
    )
    delta = by_split[~by_split["method"].eq("all_features")].join(
        baseline, on=keys, validate="many_to_one"
    )
    for name in metrics:
        delta[f"{name}_delta_from_all"] = delta[name] - delta[f"{name}_all"]
    write_table(
        "classifier-deltas",
        delta[
            [
                *keys,
                "method",
                "k",
                *[f"{name}_delta_from_all" for name in metrics],
            ]
        ],
    )


def main() -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(gettempdir()) / "kl-selection-mpl")
    )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    bin_ranks = _load("bin-sensitivity-rankings")
    bin_summary = _load("bin-sensitivity-summary")
    epsilon = _load("epsilon-sensitivity-summary")
    stability = _load("sensitivity-stability")
    categories = _load("synthetic-ground-truth")
    _export_descriptives(bin_summary, epsilon, stability, categories)
    _rank_heatmaps(plt, bin_ranks)
    _selected_scores(plt, bin_ranks)
    for key, sweep, summary in (
        ("n_bins", "bins", bin_summary),
        ("epsilon", "epsilon", epsilon),
    ):
        _stability(plt, summary, stability[stability["sweep"].eq(sweep)], key)
        _separation(plt, summary, key)
    _sensitivity_extra(plt, bin_summary, _load("sensitivity-controlled"))
    _method_heatmaps(plt, categories, _load("ranking-correlations"))
    _classifier_plots(
        plt, _load("classifier-summary"), _load("alternative-method-rankings")
    )


if __name__ == "__main__":
    main()
