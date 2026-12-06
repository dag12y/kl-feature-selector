"""Run prespecified held-out M4 benchmarks and save per-split evidence."""

import argparse
import hashlib
import json
import platform
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.benchmarks import METHODS, rank_method
from src.datasets import (
    generate_synthetic_dataset,
    load_wisconsin_breast_cancer,
)

SEEDS = (42, 43, 44, 45, 46)
TOP_K = (3, 5, 10, 15, 20)
N_BINS = 20
EPSILON = 1e-8
RANDOM_DRAWS = 5
FOREST = {
    "n_estimators": 64,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "n_jobs": 1,
}
TABLES = Path("results/tables")
METRICS = (
    "f1",
    "roc_auc",
    "accuracy",
    "precision",
    "recall",
    "malignant_f1",
    "malignant_recall",
    "selection_seconds",
    "training_seconds",
)


@dataclass(frozen=True)
class Split:
    dataset: str
    seed: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    metadata: pd.DataFrame | None = None


def splits() -> Iterator[Split]:
    """Generate the same stratified partitions for every experiment."""
    synthetic = generate_synthetic_dataset()
    wisconsin = (*load_wisconsin_breast_cancer(), None)
    for name, (X, y, metadata) in (
        ("synthetic", synthetic),
        ("wisconsin", wisconsin),
    ):
        for seed in SEEDS:
            train, test = train_test_split(
                np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed
            )
            yield Split(
                name,
                seed,
                X.iloc[train],
                X.iloc[test],
                y.iloc[train],
                y.iloc[test],
                metadata,
            )


def write_table(name: str, rows: pd.DataFrame | list[dict]) -> None:
    """Write a reproducible CSV with explicit line endings."""
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        TABLES / f"m4-{name}.csv", index=False, lineterminator="\n"
    )


def spearman(left: pd.DataFrame, right: pd.DataFrame) -> float:
    """Align features and use average ranks for tied scores."""
    a = left.set_index("feature")["score"].rank(method="average")
    b = (
        right.set_index("feature")["score"]
        .rank(method="average")
        .reindex(a.index)
    )
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(a.corr(b))


def jaccard(left: pd.DataFrame, right: pd.DataFrame, k: int) -> float:
    """Compare deterministic top-k selections by intersection over union."""
    a, b = (set(frame["feature"].head(k)) for frame in (left, right))
    return len(a & b) / len(a | b)


def _held_out_metrics(
    split: Split, names: set, method: str, draw: int, selection: float
) -> dict:
    # Use original columns in every model so only the subset changes.
    columns = [name for name in split.X_train.columns if name in names]
    X_train = split.X_train.loc[:, columns]
    X_test = split.X_test.loc[:, columns]
    classifier = RandomForestClassifier(**FOREST, random_state=split.seed)
    started = perf_counter()
    classifier.fit(X_train, split.y_train)
    training = perf_counter() - started
    predicted = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)[:, 1]
    actual = split.y_test
    row = {
        "dataset": split.dataset,
        "seed": split.seed,
        "method": method,
        "k": len(columns),
        "draw": draw,
        "selected_features": json.dumps(columns),
        "selection_seconds": selection,
        "training_seconds": training,
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probabilities),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "malignant_f1": None,
        "malignant_recall": None,
    }
    if split.dataset == "wisconsin":
        row["malignant_f1"] = f1_score(
            actual, predicted, pos_label=0, zero_division=0
        )
        row["malignant_recall"] = recall_score(
            actual, predicted, pos_label=0, zero_division=0
        )
    return row


def benchmark_split(
    split: Split,
    *,
    methods: tuple[str, ...] = METHODS,
    budgets: tuple[int, ...] = TOP_K,
    random_draws: int = RANDOM_DRAWS,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Rank training data once per method and reuse rankings at each budget."""
    rankings, runs = {}, []
    for method in methods:
        started = perf_counter()
        ranking = rank_method(
            split.X_train,
            split.y_train,
            method,
            seed=split.seed,
            n_bins=N_BINS,
            epsilon=EPSILON,
        )
        selection = perf_counter() - started
        rankings[method] = ranking.assign(selection_seconds=selection)
        for k in budgets:
            selected = set(ranking["feature"].head(k))
            runs.append(
                _held_out_metrics(split, selected, method, 0, selection)
            )

    columns = split.X_train.columns.to_numpy()
    for k in budgets:
        for draw in range(1, random_draws + 1):
            rng = np.random.default_rng(
                np.random.SeedSequence([split.seed, k, draw])
            )
            started = perf_counter()
            selected = set(rng.choice(columns, size=k, replace=False))
            selection = perf_counter() - started
            runs.append(
                _held_out_metrics(split, selected, "random", draw, selection)
            )
    runs.append(_held_out_metrics(split, set(columns), "all_features", 0, 0.0))
    return rankings, runs


def aggregate_runs(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average draws within splits, then summarize across splits."""
    keys = ["dataset", "method", "k"]
    by_split = runs.groupby([*keys, "seed"], sort=False)
    split_means = (
        by_split[list(METRICS)]
        .mean()
        .join(by_split.size().rename("draws"))
        .reset_index()
    )
    groups = split_means.groupby(keys, sort=False)
    statistics = groups[list(METRICS)].agg(["mean", "std"])
    statistics.columns = [
        f"{metric}_{statistic}" for metric, statistic in statistics.columns
    ]
    return split_means, statistics.join(
        groups.size().rename("n_splits")
    ).reset_index()


def _ground_truth(
    ranking: pd.DataFrame, metadata: pd.DataFrame
) -> tuple[list[dict], list[dict]]:
    detail = ranking.join(metadata, on="feature")
    categories = detail["family"].mask(
        detail["family"].eq("outlier"), detail["feature"]
    )
    by_category = detail.groupby(categories)["rank"].agg(
        ["mean", "median", "size"]
    )
    categories_rows = (
        by_category.rename(
            columns={
                "mean": "mean_rank",
                "median": "median_rank",
                "size": "features",
            }
        )
        .rename_axis("category")
        .reset_index()
        .to_dict("records")
    )
    total_signal = int(detail["expected_informative"].sum())
    selections = []
    for k in TOP_K:
        top = detail.head(k)
        signals = int(top["expected_informative"].sum())
        noise = top.loc[top["family"].eq("noise"), "feature"].tolist()
        selections.append(
            {
                "k": k,
                "informative_features": signals,
                "informative_precision": signals / k,
                "informative_recall": signals / total_signal,
                "noise_count": len(noise),
                "noise_features": json.dumps(noise),
            }
        )
    return categories_rows, selections


def _manifest(split: Split) -> dict:
    row = {"dataset": split.dataset, "seed": split.seed}
    for name, labels in (("train", split.y_train), ("test", split.y_test)):
        row[f"{name}_rows"] = len(labels)
        row[f"{name}_class_1"] = int(labels.sum())
        row[f"{name}_index_sha256"] = hashlib.sha256(
            labels.index.to_numpy(dtype="<i8").tobytes()
        ).hexdigest()
    return row


def _run_or_resume(
    split: Split, directory: Path | None
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    if directory is None:
        return benchmark_split(split)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split.dataset}-{split.seed}.json"
    signature = {
        "manifest": _manifest(split),
        "forest": FOREST,
        "methods": list(METHODS),
        "n_bins": N_BINS,
        "epsilon": EPSILON,
        "top_k": list(TOP_K),
        "random_draws": RANDOM_DRAWS,
    }
    if path.is_file():
        payload = json.loads(path.read_text())
        if payload["configuration"] != signature:
            raise ValueError(f"Checkpoint configuration differs at {path}")
        return {
            method: pd.DataFrame(rows)
            for method, rows in payload["rankings"].items()
        }, payload["runs"]

    rankings, runs = benchmark_split(split)
    payload = {
        "configuration": signature,
        "runs": runs,
        "rankings": {
            method: rank.to_dict("records")
            for method, rank in rankings.items()
        },
    }
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
        json.dump(payload, stream, allow_nan=False)
        stream.write("\n")
        pending = Path(stream.name)
    pending.replace(path)
    return rankings, runs


def run_primary(checkpoint_dir: Path | None = None) -> None:
    """Save rankings, classifier metrics, and descriptive comparisons."""
    rankings, runs, category_results, recoveries, correlations, manifest = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    history = {}
    for split in splits():
        by_method, individual = _run_or_resume(split, checkpoint_dir)
        manifest.append(_manifest(split))
        runs.extend(individual)
        history[split.dataset, split.seed] = by_method
        identity = {"dataset": split.dataset, "seed": split.seed}
        for method, ranking in by_method.items():
            rankings.append(ranking.assign(**identity, method=method))
            if split.metadata is not None:
                categories, top = _ground_truth(ranking, split.metadata)
                category_results.extend(
                    [
                        {**identity, "method": method, **row}
                        for row in categories
                    ]
                )
                recoveries.extend(
                    [{**identity, "method": method, **row} for row in top]
                )
        for left, right in combinations(METHODS, 2):
            correlations.append(
                {
                    **identity,
                    "method_a": left,
                    "method_b": right,
                    "spearman": spearman(by_method[left], by_method[right]),
                }
            )
        print(
            f"Benchmarked {split.dataset}, seed {split.seed}",
            flush=True,
        )

    ranked = pd.concat(rankings, ignore_index=True)
    individual = pd.DataFrame(runs)
    split_means, aggregate = aggregate_runs(individual)
    stability = []
    for dataset in ("synthetic", "wisconsin"):
        for method in METHODS:
            for a, b in combinations(SEEDS, 2):
                left, right = (
                    history[dataset, a][method],
                    history[dataset, b][method],
                )
                stability.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "seed_a": a,
                        "seed_b": b,
                        "spearman": spearman(left, right),
                        "jaccard_top_10": jaccard(left, right, 10),
                    }
                )

    write_table("splits", manifest)
    write_table("alternative-method-rankings", ranked)
    write_table("method-stability", stability)
    write_table("ranking-correlations", correlations)
    write_table("synthetic-ground-truth", category_results)
    write_table("synthetic-top-k", recoveries)
    write_table("classifier-runs", individual)
    write_table("classifier-split-means", split_means)
    write_table("classifier-summary", aggregate)
    protocol = {
        "split_seeds": SEEDS,
        "test_fraction": 0.2,
        "top_k": TOP_K,
        "random_draws_per_split_and_k": RANDOM_DRAWS,
        "primary_kl": {"n_bins": N_BINS, "epsilon": EPSILON},
        "random_forest": FOREST,
        "positive_class": 1,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "matplotlib",
                "threadpoolctl",
            )
        },
    }
    (TABLES / "m4-protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Save and reuse intermediate results for each split",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        help="Checkpoint one seed on both datasets and exit",
    )
    args = parser.parse_args()
    if args.seed is not None and args.checkpoint_dir is None:
        parser.error("--seed requires --checkpoint-dir")
    with threadpool_limits(limits=1):
        if args.seed is None:
            run_primary(args.checkpoint_dir)
        else:
            for split in splits():
                if split.seed == args.seed:
                    _run_or_resume(split, args.checkpoint_dir)
                    print(
                        f"Checkpointed {split.dataset}, seed {split.seed}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
