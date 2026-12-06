"""Benchmark M3 ranking on CPU in a fresh process per shape and strategy."""

import argparse
import cProfile
import csv
import json
import os
import platform
import pstats
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import gettempdir
from time import perf_counter

SHAPES = (
    (10_000, 100),
    (10_000, 500),
    (10_000, 1000),
    (25_000, 1000),
    (50_000, 1000),
)
STRATEGIES = ("equal_width", "quantile")
N_BINS = 20
REPEATS = 3
THREAD_ENV = {
    key: "1"
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
}
RESULTS = Path("results")


def _rss_mib() -> float:
    """Read peak process RSS, accounting for Linux and macOS units."""
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def _worker(rows: int, features: int, strategy: str) -> dict:
    import numpy as np

    from src.datasets import DEFAULT_SEED, generate_stress_dataset
    from src.selector import rank_features

    baseline = _rss_mib()
    started = perf_counter()
    X, y = generate_stress_dataset(rows, features, seed=DEFAULT_SEED)
    generation = perf_counter() - started
    generated_rss = _rss_mib()
    payload_bytes = int(X.memory_usage(index=False, deep=True).sum())
    dtype = str(X.dtypes.iloc[0])
    if dtype != "float32" or payload_bytes != rows * features * 4:
        raise RuntimeError("Unexpected stress dataset dtype or payload")

    trials = []
    warmup_ranking = None
    for run in range(REPEATS + 1):
        started = perf_counter()
        ranking = rank_features(X, y, N_BINS, strategy=strategy)
        seconds = perf_counter() - started
        peak_rss = _rss_mib()
        scores = ranking["score"].to_numpy(copy=False)
        finite = int(np.count_nonzero(np.isfinite(scores)))
        complete = finite == features and set(ranking["feature"]) == set(
            X.columns
        )
        if not complete:
            raise RuntimeError(
                f"Incomplete ranking for {(rows, features, strategy)}"
            )
        if warmup_ranking is None:
            warmup_ranking = ranking
        elif not ranking.equals(warmup_ranking):
            raise RuntimeError("Repeated ranking differs from warmup")
        trials.append(
            {
                "rows": rows,
                "features": features,
                "strategy": strategy,
                "requested_bins": N_BINS,
                "seed": DEFAULT_SEED,
                "dtype": dtype,
                "payload_bytes": payload_bytes,
                "generation_seconds": generation,
                "baseline_peak_rss_mib": baseline,
                "generated_peak_rss_mib": generated_rss,
                "run": "warmup" if run == 0 else run,
                "ranking_seconds": seconds,
                "features_per_second": features / seconds,
                "peak_rss_mib": peak_rss,
                "finite_scores": finite,
                "minimum_score": float(scores.min()),
                "median_score": float(np.median(scores)),
                "maximum_score": float(scores.max()),
                "all_features_ranked": complete,
            }
        )

    elapsed = median(row["ranking_seconds"] for row in trials[1:])
    summary = dict(
        trials[-1],
        run="median",
        ranking_seconds=elapsed,
        features_per_second=features / elapsed,
    )
    trials.append(summary)

    profile = []
    if (rows, features) == SHAPES[-1]:
        # Profiling runs after reading every timed run's peak RSS.
        profiler = cProfile.Profile()
        profiler.runcall(rank_features, X, y, N_BINS, strategy=strategy)
        stats = pstats.Stats(profiler).strip_dirs().stats
        for (file, line, function), (_, calls, own, cumulative, _) in sorted(
            stats.items(), key=lambda item: item[1][2], reverse=True
        )[:25]:
            profile.append(
                {
                    "strategy": strategy,
                    "function": function,
                    "location": f"{file}:{line}",
                    "calls": calls,
                    "self_seconds": own,
                    "cumulative_seconds": cumulative,
                }
            )
    return {"trials": trials, "profile": profile}


def _linux_value(path: str) -> str | None:
    file = Path(path)
    return file.read_text().strip() if file.is_file() else None


def _environment() -> dict:
    cpuinfo = _linux_value("/proc/cpuinfo") or ""
    cpu_model = next(
        (
            line.split(":", 1)[1].strip()
            for line in cpuinfo.splitlines()
            if line.startswith("model name")
        ),
        platform.processor() or platform.machine(),
    )
    return {
        "device": "CPU",
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "available_logical_cpus": os.process_cpu_count(),
        "platform": platform.platform(),
        "os_release": platform.freedesktop_os_release()
        if sys.platform == "linux"
        else {},
        "cgroup_cpu_max": _linux_value("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max_bytes": _linux_value("/sys/fs/cgroup/memory.max"),
        "host_memory_bytes": os.sysconf("SC_PHYS_PAGES")
        * os.sysconf("SC_PAGE_SIZE"),
        "python": platform.python_version(),
        "dependency_versions": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "matplotlib",
                "pytest",
                "ruff",
            )
        },
        "worker_thread_limits": THREAD_ENV,
        "requested_bins": N_BINS,
        "warmups_per_worker": 1,
        "measured_runs_per_worker": REPEATS,
        "process_isolation": "one sequential worker per shape and strategy",
        "strategies": STRATEGIES,
        "shapes": SHAPES,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_scaling(trials: list[dict]) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(gettempdir()) / "kl-selection-mpl")
    )
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    summaries = [run for run in trials if run["run"] == "median"]
    for key, ylabel, title, filename in (
        (
            "ranking_seconds",
            "Median ranking time (s)",
            "KL ranking runtime",
            "m3-runtime-scaling.png",
        ),
        (
            "peak_rss_mib",
            "Peak process RSS (MiB)",
            "KL ranking memory",
            "m3-memory-scaling.png",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for strategy in STRATEGIES:
            records = [row for row in summaries if row["strategy"] == strategy]
            ax.plot(
                range(len(records)),
                [row[key] for row in records],
                marker="o",
                label=strategy.replace("_", " "),
            )
        ax.set_xticks(
            range(len(SHAPES)),
            labels=[f"{rows:,} × {cols:,}" for rows, cols in SHAPES],
        )
        ax.set(
            xlabel="Rows × features",
            ylabel=ylabel,
            title=title,
            ylim=(0, None),
        )
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
        fig.savefig(RESULTS / "figures" / filename, dpi=170)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        rows, features, strategy = args.worker
        print(
            json.dumps(
                _worker(int(rows), int(features), strategy), allow_nan=False
            )
        )
        return

    trials, profile = [], []
    environment = _environment()
    for rows, features in SHAPES:
        for strategy in STRATEGIES:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.benchmark_m3",
                    "--worker",
                    str(rows),
                    str(features),
                    strategy,
                ],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, **THREAD_ENV},
            )
            output = json.loads(result.stdout)
            trials.extend(output["trials"])
            profile.extend(output["profile"])
            print(f"Completed {rows:,} × {features:,} {strategy}", flush=True)

    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    _write_csv(tables / "m3-scaling-benchmark.csv", trials)
    stress = [
        run for run in trials if (run["rows"], run["features"]) == SHAPES[-1]
    ]
    _write_csv(tables / "m3-stress-benchmark.csv", stress)
    _write_csv(tables / "m3-ranking-profile.csv", profile)
    (tables / "m3-environment.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )
    _plot_scaling(trials)


if __name__ == "__main__":
    main()
