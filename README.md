# KL Divergence Feature Selection

This iCog Labs AI internship project ranks numerical features for binary
classification by comparing their class-conditional distributions. It tests
whether distribution-based ranking recovers changes in variance, shape, and
skew, and whether the selected features help a held-out classifier.

Start with the [executed demonstration notebook](notebooks/kl_feature_selection.ipynb).
It runs a small live example and loads the recorded experimental results.
See also the [written theory](docs/theory.md), [final report](docs/final-report.md),
and [results tables and figures](results/).

## Main findings

- The NumPy/pandas implementation agreed with SciPy within `7.105e-15` nats in
  the recorded robustness checks. Both KL variants ranked synthetic variance
  and shape shifts ahead of ANOVA F. [Robustness](results/tables/m3-robustness.csv) · [Category rankings](results/tables/m4-synthetic-category-summary.csv)
- With 15 of 30 synthetic features, both KL variants raised mean F1 from
  **0.8396 to 0.8450** and ROC-AUC from **0.9118 to 0.9155**. On Wisconsin,
  quantile KL at 10 features raised mean ROC-AUC from **0.9872 to 0.9891**
  and reduced mean F1 from **0.9669 to 0.9626**. [Split means and standard deviations](results/tables/m4-classifier-summary.csv)
- The 50,000 × 1,000 float32 CPU stress test ranked every feature with finite
  scores. Median times were **7.797 s** for equal width and **13.487 s** for
  quantiles, with peak RSS of **345.54 MiB** and **345.12 MiB**, respectively.
  [Stress measurements](results/tables/m3-stress-benchmark.csv)

![Held-out Random Forest F1 versus feature budget for synthetic and Wisconsin datasets](results/figures/m4-classifier-f1.png)

## How the score works

The estimator fits equal-width or quantile edges on pooled training values.
It normalizes counts within each class, adds epsilon in probability space, and
renormalizes. For the resulting PMFs $P$ and $Q$, the score is the unhalved
Jeffreys divergence, measured in nats.

$$
J(P,Q)=D_{\mathrm{KL}}(P\|Q)+D_{\mathrm{KL}}(Q\|P)
      =\sum_i(P_i-Q_i)(\log P_i-\log Q_i).
$$

The public functions are [`estimate_distributions`](src/distributions.py),
[`symmetric_kl`](src/divergence.py), and [`rank_features`](src/selector.py).
The core uses only NumPy and pandas for numerical work. The [theory answers](docs/theory.md)
explain the validation policy, probability smoothing, and the binning trade-off.

## Install and try it

From the repository root, use Python 3.14 and install the pinned dependencies.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Fit the selector on training rows and use the fitted projection on test rows.

```python
from sklearn.model_selection import train_test_split

from src.datasets import generate_synthetic_dataset
from src.selector import KLFeatureSelector

X, y, _ = generate_synthetic_dataset()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
selector = KLFeatureSelector(k=15, n_bins=20, strategy="equal_width")
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
print(selector.ranking_.head())
```

## Datasets and evaluation

| Dataset | Size | Use |
| --- | ---: | --- |
| Synthetic | 10,000 × 30 | Balanced classes and metadata for known signals, redundant copies, and controls |
| Wisconsin Breast Cancer | 569 × 30 | Real-valued features with `0` malignant and `1` benign |
| Stress | 50,000 × 1,000 | Reproducible float32 generation and CPU profiling |

The comparative benchmark used stratified 80/20 splits with seeds 42–46,
training-only feature selection, a fixed Random Forest, and budgets of 3, 5,
10, 15, and 20 features. It compared both KL strategies with MI, ANOVA F, KS,
random subsets, and all features. The sensitivity sweeps used training rows
only. The held-out reference configuration was 20 bins with `epsilon=1e-8`.
[Protocol metadata](results/tables/m4-protocol.json) · [Final experimental report](docs/final-report.md)

## Reproduce the results

Execute the demonstration from a fresh kernel and save its outputs.

```sh
python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=120 --ExecutePreprocessor.record_timing=False \
    notebooks/kl_feature_selection.ipynb
```

In a managed environment, the local kernel needs loopback socket access. To
use temporary Jupyter directories instead of home-directory configuration,
set `JUPYTER_CONFIG_DIR`, `JUPYTER_RUNTIME_DIR`, `JUPYTER_DATA_DIR`, and
`IPYTHONDIR` to writable paths before running the command.

The full experiments regenerate the recorded tables and plots. Reuse the
same M4 checkpoint directory to resume an interrupted run.

```sh
python -m scripts.smoke_m2
python -W error -m scripts.robustness_m3
python -m scripts.benchmark_m3
M4_CHECKPOINTS=$(mktemp -d)
for seed in 42 43 44 45 46; do
    python -W error -m scripts.benchmark_m4 --checkpoint-dir "$M4_CHECKPOINTS" --seed "$seed"
done
python -W error -m scripts.benchmark_m4 --checkpoint-dir "$M4_CHECKPOINTS"
python -W error -m scripts.sensitivity_m4
python -W error -m scripts.plot_m4
```

Run the submission checks with the same environment.

```sh
python -m pytest -W error
python -m ruff check .
python -m ruff format --check .
```

## Repository guide

| Path | Contents |
| --- | --- |
| [src/](src/) | Datasets, KL implementation, fitted selector, benchmark adapters |
| [notebooks/](notebooks/) | Executed presentation notebook |
| [scripts/](scripts/) | Experiment and plotting entry points |
| [results/](results/) | Measured CSVs, figures, and environment metadata |
| [tests/](tests/) | Numerical, leakage, robustness, and reproducibility checks |
| [docs/](docs/) | [Theory](docs/theory.md), [final report](docs/final-report.md), [submission checklist](docs/submission-checklist.md), and [implementation plan](docs/implementation-plan.md) |

## Limitations

Histogram scores depend on binning, smoothing, and sample size. Extreme values
can stretch equal-width bins, while repeated values can collapse quantile
edges. Univariate ranking can miss interaction-only signals and favor redundant
features. The study covers binary targets, two datasets, one classifier family,
and overlapping splits. Validate configuration choices on fresh data.
