# KL Divergence Feature Selection

This iCog Labs AI internship project ranks numerical features by symmetric
Kullback–Leibler (KL) divergence between their class-conditional distributions.
M4 compares KL rankings with Mutual Information, ANOVA F-test, and
Kolmogorov–Smirnov, using training-only feature selection and held-out
Random Forest evaluation. The earlier milestones include fitted top-k
selection, robustness checks, and a full CPU stress benchmark.

## Setup

The pinned environment was verified with Python 3.14. From the repository root,
activate the supplied `.venv` or recreate it with `python3.14 -m venv .venv`.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -W error
python -m ruff check .
python -m ruff format --check .
```

## Datasets

All loaders return a pandas feature DataFrame and an aligned binary target
Series. The synthetic generator also returns a metadata DataFrame indexed by
feature name, with the family, generating process, and expected informativeness.

| Function in `src.datasets` | Default dimensions | Contents |
| --- | ---: | --- |
| `generate_synthetic_dataset()` | 10,000 × 30 | Balanced classes. Three features each for mean, variance, shape, skew, and redundancy. Two outlier features, one constant, and 12 independent noise features. |
| `load_wisconsin_breast_cancer()` | 569 × 30 | Original scikit-learn feature names and labels. `0` is malignant (212) and `1` is benign (357). |
| `generate_stress_dataset()` | 50,000 × 1,000 | Balanced classes with a mean shift in the first 10 columns and independent noise in the rest. The float32 matrix uses 200 MB (about 191 MiB) for feature values. |

Both generators use a local NumPy random generator with seed `42` by default.
Pass an explicit seed for another reproducible run and use the pinned versions
to reproduce exact values. Generated datasets belong under the ignored `data/`
directory if saved locally. Tests exercise the stress generator at reduced size.

## KL ranking API

| Function | Output |
| --- | --- |
| `src.distributions.estimate_distributions(feature, target, n_bins=20, *, strategy="equal_width", epsilon=1e-8)` | Two float64 probability vectors `(P, Q)` on pooled edges for classes 0 and 1. |
| `src.divergence.symmetric_kl(p, q)` | Jeffreys divergence in nats, the sum of the two directional KL divergences. |
| `src.selector.rank_features(X, y, n_bins=20, *, strategy="equal_width", epsilon=1e-8)` | DataFrame with `feature`, `score`, and one-based `rank`. Ties retain input column order. |
| `src.selector.KLFeatureSelector(k, n_bins=20, *, strategy="equal_width", epsilon=1e-8)` | Fitted top-k projection for DataFrames and arrays. |

Pass **training data only** to `rank_features`. Use `strategy="equal_width"`
or `strategy="quantile"`. Labels must be aligned 0/1 values with both classes
present. For each feature, missing values and infinities are excluded together
with their labels. Ranking raises an error naming the feature if this leaves
either class empty. The [theory and validation guide](docs/theory.md) details
the estimator, input requirements, and limits.

```python
from src.selector import KLFeatureSelector

selector = KLFeatureSelector(k=10, strategy="quantile")
selected_train = selector.fit_transform(X_train, y_train)
selected_test = selector.transform(X_test)
```

`fit` returns the selector and stores `ranking_`, `selected_features_`,
`selected_indices_`, `selected_scores_`, `n_features_in_`, and
`feature_names_in_`. Selection follows rank order. For a fitted DataFrame,
`transform` accepts the original column names in any order and preserves the
row index. For a fitted array it requires the fitted width and assumes the
same column positions. Transform projects columns and leaves their values and
missing entries as supplied.

## Reproduce the experiments

Run the [M2 smoke experiment](results/m2-smoke.md) with the pinned environment
to reproduce the training splits, rankings, and SciPy comparisons. The M3
commands regenerate the robustness results and incompatible-bin figure, then
the CPU stress benchmark, scaling plots, and machine metadata.

```sh
python -m scripts.smoke_m2
python -m scripts.robustness_m3
python -m scripts.benchmark_m3
```

See the [M3 completion report](results/m3-report.md) for the recorded runs and
artifact links. The benchmark generates one dataset at a time in an isolated
worker and uses up to 200 MB of float32 feature payload per dataset. RSS also
includes the Python process, loaded libraries, and ranking allocations.

M4 runs five shared stratified 80/20 splits, with seeds 42 through 46. The
primary benchmark prespecifies 20 bins and epsilon `1e-8`. The separate
sensitivity runner measures rankings and stability using training rows only.
Generate plots and additional descriptive tables from the two recorded runs.

```sh
M4_CHECKPOINTS=$(mktemp -d)
for seed in 42 43 44 45 46; do
    python -W error -m scripts.benchmark_m4 --checkpoint-dir "$M4_CHECKPOINTS" --seed "$seed"
done
python -W error -m scripts.benchmark_m4 --checkpoint-dir "$M4_CHECKPOINTS"
python -W error -m scripts.sensitivity_m4
python -W error -m scripts.plot_m4
```

If a run is interrupted, reuse the same temporary directory to resume from
completed splits. The command without `--seed` assembles the final tables.

`src.benchmarks.rank_method(X_train, y_train, method, ...)` returns the common
`feature`, `score`, `rank` schema for `kl_equal_width`, `kl_quantile`,
`mutual_information`, `anova_f`, and `ks`. The [M4 experimental report](results/m4-report.md)
documents the protocol, observed results, and artifact locations.

See the [implementation plan](docs/implementation-plan.md) for milestones and
acceptance criteria.
