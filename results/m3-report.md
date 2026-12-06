# M3 completion report

## Fitted selection and leakage

`KLFeatureSelector(k, n_bins=20, *, strategy="equal_width", epsilon=1e-8)`
uses `rank_features` once in `fit(X_train, y_train)`. `fit_transform` fits and
then projects the training columns. `transform(X)` only applies the stored
projection and accepts no target. Inspect `ranking_`, `selected_features_`,
`selected_indices_`, and `selected_scores_` for the fitted result.

The schema records the input kind, width, and DataFrame column names. A
DataFrame may reorder the fitted names and keeps its row index. Missing,
extra, or duplicate names and incompatible input kinds or dimensions raise
errors. A NumPy array uses the fitted positional order. The output follows
ranking order, including input-order ties. Regression tests mutate the
held-out labels and feature distributions, verify that the held-out ranking
itself changes, and check that fitted state and column selection stay fixed.
The tests also track the number of ranking calls and compare repeated fits.

## Robustness

The runner uses seed `42`, 20 requested bins, and probability smoothing with
`epsilon=1e-8`. It records effective bins, pooled empty bins, scores, the
SciPy error, and the observed outcome for each case and strategy. The
invalid-input checks record the documented exception and leave score fields
empty. [Robustness results](tables/m3-robustness.csv)

All 28 checks passed, including 22 valid-input checks with finite scores and six
expected exceptions. The largest absolute difference from SciPy was
`7.105e-15` nats, within `1e-6`. Constants and identical class frequencies at
a 1,000:1 imbalance scored zero. Disjoint classes scored `34.731514`
(equal width) and `32.236185` (quantile). Nearly constant features with a
representable class separation scored above `36.84` in both strategies.
The repeated-value example collapsed from 20 requested quantile bins to one
and scored zero. Equal width scored `0.290577` on the same feature. The
empty-bin example retained 18 empty equal-width intervals and all smoothed
probabilities were positive. The extreme-outlier and skew cases stayed
finite. Filtering NaN and infinity and explicitly removing the same rows
gave identical scores, as did swapping the class labels. Independent noise
scored `0.018797` and `0.008763` nats for equal width and quantile.

## Why class-specific histogram edges fail

For shared bins $B_i$, the two estimates refer to the same event
$X \in B_i$ under their respective class conditions. Independent edges use
events $X \in B_{0,i}$ and $X \in B_{1,i}$ in the same term. Matching the bin
index cannot make those intervals comparable. Translating a class can keep
its relative count vector identical while shifting its support completely.
The incorrect calculation is isolated in the experiment runner.
[Interval figure](figures/m3-misaligned-binning.png) ·
[Scores and edges](tables/m3-misaligned-binning.csv)

| Example | Independent bins (nats) | Shared bins (nats) |
| --- | ---: | ---: |
| Independent draws from the same standard normal | 0.176219 | 0.001423 |
| Separated classes with the same relative shape | 0.000000 | 35.716690 |

## CPU stress and scaling

Each shape and strategy ran sequentially in a fresh CPU process, with one
warmup and three measured ranking calls. The matrix was generated once per
process with the M1 float32 generator and seed `42`. Every repeat was checked
against the warmup ranking. Ranking time includes `rank_features` and excludes
generation, profiling, and validation of the returned table. Peak resident
set size is the process high-water mark through the last measured call,
including imports and the dataset. Baseline peak RSS and peak RSS after data
generation are also recorded. A separate profiled ranking call ran after the
measurements at the largest shape.

The machine was a 12th Gen Intel Core i5-1235U with 12 logical CPUs running
Omarchy 4.5.0 (Linux 7.2.15-1-omarchy, x86_64). Workers used Python 3.14.8,
NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, and scikit-learn 1.9.1, with BLAS
and OpenMP thread limits of one. Both full workers ranked all 1,000 columns
with finite scores on every call. Each `50,000 × 1,000` float32 matrix had a
200,000,000-byte feature payload (190.73 MiB).

| Strategy | Generation (s) | Warmup (s) | Runs 1 / 2 / 3 (s) | Median (s) | Features/s | Peak RSS (MiB) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Equal width | 1.593 | 8.185 | 7.473 / 8.277 / 7.797 | 7.797 | 128.26 | 345.54 |
| Quantile | 1.912 | 16.032 | 17.807 / 13.146 / 13.487 | 13.487 | 74.15 | 345.12 |

| Strategy | Finite scores | Minimum (nats) | Median (nats) | Maximum (nats) |
| --- | ---: | ---: | ---: | ---: |
| Equal width | 1,000 / 1,000 | 0.000308920 | 0.001814665 | 0.580345352 |
| Quantile | 1,000 / 1,000 | 0.000279057 | 0.001462424 | 0.571774087 |

| Rows × features | Equal-width median (s) | Quantile median (s) | Equal-width RSS (MiB) | Quantile RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 10,000 × 100 | 0.254 | 0.482 | 157.19 | 156.76 |
| 10,000 × 500 | 1.383 | 1.842 | 172.00 | 172.56 |
| 10,000 × 1,000 | 1.489 | 2.147 | 191.77 | 191.43 |
| 25,000 × 1,000 | 3.005 | 7.595 | 249.51 | 249.48 |
| 50,000 × 1,000 | 7.797 | 13.487 | 345.54 | 345.12 |

The full-size quantile median was 1.73× the equal-width median. In the
separate full-size profiles, NumPy `searchsorted` spent 4.66 s assigning bins
in equal width (56% of 8.27 s profiled). Quantile spent 4.14 s in partitioning
and 3.90 s in `searchsorted` (about 72% of 11.24 s combined). The largest
workers' high-water marks rose by at most 2.20 MiB after dataset generation,
consistent with processing one column at a time. The existing implementation
completed all sizes within the available memory. No ranking optimization was
needed for M3.

[Stress runs](tables/m3-stress-benchmark.csv) ·
[All scaling runs](tables/m3-scaling-benchmark.csv) ·
[High-cost profile entries](tables/m3-ranking-profile.csv) ·
[Environment](tables/m3-environment.json) ·
[Runtime plot](figures/m3-runtime-scaling.png) ·
[Memory plot](figures/m3-memory-scaling.png)

## Limits and readiness for M4

The timings describe one CPU, one generated dataset per worker, and three
measured runs. They vary with system load. Equal-width bins remain sensitive
to extrema, and quantile bins can discard a rare distinction when duplicate
edges collapse. The fitted selector validates structural schema. NumPy callers
remain responsible for positional feature ordering. Run the M4 sensitivity
and classifier benchmarks on shared splits, fitting the selector and any
preprocessing within the training part of each split or fold.

## Reproduce and verify

Run from the repository root with the dependencies in `requirements.txt`.

```sh
source .venv/bin/activate
python -m scripts.robustness_m3
python -m scripts.benchmark_m3
python -m pytest -W error
python -m ruff check .
python -m ruff format --check .
```

The full suite passed all 126 tests with warnings treated as errors. Ruff
lint and formatting checks passed.
