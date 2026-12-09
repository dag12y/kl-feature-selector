# Distribution-based feature selection with symmetric KL

## Abstract

We implemented a binary feature selector that uses the Jeffreys divergence
between class-conditional histograms on shared bin edges. We compared two
binning strategies with Mutual Information (MI), ANOVA F, and the two-sample
Kolmogorov–Smirnov (KS) statistic on synthetic and Wisconsin Breast Cancer
data. The largest recorded discrepancy from the sum of both directional
SciPy divergences was `7.105e-15` nats. On synthetic data, the same 15-feature
subset from both KL variants increased mean held-out F1 from 0.8396 to 0.8450
and ROC-AUC from 0.9118 to 0.9155. On Wisconsin, quantile KL at 10 features
raised mean ROC-AUC from 0.9872 to 0.9891 while reducing mean F1 from 0.9669 to
0.9626. Both strategies ranked 1,000 columns on the full 50,000-row CPU stress
matrix with peak process RSS below 346 MiB. These observations motivate
checking distributional signals and the effects of discretization alongside
held-out predictive performance. [Numerical checks](../results/tables/m3-robustness.csv) · [Classifier summary](../results/tables/m4-classifier-summary.csv) · [Stress benchmark](../results/tables/m3-stress-benchmark.csv)

## Introduction

Feature selection can reduce the inputs a classifier needs to acquire, process,
and explain. A mean-based score is effective when labels shift the feature
location. Under equal means, changes in spread or shape may still carry useful
information. The project asks whether class-conditional histogram differences
recover those signals, how binning and smoothing affect their rankings, and
whether a smaller subset remains useful on held-out data.

## Mathematical methodology

For class $c$, let $h_{c,i}$ be the training count in bin $B_i$ and $N_c$ the
number of finite observations for the feature in that class. Both classes
share $K$ bins fit on pooled finite training observations. Equal-width bins
divide the pooled range into evenly spaced intervals. Quantile bins use
linearly interpolated pooled quantiles and remove duplicate edges.

We normalize counts within each class, add $\epsilon$ to the resulting bin
probabilities, and renormalize. For the two smoothed PMFs $P$ and $Q$,

$$
\widehat r_{c,i}=\frac{h_{c,i}/N_c+\epsilon}{1+K\epsilon},\qquad
J(P,Q)=\sum_i(P_i-Q_i)(\log P_i-\log Q_i).
$$

$J$ is the unhalved sum of both directional KL divergences in nats. It assigns
the same score after swapping labels. An occupied bin in one class and an
empty bin in the other can cause infinite unsmoothed KL. Probability smoothing
gives both classes a common positive floor, independent of class size. Its
strength has a direct effect on sparse-bin scores. [Formal theory answers](theory.md) · [Original KL paper](https://doi.org/10.1214/aoms/1177729694)

## Implementation

The NumPy/pandas core exposes `estimate_distributions`, `symmetric_kl`, and
`rank_features`. Estimation validates the binary target, drops missing or
non-finite feature values with their paired labels, and raises an error if a
class is lost. A constant produces one bin and zero divergence. The score
calculates log differences rather than forming probability ratios. Ranking
processes one feature column at a time, preserves input order for tied
scores, and keeps feature names. The fitted `KLFeatureSelector` stores the
training ranking and applies the selected columns without labels at
transformation time. SciPy verification and scikit-learn benchmarks live
outside the core. [Distribution estimator](../src/distributions.py) · [Divergence](../src/divergence.py) · [Selector](../src/selector.py) · [Benchmark adapters](../src/benchmarks.py)

## Experimental setup

The reproducible synthetic dataset has 10,000 rows, 30 numerical features and
5,000 observations per class. Ground truth includes 16 informative features
counting redundant derivatives and the informative outlier. The controls
include independent noise, a constant, and a class-independent outlier
feature. Wisconsin has 569 rows and 30 numerical features. Scikit-learn
encodes 212 malignant observations as class 0 and 357 benign observations as
class 1. [Synthetic generation](../src/datasets.py) · [Wisconsin source](https://doi.org/10.24432/C5DW2B) · [Loader and class encoding](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

M4 used five stratified 80/20 splits per dataset, with seeds 42–46 shared by
every method. Sensitivity experiments used training data only. The primary
KL comparison used the prespecified setting of 20 bins and `epsilon=1e-8`.
Rankings and models were fitted on training rows, and test labels were used
to score predictions. The primary model was Random Forest with 64 trees,
square-root feature sampling, a minimum leaf size of two, and one worker.
Each selector was evaluated at 3, 5, 10, 15, and 20 features. Random selection
averaged five draws per split and budget, while the all-feature model ran
once per split. Reported standard deviations are sample SDs across splits.
F1 and ROC-AUC use class 1, and Wisconsin also reports malignant-class F1 and
recall. [Protocol](../results/tables/m4-protocol.json) · [Split manifest](../results/tables/m4-splits.csv) · [Individual model runs](../results/tables/m4-classifier-runs.csv)

## Results

### Numerical correctness and robustness

All 28 recorded robustness checks passed. The 22 valid strategy-case
combinations returned finite scores and the six invalid combinations raised
the expected errors. Class-label swaps and identical PMFs behaved as defined.
Independent class bins inflated the pure-noise score from 0.001423 to 0.176219
nats and reduced the separated-class score from 35.716690 to zero. Matching a
bin number across two independent grids compares different events and can
misrepresent class separation. [Robustness checks](../results/tables/m3-robustness.csv) · [Independent and shared scores](../results/tables/m3-misaligned-binning.csv) · [Bin alignment figure](../results/figures/m3-misaligned-binning.png)

### Bin count and smoothing

Both strategies were tested at 5, 10, 20, 30, 50, 75, and 100 bins. The mean
synthetic within-split median noise score rose from 0.01053 to 0.07767 nats
with equal width and from 0.00862 to 0.05049 with quantiles between 20 and 100
bins. At 100 bins, mean within-split Spearman against the 20-bin ranking was
0.927 for equal width and 0.957 for quantiles. Across-split top-10 agreement
can remain strong even when scores inflate. In the controlled rare-level
example, quantiles collapsed to one bin at 20 and scored zero, while equal
width gave about 0.610 nats. [Complete bin rankings](../results/tables/m4-bin-sensitivity-rankings.csv) · [Bin summaries](../results/tables/m4-bin-sensitivity-summary.csv) · [Effective-bin example](../results/figures/m4-bin-controlled-collapse.png)

All 3,600 epsilon-sweep feature scores were finite. Synthetic quantile top-10
selections were unchanged from `1e-4` through `1e-12`. The controlled disjoint
equal-width score rose from 7.692 nats at `1e-2` to 36.841 at `1e-8` and
55.262 at `1e-12`. Small changes to the smoothing floor can leave rankings
substantially unchanged while changing the absolute values for features with
many class-exclusive bins. [Epsilon rankings](../results/tables/m4-epsilon-sensitivity-results.csv) · [Epsilon summaries](../results/tables/m4-epsilon-sensitivity-summary.csv) · [Controlled epsilon plot](../results/figures/m4-epsilon-controlled.png)

### Synthetic recovery

The table shows mean feature-category ranks across the training splits and
mean informative precision and recall at 15 features. Higher precision can
still include redundant features that share the same underlying signal.

| Method | Mean variance rank | Mean shape rank | Precision@15 | Recall@15 |
| --- | ---: | ---: | ---: | ---: |
| KL equal width | 6.40 | 11.27 | 1.00 | 0.9375 |
| KL quantile | 7.93 | 12.33 | 1.00 | 0.9375 |
| Mutual Information | 9.80 | 13.87 | 0.92 | 0.8625 |
| ANOVA F | 16.60 | 20.40 | 0.76 | 0.7125 |
| KS statistic | 9.33 | 13.20 | 1.00 | 0.9375 |

ANOVA gave the best mean-shift category rank, 3.40, and the highest Wisconsin
split-pair rank stability, with mean Spearman 0.992. Quantile KL led the
synthetic split-pair Spearman comparison at 0.964, while KS led the
synthetic top-10 Jaccard comparison at 0.927. At k = 15, the KL methods and KS
selected no independent-noise features. MI averaged 1.2 and ANOVA 3.6 noise
features per split. [Category means and medians](../results/tables/m4-synthetic-category-summary.csv) · [Top-k metrics](../results/tables/m4-synthetic-top-k-summary.csv) · [Split-pair stability](../results/tables/m4-method-stability-summary.csv) · [Category heatmaps](../results/figures/m4-feature-category-ranks.png)

### Held-out classifier results

| Dataset and configuration | Selected features | F1 (mean ± SD) | ROC-AUC (mean ± SD) |
| --- | ---: | ---: | ---: |
| Synthetic, either KL strategy | 15 | 0.8450 ± 0.0068 | 0.9155 ± 0.0084 |
| Synthetic, all features | 30 | 0.8396 ± 0.0057 | 0.9118 ± 0.0073 |
| Wisconsin, quantile KL | 10 | 0.9626 ± 0.0132 | 0.9891 ± 0.0062 |
| Wisconsin, all features | 30 | 0.9669 ± 0.0099 | 0.9872 ± 0.0101 |

Both KL strategies selected matched synthetic subsets at 15 features. They
exceeded the all-feature baseline on both metrics in all five splits.
Wisconsin quantile KL at 10 features had mean paired changes of −0.00429 F1
and +0.00185 ROC-AUC. Malignant F1 was 0.9353 ± 0.0242 for that subset and
0.9421 ± 0.0188 for all features. Mean malignant recall was 0.9333 for both.
Wisconsin random selection at 20 features was also close to the all-feature
mean F1, at 0.9664 versus 0.9669. The full record includes accuracy, precision,
recall, additional budgets, and every random draw. [Classifier summaries](../results/tables/m4-classifier-summary.csv) · [Paired differences](../results/tables/m4-classifier-deltas.csv) · [F1 curves](../results/figures/m4-classifier-f1.png) · [ROC-AUC curves](../results/figures/m4-classifier-roc_auc.png)

### CPU scaling

On a 12th Gen Intel Core i5-1235U, the 50,000 × 1,000 float32 matrix had a
200 MB feature payload. Each strategy used a fresh CPU worker, one warmup,
and three timed rankings at 20 bins. Reported RSS is the process high-water
mark through the ranking trials, including the dataset and loaded software.

| Strategy | Median ranking time | Peak RSS | Finite scores |
| --- | ---: | ---: | ---: |
| Equal width | 7.797 s | 345.54 MiB | 1,000 / 1,000 |
| Quantile | 13.487 s | 345.12 MiB | 1,000 / 1,000 |

Peak RSS increased by at most 2.20 MiB relative to immediately after
generation, consistent with processing one column at a time. Full-size
profiling attributed most equal-width cost to bin assignment. Quantile
partitioning and bin assignment together accounted for about 72% of the
quantile profile. In M4, ANOVA was the fastest ranking method on both
training datasets and MI was the slowest. [Stress measurements](../results/tables/m3-stress-benchmark.csv) · [Environment](../results/tables/m3-environment.json) · [Profiling](../results/tables/m3-ranking-profile.csv) · [Runtime scaling](../results/figures/m3-runtime-scaling.png) · [Memory scaling](../results/figures/m3-memory-scaling.png) · [Method runtimes](../results/figures/m4-selection-runtime.png)

## Discussion

On equal-mean variance and shape signals, comparing estimated distributions
recovered informative features earlier than ANOVA. That advantage is specific
to the signal structure. ANOVA ranked known mean shifts earliest and was
competitive on classifier performance for some budgets. Larger marginal
divergence did not guarantee better classification. Small subsets can contain
high-scoring redundant variables, and a lower-ranked complementary feature can
improve the model. In the synthetic seed-42 equal-width ranking,
`variance_shift_03` and its redundant derivative occupied the first two
positions. Quantile KL, ANOVA F, and KS put `mean_shift_03` first on that split,
while MI put its derivative `redundant_mean` first. On Wisconsin at seed 42,
quantile KL, MI, and KS put `worst perimeter` first. Equal-width KL put
`mean concave points` first and ANOVA F put `worst concave points` first.
[Per-feature rankings](../results/tables/m4-alternative-method-rankings.csv) · [Classifier comparison](../results/tables/m4-classifier-summary.csv)

Quantile bins gave better average ranks for the synthetic skew category, but
equal-width bins retained a distinction lost on the repeated-value example.
For these data, 20 bins limited independent-noise inflation relative to 100,
and `1e-8` kept the scores finite with a small probability floor. These values
are reproducible reference settings, with the right choice depending on the
data and downstream objective. [Skew analysis](theory.md) · [M4 analysis](../results/m4-report.md)

## Limitations

- Histogram estimates depend on resolution, feature extremes, ties, class
  sizes, and epsilon. Pairwise deletion can leave different observed rows per
  feature. Finite-sample divergences can be positive even under independence.
- A marginal selector cannot identify purely interaction-based signals when
  each feature's conditional marginal is unchanged. Redundancy can consume
  feature budget without adding complementary information.
- The core uses binary labels. Experiments used two datasets and one fixed
  classifier family. The held-out partitions overlap, so their variation does
  not establish independent replications or statistical significance.
- Wall-clock measurements depend on the CPU, dependency builds, and load.
  M4 split runs shared the machine and used one thread per fit. Selected
  settings require fresh validation before drawing broader conclusions.

## Conclusion

Shared bins and probability smoothing provide a verified, memory-conscious
way to rank binary class-conditional distributions. KL and KS recovered the
synthetic distribution shifts well, and 15 KL-selected features retained or
improved the synthetic model's performance in these splits. Wisconsin showed
that the preferred subset depends on the metric. Start from the reference
configuration, inspect effective bin counts and feature redundancy, and tune
any alternatives inside training folds before fresh outer validation.
[Demonstration notebook](../notebooks/kl_feature_selection.ipynb) · [Reproduction commands](../README.md#reproduce-the-results)

## References

- Kullback, S., and Leibler, R. A. (1951). *On Information and Sufficiency*.
  [Original article](https://doi.org/10.1214/aoms/1177729694)
- Cover, T. M., and Thomas, J. A. (2006). *Elements of Information Theory*,
  2nd edition. [Publisher](https://www.wiley.com/en-us/elements-of-information-theory-2nd-edition-p-9780471241959)
- *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository.
  [Dataset](https://doi.org/10.24432/C5DW2B)
- Library references for the data wrapper and independent score verification.
  [scikit-learn loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) · [SciPy entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html)
