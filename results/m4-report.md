# M4 sensitivity analysis and comparative benchmarking

## Protocol

Both datasets used five stratified 80/20 splits with seeds `42, 43, 44, 45,
46`. Each synthetic split had 8,000 training and 2,000 test rows. Each
Wisconsin split had 455 training and 114 test rows. Every method used the same
ordered row positions for a given dataset and seed. Rankings used training
features and labels. Synthetic generating metadata was joined after ranking.
The sensitivity grids used training data only and produced no test metrics.
The held-out KL comparison used the prespecified 20 bins and `epsilon=1e-8`.
[Split manifest](tables/m4-splits.csv) · [Machine-readable protocol](tables/m4-protocol.json)

Ranks used the unhalved symmetric KL in nats, continuous three-neighbor Mutual
Information (MI), ANOVA F, or the two-sample KS statistic. Constant features
received zero and ties retained input column order. MI used the split seed
and one worker. Raw score scales differ by method, so comparisons use ranks,
ground-truth recovery, and held-out behavior. Spearman uses average tied ranks
computed from scores. Top-k Jaccard uses the deterministic selected sets.

The primary model was `RandomForestClassifier` with 64 trees,
`max_features="sqrt"`, `min_samples_leaf=2`, `n_jobs=1`, and
`random_state=split_seed`. Each run directly fitted the numerical features
with no scaling or imputation. All methods passed selected columns to the
model in original column order. Each ranking was reused at k = 3, 5, 10, 15,
and 20. The random method sampled five subsets without replacement per split
and k, using `SeedSequence([split_seed, k, draw])`. The all-feature baseline
fitted once per split. Random draw metrics were averaged within each split
before the sample SD across splits (`ddof=1`). Rankings and model fits were
timed separately with wall-clock time. A cached ranking time appears at each
of its k budgets in the classifier CSV. It was incurred once per split.
Runs used the local CPU with native thread pools limited to one thread per
process. Up to three split processes overlapped during the checkpoint rerun,
so elapsed times also reflect system load.

Primary F1, precision, recall, and ROC-AUC use class 1, which means the
simulated positive class for synthetic and benign for Wisconsin. Wisconsin
also reports malignant (class 0) F1 and recall. Accuracy covers both classes.
Test labels were used only to calculate metrics after predicting.

## Bin-count sensitivity

All 4,200 scores were finite across 140 dataset–split–strategy–count
configurations. The table reports the mean across splits of the within-split
median KL score for each synthetic feature group.

| Strategy | Requested bins | Informative median (nats) | Independent noise median (nats) | Spearman vs 20 | Top-10 Jaccard vs 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal width | 5 | 0.16469 | 0.00152 | 0.942 | 0.855 |
| Equal width | 20 | 0.41789 | 0.01053 | 1.000 | 1.000 |
| Equal width | 100 | 0.70132 | 0.07767 | 0.927 | 0.891 |
| Quantile | 5 | 0.23337 | 0.00152 | 0.941 | 0.891 |
| Quantile | 20 | 0.38188 | 0.00862 | 1.000 | 1.000 |
| Quantile | 100 | 0.49189 | 0.05049 | 0.957 | 0.927 |

Coarse bins can combine genuinely different regions. Informative scores rose
as the bins got finer, while more sparsely sampled intervals also made
independent noise look more class-dependent. From 20 to 100 bins the noise
median increased about 7.4× for equal width and 5.9× for quantile. The mean
informative-to-noise median ratio fell from 39.8 to 9.1 and from 44.4 to 9.7,
respectively. This is evidence of the resolution–sampling trade-off in this
fixture, where a larger score can represent finer structure or sampling noise.

The same-split ranking moved away from the 20-bin reference at higher counts.
Split-to-split stability did not decline uniformly. Synthetic equal-width
mean pairwise Spearman at 20 and 100 was 0.960 and 0.957. Quantile moved from
0.964 to 0.947. Both strategies had identical synthetic top-10 sets across
splits at 50, 75, and 100 even with noisier scores and changing lower ranks.
Wisconsin quantile pairwise Spearman declined from 0.989 at 20 to 0.972 at 100.
Stability depends on the dataset, how deeply the ranking is inspected, and
whether the comparison holds the count or the split fixed.

In Wisconsin, six concavity-related features had 74 effective quantile bins
at 75 and 98–99 at 100 in every split. The large scores of these features
alone do not establish how much information was lost. A controlled example
makes the loss visible. The only 20 ones out of 1,000 observations belonged
to class 1. Equal width preserved a score around 0.610 at every count. Quantile
collapsed to a single interval at 5, 10, 20, 30, and 75 and scored zero. At 50
and 100 the quantile grid interpolated across the 0-to-1 jump, producing two
intervals and the same score as equal width. A finer grid can skip that jump
again when its quantile locations change.
[Complete rankings](tables/m4-bin-sensitivity-rankings.csv) · [Per-split summaries](tables/m4-bin-sensitivity-summary.csv) · [Stability](tables/m4-sensitivity-stability.csv) · [Collapse plot](figures/m4-bin-controlled-collapse.png)

## Epsilon sensitivity

All 3,600 feature scores were finite across 120 configurations. In synthetic
quantile, the top ten were identical to the default across all five splits
for epsilon `1e-4` through `1e-12`. For synthetic equal width, relative
Spearman was 0.996–0.999 for `1e-6`, `1e-10`, and `1e-12`, while relative
top-10 Jaccard ranged from 0.927 to 0.964. At `1e-2`, equal-width Spearman fell
to 0.951 for synthetic and 0.957 for Wisconsin. Stronger smoothing sometimes
increased agreement across splits. Wisconsin equal-width pairwise Spearman
rose to 0.992 at `1e-2` from 0.979 at the default.

Absolute scores responded sharply to the smoothing floor when a bin was
occupied by a single class. In the controlled equal-width disjoint example,
KL changed from 7.692 at `1e-2` to 36.841 at `1e-8` and 55.262 at `1e-12`.
With 70% common mass and sparse exclusive bins, those scores were 1.717,
10.330, and 15.856. Changing epsilon could not restore a feature distinction
that collapsed to a single bin.

At 20 effective bins, `1e-8` gives total smoothing mass about `2e-7` after
renormalization, well below a single empirical sample in these class groups.
It kept scores finite and produced rankings close to nearby small epsilon
values. Together these support it as a reproducible default for this protocol.
Large absolute divergences for disjoint or sparse features depend on epsilon,
and stronger smoothing may be preferable when sparse-bin sensitivity matters.
[Epsilon rankings](tables/m4-epsilon-sensitivity-results.csv) · [Summaries](tables/m4-epsilon-sensitivity-summary.csv) · [Controlled examples](figures/m4-epsilon-controlled.png)

## Synthetic recovery and ranking stability

The table gives the mean category rank across features and splits, with lower
ranks indicating earlier selection. The category CSVs preserve mean and median
ranks per split and their cross-split summaries.

| Synthetic category | KL equal width | KL quantile | Mutual information | ANOVA F | KS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean shift | 9.40 | 8.47 | 10.07 | 3.40 | 5.13 |
| Variance shift | 6.40 | 7.93 | 9.80 | 16.60 | 9.33 |
| Distribution-shape shift | 11.27 | 12.33 | 13.87 | 20.40 | 13.20 |
| Skewed | 8.47 | 6.13 | 5.87 | 6.20 | 6.93 |
| Redundant | 5.13 | 5.47 | 4.93 | 7.60 | 5.40 |
| Informative outlier | 14.00 | 15.00 | 12.80 | 14.20 | 16.20 |
| Outlier control | 21.20 | 21.60 | 22.20 | 24.20 | 21.00 |
| Constant | 30.00 | 30.00 | 24.60 | 30.00 | 30.00 |
| Independent noise | 23.15 | 23.12 | 22.65 | 19.50 | 23.15 |

Both KL strategies, MI, and KS recovered variance and shape shifts at earlier
ranks than ANOVA. Equal-width KL ranked both categories earliest. The
generating distributions deliberately match class means for those signals,
so population mean separation gives ANOVA little leverage. In finite samples
class means can still differ. ANOVA ranked the mean-shift group first among
the methods, and it slightly outranked quantile KL and KS on the informative
outlier. That last result is a sample ranking, where random outlier signs and
unequal tail rates can produce apparent mean differences. MI ranked the
informative outlier earliest, and its zero-scoring constant sometimes shared
a tie with other zero scores. An earlier ordinal rank in that tie gives the
constant no additional signal.

All methods had 100% informative precision at k = 3 and k = 5. At k = 10,
both KL variants, KS, and MI averaged 100% precision and 62.5% recall, while
ANOVA averaged 92.0% and 57.5%. At k = 15, KL and KS each reached 100%
precision and 93.75% recall, with zero independent-noise selections across all
five splits. MI reached 92.0% precision and 86.25% recall with 1.2 noise
features per split. ANOVA reached 76.0% and 71.25%, with 3.6 noise features per
split. For seed 44, ANOVA selected `noise_12`, `noise_11`, `noise_04`,
`noise_01`, and `noise_08` in the top 15. At k = 20, both KL variants and KS
recovered all 16 informative features in every split. The informative set
includes the three redundant columns and the informative outlier. Redundant
features can score well while supplying much of the same information. For
example, the top two equal-width KL features at seed 42 were
`variance_shift_03` and its derivative `redundant_variance`.

At the prespecified setting, quantile KL had the highest mean pairwise
synthetic Spearman, `0.964 ± 0.016`, and KS had the highest top-10 Jaccard,
`0.927 ± 0.094`. Wisconsin ANOVA led both measures, with Spearman
`0.992 ± 0.004` and identical top-10 sets. Across methods, synthetic ANOVA and
equal-width KL correlated only `0.470`, while the five Wisconsin methods had
pairwise mean correlations from `0.933` to `0.980`.
[Per-split ground truth](tables/m4-synthetic-ground-truth.csv) · [Category summary](tables/m4-synthetic-category-summary.csv) · [Top-k selections](tables/m4-synthetic-top-k.csv) · [Top-k summary](tables/m4-synthetic-top-k-summary.csv) · [Category heatmaps](figures/m4-feature-category-ranks.png) · [Cross-split stability](tables/m4-method-stability-summary.csv) · [Method correlation heatmap](figures/m4-method-correlation.png)

## Held-out classification

The common k = 10 budget provides a direct comparison. Cells show the mean
and sample SD across the five held-out splits. All-feature references use k =
30. The complete tables include every budget, accuracy, precision, recall,
and the individual random draws.

| Method | Synthetic F1 | Synthetic ROC-AUC | Wisconsin F1 | Wisconsin ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| KL equal width | 0.8327 ± 0.0085 | 0.9073 ± 0.0070 | 0.9613 ± 0.0156 | 0.9849 ± 0.0107 |
| KL quantile | 0.8340 ± 0.0118 | 0.9076 ± 0.0083 | 0.9626 ± 0.0132 | 0.9891 ± 0.0062 |
| Mutual information | 0.8325 ± 0.0133 | 0.9079 ± 0.0103 | 0.9654 ± 0.0137 | 0.9823 ± 0.0111 |
| ANOVA F | 0.7989 ± 0.0094 | 0.8775 ± 0.0098 | 0.9598 ± 0.0121 | 0.9828 ± 0.0115 |
| KS statistic | 0.8306 ± 0.0091 | 0.9045 ± 0.0082 | 0.9654 ± 0.0137 | 0.9823 ± 0.0110 |
| Random | 0.7439 ± 0.0173 | 0.8234 ± 0.0140 | 0.9598 ± 0.0129 | 0.9847 ± 0.0094 |
| All features | 0.8396 ± 0.0057 | 0.9118 ± 0.0073 | 0.9669 ± 0.0099 | 0.9872 ± 0.0101 |

At k = 15, both KL variants selected identical sets on every synthetic split
and achieved F1 `0.8450 ± 0.0068` and ROC-AUC `0.9155 ± 0.0084`. They exceeded
the all-feature run on both metrics in all five splits. The mean paired gains
were `+0.00545` F1 and `+0.00362` ROC-AUC. KS at k = 15 also exceeded the
all-feature mean on both metrics. At k = 5, quantile KL gained 0.0162 mean
ROC-AUC over equal width, while KS had the highest mean F1 and ROC-AUC at
that budget. ANOVA's mean synthetic F1 at k = 5 exceeded both KL variants,
even though it recovered fewer informative features at larger budgets.

In Wisconsin, quantile KL at k = 10 had the highest observed mean ROC-AUC
and exceeded the all-feature ROC-AUC in three of five splits. Its mean paired
ROC-AUC gain was `+0.00185 ± 0.00553`, while its F1 difference was
`−0.00429 ± 0.00783`. Malignant F1 was `0.9353 ± 0.0242` and recall was
`0.9333 ± 0.0391`, compared with `0.9421 ± 0.0188` and `0.9333 ± 0.0353` for
all features. At k = 3, equal-width KL gave higher F1 and ROC-AUC than
quantile KL on Wisconsin. At k = 20, even random selection nearly matched
the all-feature Wisconsin F1 (`0.9664` versus `0.9669`). That is consistent
with the strong agreement across different rankings and the limited value
of declaring a winner from small point differences.

Larger marginal KL scores did not imply better classifier performance. On
synthetic data, the mean selected equal-width KL score fell from 1.199 nats
at k = 3 to 0.551 at k = 15, while F1 rose from 0.7161 to 0.8450. On Wisconsin
at k = 3, quantile had higher mean selected KL (18.655 versus 15.949 nats) and
lower F1 and ROC-AUC than equal width. A model benefits from the joint
information of its selected variables, including new signals that rank below
high-scoring redundant ones.
[F1 versus k](figures/m4-classifier-f1.png) · [ROC-AUC versus k](figures/m4-classifier-roc_auc.png) · [Paired baseline comparisons](tables/m4-classifier-deltas.csv)

## Runtime and recommendation

| Ranking method | Synthetic mean ± SD (ms) | Wisconsin mean ± SD (ms) |
| --- | ---: | ---: |
| ANOVA F | 25.3 ± 16.9 | 8.6 ± 3.9 |
| KL equal width | 34.8 ± 6.4 | 20.5 ± 14.9 |
| KL quantile | 121.2 ± 24.9 | 32.5 ± 20.4 |
| KS statistic | 272.5 ± 165.4 | 121.5 ± 51.2 |
| Mutual information | 2483.9 ± 623.1 | 204.9 ± 90.5 |

ANOVA was fastest and is a useful mean-shift baseline. Equal-width KL gave
stronger variance and shape recovery with modest ranking cost here. Quantile
partitioning costs more. Quantile bins distribute pooled counts more evenly,
and produced lower synthetic noise scores at 100 bins, although tied values
can eliminate a signal. MI's neighbor estimation
took the most wall-clock time. At synthetic k = 10, the ranked methods' mean
model fit times ranged from 3.03 to 4.72 s, versus 5.05 s with all features.
At Wisconsin k = 10 the range was 0.20–0.31 s, versus 0.30 s with all
features. Subset size, tree growth, shared CPU activity, and scheduling can
all affect fit time. Sensitivity timings include per-feature bin diagnostics
in addition to ranking. [Ranking runtime chart](figures/m4-selection-runtime.png) · [Benchmark timings and metrics](tables/m4-classifier-summary.csv)

Retain 20 bins and `1e-8` as the reference configuration. For a compact
synthetic follow-up, equal-width KL at 15 features is a good candidate because
it matched the quantile subset and averaged less ranking time. For Wisconsin,
the all-feature model remains the F1 reference. Quantile KL at 10 features is a
candidate when dimensionality is constrained and ROC-AUC is the priority.
These candidate choices describe the measured trade-offs. Confirm any new
choice on fresh data or with training-only tuning and a new outer evaluation.

The five test partitions and the ten pairs of training partitions overlap.
Their SDs describe variation under the protocol and do not provide independent
replications. Results depend on this synthetic generating process, the size
and measurement redundancy of Wisconsin, one classifier, and the fixed
hyperparameters. Univariate methods also miss purely interaction-based signals
when each feature has the same marginal distribution in both classes, as in
an XOR setting. For M5, the recorded tables, plots, and data definitions are
ready to be assembled into the final notebook.

## Reproduction and artifacts

Run from the repository root in the pinned virtual environment. Reuse the
same scratch directory to resume incomplete runs. Each checkpoint records
one completed dataset and split. Aggregation validates the saved protocol.

```sh
source .venv/bin/activate
M4_CHECKPOINTS=$(mktemp -d)
for seed in 42 43 44 45 46; do
    python -W error -m scripts.benchmark_m4 --checkpoint-dir "$M4_CHECKPOINTS" --seed "$seed"
done
python -W error -m scripts.benchmark_m4 --checkpoint-dir "$M4_CHECKPOINTS"
python -W error -m scripts.sensitivity_m4
python -W error -m scripts.plot_m4
python -m pytest -W error
python -m ruff check .
python -m ruff format --check .
```

- Training sensitivity tables include all feature scores and ranks, per-split
  summaries, and every split-pair correlation and Jaccard at all five budgets.
  [Bin rankings](tables/m4-bin-sensitivity-rankings.csv) · [Epsilon rankings](tables/m4-epsilon-sensitivity-results.csv) · [Combined split summary](tables/m4-sensitivity-aggregate.csv) · [Pairwise stability summary](tables/m4-sensitivity-stability-summary.csv)
- Training diagnostic figures show rank, selected-feature scores, retention,
  resolution, and timing. [Synthetic ranks](figures/m4-bin-rank-heatmap-synthetic.png) · [Wisconsin ranks](figures/m4-bin-rank-heatmap-wisconsin.png) · [Selected scores](figures/m4-bin-selected-scores.png) · [Bin stability](figures/m4-n_bins-stability.png) · [Bin signal and noise](figures/m4-n_bins-informative-noise.png) · [Bin runtime](figures/m4-bin-runtime.png) · [Epsilon stability](figures/m4-epsilon-stability.png) · [Epsilon signal and noise](figures/m4-epsilon-informative-noise.png)
- The primary benchmark tables preserve exact selected names and measured
  runtimes alongside all held-out metrics. [Alternative rankings](tables/m4-alternative-method-rankings.csv) · [Individual classifier fits](tables/m4-classifier-runs.csv) · [Split means](tables/m4-classifier-split-means.csv) · [Classifier summary](tables/m4-classifier-summary.csv) · [Paired deltas vs all features](tables/m4-classifier-deltas.csv)

Verification passed all 147 tests with warnings treated as errors and both
Ruff checks. The artifact audit counted 510 classifier fits, 1,500 primary
ranks, and 7,800 sensitivity ranks. Primary KL scores and ranks matched the
prespecified baseline rows in both sensitivity grids.
