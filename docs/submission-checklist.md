# Submission checklist

The original iCog Labs training assignment is not present in this checkout.
This audit uses the requirements documented in the
[implementation plan](implementation-plan.md) and the M5 deliverables.

| Requirement | Verification and evidence |
| --- | --- |
| Answer all written theory questions | [Theory](theory.md) explains symmetry, the zero-probability limit, and equal width versus equal frequency on skewed data with measured examples. Notebook §2 introduces the underlying definitions. |
| Provide three required functions | [`estimate_distributions`](../src/distributions.py), [`symmetric_kl`](../src/divergence.py), and [`rank_features`](../src/selector.py) are demonstrated with the production imports in notebook §4. |
| Implement the core with NumPy and pandas | The [distribution](../src/distributions.py), [divergence](../src/divergence.py), and [ranking](../src/selector.py) modules keep scoring and selection free of SciPy and scikit-learn. External implementations are isolated in [benchmark adapters](../src/benchmarks.py) and verification code. |
| Use shared histogram bins | Both strategies fit pooled training edges. [Histogram tests](../tests/test_distributions.py) and the [misaligned-bin experiment](../results/figures/m3-misaligned-binning.png) show why both classes need the same intervals. Notebook §§4–5 reproduce and explain the distinction. |
| Apply additive probability smoothing | [Distribution estimator](../src/distributions.py) normalizes each class, adds epsilon, and renormalizes. [Theory §2](theory.md) distinguishes this from fixed count pseudocounts. [Epsilon sweep](../results/tables/m4-epsilon-sensitivity-results.csv) verifies behavior across six values. |
| Agree with SciPy within `1e-6` | [Tests](../tests/test_divergence.py) compare against both directional SciPy calls. The largest recorded [robustness discrepancy](../results/tables/m3-robustness.csv) was `7.105e-15` nats. Notebook §5 executes an independent live check. |
| Handle edge cases | [Histogram tests](../tests/test_distributions.py) and [28 robustness checks](../results/tables/m3-robustness.csv) cover constants, empty bins, disjoint supports, outliers, imbalance, missing or invalid values, duplicate edges, and label swapping. |
| Analyze bin counts from 5 to 100 | Both strategies were evaluated at the specified grid of **5, 10, 20, 30, 50, 75, and 100**. [Full rankings](../results/tables/m4-bin-sensitivity-rankings.csv) and [summaries](../results/tables/m4-bin-sensitivity-summary.csv) include effective bins, score distributions, and rank stability. Notebook §6 explains the trade-off. |
| Compare at least two alternatives | [Adapters and their tests](../tests/test_benchmarks.py) cover MI, ANOVA F, and two-sample KS ranked by its statistic. [Complete rankings](../results/tables/m4-alternative-method-rankings.csv) and notebook §7 compare them with both KL variants. |
| Report downstream F1 and ROC-AUC | [Individual classifier results](../results/tables/m4-classifier-runs.csv) and [split summaries](../results/tables/m4-classifier-summary.csv) report both metrics, accuracy, precision, recall, and Wisconsin malignant-class metrics. See notebook §8. |
| Compare methods fairly | The [split manifest](../results/tables/m4-splits.csv) and [protocol](../results/tables/m4-protocol.json) record shared splits, fixed classifiers, matching feature budgets, random draws, and the all-feature baseline. [Leakage tests](../tests/test_selector.py) and [benchmark tests](../tests/test_benchmarks.py) verify training-only ranking and held-out projection. |
| Run the full 50,000 × 1,000 test | [Stress runs](../results/tables/m3-stress-benchmark.csv) record warmups, CPU measurements, RSS, and 1,000 finite scores for both strategies. [Scaling data](../results/tables/m3-scaling-benchmark.csv) and the [machine metadata](../results/tables/m3-environment.json) support notebook §9. |
| Reproduce results | [README commands](../README.md#reproduce-the-results), [pinned requirements](../requirements.txt), split manifests and experiment scripts are included. Primary benchmark rows preserve seeds, exact selections, and timing. |
| Provide modular, documented code | [Source modules](../src/) separate estimation, scoring, ranking, data generation, and benchmarking. The public functions and fitted selector are documented. |
| Prepare a presentation artifact | The [executed notebook](../notebooks/kl_feature_selection.ipynb) includes all ten sections, live checks and saved figures. The [final report](final-report.md) links findings to original tables and plots. |

## Final verification

- All 19 code cells ran in a fresh Python 3 kernel in 11.83 seconds wall time.
  The notebook saved nine figures and rendered tables. It executes the live
  demonstration and reads committed results for the large experiments.
- `python -m pytest -W error` passed all 147 tests. `ruff check .` and
  `ruff format --check .` passed.
- Project documentation links were checked against the checkout. Headline
  scores, precision and recall, runtime, and memory values were verified
  against the committed artifacts. The report retains the
  [M3 machine metadata](../results/tables/m3-environment.json) and the
  [M4 configuration](../results/tables/m4-protocol.json).
- An isolated replay reproduced 11 result CSVs, excluding fresh sensitivity
  wall-clock times, and rendered all 15 M4 figures. Replaying M4 classifier
  tables reused the completed split checkpoints. M3 robustness and a reduced
  stress worker also ran successfully.
- The tracked files were checked for local environments, caches, raw datasets,
  and common credential patterns. The notebook includes its rendered images
  so it can be reviewed directly from the checkout.
