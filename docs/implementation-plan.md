# Implementation plan

The project evaluates whether symmetric KL divergence can identify numerical
features with class-dependent distributions and how its rankings affect binary
classification. The selector will use NumPy and pandas. SciPy and scikit-learn
will provide the numerical reference, comparison methods, and classifiers.

## M1 — Foundation and dataset preparation

- Configure pytest, Ruff, and Git ignores. Document setup and seed conventions.
- Return a reproducible 10,000 × 30 synthetic dataset with 5,000 observations per
  class. Use the eight feature families specified in the assignment and describe
  each feature's generating process and expected marginal signal in metadata.
- Load the 569 × 30 Wisconsin Breast Cancer dataset with original feature names
  and scikit-learn's encoding (`0` malignant, `1` benign).
- Provide a configurable float32 stress generator with defaults of 50,000 ×
  1,000. Exercise it only at reduced dimensions during M1.
- Pass automated checks for dimensions, labels, class balance, reproducibility,
  metadata, constants, and the expected signal and noise patterns.

## M2 — Empirical distributions, symmetric KL, and ranking

- Build one set of edges per feature from the pooled training values. Implement
  equal-width and quantile bins, with a documented policy for duplicate quantile
  edges and constant columns.
- Normalize each class histogram to probabilities, add `epsilon = 1e-8` to
  every bin, and renormalize. With natural logarithms, define symmetric KL as
  the Jeffreys divergence `KL(P || Q) + KL(Q || P)`.
- Compare the vectorized score against the sum of the two directions from
  `scipy.stats.entropy`, with absolute error at most `1e-6`.
  Test equal distributions, symmetry, empty bins, constants, and extreme values.
- Document and test the chosen missing-value policy and validation of malformed
  inputs, including absent classes, unsupported values, and invalid bin counts.
- Rank training features with deterministic ties and preserved column names.
  Run preliminary checks at 20 bins on stratified training splits of both
  M1 datasets and report rankings, score summaries, runtime, and SciPy error.

## M3 — Robustness, fitted selection, and CPU scaling

- Build on the M2 training-only ranking to support fitted top-k selection.
- Test top-k selection and transformation using the fitted ranking. Changing
  held-out data or labels must leave the training scores and selected names
  unchanged. Verify that transform projects the stored columns without labels
  or re-estimation and handles equivalent reordered DataFrame schemas.
- Record expected and actual behavior on both binning strategies for numerical
  edge cases and invalid inputs. Compare valid scores with SciPy. Demonstrate
  incompatible class-specific edges using pure-noise and separated examples.
- Run both strategies at 20 bins on all five scaling shapes, up to the full
  50,000 × 1,000 float32 dataset. Record generation and ranking wall time,
  throughput, peak process RSS, execution environment, and score summaries.
  Verify finite and complete rankings. Profile the full workload and preserve
  measured tables, figures, and reproduction commands.

## M4 — Bin-count sensitivity and comparative benchmark

- Evaluate every integer bin count from 5 through 100 for both binning methods
  on fixed splits. Record requested and effective bin counts, including the
  effect of duplicate quantile edges.
- Export tables and figures with feature-score or rank stability, recovery of
  synthetic signals, and downstream F1 and ROC-AUC. Document the variation
  across the range. Use training-only validation for any bin-count choice that
  feeds the final held-out comparison.

- Compare KL, Mutual Information, ANOVA F-test, and two-sample
  Kolmogorov–Smirnov, plus all-feature and seeded random top-k baselines.
- On both datasets, evaluate F1 and ROC-AUC with identical stratified splits,
  seeds, classifiers, preprocessing, and top-k budgets for the ranking methods.
  Use the same splits for the all-feature baseline. State the positive class
  used for both metrics and export per-run and aggregate results.

## M5 — Experimental verification and synthesis

- Verify that preprocessing and selection are fitted inside each training
  split or fold, and that methods share splits, seeds, and feature budgets.
- Consolidate sensitivity, classification, and scalability results. Explain
  signal recovery, redundant features, and differences across datasets and
  feature-selection methods using the recorded runs.

## M6 — Final notebook and reproducibility

- Deliver a notebook that runs from a fresh kernel with the pinned environment.
  Explain the estimator, data, split protocol, reference checks, sensitivity,
  comparative results, and limitations. Reuse the tested project modules.
- Provide commands and configuration to regenerate tables and plots. Verify the
  documented commands, notebook execution, pytest, and Ruff before submission.

## Seed conventions

- `src.datasets.DEFAULT_SEED` is `42`. Each generator creates its own
  `numpy.random.default_rng(seed)` and shuffles balanced labels before drawing
  class-conditional features. For odd sizes, class 0 receives the extra row.
- Use `42` as the default experiment seed. Future experiments will persist split
  and repeat seeds with their configuration, share splits and classifier seeds
  across methods, and give random feature sampling its own local random stream.
- Keep the dependency pins and record the runtime versions with experimental
  outputs so runs can be reproduced in the same environment.
