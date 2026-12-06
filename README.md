# KL Divergence Feature Selection

This iCog Labs AI internship project will rank numerical features by symmetric
Kullback–Leibler (KL) divergence between their class-conditional distributions.
The final evaluation will compare that ranking with Mutual Information, ANOVA
F-test, and Kolmogorov–Smirnov, using feature selection fitted only on training
data. The current milestone (M1) provides the datasets and development checks.

## Setup

The pinned environment was verified with Python 3.14. From the repository root,
activate the supplied `.venv` or recreate it with `python3.14 -m venv .venv`.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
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

See the [implementation plan](docs/implementation-plan.md) for milestones and
acceptance criteria.
