# M2 preliminary KL ranking

Stratified 80/20 splits used seed 42. Scores use only the training rows, 20 requested bins, and `epsilon=1e-8`. For verification, the same smoothed probabilities are passed to `scipy.stats.entropy` in both directions and summed.

Runtime is the median wall time of 5 ranking calls after one warmup, excluding data loading, the split, and SciPy checks. Environment was Linux x86_64, Python 3.14.8, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, and scikit-learn 1.9.1. Timings vary by machine and load.

Reproduce with `python -m scripts.smoke_m2`.

## Synthetic

Training rows 8,000 (4,000 class 0 and 4,000 class 1). Columns 30.

| Strategy | Runtime (ms) | All scores finite | Constant scores (nats) | Max absolute SciPy error |
| --- | ---: | --- | --- | ---: |
| `equal_width` | 39.205 | Yes | `constant` = 0.0 | 4.441e-16 |
| `quantile` | 54.565 | Yes | `constant` = 0.0 | 1.110e-16 |

| Rank | Equal width | Score (nats) | Quantile | Score (nats) |
| ---: | --- | ---: | --- | ---: |
| 1 | `variance_shift_03` | 1.489468 | `mean_shift_03` | 1.005361 |
| 2 | `redundant_variance` | 1.103451 | `redundant_mean` | 0.958356 |
| 3 | `mean_shift_03` | 1.039872 | `variance_shift_03` | 0.878082 |
| 4 | `redundant_mean` | 0.976562 | `redundant_variance` | 0.828654 |
| 5 | `shape_shift_mixture` | 0.594517 | `skewed_03` | 0.776041 |
| 6 | `variance_shift_02` | 0.560827 | `skewed_02` | 0.493890 |
| 7 | `skewed_01` | 0.534827 | `skewed_01` | 0.437511 |
| 8 | `skewed_03` | 0.447119 | `variance_shift_02` | 0.415262 |
| 9 | `skewed_02` | 0.407697 | `shape_shift_mixture` | 0.359182 |
| 10 | `redundant_skew` | 0.373544 | `redundant_skew` | 0.352375 |

The informative group includes redundant signals and the class-dependent outlier feature. The noise group contains the 12 independent normal features.

| Strategy | Group | Features | Median (nats) | Range (nats) |
| --- | --- | ---: | ---: | ---: |
| `equal_width` | Informative | 16 | 0.427408 | 0.065101–1.489468 |
| `equal_width` | Independent noise | 12 | 0.010291 | 0.003257–0.019107 |
| `quantile` | Informative | 16 | 0.387222 | 0.020805–1.005361 |
| `quantile` | Independent noise | 12 | 0.009068 | 0.005109–0.015446 |

## Wisconsin Breast Cancer

Training rows 455 (170 class 0 and 285 class 1). Columns 30.

| Strategy | Runtime (ms) | All scores finite | Constant scores (nats) | Max absolute SciPy error |
| --- | ---: | --- | --- | ---: |
| `equal_width` | 7.429 | Yes | No constant features | 3.553e-15 |
| `quantile` | 12.886 | Yes | No constant features | 7.105e-15 |

| Rank | Equal width | Score (nats) | Quantile | Score (nats) |
| ---: | --- | ---: | --- | ---: |
| 1 | `mean concave points` | 17.045404 | `worst perimeter` | 19.026474 |
| 2 | `worst radius` | 15.733847 | `worst radius` | 17.795502 |
| 3 | `worst perimeter` | 14.852311 | `worst area` | 16.805658 |
| 4 | `worst concave points` | 13.620367 | `worst concave points` | 16.725741 |
| 5 | `mean perimeter` | 13.480884 | `mean concave points` | 16.551117 |
| 6 | `worst area` | 11.509291 | `mean perimeter` | 13.395625 |
| 7 | `mean radius` | 10.158767 | `mean area` | 13.337939 |
| 8 | `mean concavity` | 9.640900 | `mean radius` | 13.307938 |
| 9 | `mean area` | 9.024545 | `area error` | 11.226641 |
| 10 | `worst concavity` | 7.932454 | `mean concavity` | 8.062582 |

Known informative and noise groups are unavailable here.
