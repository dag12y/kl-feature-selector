# Shared histograms and symmetric KL

## Estimating distributions

For a feature, pool all finite training observations and split their range into
bins. Equal-width edges are evenly spaced from the pooled minimum to the pooled
maximum. Quantile edges use probabilities `0, 1/B, …, 1` for a requested bin
count `B` and linearly interpolate between neighboring order statistics. This
targets equal counts on the pooled data when the values are distinct. Duplicate
edges are removed. Tied values stay together, so a discrete feature can have
fewer bins than requested. Interior edges belong to the bin on their right,
and the last bin includes the maximum. A constant feature has one bin.

Shared edges ensure that the same bin index refers to the same interval in both
class distributions. For example, independent equal-width bins could describe
classes `[0, 1, 2, 3]` and `[100, 101, 102, 103]` with identical count vectors
`[1, 1, 1, 1]`. Their supports are disjoint, and a pooled histogram with four
bins puts each class in a different bin.

For class $c$, let $h_{c,i}$ be the count in bin $i$ and $N_c$ be that class's
number of finite observations. The empirical probability is
$r_{c,i} = h_{c,i} / N_c$. With $K$ effective bins, smoothing gives

$$
\widehat r_{c,i} =
\frac{r_{c,i} + \epsilon}{\sum_{j=1}^K (r_{c,j} + \epsilon)}.
$$

Smoothing the probabilities gives an empty bin the same mass in both classes,
even when their sample counts differ. For large $\epsilon$, the implementation
divides the numerator and denominator by $\epsilon$ before summing to keep
the arithmetic finite. Returned vectors use float64 and sum to one up to
floating-point precision.

## Jeffreys divergence

For the smoothed class vectors $P$ and $Q$, the project uses

$$
J(P,Q) = D_{\mathrm{KL}}(P\|Q) + D_{\mathrm{KL}}(Q\|P)
       = \sum_i (P_i-Q_i)(\log P_i-\log Q_i).
$$

The logs are natural and the score is measured in nats. The two factors in
each term have the same sign because the logarithm is monotone. This yields a
nonnegative score, zero for identical distributions, and symmetry when the
classes are exchanged. Taking the logs separately keeps the calculation finite
even when a ratio such as $P_i/Q_i$ would overflow. Tests compare against the
sum of the two directional SciPy entropy calls.

## API and validation policies

- `estimate_distributions` accepts one-dimensional real numerical inputs and
  0/1 labels. Missing features such as NaN, `None`, and `pd.NA`, and positive or
  negative infinity are removed with their labels. Nonnumeric values, complex
  features, and boolean features raise an error. Boolean labels are equivalent
  to 0/1. Labels are validated before feature filtering, and missing labels
  are invalid even on rows with missing features.
- `n_bins` must be a positive integer. One bin is valid. `strategy` must be
  `"equal_width"` or `"quantile"`. `epsilon` must be finite and positive in
  float64, with a default of `1e-8`.
- `symmetric_kl` accepts vectors of the same nonzero length with finite values
  in `(0, 1]` and a sum within `1e-7` of one per vector. It uses the supplied
  probabilities without rescaling them.
- `rank_features` accepts a numerical DataFrame with unique columns or a
  two-dimensional NumPy array with at least one column. NumPy names start at
  `feature_0000`. It checks the target length once, preserves pandas column
  labels, and breaks score ties in input column order. When both the feature
  input and target carry row indexes, those indexes must match in order.
  Otherwise rows are paired by position. An error identifies any feature for
  which filtering removes one or both classes.
- Supply training rows and labels only. Ranking scores each feature on its own
  observed rows, so different missing-value patterns can change which samples
  contribute to each score. Binning can obscure subtle shifts when outliers
  stretch equal-width bins or many repeated values collapse quantile bins.
