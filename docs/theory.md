# Theory answers

## 1. Why use symmetric KL for feature selection?

Let $P_i$ and $Q_i$ denote the probability masses of the same event $B_i$ in
classes 0 and 1. A probability mass function (PMF) sums to one over discrete
events. For a continuous feature with density $f$, a bin has mass
$P(B_i)=\int_{B_i} f(x)\,dx$. A density integrates to one, and its value at a
point is not a probability. The algorithm estimates bin masses from counts.

Shannon entropy $H(P)=-\sum_i P_i\log P_i$ measures expected surprisal. The
directional KL divergence

$$
D_{\mathrm{KL}}(P\|Q)=\sum_i P_i\log\frac{P_i}{Q_i}
$$

measures excess expected log loss when observations from $P$ are modeled
with $Q$. Swapping distributions changes the weights and generally the
value. For $P=(1/2,1/2)$ and $Q=(3/4,1/4)$, the two directions are about
0.143841 and 0.130812 nats. Directional KL can be useful when one distribution
is a designated reference. The ranking here measures class separation, so
the score should remain the same when the label encoding is swapped.
[Kullback and Leibler](https://doi.org/10.1214/aoms/1177729694) · [Cover and Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X)

The project uses the unhalved Jeffreys divergence with natural logarithms.

$$
J(P,Q)=D_{\mathrm{KL}}(P\|Q)+D_{\mathrm{KL}}(Q\|P)
      =\sum_i(P_i-Q_i)(\log P_i-\log Q_i).
$$

The logarithm is strictly increasing, so each product is nonnegative and
the sum is zero exactly when the positive PMFs agree. Jeffreys divergence
is symmetric but violates the triangle inequality. For
$A=(0.9,0.1)$, $B=(0.5,0.5)$, and $C=(0.1,0.9)$,
$J(A,C)=1.6\log 9>J(A,B)+J(B,C)=0.8\log 9$.
Directional KL also fails symmetry. The implementation calculates the two
logs separately, which avoids overflow from forming large probability ratios.
[Divergence implementation](../src/divergence.py) · [Verification tests](../tests/test_divergence.py)

## 2. What happens when $Q_i=0$ and $P_i>0$?

For fixed $P_i=p>0$ and $Q_i=q\downarrow0$,

$$
p\log\frac{p}{q}=p\log p-p\log q\longrightarrow+\infty.
$$

The reverse term $q\log(q/p)$ tends to zero, so the symmetric score still
diverges. A sampled zero may be caused by a sparse histogram rather than by
zero population probability. For class $c$, normalize its count $h_{c,i}$ by
the number of finite observations $N_c$. Then add $\epsilon$ to each of the
$K$ effective probabilities and renormalize.

$$
r_{c,i}=\frac{h_{c,i}}{N_c},\qquad
\widehat r_{c,i}=\frac{r_{c,i}+\epsilon}{1+K\epsilon}.
$$

For an empty bin in $Q$, $\widehat Q_i=\epsilon/(1+K\epsilon)$. At a bin
with unsmoothed mass $p$ in $P$, the resulting directional term is
$(p+\epsilon)/(1+K\epsilon)\cdot\log((p+\epsilon)/\epsilon)$, which grows as
$p\log(1/\epsilon)+O(1)$ as $\epsilon\downarrow0$. Positive $\epsilon$ makes
the log finite, while its magnitude controls the penalty for a sampled zero.

Count-based Laplace smoothing adds a fixed pseudocount $\alpha=1$ per bin,
giving $(h_{c,i}+1)/(N_c+K)$ and a larger probability floor for smaller
classes. Here the floor is the same for both classes and the operation is
equivalent to class-dependent pseudocounts $\alpha_c=N_c\epsilon$. Finite
sample frequencies are therefore compared without introducing different
probability floors solely because class sizes differ.

At 20 effective bins, the default $\epsilon=10^{-8}$ puts about
$2\times10^{-7}$ total mass into the uniform smoothing component. It is well
below an empirical observation's mass in these training histograms. All tested scores
were finite, and synthetic quantile top-10 sets stayed identical for
$10^{-4}$ through $10^{-12}$. Absolute scores still changed substantially. A
controlled disjoint equal-width example scored 7.692, 36.841, and 55.262 nats
at $10^{-2}$, $10^{-8}$, and $10^{-12}$. The data support $10^{-8}$ as a small
reproducible reference; stronger smoothing can be preferable when singleton
or class-exclusive bins dominate a ranking.
[Epsilon summaries](../results/tables/m4-epsilon-sensitivity-summary.csv) · [Sparse and disjoint examples](../results/tables/m4-sensitivity-controlled.csv)

## 3. Equal width versus equal frequency on skewed data

Both strategies fit one edge array from pooled finite training observations.
Every histogram coordinate then describes the same interval in both classes.
Independent edges can conceal complete separation. Classes `[0, 1, 2, 3]`
and `[100, 101, 102, 103]` each yield four counts of one when binned
independently. Taken on common edges, the class counts occupy disjoint bins.
[Misaligned-bin experiment](../results/figures/m3-misaligned-binning.png)

Equal width places evenly spaced edges between the pooled minimum and maximum.
It preserves widths in feature units, which can expose shifts at particular
values. A long tail or extreme value spreads the bins over a broad range and
can crowd most observations into a few intervals. Equal-frequency binning
uses pooled quantiles at $0,1/B,\ldots,1$ for $B$ requested bins. This allocates
narrow bins to dense regions and wider bins to sparse tails. It targets equal
pooled counts, while class counts within each bin are free to differ.
Duplicate edges are removed. The final bin includes the maximum, and a
constant feature has one bin.

At 20 requested bins, mean synthetic skew-feature rank was 6.13 with
quantiles and 8.47 with equal width. Quantiles moved `skewed_02` from mean
rank 10.4 to 6.0 and `skewed_03` from 8.0 to 5.0, but `skewed_01` moved
from 7.0 to 7.4. At 100 bins the median synthetic noise score, averaged
across splits, was 0.05049 nats with quantiles and 0.07767 with equal width.
Those results support quantiles for these dense, skewed regions.
[Per-feature ranks](../results/tables/m4-bin-sensitivity-rankings.csv) · [Bin summaries](../results/tables/m4-bin-sensitivity-summary.csv)

Ties can reverse this preference. In the controlled repeated-value example,
20 quantile bins collapsed to one and scored zero even though the rare value
occurred in only one class. Equal width gave about 0.610 nats. Quantile
scoring recovered the distinction at 50 and 100 requested bins, where the
quantile grid interpolated across the discrete jump. Inspect effective bins
and use equal width as a check for rare levels or tail-driven signals.
[Edge-collapse figure](../results/figures/m4-bin-controlled-collapse.png)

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
