# H3 paired subgroup analysis

## Result

The prespecified one-sided test **supported H3** at α=0.05, although the two-sided 95% bootstrap interval narrowly included zero. The mean Hard-minus-Random Recall@5 difference was +1.16 percentage points in the lexically ambiguous group (95% bootstrap CI [-0.91, +3.25]) and -1.53 points in the non-ambiguous group (95% CI [-3.30, +0.23]). The prespecified between-group contrast was +2.69 points (two-sided 95% stratified-bootstrap CI [-0.07, +5.41]; one-sided permutation p=0.0290).

| Subgroup | n | Hard R@5 | Random R@5 | Mean paired Δ | 95% CI |
|---|---:|---:|---:|---:|---:|
| Ambiguous | 1071 | 0.7077 | 0.6961 | +0.0116 | [-0.0091, +0.0325] |
| Non-ambiguous | 963 | 0.8251 | 0.8404 | -0.0153 | [-0.0330, +0.0023] |

## Method

For each of the 2,034 predefined eligible test issues, Δᵢ = Recall@5ᵢ(Hard) − Recall@5ᵢ(Random). Means were computed within the frozen BM25-defined ambiguity subgroups. Confidence intervals use a percentile bootstrap that resamples issues independently within each subgroup. The directional H3 p-value uses a Monte Carlo permutation test that preserves subgroup sizes. Inference is conditional on these two trained checkpoints and does not include training-seed variability.

## Figure

![H3 paired effect](h3_paired_effect.png)

**Figure caption.** Panel (a) shows the mean issue-level Hard-minus-Random Recall@5 difference in each frozen subgroup; error bars are two-sided 95% stratified-bootstrap intervals. Panel (b) shows the proportion of issues on which Hard was better, tied, or worse than Random. Muted RGB colors distinguish subgroup and outcome direction.
