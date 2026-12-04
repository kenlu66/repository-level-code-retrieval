# Fixed Test Evaluation

| Method | R@1 | R@5 | R@10 | R@30 | MRR | All-Gold@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.3550 | 0.6259 | 0.7249 | 0.8434 | 0.5486 | 0.5637 |
| Random | 0.4138 | 0.6837 | 0.7668 | 0.8434 | 0.6147 | 0.6152 |
| Hard / static pool-uniform | 0.4157 | 0.6838 | 0.7690 | 0.8434 | 0.6210 | 0.6178 |
| Mixed / static pool-uniform | 0.4301 | 0.6867 | 0.7702 | 0.8434 | 0.6286 | 0.6182 |

Evaluated issues: 2292; prepared issues: 2294; excluded without eligible gold: 2.

- H1: hard minus random; recall_at_5 +0.000089; reciprocal_rank +0.006310. Direction: both_positive. Statistical significance was not assessed.
- H2: mixed minus hard; recall_at_5 +0.002972; all_gold_at_5 +0.000436. Direction: both_positive. Statistical significance was not assessed.

All methods use the same Test candidates and eligible gold. BM25 is recomputed on this cohort, rather than copied from a historical result with different coverage.
These fixed Dev-selected checkpoints are not selected or tuned using Test performance. Single-seed directional differences do not establish statistical significance.
Original per-issue rankings, BM25 scores and gold labels remain in the evaluation predictions for H3 analysis and qualitative case studies.
