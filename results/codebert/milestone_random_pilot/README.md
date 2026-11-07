# Experiment 2 milestone evidence

Small CPU Random pilot: **10 train issues, 5 dev issues, 10 updates**. These
results are on the same five dev issues for BM25 and CodeBERT, and are separate
from `results/bm25/` (the teammate's full test-split run).

| Metric | BM25, same dev subset | CodeBERT Random |
|---|---:|---:|
| Recall@5 | 0.5105 | 0.0400 |
| MRR within top-30 | 0.5451 | 0.1566 |
| Candidate Recall@30 | 0.7248 | 0.7248 |

The pipeline runs; this short pilot underperforms BM25. It does not establish
convergence or a comparison among negative-sampling strategies. Hard/Mixed
samplers are implemented but those models have not been trained. GPU setup was
stopped before validation; no GPU results are claimed.

- `metrics.json`: setup, software versions, hashes and same-dev metrics.
- `selection.json`: pinned dataset revision, selected row indices and IDs.
- `predictions.jsonl`: original BM25 and reranked paths/scores for five dev issues.
- `training_history.jsonl`: ten updates and dev selection history.
- `train_only_capacity.json`: four-pair overfit diagnostic with dropout disabled;
  its accuracy is training-only, not held-out performance.
- `input_integrity.json`, `truncation_audit.json`: alignment/visibility checks.
- `environment.txt`: exact packages from the recorded CPU environment.

Raw datasets, bare repos, caches and model checkpoints are excluded. Reproduce
using `EXPERIMENT_2.md`; read `PILOT_RESULTS.md` and `DIAGNOSTICS.md` for limits.
Report integration text is in `MILESTONE_EXPERIMENT2_HANDOFF.md`.
