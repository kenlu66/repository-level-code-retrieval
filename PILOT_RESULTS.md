# Experiment 2: real-data integration pilot (2026-11-06)

Lightweight metrics, rankings and logs are published in
`results/codebert/milestone_random_pilot/`. The full local artifact directory
referenced below also contains ignored data and checkpoints, which are not pushed.

## Data and protocol

This pilot uses the first 10 official train rows (DataDog/integrations-core) and
first five official dev rows (sqlfluff/sqlfluff), selected in source-shard order
before preprocessing or observing results. It is a convenience sample, not a
representative SWE-bench benchmark. No test rows were requested or evaluated.

- Dataset: `princeton-nlp/SWE-bench`, revision
  `e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6`.
- Model: `microsoft/codebert-base`, revision
  `3b0952feddeffad0063f274080e3c23d75e7eb39`.
- Artifacts: `data/processed/codebert/real_pilot_42/` (Git-ignored).
- Exact IDs, row indices and Parquet hashes: `selection.json`.
- Source: 14 distinct depth-1 commits across two dedicated bare repositories.

All 10 train and five dev issues were retained, with no failures/exclusions.
Every sampling arm contains 14 positive and 42 negative pairs (3:1 negatives).
Hard/Mixed data are prepared, with zero hard-pool fallback negatives; only Random
was trained. Candidate filtering, patch labels and BM25 semantics reuse the
unchanged teammate baseline.

The full encoder and dropout/linear CLS head were fine-tuned with BCE logits.
Inputs pair issue text with an AST summary (path, docs, classes and signatures),
at most 512 tokens including separators. Issue prefixes are capped at 192 tokens;
the remaining budget goes to the summary prefix. Patch content is excluded.

Settings: seed 42; AdamW learning rate 2e-5, weight decay 0.01; dropout 0.1;
microbatch size 1, accumulation 4, effective batch 4; 10 optimizer updates;
FP32 CPU, four threads. Only 40 of 56 training pairs were presented, less than
one full pass. Dev evaluations occurred at steps 5 and 10. Highest dev Recall@5,
then MRR, selected step 10. Training plus validation/checkpointing took 269.08
seconds locally; update compute times summed to 76.68 seconds. Local timings
include resource conditions and are not a general throughput benchmark.

## Same-five-issue dev results

Metrics are macro averages. Both methods rank the same top-30 candidate sets
and retain all eligible gold in evaluation denominators.

| Metric | BM25 | CodeBERT Random pilot |
|---|---:|---:|
| Recall@1 | 0.1067 | 0.0000 |
| Recall@5 (primary) | 0.5105 | 0.0400 |
| Recall@10 | 0.5105 | 0.1371 |
| MRR within top-30 | 0.5451 | 0.1566 |
| All-gold@5 | 0.2000 | 0.0000 |
| Candidate Recall@30 | 0.7248 | 0.7248 |

Independent saved-checkpoint evaluation reproduced the training report's metrics.
Recall@30 stayed unchanged per issue. For sqlfluff__sqlfluff-4764, the first gold
moved from BM25 rank 1 to neural rank 18, illustrating a reranking failure.

The pilot reranker underperformed BM25. This limited training budget and small
dev sample establish real-data integration, not convergence or the relative
merit of negative-sampling strategies. Keep these dev results separate from the
teammate's test-split baseline. No multi-seed/significance analysis was performed.

## Limitations and implementation evidence

- Historical syntax caused 46 path-only summary occurrences across train
  snapshots and none on dev. One positive is affected: issue
  `DataDog__integrations-core-1403`, file `oracle/datadog_checks/oracle/oracle.py`,
  with Python 2 `except Exception, e` syntax. It remains in all sampling arms.
- All five dev issue texts exceeded the 192-token cap; 136/150 retrieved file
  summaries were truncated, including all 13 retrieved gold-file summaries.
  Truncation does not establish which relevant information was lost or explain
  performance by itself; inspect representation budgets before the main ablation.
- The inherited candidate rule does not explicitly detect generated files.
  Eligibility changes need coordination with the baseline owner.
- GPU/AMP remain untested; optimizer-state resume is not implemented.

On the first real train issue (1,740 candidates), unchanged BM25 took 126.06
seconds; experiment-2 batch reading, retrieval and summary/cache took 5.93 seconds.
Top-30 path/score/rank values and eligible gold matched exactly. This is a single
local observation. Teammate-owned tracked files remain unchanged.

Full regression: 56 passed, one pre-existing Windows-path regex failure in
`tests/test_repository.py`. The final five targeted pilot tests passed separately,
covering source/cache parity, encodings, pinned selection, identifier validation
and subset-hash integrity.

Next: inspect truncated representations and historical-syntax fallback; check
learning capacity on a small fixed training set; provision/measure GPU execution;
select a sufficient shared training budget; then compare Random/Hard/Mixed with
matched positives, initialization, updates, input policy and seeds. Dev remains
the selection split; reserve test for final evaluation.

## Evidence under the artifact root

- `train/manifest.json`, `dev/manifest.json`: counts, labels, source/timing metadata.
- `train/{random,hard,mixed}.jsonl`: matched pair conditions.
- `profile_train.json`: exact baseline parity and timing.
- `random_training_42/{training.jsonl,report.json,best/}`: training/provenance/checkpoint.
- `random_eval_42/{metrics.json,predictions.jsonl}`: standalone evaluation/rankings.
- `truncation_audit.json`: budget diagnostics; `environment.txt`: package versions.
