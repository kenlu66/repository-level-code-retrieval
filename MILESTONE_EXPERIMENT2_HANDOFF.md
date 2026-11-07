# Experiment 2 milestone handoff

## Scope and readiness

Experiment 2 has sufficient implementation evidence for the milestone's
Our Approach contribution: a working reranker, all three samplers, a real-data
pilot and a train-only learning-capacity diagnostic. Full three-arm experiments,
GPU training and demonstrated improvement over BM25 are future work. Do not
present them as completed or as prerequisites for submitting the milestone.

The Experiment 2 contributor supplies this content and supporting artifacts.
The technical-section author integrates method details and H1-H3; the results
author integrates the pilot table/analysis and next steps; the report owner
handles Overleaf, figures, references, formatting and page limits.

## Our Approach: report-ready method text

We formulate file localization as supervised relevance prediction for issue-file
pairs. Given an issue and its pre-fix repository snapshot, BM25 first retrieves
30 eligible Python files. A CodeBERT cross-encoder jointly encodes the issue text
and a compact file representation containing its path, docstrings, class names
and function signatures extracted from pre-fix code. A dropout layer and a
trainable linear head map the first-token representation to a scalar relevance
logit. Both encoder and head are fine-tuned. At inference, we reorder only the
original BM25 candidates; files missing from the candidate set cannot be recovered.

Solution-patch files intersected with existing eligible source files provide
positive labels. Unmodified eligible files provide negatives; patch contents
never enter the model input. We implement Random sampling from all unchanged
eligible repository files, BM25-hard sampling from high-ranked unchanged top-30
candidates, and Mixed sampling with approximately equal contributions. Each
condition uses the same positives and three distinct negatives per positive.
Hard-pool shortages have an explicitly counted random fallback; none occurred
in the current pilot. The planned comparison fixes initialization, training
updates, batch settings and representation policy across conditions.

For logit s and binary label y, we minimize binary cross-entropy,
L = -mean[y log(sigmoid(s)) + (1-y) log(1-sigmoid(s))], implemented with
BCEWithLogitsLoss. Joint inputs are limited to 512 tokens including separators;
the current prefix policy caps the issue at 192 tokens and assigns the remaining
budget to the file summary. Unsupported historical syntax produces a recorded
path-only fallback. The primary evaluation metrics are macro file Recall@5 and
MRR within top-30, supplemented by Recall@1/10, all-gold@5 and candidate Recall@30.
Development data select checkpoints; test is reserved for final evaluation.

## Current implementation and preliminary results

Completed modules include snapshot/source preprocessing and caching, AST
summaries, all three negative samplers, CodeBERT training, checkpoint save/reload
and fixed-candidate evaluation. Only the Random condition has been trained.

The pilot uses the first 10 official training issues from DataDog/integrations-core
and first five development issues from sqlfluff/sqlfluff. All were retained, with
14 positive and 42 negative training pairs. It uses seed 42, AdamW learning rate
2e-5, weight decay 0.01, dropout 0.1, microbatch size 1, four accumulation steps
and 10 updates on CPU. Dev evaluation at updates 5/10 selects Recall@5, then MRR;
update 10 was selected. Only 40 of 56 pairs were presented, less than one pass.

| Same five dev issues | BM25 | CodeBERT Random pilot |
|---|---:|---:|
| Macro Recall@1 | 0.1067 | 0.0000 |
| Macro Recall@5 | 0.5105 | 0.0400 |
| Macro Recall@10 | 0.5105 | 0.1371 |
| MRR within top-30 | 0.5451 | 0.1566 |
| All-gold@5 | 0.2000 | 0.0000 |
| Candidate Recall@30 | 0.7248 | 0.7248 |

The pilot underperforms BM25. Its small convenience sample and training budget
support a pipeline-progress claim, not a conclusion about reranking or negative
sampling. Input/label checks passed for all 56 distinct encoded training pairs.
In an auxiliary train-only diagnostic with dropout disabled, repeating one
issue's four pairs reduced BCE from 0.7142 to 0.1453 and reached 100% training
classification accuracy after 10 updates. This demonstrates capacity to learn
that fixed set, not held-out accuracy. All 13 retrieved dev gold summaries were
truncated; 12 lost some declaration-style marker lines (a textual heuristic).
One training positive fell back to path-only because of Python 2 syntax.
These observations motivate representation inspection and more training coverage;
they do not establish the cause of the dev-performance gap.

Keep this same-dev comparison separate from the baseline teammate's test-split
results. Do not compare their numerical differences as a method improvement.

## Suggested H1-H3 for coordination with the technical-section author

These remain hypotheses for future experiments, not validated conclusions.

- H1: On identical held-out candidate sets, a Mixed-trained reranker improves
  macro Recall@5 and MRR relative to the original BM25 order.
- H2: With architecture, initialization, positives, negatives-per-positive and
  update budget fixed, BM25-hard training improves these metrics over Random.
- H3: Under the same controls, Mixed improves these metrics over hard-only.

## Next-steps material for the results author

Use relative milestones below as a draft; the team should anchor them to its
actual final-project deadline and available compute.

| Milestone | Rough sequence | Risk and mitigation | Completion evidence |
|---|---|---|---|
| Freeze input policy | First project week after milestone | Long summaries/legacy syntax: use explicit budgets, versioned cache and tested fallback | Inspected tokenized inputs and coverage/fallback counts |
| Set common training budget | Following week | Limited GPU/memory: measure a pilot, use accumulation/AMP after validation | Reproducible configuration with sufficient pair coverage |
| Run matched Random/Hard/Mixed | Following week, resource permitting | Unequal budgets or interrupted runs: log seeds, updates and checkpoints | Same instances/positives/settings; complete per-arm logs |
| Final evaluation and analysis | Before final report | Sampling variation/limited evidence: disclose limits and repeat seeds if feasible | Locked dev-selected models, same test protocol, metric table and error cases |

## Evidence and report checks

- Detailed pilot: `PILOT_RESULTS.md`; diagnostics: `DIAGNOSTICS.md`.
- Reproduction commands: `EXPERIMENT_2.md`.
- Data/model revisions, exact instance IDs, hashes, logs, checkpoints and
  predictions: `data/processed/codebert/real_pilot_42/` and `diagnostics_42/`.
- Distinguish implemented samplers from trained conditions; only Random is trained.
- Label overfit accuracy as train-only and the pilot as a convenience dev subset.
- Include input/output, supervision, architecture, objective and all training
  settings; explicitly state exclusions and retrieval ceiling.
- Coordinate H1-H3 and timeline with the teammate writing those sections.
- A shared pipeline teaser can depict issue -> BM25 top-30 -> AST file summary
  + CodeBERT pair scoring -> reordered files; the front-section author owns its
  placement in the report.

The whole team's rubric also requires ICLR formatting, 4-5 main-text pages,
a teaser/draft figure, at least five related-work citations, detailed H1-H3,
baseline evaluation and a concrete final-project plan. This handoff covers the
Experiment 2 contribution; it does not certify the unseen assembled report.
