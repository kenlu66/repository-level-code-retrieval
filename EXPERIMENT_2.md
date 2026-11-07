# Experiment 2: CodeBERT reranking

## Current status

Start with `MILESTONE_EXPERIMENT2_HANDOFF.md` for report text. Lightweight CPU
evidence is committed under `results/codebert/milestone_random_pilot/`; full raw
data, repositories, caches and checkpoints remain under ignored `data/`.
GPU setup/testing is on hold; this contribution claims CPU validation only.

Pre-publication validation: 63 tests passed; the sole failure remains the
pre-existing Windows regex assertion in `tests/test_repository.py:93`, which is
left unchanged. Published pilot metrics were independently recomputed from the
exported five-instance ranking JSONL. Do not describe the complete suite as green.

Use a dedicated Python 3.12 environment for Experiment 2. The commands below
assume `.venv` is that environment; if your baseline already owns `.venv`, create
an environment elsewhere and substitute its Python executable in these commands.
The existing `pyproject.toml`, `uv.lock`, baseline and shared utilities are unchanged.

Implemented: AST summaries/cache; three negative-sampling conditions; separate
train and dev/test preparation CLIs; a real CodeBERT CLS relevance head; joint
512-token encoding; BCE fine-tuning of encoder/head; AdamW and gradient
accumulation; dev checkpoint selection; offline checkpoint reload; and shared
BM25/neural evaluation on fixed top-30 candidates. Existing teammate-owned
baseline/shared utilities and project dependency files are unchanged.

Validated: offline synthetic pipeline, a **real pretrained CodeBERT two-update
CPU smoke test on synthetic pairs**, and real-data subset preparation/profiling.
A bounded 10-train/5-dev SWE-bench Random pilot is described below. CUDA/AMP code
paths exist but have not been exercised on GPU; the local environment uses CPU PyTorch.
The original plumbing smoke still uses an explicitly simulated reverse-order
scorer. Neural training has its own separate smoke command below.

## Run the offline smoke test (PowerShell, from repository root)

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-codebert-smoke.txt
./.venv/Scripts/python.exe scripts/smoke_codebert.py --output data/processed/codebert/smoke.json
./.venv/Scripts/python.exe -m pytest -q
```

The smoke script creates temporary Parquet files and a local bare Git repository.
It exercises baseline retrieval, three sampling conditions, summary cache reuse,
reranking, and evaluation. It checks multi-gold issues, top-30 misses, legacy
Python fallback, and no-eligible-gold exclusion. It never accesses the network.
The optional output is **synthetic plumbing evidence**, not benchmark results.

On this Windows sandbox, if `ensurepip`/pytest cannot write to the default temp
directory, create `.venv/tmp` and point the process-local `TEMP` and `TMP` there.
This does not require changing system settings.

Validation on 2026-11-06: all new Experiment 2 tests passed. The complete suite
reported **44 passed, 1 failed**. The remaining failure is the existing
`tests/test_repository.py::test_list_files_reports_missing_repository`: it passes
an unescaped Windows path as pytest's regex `match` argument (`\U` is invalid).
That teammate-owned test was left unchanged. Git integration tests also require
the MSYS helper to be permitted by the execution sandbox; they pass when it is.
`pip check` reported no broken requirements in the minimal smoke environment.

## Prepare a tiny real training subset when data/repos are available

```powershell
./.venv/Scripts/python.exe scripts/prepare_codebert.py --limit 10 --seed 42 --output-dir data/processed/codebert/train_pilot_42
```

Defaults read `data/raw/swebench/train.parquet` and `data/repos`; override them
with `--data-dir` / `--repo-dir`. This command does not download datasets or
explicitly clone/fetch repositories. However, reading a partial Git clone may
fetch missing blobs through Git's existing promisor configuration.

Output directory must be new. It contains `instances.jsonl`, one issue-level
pair JSONL for each of `random`, `hard`, `mixed`, and `manifest.json` with counts,
exclusions, failures, and hard-pool fallbacks. Each pair file has the same retained
issues, positives and 3:1 negative budget. Dev/test are intentionally unsupported
by this training-preparation CLI. The candidate manifest saves the top-30 scores
and all file summaries for future reuse; it is not yet an automatic retrieval
cache reader. The cache defaults to `data/cache/codebert/summaries`.

## Fixed conventions

- Candidate eligibility and BM25 path+full-source documents reuse the baseline
  exactly. Summaries are used only for the reranker. The current shared filter
  does not explicitly detect generated files; agree a shared policy with the
  baseline owner before changing eligibility in either experiment.
- Summaries retain paths, docstrings (at most 2,000 characters each), class
  names/bases and qualified function signatures. Function bodies are omitted.
  Unsupported historical syntax becomes path-only with an explicit status.
  AST parsing never executes source code. Joint encoding keeps at most 192 issue
  tokens and uses the rest of 512 (including four RoBERTa pair-special tokens)
  for the summary prefix. Shorter issues leave more space for the summary.
- Gold is solution-patch files intersected with all eligible pre-fix files.
  All eligible positives are used in training, even when absent from top-30.
  Patch content is never copied into model input pairs.
- Random draws uniformly without replacement from all eligible non-gold files
  in the snapshot, including files outside top-30.
- Hard selects the highest-ranked non-gold files from top-30. Shortages use
  uniform random remaining files and are counted as `random_fallback`; report
  these rates rather than calling such conditions purely hard.
- Mixed requests half hard across an issue's negative budget; for odd budgets a
  stable random bit decides the extra slot. Random draws exclude selected hard
  files. Different issues can reuse files; paths are unique within each issue.
- An issue with fewer than three available distinct negatives per gold is
  excluded from ALL sampling conditions. No-eligible-gold issues are also
  excluded from training; both categories are reported separately.
- Per-issue seeds use SHA-256 of the global seed and instance ID; candidate input
  order and processing order do not change sampled results.
- A scorer sees only issue text and summaries of original top-30 candidates.
  It must return one finite score per candidate. Ties preserve BM25 order.
  Output preserves original BM25 rank/score alongside the new score/rank.
- Evaluation uses full eligible gold. BM25 misses remain zero-score evaluated
  issues, never exclusions. Candidate Recall@30 cannot change under reranking.

## Real neural smoke (CPU)

The official model is `microsoft/codebert-base`, pinned to revision
`3b0952feddeffad0063f274080e3c23d75e7eb39`. Only PyTorch weights and tokenizer
files are fetched, excluding TensorFlow/Flax/Rust alternatives (about 500 MB).
Network access is isolated to `download_codebert.py`; training/scoring load
cached files only, with remote code disabled.

```powershell
./.venv/Scripts/python.exe -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
./.venv/Scripts/python.exe -m pip install -r requirements-codebert-neural.txt
$env:HF_HOME = Join-Path (Get-Location) 'data/cache/codebert/hf-home'
$env:HF_HUB_DISABLE_XET = '1'
./.venv/Scripts/python.exe scripts/download_codebert.py
./.venv/Scripts/python.exe scripts/smoke_codebert_neural.py --output-dir data/processed/codebert/neural_smoke_42
```

Validation on 2026-11-06: the pretrained CPU smoke passed with four synthetic
pairs, two AdamW updates, batch size 1 and two accumulation steps. Both the
encoder's first attention query projection and the relevance head changed.
A separate forward pass reached exactly 512 tokens. Losses were finite
(0.65882, 0.68260); **no learning-curve improvement is claimed from two updates**.
Checkpoint reload reproduced logits with maximum absolute difference **0.0**.
Evidence, predictions and the self-contained checkpoint are under the ignored
`data/processed/codebert/neural_smoke_42/` directory. New output directories are
required to prevent overwriting previous runs.

The standalone `train_codebert.py` -> `evaluate_codebert.py` commands also
passed a separate one-update synthetic check, with artifacts under
`data/processed/codebert/neural_cli_smoke_42/`. Complete regression results after
the neural additions: **52 passed, 1 pre-existing Windows-regex failure** as
described above. The final targeted neural suite passed all seven tests,
including gradient-accumulation equivalence and best-dev checkpoint selection.
The exact installed environment is saved in the neural smoke's `environment.txt`.

## Real-data pilot commands (not run yet)

After the baseline owner provides the agreed local dataset and snapshots:

```powershell
./.venv/Scripts/python.exe scripts/prepare_codebert.py --limit 10 --output-dir data/processed/codebert/train_pilot_42
./.venv/Scripts/python.exe scripts/prepare_codebert_eval.py --split dev --limit 5 --output-dir data/processed/codebert/dev_pilot
./.venv/Scripts/python.exe scripts/train_codebert.py --train-pairs data/processed/codebert/train_pilot_42/random.jsonl --strategy random --dev-instances data/processed/codebert/dev_pilot/instances.jsonl --output-dir data/processed/codebert/random_pilot_42 --updates 10
./.venv/Scripts/python.exe scripts/evaluate_codebert.py --checkpoint data/processed/codebert/random_pilot_42/best --instances data/processed/codebert/dev_pilot/instances.jsonl --split dev --output-dir data/processed/codebert/random_pilot_42_eval
```

Training enforces train/dev manifest types and disjoint instance IDs. Test
evaluation uses the same evaluation command with an explicitly prepared test
manifest; test scores never select checkpoints. The trainer selects highest dev
Recall@5, then MRR; ties keep the earlier checkpoint. Every update is logged.
Configuration, input-file hashes, split issue IDs, software versions and model
revision are recorded. CPU threads default to four.

The trainer cycles through shuffled pair permutations to maintain exactly the
requested updates and effective batch size, wrapping rather than dropping a
short final batch. Checkpoints contain encoder/head/tokenizer and provenance;
they support inference reload, **not interrupted optimizer-state resume**.
For CUDA, first provision an appropriate GPU PyTorch environment, then use
`--device cuda --precision fp16` (or supported bf16). The existing CPU build
cannot use the installed GPU. GPU memory fit, throughput and AMP remain unverified.

## Remaining work

1. Align the exact dataset revision with the baseline owner's manifest before
   final cross-run comparisons. The tiny real-data pilot uses the same dataset
   ID and pins its own revision, snapshots, candidate policy and instance IDs.
2. Provision/validate GPU execution and measure throughput before scheduling
   longer runs. Do not extrapolate performance from synthetic examples.
3. Match initialization, positives, updates, optimizer, batch/accumulation and
   truncation across all three conditions. Start from fresh pretrained weights
   and the same seed in each arm, never from another arm's trained checkpoint.
4. Report Recall@5/MRR primarily; Recall@1/10, all-gold@5 and candidate Recall@30
   additionally, with failures/exclusions and the evaluated instance list.

These preprocessing choices (including AST fallback, docstring cap and sampling
shortages) are explicit implementation decisions to disclose in the report.

## Bounded real-data preparation and profiling

`scripts/pilot_codebert.py` is experiment-2-only. It never requests test rows,
changes existing raw SWE-bench data, or changes the teammate's download/retrieval
code. The staged interface avoids implicitly preparing all 19,008 training issues.

```powershell
./.venv/Scripts/python.exe scripts/pilot_codebert.py select --train-count 10 --dev-count 5
./.venv/Scripts/python.exe scripts/pilot_codebert.py snapshots --split train --limit 1
./.venv/Scripts/python.exe scripts/pilot_codebert.py profile --split train --compare-baseline
./.venv/Scripts/python.exe scripts/pilot_codebert.py snapshots --split train
./.venv/Scripts/python.exe scripts/pilot_codebert.py snapshots --split dev
./.venv/Scripts/python.exe scripts/pilot_codebert.py prepare --split train
./.venv/Scripts/python.exe scripts/pilot_codebert.py prepare --split dev
```

Default root: `data/processed/codebert/real_pilot_42/`. Selection requires a new
root; preparation requires new `train/` or `dev/` output directories. Snapshot
downloads and content-keyed prepared caches can be reused. All non-selection
stages verify retained Parquet hashes against the selection manifest first.

Selection pins Hugging Face revision, original split row indices and instance
IDs. It retains only five required columns and the first N rows, without gold
filtering or metric-based selection. Remote Parquet range reads can transfer
entire column chunks/row groups; small retained size does not imply only that
many network bytes were transferred. The retained train/dev Parquets total
61,582 bytes. The actual selected revision is
`e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6`.

The fixed prefix contains 10 DataDog/integrations-core training issues and five
sqlfluff/sqlfluff dev issues. This is explicitly a convenience pilot, **not a
representative benchmark sample**. Dedicated bare caches fetch only the 14
distinct selected commits at depth 1; snapshot blobs are fetched together,
without full history or worktrees. Target projects' Python dependencies/tests
are not installed or executed: this experiment only reads their pre-fix code.

Optimized preprocessing uses one `ls-tree` and one `cat-file --batch` process per
snapshot, with the baseline's candidate filter, exact byte-decoding policy,
path+full-source documents, tokenizer, BM25 parameters and tie ordering. Complete
prepared records are cached with instance content and preprocessing-source
fingerprints; future training arms reuse these records and summaries.

Observed profile for DataDog__integrations-core-10093 (1,740 candidates): original
unchanged baseline 126.06 seconds; batch retrieval plus AST summary/cache 5.93
seconds (tree 0.14, source read 0.24, BM25 0.72, summaries 4.82). Top-30 rank/score
objects and eligible gold matched exactly. These are single-instance local wall
times, not a general speed benchmark or an extrapolation to the teammate's test run.

All 10 train and five dev issues were retained without failures/exclusions.
Each sampling arm has 14 positive and 42 negative pairs, with zero hard-pool
fallbacks. Historical syntax caused 46 path-only summary occurrences across the
training snapshots and none on dev. One positive is affected:
`DataDog__integrations-core-1403`, `oracle/datadog_checks/oracle/oracle.py`, whose
Python 2 `except Exception, e` syntax cannot be parsed by Python 3.12 AST. It is
retained with its explicit fallback status, identically across sampling arms.

Train/evaluate the fixed Random pilot (CPU):

```powershell
./.venv/Scripts/python.exe scripts/train_codebert.py --train-pairs data/processed/codebert/real_pilot_42/train/random.jsonl --strategy random --dev-instances data/processed/codebert/real_pilot_42/dev/instances.jsonl --output-dir data/processed/codebert/real_pilot_42/random_training_42 --updates 10 --batch-size 1 --accumulation-steps 4 --eval-every 5 --threads 4
./.venv/Scripts/python.exe scripts/evaluate_codebert.py --checkpoint data/processed/codebert/real_pilot_42/random_training_42/best --instances data/processed/codebert/real_pilot_42/dev/instances.jsonl --split dev --output-dir data/processed/codebert/real_pilot_42/random_eval_42
```

Only Random is trained in this pilot. Hard/Mixed pair files are prepared for
future matched experiments; they have not been trained or compared. Ten updates
at effective batch size four present 40 of the 56 training pairs, less than one
full pass. Results demonstrate real-data integration, not convergence or the
merit of a sampling strategy. Checkpoint selection uses these five dev issues;
no final test result or significance claim is justified by this pilot.

Completed on 2026-11-06: Random training ran for all 10 updates and selected
update 10; standalone saved-checkpoint evaluation reproduced the dev metrics.
Recall@5 is 0.0400 versus BM25 0.5105; MRR is 0.1566 versus 0.5451. Both have
candidate Recall@30 0.7248. See `PILOT_RESULTS.md` for the full table, limitations
(including truncation and one historical-syntax gold fallback), and evidence paths.

## Follow-up diagnostics

See `DIAGNOSTICS.md` for the frozen-pilot input audit and train-only overfit check.
All 56 training pairs align and encode distinctly. A fresh pretrained model
learned the first issue's fixed 1-positive/3-negative set in 10 updates with
dropout disabled (BCE 0.71416 -> 0.14533, training accuracy 1.0). This supports
basic learnability, not generalization. The audit highlights prefix truncation;
a separately versioned summary policy and sufficient shared training coverage
are the next implementation checkpoint before the main three-arm comparison.
