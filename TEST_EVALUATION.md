# Fixed Test Evaluation: Random, Static Hard, and Static Mixed

The main comparison uses three completed, Dev-selected models under the same training protocol. Dynamic sampling remains a separate experiment. Test evaluates file ranking, not patch generation, and is never used to choose checkpoints or tune settings.

| Arm | Training run | Selected update | Selected epoch |
|---|---|---:|---:|
| Random | `random_20261201_192341_931203_UTC` | 1546 | 1 |
| Static Hard | `hard_uniform_20261201_071601_982627_UTC` | 7730 | 5 |
| Static Mixed | `mixed_uniform_20261202_033353_079472_UTC` | 6184 | 4 |

All three runs use model seed 42, five epochs/7,730 optimizer updates, pairwise loss, FP32, query-aware 512-token inputs, and a three-to-one negative budget. Different selected epochs are legitimate: selection uses Dev Recall@5, then Dev MRR, under the same rule. Full run identities and settings are checked rather than inferred from directory prefixes.

## Hypotheses and Scope

- H1: Hard minus Random, measured by macro Recall@5 and MRR.
- H2: Mixed minus Hard, measured by macro Recall@5 and All-Gold@5.
- H3: lexical ambiguity analysis is a separate task. This workflow preserves original per-issue BM25 scores, gold files, neural scores and rankings so subgroup analysis and qualitative case studies require no new inference.

The summary labels directional outcomes and does not claim statistical significance. Single-seed point estimates do not replace paired uncertainty analysis or repeated-seed evidence.

## Inputs and Source Identity

Reuse `data/processed/codebert/random_1000_seed42_prepared/test/instances.jsonl` and its adjacent `manifest.json`. The current prepared cohort contains 2,294 issues; 2,292 have eligible gold and two are excluded from macro metrics. A source validation pass checks unique IDs, manifest/order consistency, Train/Dev disjointness, eligible gold, and original BM25 top-30 candidates without calculating Test performance.

Historical BM25 results covered a different evaluable cohort. The new main table recomputes BM25 from precisely the same prepared candidates and gold as the neural evaluations. Missing retrieved gold still counts as a miss; only issues with no eligible gold are excluded from the macro metrics.

The portable Test bundle contains only:

```text
test_protocol.json
test/instances.jsonl
test/manifest.json
```

It contains no training data or model weights. Preparation does not read model tensors. Before inference, the suite verifies each Dev-selected checkpoint and hashes all three complete `best/` folders, fixing their identities before any Test predictions are produced. Both checkpoint metadata and tensor-file fingerprints are retained with the results.

## Local Preparation

```bash
python scripts/prepare_codebert_test.py \
  --test-dir data/processed/codebert/random_1000_seed42_prepared/test \
  --runs-root results/codebert/pool_uniform_1k_seed42/runs \
  --random-run random_20261201_192341_931203_UTC \
  --hard-run hard_uniform_20261201_071601_982627_UTC \
  --mixed-run mixed_uniform_20261202_033353_079472_UTC \
  --output-dir data/processed/codebert/static_test_seed42

python scripts/package_codebert_experiments.py \
  --output data/processed/codebert/codebert_test_code.zip
```

Outputs must be new. The bundle generator reports the actual cohort and hashes. Preparation preserves the original Test files, training outputs, and earlier static/dynamic releases. After source changes, create a new code archive rather than relabeling an older archive as current.

## Colab Workflow

Upload these two archives to `/content/drive/MyDrive/cs7643/codebert` in Drive:

- `data/processed/codebert/codebert_test_code.zip`
- `data/processed/codebert/static_test_seed42/static_test_seed42_colab.tar.gz`

Open `colab_test_evaluation.ipynb`. Its default Drive root matches the prior notebooks. The original three run folders must remain under `DriveRoot/runs/`, including their full `best/` folders and `report.json`. No Mac-side weight download or base CodeBERT download is required.

Code and Test data are extracted to content-identified local directories and verified by hashes, preventing an old extraction from silently replacing a new release. A separate Python 3.12 environment uses the pinned neural dependencies, PyTorch 2.8.0 CUDA 12.6 wheels and Matplotlib 3.10.6. The notebook checks GPU availability when inference is enabled.

`RUN_TEST` is false by default. Set it to true in the configuration cell, then run the notebook cells in order to start inference. Each model is copied to temporary `/content` storage, verified, evaluated in its own process, and removed from that temporary location when the process finishes. Drive checkpoints are never changed. JSON events display real completed-issue progress and estimated remaining time; periodic heartbeats distinguish data/checkpoint loading from inference.

Rerunning the suite reuses complete, validated results. A checkpoint or Test-data mismatch stops reuse. Incomplete output folders are preserved and a fresh retry folder is used. This is restartable evaluation at model boundaries, not exact resume within an interrupted model; an unfinished model runs again from its first Test issue.

## Command-Line Evaluation

```bash
python scripts/evaluate_codebert_test_suite.py \
  --protocol /path/to/test_protocol.json \
  --instances /path/to/test/instances.jsonl \
  --runs-root /path/to/DriveRoot/runs \
  --output-dir /path/to/DriveRoot/test_evaluation/static_pool_uniform_1k_seed42 \
  --work-dir /path/to/temporary_checkpoint_storage \
  --device cuda --batch-size 2 --progress-every 10

python scripts/summarize_codebert_test.py \
  --suite-dir /path/to/DriveRoot/test_evaluation/static_pool_uniform_1k_seed42 \
  --output-dir /path/to/new_summary
```

The existing `evaluate_codebert.py` also remains usable directly. Its optional `--progress-every` emits compact progress events; default Dev output is preserved. Test metadata additionally records complete checkpoint fingerprints and runtime information. The inference architecture, ranking rule, and metric definitions are unchanged.

## Results and Handoff

```text
static_pool_uniform_1k_seed42/
  protocol.json                       frozen data/model identities
  environment.txt
  evaluation_selection.json           explicit completed-output locations
  console/                            notebook subprocess logs
  evaluations/<method>/
    metrics.json                      aggregate model and matched BM25 metrics
    predictions.jsonl                 all issues, rankings, gold, BM25/neural scores
  summary/
    README.md                         main table and H1/H2 directional results
    results.json
    coverage.json
    main_table.csv
    hypothesis_differences.csv
    per_issue_metrics.csv
    per_repository.csv
    test_main_comparison.png / .pdf
    test_repository_differences.png / .pdf
```

The summarizer requires all three models and verifies hashes, checkpoint identities, candidate/gold equality, exclusions, finite scores, contiguous ranks, per-issue metrics, macro averages, identical BM25 values, and unchanged Recall@30. It does not silently intersect cohorts or omit failed issues to obtain a more favorable score.

Recall and All-Gold differences are reported in percentage points; MRR differences remain absolute. Per-repository metrics are macro averages within each repository, with their own sample sizes; the overall table is macro over issues, not an unweighted average over repositories. Figures contain measured Test values only, with no assumed gains, epoch-selection curve, or invented error bars.

The final notebook cell can download a ZIP of the result folder. It contains neither model weights nor Test input data. Keep full predictions for members B and D; place the summary, protocol and reproducibility records alongside the code for submission. All narrative artifacts in this workflow are in English.
