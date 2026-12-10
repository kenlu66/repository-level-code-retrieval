# Trainable Repository-Level Retrieval for Coding Agents

**Issue-to-file localization with sparse retrieval, neural ranking, and controlled negative-sampling experiments.**

This research implementation investigates how to retrieve the source files most relevant to a natural-language software issue before a coding agent attempts a repair. It combines BM25 candidate retrieval with a fine-tuned CodeBERT cross-encoder and evaluates ranking quality on SWE-bench repository snapshots.

## Results

On a fixed held-out test cohort of **2,292 issues**, the mixed-negative CodeBERT model raises macro file Recall@5 from **62.59% to 68.67% (+6.08 percentage points)** and MRR from **0.5486 to 0.6286** compared with the matched BM25 baseline.

| Method | Recall@1 | Recall@5 | Recall@10 | Recall@30 | MRR | All-gold@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 35.50% | 62.59% | 72.49% | 84.34% | 0.5486 | 56.37% |
| CodeBERT / random | 41.38% | 68.37% | 76.68% | 84.34% | 0.6147 | 61.52% |
| CodeBERT / static hard | 41.57% | 68.38% | 76.90% | 84.34% | 0.6210 | 61.78% |
| CodeBERT / static mixed | **43.01%** | **68.67%** | **77.02%** | 84.34% | **0.6286** | **61.82%** |

![Held-out test results](results/codebert/static_pool_uniform_1k_seed42/summary/test_main_comparison.png)

All methods rank identical BM25 top-30 candidate sets; two of 2,294 prepared issues are excluded because no eligible gold file exists. Checkpoints are selected on development data, not test. The hard and mixed variants show small directional gains over random, but paired uncertainty analysis does not establish statistically significant differences for the four predeclared sampling endpoints. These single-seed results measure file localization, not end-to-end patch correctness.

See [test protocol](TEST_EVALUATION.md), [aggregate results](results/codebert/static_pool_uniform_1k_seed42/summary/results.json), and [paired statistics](results/codebert/static_pool_uniform_1k_seed42/summary/statistics_20261204_195350_923783_UTC/paired_statistics.json).

## Architecture

```mermaid
flowchart LR
    Q[Issue description] --> B[BM25 candidate retrieval]
    R[Pre-fix repository snapshot] --> B
    B --> C[Top-30 candidate files]
    C --> A[AST-based file summaries]
    Q --> E[CodeBERT cross-encoder]
    A --> E
    E --> F[Ranked source files]
```

- **Candidate retrieval:** BM25 ranks eligible Python source files using path and source text.
- **Code representation:** AST summaries retain file paths, declarations, signatures, and docstrings; query-aware truncation prioritizes relevant fragments within a 512-token input budget.
- **Neural ranking:** a shared CodeBERT encoder and trainable relevance head score issue–file pairs. Pairwise logistic loss encourages positive files to outrank negatives.
- **Supervision:** eligible patch-modified files are positive labels. The solution patch is never part of model input.
- **Negative sampling:** random repository-wide sampling, hard sampling from non-gold BM25 candidates, and mixed sampling. Static pool-uniform and dynamic resampling are implemented as separate experimental policies.
- **Evaluation:** macro file recall, reciprocal rank, all-gold retrieval, and fixed-candidate recall ceiling.

## Experimental protocol

The static comparison retains 863 of 1,000 selected training issues, with 2,061 positives and 6,183 negatives per condition. All three models use seed 42, query-aware encoding, pairwise loss, FP32, and a nominal five-epoch budget of 7,730 optimizer updates. Development Recall@5 and MRR select checkpoints. The test set is held out until final evaluation.

## Getting started

Python 3.12 and Git are required. A compatible CUDA GPU is recommended for neural training.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-codebert-smoke.txt
python -m pip install datasets==3.6.0
python scripts/smoke_codebert.py --output data/processed/codebert/smoke.json
python -m pytest -q
```

The offline synthetic smoke test checks the retrieval and evaluation plumbing, not real benchmark accuracy.

To prepare benchmark metadata and repository snapshots:

```bash
python scripts/download_data.py --splits train dev test
python scripts/download_repos.py --splits train dev test
python scripts/run_bm25.py --split dev --limit 10
```

For the complete neural training and evaluation workflow, install a compatible PyTorch build for your hardware and the dependencies in `requirements-codebert-neural.txt`, then use the following experiment guides:

| Workflow | Documentation |
|---|---|
| Static random/hard/mixed training | [Static pool-uniform experiment](COLAB_POOL_UNIFORM.md) |
| Dynamic hard-negative resampling | [Dynamic pool-uniform experiment](DYNAMIC_POOL_UNIFORM.md) |
| Locked checkpoint evaluation | [Test evaluation](TEST_EVALUATION.md) |
| Original BCE and smoke diagnostics | [Experiment 2](EXPERIMENT_2.md) |

Raw data, cloned benchmark repositories, model weights and large caches are not bundled. Full reproduction requires generating or supplying the prepared data and checkpoints described in those documents.

## Repository layout

```text
src/experiments/bm25/       Sparse retrieval
src/experiments/codebert/   Neural scoring, sampling, training and evaluation
src/utility/               SWE-bench, Git snapshot and metric utilities
scripts/                   Data preparation, training and evaluation entry points
tests/                     Unit and integration tests
results/                   Recorded metrics, plots and experiment artifacts
```

## Limitations

- Neural reranking cannot recover a relevant file absent from the BM25 candidate set.
- AST summaries omit function bodies and may fall back to path-only representations for historical syntax.
- Results are single-seed and limited to the selected eligible Python file-localization setting.
- This is a research implementation, not an autonomous repair agent.

## References

- SWE-bench: <https://www.swebench.com/>
- CodeBERT: <https://arxiv.org/abs/2002.08155>
