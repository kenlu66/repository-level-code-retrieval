# Static Pool Uniform CodeBERT Experiment

This document specifies the preserved `pool_uniform_v1` control. It changes which BM25 hard negatives are selected, while keeping issues, positive files, the negative budget, summaries, existing random negatives, and shortage fallbacks fixed.

## Method

For each training issue, the hard pool is the BM25 top-30 candidate list minus eligible patch-modified files. The original ranked strategy takes the highest-ranked available negatives. Static pool-uniform instead draws the same number without replacement from this pool. Mixed preserves its original random and fallback slots and excludes their paths before drawing the hard component. Selected files are written back in BM25 order.

The draw is made once during preprocessing. It does not change across epochs. Issue-specific RNGs are independent of model initialization, batch shuffling, processing order, and Python hash randomization. Random remains the original repository-wide sample; saved summaries are not a complete repository corpus and must not be used to reconstruct repository-wide Random sampling.

## Implementation

- `src/experiments/codebert/sampling.py`: original sampler, prepared-record validation, and static hard-slot replacement.
- `src/experiments/codebert/resampling.py`: streaming ZIP input, immutable baseline copies, train/dev validation, checksums, and packaging.
- `scripts/resample_codebert_hard.py`: standard-library-only CLI.
- `tests/test_codebert_resampling.py`: deterministic sampling, fixed-content preservation, source alignment, fallback handling, and transactional output tests.

The original `sample_negatives()` behavior is preserved. Static training does not use the optional epoch data interface introduced for the dynamic experiment.

## Reproduction

Run from the repository root. Use Python 3.11 or newer for data preparation and Python 3.12 with `requirements-codebert-neural.txt` for model training.

```bash
python3 -m unittest discover -s tests -p test_codebert_resampling.py -v
python3 scripts/resample_codebert_hard.py \
  --archive /path/to/random_1000_seed42_prepared.zip \
  --output-dir data/processed/codebert/pool_uniform_seed42 \
  --seed 42 \
  --bundle data/processed/codebert/pool_uniform_seed42_colab.tar.gz
```

Both output paths must be new. The ZIP is streamed; Test and preprocessing SQLite stores are not read. A failed conversion does not publish a partial dataset.

```text
pool_uniform_seed42/
  baseline/train/          original Random, Hard, Mixed, and manifest
  train/                   unchanged Random; static pool-uniform Hard and Mixed
  dev/                     unchanged development data
  resampling_report.json  source/output hashes and per-issue changes
```

For the supplied 1K selection, 863 issues survive preprocessing. Each arm contains 2,061 positive and 6,183 negative files. Dev has 225 issues, including 223 with eligible gold. Hard sets changed for 824 issues and Mixed hard sets changed for 841 issues. Preserved fallback counts are 848 and 200, respectively. These are preprocessing statistics, not model-performance claims.

## Training Protocol

```bash
python scripts/download_codebert.py --cache-dir /path/to/codebert_cache
python scripts/train_codebert.py \
  --train-pairs data/processed/codebert/pool_uniform_seed42/train/hard.jsonl \
  --strategy hard \
  --dev-instances data/processed/codebert/pool_uniform_seed42/dev/instances.jsonl \
  --cache-dir /path/to/codebert_cache \
  --output-dir /path/to/new_static_hard_run \
  --device cuda --precision fp32 \
  --objective pairwise --truncation query_aware \
  --epochs 5 --learning-rate 2e-5 \
  --batch-size 1 --accumulation-steps 4 --seed 42
```

Use the same protocol for Mixed and Random. Ranked controls read `baseline/train/hard.jsonl` and `baseline/train/mixed.jsonl`. With 6,183 comparisons per epoch and effective batch size four, the run has 1,546 updates per epoch and 7,730 updates in five epochs. Pairwise comparisons contain two model inputs.

The encoder and linear head are fully fine-tuned. All arms share the 512-token query-aware input policy. Checkpoint selection maximizes Dev Recall@5, then MRR; every metric in a result row comes from that same checkpoint. Test is reserved for final evaluation.

## Colab and Result Export

`colab_pool_uniform.ipynb` is the static experiment notebook. Upload `pool_uniform_experiments_code.zip` and `pool_uniform_seed42_colab.tar.gz` to the configured Drive directory. The notebook uses an isolated Python 3.12 environment, explicit subprocess output forwarding, process heartbeats, and a false-by-default formal-training switch. Operations remain local to the selected Colab runtime; model results are written to Drive.

For command-line result export:

```bash
python scripts/summarize_codebert_sampling.py \
  --runs-root /path/to/runs \
  --data-root data/processed/codebert/pool_uniform_seed42 \
  --output-dir /path/to/new_report
```

Plotting additionally requires Matplotlib 3.10.6. The exporter sets `MPLBACKEND=Agg` before importing Matplotlib, avoiding Colab's inline-backend setting in isolated subprocesses. It exports matched-protocol CSV/JSON results and PNG/PDF curves. Smoke, partial, wrong-data, and unknown-policy runs are excluded. Repeated runs are selected by report modification time, never by the best score. Hardware and software metadata remain visible per run; matching training settings alone does not establish cross-environment numerical equivalence.

## Preservation and Sharing

The original data directory, static data archive, and `pool_uniform_code.zip` remain intact. Before dynamic implementation, the local working static implementation was frozen in `data/processed/codebert/static_pool_uniform_v1_snapshot.zip`, including per-file SHA-256 hashes. Large data and release archives remain under the ignored `data/` tree. Share release archives and manifests explicitly; a source checkout alone does not provide datasets or model weights.

No completed dynamic result is assumed. See `DYNAMIC_POOL_UNIFORM.md` for the separate experimental intervention and acceptance tests.
