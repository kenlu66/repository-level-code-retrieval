# Dynamic Pool Uniform Negative Sampling

This experiment tests whether refreshing a fixed BM25 hard pool between epochs improves held-out file ranking relative to the preserved static pool-uniform control. It is candidate-pool resampling, not model-scored hard-negative mining.

## Controlled Intervention

Epoch one is byte-identical to the static `pool_uniform_v1` data. Before each subsequent epoch, hard-tagged file slots are redrawn without replacement within the same BM25 top-30 non-gold pool. Repetitions across epochs are allowed. Positive files, query text, issue order, source summaries, per-issue negative counts, Mixed's original random component, and shortage fallback files are preserved.

A separate deterministic seed is derived from the sampling seed and epoch. The existing issue/strategy-specific static sampler then makes each draw using its own RNG. Model initialization and batch-shuffling RNGs are unaffected. The model seed and the sampling seed are separate experimental variables.

The implementation supports dynamic Hard and dynamic Mixed. Random remains a static repository-wide control. Comparing dynamic Hard with static Random evaluates their combined policies; isolating hardness under dynamic sampling would also require a dynamically refreshed repository-wide Random arm, which cannot be reconstructed from this partial summary cache.

## Architecture

1. `prepare_dynamic_codebert.py` creates a portable, hashed epoch schedule using the original training snapshots and the completed static dataset. No GPU, model, network, Dev-based mining, or Test access is required.
2. `dynamic_sampling.py` validates data identity, preserves fixed pairs, derives epoch seeds, writes audit records, and verifies schedules before model allocation.
3. `train_codebert.py --epoch-schedule ...` opts into the dynamic mode. Omitting the flag preserves static training.
4. `training.train()` accepts an optional epoch-pair provider. One training invocation retains the same model, AdamW optimizer, scaler, and RNG stream across all epochs. The final partial accumulation group is flushed exactly as in static training.
5. `epoch_sampling.jsonl`, checkpoint provenance, and `report.json` record the consumed epoch files and their hashes. Shared reporting distinguishes ranked, static uniform, and dynamic uniform conditions.

There are no runtime monkey patches, duplicated model trainers, or modifications to the existing inference architecture or loss.

## Prepare the Dataset

```bash
python3 scripts/prepare_dynamic_codebert.py \
  --static-root data/processed/codebert/pool_uniform_seed42 \
  --train-instances data/processed/codebert/random_1000_seed42_prepared/train/instances.jsonl \
  --output-dir data/processed/codebert/dynamic_pool_uniform_seed42 \
  --epochs 5 --seed 42 --strategies hard mixed \
  --bundle data/processed/codebert/dynamic_pool_uniform_seed42_colab.tar.gz
```

The output directory and archive must not exist. The sampling seed must match the static first epoch. The generator verifies all static output hashes and the original snapshot hash. It copies the static controls and shared Dev files unchanged, then materializes epochs two through five.

```text
dynamic_pool_uniform_seed42/
  baseline/train/               unchanged ranked controls
  train/                        unchanged static controls; dynamic epoch one
  dev/                          unchanged development instances
  resampling_report.json        original static audit
  epochs/epoch_002/              per-epoch Hard/Mixed and manifest
  epochs/epoch_003/
  epochs/epoch_004/
  epochs/epoch_005/
  epoch_schedule.json           ordered paths, hashes, budgets, and fixed-pair fingerprints
  dynamic_sampling_report.json  per-issue changes and cumulative hard-file exposure
```

Issues whose whole available hard pool is already selected cannot gain additional hard files. Other issues may occasionally draw the same set again. The algorithm does not force a change, which would alter the intended uniform distribution.

## Train in One Continuous Run

```bash
python scripts/train_codebert.py \
  --train-pairs data/processed/codebert/dynamic_pool_uniform_seed42/train/hard.jsonl \
  --strategy hard \
  --epoch-schedule data/processed/codebert/dynamic_pool_uniform_seed42/epoch_schedule.json \
  --dev-instances data/processed/codebert/dynamic_pool_uniform_seed42/dev/instances.jsonl \
  --cache-dir /path/to/codebert_cache \
  --output-dir /path/to/new_dynamic_hard_run \
  --device cuda --precision fp32 \
  --objective pairwise --truncation query_aware \
  --epochs 5 --learning-rate 2e-5 \
  --batch-size 1 --accumulation-steps 4 --seed 42
```

For Mixed, change the pair file and strategy. `--epoch-schedule` requires `--epochs` and rejects Random. A prefix of the prepared schedule is allowed, but runs with different epoch budgets are reported separately. `--updates` alone cannot define dynamic epoch boundaries and is rejected.

For the supplied dataset, every epoch retains 8,244 issue-file pairs and 6,183 pairwise comparisons. Five epochs retain 7,730 optimizer updates and 61,830 model input presentations. Generating new samples adds no model-scoring pass and no optimizer updates.

Do not simulate this experiment with five separate one-epoch training invocations: loading only model weights would reset optimizer state. Saved checkpoints remain inference-only; exact interrupted-training resume is outside this change.

## Colab and Evaluation

`colab_dynamic_pool_uniform.ipynb` uses a separate local project/data directory and a false-by-default training switch. It shares the code release with the static notebook and uses `dynamic_pool_uniform_seed42_colab.tar.gz` for data. Do not replace files used by an active Colab training process. Upload new artifacts and start the dynamic experiment after the active job completes, or use a separate runtime.

The model cache in `/content` is temporary. Download the pinned base CodeBERT in each fresh runtime before starting any new training arm. Independent evaluation instead loads the complete saved `best/` checkpoint.

Evaluate using the existing `evaluate_codebert.py`; dynamic models have the same inference format. Export comparisons using `summarize_codebert_sampling.py --data-root` pointing to the dynamic dataset. That dataset also contains static controls, so existing static reports can be compared by file hashes. Dynamic reports additionally require the exact schedule hash and a complete epoch audit.

Do not infer success from training loss alone. The primary comparison is dynamic versus static pool-uniform under the same model seed and update budget. Report Dev Recall@5 and MRR, paired issue-level differences, and repeated seeds where feasible. Dev selects checkpoints and does not replace final Test evaluation.

## Validation and Acceptance

```bash
python3 -m unittest discover -s tests -p test_codebert_resampling.py -v
python3 -m unittest discover -s tests -p test_codebert_dynamic.py -v
python -m pytest tests/test_codebert_neural.py -q
```

Data tests check first-epoch byte equality, immutable static outputs, fixed issue order and positive/random/fallback content, reproducible draws, unchanged budgets, pool saturation, tamper detection, and transactional failure handling. Neural tests use tiny random RoBERTa weights without downloading CodeBERT; they verify that a constant epoch provider reproduces static parameter updates and that data refresh retains one optimizer and exact partial-group accounting.

No result table is prefilled with assumed dynamic gains. GPU performance remains an empirical outcome.
