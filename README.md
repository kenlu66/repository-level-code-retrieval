# Neural File Localization with Controlled Negative Sampling

The project ranks pre-fix Python source files for SWE-bench issues. BM25 retrieves up to 30 candidates; a fully fine-tuned CodeBERT cross-encoder reranks compact file summaries. Patch-modified eligible files define positive labels. Experiments compare repository-wide Random, BM25-ranked Hard, and Mixed negatives, followed by static and dynamic pool-uniform variants.

## Experiment Guides

- [Original CodeBERT pipeline](EXPERIMENT_2.md)
- [Pairwise loss and query-aware inputs](CODEBERT_PAIRWISE_QUERY_AWARE.md)
- [Preserved static pool-uniform experiment](COLAB_POOL_UNIFORM.md)
- [Dynamic pool-uniform experiment](DYNAMIC_POOL_UNIFORM.md)
- [Static Colab experiment notebook](colab_pool_uniform.ipynb)
- [Dynamic Colab experiment notebook](colab_dynamic_pool_uniform.ipynb)

## Reproducibility

Model training uses Python 3.12 and `requirements-codebert-neural.txt`; plotting additionally uses Matplotlib 3.10.6. The pool-uniform data generators only require the Python standard library. Data paths and manifests are explicit, source and output files are hashed, and existing output directories are never silently overwritten.

Ranked and static experiments remain available. Dynamic sampling is opt-in through `--epoch-schedule` and preserves the first static epoch, fixed labels, sampling budgets, and continuous optimizer state. Source tests do not require the private/local dataset or pretrained weights.

```bash
python -m pytest tests -q
```

Use `scripts/package_codebert_experiments.py` to create a portable source release with per-file hashes. Data, model weights, local snapshots, and experiment releases live under the ignored `data/` directory and must be shared separately. No Git operation, publication, or remote synchronization is required to prepare or run these experiments.

## Results

Committed historical metrics are under `results/`. New notebooks render actual completed runs from the configured results directory. Matched comparisons verify training and Dev data identities, keep distinct protocols/seeds separate, and retain each run's hardware/software metadata. Checkpoints are selected by Dev Recall@5 and then MRR. Test data is reserved for final evaluation.

The fixed Random/static-Hard/static-Mixed Test workflow is documented in [TEST_EVALUATION.md](TEST_EVALUATION.md) and implemented in [colab_test_evaluation.ipynb](colab_test_evaluation.ipynb). It freezes model identities, reuses prepared Test candidates, and exports matched BM25/neural results, H1/H2 differences, coverage, and figures without retraining.
