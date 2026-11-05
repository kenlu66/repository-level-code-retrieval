# Source Layout

Keep the layout small until the implementation requires another boundary:

- `utility/swebench.py`: load Parquet records and derive gold file labels.
- `utility/repository.py`: read bare Git repositories, filter candidate files,
  and build compact source-file representations.
- `utility/evaluation.py`: shared file-localization metrics.
- `experiments/bm25/bm25.py`: tokenization, BM25 indexing, and ranking.
- `experiments/bm25/run.py`: assemble the shared utilities into the BM25 run.

Command-line argument parsing belongs in `scripts/`. Split a module only after
it becomes difficult to review or is independently reused by another experiment.
