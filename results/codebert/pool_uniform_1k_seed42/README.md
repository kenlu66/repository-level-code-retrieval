# Pool Uniform Experiment Results

This folder preserves the runs selected by the original Colab summary. It does not select new runs or rerank repeated experiments by score.

Source summary on Drive: `reports/sampling_20261202_181324_619363_UTC/results.json`.

| Protocol | Condition | R@5 | MRR | Best update | Independent Dev evaluations |
|---|---|---:|---:|---:|---:|
| 1b8b31dcce5e | hard_dynamic | 0.6675 | 0.6821 | 3092 | 1 |
| 1b8b31dcce5e | hard_uniform | 0.6635 | 0.6745 | 7730 | 1 |
| 1b8b31dcce5e | mixed_dynamic | 0.6780 | 0.6640 | 1546 | 1 |
| 1b8b31dcce5e | mixed_uniform | 0.6795 | 0.6994 | 6184 | 0 |
| 1b8b31dcce5e | random | 0.6761 | 0.6616 | 1546 | 0 |

## Evidence and Reuse

- All table metrics come from the selected training checkpoint on Dev. An evaluation count of zero means independent reloading has not been archived; it does not mean training or training-time Dev evaluation is missing.
- `runs/` contains training reports, learning curves, available environment captures, dynamic epoch audits, and matching independent predictions.
- Model weights remain at the relative Drive locations in `export_manifest.json`. No checkpoints, datasets, smoke tests, failed runs, or model-download logs are copied.
- Original source paths inside reports are retained as provenance. They are not rewritten to pretend that Colab paths exist on another machine.
- The executed notebook is an archival record and may contain enabled training switches. Use the clean notebook at the project root for new experiments.
- Compare matching protocols and seeds. These are Dev results, not held-out Test results.
