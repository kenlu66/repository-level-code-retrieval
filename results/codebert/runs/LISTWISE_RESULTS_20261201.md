# CodeBERT Listwise + Query-aware results (2026-12-01)

All three runs use the same prepared Train/Dev data, seed 42, five exact epochs,
an effective batch of four issue lists, learning rate 2e-5, FP32, temperature
1.0, and query-aware truncation. Checkpoint selection maximizes Dev Recall@5,
then MRR. No Test results are used here.

![Listwise loss curves](listwise_loss_curves_20261201.png)

## Best Dev results

| Method | Best epoch | R@1 | R@5 | R@10 | MRR | All-gold@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | - | 0.3405 | 0.6318 | 0.7818 | 0.6296 | 0.4978 |
| Random Pairwise | 4 | 0.3466 | 0.6842 | 0.7854 | 0.6535 | 0.5695 |
| Random Listwise | 3 | **0.3969** | **0.6900** | 0.7738 | **0.6896** | 0.5650 |
| Hard Pairwise | 4 | 0.3469 | **0.6226** | **0.7223** | 0.6258 | 0.4933 |
| Hard Listwise | 3 | **0.3733** | 0.6132 | 0.7149 | **0.6320** | **0.5022** |
| Mixed Pairwise | 1 | 0.3593 | **0.6704** | **0.7821** | 0.6480 | 0.5516 |
| Mixed Listwise | 2 | **0.3710** | 0.6658 | 0.7671 | **0.6588** | 0.5516 |

All methods have Candidate Recall@30 = 0.8973 because they rerank the same
BM25 top-30 candidates.

Relative to the matching Pairwise runs, Listwise changes Dev Recall@5 by +0.59
percentage points for Random, -0.94 for Hard, and -0.46 for Mixed. Listwise
improves MRR for all three strategies (+3.62, +0.62, and +1.08 points,
respectively), indicating a stronger effect at the very top of the ranking than
on overall top-five coverage.

## Dev Recall@5 by epoch

| Epoch | Random | Hard | Mixed |
|---:|---:|---:|---:|
| 1 | 0.3732 | 0.1269 | 0.3708 |
| 2 | 0.6826 | 0.6078 | **0.6658** |
| 3 | **0.6900** | **0.6132** | 0.6617 |
| 4 | 0.6810 | 0.6054 | 0.6409 |
| 5 | 0.6829 | 0.6059 | 0.6640 |

The checkpoint selector correctly retained epoch 3 for Random and Hard and
epoch 2 for Mixed. Five epochs were sufficient; later epochs did not improve
the primary selection metric. Evaluation only once per epoch means a better
checkpoint between these boundaries may have been missed.

## Training behavior and resources

| Strategy | Epoch 1 mean loss | Epoch 5 mean loss | Max pre-clip grad norm | GPU | Wall time | Peak CUDA allocated |
|---|---:|---:|---:|---|---:|---:|
| Random | 1.6288 | 0.7221 | 90.49 | V100 16 GB | 47:30 | 3.95 GB |
| Hard | 1.8637 | 0.8989 | 95.65 | RTX 6000 | 56:56 | 3.93 GB |
| Mixed | 1.8161 | 0.8702 | 261.09 | V100 16 GB | 50:26 | 3.94 GB |

Loss decreased across every epoch for every strategy. There were no non-finite
losses, non-finite gradients, or zero-gradient updates. The logged gradient norm
is measured before clipping, and nearly every update exceeded the configured
1.0 clipping threshold. This kept training stable but means the optimizer often
used a normalized/clipped gradient. Mixed had five updates above a pre-clip norm
of 100, without a corresponding numerical failure.

The theoretical dataset-average lower bound for the uniform multi-positive
Listwise loss is approximately 0.487, rather than zero. Each run processed
41,220 logical issue-file inputs. Activation checkpointing recomputed 30,700
inputs, for 71,920 encoder forward input computations per run. Peak GPU memory
stayed below 4 GB allocated, so the four-file chunks safely supported V100.

These are single-seed Dev results. Pairwise and Listwise see the same prepared
pairs and truncation policy, but their encoder computation and positive-example
presentation patterns differ. The results support Random Listwise as the best
current Dev R@5/MRR configuration; they do not establish Test performance or
statistical significance.

## Local artifacts

- `random_listwise_query_aware_20261201_7449168/`
- `hard_listwise_query_aware_20261201_7449173/`
- `mixed_listwise_query_aware_20261201_7449174/`

Each directory contains the downloaded Slurm log, `training.jsonl`, and
`report.json`. Large model checkpoints remain on the PACE shared filesystem.
