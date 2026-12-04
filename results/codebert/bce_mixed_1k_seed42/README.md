# CodeBERT BCE development run with mixed negatives

This run uses the original static Mixed sampler and binary cross-entropy. It is a development run for the initial negative-sampling comparison. The pool-uniform test results, pairwise and listwise runs, and H3 analysis use separate experiment protocols.

The preparation manifest retains 863 of 1,000 selected SWE-bench train issues, yielding 2,061 positives and 6,183 negatives. The Mixed sampler used 2,903 BM25-hard negatives, 3,080 random negatives, and 200 random replacements for insufficient hard candidates. The development input contains 225 issues. Metrics average over the 223 with eligible gold files. CodeBERT reorders the original BM25 top-30 candidates.

Training used seed 42, FP32, five epochs, AdamW with learning rate `2e-5` and weight decay `0.01`, microbatch size 1, and four accumulation steps. Development evaluation ran every 2,061 optimizer steps. Checkpoint selection used development Recall@5, with MRR as the tiebreaker.

| Run | Step | Recall@1 | Recall@5 | Recall@10 | Recall@30 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 on the same development candidates | | 0.3405 | 0.6318 | 0.7818 | 0.8973 | 0.6296 |
| Mixed, selected checkpoint | 8,244 | 0.0481 | 0.2486 | 0.4411 | 0.8973 | 0.2534 |
| Mixed, last epoch | 10,305 | 0.0482 | 0.2196 | 0.4586 | 0.8973 | 0.2388 |

[Epoch metrics](epochs.csv) include mean training loss and six ranking metrics. [Training and development curves](curves.png) mark the selected checkpoint.

| Prepared input | SHA-256 |
| --- | --- |
| Mixed training pairs | `e451df0b23a7ab47ba495300b23ac583e42c07d95aa62acb5ab0d0b3c16ed13d` |
| Development candidates | `040427a85221cf5e47dfb654fcab43fbf8c3fdb3001201db80c2645128357da4` |
