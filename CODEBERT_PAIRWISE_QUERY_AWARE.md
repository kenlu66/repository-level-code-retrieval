# CodeBERT Pairwise 与 Query-aware 改动清单

两项改动都复用现有 Random、Hard、Mixed JSONL。Pairwise 在训练时配对，Query-aware 在编码时选摘要片段。两个选项可独立切换，默认仍是 `bce` 和 `prefix`。

## 1. Pairwise Ranking Loss

在 [training.py](src/experiments/codebert/training.py#L70) 中，`ranking_comparisons()` 按 `instance_id` 建立正负样本池，检查同一 issue 的文本一致，再用固定种子打乱负样本并轮流配给正样本。对于当前 3:1 的数据，每个正样本配三个负样本，每个负样本使用一次。

```python
# training.py · 排在同一个 issue 的循环内部
rng.shuffle(negatives)
comparisons.extend((positives[i % len(positives)], negative)
                   for i, negative in enumerate(negatives))
```

共享的 CodeBERT 对正负文件分别输出原始 logit。训练循环将输出按正负顺序还原成 `[comparison, 2]`，直接计算 Pairwise Logistic Loss。BCE 分支继续用 `BCEWithLogitsLoss`。

```python
def pairwise_logistic_loss(positive_logits, negative_logits):
    return nn.functional.softplus(negative_logits - positive_logits).mean()

# training.py · 训练循环中的 Pairwise 分支
scores = logits.reshape(-1, 2)
loss = pairwise_logistic_loss(scores[:, 0], scores[:, 1])
```

`TrainConfig.schedule()` 和 `_update_examples()` 支持精确 epoch 或固定更新步数。精确 epoch 每轮重新打乱，最后一组即使不满也执行一次更新。每个 micro-batch 按实际训练单位占本次更新的比例加权，累积后裁剪全局梯度范数至 1.0。日志记录裁剪前的范数。 [步数计算](src/experiments/codebert/training.py#L61) · [梯度累积与裁剪](src/experiments/codebert/training.py#L175)

```python
weight = len(batch_examples) / len(group)
mean_loss += loss.item() * weight
scaler.scale(loss * weight).backward()
```

下表按每组 863 条 Train issues、micro-batch 1 和梯度累积 4 计算。

| Objective | 每轮训练单位 | 每轮更新 | 5 轮更新 | 5 轮模型输入数 |
|---|---:|---:|---:|---:|
| BCE | 8,244 个 issue–file pairs | 2,061 | 10,305 | 41,220 |
| Pairwise | 6,183 个 comparisons | 1,546 | 7,730 | 61,830 |

每个 Pairwise comparison 包含两个 issue–file 输入。训练报告增加了训练单位、每轮和实际总步数、累计 comparisons、累计模型输入数、CUDA 峰值显存。 [报告字段](src/experiments/codebert/training.py#L203)

## 2. Query-aware Truncation

新增 [truncation.py](src/experiments/codebert/truncation.py)。`_split_summary()` 从已有 AST-v1 文本中提取文件路径、类声明、函数和方法签名，以及模块和成员 docstring。AST-v1 是纯文本，文档中形似声明的行可能被当成签名。只有路径的摘要继续使用路径。 [摘要解析](src/experiments/codebert/truncation.py#L53)

相关性计算读取完整的 issue 文本，包括 traceback 和报错信息。匹配时使用完整标识符、拆开的 `snake_case`、`camelCase` 和路径片段。优先保留直接出现的函数或类名，再按词汇重合度排。同一文件的片段选择只读取 issue 和摘要。

```python
def relevance(fragment):
    _, words = _terms(fragment.text)
    leaf = fragment.symbol.rsplit(".", 1)[-1].lower()
    explicit = leaf in query_symbols and len(leaf) > 1 and leaf not in _COMMON
    qualified = "." in fragment.symbol and fragment.symbol.lower() in lower_query
    overlap = len(words & query_terms)
    return (qualified or explicit, qualified, overlap + overlap / max(1, len(words)))
```

`InputConfig` 定义默认预算。短 issue 剩余的空间留给文件，长 issue 同时保留开头和末尾。文件侧先放路径，再保留全局结构、相关签名和 docstring。预算有剩余时优先补充完整声明，长路径优先保留文件名。所有预算按 tokenizer 计数，512 的总上限包含特殊 tokens。 [预算配置](src/experiments/codebert/truncation.py#L25) · [编码入口](src/experiments/codebert/truncation.py#L91)

```python
max_length: int = 512
query_token_cap: int = 192
path_tokens: int = 32
global_tokens: int = 48
signature_tokens: int = 180
docstring_tokens: int = 56
query_tail_fraction: float = 0.25
```

```python
fill(outline, config.global_tokens)
fill(ranked_signatures, config.signature_tokens)
fill(ranked_docs, config.docstring_tokens)
fill(ranked_signatures, budget)
fill(ranked_docs, budget)
```

## 3. 训练、评估和测试接入

| 文件 | 改动位置和用途 |
|---|---|
| [model.py](src/experiments/codebert/model.py#L54) | `encode_pairs()` 统一调用 `PairInputEncoder`。checkpoint 写入 `input_encoding`，加载时恢复策略和预算。旧 checkpoint 默认使用 `prefix`。 |
| [diagnostics.py](src/experiments/codebert/diagnostics.py#L16) | `inspect_pair()` 调用实际编码器，记录截断前后 token 数、路径和文件名保留情况、完整签名数及解码后的输入文本。 |
| [train_codebert.py](scripts/train_codebert.py#L30) | 支持独立选择 `--objective bce\|pairwise` 与 `--truncation prefix\|query_aware`，并接入 `--query-token-cap`、`--epochs`、`--updates` 和 `--eval-every`。 |
| [evaluate_codebert.py](scripts/evaluate_codebert.py#L46) | 评估从 checkpoint 恢复截断策略，`metrics.json` 记录实际输入配置。候选文件仍使用原有 BM25 top-30。 |
| [test_codebert_neural.py](tests/test_codebert_neural.py#L176) | 新增五项测试，覆盖 loss 与梯度、同 issue 配对及复现、最后一个不满组的步数、长文本与 checkpoint 重载，以及使用完整 issue 匹配标识符。 |

训练入口把 CLI 的截断选项交给模型配置，模型将每个 issue–file 对交给同一个编码器。

```python
# scripts/train_codebert.py
input_config = InputConfig(truncation=args.truncation, query_token_cap=args.query_token_cap)
model = CodeBERTCrossEncoder.from_pretrained(cache_dir=args.cache_dir, input_config=input_config).to(args.device)

# src/experiments/codebert/model.py · encode_pairs()
ids = [self.input_encoder.pair_ids(query, summary)
       for query, summary in zip(queries, summaries, strict=True)]
```

## 4. 验证记录

- 真实数据小子集通过 `bce + prefix` 和 `pairwise + query_aware` 的 CUDA FP32 短训。Pairwise checkpoint 重载后复现小规模 Dev 指标，也通过了 Test 推理验证。
- 回归测试 68 项通过，1 项失败。失败来自已有的 Windows 路径正则问题。 [失败项](tests/test_repository.py#L93)
- 同一批 Random Train 和 Dev 上，BCE + Prefix 的最佳 Dev Recall@5 为 58.86%，Pairwise + Query-aware 为 68.42%。两次同时切换了训练目标和截断策略，每轮模型输入量也有变化。这组结果反映的是合并效果。
