"""Small explicit step-budget trainer; identical settings across sampling arms."""

import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .diagnostics import inspect_pair
from .model import CodeBERTCrossEncoder


def seed_everything(seed: int):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    updates: int | None = None
    batch_size: int = 1
    accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    eval_every: int | None = None
    precision: str = "fp32"
    objective: str = "bce"
    epochs: int | None = None
    listwise_temperature: float = 1.0
    listwise_file_batch_size: int = 8

    def validate(self):
        counts = (self.updates, self.batch_size, self.accumulation_steps, self.eval_every,
                  self.epochs, self.listwise_file_batch_size)
        if any(value is not None and value <= 0 for value in counts):
            raise ValueError("Training counts must be positive")
        if self.updates is not None and self.epochs is not None:
            raise ValueError("Choose either updates or epochs")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16, or bf16")
        if self.objective not in ("bce", "pairwise", "listwise"):
            raise ValueError("objective must be bce, pairwise, or listwise")
        if not math.isfinite(self.listwise_temperature) or self.listwise_temperature <= 0:
            raise ValueError("listwise_temperature must be positive and finite")

    def schedule(self, examples_per_epoch):
        if examples_per_epoch <= 0:
            raise ValueError("Training requires at least one example")
        per_epoch = math.ceil(examples_per_epoch / (self.batch_size * self.accumulation_steps))
        updates = per_epoch * self.epochs if self.epochs is not None else (self.updates or 10)
        eval_every = self.eval_every or (per_epoch if self.epochs is not None else 5)
        return updates, per_epoch, eval_every


def ranking_comparisons(pairs, *, seed=42):
    """Compare each negative once against a positive from the same issue."""
    grouped = defaultdict(lambda: ([], []))
    for pair in pairs:
        grouped[pair["instance_id"]][pair["label"]].append(pair)
    comparisons = []
    rng = random.Random(seed)
    for negatives, positives in grouped.values():
        if not positives or len(negatives) < len(positives):
            raise ValueError("Each issue needs at least one negative per positive")
        if len({pair["query"] for pair in (*positives, *negatives)}) != 1:
            raise ValueError("An instance ID has inconsistent issue text")
        rng.shuffle(negatives)
        comparisons.extend((positives[i % len(positives)], negative)
                           for i, negative in enumerate(negatives))
    return comparisons


def pairwise_logistic_loss(positive_logits, negative_logits):
    return nn.functional.softplus(negative_logits - positive_logits).mean()


def listwise_groups(pairs):
    """Collect one variable-length positive/negative list per issue."""
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["instance_id"]].append(pair)
    groups = []
    for instance_id, issue_pairs in grouped.items():
        labels = {pair["label"] for pair in issue_pairs}
        if labels != {0, 1}:
            raise ValueError(f"Listwise issue {instance_id} needs positive and negative files")
        if len({pair["query"] for pair in issue_pairs}) != 1:
            raise ValueError("An instance ID has inconsistent issue text")
        groups.append(issue_pairs)
    return groups


def listwise_softmax_loss(logits, labels, *, temperature=1.0):
    """Cross-entropy with uniform target mass over all relevant files."""
    if logits.ndim != 1 or labels.ndim != 1 or logits.shape != labels.shape or logits.numel() == 0:
        raise ValueError("Listwise logits and labels must be equal nonempty vectors")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Listwise labels must be binary")
    positives = labels.bool()
    if not positives.any() or positives.all():
        raise ValueError("A listwise group needs positive and negative files")
    log_probabilities = nn.functional.log_softmax(logits / temperature, dim=0)
    return -log_probabilities[positives].mean()


def _update_examples(examples, config, updates):
    rng = random.Random(config.seed)
    size = config.batch_size * config.accumulation_steps
    if config.epochs is not None:
        for _ in range(config.epochs):
            order = rng.sample(range(len(examples)), len(examples))
            order.reverse()
            for start in range(0, len(order), size):
                yield [examples[index] for index in order[start:start + size]]
        return

    def shuffled_stream():
        while True:
            yield from reversed(rng.sample(range(len(examples)), len(examples)))

    order = shuffled_stream()
    for _ in range(updates):
        yield [examples[index] for index in islice(order, size)]


def train(
    model: CodeBERTCrossEncoder, pairs: list[dict], config: TrainConfig,
    *, output_dir: Path, evaluate, provenance: dict | None = None,
) -> dict:
    """Run an update budget or exact shuffled epochs; select by Recall@5 then MRR.

    Seed BEFORE model construction as well as here for matched initialization.
    Explicit updates retain legacy wraparound. Exact epochs flush the last
    partial accumulation group, with loss weighted by the number of examples.
    """
    config.validate()
    if not pairs or any(p["label"] not in (0, 1) for p in pairs):
        raise ValueError("Training requires nonempty binary-labeled pairs")
    device = next(model.parameters()).device
    if config.precision != "fp32" and device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bf16")
    pairwise = config.objective == "pairwise"
    listwise = config.objective == "listwise"
    if pairwise:
        examples = ranking_comparisons(pairs, seed=config.seed)
    elif listwise:
        examples = listwise_groups(pairs)
    else:
        examples = pairs
    list_sizes = [len(issue_pairs) for issue_pairs in examples] if listwise else []
    updates, updates_per_epoch, eval_every = config.schedule(len(examples))
    actual_config = {**asdict(config), "updates": updates, "eval_every": eval_every}
    input_settings = model.input_settings()
    if device.type == "cuda" and config.precision == "fp32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(config.seed)
    print(json.dumps({"objective": config.objective, "examples_per_epoch": len(examples),
                      "optimizer_updates_per_epoch": updates_per_epoch, "optimizer_updates": updates,
                      "eval_every": eval_every, "input_encoding": input_settings,
                      "listwise_temperature": config.listwise_temperature if listwise else None,
                      "listwise_file_batch_size": config.listwise_file_batch_size if listwise else None,
                      "maximum_list_size": max(list_sizes) if listwise else None}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
    criterion = nn.BCEWithLogitsLoss()
    best_key, best_update, best_metrics = None, None, None
    history = []
    presentations = 0
    inputs_processed = 0
    checkpointed_inputs = 0
    started = time.perf_counter()
    with (output_dir / "training.jsonl").open("w", encoding="utf-8") as log:
        for update, group in enumerate(_update_examples(examples, config, updates), start=1):
            update_started = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for start in range(0, len(group), config.batch_size):
                batch_examples = group[start:start + config.batch_size]
                if pairwise:
                    batch_pairs = [pair for comparison in batch_examples for pair in comparison]
                elif listwise:
                    batch_pairs = [pair for issue_pairs in batch_examples for pair in issue_pairs]
                else:
                    batch_pairs = batch_examples
                if listwise:
                    # A few issues have many gold files and therefore very large
                    # 1:3 sampled lists. Encode bounded file chunks and retain an
                    # exact list-level graph via activation checkpointing.
                    use_checkpoint = len(batch_pairs) > config.listwise_file_batch_size
                    logit_chunks = []
                    for file_start in range(0, len(batch_pairs), config.listwise_file_batch_size):
                        file_pairs = batch_pairs[file_start:file_start + config.listwise_file_batch_size]
                        batch = model.encode_pairs([p["query"] for p in file_pairs],
                                                   [p["file_summary"] for p in file_pairs])
                        with torch.autocast(device_type=device.type, dtype=dtype,
                                            enabled=config.precision != "fp32"):
                            if use_checkpoint:
                                keys = tuple(batch)
                                values = tuple(batch[key] for key in keys)
                                chunk_logits = checkpoint(
                                    lambda *tensors, input_keys=keys: model(
                                        **dict(zip(input_keys, tensors, strict=True))
                                    ),
                                    *values, use_reentrant=False,
                                )
                            else:
                                chunk_logits = model(**batch)
                        logit_chunks.append(chunk_logits.float())
                    logits = torch.cat(logit_chunks)
                    if use_checkpoint:
                        checkpointed_inputs += len(batch_pairs)
                else:
                    batch = model.encode_pairs([p["query"] for p in batch_pairs],
                                               [p["file_summary"] for p in batch_pairs])
                    with torch.autocast(device_type=device.type, dtype=dtype,
                                        enabled=config.precision != "fp32"):
                        logits = model(**batch).float()
                with torch.autocast(device_type=device.type, dtype=dtype,
                                    enabled=config.precision != "fp32"):
                    if pairwise:
                        scores = logits.reshape(-1, 2)
                        loss = pairwise_logistic_loss(scores[:, 0], scores[:, 1])
                    elif listwise:
                        issue_losses = []
                        offset = 0
                        for issue_pairs in batch_examples:
                            size = len(issue_pairs)
                            issue_logits = logits[offset:offset + size]
                            issue_labels = torch.tensor(
                                [pair["label"] for pair in issue_pairs],
                                dtype=torch.long, device=device,
                            )
                            issue_losses.append(listwise_softmax_loss(
                                issue_logits, issue_labels,
                                temperature=config.listwise_temperature,
                            ))
                            offset += size
                        if offset != len(logits):
                            raise RuntimeError("Listwise score boundaries do not match model outputs")
                        loss = torch.stack(issue_losses).mean()
                    else:
                        labels = torch.tensor([p["label"] for p in batch_pairs], dtype=torch.float32, device=device)
                        loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                weight = len(batch_examples) / len(group)
                mean_loss += loss.item() * weight
                scaler.scale(loss * weight).backward()
                inputs_processed += len(batch_pairs)
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            presentations += len(group)
            record = {"update": update, "loss": mean_loss, "grad_norm": float(grad_norm),
                      "examples_in_update": len(group),
                      "train_seconds": time.perf_counter() - update_started}
            if update % eval_every == 0 or update == updates:
                metrics = evaluate(model)
                key = (metrics["recall_at_5"], metrics["reciprocal_rank"])
                if not all(math.isfinite(value) for value in key):
                    raise ValueError("Non-finite dev selection metrics")
                record["dev_metrics"] = metrics
                if best_key is None or key > best_key:
                    best_key, best_update, best_metrics = key, update, metrics
                    model.save_checkpoint(output_dir / "best", metadata={
                        "train_config": actual_config, "update": update,
                        "dev_metrics": metrics, "provenance": provenance or {},
                    })
            history.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
    report = {
        "train_config": actual_config, "training_pairs": len(pairs),
        "objective": config.objective, "input_encoding": input_settings,
        "example_unit": ("comparison" if pairwise else
                         "issue_list" if listwise else "issue_file_pair"),
        "examples_per_epoch": len(examples), "optimizer_updates_per_epoch": updates_per_epoch,
        "optimizer_updates": len(history),
        "best_update": best_update, "best_dev_metrics": best_metrics,
        "history": history, "provenance": provenance or {},
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "effective_batch_unit": "issue_list" if listwise else
                                "comparison" if pairwise else "issue_file_pair",
        "pair_presentations": inputs_processed,
        "issue_file_inputs_processed": inputs_processed,
        "activation_checkpointed_inputs": checkpointed_inputs,
        "encoder_forward_input_computations": inputs_processed + checkpointed_inputs,
        "comparisons_per_pass": len(examples) if pairwise else None,
        "comparison_presentations": presentations if pairwise else None,
        "issue_lists_per_pass": len(examples) if listwise else None,
        "issue_list_presentations": presentations if listwise else None,
        "minimum_list_size": min(list_sizes) if listwise else None,
        "maximum_list_size": max(list_sizes) if listwise else None,
        "mean_list_size": sum(list_sizes) / len(list_sizes) if listwise else None,
        "elapsed_seconds": time.perf_counter() - started,
    }
    diagnostic_indices = sorted({0, min(1, len(pairs) - 1),
                                 max(range(len(pairs)), key=lambda i: len(pairs[i]["file_summary"]))})
    report["input_diagnostics"] = [
        {"instance_id": pairs[index].get("instance_id"),
         **inspect_pair(model.tokenizer, pairs[index]["query"], pairs[index]["file_summary"],
                        input_encoder=model.input_encoder)}
        for index in diagnostic_indices
    ]
    if device.type == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        report["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
