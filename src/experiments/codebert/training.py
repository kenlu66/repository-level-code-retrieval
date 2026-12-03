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

    def validate(self):
        counts = (self.updates, self.batch_size, self.accumulation_steps, self.eval_every, self.epochs)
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
        if self.objective not in ("bce", "pairwise"):
            raise ValueError("objective must be bce or pairwise")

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


def _update_examples(examples, config, updates, *, epoch_examples=None):
    rng = random.Random(config.seed)
    size = config.batch_size * config.accumulation_steps
    if config.epochs is not None:
        for epoch in range(1, config.epochs + 1):
            current = examples if epoch_examples is None else epoch_examples(epoch)
            if len(current) != len(examples):
                raise ValueError("Epoch refresh changed the number of training examples")
            order = rng.sample(range(len(current)), len(current))
            order.reverse()
            for start in range(0, len(order), size):
                yield [current[index] for index in order[start:start + size]]
        return

    def shuffled_stream():
        while True:
            yield from reversed(rng.sample(range(len(examples)), len(examples)))

    if epoch_examples is not None:
        raise ValueError("Epoch-specific data requires an explicit epoch budget")
    order = shuffled_stream()
    for _ in range(updates):
        yield [examples[index] for index in islice(order, size)]


def train(
    model: CodeBERTCrossEncoder, pairs: list[dict], config: TrainConfig,
    *, output_dir: Path, evaluate, provenance: dict | None = None,
    epoch_pairs=None, epoch_metadata=None,
) -> dict:
    """Run an update budget or exact shuffled epochs; select by Recall@5 then MRR.

    Seed BEFORE model construction as well as here for matched initialization.
    Explicit updates retain legacy wraparound. Exact epochs flush the last
    partial accumulation group, with loss weighted by the number of examples.
    """
    config.validate()
    if epoch_pairs is not None and config.epochs is None:
        raise ValueError("Dynamic sampling requires epochs, not a fixed update budget")
    if not pairs or any(p["label"] not in (0, 1) for p in pairs):
        raise ValueError("Training requires nonempty binary-labeled pairs")
    device = next(model.parameters()).device
    if config.precision != "fp32" and device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bf16")
    pairwise = config.objective == "pairwise"
    examples = ranking_comparisons(pairs, seed=config.seed) if pairwise else pairs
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
                      "eval_every": eval_every, "input_encoding": input_settings}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
    criterion = nn.BCEWithLogitsLoss()
    best_key, best_update, best_metrics = None, None, None
    history = []
    presentations = 0
    sampling_epochs = []
    started = time.perf_counter()

    def examples_for_epoch(epoch):
        if epoch == 1:
            current = examples
        else:
            current_pairs = epoch_pairs(epoch)
            if len(current_pairs) != len(pairs) or any(p["label"] not in (0, 1) for p in current_pairs):
                raise ValueError("Epoch refresh changed the pair budget or binary labels")
            current = ranking_comparisons(current_pairs, seed=config.seed) if pairwise else current_pairs
        entry = {"epoch": epoch, "training_examples": len(current),
                 **(epoch_metadata(epoch) if epoch_metadata is not None else {})}
        sampling_epochs.append(entry)
        with (output_dir / "epoch_sampling.jsonl").open("a", encoding="utf-8") as audit:
            audit.write(json.dumps(entry) + "\n")
        print(json.dumps({"event": "epoch_sampling", **entry}), flush=True)
        return current

    with (output_dir / "training.jsonl").open("w", encoding="utf-8") as log:
        groups = _update_examples(examples, config, updates,
                                  epoch_examples=examples_for_epoch if epoch_pairs is not None else None)
        for update, group in enumerate(groups, start=1):
            update_started = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for start in range(0, len(group), config.batch_size):
                batch_examples = group[start:start + config.batch_size]
                batch_pairs = [pair for comparison in batch_examples for pair in comparison] if pairwise else batch_examples
                batch = model.encode_pairs([p["query"] for p in batch_pairs],
                                           [p["file_summary"] for p in batch_pairs])
                with torch.autocast(device_type=device.type, dtype=dtype,
                                    enabled=config.precision != "fp32"):
                    logits = model(**batch).float()
                    if pairwise:
                        scores = logits.reshape(-1, 2)
                        loss = pairwise_logistic_loss(scores[:, 0], scores[:, 1])
                    else:
                        labels = torch.tensor([p["label"] for p in batch_pairs], dtype=torch.float32, device=device)
                        loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                weight = len(batch_examples) / len(group)
                mean_loss += loss.item() * weight
                scaler.scale(loss * weight).backward()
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
        "example_unit": "comparison" if pairwise else "issue_file_pair",
        "examples_per_epoch": len(examples), "optimizer_updates_per_epoch": updates_per_epoch,
        "optimizer_updates": len(history),
        "best_update": best_update, "best_dev_metrics": best_metrics,
        "history": history, "provenance": provenance or {},
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "pair_presentations": presentations * (2 if pairwise else 1),
        "issue_file_inputs_processed": presentations * (2 if pairwise else 1),
        "comparisons_per_pass": len(examples) if pairwise else None,
        "comparison_presentations": presentations if pairwise else None,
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
    if epoch_pairs is not None:
        report["sampling_epochs"] = sampling_epochs
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
