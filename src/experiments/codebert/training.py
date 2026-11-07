"""Small explicit step-budget trainer; identical settings across sampling arms."""

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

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
    updates: int = 10
    batch_size: int = 1
    accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    eval_every: int = 5
    precision: str = "fp32"

    def validate(self):
        if min(self.updates, self.batch_size, self.accumulation_steps, self.eval_every) <= 0:
            raise ValueError("Training counts must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16, or bf16")


def train(
    model: CodeBERTCrossEncoder, pairs: list[dict], config: TrainConfig,
    *, output_dir: Path, evaluate, provenance: dict | None = None,
) -> dict:
    """Run exactly N updates; select checkpoint by dev Recall@5, then MRR.

    Seed BEFORE model construction as well as here for matched initialization.
    Batch indices cycle through independently shuffled permutations, wrapping at
    boundaries to keep effective batch size and update counts identical. No
    test-set scores enter selection. CPU uses FP32; AMP is CUDA-only.
    """
    config.validate()
    if not pairs or any(p["label"] not in (0, 1) for p in pairs):
        raise ValueError("Training requires nonempty binary-labeled pairs")
    device = next(model.parameters()).device
    if config.precision != "fp32" and device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bf16")
    output_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
    criterion = nn.BCEWithLogitsLoss()
    rng = random.Random(config.seed)
    indices = []

    def next_pair():
        if not indices:
            indices.extend(rng.sample(range(len(pairs)), len(pairs)))
        return pairs[indices.pop()]

    best_key, best_update, best_metrics = None, None, None
    history = []
    started = time.perf_counter()
    with (output_dir / "training.jsonl").open("w", encoding="utf-8") as log:
        for update in range(1, config.updates + 1):
            update_started = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for _ in range(config.accumulation_steps):
                batch_pairs = [next_pair() for _ in range(config.batch_size)]
                batch = model.encode_pairs([p["query"] for p in batch_pairs],
                                           [p["file_summary"] for p in batch_pairs])
                labels = torch.tensor([p["label"] for p in batch_pairs], dtype=torch.float32, device=device)
                with torch.autocast(device_type=device.type, dtype=dtype,
                                    enabled=config.precision != "fp32"):
                    loss = criterion(model(**batch).float(), labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                mean_loss += loss.item() / config.accumulation_steps
                scaler.scale(loss / config.accumulation_steps).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            record = {"update": update, "loss": mean_loss, "grad_norm": float(grad_norm),
                      "train_seconds": time.perf_counter() - update_started}
            if update % config.eval_every == 0 or update == config.updates:
                metrics = evaluate(model)
                key = (metrics["recall_at_5"], metrics["reciprocal_rank"])
                if not all(math.isfinite(value) for value in key):
                    raise ValueError("Non-finite dev selection metrics")
                record["dev_metrics"] = metrics
                if best_key is None or key > best_key:
                    best_key, best_update, best_metrics = key, update, metrics
                    model.save_checkpoint(output_dir / "best", metadata={
                        "train_config": asdict(config), "update": update,
                        "dev_metrics": metrics, "provenance": provenance or {},
                    })
            history.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
    report = {
        "train_config": asdict(config), "training_pairs": len(pairs),
        "best_update": best_update, "best_dev_metrics": best_metrics,
        "history": history, "provenance": provenance or {},
        "effective_batch_size": config.batch_size * config.accumulation_steps,
        "pair_presentations": config.updates * config.batch_size * config.accumulation_steps,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
