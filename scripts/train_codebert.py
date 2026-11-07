"""Tiny step-budget CodeBERT pilot using prepared train pairs and dev candidates."""

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import transformers

from experiments.codebert.data import evaluate_instances, file_digest, load_prepared, load_training_pairs
from experiments.codebert.model import CodeBERTCrossEncoder
from experiments.codebert.training import TrainConfig, seed_everything, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--strategy", choices=["random", "hard", "mixed"], required=True)
    parser.add_argument("--dev-instances", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/huggingface")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    config = TrainConfig(seed=args.seed, updates=args.updates, batch_size=args.batch_size,
                         accumulation_steps=args.accumulation_steps, learning_rate=args.learning_rate,
                         eval_every=args.eval_every, precision=args.precision)
    config.validate()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.threads <= 0 or args.eval_batch_size <= 0:
        parser.error("threads and eval-batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this PyTorch environment")
    pairs, train_ids = load_training_pairs(args.train_pairs, args.strategy)
    dev, manifest = load_prepared(args.dev_instances, expected_split="dev")
    if not any(item.gold_files for item in dev):
        parser.error("Dev input has no eligible gold files")
    if train_ids.intersection(item.instance_id for item in dev):
        parser.error("Train/dev instance IDs overlap")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    model = CodeBERTCrossEncoder.from_pretrained(cache_dir=args.cache_dir).to(args.device)
    provenance = {
        "strategy": args.strategy, "train_pairs_sha256": file_digest(args.train_pairs),
        "dev_instances_sha256": file_digest(args.dev_instances), "dev_manifest": manifest,
        "device": args.device, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "train_instance_ids": sorted(train_ids),
        "dev_instance_ids": [item.instance_id for item in dev],
    }
    if args.device == "cuda":
        provenance["gpu"] = torch.cuda.get_device_name()
    report = train(model, pairs, config, output_dir=args.output_dir,
                   evaluate=lambda current: evaluate_instances(current, dev, batch_size=args.eval_batch_size)[0]["metrics"],
                   provenance=provenance)
    print(json.dumps({"best_update": report["best_update"], "checkpoint": str(args.output_dir / "best")}))


if __name__ == "__main__":
    main()
