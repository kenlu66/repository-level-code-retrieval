"""Train CodeBERT on prepared train pairs and select a checkpoint using Dev."""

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
from experiments.codebert.truncation import InputConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--strategy", choices=["random", "hard", "mixed"], required=True)
    parser.add_argument("--dev-instances", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/huggingface")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--objective", choices=["bce", "pairwise", "listwise"], default="bce")
    parser.add_argument("--listwise-temperature", type=float, default=1.0,
                        help="Within-issue softmax temperature for the listwise objective")
    parser.add_argument("--listwise-file-batch-size", type=int, default=8,
                        help="Maximum files per listwise encoder chunk; large lists use checkpointing")
    parser.add_argument("--truncation", choices=["prefix", "query_aware"], default="prefix")
    parser.add_argument("--query-token-cap", type=int, default=192)
    parser.add_argument("--neural-weight", type=float, default=1.0,
                        help="Fixed neural RRF weight for dev checkpoint selection")
    parser.add_argument("--seed", type=int, default=42)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--updates", type=int, help="Explicit update budget (default: 10 without --epochs)")
    budget.add_argument("--epochs", type=int,
                        help="Exact passes through pairs, comparisons, or issue lists")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Training units per micro-batch (issues for listwise)")
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-every", type=int,
                        help="Evaluate every N updates (default: once per epoch, or 5 for --updates)")
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    config = TrainConfig(seed=args.seed, updates=args.updates, batch_size=args.batch_size,
                         accumulation_steps=args.accumulation_steps, learning_rate=args.learning_rate,
                         eval_every=args.eval_every, precision=args.precision, objective=args.objective,
                         listwise_temperature=args.listwise_temperature,
                         listwise_file_batch_size=args.listwise_file_batch_size,
                         epochs=args.epochs)
    config.validate()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.threads <= 0 or args.eval_batch_size <= 0:
        parser.error("threads and eval-batch-size must be positive")
    if not 0 <= args.neural_weight <= 1:
        parser.error("--neural-weight must be in [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this PyTorch environment")
    pairs, train_ids = load_training_pairs(args.train_pairs, args.strategy)
    dev, manifest = load_prepared(args.dev_instances, expected_split="dev")
    train_manifest = json.loads(args.train_pairs.with_name("manifest.json").read_text(encoding="utf-8"))
    summary_policy = train_manifest.get("summary_policy", "ast-v1")
    if manifest.get("summary_policy", "ast-v1") != summary_policy:
        parser.error("Train and dev summary policies differ")
    if not any(item.gold_files for item in dev):
        parser.error("Dev input has no eligible gold files")
    if train_ids.intersection(item.instance_id for item in dev):
        parser.error("Train/dev instance IDs overlap")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    input_config = InputConfig(truncation=args.truncation, query_token_cap=args.query_token_cap)
    model = CodeBERTCrossEncoder.from_pretrained(cache_dir=args.cache_dir, input_config=input_config).to(args.device)
    provenance = {
        "strategy": args.strategy, "train_pairs_sha256": file_digest(args.train_pairs),
        "dev_instances_sha256": file_digest(args.dev_instances), "dev_manifest": manifest,
        "device": args.device, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "train_instance_ids": sorted(train_ids),
        "dev_instance_ids": [item.instance_id for item in dev],
        "summary_policy": summary_policy, "neural_weight": args.neural_weight,
    }
    if args.device == "cuda":
        provenance["gpu"] = torch.cuda.get_device_name()
    report = train(model, pairs, config, output_dir=args.output_dir,
                   evaluate=lambda current: evaluate_instances(
                       current, dev, batch_size=args.eval_batch_size,
                       neural_weight=args.neural_weight,
                   )[0]["metrics"],
                   provenance=provenance)
    print(json.dumps({"best_update": report["best_update"], "checkpoint": str(args.output_dir / "best")}))


if __name__ == "__main__":
    main()
