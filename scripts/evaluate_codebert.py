"""Evaluate a saved reranker and BM25 on identical prepared dev/test candidates."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from experiments.codebert.data import evaluate_instances, file_digest, load_prepared
from experiments.codebert.model import CodeBERTCrossEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--neural-weight", type=float,
                        help="RRF neural weight. Defaults to the checkpoint's dev setting")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.batch_size <= 0 or args.threads <= 0:
        parser.error("batch-size and threads must be positive")
    torch.set_num_threads(args.threads)
    instances, manifest = load_prepared(args.instances, expected_split=args.split)
    metadata = json.loads((args.checkpoint / "reranker.json").read_text(encoding="utf-8"))
    provenance = metadata.get("metadata", {}).get("provenance", {})
    if manifest.get("summary_policy", "ast-v1") != provenance.get("summary_policy", "ast-v1"):
        parser.error("Evaluation and checkpoint summary policies differ")
    if args.split == "test":
        development_ids = set(provenance.get("train_instance_ids", []))
        development_ids.update(provenance.get("dev_instance_ids", []))
        if development_ids.intersection(item.instance_id for item in instances):
            parser.error("Test instance IDs overlap checkpoint train/dev")
    weight = provenance.get("neural_weight", 1.0) if args.neural_weight is None else args.neural_weight
    if not 0 <= weight <= 1:
        parser.error("--neural-weight must be in [0, 1]")
    model = CodeBERTCrossEncoder.load_checkpoint(args.checkpoint).to(args.device)
    summary, records = evaluate_instances(model, instances, batch_size=args.batch_size, neural_weight=weight)
    summary.update(split=args.split, preparation_manifest=manifest,
                   instances_sha256=file_digest(args.instances), checkpoint=str(args.checkpoint.resolve()),
                   neural_weight=weight, input_encoding=model.input_settings())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
