"""Evaluate a saved reranker and BM25 on identical prepared dev/test candidates."""

import argparse
import json
import sys
import time
import platform
import importlib.metadata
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
    parser.add_argument("--progress-every", type=int, default=0,
                        help="Emit JSON progress every N issues; zero preserves quiet output")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.batch_size <= 0 or args.threads <= 0 or args.progress_every < 0:
        parser.error("batch-size/threads must be positive and progress-every nonnegative")
    started = time.monotonic()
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
    identity = None
    if args.split == "test":
        from experiments.codebert.test_protocol import checkpoint_hashes
        identity = checkpoint_hashes(args.checkpoint)
    if args.progress_every:
        print(json.dumps({"event": "evaluation_started", "total": len(instances),
                          "phase": "Loading saved checkpoint"}), flush=True)
    model = CodeBERTCrossEncoder.load_checkpoint(args.checkpoint).to(args.device)

    def progress(completed, total):
        if completed % args.progress_every == 0 or completed == total:
            elapsed = time.monotonic() - started
            print(json.dumps({"event": "evaluation_progress", "completed": completed, "total": total,
                              "elapsed_seconds": elapsed,
                              "eta_seconds": elapsed / completed * (total - completed)}), flush=True)

    summary, records = evaluate_instances(model, instances, batch_size=args.batch_size, neural_weight=weight,
                                         progress_callback=progress if args.progress_every else None)
    summary.update(split=args.split, preparation_manifest=manifest,
                   instances_sha256=file_digest(args.instances), checkpoint=str(args.checkpoint.resolve()),
                   neural_weight=weight, input_encoding=model.input_settings())
    if args.split == "test":
        summary.update(checkpoint_files_sha256=identity,
                       evaluation_code_snapshot_sha256=file_digest(ROOT / "CODE_SNAPSHOT.json")
                       if (ROOT / "CODE_SNAPSHOT.json").is_file() else None,
                       runtime={"python": platform.python_version(), "torch": torch.__version__,
                                "transformers": importlib.metadata.version("transformers"),
                                "model_dtype": str(next(model.parameters()).dtype),
                                "device": args.device, "batch_size": args.batch_size,
                                "elapsed_seconds": time.monotonic() - started,
                                "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.progress_every:
        print(json.dumps({"event": "evaluation_completed", "output_dir": str(args.output_dir),
                          "metrics": summary["metrics"], "evaluated_instances": summary["evaluated_instances"]}), flush=True)
    else:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
