"""Two real CodeBERT updates on synthetic pairs, with offline checkpoint reload.

Requires a previously downloaded pinned checkpoint. This is a training/inference
integration check, NOT a SWE-bench accuracy experiment or a negative-sampling
comparison. No network is used by this script.
"""

import argparse
import gc
import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import transformers

from experiments.bm25.bm25 import BM25Retriever
from experiments.bm25.run import build_document
from experiments.codebert.data import evaluate_instances
from experiments.codebert.model import CodeBERTCrossEncoder, MODEL_ID, MODEL_REVISION, NeuralScorer
from experiments.codebert.run import PreparedInstance, training_record
from experiments.codebert.summary import summarize_file
from experiments.codebert.training import TrainConfig, seed_everything, train


def synthetic_instance(split: str) -> PreparedInstance:
    topic = "database connection timeout" if split == "train" else "parser indentation error"
    sources = {
        f"{split}/target.py": f'"""Handle {topic}."""\ndef handle(value):\n    return value\n',
        f"{split}/other1.py": '"""Format output."""\ndef format_output(value):\n    return str(value)\n',
        f"{split}/other2.py": '"""Read configuration."""\ndef load_config(path):\n    return {}\n',
        f"{split}/other3.py": '"""Write logs."""\ndef log(message):\n    pass\n',
    }
    paths = sorted(sources)
    ranking = BM25Retriever(paths, [build_document(p, sources[p]) for p in paths]).search(topic)
    return PreparedInstance(
        instance_id=f"synthetic-{split}-1", repo=f"synthetic/{split}", base_commit="a" * 40,
        query=topic, summaries=tuple(summarize_file(p, sources[p]) for p in paths),
        gold_files=(f"{split}/target.py",), bm25_ranking=tuple(ranking),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/huggingface")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--objective", choices=("bce", "pairwise"), default="bce")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(args.threads)
    seed_everything(42)
    model = CodeBERTCrossEncoder.from_pretrained(cache_dir=args.cache_dir).to(args.device)
    print(f"Loaded {MODEL_ID}@{MODEL_REVISION} on {args.device}", flush=True)
    # Exercise the exact 512-token boundary, not only short synthetic examples.
    boundary = model.encode_pairs(["issue " * 1000], ["path/module.py\n" + "function " * 1000])
    if boundary["input_ids"].shape[1] != 512:
        raise AssertionError("Expected a 512-token paired input")
    model.eval()
    with torch.inference_mode():
        if not torch.isfinite(model(**boundary)).all():
            raise AssertionError("Non-finite 512-token forward pass")
    initial_encoder = model.encoder.encoder.layer[0].attention.self.query.weight.detach().clone()
    initial_head = model.head.weight.detach().clone()
    training = training_record(synthetic_instance("train"), "random")
    pairs = [{"query": training["query"], "file_summary": p["file_summary"], "label": p["label"],
              "instance_id": training["instance_id"]}
             for p in training["pairs"]]
    dev = [synthetic_instance("dev")]
    if args.device == "cuda":
        for pair in pairs:
            pair["query"] += " issue" * 220
            pair["file_summary"] += " function" * 550
        torch.cuda.reset_peak_memory_stats()
    config = TrainConfig(updates=2, batch_size=1, accumulation_steps=2, eval_every=2,
                         objective=args.objective)
    report = train(model, pairs, config, output_dir=args.output_dir,
                   evaluate=lambda current: evaluate_instances(current, dev, batch_size=2)[0]["metrics"],
                   provenance={"kind": "synthetic_neural_smoke_only", "pretrained": True})
    encoder_changed = not torch.equal(initial_encoder, model.encoder.encoder.layer[0].attention.self.query.weight)
    head_changed = not torch.equal(initial_head, model.head.weight)
    if not encoder_changed or not head_changed:
        raise AssertionError("Both encoder and scoring head must update")
    before = NeuralScorer(model, batch_size=2)(dev[0].query, dev[0].summaries)
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    del model
    gc.collect()
    restored = CodeBERTCrossEncoder.load_checkpoint(args.output_dir / "best").to(args.device)
    after = NeuralScorer(restored, batch_size=2)(dev[0].query, dev[0].summaries)
    max_difference = max(abs(a - b) for a, b in zip(before, after, strict=True))
    if max_difference > 1e-6:
        raise AssertionError(f"Checkpoint reload changed logits: {max_difference}")
    summary, records = evaluate_instances(restored, dev, batch_size=2)
    result = {
        "status": "passed", "kind": "synthetic_neural_smoke_only",
        "pretrained_model": MODEL_ID, "revision": MODEL_REVISION,
        "model_trained": True, "updates": 2, "pairs": len(pairs),
        "max_pair_tokens_verified": 512, "encoder_updated": encoder_changed,
        "head_updated": head_changed, "reload_max_logit_difference": max_difference,
        "losses": [item["loss"] for item in report["history"]],
        "device": args.device, "precision": config.precision, "objective": args.objective,
        "peak_cuda_bytes": peak, "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "evaluation": summary,
    }
    if not all(math.isfinite(loss) for loss in result["losses"]):
        raise AssertionError("Non-finite loss")
    (args.output_dir / "smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "evaluation"}, indent=2))


if __name__ == "__main__":
    main()
