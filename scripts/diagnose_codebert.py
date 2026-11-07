"""Offline input audit and bounded train-only overfit check. No dev/test tuning."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoTokenizer

from experiments.codebert.data import file_digest, load_training_pairs, read_jsonl
from experiments.codebert.diagnostics import inspect_pair, classification_stats, capacity_passed
from experiments.codebert.model import CodeBERTCrossEncoder, MODEL_ID, MODEL_REVISION
from experiments.codebert.training import seed_everything


def audit(root: Path, output: Path, cache: Path):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
        cache_dir=str(cache), local_files_only=True, trust_remote_code=False)
    report = {"policy": {"max_length": 512, "query_cap": 192},
              "marker_counts_are_textual_heuristics": True, "splits": {}}
    for split in ("train", "dev"):
        rows = read_jsonl(root / split / "instances.jsonl")
        examples = []
        stats = {"issues": len(rows), "files": 0, "gold_files": 0,
                 "gold_without_header_markers": 0, "gold_with_omitted_header_markers": 0,
                 "gold_parse_fallbacks": 0}
        # Inspect all train summaries/only retrieved dev summaries, preserving
        # gold solely as audit metadata; labels never change token selection.
        for row in rows:
            retrieved = {r["path"] for r in row["bm25_ranking"]}
            for summary in row["summaries"]:
                if split == "dev" and summary["path"] not in retrieved:
                    continue
                stats["files"] += 1
                if summary["path"] not in row["gold_files"]:
                    continue
                inspected = inspect_pair(tokenizer, row["query"], summary["text"])
                stats["gold_files"] += 1
                stats["gold_without_header_markers"] += int(inspected["header_markers_total"] == 0)
                stats["gold_with_omitted_header_markers"] += int(
                    inspected["header_markers_visible"] < inspected["header_markers_total"])
                stats["gold_parse_fallbacks"] += int(summary["parse_status"] != "ok")
                examples.append({"instance_id": row["instance_id"], "path": summary["path"],
                                 "parse_status": summary["parse_status"], **inspected})
        report["splits"][split] = {"counts": stats, "gold_inputs": examples}
    pair_records = read_jsonl(root / "train/random.jsonl")
    prepared = {row["instance_id"]: row for row in read_jsonl(root / "train/instances.jsonl")}
    labels_by_encoding = {}
    for row in pair_records:
        original = prepared[row["instance_id"]]
        summaries = {s["path"]: s["text"] for s in original["summaries"]}
        if row["query"] != original["query"] or row["base_commit"] != original["base_commit"]:
            raise ValueError("Training query/snapshot mismatch")
        for pair in row["pairs"]:
            if pair["file_summary"] != summaries[pair["path"]]:
                raise ValueError("Training pair does not match prepared summary")
            if pair["label"] != int(pair["path"] in original["gold_files"]):
                raise ValueError("Training label does not match prepared gold")
            inspected = inspect_pair(tokenizer, row["query"], pair["file_summary"])
            labels_by_encoding.setdefault(inspected["encoded_sha256"], []).append(pair["label"])
    report["training_pair_integrity"] = {
        "pairs": sum(len(v) for v in labels_by_encoding.values()),
        "unique_encoded_inputs": len(labels_by_encoding),
        "conflicting_encoded_inputs": sum(len(set(v)) > 1 for v in labels_by_encoding.values()),
        "query_summary_snapshot_label_alignment": "passed",
        "train_pairs_sha256": file_digest(root / "train/random.jsonl"),
    }
    (output / "input_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"splits": {s: r["counts"] for s, r in report["splits"].items()},
                      "training_pair_integrity": report["training_pair_integrity"]}, indent=2))


def overfit(root: Path, output: Path, cache: Path, max_updates: int, seed: int, threads: int):
    # Original-order first issue is fixed before fitting; never select by dev outcomes.
    load_training_pairs(root / "train/random.jsonl", "random")  # enforce train provenance/budget
    records = read_jsonl(root / "train/random.jsonl")
    first = records[0]
    pairs = [{"query": first["query"], **p} for p in first["pairs"]]
    if len(pairs) != 4 or sum(p["label"] for p in pairs) != 1:
        raise ValueError("This diagnostic requires the first training issue to have 1 positive/3 negatives")
    torch.set_num_threads(threads)
    seed_everything(seed)
    model = CodeBERTCrossEncoder.from_pretrained(cache_dir=cache)
    # Eval mode intentionally disables dropout while preserving all gradients;
    # it reduces noise for a capacity check, not a proposed training condition.
    model.eval()
    batches = [model.encode_pairs([p["query"]], [p["file_summary"]]) for p in pairs]
    labels = torch.tensor([p["label"] for p in pairs], dtype=torch.float32)
    fingerprints = [inspect_pair(model.tokenizer, p["query"], p["file_summary"])["encoded_sha256"] for p in pairs]
    if len(set(fingerprints)) != len(pairs):
        raise ValueError("Capacity set must have distinct encoded inputs")

    @torch.inference_mode()
    def measure():
        return classification_stats(torch.cat([model(**batch) for batch in batches]), labels)

    initial = measure()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    history = [{"update": 0, **initial}]
    started = time.perf_counter()
    passed = False
    with (output / "overfit_training.jsonl").open("w", encoding="utf-8") as file:
        for update in range(1, max_updates + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for i, batch in enumerate(batches):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**batch), labels[i:i+1])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite diagnostic loss")
                (loss / len(batches)).backward()
                loss_value += loss.item() / len(batches)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = {"update": update, "training_loss_before_update": loss_value, "grad_norm": float(norm)}
            if update % 5 == 0 or update == max_updates:
                stats = measure()
                history.append({"update": update, **stats})
                passed = capacity_passed(stats, initial["loss"])
                record.update(evaluation_on_same_training_pairs=stats, capacity_gate_passed=passed)
            file.write(json.dumps(record) + "\n")
            file.flush()
            print(json.dumps(record), flush=True)
            if passed:
                break
    result = {
        "purpose": "TRAIN_ONLY_CAPACITY_DIAGNOSTIC_NOT_GENERALIZATION",
        "instance_id": first["instance_id"], "seed": seed, "max_updates": max_updates,
        "updates_run": update, "pairs": len(pairs), "paths_and_labels": [
            {"path": p["path"], "label": p["label"]} for p in pairs],
        "dropout_disabled": True, "learning_rate": 2e-5, "weight_decay": 0.01,
        "effective_batch_size": 4, "max_length": 512, "query_cap": 192,
        "device": "cpu", "threads": threads, "train_pairs_sha256": file_digest(root / "train/random.jsonl"),
        "initial": initial, "final": history[-1], "history": history,
        "gate": "accuracy=1.0 AND min_positive-max_negative>=0.5 AND BCE<=0.5*initial_BCE",
        "capacity_gate_passed": passed, "elapsed_seconds": time.perf_counter()-started,
    }
    model.save_checkpoint(output / "final", metadata={"purpose": result["purpose"],
        "instance_id": first["instance_id"], "updates": update, "dropout_disabled_during_fit": True})
    (output / "overfit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "paths_and_labels")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "overfit"])
    parser.add_argument("--pilot-root", type=Path, default=ROOT / "data/processed/codebert/real_pilot_42")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/huggingface")
    parser.add_argument("--max-updates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.max_updates <= 40 or args.threads <= 0:
        parser.error("max-updates must be 1..40 and threads positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.stage == "audit":
        audit(args.pilot_root, args.output_dir, args.cache_dir)
    else:
        overfit(args.pilot_root, args.output_dir, args.cache_dir, args.max_updates, args.seed, args.threads)


if __name__ == "__main__":
    main()
