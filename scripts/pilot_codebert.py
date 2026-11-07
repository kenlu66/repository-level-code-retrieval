"""Explicit stages for a bounded real SWE-bench pilot; never touch test data."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.bm25.run import run_instance
from experiments.codebert.pilot import PILOT_DATASET_REVISION, ensure_snapshot, prepare_profiled, select_subset, write_json
from experiments.codebert.run import prepared_record, training_record
from experiments.codebert.sampling import STRATEGIES
from utility.evaluation import evaluate_ranking, macro_average
from utility.swebench import load_instances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "snapshots", "profile", "prepare"])
    parser.add_argument("--root", type=Path, default=ROOT / "data/processed/codebert/real_pilot_42")
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--train-count", type=int, default=10)
    parser.add_argument("--dev-count", type=int, default=5)
    parser.add_argument("--revision", default=PILOT_DATASET_REVISION,
                        help="Pinned source dataset revision (default: recorded milestone revision).")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-baseline", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.stage == "select":
        select_subset(args.root, args.train_count, args.dev_count, revision=args.revision)
        return 0
    selection = json.loads((args.root / "selection.json").read_text(encoding="utf-8"))
    raw = args.root / "raw" / f"{args.split}.parquet"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != selection["splits"][args.split]["parquet_sha256"]:
        raise ValueError("Subset Parquet no longer matches the pinned selection manifest")
    instances = load_instances(args.split, args.root / "raw", limit=args.limit)
    if args.stage == "snapshots":
        records = []
        for instance in instances:
            try:
                record = ensure_snapshot(instance, args.root / "repos")
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
                record = {"repo": instance.repo, "base_commit": instance.base_commit,
                          "status": "failed", "error": str(error)}
            records.append(record)
            print(json.dumps(record), flush=True)
            write_json(args.root / f"snapshots_{args.split}.json", {"snapshots": records})
        return int(any(r["status"] == "failed" for r in records))
    if args.stage == "profile":
        instance = instances[0]
        result, timings = prepare_profiled(instance, args.root)
        record = {"instance_id": instance.instance_id, "timings": timings,
                  "gold_files": list(result.gold_files),
                  "bm25_metrics": evaluate_ranking([r.path for r in result.bm25_ranking], result.gold_files).to_dict()
                  if result.gold_files else None}
        if args.compare_baseline:
            started = time.perf_counter()
            baseline = run_instance(instance, args.root / "repos")
            record["baseline_seconds"] = time.perf_counter() - started
            record["baseline_exact_match"] = baseline.ranking == result.bm25_ranking and baseline.gold_files == result.gold_files
            if not record["baseline_exact_match"]:
                raise ValueError("Optimized preprocessing changed baseline ranking/gold")
        write_json(args.root / f"profile_{args.split}.json", record)
        print(json.dumps(record, indent=2))
        return 0
    from contextlib import ExitStack
    output = args.root / args.split
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"split": args.split, "seed": args.seed, "dataset_selection": selection,
                "requested_instances": len(instances), "retained": 0, "failed": 0,
                "excluded_no_eligible_gold": 0, "excluded_insufficient_negatives": 0,
                "positive_pairs_per_condition": 0, "negative_pairs_per_condition": 0,
                "fallback_negatives": {s: 0 for s in STRATEGIES}, "issues": []}
    metrics = []
    with ExitStack() as stack:
        prepared = stack.enter_context((output / "instances.jsonl").open("w", encoding="utf-8"))
        arms = {s: stack.enter_context((output / f"{s}.jsonl").open("w", encoding="utf-8"))
                for s in STRATEGIES} if args.split == "train" else {}
        for instance in instances:
            status = {"instance_id": instance.instance_id}
            try:
                result, timings = prepare_profiled(instance, args.root)
                status["timings"] = timings
                if args.split == "train" and not result.gold_files:
                    status["status"] = "excluded_no_eligible_gold"
                    manifest["excluded_no_eligible_gold"] += 1
                elif args.split == "train" and len(result.summaries) < 4 * len(result.gold_files):
                    status["status"] = "excluded_insufficient_negatives"
                    manifest["excluded_insufficient_negatives"] += 1
                else:
                    records = {s: training_record(result, s, seed=args.seed) for s in arms}
                    prepared.write(json.dumps(prepared_record(result), ensure_ascii=False) + "\n")
                    for strategy, record in records.items():
                        arms[strategy].write(json.dumps(record, ensure_ascii=False) + "\n")
                        manifest["fallback_negatives"][strategy] += record["fallback_count"]
                    manifest["retained"] += 1
                    if args.split == "train":
                        manifest["positive_pairs_per_condition"] += len(result.gold_files)
                        manifest["negative_pairs_per_condition"] += 3 * len(result.gold_files)
                    if result.gold_files:
                        metrics.append(evaluate_ranking([r.path for r in result.bm25_ranking], result.gold_files))
                    status.update(status="prepared", candidate_count=len(result.summaries),
                                  gold_files=list(result.gold_files),
                                  summary_fallback_count=sum(s.parse_status != "ok" for s in result.summaries))
            except (OSError, RuntimeError, ValueError) as error:
                manifest["failed"] += 1
                status.update(status="failed", error=f"{type(error).__name__}: {error}")
            manifest["issues"].append(status)
            write_json(output / "manifest.json", manifest)
            print(json.dumps(status), flush=True)
    manifest.update(evaluated_instances=len(metrics),
                    baseline_metrics=macro_average(metrics) if metrics else None)
    write_json(output / "manifest.json", manifest)
    return int(bool(manifest["failed"]) or not manifest["retained"])


if __name__ == "__main__":
    raise SystemExit(main())
