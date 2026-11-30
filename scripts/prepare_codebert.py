"""Prepare matched train-only negative-sampling conditions; never download data."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.run import prepare_instance, prepared_record, training_record, restored_preparation
from experiments.codebert.preparation_store import RecordStore
from experiments.codebert.sampling import STRATEGIES
from utility.progress import progress
from utility.swebench import load_instances


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10, help="First N train issues (default: 10).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Reuse completed records; previous writer must be stopped.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/swebench")
    parser.add_argument("--repo-dir", type=Path, default=ROOT / "data/repos")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/summaries")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing output is refused.")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    # Intentionally train-only: dev/test must never feed negative mining/training.
    instances = load_instances("train", args.data_dir, limit=args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    report = {
        "split": "train", "seed": args.seed, "limit": args.limit,
        "top_k": 30, "negatives_per_positive": 3, "retained": 0,
        "excluded_no_eligible_gold": 0, "excluded_insufficient_negatives": 0,
        "failed": 0, "positive_pairs_per_condition": 0, "negative_pairs_per_condition": 0,
        "summary_fallback_count": 0,
        "fallback_negatives": {strategy: 0 for strategy in STRATEGIES}, "issues": [],
    }
    from contextlib import ExitStack
    with ExitStack() as stack:
        prepared_file = RecordStore(args.output_dir / "instances.jsonl")
        stack.callback(prepared_file.close)
        outputs = {
            strategy: RecordStore(args.output_dir / f"{strategy}.jsonl")
            for strategy in STRATEGIES
        }
        for store in outputs.values():
            stack.callback(store.close)
        for store in (prepared_file, *outputs.values()):
            if set(store.offsets) - {item.instance_id for item in instances}:
                raise ValueError("Resume output contains issues outside the selected subset")
        for instance in progress(instances, "Prepare train"):
            issue_status = {"instance_id": instance.instance_id}
            try:
                saved = prepared_file.get(instance.instance_id)
                result = (restored_preparation(saved, instance) if saved is not None else
                          prepare_instance(instance, args.repo_dir, cache_dir=args.cache_dir))
                if not result.gold_files:
                    report["excluded_no_eligible_gold"] += 1
                    issue_status["status"] = "excluded_no_eligible_gold"
                elif len(result.summaries) - len(result.gold_files) < 3 * len(result.gold_files):
                    report["excluded_insufficient_negatives"] += 1
                    issue_status["status"] = "excluded_insufficient_negatives"
                else:
                    # Calculate all conditions before writing any of them, so
                    # successful issues/positives match across the ablation.
                    records = {
                        strategy: training_record(result, strategy, seed=args.seed)
                        for strategy in STRATEGIES
                    }
                    prepared_file.put(prepared_record(result))
                    for strategy, record in records.items():
                        outputs[strategy].put(record)
                        report["fallback_negatives"][strategy] += record["fallback_count"]
                    report["retained"] += 1
                    report["positive_pairs_per_condition"] += len(result.gold_files)
                    report["negative_pairs_per_condition"] += 3 * len(result.gold_files)
                    report["summary_fallback_count"] += sum(s.parse_status != "ok" for s in result.summaries)
                    issue_status["status"] = "retained"
            except (FileNotFoundError, RuntimeError, ValueError) as error:
                report["failed"] += 1
                issue_status.update(status="failed", error=f"{type(error).__name__}: {error}")
            report["issues"].append(issue_status)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Prepared {report['retained']} issues in {args.output_dir}")
    return 1 if report["failed"] or not report["retained"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
