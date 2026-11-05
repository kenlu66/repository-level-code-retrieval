"""Run the BM25 baseline and write one JSON record per SWE-bench instance."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.bm25.run import ranking_record, run_instance  # noqa: E402
from utility.evaluation import FileLocalizationMetrics, macro_average  # noqa: E402
from utility.swebench import AVAILABLE_SPLITS, load_instances  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line options for a BM25 split run."""
    parser = argparse.ArgumentParser(
        description="Rank source files for SWE-bench issues with BM25."
    )
    parser.add_argument(
        "--split",
        choices=sorted(AVAILABLE_SPLITS),
        default="dev",
        help="SWE-bench split to process (default: dev).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N instances.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Number of files to retain per instance (default: 30).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "swebench",
        help="Directory containing SWE-bench Parquet files.",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=ROOT / "data" / "repos",
        help="Directory containing bare Git repositories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSONL path "
            "(default: data/processed/bm25/<split>_predictions.jsonl)."
        ),
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="Summary JSON path (default: beside the predictions file).",
    )
    return parser.parse_args()


def main() -> int:
    """Process a split, preserve per-instance failures, and return exit status."""
    args = parse_args()
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive")

    output = args.output or (
        ROOT / "data" / "processed" / "bm25" / f"{args.split}_predictions.jsonl"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.metrics_output is not None:
        metrics_output = args.metrics_output
    elif args.output is None:
        metrics_output = (
            ROOT / "data" / "processed" / "bm25" / f"{args.split}_metrics.json"
        )
    else:
        metrics_output = output.with_name(f"{output.stem}_metrics.json")
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    instances = load_instances(args.split, args.data_dir, limit=args.limit)

    succeeded = 0
    failed = 0
    evaluated_metrics: list[FileLocalizationMetrics] = []
    excluded = 0
    with output.open("w", encoding="utf-8") as output_file:
        for index, instance in enumerate(instances, start=1):
            print(f"[{index}/{len(instances)}] {instance.instance_id}", flush=True)
            try:
                result = run_instance(instance, args.repo_dir, top_k=args.top_k)
                record = ranking_record(result)
                succeeded += 1
                if result.metrics is None:
                    excluded += 1
                else:
                    evaluated_metrics.append(result.metrics)
            except (FileNotFoundError, RuntimeError, ValueError) as error:
                record = {
                    "instance_id": instance.instance_id,
                    "repo": instance.repo,
                    "base_commit": instance.base_commit,
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
                failed += 1
                print(f"  FAILED: {error}", flush=True)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()

    summary = {
        "split": args.split,
        "total_instances": len(instances),
        "successful_instances": succeeded,
        "evaluated_instances": len(evaluated_metrics),
        "excluded_no_eligible_gold": excluded,
        "failed_instances": failed,
        "metrics": (
            macro_average(evaluated_metrics) if evaluated_metrics else None
        ),
    }
    metrics_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Output: {output}")
    print(f"Metrics: {metrics_output}")
    print(
        f"Processed: {len(instances)} | Succeeded: {succeeded} | Failed: {failed}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
