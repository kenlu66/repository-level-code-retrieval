"""Predefine H3 ambiguity groups from fixed BM25 test predictions."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.h3_ambiguity import (  # noqa: E402
    classify_test_issues,
    read_jsonl,
    sha256,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bm25-predictions",
        type=Path,
        default=ROOT / "results/bm25/test_predictions.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.bm25_predictions.is_file():
        parser.error(f"BM25 predictions not found: {args.bm25_predictions}")
    if args.output_dir.exists():
        parser.error("--output-dir must be new")

    rows, summary = classify_test_issues(read_jsonl(args.bm25_predictions))
    summary.update(
        source_bm25_predictions=str(args.bm25_predictions.resolve()),
        source_sha256=sha256(args.bm25_predictions),
    )
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "issue_groups.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
