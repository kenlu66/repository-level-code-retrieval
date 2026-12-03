"""Build a fixed pool-uniform Hard/Mixed variant directly from a prepared ZIP."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.resampling import build_resampled_dataset, bundle_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Hard selection seed; original sampling seed is preserved")
    parser.add_argument("--bundle", type=Path, help="Optional new .tar.gz for Colab, outside the output directory")
    args = parser.parse_args()
    if args.bundle:
        if args.bundle.exists() or args.bundle.is_symlink():
            parser.error("--bundle must be a new file")
        if args.bundle.resolve().is_relative_to(args.output_dir.resolve()):
            parser.error("--bundle must be outside --output-dir")
    report = build_resampled_dataset(args.archive, args.output_dir, seed=args.seed)
    if args.bundle:
        bundle_dataset(args.output_dir, args.bundle)
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "bundle": str(args.bundle.resolve()) if args.bundle else None,
        "train": report["train"], "dev": report["dev"],
        "arms": {arm: {k: v for k, v in values.items() if k != "per_issue"}
                 for arm, values in report["arms"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
