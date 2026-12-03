"""Prepare versioned per-epoch Hard/Mixed samples without changing static data."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.dynamic_sampling import prepare_dynamic_dataset
from experiments.codebert.resampling import bundle_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--train-instances", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategies", nargs="+", choices=("hard", "mixed"), default=["hard", "mixed"])
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.bundle and (args.bundle.exists() or args.bundle.resolve().is_relative_to(args.output_dir.resolve())):
        parser.error("Bundle must be a new file outside the output directory")
    schedule = prepare_dynamic_dataset(args.static_root, args.train_instances, args.output_dir,
                                       epochs=args.epochs, seed=args.seed, strategies=args.strategies)
    if args.bundle:
        bundle_dataset(args.output_dir, args.bundle)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "epochs": schedule["epochs"],
                      "strategies": {arm: [{k: v for k, v in entry.items() if k not in ("sha256", "manifest_sha256", "fixed_pairs_sha256")}
                                           for entry in entries] for arm, entries in schedule["strategies"].items()}}, indent=2))


if __name__ == "__main__":
    main()
