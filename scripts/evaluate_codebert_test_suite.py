"""Evaluate only the three static, Dev-selected models in a frozen Test plan."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.test_suite import run_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()
    run_suite(args.protocol, args.instances, args.runs_root, args.output_dir, args.work_dir,
              device=args.device, batch_size=args.batch_size, progress_every=args.progress_every)


if __name__ == "__main__":
    main()
