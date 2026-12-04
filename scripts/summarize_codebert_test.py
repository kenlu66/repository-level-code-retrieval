"""Export the verified Test main table, H1/H2 differences, coverage, and figures."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.test_reporting import summarize_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    result = summarize_test(args.suite_dir, args.output_dir, plots=not args.skip_plots)
    print(json.dumps({"output_dir": str(args.output_dir), "evaluated_instances": result["coverage"]["evaluated_instances"],
                      "hypotheses": result["hypotheses"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
