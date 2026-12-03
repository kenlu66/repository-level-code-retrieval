"""Export matched static/dynamic Dev results, selected checkpoints and curves."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.reporting import export_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    summary = export_results(args.runs_root, args.data_root, args.output_dir, plots=not args.skip_plots)
    print(json.dumps({"output_dir": str(args.output_dir), "protocols": len(summary["groups"]),
                      "excluded_runs": len(summary["excluded"])}, indent=2), flush=True)


if __name__ == "__main__":
    main()
