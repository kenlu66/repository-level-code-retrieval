"""Prepare dev/test candidates for evaluation only; no negative sampling."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contextlib import closing

from experiments.codebert.run import prepare_instance, prepared_record, restored_preparation
from experiments.codebert.preparation_store import RecordStore
from utility.progress import progress
from utility.swebench import load_instances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="Reuse completed records; previous writer must be stopped.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/swebench")
    parser.add_argument("--repo-dir", type=Path, default=ROOT / "data/repos")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/summaries")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    instances = load_instances(args.split, args.data_dir, limit=args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    manifest = {"split": args.split, "requested_instances": len(instances), "limit": args.limit,
                "top_k": 30, "retained": 0, "failed": 0, "issues": []}
    with closing(RecordStore(args.output_dir / "instances.jsonl")) as file:
        if set(file.offsets) - {item.instance_id for item in instances}:
            raise ValueError("Resume output contains issues outside the selected subset")
        for instance in progress(instances, f"Prepare {args.split}"):
            try:
                saved = file.get(instance.instance_id)
                result = (restored_preparation(saved, instance) if saved is not None else
                          prepare_instance(instance, args.repo_dir, cache_dir=args.cache_dir))
                file.put(prepared_record(result))
                manifest["retained"] += 1
                status = {"instance_id": instance.instance_id, "status": "prepared"}
            except (FileNotFoundError, RuntimeError, ValueError) as error:
                manifest["failed"] += 1
                status = {"instance_id": instance.instance_id, "status": "failed",
                          "error": f"{type(error).__name__}: {error}"}
            manifest["issues"].append(status)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {manifest['retained']} issues in {args.output_dir}", flush=True)
    return 1 if manifest["failed"] or not manifest["retained"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
