"""Bundle existing prepared Test data and an explicit three-model protocol."""

import argparse
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.test_protocol import digest, prepare_protocol, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    for method in ("random", "hard", "mixed"):
        parser.add_argument(f"--{method}-run", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    print("Validating fixed training reports and prepared Test data; no model inference", flush=True)
    protocol = prepare_protocol(args.test_dir, {
        method: args.runs_root / getattr(args, method + "_run") for method in ("random", "hard", "mixed")})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan = args.output_dir / "test_protocol.json"
    write_json(plan, protocol)
    archive = args.output_dir / "static_test_seed42_colab.tar.gz"
    try:
        with archive.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=6) as bundle:
            bundle.add(plan, arcname="test_protocol.json", recursive=False)
            for name in ("instances.jsonl", "manifest.json"):
                print("Bundling test/" + name, flush=True)
                bundle.add(args.test_dir / name, arcname="test/" + name, recursive=False)
        if (digest(args.test_dir / "instances.jsonl") != protocol["test"]["instances_sha256"]
                or digest(args.test_dir / "manifest.json") != protocol["test"]["manifest_sha256"]):
            raise ValueError("Source Test data changed during packaging")
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    write_json(args.output_dir / "bundle_manifest.json", {
        "archive": archive.name, "bytes": archive.stat().st_size, "sha256": digest(archive),
        "test_protocol_sha256": digest(plan), "test": protocol["test"],
    })
    print(json.dumps({"bundle": str(archive), "bytes": archive.stat().st_size,
                      "issues": protocol["test"]["total_instances"]}), flush=True)


if __name__ == "__main__":
    main()
