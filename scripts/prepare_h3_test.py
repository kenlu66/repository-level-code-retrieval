"""Prepare compact CodeBERT inputs for the frozen H3 test subgroups."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.h3_ambiguity import read_jsonl, sha256  # noqa: E402
from experiments.codebert.h3_test_data import (  # noqa: E402
    included_h3_groups,
    prepare_h3_test_instance,
    validate_prepared_h3_record,
)
from experiments.codebert.run import prepared_record  # noqa: E402
from experiments.codebert.summary import SUMMARY_VERSION  # noqa: E402
from utility.swebench import load_instances  # noqa: E402


def unique_by_id(records, *, source: str):
    result = {}
    for record in records:
        instance_id = record.instance_id if hasattr(record, "instance_id") else record.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError(f"{source} contains a record without an instance_id")
        if instance_id in result:
            raise ValueError(f"Duplicate {source} instance_id: {instance_id}")
        result[instance_id] = record
    return result


def write_manifest(path: Path, manifest: dict, statuses: dict[str, dict]) -> None:
    manifest["issues"] = [
        statuses[instance_id]
        for instance_id in manifest["ordered_instance_ids"]
        if instance_id in statuses
    ]
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


class ProgressBar:
    """Small dependency-free terminal progress bar with rate and ETA."""

    def __init__(self, total: int, initial: int = 0) -> None:
        self.total = total
        self.initial = initial
        self.started = time.monotonic()
        self.render(initial, initial, 0)

    @staticmethod
    def _duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def render(self, completed: int, retained: int, failed: int) -> None:
        width = 28
        fraction = completed / self.total if self.total else 1.0
        filled = min(width, int(width * fraction))
        bar = "#" * filled + "-" * (width - filled)
        elapsed = time.monotonic() - self.started
        session_done = completed - self.initial
        rate = session_done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - completed) / rate if rate > 0 else 0.0
        line = (
            f"\r[{bar}] {completed}/{self.total} ({fraction:6.2%}) "
            f"ok={retained} failed={failed} rate={rate:.2f}/s "
            f"eta={self._duration(eta)}"
        )
        sys.stderr.write(line)
        sys.stderr.flush()

    def failure(self, status: dict) -> None:
        sys.stderr.write("\n" + json.dumps(status, ensure_ascii=False) + "\n")
        sys.stderr.flush()

    def close(self) -> None:
        sys.stderr.write("\n")
        sys.stderr.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bm25-predictions",
        type=Path,
        default=ROOT / "results/bm25/test_predictions.jsonl",
    )
    parser.add_argument(
        "--groups",
        type=Path,
        default=ROOT / "results/codebert/h3_test_groups/issue_groups.jsonl",
    )
    parser.add_argument(
        "--group-summary",
        type=Path,
        default=ROOT / "results/codebert/h3_test_groups/summary.json",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/swebench")
    parser.add_argument("--repo-dir", type=Path, default=ROOT / "data/repos")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "data/cache/codebert/summaries",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/h3/test")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="validate and skip successful rows already present in output-dir",
    )
    args = parser.parse_args()

    required_files = [args.bm25_predictions, args.groups, args.group_summary]
    for path in required_files:
        if not path.is_file():
            parser.error(f"Required input not found: {path}")
    if args.output_dir.exists() and not args.resume:
        parser.error("--output-dir already exists; pass --resume to continue it")
    if not args.output_dir.exists() and args.resume:
        parser.error("--resume requires an existing --output-dir")

    bm25_sha256 = sha256(args.bm25_predictions)
    group_summary = json.loads(args.group_summary.read_text(encoding="utf-8"))
    if group_summary.get("split") != "test":
        parser.error("H3 group summary must declare split=test")
    if group_summary.get("source_sha256") != bm25_sha256:
        parser.error("H3 groups were not derived from the supplied BM25 predictions")

    groups = included_h3_groups(read_jsonl(args.groups))
    if group_summary.get("included_issues") != len(groups):
        parser.error("H3 group summary count differs from issue_groups.jsonl")
    bm25_records = unique_by_id(read_jsonl(args.bm25_predictions), source="BM25")
    test_instances = unique_by_id(load_instances("test", args.data_dir), source="SWE-bench")
    missing_bm25 = sorted(groups.keys() - bm25_records.keys())
    missing_test = sorted(groups.keys() - test_instances.keys())
    if missing_bm25 or missing_test:
        parser.error(
            f"H3 IDs missing from BM25={len(missing_bm25)}, SWE-bench={len(missing_test)}"
        )

    # Preserve the fixed BM25 file's test order for deterministic output.
    ordered_ids = [
        record["instance_id"]
        for record in read_jsonl(args.bm25_predictions)
        if record["instance_id"] in groups
    ]
    manifest = {
        "format": 1,
        "split": "test",
        "purpose": "H3 lexical-ambiguity paired Hard-vs-Random analysis",
        "summary_policy": SUMMARY_VERSION,
        "candidate_source": "fixed BM25 top-30; no retrieval recomputation",
        "requested_instances": len(ordered_ids),
        "retained": 0,
        "failed": 0,
        "bm25_predictions_sha256": bm25_sha256,
        "h3_groups_sha256": sha256(args.groups),
        "h3_group_summary_sha256": sha256(args.group_summary),
        "ordered_instance_ids": ordered_ids,
        "state": "in_progress",
        "processed_instances": 0,
        "pending_instances": len(ordered_ids),
        "issues": [],
    }
    manifest_path = args.output_dir / "manifest.json"
    instances_path = args.output_dir / "instances.jsonl"
    statuses: dict[str, dict] = {}
    existing_records = {}
    if args.resume:
        if not instances_path.is_file():
            parser.error("--resume output is missing instances.jsonl")
        if manifest_path.is_file():
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            provenance_keys = (
                "split",
                "summary_policy",
                "requested_instances",
                "bm25_predictions_sha256",
                "h3_groups_sha256",
                "h3_group_summary_sha256",
            )
            changed = [
                key for key in provenance_keys
                if previous_manifest.get(key) != manifest.get(key)
            ]
            if changed:
                parser.error(f"Resume provenance differs: {', '.join(changed)}")
        existing_records = unique_by_id(read_jsonl(instances_path), source="prepared H3")
        unexpected = sorted(existing_records.keys() - set(ordered_ids))
        if unexpected:
            parser.error(f"Resume output contains {len(unexpected)} unexpected IDs")
        for instance_id, record in existing_records.items():
            validate_prepared_h3_record(
                record,
                test_instances[instance_id],
                bm25_records[instance_id],
                groups[instance_id],
            )
            statuses[instance_id] = {
                "instance_id": instance_id,
                "status": "prepared",
                "subgroup": groups[instance_id],
                "resumed": True,
            }
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        instances_path.touch()

    retained = len(existing_records)
    failed = 0
    completed = retained
    manifest.update(
        retained=retained,
        failed=failed,
        processed_instances=completed,
        pending_instances=len(ordered_ids) - completed,
    )
    write_manifest(manifest_path, manifest, statuses)
    progress = ProgressBar(len(ordered_ids), initial=completed)
    try:
        with instances_path.open("a", encoding="utf-8") as output:
            for instance_id in ordered_ids:
                if instance_id in existing_records:
                    continue
                try:
                    prepared = prepare_h3_test_instance(
                        test_instances[instance_id],
                        bm25_records[instance_id],
                        groups[instance_id],
                        args.repo_dir,
                        cache_dir=args.cache_dir,
                    )
                    output.write(
                        json.dumps(prepared_record(prepared), ensure_ascii=False) + "\n"
                    )
                    output.flush()
                    retained += 1
                    status = {
                        "instance_id": instance_id,
                        "status": "prepared",
                        "subgroup": groups[instance_id],
                    }
                except (FileNotFoundError, RuntimeError, ValueError) as error:
                    failed += 1
                    status = {
                        "instance_id": instance_id,
                        "status": "failed",
                        "subgroup": groups[instance_id],
                        "error": f"{type(error).__name__}: {error}",
                    }
                    progress.failure(status)
                statuses[instance_id] = status
                completed += 1
                progress.render(completed, retained, failed)
    except KeyboardInterrupt:
        progress.close()
        manifest.update(
            state="interrupted",
            retained=retained,
            failed=failed,
            processed_instances=completed,
            pending_instances=len(ordered_ids) - completed,
        )
        write_manifest(manifest_path, manifest, statuses)
        print("Interrupted safely; rerun with --resume.", file=sys.stderr)
        return 130
    progress.close()

    manifest.update(
        state="complete_with_failures" if failed else "complete",
        retained=retained,
        failed=failed,
        processed_instances=completed,
        pending_instances=0,
    )
    write_manifest(manifest_path, manifest, statuses)
    print(json.dumps({key: manifest[key] for key in (
        "state", "requested_instances", "retained", "failed"
    )}, indent=2))
    return 1 if failed or not retained else 0


if __name__ == "__main__":
    raise SystemExit(main())
