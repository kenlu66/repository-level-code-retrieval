"""Freeze the static comparison before Test inference and identify checkpoints."""

import hashlib
import json
import math
from pathlib import Path

FORMAT = "codebert_static_test_v1"
METHODS = ("random", "hard", "mixed")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def hard_policy(provenance, method):
    sampling = provenance.get("sampling_config", {})
    return sampling.get("arm_hard_selection", {}).get(method, sampling.get("hard_selection"))


def candidates_digest(records):
    """Identify the exact issue, gold and BM25 candidates, independent of reranking."""
    identities = []
    for row in records:
        if "bm25_ranking" in row:
            ranking = [(item["rank"], item["path"], item["score"]) for item in row["bm25_ranking"]]
        else:
            ranking = [(item["bm25_rank"], item["path"], item["bm25_score"]) for item in row["ranking"]]
        identities.append({"instance_id": row["instance_id"], "repo": row["repo"],
                           "base_commit": row["base_commit"], "gold": sorted(row["gold_files"]),
                           "candidate_count": row["candidate_count"], "bm25": sorted(ranking)})
    identities.sort(key=lambda row: row["instance_id"])
    return hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()


def inspect_test(path, manifest, excluded_ids):
    """Validate a prepared Test snapshot without computing performance metrics."""
    if manifest.get("split") != "test":
        raise ValueError("An explicit Test manifest is required")
    ids, no_gold, fallback, candidate_pairs = [], 0, 0, 0
    hasher = hashlib.sha256()
    candidate_rows = []
    with Path(path).open("rb") as stream:
        for raw in stream:
            hasher.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            ids.append(row["instance_id"])
            summaries = row["summaries"]
            paths = [item["path"] for item in summaries]
            ranking = row["bm25_ranking"]
            retrieved = [item["path"] for item in ranking]
            count = row.get("candidate_count", len(paths))
            if (len(paths) != len(set(paths)) or count < len(paths)
                    or len(retrieved) != min(count, 30) or len(set(retrieved)) != len(retrieved)
                    or not set(retrieved) <= set(paths) or not set(row["gold_files"]) <= set(paths)
                    or [item["rank"] for item in ranking] != list(range(1, len(ranking) + 1))
                    or any(not math.isfinite(item["score"]) for item in ranking)):
                raise ValueError(f"Invalid prepared candidate/gold data: {row['instance_id']}")
            no_gold += not row["gold_files"]
            fallback += sum(item.get("parse_status", "ok") != "ok" for item in summaries)
            candidate_pairs += len(retrieved)
            candidate_rows.append({key: row[key] for key in
                                   ("instance_id", "repo", "base_commit", "gold_files", "bm25_ranking")}
                                  | {"candidate_count": count})
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Test issues must be nonempty and unique")
    if set(ids) & set(excluded_ids):
        raise ValueError("Test overlaps the selected models' Train/Dev issues")
    if manifest.get("retained", len(ids)) != len(ids):
        raise ValueError("Test row count differs from its manifest")
    if "selected_ids" in manifest and manifest["selected_ids"] != ids:
        raise ValueError("Test ordering differs from its manifest")
    return {"instances_sha256": hasher.hexdigest(), "total_instances": len(ids),
            "evaluated_instances": len(ids) - no_gold, "excluded_no_eligible_gold": no_gold,
            "candidate_pairs": candidate_pairs, "summary_fallback_count": fallback,
            "ordered_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "candidate_gold_sha256": candidates_digest(candidate_rows),
            "summary_policy": manifest.get("summary_policy", "ast-v1"),
            "source_available": manifest.get("available", manifest.get("requested_instances", len(ids))),
            "source_preparation_failed": manifest.get("failed", 0)}


def prepare_protocol(test_dir, run_dirs):
    """Lock the three supplied runs; no score-based selection or checkpoint IO."""
    if set(run_dirs) != set(METHODS):
        raise ValueError("Provide exactly Random, static Hard, and static Mixed")
    protocol = {"format": FORMAT, "split": "test", "methods": {}}
    excluded_ids = set()
    common = None
    for method in METHODS:
        directory = Path(run_dirs[method])
        report_path = directory / "report.json"
        report = read_json(report_path)
        provenance = report["provenance"]
        if (provenance["strategy"] != method
                or (method != "random" and hard_policy(provenance, method) != "pool_uniform_v1")
                or (method == "random" and hard_policy(provenance, method) not in (None, "original", "ranked", "pool_uniform_v1"))
                or provenance.get("sampling_config", {}).get("per_epoch_resampling", False)):
            raise ValueError(f"The {method} arm is not the required static policy")
        if (report["optimizer_updates"] != report["train_config"]["updates"]
                or not 1 <= report["best_update"] <= report["optimizer_updates"]):
            raise ValueError(f"Incomplete or invalid training run: {directory.name}")
        shared = {"train_config": report["train_config"], "input_encoding": report["input_encoding"],
                  "training_pairs": report["training_pairs"],
                  "optimizer_updates_per_epoch": report["optimizer_updates_per_epoch"],
                  "train_ids": sorted(provenance["train_instance_ids"]),
                  "dev_ids": sorted(provenance["dev_instance_ids"]),
                  "dev_instances_sha256": provenance["dev_instances_sha256"],
                  "summary_policy": provenance.get("summary_policy", "ast-v1"),
                  "neural_weight": provenance.get("neural_weight", 1.0)}
        if common is None:
            common = shared
        if shared != common:
            raise ValueError("Selected models differ in training budget, inputs, issues, or Dev protocol")
        excluded_ids.update(shared["train_ids"] + shared["dev_ids"])
        protocol["methods"][method] = {
            "run_name": directory.name, "report_sha256": digest(report_path),
            "best_update": report["best_update"],
            "best_epoch": report["best_update"] / shared["optimizer_updates_per_epoch"],
            "train_pairs_sha256": provenance["train_pairs_sha256"],
            "sampling_config": provenance.get("sampling_config", {}),
        }
    test_dir = Path(test_dir)
    manifest_path = test_dir / "manifest.json"
    protocol["training"] = common
    protocol["test"] = {**inspect_test(test_dir / "instances.jsonl", read_json(manifest_path), excluded_ids),
                        "manifest_sha256": digest(manifest_path)}
    if protocol["test"]["summary_policy"] != common["summary_policy"]:
        raise ValueError("Test and training summary policies differ")
    return protocol


def checkpoint_hashes(checkpoint):
    """Hash the complete inference checkpoint, excluding OS directory metadata."""
    checkpoint = Path(checkpoint)
    required = ("reranker.json", "head.safetensors", "encoder/config.json", "tokenizer/tokenizer_config.json")
    if not all((checkpoint / member).is_file() for member in required):
        raise ValueError("Incomplete inference checkpoint")
    if not any((checkpoint / "encoder").glob("*.safetensors")):
        raise ValueError("Missing encoder weights")
    return {str(path.relative_to(checkpoint)): digest(path)
            for path in sorted(checkpoint.rglob("*")) if path.is_file() and path.name != ".DS_Store"}


def validate_checkpoint(protocol, method, checkpoint):
    expected = protocol["methods"][method]
    metadata = read_json(Path(checkpoint) / "reranker.json")
    saved = metadata["metadata"]
    provenance = saved["provenance"]
    if (saved["update"] != expected["best_update"]
            or saved["train_config"] != protocol["training"]["train_config"]
            or provenance["strategy"] != method
            or provenance["train_pairs_sha256"] != expected["train_pairs_sha256"]
            or provenance["dev_instances_sha256"] != protocol["training"]["dev_instances_sha256"]
            or provenance.get("sampling_config", {}) != expected["sampling_config"]
            or metadata["input_encoding"] != protocol["training"]["input_encoding"]
            or sorted(provenance["train_instance_ids"]) != protocol["training"]["train_ids"]
            or sorted(provenance["dev_instance_ids"]) != protocol["training"]["dev_ids"]
            or provenance.get("neural_weight", 1.0) != protocol["training"]["neural_weight"]):
        raise ValueError(f"Checkpoint is not the locked Dev-selected {method} model")
    return {"model_id": metadata["model_id"], "revision": metadata["revision"],
            "dropout": metadata["dropout"]}


def lock_checkpoints(protocol, runs_root):
    """Freeze all model identities before any Test predictions are inspected."""
    result = json.loads(json.dumps(protocol))
    architecture = None
    for method in METHODS:
        entry = result["methods"][method]
        name = entry["run_name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Run name must be a directory name")
        run = Path(runs_root) / name
        if digest(run / "report.json") != entry["report_sha256"]:
            raise ValueError("Training report changed after protocol preparation")
        current = validate_checkpoint(result, method, run / "best")
        if architecture is None:
            architecture = current
        if current != architecture:
            raise ValueError("Model architecture, base revision, or dropout differs")
        entry["checkpoint_files_sha256"] = checkpoint_hashes(run / "best")
    result["architecture"] = architecture
    return result
