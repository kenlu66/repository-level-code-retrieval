"""Read prepared manifests with split checks, hashes and candidate validation."""

import hashlib
import json
from pathlib import Path

from experiments.bm25.bm25 import RankedFile
from utility.evaluation import macro_average, FileLocalizationMetrics

from .run import PreparedInstance, rerank_record
from .summary import FileSummary


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_training_pairs(path: Path, strategy: str) -> tuple[list[dict], set[str]]:
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("split") != "train":
        raise ValueError("Training input must have an explicit train manifest")
    records = read_jsonl(path)
    pairs, ids = [], set()
    for record in records:
        if record["instance_id"] in ids or record["strategy"] != strategy:
            raise ValueError("Duplicate issue or inconsistent negative strategy")
        if record["seed"] != manifest["seed"]:
            raise ValueError("Sampling seed differs from preparation manifest")
        ids.add(record["instance_id"])
        issue_pairs = record["pairs"]
        paths = [pair["path"] for pair in issue_pairs]
        if len(paths) != len(set(paths)) or any(pair["label"] not in (0, 1) for pair in issue_pairs):
            raise ValueError("Training paths must be unique and labels binary")
        positives = sum(pair["label"] == 1 for pair in issue_pairs)
        if positives == 0 or len(issue_pairs) != 4 * positives:
            raise ValueError("Expected three negatives per positive")
        pairs.extend({"query": record["query"], "file_summary": pair["file_summary"],
                      "label": pair["label"], "instance_id": record["instance_id"]}
                     for pair in issue_pairs)
    if not pairs:
        raise ValueError("No training pairs")
    return pairs, ids


def load_prepared(path: Path, *, expected_split: str | None = None) -> tuple[list[PreparedInstance], dict]:
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    if expected_split and manifest.get("split") != expected_split:
        raise ValueError(f"Expected {expected_split} split, found {manifest.get('split')}")
    results, ids = [], set()
    for record in read_jsonl(path):
        result = PreparedInstance(
            instance_id=record["instance_id"], repo=record["repo"],
            base_commit=record["base_commit"], query=record["query"],
            summaries=tuple(FileSummary(**s) for s in record["summaries"]),
            gold_files=tuple(record["gold_files"]),
            bm25_ranking=tuple(RankedFile(**r) for r in record["bm25_ranking"]),
            candidate_count=record.get("candidate_count"),
        )
        paths = [s.path for s in result.summaries]
        retrieved = [r.path for r in result.bm25_ranking]
        if result.instance_id in ids or len(paths) != len(set(paths)):
            raise ValueError("Duplicate instance ID or candidate path")
        # Full-corpus preparation summarizes every eligible gold file. Compact
        # evaluation inputs set candidate_count and only summarize the fixed
        # top-30; gold outside that set must remain in the recall denominator.
        if result.candidate_count is None and not set(result.gold_files) <= set(paths):
            raise ValueError("Gold files must be eligible snapshot files")
        count = len(paths) if result.candidate_count is None else result.candidate_count
        invalid_size = (len(retrieved) != min(count, 30) if result.candidate_count is not None
                        else not 0 < len(retrieved) <= 30)
        if (count < len(paths) or invalid_size or len(set(retrieved)) != len(retrieved)
                or not set(retrieved) <= set(paths)
                or [r.rank for r in result.bm25_ranking] != list(range(1, len(retrieved) + 1))):
            raise ValueError("Invalid top-30 candidate ranking")
        ids.add(result.instance_id)
        results.append(result)
    if not results:
        raise ValueError("No prepared instances")
    return results, manifest


def evaluate_instances(model, instances, *, batch_size=4, neural_weight=1.0) -> tuple[dict, list[dict]]:
    # Keep manifest/prepared-data utilities usable without importing the heavy
    # Transformers stack. Model dependencies are only required for inference.
    from .model import NeuralScorer

    scorer = NeuralScorer(model, batch_size=batch_size)
    name = "CodeBERT_finetuned" if neural_weight == 1 else "BM25_CodeBERT_RRF"
    records = [rerank_record(item, scorer, scorer_name=name, neural_weight=neural_weight)
               for item in instances]
    evaluated = [FileLocalizationMetrics(**r["metrics"]) for r in records if r["metrics"] is not None]
    baseline = [FileLocalizationMetrics(**r["baseline_metrics"]) for r in records if r["metrics"] is not None]
    if not evaluated:
        raise ValueError("No instances with eligible gold for evaluation")
    return {
        "total_instances": len(records), "evaluated_instances": len(evaluated),
        "excluded_no_eligible_gold": len(records) - len(evaluated),
        "baseline_metrics": macro_average(baseline), "metrics": macro_average(evaluated),
    }, records
