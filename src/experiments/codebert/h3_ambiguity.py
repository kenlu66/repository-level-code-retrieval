"""Predefine H3 lexical-ambiguity subgroups from a fixed BM25 ranking."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable


AMBIGUOUS = "ambiguous"
NON_AMBIGUOUS = "non_ambiguous"
NO_RETRIEVED_GOLD = "no_retrieved_gold"
NO_RETRIEVED_INCORRECT = "no_retrieved_incorrect"
BM25_FAILED = "bm25_failed"


def classify_test_issue(record: dict) -> dict:
    """Classify one issue using only its BM25 top-k ranking and gold files.

    H3 includes an issue only when the retrieved set contains both a gold file
    and an incorrect file. It is ambiguous exactly when the best-scoring
    incorrect file strictly outscores the best-scoring retrieved gold file.
    """
    instance_id = record.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError("Each BM25 record must have a nonempty instance_id")

    if record.get("status") == "failed":
        return {
            "instance_id": instance_id,
            "repo": record.get("repo"),
            "included": False,
            "subgroup": None,
            "exclusion_reason": BM25_FAILED,
            "source_status": "failed",
            "source_error": record.get("error"),
            "retrieved_count": 0,
            "retrieved_gold_count": 0,
            "retrieved_incorrect_count": 0,
            "max_gold_bm25_score": None,
            "max_incorrect_bm25_score": None,
            "ambiguity_margin": None,
            "max_gold_paths": [],
            "max_incorrect_paths": [],
        }

    gold_files = record.get("gold_files")
    ranking = record.get("ranking")
    if not isinstance(gold_files, list) or not isinstance(ranking, list):
        raise ValueError(f"{instance_id}: gold_files and ranking must be lists")

    gold = set(gold_files)
    if len(gold) != len(gold_files):
        raise ValueError(f"{instance_id}: gold_files must be unique")

    paths: list[str] = []
    expected_ranks = list(range(1, len(ranking) + 1))
    observed_ranks: list[int] = []
    for item in ranking:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError(f"{instance_id}: invalid ranking item")
        score = item.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"{instance_id}: ranking scores must be finite numbers")
        paths.append(item["path"])
        observed_ranks.append(item.get("rank"))
    if len(paths) != len(set(paths)):
        raise ValueError(f"{instance_id}: ranking paths must be unique")
    if observed_ranks != expected_ranks:
        raise ValueError(f"{instance_id}: ranking ranks must be consecutive from one")

    retrieved_gold = [item for item in ranking if item["path"] in gold]
    retrieved_incorrect = [item for item in ranking if item["path"] not in gold]
    result = {
        "instance_id": instance_id,
        "repo": record.get("repo"),
        "included": False,
        "subgroup": None,
        "exclusion_reason": None,
        "source_status": record.get("status"),
        "source_error": record.get("error"),
        "retrieved_count": len(ranking),
        "retrieved_gold_count": len(retrieved_gold),
        "retrieved_incorrect_count": len(retrieved_incorrect),
        "max_gold_bm25_score": None,
        "max_incorrect_bm25_score": None,
        "ambiguity_margin": None,
        "max_gold_paths": [],
        "max_incorrect_paths": [],
    }
    if not retrieved_gold:
        result["exclusion_reason"] = NO_RETRIEVED_GOLD
        return result
    if not retrieved_incorrect:
        result["exclusion_reason"] = NO_RETRIEVED_INCORRECT
        return result

    max_gold = max(float(item["score"]) for item in retrieved_gold)
    max_incorrect = max(float(item["score"]) for item in retrieved_incorrect)
    result.update(
        included=True,
        subgroup=AMBIGUOUS if max_incorrect > max_gold else NON_AMBIGUOUS,
        max_gold_bm25_score=max_gold,
        max_incorrect_bm25_score=max_incorrect,
        ambiguity_margin=max_incorrect - max_gold,
        max_gold_paths=[item["path"] for item in retrieved_gold
                        if float(item["score"]) == max_gold],
        max_incorrect_paths=[item["path"] for item in retrieved_incorrect
                             if float(item["score"]) == max_incorrect],
    )
    return result


def classify_test_issues(records: Iterable[dict]) -> tuple[list[dict], dict]:
    """Classify records and return auditable rows plus aggregate counts."""
    rows: list[dict] = []
    seen: set[str] = set()
    for record in records:
        row = classify_test_issue(record)
        if row["instance_id"] in seen:
            raise ValueError(f"Duplicate instance_id: {row['instance_id']}")
        seen.add(row["instance_id"])
        rows.append(row)

    subgroup_counts = Counter(row["subgroup"] for row in rows if row["included"])
    exclusion_counts = Counter(
        row["exclusion_reason"] for row in rows if not row["included"]
    )
    summary = {
        "split": "test",
        "definition": {
            "candidate_set": "fixed BM25 top-30",
            "inclusion": "at least one retrieved gold and one retrieved incorrect file",
            "ambiguous": "max incorrect BM25 score > max retrieved-gold BM25 score",
            "tie_policy": "equal maxima are non-ambiguous",
        },
        "total_issues": len(rows),
        "included_issues": sum(row["included"] for row in rows),
        "excluded_issues": sum(not row["included"] for row in rows),
        "subgroup_counts": dict(sorted(subgroup_counts.items())),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
    }
    return rows, summary


def read_jsonl(path: Path) -> list[dict]:
    """Read nonempty JSON objects from a JSONL file."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256(path: Path) -> str:
    """Return a stable digest for subgroup provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
