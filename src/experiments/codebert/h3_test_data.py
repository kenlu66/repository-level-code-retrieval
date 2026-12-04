"""Build compact H3 test inputs from a previously fixed BM25 ranking."""

from __future__ import annotations

from pathlib import Path

from experiments.bm25.bm25 import RankedFile
from utility.repository import get_repo_path, read_file
from utility.swebench import SweBenchInstance

from .h3_ambiguity import classify_test_issue
from .run import PreparedInstance
from .summary import cached_summary


def included_h3_groups(rows: list[dict]) -> dict[str, str]:
    """Return included instance IDs and validate the frozen subgroup labels."""
    groups: dict[str, str] = {}
    seen: set[str] = set()
    for row in rows:
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("Each H3 group row must have a nonempty instance_id")
        if instance_id in seen:
            raise ValueError(f"Duplicate H3 group instance_id: {instance_id}")
        seen.add(instance_id)
        if row.get("included") is True:
            subgroup = row.get("subgroup")
            if subgroup not in {"ambiguous", "non_ambiguous"}:
                raise ValueError(f"{instance_id}: invalid included H3 subgroup")
            groups[instance_id] = subgroup
        elif row.get("subgroup") is not None:
            raise ValueError(f"{instance_id}: excluded H3 row has a subgroup")
    if not groups:
        raise ValueError("No included H3 test issues")
    return groups


def prepare_h3_test_instance(
    instance: SweBenchInstance,
    bm25_record: dict,
    subgroup: str,
    repo_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> PreparedInstance:
    """Summarize only a frozen issue's BM25 candidates for neural reranking."""
    if bm25_record.get("instance_id") != instance.instance_id:
        raise ValueError("SWE-bench and BM25 instance IDs differ")
    if bm25_record.get("repo") != instance.repo:
        raise ValueError(f"{instance.instance_id}: repository differs from BM25 record")
    if bm25_record.get("base_commit") != instance.base_commit:
        raise ValueError(f"{instance.instance_id}: base commit differs from BM25 record")
    if bm25_record.get("status") != "ok":
        raise ValueError(f"{instance.instance_id}: BM25 record is not successful")

    classification = classify_test_issue(bm25_record)
    if not classification["included"] or classification["subgroup"] != subgroup:
        raise ValueError(f"{instance.instance_id}: frozen H3 subgroup disagrees with BM25")

    ranking = tuple(RankedFile(**item) for item in bm25_record["ranking"])
    candidate_count = bm25_record.get("candidate_count")
    if not isinstance(candidate_count, int) or candidate_count < len(ranking):
        raise ValueError(f"{instance.instance_id}: invalid BM25 candidate_count")

    repo_path = get_repo_path(instance.repo, repo_dir)
    summaries = []
    for item in ranking:
        source = read_file(repo_path, instance.base_commit, item.path)
        summaries.append(
            cached_summary(
                instance.repo,
                instance.base_commit,
                item.path,
                source,
                cache_dir,
            )
        )
    return PreparedInstance(
        instance_id=instance.instance_id,
        repo=instance.repo,
        base_commit=instance.base_commit,
        query=instance.problem_statement,
        summaries=tuple(summaries),
        gold_files=tuple(bm25_record["gold_files"]),
        bm25_ranking=ranking,
        candidate_count=candidate_count,
    )


def validate_prepared_h3_record(
    record: dict,
    instance: SweBenchInstance,
    bm25_record: dict,
    subgroup: str,
) -> None:
    """Validate a previously written row before skipping it during resume."""
    instance_id = instance.instance_id
    classification = classify_test_issue(bm25_record)
    expected_scalars = {
        "instance_id": instance_id,
        "repo": instance.repo,
        "base_commit": instance.base_commit,
        "query": instance.problem_statement,
        "candidate_count": bm25_record["candidate_count"],
    }
    for key, value in expected_scalars.items():
        if record.get(key) != value:
            raise ValueError(f"{instance_id}: resumed record has different {key}")
    sequence_fields = {
        "gold_files": bm25_record["gold_files"],
        "bm25_ranking": bm25_record["ranking"],
    }
    for key, value in sequence_fields.items():
        observed = record.get(key)
        if not isinstance(observed, (list, tuple)) or list(observed) != list(value):
            raise ValueError(f"{instance_id}: resumed record has different {key}")
    if not classification["included"] or classification["subgroup"] != subgroup:
        raise ValueError(f"{instance_id}: resumed record has a different H3 subgroup")
    summaries = record.get("summaries")
    if not isinstance(summaries, (list, tuple)):
        raise ValueError(f"{instance_id}: resumed summaries must be a sequence")
    summary_paths = [item.get("path") for item in summaries if isinstance(item, dict)]
    ranking_paths = [item["path"] for item in bm25_record["ranking"]]
    if len(summary_paths) != len(summaries) or summary_paths != ranking_paths:
        raise ValueError(f"{instance_id}: resumed summaries differ from BM25 candidates")
