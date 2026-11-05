"""Run BM25 retrieval for individual SWE-bench instances."""

from dataclasses import dataclass
from pathlib import Path

from utility.evaluation import (
    FileLocalizationMetrics,
    evaluate_ranking,
    extract_modified_files,
)
from utility.repository import get_repo_path, is_candidate, list_files, read_file
from utility.swebench import SweBenchInstance

from .bm25 import BM25Retriever, RankedFile


@dataclass(frozen=True)
class InstanceRanking:
    """BM25 output and corpus metadata for one SWE-bench instance."""

    instance_id: str
    repo: str
    base_commit: str
    candidate_count: int
    ranking: tuple[RankedFile, ...]
    modified_files: tuple[str, ...] = ()
    gold_files: tuple[str, ...] = ()
    metrics: FileLocalizationMetrics | None = None


def build_document(path: str, source: str) -> str:
    """Combine a repository path and source text into one BM25 document.

    Including the path allows issue text that mentions a module or filename to
    match even when that identifier does not occur inside the source file.

    Args:
        path: Repository-relative candidate path.
        source: Decoded source-file contents.

    Returns:
        The path and source separated by a newline.
    """
    return f"{path}\n{source}"


def run_instance(
    instance: SweBenchInstance,
    repo_dir: Path,
    top_k: int = 30,
) -> InstanceRanking:
    """Build a corpus and rank files for one SWE-bench issue.

    Args:
        instance: Issue text and repository snapshot identifiers.
        repo_dir: Directory containing downloaded bare repositories.
        top_k: Maximum number of ranked files to return.

    Returns:
        Corpus metadata, patch-derived gold files, BM25 ranking, and metrics.

    Raises:
        FileNotFoundError: If the corresponding bare repository is missing.
        RuntimeError: If Git cannot read the requested snapshot or source.
        ValueError: If no eligible candidate files exist or BM25 input is
            invalid.
    """
    repo_path = get_repo_path(instance.repo, repo_dir)
    paths = [
        path
        for path in list_files(repo_path, instance.base_commit)
        if is_candidate(path)
    ]
    if not paths:
        raise ValueError(
            f"No eligible Python files for {instance.instance_id} "
            f"at {instance.base_commit}"
        )

    documents = [
        build_document(
            path,
            read_file(repo_path, instance.base_commit, path),
        )
        for path in paths
    ]
    ranking = BM25Retriever(paths, documents).search(
        instance.problem_statement,
        top_k=top_k,
    )
    modified_files = extract_modified_files(instance.patch)
    gold_files = modified_files.intersection(paths)
    metrics = (
        evaluate_ranking(
            [ranked_file.path for ranked_file in ranking],
            gold_files,
        )
        if gold_files
        else None
    )
    return InstanceRanking(
        instance_id=instance.instance_id,
        repo=instance.repo,
        base_commit=instance.base_commit,
        candidate_count=len(paths),
        ranking=tuple(ranking),
        modified_files=tuple(sorted(modified_files)),
        gold_files=tuple(sorted(gold_files)),
        metrics=metrics,
    )


def ranking_record(result: InstanceRanking) -> dict[str, object]:
    """Convert a successful ranking to a JSON-serializable dictionary."""
    return {
        "instance_id": result.instance_id,
        "repo": result.repo,
        "base_commit": result.base_commit,
        "status": "ok",
        "candidate_count": result.candidate_count,
        "modified_files": list(result.modified_files),
        "gold_files": list(result.gold_files),
        "evaluation_status": (
            "evaluated"
            if result.metrics is not None
            else "excluded_no_eligible_gold"
        ),
        "metrics": result.metrics.to_dict() if result.metrics else None,
        "ranking": [
            {
                "rank": ranked_file.rank,
                "path": ranked_file.path,
                "score": ranked_file.score,
            }
            for ranked_file in result.ranking
        ],
    }
