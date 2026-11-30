"""Prepare Experiment 2 data and rerank fixed BM25 candidates with a scorer.

No neural model is loaded here. A scorer receives only issue text and summaries,
never patch-derived labels. This lets plumbing be tested before GPU setup.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.bm25.bm25 import BM25Retriever, RankedFile
from experiments.bm25.run import build_document
from utility.evaluation import evaluate_ranking, extract_modified_files
from utility.repository import get_repo_path
from utility.swebench import SweBenchInstance

from .sampling import sample_negatives
from .summary import FileSummary, cached_summary
from .preparation_store import ResumeConflictError


@dataclass(frozen=True)
class PreparedInstance:
    instance_id: str
    repo: str
    base_commit: str
    query: str
    summaries: tuple[FileSummary, ...]
    gold_files: tuple[str, ...]
    bm25_ranking: tuple[RankedFile, ...]


def prepare_instance(
    instance: SweBenchInstance,
    repo_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> PreparedInstance:
    """Use baseline's exact corpus/filter/documents and default top-30 retrieval.

    All eligible files are summarized so random negatives may lie outside top-30.
    Gold remains the full eligible set, not its intersection with retrieved files.
    """
    repo_path = get_repo_path(instance.repo, repo_dir)
    # Import at call time: pilot shares the record types defined in this module.
    from .pilot import read_sources_batch

    paths, sources, _ = read_sources_batch(repo_path, instance.base_commit)
    ranking = BM25Retriever(
        paths, [build_document(p, s) for p, s in zip(paths, sources, strict=True)],
    ).search(instance.problem_statement, top_k=30)
    summaries = tuple(
        cached_summary(instance.repo, instance.base_commit, p, s, cache_dir)
        for p, s in zip(paths, sources, strict=True)
    )
    gold = extract_modified_files(instance.patch).intersection(paths)
    return PreparedInstance(
        instance.instance_id, instance.repo, instance.base_commit,
        instance.problem_statement, summaries, tuple(sorted(gold)), tuple(ranking),
    )


def training_record(result: PreparedInstance, strategy: str, *, seed: int = 42) -> dict:
    """One train-only issue record; callers choose the training split explicitly."""
    summaries = {summary.path: summary for summary in result.summaries}
    sample = sample_negatives(
        result.instance_id, summaries, result.gold_files,
        [item.path for item in result.bm25_ranking], strategy, seed=seed,
    )
    pairs = [
        {"path": path, "file_summary": summaries[path].text, "label": 1,
         "negative_source": None}
        for path in result.gold_files
    ]
    pairs.extend(
        {"path": item.path, "file_summary": summaries[item.path].text, "label": 0,
         "negative_source": item.source}
        for item in sample.negatives
    )
    return {
        "instance_id": result.instance_id, "repo": result.repo,
        "base_commit": result.base_commit, "query": result.query,
        "strategy": strategy, "seed": seed, "negatives_per_positive": 3,
        "requested_hard": sample.requested_hard, "selected_hard": sample.selected_hard,
        "fallback_count": sample.fallback_count, "pairs": pairs,
    }


Scorer = Callable[[str, Sequence[FileSummary]], Sequence[float]]


def rerank_record(result: PreparedInstance, scorer: Scorer, *, scorer_name: str) -> dict:
    """Score ONLY the original top-30; preserve baseline scores and full gold.

    Equal neural scores preserve BM25 order. No eligible gold is excluded;
    eligible gold outside top-30 still counts as a miss.
    """
    summaries = {item.path: item for item in result.summaries}
    candidates = result.bm25_ranking
    scores = [float(score) for score in scorer(
        result.query, tuple(summaries[item.path] for item in candidates),
    )]
    if len(scores) != len(candidates) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Scorer must return one finite score per candidate")
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].rank))
    baseline_paths = [item.path for item in candidates]
    reranked_paths = [candidates[i].path for i in order]
    gold = result.gold_files
    baseline_metrics = evaluate_ranking(baseline_paths, gold).to_dict() if gold else None
    neural_metrics = evaluate_ranking(reranked_paths, gold).to_dict() if gold else None
    if gold and baseline_metrics["recall_at_30"] != neural_metrics["recall_at_30"]:
        raise ValueError("Reranking changed candidate Recall@30")
    return {
        "instance_id": result.instance_id, "repo": result.repo,
        "base_commit": result.base_commit, "scorer": scorer_name,
        "candidate_count": len(summaries), "gold_files": list(gold),
        "evaluation_status": "evaluated" if gold else "excluded_no_eligible_gold",
        "baseline_metrics": baseline_metrics, "metrics": neural_metrics,
        "summary_fallback_count": sum(s.parse_status != "ok" for s in result.summaries),
        "ranking": [
            {"path": candidates[i].path, "rank": rank, "neural_score": scores[i],
             "bm25_rank": candidates[i].rank, "bm25_score": candidates[i].score}
            for rank, i in enumerate(order, start=1)
        ],
    }


def prepared_record(result: PreparedInstance) -> dict:
    """Serializable snapshot/candidate manifest for joining future model outputs."""
    return asdict(result)


def restored_preparation(record: dict, instance: SweBenchInstance) -> PreparedInstance:
    """Validate an existing prepared record against the current issue inputs."""
    for key in ("instance_id", "repo", "base_commit"):
        if record[key] != getattr(instance, key):
            raise ResumeConflictError(f"Resume input changed: {instance.instance_id} ({key})")
    if record["query"] != instance.problem_statement:
        raise ResumeConflictError(f"Resume query changed: {instance.instance_id}")
    summaries = tuple(FileSummary(**item) for item in record["summaries"])
    gold = tuple(sorted(extract_modified_files(instance.patch).intersection(s.path for s in summaries)))
    if gold != tuple(record["gold_files"]):
        raise ResumeConflictError(f"Resume labels changed: {instance.instance_id}")
    return PreparedInstance(
        instance.instance_id, instance.repo, instance.base_commit, record["query"],
        summaries, gold, tuple(RankedFile(**item) for item in record["bm25_ranking"]),
    )
