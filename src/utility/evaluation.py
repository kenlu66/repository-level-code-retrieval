"""Extract patch labels and evaluate ranked source files."""

from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass

from unidiff import PatchSet
from unidiff.errors import UnidiffParseError

NULL_PATH = "/dev/null"


def _normalize_diff_path(path: str) -> str | None:
    """Convert a Git diff path to a repository-relative path."""
    if path == NULL_PATH:
        return None
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def extract_modified_files(patch: str) -> set[str]:
    """Extract base-snapshot file paths modified by a unified Git patch.

    Deleted and renamed files use their source path because that is the path
    present at SWE-bench's pre-fix ``base_commit``. Added files use their target
    path and will naturally be removed when intersected with base candidates.

    Args:
        patch: Developer solution patch from a SWE-bench record.

    Returns:
        Repository-relative modified file paths.

    Raises:
        ValueError: If ``patch`` is not valid unified-diff text.
    """
    try:
        patch_set = PatchSet(patch.splitlines(keepends=True))
    except (TypeError, UnidiffParseError) as error:
        raise ValueError("Unable to parse SWE-bench solution patch") from error

    modified_files = set()
    for patched_file in patch_set:
        if patched_file.is_removed_file or patched_file.is_rename:
            path = _normalize_diff_path(patched_file.source_file)
        else:
            path = _normalize_diff_path(patched_file.target_file)
        if path:
            modified_files.add(path)
    return modified_files


def _validate_ranking(ranking: Sequence[str], gold: Collection[str]) -> None:
    """Validate shared assumptions for file-localization metrics."""
    if not gold:
        raise ValueError("gold files must not be empty")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking must not contain duplicate paths")


def recall_at_k(
    ranking: Sequence[str],
    gold: Collection[str],
    k: int,
) -> float:
    """Return the fraction of gold files present in the first ``k`` results."""
    if k <= 0:
        raise ValueError("k must be positive")
    _validate_ranking(ranking, gold)
    return len(set(ranking[:k]).intersection(gold)) / len(gold)


def reciprocal_rank(ranking: Sequence[str], gold: Collection[str]) -> float:
    """Return the reciprocal rank of the first gold file, or zero if absent."""
    _validate_ranking(ranking, gold)
    for rank, path in enumerate(ranking, start=1):
        if path in gold:
            return 1.0 / rank
    return 0.0


def all_gold_at_k(
    ranking: Sequence[str],
    gold: Collection[str],
    k: int,
) -> float:
    """Return one when every gold file appears in the first ``k`` results."""
    if k <= 0:
        raise ValueError("k must be positive")
    _validate_ranking(ranking, gold)
    return float(set(gold).issubset(ranking[:k]))


@dataclass(frozen=True)
class FileLocalizationMetrics:
    """Metrics for one ranked SWE-bench instance."""

    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    recall_at_30: float
    reciprocal_rank: float
    all_gold_at_5: float

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable metric mapping."""
        return asdict(self)


def evaluate_ranking(
    ranking: Sequence[str],
    gold: Collection[str],
) -> FileLocalizationMetrics:
    """Compute all project metrics for one instance ranking."""
    return FileLocalizationMetrics(
        recall_at_1=recall_at_k(ranking, gold, 1),
        recall_at_5=recall_at_k(ranking, gold, 5),
        recall_at_10=recall_at_k(ranking, gold, 10),
        recall_at_30=recall_at_k(ranking, gold, 30),
        reciprocal_rank=reciprocal_rank(ranking, gold),
        all_gold_at_5=all_gold_at_k(ranking, gold, 5),
    )


def macro_average(
    metrics: Sequence[FileLocalizationMetrics],
) -> dict[str, float]:
    """Average each metric across equally weighted evaluated instances."""
    if not metrics:
        raise ValueError("at least one evaluated instance is required")
    names = FileLocalizationMetrics.__dataclass_fields__
    return {
        name: sum(getattr(item, name) for item in metrics) / len(metrics)
        for name in names
    }
