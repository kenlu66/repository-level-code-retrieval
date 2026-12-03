"""Matched issue-level negative budgets with explicit pool-shortage accounting."""

import hashlib
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass

STRATEGIES = ("random", "hard", "mixed")
POOL_UNIFORM_VERSION = "pool_uniform_v1"


@dataclass(frozen=True)
class SampledNegative:
    path: str
    source: str  # random, hard, or random_fallback


@dataclass(frozen=True)
class NegativeSample:
    negatives: tuple[SampledNegative, ...]
    requested_hard: int
    selected_hard: int
    fallback_count: int


def sample_negatives(
    instance_id: str,
    candidates: Collection[str],
    gold: Collection[str],
    bm25_paths: Sequence[str],
    strategy: str,
    *,
    seed: int = 42,
    negatives_per_positive: int = 3,
) -> NegativeSample:
    """Sample 3 * number-of-gold distinct negatives per issue by default.

    Random is uniform over all unchanged eligible files in this snapshot. Hard
    selects highest-ranked non-gold BM25 candidates. Mixed uses approximately
    half hard; the odd slot is assigned by a stable per-issue random draw.
    A deficient hard pool is filled uniformly from remaining eligible files and
    counted explicitly. An insufficient TOTAL pool raises for every strategy,
    allowing callers to exclude the same issue from all three conditions.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if negatives_per_positive <= 0:
        raise ValueError("negatives_per_positive must be positive")
    candidate_set, gold_set = set(candidates), set(gold)
    if not gold_set or not gold_set <= candidate_set:
        raise ValueError("gold must be nonempty and a subset of candidates")
    if len(bm25_paths) != len(set(bm25_paths)) or not set(bm25_paths) <= candidate_set:
        raise ValueError("BM25 paths must be unique candidates")
    count = negatives_per_positive * len(gold_set)
    pool = sorted(candidate_set - gold_set)
    if len(pool) < count:
        raise ValueError(f"Insufficient negative pool: need {count}, have {len(pool)}")
    # Independent of input collection order, Python hash randomization, and
    # processing order. Strategies share the same deterministic issue seed.
    digest = hashlib.sha256(f"{seed}:{instance_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    requested_hard = 0
    if strategy == "hard":
        requested_hard = count
    elif strategy == "mixed":
        requested_hard = count // 2 + (rng.randrange(2) if count % 2 else 0)
    hard_pool = [path for path in bm25_paths if path not in gold_set]
    hard = hard_pool[:requested_hard]
    hard_set = set(hard)
    remaining = rng.sample([path for path in pool if path not in hard_set], count - len(hard))
    fallback = requested_hard - len(hard)
    negatives = [SampledNegative(path, "hard") for path in hard]
    negatives.extend(
        SampledNegative(path, "random_fallback" if i < fallback else "random")
        for i, path in enumerate(remaining)
    )
    return NegativeSample(tuple(negatives), requested_hard, len(hard), fallback)


def prepared_context(instance: dict) -> tuple[dict, set[str], list[str]]:
    """Validate the saved subset of summaries; it is NOT the whole repository."""
    summaries = {item["path"]: item for item in instance["summaries"]}
    gold = set(instance["gold_files"])
    ranking = instance["bm25_ranking"]
    paths = [item["path"] for item in ranking]
    count = instance.get("candidate_count", len(summaries))
    if (len(summaries) != len(instance["summaries"])
            or len(gold) != len(instance["gold_files"])
            or len(paths) != len(set(paths))
            or len(paths) != min(count, 30)
            or count < len(summaries)
            or [item["rank"] for item in ranking] != list(range(1, len(paths) + 1))
            or not gold.union(paths) <= summaries.keys()):
        raise ValueError(f"Invalid prepared snapshot: {instance['instance_id']}")
    return summaries, gold, paths


def validate_prepared_training_record(record: dict, instance: dict) -> None:
    """Check labels, source tags and alignment before changing saved samples."""
    summaries, gold, ranking = prepared_context(instance)
    if any(record[key] != instance[key]
           for key in ("instance_id", "repo", "base_commit", "query")):
        raise ValueError("Training record does not match its prepared snapshot")
    if record["strategy"] not in STRATEGIES or record["negatives_per_positive"] != 3:
        raise ValueError("Expected an existing three-negatives-per-positive strategy")
    pairs = record["pairs"]
    paths = [pair["path"] for pair in pairs]
    positives = {pair["path"] for pair in pairs if pair["label"] == 1}
    if (not gold or positives != gold or len(paths) != len(set(paths))
            or len(pairs) != 4 * len(gold)):
        raise ValueError("Training paths/positives/negative budget are inconsistent")
    sources = {"hard": 0, "random": 0, "random_fallback": 0}
    for pair in pairs:
        path = pair["path"]
        if (pair["label"] not in (0, 1) or path not in summaries
                or pair["file_summary"] != summaries[path]["text"]):
            raise ValueError("Invalid label or summary differs from the prepared snapshot")
        source = pair["negative_source"]
        if pair["label"] == 1:
            if source is not None:
                raise ValueError("Positive file has a negative source tag")
        else:
            if source not in sources:
                raise ValueError("Unknown negative source tag")
            sources[source] += 1
            if source == "hard" and path not in ranking:
                raise ValueError("Hard negative is outside BM25 top-30")
    if (record["selected_hard"] != sources["hard"]
            or record["fallback_count"] != sources["random_fallback"]
            or record["requested_hard"] != sources["hard"] + sources["random_fallback"]):
        raise ValueError("Hard/fallback counts do not match pair source tags")
    budget = 3 * len(gold)
    if record["strategy"] == "random" and record["requested_hard"] != 0:
        raise ValueError("Random strategy contains hard/fallback samples")
    if record["strategy"] == "hard" and record["requested_hard"] != budget:
        raise ValueError("Hard strategy has an incorrect hard budget")
    if record["strategy"] == "mixed" and record["requested_hard"] not in (
        budget // 2, (budget + 1) // 2,
    ):
        raise ValueError("Mixed strategy does not have the original approximately 50% budget")


def resample_prepared_hard(record: dict, instance: dict, *, seed: int = 42) -> tuple[dict, dict]:
    """Replace only hard-tagged slots; preserve positives, random and fallback.

    Mixed's already-selected random files are excluded from the available pool.
    This is one fixed draw, not per-epoch resampling or repository-wide mining.
    """
    if record["strategy"] not in ("hard", "mixed"):
        raise ValueError("Only hard and mixed records can be resampled")
    validate_prepared_training_record(record, instance)
    summaries, gold, ranking = prepared_context(instance)
    old_hard = [pair["path"] for pair in record["pairs"]
                if pair["negative_source"] == "hard"]
    preserved = {pair["path"] for pair in record["pairs"]
                 if pair["label"] == 0 and pair["negative_source"] != "hard"}
    pool = [path for path in ranking if path not in gold]
    available = [path for path in pool if path not in preserved]
    count = len(old_hard)
    if count > len(available):
        raise ValueError("Available hard pool cannot preserve the original hard budget")
    identity = f"{seed}:{record['instance_id']}:{record['strategy']}:{POOL_UNIFORM_VERSION}"
    rng = random.Random(int.from_bytes(hashlib.sha256(identity.encode()).digest(), "big"))
    chosen = set(rng.sample(available, count))
    # Stable BM25 ordering avoids introducing an extra ordering intervention.
    selected = iter(path for path in available if path in chosen)
    pairs = []
    for pair in record["pairs"]:
        if pair["negative_source"] == "hard":
            path = next(selected)
            pairs.append({**pair, "path": path, "file_summary": summaries[path]["text"]})
        else:
            pairs.append(dict(pair))
    result = {**record, "pairs": pairs, "sampling_config": {
        "hard_selection": POOL_UNIFORM_VERSION, "resample_seed": seed,
        "preserve_original_random": True, "preserve_original_fallback": True,
    }}
    validate_prepared_training_record(result, instance)
    old_set = set(old_hard)
    ranks = {path: index for index, path in enumerate(ranking, start=1)}
    union = old_set | chosen
    detail = {
        "instance_id": record["instance_id"], "hard_pool_size": len(pool),
        "available_after_preserving_random": len(available), "selected_hard": count,
        "fallback_count": record["fallback_count"],
        "selection_can_change": 0 < count < len(available),
        "changed": old_set != chosen, "replaced_hard": len(old_set - chosen),
        "shared_hard": len(old_set & chosen),
        "hard_set_jaccard": len(old_set & chosen) / len(union) if union else 1.0,
        "old_hard_paths": old_hard,
        "new_hard_paths": [path for path in available if path in chosen],
        "old_hard_ranks": [ranks[path] for path in old_hard],
        "new_hard_ranks": [ranks[path] for path in available if path in chosen],
    }
    return result, detail
