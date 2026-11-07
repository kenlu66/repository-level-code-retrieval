"""Matched issue-level negative budgets with explicit pool-shortage accounting."""

import hashlib
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass

STRATEGIES = ("random", "hard", "mixed")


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
