"""Paired H3 analysis for Hard and Random CodeBERT predictions."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


GROUPS = ("ambiguous", "non_ambiguous")
OUTCOMES = ("hard_better", "tie", "random_better")


def _index_unique(records: list[dict], source: str) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for record in records:
        instance_id = record.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError(f"{source} contains a record without an instance_id")
        if instance_id in indexed:
            raise ValueError(f"Duplicate {source} instance_id: {instance_id}")
        indexed[instance_id] = record
    return indexed


def _recall_at_5(record: dict, source: str) -> float:
    metrics = record.get("metrics")
    value = metrics.get("recall_at_5") if isinstance(metrics, dict) else None
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{source} has invalid Recall@5 for {record.get('instance_id')}")
    return float(value)


def join_h3_predictions(
    group_records: list[dict],
    hard_records: list[dict],
    random_records: list[dict],
) -> list[dict]:
    """Strictly join the frozen H3 population with both prediction arms."""
    eligible = [record for record in group_records if record.get("included") is True]
    group_by_id = _index_unique(eligible, "H3 group")
    hard_by_id = _index_unique(hard_records, "Hard prediction")
    random_by_id = _index_unique(random_records, "Random prediction")
    expected_ids = set(group_by_id)
    for name, records in (("Hard", hard_by_id), ("Random", random_by_id)):
        missing = expected_ids - set(records)
        extra = set(records) - expected_ids
        if missing or extra:
            raise ValueError(
                f"{name} prediction IDs differ from H3 population: "
                f"missing={len(missing)}, extra={len(extra)}"
            )

    rows = []
    for group_record in eligible:
        instance_id = group_record["instance_id"]
        subgroup = group_record.get("subgroup")
        if subgroup not in GROUPS:
            raise ValueError(f"{instance_id}: invalid H3 subgroup {subgroup!r}")
        hard = hard_by_id[instance_id]
        random = random_by_id[instance_id]
        for key in ("repo", "base_commit", "gold_files", "candidate_count"):
            if hard.get(key) != random.get(key):
                raise ValueError(f"{instance_id}: Hard and Random differ on {key}")
        hard_recall = _recall_at_5(hard, "Hard prediction")
        random_recall = _recall_at_5(random, "Random prediction")
        delta = hard_recall - random_recall
        if math.isclose(delta, 0.0, abs_tol=1e-12):
            delta = 0.0
            outcome = "tie"
        elif delta > 0:
            outcome = "hard_better"
        else:
            outcome = "random_better"
        rows.append({
            "instance_id": instance_id,
            "repo": hard.get("repo"),
            "subgroup": subgroup,
            "ambiguity_margin": group_record.get("ambiguity_margin"),
            "gold_file_count": len(hard.get("gold_files", [])),
            "hard_recall_at_5": hard_recall,
            "random_recall_at_5": random_recall,
            "delta_recall_at_5": delta,
            "outcome": outcome,
        })
    return rows


def _bootstrap_mean_distributions(
    values: dict[str, np.ndarray],
    *,
    resamples: int,
    seed: int,
    chunk_size: int = 500,
) -> dict[str, np.ndarray]:
    if resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")
    rng = np.random.default_rng(seed)
    distributions = {group: np.empty(resamples, dtype=np.float64) for group in GROUPS}
    for start in range(0, resamples, chunk_size):
        stop = min(start + chunk_size, resamples)
        size = stop - start
        for group in GROUPS:
            group_values = values[group]
            indices = rng.integers(0, len(group_values), size=(size, len(group_values)))
            distributions[group][start:stop] = group_values[indices].mean(axis=1)
    return distributions


def _permutation_p_value(
    ambiguous: np.ndarray,
    non_ambiguous: np.ndarray,
    *,
    permutations: int,
    seed: int,
) -> float:
    """One-sided label-permutation p-value for mean(ambiguous) > mean(non)."""
    if permutations <= 0:
        raise ValueError("permutations must be positive")
    observed = float(ambiguous.mean() - non_ambiguous.mean())
    pooled = np.concatenate((ambiguous, non_ambiguous))
    ambiguous_count = len(ambiguous)
    total_sum = float(pooled.sum())
    rng = np.random.default_rng(seed)
    at_least_observed = 0
    for _ in range(permutations):
        indices = rng.choice(len(pooled), size=ambiguous_count, replace=False)
        ambiguous_sum = float(pooled[indices].sum())
        statistic = (
            ambiguous_sum / ambiguous_count
            - (total_sum - ambiguous_sum) / len(non_ambiguous)
        )
        at_least_observed += statistic >= observed - 1e-15
    return (at_least_observed + 1) / (permutations + 1)


def analyze_h3(
    rows: list[dict],
    *,
    bootstrap_resamples: int = 20_000,
    permutations: int = 50_000,
    seed: int = 42,
) -> dict:
    """Summarize paired differences and test the prespecified H3 contrast."""
    values = {
        group: np.asarray(
            [row["delta_recall_at_5"] for row in rows if row["subgroup"] == group],
            dtype=np.float64,
        )
        for group in GROUPS
    }
    if any(len(values[group]) == 0 for group in GROUPS):
        raise ValueError("Both H3 subgroups must be nonempty")

    boot = _bootstrap_mean_distributions(
        values, resamples=bootstrap_resamples, seed=seed,
    )
    contrast_boot = boot["ambiguous"] - boot["non_ambiguous"]
    summaries = {}
    for group in GROUPS:
        group_rows = [row for row in rows if row["subgroup"] == group]
        deltas = values[group]
        outcomes = Counter(row["outcome"] for row in group_rows)
        ci = np.quantile(boot[group], [0.025, 0.975])
        summaries[group] = {
            "count": len(group_rows),
            "hard_mean_recall_at_5": float(np.mean(
                [row["hard_recall_at_5"] for row in group_rows]
            )),
            "random_mean_recall_at_5": float(np.mean(
                [row["random_recall_at_5"] for row in group_rows]
            )),
            "mean_delta_recall_at_5": float(deltas.mean()),
            "mean_delta_ci_95": [float(ci[0]), float(ci[1])],
            "median_delta_recall_at_5": float(np.median(deltas)),
            "sample_sd_delta": float(deltas.std(ddof=1)),
            "outcome_counts": {outcome: outcomes[outcome] for outcome in OUTCOMES},
            "outcome_rates": {
                outcome: outcomes[outcome] / len(group_rows) for outcome in OUTCOMES
            },
        }

    observed_contrast = float(values["ambiguous"].mean() - values["non_ambiguous"].mean())
    contrast_ci = np.quantile(contrast_boot, [0.025, 0.975])
    p_value = _permutation_p_value(
        values["ambiguous"],
        values["non_ambiguous"],
        permutations=permutations,
        seed=seed + 1,
    )
    return {
        "estimand": (
            "mean(Hard Recall@5 - Random Recall@5 | ambiguous) - "
            "mean(Hard Recall@5 - Random Recall@5 | non_ambiguous)"
        ),
        "total_issues": len(rows),
        "groups": summaries,
        "contrast": {
            "estimate": observed_contrast,
            "ci_95": [float(contrast_ci[0]), float(contrast_ci[1])],
            "one_sided_permutation_p": p_value,
            "alternative": "ambiguous > non_ambiguous",
            "supports_h3_at_alpha_0_05": observed_contrast > 0 and p_value < 0.05,
        },
        "inference": {
            "bootstrap": "stratified percentile bootstrap over issues within subgroup",
            "bootstrap_resamples": bootstrap_resamples,
            "permutation": "Monte Carlo label permutation preserving subgroup sizes",
            "permutations": permutations,
            "seed": seed,
            "scope": "test-issue uncertainty conditional on the two trained checkpoints",
        },
    }
