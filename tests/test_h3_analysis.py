"""Tests for the paired H3 subgroup analysis."""

import pytest

from experiments.codebert.h3_analysis import analyze_h3, join_h3_predictions


def group_record(instance_id, subgroup):
    return {
        "instance_id": instance_id,
        "included": True,
        "subgroup": subgroup,
        "ambiguity_margin": 1.0 if subgroup == "ambiguous" else -1.0,
    }


def prediction(instance_id, recall):
    return {
        "instance_id": instance_id,
        "repo": "owner/repo",
        "base_commit": "a" * 40,
        "candidate_count": 30,
        "gold_files": ["gold.py"],
        "metrics": {"recall_at_5": recall},
    }


def test_join_is_paired_strict_and_preserves_group_order():
    groups = [group_record("a", "ambiguous"), group_record("b", "non_ambiguous")]
    hard = [prediction("b", 0.0), prediction("a", 1.0)]
    random = [prediction("a", 0.0), prediction("b", 1.0)]
    rows = join_h3_predictions(groups, hard, random)
    assert [row["instance_id"] for row in rows] == ["a", "b"]
    assert [row["delta_recall_at_5"] for row in rows] == [1.0, -1.0]
    assert [row["outcome"] for row in rows] == ["hard_better", "random_better"]


def test_join_rejects_missing_or_extra_prediction_ids():
    groups = [group_record("a", "ambiguous")]
    with pytest.raises(ValueError, match="missing=1"):
        join_h3_predictions(groups, [], [prediction("a", 0.0)])


def test_analysis_estimates_prespecified_contrast_deterministically():
    groups = [
        group_record("a1", "ambiguous"),
        group_record("a2", "ambiguous"),
        group_record("n1", "non_ambiguous"),
        group_record("n2", "non_ambiguous"),
    ]
    hard = [
        prediction("a1", 1.0), prediction("a2", 0.0),
        prediction("n1", 0.0), prediction("n2", 0.0),
    ]
    random = [
        prediction("a1", 0.0), prediction("a2", 0.0),
        prediction("n1", 1.0), prediction("n2", 0.0),
    ]
    rows = join_h3_predictions(groups, hard, random)
    first = analyze_h3(rows, bootstrap_resamples=200, permutations=200, seed=7)
    second = analyze_h3(rows, bootstrap_resamples=200, permutations=200, seed=7)
    assert first == second
    assert first["groups"]["ambiguous"]["mean_delta_recall_at_5"] == 0.5
    assert first["groups"]["non_ambiguous"]["mean_delta_recall_at_5"] == -0.5
    assert first["contrast"]["estimate"] == 1.0
    assert first["groups"]["ambiguous"]["outcome_counts"] == {
        "hard_better": 1, "tie": 1, "random_better": 0,
    }
