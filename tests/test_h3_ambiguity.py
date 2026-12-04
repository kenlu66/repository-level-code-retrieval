"""Tests for the predefined H3 lexical-ambiguity grouping."""

import pytest

from experiments.codebert.h3_ambiguity import (
    AMBIGUOUS,
    BM25_FAILED,
    NON_AMBIGUOUS,
    NO_RETRIEVED_GOLD,
    NO_RETRIEVED_INCORRECT,
    classify_test_issue,
    classify_test_issues,
)


def bm25_record(scores, gold=("gold.py",), instance_id="issue"):
    return {
        "instance_id": instance_id,
        "repo": "owner/repo",
        "gold_files": list(gold),
        "ranking": [
            {"rank": rank, "path": path, "score": score}
            for rank, (path, score) in enumerate(scores, start=1)
        ],
    }


def test_incorrect_strictly_outscoring_best_gold_is_ambiguous():
    row = classify_test_issue(
        bm25_record([("wrong.py", 3.0), ("gold.py", 2.0), ("other.py", 1.0)])
    )
    assert row["included"] is True
    assert row["subgroup"] == AMBIGUOUS
    assert row["ambiguity_margin"] == 1.0
    assert row["max_gold_paths"] == ["gold.py"]
    assert row["max_incorrect_paths"] == ["wrong.py"]


def test_equal_maxima_are_non_ambiguous():
    row = classify_test_issue(
        bm25_record([("gold.py", 2.0), ("wrong.py", 2.0)])
    )
    assert row["included"] is True
    assert row["subgroup"] == NON_AMBIGUOUS
    assert row["ambiguity_margin"] == 0.0


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (bm25_record([("wrong.py", 2.0)]), NO_RETRIEVED_GOLD),
        (bm25_record([("gold.py", 2.0)]), NO_RETRIEVED_INCORRECT),
    ],
)
def test_h3_inclusion_requires_retrieved_gold_and_incorrect(record, reason):
    row = classify_test_issue(record)
    assert row["included"] is False
    assert row["subgroup"] is None
    assert row["exclusion_reason"] == reason


def test_failed_bm25_record_is_audited_and_excluded():
    row = classify_test_issue(
        {
            "instance_id": "failed-issue",
            "repo": "owner/repo",
            "status": "failed",
            "error": "RuntimeError: repository unavailable",
        }
    )
    assert row["included"] is False
    assert row["exclusion_reason"] == BM25_FAILED
    assert row["source_error"] == "RuntimeError: repository unavailable"
    assert row["retrieved_count"] == 0


def test_summary_counts_groups_and_exclusions():
    records = [
        bm25_record([("wrong.py", 2.0), ("gold.py", 1.0)], instance_id="a"),
        bm25_record([("gold.py", 2.0), ("wrong.py", 1.0)], instance_id="b"),
        bm25_record([("wrong.py", 2.0)], instance_id="c"),
    ]
    _, summary = classify_test_issues(records)
    assert summary["total_issues"] == 3
    assert summary["included_issues"] == 2
    assert summary["subgroup_counts"] == {AMBIGUOUS: 1, NON_AMBIGUOUS: 1}
    assert summary["exclusion_counts"] == {NO_RETRIEVED_GOLD: 1}


def test_duplicate_instance_ids_are_rejected():
    record = bm25_record([("gold.py", 2.0), ("wrong.py", 1.0)])
    with pytest.raises(ValueError, match="Duplicate instance_id"):
        classify_test_issues([record, record])
