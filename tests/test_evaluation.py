import pytest

from utility.evaluation import (
    FileLocalizationMetrics,
    all_gold_at_k,
    evaluate_ranking,
    extract_modified_files,
    macro_average,
    recall_at_k,
    reciprocal_rank,
)


def test_extract_modified_files_handles_common_patch_operations() -> None:
    """Patch labels should use paths present in the pre-fix snapshot."""
    patch = """diff --git a/src/changed.py b/src/changed.py
--- a/src/changed.py
+++ b/src/changed.py
@@ -1 +1 @@
-old
+new
diff --git a/src/new.py b/src/new.py
new file mode 100644
--- /dev/null
+++ b/src/new.py
@@ -0,0 +1 @@
+new
diff --git a/src/deleted.py b/src/deleted.py
deleted file mode 100644
--- a/src/deleted.py
+++ /dev/null
@@ -1 +0,0 @@
-old
diff --git a/src/before.py b/src/after.py
similarity index 100%
rename from src/before.py
rename to src/after.py
"""

    assert extract_modified_files(patch) == {
        "src/changed.py",
        "src/new.py",
        "src/deleted.py",
        "src/before.py",
    }


def test_metrics_cover_multiple_gold_files() -> None:
    """Recall, reciprocal rank, and all-gold should capture distinct behavior."""
    ranking = [
        "commands.py",
        "config.py",
        "helpers.py",
        "formatters.py",
        "output.py",
        "parser.py",
        "rules.py",
        "errors.py",
        "linted_dir.py",
    ]
    gold = {"commands.py", "formatters.py", "linted_dir.py"}

    metrics = evaluate_ranking(ranking, gold)

    assert metrics.recall_at_1 == pytest.approx(1 / 3)
    assert metrics.recall_at_5 == pytest.approx(2 / 3)
    assert metrics.recall_at_10 == 1.0
    assert metrics.recall_at_30 == 1.0
    assert metrics.reciprocal_rank == 1.0
    assert metrics.all_gold_at_5 == 0.0


def test_metrics_return_zero_when_gold_is_not_ranked() -> None:
    """A valid ranking may retrieve none of the eligible gold files."""
    ranking = ["a.py", "b.py"]
    gold = {"missing.py"}

    assert recall_at_k(ranking, gold, 5) == 0.0
    assert reciprocal_rank(ranking, gold) == 0.0
    assert all_gold_at_k(ranking, gold, 5) == 0.0


def test_metrics_reject_empty_gold_and_duplicate_ranking() -> None:
    """Invalid evaluation inputs should fail instead of producing bad metrics."""
    with pytest.raises(ValueError, match="gold"):
        recall_at_k(["a.py"], set(), 1)
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank(["a.py", "a.py"], {"a.py"})


def test_macro_average_weights_instances_equally() -> None:
    """Macro aggregation should average instance metrics, not gold files."""
    first = FileLocalizationMetrics(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    second = FileLocalizationMetrics(0.0, 0.5, 0.5, 0.5, 0.25, 0.0)

    result = macro_average([first, second])

    assert result == {
        "recall_at_1": 0.5,
        "recall_at_5": 0.75,
        "recall_at_10": 0.75,
        "recall_at_30": 0.75,
        "reciprocal_rank": 0.625,
        "all_gold_at_5": 0.5,
    }
