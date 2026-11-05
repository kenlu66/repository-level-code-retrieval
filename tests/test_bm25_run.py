import json
from pathlib import Path

import pytest

from experiments.bm25 import run
from experiments.bm25.run import (
    InstanceRanking,
    build_document,
    ranking_record,
    run_instance,
)
from utility.swebench import SweBenchInstance


@pytest.fixture
def instance() -> SweBenchInstance:
    """Return one compact SWE-bench instance for orchestration tests."""
    return SweBenchInstance(
        instance_id="owner__repo-1",
        repo="owner/repo",
        base_commit="a" * 40,
        problem_statement="parser indentation error",
        patch="",
    )


def test_build_document_includes_path_and_source() -> None:
    """File paths should be searchable alongside source contents."""
    assert build_document("src/parser.py", "def parse():\n    pass\n") == (
        "src/parser.py\ndef parse():\n    pass\n"
    )


def test_run_instance_filters_candidates_and_ranks_files(
    monkeypatch: pytest.MonkeyPatch,
    instance: SweBenchInstance,
    tmp_path: Path,
) -> None:
    """The runner should assemble a corpus and return a bounded ranking."""
    monkeypatch.setattr(
        run,
        "list_files",
        lambda repo_path, commit: [
            "src/parser.py",
            "src/database.py",
            "src/utils.py",
            "tests/test_parser.py",
            "README.md",
        ],
    )
    sources = {
        "src/parser.py": "def parse_indentation_error(): pass",
        "src/database.py": "def connect_database(): pass",
        "src/utils.py": "def format_output(): pass",
    }
    monkeypatch.setattr(
        run,
        "read_file",
        lambda repo_path, commit, path: sources[path],
    )

    result = run_instance(instance, tmp_path, top_k=1)

    assert result.candidate_count == 3
    assert len(result.ranking) == 1
    assert result.ranking[0].path == "src/parser.py"
    assert result.ranking[0].rank == 1
    assert result.modified_files == ()
    assert result.gold_files == ()
    assert result.metrics is None


def test_run_instance_rejects_snapshot_without_candidates(
    monkeypatch: pytest.MonkeyPatch,
    instance: SweBenchInstance,
    tmp_path: Path,
) -> None:
    """An instance with no eligible source files should fail clearly."""
    monkeypatch.setattr(
        run,
        "list_files",
        lambda repo_path, commit: ["README.md", "tests/test_only.py"],
    )

    with pytest.raises(ValueError, match=instance.instance_id):
        run_instance(instance, tmp_path)


def test_ranking_record_is_json_serializable(
    monkeypatch: pytest.MonkeyPatch,
    instance: SweBenchInstance,
    tmp_path: Path,
) -> None:
    """Successful results should match the JSONL output schema."""
    monkeypatch.setattr(
        run,
        "list_files",
        lambda repo_path, commit: ["src/parser.py"],
    )
    monkeypatch.setattr(
        run,
        "read_file",
        lambda repo_path, commit, path: "parser indentation error",
    )

    record = ranking_record(run_instance(instance, tmp_path))

    assert record["status"] == "ok"
    assert record["candidate_count"] == 1
    assert record["evaluation_status"] == "excluded_no_eligible_gold"
    assert record["metrics"] is None
    assert record["ranking"][0]["path"] == "src/parser.py"
    json.dumps(record)


def test_ranking_record_preserves_result_values() -> None:
    """Serialization should not alter ranking metadata."""
    result = InstanceRanking(
        instance_id="owner__repo-1",
        repo="owner/repo",
        base_commit="a" * 40,
        candidate_count=0,
        ranking=(),
    )

    assert ranking_record(result) == {
        "instance_id": "owner__repo-1",
        "repo": "owner/repo",
        "base_commit": "a" * 40,
        "status": "ok",
        "candidate_count": 0,
        "modified_files": [],
        "gold_files": [],
        "evaluation_status": "excluded_no_eligible_gold",
        "metrics": None,
        "ranking": [],
    }


def test_run_instance_evaluates_patch_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Eligible files named by the patch should become evaluation gold."""
    instance = SweBenchInstance(
        instance_id="owner__repo-2",
        repo="owner/repo",
        base_commit="b" * 40,
        problem_statement="parser indentation error",
        patch=(
            "diff --git a/src/parser.py b/src/parser.py\n"
            "--- a/src/parser.py\n"
            "+++ b/src/parser.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
        ),
    )
    monkeypatch.setattr(
        run,
        "list_files",
        lambda repo_path, commit: ["src/parser.py", "src/utils.py"],
    )
    monkeypatch.setattr(
        run,
        "read_file",
        lambda repo_path, commit, path: {
            "src/parser.py": "parser indentation error",
            "src/utils.py": "format output",
        }[path],
    )

    result = run_instance(instance, tmp_path, top_k=2)

    assert result.modified_files == ("src/parser.py",)
    assert result.gold_files == ("src/parser.py",)
    assert result.metrics is not None
    assert result.metrics.recall_at_1 == 1.0
    assert ranking_record(result)["evaluation_status"] == "evaluated"
