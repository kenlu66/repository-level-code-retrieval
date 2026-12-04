"""Tests for compact H3 test-data preparation."""

import json

import pytest

from experiments.codebert.data import load_prepared
from experiments.codebert.h3_test_data import (
    included_h3_groups,
    prepare_h3_test_instance,
    validate_prepared_h3_record,
)
from experiments.codebert.run import prepared_record
from experiments.codebert.summary import FileSummary
from utility.swebench import SweBenchInstance


def bm25_record():
    ranking = [
        {"rank": 1, "path": "wrong.py", "score": 2.0},
        {"rank": 2, "path": "gold.py", "score": 1.0},
    ]
    ranking.extend(
        {"rank": rank, "path": f"wrong_{rank}.py", "score": 1.0 / rank}
        for rank in range(3, 31)
    )
    return {
        "instance_id": "owner__repo-1",
        "repo": "owner/repo",
        "base_commit": "a" * 40,
        "status": "ok",
        "candidate_count": 100,
        "gold_files": ["gold.py", "outside_top30.py"],
        "ranking": ranking,
    }


def test_included_h3_groups_validates_rows():
    rows = [
        {"instance_id": "a", "included": True, "subgroup": "ambiguous"},
        {"instance_id": "b", "included": False, "subgroup": None},
    ]
    assert included_h3_groups(rows) == {"a": "ambiguous"}
    with pytest.raises(ValueError, match="Duplicate"):
        included_h3_groups([rows[0], rows[0]])


def test_prepare_uses_frozen_ranking_and_only_summarizes_candidates(monkeypatch, tmp_path):
    instance = SweBenchInstance(
        "owner__repo-1", "owner/repo", "a" * 40, "fix parser", "unused patch"
    )
    read_paths = []

    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.get_repo_path",
        lambda repo, repo_dir: repo_dir / "owner__repo.git",
    )

    def fake_read(repo_path, commit, path):
        read_paths.append(path)
        return f"def {path.removesuffix('.py')}(): pass"

    monkeypatch.setattr("experiments.codebert.h3_test_data.read_file", fake_read)
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.cached_summary",
        lambda repo, commit, path, source, cache_dir: FileSummary(
            path, path, "ok", "0" * 64
        ),
    )
    result = prepare_h3_test_instance(
        instance, bm25_record(), "ambiguous", tmp_path, cache_dir=tmp_path / "cache"
    )
    assert read_paths[:2] == ["wrong.py", "gold.py"]
    assert len(read_paths) == 30
    assert [item.path for item in result.bm25_ranking] == read_paths
    assert result.gold_files == ("gold.py", "outside_top30.py")
    assert result.candidate_count == 100


def test_compact_record_loads_with_gold_outside_top30(tmp_path):
    instance = SweBenchInstance(
        "owner__repo-1", "owner/repo", "a" * 40, "fix parser", "unused patch"
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.get_repo_path",
        lambda repo, repo_dir: repo_dir / "owner__repo.git",
    )
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.read_file", lambda repo, commit, path: path
    )
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.cached_summary",
        lambda repo, commit, path, source, cache_dir: FileSummary(
            path, path, "ok", "0" * 64
        ),
    )
    try:
        prepared = prepare_h3_test_instance(instance, bm25_record(), "ambiguous", tmp_path)
    finally:
        monkeypatch.undo()

    data_dir = tmp_path / "prepared"
    data_dir.mkdir()
    (data_dir / "manifest.json").write_text(
        json.dumps({"split": "test", "summary_policy": "ast-v1"}), encoding="utf-8"
    )
    (data_dir / "instances.jsonl").write_text(
        json.dumps(prepared_record(prepared)) + "\n", encoding="utf-8"
    )
    loaded, manifest = load_prepared(data_dir / "instances.jsonl", expected_split="test")
    assert loaded == [prepared]
    assert manifest["split"] == "test"


def test_resume_record_must_match_frozen_inputs(monkeypatch, tmp_path):
    instance = SweBenchInstance(
        "owner__repo-1", "owner/repo", "a" * 40, "fix parser", "unused patch"
    )
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.get_repo_path",
        lambda repo, repo_dir: repo_dir / "owner__repo.git",
    )
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.read_file", lambda repo, commit, path: path
    )
    monkeypatch.setattr(
        "experiments.codebert.h3_test_data.cached_summary",
        lambda repo, commit, path, source, cache_dir: FileSummary(
            path, path, "ok", "0" * 64
        ),
    )
    prepared = prepare_h3_test_instance(instance, bm25_record(), "ambiguous", tmp_path)
    record = prepared_record(prepared)
    validate_prepared_h3_record(record, instance, bm25_record(), "ambiguous")
    record["query"] = "different query"
    with pytest.raises(ValueError, match="different query"):
        validate_prepared_h3_record(record, instance, bm25_record(), "ambiguous")
