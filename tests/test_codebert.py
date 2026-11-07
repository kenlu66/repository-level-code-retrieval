"""Experiment 2 data/inference invariants; no weights or network required."""

import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.codebert.run import prepare_instance, rerank_record, training_record
from experiments.codebert.sampling import sample_negatives
from experiments.codebert.summary import cached_summary, summarize_file
from utility.swebench import load_instances

ROOT = Path(__file__).resolve().parents[1]


def smoke_module():
    spec = importlib.util.spec_from_file_location("codebert_smoke", ROOT / "scripts/smoke_codebert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_retains_structure_and_docs_without_bodies():
    source = '''"""Module documentation."""
class Parser(Base):
    """Parser documentation."""
    async def parse(self, value: str, /, *, strict=True) -> str:
        """Parse documentation."""
        secret_body_identifier = value
        return secret_body_identifier
'''
    summary = summarize_file("src/parser.py", source)
    assert summary.parse_status == "ok"
    for fragment in ("src/parser.py", "Module documentation", "class Parser(Base)",
                     "async def Parser.parse(self, value: str, /, *, strict=True) -> str",
                     "Parser documentation", "Parse documentation"):
        assert fragment in summary.text
    assert "secret_body_identifier" not in summary.text


def test_legacy_summary_and_snapshot_cache_do_not_return_stale_source(tmp_path):
    fallback = summarize_file("old.py", 'print "hello"')
    assert fallback.text == "old.py"
    assert fallback.parse_status == "fallback_path_only"
    first = cached_summary("a/b", "a" * 40, "mod.py", "def first(): pass", tmp_path)
    assert cached_summary("a/b", "a" * 40, "mod.py", "def first(): pass", tmp_path) == first
    second = cached_summary("a/b", "a" * 40, "mod.py", "def second(): pass", tmp_path)
    third = cached_summary("a/b", "b" * 40, "mod.py", "def first(): pass", tmp_path)
    assert "second" in second.text and "first" not in second.text
    assert third == first
    assert len(list(tmp_path.glob("*.json"))) == 3


@pytest.mark.parametrize("strategy", ["random", "hard", "mixed"])
def test_sampling_is_matched_unique_gold_free_and_order_independent(strategy):
    paths = [f"{i:02d}.py" for i in range(20)]
    gold = {"00.py", "19.py"}
    args = ("issue", paths, gold, paths[:10], strategy)
    sample = sample_negatives(*args)
    negative_paths = [n.path for n in sample.negatives]
    assert len(negative_paths) == len(set(negative_paths)) == 6
    assert not set(negative_paths) & gold
    assert sample == sample_negatives("issue", paths[::-1], sorted(gold), paths[:10], strategy)
    assert sample == sample_negatives(*args)
    if strategy == "hard":
        assert negative_paths == paths[1:7]
    if strategy == "mixed":
        assert sample.requested_hard == sample.selected_hard == 3
    assert sample.fallback_count == 0


def test_random_uses_repository_pool_and_hard_shortage_is_explicit():
    paths = ["gold.py", "hard.py", "outside1.py", "outside2.py"]
    random_sample = sample_negatives("issue", paths, ["gold.py"], paths[:2], "random")
    assert {n.path for n in random_sample.negatives} == set(paths[1:])
    hard_sample = sample_negatives("issue", paths, ["gold.py"], paths[:2], "hard")
    assert hard_sample.requested_hard == 3 and hard_sample.selected_hard == 1
    assert hard_sample.fallback_count == 2
    assert [n.source for n in hard_sample.negatives].count("random_fallback") == 2


@pytest.mark.parametrize("strategy", ["random", "hard", "mixed"])
def test_total_negative_shortage_rejects_issue_for_all_strategies(strategy):
    with pytest.raises(ValueError, match="Insufficient negative pool"):
        sample_negatives("issue", ["a.py", "b.py"], ["a.py"], ["a.py"], strategy)


def test_sampling_validates_candidate_and_gold_alignment():
    with pytest.raises(ValueError, match="gold"):
        sample_negatives("issue", ["a.py"], ["absent.py"], [], "random")
    with pytest.raises(ValueError, match="unique candidates"):
        sample_negatives("issue", ["a.py"], ["a.py"], ["unknown.py"], "hard")


def test_mixed_odd_budget_is_balanced_over_issues():
    paths = [f"{i:02d}.py" for i in range(20)]
    counts = [sample_negatives(str(i), paths, [paths[0]], paths[:10], "mixed").selected_hard
              for i in range(100)]
    assert set(counts) == {1, 2}
    assert 130 <= sum(counts) <= 170


def test_real_parquet_git_bm25_sampling_reranking_smoke(tmp_path):
    report = smoke_module().run_smoke(tmp_path)
    assert report["status"] == "passed"
    assert report["model_trained"] is False
    assert report["eligible_files"] == 37
    assert report["top_k"] == 30
    multi, missed, excluded = report["evaluation_records"]
    assert multi["metrics"]["recall_at_30"] == 0.5
    assert missed["metrics"]["recall_at_30"] == 0.0
    assert missed["evaluation_status"] == "evaluated"
    assert excluded["evaluation_status"] == "excluded_no_eligible_gold"


def test_reranker_validates_scores_and_keeps_bm25_ties(tmp_path):
    raw, repos = smoke_module().make_fixture(tmp_path)
    prepared = prepare_instance(load_instances("dev", raw)[0], repos)
    tied = rerank_record(prepared, lambda q, ss: [0.0] * len(ss), scorer_name="test")
    assert [r["path"] for r in tied["ranking"]] == [r.path for r in prepared.bm25_ranking]
    for scorer in (lambda q, ss: [], lambda q, ss: [float("nan")] * len(ss)):
        with pytest.raises(ValueError, match="finite score"):
            rerank_record(prepared, scorer, scorer_name="invalid")
    no_gold = replace(prepared, gold_files=())
    record = rerank_record(no_gold, lambda q, ss: [0.0] * len(ss), scorer_name="test")
    assert record["metrics"] is None
    with pytest.raises(ValueError, match="gold"):
        training_record(no_gold, "random")


def test_training_cli_produces_matched_conditions_without_overwriting(tmp_path):
    raw, repos = smoke_module().make_fixture(tmp_path)
    output = tmp_path / "pairs"
    command = [sys.executable, str(ROOT / "scripts/prepare_codebert.py"),
               "--data-dir", str(raw), "--repo-dir", str(repos),
               "--cache-dir", str(tmp_path / "cache"), "--output-dir", str(output)]
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["retained"] == 2
    assert manifest["excluded_no_eligible_gold"] == 1
    assert manifest["positive_pairs_per_condition"] == 3
    assert manifest["negative_pairs_per_condition"] == 9
    for strategy in ("random", "hard", "mixed"):
        records = [json.loads(line) for line in (output / f"{strategy}.jsonl").read_text().splitlines()]
        assert len(records) == 2
        assert all("train" in r["instance_id"] for r in records)
    # A repeated run must not truncate any previous data.
    previous = (output / "random.jsonl").read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert (output / "random.jsonl").read_bytes() == previous


def test_eval_preparation_retains_no_gold_and_bm25_misses(tmp_path):
    raw, repos = smoke_module().make_fixture(tmp_path)
    output = tmp_path / "dev"
    command = [sys.executable, str(ROOT / "scripts/prepare_codebert_eval.py"),
               "--split", "dev", "--data-dir", str(raw), "--repo-dir", str(repos),
               "--cache-dir", str(tmp_path / "cache"), "--output-dir", str(output)]
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["split"] == "dev" and manifest["retained"] == 3
    records = [json.loads(line) for line in (output / "instances.jsonl").read_text().splitlines()]
    assert len(records) == 3
    assert records[-1]["gold_files"] == []
    assert records[1]["gold_files"] == ["src/file35.py"]
