"""Fixed Test cohorts, metric integrity, checkpoint locks, and interrupted inference."""

import copy
import json
import subprocess
from pathlib import Path

import pytest

from experiments.codebert.test_protocol import (METHODS, checkpoint_hashes, lock_checkpoints,
                                                prepare_protocol, read_json, write_json)
from experiments.codebert.test_reporting import mean_metrics, summarize_test, validate_evaluation
from experiments.codebert.test_suite import run_suite
from utility.evaluation import evaluate_ranking


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


@pytest.fixture
def experiment(tmp_path):
    test = tmp_path / "test"
    test.mkdir()
    rows = []
    for index, gold in enumerate((["f0.py", "f1.py"], ["f30.py"], ["f3.py"], [])):
        rows.append({"instance_id": f"test-{index}", "repo": "project/one" if index < 2 else "project/two",
                     "base_commit": "before-fix", "query": "example issue", "gold_files": gold,
                     "candidate_count": 31,
                     "summaries": [{"path": f"f{i}.py", "text": f"def example_{i}(): pass", "parse_status": "ok"} for i in range(31)],
                     "bm25_ranking": [{"path": f"f{i}.py", "rank": i + 1, "score": 30.0 - i} for i in range(30)]})
    (test / "instances.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    put_json(test / "manifest.json", {"split": "test", "retained": 4, "available": 4,
                                      "failed": 0, "summary_policy": "ast-v1",
                                      "selected_ids": [row["instance_id"] for row in rows]})
    config = {"seed": 42, "epochs": 2, "updates": 4, "objective": "pairwise"}
    encoding = {"truncation": "query_aware", "max_length": 512, "special_tokens": 4}
    runs = tmp_path / "runs"
    directories = {}
    for method in METHODS:
        directory = runs / (method + "_static")
        directories[method] = directory
        provenance = {"strategy": method, "sampling_config": {"hard_selection": "pool_uniform_v1",
                      "per_epoch_resampling": False, "arm_hard_selection": {"random": "original", "hard": "pool_uniform_v1", "mixed": "pool_uniform_v1"}},
                      "train_instance_ids": ["train-1"], "dev_instance_ids": ["dev-1"],
                      "dev_instances_sha256": "shared-dev", "train_pairs_sha256": method + "-pairs",
                      "summary_policy": "ast-v1", "neural_weight": 1.0}
        report = {"train_config": config, "optimizer_updates": 4, "best_update": 2,
                  "optimizer_updates_per_epoch": 2, "training_pairs": 8,
                  "input_encoding": encoding, "provenance": provenance}
        put_json(directory / "report.json", report)
        checkpoint = directory / "best"
        put_json(checkpoint / "reranker.json", {"model_id": "offline-fixture", "revision": "fixed",
                 "dropout": 0.1, "input_encoding": encoding,
                 "metadata": {"train_config": config, "update": 2, "provenance": provenance}})
        put_json(checkpoint / "encoder/config.json", {"hidden_size": 16})
        put_json(checkpoint / "tokenizer/tokenizer_config.json", {})
        (checkpoint / "encoder/model.safetensors").write_bytes(method.encode())
        (checkpoint / "head.safetensors").write_bytes(b"head")
    plan = prepare_protocol(test, directories)
    path = tmp_path / "test_protocol.json"
    write_json(path, plan)
    return {"root": tmp_path, "test": test, "rows": rows, "runs": runs,
            "directories": directories, "plan": plan, "plan_path": path}


def write_evaluation(directory, method, locked, rows):
    directory.mkdir(parents=True, exist_ok=True)
    predictions = []
    for source in rows:
        ranking = copy.deepcopy(source["bm25_ranking"])
        if method == "random":
            ranking.reverse()
        elif method == "mixed":
            ranking.sort(key=lambda row: row["path"] not in source["gold_files"])
        neural = [{"path": row["path"], "rank": index, "neural_score": 31.0 - index,
                   "bm25_rank": row["rank"], "bm25_score": row["score"]}
                  for index, row in enumerate(ranking, start=1)]
        gold = source["gold_files"]
        predictions.append({"instance_id": source["instance_id"], "repo": source["repo"],
                            "base_commit": source["base_commit"], "candidate_count": source["candidate_count"],
                            "gold_files": gold, "ranking": neural,
                            "evaluation_status": "evaluated" if gold else "excluded_no_eligible_gold",
                            "metrics": evaluate_ranking([row["path"] for row in ranking], gold).to_dict() if gold else None,
                            "baseline_metrics": evaluate_ranking([row["path"] for row in source["bm25_ranking"]], gold).to_dict() if gold else None})
    metrics = {"split": "test", "instances_sha256": locked["test"]["instances_sha256"],
               "input_encoding": locked["training"]["input_encoding"], "neural_weight": 1.0,
               "checkpoint_files_sha256": locked["methods"][method]["checkpoint_files_sha256"],
               "metrics": mean_metrics([row["metrics"] for row in predictions if row["metrics"] is not None]),
               "baseline_metrics": mean_metrics([row["baseline_metrics"] for row in predictions if row["metrics"] is not None]),
               "total_instances": 4, "evaluated_instances": 3, "excluded_no_eligible_gold": 1}
    write_json(directory / "metrics.json", metrics)
    (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in predictions))


def completed_suite(experiment):
    suite = experiment["root"] / "suite"
    suite.mkdir()
    locked = lock_checkpoints(experiment["plan"], experiment["runs"])
    write_json(suite / "protocol.json", locked)
    selection = {method: "evaluations/" + method for method in METHODS}
    write_json(suite / "evaluation_selection.json", selection)
    for method in METHODS:
        write_evaluation(suite / selection[method], method, locked, experiment["rows"])
    return suite, locked


def test_prepare_locks_static_training_and_full_test_cohort(experiment):
    plan = experiment["plan"]
    assert plan["test"]["total_instances"] == 4
    assert plan["test"]["evaluated_instances"] == 3
    assert plan["test"]["excluded_no_eligible_gold"] == 1
    assert set(plan["methods"]) == set(METHODS)


@pytest.mark.parametrize("change", ["dynamic", "training_budget", "leakage"])
def test_preparation_rejects_invalid_controls(experiment, change):
    path = experiment["directories"]["hard"] / "report.json"
    report = read_json(path)
    if change == "dynamic":
        report["provenance"]["sampling_config"]["per_epoch_resampling"] = True
    elif change == "training_budget":
        report["train_config"]["seed"] = 7
    else:
        for directory in experiment["directories"].values():
            other = read_json(directory / "report.json")
            other["provenance"]["dev_instance_ids"] = ["test-1"]
            write_json(directory / "report.json", other)
        report["provenance"]["dev_instance_ids"] = ["test-1"]
    write_json(path, report)
    with pytest.raises(ValueError):
        prepare_protocol(experiment["test"], experiment["directories"])


def test_lock_verifies_selected_checkpoint_and_records_tensors(experiment):
    locked = lock_checkpoints(experiment["plan"], experiment["runs"])
    assert "encoder/model.safetensors" in locked["methods"]["hard"]["checkpoint_files_sha256"]
    path = experiment["directories"]["hard"] / "best/reranker.json"
    metadata = read_json(path)
    metadata["metadata"]["update"] = 4
    write_json(path, metadata)
    with pytest.raises(ValueError, match="locked Dev-selected"):
        lock_checkpoints(experiment["plan"], experiment["runs"])


def test_test_summary_recomputes_macro_and_preserves_retrieval_misses(experiment):
    suite, locked = completed_suite(experiment)
    output = experiment["root"] / "summary"
    result = summarize_test(suite, output, plots=False)
    assert [row["method"] for row in result["main_table"]] == ["bm25", "random", "hard", "mixed"]
    assert result["coverage"]["evaluated_instances"] == 3
    assert all(row["recall_at_30"] == pytest.approx(2 / 3) for row in result["main_table"])
    assert result["hypotheses"]["H1"]["statistical_significance"] == "not_assessed"
    assert len(result["per_repository"]) == 8
    assert len((output / "per_issue_metrics.csv").read_text().splitlines()) == 4
    assert (output / "main_table.csv").is_file()
    assert (output / "hypothesis_differences.csv").is_file()


@pytest.mark.parametrize("change", ["aggregate", "per_issue", "gold", "bm25", "checkpoint", "coverage", "source_snapshot"])
def test_summary_rejects_tampered_evidence(experiment, change):
    suite, locked = completed_suite(experiment)
    directory = suite / "evaluations/hard"
    metadata = read_json(directory / "metrics.json")
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    if change == "aggregate": metadata["metrics"]["recall_at_5"] = 0.123
    elif change == "checkpoint": metadata["checkpoint_files_sha256"] = {}
    elif change == "coverage": metadata["evaluated_instances"] = 4
    elif change == "source_snapshot": metadata["evaluation_code_snapshot_sha256"] = "wrong-source"
    elif change == "per_issue": rows[0]["metrics"]["reciprocal_rank"] = 0.123
    elif change == "gold": rows[0]["gold_files"] = ["f20.py"]
    else: rows[0]["ranking"][0]["bm25_score"] += 1
    write_json(directory / "metrics.json", metadata)
    (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = experiment["root"] / "summary"
    with pytest.raises(ValueError): summarize_test(suite, output, plots=False)
    assert not output.exists()


def test_summary_requires_all_three_evaluations(experiment):
    suite, _ = completed_suite(experiment)
    write_json(suite / "evaluation_selection.json", {"random": "evaluations/random"})
    with pytest.raises(ValueError, match="All three"):
        summarize_test(suite, experiment["root"] / "summary", plots=False)


def test_inference_restart_reuses_completed_models_and_preserves_partial_outputs(experiment, monkeypatch):
    from experiments.codebert import test_suite
    output = experiment["root"] / "suite"
    calls = []
    fail = [True]

    def fake_inference(command, check):
        target = Path(command[command.index("--output-dir") + 1])
        method = target.name.split("_retry_")[0]
        checkpoint = Path(command[command.index("--checkpoint") + 1])
        locked = read_json(output / "protocol.json")
        assert checkpoint_hashes(checkpoint) == locked["methods"][method]["checkpoint_files_sha256"]
        assert experiment["runs"] not in checkpoint.parents
        calls.append(method)
        if method == "hard" and fail[0]:
            fail[0] = False
            target.mkdir(parents=True)
            (target / "partial.txt").write_text("preserve")
            raise subprocess.CalledProcessError(1, command)
        write_evaluation(target, method, locked, experiment["rows"])

    monkeypatch.setattr(test_suite.subprocess, "run", fake_inference)
    arguments = (experiment["plan_path"], experiment["test"] / "instances.jsonl",
                 experiment["runs"], output, experiment["root"] / "work")
    with pytest.raises(subprocess.CalledProcessError): run_suite(*arguments, device="cpu")
    selection = run_suite(*arguments, device="cpu")
    assert calls == ["random", "hard", "hard", "mixed"]
    assert "_retry_" in selection["hard"]
    assert (output / "evaluations/hard/partial.txt").read_text() == "preserve"
    assert not list((experiment["root"] / "work").iterdir())
    run_suite(*arguments, device="cpu")
    assert calls == ["random", "hard", "hard", "mixed"]


def test_headless_figures_use_real_summary_values(experiment, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLBACKEND", "module://missing_colab_backend")
    suite, _ = completed_suite(experiment)
    output = experiment["root"] / "figures"
    summarize_test(suite, output)
    assert (output / "test_main_comparison.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "test_repository_differences.pdf").read_bytes().startswith(b"%PDF")


def test_full_test_suite_and_summary_with_offline_tiny_roberta(experiment):
    """Real checkpoint reload and three subprocesses, using only synthetic Test issues."""
    pytest.importorskip("torch")
    from test_codebert_neural import model as tiny_model_fixture
    from experiments.codebert.summary import summarize_file

    assets = experiment["root"] / "tiny-assets"
    assets.mkdir()
    model = tiny_model_fixture.__wrapped__(assets)
    rows = experiment["rows"]
    from dataclasses import asdict
    for row in rows:
        row["summaries"] = [asdict(summarize_file(item["path"], item["text"])) for item in row["summaries"]]
    (experiment["test"] / "instances.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for directory in experiment["directories"].values():
        report = read_json(directory / "report.json")
        report["input_encoding"] = model.input_settings()
        write_json(directory / "report.json", report)
        model.save_checkpoint(directory / "best", metadata={
            "train_config": report["train_config"], "update": report["best_update"],
            "provenance": report["provenance"]})
    plan = prepare_protocol(experiment["test"], experiment["directories"])
    write_json(experiment["plan_path"], plan)
    output = experiment["root"] / "real-inference-suite"
    selection = run_suite(experiment["plan_path"], experiment["test"] / "instances.jsonl",
                          experiment["runs"], output, experiment["root"] / "work",
                          device="cpu", progress_every=2)
    assert set(selection) == set(METHODS)
    result = summarize_test(output, experiment["root"] / "real-summary", plots=False)
    assert result["coverage"]["evaluated_instances"] == 3
    assert all(row["recall_at_30"] == pytest.approx(2 / 3) for row in result["main_table"])
    assert read_json(output / selection["hard"] / "metrics.json")["runtime"]["device"] == "cpu"
