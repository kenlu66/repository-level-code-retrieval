"""Matched results, missing evidence, and headless plot export regression tests."""

import copy
import json
import os
from pathlib import Path

import pytest

from experiments.codebert.reporting import collect_results, export_results
from experiments.codebert.resampling import digest_file


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    audit = {
        "output_sha256": {"train/random.jsonl": "random", "train/hard.jsonl": "hard-new",
                          "train/mixed.jsonl": "mixed-new", "baseline/train/hard.jsonl": "hard-old",
                          "baseline/train/mixed.jsonl": "mixed-old", "dev/instances.jsonl": "dev"},
        "dev": {"evaluated": 223, "bm25_metrics": {key: 0.6 for key in (
            "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_30", "reciprocal_rank", "all_gold_at_5")}},
    }
    (root / "resampling_report.json").write_text(json.dumps(audit))
    schedule = {"strategies": {"hard": [{"epoch": 1, "sha256": "hard-new"}, {"epoch": 2, "sha256": "epoch2"}]}}
    (root / "epoch_schedule.json").write_text(json.dumps(schedule))
    return root


def report_fixture(score=0.7, *, dynamic=False, seed=42):
    return {
        "train_config": {"updates": 4, "epochs": 2, "seed": seed, "learning_rate": 2e-5,
                         "precision": "fp32", "objective": "pairwise", "eval_every": 2},
        "provenance": {"strategy": "hard", "sampling_config": {
            "hard_selection": "dynamic_pool_uniform_v1" if dynamic else "pool_uniform_v1"},
            "train_pairs_sha256": "hard-new", "dev_instances_sha256": "dev", "train_instance_ids": ["a", "b"]},
        "input_encoding": {"truncation": "query_aware", "max_length": 512},
        "training_pairs": 8, "optimizer_updates_per_epoch": 2, "optimizer_updates": 4, "best_update": 2,
        "best_dev_metrics": {key: score for key in (
            "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_30", "reciprocal_rank", "all_gold_at_5")},
    }


def write_run(root, name, report, mtime=100):
    directory = root / name
    directory.mkdir(parents=True)
    path = directory / "report.json"
    path.write_text(json.dumps(report))
    os.utime(path, (mtime, mtime))
    rows = [{"update": i, "loss": 1 / i, **({"dev_metrics": report["best_dev_metrics"]} if i % 2 == 0 else {})}
            for i in range(1, 5)]
    (directory / "training.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_latest_complete_rerun_not_best_score(tmp_path, data_root):
    runs = tmp_path / "runs"
    write_run(runs, "old", report_fixture(0.9), 100)
    write_run(runs, "new", report_fixture(0.7), 200)
    summary = collect_results(runs, data_root)
    selected = next(iter(summary["groups"].values()))["runs"]["hard_uniform"]
    assert selected["run_name"] == "new"
    assert selected["metrics"]["recall_at_5"] == 0.7


def test_dynamic_and_static_are_comparable_with_verified_schedule(tmp_path, data_root):
    runs = tmp_path / "runs"
    write_run(runs, "static", report_fixture(0.65))
    dynamic = report_fixture(0.7, dynamic=True)
    dynamic["provenance"]["epoch_schedule_sha256"] = digest_file(data_root / "epoch_schedule.json")
    dynamic["sampling_epochs"] = [{"epoch": 1, "sha256": "hard-new"}, {"epoch": 2, "sha256": "epoch2"}]
    write_run(runs, "dynamic", dynamic)
    summary = collect_results(runs, data_root)
    group = next(iter(summary["groups"].values()))
    assert set(group["runs"]) == {"hard_uniform", "hard_dynamic"}
    assert group["comparisons"][0]["recall_at_5_delta_pp"] == pytest.approx(5)
    assert len(summary["groups"]) == 1


def test_mismatched_missing_or_partial_evidence_is_excluded(tmp_path, data_root):
    runs = tmp_path / "runs"
    partial = report_fixture(); partial["optimizer_updates"] = 3
    wrong = report_fixture(); wrong["provenance"]["dev_instances_sha256"] = "other"
    unaudited = report_fixture(dynamic=True)
    write_run(runs, "partial", partial)
    write_run(runs, "wrong", wrong)
    write_run(runs, "unaudited", unaudited)
    write_run(runs, "smoke_hidden", report_fixture())
    summary = collect_results(runs, data_root)
    assert not summary["groups"] and len(summary["excluded"]) == 3


def test_model_seeds_stay_in_separate_protocols(tmp_path, data_root):
    runs = tmp_path / "runs"
    write_run(runs, "seed42", report_fixture(seed=42))
    write_run(runs, "seed43", report_fixture(seed=43))
    assert len(collect_results(runs, data_root)["groups"]) == 2


def test_colab_backend_does_not_break_plot_export(tmp_path, data_root, monkeypatch):
    pytest.importorskip("matplotlib")
    runs = tmp_path / "runs"
    write_run(runs, "static", report_fixture())
    monkeypatch.setenv("MPLBACKEND", "module://missing_notebook_backend")
    output = tmp_path / "export"
    summary = export_results(runs, data_root, output)
    assert (output / "results.csv").is_file() and (output / "results.json").is_file()
    key = next(iter(summary["groups"]))
    assert (output / f"curves_{key}.png").read_bytes().startswith(b"\x89PNG")
    assert (output / f"curves_{key}.pdf").read_bytes().startswith(b"%PDF")
