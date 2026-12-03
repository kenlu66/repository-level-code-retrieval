"""Selected evidence export, checkpoint exclusion, and source preservation."""

import copy
import json
import runpy
from pathlib import Path

import pytest


export_bundle = runpy.run_path(str(Path(__file__).parents[1] / "scripts/export_codebert_results.py"))["export_bundle"]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def evidence(tmp_path):
    drive = tmp_path / "drive"
    reports = drive / "reports/sampling_final"
    metrics = {"recall_at_5": 0.7, "reciprocal_rank": 0.65}
    config = {"updates": 4, "epochs": 2, "seed": 42}
    selected = {}
    for condition in ("hard_dynamic", "random"):
        name = condition + "_completed"
        run = drive / "runs" / name
        report = {"train_config": config, "optimizer_updates": 4, "best_update": 2,
                  "best_dev_metrics": metrics, "provenance": {"dev_instances_sha256": "dev"}}
        write_json(run / "report.json", report)
        (run / "training.jsonl").write_text('{"update":4}\n')
        (run / "environment.txt").write_text("python==3.12\n")
        if condition.endswith("_dynamic"):
            (run / "epoch_sampling.jsonl").write_text('{"epoch":1}\n')
        # Unknown and large files must never be included by a recursive copy.
        (run / "best").mkdir()
        (run / "best/model.safetensors").write_bytes(b"not for export")
        (run / "unrelated.txt").write_text("not for export")
        selected[condition] = {"run_name": name, "metrics": metrics, "best_update": 2}
    summary = {"groups": {"abc123": {"protocol": {"config": config}, "runs": selected}}}
    write_json(reports / "results.json", summary)
    (reports / "results.csv").write_text("condition,recall_at_5\nrandom,0.7\n")
    (reports / "curves_abc123.png").write_bytes(b"png")
    write_json(drive / "runs/smoke_unselected/report.json", {"should_not_be_read": True})
    evaluation = drive / "runs/hard_dynamic_completed_dev_eval"
    write_json(evaluation / "metrics.json", {
        "split": "dev", "instances_sha256": "dev", "metrics": metrics,
        "checkpoint": "/content/drive/MyDrive/codebert/runs/hard_dynamic_completed/best"})
    (evaluation / "predictions.jsonl").write_text('{"issue":"one"}\n')
    notebook = tmp_path / "executed.ipynb"
    write_json(notebook, {"cells": [], "nbformat": 4})
    return drive, reports, tmp_path / "export", notebook


def test_export_preserves_sources_and_excludes_weights(evidence):
    drive, reports, output, notebook = evidence
    before = {str(p): p.read_bytes() for p in drive.rglob("*") if p.is_file()}
    manifest = export_bundle(drive, reports, output, notebook=notebook)
    assert before == {str(p): p.read_bytes() for p in drive.rglob("*") if p.is_file()}
    paths = set(manifest["files_sha256"])
    assert "runs/hard_dynamic_completed/epoch_sampling.jsonl" in paths
    assert "runs/hard_dynamic_completed_dev_eval/predictions.jsonl" in paths
    assert "notebooks/colab_dynamic_pool_uniform_executed.ipynb" in paths
    assert not any("smoke" in p or "model.safetensors" in p or "unrelated" in p for p in paths)
    assert (output / "export_manifest.json").is_file()


def test_missing_independent_eval_is_explicit_not_fabricated(evidence):
    drive, reports, output, _ = evidence
    manifest = export_bundle(drive, reports, output)
    selected = {row["condition"]: row for row in manifest["runs"]}
    assert selected["random"]["evaluations"] == []
    assert len(selected["hard_dynamic"]["evaluations"]) == 1
    assert "not held-out Test results" in (output / "README.md").read_text()


def test_existing_destination_is_never_overwritten(evidence):
    drive, reports, output, _ = evidence
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("original")
    with pytest.raises(FileExistsError):
        export_bundle(drive, reports, output)
    assert marker.read_text() == "original"


def test_changed_training_report_aborts_transaction(evidence):
    drive, reports, output, _ = evidence
    path = drive / "runs/random_completed/report.json"
    report = json.loads(path.read_text())
    report["optimizer_updates"] = 3
    write_json(path, report)
    with pytest.raises(ValueError, match="Training report differs"):
        export_bundle(drive, reports, output)
    assert not output.exists()
    assert not list(output.parent.glob(".results-export-*"))


def test_evaluation_from_another_checkpoint_is_rejected(evidence):
    drive, reports, output, _ = evidence
    path = drive / "runs/hard_dynamic_completed_dev_eval/metrics.json"
    metrics = json.loads(path.read_text())
    metrics["checkpoint"] = "/runs/other/best"
    write_json(path, metrics)
    with pytest.raises(ValueError, match="Independent evaluation does not match"):
        export_bundle(drive, reports, output)
    assert not output.exists()


def test_unsafe_selected_run_is_rejected(evidence):
    drive, reports, output, _ = evidence
    summary = copy.deepcopy(json.loads((reports / "results.json").read_text()))
    summary["groups"]["abc123"]["runs"]["random"]["run_name"] = "../../elsewhere"
    write_json(reports / "results.json", summary)
    with pytest.raises(ValueError, match="Unsafe"):
        export_bundle(drive, reports, output)
    assert not output.exists()
