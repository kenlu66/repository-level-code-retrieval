"""Copy selected experiment evidence from Drive into a portable results folder.

Uses only the standard library. Never reads checkpoints, training datasets, or
unselected runs, and never changes the source files or an existing destination.
"""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def same_metrics(actual, expected):
    return bool(expected) and all(
        key in actual and math.isfinite(actual[key])
        and abs(actual[key] - value) < 1e-8
        for key, value in expected.items()
    )


def export_bundle(drive_root, report_dir, output, *, notebook=None):
    drive_root, report_dir, output = map(Path, (drive_root, report_dir, output))
    report_relative = report_dir.resolve().relative_to((drive_root / "reports").resolve())
    summary = read_json(report_dir / "results.json")
    if not summary.get("groups"):
        raise ValueError("The selected summary contains no completed runs")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new results directory: {output}")
    if output.resolve().is_relative_to(drive_root.resolve()):
        raise ValueError("Export outside the source Drive folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    selections = []
    with tempfile.TemporaryDirectory(prefix=".results-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()

        def copy(source, relative, *, required=True):
            if not source.is_file():
                if required:
                    raise FileNotFoundError(source)
                return
            target = staging / relative
            if target.exists():
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha256(source) != sha256(target):
                raise ValueError(f"Source changed while copying: {source}")

        report_target = Path("reports") / report_relative
        for name in ("results.json", "results.csv"):
            copy(report_dir / name, report_target / name)
        for protocol, group in summary["groups"].items():
            if not protocol or any(c not in "0123456789abcdef" for c in protocol):
                raise ValueError("Invalid protocol identifier")
            for extension in ("png", "pdf"):
                name = f"curves_{protocol}.{extension}"
                copy(report_dir / name, report_target / name, required=False)
            for condition, row in group["runs"].items():
                name = row["run_name"]
                if not name or Path(name).name != name or name in (".", "..") or name.startswith("smoke_"):
                    raise ValueError("Unsafe or non-formal run name in summary")
                source = drive_root / "runs" / name
                report = read_json(source / "report.json")
                if (report["optimizer_updates"] != report["train_config"]["updates"]
                        or report["train_config"] != group["protocol"]["config"]
                        or report["best_update"] != row["best_update"]
                        or not same_metrics(report["best_dev_metrics"], row["metrics"])):
                    raise ValueError(f"Training report differs from the selected summary: {name}")
                for filename in ("report.json", "training.jsonl"):
                    copy(source / filename, Path("runs") / name / filename)
                copy(source / "environment.txt", Path("runs") / name / "environment.txt", required=False)
                copy(source / "epoch_sampling.jsonl", Path("runs") / name / "epoch_sampling.jsonl",
                     required=condition.endswith("_dynamic"))
                selection = {"protocol": protocol, "condition": condition, "run_name": name,
                             "checkpoint_on_drive": f"runs/{name}/best/", "evaluations": []}
                for evaluation in sorted((drive_root / "runs").glob(name + "_dev_eval*")):
                    if not (evaluation / "metrics.json").is_file() or not (evaluation / "predictions.jsonl").is_file():
                        continue
                    metrics = read_json(evaluation / "metrics.json")
                    if (metrics.get("split") != "dev"
                            or metrics.get("instances_sha256") != report["provenance"]["dev_instances_sha256"]
                            or Path(metrics.get("checkpoint", "")).parent.name != name
                            or not same_metrics(metrics.get("metrics", {}), row["metrics"])):
                        raise ValueError(f"Independent evaluation does not match its training run: {evaluation.name}")
                    for filename in ("metrics.json", "predictions.jsonl"):
                        copy(evaluation / filename, Path("runs") / evaluation.name / filename)
                    selection["evaluations"].append(evaluation.name)
                    log = evaluation.with_name(evaluation.name + "_console.log")
                    copy(log, Path("console") / log.name, required=False)
                log = source.with_name(name + "_console.log")
                copy(log, Path("console") / log.name, required=False)
                selections.append(selection)
        log = report_dir.with_name(report_dir.name + "_console.log")
        copy(log, Path("console") / log.name, required=False)
        if notebook:
            notebook = Path(notebook)
            read_json(notebook)
            copy(notebook, Path("notebooks/colab_dynamic_pool_uniform_executed.ipynb"))

        lines = ["# Pool Uniform Experiment Results", "",
                 "This folder preserves the runs selected by the original Colab summary. "
                 "It does not select new runs or rerank repeated experiments by score.", "",
                 f"Source summary on Drive: `reports/{report_relative}/results.json`.", "",
                 "| Protocol | Condition | R@5 | MRR | Best update | Independent Dev evaluations |",
                 "|---|---|---:|---:|---:|---:|"]
        for selected in selections:
            row = summary["groups"][selected["protocol"]]["runs"][selected["condition"]]
            lines.append(f"| {selected['protocol']} | {selected['condition']} | "
                         f"{row['metrics']['recall_at_5']:.4f} | {row['metrics']['reciprocal_rank']:.4f} | "
                         f"{row['best_update']} | {len(selected['evaluations'])} |")
        lines.extend(["", "## Evidence and Reuse", "",
                      "- All table metrics come from the selected training checkpoint on Dev. "
                      "An evaluation count of zero means independent reloading has not been archived; "
                      "it does not mean training or training-time Dev evaluation is missing.",
                      "- `runs/` contains training reports, learning curves, available environment captures, "
                      "dynamic epoch audits, and matching independent predictions.",
                      "- Model weights remain at the relative Drive locations in `export_manifest.json`. "
                      "No checkpoints, datasets, smoke tests, failed runs, or model-download logs are copied.",
                      "- Original source paths inside reports are retained as provenance. "
                      "They are not rewritten to pretend that Colab paths exist on another machine.",
                      "- The executed notebook is an archival record and may contain enabled training switches. "
                      "Use the clean notebook at the project root for new experiments.",
                      "- Compare matching protocols and seeds. These are Dev results, not held-out Test results.", ""])
        (staging / "README.md").write_text("\n".join(lines), encoding="utf-8")
        manifest = {"format": "codebert_results_export_v1", "source_report": str(report_relative),
                    "source_results_sha256": sha256(report_dir / "results.json"), "runs": selections,
                    "files_sha256": {str(path.relative_to(staging)): sha256(path)
                                     for path in sorted(staging.rglob("*")) if path.is_file()}}
        (staging / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    manifest = export_bundle(args.drive_root, args.report_dir, args.output_dir, notebook=args.notebook)
    print(json.dumps({"output_dir": str(args.output_dir), "selected_runs": len(manifest["runs"]),
                      "files": len(manifest["files_sha256"]) + 1}, indent=2))


if __name__ == "__main__":
    main()
