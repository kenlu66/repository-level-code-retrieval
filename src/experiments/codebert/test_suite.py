"""Continuous, restartable inference of the three predeclared Test models."""

import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .test_protocol import (FORMAT, METHODS, checkpoint_hashes, digest, lock_checkpoints,
                            read_json, validate_checkpoint, write_json)
from .test_reporting import validate_evaluation


def event(name, **values):
    print(json.dumps({"event": name, **values}), flush=True)


def save_selection(path, value):
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def run_suite(plan_path, instances, runs_root, output, work_dir, *, device="cuda", batch_size=2,
              progress_every=10):
    plan_path, instances, runs_root, output, work_dir = map(Path, (plan_path, instances, runs_root, output, work_dir))
    plan = read_json(plan_path)
    if plan.get("format") != FORMAT or set(plan["methods"]) != set(METHODS):
        raise ValueError("An explicit three-arm static Test protocol is required")
    if device not in ("cpu", "cuda") or batch_size <= 0 or progress_every <= 0:
        raise ValueError("Invalid inference device, batch size, or progress interval")
    if (digest(instances) != plan["test"]["instances_sha256"]
            or digest(instances.with_name("manifest.json")) != plan["test"]["manifest_sha256"]):
        raise ValueError("Test data differs from the predeclared protocol")
    event("protocol_verification", phase="Hashing and locking all three checkpoints before inference")
    locked = lock_checkpoints(plan, runs_root)
    locked["plan_sha256"] = digest(plan_path)
    source_snapshot = Path(__file__).resolve().parents[3] / "CODE_SNAPSHOT.json"
    locked["evaluation_code_snapshot_sha256"] = digest(source_snapshot) if source_snapshot.is_file() else None
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != locked:
            raise ValueError("Existing Test suite uses different models or data; use a new output directory")
    else:
        if (output / "evaluation_selection.json").exists():
            raise ValueError("Evaluation selection exists without its frozen protocol")
        output.mkdir(parents=True, exist_ok=True)
        with protocol_path.open("x", encoding="utf-8") as stream:
            json.dump(locked, stream, indent=2)
            stream.write("\n")
    work_dir.mkdir(parents=True, exist_ok=True)
    distributions = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions())
    environment = output / "environment.txt"
    if not environment.exists():
        environment.write_text("\n".join(distributions) + "\n", encoding="utf-8")
    selection_path = output / "evaluation_selection.json"
    selection = read_json(selection_path) if selection_path.is_file() else {}
    script = Path(__file__).resolve().parents[3] / "scripts/evaluate_codebert.py"
    for method in METHODS:
        if method in selection:
            relative = Path(selection[method])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe evaluation selection")
            validate_evaluation(output / relative, method, locked)
            event("evaluation_reused", method=method, directory=str(relative))
            continue
        relative = Path("evaluations") / method
        destination = output / relative
        # A complete result written just before a disconnect is reused as-is.
        complete = [path for path in [destination, *sorted((output / "evaluations").glob(method + "_retry_*"))]
                    if (path / "metrics.json").is_file() and (path / "predictions.jsonl").is_file()]
        if complete:
            destination = complete[0]
            relative = destination.relative_to(output)
            validate_evaluation(destination, method, locked)
            selection[method] = str(relative)
            save_selection(selection_path, selection)
            event("evaluation_reused", method=method, directory=str(relative))
            continue
        if destination.exists():
            relative = Path("evaluations") / (method + "_retry_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
            destination = output / relative
        event("method_started", method=method, phase="Copying the locked checkpoint to temporary local storage")
        source_checkpoint = runs_root / locked["methods"][method]["run_name"] / "best"
        with tempfile.TemporaryDirectory(prefix=method + "_", dir=work_dir) as temporary:
            local_checkpoint = Path(temporary) / "best"
            shutil.copytree(source_checkpoint, local_checkpoint)
            if checkpoint_hashes(local_checkpoint) != locked["methods"][method]["checkpoint_files_sha256"]:
                raise ValueError("Checkpoint changed during local staging")
            validate_checkpoint(locked, method, local_checkpoint)
            event("method_started", method=method, phase="Test inference", output_dir=str(destination))
            subprocess.run([sys.executable, "-u", str(script), "--checkpoint", str(local_checkpoint),
                            "--instances", str(instances), "--split", "test", "--output-dir", str(destination),
                            "--device", device, "--batch-size", str(batch_size),
                            "--progress-every", str(progress_every)], check=True)
        validate_evaluation(destination, method, locked)
        metrics_path = destination / "metrics.json"
        metrics = read_json(metrics_path)
        metrics["source_checkpoint"] = str(source_checkpoint)
        write_json(metrics_path, metrics)
        selection[method] = str(relative)
        save_selection(selection_path, selection)
        event("method_completed", method=method)
    event("suite_completed", output_dir=str(output), selected_methods=list(selection))
    return selection
