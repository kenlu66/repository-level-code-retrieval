"""Matched static/dynamic sampling comparisons and publication-ready curves."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path

from .dynamic_sampling import DYNAMIC_VERSION
from .resampling import digest_file

LABELS = {
    "hard_ranked": "Hard / ranked", "hard_uniform": "Hard / static pool-uniform",
    "hard_dynamic": "Hard / dynamic pool-uniform",
    "mixed_ranked": "Mixed / ranked", "mixed_uniform": "Mixed / static pool-uniform",
    "mixed_dynamic": "Mixed / dynamic pool-uniform", "random": "Random / static",
}
METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "recall_at_30", "reciprocal_rank", "all_gold_at_5")


def collect_results(runs_root, data_root):
    """Group by training protocol, verify dataset identities, omit smoke/partial runs.

    Keep the most recently modified completed report for each condition; do not
    cherry-pick reruns by score. All metrics come from one selected checkpoint.
    Hardware/software are retained per run rather than silently treated as equal.
    """
    data_root = Path(data_root)
    dataset = json.loads((data_root / "resampling_report.json").read_text())
    expected = dataset["output_sha256"]
    schedule_path = data_root / "epoch_schedule.json"
    schedule_hash = digest_file(schedule_path) if schedule_path.is_file() else None
    schedule = json.loads(schedule_path.read_text()) if schedule_hash else None
    groups, excluded = {}, []
    for path in sorted(Path(runs_root).glob("*/report.json")):
        if path.parent.name.startswith("smoke_"):
            continue
        try:
            result = json.loads(path.read_text())
            config, provenance = result["train_config"], result["provenance"]
            strategy = provenance["strategy"]
            policy = provenance.get("sampling_config", {"hard_selection": "ranked"})
            selection = policy.get("arm_hard_selection", {}).get(strategy, policy.get("hard_selection", "ranked"))
            if strategy == "random":
                condition, member = "random", "train/random.jsonl"
            elif strategy in ("hard", "mixed") and selection in ("ranked", "pool_uniform_v1", DYNAMIC_VERSION):
                suffix = {"ranked": "ranked", "pool_uniform_v1": "uniform", DYNAMIC_VERSION: "dynamic"}[selection]
                condition = f"{strategy}_{suffix}"
                member = ("baseline/train/" if suffix == "ranked" else "train/") + strategy + ".jsonl"
                if suffix == "dynamic":
                    if not schedule_hash or provenance.get("epoch_schedule_sha256") != schedule_hash:
                        raise ValueError("Dynamic schedule hash differs or schedule is unavailable")
                    if len(result.get("sampling_epochs", [])) != config["epochs"]:
                        raise ValueError("Incomplete epoch sampling audit")
                    recorded = [(row["epoch"], row["sha256"]) for row in result["sampling_epochs"]]
                    prepared = [(row["epoch"], row["sha256"])
                                for row in schedule["strategies"][strategy][:config["epochs"]]]
                    if recorded != prepared:
                        raise ValueError("Consumed epochs differ from the prepared schedule")
            else:
                raise ValueError("Unknown sampling policy")
            if provenance["train_pairs_sha256"] != expected[member]:
                raise ValueError("Training data differs from the reference dataset")
            if provenance["dev_instances_sha256"] != expected["dev/instances.jsonl"]:
                raise ValueError("Development data differs from the reference dataset")
            if result["optimizer_updates"] != config["updates"]:
                raise ValueError("Incomplete optimizer update budget")
            if not 1 <= result["best_update"] <= result["optimizer_updates"]:
                raise ValueError("Invalid selected checkpoint step")
            metrics = result["best_dev_metrics"]
            if any(not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 1 for key in METRICS):
                raise ValueError("Invalid selected checkpoint metrics")
            protocol = {
                "config": config, "input": result["input_encoding"], "training_pairs": result["training_pairs"],
                "per_epoch": result["optimizer_updates_per_epoch"], "dev_hash": provenance["dev_instances_sha256"],
                "train_ids": sorted(provenance["train_instance_ids"]), "neural_weight": provenance.get("neural_weight", 1.0),
            }
            key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:12]
            group = groups.setdefault(key, {"protocol": protocol, "runs": {}})
            row = {
                "condition": condition, "run_name": path.parent.name, "path": str(path.parent),
                "best_update": result["best_update"], "best_epoch": result["best_update"] / protocol["per_epoch"],
                "metrics": metrics, "mtime": path.stat().st_mtime,
                "environment": {key: provenance.get(key) for key in ("gpu", "device", "python", "torch", "transformers")},
            }
            previous = group["runs"].get(condition)
            if previous is None or (row["mtime"], row["run_name"]) > (previous["mtime"], previous["run_name"]):
                group["runs"][condition] = row
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as error:
            excluded.append({"path": str(path), "reason": str(error)})
    comparisons = (("hard_uniform", "hard_ranked"), ("mixed_uniform", "mixed_ranked"),
                   ("hard_dynamic", "hard_uniform"), ("mixed_dynamic", "mixed_uniform"),
                   ("hard_uniform", "random"), ("mixed_uniform", "random"),
                   ("hard_dynamic", "random"), ("mixed_dynamic", "random"))
    for group in groups.values():
        group["comparisons"] = []
        for method, baseline in comparisons:
            if method in group["runs"] and baseline in group["runs"]:
                a, b = group["runs"][method]["metrics"], group["runs"][baseline]["metrics"]
                group["comparisons"].append({"method": method, "baseline": baseline,
                    "recall_at_5_delta_pp": 100 * (a["recall_at_5"] - b["recall_at_5"]),
                    "mrr_delta": a["reciprocal_rank"] - b["reciprocal_rank"]})
    return {"split": "dev", "evaluated_instances": dataset["dev"]["evaluated"],
            "bm25_metrics": dataset["dev"]["bm25_metrics"], "groups": groups, "excluded": excluded}


def plot_results(group, bm25, output, key):
    # Set the environment BEFORE importing Matplotlib: Colab's inline backend is
    # not installed in the isolated training environment.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for condition, label in LABELS.items():
        run = group["runs"].get(condition)
        if run is None:
            continue
        with (Path(run["path"]) / "training.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        per_epoch = group["protocol"]["per_epoch"]
        smooth, running = [], 0.0
        for i, row in enumerate(rows):
            running += row["loss"]
            if i >= 100:
                running -= rows[i - 100]["loss"]
            smooth.append(running / min(i + 1, 100))
        axes[0].plot([row["update"] / per_epoch for row in rows], smooth, label=label)
        evaluations = [row for row in rows if "dev_metrics" in row]
        for axis, metric in ((axes[1], "recall_at_5"), (axes[2], "reciprocal_rank")):
            line, = axis.plot([row["update"] / per_epoch for row in evaluations],
                              [row["dev_metrics"][metric] for row in evaluations], marker="o", label=label)
            axis.scatter(run["best_epoch"], run["metrics"][metric], marker="*", s=100,
                         color=line.get_color(), zorder=4)
    for axis, title in zip(axes, ("Training loss (100-update mean)", "Dev Recall@5", "Dev MRR")):
        axis.set(title=title, xlabel="Epoch")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Loss")
    for axis, metric in ((axes[1], "recall_at_5"), (axes[2], "reciprocal_rank")):
        axis.axhline(bm25[metric], linestyle="--", color="black", linewidth=1, label="BM25")
        axis.set_ylim(0, 1)
    axes[2].legend(fontsize=7)
    for extension in ("png", "pdf"):
        fig.savefig(Path(output) / f"curves_{key}.{extension}", dpi=180)
    plt.close(fig)


def export_results(runs_root, data_root, output, *, plots=True):
    summary = collect_results(runs_root, data_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fields = ("protocol", "condition", "run_name", "seed", "best_update", "best_epoch", *METRICS)
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, group in summary["groups"].items():
            for run in group["runs"].values():
                writer.writerow({"protocol": key, "condition": run["condition"], "run_name": run["run_name"],
                                 "seed": group["protocol"]["config"]["seed"], "best_update": run["best_update"],
                                 "best_epoch": run["best_epoch"], **run["metrics"]})
    (output / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if plots:
        for key, group in summary["groups"].items():
            plot_results(group, summary["bm25_metrics"], output, key)
    return summary
