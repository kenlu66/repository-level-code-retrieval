"""Validate fixed Test predictions and export the main table and H1/H2 evidence."""

import csv
import json
import math
import os
import tempfile
from pathlib import Path

from utility.evaluation import evaluate_ranking

from .test_protocol import FORMAT, METHODS, candidates_digest, digest, read_json, write_json

METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "recall_at_30", "reciprocal_rank", "all_gold_at_5")
LABELS = {"bm25": "BM25", "random": "Random", "hard": "Hard / static pool-uniform",
          "mixed": "Mixed / static pool-uniform"}


def close_metrics(actual, expected):
    return all(key in actual and isinstance(actual[key], (int, float)) and math.isfinite(actual[key])
               and abs(actual[key] - expected[key]) < 1e-8 for key in METRICS)


def mean_metrics(rows):
    if not rows:
        raise ValueError("No evaluable Test issues")
    return {key: sum(row[key] for row in rows) / len(rows) for key in METRICS}


def validate_evaluation(directory, method, protocol):
    directory = Path(directory)
    metadata = read_json(directory / "metrics.json")
    expected = protocol["methods"][method]
    if (metadata.get("split") != "test"
            or metadata.get("instances_sha256") != protocol["test"]["instances_sha256"]
            or metadata.get("input_encoding") != protocol["training"]["input_encoding"]
            or metadata.get("neural_weight") != protocol["training"]["neural_weight"]
            or metadata.get("evaluation_code_snapshot_sha256") != protocol.get("evaluation_code_snapshot_sha256")
            or metadata.get("checkpoint_files_sha256") != expected["checkpoint_files_sha256"]):
        raise ValueError(f"Evaluation is not the locked Test protocol: {method}")
    with (directory / "predictions.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    ids = [row["instance_id"] for row in records]
    if len(ids) != len(set(ids)) or len(records) != protocol["test"]["total_instances"]:
        raise ValueError("Missing or duplicate Test issues")
    if candidates_digest(records) != protocol["test"]["candidate_gold_sha256"]:
        raise ValueError("Test issue, gold, or BM25 candidates differ from the prepared snapshot")
    evaluated, baseline = [], []
    for row in records:
        ranking = row["ranking"]
        if [item["rank"] for item in ranking] != list(range(1, len(ranking) + 1)):
            raise ValueError("Non-contiguous neural ranks")
        if ([item["bm25_rank"] for item in sorted(ranking, key=lambda item: item["bm25_rank"])]
                != list(range(1, len(ranking) + 1))
                or len({item["path"] for item in ranking}) != len(ranking)
                or any(not math.isfinite(item["neural_score"]) for item in ranking)):
            raise ValueError("Invalid candidate permutation or neural scores")
        if not row["gold_files"]:
            if row["metrics"] is not None or row["baseline_metrics"] is not None or row["evaluation_status"] != "excluded_no_eligible_gold":
                raise ValueError("Inconsistent no-gold exclusion")
            continue
        if row["evaluation_status"] != "evaluated":
            raise ValueError("An eligible issue was silently excluded")
        actual = evaluate_ranking([item["path"] for item in ranking], row["gold_files"]).to_dict()
        original = evaluate_ranking([item["path"] for item in sorted(ranking, key=lambda item: item["bm25_rank"])],
                                    row["gold_files"]).to_dict()
        if not close_metrics(row["metrics"], actual) or not close_metrics(row["baseline_metrics"], original):
            raise ValueError("Recorded per-issue metrics differ from the file rankings")
        if actual["recall_at_30"] != original["recall_at_30"]:
            raise ValueError("Reranking changed the retrieval ceiling")
        evaluated.append(actual)
        baseline.append(original)
    expected_counts = {"total_instances": len(records), "evaluated_instances": len(evaluated),
                       "excluded_no_eligible_gold": len(records) - len(evaluated)}
    if any(metadata.get(key) != value or protocol["test"][key] != value for key, value in expected_counts.items()):
        raise ValueError("Test coverage differs from the locked protocol or predictions")
    if not close_metrics(metadata["metrics"], mean_metrics(evaluated)) or not close_metrics(metadata["baseline_metrics"], mean_metrics(baseline)):
        raise ValueError("Aggregate metrics differ from the issue-level macro average")
    return metadata, {row["instance_id"]: row for row in records}


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(result, output):
    # This must precede the first Matplotlib import in a Colab subprocess.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#6b7280", "#3274a1", "#e1812c", "#3a923a")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for axis, key, title in zip(axes, ("recall_at_5", "reciprocal_rank", "all_gold_at_5"),
                                ("Test Recall@5", "Test MRR", "Test All-Gold@5")):
        values = [row[key] for row in result["main_table"]]
        bars = axis.bar(["BM25", "Random", "Hard", "Mixed"], values, color=colors)
        axis.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=3, fontsize=8)
        axis.set(title=title, ylim=(0, 1.05))
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle(f"Fixed Test comparison (n={result['coverage']['evaluated_instances']}, seed={result['seed']})")
    for extension in ("png", "pdf"):
        fig.savefig(Path(output) / f"test_main_comparison.{extension}", dpi=180)
    plt.close(fig)
    repositories = sorted({row["repo"] for row in result["per_repository"]})
    indexed = {(row["repo"], row["method"]): row for row in result["per_repository"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, len(repositories) * 0.35)),
                             sharey=True, layout="constrained")
    for axis, a, b, title in ((axes[0], "hard", "random", "H1: Hard - Random"),
                             (axes[1], "mixed", "hard", "H2: Mixed - Hard")):
        values = [100 * (indexed[repo, a]["recall_at_5"] - indexed[repo, b]["recall_at_5"]) for repo in repositories]
        axis.barh(range(len(repositories)), values, color=["#3a923a" if v >= 0 else "#c44e52" for v in values])
        axis.set(yticks=range(len(repositories)),
                 yticklabels=[f"{repo} (n={indexed[repo, a]['evaluated_instances']})" for repo in repositories],
                 xlabel="Macro Recall@5 difference (percentage points)", title=title)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.grid(axis="x", alpha=0.2)
    axes[1].tick_params(axis="y", labelleft=False)
    for extension in ("png", "pdf"):
        fig.savefig(Path(output) / f"test_repository_differences.{extension}", dpi=180)
    plt.close(fig)


def summarize_test(suite_dir, output, *, plots=True):
    suite_dir, output = Path(suite_dir), Path(output)
    protocol = read_json(suite_dir / "protocol.json")
    if protocol.get("format") != FORMAT or "architecture" not in protocol:
        raise ValueError("A checkpoint-locked Test protocol is required")
    selection = read_json(suite_dir / "evaluation_selection.json")
    if set(selection) != set(METHODS):
        raise ValueError("All three fixed Test evaluations are required")
    metadata, predictions, sources = {}, {}, {}
    for method in METHODS:
        relative = Path(selection[method])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Evaluation selection must stay inside the suite")
        directory = suite_dir / relative
        metadata[method], predictions[method] = validate_evaluation(directory, method, protocol)
        sources[method] = {"directory": str(relative), "metrics_sha256": digest(directory / "metrics.json"),
                           "predictions_sha256": digest(directory / "predictions.jsonl"),
                           "runtime": metadata[method].get("runtime")}
    baseline = metadata["random"]["baseline_metrics"]
    if any(not close_metrics(metadata[method]["baseline_metrics"], baseline) for method in METHODS):
        raise ValueError("BM25 differs between methods")
    table = [{"method": "bm25", **baseline}] + [{"method": method, **metadata[method]["metrics"]} for method in METHODS]
    paired, repositories = [], {}
    for issue_id in sorted(predictions["random"]):
        ref = predictions["random"][issue_id]
        if ref["metrics"] is None:
            continue
        row = {"instance_id": issue_id, "repo": ref["repo"]}
        metrics = {"bm25": ref["baseline_metrics"], **{method: predictions[method][issue_id]["metrics"] for method in METHODS}}
        for method, values in metrics.items():
            row.update({f"{method}_{key}": values[key] for key in METRICS})
            repositories.setdefault((ref["repo"], method), []).append(values)
        row.update(h1_recall_at_5_delta=metrics["hard"]["recall_at_5"] - metrics["random"]["recall_at_5"],
                   h1_mrr_delta=metrics["hard"]["reciprocal_rank"] - metrics["random"]["reciprocal_rank"],
                   h2_recall_at_5_delta=metrics["mixed"]["recall_at_5"] - metrics["hard"]["recall_at_5"],
                   h2_all_gold_at_5_delta=metrics["mixed"]["all_gold_at_5"] - metrics["hard"]["all_gold_at_5"])
        paired.append(row)
    comparisons, hypotheses = [], {}
    for name, a, b, keys in (("H1", "hard", "random", ("recall_at_5", "reciprocal_rank")),
                              ("H2", "mixed", "hard", ("recall_at_5", "all_gold_at_5"))):
        deltas = {key: metadata[a]["metrics"][key] - metadata[b]["metrics"][key] for key in keys}
        positive = sum(value > 1e-8 for value in deltas.values())
        hypotheses[name] = {"method": a, "reference": b, "deltas": deltas,
                            "direction": "both_positive" if positive == 2 else "mixed" if positive else "no_positive_gain",
                            "statistical_significance": "not_assessed"}
        for key, value in deltas.items():
            comparisons.append({"hypothesis": name, "method": a, "reference": b, "metric": key,
                                "delta": value, "delta_percentage_points": None if key == "reciprocal_rank" else 100 * value})
    result = {"split": "test", "seed": protocol["training"]["train_config"]["seed"],
              "protocol_sha256": digest(suite_dir / "protocol.json"), "coverage": protocol["test"],
              "main_table": table, "hypotheses": hypotheses, "comparisons": comparisons,
              "evaluations": sources, "per_repository": [
                  {"repo": repo, "method": method, "evaluated_instances": len(rows), **mean_metrics(rows)}
                  for (repo, method), rows in sorted(repositories.items())]}
    if output.exists():
        raise FileExistsError("Use a new summary directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".test-report-", dir=output.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        write_json(staging / "results.json", result)
        write_json(staging / "coverage.json", result["coverage"])
        write_csv(staging / "main_table.csv", table)
        write_csv(staging / "hypothesis_differences.csv", comparisons)
        write_csv(staging / "per_issue_metrics.csv", paired)
        write_csv(staging / "per_repository.csv", result["per_repository"])
        lines = ["# Fixed Test Evaluation", "", "| Method | R@1 | R@5 | R@10 | R@30 | MRR | All-Gold@5 |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for row in table:
            lines.append("| " + LABELS[row["method"]] + " | " + " | ".join(f"{row[key]:.4f}" for key in METRICS) + " |")
        lines.extend(["", f"Evaluated issues: {len(paired)}; prepared issues: {protocol['test']['total_instances']}; "
                      f"excluded without eligible gold: {protocol['test']['excluded_no_eligible_gold']}.", ""])
        for name, hypothesis in hypotheses.items():
            lines.append(f"- {name}: {hypothesis['method']} minus {hypothesis['reference']}; "
                         + "; ".join(f"{key} {value:+.6f}" for key, value in hypothesis["deltas"].items())
                         + f". Direction: {hypothesis['direction']}. Statistical significance was not assessed.")
        lines.extend(["", "All methods use the same Test candidates and eligible gold. BM25 is recomputed on "
                      "this cohort, rather than copied from a historical result with different coverage.",
                      "These fixed Dev-selected checkpoints are not selected or tuned using Test performance. "
                      "Single-seed directional differences do not establish statistical significance.",
                      "Original per-issue rankings, BM25 scores and gold labels remain in the evaluation "
                      "predictions for H3 analysis and qualitative case studies.", ""])
        (staging / "README.md").write_text("\n".join(lines), encoding="utf-8")
        if plots:
            plot_results(result, staging)
        staging.rename(output)
    return result
