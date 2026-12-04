"""Analyze H3 paired predictions and create publication-ready report artifacts."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.h3_ambiguity import read_jsonl, sha256  # noqa: E402
from experiments.codebert.h3_analysis import (  # noqa: E402
    GROUPS,
    OUTCOMES,
    analyze_h3,
    join_h3_predictions,
)


GROUP_LABELS = {"ambiguous": "Ambiguous", "non_ambiguous": "Non-ambiguous"}
GROUP_COLORS = {"ambiguous": "#D62728", "non_ambiguous": "#1F77B4"}
OUTCOME_LABELS = {
    "hard_better": "Hard better",
    "tie": "Tie",
    "random_better": "Random better",
}
OUTCOME_COLORS = {
    "hard_better": "#2CA02C",
    "tie": "#B0B0B0",
    "random_better": "#D62728",
}


def create_figure(summary: dict, output_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 8.5,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), constrained_layout=True)

    means = np.asarray([
        summary["groups"][group]["mean_delta_recall_at_5"] * 100 for group in GROUPS
    ])
    cis = np.asarray([
        summary["groups"][group]["mean_delta_ci_95"] for group in GROUPS
    ]) * 100
    errors = np.vstack((means - cis[:, 0], cis[:, 1] - means))
    x = np.arange(len(GROUPS))
    axes[0].axhline(0, color="#4D4D4D", linewidth=0.9, linestyle=(0, (4, 2)), zorder=1)
    for index, group in enumerate(GROUPS):
        axes[0].errorbar(
            [x[index]],
            [means[index]],
            yerr=errors[:, index].reshape(2, 1),
            fmt="none",
            ecolor=GROUP_COLORS[group],
            elinewidth=1.6,
            capsize=4,
            capthick=1.6,
            zorder=2,
        )
    axes[0].scatter(
        x,
        means,
        s=55,
        color=[GROUP_COLORS[group] for group in GROUPS],
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    for index, group in enumerate(GROUPS):
        count = summary["groups"][group]["count"]
        offset = (12, 10) if group == "ambiguous" else (-12, -34)
        alignment = "left" if group == "ambiguous" else "right"
        axes[0].annotate(
            f"{means[index]:+.2f} pp\n(n={count})",
            (index, means[index]),
            xytext=offset,
            textcoords="offset points",
            ha=alignment,
        )
    contrast = summary["contrast"]
    axes[0].set_xticks(x, [GROUP_LABELS[group] for group in GROUPS])
    axes[0].set_xlim(-0.18, 1.05)
    axes[0].set_ylabel("Mean paired ΔRecall@5 (percentage points)\nHard − Random")
    axes[0].set_title("(a) Hard-minus-Random improvement", loc="left", fontweight="bold")
    axes[0].text(
        0.02,
        0.05,
        f"Contrast: {contrast['estimate'] * 100:+.2f} pp\n"
        f"95% CI [{contrast['ci_95'][0] * 100:+.2f}, {contrast['ci_95'][1] * 100:+.2f}]; "
        f"one-sided p={contrast['one_sided_permutation_p']:.4f}",
        transform=axes[0].transAxes,
        va="bottom",
        ha="left",
        fontsize=7.8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )
    axes[0].spines[["top", "right"]].set_visible(False)

    y = np.arange(len(GROUPS))
    left = np.zeros(len(GROUPS))
    for outcome in OUTCOMES:
        widths = np.asarray([
            summary["groups"][group]["outcome_rates"][outcome] * 100
            for group in GROUPS
        ])
        axes[1].barh(
            y,
            widths,
            left=left,
            color=OUTCOME_COLORS[outcome],
            edgecolor="white",
            linewidth=0.7,
            label=OUTCOME_LABELS[outcome],
        )
        for index, width in enumerate(widths):
            if width >= 6:
                axes[1].text(
                    left[index] + width / 2,
                    index,
                    f"{width:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                )
        left += widths
    axes[1].set_yticks(y, [GROUP_LABELS[group] for group in GROUPS])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Share of test issues")
    axes[1].set_title("(b) Per-issue outcome", loc="left", fontweight="bold")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False,
                   handlelength=1.8, columnspacing=1.2)
    axes[1].spines[["top", "right", "left"]].set_visible(False)
    axes[1].tick_params(axis="y", length=0)

    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"h3_paired_effect.{suffix}", bbox_inches="tight")
    plt.close(fig)


def write_report(summary: dict, output_dir: Path) -> None:
    ambiguous = summary["groups"]["ambiguous"]
    non = summary["groups"]["non_ambiguous"]
    contrast = summary["contrast"]
    decision = "supported" if contrast["supports_h3_at_alpha_0_05"] else "not supported"
    report = f"""# H3 paired subgroup analysis

## Result

The prespecified one-sided test **{decision} H3** at α=0.05, although the two-sided 95% bootstrap interval narrowly included zero. The mean Hard-minus-Random Recall@5 difference was {ambiguous['mean_delta_recall_at_5'] * 100:+.2f} percentage points in the lexically ambiguous group (95% bootstrap CI [{ambiguous['mean_delta_ci_95'][0] * 100:+.2f}, {ambiguous['mean_delta_ci_95'][1] * 100:+.2f}]) and {non['mean_delta_recall_at_5'] * 100:+.2f} points in the non-ambiguous group (95% CI [{non['mean_delta_ci_95'][0] * 100:+.2f}, {non['mean_delta_ci_95'][1] * 100:+.2f}]). The prespecified between-group contrast was {contrast['estimate'] * 100:+.2f} points (two-sided 95% stratified-bootstrap CI [{contrast['ci_95'][0] * 100:+.2f}, {contrast['ci_95'][1] * 100:+.2f}]; one-sided permutation p={contrast['one_sided_permutation_p']:.4f}).

| Subgroup | n | Hard R@5 | Random R@5 | Mean paired Δ | 95% CI |
|---|---:|---:|---:|---:|---:|
| Ambiguous | {ambiguous['count']} | {ambiguous['hard_mean_recall_at_5']:.4f} | {ambiguous['random_mean_recall_at_5']:.4f} | {ambiguous['mean_delta_recall_at_5']:+.4f} | [{ambiguous['mean_delta_ci_95'][0]:+.4f}, {ambiguous['mean_delta_ci_95'][1]:+.4f}] |
| Non-ambiguous | {non['count']} | {non['hard_mean_recall_at_5']:.4f} | {non['random_mean_recall_at_5']:.4f} | {non['mean_delta_recall_at_5']:+.4f} | [{non['mean_delta_ci_95'][0]:+.4f}, {non['mean_delta_ci_95'][1]:+.4f}] |

## Method

For each of the 2,034 predefined eligible test issues, Δᵢ = Recall@5ᵢ(Hard) − Recall@5ᵢ(Random). Means were computed within the frozen BM25-defined ambiguity subgroups. Confidence intervals use a percentile bootstrap that resamples issues independently within each subgroup. The directional H3 p-value uses a Monte Carlo permutation test that preserves subgroup sizes. Inference is conditional on these two trained checkpoints and does not include training-seed variability.

## Figure

![H3 paired effect](h3_paired_effect.png)

**Figure caption.** Panel (a) shows the mean issue-level Hard-minus-Random Recall@5 difference in each frozen subgroup; error bars are two-sided 95% stratified-bootstrap intervals. Panel (b) shows the proportion of issues on which Hard was better, tied, or worse than Random. Muted RGB colors distinguish subgroup and outcome direction.
"""
    (output_dir / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        type=Path,
        default=ROOT / "results/codebert/h3_test_groups/issue_groups.jsonl",
    )
    parser.add_argument(
        "--hard-predictions",
        type=Path,
        default=ROOT / "results/codebert/h3/pace_7550666/hard_7550666_0/predictions.jsonl",
    )
    parser.add_argument(
        "--random-predictions",
        type=Path,
        default=ROOT / "results/codebert/h3/pace_7550666/random_7550666_1/predictions.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/codebert/h3/analysis_7550666",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--permutations", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for path in (args.groups, args.hard_predictions, args.random_predictions):
        if not path.is_file():
            parser.error(f"Input not found: {path}")
    if args.output_dir.exists():
        parser.error("--output-dir must be new")

    rows = join_h3_predictions(
        read_jsonl(args.groups),
        read_jsonl(args.hard_predictions),
        read_jsonl(args.random_predictions),
    )
    summary = analyze_h3(
        rows,
        bootstrap_resamples=args.bootstrap_resamples,
        permutations=args.permutations,
        seed=args.seed,
    )
    summary["provenance"] = {
        "groups": str(args.groups.resolve()),
        "groups_sha256": sha256(args.groups),
        "hard_predictions": str(args.hard_predictions.resolve()),
        "hard_predictions_sha256": sha256(args.hard_predictions),
        "random_predictions": str(args.random_predictions.resolve()),
        "random_predictions_sha256": sha256(args.random_predictions),
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "issue_results.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    with (args.output_dir / "issue_results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    create_figure(summary, args.output_dir)
    write_report(summary, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
