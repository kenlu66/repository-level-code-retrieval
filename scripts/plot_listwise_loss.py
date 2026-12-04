"""Plot raw, smoothed, and epoch-mean loss for the three Listwise runs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RUNS = {
    "Random": "random_listwise_query_aware_20261201_7449168",
    "Hard": "hard_listwise_query_aware_20261201_7449173",
    "Mixed": "mixed_listwise_query_aware_20261201_7449174",
}
COLORS = {"Random": "#0072B2", "Hard": "#D55E00", "Mixed": "#009E73"}
LINESTYLES = {"Random": "-", "Hard": "--", "Mixed": "-."}
UPDATES_PER_EPOCH = 216
ROLLING_WINDOW = 25


def read_run(path: Path) -> tuple[np.ndarray, int]:
    with (path / "training.jsonl").open(encoding="utf-8") as file:
        losses = np.array([json.loads(line)["loss"] for line in file if line.strip()])
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    return losses, report["best_update"] // report["optimizer_updates_per_epoch"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/codebert/runs"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/codebert/runs/listwise_loss_curves_20261201.png"),
    )
    args = parser.parse_args()

    data = {name: read_run(args.runs_dir / directory) for name, directory in RUNS.items()}
    figure, (raw_axis, epoch_axis) = plt.subplots(
        2, 1, figsize=(11, 7.2), sharex=False,
        gridspec_kw={"height_ratios": [2.1, 1]}, constrained_layout=True,
    )

    for name, (losses, _) in data.items():
        updates = np.arange(1, len(losses) + 1)
        color = COLORS[name]
        raw_axis.plot(updates, losses, color=color, alpha=0.10, linewidth=0.55)
        rolling = np.convolve(losses, np.ones(ROLLING_WINDOW) / ROLLING_WINDOW, mode="valid")
        raw_axis.plot(
            updates[ROLLING_WINDOW - 1:], rolling,
            color=color, linestyle=LINESTYLES[name], linewidth=2.0,
            label=f"{name} ({ROLLING_WINDOW}-update mean)",
        )

    for boundary in range(UPDATES_PER_EPOCH, 5 * UPDATES_PER_EPOCH, UPDATES_PER_EPOCH):
        raw_axis.axvline(boundary, color="0.65", linewidth=0.8, linestyle=":", zorder=0)
    raw_axis.set_title("Listwise training loss: raw updates and smoothed trend")
    raw_axis.set_ylabel("Listwise softmax loss")
    raw_axis.set_xlim(1, 5 * UPDATES_PER_EPOCH)
    raw_axis.set_ylim(bottom=0)
    raw_axis.grid(axis="y", color="0.88", linewidth=0.7)
    raw_axis.legend(frameon=False, ncols=3, loc="upper right")

    epochs = np.arange(1, 6)
    for name, (losses, best_epoch) in data.items():
        means = np.array([
            losses[start:start + UPDATES_PER_EPOCH].mean()
            for start in range(0, len(losses), UPDATES_PER_EPOCH)
        ])
        epoch_axis.plot(
            epochs, means, marker="o", markersize=5, color=COLORS[name],
            linestyle=LINESTYLES[name], linewidth=2.0, label=name,
        )
        epoch_axis.scatter(
            [best_epoch], [means[best_epoch - 1]], marker="*", s=150,
            color=COLORS[name], edgecolor="white", linewidth=0.8, zorder=5,
        )

    epoch_axis.axhline(
        0.48697391059620365, color="0.35", linewidth=1.0, linestyle=":",
        label="Dataset-average theoretical floor",
    )
    epoch_axis.set_title("Mean loss by epoch (stars mark selected checkpoints)")
    epoch_axis.set_xlabel("Epoch")
    epoch_axis.set_ylabel("Mean loss")
    epoch_axis.set_xticks(epochs)
    epoch_axis.set_ylim(bottom=0)
    epoch_axis.grid(axis="y", color="0.88", linewidth=0.7)
    epoch_axis.legend(frameon=False, ncols=4, loc="upper right")

    figure.suptitle("CodeBERT Listwise + Query-aware training", fontsize=15, fontweight="semibold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
