from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
ci = pd.read_csv(ROOT / "evidence" / "reserved_frequency_confidence_intervals.csv")
ci = ci[ci["Model"].eq("Random Forest")].copy()

methods = [
    "Standard CP",
    "OOF Normalized CP",
    "CQR",
    "Validation-gated EC-NCS",
]
colors = ["#4C78A8", "#F58518", "#54A24B", "#72B7B2"]

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.25), constrained_layout=True)
for ax, metric, ylabel in zip(axes, ["Coverage", "Winkler"], ["Coverage", "Winkler score"]):
    sub = ci[ci["Metric"].eq(metric)].set_index("Method").loc[methods]
    x = range(len(methods))
    mean = sub["Mean"].to_numpy()
    lo = sub["CI95Lower"].to_numpy()
    hi = sub["CI95Upper"].to_numpy()
    for j, color in enumerate(colors):
        ax.errorbar(j, mean[j], yerr=[[mean[j] - lo[j]], [hi[j] - mean[j]]],
                    fmt="o", color=color, elinewidth=1.7, capsize=3,
                    markersize=5.5, zorder=3)
    ax.set_xticks(list(x), ["Standard", "OOF normalized", "CQR", "Gated EC-NCS"],
                  rotation=24, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.28)
    ax.set_title("Empirical coverage" if metric == "Coverage" else "Interval score")
    if metric == "Coverage":
        ax.axhline(0.90, color="black", linestyle="--", linewidth=1.1)
        ax.set_ylim(0.73, 0.94)

fig.suptitle("Reserved transmission-frequency evaluation (20 held-out complete runs)", fontsize=12)
fig.savefig(ROOT / "figures" / "cicv5g_reserved_confirmation.pdf", bbox_inches="tight")
fig.savefig(ROOT / "figures" / "cicv5g_reserved_confirmation.png", dpi=300, bbox_inches="tight")
