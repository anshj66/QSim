"""Figure of the planner study, drawn from results/summary.json and results/held_out.jsonl.

    python figures.py ../../docs/images/planner_study.png
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import RESULTS, load, times

LABELS = {
    "planner (end to end)": "Planner", "Aer automatic": "Aer's automatic rule", "two thresholds (8, 15)": "Two size thresholds",
    "threshold (n <= 8)": "One size threshold", "always trajectories": "Always trajectories",
    "always density matrix": "Always density matrix*", "no pilot": "Planner, no pilot",
    "no entanglement features": "Planner, no entanglement data", "fixed error split": "Planner, fixed error split",
}
FOCAL, OTHER, ABLATION = "#0B6E99", "#6B6B6B", "#B0651D"
METHODS = {"density_matrix": ("Density matrix", "s", "#B0651D"), "trajectories": ("Trajectories", "o", "#0B6E99"),
           "mps": ("MPS trajectories", "^", "#7A3E9D")}


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 300, "axes.titlelocation": "left",
    })


def draw():
    style()
    summary = json.loads((RESULTS / "summary.json").read_text())
    rows = summary["policies"]
    names = list(LABELS)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 3.5), layout="constrained", width_ratios=[1.05, 1, 1.35])
    for y, name in enumerate(names):
        p = rows[name]
        color, marker = (FOCAL, "o") if y == 0 else (OTHER, "s") if y < 6 else (ABLATION, "D")
        low, high = p["geomean_interval"]
        a.plot([low, high], [y, y], color=color, lw=1.6, solid_capstyle="butt")
        a.plot(p["geomean_slowdown"], y, marker, color=color, ms=5)
        b.barh(y, p["total_seconds"], color=color, height=0.6, alpha=0.85)
        b.text(p["total_seconds"] + 4, y, f"{p['total_seconds']:.0f}", va="center", fontsize=7.5)
    a.set_xscale("log")
    a.set_xlim(0.95, 5)
    a.set_xticks([1, 1.5, 2, 3, 4], ["1", "1.5", "2", "3", "4"])
    a.minorticks_off()
    a.grid(axis="x", color="0.88", lw=0.6)
    a.set_axisbelow(True)
    a.set_yticks(range(len(names)), [LABELS[n] for n in names])
    a.set_ylim(len(names) - 0.4, -0.6)
    a.set_xlabel("Slowdown vs fastest\nmethod, geometric mean")
    b.set_ylim(a.get_ylim())
    b.set_yticks(range(len(names)), [])
    b.set_xlim(0, 285)
    b.set_xticks([0, 50, 100, 150, 200, 250])
    b.axvline(summary["oracle_total_seconds"], color="0.2", lw=0.9, ls=":", zorder=3)
    b.set_xlabel("Total time for all cases (s)\ndotted: always the fastest")
    records = load("held_out")
    for method, (label, marker, color) in METHODS.items():
        chosen = [r for r in records if r["end_to_end"]["backend"] == method]
        best = [min(times(r).values()) for r in chosen]
        slow = [r["end_to_end"]["seconds"] / t for r, t in zip(chosen, best)]
        c.plot(best, slow, marker, color=color, ms=4, mfc="none" if marker == "s" else color, mew=0.9, alpha=0.85,
               label=f"{label} ({len(chosen)})", ls="none")
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    c.minorticks_off()
    c.set_ylim(0.58, 13)
    c.axhline(1, color="0.6", lw=0.8, zorder=0)
    c.grid(axis="y", color="0.9", lw=0.6)
    c.set_axisbelow(True)
    c.set_xticks([1e-3, 1e-2, 1e-1, 1, 10], ["1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
    c.set_xlim(1.3e-4, 14)
    c.set_xlabel("Time of the fastest method")
    c.set_ylabel("Planner's time / fastest time")
    c.legend(title="Chosen method (cases)", loc="upper right", handletextpad=0.2, borderpad=0.1, title_fontsize=8, labelspacing=0.3,
             frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    for ax, letter in ((a, "a"), (b, "b"), (c, "c")):
        ax.set_title(letter, fontweight="bold", fontsize=10)
    return fig


if __name__ == "__main__":
    draw().savefig(sys.argv[1] if len(sys.argv) > 1 else "planner_study.png")
