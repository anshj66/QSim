"""Plot the ideal-circuit benchmarks from the saved JSON files.

    python scripts/plot_benchmarks.py docs/images/benchmarks.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results" / "ideal"
ENGINES = {  # label, colour, marker, line style
    "ketforge": ("ketforge", "#0B6E99", "o", "-"), "ketforge_fused": ("ketforge, gates fused", "#0B6E99", "s", "--"),
    "aer": ("Qiskit Aer", "#7A3E9D", "^", "-"), "qulacs": ("Qulacs", "#6B6B6B", "D", "-"),
    "cirq": ("Cirq (single precision)", "#B0651D", "v", ":"), "qsim": ("qsim (single precision)", "#A8324A", "P", "-."),
}
FAMILIES = {"brickwork": "Random circuit, depth 20", "qft": "Fourier transform"}


def draw():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 300, "axes.titlelocation": "left",
    })
    records = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.4), sharey=True, layout="constrained")
    for ax, (family, title) in zip(axes, FAMILIES.items()):
        for engine, (label, color, marker, line) in ENGINES.items():
            points = sorted((r["circuit"]["qubits"], r["median_seconds"], r["min_seconds"], r["max_seconds"]) for r in records
                            if r["engine"] == engine and r["valid"] and r["circuit"]["spec"]["family"] == family)
            n, median, low, high = map(list, zip(*points))
            ax.vlines(n, low, high, color=color, lw=1, alpha=0.6)
            ax.plot(n, median, marker=marker, color=color, ls=line, lw=1.2, ms=4, label=label)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Qubits")
        ax.set_xticks([4, 8, 12, 16, 20, 22])
        ax.set_xlim(3.2, 22.8)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Simulation time (median of 5)")
    axes[0].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10], ["0.1 ms", "1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
    axes[0].minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    draw().savefig(out)
