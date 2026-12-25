"""Optional Matplotlib plots: ``pip install ketforge[plot]``.

Every function draws on the given axes, or on new ones, and returns the axes.
"""

from __future__ import annotations

import numpy as np

from ..errors import UnsupportedError, ValidationError
from ..observables import reduced_density_matrix


def _axes(ax, **options):
    if ax is not None:
        return ax
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise UnsupportedError("plots need Matplotlib: pip install ketforge[plot]") from None
    return plt.subplots(layout="constrained", **options)[1]


def plot_outcomes(result, ax=None, top: int = 16):
    """Bars for sampled frequencies, with one-sigma error bars, or for exact probabilities."""
    if result.counts is not None:
        values = {k: v / result.shots for k, v in result.counts.items()}
        label = f"frequency in {result.shots} shots"
    elif result.probabilities is not None:
        values, label = result.probabilities, "probability"
    else:
        raise ValidationError("this result has neither counts nor probabilities")
    names = sorted(sorted(values, key=lambda k: (-values[k], k))[:top])
    heights = np.array([values[k] for k in names])
    ax = _axes(ax, figsize=(max(4, 0.45 * len(names) + 2), 3.2))
    error = np.sqrt(heights * (1 - heights) / result.shots) if result.counts is not None else None
    ax.bar(names, heights, yerr=error, color="#4477AA", ecolor="0.3", capsize=2)
    ax.set_ylim(0, None)
    ax.set_xlabel("outcome (qubit or bit 0 on the right)")
    ax.set_ylabel(label)
    if len(names) > 4:
        ax.tick_params(axis="x", rotation=90)
    if len(values) > top:
        ax.set_title(f"{top} most likely of {len(values)} outcomes", fontsize="medium")
    return ax


def plot_density_matrix(rho, ax=None):
    """Magnitudes of the entries of a density matrix, for up to 6 qubits."""
    if rho.num_qubits > 6:
        raise ValidationError("the picture is readable for at most 6 qubits")
    ax = _axes(ax, figsize=(4.2, 3.6))
    image = ax.imshow(np.abs(rho.matrix), cmap="viridis", vmin=0)
    dim = 1 << rho.num_qubits
    if dim <= 8:
        names = [format(i, f"0{rho.num_qubits}b") for i in range(dim)]
        ax.set_xticks(range(dim), names, rotation=90)
        ax.set_yticks(range(dim), names)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.figure.colorbar(image, ax=ax, label="magnitude of the entry")
    return ax


def bloch_vector(state, qubit: int = 0) -> np.ndarray:
    """(x, y, z) of one qubit, after tracing out the others."""
    m = reduced_density_matrix(state, [qubit]).matrix
    return np.array([2 * m[1, 0].real, 2 * m[1, 0].imag, (m[0, 0] - m[1, 1]).real])


def plot_bloch(state, qubit: int = 0, ax=None):
    """Bloch vector of one qubit inside the unit sphere."""
    vector = bloch_vector(state, qubit)
    ax = _axes(ax, figsize=(3.8, 3.8), subplot_kw={"projection": "3d"})
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 13))
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.8", linewidth=0.5)
    ax.quiver(0, 0, 0, *vector, color="#AA3377", linewidth=2, arrow_length_ratio=0.12)
    ax.text(0, 0, 1.15, "|0>", ha="center")
    ax.text(0, 0, -1.3, "|1>", ha="center")
    ax.set(xlabel="x", ylabel="y", zlabel="z", xticks=[-1, 0, 1], yticks=[-1, 0, 1], zticks=[-1, 0, 1])
    ax.set_box_aspect((1, 1, 1))
    return ax
