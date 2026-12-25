"""Reference kernels, written for readability and kept permanently.

The flat state is viewed as a tensor with one axis per qubit, and gates are
ordinary tensor contractions. No bit manipulation is used, so agreement with
the Numba kernels is a meaningful check.

All kernels update ``state`` in place. ``len(state)`` may be any multiple of
``2^m`` where ``m`` is one more than the highest qubit used. This lets a batch of
states be stored back to back and updated by a single call.
"""

from __future__ import annotations

import numpy as np

name = "numpy"


def _controlled_view(state: np.ndarray, qubits, controls):
    """View of ``state`` where every control is 1, plus a qubit -> axis lookup."""
    m = max(qubits) + 1
    tensor = state.reshape((-1,) + (2,) * m)  # axis 0: everything above qubit m-1
    index = [slice(None)] * (m + 1)
    for c in controls:
        index[m - c] = 1
    view = tensor[tuple(index)]
    controls_sorted = sorted(controls)

    def axis(q):
        return (m - q) - sum(1 for c in controls_sorted if c > q)

    return view, axis


def apply_matrix(state, matrix, targets, controls=()):
    """Apply a ``2^k x 2^k`` matrix to ``targets`` wherever all ``controls`` are 1."""
    targets, controls = tuple(targets), tuple(controls)
    k = len(targets)
    view, axis = _controlled_view(state, targets + controls, controls)
    # Matrix axes are (out_{k-1}..out_0, in_{k-1}..in_0): most significant bit first.
    gate = np.asarray(matrix, dtype=state.dtype).reshape((2,) * (2 * k))
    axes = [axis(t) for t in reversed(targets)]
    result = np.tensordot(gate, view, axes=(list(range(k, 2 * k)), axes))
    view[...] = np.moveaxis(result, list(range(k)), axes)


def apply_diagonal(state, diagonal, targets, controls=()):
    """Multiply by a diagonal gate given as its ``2^k`` diagonal entries."""
    targets, controls = tuple(targets), tuple(controls)
    k = len(targets)
    view, axis = _controlled_view(state, targets + controls, controls)
    diagonal = np.asarray(diagonal, dtype=state.dtype)
    for local, factor in enumerate(diagonal):
        if factor == 1:
            continue
        index = [slice(None)] * view.ndim
        for j in range(k):
            index[axis(targets[j])] = (local >> j) & 1
        view[tuple(index)] *= factor


def apply_x(state, target, controls=()):
    """Exchange the target's 0 and 1 halves."""
    view, axis = _controlled_view(state, (target,) + tuple(controls), controls)
    view[...] = np.flip(view, axis=axis(target)).copy()


def apply_swap(state, a, b, controls=()):
    """Exchange two qubits."""
    view, axis = _controlled_view(state, (a, b) + tuple(controls), controls)
    view[...] = np.swapaxes(view, axis(a), axis(b)).copy()


def norm_squared(state) -> float:
    return float(np.sum(np.abs(state.astype(np.complex128, copy=False)) ** 2))


def probability_one(state, qubit) -> float:
    """Unnormalized probability that ``qubit`` is 1."""
    tensor = state.reshape(-1, 2, 1 << qubit)
    return float(np.sum(np.abs(tensor[:, 1, :].astype(np.complex128, copy=False)) ** 2))


def collapse(state, qubit, outcome, scale) -> None:
    """Zero the branch that was not observed and rescale the other one."""
    tensor = state.reshape(-1, 2, 1 << qubit)
    tensor[:, 1 - outcome, :] = 0
    tensor[:, outcome, :] *= scale


# --- Batched kernels: ``states`` holds B states of length ``dim`` back to back. ---


def batched_kraus(states, dim, qubits, kraus, uniforms):
    """Sample one Kraus operator per state, apply it and renormalize.

    Returns the chosen operator index for each state.
    """
    batch = states.reshape(-1, dim)
    choices = np.empty(len(batch), dtype=np.int64)
    for b, psi in enumerate(batch):
        remaining, chosen, best = uniforms[b], None, None
        for i, k_op in enumerate(kraus):
            candidate = psi.copy()
            apply_matrix(candidate, k_op, qubits)
            p = norm_squared(candidate)
            if best is None or p > best[1]:
                best = (i, p, candidate)
            remaining -= p
            if remaining < 0:
                chosen = (i, p, candidate)
                break
        i, p, candidate = chosen or best  # rounding can leave u just above the total
        batch[b] = candidate / np.sqrt(p)
        choices[b] = i
    return choices


def batched_unitary_choice(states, dim, qubits, unitaries, skip, choices):
    """Apply ``unitaries[choices[b]]`` to state ``b``; ``skip`` marks identities."""
    batch = states.reshape(-1, dim)
    for b, i in enumerate(choices):
        if not skip[i]:
            apply_matrix(batch[b], unitaries[i], qubits)


def batched_measure(states, dim, qubit, uniforms):
    """Measure ``qubit`` of every state, collapse, and return the outcomes."""
    batch = states.reshape(-1, dim)
    outcomes = np.empty(len(batch), dtype=np.int64)
    for b, psi in enumerate(batch):
        p1 = probability_one(psi, qubit) / norm_squared(psi)
        outcome = int(uniforms[b] < p1)
        p = p1 if outcome else 1 - p1
        collapse(psi, qubit, outcome, 1 / np.sqrt(p))
        outcomes[b] = outcome
    return outcomes


def batched_pauli_expectation(states, dim, x_mask, z_mask, num_y):
    """<P> for each of the states stored back to back."""
    batch = states.reshape(-1, dim)
    index = np.arange(dim)
    signs = np.array([1 - 2 * (bin(x & z_mask).count("1") % 2) for x in range(dim)])
    terms = batch[:, index ^ x_mask].conj() * (1j**num_y * signs) * batch
    return terms.sum(axis=1).real
