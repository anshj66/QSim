"""Compiled CPU kernels. They index amplitudes directly and allocate no state copies.

The common idea: a gate on some fixed qubit positions pairs up amplitudes whose
indices agree on every other bit. Running a counter ``i`` over those other bits
and inserting zeros at the fixed positions enumerates each group exactly once.
Consecutive counters give consecutive addresses up to ``2^(lowest position)``,
so the inner loops run over contiguous memory.

Every loop exists in a serial and a parallel build. Small states use the serial
one, because starting threads costs more than the work itself.
"""

from __future__ import annotations

import types

import numpy as np
from numba import njit, prange

name = "numba"

PARALLEL_THRESHOLD = 1 << 15
_CHUNK = 1 << 12


def _build(function):
    """Compile a serial and a parallel version under separate cache names."""
    serial = types.FunctionType(
        function.__code__, function.__globals__, function.__name__ + "_serial",
        function.__defaults__, function.__closure__,
    )
    serial.__qualname__ = function.__qualname__ + "_serial"
    serial.__module__ = function.__module__
    return (
        # 'contract' only allows fused multiply-add. It keeps NaN and rounding rules intact otherwise.
        njit(cache=True, nogil=True, fastmath={"contract"})(serial),
        njit(cache=True, nogil=True, parallel=True, fastmath={"contract"})(function),
    )


@njit(cache=True, inline="always")
def _insert_zeros(i, positions):
    """Insert a 0 bit into ``i`` at each of the ascending ``positions``."""
    for p in positions:
        i = ((i >> p) << (p + 1)) | (i & ((1 << p) - 1))
    return i


def _matrix_1q(state, q, u00, u01, u10, u11):
    half = state.size >> 1
    stride = 1 << q
    if stride >= 16:
        chunk = min(stride, _CHUNK)
        for c in prange(half // chunk):
            p = c * chunk
            i0 = ((p >> q) << (q + 1)) | (p & (stride - 1))
            i1 = i0 + stride
            for j in range(chunk):
                a = state[i0 + j]
                b = state[i1 + j]
                state[i0 + j] = u00 * a + u01 * b
                state[i1 + j] = u10 * a + u11 * b
    else:
        for block in prange(half >> q):
            i0 = block << (q + 1)
            for j in range(stride):
                a = state[i0 + j]
                b = state[i0 + j + stride]
                state[i0 + j] = u00 * a + u01 * b
                state[i0 + j + stride] = u10 * a + u11 * b


def _matrix_1q_controlled(state, positions, target_bit, control_mask, u00, u01, u10, u11):
    count = state.size >> len(positions)
    chunk = min(1 << positions[0], _CHUNK)
    for c in prange(count // chunk):
        i0 = _insert_zeros(c * chunk, positions) | control_mask
        i1 = i0 | target_bit
        for j in range(chunk):
            a = state[i0 + j]
            b = state[i1 + j]
            state[i0 + j] = u00 * a + u01 * b
            state[i1 + j] = u10 * a + u11 * b


def _matrix_kq(state, matrix_re, matrix_im, positions, offsets, control_mask):
    """Works on panels of groups with real and imaginary parts apart, so the CPU can use SIMD."""
    count = state.size >> len(positions)
    dim = len(offsets)
    width = 64 if dim <= 16 else 8
    contiguous = (1 << positions[0]) >= width  # neighbouring groups are neighbours in memory
    block = 256
    tasks = (count + block - 1) // block
    for task in prange(tasks):
        in_re = np.empty((dim, width), dtype=matrix_re.dtype)
        in_im = np.empty((dim, width), dtype=matrix_re.dtype)
        out_re = np.empty(width, dtype=matrix_re.dtype)
        out_im = np.empty(width, dtype=matrix_re.dtype)
        bases = np.empty(width, dtype=np.int64)
        end = min((task + 1) * block, count)
        for first in range(task * block, end, width):
            m = min(width, end - first)
            start = _insert_zeros(first, positions) | control_mask
            if contiguous:
                for c in range(dim):
                    at = start + offsets[c]
                    for j in range(m):
                        value = state[at + j]
                        in_re[c, j] = value.real
                        in_im[c, j] = value.imag
            else:
                for j in range(m):
                    bases[j] = _insert_zeros(first + j, positions) | control_mask
                for c in range(dim):
                    offset = offsets[c]
                    for j in range(m):
                        value = state[bases[j] + offset]
                        in_re[c, j] = value.real
                        in_im[c, j] = value.imag
            for r in range(dim):
                for j in range(width):
                    out_re[j] = 0
                    out_im[j] = 0
                for c in range(dim):
                    a, b = matrix_re[r, c], matrix_im[r, c]
                    for j in range(width):
                        out_re[j] += a * in_re[c, j] - b * in_im[c, j]
                        out_im[j] += a * in_im[c, j] + b * in_re[c, j]
                if contiguous:
                    at = start + offsets[r]
                    for j in range(m):
                        state[at + j] = complex(out_re[j], out_im[j])
                else:
                    offset = offsets[r]
                    for j in range(m):
                        state[bases[j] + offset] = complex(out_re[j], out_im[j])


def _scale_subspace(state, positions, fixed_bits, factor):
    count = state.size >> len(positions)
    chunk = min(1 << positions[0], _CHUNK)
    for c in prange(count // chunk):
        base = _insert_zeros(c * chunk, positions) | fixed_bits
        for j in range(chunk):
            state[base + j] *= factor


def _exchange_subspaces(state, positions, bits_a, bits_b):
    count = state.size >> len(positions)
    chunk = min(1 << positions[0], _CHUNK)
    for c in prange(count // chunk):
        base = _insert_zeros(c * chunk, positions)
        ia, ib = base | bits_a, base | bits_b
        for j in range(chunk):
            tmp = state[ia + j]
            state[ia + j] = state[ib + j]
            state[ib + j] = tmp


_matrix_1q = _build(_matrix_1q)
_matrix_1q_controlled = _build(_matrix_1q_controlled)
_matrix_kq = _build(_matrix_kq)
_scale_subspace = _build(_scale_subspace)
_exchange_subspaces = _build(_exchange_subspaces)


def _pick(pair, state):
    return pair[state.size >= PARALLEL_THRESHOLD]


def _positions(qubits):
    return np.array(sorted(qubits), dtype=np.int64)


def _mask(qubits):
    mask = 0
    for q in qubits:
        mask |= 1 << q
    return mask


def apply_matrix(state, matrix, targets, controls=()):
    """Apply a ``2^k x 2^k`` matrix to ``targets`` wherever all ``controls`` are 1."""
    scalar = state.dtype.type
    if len(targets) == 1:
        t = targets[0]
        u = [scalar(matrix[0][0]), scalar(matrix[0][1]), scalar(matrix[1][0]), scalar(matrix[1][1])]
        if not controls:
            _pick(_matrix_1q, state)(state, t, *u)
        else:
            _pick(_matrix_1q_controlled, state)(
                state, _positions((t, *controls)), 1 << t, _mask(controls), *u
            )
        return
    dim = 1 << len(targets)
    offsets = np.zeros(dim, dtype=np.int64)
    for local in range(dim):
        for j, t in enumerate(targets):
            if (local >> j) & 1:
                offsets[local] |= 1 << t
    m = np.asarray(matrix, dtype=state.dtype)
    _pick(_matrix_kq, state)(state, np.ascontiguousarray(m.real), np.ascontiguousarray(m.imag),
                             _positions((*targets, *controls)), offsets, _mask(controls))


def apply_diagonal(state, diagonal, targets, controls=()):
    """Multiply by a diagonal gate, touching only entries whose factor is not 1."""
    positions = _positions((*targets, *controls))
    control_mask = _mask(controls)
    scalar = state.dtype.type
    run = _pick(_scale_subspace, state)
    for local, factor in enumerate(diagonal):
        if factor == 1:
            continue
        fixed = control_mask
        for j, t in enumerate(targets):
            if (local >> j) & 1:
                fixed |= 1 << t
        run(state, positions, fixed, scalar(factor))


def apply_x(state, target, controls=()):
    """Exchange amplitudes that differ only in ``target``. No arithmetic is done."""
    mask = _mask(controls)
    _pick(_exchange_subspaces, state)(
        state, _positions((target, *controls)), mask, mask | (1 << target)
    )


def apply_swap(state, a, b, controls=()):
    """Exchange amplitudes where the two qubits differ."""
    mask = _mask(controls)
    _pick(_exchange_subspaces, state)(
        state, _positions((a, b, *controls)), mask | (1 << a), mask | (1 << b)
    )


# --- Reductions -------------------------------------------------------------


@njit(cache=True, nogil=True)
def _norm_squared(state):
    total = 0.0
    for i in range(state.size):
        a = state[i]
        total += float(a.real) * float(a.real) + float(a.imag) * float(a.imag)
    return total


@njit(cache=True, nogil=True)
def _probability_one(state, q):
    total = 0.0
    stride = 1 << q
    for block in range(state.size >> (q + 1)):
        base = (block << (q + 1)) + stride
        for j in range(stride):
            a = state[base + j]
            total += float(a.real) * float(a.real) + float(a.imag) * float(a.imag)
    return total


@njit(cache=True, nogil=True)
def _collapse(state, q, outcome, scale):
    stride = 1 << q
    keep, drop = (stride, 0) if outcome else (0, stride)
    for block in range(state.size >> (q + 1)):
        base = block << (q + 1)
        for j in range(stride):
            state[base + keep + j] *= scale
            state[base + drop + j] = 0


def norm_squared(state) -> float:
    return float(_norm_squared(state))


def probability_one(state, qubit) -> float:
    return float(_probability_one(state, qubit))


def collapse(state, qubit, outcome, scale) -> None:
    _collapse(state, qubit, outcome, state.real.dtype.type(scale))


# --- Batched kernels for trajectories ---------------------------------------


def _batched_kraus_1q(states, dim, q, kraus, effects, uniforms, choices):
    # The reduced density matrix of the qubit gives every outcome probability in one pass.
    stride = 1 << q
    n_ops = kraus.shape[0]
    for b in prange(states.size // dim):
        psi = states[b * dim:(b + 1) * dim]
        r00 = 0.0
        r11 = 0.0
        re = 0.0
        im = 0.0
        for block in range(dim >> (q + 1)):
            base = block << (q + 1)
            for j in range(stride):
                x = psi[base + j]
                y = psi[base + j + stride]
                r00 += float(x.real) * x.real + float(x.imag) * x.imag
                r11 += float(y.real) * y.real + float(y.imag) * y.imag
                # rho_10 = sum y * conj(x)
                re += float(y.real) * x.real + float(y.imag) * x.imag
                im += float(y.imag) * x.real - float(y.real) * x.imag
        total = r00 + r11
        target = uniforms[b] * total
        running = 0.0
        chosen = -1
        p_chosen = 0.0
        best = 0
        p_best = -1.0
        for i in range(n_ops):
            e = effects[i]
            p = (e[0, 0].real * r00 + e[1, 1].real * r11
                 + 2.0 * (e[0, 1].real * re - e[0, 1].imag * im))
            if p > p_best:
                best, p_best = i, p
            running += p
            if target < running:
                chosen, p_chosen = i, p
                break
        if chosen < 0 or p_chosen <= 0.0:
            chosen, p_chosen = best, p_best
        s = 1.0 / np.sqrt(p_chosen)
        k = kraus[chosen]
        u00, u01, u10, u11 = k[0, 0] * s, k[0, 1] * s, k[1, 0] * s, k[1, 1] * s
        for block in range(dim >> (q + 1)):
            base = block << (q + 1)
            for j in range(stride):
                x = psi[base + j]
                y = psi[base + j + stride]
                psi[base + j] = u00 * x + u01 * y
                psi[base + j + stride] = u10 * x + u11 * y
        choices[b] = chosen


def _batched_kraus_kq(states, dim, positions, offsets, kraus, uniforms, choices):
    k_dim = len(offsets)
    n_ops = kraus.shape[0]
    groups = dim >> len(positions)
    for b in prange(states.size // dim):
        psi = states[b * dim:(b + 1) * dim]
        rho = np.zeros((k_dim, k_dim), dtype=np.complex128)
        buffer = np.empty(k_dim, dtype=np.complex128)
        for g in range(groups):
            base = _insert_zeros(g, positions)
            for r in range(k_dim):
                x = psi[base + offsets[r]]
                for c in range(k_dim):
                    y = psi[base + offsets[c]]
                    rho[r, c] += complex(x) * complex(y.real, -y.imag)
        total = 0.0
        for r in range(k_dim):
            total += rho[r, r].real
        target = uniforms[b] * total
        running = 0.0
        chosen = -1
        p_chosen = 0.0
        best = 0
        p_best = -1.0
        for i in range(n_ops):
            p = 0.0
            for r in range(k_dim):
                for c in range(k_dim):
                    acc = 0.0 + 0.0j
                    for m in range(k_dim):
                        acc += kraus[i, r, m] * rho[m, c]
                    kc = kraus[i, r, c]
                    p += (acc * complex(kc.real, -kc.imag)).real
            if p > p_best:
                best, p_best = i, p
            running += p
            if target < running:
                chosen, p_chosen = i, p
                break
        if chosen < 0 or p_chosen <= 0.0:
            chosen, p_chosen = best, p_best
        s = 1.0 / np.sqrt(p_chosen)
        for g in range(groups):
            base = _insert_zeros(g, positions)
            for c in range(k_dim):
                buffer[c] = psi[base + offsets[c]]
            for r in range(k_dim):
                acc = 0.0 + 0.0j
                for c in range(k_dim):
                    acc += kraus[chosen, r, c] * buffer[c]
                psi[base + offsets[r]] = acc * s
        choices[b] = chosen


def _batched_unitary_1q(states, dim, q, unitaries, skip, choices):
    stride = 1 << q
    for b in prange(states.size // dim):
        i = choices[b]
        if skip[i]:
            continue
        psi = states[b * dim:(b + 1) * dim]
        u = unitaries[i]
        u00, u01, u10, u11 = u[0, 0], u[0, 1], u[1, 0], u[1, 1]
        for block in range(dim >> (q + 1)):
            base = block << (q + 1)
            for j in range(stride):
                x = psi[base + j]
                y = psi[base + j + stride]
                psi[base + j] = u00 * x + u01 * y
                psi[base + j + stride] = u10 * x + u11 * y


def _batched_measure(states, dim, q, uniforms, outcomes):
    stride = 1 << q
    for b in prange(states.size // dim):
        psi = states[b * dim:(b + 1) * dim]
        p0 = 0.0
        p1 = 0.0
        for block in range(dim >> (q + 1)):
            base = block << (q + 1)
            for j in range(stride):
                x = psi[base + j]
                y = psi[base + j + stride]
                p0 += float(x.real) * x.real + float(x.imag) * x.imag
                p1 += float(y.real) * y.real + float(y.imag) * y.imag
        one = uniforms[b] * (p0 + p1) < p1
        outcomes[b] = 1 if one else 0
        s = 1.0 / np.sqrt(p1 if one else p0)
        for block in range(dim >> (q + 1)):
            base = block << (q + 1)
            for j in range(stride):
                if one:
                    psi[base + j] = 0
                    psi[base + j + stride] *= s
                else:
                    psi[base + j] *= s
                    psi[base + j + stride] = 0


_batched_kraus_1q = _build(_batched_kraus_1q)
_batched_kraus_kq = _build(_batched_kraus_kq)
_batched_unitary_1q = _build(_batched_unitary_1q)
_batched_measure = _build(_batched_measure)


def _offsets(qubits):
    dim = 1 << len(qubits)
    out = np.zeros(dim, dtype=np.int64)
    for local in range(dim):
        for j, q in enumerate(qubits):
            if (local >> j) & 1:
                out[local] |= 1 << q
    return out


def batched_kraus(states, dim, qubits, kraus, uniforms):
    """Sample one Kraus operator per state, apply it and renormalize."""
    choices = np.empty(states.size // dim, dtype=np.int64)
    kraus = np.array(kraus, dtype=np.complex128, order="C")
    if len(qubits) == 1:
        effects = np.ascontiguousarray(np.einsum("ima,imb->iab", kraus.conj(), kraus))
        _pick(_batched_kraus_1q, states)(states, dim, qubits[0], kraus, effects, uniforms, choices)
    else:
        _pick(_batched_kraus_kq, states)(
            states, dim, _positions(qubits), _offsets(qubits), kraus, uniforms, choices
        )
    return choices


def batched_unitary_choice(states, dim, qubits, unitaries, skip, choices):
    """Apply ``unitaries[choices[b]]`` to state ``b``; ``skip`` marks identities."""
    skip = np.asarray(skip, dtype=np.bool_)
    if len(qubits) == 1:
        u = np.array(unitaries, dtype=states.dtype, order="C")
        _pick(_batched_unitary_1q, states)(states, dim, qubits[0], u, skip, choices)
        return
    for b in np.nonzero(~skip[choices])[0]:
        apply_matrix(states[b * dim:(b + 1) * dim], unitaries[choices[b]], qubits)


def batched_measure(states, dim, qubit, uniforms):
    """Measure ``qubit`` of every state, collapse, and return the outcomes."""
    outcomes = np.empty(states.size // dim, dtype=np.int64)
    _pick(_batched_measure, states)(states, dim, qubit, uniforms, outcomes)
    return outcomes


# --- Pauli expectation values -------------------------------------------------


@njit(cache=True, inline="always")
def _odd_parity(v):
    v ^= v >> 32
    v ^= v >> 16
    v ^= v >> 8
    v ^= v >> 4
    v ^= v >> 2
    v ^= v >> 1
    return v & 1


def _batched_pauli(states, dim, x_mask, z_mask, out_re, out_im):
    for b in prange(states.size // dim):
        base = b * dim
        re = 0.0
        im = 0.0
        for x in range(dim):
            a = states[base + (x ^ x_mask)]
            c = states[base + x]
            r = float(a.real) * c.real + float(a.imag) * c.imag
            i = float(a.real) * c.imag - float(a.imag) * c.real
            if _odd_parity(x & z_mask):
                re -= r
                im -= i
            else:
                re += r
                im += i
        out_re[b] = re
        out_im[b] = im


_batched_pauli = _build(_batched_pauli)


def batched_pauli_expectation(states, dim, x_mask, z_mask, num_y):
    """<P> for each of the states stored back to back."""
    count = states.size // dim
    re, im = np.empty(count), np.empty(count)
    _pick(_batched_pauli, states)(states, dim, x_mask, z_mask, re, im)
    phase = 1j**num_y
    return phase.real * re - phase.imag * im


def pauli_expectation(state, x_mask, z_mask, num_y) -> float:
    return float(batched_pauli_expectation(state, state.size, x_mask, z_mask, num_y)[0])
