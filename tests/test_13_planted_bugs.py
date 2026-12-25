"""Level 6: break the code on purpose. A check that still passes is a useless check."""
import types

import numpy as np
import pytest

import ketforge as kf
from ketforge import noise as nz
from ketforge.backends import DensityMatrixBackend
from ketforge.kernels import numpy_kernels as good
from ketforge.verification import suite


def broken(**overrides):
    """The reference kernels with some functions replaced."""
    ns = types.SimpleNamespace(**{k: getattr(good, k) for k in dir(good) if not k.startswith("__")})
    for name, function in overrides.items():
        setattr(ns, name, function)
    return ns


def test_the_unbroken_code_passes():
    assert suite.check_kernels(good) == []
    assert suite.check_noise() == []
    assert suite.check_backends() == []


def swapped_target(state, matrix, targets, controls=()):
    good.apply_matrix(state, matrix, tuple(reversed(targets)), controls)


def transposed(state, matrix, targets, controls=()):
    good.apply_matrix(state, np.transpose(matrix), targets, controls)


def conjugated(state, matrix, targets, controls=()):
    good.apply_matrix(state, np.conj(matrix), targets, controls)


def ignores_controls(state, matrix, targets, controls=()):
    good.apply_matrix(state, matrix, targets, ())


def drops_one_control(state, target, controls=()):
    good.apply_x(state, target, tuple(controls)[1:])


def swaps_control_and_target(state, target, controls=()):
    if len(controls) == 1:
        good.apply_x(state, controls[0], (target,))
    else:
        good.apply_x(state, target, controls)


def wrong_phase_sign(state, diagonal, targets, controls=()):
    good.apply_diagonal(state, np.conj(diagonal), targets, controls)


def misses_the_last_diagonal_entry(state, diagonal, targets, controls=()):
    good.apply_diagonal(state, np.append(diagonal[:-1], 1), targets, controls)


def tiny_scale_error(state, matrix, targets, controls=()):
    good.apply_matrix(state, np.asarray(matrix) * (1 + 1e-9), targets, controls)


@pytest.mark.parametrize("bug", [
    {"apply_matrix": swapped_target}, {"apply_matrix": transposed}, {"apply_matrix": conjugated},
    {"apply_matrix": ignores_controls}, {"apply_matrix": tiny_scale_error}, {"apply_x": drops_one_control},
    {"apply_x": swaps_control_and_target}, {"apply_diagonal": wrong_phase_sign},
    {"apply_diagonal": misses_the_last_diagonal_entry},
    {"apply_swap": lambda state, a, b, controls=(): None},
], ids=lambda b: next(iter(b.values())).__name__)
def test_kernel_bugs_are_caught(bug):
    assert suite.check_kernels(broken(**bug)) != []


class ForgetsConjugate(DensityMatrixBackend):
    """Uses U rho U^T instead of U rho U^dagger."""

    def _gate(self, rho, op, noise, n):
        from ketforge.kernels import apply_gate
        apply_gate(self.kernels, rho, op.gate, tuple(t + n for t in op.targets), tuple(c + n for c in op.controls))
        apply_gate(self.kernels, rho, op.gate, op.targets, op.controls)
        for channel, qubits in noise.channels_for(op):
            self.apply_channel(rho, channel, qubits, n)


class SkipsNoise(DensityMatrixBackend):
    def apply_channel(self, *args):
        pass


class NoiseOnWrongQubit(DensityMatrixBackend):
    def apply_channel(self, rho, channel, qubits, n):
        super().apply_channel(rho, channel, tuple((q + 1) % n for q in qubits), n)


class DropsOneKraus(DensityMatrixBackend):
    def apply_channel(self, rho, channel, qubits, n):
        k = channel.kraus[:-1]
        fake = types.SimpleNamespace(superoperator=lambda: sum(np.kron(m, m.conj()) for m in k))
        self._superops.clear()
        super().apply_channel(rho, fake, qubits, n)
        self._superops.clear()


@pytest.mark.parametrize("backend", [ForgetsConjugate, SkipsNoise, NoiseOnWrongQubit, DropsOneKraus])
def test_density_matrix_bugs_are_caught(backend):
    assert suite.check_noise(backend()) != []


def test_wrong_depolarizing_convention_would_be_caught():
    """Swapping conventions changes the Bloch vector by far more than the tolerance."""
    p = 0.15
    replaced = nz.KrausChannel(nz.depolarizing(3 * p / 4).kraus)
    rho = np.diag([1.0, 0.0])
    assert np.max(np.abs(replaced.apply(rho) - nz.depolarizing(p).apply(rho))) > 0.01


def test_biased_kraus_sampling_would_be_caught(monkeypatch):
    """A trajectory engine that picks operators with fixed 50/50 odds fails the comparison."""
    from ketforge.backends import TrajectoryBackend
    from ketforge.kernels import numba_kernels as nb
    model = kf.NoiseModel().add_channel(nz.amplitude_damping(0.3))
    c = kf.Circuit(2).x(0).h(1).cx(1, 0)
    exact = kf.simulate(c, model, backend="density_matrix", observables=["IZ"]).expectations["IZ"]
    original = nb.batched_kraus

    def biased(states, dim, qubits, kraus, uniforms):
        return original(states, dim, qubits, kraus, 0.5 + uniforms / 2)

    def deviation():
        r = TrajectoryBackend().run(c, model, seed=0, trajectories=5000, observables=["IZ"])
        return abs(r.expectations["IZ"] - exact) / r.expectation_errors["IZ"]

    assert deviation() < 5
    monkeypatch.setattr(nb, "batched_kraus", biased)
    assert deviation() > 5
