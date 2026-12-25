import numpy as np
import pytest

import ketforge as kf
from ketforge import noise as nz
from ketforge.benchmarks.circuits import brickwork, ghz, random_circuit
from ketforge.errors import MemoryLimitError
from ketforge.verification.propagation import adjoint_transfer, propagate

MODELS = {
    "none": None,
    "depolarizing": nz.NoiseModel().add_channel(nz.depolarizing(0.03)),
    "damping": nz.NoiseModel().add_channel(nz.amplitude_damping(0.1)).add_channel(nz.phase_flip(0.05), arity=2),
    "thermal": nz.NoiseModel().add_channel(nz.thermal_relaxation(50, 40, 5, 0.1)),
    "two-qubit": nz.NoiseModel().add_channel(nz.depolarizing(0.1, 2), arity=2),
}


@pytest.mark.parametrize("name", MODELS)
def test_agrees_with_the_density_matrix(name):
    for seed in range(5):
        c = random_circuit(4, 20, seed, max_controls=1)
        c.operations = [op for op in c.operations if len(op.qubits) <= 2 or name != "two-qubit"]
        for label in ("ZIIZ", "XYZI", "IIIY"):
            exact = kf.simulate(c, MODELS[name], backend="density_matrix", observables=label).expectations[label]
            assert propagate(c, label, MODELS[name]) == pytest.approx(exact, abs=1e-12)


def test_clifford_circuits_reach_large_widths():
    n, p = 30, 0.01
    value = propagate(ghz(n), "X" * n, nz.NoiseModel().add_channel(nz.phase_flip(p), gates="cx"))
    # Every CX is followed by a Z error on both of its qubits, and each flips the parity.
    assert value == pytest.approx((1 - 2 * p) ** (2 * (n - 1)), abs=1e-12)


def test_gives_up_instead_of_approximating():
    with pytest.raises(MemoryLimitError):
        propagate(brickwork(10, 8, 1), "Z" * 10, max_terms=1000)


def test_transfer_matrix_of_the_identity_and_damping():
    np.testing.assert_allclose(adjoint_transfer([np.eye(4)]), np.eye(16), atol=1e-15)
    t = adjoint_transfer(nz.amplitude_damping(0.2).kraus)
    np.testing.assert_allclose(t[:, 3], [0.2, 0, 0, 0.8], atol=1e-15)  # Z -> (1-g) Z + g I
