"""Level 5: comparison with other simulators, after converting conventions."""
import math

import numpy as np
import pytest
from conftest import needs

import ketforge as kf
from ketforge import noise as nz
from ketforge.benchmarks.circuits import brickwork, qft, random_circuit

pytestmark = pytest.mark.external


@needs("qiskit")
@pytest.mark.parametrize("seed", range(12))
def test_states_match_qiskit(seed):
    from ketforge.verification.external import qiskit_state
    c = random_circuit(5, 30, seed)
    np.testing.assert_allclose(kf.simulate(c, backend="statevector").state.data, qiskit_state(c), atol=1e-12)


@needs("cirq")
@pytest.mark.parametrize("seed", range(12))
def test_states_match_cirq(seed):
    from ketforge.verification.external import cirq_state
    c = random_circuit(5, 30, seed)
    np.testing.assert_allclose(kf.simulate(c, backend="statevector").state.data, cirq_state(c), atol=1e-7)


@needs("qiskit", "qiskit_aer")
def test_noisy_density_matrix_matches_aer():
    from qiskit_aer import AerSimulator
    from qiskit_aer import noise as an
    from ketforge.verification.external import to_qiskit
    c = brickwork(4, 5, seed=3)
    gamma, p = 0.04, 0.03
    model = kf.NoiseModel.uniform(nz.amplitude_damping(gamma), nz.depolarizing(p, 2))
    aer_model = an.NoiseModel()
    aer_model.add_all_qubit_quantum_error(an.amplitude_damping_error(gamma), ["u"])
    # Aer's parameter replaces the state with I/4; ours is the total Pauli error probability.
    aer_model.add_all_qubit_quantum_error(an.depolarizing_error(p * 16 / 15, 2), ["cz"])
    qc = to_qiskit(c)
    qc.save_density_matrix()
    theirs = AerSimulator(method="density_matrix", noise_model=aer_model, basis_gates=["u", "cz"]).run(
        qc, optimization_level=0).result().data()["density_matrix"]
    ours = kf.simulate(c, model, backend="density_matrix").state.matrix
    np.testing.assert_allclose(ours, np.asarray(theirs), atol=1e-12)


@needs("qiskit")
def test_thermal_relaxation_matches_aer_when_available():
    pytest.importorskip("qiskit_aer")
    from qiskit.quantum_info import SuperOp
    from qiskit_aer.noise import thermal_relaxation_error
    for t1, t2, t, pe in ((50, 70, 12, 0.0), (50, 30, 5, 0.0), (50, 40, 5, 0.1), (20, 40, 7, 0.0)):
        theirs = SuperOp(thermal_relaxation_error(t1, t2, t, pe)).data  # column-stacking convention
        ours = nz.thermal_relaxation(t1, t2, t, pe)
        rho = kf.random_state(1, 4).data
        rho = np.outer(rho, rho.conj())
        out = (theirs @ rho.reshape(-1, order="F")).reshape(2, 2, order="F")
        np.testing.assert_allclose(ours.apply(rho), out, atol=1e-10)


@needs("qiskit")
def test_qasm_files_are_accepted_by_qiskit():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from ketforge.circuit import qasm
    c = kf.Circuit(3).h(0).cx(0, 1).ccx(0, 1, 2).rz(0.25, 1).cp(math.pi / 8, 0, 2).u(0.1, 0.2, 0.3, 1).swap(0, 2).crz(0.4, 1, 2)
    theirs = Statevector(QuantumCircuit.from_qasm_str(qasm.dumps(c))).data
    ours = kf.simulate(c, backend="statevector").state.data
    assert abs(np.vdot(theirs, ours)) == pytest.approx(1)


@needs("cotengra")
def test_contraction_matches_cotengra():
    import cotengra as ctg
    from ketforge.backends.tensor_network import TensorNetwork, amplitude
    c = brickwork(8, 4, seed=2)
    network, wires = TensorNetwork.from_circuit(c)
    label = "01101001"
    for q, w in enumerate(wires):
        bit = int(label[7 - q])
        network.add([1 - bit, bit], (w,))
    symbols = [tuple(map(str, ix)) for ix in network.indices]
    theirs = complex(ctg.array_contract(network.arrays, symbols, ()))
    assert amplitude(c, label) == pytest.approx(theirs, abs=1e-13)
    assert theirs == pytest.approx(kf.simulate(c, backend="statevector").state.amplitude(label), abs=1e-13)


@needs("qiskit")
def test_qft_matches_qiskit_convention():
    from ketforge.verification.external import qiskit_state
    c = qft(5, seed=3)
    np.testing.assert_allclose(kf.simulate(c, backend="statevector").state.data, qiskit_state(c), atol=1e-13)
