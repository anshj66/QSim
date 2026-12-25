"""VQE: ground-state energy of molecular hydrogen with two qubits."""

import numpy as np

import ketforge as kf
from ketforge import algorithms as alg


def main():
    hamiltonian = kf.PauliSum(alg.H2_HAMILTONIAN)
    ansatz, count = alg.hardware_efficient_ansatz(2, layers=1)
    r = alg.vqe(hamiltonian, ansatz, np.full(count, 0.1))
    exact = hamiltonian.ground_energy()
    print(f"VQE   {r.energy:.8f} hartree after {r.evaluations} energy evaluations")
    print(f"exact {exact:.8f} hartree, difference {r.energy - exact:.1e}")
    print(f"total energy with nuclear repulsion: {r.energy + alg.H2_NUCLEAR_REPULSION:.6f} hartree")
    return r.energy - exact


if __name__ == "__main__":
    main()
