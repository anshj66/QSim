"""Matrix product states: 60 qubits when entanglement is low, errors when it is not."""

import ketforge as kf
from ketforge.benchmarks import brickwork, ising_trotter


def main():
    wide = ising_trotter(60, steps=5, dt=0.1)
    r = kf.MPSBackend(cutoff=1e-12).run(wide, observables="I" * 29 + "ZZ" + "I" * 29, seed=0)
    print(r)
    print(f"bond dimension {r.metadata['max_bond_dimension']}; a state vector would need 2^60 amplitudes\n")
    hard = brickwork(12, 12, seed=1)
    exact = kf.StateVectorBackend().run(hard).state
    for chi in (8, 16, 32, 64):
        m = kf.MPSBackend(max_bond=chi).run(hard, seed=0)
        actual = kf.state_fidelity(exact, m.state.to_statevector())
        print(f"random circuit, bond dimension {chi:2d}: fidelity {actual:.4f}, "
              f"predicted {m.metadata['fidelity_estimate']:.4f}, exact: {m.state_exact}")
    return actual


if __name__ == "__main__":
    main()
