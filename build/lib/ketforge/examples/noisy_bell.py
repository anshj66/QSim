"""Bell state under depolarizing noise and readout error, solved exactly."""

import ketforge as kf
from ketforge import noise


def main():
    circuit = kf.Circuit(2, 2).h(0).cx(0, 1).measure_all()
    model = kf.NoiseModel()
    model.add_channel(noise.depolarizing(0.01), arity=1)
    model.add_channel(noise.depolarizing(0.05, 2), arity=2)
    model.add_readout_error(kf.ReadoutError(0.02, 0.04))
    r = kf.simulate(circuit, model, shots=5000, seed=3, backend="density_matrix")
    print(r)
    fidelity = kf.state_fidelity(kf.bell_state(), r.state)
    print(f"fidelity {fidelity:.4f}, purity {kf.purity(r.state):.4f}, concurrence {kf.concurrence(r.state):.4f}")
    return fidelity


if __name__ == "__main__":
    main()
