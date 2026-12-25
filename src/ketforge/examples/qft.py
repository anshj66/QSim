"""Quantum Fourier transform compared with NumPy's FFT."""

import numpy as np

import ketforge as kf
from ketforge import algorithms as alg


def main():
    psi = kf.random_state(6, seed=1)
    out = psi.evolve(alg.qft_circuit(6)).data
    # The QFT uses exp(+2 pi i jk/N)/sqrt(N), which is NumPy's inverse FFT times sqrt(N).
    expected = np.fft.ifft(psi.data, norm="ortho")
    error = float(np.max(np.abs(out - expected)))
    print(alg.qft_circuit(3).draw())
    print(f"largest difference from the FFT on 6 qubits: {error:.1e}")
    return error


if __name__ == "__main__":
    main()
