"""Superdense coding: send two bits with one qubit."""

from ketforge import algorithms as alg


def main():
    received = {m: alg.send(m, shots=100, seed=0) for m in ("00", "01", "10", "11")}
    for sent, counts in received.items():
        print(f"sent {sent}, received {counts}")
    return received


if __name__ == "__main__":
    main()
