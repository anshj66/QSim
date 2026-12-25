"""Level 1: exact algebra. Skipped as a whole if SymPy is missing."""
import numpy as np
import pytest

pytest.importorskip("sympy")
from ketforge.gates import Gate, library
from ketforge.verification import symbolic


def test_every_library_gate_has_a_symbolic_definition():
    assert set(symbolic.GATES) == set(library.DEFINITIONS)


@pytest.mark.parametrize("name", sorted(symbolic.GATES))
def test_gate_is_unitary_symbolically(name):
    assert symbolic.is_unitary(name)


@pytest.mark.parametrize("name", sorted(symbolic.GATES))
def test_library_matches_symbolic_definition(name):
    for angles in [(0.7, 0.3, -1.1), (np.pi, np.pi / 2, 0.0), (-5.0, 9.0, 2.0)]:
        params = angles[: len(symbolic.PARAMETERS.get(name, ()))]
        np.testing.assert_allclose(Gate(name, params).matrix, symbolic.numeric_gate(name, params), atol=1e-15)


def test_textbook_identities():
    results = symbolic.identities()
    assert "H X H = Z" in results
    assert all(results.values()), results


@pytest.mark.parametrize("name", sorted(symbolic.CHANNELS))
def test_channel_completeness_and_bloch_law(name):
    assert symbolic.is_complete(name)
    assert symbolic.obeys_bloch_law(name)
