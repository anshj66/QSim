import pytest

import ketforge as kf
from ketforge.errors import MemoryLimitError, UnsupportedError
from ketforge.memory import GIB, density_matrix_bytes, statevector_bytes


def test_sizes():
    assert statevector_bytes(28) == 4 * GIB
    assert density_matrix_bytes(14) == 4 * GIB


def test_huge_requests_fail_before_allocating():
    with pytest.raises(MemoryLimitError, match="60-qubit"):
        kf.zero_state(60)
    with pytest.raises(MemoryLimitError):
        kf.DensityMatrix.zero(30)
    with pytest.raises(MemoryLimitError):
        kf.DensityMatrix.from_statevector(kf.zero_state(20))


def test_default_limit_leaves_room_for_the_system():
    from ketforge.memory import physical_memory_bytes
    assert kf.get_memory_limit() <= min(8 * GIB, physical_memory_bytes() / 2)


def test_backends_respect_the_limit():
    kf.set_memory_limit(1 << 20)  # 1 MiB
    assert not kf.StateVectorBackend().supports(kf.Circuit(20).h(0))
    with pytest.raises(UnsupportedError):
        kf.simulate(kf.Circuit(20).h(0), backend="statevector")
    with pytest.raises(UnsupportedError):
        kf.simulate(kf.Circuit(10).h(0), backend="density_matrix")
    assert kf.StateVectorBackend().supports(kf.Circuit(16).h(0))
    assert not kf.StateVectorBackend().supports(kf.Circuit(17).h(0))


def test_environment_variable(monkeypatch):
    monkeypatch.setenv("KETFORGE_MEMORY_LIMIT_GB", "0.5")
    assert kf.get_memory_limit() == GIB // 2
    with pytest.raises(ValueError):
        kf.set_memory_limit(0)
