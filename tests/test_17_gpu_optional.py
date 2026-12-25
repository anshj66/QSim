"""GPU behaviour that can be checked with or without a GPU."""

import numpy as np
import pytest

import ketforge as kf
from ketforge.benchmarks.circuits import random_circuit
from ketforge.kernels.cupy_kernels import gpu_available

gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device with CuPy")


@pytest.mark.skipif(gpu_available(), reason="a GPU is present")
def test_a_missing_gpu_falls_back_and_says_so():
    c = random_circuit(5, 20, 1)
    r = kf.StateVectorBackend(device="gpu").run(c, seed=0)
    assert "GPU requested but" in r.metadata["fallback"]
    np.testing.assert_array_equal(r.state.data, kf.StateVectorBackend().run(c, seed=0).state.data)


def test_importing_ketforge_does_not_import_cupy():
    import subprocess
    import sys

    code = "import sys, ketforge; sys.exit('cupy' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.gpu
@gpu
@pytest.mark.parametrize("seed", range(5))
def test_gpu_matches_cpu(seed):
    c = random_circuit(8, 60, seed)
    on_gpu = kf.StateVectorBackend(device="gpu").run(c)
    assert "fallback" not in on_gpu.metadata
    np.testing.assert_allclose(on_gpu.state.data, kf.StateVectorBackend().run(c).state.data, atol=1e-12)
