import importlib.util

import pytest
from hypothesis import HealthCheck, settings

import ketforge as kf

# The first call of a kernel compiles it, so per-example deadlines make no sense.
settings.register_profile("ketforge", deadline=None, max_examples=40,
                          suppress_health_check=[HealthCheck.too_slow], derandomize=True)
settings.load_profile("ketforge")

KERNELS = ["numpy", "numba", "cupy-logic"]


@pytest.fixture(autouse=True)
def restore_memory_limit():
    yield
    kf.set_memory_limit(None)


def needs(*modules):
    """Skip marker for optional packages."""
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    return pytest.mark.skipif(bool(missing), reason=f"not installed: {', '.join(missing)}")
