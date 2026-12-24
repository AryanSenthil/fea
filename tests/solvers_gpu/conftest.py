"""Shared fixtures for the GPU solver tests: small scikit-fem elasticity systems, built once per session."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_cases  # noqa: E402

#: Host threads cuDSS may use for reordering in tests (the machine is shared).
TEST_THREADS = 8


@pytest.fixture(scope="session")
def block():
    """Solid 100 mm cube, 13,872 dofs, cond about 1e4, with mass."""
    return gpu_cases.block(8, with_mass=True)


@pytest.fixture(scope="session")
def plate():
    """100 x 100 x 1 mm cantilever plate, 40 x 40 x 2 elements, 97,200 dofs, cond about 1.5e10."""
    return gpu_cases.plate(40, 2)


@pytest.fixture(scope="session")
def plate_small():
    """100 x 100 x 1 mm cantilever plate, 20 x 20 x 1 elements, 14,760 dofs: small enough for SuperLU."""
    return gpu_cases.plate(20, 1)


@pytest.fixture(scope="session")
def tube():
    """Thin-walled square tube, 1 mm wall, two elements through the wall, 57,600 dofs, cond about 7e8."""
    return gpu_cases.tube(10, 20)


@pytest.fixture
def threads():
    return TEST_THREADS
