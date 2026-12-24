"""Fixtures for the GPU assembly tests. Every test module here is marked ``gpu``."""

import pytest

from fea.core.materials import Material, get_material


@pytest.fixture(scope="session")
def steel() -> dict[int, Material]:
    return {1: get_material("steel")}


@pytest.fixture(scope="session")
def two_materials() -> dict[int, Material]:
    return {1: get_material("steel"), 2: get_material("aluminum_6061_t6")}


@pytest.fixture(autouse=True, scope="module")
def _release_gpu_memory():
    """Give pooled device memory back after each test module; other builders share the cards."""
    yield
    from fea.fem.gpu import release_device_memory

    release_device_memory()
