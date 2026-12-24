"""Package surfaces: every exported name resolves, and importing a package loads nothing heavy."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
HEAVY = ("numpy", "scipy", "pint", "warp", "cupy", "vtk", "h5py", "gmsh", "OCP", "duckdb", "pyarrow")
# packages whose __init__ exports are filled; add each one as its engines are integrated
PACKAGES = ["fea.core", "fea.fem", "fea.geometry", "fea.results", "fea.viz", "fea.ccx", "fea.cooling", "fea.mesh",
            "fea.nonlinear", "fea.solvers", "fea.explicit"]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_export_resolves(package):
    module = importlib.import_module(package)
    assert module.__all__, f"{package} exports nothing"
    for name in module.__all__:
        assert getattr(module, name) is not None, f"{package}.{name}"
    with pytest.raises(AttributeError):
        module.no_such_name  # noqa: B018


@pytest.mark.parametrize("package", PACKAGES)
def test_import_is_light(package):
    code = (
        f"import sys; sys.path.insert(0, r'{SRC}'); import {package}; "
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"importing {package} loaded: {out}"
