"""The public surface of ``fea.results``: complete, lazy, and one von Mises formula."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fea.results as results
from fea.core.results import FIELD_UNITS
from fea.core.results import von_mises as core_von_mises
from fea.results import derive

SRC = Path(__file__).resolve().parents[2] / "src"
HEAVY = ("numpy", "h5py", "vtk", "vtkmodules", "duckdb", "pyarrow", "scipy", "pydantic")
#: What the integration brief asks for, spelled out so a rename in a module is noticed here.
SURFACE = {
    "save_result", "load_result", "result_info", "list_results", "delete_result", "export_vtu", "load_mesh", "clean_partial",
    "fields_path", "read_vtkhdf", "read_step", "read_steps", "read_manifest", "read_mesh_arrays",
    "field", "compute_fields", "available_fields", "field_info", "von_mises", "principal_stresses", "safety_factor",
    "extreme", "top_n", "probe", "sample_line", "PointLocator", "face_integral", "face_average", "face_flux",
    "face_resultant", "volume_integral", "mass_and_centroid", "result_summary", "stress_at_singularity_note",
    "energy_history",
    "write_tables", "open_tables",
}


def _python(code: str) -> str:
    """Run code in a fresh interpreter with only ``src`` added to the path; return its output."""
    script = f"import sys; sys.path.insert(0, {str(SRC)!r})\n{code}"
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_every_name_resolves_to_its_module():
    assert set(results.__all__) == SURFACE
    assert SURFACE <= set(dir(results))
    for name in results.__all__:
        obj = getattr(results, name)
        assert callable(obj) and obj.__module__ == f"fea.results.{results._EXPORTS[name]}", name
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = results.nope
    with pytest.raises(ImportError):
        from fea.results import nope  # noqa: F401


def test_import_loads_nothing_heavy():
    """``import fea.results`` (and listing its names) must not load NumPy, HDF5, VTK, DuckDB or PyArrow."""
    code = (f"import json, fea.results\n_ = dir(fea.results), fea.results.__all__\n"
            f"print(json.dumps(sorted(m for m in {HEAVY!r} if m in sys.modules)))")
    assert json.loads(_python(code)) == []


def test_store_does_not_load_vtk_or_tables():
    """The engine process imports the store at start; it must stay free of VTK, DuckDB and PyArrow."""
    code = (f"import json\nfrom fea.results import clean_partial, load_result, field\n"
            f"print(json.dumps(sorted(m for m in {HEAVY!r} if m in sys.modules)))")
    loaded = set(json.loads(_python(code)))
    assert "numpy" in loaded  # the check itself works
    assert not loaded & {"vtk", "vtkmodules", "duckdb", "pyarrow"}


def test_one_von_mises_formula():
    """``derive.von_mises`` is the contract's formula in float64."""
    s = np.random.default_rng(3).normal(size=(500, 6)) * 1e8
    np.testing.assert_array_equal(derive.von_mises(s), core_von_mises(s))
    s32 = s.astype(np.float32)
    assert derive.von_mises(s32).dtype == np.float64
    np.testing.assert_array_equal(derive.von_mises(s32), core_von_mises(s32.astype(np.float64)))
    # independent value: 100 MPa tension with 50 MPa shear gives sqrt(100^2 + 3 * 50^2) MPa
    np.testing.assert_allclose(derive.von_mises([1e8, 0, 0, 5e7, 0, 0]), 1e8 * np.sqrt(1.75), rtol=1e-14)


def test_stored_units_come_from_the_contract():
    for name, unit in FIELD_UNITS.items():
        assert derive.field_info(name)["unit"] == unit, name
    for base in ("displacement", "reaction_force", "heat_flux"):
        for part in ("x", "y", "z", "magnitude"):
            assert derive.field_info(f"{base}.{part}")["unit"] == FIELD_UNITS[base]
    # derived fields keep their own
    assert derive.field_info("strain_energy_density")["unit"] == "J/m^3"
    assert derive.field_info("stress.triaxiality")["unit"] == "1"
