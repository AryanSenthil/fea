"""Results: keep them on disk, derive fields from them, ask questions about them.

* Store (``store``): ``save_result``, ``load_result``, ``result_info``, ``list_results``, ``delete_result``,
  ``export_vtu``, ``load_mesh``, ``fields_path``, ``clean_partial``.
* The VTKHDF field file (``vtkhdf``): ``read_vtkhdf``, ``read_manifest``, ``read_mesh_arrays``, ``read_step``,
  ``read_steps``.
* Derived fields by name (``derive``): ``field``, ``compute_fields``, ``available_fields``, ``field_info``,
  ``von_mises``, ``principal_stresses``, ``safety_factor``.
* Queries on a mesh and its arrays (``query``): ``extreme``, ``top_n``, ``probe``, ``sample_line``, ``PointLocator``,
  ``face_*``, ``volume_integral``, ``mass_and_centroid``, ``result_summary``, ``energy_history``,
  ``stress_at_singularity_note``.
* The loads of a stored study in words (module ``loads``): ``main_load``, ``critical_load``.
* SQL tables (``tables``): ``write_tables``, ``open_tables``.

The names are loaded on first use: ``import fea.results`` costs nothing and pulls in no NumPy, h5py, VTK, DuckDB or
PyArrow. The modules hold more (helpers, named constants); import from them directly when you need it.
"""

from importlib import import_module

_EXPORTS = {
    "clean_partial": "store", "delete_result": "store", "export_vtu": "store", "fields_path": "store",
    "list_results": "store", "load_mesh": "store", "load_result": "store", "result_info": "store",
    "save_result": "store",
    "read_manifest": "vtkhdf", "read_mesh_arrays": "vtkhdf", "read_step": "vtkhdf", "read_steps": "vtkhdf",
    "read_vtkhdf": "vtkhdf",
    "available_fields": "derive", "compute_fields": "derive", "field": "derive", "field_info": "derive",
    "principal_stresses": "derive", "safety_factor": "derive", "von_mises": "derive",
    "PointLocator": "query", "energy_history": "query", "extreme": "query", "face_average": "query", "face_flux": "query",
    "face_integral": "query", "face_resultant": "query", "mass_and_centroid": "query", "probe": "query",
    "result_summary": "query", "sample_line": "query", "stress_at_singularity_note": "query", "top_n": "query",
    "volume_integral": "query",
    "open_tables": "tables", "write_tables": "tables",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fea.results' has no attribute '{name}'")
    value = getattr(import_module(f"fea.results.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
