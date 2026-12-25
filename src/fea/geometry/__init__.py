"""The geometry engine: read a STEP file, check it, heal it on request, store it, describe and select its faces.

Names load on first use, so importing the package loads neither OpenCascade nor NumPy. OpenCascade and Gmsh
must never be loaded in one process. Test parts are in the subpackage ``fea.geometry.fixtures``.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # reading STEP
    "ReaderMessage": "importer", "StepData": "importer", "read_step": "importer", "read_step_default": "importer",
    "shape_map": "importer", "unit_label": "importer",
    # the gate
    "GateOptions": "gate", "failed_checks": "gate", "report_passes": "gate", "run_gate": "gate", "summarize": "gate",
    # healing
    "HealOptions": "heal", "HealResult": "heal", "heal_shape": "heal", "heal_shape_detailed": "heal",
    "changed_names": "heal", "reader_repair_records": "heal", "remap_names": "heal",
    # the workspace store
    "geometry_id": "store", "import_step": "store", "load_geometry": "store", "load_shape": "store", "require_gate": "store",
    # facts about faces and bodies
    "canonical_axis": "inspect", "describe_shape": "inspect", "face_signature": "inspect", "faces_in_order": "inspect",
    "measured_signature": "inspect", "shape_bbox": "inspect", "signature_mismatch": "inspect", "solids_in_order": "inspect",
    # choosing faces and bodies
    "check_name_rules": "select", "cross_check": "select", "describe_faces": "select", "face_distances": "select", "name_rules": "select",
    "resolve_bodies": "select", "resolve_faces": "select", "resolver_for": "select", "suggest_selectors": "select",
})
