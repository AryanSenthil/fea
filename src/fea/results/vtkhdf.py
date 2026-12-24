"""Result fields on disk as VTKHDF: the HDF5 layout that VTK 9.7 and ParaView 6 read natively.

The layout is VTKHDF's temporal UnstructuredGrid with a static mesh. It was taken from the VTK
documentation ("VTKHDF file format", specification page) and checked against what VTK 9.7.2's own
``vtkHDFWriter`` writes for the same data; the tests read every file back with ``vtkHDFReader``.
Each ``ResultStep`` is one VTK time step::

    /VTKHDF                          @Version = [2, 8] (int64), @Type = "UnstructuredGrid" (fixed ASCII)
      NumberOfPoints (1,)            int64. One part, written once: the mesh is static.
      NumberOfCells (1,), NumberOfConnectivityIds (1,)
      Points (n_nodes, 3)            float64, always (coordinates are never down-cast)
      Types (n_tets,)                uint8, all 24 (VTK_QUADRATIC_TETRA)
      Connectivity (10 n_tets,)      int64, the contract's TET10 order, which is VTK's
      Offsets (n_tets + 1,)          int64
      PointData/<field>              (n_blocks * n_nodes[, ncomp]), one block of rows per step
      CellData/<field>               (n_blocks * n_tets[, ncomp])
      CellData/body_id               (n_tets,) int32, static: every step points at row 0
      FieldData/step_value           (n_steps,) float64, the step's physical value, one tuple per step
      FieldData/step_index           (n_steps,) int64, ``ResultStep.index``, one tuple per step
      Steps                          @NSteps (int64)
        Values (n_steps,)            float64 time values (see "time axis" below)
        NumberOfParts (n_steps,)     all 1
        PartOffsets, PointOffsets, CellOffsets, ConnectivityIdOffsets (n_steps,)   all 0 (static mesh)
        PointDataOffsets/<field>, CellDataOffsets/<field> (n_steps,)   first row of the step's block
        FieldDataOffsets/<field> (n_steps,), FieldDataSizes/<field> (n_steps, 2) = [components, tuples]
    /FEA                             not part of VTKHDF; VTK ignores groups outside /VTKHDF
      @format = "fea-result-fields", @format_version
      manifest                       scalar UTF-8 JSON: steps (position, index, kind, value, label, meta,
                                     time, fields) and every field's location, shape and dtypes
      Mesh/tris, tri_face, tri_tet, tri_local    the tagged TRI6 surface, so the file can rebuild a Mesh
      StepData/<position>/node_fields/<name>, .../elem_fields/<name>
                                     fields whose shape fits neither point nor cell data, e.g.
                                     ``stress_ip`` (n_tets, n_ip, 6); stored whole, nothing dropped

Rules:

* Precision: every floating field is stored as ``dtype``, float32 by default (relative rounding error at
  most 2**-24); no field is an exception. ``dtype="float64"`` stores every one of them bit for bit.
  Always float64 whatever ``dtype`` says: node coordinates, step values and every number in the JSON.
  Integer fields keep their dtype; boolean fields are stored as uint8 and read back as bool.
  Reading returns the stored dtype.
* A field missing from some steps gets one extra block of NaN (zeros for integer fields) that
  those steps point to, so VTK never shows another step's values under the wrong step.
* Tensors (``stress``, ``strain``) keep the contract's 6 components xx, yy, zz, xy, yz, zx, which
  is VTK's symmetric-tensor order. ``vtkHDFReader`` does not read component names, so each array
  carries a ``ComponentNames`` attribute for our reader and for people; ParaView's own default
  labels for 6 components (XX, YY, ZZ, XY, YZ, XZ) match the order.
* Time axis: when every step has the same kind and the values strictly increase (a set of modes,
  time points, increments), VTK time = the step value. Otherwise VTK time = the position 0..n-1,
  because VTK needs increasing, unique times. The step value is always in ``FieldData/step_value``.
* No string arrays under /VTKHDF: ``vtkHDFReader`` 9.7.2 crashed (segfault) reading temporal
  string field data in a probe, fixed or variable length. Step kinds, labels and meta live in /FEA.
* JSON is strict (see ``json_safe``): NaN and infinity become null. Field arrays keep theirs, and so does a
  step value: when it is not finite the manifest says null and the reader takes it from ``step_value``.
* Format versions: 2 added ``meta`` to the manifest's steps. Version 1 files still read (empty meta).
* Compression is gzip with the HDF5 shuffle filter, both built into every HDF5 build.
  LZF and Blosc are refused: a stock ParaView cannot decode them.
* Files are written under a temporary name and renamed when complete.
"""

from __future__ import annotations

import json
import logging
import math
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, MeshError, NotFoundError
from fea.core.mesh import VTK_QUADRATIC_TETRA, Mesh
from fea.core.results import STRESS_COMPONENTS, ResultStep

log = logging.getLogger(__name__)

FORMAT = "fea-result-fields"
FORMAT_VERSION = 2
#: The VTKHDF version stamped on the file: the one VTK 9.7.2's writer stamps on this layout.
VTKHDF_VERSION = (2, 8)
#: What floating fields are stored as unless the caller says otherwise.
DEFAULT_FLOAT_DTYPE = "float32"
#: gzip level 1..9. Measured at 500k nodes (disp+stress+strain, float32): level 1/4/9 give
#: 24.4/23.5/23.3 MB and 0.92/1.27/1.70 s to write. 4 is a middle choice; the owner may change it.
GZIP_LEVEL = 4
#: Target bytes per HDF5 chunk. Larger chunks compress better; smaller ones read faster in pieces.
CHUNK_BYTES = 1 << 20
#: Cell-data array holding the body id of each tetrahedron. Reserved: a result field may not use it.
BODY_ARRAY = "body_id"
#: Field-data arrays describing each step. Reserved names.
STEP_VALUE_ARRAY = "step_value"
STEP_INDEX_ARRAY = "step_index"
#: Component labels written as the ``ComponentNames`` attribute.
COMPONENT_NAMES: dict[str, tuple[str, ...]] = {
    "displacement": ("x", "y", "z"),
    "velocity": ("x", "y", "z"),
    "acceleration": ("x", "y", "z"),
    "reaction_force": ("x", "y", "z"),
    "heat_flux": ("x", "y", "z"),
    "stress": STRESS_COMPONENTS,
    "strain": STRESS_COMPONENTS,
    "stress_ip": STRESS_COMPONENTS,
    "strain_ip": STRESS_COMPONENTS,
}
#: The VTK "active attribute" each well-known point field is marked as.
ACTIVE_ATTRIBUTES: dict[str, str] = {"displacement": "Vectors", "stress": "Tensors", "temperature": "Scalars"}
#: Compression filters a stock ParaView build can decode.
SUPPORTED_COMPRESSION = ("gzip", None)

_RESERVED_CELL = {BODY_ARRAY}


# ----------------------------------------------------------------------------- helpers
def json_safe(obj: Any, where: str, non_finite: dict[str, str]) -> Any:
    """``obj`` as plain strict-JSON data; ``where`` names it in messages, e.g. ``steps[0].meta``.

    NaN and infinity become None, and ``non_finite`` gets one entry per value replaced: its key path and what
    it was ("nan", "inf", "-inf"). They are not rejected, because a save comes after the solve and one careless
    scalar must not cost the result. NumPy values, tuples, sets, enums, paths, dates and pydantic models
    are converted; numeric keys become text, as ``json`` does. Anything else raises ``InputError``.
    """
    if isinstance(obj, Enum):
        obj = obj.value
    if isinstance(obj, np.generic):
        obj = float(obj) if isinstance(obj, np.floating) else obj.item()
    elif isinstance(obj, np.ndarray):
        if obj.dtype.kind == "f" and np.isfinite(obj).all():
            return obj.astype(np.float64).tolist()
        obj = obj.tolist()
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        non_finite[where] = repr(obj)
        return None
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = _json_key(k, where)
            if key in out:
                raise InputError(f"{where} has two keys that are both written as {key!r} in JSON", code="not_json_safe",
                                 hint="use text keys")
            out[key] = json_safe(v, f"{where}.{key}", non_finite)
        return out
    if isinstance(obj, (set, frozenset)):
        obj = sorted(obj, key=lambda v: (type(v).__name__, v))  # a set has no order; the file must have one
    if isinstance(obj, (list, tuple)):
        return [json_safe(v, f"{where}[{i}]", non_finite) for i, v in enumerate(obj)]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, date):  # datetime included
        return obj.isoformat()
    raise InputError(f"{where} holds a {type(obj).__name__}, which cannot be stored as JSON", code="not_json_safe",
                     hint="use numbers, text, booleans, None, lists and dicts; arrays per node or element are fields")


def _json_key(key: Any, where: str) -> str:
    if isinstance(key, np.generic):
        key = key.item()
    if isinstance(key, str):
        return key
    if key is None or isinstance(key, (bool, int, float)):
        return json.dumps(key)
    raise InputError(f"{where} has a {type(key).__name__} as a key, which cannot be stored as JSON",
                     code="not_json_safe", hint="use text keys")


def load_strict_json(text: str) -> Any:
    """Parse JSON; the NaN and Infinity tokens that format version 1 could write are read as None."""
    return json.loads(text, parse_constant=lambda _token: None)


def warn_non_finite(what: Any, non_finite: Mapping[str, str]) -> None:
    """Log which JSON values of ``what`` were NaN or infinite and are stored as null."""
    if non_finite:
        log.warning("%s: stored as null because JSON has no NaN or infinity: %s", what,
                    ", ".join(f"{k} ({v})" for k, v in non_finite.items()))


def _chunks(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    per_row = itemsize * int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else itemsize
    rows = max(1, min(max(shape[0], 1), CHUNK_BYTES // max(per_row, 1)))
    return (rows, *[max(1, s) for s in shape[1:]])


def _check_name(name: str) -> None:
    if not name or "/" in name or "." in name:
        raise InputError(
            f"field name {name!r} cannot be stored", code="bad_field_name",
            hint="VTKHDF field names must be non-empty and contain no '/' or '.'",
        )


def _stored_dtype(arr: np.ndarray, float_dtype: np.dtype) -> np.dtype:
    if arr.dtype == np.bool_:
        return np.dtype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        return float_dtype
    if np.issubdtype(arr.dtype, np.integer):
        return arr.dtype
    raise InputError(f"field dtype {arr.dtype} cannot be stored", code="bad_field_dtype",
                     hint="store real floating, integer or boolean arrays")


class _FieldPlan:
    """Where one field goes and which steps have it."""

    def __init__(self, name: str, kind: str, location: str, trailing: tuple[int, ...], dtype: np.dtype, stored: np.dtype):
        self.name, self.kind, self.location = name, kind, location
        self.trailing, self.dtype, self.stored = trailing, dtype, stored
        self.steps: list[int] = []

    def info(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "shape": list(self.trailing),
            "dtype": str(self.dtype),
            "stored_dtype": str(self.stored),
            "components": list(COMPONENT_NAMES[self.name]) if self.labelled() else None,
            "steps": list(self.steps),
        }

    def labelled(self) -> bool:
        names = COMPONENT_NAMES.get(self.name)
        return names is not None and len(self.trailing) >= 1 and self.trailing[-1] == len(names)


def _plan_fields(mesh: Mesh, steps: Sequence[ResultStep], float_dtype: np.dtype) -> tuple[dict[str, _FieldPlan], dict[str, _FieldPlan]]:
    plans: dict[str, dict[str, _FieldPlan]] = {"node": {}, "elem": {}}
    sizes = {"node": mesh.n_nodes, "elem": mesh.n_tets}
    for pos, step in enumerate(steps):
        for kind, fields in (("node", step.node_fields), ("elem", step.elem_fields)):
            for name, value in fields.items():
                _check_name(name)
                arr = np.asarray(value)
                if arr.ndim == 0 or arr.shape[0] != sizes[kind]:
                    raise InputError(
                        f"step {pos} {kind} field {name!r} has shape {arr.shape}; the first axis must be {sizes[kind]}",
                        code="field_shape", hint=f"{kind} fields have one row per {'node' if kind == 'node' else 'tetrahedron'}",
                    )
                if kind == "elem" and name in _RESERVED_CELL:
                    raise InputError(f"element field name {name!r} is reserved", code="bad_field_name")
                trailing = tuple(int(s) for s in arr.shape[1:])
                plan = plans[kind].get(name)
                if plan is None:
                    location = ("point" if kind == "node" else "cell") if arr.ndim <= 2 else "extra"
                    plan = _FieldPlan(name, kind, location, trailing, arr.dtype, _stored_dtype(arr, float_dtype))
                    plans[kind][name] = plan
                elif plan.trailing != trailing:
                    raise InputError(
                        f"{kind} field {name!r} has shape {arr.shape} in step {pos} but trailing shape {plan.trailing} elsewhere",
                        code="field_shape", hint="a field keeps one shape across steps",
                    )
                else:
                    stored = _stored_dtype(arr, float_dtype)
                    if stored != plan.stored:
                        plan.stored = np.result_type(plan.stored, stored)
                        plan.dtype = np.result_type(plan.dtype, arr.dtype)
                plan.steps.append(pos)
    return plans["node"], plans["elem"]


def _time_values(steps: Sequence[ResultStep], time_axis: str) -> tuple[np.ndarray, str]:
    positions = np.arange(len(steps), dtype=np.float64)
    values = np.array([float(s.value) for s in steps], dtype=np.float64)
    usable = (
        len(steps) > 0
        and len({s.kind for s in steps}) == 1
        and bool(np.all(np.isfinite(values)))
        and bool(np.all(np.diff(values) > 0))
    )
    if time_axis == "position":
        return positions, "position"
    if time_axis == "value":
        if not usable:
            raise InputError("step values cannot serve as VTK time", code="bad_time_axis",
                             hint="VTK time must strictly increase and all steps must share one kind; use time_axis='auto'")
        return values, "value"
    if time_axis != "auto":
        raise InputError(f"unknown time_axis {time_axis!r}", hint="use 'auto', 'value' or 'position'")
    return (values, "value") if usable else (positions, "position")


def _create(group, name: str, data: np.ndarray, compression: str | None, **kw):
    data = np.ascontiguousarray(data)
    if compression is None or data.size == 0:
        return group.create_dataset(name, data=data, **kw)
    return group.create_dataset(
        name, data=data, chunks=_chunks(data.shape, data.dtype.itemsize),
        compression="gzip", compression_opts=GZIP_LEVEL, shuffle=True, **kw,
    )


def _create_empty(group, name: str, shape: tuple[int, ...], dtype: np.dtype, compression: str | None):
    if compression is None:
        return group.create_dataset(name, shape=shape, dtype=dtype)
    return group.create_dataset(
        name, shape=shape, dtype=dtype, chunks=_chunks(shape, np.dtype(dtype).itemsize),
        compression="gzip", compression_opts=GZIP_LEVEL, shuffle=True,
    )


def _set_ascii_attr(obj, name: str, text: str) -> None:
    obj.attrs.create(name, np.bytes_(text.encode("ascii")))


# ----------------------------------------------------------------------------- write
def write_vtkhdf(
    path: str | Path,
    mesh: Mesh,
    steps: Sequence[ResultStep],
    *,
    dtype: str | np.dtype = DEFAULT_FLOAT_DTYPE,
    compression: str | None = "gzip",
    time_axis: str = "auto",
) -> Path:
    """Write the mesh once and every step's fields as one VTKHDF file; return its path."""
    import h5py

    path = Path(path)
    float_dtype = np.dtype(dtype)
    if not np.issubdtype(float_dtype, np.floating):
        raise InputError(f"dtype must be a floating type, not {float_dtype}", hint="use 'float32' or 'float64'")
    if compression not in SUPPORTED_COMPRESSION:
        raise InputError(
            f"compression {compression!r} is not supported", code="bad_compression",
            hint="use 'gzip' (or None); LZF and Blosc are not readable by a stock ParaView",
        )
    if mesh.tets.ndim != 2 or mesh.tets.shape[1] != 10:
        raise MeshError("write_vtkhdf needs a TET10 mesh (n_tets, 10)")
    steps = list(steps)
    node_plans, elem_plans = _plan_fields(mesh, steps, float_dtype)
    times, axis_used = _time_values(steps, time_axis)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.partial")
    try:
        with h5py.File(tmp, "w") as f:
            _write_geometry(f, mesh, compression)
            vtk = f["VTKHDF"]
            point_offsets = _write_block_fields(vtk.require_group("PointData"), node_plans, steps, "node", mesh.n_nodes, compression)
            cell_offsets = _write_block_fields(vtk.require_group("CellData"), elem_plans, steps, "elem", mesh.n_tets, compression)
            _write_steps(vtk, steps, times, point_offsets, cell_offsets)
            non_finite = _write_fea_group(f, mesh, steps, node_plans, elem_plans, times, axis_used, float_dtype, compression)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    warn_non_finite(path, non_finite)
    log.debug("wrote %s: %d steps, %d nodes, %d tets", path, len(steps), mesh.n_nodes, mesh.n_tets)
    return path


def _write_geometry(f, mesh: Mesh, compression: str | None) -> None:
    vtk = f.create_group("VTKHDF")
    vtk.attrs.create("Version", np.array(VTKHDF_VERSION, dtype=np.int64))
    _set_ascii_attr(vtk, "Type", "UnstructuredGrid")
    n_tets = mesh.n_tets
    vtk.create_dataset("NumberOfPoints", data=np.array([mesh.n_nodes], dtype=np.int64))
    vtk.create_dataset("NumberOfCells", data=np.array([n_tets], dtype=np.int64))
    vtk.create_dataset("NumberOfConnectivityIds", data=np.array([10 * n_tets], dtype=np.int64))
    _create(vtk, "Points", mesh.nodes.astype(np.float64, copy=False), compression)
    _create(vtk, "Types", np.full(n_tets, VTK_QUADRATIC_TETRA, dtype=np.uint8), compression)
    _create(vtk, "Connectivity", mesh.tets.astype(np.int64).ravel(), compression)
    _create(vtk, "Offsets", np.arange(0, 10 * n_tets + 1, 10, dtype=np.int64), compression)
    cell = vtk.create_group("CellData")
    _create(cell, BODY_ARRAY, mesh.tet_body.astype(np.int32), compression)
    vtk.create_group("PointData")
    vtk.create_group("FieldData")


def _write_block_fields(group, plans: dict[str, _FieldPlan], steps, kind: str, n_rows: int, compression) -> dict[str, np.ndarray]:
    """Write each point- or cell-located field as stacked step blocks; return per-step row offsets."""
    offsets: dict[str, np.ndarray] = {}
    for name, plan in plans.items():
        if plan.location == "extra":
            continue
        present = set(plan.steps)
        has_gap = len(present) < len(steps)
        n_blocks = len(plan.steps) + (1 if has_gap else 0)
        ds = _create_empty(group, name, (n_blocks * n_rows, *plan.trailing), plan.stored, compression)
        names = COMPONENT_NAMES.get(name)
        if plan.labelled() and names:
            ds.attrs.create("ComponentNames", np.array([c.encode("ascii") for c in names]))
        if kind == "node" and name in ACTIVE_ATTRIBUTES:
            _set_ascii_attr(ds, "Attribute", ACTIVE_ATTRIBUTES[name])
        step_off = np.zeros(len(steps), dtype=np.int64)
        gap_row = len(plan.steps) * n_rows
        block = 0
        for pos, step in enumerate(steps):
            if pos in present:
                fields = step.node_fields if kind == "node" else step.elem_fields
                ds[block * n_rows:(block + 1) * n_rows] = np.asarray(fields[name]).astype(plan.stored, copy=False)
                step_off[pos] = block * n_rows
                block += 1
            else:
                step_off[pos] = gap_row
        if has_gap:
            fill = np.nan if np.issubdtype(plan.stored, np.floating) else 0
            ds[gap_row:gap_row + n_rows] = np.full((n_rows, *plan.trailing), fill, dtype=plan.stored)
        offsets[name] = step_off
    return offsets


def _write_steps(vtk, steps, times: np.ndarray, point_offsets, cell_offsets) -> None:
    n = len(steps)
    field = vtk["FieldData"]
    if n == 0:
        return
    field.create_dataset(STEP_VALUE_ARRAY, data=np.array([float(s.value) for s in steps], dtype=np.float64))
    field.create_dataset(STEP_INDEX_ARRAY, data=np.array([int(s.index) for s in steps], dtype=np.int64))
    st = vtk.create_group("Steps")
    st.attrs.create("NSteps", np.int64(n))
    st.create_dataset("Values", data=times.astype(np.float64))
    st.create_dataset("NumberOfParts", data=np.ones(n, dtype=np.int64))
    for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
        st.create_dataset(name, data=np.zeros(n, dtype=np.int64))
    pdo = st.create_group("PointDataOffsets")
    for name, off in point_offsets.items():
        pdo.create_dataset(name, data=off)
    cdo = st.create_group("CellDataOffsets")
    cdo.create_dataset(BODY_ARRAY, data=np.zeros(n, dtype=np.int64))
    for name, off in cell_offsets.items():
        cdo.create_dataset(name, data=off)
    fdo = st.create_group("FieldDataOffsets")
    fds = st.create_group("FieldDataSizes")
    for name in (STEP_VALUE_ARRAY, STEP_INDEX_ARRAY):
        fdo.create_dataset(name, data=np.arange(n, dtype=np.int64))
        fds.create_dataset(name, data=np.tile(np.array([1, 1], dtype=np.int64), (n, 1)))


def _write_fea_group(f, mesh: Mesh, steps, node_plans, elem_plans, times, axis_used: str, float_dtype, compression) -> dict[str, str]:
    """Write the ``/FEA`` group; return the JSON values that were NaN or infinite (see ``json_safe``)."""
    import h5py

    fea = f.create_group("FEA")
    fea.attrs["format"] = FORMAT
    fea.attrs["format_version"] = FORMAT_VERSION
    msh = fea.create_group("Mesh")
    for name in ("tris", "tri_face", "tri_tet", "tri_local"):
        _create(msh, name, getattr(mesh, name), compression)
    for pos, step in enumerate(steps):
        for kind, plans, fields in (("node", node_plans, step.node_fields), ("elem", elem_plans, step.elem_fields)):
            for name, plan in plans.items():
                if plan.location == "extra" and name in fields:
                    grp = fea.require_group(f"StepData/{pos}/{kind}_fields")
                    ds = _create(grp, name, np.asarray(fields[name]).astype(plan.stored, copy=False), compression)
                    if plan.labelled():
                        ds.attrs.create("ComponentNames", np.array([c.encode("ascii") for c in COMPONENT_NAMES[name]]))
    non_finite: dict[str, str] = {}
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "vtkhdf_version": list(VTKHDF_VERSION),
        "n_nodes": mesh.n_nodes,
        "n_tets": mesh.n_tets,
        "float_dtype": str(float_dtype),
        "compression": compression,
        "time_axis": axis_used,
        "mesh": {"content_hash": mesh.content_hash(), "meta": json_safe(mesh.meta, "mesh.meta", non_finite),
                 "has_surface": True},
        "steps": [
            {
                "position": pos,
                "index": int(s.index),
                "kind": s.kind,
                "value": float(s.value) if math.isfinite(s.value) else None,  # null: read it from step_value
                "label": s.label,
                "meta": json_safe(s.meta, f"steps[{pos}].meta", non_finite),
                "time": float(times[pos]),
                "node_fields": list(s.node_fields),
                "elem_fields": list(s.elem_fields),
            }
            for pos, s in enumerate(steps)
        ],
        "node_fields": {name: p.info() for name, p in node_plans.items()},
        "elem_fields": {name: p.info() for name, p in elem_plans.items()},
    }
    fea.create_dataset("manifest", data=json.dumps(manifest, allow_nan=False), dtype=h5py.string_dtype("utf-8"))
    return non_finite


# ----------------------------------------------------------------------------- read
def _open(path: str | Path):
    import h5py

    path = Path(path)
    if not path.is_file():
        raise NotFoundError(f"no result field file at {path}", code="not_found")
    try:
        return h5py.File(path, "r")
    except OSError as exc:
        raise FeaError(f"cannot open {path} as HDF5: {exc}", code="bad_result_file") from exc


def _manifest(f) -> dict[str, Any]:
    if "FEA/manifest" not in f:
        raise InputError(f"{f.filename} has no /FEA/manifest; it was not written by fea.results",
                         code="bad_result_file")
    manifest = load_strict_json(f["FEA/manifest"].asstr()[()])
    if manifest.get("format") != FORMAT or int(manifest.get("format_version", 0)) > FORMAT_VERSION:
        raise InputError(f"{f.filename}: unsupported result format {manifest.get('format')!r} "
                         f"version {manifest.get('format_version')}", code="bad_result_file",
                         hint="this file was written by a newer fea; update fea to read it")
    for step in manifest["steps"]:
        step.setdefault("meta", {})  # version 1 had none
    return manifest


def read_manifest(path: str | Path) -> dict[str, Any]:
    """The file's JSON manifest: steps, and every field's location, shape and dtypes."""
    with _open(path) as f:
        return _manifest(f)


def _read_mesh_arrays(f, manifest: dict[str, Any]) -> dict[str, Any]:
    vtk = f["VTKHDF"]
    n_tets = int(manifest["n_tets"])
    types = vtk["Types"][...]
    offsets = vtk["Offsets"][...]
    if types.size and (np.any(types != VTK_QUADRATIC_TETRA) or np.any(np.diff(offsets) != 10)):
        raise MeshError(f"{f.filename} holds cells other than TET10", code="bad_result_file")
    out: dict[str, Any] = {
        "nodes": vtk["Points"][...].astype(np.float64, copy=False),
        "tets": vtk["Connectivity"][...].reshape(n_tets, 10).astype(np.int32),
        "tet_body": vtk[f"CellData/{BODY_ARRAY}"][:n_tets].astype(np.int32),
    }
    msh = f["FEA/Mesh"]
    for name in ("tris", "tri_face", "tri_tet", "tri_local"):
        out[name] = msh[name][...]
    out["meta"] = manifest["mesh"].get("meta", {})
    return out


def _position(manifest: dict[str, Any], index: int) -> int:
    n = len(manifest["steps"])
    pos = index + n if index < 0 else index
    if not 0 <= pos < n:
        raise NotFoundError(f"step {index} does not exist; the file has {n} step(s)", code="unknown_step")
    return pos


def _check_fields(manifest: dict[str, Any], fields: Iterable[str] | None) -> set[str] | None:
    if fields is None:
        return None
    wanted = {fields} if isinstance(fields, str) else set(fields)
    known = set(manifest["node_fields"]) | set(manifest["elem_fields"])
    unknown = wanted - known
    if unknown:
        raise NotFoundError(f"unknown field(s) {sorted(unknown)}", code="unknown_field",
                            hint=f"fields in this result: {sorted(known)}")
    return wanted


def _read_one(f, manifest: dict[str, Any], pos: int, wanted: set[str] | None) -> ResultStep:
    info = manifest["steps"][pos]
    vtk = f["VTKHDF"]
    value = vtk[f"FieldData/{STEP_VALUE_ARRAY}"][pos] if info["value"] is None else info["value"]
    step = ResultStep(index=int(info["index"]), kind=info["kind"], value=float(value), label=info["label"], meta=info["meta"])
    for kind, n_rows, group, off_group, target in (
        ("node", int(manifest["n_nodes"]), "PointData", "PointDataOffsets", step.node_fields),
        ("elem", int(manifest["n_tets"]), "CellData", "CellDataOffsets", step.elem_fields),
    ):
        plans = manifest[f"{kind}_fields"]
        for name in info[f"{kind}_fields"]:
            if wanted is not None and name not in wanted:
                continue
            plan = plans[name]
            if plan["location"] == "extra":
                arr = f[f"FEA/StepData/{pos}/{kind}_fields/{name}"][...]
            else:
                start = int(vtk[f"Steps/{off_group}/{name}"][pos])
                arr = vtk[f"{group}/{name}"][start:start + n_rows]
            if plan["dtype"] == "bool":
                arr = arr.astype(bool)
            target[name] = arr
    return step


def read_step(path: str | Path, index: int, fields: Iterable[str] | None = None, *, manifest: dict[str, Any] | None = None) -> ResultStep:
    """Load one step (by position, negative counts from the end), optionally only some fields.

    Someone who reads many fields one by one passes ``manifest=read_manifest(path)``: parsing it costs more than
    reading a small field. It is not changed, and it must be of this file.
    """
    with _open(path) as f:
        manifest = _manifest(f) if manifest is None else manifest
        return _read_one(f, manifest, _position(manifest, index), _check_fields(manifest, fields))


def read_steps(path: str | Path, indices: Iterable[int] | None = None, fields: Iterable[str] | None = None) -> list[ResultStep]:
    """Load several steps (all by default) with one open of the file."""
    with _open(path) as f:
        manifest = _manifest(f)
        wanted = _check_fields(manifest, fields)
        positions = range(len(manifest["steps"])) if indices is None else [_position(manifest, i) for i in indices]
        return [_read_one(f, manifest, p, wanted) for p in positions]


def read_mesh_arrays(path: str | Path) -> dict[str, Any]:
    """The mesh stored in the file, as keyword arguments for ``Mesh(**arrays)``."""
    with _open(path) as f:
        return _read_mesh_arrays(f, _manifest(f))


def read_vtkhdf(path: str | Path) -> tuple[dict[str, Any], list[ResultStep]]:
    """Read the whole file: ``(mesh_arrays, steps)``; ``Mesh(**mesh_arrays)`` rebuilds the mesh."""
    with _open(path) as f:
        manifest = _manifest(f)
        mesh_arrays = _read_mesh_arrays(f, manifest)
        steps = [_read_one(f, manifest, p, None) for p in range(len(manifest["steps"]))]
    return mesh_arrays, steps
