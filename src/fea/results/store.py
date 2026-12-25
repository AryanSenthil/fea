"""The result store: one directory per result under ``<workspace>/results/<result_id>/``.

Each result directory holds ``result.json`` (study, summary, checks, assumptions, confidence card,
provenance, the step list with each step's meta, and the field catalog; cheap to read) and
``fields.vtkhdf`` (the mesh and every field, see ``fea.results.vtkhdf``). The workspace's SQLite catalog
is the system of record and is owned by the engine; this module only writes and reads files.

``save_result`` then ``load_result`` gives the same ``ResultSet`` back, with two limits:

* Precision: every floating field is stored as float32 unless ``dtype="float64"``, which is bit-exact.
  Everything else (coordinates, step values, all numbers in ``result.json``) is always float64.
* ``result.json`` is strict JSON. NaN and infinity in the study, summary, step meta, checks (details
  included), confidence card or provenance are stored as null and load as None; ``non_finite`` in the file
  lists the key path and the original value of each, and a warning names them. Tuples come back as lists.

Format version 2 added ``confidence``, the steps' ``meta`` and ``non_finite``; version 1 still loads.

Atomicity: a result is assembled in a hidden sibling directory ``results/.<result_id>.<hex>.partial``
and renamed into place as the last step, so a crash never leaves a directory that looks complete.
``list_results`` ignores hidden directories; ``clean_partial`` removes leftovers, those of ``results.tables``
(``results/<result_id>/.tables.<hex>.partial``) included.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, NotFoundError
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Check, ConfidenceCard, Provenance, ResultSet
from fea.core.workspace import Workspace, file_sha256, new_id
from fea.results import vtkhdf

log = logging.getLogger(__name__)

RESULT_FORMAT = "fea-result"
RESULT_FORMAT_VERSION = 2
RESULT_JSON = "result.json"
FIELDS_FILE = "fields.vtkhdf"
#: Prefix of new result ids.
RESULT_ID_PREFIX = "res"
#: Suffix of directories being written or deleted; such directories are never listed.
PARTIAL_SUFFIX = ".partial"
#: Inside a result directory: Parquet tables that ``results.tables`` was writing or replacing.
TABLES_PARTIAL_GLOB = f".tables.*{PARTIAL_SUFFIX}"
#: Windows can refuse a rename for a moment while a scanner holds a new file. Retry this often.
RENAME_ATTEMPTS = 20
RENAME_DELAY_S = 0.05

#: A result id as the store writes it: lower-case letters, digits, '_' and '-'. Windows finds a folder whatever the case of its
#: name, so an id in capitals would open the result while everything that guards it compares ids as text.
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,127}$")


def _ws(workspace: Workspace | str | Path) -> Workspace:
    return workspace if isinstance(workspace, Workspace) else Workspace(Path(workspace))


def _check_id(result_id: str) -> str:
    if isinstance(result_id, str) and _ID_RE.fullmatch(result_id):
        return result_id
    written = result_id.strip().lower() if isinstance(result_id, str) else ""
    if _ID_RE.fullmatch(written):
        raise InputError(f"invalid result id {result_id!r}: an id is written in lower case, with nothing around it", code="bad_result_id",
                         hint=f"write '{written}'; results.list shows the stored ones")
    raise InputError(f"invalid result id {result_id!r}", code="bad_result_id",
                     hint="ids look like 'res_3f9a1c2b7d': lower-case letters, digits, '_' and '-'; results.list shows the stored ones")


def _rename(src: Path, dst: Path) -> None:
    """``os.replace`` with a short retry for transient Windows sharing violations."""
    for attempt in range(RENAME_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == RENAME_ATTEMPTS - 1:
                raise
            time.sleep(RENAME_DELAY_S)


def _dump_json(obj: Any, path: Path) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _field_catalog(manifest: dict[str, Any], n_nodes: int, n_tets: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind, n_rows in (("node", n_nodes), ("elem", n_tets)):
        for name, info in manifest[f"{kind}_fields"].items():
            out.setdefault(f"{kind}_fields", {})[name] = {
                "shape": [n_rows, *info["shape"]],
                "dtype": info["dtype"],
                "stored_dtype": info["stored_dtype"],
                "location": info["location"],
                "components": info["components"],
                "steps": info["steps"],
            }
    out.setdefault("node_fields", {})
    out.setdefault("elem_fields", {})
    return out


def _json_parts(result: ResultSet) -> dict[str, Any]:
    """Everything of the result that goes into ``result.json`` apart from the step list, as strict JSON."""
    non_finite: dict[str, str] = {}
    parts = {
        name: vtkhdf.json_safe(value, name, non_finite)
        for name, value in (
            ("study", result.study), ("summary", result.summary), ("checks", result.checks),
            ("assumptions", result.assumptions), ("confidence", result.confidence), ("provenance", result.provenance),
        )
    }
    parts["non_finite"] = non_finite
    return parts


# ----------------------------------------------------------------------------- write
def save_result(
    workspace: Workspace | str | Path,
    result: ResultSet,
    mesh: Mesh,
    *,
    result_id: str | None = None,
    mesh_id: str | None = None,
    dtype: str = vtkhdf.DEFAULT_FLOAT_DTYPE,
    overwrite: bool = False,
) -> str:
    """Write ``result.json`` and ``fields.vtkhdf`` for one result atomically; return the result id.

    ``dtype`` is what floating fields are stored as: "float32", or "float64" for a bit-exact copy.
    """
    ws = _ws(workspace)
    result_id = _check_id(new_id(RESULT_ID_PREFIX) if result_id is None else result_id)
    results_root = ws.root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    final = ws.result_dir(result_id)
    if final.exists() and not overwrite:
        raise InputError(f"result {result_id} already exists", code="result_exists",
                         hint="pass overwrite=True or choose another result_id")
    parts = _json_parts(result)  # before the large write, so data JSON cannot hold fails at once
    non_finite = parts["non_finite"]
    steps = []
    for pos, s in enumerate(result.steps):
        if not math.isfinite(s.value):
            non_finite[f"steps[{pos}].value"] = repr(float(s.value))
        steps.append(replace(s, meta=vtkhdf.json_safe(s.meta, f"steps[{pos}].meta", non_finite)))
    tmp = results_root / f".{result_id}.{uuid.uuid4().hex[:8]}{PARTIAL_SUFFIX}"
    tmp.mkdir()
    try:
        fields_path = vtkhdf.write_vtkhdf(tmp / FIELDS_FILE, mesh, steps, dtype=dtype)
        manifest = vtkhdf.read_manifest(fields_path)
        mesh_path = ws.mesh_dir(mesh_id) / "mesh.h5" if mesh_id else None
        doc = {
            "format": RESULT_FORMAT,
            "format_version": RESULT_FORMAT_VERSION,
            "result_id": result_id,
            "created": datetime.now(UTC).isoformat(timespec="milliseconds"),  # two short runs can end in the same second
            "mesh": {
                "mesh_id": mesh_id,
                "path": mesh_path.relative_to(ws.root).as_posix() if mesh_path else None,
                "content_hash": manifest["mesh"]["content_hash"],
                "n_nodes": mesh.n_nodes,
                "n_tets": mesh.n_tets,
            },
            **parts,
            "steps": manifest["steps"],
            "fields": _field_catalog(manifest, mesh.n_nodes, mesh.n_tets),
            "storage": {
                "file": FIELDS_FILE,
                "format": "VTKHDF",
                "vtkhdf_version": manifest["vtkhdf_version"],
                "float_dtype": manifest["float_dtype"],
                "compression": manifest["compression"],
                "time_axis": manifest["time_axis"],
                "size_bytes": fields_path.stat().st_size,
                "sha256": file_sha256(fields_path),
            },
        }
        _dump_json(doc, tmp / RESULT_JSON)  # written last: its presence marks a finished directory
        if final.exists():
            _remove_dir(final)
        try:
            _rename(tmp, final)
        except OSError as exc:
            if final.exists():  # another writer committed the same id first
                raise InputError(f"result {result_id} already exists", code="result_exists") from exc
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    vtkhdf.warn_non_finite(f"result {result_id}", non_finite)
    log.info("saved result %s (%d steps, %s)", result_id, len(result.steps), final)
    return result_id


# ----------------------------------------------------------------------------- read
def result_info(workspace: Workspace | str | Path, result_id: str) -> dict[str, Any]:
    """The result's ``result.json`` as a dict; reads no field data. Version 1 files get the keys they lack."""
    path = _ws(workspace).result_dir(_check_id(result_id)) / RESULT_JSON
    if not path.is_file():
        raise NotFoundError(f"no result {result_id}", code="unknown_result", hint="list_results() shows the stored results")
    doc = vtkhdf.load_strict_json(path.read_text(encoding="utf-8"))
    if doc.get("format") != RESULT_FORMAT or int(doc.get("format_version", 0)) > RESULT_FORMAT_VERSION:
        raise InputError(f"result {result_id} has unsupported format {doc.get('format')!r} v{doc.get('format_version')}",
                         code="bad_result_file", hint="this result was written by a newer fea")
    doc.setdefault("confidence", None)
    doc.setdefault("non_finite", {})
    for step in doc["steps"]:
        step.setdefault("meta", {})
    return doc


def fields_path(workspace: Workspace | str | Path, result_id: str) -> Path:
    """Path of the result's VTKHDF file, for viewers that open it directly."""
    path = _ws(workspace).result_dir(_check_id(result_id)) / FIELDS_FILE
    if not path.is_file():
        raise NotFoundError(f"no result {result_id}", code="unknown_result")
    return path


def load_result(
    workspace: Workspace | str | Path,
    result_id: str,
    *,
    steps: Iterable[int] | None = None,
    fields: Iterable[str] | None = None,
) -> ResultSet:
    """Rebuild a ``ResultSet``; ``steps`` are positions in the stored list, ``fields`` limits the arrays read.

    Floating fields have the precision they were stored in (float32 unless saved with ``dtype="float64"``).
    """
    doc = result_info(workspace, result_id)
    provenance = dict(doc["provenance"])
    # a stage time stored as null was not measured; ``timings`` holds floats only
    provenance["timings"] = {k: v for k, v in (provenance.get("timings") or {}).items() if v is not None}
    step_list = vtkhdf.read_steps(fields_path(workspace, result_id), None if steps is None else list(steps), fields)
    return ResultSet(
        study=doc["study"],
        steps=step_list,
        provenance=Provenance(**provenance),
        summary=doc["summary"],
        checks=[Check(**c) for c in doc["checks"]],
        assumptions=[Assumption(**a) for a in doc["assumptions"]],
        confidence=ConfidenceCard(**doc["confidence"]) if doc["confidence"] is not None else None,
    )


def load_mesh(workspace: Workspace | str | Path, result_id: str) -> Mesh:
    """The mesh stored inside the result's field file."""
    return Mesh(**vtkhdf.read_mesh_arrays(fields_path(workspace, result_id)))


#: Entries of ``list_results`` per results folder: file time and size of ``result.json``, and the entry made from it.
#: Finding the run before another one lists all results, for each picture; reading every file each time would add up.
_LISTED: dict[str, dict[str, tuple[int, int, dict[str, Any]]]] = {}


def list_results(workspace: Workspace | str | Path) -> list[dict[str, Any]]:
    """One short entry per complete result, oldest first; half-written results are never listed.

    ``study_id`` and ``study_revision`` say which stored study a result was made from; None when it was not.
    """
    root = _ws(workspace).root / "results"
    if not root.is_dir():
        return []
    before = _LISTED.get(str(root), {})
    now: dict[str, tuple[int, int, dict[str, Any]]] = {}
    out = []
    for d in root.iterdir():
        if not d.is_dir() or d.name.startswith(".") or not _ID_RE.match(d.name):
            continue
        if not (d / RESULT_JSON).is_file() or not (d / FIELDS_FILE).is_file():
            continue
        try:
            stat = (d / RESULT_JSON).stat()
            known = before.get(d.name)
            if known is not None and known[:2] == (stat.st_mtime_ns, stat.st_size):
                now[d.name] = known
                out.append(copy.deepcopy(known[2]))
                continue
            doc = result_info(workspace, d.name)
        except (FeaError, ValueError, OSError) as exc:
            log.warning("skipping unreadable result %s: %s", d.name, exc)
            continue
        run = (doc.get("summary") or {}).get("run") or {}
        entry = {
            "result_id": doc["result_id"],
            "created": doc["created"],
            "mesh_id": doc["mesh"]["mesh_id"],
            "n_nodes": doc["mesh"]["n_nodes"],
            "n_tets": doc["mesh"]["n_tets"],
            "study_id": run.get("study_id"),
            "study_revision": run.get("study_revision"),
            "backend": doc["provenance"].get("backend"),
            "n_steps": len(doc["steps"]),
            "step_kinds": sorted({s["kind"] for s in doc["steps"]}),
            "node_fields": sorted(doc["fields"]["node_fields"]),
            "elem_fields": sorted(doc["fields"]["elem_fields"]),
            "size_bytes": doc["storage"]["size_bytes"],
            "path": d.as_posix(),
        }
        now[d.name] = (stat.st_mtime_ns, stat.st_size, copy.deepcopy(entry))
        out.append(entry)
    _LISTED[str(root)] = now
    out.sort(key=lambda e: (e["created"], e["study_revision"] or 0, e["result_id"]))
    return out


# ----------------------------------------------------------------------------- delete
def _remove_dir(path: Path) -> None:
    """Move ``path`` aside under a hidden name, then delete it, so it vanishes from listings first."""
    trash = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.deleting{PARTIAL_SUFFIX}")
    try:
        _rename(path, trash)
    except PermissionError as exc:
        raise FeaError(f"{path.name} is in use and cannot be removed", code="result_busy",
                       hint="close viewers or readers that hold its files open, then retry") from exc
    shutil.rmtree(trash, ignore_errors=True)
    if trash.exists():
        log.warning("could not fully remove %s; clean_partial() will retry", trash)


def delete_result(workspace: Workspace | str | Path, result_id: str) -> None:
    """Remove one result directory."""
    path = _ws(workspace).result_dir(_check_id(result_id))
    if not path.is_dir():
        raise NotFoundError(f"no result {result_id}", code="unknown_result")
    _remove_dir(path)


def clean_partial(workspace: Workspace | str | Path) -> int:
    """Delete directories left by interrupted saves, deletes or table exports; return how many were removed.

    Call it only while nothing is writing to the workspace (the engine does at start): work in progress looks the same.
    """
    root = _ws(workspace).root / "results"
    n = 0
    if root.is_dir():
        for d in list(root.iterdir()):
            if not d.is_dir():
                continue
            if d.name.startswith("."):
                left = [d] if d.name.endswith(PARTIAL_SUFFIX) else []
            else:
                left = [t for t in d.glob(TABLES_PARTIAL_GLOB) if t.is_dir()]
            for x in left:
                shutil.rmtree(x, ignore_errors=True)
                n += not x.exists()
    return n


# ----------------------------------------------------------------------------- export
def write_pvd(path: str | Path, files: Sequence[tuple[float, str]]) -> Path:
    """Write a ``.pvd`` index, which ParaView opens as one series: (time, file name relative to the index) per step."""
    from xml.sax.saxutils import quoteattr

    path = Path(path)
    rows = [f'    <DataSet timestep="{float(t)!r}" part="0" file={quoteattr(name)}/>' for t, name in files]
    text = "\n".join(['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">', "  <Collection>",
                      *rows, "  </Collection>", "</VTKFile>", ""])
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}{PARTIAL_SUFFIX}")
    tmp.write_text(text, encoding="utf-8")
    _rename(tmp, path)
    return path


def export_vtu(workspace: Workspace | str | Path, result_id: str, step: int, path: str | Path) -> Path:
    """Write one step as a plain binary ``.vtu`` (zlib) for tools that do not read VTKHDF."""
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter

    src = fields_path(workspace, result_id)
    arrays = vtkhdf.read_mesh_arrays(src)
    manifest = vtkhdf.read_manifest(src)
    st = vtkhdf.read_step(src, step)
    nodes, tets = arrays["nodes"], arrays["tets"]

    grid = vtkUnstructuredGrid()
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(nodes), deep=True))
    grid.SetPoints(pts)
    cells = vtkCellArray()
    cells.SetData(
        numpy_to_vtk(np.arange(0, 10 * len(tets) + 1, 10, dtype=np.int64), deep=True),
        numpy_to_vtk(tets.astype(np.int64).ravel(), deep=True),
    )
    types = numpy_to_vtk(np.full(len(tets), vtkhdf.VTK_QUADRATIC_TETRA, dtype=np.uint8), deep=True)
    grid.SetCells(types, cells)

    def add(target, name: str, arr: np.ndarray, components) -> None:
        a = np.ascontiguousarray(arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        v = numpy_to_vtk(a, deep=True)
        v.SetName(name)
        for i, c in enumerate(components or []):
            v.SetComponentName(i, c)
        target.AddArray(v)

    body = numpy_to_vtk(arrays["tet_body"].astype(np.int32), deep=True)
    body.SetName(vtkhdf.BODY_ARRAY)
    grid.GetCellData().AddArray(body)
    for kind, data, target in (("node", st.node_fields, grid.GetPointData()), ("elem", st.elem_fields, grid.GetCellData())):
        for name, arr in data.items():
            info = manifest[f"{kind}_fields"][name]
            comps = info["components"]
            if arr.ndim > 2 and comps:  # integration-point fields: flatten to ip<k>_<component>
                comps = [f"ip{k}_{c}" for k in range(int(np.prod(arr.shape[1:-1]))) for c in comps]
            add(target, name, arr, comps)
    for name, value in (("step_value", st.value), ("step_index", st.index)):
        v = numpy_to_vtk(np.array([value]), deep=True)
        v.SetName(name)
        grid.GetFieldData().AddArray(v)
    if "displacement" in st.node_fields:
        grid.GetPointData().SetActiveVectors("displacement")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}{PARTIAL_SUFFIX}")
    w = vtkXMLUnstructuredGridWriter()
    w.SetFileName(str(tmp))
    w.SetInputData(grid)
    w.SetDataModeToAppended()
    w.EncodeAppendedDataOff()
    w.SetCompressorTypeToZLib()
    w.SetHeaderTypeToUInt64()
    if not w.Write():
        tmp.unlink(missing_ok=True)
        raise FeaError(f"VTK could not write {path}", code="export_failed")
    _rename(tmp, path)
    return path
