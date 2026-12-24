"""Gmsh in its own process: mesh a cached ``.brep`` to second-order tetrahedra, write raw arrays and a report.

Run it as ``python -m fea.mesh.gmsh_worker job.json`` or by file path. It imports only the standard
library, NumPy, h5py and gmsh. Gmsh carries its own OpenCascade, which must never share a process with
``OCP``; a separate process also isolates crashes and can be killed to cancel. ``gmsh`` is imported
inside :func:`run_job`, so the pure helpers here can be imported anywhere.

Units: the job, the output arrays and the report are all in the length unit of the ``.brep`` file.
The caller (``fea.mesh.generate``) converts to metres and to the ``Mesh`` conventions.

The job (JSON object):

* ``brep_path``, ``out_path`` (HDF5 arrays), ``report_path`` (JSON).
* ``bodies``: ``[{"id", "measure", "centroid", "bbox"}]`` and ``faces``: the same plus ``"body"`` (the
  owner) and ``"bodies"`` (owner first; two entries for a face that glued bodies share);
  ``measure`` is the volume or the area.
* ``match``: ``{"rel_tol", "bbox_rel_tol", "ambiguity_ratio", "area_sum_rel_tol"}``.
* ``conformal_interfaces``, ``curved``: booleans.
* ``threads``, ``threads_3d``, ``threads_high_order``: thread counts for 1D/2D, the 3D mesher, and order 2.
* ``options``: Gmsh number options applied as given; ``string_options`` likewise.
* ``refinements``: ``[{"faces": [ids], "size": float}]``.
* ``repair_ladder``: high-order optimisers tried in order while any element is invalid (a non-positive
  Jacobian, or corner nodes that form an inverted tetrahedron).
* ``allow_invalid``: write the mesh even when curved elements keep a non-positive Jacobian (to look at them).
* ``quality_thresholds``: ``{"sicn": [...]}`` values to count elements below.
* ``terminal`` (stream Gmsh's own messages), ``parent_pid`` (stop as soon as that process is gone).

Progress goes to stdout as lines that start with ``PROTOCOL_PREFIX`` followed by one JSON object.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKER_VERSION = 1
PROTOCOL_PREFIX = "@@fea-mesh "

#: Gmsh element types this worker reads.
GMSH_TET10 = 11
GMSH_TRI6 = 9
_CORNER_EDGES = np.array([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)])  # the six straight edges of a tetrahedron

#: Where each stage starts on the 0..1 progress scale (suggested weights, for display only).
STAGE_FRACTION = {
    "start": 0.0,
    "import": 0.02,
    "match": 0.06,
    "fragment": 0.08,
    "sizes": 0.12,
    "mesh_1d": 0.14,
    "mesh_2d": 0.18,
    "mesh_3d": 0.40,
    "order_2": 0.65,
    "quality": 0.78,
    "repair": 0.84,
    "extract": 0.90,
    "write": 0.96,
    "done": 1.0,
}

#: A size "outside" a refinement field: large enough never to win a minimum.
NO_SIZE = 1.0e22
WORST_POINTS = 10  #: invalid elements whose place goes into the error
_POINT = re.compile(r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)")  # a point in a Gmsh message


class WorkerFailure(Exception):
    """A failure with a stable code that the caller turns into a ``MeshError``."""

    def __init__(self, message: str, *, code: str = "mesh_failed", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


# ------------------------------------------------------------------ protocol
def emit(event: str, **fields: Any) -> None:
    """Write one protocol line to stdout and flush it."""
    sys.stdout.write(PROTOCOL_PREFIX + json.dumps({"event": event, **fields}) + "\n")
    sys.stdout.flush()


_CURRENT = {"stage": "start"}  # the stage the worker is in, for error messages


def _stage(name: str, message: str) -> None:
    """Announce the start of a stage to the parent."""
    _CURRENT["stage"] = name
    emit("stage", stage=name, fraction=STAGE_FRACTION[name], message=message)


def _exit_when_parent_dies(parent_pid: int) -> None:
    """Start a daemon thread that ends this process as soon as the process ``parent_pid`` is gone.

    It waits on the parent's process handle rather than on stdin: on Windows a thread blocked reading a
    pipe makes every other use of that handle hang, including the C runtime start-up of the Gmsh DLL.
    """

    def watch() -> None:
        try:
            if os.name == "nt":
                import ctypes

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.OpenProcess.restype = ctypes.c_void_p
                kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
                kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
                handle = kernel32.OpenProcess(0x00100000, 0, int(parent_pid))  # SYNCHRONIZE
                if handle:
                    kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
            else:
                while os.getppid() == parent_pid:
                    time.sleep(0.5)
        except Exception:  # noqa: BLE001 - if the watch itself fails, stopping is the safe choice
            pass
        os._exit(3)

    threading.Thread(target=watch, name="fea-parent-watch", daemon=True).start()


# ------------------------------------------------------- signature matching
def match_signatures(
    cad: list[dict[str, Any]],
    found: list[dict[str, Any]],
    *,
    model_size: float,
    dim: int,
    rel_tol: float,
    bbox_rel_tol: float,
    ambiguity_ratio: float,
    what: str,
    allowed: list[set[int]] | None = None,
) -> dict[int, int]:
    """Map each found entity tag to a CAD id by measure, centroid and bounding box; fail unless one to one.

    ``cad`` entries have ``id, measure, centroid, bbox``; ``found`` entries have ``tag`` instead of ``id``.
    A pair is a candidate when the measure and the centroid agree within ``rel_tol`` (relative to the
    measure and to ``model_size``). The bounding box only breaks ties. ``allowed[i]``, when given, limits
    found entity ``i`` to those CAD ids.
    """
    plural = {"body": "bodies", "face": "faces"}.get(what, what + "s")
    if len(cad) != len(found):
        raise WorkerFailure(
            f"the .brep has {len(found)} {plural} but the geometry model lists {len(cad)}",
            code="geometry_mismatch",
            details={"found": len(found), "expected": len(cad), "what": what},
        )
    if not cad:
        return {}
    ids = np.array([c["id"] for c in cad], dtype=np.int64)
    c_meas = np.array([c["measure"] for c in cad], dtype=np.float64)
    c_cen = np.array([c["centroid"] for c in cad], dtype=np.float64).reshape(-1, 3)
    c_box = np.array([c["bbox"] for c in cad], dtype=np.float64).reshape(-1, 6)
    # Tiny entities get an absolute floor so that round-off cannot reject them.
    meas_scale = rel_tol * np.maximum(np.abs(c_meas), 1.0e-6 * model_size**dim)
    len_scale = rel_tol * model_size
    box_scale = bbox_rel_tol * model_size

    result: dict[int, int] = {}
    problems: list[str] = []
    for i, g in enumerate(found):
        d_meas = np.abs(float(g["measure"]) - c_meas) / meas_scale
        d_cen = np.linalg.norm(np.asarray(g["centroid"], dtype=np.float64) - c_cen, axis=1) / len_scale
        score = np.maximum(d_meas, d_cen)
        ok = score <= 1.0
        if allowed is not None:
            ok &= np.isin(ids, np.fromiter(allowed[i], dtype=np.int64, count=len(allowed[i])))
        cand = np.flatnonzero(ok)
        if cand.size > 1:
            d_box = np.abs(np.asarray(g["bbox"], dtype=np.float64) - c_box[cand]).max(axis=1) / box_scale
            keep = cand[d_box <= 1.0]
            if keep.size >= 1:
                cand = keep
        if cand.size > 1:
            order = cand[np.argsort(score[cand], kind="stable")]
            best, second = float(score[order[0]]), float(score[order[1]])
            if best < ambiguity_ratio * second:
                cand = order[:1]
        if cand.size == 1:
            result[int(g["tag"])] = int(ids[cand[0]])
        elif cand.size == 0:
            nearest = int(np.argmin(score))
            problems.append(
                f"{what} with tag {g['tag']} (measure {g['measure']:.6g}) matches nothing; "
                f"nearest is id {int(ids[nearest])} at {float(score[nearest]):.3g} times the tolerance"
            )
        else:
            problems.append(f"{what} with tag {g['tag']} matches ids {ids[cand].tolist()} equally well")
    matched = list(result.values())
    if len(set(matched)) != len(matched):
        seen: dict[int, list[int]] = {}
        for tag, cid in result.items():
            seen.setdefault(cid, []).append(tag)
        problems += [f"{what} id {cid} is matched by tags {tags}" for cid, tags in seen.items() if len(tags) > 1]
    if problems:
        raise WorkerFailure(
            f"could not match the .brep {plural} to the geometry model one to one: " + "; ".join(problems[:5]),
            code="geometry_mismatch",
            details={"what": what, "problems": problems[:50]},
        )
    return result


# ------------------------------------------------------------------- helpers
class _Clock:
    """Wall-clock time per named stage."""

    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self._t = time.perf_counter()

    def lap(self, name: str) -> float:
        now = time.perf_counter()
        dt = now - self._t
        self.times[name] = round(self.times.get(name, 0.0) + dt, 6)
        self._t = now
        return dt


def _occ_version(build_info: str) -> str:
    for part in build_info.split(";"):
        if part.strip().startswith("OCC version:"):
            return part.split(":", 1)[1].strip()
    return "unknown"


def _signature(gmsh, dim: int, tag: int) -> dict[str, Any]:
    return {
        "tag": tag,
        "measure": float(gmsh.model.occ.getMass(dim, tag)),
        "centroid": [float(v) for v in gmsh.model.occ.getCenterOfMass(dim, tag)],
        "bbox": [float(v) for v in gmsh.model.getBoundingBox(dim, tag)],
    }


def _summary(values: np.ndarray) -> dict[str, float]:
    return {"min": float(values.min()), "mean": float(values.mean()), "max": float(values.max())}


def _quality(gmsh, tet_tags: np.ndarray, name: str) -> np.ndarray:
    return np.asarray(gmsh.model.mesh.getElementQualities(tet_tags, name), dtype=np.float64)


# --------------------------------------------------------------- job stages
def _face_bodies(face: dict[str, Any]) -> set[int]:
    """The bodies a CAD face bounds: its owner, plus the second body of a face shared by glued bodies."""
    return {int(b) for b in face.get("bodies") or [face["body"]]}


def _import_and_match(gmsh, job: dict[str, Any], report: dict[str, Any]) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Import the .brep and return ``(volume tag -> body id, surface tag -> [face id])``."""
    brep = Path(job["brep_path"])
    if not brep.is_file():
        raise WorkerFailure(f"the .brep file does not exist: {brep}", code="brep_missing")
    gmsh.model.add("fea")
    try:
        gmsh.model.occ.importShapes(str(brep), highestDimOnly=True, format="brep")
        gmsh.model.occ.synchronize()
    except Exception as exc:  # noqa: BLE001 - OpenCASCADE can fail hard on a damaged file
        raise WorkerFailure(
            f"Gmsh could not read the .brep file ({type(exc).__name__}: {exc})",
            code="brep_unreadable",
            details={"brep_path": str(brep)},
        ) from exc
    volumes = [t for _, t in gmsh.model.getEntities(3)]
    surfaces = [t for _, t in gmsh.model.getEntities(2)]
    if not volumes:
        raise WorkerFailure("the .brep holds no solid body, so there is nothing to mesh", code="no_solid")

    box = gmsh.model.getBoundingBox(-1, -1)
    model_size = float(np.linalg.norm(np.subtract(box[3:], box[:3])))
    report["model_size"] = model_size
    m = job["match"]
    common = {"model_size": model_size, "rel_tol": m["rel_tol"], "bbox_rel_tol": m["bbox_rel_tol"],
              "ambiguity_ratio": m["ambiguity_ratio"]}
    vol_body = match_signatures(
        job["bodies"], [_signature(gmsh, 3, t) for t in volumes], dim=3, what="body", **common
    )
    allowed = []
    for tag in surfaces:
        up, _ = gmsh.model.getAdjacencies(2, tag)
        allowed.append({vol_body[int(v)] for v in up})
    body_faces: dict[int, set[int]] = {}
    for f in job["faces"]:
        for body in _face_bodies(f):
            body_faces.setdefault(body, set()).add(int(f["id"]))
    allowed_faces = [set().union(*(body_faces.get(b, set()) for b in bodies)) for bodies in allowed]
    surf_face = match_signatures(
        job["faces"], [_signature(gmsh, 2, t) for t in surfaces], dim=2, what="face", allowed=allowed_faces, **common
    )
    # A face that is already one surface between two volumes (glued bodies) must be known as shared.
    face_bodies = {int(f["id"]): _face_bodies(f) for f in job["faces"]}
    shared = []
    for tag, bodies in zip(surfaces, allowed, strict=True):
        fid = surf_face[tag]
        if bodies != face_bodies[fid]:
            raise WorkerFailure(
                f"face {fid} bounds bodies {sorted(bodies)} in the .brep but bodies {sorted(face_bodies[fid])} "
                "in the geometry model",
                code="geometry_mismatch",
                details={"face": fid, "brep_bodies": sorted(bodies), "model_bodies": sorted(face_bodies[fid])},
            )
        if len(bodies) > 1:
            shared.append(fid)
    report["shared_faces"] = sorted(shared)
    return vol_body, {tag: [fid] for tag, fid in surf_face.items()}


def _fragment(gmsh, job, report, vol_body, surf_faces):
    """Make touching bodies share their interface; ids travel through the cut as physical groups."""
    face_bodies = {int(f["id"]): _face_bodies(f) for f in job["faces"]}
    face_area = {int(f["id"]): float(f["measure"]) for f in job["faces"]}
    for tag, fids in surf_faces.items():
        gmsh.model.addPhysicalGroup(2, [tag], tag=fids[0])
    for tag, body in vol_body.items():
        gmsh.model.addPhysicalGroup(3, [tag], tag=body)
    # 2 = keep tags where possible and give the pieces of split entities the groups of their parents.
    gmsh.option.setNumber("Geometry.OCCBooleanPreserveNumbering", 2)
    n_before = len(surf_faces)
    gmsh.model.occ.fragment([(3, t) for t in vol_body], [])
    gmsh.model.occ.synchronize()

    new_vol_body: dict[int, int] = {}
    for _, tag in gmsh.model.getEntities(3):
        groups = [int(g) for g in gmsh.model.getPhysicalGroupsForEntity(3, tag)]
        if len(groups) != 1:
            raise WorkerFailure(
                f"after joining the bodies, a volume belongs to bodies {groups}: the bodies overlap instead of touching",
                code="bodies_overlap",
                details={"bodies": groups},
            )
        new_vol_body[tag] = groups[0]
    if sorted(set(new_vol_body.values())) != sorted(set(vol_body.values())):
        raise WorkerFailure("a body disappeared when the bodies were joined", code="fragment_failed")

    new_surf_faces: dict[int, list[int]] = {}
    area_sum: dict[int, float] = dict.fromkeys(face_area, 0.0)
    interfaces: dict[tuple[int, ...], int] = {}
    for _, tag in gmsh.model.getEntities(2):
        fids = sorted(int(g) for g in gmsh.model.getPhysicalGroupsForEntity(2, tag))
        up, _ = gmsh.model.getAdjacencies(2, tag)
        bodies = sorted(new_vol_body[int(v)] for v in up)
        if not fids or len(fids) > 2 or sorted(set().union(*(face_bodies[f] for f in fids))) != bodies:
            raise WorkerFailure(
                f"after joining the bodies, surface {tag} carries face ids {fids} but bounds bodies {bodies}",
                code="fragment_failed",
                details={"surface": tag, "faces": fids, "bodies": bodies},
            )
        new_surf_faces[tag] = fids
        area = float(gmsh.model.occ.getMass(2, tag))
        for f in fids:
            area_sum[f] += area
        if len(fids) > 1:
            interfaces[tuple(fids)] = interfaces.get(tuple(fids), 0) + 1
    tol = job["match"]["area_sum_rel_tol"]
    floor = 1.0e-6 * report["model_size"] ** 2
    bad = [f for f, a in area_sum.items() if abs(a - face_area[f]) > tol * max(face_area[f], floor)]
    if bad:
        raise WorkerFailure(
            f"after joining the bodies, the pieces of face(s) {bad[:10]} do not add up to the original area",
            code="fragment_failed",
            details={"faces": bad[:50]},
        )
    gmsh.model.removePhysicalGroups()
    report["fragment"] = {
        "applied": True,
        "surfaces_before": n_before,
        "surfaces_after": len(new_surf_faces),
        "interfaces": [list(pair) for pair in sorted(interfaces)],
    }
    return new_vol_body, new_surf_faces


def _apply_sizes(gmsh, job, surf_faces) -> dict[str, float]:
    """Set every numeric option and the local refinements; return what was set."""
    applied: dict[str, float] = {}
    for name, value in job.get("options", {}).items():
        try:
            gmsh.option.setNumber(name, float(value))
        except Exception as exc:  # noqa: BLE001 - Gmsh raises plain Exception; it has no number option of this name
            raise WorkerFailure(f"Gmsh has no number option '{name}' (it was given the value {float(value):g}): {exc}", code="gmsh_option",
                                details={"option": name, "value": float(value)}) from exc
        applied[name] = float(gmsh.option.getNumber(name))  # what Gmsh holds, not what was asked for
    for name, value in job.get("string_options", {}).items():
        gmsh.option.setString(name, str(value))
    face_surfs: dict[int, list[int]] = {}
    for tag, fids in surf_faces.items():
        for f in fids:
            face_surfs.setdefault(f, []).append(tag)
    fields = []
    for ref in job.get("refinements", []):
        missing = [f for f in ref["faces"] if f not in face_surfs]
        if missing:
            raise WorkerFailure(f"a refinement names face(s) {missing} that the model does not have", code="unknown_face")
        tags = sorted({t for f in ref["faces"] for t in face_surfs[f]})
        field = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumbers(field, "SurfacesList", tags)
        gmsh.model.mesh.field.setNumber(field, "IncludeBoundary", 1)
        gmsh.model.mesh.field.setNumber(field, "VIn", float(ref["size"]))
        gmsh.model.mesh.field.setNumber(field, "VOut", NO_SIZE)
        fields.append(field)
    for ball in job.get("point_sizes", []):
        field = gmsh.model.mesh.field.add("Ball")
        for name, value in zip(("XCenter", "YCenter", "ZCenter"), ball["point"], strict=True):
            gmsh.model.mesh.field.setNumber(field, name, float(value))
        # outside the shell the field gives the target size, which is the largest size anyway
        for name, value in (("Radius", ball["radius"]), ("Thickness", ball["transition"]), ("VIn", ball["size"]), ("VOut", job["target_size"])):
            gmsh.model.mesh.field.setNumber(field, name, float(value))
        fields.append(field)
    if fields:
        combined = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(combined, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(combined)
    return applied


def _mesh(gmsh, job, clock: _Clock, report: dict[str, Any]) -> None:
    """Generate the first-order mesh one dimension at a time, then raise it to order 2."""
    threads = int(job.get("threads", 1))
    gmsh.option.setNumber("General.NumThreads", threads)
    gmsh.option.setNumber("Mesh.MaxNumThreads1D", threads)
    gmsh.option.setNumber("Mesh.MaxNumThreads2D", threads)
    gmsh.option.setNumber("Mesh.MaxNumThreads3D", int(job.get("threads_3d", 1)))
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    for name in ("General.NumThreads", "Mesh.MaxNumThreads1D", "Mesh.MaxNumThreads2D", "Mesh.MaxNumThreads3D"):
        report["options"][name] = float(gmsh.option.getNumber(name))
    report["options"]["order_2_threads"] = float(job.get("threads_high_order", 1))
    for dim, name, text in ((1, "mesh_1d", "meshing edges"), (2, "mesh_2d", "meshing faces"), (3, "mesh_3d", "meshing volumes")):
        _stage(name, text)
        try:
            gmsh.model.mesh.generate(dim)
        except Exception as exc:  # noqa: BLE001 - Gmsh raises plain Exception with its last error message
            said = str(exc).strip()
            if "PLC Error" in said or "intersect" in said.lower():
                point = _POINT.search(said)
                raise WorkerFailure(
                    "the surface mesh crosses itself, so the volume cannot be filled: the elements are too large "
                    f"for a thin or tightly curved region (Gmsh: {said})",
                    code="surface_mesh_intersects",
                    details={"gmsh_message": said, "point": [float(v) for v in point.groups()] if point else None},
                ) from exc
            raise
        clock.lap(name)
    _stage("order_2", "adding mid-edge nodes" + ("" if job.get("curved", True) else " (straight-sided)"))
    gmsh.option.setNumber("Mesh.SecondOrderLinear", 0 if job.get("curved", True) else 1)
    report["options"]["Mesh.SecondOrderLinear"] = float(gmsh.option.getNumber("Mesh.SecondOrderLinear"))
    gmsh.option.setNumber("Mesh.MaxNumThreads3D", int(job.get("threads_high_order", 1)))
    gmsh.model.mesh.setOrder(2)
    gmsh.option.setNumber("Mesh.MaxNumThreads3D", int(job.get("threads_3d", 1)))
    clock.lap("order_2")


def _snapshot(gmsh, vol_body) -> dict[str, np.ndarray]:
    """The tetrahedra (ordered by body id, then volume tag) and all nodes as Gmsh holds them now."""
    types = [int(t) for t in gmsh.model.mesh.getElementTypes(3)]
    if types != [GMSH_TET10]:
        raise WorkerFailure(f"expected only 10-node tetrahedra, found Gmsh element types {types}", code="wrong_elements")
    tags, nodes, bodies = [], [], []
    for vol in sorted(vol_body, key=lambda t: (vol_body[t], t)):
        etags, enodes = gmsh.model.mesh.getElementsByType(GMSH_TET10, vol)
        tags.append(np.asarray(etags, dtype=np.uint64))
        nodes.append(np.asarray(enodes, dtype=np.int64).reshape(-1, 10))
        bodies.append(np.full(len(etags), vol_body[vol], dtype=np.int32))
    node_tags, coords, _ = gmsh.model.mesh.getNodes(returnParametricCoord=False)
    node_tags = np.asarray(node_tags, dtype=np.int64)
    position = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    position[node_tags] = np.arange(node_tags.shape[0])
    return {
        "tet_tags": np.concatenate(tags),
        "tet_nodes": np.concatenate(nodes),
        "tet_body": np.concatenate(bodies),
        "node_tags": node_tags,
        "coords": np.asarray(coords, dtype=np.float64).reshape(-1, 3),
        "position": position,  # node tag -> row of coords
    }


def _validity(gmsh, snap: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(min_det, straight)`` per tetrahedron: Gmsh's adaptive minimum Jacobian and the corner-node Jacobian.

    An element is usable only when both are positive: a strongly curved element can have a positive
    Jacobian everywhere while its four corners form an inverted tetrahedron, which the mesh contract forbids.
    """
    min_det = _quality(gmsh, snap["tet_tags"], "minDetJac")
    x = snap["coords"][snap["position"][snap["tet_nodes"][:, :4]]]
    straight = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    return min_det, straight


def _worst_points(snap: dict[str, np.ndarray], min_det: np.ndarray, straight: np.ndarray) -> list[list[float]]:
    """Corner centres (.brep unit) of the invalid elements, the most folded for its size first; for the error message."""
    bad = np.flatnonzero((min_det <= 0.0) | (straight <= 0.0))
    x = snap["coords"][snap["position"][snap["tet_nodes"][bad, :4]]]
    longest = np.linalg.norm(x[:, :, None] - x[:, None, :], axis=3).max(axis=(1, 2))
    folded = np.minimum(min_det, straight)[bad] / np.maximum(longest, np.finfo(np.float64).tiny) ** 3
    return x.mean(axis=1)[np.argsort(folded, kind="stable")[:WORST_POINTS]].tolist()


def _quality_gate(gmsh, job, report, clock: _Clock, vol_body):
    """Check every element; run the repair ladder while any is invalid. Returns ``(snapshot, min_det, straight)``."""
    snap = _snapshot(gmsh, vol_body)
    min_det, straight = _validity(gmsh, snap)
    n_curved, n_corner = int((min_det <= 0.0).sum()), int((straight <= 0.0).sum())
    n_invalid = int(((min_det <= 0.0) | (straight <= 0.0)).sum())
    report["repair"] = []
    clock.lap("quality")
    for method in job.get("repair_ladder", []) if n_invalid else []:
        _stage("repair", f"{n_invalid} elements are invalid; trying {method}")
        before = n_invalid
        gmsh.model.mesh.optimize(method)
        snap = _snapshot(gmsh, vol_body)
        min_det, straight = _validity(gmsh, snap)
        n_curved, n_corner = int((min_det <= 0.0).sum()), int((straight <= 0.0).sum())
        n_invalid = int(((min_det <= 0.0) | (straight <= 0.0)).sum())
        report["repair"].append({"method": method, "invalid_before": before, "invalid_after": n_invalid,
                                 "seconds": round(clock.lap("repair"), 6)})
        if n_invalid == 0:
            break
    report["n_invalid"] = n_invalid
    report["n_invalid_curved"] = n_curved  # non-positive Jacobian somewhere in the curved element
    report["n_invalid_corners"] = n_corner  # the four corner nodes form an inverted or flat tetrahedron
    # Corner-inverted elements cannot be written in the mesh format at all; the others may be kept on request.
    if n_corner or (n_invalid and not job.get("allow_invalid", False)):
        tried = f" and after {[r['method'] for r in report['repair']]}" if report["repair"] else ""
        raise WorkerFailure(
            f"{n_invalid} of {len(min_det)} elements are invalid after curving{tried}: {n_curved} have a "
            f"non-positive Jacobian and {n_corner} have corner nodes that form an inverted tetrahedron",
            code="invalid_elements",
            details={"n_invalid": n_invalid, "n_invalid_curved": n_curved, "n_invalid_corners": n_corner,
                     "n_tets": int(len(min_det)), "repair": report["repair"],
                     "worst_points": _worst_points(snap, min_det, straight)},
        )
    return snap, min_det, straight


def _extract(gmsh, job, report, surf_faces, snap, min_det, straight) -> dict[str, np.ndarray]:
    """Pull the tagged surface triangles; number the used nodes 0..n-1 by ascending tag."""
    node_tags, coords, position = snap["node_tags"], snap["coords"], snap["position"]
    tet_tags, tet_nodes, tet_body = snap["tet_tags"], snap["tet_nodes"], snap["tet_body"]

    lookup = np.full(position.shape[0], -1, dtype=np.int64)
    used = np.zeros(lookup.shape[0], dtype=bool)
    used[tet_nodes.ravel()] = True
    kept = np.sort(node_tags[used[node_tags]])
    lookup[kept] = np.arange(kept.shape[0])
    nodes = coords[position[kept]]
    tets = lookup[tet_nodes]
    if tets.min() < 0:
        raise WorkerFailure("a tetrahedron uses a node that Gmsh did not return", code="extract_failed")

    corners, owner, surfaces_report = [], [], []
    for tag in sorted(surf_faces):
        _, tri_nodes = gmsh.model.mesh.getElementsByType(GMSH_TRI6, tag)
        tri = lookup[np.asarray(tri_nodes, dtype=np.int64).reshape(-1, 6)[:, :3]]
        if tri.size and tri.min() < 0:
            raise WorkerFailure(f"surface {tag} has triangles that no tetrahedron touches", code="extract_failed")
        if tri.shape[0] == 0:
            raise WorkerFailure(f"surface {tag} (face ids {surf_faces[tag]}) got no triangles", code="empty_face")
        corners.append(tri)
        owner.append(np.full(tri.shape[0], tag, dtype=np.int32))
        surfaces_report.append({"tag": tag, "faces": surf_faces[tag], "n_tris": int(tri.shape[0])})
    report["surfaces"] = surfaces_report
    report["dropped_nodes"] = int(node_tags.shape[0] - kept.shape[0])

    # Gmsh's own numbers. The fuller, certified report is made by the caller (fea.mesh.quality), so only the
    # two measures Gmsh users know are computed here: its adaptive minimum Jacobian and its minSICN.
    x = nodes[tets[:, :4]]
    edge = np.linalg.norm(x[:, _CORNER_EDGES[:, 0]] - x[:, _CORNER_EDGES[:, 1]], axis=2)
    sicn = _quality(gmsh, tet_tags, "minSICN")
    thresholds = job.get("quality_thresholds", {})
    report["quality"] = {
        "min_det_jac": float(min_det.min()),
        # smallest (minimum Jacobian) / (Jacobian of the same element with straight edges); 1 on a straight mesh
        "min_det_jac_ratio": float((min_det / np.maximum(straight, np.finfo(float).tiny)).min()),
        "sicn": _summary(sicn),
        "min_edge": float(edge.min()),
        "max_edge": float(edge.max()),
        "sicn_below": {str(v): float((sicn < v).mean()) for v in thresholds.get("sicn", [])},
    }
    return {
        "nodes": nodes,
        "tets": tets.astype(np.int32),
        "tet_body": tet_body,
        "tri_corners": np.concatenate(corners).astype(np.int32),
        "tri_surface": np.concatenate(owner),
    }


def _write(path: Path, arrays: dict[str, np.ndarray]) -> None:
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "fea-gmsh-raw"
        f.attrs["worker_version"] = WORKER_VERSION
        for name, data in arrays.items():
            f.create_dataset(name, data=data)


def run_job(job: dict[str, Any], report: dict[str, Any]) -> None:
    """Run one meshing job; fill ``report`` as it goes so a failure still leaves what is known."""
    if "OCP" in sys.modules:
        raise WorkerFailure("OCP is loaded in the Gmsh worker process; Gmsh and OCP must not share a process",
                            code="process_conflict")
    clock = _Clock()
    import gmsh

    gmsh.initialize(argv=[], readConfigFiles=False, run=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 1 if job.get("terminal", True) else 0)
        gmsh.option.setNumber("General.Verbosity", float(job.get("verbosity", 5)))
        gmsh.logger.start()
        build_info = gmsh.option.getString("General.BuildInfo")
        report.update(
            worker_version=WORKER_VERSION,
            gmsh_version=gmsh.option.getString("General.Version"),
            occ_version=_occ_version(build_info),
            build_info=build_info,
            numpy_version=np.__version__,
            python_version=sys.version.split()[0],
        )
        clock.lap("gmsh_start")

        _stage("import", "reading the .brep")
        vol_body, surf_faces = _import_and_match(gmsh, job, report)
        clock.lap("import")
        report["fragment"] = {"applied": False, "interfaces": []}
        if job.get("conformal_interfaces", True) and len(vol_body) > 1:
            _stage("fragment", "joining touching bodies")
            vol_body, surf_faces = _fragment(gmsh, job, report, vol_body, surf_faces)
            clock.lap("fragment")

        _stage("sizes", "setting element sizes")
        report["options"] = _apply_sizes(gmsh, job, surf_faces)
        clock.lap("sizes")
        _mesh(gmsh, job, clock, report)

        _stage("quality", "checking element Jacobians")
        snap, min_det, straight = _quality_gate(gmsh, job, report, clock, vol_body)
        _stage("extract", "collecting nodes and elements")
        arrays = _extract(gmsh, job, report, surf_faces, snap, min_det, straight)
        clock.lap("extract")
        report["counts"] = {
            "nodes": int(arrays["nodes"].shape[0]),
            "tets": int(arrays["tets"].shape[0]),
            "surface_triangles": int(arrays["tri_corners"].shape[0]),
            "volumes": len(vol_body),
            "surfaces": len(surf_faces),
        }
        _stage("write", "writing arrays")
        _write(Path(job["out_path"]), arrays)
        clock.lap("write")
    finally:
        report["timings"] = clock.times
        try:
            log = list(gmsh.logger.get())
            report["messages"] = {
                "warnings": [m for m in log if m.startswith("Warning")][:200],
                "errors": [m for m in log if m.startswith("Error")][:200],
                "n_lines": len(log),
            }
            report["log_tail"] = log[-200:]
            gmsh.logger.stop()
        except Exception:  # noqa: BLE001 - never hide the original failure behind a logging problem
            pass
        try:
            gmsh.finalize()
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``gmsh_worker job.json``. Exit code 0 on success, 1 on a meshing failure, 2 on bad usage."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m fea.mesh.gmsh_worker job.json\n")
        return 2
    started = time.perf_counter()
    try:
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        emit("error", code="bad_job", message=f"cannot read the job file: {exc}")
        return 2
    if job.get("parent_pid"):
        _exit_when_parent_dies(int(job["parent_pid"]))
    emit("stage", stage="start", fraction=STAGE_FRACTION["start"], message="starting Gmsh", pid=os.getpid())
    report: dict[str, Any] = {"ok": False}
    code = 0
    try:
        run_job(job, report)
        report["ok"] = True
    except WorkerFailure as exc:
        report["error"] = {"code": exc.code, "message": exc.message, "details": exc.details}
        code = 1
    except Exception as exc:  # noqa: BLE001 - Gmsh raises plain Exception; report it with the traceback
        report["error"] = {"code": "gmsh_error",
                           "message": f"Gmsh stopped during '{_CURRENT['stage']}': {type(exc).__name__}: {exc}",
                           "details": {"stage": _CURRENT["stage"], "traceback": traceback.format_exc()}}
        code = 1
    report["seconds"] = round(time.perf_counter() - started, 6)
    try:
        path = Path(job["report_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        emit("error", code="report_failed", message=f"cannot write the report: {exc}")
        return 1
    if code:
        emit("error", code=report["error"]["code"], message=report["error"]["message"])
    else:
        emit("stage", stage="done", fraction=STAGE_FRACTION["done"], message="mesh ready", report=str(job["report_path"]))
    return code


if __name__ == "__main__":
    sys.exit(main())
