"""The geometry gate: check an imported shape before anything is meshed or simulated.

``run_gate`` looks at the shape exactly as it was read (no healing) and returns one ``GateCheck``
per finding with a stable code. The report passes only when no check of severity "fail" failed.
Every limit is a field of ``GateOptions`` with a default; the defaults are suggestions for the owner.

The two expensive checks (self-intersection and overlapping bodies) run in a helper process so that
they can be stopped at a time limit and so that a crash inside OpenCascade on broken geometry cannot
take the caller down. The helper is started once and reused.
"""

from __future__ import annotations

import atexit
import json
import logging
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import (
    BRepCheck_Analyzer,
    BRepCheck_Face,
    BRepCheck_Shell,
    BRepCheck_Status,
    BRepCheck_Wire,
)
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as AncestorMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.GeomAbs import GeomAbs_SurfaceType
from OCP.GProp import GProp_GProps
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_ShapeEnum,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Iterator, TopoDS_Shape
from pydantic import BaseModel, ConfigDict

from fea.core.errors import InputError
from fea.core.geometry import GateCheck, GateReport, Severity
from fea.geometry.importer import shape_map, unit_label

log = logging.getLogger(__name__)

#: Entries kept in one list inside a check's ``details`` (the counts beside it are always complete).
MAX_DETAIL_ITEMS = 200
#: Volumes and areas of shapes with freeform faces are refined until a step changes them by less than this fraction.
FREEFORM_INTEGRAL_REL_TOL = 1e-9
_ELEMENTARY = (
    GeomAbs_SurfaceType.GeomAbs_Plane, GeomAbs_SurfaceType.GeomAbs_Cylinder, GeomAbs_SurfaceType.GeomAbs_Cone,
    GeomAbs_SurfaceType.GeomAbs_Sphere, GeomAbs_SurfaceType.GeomAbs_Torus,
)  # fmt: skip


class GateOptions(BaseModel):
    """Every limit the gate uses. Lengths are metres; "rel" limits are fractions of the model size
    (the diagonal of its bounding box)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)  # a limit that is not a number would let everything pass

    # size after unit conversion: outside this range the units are probably wrong
    min_size_m: float = 1e-3
    max_size_m: float = 50.0
    # the length unit files are expected to use; another unit is a warning (None: any unit is fine)
    expected_unit_scale_to_m: float | None = 1e-3
    # a coarse triangulation of every face (shared with the viewer and the thickness map) as an independent check
    check_tessellation: bool = True
    tessellation_linear_deflection: float = 0.05  # chord deviation as a fraction of each edge's size
    tessellation_angular_deflection: float = 0.8  # rad
    # a face's triangles must cover its exact area to this fraction (good parts measure within 0.13)
    face_area_mismatch_rel: float = 0.3
    # largest tolerance stored on any vertex, edge or face
    tolerance_warn_abs_m: float = 1e-6
    tolerance_warn_rel: float = 1e-5
    tolerance_fail_rel: float = 1e-3
    # short edges
    tiny_edge_rel: float = 1e-5  # fail below this
    small_edge_rel: float = 1e-3  # warn below this
    # thin faces, by width = 2 * area / perimeter
    sliver_face_rel: float = 1e-5  # fail below this
    narrow_face_rel: float = 1e-3  # warn below this
    # a body's volume must exceed this fraction of the model size cubed
    min_volume_rel: float = 1e-12
    # self-intersection (BOPAlgo_ArgumentAnalyzer on each body)
    check_self_intersection: bool = True
    self_intersection_time_limit_s: float = 60.0
    self_intersection_parallel: bool = True
    # overlapping bodies (volume of the Boolean common of each pair whose boxes overlap)
    check_overlap: bool = True
    overlap_time_limit_s: float = 60.0
    overlap_volume_rel: float = 1e-6  # of the smaller body's volume
    # "worker": helper process with the time limits above; "inline": in this process, no time limit
    isolation: Literal["worker", "inline"] = "worker"
    worker_start_time_limit_s: float = 120.0
    # severity of a check that could not be completed (time limit, helper crash)
    unchecked_severity: Severity = "warn"
    # faces that belong to no solid, in a model that has solids
    loose_faces_severity: Severity = "fail"
    # how many items one message lists before it says "and N more"
    max_listed: int = 12


def run_gate(
    shape: TopoDS_Shape,
    unit_scale_to_m: float,
    *,
    expect_bodies: int | None = None,
    options: GateOptions | None = None,
) -> GateReport:
    """Check a shape (in file units) and report every finding; nothing is changed or healed."""
    options = options or GateOptions()
    if not (math.isfinite(unit_scale_to_m) and unit_scale_to_m > 0.0):
        raise InputError(f"unit_scale_to_m must be a positive number, got {unit_scale_to_m!r}", hint="metres per file unit, 0.001 for mm")
    if shape is None or shape.IsNull():
        checks = [GateCheck(code="no_solid", severity="fail", passed=False, message="the file holds no shape at all", details={"solids": 0})]
        return GateReport(passed=False, checks=checks)
    topo = _Topology(shape, unit_scale_to_m)
    checks: list[GateCheck] = [
        _check_no_solid(topo),
        _check_body_count(topo, expect_bodies),
    ]
    if topo.n_solids:
        checks.append(_check_loose_faces(topo, options))
    checks.append(_check_valid(topo, options))
    checks += _check_closed(topo, options)
    checks.append(_check_volume(topo, options))
    checks.append(_check_self_intersection(topo, options))
    checks.append(_check_overlap(topo, options))
    checks += _check_tolerances(topo, options)
    checks += _check_edges(topo, options)
    checks += _check_faces(topo, options)
    checks.append(_check_size(topo, options))
    checks.append(_check_unit(topo, options))
    checks += _check_surface_mesh(topo, options)
    return GateReport(passed=report_passes(checks), checks=checks)


def report_passes(checks: Iterable[GateCheck]) -> bool:
    """True when no check of severity "fail" failed."""
    return not any(c.severity == "fail" and not c.passed for c in checks)


def failed_checks(report: GateReport, severity: Severity = "fail") -> list[GateCheck]:
    """The checks of one severity that did not pass."""
    return [c for c in report.checks if c.severity == severity and not c.passed]


def summarize(report: GateReport) -> str:
    """The report in a few plain lines: the verdict, then each failed check."""
    lines = ["geometry gate passed" if report.passed else "geometry gate FAILED"]
    for severity in ("fail", "warn"):
        for c in failed_checks(report, severity):  # type: ignore[arg-type]
            lines.append(f"  {severity} {c.code}: {c.message}")
    return "\n".join(lines)


# ============================================================================== topology
def items(m: ShapeMap) -> list[TopoDS_Shape]:
    """The sub-shapes of a map as a list, in id order."""
    return [m.FindKey(i) for i in range(1, m.Extent() + 1)]


def _ancestors(shape: TopoDS_Shape, kind: TopAbs_ShapeEnum, parent: TopAbs_ShapeEnum) -> AncestorMap:
    m = AncestorMap()
    TopExp.MapShapesAndAncestors_s(shape, kind, parent, m)
    return m


def has_freeform(shape: TopoDS_Shape) -> bool:
    """Whether a face lies on anything but a plane, cylinder, cone, sphere or torus."""
    return any(BRepAdaptor_Surface(TopoDS.Face(f), False).GetType() not in _ELEMENTARY for f in items(shape_map(shape, TopAbs_FACE)))


def volume_of(shape: TopoDS_Shape) -> float:
    """The signed volume of a shape, in shape units cubed.

    OpenCascade's plain rule takes a fixed number of points on a face. That is exact on elementary surfaces and was off
    by 0.8 % on a shaft written as B-splines, so a shape with a freeform face is integrated until the figure settles.
    """
    props = GProp_GProps()
    if has_freeform(shape):
        BRepGProp.VolumeProperties_s(shape, props, FREEFORM_INTEGRAL_REL_TOL)
    else:
        BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def area_of(shape: TopoDS_Shape) -> float:
    """The signed surface area of a shape, in shape units squared (see ``volume_of`` for freeform faces)."""
    props = GProp_GProps()
    if has_freeform(shape):
        BRepGProp.SurfaceProperties_s(shape, props, FREEFORM_INTEGRAL_REL_TOL)
    else:
        BRepGProp.SurfaceProperties_s(shape, props)
    return props.Mass()


def length_of(shape: TopoDS_Shape) -> float:
    """The total edge length of a shape, in shape units."""
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(shape, props)
    return props.Mass()


def _box_of(shape: TopoDS_Shape) -> Bnd_Box:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return box


def _box_size(box: Bnd_Box) -> tuple[float, float, float]:
    if box.IsVoid():
        return (0.0, 0.0, 0.0)
    lo, hi = box.CornerMin(), box.CornerMax()
    return (hi.X() - lo.X(), hi.Y() - lo.Y(), hi.Z() - lo.Z())


class _Topology:
    """The sub-shape maps every check needs, built once."""

    def __init__(self, shape: TopoDS_Shape, unit_scale_to_m: float):
        self.shape = shape
        self.scale = unit_scale_to_m
        self.faces = shape_map(shape, TopAbs_FACE)
        self.solids = shape_map(shape, TopAbs_SOLID)
        self.shells = shape_map(shape, TopAbs_SHELL)
        self.edges = shape_map(shape, TopAbs_EDGE)
        self.vertices = shape_map(shape, TopAbs_VERTEX)
        self.n_solids = self.solids.Extent()
        self.box_size = _box_size(_box_of(shape))  # file units
        self.diagonal = math.hypot(*self.box_size)
        self._owners: dict[TopAbs_ShapeEnum, AncestorMap] = {}

    @cached_property
    def areas(self) -> list[float]:
        """Signed area of every face from the exact surfaces, in id order (file units squared)."""
        return [area_of(f) for f in items(self.faces)]

    def face_ids(self, shapes: Iterable[TopoDS_Shape]) -> list[int]:
        """Ids of the faces that are, or that own, the given sub-shapes."""
        ids: set[int] = set()
        for s in shapes:
            kind = s.ShapeType()
            if kind == TopAbs_FACE:
                index = self.faces.FindIndex(s)
                if index:
                    ids.add(index)
                continue
            if kind not in (TopAbs_EDGE, TopAbs_VERTEX, TopAbs_WIRE):
                continue
            if kind not in self._owners:
                self._owners[kind] = _ancestors(self.shape, kind, TopAbs_FACE)
            owners = self._owners[kind]
            if owners.Contains(s):
                for face in owners.FindFromKey(s):
                    index = self.faces.FindIndex(face)
                    if index:
                        ids.add(index)
        return sorted(ids)

    def length_text(self, value_in_file_units: float) -> str:
        return length_text(value_in_file_units * self.scale)


def length_text(metres: float) -> str:
    """A length in metres written in the unit a person would read it in (nm, um, mm or m)."""
    size = abs(metres)
    if size == 0.0:
        return "0 mm"
    if size >= 1.0:
        return f"{metres:.4g} m"
    if size >= 1e-4:
        return f"{metres * 1e3:.4g} mm"
    if size >= 1e-7:
        return f"{metres * 1e6:.4g} um"
    return f"{metres * 1e9:.4g} nm"


def _listing(items: list[str], limit: int) -> str:
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f" and {len(items) - limit} more"


def _ids_text(ids: list[int], limit: int) -> str:
    return _listing([str(i) for i in ids], limit)


# ============================================================================== simple checks
def _check_no_solid(topo: _Topology) -> GateCheck:
    n = topo.n_solids
    details = {"solids": n, "shells": topo.shells.Extent(), "faces": topo.faces.Extent(), "edges": topo.edges.Extent(), "vertices": topo.vertices.Extent()}
    if n:
        return GateCheck(code="no_solid", severity="fail", passed=True, message=f"{n} solid bod{'y' if n == 1 else 'ies'} found", value=n, details=details)
    message = f"no solid body found (the file holds {topo.shells.Extent()} shell(s) and {topo.faces.Extent()} face(s) that do not form a solid)"
    return GateCheck(code="no_solid", severity="fail", passed=False, message=message, value=0, where=list(range(1, topo.faces.Extent() + 1))[:200], details=details)


def _check_body_count(topo: _Topology, expect_bodies: int | None) -> GateCheck:
    n = topo.n_solids
    if expect_bodies is None:
        return GateCheck(code="body_count_mismatch", severity="info", passed=True, message=f"{n} bod{'y' if n == 1 else 'ies'}; no expected count was given", value=n, details={"bodies": n, "expected": None})
    ok = n == expect_bodies
    message = f"{n} bod{'y' if n == 1 else 'ies'} found, as expected" if ok else f"{n} bod{'y' if n == 1 else 'ies'} found where {expect_bodies} {'was' if expect_bodies == 1 else 'were'} expected"
    return GateCheck(code="body_count_mismatch", severity="fail", passed=ok, message=message, value=n, limit=expect_bodies, details={"bodies": n, "expected": expect_bodies})


def _check_loose_faces(topo: _Topology, options: GateOptions) -> GateCheck:
    in_solids = ShapeMap()
    for solid in items(topo.solids):
        TopExp.MapShapes_s(solid, TopAbs_FACE, in_solids)
    loose = [i for i in range(1, topo.faces.Extent() + 1) if not in_solids.Contains(topo.faces.FindKey(i))]
    details = {"loose_faces": len(loose), "faces": topo.faces.Extent()}
    if not loose:
        return GateCheck(code="loose_faces", severity=options.loose_faces_severity, passed=True, message="every face belongs to a solid", value=0, details=details)
    message = f"{len(loose)} face(s) belong to no solid (surface bodies next to the solids): faces {_ids_text(loose, options.max_listed)}"
    return GateCheck(code="loose_faces", severity=options.loose_faces_severity, passed=False, message=message, where=loose, value=len(loose), details=details)


def _check_volume(topo: _Topology, options: GateOptions) -> GateCheck:
    if not topo.n_solids:
        return GateCheck(code="non_positive_volume", severity="fail", passed=True, message="no solid to measure", value=None)
    floor = options.min_volume_rel * topo.diagonal**3
    bad: list[str] = []
    volumes: list[dict[str, Any]] = []
    smallest = math.inf
    for i, solid in enumerate(items(topo.solids), start=1):
        v = volume_of(solid)
        smallest = min(smallest, v)
        volumes.append({"body": i, "volume_m3": v * topo.scale**3})
        if v <= floor:
            kind = "negative (the body is inside out)" if v < -floor else "zero"
            bad.append(f"body {i}: volume {v * topo.scale**3:.4g} m^3, {kind}")
    details = {"bodies": volumes[:MAX_DETAIL_ITEMS], "n_bodies": len(volumes), "n_not_positive": len(bad)}
    if bad:
        return GateCheck(
            code="non_positive_volume", severity="fail", passed=False, message="; ".join(bad[: options.max_listed]),
            value=smallest * topo.scale**3, limit=floor * topo.scale**3, details=details,
        )  # fmt: skip
    message = f"every body has positive volume (smallest {smallest * topo.scale**3:.6g} m^3)"
    return GateCheck(code="non_positive_volume", severity="fail", passed=True, message=message, value=smallest * topo.scale**3, limit=floor * topo.scale**3, details=details)


def _check_size(topo: _Topology, options: GateOptions) -> GateCheck:
    size = topo.diagonal * topo.scale
    details = {"box_size_m": [d * topo.scale for d in topo.box_size]}
    ok = options.min_size_m <= size <= options.max_size_m
    if ok:
        message = f"the model is {length_text(size)} across (bounding-box diagonal), a plausible size"
        return GateCheck(code="scale_suspect", severity="fail", passed=True, message=message, value=size, details=details)
    if size > options.max_size_m:
        message = f"the model is {length_text(size)} across after unit conversion, larger than {length_text(options.max_size_m)}: the file's length unit is probably wrong"
        return GateCheck(code="scale_suspect", severity="fail", passed=False, message=message, value=size, limit=options.max_size_m, details=details)
    message = f"the model is {length_text(size)} across after unit conversion, smaller than {length_text(options.min_size_m)}: the file's length unit is probably wrong"
    return GateCheck(code="scale_suspect", severity="fail", passed=False, message=message, value=size, limit=options.min_size_m, details=details)


def _check_surface_mesh(topo: _Topology, options: GateOptions) -> list[GateCheck]:
    """A coarse triangulation of every face must exist, cover the face's exact area and, body by body, close up."""
    if not options.check_tessellation:
        return [GateCheck(code="surface_mesh_not_checked", severity="info", passed=True, message="the surface triangulation check is switched off")]
    from fea.mesh.surface import (  # outside the try: a broken install is an error, not a finding about the part
        surface_checks,
        tessellate,
    )

    try:
        tess = tessellate(
            topo.shape,
            topo.scale,
            linear_deflection=options.tessellation_linear_deflection,
            angular_deflection=options.tessellation_angular_deflection,
            relative=True,
            cad_properties=False,
        )
        found = surface_checks(tess)
    except Exception as exc:  # noqa: BLE001 - a triangulation that cannot be made is itself the finding
        message = f"the surfaces could not be triangulated for the check: {exc}"
        return [GateCheck(code="surface_mesh_not_checked", severity=options.unchecked_severity, passed=False, message=message)]
    covered = _check_face_areas(topo, options, found.get("face_area_m2", []))
    missing = [int(i) for i in found.get("faces_without_triangles", [])]
    open_bodies = [b["id"] for b in found.get("bodies", []) if not (b["closed"] and b["edge_manifold"] and b["consistently_oriented"])]
    n = int(found.get("n_triangles", 0))
    details = {"triangles": n, "faces_without_triangles": missing[:MAX_DETAIL_ITEMS], "open_bodies": open_bodies[:MAX_DETAIL_ITEMS]}
    if not missing and not open_bodies:
        message = f"every face triangulates and every body's triangulated surface is closed ({n} triangles, coarse)"
        return [GateCheck(code="surface_mesh", severity="warn", passed=True, message=message, value=0.0, details=details), covered]
    parts = []
    if missing:
        parts.append(f"{len(missing)} face(s) could not be triangulated (faces {_ids_text(missing, options.max_listed)})")
    if open_bodies:
        parts.append(f"the triangulated surface of body {', '.join(str(b) for b in open_bodies)} is not closed, manifold and consistently oriented")
    message = "; ".join(parts) + ": meshing is likely to fail there"
    value = float(len(missing) + len(open_bodies))
    return [GateCheck(code="surface_mesh", severity="warn", passed=False, message=message, where=missing, value=value, details=details), covered]


def _check_face_areas(topo: _Topology, options: GateOptions, triangulated_m2: list[float]) -> GateCheck:
    """Each face's triangles must cover the area its exact surface integral gives.

    BRepCheck can call a shape valid whose face boundary folds back in surface coordinates (healing makes
    such shapes from a file with one wrong edge direction); its volume is then wrong. The integral and the
    triangulation read the boundary in different ways and disagree by about half on those faces. Faces without
    any triangle are reported by ``surface_mesh``.
    """
    limit = options.face_area_mismatch_rel
    worst = 0.0
    bad: list[dict[str, Any]] = []
    for i, (exact, drawn_m2) in enumerate(zip(topo.areas, triangulated_m2, strict=False), start=1):
        exact_m2 = exact * topo.scale**2
        if not drawn_m2 > 0.0 or exact_m2 == 0.0:
            continue
        off = abs(drawn_m2 / exact_m2 - 1.0)
        worst = max(worst, off)
        if off > limit:
            bad.append({"face": i, "area_m2": exact_m2, "triangulated_m2": float(drawn_m2)})
    if not bad:
        message = f"the triangles of every face cover its exact area (largest difference {worst:.2g} of the area)"
        return GateCheck(code="face_area_mismatch", severity="fail", passed=True, message=message, value=worst, limit=limit)
    ids = [f["face"] for f in bad]
    message = (
        f"{len(bad)} face(s) whose triangles do not cover their exact area (off by up to {worst:.2g} of it): faces "
        f"{_ids_text(ids, options.max_listed)}. The boundary of such a face is described wrongly, so the part's volume cannot be trusted"
    )
    details = {"faces": bad[:MAX_DETAIL_ITEMS], "n_faces": len(bad)}
    return GateCheck(code="face_area_mismatch", severity="fail", passed=False, message=message, where=ids, value=worst, limit=limit, details=details)


def _check_unit(topo: _Topology, options: GateOptions) -> GateCheck:
    expected = options.expected_unit_scale_to_m
    if expected is None:
        return GateCheck(code="unit_not_mm", severity="info", passed=True, message=f"the file's length unit is {unit_label(topo.scale)}; no unit is expected", value=topo.scale)
    same = abs(topo.scale - expected) <= 1e-9 * expected
    details = {"unit": unit_label(topo.scale), "expected_unit": unit_label(expected)}
    if same:
        return GateCheck(code="unit_not_mm", severity="warn", passed=True, message=f"the file's length unit is {unit_label(topo.scale)}, as expected", value=topo.scale, limit=expected, details=details)
    message = f"the file's length unit is {unit_label(topo.scale)}, not {unit_label(expected)}; lengths were converted to metres with the factor {topo.scale:g}"
    return GateCheck(code="unit_not_mm", severity="warn", passed=False, message=message, value=topo.scale, limit=expected, details=details)


# ============================================================================== validity (BRepCheck)
_NO_ERROR = BRepCheck_Status.BRepCheck_NoError
_KIND_NAMES = {
    TopAbs_SOLID: "solid", TopAbs_SHELL: "shell", TopAbs_FACE: "face", TopAbs_WIRE: "wire",
    TopAbs_EDGE: "edge", TopAbs_VERTEX: "vertex",
}  # fmt: skip


def _check_valid(topo: _Topology, options: GateOptions) -> GateCheck:
    analyzer = BRepCheck_Analyzer(topo.shape, True)
    if analyzer.IsValid():
        return GateCheck(code="invalid_shape", severity="fail", passed=True, message="OpenCascade's validity check (BRepCheck) found no defect", value=0)
    culprits = _invalid_sub_shapes(analyzer, topo.shape)
    lines: list[str] = []
    named: list[dict[str, Any]] = []
    for k, sub in enumerate(culprits[:MAX_DETAIL_ITEMS]):
        statuses = _statuses(sub, topo)
        named.append({"sub_shape": _describe(topo, sub), "kind": _KIND_NAMES.get(sub.ShapeType(), "shape"), "faces": topo.face_ids([sub]), "statuses": statuses})
        if k < options.max_listed:
            lines.append(f"{named[-1]['sub_shape']}: {', '.join(statuses) or 'defect reported, kind not available'}")
    if len(culprits) > options.max_listed:
        lines.append(f"and {len(culprits) - options.max_listed} more")
    message = f"OpenCascade's validity check (BRepCheck) failed on {len(culprits)} sub-shape(s): " + "; ".join(lines)
    return GateCheck(code="invalid_shape", severity="fail", passed=False, message=message, where=topo.face_ids(culprits), value=len(culprits), details={"sub_shapes": named, "n_sub_shapes": len(culprits)})


def _invalid_sub_shapes(analyzer: BRepCheck_Analyzer, shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """The lowest sub-shapes BRepCheck rejects: invalid themselves while all their children are valid."""
    seen = ShapeMap()
    found: list[TopoDS_Shape] = []

    def walk(s: TopoDS_Shape) -> None:
        if seen.Contains(s):
            return
        seen.Add(s)
        bad_child = False
        children = TopoDS_Iterator(s)
        while children.More():
            child = children.Value()
            if not analyzer.IsValid(child):
                bad_child = True
                walk(child)
            children.Next()
        if not bad_child:
            found.append(s)

    walk(shape)
    return found


def _describe(topo: _Topology, sub: TopoDS_Shape) -> str:
    kind = sub.ShapeType()
    name = _KIND_NAMES.get(kind, "shape")
    if kind == TopAbs_FACE:
        return f"face {topo.faces.FindIndex(sub)}"
    if kind == TopAbs_SOLID:
        return f"body {topo.solids.FindIndex(sub)}"
    if kind == TopAbs_SHELL:
        return f"shell {topo.shells.FindIndex(sub)}"
    owners = topo.face_ids([sub])
    return f"{name} on face(s) {_ids_text(owners, 6)}" if owners else name


def _statuses(sub: TopoDS_Shape, topo: _Topology) -> list[str]:
    """Named BRepCheck statuses for a rejected sub-shape, as far as this binding can read them.

    OCP 8.0.1 cannot return BRepCheck's status lists, so the statuses are recomputed through the
    per-shape checkers that hand back a single status (shell, face and wire checks). Edge, vertex
    and solid defects are located but not named.
    """
    names: list[str] = []

    def add(status: BRepCheck_Status, what: str) -> None:
        if status != _NO_ERROR:
            text = f"{status.name} ({what})"
            if text not in names:
                names.append(text)

    try:
        kind = sub.ShapeType()
        if kind == TopAbs_SHELL:
            checker = BRepCheck_Shell(TopoDS.Shell(sub))
            add(checker.Closed(), "shell closure")
            add(checker.Orientation(), "face orientation in the shell")
        elif kind == TopAbs_FACE:
            face = TopoDS.Face(sub)
            checker = BRepCheck_Face(face)
            add(checker.IntersectWires(), "wires cross")
            add(checker.ClassifyWires(), "wire nesting")
            add(checker.OrientationOfWires(), "wire orientation")
            wires = TopExp_Explorer(face, TopAbs_WIRE)
            while wires.More():
                wire_check = BRepCheck_Wire(TopoDS.Wire(wires.Current()))
                add(wire_check.Orientation(face), "wire orientation on the face")
                add(wire_check.Closed2d(face), "wire closure on the surface")
                add(wire_check.SelfIntersect(face, TopoDS_Edge(), TopoDS_Edge()), "wire crosses itself")
                wires.Next()
        elif kind == TopAbs_WIRE:
            add(BRepCheck_Wire(TopoDS.Wire(sub)).Closed(), "wire closure")
    except Exception as exc:  # noqa: BLE001 - naming a defect must never hide that there is one
        log.debug("could not name a BRepCheck status: %s", exc)
    return names


# ============================================================================== closure
def edge_use_counts(container: TopoDS_Shape) -> list[tuple[TopoDS_Shape, int]]:
    """Each non-degenerate edge of a shell (or loose face set) with the number of face sides that use it."""
    owners = _ancestors(container, TopAbs_EDGE, TopAbs_FACE)
    out = []
    for i in range(1, owners.Extent() + 1):
        edge = owners.FindKey(i)
        if BRep_Tool.Degenerated_s(TopoDS.Edge(edge)):
            continue
        out.append((edge, owners.FindFromIndex(i).Extent()))
    return out


def _check_closed(topo: _Topology, options: GateOptions) -> list[GateCheck]:
    """Three checks from one count of how many face sides use each edge, shell by shell."""
    free: list[TopoDS_Shape] = []
    multiple: list[TopoDS_Shape] = []
    open_shells: list[int] = []
    open_details: list[dict[str, int]] = []
    crowded: list[dict[str, Any]] = []
    in_shells = ShapeMap()
    for index, shell in enumerate(items(topo.shells), start=1):
        TopExp.MapShapes_s(shell, TopAbs_FACE, in_shells)
        counts = edge_use_counts(shell)
        shell_free = [e for e, n in counts if n == 1]
        free += shell_free
        shared = [(e, n) for e, n in counts if n > 2]
        multiple += [e for e, _ in shared]
        crowded += [{"faces": topo.face_ids([e]), "uses": n} for e, n in shared[:MAX_DETAIL_ITEMS]]
        if shell_free:
            open_shells.append(index)
            open_details.append({"shell": index, "free_edges": len(shell_free)})
    loose = [f for f in items(topo.faces) if not in_shells.Contains(f)]
    if loose:
        builder, group = BRep_Builder(), TopoDS_Compound()
        builder.MakeCompound(group)
        for f in loose:
            builder.Add(group, f)
        counts = edge_use_counts(group)
        free += [e for e, n in counts if n == 1]
        shared = [(e, n) for e, n in counts if n > 2]
        multiple += [e for e, _ in shared]
        crowded += [{"faces": topo.face_ids([e]), "uses": n} for e, n in shared[:MAX_DETAIL_ITEMS]]

    n_edges = topo.edges.Extent()
    shells = {"shells": topo.shells.Extent(), "open_shells": open_details[:MAX_DETAIL_ITEMS]}
    if open_shells:
        message = f"{len(open_shells)} of {topo.shells.Extent()} shell(s) not closed (not watertight): shell(s) {_ids_text(open_shells, options.max_listed)}"
        closed = GateCheck(code="not_closed", severity="fail", passed=False, message=message, where=topo.face_ids(free), value=len(open_shells), details=shells)
    else:
        closed = GateCheck(code="not_closed", severity="fail", passed=True, message=f"all {topo.shells.Extent()} shell(s) are closed", value=0, details=shells)

    if free:
        ids = topo.face_ids(free)
        message = f"{len(free)} free edge(s) (an edge used by one face only), on faces {_ids_text(ids, options.max_listed)}"
        free_check = GateCheck(code="free_edge", severity="fail", passed=False, message=message, where=ids, value=len(free), details={"free_edges": len(free), "edges": n_edges, "loose_faces": len(loose)})
    else:
        free_check = GateCheck(code="free_edge", severity="fail", passed=True, message="no free edges", value=0, details={"free_edges": 0, "edges": n_edges})

    if multiple:
        ids = topo.face_ids(multiple)
        message = f"{len(multiple)} non-manifold edge(s) (an edge shared by more than two faces), on faces {_ids_text(ids, options.max_listed)}"
        manifold = GateCheck(code="non_manifold_edge", severity="fail", passed=False, message=message, where=ids, value=len(multiple), details={"non_manifold_edges": crowded[:MAX_DETAIL_ITEMS], "edges": n_edges})
    else:
        manifold = GateCheck(code="non_manifold_edge", severity="fail", passed=True, message="no non-manifold edges", value=0, details={"non_manifold_edges": [], "edges": n_edges})
    return [closed, free_check, manifold]


# ============================================================================== tolerances, edges, faces
def _check_tolerances(topo: _Topology, options: GateOptions) -> list[GateCheck]:
    warn_limit = max(options.tolerance_warn_abs_m / topo.scale, options.tolerance_warn_rel * topo.diagonal)
    fail_limit = options.tolerance_fail_rel * topo.diagonal
    largest = 0.0
    over_warn: list[TopoDS_Shape] = []
    over_fail: list[TopoDS_Shape] = []
    by_kind: dict[str, float] = {}
    for kind, group, tolerance_of in (
        ("vertices", items(topo.vertices), lambda s: BRep_Tool.Tolerance_s(TopoDS.Vertex(s))),
        ("edges", items(topo.edges), lambda s: BRep_Tool.Tolerance_s(TopoDS.Edge(s))),
        ("faces", items(topo.faces), lambda s: BRep_Tool.Tolerance_s(TopoDS.Face(s))),
    ):
        for sub in group:
            tol = tolerance_of(sub)
            largest = max(largest, tol)
            by_kind[kind] = max(by_kind.get(kind, 0.0), tol * topo.scale)
            if tol > fail_limit:
                over_fail.append(sub)
            elif tol > warn_limit:
                over_warn.append(sub)
    value = largest * topo.scale
    text = topo.length_text(largest)
    details = {"largest_m": by_kind, "over_fail_limit": len(over_fail), "over_warn_limit": len(over_warn) + len(over_fail)}
    if over_fail:
        ids = topo.face_ids(over_fail)
        message = f"the largest tolerance is {text}, above {topo.length_text(fail_limit)} ({options.tolerance_fail_rel:g} of the model size): {len(over_fail)} sub-shape(s) on faces {_ids_text(ids, options.max_listed)}"
        hard = GateCheck(code="tolerance_too_large", severity="fail", passed=False, message=message, where=ids, value=value, limit=fail_limit * topo.scale, details=details)
    else:
        hard = GateCheck(code="tolerance_too_large", severity="fail", passed=True, message=f"the largest tolerance is {text}", value=value, limit=fail_limit * topo.scale, details=details)
    if over_warn or over_fail:
        ids = topo.face_ids(over_warn + over_fail)
        message = f"{len(over_warn) + len(over_fail)} sub-shape(s) carry a tolerance above {topo.length_text(warn_limit)} (largest {text}), on faces {_ids_text(ids, options.max_listed)}"
        soft = GateCheck(code="tolerance_large", severity="warn", passed=False, message=message, where=ids, value=value, limit=warn_limit * topo.scale, details=details)
    else:
        soft = GateCheck(code="tolerance_large", severity="warn", passed=True, message=f"no tolerance above {topo.length_text(warn_limit)}", value=value, limit=warn_limit * topo.scale, details=details)
    return [hard, soft]


def _two_level(
    topo: _Topology,
    options: GateOptions,
    measured: list[tuple[TopoDS_Shape, float]],
    *,
    fail_code: str,
    warn_code: str,
    fail_rel: float,
    warn_rel: float,
    noun: str,
    measure: str,
) -> list[GateCheck]:
    """A fail check and a warn check for the smallest of some measured lengths."""
    fail_limit, warn_limit = fail_rel * topo.diagonal, warn_rel * topo.diagonal
    smallest = min((v for _, v in measured), default=math.inf)
    value = None if math.isinf(smallest) else smallest * topo.scale
    failing = [(s, v) for s, v in measured if v < fail_limit]
    warning = [(s, v) for s, v in measured if fail_limit <= v < warn_limit]
    out = []
    for code, severity, hits, limit, rel in (
        (fail_code, "fail", failing, fail_limit, fail_rel),
        (warn_code, "warn", warning, warn_limit, warn_rel),
    ):
        if hits:
            ids = topo.face_ids(s for s, _ in hits)
            low = min(v for _, v in hits)
            message = (
                f"{len(hits)} {noun}(s) with {measure} below {topo.length_text(limit)} ({rel:g} of the model size), "
                f"the smallest {topo.length_text(low)}, on faces {_ids_text(ids, options.max_listed)}"
            )
            smallest_first = sorted(hits, key=lambda h: h[1])[:MAX_DETAIL_ITEMS]
            details = {
                "count": len(hits), "measured": len(measured), "measure": measure,
                "smallest": [{"faces": topo.face_ids([s]), "value_m": v * topo.scale} for s, v in smallest_first],
            }  # fmt: skip
            out.append(GateCheck(code=code, severity=severity, passed=False, message=message, where=ids, value=low * topo.scale, limit=limit * topo.scale, details=details))
        else:
            message = f"no {noun} with {measure} below {topo.length_text(limit)}"
            out.append(GateCheck(code=code, severity=severity, passed=True, message=message, value=value, limit=limit * topo.scale, details={"count": 0, "measured": len(measured), "measure": measure}))
    return out


def _check_edges(topo: _Topology, options: GateOptions) -> list[GateCheck]:
    measured = [(e, length_of(e)) for e in items(topo.edges) if not BRep_Tool.Degenerated_s(TopoDS.Edge(e))]
    return _two_level(
        topo, options, measured, fail_code="tiny_edge", warn_code="small_edge",
        fail_rel=options.tiny_edge_rel, warn_rel=options.small_edge_rel, noun="edge", measure="length",
    )  # fmt: skip


def _check_faces(topo: _Topology, options: GateOptions) -> list[GateCheck]:
    measured = []
    for face, area in zip(items(topo.faces), topo.areas, strict=True):
        perimeter = length_of(face)
        width = 2.0 * abs(area) / perimeter if perimeter > 0.0 else 0.0
        measured.append((face, width))
    return _two_level(
        topo, options, measured, fail_code="sliver_face", warn_code="narrow_face",
        fail_rel=options.sliver_face_rel, warn_rel=options.narrow_face_rel, noun="face", measure="width (2 x area / perimeter)",
    )  # fmt: skip


# ============================================================================== heavy checks
def _check_self_intersection(topo: _Topology, options: GateOptions) -> GateCheck:
    if not options.check_self_intersection:
        return GateCheck(code="self_intersection_not_checked", severity="info", passed=True, message="the self-intersection check is switched off")
    request = {"op": "self_intersection", "parallel": options.self_intersection_parallel}
    outcome = _run_heavy(topo.shape, request, options, options.self_intersection_time_limit_s)
    if "problem" in outcome:
        message = f"the self-intersection check did not finish: {outcome['problem']}"
        return GateCheck(
            code="self_intersection_not_checked", severity=options.unchecked_severity, passed=False, message=message,
            value=outcome.get("seconds"), limit=options.self_intersection_time_limit_s,
        )  # fmt: skip
    findings = outcome["findings"]
    if not findings:
        return GateCheck(code="self_intersection", severity="fail", passed=True, message="no body intersects itself", value=0)
    ids = sorted({i for f in findings for i in f["faces"]})
    pairs = [f"faces {_ids_text(f['faces'], 6)} ({f['status']})" for f in findings]
    message = f"{len(findings)} self-intersection(s): " + _listing(pairs, options.max_listed)
    return GateCheck(code="self_intersection", severity="fail", passed=False, message=message, where=ids, value=len(findings), details={"findings": findings[:MAX_DETAIL_ITEMS], "n_findings": len(findings)})


def _check_overlap(topo: _Topology, options: GateOptions) -> GateCheck:
    if topo.n_solids < 2:
        return GateCheck(code="overlapping_bodies", severity="fail", passed=True, message="fewer than two bodies, so nothing can overlap", value=0)
    if not options.check_overlap:
        return GateCheck(code="overlap_not_checked", severity="info", passed=True, message="the overlapping-bodies check is switched off")
    request = {"op": "overlap", "rel": options.overlap_volume_rel}
    outcome = _run_heavy(topo.shape, request, options, options.overlap_time_limit_s)
    if "problem" in outcome:
        message = f"the overlapping-bodies check did not finish: {outcome['problem']}"
        return GateCheck(
            code="overlap_not_checked", severity=options.unchecked_severity, passed=False, message=message,
            value=outcome.get("seconds"), limit=options.overlap_time_limit_s,
        )  # fmt: skip
    findings = outcome["findings"]
    failed = [f for f in findings if "error" in f]
    overlaps = [f for f in findings if "volume" in f]
    if overlaps:
        worst = max(f["volume"] for f in overlaps) * topo.scale**3
        pairs = [f"bodies {f['bodies'][0]} and {f['bodies'][1]} share {f['volume'] * topo.scale**3:.4g} m^3" for f in overlaps]
        message = f"{len(overlaps)} pair(s) of bodies overlap: " + _listing(pairs, options.max_listed)
        listed = [{"bodies": f["bodies"], "shared_volume_m3": f["volume"] * topo.scale**3} for f in overlaps[:MAX_DETAIL_ITEMS]]
        details = {"pairs": listed, "n_pairs": len(overlaps), "not_computed": [f["bodies"] for f in failed[:MAX_DETAIL_ITEMS]]}
        return GateCheck(code="overlapping_bodies", severity="fail", passed=False, message=message, value=worst, details=details)
    if failed:
        pairs = [f"bodies {f['bodies'][0]} and {f['bodies'][1]} ({f['error']})" for f in failed]
        message = "the overlap of some body pairs could not be computed: " + _listing(pairs, options.max_listed)
        return GateCheck(code="overlap_not_checked", severity=options.unchecked_severity, passed=False, message=message, details={"pairs": failed[:MAX_DETAIL_ITEMS], "n_pairs": len(failed)})
    return GateCheck(code="overlapping_bodies", severity="fail", passed=True, message="no two bodies overlap", value=0.0)


def _run_heavy(shape: TopoDS_Shape, request: dict[str, Any], options: GateOptions, time_limit_s: float) -> dict[str, Any]:
    """Run one expensive check, inline or in the helper process; returns findings or a 'problem' text."""
    started = time.perf_counter()
    if options.isolation == "inline":
        try:
            return {"findings": _HEAVY_OPS[request["op"]](shape, request)}
        except Exception as exc:  # noqa: BLE001 - an OpenCascade failure here is a finding, not a crash
            return {"problem": f"OpenCascade raised {type(exc).__name__}: {exc}", "seconds": time.perf_counter() - started}
    folder = Path(tempfile.mkdtemp(prefix="fea_gate_"))
    try:
        brep = folder / "shape.brep"
        if not BRepTools.Write_s(shape, str(brep)):
            return {"problem": "the shape could not be written for the helper process"}
        try:
            reply = _WORKER.request({**request, "brep": str(brep)}, time_limit_s, options.worker_start_time_limit_s)
        except _WorkerError as exc:
            return {"problem": str(exc), "seconds": time.perf_counter() - started}
        if not reply.get("ok"):
            return {"problem": f"OpenCascade raised {reply.get('error', 'an error')}", "seconds": time.perf_counter() - started}
        return {"findings": reply["findings"]}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _self_intersection_findings(shape: TopoDS_Shape, request: dict[str, Any]) -> list[dict[str, Any]]:
    """Self-interferences of each body (or each shell when there is no body), with the faces involved."""
    topo_faces = shape_map(shape, TopAbs_FACE)
    edge_faces = _ancestors(shape, TopAbs_EDGE, TopAbs_FACE)
    vertex_faces = _ancestors(shape, TopAbs_VERTEX, TopAbs_FACE)

    def owners(sub: TopoDS_Shape) -> set[int]:
        kind = sub.ShapeType()
        if kind == TopAbs_FACE:
            return {topo_faces.FindIndex(sub)} - {0}
        table = edge_faces if kind == TopAbs_EDGE else vertex_faces if kind == TopAbs_VERTEX else None
        if table is None or not table.Contains(sub):
            return set()
        return {topo_faces.FindIndex(f) for f in table.FindFromKey(sub)} - {0}

    targets = items(shape_map(shape, TopAbs_SOLID))
    in_solids = ShapeMap()
    for solid in targets:
        TopExp.MapShapes_s(solid, TopAbs_SHELL, in_solids)
    targets += [s for s in items(shape_map(shape, TopAbs_SHELL)) if not in_solids.Contains(s)]
    found: set[tuple[str, tuple[int, ...]]] = set()
    for target in targets:
        analyzer = BOPAlgo_ArgumentAnalyzer()
        analyzer.SetShape1(target)
        analyzer.ArgumentTypeMode = False
        analyzer.SelfInterMode = True
        analyzer.SmallEdgeMode = False
        analyzer.RebuildFaceMode = False
        analyzer.TangentMode = False
        analyzer.MergeVertexMode = False
        analyzer.MergeEdgeMode = False
        analyzer.ContinuityMode = False
        analyzer.CurveOnSurfaceMode = False
        analyzer.SetRunParallel(bool(request.get("parallel", True)))
        analyzer.Perform()
        for result in analyzer.GetCheckResult():
            ids: set[int] = set()
            for sub in list(result.GetFaultyShapes1()) + list(result.GetFaultyShapes2()):
                ids |= owners(sub)
            found.add((result.GetCheckStatus().name, tuple(sorted(ids))))
    return [{"status": status, "faces": list(ids)} for status, ids in sorted(found)]


def _overlap_findings(shape: TopoDS_Shape, request: dict[str, Any]) -> list[dict[str, Any]]:
    """Pairs of bodies whose Boolean common has real volume (in file units cubed)."""
    solids = items(shape_map(shape, TopAbs_SOLID))
    boxes = []
    for solid in solids:
        box = Bnd_Box()
        BRepBndLib.Add_s(solid, box, False)
        boxes.append(box)
    volumes = [abs(volume_of(s)) for s in solids]
    rel = float(request.get("rel", 1e-6))
    out: list[dict[str, Any]] = []
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            if boxes[i].IsOut(boxes[j]):
                continue
            pair = [i + 1, j + 1]
            try:
                common = BRepAlgoAPI_Common(solids[i], solids[j])
                if not common.IsDone():
                    out.append({"bodies": pair, "error": "the Boolean common failed"})
                    continue
                shared = abs(volume_of(common.Shape()))
            except Exception as exc:  # noqa: BLE001 - reported per pair
                out.append({"bodies": pair, "error": f"{type(exc).__name__}"})
                continue
            if shared > rel * min(volumes[i], volumes[j]):
                out.append({"bodies": pair, "volume": shared})
    return out


_HEAVY_OPS: dict[str, Callable[[TopoDS_Shape, dict[str, Any]], list[dict[str, Any]]]] = {
    "self_intersection": _self_intersection_findings,
    "overlap": _overlap_findings,
}


# ============================================================================== helper process
class _WorkerError(Exception):
    """The helper process timed out, crashed or could not start."""


class _Worker:
    """One long-lived helper process that runs the heavy checks, one request at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._replies: queue.Queue[str | None] = queue.Queue()

    def _start(self, start_time_limit_s: float) -> None:
        source_root = Path(__file__).resolve().parents[2]
        code = f"import sys; sys.path.insert(0, {str(source_root)!r}); from fea.geometry.gate import _worker_main; _worker_main()"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.Popen(
                [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", creationflags=flags,
            )  # fmt: skip
        except OSError as exc:
            raise _WorkerError(f"the helper process could not be started ({exc})") from exc
        replies: queue.Queue[str | None] = queue.Queue()

        def pump() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                replies.put(line)
            replies.put(None)

        threading.Thread(target=pump, name="fea-gate-worker-reader", daemon=True).start()
        self._process, self._replies = process, replies
        try:
            ready = replies.get(timeout=start_time_limit_s)
        except queue.Empty:
            self._kill()
            raise _WorkerError(f"the helper process did not start within {start_time_limit_s:g} s") from None
        if ready is None or ready.strip() != "ready":
            self._kill()
            raise _WorkerError("the helper process failed while starting")

    def _kill(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            try:
                process.kill()
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def request(self, payload: dict[str, Any], time_limit_s: float, start_time_limit_s: float) -> dict[str, Any]:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._start(start_time_limit_s)
            process = self._process
            assert process is not None and process.stdin is not None
            try:
                process.stdin.write(json.dumps(payload) + "\n")
                process.stdin.flush()
            except OSError as exc:
                self._kill()
                raise _WorkerError(f"the helper process stopped ({exc})") from exc
            try:
                line = self._replies.get(timeout=time_limit_s)
            except queue.Empty:
                self._kill()
                raise _WorkerError(f"stopped at the time limit of {time_limit_s:g} s") from None
            if line is None:
                code = process.poll()
                self._kill()
                raise _WorkerError(f"the helper process crashed (exit code {code})")
            return json.loads(line)

    def close(self) -> None:
        with self._lock:
            self._kill()


_WORKER = _Worker()
atexit.register(_WORKER.close)


def _worker_main() -> None:
    """The helper process: read one JSON request per line, answer with one JSON line."""
    # OpenCascade prints to the C-level stdout; keep the reply channel clean by moving it aside.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - lives as long as the process
    channel.write("ready\n")
    channel.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            shape = TopoDS_Shape()
            if not BRepTools.Read_s(shape, request["brep"], BRep_Builder()):
                raise RuntimeError("the shape file could not be read")
            reply = {"ok": True, "findings": _HEAVY_OPS[request["op"]](shape, request)}
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the caller as data
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        channel.write(json.dumps(reply) + "\n")
        channel.flush()
