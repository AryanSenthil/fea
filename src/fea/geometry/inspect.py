"""Read face and body facts off an OpenCascade shape, in metres.

Face ids are 1-based positions in ``TopExp.MapShapes_s(shape, TopAbs_FACE, map)`` order and body ids the
same for ``TopAbs_SOLID``: the order of the cached ``.brep``. OCP is imported inside the functions that need
it, so a Gmsh worker can import ``face_signature`` without loading OpenCascade (the two never share a process).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

from fea.core.errors import GeometryError, InputError
from fea.core.geometry import BodyInfo, FaceInfo

log = logging.getLogger(__name__)

#: A concave cylindrical face is a hole when it, together with the coaxial, same-radius concave faces of the
#: same body it is joined to edge by edge, covers at least this many degrees around its axis (a hole split
#: into two halves still counts; a concave fillet or a slot end does not, however many pieces it is cut into).
#: 0 makes every concave cylinder a hole, fillets included.
HOLE_MIN_WRAP_DEG = 359.0
#: Freeform faces are reported as plane, cylinder, cone or sphere when they fit one within
#: max(face tolerance, this x the face's bounding-box diagonal).
CANONICAL_REL_TOL = 1e-6
#: "Same radius" and "same axis line" when grouping the faces of one hole, relative to the radius.
SAME_AXIS_REL_TOL = 1e-6
#: Two axes are parallel when the cosine of the angle between them is at least this.
SAME_AXIS_MIN_COS = 1.0 - 1e-9
#: Rounding allowed on the angle a hole must cover.
HOLE_WRAP_SLACK_DEG = 1e-9
#: Points followed along each boundary edge when measuring the angle a cylindrical face covers.
SPAN_SAMPLES = 32
#: Direction components smaller than this are written as exactly zero.
DIRECTION_SNAP = 1e-12

Vec = tuple[float, float, float]
BBox = tuple[float, float, float, float, float, float]


# ----------------------------------------------------------------- small vector helpers (pure Python)
def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a: Vec) -> float:
    return math.sqrt(_dot(a, a))


def _scale(a: Vec, k: float) -> Vec:
    return (a[0] * k, a[1] * k, a[2] * k)


def _snap(d: Vec) -> Vec:
    """Unit vector with tiny components set to exactly zero (and no negative zeros)."""
    n = _norm(d)
    u = [c / n for c in d]
    u = [0.0 if abs(c) < DIRECTION_SNAP else c for c in u]
    n = math.sqrt(sum(c * c for c in u))
    return (u[0] / n + 0.0, u[1] / n + 0.0, u[2] / n + 0.0)


def canonical_axis(d: Vec) -> Vec:
    """The sign of an axis direction chosen so its largest component is positive (ties: x before y before z)."""
    u = _snap(d)
    big = max(abs(c) for c in u)
    for c in u:
        if abs(c) >= big - 1e-12:
            return u if c > 0 else _snap(_scale(u, -1.0))
    return u


def _project_on_line(p: Vec, origin: Vec, direction: Vec) -> Vec:
    t = _dot(_sub(p, origin), direction)
    return (origin[0] + t * direction[0], origin[1] + t * direction[1], origin[2] + t * direction[2])


# ----------------------------------------------------------------- OCP access
def _index_map(shape: Any, kind: Any) -> Any:
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher
    from OCP.TopExp import TopExp

    m = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def faces_in_order(shape: Any) -> list[Any]:
    """The ``TopoDS_Face`` objects of a shape in id order (list index 0 is face 1)."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS

    m = _index_map(shape, TopAbs_FACE)
    return [TopoDS.Face(m.FindKey(i)) for i in range(1, m.Size() + 1)]


def solids_in_order(shape: Any) -> list[Any]:
    """The ``TopoDS_Solid`` objects of a shape in id order (list index 0 is body 1)."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopoDS import TopoDS

    m = _index_map(shape, TopAbs_SOLID)
    return [TopoDS.Solid(m.FindKey(i)) for i in range(1, m.Size() + 1)]


def _pnt(p: Any) -> Vec:
    return (p.X(), p.Y(), p.Z())


def _bbox_raw(shape: Any) -> BBox | None:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)  # exact geometry, not enlarged by tolerances
    if box.IsVoid():
        return None
    lo, hi = box.CornerMin(), box.CornerMax()
    return (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())


def _bbox(shape: Any, s: float, fallback: Vec) -> BBox:
    raw = _bbox_raw(shape)
    if raw is None:
        return (*fallback, *fallback)
    return tuple(v * s for v in raw)  # type: ignore[return-value]


def shape_bbox(shape: Any, unit_scale_to_m: float) -> BBox:
    """Exact axis-aligned bounding box of a shape in metres: (xmin, ymin, zmin, xmax, ymax, zmax)."""
    s = _check_scale(unit_scale_to_m)
    raw = _bbox_raw(shape)
    if raw is None:
        raise GeometryError("the shape is empty: it has no bounding box", hint="check that the import produced solids")
    return tuple(v * s for v in raw)  # type: ignore[return-value]


def _surface_props(face: Any) -> tuple[float, Vec]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass(), _pnt(props.CentreOfMass())


def _volume_props(solid: Any) -> tuple[float, Vec]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, props)
    return props.Mass(), _pnt(props.CentreOfMass())


_UV_TRIES = ((0.5, 0.5), (0.37, 0.41), (0.23, 0.71), (0.81, 0.19), (0.62, 0.88))


def _point_and_normal(adaptor: Any, uv: tuple[float, float, float, float]) -> tuple[Vec, Vec] | None:
    """A point on the underlying surface and its natural unit normal (D1U x D1V), avoiding degenerate spots."""
    from OCP.gp import gp_Pnt, gp_Vec

    umin, umax, vmin, vmax = uv
    for fu, fv in _UV_TRIES:
        u, v = umin + fu * (umax - umin), vmin + fv * (vmax - vmin)
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        adaptor.D1(u, v, p, du, dv)
        n = du.Crossed(dv)
        mag = n.Magnitude()
        if mag > 1e-14 * max(du.Magnitude() * dv.Magnitude(), 1e-300):
            return _pnt(p), (n.X() / mag, n.Y() / mag, n.Z() / mag)
    return None


def _primitive(face: Any, adaptor: Any, recognize: bool) -> tuple[str, Any]:
    """(surface type, gp primitive or None)."""
    from OCP.GeomAbs import GeomAbs_SurfaceType as ST

    t = adaptor.GetType()
    if t == ST.GeomAbs_Plane:
        return "plane", adaptor.Plane()
    if t == ST.GeomAbs_Cylinder:
        return "cylinder", adaptor.Cylinder()
    if t == ST.GeomAbs_Cone:
        return "cone", adaptor.Cone()
    if t == ST.GeomAbs_Sphere:
        return "sphere", adaptor.Sphere()
    if t == ST.GeomAbs_Torus:
        return "torus", adaptor.Torus()
    base = "bspline" if t in (ST.GeomAbs_BSplineSurface, ST.GeomAbs_BezierSurface) else "other"
    if recognize:
        found = _recognize(face)
        if found is not None:
            return found
    return base, None


def _recognize(face: Any) -> tuple[str, Any] | None:
    """Fit a plane, cylinder, cone or sphere to a freeform face, within ``CANONICAL_REL_TOL``."""
    from OCP.BRep import BRep_Tool
    from OCP.gp import gp_Cone, gp_Cylinder, gp_Pln, gp_Sphere
    from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition

    raw = _bbox_raw(face)
    if raw is None:
        return None
    diag = _norm(_sub(raw[3:], raw[:3]))
    tol = max(BRep_Tool.Tolerance_s(face), CANONICAL_REL_TOL * diag)
    try:
        rec = ShapeAnalysis_CanonicalRecognition(face)
        for name, prim, test in (
            ("plane", gp_Pln(), "IsPlane"),
            ("cylinder", gp_Cylinder(), "IsCylinder"),
            ("cone", gp_Cone(), "IsCone"),
            ("sphere", gp_Sphere(), "IsSphere"),
        ):
            rec.ClearStatus()
            if getattr(rec, test)(tol, prim):
                return name, prim
    except Exception as exc:  # recognition is a bonus; never fail an import over it
        log.debug("canonical recognition failed: %s", exc)
    return None


def _axial_range(face: Any, origin: Vec, direction: Vec) -> tuple[float, float]:
    """Where a face starts and ends along an axis, from samples of its boundary edges (file units)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS

    edges = _index_map(face, TopAbs_EDGE)
    ts: list[float] = []
    for k in range(1, edges.Size() + 1):
        curve = BRepAdaptor_Curve(TopoDS.Edge(edges.FindKey(k)))
        a, b = curve.FirstParameter(), curve.LastParameter()
        for j in range(9):
            ts.append(_dot(_sub(_pnt(curve.Value(a + (b - a) * j / 8)), origin), direction))
    return (min(ts), max(ts)) if ts else (0.0, 0.0)


def _axis_frame(direction: Vec) -> tuple[Vec, Vec]:
    """Two unit vectors that complete an axis direction to a right-handed frame."""
    k = min(range(3), key=lambda i: abs(direction[i]))
    x = _snap(_cross(direction, tuple(1.0 if i == k else 0.0 for i in range(3))))  # type: ignore[arg-type]
    return x, _cross(direction, x)


def _angle_about(p: Vec, origin: Vec, frame: tuple[Vec, Vec]) -> float:
    """Angle (rad) of a point around an axis in the given frame."""
    rel = _sub(p, origin)
    return math.atan2(_dot(rel, frame[1]), _dot(rel, frame[0]))


def _follow(angle_at: Any, start: float, a: tuple[float, float], b: tuple[float, float], steps: int) -> list[float]:
    """The angle along a straight line in surface coordinates from a to b, without jumps of a whole turn."""
    out, last = [], start
    for k in range(1, steps + 1):
        raw = angle_at(a[0] + (b[0] - a[0]) * k / steps, a[1] + (b[1] - a[1]) * k / steps)
        last = raw + 2.0 * math.pi * round((last - raw) / (2.0 * math.pi))
        out.append(last)
    return out


def _angular_span(face: Any, adaptor: Any, uv: tuple[float, float, float, float], origin: Vec, direction: Vec) -> tuple[Vec, float]:
    """The angle a face of cylindrical shape covers around an axis: (unit direction of its middle, width in rad).

    The face is one connected piece, so the angles it covers are one interval, and both ends of it lie on the
    boundary. The boundary is followed in surface coordinates, where the angle has no jump, so an oblique or
    wavy end does not matter and a seam counts at both of its sides.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    def angle_at(u: float, v: float) -> float:
        return _angle_about(_pnt(adaptor.Value(u, v)), origin, frame)

    frame = _axis_frame(direction)
    middle = (0.5 * (uv[0] + uv[1]), 0.5 * (uv[2] + uv[3]))
    zero = angle_at(*middle)
    lo, hi = math.inf, -math.inf
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        if BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 1.0) is None:  # the adaptor would crash the process
            continue
        curve = BRepAdaptor_Curve2d(edge, face)
        a, b = curve.FirstParameter(), curve.LastParameter()
        points = [curve.Value(a + (b - a) * k / SPAN_SAMPLES) for k in range(SPAN_SAMPLES + 1)]
        at = (points[0].X(), points[0].Y())
        last = _follow(angle_at, zero, middle, at, SPAN_SAMPLES)[-1]
        lo, hi = min(lo, last), max(hi, last)
        for p in points[1:]:
            here = (p.X(), p.Y())
            last = _follow(angle_at, last, at, here, 1)[-1]
            lo, hi, at = min(lo, last), max(hi, last), here
    if hi < lo:  # no usable boundary: the corners of the surface patch
        ends = [_follow(angle_at, zero, middle, c, SPAN_SAMPLES)[-1] for c in ((uv[0], uv[2]), (uv[1], uv[2]), (uv[0], uv[3]), (uv[1], uv[3]))]
        lo, hi = min(ends), max(ends)
    mid = 0.5 * (lo + hi)
    return _add(_scale(frame[0], math.cos(mid)), _scale(frame[1], math.sin(mid))), hi - lo


def _covered_deg(spans: list[tuple[float, float]]) -> float:
    """Degrees of a full turn covered by the union of angular intervals (rad)."""
    turn = 2.0 * math.pi
    pieces: list[tuple[float, float]] = []
    for lo, hi in spans:
        width = hi - lo
        if width >= turn * (1.0 - 1e-12):
            return 360.0
        start = lo % turn
        pieces.append((start, min(start + width, turn)))
        if start + width > turn:
            pieces.append((0.0, start + width - turn))
    covered, end = 0.0, 0.0
    for lo, hi in sorted(pieces):
        covered += max(0.0, hi - max(lo, end))
        end = max(end, hi)
    return math.degrees(covered)


def _border_length(face: Any) -> float:
    """Length of a face's border, holes included, in the shape's own unit.

    The seam of a closed surface (a full cylinder meets itself along a line) is no border, and an edge without length
    (the tip of a cone) has none.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS

    edges = _index_map(face, TopAbs_EDGE)
    total = 0.0
    for i in range(1, edges.Size() + 1):
        edge = TopoDS.Edge(edges.FindKey(i))
        if not BRep_Tool.Degenerated_s(edge) and not BRep_Tool.IsClosed_s(edge, face):
            total += GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(edge))
    return total


def _face_facts(face: Any, fid: int, body: int, body_sign: float, s: float, recognize: bool, edge_ids: Any) -> dict[str, Any]:
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS

    adaptor = BRepAdaptor_Surface(face, True)
    area, cen = _surface_props(face)
    uv = BRepTools.UVBounds_s(face)
    sign = (-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0) * body_sign
    pn = _point_and_normal(adaptor, uv)
    kind, prim = _primitive(face, adaptor, recognize)

    facts: dict[str, Any] = {
        "id": fid,
        "body": body,
        "surface_type": kind,
        "area": area * s * s,
        "centroid": _scale(cen, s),
        "bbox": _bbox(face, s, _scale(cen, s)),
        "n_edges": _index_map(face, TopAbs_EDGE).Size(),
        "perimeter": _border_length(face) * s,
        "_tol": BRep_Tool.Tolerance_s(face) * s,
    }
    outward = _scale(pn[1], sign) if pn else None
    if prim is None:
        return facts
    if kind == "plane":
        d = _pnt(prim.Axis().Direction())
        if outward is None:  # cannot happen for a real plane; fall back to the frame's handedness
            outward = _scale(d, sign if prim.Position().Direct() else -sign)
        if _dot(d, outward) < 0:
            d = _scale(d, -1.0)
        facts["normal"] = _snap(d)
    elif kind == "cylinder":
        loc, d = _pnt(prim.Axis().Location()), _snap(_pnt(prim.Axis().Direction()))
        r = prim.Radius()
        facts["axis_direction"] = canonical_axis(d)
        facts["axis_origin"] = _scale(_project_on_line(cen, loc, d), s)
        facts["radius"] = r * s
        concave = False
        if pn is not None:
            radial = _sub(pn[0], _project_on_line(pn[0], loc, d))
            concave = _dot(outward, radial) < 0
        facts["_concave"] = concave
        if concave:
            edges = _index_map(face, TopAbs_EDGE)
            facts["_edges"] = {edge_ids.FindIndex(edges.FindKey(k)) for k in range(1, edges.Size() + 1)}
            facts["_edge_tol"] = max((BRep_Tool.Tolerance_s(TopoDS.Edge(edges.FindKey(k))) for k in range(1, edges.Size() + 1)), default=0.0) * s
            axis = facts["axis_direction"]
            facts["_span"] = _angular_span(face, adaptor, uv, loc, axis)
            facts["_ends"] = [_scale(_add(loc, _scale(axis, t)), s) for t in _axial_range(face, loc, axis)]
    elif kind == "cone":
        apex, d = _pnt(prim.Apex()), _snap(_pnt(prim.Axis().Direction()))
        if _dot(_sub(cen, apex), d) < 0:
            d = _snap(_scale(d, -1.0))
        facts["axis_origin"] = _scale(apex, s)
        facts["axis_direction"] = d
    elif kind == "sphere":
        facts["axis_origin"] = _scale(_pnt(prim.Location()), s)
        facts["axis_direction"] = canonical_axis(_pnt(prim.Position().Direction()))
        facts["radius"] = prim.Radius() * s
    elif kind == "torus":
        facts["axis_origin"] = _scale(_pnt(prim.Location()), s)
        facts["axis_direction"] = canonical_axis(_pnt(prim.Axis().Direction()))
        facts["radius"] = prim.MajorRadius() * s
    return facts


def _same_circle(f: dict[str, Any], g: dict[str, Any]) -> bool:
    """True when two cylindrical faces have the same radius and the same axis line along both of their lengths."""
    rf, rg = f["radius"], g["radius"]
    tol = max(SAME_AXIS_REL_TOL * max(rf, rg), *(x["_tol"] + y for x, y in ((f, g["_tol"]), (f, g["_edge_tol"]), (g, f["_edge_tol"]))))
    if abs(rf - rg) > tol or abs(_dot(f["axis_direction"], g["axis_direction"])) < SAME_AXIS_MIN_COS:
        return False
    return all(
        _norm(_sub(p, _project_on_line(p, other["axis_origin"], other["axis_direction"]))) <= tol
        for own, other in ((f, g), (g, f))
        for p in own["_ends"]
    )


def _mark_holes(facts: list[dict[str, Any]], min_wrap_deg: float) -> None:
    """Set ``is_hole`` on every cylindrical face: joined concave faces of one circle are judged together."""
    concave = []
    for f in facts:
        if f["surface_type"] == "cylinder" and "radius" in f:
            f["is_hole"] = False
            if f.get("_concave"):
                concave.append(f)
    by_edge: dict[tuple[int, int], list[int]] = {}
    for k, f in enumerate(concave):
        for edge in f["_edges"]:
            by_edge.setdefault((f["body"], edge), []).append(k)
    left = set(range(len(concave)))
    while left:
        group = [left.pop()]
        for k in group:  # grows while it is walked through
            joined = {j for edge in concave[k]["_edges"] for j in by_edge[concave[k]["body"], edge]} & left
            found = [j for j in sorted(joined) if _same_circle(concave[k], concave[j])]
            left.difference_update(found)
            group += found
        frame = _axis_frame(concave[group[0]]["axis_direction"])
        spans = []
        for k in group:
            middle, width = concave[k]["_span"]
            mid = _angle_about(middle, (0.0, 0.0, 0.0), frame)
            spans.append((mid - 0.5 * width, mid + 0.5 * width))
        hole = _covered_deg(spans) >= min_wrap_deg - HOLE_WRAP_SLACK_DEG
        for k in group:
            concave[k]["is_hole"] = hole


def _check_scale(unit_scale_to_m: float) -> float:
    s = float(unit_scale_to_m)
    if not (math.isfinite(s) and s > 0):
        raise InputError(f"unit_scale_to_m must be a positive number, got {unit_scale_to_m!r}")
    return s


def _check_names(names: Mapping[int, str] | None, count: int, what: str) -> dict[int, str]:
    out = dict(names or {})
    bad = sorted((k for k in out if not (isinstance(k, int) and 1 <= k <= count)), key=repr)
    if bad:
        raise InputError(
            f"{what} names are keyed by {what} id 1..{count}; these keys are not ids: {bad[:10]}",
            hint=f"key the {what} names by the 1-based MapShapes index",
            details={"bad_keys": [str(k) for k in bad[:50]], "count": count},
        )
    return out


def describe_shape(
    shape: Any,
    unit_scale_to_m: float,
    face_names: Mapping[int, str] | None = None,
    body_names: Mapping[int, str] | None = None,
    *,
    hole_min_wrap_deg: float = HOLE_MIN_WRAP_DEG,
    recognize_canonical: bool = True,
) -> tuple[list[BodyInfo], list[FaceInfo]]:
    """Every body and face of a shape, in metres, with ids in MapShapes order.

    A face that belongs to no solid gets body 0; a face shared by two solids belongs to the lower id.
    Plane normals point out of the material (an inside-out solid has its normals flipped back and a warning).
    """
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
    from OCP.TopoDS import TopoDS

    s = _check_scale(unit_scale_to_m)
    if shape is None or shape.IsNull():
        raise GeometryError("the shape is empty", hint="check that the import produced solids")
    fmap = _index_map(shape, TopAbs_FACE)
    smap = _index_map(shape, TopAbs_SOLID)
    n_faces, n_bodies = fmap.Size(), smap.Size()
    fnames = _check_names(face_names, n_faces, "face")
    bnames = _check_names(body_names, n_bodies, "body")

    owner = [0] * n_faces
    occurrence = [fmap.FindKey(i) for i in range(1, n_faces + 1)]  # the map keeps the first use of a face it meets
    signs = {0: 1.0}
    bodies: list[BodyInfo] = []
    for b in range(1, n_bodies + 1):
        solid = TopoDS.Solid(smap.FindKey(b))
        sub = _index_map(solid, TopAbs_FACE)
        used = {fmap.FindIndex(sub.FindKey(k)): sub.FindKey(k) for k in range(1, sub.Size() + 1)}
        ids = sorted(used)
        for i in ids:
            if owner[i - 1] == 0:
                owner[i - 1] = b
                occurrence[i - 1] = used[i]  # which side is out depends on how the owning solid uses the face
        volume, cen = _volume_props(solid)
        signs[b] = -1.0 if volume < 0 else 1.0
        if volume < 0:
            log.warning("body %d is inside out (volume %.6g); normals are reported for the flipped solid", b, volume)
        bodies.append(
            BodyInfo(
                id=b,
                name=bnames.get(b),
                volume=abs(volume) * s**3,
                centroid=_scale(cen, s),
                bbox=_bbox(solid, s, _scale(cen, s)),
                face_ids=ids,
            )
        )

    edge_ids = _index_map(shape, TopAbs_EDGE)
    facts = [
        _face_facts(TopoDS.Face(occurrence[i - 1]), i, owner[i - 1], signs[owner[i - 1]], s, recognize_canonical, edge_ids)
        for i in range(1, n_faces + 1)
    ]
    _mark_holes(facts, hole_min_wrap_deg)
    faces = [
        FaceInfo(name=fnames.get(f["id"]), **{k: v for k, v in f.items() if not k.startswith("_")}) for f in facts
    ]
    return bodies, faces


# ----------------------------------------------------------------- signatures (no OCP needed)
def face_signature(face: FaceInfo) -> tuple[float, ...]:
    """(area, cx, cy, cz, xmin, ymin, zmin, xmax, ymax, zmax) in m^2 and m, for matching faces across processes."""
    return (face.area, *face.centroid, *face.bbox)


def measured_signature(face: Any, unit_scale_to_m: float) -> tuple[float, ...]:
    """The signature of a ``TopoDS_Face`` measured on the shape, to compare with ``face_signature`` of its record."""
    s = _check_scale(unit_scale_to_m)
    area, cen = _surface_props(face)
    cen = _scale(cen, s)
    return (area * s * s, *cen, *_bbox(face, s, cen))


def signature_mismatch(a: tuple[float, ...], b: tuple[float, ...], length_scale: float) -> float:
    """Largest difference between two face signatures, in units of ``length_scale`` (area in its square)."""
    if len(a) != len(b) or len(a) != 10:
        raise InputError("face signatures have 10 entries: area, centroid (3), bounding box (6)")
    L = float(length_scale)
    if not (math.isfinite(L) and L > 0):
        raise InputError(f"length_scale must be a positive, finite number, got {length_scale!r}")
    if not all(math.isfinite(x) for x in (*a, *b)):
        raise InputError("a face signature holds a value that is not a finite number", hint="the face could not be measured; check the shape")
    worst = abs(a[0] - b[0]) / (L * L)
    for x, y in zip(a[1:], b[1:], strict=True):
        worst = max(worst, abs(x - y) / L)
    return worst
