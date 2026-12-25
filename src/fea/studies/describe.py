"""A plain-language restatement of a study in engineering units, and the model facts study checks read.

Everything inside the engine is SI. ``format_quantity`` is the one place an SI number becomes text with a
sensible engineering unit (``"4.2 MPa"``, ``"340 mm²"``, ``"20 °C"``); that text reads back through
``fea.core.units.to_si``. ``StudyFacts`` gathers what the mesh and the geometry model say about the faces
and bodies a study names, so the preflight checks, the assumptions record and this module all read the
same numbers.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from fea.core.errors import InputError, SelectionError
from fea.core.geometry import FaceInfo, GeometryModel
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    Amplitude,
    Contact,
    Convection,
    CoolingEnvironment,
    Displacement,
    EdgeDisplacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    GeneralContact,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InitialVelocity,
    InternalHeat,
    LinearTemperature,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    Radiation,
    RigidWall,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
)

__all__ = [
    "StudyFacts", "arithmetic_text", "cooled_face_ids", "describe_study", "device_text", "diff_studies", "engine_of",
    "environment_text", "format_direction", "format_quantity", "format_vector", "heat_time_steps", "item_text", "material_display_name",
    "material_key", "moving_air", "solver_text", "study_text",
]

# ------------------------------------------------------------------------------------------------ units
_INF = math.inf
#: For each kind of quantity: (upper bound in SI, unit text, SI value of one unit), smallest unit first.
#: A value is written in the first unit whose upper bound exceeds its magnitude.
UNIT_LADDERS: dict[str, tuple[tuple[float, str, float], ...]] = {
    "length": ((1e-5, "µm", 1e-6), (2.0, "mm", 1e-3), (_INF, "m", 1.0)),
    "area": ((1e-2, "mm²", 1e-6), (_INF, "m²", 1.0)),
    "volume": ((1e-6, "mm³", 1e-9), (1e-2, "cm³", 1e-6), (_INF, "m³", 1.0)),
    "force": ((0.1, "mN", 1e-3), (1e3, "N", 1.0), (1e6, "kN", 1e3), (_INF, "MN", 1e6)),
    "pressure": ((1e3, "Pa", 1.0), (1e6, "kPa", 1e3), (1e9, "MPa", 1e6), (_INF, "GPa", 1e9)),
    "moment": ((1.0, "N·mm", 1e-3), (1e3, "N·m", 1.0), (1e6, "kN·m", 1e3), (_INF, "MN·m", 1e6)),
    "mass": ((1e-3, "mg", 1e-6), (1.0, "g", 1e-3), (1e3, "kg", 1.0), (_INF, "t", 1e3)),
    "density": ((_INF, "kg/m³", 1.0),),
    "temperature_delta": ((_INF, "K", 1.0),),
    "time": ((1e-3, "µs", 1e-6), (1.0, "ms", 1e-3), (1e4, "s", 1.0), (_INF, "h", 3600.0)),
    "frequency": ((1e4, "Hz", 1.0), (_INF, "kHz", 1e3)),
    "power": ((1.0, "mW", 1e-3), (1e3, "W", 1.0), (1e6, "kW", 1e3), (_INF, "MW", 1e6)),
    "heat_flux": ((1e4, "W/m²", 1.0), (1e7, "kW/m²", 1e3), (_INF, "MW/m²", 1e6)),
    "film": ((_INF, "W/(m²·K)", 1.0),),
    "conductivity": ((_INF, "W/(m·K)", 1.0),),
    "specific_heat": ((_INF, "J/(kg·K)", 1.0),),
    "expansion": ((_INF, "µm/(m·K)", 1e-6),),
    "acceleration": ((_INF, "m/s²", 1.0),),
    "velocity": ((0.1, "mm/s", 1e-3), (_INF, "m/s", 1.0)),
    "angular_velocity": ((_INF, "rad/s", 1.0),),
    "temperature_gradient": ((1e3, "K/m", 1.0), (_INF, "K/mm", 1e3)),
}
#: Unit used to write an exact zero, per kind.
_ZERO_UNIT = {"length": "mm", "area": "mm²", "volume": "mm³", "force": "N", "pressure": "MPa", "moment": "N·m",
              "mass": "kg", "time": "s", "power": "W", "heat_flux": "W/m²", "velocity": "m/s"}
_KELVIN_OFFSET = 273.15
#: A face with less than this share of its area open to the surroundings is not cooled (as in ``fea.cooling.study``).
MIN_OPEN_SHARE = 1e-3
AXES = ("X", "Y", "Z")
#: Display names of the library materials; others show their own name with underscores as spaces.
MATERIAL_DISPLAY = {
    "steel": "steel", "stainless_304": "stainless steel 304", "aluminum_6061_t6": "aluminum 6061-T6",
    "aluminum_7075_t6": "aluminum 7075-T6", "titanium_6al4v": "titanium Ti-6Al-4V", "copper": "copper",
    "abs": "ABS", "nylon_pa12": "nylon PA12",
}
TYPE_LABELS = {
    StudyType.STATIC: "Static stress", StudyType.MODAL: "Modal frequencies", StudyType.BUCKLING: "Structural buckling",
    StudyType.THERMAL: "Thermal", StudyType.THERMAL_STRESS: "Thermal stress",
    StudyType.NONLINEAR_STATIC: "Nonlinear static stress", StudyType.QUASI_STATIC: "Quasi-static event",
    StudyType.DYNAMIC: "Dynamic event", StudyType.ELECTRONICS_COOLING: "Electronics cooling",
}
#: A face counts as planar when no node is farther from its mean plane than this fraction of its size
#: (the same rule the frictionless support uses in ``fea.fem.constraints``).
PLANAR_REL_TOL = 1e-6
#: Most sample points kept per face or body (evenly spaced, so the result is deterministic).
MAX_POINTS = 2000


def _num(x: float, digits: int) -> str:
    """A number with ``digits`` significant figures, no trailing zeros, exponent without padding."""
    if not math.isfinite(x):
        return str(x)
    if x != 0 and 1e-3 <= abs(x) < 1e5:
        # round to significant figures, then print without an exponent (500 at 2 figures is "500", not "5e+02")
        r = round(x, digits - 1 - math.floor(math.log10(abs(x))))
        s = f"{r:.12g}"
        return "0" if s in ("-0", "0") else s
    s = f"{x:.{digits}g}"
    if "e" in s:
        mantissa, exponent = s.split("e")
        s = f"{mantissa}e{int(exponent)}"
    return "0" if s in ("-0", "0") else s


def _pick_unit(value: float, kind: str) -> tuple[str, float]:
    ladder = UNIT_LADDERS[kind]
    if value == 0.0:
        unit = _ZERO_UNIT.get(kind, ladder[0][1])
        return unit, next(f for _, u, f in ladder if u == unit)
    mag = abs(value)
    for upper, unit, factor in ladder:
        if mag < upper:
            return unit, factor
    return ladder[-1][1], ladder[-1][2]


def format_quantity(value: float, kind: str, digits: int = 4) -> str:
    """Write an SI value in a sensible engineering unit, e.g. ``format_quantity(4.2e6, "pressure") == "4.2 MPa"``.

    ``kind`` is a key of ``UNIT_LADDERS`` or ``"temperature"`` (absolute, written in °C).
    """
    value = float(value)
    if kind == "temperature":
        return f"{_num(value - _KELVIN_OFFSET, digits)} °C"
    if kind not in UNIT_LADDERS:
        raise InputError(f"unknown quantity kind '{kind}'", hint=f"one of: temperature, {', '.join(UNIT_LADDERS)}")
    unit, factor = _pick_unit(value, kind)
    return f"{_num(value / factor, digits)} {unit}"


def axis_label(direction, tol: float = 1e-9) -> str | None:
    """``"+X"``, ``"-Z"`` ... when the direction lies along a global axis, else None."""
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n == 0.0:
        return None
    d = d / n
    for k in range(3):
        if abs(abs(d[k]) - 1.0) < tol:
            return ("+" if d[k] > 0 else "-") + AXES[k]
    return None


def format_direction(direction, digits: int = 3) -> str:
    """A unit direction as ``"+X"`` or ``"(0.6, 0, -0.8)"``."""
    d = np.asarray(direction, dtype=np.float64)
    label = axis_label(d)
    if label:
        return label
    n = float(np.linalg.norm(d))
    d = d / n if n > 0 else d
    return "(" + ", ".join(_num(c if abs(c) > 1e-12 else 0.0, digits) for c in d) + ")"


def format_vector(vector, kind: str, digits: int = 4) -> str:
    """A vector as ``"500 N in -Z"`` when it lies along an axis, else ``"(300, 0, -400) N (magnitude 500 N)"``."""
    v = np.asarray(vector, dtype=np.float64)
    mag = float(np.linalg.norm(v))
    if mag == 0.0:
        return format_quantity(0.0, kind, digits)
    label = axis_label(v)
    if label:
        return f"{format_quantity(mag, kind, digits)} in {label}"
    unit, factor = _pick_unit(float(np.abs(v).max()), kind)
    comps = ", ".join(_num(c / factor if abs(c) > 1e-12 * mag else 0.0, digits) for c in v)
    return f"({comps}) {unit} (magnitude {format_quantity(mag, kind, digits)})"


def format_point(point, digits: int = 4) -> str:
    """A point in the length unit that suits its largest coordinate, e.g. ``"(10, 0, 5) mm"``."""
    p = np.asarray(point, dtype=np.float64)
    unit, factor = _pick_unit(float(np.abs(p).max()), "length")
    return "(" + ", ".join(_num(c / factor, digits) for c in p) + f") {unit}"


def material_display_name(material: Material) -> str:
    """The material's name as an engineer writes it (``aluminum 6061-T6``)."""
    return MATERIAL_DISPLAY.get(material.name, material.name.replace("_", " "))


def is_generic(material: Material) -> bool:
    """True for library (handbook) values that have not been confirmed against a data sheet."""
    return "generic" in material.source.lower()


def material_key(material: Material) -> str:
    """Text that is the same for two materials with the same values, whether or not they are one object.

    A library entry is one shared object, but a copy of it (or the same properties written out twice) is a
    separate object with equal values; grouping by this key lists such a material once.
    """
    return material.model_dump_json()


# ------------------------------------------------------------------------------------------ model facts
@dataclass(eq=False)
class FaceFacts:
    """What the mesh and the geometry say about one CAD face. Fields are None when no source knows them."""

    id: int
    body: int | None = None
    name: str | None = None
    surface_type: str | None = None
    area: float | None = None  # m^2
    centroid: np.ndarray | None = None  # m
    normal: np.ndarray | None = None  # unit outward normal, planar faces only
    planar: bool | None = None
    planarity: float | None = None  # largest distance of a node from the mean plane / face size
    area_vector: np.ndarray | None = None  # sum of area * outward normal over the face, m^2
    n_tris: int | None = None  # triangles in the mesh; 0 when the mesh lacks the face
    points: np.ndarray | None = None  # sample points on the face (k, 3), m
    point_normals: np.ndarray | None = None  # outward normal at each sample point, when known
    in_mesh: bool | None = None
    in_geometry: bool | None = None

    @property
    def known(self) -> bool | None:
        """False when a source exists and lacks the face; None when there is no source at all."""
        flags = [f for f in (self.in_mesh, self.in_geometry) if f is not None]
        if not flags:
            return None
        return all(flags)


@dataclass(eq=False)
class BodyFacts:
    id: int
    name: str | None = None
    volume: float | None = None  # m^3
    centroid: np.ndarray | None = None
    lo: np.ndarray | None = None  # bounding box, m
    hi: np.ndarray | None = None
    points: np.ndarray | None = None  # sample points for extents (k, 3)


@dataclass(eq=False)
class MaterialEntry:
    """One material assignment as the study (or the ``materials`` argument) states it."""

    index: int | None  # position in ``study.materials``; None when it came from the materials argument
    bodies: list[int] | None  # None when the bodies cannot be listed (all bodies of an unknown model)
    material: Material | None  # None when a library name is unknown
    ref: str
    from_library: bool


def _subsample(n: int, limit: int = MAX_POINTS) -> np.ndarray:
    if n <= limit:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, limit).round().astype(np.int64))


def _bbox_corners(lo, hi) -> np.ndarray:
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def _perpendicular(d: np.ndarray) -> np.ndarray:
    a = np.eye(3)[int(np.argmin(np.abs(d)))]
    e = np.cross(d, a)
    return e / np.linalg.norm(e)


def _geometry_face_points(info: FaceInfo) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample points (and normals, when known) on a CAD face from its recorded shape data alone."""
    lo, hi = np.array(info.bbox[:3]), np.array(info.bbox[3:])
    corners = _bbox_corners(lo, hi)
    if info.surface_type == "plane" and info.normal is not None:
        c, n = np.array(info.centroid), np.array(info.normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        pts = corners - ((corners - c) @ n)[:, None] * n
        return pts, np.tile(n, (len(pts), 1))
    if info.surface_type == "cylinder" and info.axis_direction is not None and info.radius:
        o, d = np.array(info.axis_origin or info.centroid), np.array(info.axis_direction, dtype=np.float64)
        d = d / np.linalg.norm(d)
        e1 = _perpendicular(d)
        e2 = np.cross(d, e1)
        t = (corners - o) @ d
        theta = np.deg2rad(np.arange(0.0, 360.0, 10.0))
        radial = np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2
        pts = np.vstack([o + tv * d + info.radius * radial for tv in (t.min(), t.max())])
        nrm = np.vstack([radial, radial])
        tol = 1e-6 * max(float(np.linalg.norm(hi - lo)), info.radius)
        keep = np.all((pts >= lo - tol) & (pts <= hi + tol), axis=1)
        if keep.sum() >= 3:
            pts, nrm = pts[keep], nrm[keep]
        return pts, nrm
    return corners, None


class StudyFacts:
    """Faces, bodies, sizes and materials of the model a study runs on, read from the mesh and/or geometry."""

    def __init__(
        self,
        study: StudySpec,
        *,
        mesh: Mesh | None = None,
        geometry: GeometryModel | None = None,
        materials: dict[int, Material] | None = None,
    ):
        self.study = study
        self.mesh = mesh
        self.geometry = geometry
        self.materials_arg = dict(materials) if materials else None
        self._material_keys: dict[int, tuple[Material, str]] = {}  # by object id; the object is kept so the id stays its own
        self._faces: dict[int, FaceFacts] = {}
        sizes = geometry.measured() if geometry is not None else None  # volumes and areas of freeform parts as they settled
        self._geo_faces = {f.id: f for f in sizes.faces} if sizes is not None else {}
        self._geo_bodies = {b.id: b for b in sizes.bodies} if sizes is not None else {}

    # ------------------------------------------------------------------ selectors
    def face_ids(self, selector) -> list[int] | None:
        """Face ids of a selector, or None when it is not ``by: id`` and cannot be read without the geometry engine.

        A name goes through the rules of ``fea.geometry.select``, as it does before a run. One that these refuse gives None, and
        ``names_refused`` says why: a name that is not there or that several bodies carry, a name that a repair at the import
        changed, or one whose rule picks other faces.
        """
        by = getattr(selector, "by", None)
        if by == "id":
            return sorted({int(i) for i in selector.ids})
        return self._named_faces(selector)[0] if by == "name" and self.geometry is not None else None

    def names_refused(self, selector) -> SelectionError | None:
        """Why a selection of faces by name stands for no faces of this geometry; None when it does, or when nobody can tell yet."""
        from fea.geometry.select import NEEDS_SHAPE_CODE

        if getattr(selector, "by", None) != "name" or self.geometry is None:
            return None
        refused = self._named_faces(selector)[1]
        return None if refused is None or refused.code == NEEDS_SHAPE_CODE else refused

    def _named_faces(self, selector) -> tuple[list[int] | None, SelectionError | None]:
        from fea.geometry.select import resolve_faces

        try:
            return resolve_faces(self.geometry, selector, load_shape=False), None
        except SelectionError as exc:
            return None, exc

    def body_ids(self, selector) -> list[int] | None:
        """Body ids of a selector, or None when they cannot be listed."""
        by = getattr(selector, "by", None)
        if by == "all":
            return self.all_body_ids
        if by == "id":
            return sorted({int(i) for i in selector.ids})
        if by == "name" and self.geometry is not None:
            names = set(selector.names)
            return sorted(b.id for b in self.geometry.bodies if b.name in names)
        return None

    @cached_property
    def all_body_ids(self) -> list[int] | None:
        if self.mesh is not None:
            return [int(b) for b in self.mesh.body_ids()]
        if self.geometry is not None:
            return sorted(self._geo_bodies)
        if self.materials_arg:
            return sorted(int(b) for b in self.materials_arg)
        return None

    @property
    def has_model(self) -> bool:
        return self.mesh is not None or self.geometry is not None

    # ---------------------------------------------------------------------- faces
    @cached_property
    def _mesh_faces(self) -> dict[str, Any]:
        m = self.mesh
        areas, normals = m.tri_areas_normals()
        order = np.argsort(m.tri_face, kind="stable")
        ids, start, counts = np.unique(m.tri_face[order], return_index=True, return_counts=True)
        return {"ids": {int(f): i for i, f in enumerate(ids)}, "order": order, "start": start, "counts": counts,
                "areas": areas, "normals": normals}

    def has_face_areas(self, areas: dict[Any, Any]) -> bool:
        """True when the mesh has exactly these faces with these areas (m^2, to a relative 1e-9)."""
        table = self._mesh_faces
        if set(areas) != set(table["ids"]):
            return False
        own = np.add.reduceat(table["areas"][table["order"]], table["start"]) if len(table["start"]) else np.empty(0)
        try:
            told = np.array([areas[f] for f in table["ids"]], dtype=np.float64)
        except (TypeError, ValueError):
            return False
        return bool(np.allclose(told, own, rtol=1e-9, atol=0.0))

    def mesh_face_ids(self) -> list[int]:
        return sorted(self._mesh_faces["ids"]) if self.mesh is not None else []

    @cached_property
    def exposure(self):
        """The cooling engine's own sorting of the mesh surface: outside, covered by another body, in a closed cavity."""
        from fea.cooling.exposure import classify_surface

        return classify_surface(self.mesh)

    @cached_property
    def hidden_face_ids(self) -> tuple[list[int], list[int]]:
        """(faces fully covered by another body, faces that line a closed cavity); both empty without a mesh."""
        if self.mesh is None:
            return [], []
        shares = self.exposure.shares(self.mesh)
        covered = [f for f, (hidden, _) in shares.items() if hidden > 1.0 - MIN_OPEN_SHARE]
        return covered, [f for f, (_, inside) in shares.items() if inside > 1.0 - MIN_OPEN_SHARE]

    @cached_property
    def outer_face_ids(self) -> list[int] | None:
        """Faces the surroundings can reach, or None without a mesh or geometry. Only a mesh shows closed cavities."""
        if self.mesh is not None:
            covered, cavity = self.hidden_face_ids
            return [f for f in self.mesh_face_ids() if f not in covered and f not in cavity]
        if self.geometry is not None:
            owners = Counter(f for b in self.geometry.bodies for f in set(b.face_ids))
            return sorted(f.id for f in self.geometry.faces if owners[f.id] < 2)
        return None

    def face(self, face_id: int) -> FaceFacts:
        """Everything known about one face (cached)."""
        face_id = int(face_id)
        if face_id in self._faces:
            return self._faces[face_id]
        ff = FaceFacts(id=face_id)
        if self.geometry is not None:
            info = self._geo_faces.get(face_id)
            ff.in_geometry = info is not None
            if info is not None:
                ff.body, ff.name, ff.surface_type, ff.area = info.body, info.name, info.surface_type, info.area
                ff.centroid = np.array(info.centroid, dtype=np.float64)
                ff.planar = info.surface_type == "plane"
                if info.normal is not None:
                    n = np.array(info.normal, dtype=np.float64)
                    ff.normal = n / np.linalg.norm(n)
                    ff.area_vector = info.area * ff.normal
                ff.points, ff.point_normals = _geometry_face_points(info)
        if self.mesh is not None:
            self._fill_from_mesh(ff)
        self._faces[face_id] = ff
        return ff

    def _fill_from_mesh(self, ff: FaceFacts) -> None:
        table = self._mesh_faces
        row = table["ids"].get(ff.id)
        ff.in_mesh = row is not None
        if row is None:
            ff.n_tris = 0
            return
        m = self.mesh
        idx = table["order"][table["start"][row]: table["start"][row] + table["counts"][row]]
        a, n = table["areas"][idx], table["normals"][idx]
        ff.n_tris = int(len(idx))
        area = float(a.sum())
        tri_c = m.nodes[m.tris[idx, :3]].mean(axis=1)
        if ff.area is None:
            ff.area = area
        if ff.centroid is None and area > 0:
            ff.centroid = (a[:, None] * tri_c).sum(axis=0) / area
        ff.area_vector = (a[:, None] * n).sum(axis=0)
        if ff.body is None:
            bodies, counts = np.unique(m.tet_body[m.tri_tet[idx]], return_counts=True)
            ff.body = int(bodies[np.argmax(counts)])
        # planarity from every node of the face (mid-edge nodes show curvature)
        pts_all = m.nodes[np.unique(m.tris[idx])]
        c0 = pts_all.mean(axis=0)
        size = float(np.linalg.norm(np.ptp(pts_all, axis=0)))
        if len(pts_all) >= 3 and size > 0:
            _, _, vt = np.linalg.svd(pts_all - c0, full_matrices=False)
            nrm = vt[-1]
            ff.planarity = float(np.abs((pts_all - c0) @ nrm).max() / size)
            if ff.surface_type is None:
                ff.planar = ff.planarity <= PLANAR_REL_TOL
            if ff.planar and ff.normal is None:
                ff.normal = nrm if float(nrm @ ff.area_vector) >= 0 else -nrm
        # sample points for rigid-body counting: corner nodes, and triangle centroids with their normals
        corners = np.unique(m.tris[idx, :3])
        sel = _subsample(len(idx))
        if ff.planar and ff.normal is not None:
            pts = m.nodes[corners[_subsample(len(corners))]]
            ff.points, ff.point_normals = pts, np.tile(ff.normal, (len(pts), 1))
        else:
            ff.points, ff.point_normals = tri_c[sel], n[sel]

    def faces_area(self, ids) -> float | None:
        """Total area of the faces in m^2, or None when any face's area is unknown."""
        total = 0.0
        for fid in ids:
            a = self.face(fid).area
            if a is None:
                return None
            total += a
        return total

    # --------------------------------------------------------------------- bodies
    @cached_property
    def corner_volumes(self) -> np.ndarray:
        """Volume of every element from its corner nodes, m^3 (mesh only)."""
        return self.mesh.corner_volumes()

    @cached_property
    def bodies(self) -> dict[int, BodyFacts]:
        out: dict[int, BodyFacts] = {}
        for bid, info in self._geo_bodies.items():
            out[bid] = BodyFacts(id=bid, name=info.name, volume=info.volume, centroid=np.array(info.centroid),
                                 lo=np.array(info.bbox[:3]), hi=np.array(info.bbox[3:]),
                                 points=_bbox_corners(info.bbox[:3], info.bbox[3:]))
        if self.mesh is not None:
            m = self.mesh
            ids = [int(b) for b in m.body_ids()]
            for bid in ids:
                tets = slice(None) if len(ids) == 1 else m.body_tets(bid)  # one body: the whole arrays, without a copy
                used = np.zeros(m.n_nodes, dtype=bool)  # a mask, not np.unique: ten million entries at a million elements
                used[m.tets[tets]] = True
                pts = m.nodes if used.all() else m.nodes[used]
                bf = out.setdefault(bid, BodyFacts(id=bid))
                if bf.volume is None:  # the geometry model, when given, has already said both
                    vol = self.corner_volumes[tets]
                    v = float(vol.sum())
                    bf.volume = v
                    bf.centroid = (vol[:, None] * m.nodes[m.tets[tets, :4]].mean(axis=1)).sum(axis=0) / v if v > 0 else pts.mean(axis=0)
                bf.lo, bf.hi = pts.min(axis=0), pts.max(axis=0)
                bf.points = pts[_subsample(len(pts))]
        return out

    def body_face_ids(self, body: int) -> list[int]:
        """Every face of a body, from the geometry model or else the mesh."""
        info = self._geo_bodies.get(body)
        if info is not None:
            return list(info.face_ids)
        if self.mesh is not None:
            m = self.mesh
            return sorted({int(f) for f in np.unique(m.tri_face[m.tet_body[m.tri_tet] == body])})
        return []

    @cached_property
    def bbox(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.mesh is not None:
            return self.mesh.bbox()
        if self.geometry is not None:
            return np.array(self.geometry.bbox[:3]), np.array(self.geometry.bbox[3:])
        return None

    @cached_property
    def size(self) -> float | None:
        """Largest bounding-box dimension of the whole model, m."""
        if self.bbox is None:
            return None
        return float(np.max(self.bbox[1] - self.bbox[0]))

    @cached_property
    def centroid(self) -> np.ndarray | None:
        vols = [(b.volume, b.centroid) for b in self.bodies.values() if b.volume and b.centroid is not None]
        if vols:
            total = sum(v for v, _ in vols)
            return sum(v * c for v, c in vols) / total
        if self.bbox is not None:
            return 0.5 * (self.bbox[0] + self.bbox[1])
        return None

    @cached_property
    def volume(self) -> float | None:
        vols = [b.volume for b in self.bodies.values()]
        return float(sum(vols)) if vols and all(v is not None for v in vols) else None

    # ------------------------------------------------------------------ materials
    def material_key(self, material: Material) -> str:
        """``material_key`` of a material, worked out once for each object."""
        found = self._material_keys.get(id(material))
        if found is None or found[0] is not material:
            found = self._material_keys[id(material)] = (material, material_key(material))
        return found[1]

    @cached_property
    def material_entries(self) -> list[MaterialEntry]:
        if self.materials_arg is not None:
            # grouped by value: equal materials given as separate objects (copies of one entry) are one material
            groups: dict[str, MaterialEntry] = {}
            for bid in sorted(self.materials_arg):
                mat = self.materials_arg[bid]
                key = self.material_key(mat)
                if key not in groups:
                    groups[key] = MaterialEntry(None, [], mat, mat.name, is_generic(mat))
                groups[key].bodies.append(int(bid))
            return list(groups.values())
        entries = []
        for i, a in enumerate(self.study.materials):
            bodies = self.body_ids(a.bodies)
            try:
                mat = get_material(a.material)
            except InputError:
                mat = None
            ref = a.material if isinstance(a.material, str) else a.material.name
            entries.append(MaterialEntry(i, bodies, mat, ref, isinstance(a.material, str)))
        return entries

    @cached_property
    def material_by_body(self) -> dict[int, Material]:
        """Material of each body (the first assignment that covers it); empty when bodies cannot be listed."""
        if self.materials_arg is not None:
            return dict(self.materials_arg)
        out: dict[int, Material] = {}
        for e in self.material_entries:
            for b in e.bodies or []:
                if e.material is not None:
                    out.setdefault(b, e.material)
        if not out and self.all_body_ids is None:
            mats = [e.material for e in self.material_entries if e.material is not None and e.bodies is None]
            if len(mats) == 1:
                out[1] = mats[0]
        return out

    def materials_in_use(self) -> list[Material]:
        """Distinct materials the study uses, in assignment order. Distinct by value: an equal copy is not a second one."""
        seen: dict[str, Material] = {}
        for e in self.material_entries:
            if e.material is not None:
                seen.setdefault(self.material_key(e.material), e.material)
        return list(seen.values())

    @cached_property
    def _bodies_by_material(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for body, mat in self.material_by_body.items():
            out.setdefault(self.material_key(mat), []).append(int(body))
        return {key: sorted(bodies) for key, bodies in out.items()}

    def material_bodies(self, material: Material) -> list[int]:
        """Ids of the bodies made of this material, compared by value (an equal copy counts as the same material)."""
        return self._bodies_by_material.get(self.material_key(material), [])

    def mass(self) -> float | None:
        """Total mass in kg, when volumes and densities are known."""
        if not self.bodies:
            return None
        total = 0.0
        for bid, b in self.bodies.items():
            mat = self.material_by_body.get(bid)
            if mat is None or b.volume is None:
                return None
            total += mat.density * b.volume
        return total


# ------------------------------------------------------------------------------------- item phrasing
def faces_text(ids: list[int] | None, facts: StudyFacts | None = None, selector=None) -> str:
    """``face 12 'top'`` or ``faces 3, 4 and 7``; selectors that are not resolved are described as written."""
    if ids is None:
        return _selector_text(selector)
    if not ids:
        return "no faces"
    names = []
    for fid in ids[:8]:
        name = facts.face(fid).name if facts is not None and facts.geometry is not None else None
        names.append(f"{fid} '{name}'" if name else str(fid))
    if len(ids) == 1:
        return f"face {names[0]}"
    more = f" and {len(ids) - 8} more" if len(ids) > 8 else ""
    return f"faces {', '.join(names[:-1])} and {names[-1]}{more}" if not more else f"faces {', '.join(names)}{more}"


def _selector_text(selector) -> str:
    if selector is None:
        return "unknown faces"
    by = selector.by
    if by == "plane":
        return f"planar faces with normal {format_direction(selector.normal)}"
    if by == "extreme":
        return f"the outermost planar faces along {format_direction(selector.direction)}"
    if by == "cylinder":
        r = f" of radius {format_quantity(selector.radius, 'length')}" if selector.radius else ""
        return f"cylindrical {'holes' if selector.holes_only else 'faces'}{r}"
    if by == "box":
        return f"faces inside the box {format_point(selector.min)} to {format_point(selector.max)}"
    if by == "nearest":
        return f"the face nearest {format_point(selector.point)}"
    if by == "name":
        held = f" (held against the rule: {faces_text(None, None, selector.rule)})" if getattr(selector, "rule", None) is not None else ""
        return "faces named " + ", ".join(f"'{n}'" for n in selector.names) + held
    return f"faces {list(selector.ids)}"


def edges_text(edges, facts: StudyFacts | None = None) -> str:
    """``the edge between face 1 and face 5``, with the point that picks one of several."""
    a, b = ((facts.face_ids(sel) if facts is not None else _ids(sel)) for sel in (edges.faces_a, edges.faces_b))
    near = f", the one nearest {format_point(edges.near)}" if edges.near is not None else ""
    return f"the edge between {faces_text(a, facts, edges.faces_a)} and {faces_text(b, facts, edges.faces_b)}{near}"


def bodies_text(selector, facts: StudyFacts | None = None) -> str:
    by = selector.by
    if by == "all":
        return "all bodies"
    ids = facts.body_ids(selector) if facts is not None else (list(selector.ids) if by == "id" else None)
    if by == "name":
        return "bodies named " + ", ".join(f"'{n}'" for n in selector.names)
    if ids is not None and len(ids) == 1:
        return f"body {ids[0]}"
    return "bodies " + ", ".join(str(i) for i in (ids or []))


def _area_suffix(ids, facts: StudyFacts | None) -> str:
    if facts is None or ids is None:
        return ""
    area = facts.faces_area(ids)
    if area is None:
        return ""
    return f" ({format_quantity(area, 'area')}{' in total' if len(ids) > 1 else ''})"


def _amp(item) -> str:
    amp = getattr(item, "amplitude", None)
    return f", following amplitude '{amp}'" if amp else ""


def item_text(item, facts: StudyFacts | None = None) -> str:
    """One support, load, thermal condition or contact in plain words, with engineering units."""
    sel = getattr(item, "faces", None)
    ids = (facts.face_ids(sel) if facts is not None else (sorted(sel.ids) if sel.by == "id" else None)) if sel else None
    where = (faces_text(ids, facts, sel) + _area_suffix(ids, facts)) if sel is not None else ""
    if isinstance(item, Fixed):
        return f"Fixed: {where}, all three displacements zero"
    if isinstance(item, Frictionless):
        normal = ""
        if facts is not None and ids and len(ids) == 1 and facts.face(ids[0]).normal is not None:
            normal = f", normal {format_direction(facts.face(ids[0]).normal)}"
        return f"Frictionless support: {where}{normal}; slides in its plane, cannot move along its normal"
    if isinstance(item, (Displacement, EdgeDisplacement)):
        parts = [f"{c} = {format_quantity(v, 'length')}" if v is not None else f"{c} free"
                 for c, v in (("ux", item.ux), ("uy", item.uy), ("uz", item.uz))]
        if isinstance(item, EdgeDisplacement):
            where = edges_text(item.edges, facts)
        return f"Prescribed displacement on {where}: {', '.join(parts)}{_amp(item)}"
    if isinstance(item, ForceLoad):
        text = f"Force: {format_vector(item.vector, 'force')} spread over {where}"
        area = facts.faces_area(ids) if facts is not None and ids else None
        if area:
            text += f", about {format_quantity(float(np.linalg.norm(item.vector)) / area, 'pressure', 3)} on average"
        return text + _amp(item)
    if isinstance(item, PressureLoad):
        sense = "pushing into the part" if item.magnitude >= 0 else "pulling out of the part (suction)"
        text = f"Pressure: {format_quantity(item.magnitude, 'pressure')} on {where}, {sense}"
        if facts is not None and ids:
            vecs = [facts.face(f).area_vector for f in ids]
            if all(v is not None for v in vecs):
                net = -item.magnitude * np.sum(vecs, axis=0)
                text += f", net force {format_vector(net, 'force', 3)}"
        return text + _amp(item)
    if isinstance(item, MomentLoad):
        if not any(item.vector):
            return f"Moment: zero on {where}{_amp(item)}"
        return (f"Moment: {format_quantity(float(np.linalg.norm(item.vector)), 'moment')} about {format_direction(item.vector)} on {where}, "
                f"with no net force{_amp(item)}")
    if isinstance(item, LinearTemperature):
        text = f"Temperature field: {format_quantity(item.temperature, 'temperature')}"
        if any(item.gradient):
            text += f" at {format_point(item.point)}, rising by {format_vector(item.gradient, 'temperature_gradient')},"
        else:
            text += " everywhere"
        return f"{text} on {bodies_text(item.bodies, facts)}{_amp(item)}"
    if isinstance(item, TemperatureFromResult):
        when = "at its last step" if item.time is None else f"at {format_quantity(item.time, 'time')}"
        return f"Temperatures: from result '{item.result_id}' {when}, on {bodies_text(item.bodies, facts)}{_amp(item)}"
    if isinstance(item, Gravity):
        g = np.asarray(item.acceleration, dtype=np.float64)
        text = f"Gravity: {format_vector(g, 'acceleration')}"
        mass = facts.mass() if facts is not None else None
        if mass:
            text += f" (self-weight {format_quantity(mass * float(np.linalg.norm(g)), 'force', 3)})"
        return text + _amp(item)
    if isinstance(item, TemperatureChange):
        sign = "+" if item.delta >= 0 else ""
        return (f"Temperature change: {sign}{format_quantity(item.delta, 'temperature_delta')} on "
                f"{bodies_text(item.bodies, facts)}, from the stress-free state{_amp(item)}")
    if isinstance(item, FixedTemperature):
        return f"Fixed temperature: {format_quantity(item.temperature, 'temperature')} on {where}"
    if isinstance(item, HeatFlow):
        text = f"Heat flow: {format_quantity(item.power, 'power')} into {where}"
        area = facts.faces_area(ids) if facts is not None and ids else None
        if area:
            text += f", about {format_quantity(item.power / area, 'heat_flux', 3)}"
        return text + _amp(item)
    if isinstance(item, HeatFluxLoad):
        text = f"Heat flux: {format_quantity(item.flux, 'heat_flux')} into {where}"
        area = facts.faces_area(ids) if facts is not None and ids else None
        if area:
            text += f", {format_quantity(item.flux * area, 'power', 3)} in total"
        return text + _amp(item)
    if isinstance(item, Convection):
        return (f"Convection: {format_quantity(item.coefficient, 'film')} to "
                f"{format_quantity(item.ambient_temperature, 'temperature')} ambient on {where}")
    if isinstance(item, Radiation):
        return (f"Radiation: emissivity {_num(item.emissivity, 3)} with a view factor of {_num(item.view_factor, 3)} to "
                f"{format_quantity(item.ambient_temperature, 'temperature')} surroundings on {where}")
    if isinstance(item, InternalHeat):
        return (f"Internal heat: {format_quantity(item.power, 'power')} generated in "
                f"{bodies_text(item.bodies, facts)}{_amp(item)}")
    if isinstance(item, Contact):
        a_ids = facts.face_ids(item.faces_a) if facts is not None else None
        b_ids = facts.face_ids(item.faces_b) if facts is not None else None
        kind = {"bonded": "Bonded contact", "frictionless": "Frictionless contact",
                "frictional": f"Frictional contact (friction coefficient {_num(item.friction, 3)})"}[item.kind]
        side_a = faces_text(a_ids if a_ids is not None else _ids(item.faces_a), facts, item.faces_a)
        side_b = faces_text(b_ids if b_ids is not None else _ids(item.faces_b), facts, item.faces_b)
        return f"{kind}: {side_a} against {side_b}"
    if isinstance(item, InitialVelocity):
        text = f"Start velocity: {format_vector(item.velocity, 'velocity')} for {bodies_text(item.bodies, facts)}"
        if item.angular_velocity is not None:
            rate = float(np.linalg.norm(item.angular_velocity))
            about = "the centre of mass" if item.about is None else format_point(item.about)
            text += (f", turning at {format_quantity(rate, 'angular_velocity')} ({_num(rate * 30.0 / math.pi, 4)} rpm) about "
                     f"{format_direction(item.angular_velocity)} through {about}")
        return text
    if isinstance(item, RigidWall):
        motion = f"moving at {format_vector(item.velocity, 'velocity')}" if any(item.velocity) else "at rest"
        slip = f"friction coefficient {_num(item.friction, 3)}" if item.friction else "no friction"
        return (f"Rigid wall{f' {item.name!r}' if item.name else ''}: through {format_point(item.point)}, with the parts on its "
                f"{format_direction(item.normal)} side, {motion}, {slip}")
    if isinstance(item, GeneralContact):
        slip = f"friction coefficient {_num(item.friction, 3)}" if item.friction else "no friction"
        return f"General contact: every outside surface of {bodies_text(item.bodies, facts)} can touch every other, {slip}"
    return repr(item)


def _ids(sel) -> list[int] | None:
    return sorted(sel.ids) if getattr(sel, "by", None) == "id" else None


def cooled_face_ids(study: StudySpec, facts: StudyFacts) -> list[int] | None:
    """Faces the cooling environment acts on, or None when they cannot be listed without the model."""
    env = study.environment
    if env is None:
        return []
    if env.faces is not None:
        return facts.face_ids(env.faces)
    own: set[int] = set()
    for c in study.thermal:
        ids = facts.face_ids(c.faces) if hasattr(c, "faces") else []
        if ids is None:
            return None
        own.update(ids)
    outer = facts.outer_face_ids
    return None if outer is None else [f for f in outer if f not in own]


def moving_air(env: CoolingEnvironment | None) -> bool:
    """True when a fan or wind is given (a zero velocity is still air)."""
    return env is not None and env.velocity is not None and any(env.velocity)


def environment_text(env: CoolingEnvironment, facts: StudyFacts | None = None) -> str:
    """The cooling environment in plain words: fluid, convection, radiation and the faces cooled."""
    down = format_vector(env.gravity, "acceleration") if any(env.gravity) else None
    if moving_air(env):
        flow = f"forced convection at {format_vector(env.velocity, 'velocity')}, combined with natural convection" + (
            f" under gravity of {down}" if down else " (none: gravity is zero)")
        if env.critical_reynolds != CoolingEnvironment.model_fields["critical_reynolds"].default:
            flow += f", turbulent along a flat face from a Reynolds number of {_num(env.critical_reynolds, 3)}"
    elif down:
        flow = f"natural convection in still {env.fluid}, with gravity of {down}"
    else:
        flow = f"no convection (still {env.fluid} and zero gravity), only conduction into the {env.fluid}"
    if env.emissivity is None:
        radiation = "left out (no emissivity given)"
        if facts is not None and any(isinstance(c, Radiation) for c in facts.study.thermal):
            radiation = "left out on the cooled faces (no emissivity given); the faces with a radiation condition of their own do radiate"
    else:
        same = env.surroundings_temperature is None
        around = env.air_temperature if same else env.surroundings_temperature
        radiation = (f"emissivity {_num(env.emissivity, 3)} to surroundings at {format_quantity(around, 'temperature')}"
                     + (f" (the {env.fluid} temperature)" if same else ""))
    if env.faces is None:
        faces = "every outer face without a thermal condition of its own"
    else:
        ids = facts.face_ids(env.faces) if facts is not None else _ids(env.faces)
        faces = faces_text(ids, facts, env.faces) + _area_suffix(ids, facts)
    return (f"Cooling: {env.fluid} at {format_quantity(env.air_temperature, 'temperature')} and "
            f"{format_quantity(env.pressure, 'pressure')}, {flow}. Radiation: {radiation}. Faces cooled: {faces}")


def _material_props(m: Material, study: StudySpec) -> list[str]:
    """The properties worth confirming for this study, in engineering units."""
    props = [f"E {format_quantity(m.youngs_modulus, 'pressure', 3)}", f"ν {_num(m.poisson_ratio, 3)}",
             f"ρ {format_quantity(m.density, 'density')}"]
    if m.yield_strength is not None:
        props.append(f"yield {format_quantity(m.yield_strength, 'pressure', 3)}")
    if m.plastic_curve:
        props.append(f"plastic curve of {len(m.plastic_curve)} points")
    strain = study.type == StudyType.THERMAL_STRESS or any(isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for x in study.loads)
    if strain and m.thermal_expansion is not None:
        props.append(f"α {format_quantity(m.thermal_expansion, 'expansion', 3)}")
    if study.type in (StudyType.THERMAL, StudyType.THERMAL_STRESS, StudyType.ELECTRONICS_COOLING):
        if m.conductivity is not None:
            props.append(f"k {format_quantity(m.conductivity, 'conductivity', 3)}")
        if study.thermal_options.transient and m.specific_heat is not None:
            props.append(f"c {format_quantity(m.specific_heat, 'specific_heat', 3)}")
    return props


def _amplitude_text(a: Amplitude) -> str:
    """A load history in words: its points, or its ends and extremes when there are many."""
    pts = [(float(t), float(v)) for t, v in a.points]
    if len(pts) <= 6:
        return f"Amplitude '{a.name}': " + ", ".join(f"{_num(v, 4)} at {format_quantity(t, 'time')}" for t, v in pts) + "."
    values = [v for _, v in pts]
    return (f"Amplitude '{a.name}': {len(pts)} points from {_num(pts[0][1], 4)} at {format_quantity(pts[0][0], 'time')} to "
            f"{_num(pts[-1][1], 4)} at {format_quantity(pts[-1][0], 'time')}, between {_num(min(values), 4)} and "
            f"{_num(max(values), 4)}.")


def _dims_text(lo, hi) -> str:
    d = np.asarray(hi) - np.asarray(lo)
    unit, factor = _pick_unit(float(d.max()), "length")
    return " × ".join(_num(x / factor, 4) for x in d) + f" {unit}"


# --------------------------------------------------------------------------------------------- describe
def describe_study(
    study: StudySpec,
    *,
    mesh: Mesh | None = None,
    geometry: GeometryModel | None = None,
    materials: dict[int, Material] | None = None,
    backend: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """A faithful restatement of the study: per-item text and SI values, and the sentences of ``study_text``.

    ``backend`` and ``device`` are what a run would really use ("inhouse" or "ccx"; "cpu", "gpu" or "cuda:0"), where
    the caller knows it; without them the solver sentence says what the settings mean on each.
    """
    facts = StudyFacts(study, mesh=mesh, geometry=geometry, materials=materials)
    stype = StudyType(study.type)
    out: dict[str, Any] = {"name": study.name, "type": stype.value, "type_label": TYPE_LABELS[stype]}
    sentences = [f"{TYPE_LABELS[stype]} study of '{study.name}'."]

    model = _model_summary(facts)
    out["model"] = model
    if model.get("text"):
        sentences.append(model["text"])

    mats = []
    for e in facts.material_entries:
        where = "all bodies" if e.bodies is None else (
            bodies_text(study.materials[e.index].bodies, facts) if e.index is not None else
            ("body " if len(e.bodies) == 1 else "bodies ") + ", ".join(map(str, e.bodies)))
        if e.material is None:
            text = f"Material: '{e.ref}' on {where} is not in the library."
        else:
            generic = " (generic values" if is_generic(e.material) else " ("
            props = ", ".join(_material_props(e.material, study))
            text = f"Material: {material_display_name(e.material)}{generic}{': ' if generic != ' (' else ''}{props}) on {where}."
        mats.append({"ref": e.ref, "bodies": e.bodies, "generic": bool(e.material and is_generic(e.material)),
                     "properties": e.material.model_dump(exclude_none=True) if e.material else None, "text": text})
        sentences.append(text)
    out["materials"] = mats
    mass = facts.mass()
    if mass:
        sentences.append(f"Mass: about {format_quantity(mass, 'mass', 3)}.")
    out["mass_kg"] = mass

    for key, items in (("supports", study.supports), ("loads", study.loads), ("thermal", study.thermal),
                       ("contacts", study.contacts)):
        rows = []
        for i, item in enumerate(items):
            text = item_text(item, facts) + "."
            row: dict[str, Any] = {"path": f"{key}[{i}]", "kind": item.kind, "text": text,
                                   "values": item.model_dump(mode="json")}
            sel = getattr(item, "faces", None)
            if sel is not None:
                ids = facts.face_ids(sel)
                row["faces"] = ids
                row["area_m2"] = facts.faces_area(ids) if ids is not None and facts.has_model else None
            rows.append(row)
            sentences.append(text)
        out[key] = rows
    for key, items in (("initial_velocity", study.initial_velocity), ("rigid_walls", study.rigid_walls)):
        out[key] = [{"path": f"{key}[{i}]", "text": item_text(item, facts) + ".", "values": item.model_dump(mode="json")}
                    for i, item in enumerate(items)]
        sentences.extend(row["text"] for row in out[key])
    out["general_contact"] = None
    if study.general_contact is not None:
        text = item_text(study.general_contact, facts) + "."
        out["general_contact"] = {"path": "general_contact", "text": text, "values": study.general_contact.model_dump(mode="json")}
        sentences.append(text)
    env = study.environment
    out["environment"] = None
    if env is not None:
        text = environment_text(env, facts) + "."
        if stype != StudyType.ELECTRONICS_COOLING:
            text += f" A {stype.value} study ignores these cooling settings."
        ids = cooled_face_ids(study, facts)
        out["environment"] = {"path": "environment", "text": text, "values": env.model_dump(mode="json"), "faces": ids,
                              "area_m2": facts.faces_area(ids) if ids is not None and facts.has_model else None}
        sentences.append(text)
    elif stype == StudyType.ELECTRONICS_COOLING:
        sentences.append("Cooling: no environment given.")
    if not study.supports and stype not in (StudyType.THERMAL, StudyType.ELECTRONICS_COOLING):
        sentences.append("Supports: none.")
    if not study.loads and stype in (StudyType.STATIC, StudyType.NONLINEAR_STATIC, StudyType.BUCKLING,
                                     StudyType.QUASI_STATIC, StudyType.DYNAMIC):
        sentences.append("Loads: none.")

    out["amplitudes"] = [{"name": a.name, "points": [list(p) for p in a.points], "text": _amplitude_text(a)}
                         for a in study.amplitudes]
    sentences.extend(a["text"] for a in out["amplitudes"])
    options = [*_options_text(study, facts), solver_text(study, backend=backend, device=device)]
    out["options"] = options
    sentences.extend(options)
    out["owner_assumptions"] = list(study.assumptions)
    if study.assumptions:
        sentences.append("Stated assumptions: " + " ".join(f"({i + 1}) {a.strip()}" for i, a in enumerate(study.assumptions)))
    else:
        sentences.append("Stated assumptions: none.")
    out["sentences"] = sentences
    return out


def study_text(
    study: StudySpec,
    *,
    mesh: Mesh | None = None,
    geometry: GeometryModel | None = None,
    materials: dict[int, Material] | None = None,
    backend: str | None = None,
    device: str | None = None,
) -> str:
    """The study restated in plain words, one sentence per line, numbers in engineering units (see ``describe_study``)."""
    return "\n".join(describe_study(study, mesh=mesh, geometry=geometry, materials=materials, backend=backend, device=device)["sentences"])


def _model_summary(facts: StudyFacts) -> dict[str, Any]:
    out: dict[str, Any] = {}
    parts = []
    if facts.geometry is not None:
        g = facts.geometry
        parts.append(f"Geometry: '{g.name}' from {g.source_path.replace(chr(92), '/').rsplit('/', 1)[-1]} "
                     f"(lengths in {g.length_unit}), {len(g.bodies)} bod{'y' if len(g.bodies) == 1 else 'ies'}")
        out.update(name=g.name, length_unit=g.length_unit, n_bodies=len(g.bodies), healing=len(g.healing))
    elif facts.mesh is not None:
        n = len(facts.all_body_ids or [])
        parts.append(f"Model: {n} bod{'y' if n == 1 else 'ies'}")
    if facts.bbox is not None:
        parts.append(_dims_text(*facts.bbox))
        out["size_m"] = (facts.bbox[1] - facts.bbox[0]).tolist()
    if facts.volume:
        parts.append(f"volume {format_quantity(facts.volume, 'volume', 3)}")
        out["volume_m3"] = facts.volume
    if facts.mesh is not None:
        parts.append(f"meshed with {facts.mesh.n_tets:,} TET10 elements and {facts.mesh.n_nodes:,} nodes")
        out.update(n_nodes=facts.mesh.n_nodes, n_elements=facts.mesh.n_tets)
    if parts:
        out["text"] = ", ".join(parts) + "."
    return out


def _options_text(study: StudySpec, facts: StudyFacts) -> list[str]:
    stype = StudyType(study.type)
    lines = []
    if stype == StudyType.MODAL:
        rng = ""
        if study.modal.min_frequency is not None or study.modal.max_frequency is not None:
            lo = format_quantity(study.modal.min_frequency or 0.0, "frequency")
            hi = format_quantity(study.modal.max_frequency, "frequency") if study.modal.max_frequency else "no upper limit"
            rng = f" between {lo} and {hi}"
        lines.append(f"Modes: the first {study.modal.n_modes}{rng}.")
    if stype == StudyType.BUCKLING:
        lines.append(f"Buckling modes: the first {study.buckling.n_modes}; each factor multiplies every load above.")
    if stype in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC, StudyType.DYNAMIC):
        n = study.nonlinear
        text = (f"Nonlinear: large deformation {'on' if n.large_deformation else 'off'}, plasticity "
                f"{'on' if n.plasticity else 'off'}")
        if stype != StudyType.DYNAMIC:  # a dynamic event takes its increments from the time options
            given = study.transient.initial_increment if stype == StudyType.QUASI_STATIC and study.transient else None
            first = format_quantity(given, "time") if given else f"{_num(100 * n.initial_increment, 3)}% of the step"
            text += (f"; increments start at {first} (between {_num(100 * n.min_increment, 3)}% and "
                     f"{_num(100 * n.max_increment, 3)}% of the step, at most {n.max_increments})")
        text += "".join(f", {label} {_value_text(getattr(n, name), None)}" for name, label in _CONTROL_WORDS.items()
                        if getattr(n, name) != NonlinearOptions.model_fields[name].default)
        lines.append(text + ".")
    t = study.transient
    if t is not None and (stype in (StudyType.QUASI_STATIC, StudyType.DYNAMIC) or study.thermal_options.transient):
        if stype == StudyType.QUASI_STATIC:
            first = ""  # stated with the nonlinear increments
        elif stype == StudyType.DYNAMIC and t.scheme == "explicit":
            first = ", time step set by the wave speed and the smallest element"
        elif stype != StudyType.DYNAMIC and (steps := heat_time_steps(study)) is not None:
            first = f", {steps[1]} equal steps of {format_quantity(steps[0], 'time')}" + ("" if t.initial_increment else " (the default: no time step given)")
        else:
            first = f", first increment {format_quantity(t.initial_increment, 'time') if t.initial_increment else 'chosen by the solver'}"
        out_every = f", results every {format_quantity(t.output_interval, 'time')}" if t.output_interval else ""
        damping = ""
        if stype == StudyType.DYNAMIC:
            damping = (f", Rayleigh damping alpha {_num(t.rayleigh_alpha, 3)}, beta {_num(t.rayleigh_beta, 3)}"
                       if (t.rayleigh_alpha or t.rayleigh_beta) else ", no damping")
        lines.append(f"Time: {format_quantity(t.duration, 'time')}, {t.scheme}{first}{out_every}{damping}.")
    if stype in (StudyType.THERMAL, StudyType.THERMAL_STRESS, StudyType.ELECTRONICS_COOLING):
        if study.thermal_options.transient:
            lines.append(f"Transient thermal from {format_quantity(study.thermal_options.initial_temperature, 'temperature')}.")
        else:
            lines.append("Steady-state temperatures.")
        if stype == StudyType.ELECTRONICS_COOLING and study.environment is not None:
            lines.append(f"Film coefficients are estimated from published correlations; the {study.environment.fluid} flow "
                         "itself is not solved.")
    if stype == StudyType.THERMAL_STRESS:
        src = f"result '{study.temperature_from}'" if study.temperature_from else "a thermal solve of the conditions above"
        lines.append(f"Temperatures from {src}; stress-free at {format_quantity(study.reference_temperature, 'temperature')}.")
    elif any(isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for x in study.loads):
        lines.append(f"Stress-free temperature: {format_quantity(study.reference_temperature, 'temperature')}.")
    m = study.mesh
    size = f"element size {format_quantity(m.size, 'length')}" if m.size else "element size chosen from the geometry"
    chosen = ((facts.mesh.meta.get("resolved") or {}).get("size") or facts.mesh.meta.get("target_edge_length_m")) if facts.mesh is not None else None
    if chosen and not m.size:
        size = f"element size {format_quantity(chosen, 'length')}, chosen from the geometry"
    extra = []
    if m.min_size:
        extra.append(f"smallest {format_quantity(m.min_size, 'length')}")
    if m.elements_per_circle:
        extra.append(f"{m.elements_per_circle} elements per circle")
    elif m.elements_per_circle == 0:
        extra.append("curved faces not refined")
    if m.elements_through_thickness:
        extra.append(f"about {m.elements_through_thickness} elements through the thinnest walls")
    for r in m.refinements:
        ids = facts.face_ids(r.faces)
        extra.append(f"{format_quantity(r.size, 'length')} on {faces_text(ids, facts, r.faces)}")
    extra += [_point_size_text(x) for x in m.point_sizes]
    if m.envelope is not None:
        extra.append(f"surface within {format_quantity(m.envelope, 'length')} of the model (fTetWild only)")
    # a size that is given is not a fidelity level: the default level is then left out; one that was chosen still sets the rest
    level = "" if m.size and m.fidelity == type(m).model_fields["fidelity"].default else f"{m.fidelity} fidelity, "
    lines.append(f"Mesh: {level}{size}{', ' + ', '.join(extra) if extra else ''}, "
                 f"{'curved' if m.curved else 'straight-sided'} TET10"
                 f"{', bodies that touch share nodes' if m.conformal_interfaces else ', bodies meshed separately'}.")
    return lines


def heat_time_steps(study: StudySpec) -> tuple[float, int] | None:
    """``(time step in s, number of steps)`` of a transient heat run, by the rule both engines use; None where the run will refuse the time options."""
    from fea.core.errors import FeaError
    from fea.fem.thermal import transient_steps  # the one place that states the rule

    t = study.transient
    try:
        return None if t is None else transient_steps(float(t.duration), None if t.initial_increment is None else float(t.initial_increment))
    except FeaError:
        return None


def engine_of(backend: str | None) -> str | None:
    """"ccx" or "inhouse" for a backend name of the settings or of a result ("ccx-multisolver", "inhouse-gpu"); None for "auto"."""
    return next((name for name in ("ccx", "inhouse") if str(backend or "").startswith(name)), None)


def device_text(device: str | None) -> str:
    """The device of a run in words: "the CPU", "the GPU (cuda:0)"."""
    if device in (None, "cpu"):
        return "the CPU"
    return "the GPU" if device == "gpu" else f"the GPU ({device})"


def arithmetic_text(label: str | None) -> str:
    """The precision a solver reports (``Provenance.precision``, e.g. "fp32-factor+fp64-pcg") in words."""
    factor, refined, _ = str(label or "fp64").partition("-factor")
    if factor.startswith("fp64emu"):
        return "emulated FP64 (cuDSS)"
    if factor == "fp32":
        return "mixed precision (FP32 factorization, FP64 refinement)" if refined else "FP32"
    return "FP64" if factor.startswith("fp64") else str(label)


#: The arithmetic of the in-house GPU solver for each ``solver.precision``; the CPU solvers compute in FP64.
_GPU_ARITHMETIC = {"mixed": "fp32-factor+fp64", "emulated": "fp64emu", "double": "fp64"}
#: Types whose factorization must be FP64: there "mixed" means emulated FP64 on the GPU.
_FP64_FACTOR_TYPES = frozenset({StudyType.MODAL, StudyType.BUCKLING, StudyType.NONLINEAR_STATIC})


def solver_text(study: StudySpec, *, backend: str | None = None, device: str | None = None) -> str:
    """The solver settings as they will act: the engine, where it computes and in which precision, and what it does not use.

    ``backend`` and ``device``: what a run would really use, where the caller knows it (see ``describe_study``).
    """
    s, kind = study.solver, StudyType(study.type)
    engine = engine_of(backend) or engine_of(s.backend)
    how = ", chosen automatically" if s.backend == "auto" else ""
    if engine == "ccx":
        from fea.ccx.extras import unused_settings

        unused = unused_settings(study, event_limits=True)
        text = (f"Solver: CalculiX ({s.ccx_build} build{how}) on the CPU in FP64, with its own equation solver and its own element "
                "integration (4 points per element).")
        return text + (f" Given but not used by CalculiX: {'; '.join(f'{name} ({why})' for name, why in unused.items())}." if unused else "")
    name = f"the in-house solver{how}" if engine == "inhouse" else "backend auto (the in-house solver or CalculiX, whichever can run the study)"
    explicit = kind in (StudyType.DYNAMIC, StudyType.QUASI_STATIC) and (
        engine == "inhouse" or (study.transient is not None and study.transient.scheme == "explicit"))
    if explicit:
        words = gpu = "FP64" if s.precision == "double" else "FP32 with the velocities kept in FP64"
    else:
        gpu = arithmetic_text("fp64emu" if s.precision == "mixed" and kind in _FP64_FACTOR_TYPES else _GPU_ARITHMETIC[s.precision])
        words = "FP64" + (f" (precision '{s.precision}' acts on the GPU only)" if s.precision != "double" else "")
    where = device or (s.device if s.device != "auto" else None)
    if where is None:
        place = f"device auto, {gpu}" if gpu == "FP64" or explicit else f"device auto: {gpu} on the GPU, FP64 on the CPU"
    else:
        place = f"on the CPU in {words}" if where == "cpu" else f"on {device_text(where)} in {gpu}"
    rest = "" if explicit else (f", linear solver {s.linear_solver}" if s.linear_solver else "") + (
        f", {s.integration} element integration") + ("" if explicit or kind == StudyType.NONLINEAR_STATIC else f", tolerance {_num(s.tolerance, 3)}")
    tail = " CalculiX, if it is chosen, computes on the CPU in FP64 with its own equation solver and integration." if engine is None else ""
    return f"Solver: {name}, {place}{rest}.{tail}"


#: The solver controls of ``NonlinearOptions`` in words, stated when they are not at their default.
_CONTROL_WORDS = {"residual_tolerance": "residual tolerance", "correction_tolerance": "correction tolerance",
                  "max_iterations": "most iterations per increment", "arc_length": "arc length", "load_stiffness": "load stiffness",
                  "pressure": "pressure"}


def _point_size_text(x) -> str:
    return f"{format_quantity(x.size, 'length')} within {format_quantity(x.radius or x.size, 'length')} of {format_point(x.point)}"


# ------------------------------------------------------------------------------------------------- diff
#: Scalar settings compared by ``diff_studies``: (path, plain label, quantity kind or None).
_DIFF_FIELDS: tuple[tuple[str, str, str | None], ...] = (
    ("name", "Name", None), ("type", "Study type", None), ("geometry_id", "Geometry", None),
    ("reference_temperature", "Stress-free reference temperature", "temperature"),
    ("temperature_from", "Temperature source", None),
    ("mesh.fidelity", "Mesh fidelity", None), ("mesh.size", "Mesh element size", "length"),
    ("mesh.min_size", "Smallest mesh element size", "length"), ("mesh.elements_per_circle", "Elements per circle", None),
    ("mesh.elements_through_thickness", "Elements through thin walls", None),
    ("mesh.curved", "Curved elements", None), ("mesh.conformal_interfaces", "Shared nodes between touching bodies", None),
    ("mesh.deterministic", "Deterministic meshing", None), ("mesh.threads", "Mesher threads", None),
    ("mesh.extra", "Mesher options", None), ("mesh.envelope", "Mesher envelope", "length"),
    ("solver.backend", "Solver backend", None), ("solver.device", "Solver device", None),
    ("solver.precision", "Solver precision", None), ("solver.integration", "Element integration", None),
    ("solver.linear_solver", "Linear solver", None),
    ("solver.tolerance", "Solver tolerance", None), ("solver.threads", "Solver threads", None),
    ("solver.ccx_build", "CalculiX build", None),
    ("modal.n_modes", "Number of modes", None), ("modal.min_frequency", "Lowest frequency sought", "frequency"),
    ("modal.max_frequency", "Highest frequency sought", "frequency"),
    ("buckling.n_modes", "Number of buckling modes", None), ("buckling.accuracy", "Buckling factor accuracy", None),
    ("nonlinear.large_deformation", "Large deformation", None), ("nonlinear.plasticity", "Plasticity", None),
    ("nonlinear.initial_increment", "First increment (fraction of the step)", None),
    ("nonlinear.min_increment", "Smallest increment", None), ("nonlinear.max_increment", "Largest increment", None),
    ("nonlinear.max_increments", "Most increments", None),
    ("nonlinear.residual_tolerance", "Residual tolerance", None), ("nonlinear.correction_tolerance", "Correction tolerance", None),
    ("nonlinear.max_iterations", "Most iterations per increment", None), ("nonlinear.arc_length", "Arc length", None),
    ("nonlinear.load_stiffness", "Load stiffness", None), ("nonlinear.pressure", "Pressure on turning faces", None),
    ("transient.duration", "Duration", "time"), ("transient.initial_increment", "First time increment", "time"),
    ("transient.output_interval", "Output interval", "time"), ("transient.scheme", "Time integration", None),
    ("transient.rayleigh_alpha", "Rayleigh alpha", None), ("transient.rayleigh_beta", "Rayleigh beta", None),
    ("thermal_options.transient", "Transient thermal", None),
    ("thermal_options.initial_temperature", "Initial temperature", "temperature"),
    ("environment.fluid", "Cooling fluid", None), ("environment.air_temperature", "Cooling fluid temperature", "temperature"),
    ("environment.pressure", "Cooling fluid pressure", "pressure"), ("environment.gravity", "Gravity for cooling", "acceleration"),
    ("environment.velocity", "Cooling fluid velocity", "velocity"), ("environment.emissivity", "Emissivity", None),
    ("environment.surroundings_temperature", "Temperature the faces radiate to", "temperature"),
    ("environment.faces", "Faces cooled by the environment", None),
    ("environment.critical_reynolds", "Reynolds number where the flow turns turbulent", None),
)
#: What an unset value means, where "not set" would leave the reader guessing.
_UNSET_TEXT = {
    "environment.velocity": "none (still)", "environment.emissivity": "none (radiation left out)",
    "environment.surroundings_temperature": "the cooling fluid temperature",
    "environment.faces": "every outer face without a thermal condition of its own",
    "mesh.envelope": "the mesher's own", "nonlinear.residual_tolerance": "the solver's own",
    "nonlinear.correction_tolerance": "the solver's own", "nonlinear.max_iterations": "the solver's own",
}


def _get(obj, path: str):
    for part in path.split("."):
        if obj is None:
            return None
        obj = getattr(obj, part)
    return obj


def _value_text(v, kind: str | None, unset: str = "not set") -> str:
    if v is None:
        return unset
    if getattr(v, "by", None) is not None:
        return faces_text(_ids(v), None, v)
    if kind is not None and isinstance(v, (tuple, list)):
        return format_vector(v, kind)
    if isinstance(v, bool):
        return "on" if v else "off"
    if kind is not None and isinstance(v, (int, float)):
        return format_quantity(v, kind)
    if isinstance(v, StudyType):
        return v.value
    if isinstance(v, float):
        return _num(v, 6)
    return str(v)


def _key(item) -> str:
    sels = [getattr(item, n, None) for n in ("faces", "faces_a", "faces_b", "edges", "bodies")]
    return item.kind + "|" + "|".join(s.model_dump_json() for s in sels if s is not None)


def _diff_items(label: str, old: list, new: list) -> list[str]:
    out = []
    old_by = {}
    for i, it in enumerate(old):
        old_by.setdefault(_key(it), []).append(i)
    matched_new, matched_old = set(), set()
    for j, it in enumerate(new):
        idx = old_by.get(_key(it))
        if idx:
            i = idx.pop(0)
            matched_new.add(j)
            matched_old.add(i)
            if old[i] != it:
                out.append(f"{label} changed: {item_text(old[i])} -> {item_text(it)}.")
    rest_old = [i for i in range(len(old)) if i not in matched_old]
    rest_new = [j for j in range(len(new)) if j not in matched_new]
    for j in list(rest_new):
        same_kind = [i for i in rest_old if old[i].kind == new[j].kind]
        if same_kind:
            i = same_kind[0]
            rest_old.remove(i)
            rest_new.remove(j)
            out.append(f"{label} changed: {item_text(old[i])} -> {item_text(new[j])}.")
    out += [f"{label} removed: {item_text(old[i])}." for i in rest_old]
    out += [f"{label} added: {item_text(new[j])}." for j in rest_new]
    return out


def _diff_list(label: str, old: list, new: list) -> list[str]:
    """Items without a kind (start velocities, walls), compared by their place in the list."""
    out = [f"{label} changed: {item_text(x)} -> {item_text(y)}." for x, y in zip(old, new, strict=False) if x != y]
    out += [f"{label} removed: {item_text(x)}." for x in old[len(new):]]
    return out + [f"{label} added: {item_text(x)}." for x in new[len(old):]]


def _material_text(a) -> str:
    try:
        m = get_material(a.material)
    except InputError:
        return f"'{a.material}' (not in the library)"
    return material_display_name(m) + (" (generic values)" if is_generic(m) else "")


def diff_studies(a: StudySpec, b: StudySpec) -> list[str]:
    """What changed from study ``a`` to study ``b``, one plain sentence per change."""
    out: list[str] = []
    both_cooled = a.environment is not None and b.environment is not None
    for path, label, kind in _DIFF_FIELDS:
        if path.startswith("environment.") and not both_cooled:
            continue  # added or removed as a whole, below
        va, vb = _get(a, path), _get(b, path)
        if va != vb:
            unset = _UNSET_TEXT.get(path, "not set")
            out.append(f"{label} changed from {_value_text(va, kind, unset)} to {_value_text(vb, kind, unset)}.")
    old_extra, new_extra = a.solver.extra, b.solver.extra
    for key in [*old_extra, *[k for k in new_extra if k not in old_extra]]:  # one by one: two whole lists hide what changed
        if key not in new_extra:
            out.append(f"Solver option '{key}' removed; it was {old_extra[key]!r}.")
        elif key not in old_extra:
            out.append(f"Solver option '{key}' added: {new_extra[key]!r}.")
        elif new_extra[key] != old_extra[key]:
            out.append(f"Solver option '{key}' changed from {old_extra[key]!r} to {new_extra[key]!r}.")
    if a.environment is None and b.environment is not None:
        out.append(f"Cooling environment added: {environment_text(b.environment)}.")
    elif a.environment is not None and b.environment is None:
        out.append(f"Cooling environment removed: {environment_text(a.environment)}.")
    # materials, matched by the bodies they cover
    old = {m.bodies.model_dump_json(): m for m in a.materials}
    new = {m.bodies.model_dump_json(): m for m in b.materials}
    for key in [*old, *[k for k in new if k not in old]]:
        ma, mb = old.get(key), new.get(key)
        where = bodies_text((ma or mb).bodies)
        if ma is None:
            out.append(f"Material added on {where}: {_material_text(mb)}.")
        elif mb is None:
            out.append(f"Material removed from {where}: {_material_text(ma)}.")
        elif ma.material != mb.material:
            out.append(f"Material on {where} changed from {_material_text(ma)} to {_material_text(mb)}.")
            if isinstance(ma.material, Material) and isinstance(mb.material, Material):
                for f, va in ma.material.model_dump().items():
                    vb = getattr(mb.material, f)
                    if va != vb:
                        out.append(f"  {f.replace('_', ' ')}: {va} -> {vb}.")
    out += _diff_items("Support", a.supports, b.supports)
    out += _diff_items("Load", a.loads, b.loads)
    out += _diff_items("Thermal condition", a.thermal, b.thermal)
    out += _diff_items("Contact", a.contacts, b.contacts)
    out += _diff_list("Start velocity", a.initial_velocity, b.initial_velocity)
    out += _diff_list("Rigid wall", a.rigid_walls, b.rigid_walls)
    out += _diff_list("General contact", *([x.general_contact] if x.general_contact is not None else [] for x in (a, b)))
    old_amp, new_amp = {x.name: x for x in a.amplitudes}, {x.name: x for x in b.amplitudes}
    for name in [*old_amp, *[n for n in new_amp if n not in old_amp]]:
        xa, xb = old_amp.get(name), new_amp.get(name)
        if xa is None:
            out.append(f"Amplitude added: {_amplitude_text(xb)}")
        elif xb is None:
            out.append(f"Amplitude '{name}' removed.")
        elif xa.points != xb.points:
            out.append(f"Amplitude changed from: {_amplitude_text(xa)} To: {_amplitude_text(xb)}")
    if a.mesh.refinements != b.mesh.refinements:
        out.append(f"Local mesh sizes changed from {len(a.mesh.refinements)} to {len(b.mesh.refinements)} refinements: "
                   + "; ".join(f"{format_quantity(r.size, 'length')} on {faces_text(_ids(r.faces), None, r.faces)}"
                               for r in b.mesh.refinements) + ".")
    if a.mesh.point_sizes != b.mesh.point_sizes:
        out.append(f"Mesh sizes around points changed from {len(a.mesh.point_sizes)} to {len(b.mesh.point_sizes)}"
                   + (": " + "; ".join(map(_point_size_text, b.mesh.point_sizes)) if b.mesh.point_sizes else "") + ".")
    for text in a.assumptions:
        if text not in b.assumptions:
            out.append(f"Stated assumption removed: \"{text}\".")
    for text in b.assumptions:
        if text not in a.assumptions:
            out.append(f"Stated assumption added: \"{text}\".")
    return out
