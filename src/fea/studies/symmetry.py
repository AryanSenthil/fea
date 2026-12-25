"""Is the setup of a study symmetric, and is its answer? The measurement behind ``fea.studies.gates.symmetry_gate``.

A part, its materials, supports, loads and heat conditions that are the same on both sides of a plane have one answer that
is the same on both sides too. The mesh is not: it is rarely a mirror image of itself, so the difference between the two
sides shows an error of the mesh, or a load or support that did not go where the study says.

``symmetry_evidence`` looks for such planes itself: normal to x, y and z, through the centre of the surface of the part. A
plane counts only when it is shown:

* every CAD face has a face of its own on the other side with the same area, centre and second moments (``FACE_MATCH``), and
  every body one with the same volume, centre and material;
* the supports, loads and heat conditions are, as a set, their own mirror image. A force, an acceleration and a prescribed
  displacement mirror like an arrow, a moment like a turn (its sign is the other way round), a pressure and a temperature are
  the same on both sides.

It is made for linear static, thermal stress and steady heat studies. A study with contact pairs, supports on edges or
temperatures out of another result is not judged: those are not compared here, and a check that guessed would accuse a
result that is right. Where no plane is shown there is no check, because there is nothing to hold the answer against.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import FeaError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Check, ResultStep
from fea.core.study import (
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    LinearTemperature,
    MomentLoad,
    PressureLoad,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
)
from fea.studies.gates import GateDefaults, symmetry_gate

__all__ = ["SymmetryEvidence", "symmetry_evidence", "symmetry_planes"]

#: Two faces (or bodies) are each other's mirror image when their areas agree within this share, their centres within this
#: share of the part's diagonal, and their second moments within this share of the area times the diagonal squared.
FACE_MATCH = 1e-3
#: Nodes whose mirrored points are compared; more of them show nothing new.
SAMPLE_NODES = 20_000
#: The comparison is left out when fewer than this share of the mirrored points lie inside the mesh.
MIN_FOUND = 0.5
#: A temperature field that spans less than this share of its highest value (K) is one temperature: nothing to compare.
FLAT_TEMPERATURE = 1e-6
#: A displacement below this share of what the stresses can give is error of the mesh: nothing to compare. That measure is the mean
#: strain of the part (stress over the stiffness of a layer that cannot widen) times its wall, 2 x volume / surface area: a thin layer
#: moves in proportion to its thickness, and one steep peak of the stress says nothing about the whole. Measured with Poisson ratios
#: from 0 to 0.4999: at most 0.007 where the answer is zero (parts held on every face and heated; 0.0196 on a
#: ring with one element over a quarter turn), and 0.14 or more where it is not. Between, and below, lie only layers heated between two
#: held faces: 0.028 at a thickness of 1/1000 of the side, 0.003 at 1/10000 (they move at the rim alone).
FLAT_DISPLACEMENT = 0.02
#: Why a part that does not move is not judged.
NOTHING_MOVES = "the setup is symmetric, and the displacement is zero to within the error of the mesh: there are no two sides to compare"
#: Above this number of elements the search for the mirrored points costs more than the check is worth.
MAX_ELEMENTS = 2_000_000
#: Digits to which two numbers of a study (a force, a film coefficient) must agree.
DIGITS = 9

AXES = ("x", "y", "z")
JUDGED_TYPES = (StudyType.STATIC, StudyType.THERMAL, StudyType.THERMAL_STRESS)


@dataclass(frozen=True, kw_only=True)
class SymmetryEvidence:
    """How far the answer of a symmetric setup is from symmetric, plane by plane."""

    reason: str = ""  # why a symmetric setup was not compared; empty when it was, and when no plane was found
    planes: tuple[dict[str, Any], ...] = ()  # one per plane: ``axis``, ``position`` (m), ``difference``, ``status``, ``compared``
    judged: tuple[Check, ...] = field(default=(), repr=False)  # the graded check of each plane

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        """One check: that of the plane with the largest difference, with the numbers of every plane in its details."""
        if not self.judged:
            return []
        rank = {"info": 0, "pass": 1, "warn": 2, "fail": 3}
        at = max(range(len(self.judged)), key=lambda i: (rank[self.judged[i].status], self.judged[i].value or 0.0))
        worst, plane = self.judged[at], self.planes[at]
        said = f"The part, its supports and its loads are the same on both sides of the plane {plane['axis']} = {1e3 * plane['position']:.4g} mm."
        return [worst.model_copy(update={"message": f"{worst.message} {said}", "details": {"planes": [dict(p) for p in self.planes]}})]


# ----------------------------------------------------------------------------- the part
def _surface_moments(mesh: Mesh) -> dict[int, tuple[float, np.ndarray, np.ndarray]]:
    """Per CAD face: area, first moment (3,) and second moment (3, 3), about the origin, over the curved triangles."""
    from fea.fem.elemgeom import tri_geometry
    from fea.fem.shape import tri_rule_degree

    points, weights = tri_rule_degree(4)
    _, area, _, x = tri_geometry(mesh.nodes, mesh.tris, points, weights)
    rows = np.concatenate([area.sum(axis=1)[:, None], np.einsum("tq,tqi->ti", area, x),
                           np.einsum("tq,tqi,tqj->tij", area, x, x).reshape(len(area), 9)], axis=1)
    faces, where = np.unique(mesh.tri_face, return_inverse=True)
    total = np.zeros((len(faces), 13))
    np.add.at(total, where, rows)
    return {int(f): (float(t[0]), t[1:4].copy(), t[4:].reshape(3, 3).copy()) for f, t in zip(faces, total, strict=True)}


def _pairs(first: Mapping[int, tuple[float, np.ndarray, np.ndarray]], axis: int, at: float, diagonal: float) -> dict[int, int] | None:
    """Which item is the mirror image of which, one to one; None when an item has no partner of its own.

    Each item is (measure, centre, spread): the spread is the second moment about its own centre over its measure.
    """
    keys = list(first)
    measure = np.array([first[k][0] for k in keys])
    centre = np.array([first[k][1] for k in keys])
    spread = np.array([first[k][2] for k in keys])
    sign = np.ones(3)
    sign[axis] = -1.0
    mirrored = centre * sign
    mirrored[:, axis] += 2.0 * at
    turned = spread * np.outer(sign, sign)
    taken: set[int] = set()
    out = {}
    for i, key in enumerate(keys):
        gap = np.linalg.norm(centre - mirrored[i], axis=1) / diagonal
        fits = (gap <= FACE_MATCH) & (np.abs(measure - measure[i]) <= FACE_MATCH * max(measure[i], 1e-300))
        fits &= np.abs(spread - turned[i]).max(axis=(1, 2)) <= FACE_MATCH * diagonal**2
        free = [int(j) for j in np.flatnonzero(fits) if int(j) not in taken]
        if not free:
            return None
        j = min(free, key=lambda j: gap[j])
        taken.add(j)
        out[key] = keys[j]
    return out


def _bodies(mesh: Mesh) -> dict[int, tuple[float, np.ndarray, np.ndarray]]:
    """Per body: volume, centre and spread, exact for the straight-sided elements through the corner nodes."""
    corners = mesh.nodes[mesh.tets[:, :4]] - mesh.nodes[mesh.tets[:, 0]].mean(axis=0)
    volume, centre = np.abs(mesh.corner_volumes()), corners.mean(axis=1)
    second = (np.einsum("eai,eaj->eij", corners, corners) + 16.0 * np.einsum("ei,ej->eij", centre, centre)) / 20.0
    out = {}
    for body in mesh.body_ids():
        own = mesh.tet_body == body
        total = float(volume[own].sum())
        mid = volume[own] @ centre[own] / total
        spread = np.einsum("e,eij->ij", volume[own], second[own]) / total - np.outer(mid, mid)
        out[int(body)] = (total, mid + mesh.nodes[mesh.tets[:, 0]].mean(axis=0), spread)
    return out


# ----------------------------------------------------------------------------- the study
def _number(x: float | None) -> float | None:
    return None if x is None else float(f"{float(x):.{DIGITS}g}") + 0.0


def _arrow(vector: Sequence[float | None], sign: np.ndarray | None) -> tuple[float | None, ...]:
    """A vector as numbers that can be compared, mirrored when ``sign`` is given (a component left free stays free)."""
    return tuple(_number(v if v is None or sign is None else v * s) for v, s in zip(vector, np.ones(3) if sign is None else sign, strict=True))


def _setup(study: StudySpec, bodies: Sequence[int], centre: np.ndarray, sign: np.ndarray | None,
           faces_to: Mapping[int, int], bodies_to: Mapping[int, int]) -> Counter | None:
    """What acts on the part as a multiset of plain rows, mirrored when ``sign`` is given; None for something not judged here."""
    rows: list[tuple[Any, ...]] = []
    turn = None if sign is None else -sign  # a moment and a rotation mirror the other way round

    def each(item: Any, *values: Any) -> None:  # acts on every face by itself
        rows.extend((item.kind, frozenset([faces_to[f]]), *values) for f in dict.fromkeys(item.faces.ids))

    def whole(item: Any, *values: Any) -> None:  # one amount shared by all its faces
        rows.append((item.kind, frozenset(faces_to[f] for f in item.faces.ids), *values))

    def on_bodies(item: Any) -> frozenset[int]:
        return frozenset(bodies_to[b] for b in (bodies if item.bodies.by == "all" else item.bodies.ids))

    for item in (*study.supports, *study.loads, *study.thermal):
        amplitude = getattr(item, "amplitude", None)
        if isinstance(item, (Fixed, Frictionless)):
            each(item)
        elif isinstance(item, Displacement):
            each(item, _arrow((item.ux, item.uy, item.uz), sign), amplitude)
        elif isinstance(item, PressureLoad):
            each(item, _number(item.magnitude), amplitude)
        elif isinstance(item, ForceLoad):
            whole(item, _arrow(item.vector, sign), amplitude)
        elif isinstance(item, MomentLoad):
            whole(item, _arrow(item.vector, turn), amplitude)
        elif isinstance(item, Gravity):
            rows.append((item.kind, _arrow(item.acceleration, sign), amplitude))
        elif isinstance(item, TemperatureChange):
            rows.append((item.kind, on_bodies(item), _number(item.delta), amplitude))
        elif isinstance(item, LinearTemperature):
            middle = item.temperature + float(np.dot(item.gradient, centre - np.asarray(item.point, dtype=np.float64)))
            rows.append((item.kind, on_bodies(item), _number(middle), _arrow(item.gradient, sign), amplitude))
        elif isinstance(item, FixedTemperature):
            each(item, _number(item.temperature))
        elif isinstance(item, HeatFluxLoad):
            each(item, _number(item.flux), amplitude)
        elif isinstance(item, Convection):
            each(item, _number(item.coefficient), _number(item.ambient_temperature))
        elif isinstance(item, Radiation):
            each(item, _number(item.emissivity), _number(item.ambient_temperature), _number(item.view_factor))
        elif isinstance(item, HeatFlow):
            whole(item, _number(item.power), amplitude)
        elif isinstance(item, InternalHeat):
            rows.append((item.kind, on_bodies(item), _number(item.power), amplitude))
        else:
            return None
    return Counter(rows)


def symmetry_planes(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]) -> list[tuple[int, float]]:
    """The planes (axis 0 to 2, position in m) that the part and everything acting on it are symmetric about; may be empty."""
    if study.type not in JUDGED_TYPES or study.contacts or study.temperature_from or study.thermal_options.transient or not len(mesh.tris):
        return []
    raw = _surface_moments(mesh)
    area = sum(m[0] for m in raw.values())
    centre = sum(m[1] for m in raw.values()) / area
    lo, hi = mesh.bbox()
    diagonal = float(np.linalg.norm(hi - lo))
    faces = {f: (a, first / a, second / a - np.outer(first / a, first / a)) for f, (a, first, second) in raw.items() if a > 0.0}
    if len(faces) != len(raw):
        return []
    bodies = _bodies(mesh)
    own = _setup(study, list(bodies), centre, None, {f: f for f in faces}, {b: b for b in bodies})
    if own is None:
        return []
    out = []
    for axis in range(3):
        at = float(centre[axis])
        faces_to, bodies_to = _pairs(faces, axis, at, diagonal), _pairs(bodies, axis, at, diagonal)
        if faces_to is None or bodies_to is None or any(materials[a] != materials[b] for a, b in bodies_to.items()):
            continue
        sign = np.ones(3)
        sign[axis] = -1.0
        if _setup(study, list(bodies), centre, sign, faces_to, bodies_to) == own:
            out.append((axis, at))
    return out


# ----------------------------------------------------------------------------- the answer
def _mesh_error(mesh: Mesh, materials: Mapping[int, Material], step: ResultStep, used: np.ndarray) -> float:
    """The largest displacement (m) that is still nothing but error of the mesh, from the stresses of the same step.

    A mesh that is too coarse is no reason to leave a displacement out: a stiff answer of a thin plate moves far more than this."""
    stress = step.node_fields.get("stress")
    if stress is None:
        return 0.0
    largest = np.abs(np.asarray(stress, dtype=np.float64).reshape(mesh.n_nodes, -1)).max(axis=1)
    if not np.isfinite(largest[used]).all():
        return 0.0
    volume = np.abs(mesh.corner_volumes())
    stiffness = np.ones(int(mesh.tet_body.max()) + 1)
    for body in mesh.body_ids():
        m = materials[int(body)]
        stiffness[int(body)] = m.youngs_modulus * (1.0 - m.poisson_ratio) / ((1.0 + m.poisson_ratio) * (1.0 - 2.0 * m.poisson_ratio))
    strain = float(volume @ (largest[mesh.tets[:, :4]].mean(axis=1) / stiffness[mesh.tet_body]) / volume.sum())
    return FLAT_DISPLACEMENT * strain * 2.0 * float(volume.sum()) / float(mesh.tri_areas_normals()[0].sum())


def symmetry_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep | None, *,
                      defaults: GateDefaults | None = None) -> SymmetryEvidence:
    """Compare the displacement (or the temperature of a heat study) with its own mirror image, for every plane of symmetry.

    The field is read at up to ``SAMPLE_NODES`` nodes and, by the shape functions of the element there, at their mirrored
    points. The difference is measured against the largest displacement of the part, or against the span of its temperatures.
    A displacement that is all error of the mesh (``FLAT_DISPLACEMENT``) accuses nobody.
    """
    from fea.results.query import PointLocator

    name = "temperature" if study.type == StudyType.THERMAL else "displacement"
    if step is None or name not in step.node_fields:
        return SymmetryEvidence()
    try:
        planes = symmetry_planes(mesh, study, materials)
        if not planes:
            return SymmetryEvidence()
        if mesh.n_tets > MAX_ELEMENTS:
            return SymmetryEvidence(reason=f"the setup is symmetric, and mirrored points are compared up to {MAX_ELEMENTS:,} elements, "
                                           f"not on {mesh.n_tets:,}")
        used = np.unique(mesh.tets)
        values = np.asarray(step.node_fields[name], dtype=np.float64).reshape(mesh.n_nodes, -1)
        if not np.isfinite(values[used]).all():
            return SymmetryEvidence(reason=f"the {name} is not finite everywhere")
        size = np.linalg.norm(values[used], axis=1)
        scale = float(np.ptp(values[used])) if name == "temperature" else float(size.max())
        if name == "temperature" and scale <= FLAT_TEMPERATURE * float(size.max()):
            return SymmetryEvidence()
        if name == "displacement" and scale <= _mesh_error(mesh, materials, step, used):
            return SymmetryEvidence(reason=NOTHING_MOVES)
        step_by = max(1, math.ceil(len(used) / SAMPLE_NODES))
        nodes = np.unique(np.append(used[::step_by], used[int(np.argmax(size))]))
        locator = PointLocator(mesh)
        rows, judged = [], []
        for axis, at in planes:
            points = mesh.nodes[nodes].copy()
            points[:, axis] = 2.0 * at - points[:, axis]
            where = locator.locate(points)
            found = np.asarray(where.found)
            if found.mean() < MIN_FOUND:
                continue
            there = locator.interpolate(values, where)[found]
            if name == "displacement":
                there[:, axis] *= -1.0
            check = symmetry_gate(values[nodes][found], there, quantity=name, scale=scale, defaults=defaults)
            judged.append(check)
            rows.append({"axis": AXES[axis], "position": at, "difference": check.value, "status": check.status, "compared": int(found.sum())})
    except FeaError as exc:
        return SymmetryEvidence(reason=f"the two sides could not be compared ({exc.message.rstrip('.')})")
    if not judged:
        return SymmetryEvidence(reason="the setup is symmetric, but too few mirrored points lie inside the mesh to compare the two sides")
    return SymmetryEvidence(planes=tuple(rows), judged=tuple(judged))
