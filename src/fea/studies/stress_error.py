"""What the solve itself leaves in a stress: is the true stress zero, and how far is the stress found out of balance?

Two questions of the confidence card, both answered without a guess at what "small" means:

* ``free_of_stress`` looks at the study alone. A part that nothing loads and whose supports fit a rigid motion with its free thermal
  expansion takes that shape, and its true stress is zero, whatever number a solver leaves. No size of a stress decides it, so a real stress
  is never called zero because it is small, and an error is known as one however large it is.
* ``solve_error`` looks at the stress found. The forces of a true stress balance the loads and reactions at every node. What is out of
  balance is the error of the solve and of the arithmetic, in N, and what it does to the stress can be estimated. The residual that a
  solver reports does not say this: it is 7e-7 for a steel block on foam whose stress is right to 1e-6, and 4e-11 for a block with a flat
  layer of elements, moved as a whole by 0.1 m, whose stress is 100 times too large.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from fea.core.errors import FeaError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.results import ResultStep
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    Contact,
    Convection,
    FixedTemperature,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
)
from fea.studies.extras import acts_from_extra

__all__ = ["BONDS_TIED", "CHANGE_RANGE", "change_ranges", "free_imbalance", "free_of_stress", "heat_stress", "joined_parts", "share_nodes", "solve_error"]

#: Entry of ``ResultStep.meta``: for every body (its number as text) the lowest and highest temperature change (K) of the loads that are fields, as
#: they were passed to the solver (``change_ranges``). The temperatures of another result are not in the study, and a result file rounds them (CalculiX writes 6 digits, 1 mK at 343 K, which is 3 kPa in
#: steel), so the card cannot look them up.
CHANGE_RANGE = "temperature_change_range"
#: Entry of ``ResultStep.meta``, true where CalculiX kept every bond of the run as a ``*TIE``. The study does not say it: a run whose result no longer
#: fits the mesh is made again with tied contact. Without the entry the bonds are taken as tied contact, the one that can strain a part.
BONDS_TIED = "bonds_tied"
#: A temperature field counts as linear, and supports as fitting the free expansion, to within this share of the thermal strain or of the
#: expansion: what is left makes a stress of that share of ``E alpha dT``, the share below which no number is stated (``round_off_band``).
FIT = 1e-9
#: The same for supports that are moved, as a share of how far: a few hundred times the smallest step of a double, and no more, because a part
#: moved by 1 m and stretched by 1e-10 m on the way holds a real stress.
MOVED_FIT = 1e-13
#: Study types whose last step is a state of rest under the loads.
AT_REST = frozenset({StudyType.STATIC, StudyType.THERMAL_STRESS, StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC})
BLOCK, THREADS = 16_384, 4
#: The relative error of the peak is estimated as ``SHARE_FACTOR`` times the share of the forces that is out of balance, plus ``SECTION_FACTOR`` times
#: the stress that these forces make as section forces. Measured on 132 runs of parts moved by up to 1 m (blocks, plates down to 0.1 mm, rods, open and
#: closed tubes, flat layers of elements; Poisson ratios 0.3 and 0.4999; direct, FP32 and iterative) against the part at rest: where the estimate was
#: below 0.2, no error above 0.002 was more than 0.8 times the estimate. It is no bound: in other thin plates, bent and moved, the error was up to
#: about 1.5 times the estimate where that said 0.07 (FP32: 0.102 against 0.070) and up to 1.7 times below 0.01 (0.0064 against 0.0038). In 252
#: more runs of plates and bars it was above the estimate four times, by 1.15 at most, all at an error of 1e-5. The share alone was up to 6,500 times too small, in slender rods; the section
#: stress alone up to 11 times, in a closed tube with a thin wall.
SHARE_FACTOR, SECTION_FACTOR = 20.0, 3.0
#: Slabs that a part is cut into along each of its main directions, at most.
SLABS = 24


def joined_parts(mesh: Mesh) -> np.ndarray:
    """(n_nodes,) label of the part that each node belongs to: elements that share a node are one part."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first = np.repeat(mesh.tets[:, 0], 9)
    link = coo_matrix((np.ones(len(first), dtype=np.int8), (first, mesh.tets[:, 1:].ravel())), shape=(mesh.n_nodes, mesh.n_nodes))
    return connected_components(link, directed=False)[1]


def change_ranges(mesh: Mesh, change: np.ndarray) -> dict[str, list[float]]:
    """``CHANGE_RANGE`` of a nodal temperature change (n_nodes,) in K."""
    out = {}
    for body in mesh.body_ids():
        own = change[mesh.tets[mesh.tet_body == body]]
        out[str(int(body))] = [float(own.min()), float(own.max())]
    return out


def _even_temperatures(mesh: Mesh, study: StudySpec) -> np.ndarray | None:
    """(n_nodes,) the temperature (K) that a steady heat study gives every point of a part; NaN in a part whose conditions leave another one possible.

    Heat does not pass between parts that share no node (a study of heat and stress has no other bond), so each is judged by its own faces and
    bodies: no heat goes in or out, and every fixed, film and surroundings temperature on it is the same. Then that is the temperature everywhere in it.
    """
    if not study.thermal or study.thermal_options.transient or study.temperature_from is not None or study.environment is not None:
        return None
    part = joined_parts(mesh)
    held: dict[int, set[float]] = {}
    for condition in study.thermal:
        if isinstance(condition, FixedTemperature):
            at = float(condition.temperature)
        elif isinstance(condition, (Convection, Radiation)):
            at = float(condition.ambient_temperature)
        elif isinstance(condition, HeatFluxLoad) and condition.flux == 0.0 or isinstance(condition, (HeatFlow, InternalHeat)) and condition.power == 0.0:
            continue
        else:
            at = float("nan")
        if hasattr(condition, "faces"):
            nodes = mesh.face_nodes(list(condition.faces.ids))
        else:
            by = condition.bodies
            nodes = mesh.tets[mesh.body_tets([int(b) for b in (mesh.body_ids() if by.by == "all" else by.ids)])].ravel()
        for one in np.unique(part[nodes]):
            held.setdefault(int(one), set()).add(at)
    value = np.full(int(part.max()) + 1, np.nan)
    for one, found in held.items():
        if len(found) == 1:
            value[one] = next(iter(found))
    return value[part]


def _thermal_strain(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep) -> np.ndarray | None:
    """alpha dT at the nodes of every element, (n_tets, 10); None or NaN where the temperatures are not known to the last digit.

    They come from the study, from what was passed to the solver (``CHANGE_RANGE``), or from the memory of the in-house solver. A temperature
    that was read back from a file is not used: it is rounded, and a small real gradient reads as an even temperature.
    """
    from fea.fem.loads import temperature_change_field, uniform_temperature_change
    from fea.studies.inhouse import INTEGRATION_POINTS

    uniform, nodal = uniform_temperature_change(mesh, study), None
    change = np.zeros((mesh.n_tets, 10))
    if any(isinstance(load, TemperatureFromResult) for load in study.loads):
        ranges = step.meta.get(CHANGE_RANGE)
        for body in mesh.body_ids():
            low, high = ranges[str(int(body))] if isinstance(ranges, Mapping) else (0.0, float("nan"))
            change[mesh.tet_body == body] += low if high - low <= FIT * max(abs(low), abs(high)) else float("nan")
    else:
        nodal = temperature_change_field(mesh, study)
    if study.type == StudyType.THERMAL_STRESS:
        found = step.node_fields.get("temperature")
        ours = INTEGRATION_POINTS in step.meta
        # the in-house solver can be handed the temperatures, and the heat conditions then have no part; CalculiX always solves for them
        solved = not ours or "reaction_heat" in step.node_fields
        even = _even_temperatures(mesh, study) if solved else None
        if ours and found is not None and np.asarray(found).dtype == np.float64 and (even is None or not np.isfinite(even[mesh.tets]).all()):
            even = np.asarray(found)
        if even is None:
            return None
        change += (even - study.reference_temperature)[mesh.tets]
    change += 0.0 if uniform is None else uniform[:, None]
    change += 0.0 if nodal is None else nodal[mesh.tets]
    alpha = np.array([materials[int(b)].thermal_expansion or 0.0 for b in mesh.body_ids()])
    return change * alpha[np.searchsorted(mesh.body_ids(), mesh.tet_body)][:, None]


def _on_flat_triangles(x: np.ndarray, corners: np.ndarray, middles: np.ndarray, tolerance: float) -> np.ndarray:
    """(n,) whether each point ``x`` lies on one of the triangles (``corners`` (m, 3, 3), ``middles`` (m, 3, 3) of their sides), to ``tolerance`` in m.
    Only triangles with straight sides count. The nearest few by their centres are looked at, so a yes is sure and a no is not."""
    from scipy.spatial import cKDTree

    flat = np.linalg.norm(middles - 0.5 * (corners + corners[:, [1, 2, 0]]), axis=2).max(axis=1) <= tolerance
    corners, out = corners[flat], np.zeros(len(x), dtype=bool)
    if not len(corners):
        return out
    a, u, v = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normal = np.cross(u, v)
    size = np.einsum("mi,mi->m", normal, normal)
    near = np.atleast_2d(cKDTree(corners.mean(axis=1)).query(x, k=min(32, len(corners)))[1].reshape(len(x), -1))
    for t in near.T:
        r = x - a[t]
        off = np.abs(np.einsum("ni,ni->n", r, normal[t])) / np.sqrt(size[t])
        second = np.einsum("ni,ni->n", np.cross(r, v[t]), normal[t]) / size[t]
        third = np.einsum("ni,ni->n", np.cross(u[t], r), normal[t]) / size[t]
        out |= (off <= tolerance) & (np.minimum(np.minimum(second, third), 1.0 - second - third) >= -1e-9)
    return out


def _nearest_on(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """(n, 3) the point nearest to each ``x`` on the curved triangles ``tris`` (m, 6, 3), of the 16 whose centres are nearest."""
    from scipy.spatial import cKDTree

    near = cKDTree(tris[:, :3].mean(axis=1)).query(x, k=min(16, len(tris)))[1].reshape(len(x), -1)
    ways = [(np.full(3, 1.0 / 3.0), np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]))]  # inside the triangle, and along each of its sides
    ways += [(np.array(start), np.array([way])) for start, way in (((0.5, 0.5, 0), (-1.0, 1, 0)), ((0, 0.5, 0.5), (0, -1.0, 1)), ((0.5, 0, 0.5), (1.0, 0, -1)))]
    best, out = np.full(len(x), np.inf), x.copy()
    for t in near.T:
        p = tris[t]
        for start, way in ways:
            w = np.tile(start, (len(x), 1))
            for _ in range(12):  # Gauss and Newton, kept inside
                slope = np.stack([4.0 * w[:, [i]] * p[:, i] - p[:, i] + 4.0 * (w[:, [j]] * p[:, 3 + i] + w[:, [k]] * p[:, 3 + k])
                                  for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))], axis=1)
                step = np.einsum("nik,ni->nk", np.linalg.pinv(np.einsum("ka,nai->nik", way, slope)).transpose(0, 2, 1), x - _on_curved(p, w))
                w = np.maximum(w + step @ way, 0.0)
                w /= w.sum(axis=1, keepdims=True)
            at = _on_curved(p, w)
            off = np.linalg.norm(at - x, axis=1)
            out, best = np.where((off < best)[:, None], at, out), np.minimum(off, best)
    return out


def _on_curved(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(n, 3) the points of the curved triangles ``p`` (n, 6, 3) with the corner weights ``w`` (n, 3)."""
    shape = np.column_stack([w * (2.0 * w - 1.0), 4.0 * w * w[:, [1, 2, 0]]])
    return np.einsum("na,nai->ni", shape, p)


def _bond_sides(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]) -> list[tuple[np.ndarray, np.ndarray]]:
    """For every bonded contact between separate meshes: the nodes of the dependent side, and the triangles of the other one as rows of ``mesh.tris``."""
    from fea.ccx.contact import plan_contacts

    out = []
    if all(share_nodes(mesh, c) for c in study.contacts):
        return out
    for contact, plan in zip(study.contacts, plan_contacts(study, mesh, dict(materials)), strict=True):
        if plan.method != "shared_nodes":
            one, other = (contact.faces_a, contact.faces_b) if plan.dependent == "a" else (contact.faces_b, contact.faces_a)
            out.append((mesh.face_nodes(list(one.ids)), mesh.face_tris(list(other.ids))))
    return out


def _bonds_close(mesh: Mesh, sides: list[tuple[np.ndarray, np.ndarray]], tolerance: float) -> bool:
    """Does each node of the dependent side lie on the other one, to ``tolerance`` in m: at a node of it, or on one of its flat triangles?

    A bond made as tied contact strains nothing then. Over a gap it does: its springs start with the gap as an overlap and pull it shut. That is what
    ``fea.ccx.solve`` runs by itself when a ``*TIE`` moved nodes off the mesh: 1e-6 m between two steel rings of 20 mm makes 3.3 MPa.
    """
    from scipy.spatial import cKDTree

    for nodes, other in sides:
        x, there = mesh.nodes[nodes], mesh.nodes[np.unique(mesh.tris[other])]
        apart = cKDTree(there).query(x)[0] > tolerance
        if apart.any():
            tris = mesh.nodes[mesh.tris[other]]
            if not _on_flat_triangles(x[apart], tris[:, :3], tris[:, 3:], tolerance).all():
                return False
    return True


def share_nodes(mesh: Mesh, contact: Contact) -> bool:
    """Whether the two sides of a contact are one mesh there: the smaller side has all its nodes in common with the other."""
    a, b = mesh.face_nodes(list(contact.faces_a.ids)), mesh.face_nodes(list(contact.faces_b.ids))
    return int(np.intersect1d(a, b, assume_unique=True).size) == min(a.size, b.size)


def _bonded_parts(mesh: Mesh, study: StudySpec) -> np.ndarray:
    """(n_nodes,) ``joined_parts`` with those that a contact of the study holds together as one."""
    part = joined_parts(mesh)
    for contact in study.contacts:
        joined = np.unique(part[mesh.face_nodes([*contact.faces_a.ids, *contact.faces_b.ids])])
        part[np.isin(part, joined)] = joined[0]
    return part


def free_of_stress(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep) -> bool:
    """Is the true stress of the study zero in every part? True only where that is shown; False also means "not known".

    Shown: no force, pressure, moment or gravity acts, and for every part there is a rigid motion that, with the free expansion of the part,
    meets every support. The expansion is ``c r + (g . r) r - g |r|^2 / 2`` for a thermal strain ``c + g . r`` (the same in every direction,
    linear in space, the same function in all materials of the part). Glued parts have to share one motion. A part under equal pressure from all
    sides is not free of stress; only its von Mises stress is zero. Where nothing in the study acts, the result has to be zero exactly.

    What a bond between separate meshes does depends on how CalculiX made it. A ``*TIE`` (``BONDS_TIED``) moves the nodes of the dependent side onto the
    other face before the solve and then makes the displacements equal there; a node too far from that face, or beyond its edge, stays untied and
    free. Neither strains a part that grows evenly, whatever the gap and the meshes. Only the supports have to fit the node where it was moved to as
    well. Tied contact strains nothing only where the two sides lie on each other (``_bonds_close``), and a shape that is not a stretching alone
    (``g`` above) is kept by either only there.
    """
    from fea.ccx.frd import COORD_ATOL_REL, COORD_RTOL
    from fea.fem.constraints import build_constraints

    if study.type not in AT_REST or study.rigid_walls or study.general_contact is not None or any(c.kind != "bonded" for c in study.contacts):
        return False
    if acts_from_extra(study):
        return False
    if any(not isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for load in study.loads):
        return False
    if study.type == StudyType.QUASI_STATIC and len({getattr(x, "amplitude", None) for x in (*study.loads, *study.supports)}) > 1:
        return False  # the loads and supports need not be at full size together; the static types take every one in full
    try:
        strain = _thermal_strain(mesh, study, materials, step)
        rows = build_constraints(mesh, study, require_restraint=False).rows
        if strain is None or not np.isfinite(strain).all() or rows is None:
            return False
        size = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
        rounding = 8.0 * np.finfo(np.float64).eps * float(np.abs(mesh.nodes).max())
        sides = _bond_sides(mesh, study, materials)
        close = _bonds_close(mesh, sides, FIT * float(np.abs(strain).max()) * size + rounding)
    except FeaError:
        return False
    if not close and not step.meta.get(BONDS_TIED):
        return False
    if not strain.any() and not np.any(rows.value):
        return not np.any(step.node_fields.get("stress", 0.0))  # a stress that is there came from something the study does not hold
    large = study.type in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC) and study.nonlinear.large_deformation
    node, normals, values = rows.node, rows.direction, rows.value
    at_node = mesh.nodes[node]
    for tied, other in ([] if close else sides):  # the supported nodes that the tie moved, once more, where they are then
        again = np.flatnonzero(np.isin(rows.node, tied))
        if len(again):
            there = _nearest_on(at_node[again], mesh.nodes[mesh.tris[other]])
            reach = 4.0 * (COORD_RTOL * float(np.abs(mesh.nodes).max()) + COORD_ATOL_REL * size)  # farther off, the result would not fit the mesh
            near = np.linalg.norm(there - at_node[again], axis=1) <= reach
            node, normals, values = np.r_[node, rows.node[again[near]]], np.vstack([normals, rows.direction[again[near]]]), np.r_[values, rows.value[again[near]]]
            at_node = np.vstack([at_node, there[near]])
    part = _bonded_parts(mesh, study)
    of_tet = part[mesh.tets[:, 0]]
    straight = None
    for one in np.unique(of_tet):
        own = of_tet == one
        tets, e = mesh.tets[own], strain[own]
        x = mesh.nodes[tets]
        lo, hi = x.min(axis=(0, 1)), x.max(axis=(0, 1))
        centre, size = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
        largest = float(np.abs(e).max())
        c, g = float(e.flat[0]), np.zeros(3)
        if float(np.abs(e - c).max()) > FIT * largest:
            r = (x - centre).reshape(-1, 3) / size
            fit = np.linalg.lstsq(np.column_stack([np.ones(len(r)), r]), e.ravel(), rcond=None)[0]
            if large or not close or float(np.abs(np.column_stack([np.ones(len(r)), r]) @ fit - e.ravel()).max()) > FIT * largest:
                return False
            if straight is None:
                middle = mesh.nodes[mesh.tets[:, TET_EDGES]].mean(axis=2) if np.shape(TET_EDGES) == (6, 2) else None
                straight = middle is not None and float(np.abs(mesh.nodes[mesh.tets[:, 4:]] - middle).max()) <= 1e-9 * size
            if not straight:
                return False  # a curved element cannot take the quadratic shape exactly
            c, g = float(fit[0]), fit[1:] / size
        at = part[node] == one
        if not at.any():
            continue
        r, normal, value = at_node[at] - centre, normals[at], values[at]
        along = r @ g
        grown = (c + along)[:, None] * r - 0.5 * np.outer((r * r).sum(axis=1), g)
        left = value - (normal * grown).sum(axis=1)
        turn = np.zeros((len(r), 0)) if large else np.cross(r / size, normal)
        columns = np.column_stack([normal, turn])
        left = left - columns @ np.linalg.lstsq(columns, left, rcond=None)[0]
        if float(np.abs(left).max()) > FIT * largest * size + MOVED_FIT * float(np.abs(value).max()):
            return False
    return True


def heat_stress(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep, own: np.ndarray) -> float:
    """The largest E alpha dT (Pa) of the elements ``own``: the size of the stresses that cancel in them where a heated part grows freely."""
    from fea.fem.loads import temperature_change_field, uniform_temperature_change

    change, nodal, body = np.zeros(len(own)), None, mesh.tet_body[own]
    try:
        uniform = uniform_temperature_change(mesh, study)
        if any(isinstance(load, TemperatureFromResult) for load in study.loads):
            ranges = step.meta.get(CHANGE_RANGE)
            change += [float(np.abs(ranges[str(int(b))]).max()) if isinstance(ranges, Mapping) else 0.0 for b in body]
        else:
            nodal = temperature_change_field(mesh, study)
    except FeaError:
        return 0.0
    change += 0.0 if uniform is None else np.abs(uniform[own])
    change += 0.0 if nodal is None else np.abs(nodal[mesh.tets[own]]).max(axis=1)
    if study.type == StudyType.THERMAL_STRESS and step.node_fields.get("temperature") is not None:
        change += np.abs(np.asarray(step.node_fields["temperature"], dtype=np.float64)[mesh.tets[own]] - study.reference_temperature).max(axis=1)
    return float((change * [materials[int(b)].youngs_modulus * abs(materials[int(b)].thermal_expansion or 0.0) for b in body]).max())


def _nodal_forces(mesh: Mesh, stress_ip: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, float]:
    """Forces (n_nodes, 3) in N that the stress of the elements ``own`` puts on the nodes, and the sum of squares before they are added up."""
    from fea.fem.elemgeom import tet_geometry
    from fea.fem.shape import tet_rule

    points, weights = tet_rule(stress_ip.shape[1])

    def block(start: int) -> tuple[np.ndarray, np.ndarray]:
        rows = own[start:start + BLOCK]
        grad, wdet, _ = tet_geometry(mesh.nodes, mesh.tets[rows], points, weights)
        s = np.asarray(stress_ip[rows], dtype=np.float64)[..., [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(len(rows), len(weights), 3, 3)
        return rows, np.einsum("eq,eqaj,eqij->eai", wdet, grad, s, optimize=True)

    total, squares = np.zeros((mesh.n_nodes, 3)), 0.0
    with ThreadPoolExecutor(THREADS) as pool:
        for rows, force in pool.map(block, range(0, len(own), BLOCK)):
            at = mesh.tets[rows].ravel()
            for k in range(3):
                total[:, k] += np.bincount(at, force[..., k].ravel(), minlength=mesh.n_nodes)
            squares += float((force**2).sum())
    return total, squares


def _carried(held: np.ndarray) -> list[np.ndarray]:
    """For each side of a slab: (n, n) matrices of 0 and 1, which slabs j hand a force on through slab i on its way to the nearest slab that holds
    it (``held``, (n,)). Without any such slab the force goes through all of them."""
    n = len(held)
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    if not held.any():
        return [(j >= i).astype(float)]
    at = np.flatnonzero(held)
    to = at[np.abs(j.T - at[None, :]).argmin(axis=1)][None, :]
    return [((j >= i) & (i >= to)).astype(float), ((j <= i) & (i <= to)).astype(float)]


def _section_stress(mesh: Mesh, own: np.ndarray, left: np.ndarray, held: np.ndarray) -> float:
    """The largest stress (Pa) that nodal forces ``left`` (n_nodes, 3) make as the section forces of the part, by the formulas for a bar.

    The part is cut into slabs across each of its three main directions. A force goes to the nearest slab with a support in its direction (``held``,
    (n_nodes, 3), 1 where a support acts), and the sections on the way carry it: the resultant over the area, and the moment over the section
    modulus, as for a rectangle of the same area and second moments. Small forces that hardly show beside those of the elements bend a rod or an
    open thin wall a lot, and this is what shows it.
    """
    tets = mesh.tets[own]
    at = np.unique(tets)
    r, q = mesh.nodes[at], left[at]
    middle = r.mean(axis=0)
    r, x = r - middle, mesh.nodes[tets[:, :4]] - middle
    volume = np.abs(np.einsum("ei,ei->e", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0
    centre, corner_sum = x.mean(axis=1), x.sum(axis=1)
    second = np.einsum("eni,enj->eij", x, x) + corner_sum[:, :, None] * corner_sum[:, None, :]  # times volume / 20: the integral of r r^T
    worst = 0.0
    for direction in np.linalg.eigh(np.cov(r.T))[1].T:
        along, of_tet = r @ direction, x @ direction
        low, length = float(along.min()), float(np.ptp(along))
        n = int(np.clip(length / float(np.ptp(of_tet, axis=1).mean()), 1, SLABS))
        height = length / n
        slab = np.clip(((of_tet.mean(axis=1) - low) / height).astype(np.int64), 0, n - 1)
        node_slab = np.clip(((along - low) / height).astype(np.int64), 0, n - 1)
        sides = [[np.zeros((n, 3)), np.zeros((n, 3))] for _ in range(2)]
        for k in range(3):  # each component has its own supports
            alone = np.zeros_like(q)
            alone[:, k] = q[:, k]
            both = [np.stack([np.bincount(node_slab, v[:, c], n) for c in range(3)], axis=1) for v in (alone, np.cross(r, alone))]
            holds = np.bincount(node_slab, held[at, k], n) > 0
            for side, through in zip(sides, _carried(holds), strict=False):
                for total, values in zip(side, both, strict=True):
                    total += through @ values
        size = np.bincount(slab, volume, n)
        first = np.stack([np.bincount(slab, volume * centre[:, i], n) for i in range(3)], axis=1)
        inertia = np.stack([np.bincount(slab, volume * second[:, i, j], n) for i in range(3) for j in range(3)], axis=1).reshape(n, 3, 3) / 20.0
        across = np.linalg.svd(np.eye(3) - np.outer(direction, direction))[0][:, :2]
        for i in np.flatnonzero(size > 0.0):
            area, centroid = size[i] / height, first[i] / size[i]
            spread, axes = np.linalg.eigh(across.T @ (inertia[i] / height - np.outer(centroid, centroid) * area) @ across)
            spread = np.maximum(spread, 1e-12 * area**2)
            axes = across @ axes
            per_moment = np.sqrt(3.0 * spread / area) / spread  # outer fibre over second moment
            for force, moment in sides:
                about = moment[i] - np.cross(centroid, force[i])
                bending = abs(float(about @ axes[:, 1])) * per_moment[0] + abs(float(about @ axes[:, 0])) * per_moment[1]
                worst = max(worst, float(np.linalg.norm(force[i]) / area + bending + abs(float(about @ direction)) * per_moment.max()))
    return worst


def free_imbalance(mesh: Mesh, stress_ip: np.ndarray, loads: np.ndarray, free: Any, about: np.ndarray) -> np.ndarray:
    """What the solve left out of balance where nothing holds the part: the resultant [Fx, Fy, Fz, Mx, My, Mz] about ``about``, in N and N m.

    The forces that a stress puts on the nodes of an element add up to nothing, so loads, reactions and this resultant together are zero, to
    rounding: whatever is missing beyond that is an error of the loads or of the reactions. The reactions are not looked at. ``loads`` (n_nodes, 3) are
    the mechanical loads in N, ``free`` the matrix (n_dof, n_free) of the free directions (``fea.fem.constraints.Constraints.T``).
    """
    out = (_nodal_forces(mesh, stress_ip, np.arange(mesh.n_tets))[0] - loads).ravel()
    left = np.asarray(free @ (free.T @ out)).reshape(-1, 3)
    return np.concatenate([left.sum(axis=0), np.cross(mesh.nodes - about, left).sum(axis=0)])


def solve_error(mesh: Mesh, stress: np.ndarray, stress_ip: np.ndarray, node: int, peak: float, loads: np.ndarray, reaction: np.ndarray | None,
                *, heated: bool) -> float:
    """The relative error of the largest von Mises stress that the solve and the arithmetic left, estimated from the forces out of balance.

    ``node`` and ``peak`` (Pa) are the largest von Mises stress, ``loads`` and ``reaction`` (n_nodes, 3) the forces on the nodes in N. Only the part
    that holds the node counts: another one beside it has an error of its own. ``SHARE_FACTOR`` times the larger of two shares:

    * the forces out of balance over the forces of the single elements before they cancel, times the largest stress component over the peak: the
      error is one of the whole stress, and a von Mises stress beside a large pressure has a larger share of it;
    * the forces out of balance over the sum of loads and reactions, where no temperature acts: all stress then comes from those;

    plus ``SECTION_FACTOR`` times the stress those forces make as section forces (``_section_stress``), over the peak.
    """
    part = joined_parts(mesh)
    own = np.flatnonzero(part[mesh.tets[:, 0]] == part[node])
    at = np.unique(mesh.tets[own])
    force, squares = _nodal_forces(mesh, stress_ip, own)
    out = np.zeros((mesh.n_nodes, 3))
    out[at] = force[at] - loads[at] - (0.0 if reaction is None else reaction[at])
    left = float(np.linalg.norm(out))
    if left == 0.0 or not peak > 0.0:
        return 0.0
    share = left / squares**0.5 * float(np.abs(stress[at]).max()) / peak if squares > 0.0 else float("inf")
    if not heated:
        carried = float(np.linalg.norm(loads[at], axis=1).sum()) + (0.0 if reaction is None else float(np.linalg.norm(reaction[at], axis=1).sum()))
        share = max(share, left / carried if carried > 0.0 else float("inf"))
    held = np.zeros((mesh.n_nodes, 3)) if reaction is None else (reaction != 0.0).astype(float)
    return SHARE_FACTOR * share + SECTION_FACTOR * _section_stress(mesh, own, out, held) / peak
