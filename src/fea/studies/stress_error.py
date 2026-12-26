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

import numpy as np

from fea.core.errors import FeaError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.results import ResultStep
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
)

__all__ = ["CHANGE_RANGE", "free_of_stress", "joined_parts", "solve_error"]

#: Entry of ``ResultStep.meta`` of an in-house static step: lowest and highest temperature change (K) of the loads that are fields. The
#: temperatures of another result are not in the study, so the card cannot look them up.
CHANGE_RANGE = "temperature_change_range"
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
#: below 0.2, no error above 0.002 was more than 0.8 times the estimate. The share alone was up to 6,500 times too small, in slender rods; the section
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


def _thermal_strain(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep) -> np.ndarray | None:
    """alpha dT at the nodes of every element, (n_tets, 10); None where the result does not say what the temperatures were."""
    from fea.fem.loads import temperature_change_field, uniform_temperature_change

    from_result = any(isinstance(load, TemperatureFromResult) for load in study.loads)
    change = np.zeros((mesh.n_tets, 10))
    if from_result and CHANGE_RANGE in step.meta:
        low, high = step.meta[CHANGE_RANGE]
        if not high - low <= FIT * max(abs(low), abs(high)):
            return None
        change += low
        uniform = uniform_temperature_change(mesh, study)
        change += 0.0 if uniform is None else uniform[:, None]
    elif from_result or study.type == StudyType.THERMAL_STRESS:
        found = step.node_fields.get("temperature")
        if found is None:
            return None
        change += (np.asarray(found, dtype=np.float64) - study.reference_temperature)[mesh.tets]
        uniform = None if from_result else uniform_temperature_change(mesh, study)  # the field of a step with such a load holds every load
        nodal = None if from_result else temperature_change_field(mesh, study)
        change += 0.0 if uniform is None else uniform[:, None]
        change += 0.0 if nodal is None else nodal[mesh.tets]
    else:
        uniform, nodal = uniform_temperature_change(mesh, study), temperature_change_field(mesh, study)
        change += 0.0 if uniform is None else uniform[:, None]
        change += 0.0 if nodal is None else nodal[mesh.tets]
    alpha = np.array([materials[int(b)].thermal_expansion or 0.0 for b in mesh.body_ids()])
    return change * alpha[np.searchsorted(mesh.body_ids(), mesh.tet_body)][:, None]


def free_of_stress(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep) -> bool:
    """Is the true stress of the study zero in every part? True only where that is shown; False also means "not known".

    Shown: no force, pressure, moment or gravity acts, and for every part there is a rigid motion that, with the free expansion of the part,
    meets every support. The expansion is ``c r + (g . r) r - g |r|^2 / 2`` for a thermal strain ``c + g . r`` (the same in every direction,
    linear in space, the same function in all materials of the part). Glued parts have to share one motion. A part under equal pressure from all
    sides is not free of stress; only its von Mises stress is zero. Where nothing in the study acts, the result has to be zero exactly.
    """
    from fea.fem.constraints import build_constraints

    if study.type not in AT_REST or study.rigid_walls or study.general_contact is not None or any(c.kind != "bonded" for c in study.contacts):
        return False
    if any(not isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for load in study.loads):
        return False
    if len({getattr(x, "amplitude", None) for x in (*study.loads, *study.supports)}) > 1:
        return False  # the loads and supports need not be at full size together
    try:
        strain = _thermal_strain(mesh, study, materials, step)
        rows = build_constraints(mesh, study, require_restraint=False).rows
    except FeaError:
        return False
    if strain is None or not np.isfinite(strain).all() or rows is None:
        return False
    if not strain.any() and not np.any(rows.value):
        return not np.any(step.node_fields.get("stress", 0.0))  # a stress that is there came from something the study does not hold
    large = study.type in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC) and study.nonlinear.large_deformation
    part = np.zeros(mesh.n_nodes, dtype=np.int64) if study.contacts else joined_parts(mesh)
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
            if large or float(np.abs(np.column_stack([np.ones(len(r)), r]) @ fit - e.ravel()).max()) > FIT * largest:
                return False
            if straight is None:
                middle = mesh.nodes[mesh.tets[:, TET_EDGES]].mean(axis=2) if np.shape(TET_EDGES) == (6, 2) else None
                straight = middle is not None and float(np.abs(mesh.nodes[mesh.tets[:, 4:]] - middle).max()) <= 1e-9 * size
            if not straight:
                return False  # a curved element cannot take the quadratic shape exactly
            c, g = float(fit[0]), fit[1:] / size
        at = part[rows.node] == one
        if not at.any():
            continue
        r, normal, value = mesh.nodes[rows.node[at]] - centre, rows.direction[at], rows.value[at]
        along = r @ g
        grown = (c + along)[:, None] * r - 0.5 * np.outer((r * r).sum(axis=1), g)
        left = value - (normal * grown).sum(axis=1)
        turn = np.zeros((len(r), 0)) if large else np.cross(r / size, normal)
        columns = np.column_stack([normal, turn])
        left = left - columns @ np.linalg.lstsq(columns, left, rcond=None)[0]
        if float(np.abs(left).max()) > FIT * largest * size + MOVED_FIT * float(np.abs(value).max()):
            return False
    return True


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
