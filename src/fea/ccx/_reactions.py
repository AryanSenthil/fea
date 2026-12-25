"""Reactions in the results contract from what CalculiX reports at the nodes.

CalculiX's ``RF`` (the ``FORC`` block of the .frd file) is the internal nodal force ``K u``: at a supported
degree of freedom that is the reaction plus any load applied there, at a free one it is the applied load.
Its ``RFL`` is the same thing for heat: the conducted nodal heat flow ``K_T T``, which is the heat a fixed
temperature puts in plus the flux, film, radiation and internal heat applied at that node (measured on 2.24:
at free nodes ``RFL`` equals the applied nodal heat to print precision).

The contract wants the force the supports put on the body, zero away from supports, and the heat the fixed
temperatures put in, zero away from them. So the applied nodal loads are subtracted on the constrained
directions and everything else is dropped. The constrained directions are found the way ``fea.ccx.bc``
writes them into the deck: single components for fixed, prescribed and axis-aligned frictionless faces, the
averaged nodal normal for any other frictionless face.

A bonded contact written as ``*TIE`` puts forces of its own into ``RF``: a dependent node pulls on the nodes of the
other side it follows. Where a support holds one of those nodes, part of what it carries comes in through the tie
and is not in the node's own ``RF``. ``tie_reaction`` hands the tie forces over with the weights of CalculiX's own
equations, which it recovers from the displacements of the run (``TiePoints``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from fea.ccx.bc import AXIS_ALIGNED_TOL, _reduce, body_ids, face_ids, face_node_normals
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Convection,
    Displacement,
    EdgeDisplacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MomentLoad,
    PressureLoad,
    Radiation,
    StudySpec,
)
from fea.fem.constraints import support_edge_nodes
from fea.fem.shape import tri6_grad, tri6_shape
from fea.fem.ties import _candidate_pairs

#: Constraint directions at a node are independent when their eigenvalue exceeds this fraction of the largest.
RANK_TOL = 1e-6
#: A component of a node carries a reaction when its row of the projector has an entry above this.
MASK_TOL = 1e-12
#: Points of the rule CalculiX integrates the heat capacity of a C3D10 with (tests/fem/test_thermal_amplitudes.py).
CCX_CAPACITY_RULE_POINTS = 4
#: Degree of the rules CalculiX integrates a pressure on a 6-node face (3 points) and a body force in a C3D10
#: (4 points) with. The copies subtracted at held nodes must split a load between the nodes the same way. On
#: flat faces and straight elements every rule of this degree or better gives the same nodal forces; on
#: curved ones a better rule gives the same total and other nodal values. Measured on a Gmsh quarter cylinder
#: with the default rules of ``fea.fem.loads`` (degree 8 and 5): the reaction of the symmetry faces under a
#: bore pressure was 3.1e-6 of the load off, that of a fixed curved face under gravity 1.2e-6.
CCX_FACE_RULE_DEGREE = 2
CCX_BODY_RULE_DEGREE = 2
#: How far beside a facet, and how far from an edge inside it, a tied node may lie for CalculiX to put it on the edge, as a
#: share of the radius of the facet. CalculiX's own in-face tolerance was 0.36 % to 0.45 % of an edge on the meshes it was
#: read from (tests/ccx/test_tie_parity_ccx.py) and follows no rule known here, so the edge is only offered in this wider
#: band; the displacements of the run decide.
TIE_EDGE_BAND = 0.02
#: How far from the other side a node may be and still be looked at, as a share of the radius of a facet, when the study
#: gives no position tolerance.
TIE_REACH = 0.1
#: Two sides look at each other at a node when the cosine of the angle between their normals is below this (-1: face to face).
TIE_FACING = -0.1
#: A point of a facet explains where a tied node went when the two displacements agree to this many units of the last
#: printed digit of the largest displacement.
TIE_FIT_DIGITS = 100.0
#: Newton steps to the point of a facet nearest to a node; a flat facet with straight edges needs one.
TIE_PROJECTION_STEPS = 12
#: Share of the tie forces below which a node pulls on nothing: such a node was left out of the tie or carries round-off.
TIE_FORCE_NOISE = 1e-9


@dataclass(eq=False)
class SupportMap:
    """Where the supports of a study can carry a reaction."""

    nodes: np.ndarray  # (k,) sorted nodes with at least one constrained direction
    projector: np.ndarray  # (k, 3, 3) orthogonal projector onto each node's constrained directions
    mask: np.ndarray  # (n_nodes, 3) bool: components that can hold a reaction (for ``to_result_steps``)
    oblique_nodes: np.ndarray  # (m,) nodes held along a direction that is not a global axis
    taken: np.ndarray  # (n_nodes, 3) bool: components the support cards use up, which CalculiX leaves out of a ``*TIE``

    @property
    def empty(self) -> bool:
        return self.nodes.size == 0


def support_map(mesh: Mesh, supports: Sequence) -> SupportMap:
    """Constrained directions of every supported node, as ``fea.ccx.bc.support_cards`` writes them."""
    n = mesh.n_nodes
    axis = np.zeros((n, 3), dtype=bool)
    oblique_nodes: list[np.ndarray] = []
    oblique_normals: list[np.ndarray] = []
    for support in supports:
        if isinstance(support, Fixed):
            axis[mesh.face_nodes(face_ids(support.faces))] = True
        elif isinstance(support, Displacement):
            held = [k for k, v in enumerate((support.ux, support.uy, support.uz)) if v is not None]
            if held:
                nodes = mesh.face_nodes(face_ids(support.faces))
                axis[np.ix_(nodes, held)] = True
        elif isinstance(support, EdgeDisplacement):
            held = [k for k, v in enumerate((support.ux, support.uy, support.uz)) if v is not None]
            axis[np.ix_(support_edge_nodes(mesh, support, "an edge support"), held)] = True
        elif isinstance(support, Frictionless):
            for f in face_ids(support.faces):
                nodes, normals = face_node_normals(mesh, f)
                k = int(np.argmax(np.abs(normals).sum(axis=0)))
                if np.abs(np.delete(normals, k, axis=1)).max() <= AXIS_ALIGNED_TOL:
                    axis[nodes, k] = True
                else:
                    oblique_nodes.append(nodes)
                    oblique_normals.append(normals)
    mask = axis.copy()
    taken = axis.copy()
    nodes = np.flatnonzero(axis.any(axis=1))
    projector = np.zeros((nodes.size, 3, 3))
    idx = np.arange(3)
    projector[:, idx, idx] = axis[nodes]
    general = np.zeros(0, dtype=np.int64)
    if oblique_nodes:
        on, onrm = np.concatenate(oblique_nodes), np.concatenate(oblique_normals)
        general, inverse = np.unique(on, return_inverse=True)
        M = np.zeros((general.size, 3, 3))
        M[:, idx, idx] = axis[general]
        np.add.at(M, inverse, onrm[:, :, None] * onrm[:, None, :])
        w, v = np.linalg.eigh(M)
        keep = w > RANK_TOL * w[:, -1:]
        P = np.einsum("kij,kj,klj->kil", v, keep.astype(np.float64), v)
        mask[general] = np.abs(P).max(axis=2) > MASK_TOL
        order = np.argsort(inverse, kind="stable")  # the normals of one node together, in the order of the supports
        for node, rows in zip(general.tolist(), np.split(onrm[order], np.cumsum(np.bincount(inverse))[:-1]), strict=True):
            # the dependent term of each equation, as ``fea.ccx.bc`` picks it
            taken[node, [pivot for pivot, _ in _reduce(np.where(axis[node], 0.0, rows))]] = True
        nodes = np.union1d(nodes, general)
        projector = np.zeros((nodes.size, 3, 3))
        projector[:, idx, idx] = axis[nodes]
        projector[np.searchsorted(nodes, general)] = P
    return SupportMap(nodes=nodes, projector=projector, mask=mask, oblique_nodes=general, taken=taken)


def applied_force_parts(
    mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]
) -> list[tuple[object, np.ndarray]]:
    """Each mechanical load of the study with its full nodal forces (n_nodes, 3) in N.

    Forces, moments, pressures and gravity. A temperature change is left out: its effect is inside CalculiX's
    internal force already. A force is split between the nodes the way ``fea.ccx.bc`` writes it into the
    deck; a pressure and gravity are split the way CalculiX integrates them (``CCX_FACE_RULE_DEGREE``,
    ``CCX_BODY_RULE_DEGREE``).
    """
    from fea.fem.loads import force_vector, gravity_vector, moment_vector, pressure_vector

    parts: list[tuple[object, np.ndarray]] = []
    for load in study.loads:
        if isinstance(load, ForceLoad):
            vector = force_vector(mesh, face_ids(load.faces), load.vector)
        elif isinstance(load, MomentLoad):
            vector = moment_vector(mesh, face_ids(load.faces), load.vector)
        elif isinstance(load, PressureLoad):
            vector = pressure_vector(mesh, face_ids(load.faces), load.magnitude, degree=CCX_FACE_RULE_DEGREE)
        elif isinstance(load, Gravity):
            vector = gravity_vector(mesh, materials, load.acceleration, degree=CCX_BODY_RULE_DEGREE)
        else:
            continue
        parts.append((load, vector.reshape(-1, 3)))
    return parts


def deformed_pressure(mesh: Mesh, load: PressureLoad, displacement: np.ndarray) -> np.ndarray:
    """Nodal forces (n_nodes, 3) of a pressure acting on the displaced faces.

    With large deformation CalculiX applies a pressure to the current surface (a follower load), so its
    resultant changes with the area and the direction of the faces.
    """
    from fea.fem.loads import pressure_vector

    moved = replace(mesh, nodes=mesh.nodes + np.asarray(displacement, dtype=np.float64))
    return pressure_vector(moved, face_ids(load.faces), load.magnitude, degree=CCX_FACE_RULE_DEGREE).reshape(-1, 3)


def applied_forces(
    mesh: Mesh,
    study: StudySpec,
    materials: Mapping[int, Material],
    *,
    factor: Callable[[object], float] | None = None,
) -> np.ndarray:
    """Nodal forces (n_nodes, 3) in N of the study's mechanical loads.

    ``factor`` gives the multiplier of each load (its amplitude at a time); without it the full load is applied.
    """
    f = np.zeros((mesh.n_nodes, 3))
    for load, vector in applied_force_parts(mesh, study, materials):
        f += (1.0 if factor is None else float(factor(load))) * vector
    return f


def reaction_force(internal: np.ndarray, applied: np.ndarray, supports: SupportMap) -> np.ndarray:
    """Contract ``reaction_force`` (n_nodes, 3): internal minus applied force on the constrained directions."""
    out = np.zeros_like(np.asarray(internal, dtype=np.float64))
    if not supports.empty:
        diff = internal[supports.nodes] - applied[supports.nodes]
        out[supports.nodes] = np.einsum("kij,kj->ki", supports.projector, diff)
    return out


# ----------------------------------------------------------------------------------- forces of a tie
@dataclass(eq=False)
class TiePoints:
    """Where each dependent node of the ties may sit on the other side: one row for each candidate.

    CalculiX drops a node at right angles onto a facet, except that a node close to an edge of a facet is put on that
    edge (and one a little outside is tied all the same). Its files do not say where it did so. Both places are candidates
    here, and ``tie_reaction`` takes the one that moves with the node.
    """

    node: np.ndarray  # (c,) the dependent node
    columns: np.ndarray  # (c, 6) nodes of the facet
    weights: np.ndarray  # (c, 6) shape functions at the point
    moved: np.ndarray  # (c,) bool: put on an edge or a corner
    distance: np.ndarray  # (c,) m from the node to the point
    nodes: np.ndarray  # sorted nodes of both sides of every tie
    n_ties: int


@dataclass(frozen=True)
class TieBalance:
    """How well the recovered equations explain a result."""

    left: float  # N: what is left at nodes of the joint that no support holds and that follow nothing (0 when exact)
    unexplained: float  # N: sum of the tie forces of nodes whose displacement no candidate point explains
    n_unexplained: int
    n_moved: int  # tied nodes with a force that CalculiX put on an edge
    scale: float  # N: largest tie force or reaction at a node


def _nearest_on_facet(x: np.ndarray, corners: np.ndarray, start: np.ndarray, along: np.ndarray) -> np.ndarray:
    """Reference coordinates (n, 2) of the points of 6-node facets (n, 6, 3) nearest to ``x`` (n, 3).

    The search starts at ``start`` (n, 2) and moves only in the directions ``along`` (n, 2, k) of the reference triangle.
    """
    at = start.copy()
    for _ in range(TIE_PROJECTION_STEPS):
        off = x - np.einsum("na,nai->ni", tri6_shape(at), corners)
        slope = np.einsum("nab,nai,nbk->nik", tri6_grad(at), corners, along)
        normal = np.einsum("nik,nil->nkl", slope, slope)
        # a facet that is folded far outside itself has no slope there; this changes the way, not the point reached
        normal += 1e-14 * np.einsum("nkk->n", normal)[:, None, None] * np.eye(along.shape[2])
        step = np.einsum("nbk,nk->nb", along, np.linalg.solve(normal, np.einsum("nik,ni->nk", slope, off)[:, :, None])[:, :, 0])
        at = np.clip(at + step, -2.0, 3.0)  # a strongly curved facet far away must not run off
        if np.abs(step).max(initial=0.0) < 1e-12:
            break
    return at


@dataclass(eq=False)
class _Feet:
    """Pairs of a node and a facet it may sit on: the nearest point of the facet, continued beyond its edges."""

    pair_node: np.ndarray  # (p,) the node
    pair_facet: np.ndarray  # (p,) row of the facets
    x: np.ndarray  # (p, 3) m: the node
    facet: np.ndarray  # (p, 6, 3) m: the nodes of the facet
    size: np.ndarray  # (p,) m: radius of the facet
    at: np.ndarray  # (p, 2) reference coordinates of the point
    foot: np.ndarray  # (p, 3) m: the point
    within: np.ndarray  # (p,) bool: the point lies on the facet itself
    distance: np.ndarray  # (p,) m


def _feet(mesh: Mesh, slave: np.ndarray, tris: np.ndarray, reach: float) -> _Feet:
    """Where the nodes ``slave`` come down on the 6-node facets ``tris`` (n, 6), for all pairs closer than ``reach`` m."""
    corners = mesh.nodes[tris]
    centre = corners.mean(axis=1)
    radius = np.linalg.norm(corners - centre[:, None], axis=2).max(axis=1)
    s, f = _candidate_pairs(mesh.nodes[slave], np.zeros(slave.size), centre, radius, reach)
    # where the node lies on the plane of the corners: most pairs are far outside the facet and need no search
    flat = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2)
    at = np.einsum("nki,ni->nk", np.linalg.pinv(flat)[f], mesh.nodes[slave[s]] - corners[f, 0])
    beside = np.minimum(at.min(axis=1), 1.0 - at.sum(axis=1)) > -1.0
    s, f, at = s[beside], f[beside], at[beside]
    x, facet = mesh.nodes[slave[s]], corners[f]
    at = _nearest_on_facet(x, facet, at, np.broadcast_to(np.eye(2), (s.size, 2, 2)))
    foot = np.einsum("na,nai->ni", tri6_shape(at), facet)
    distance = np.linalg.norm(x - foot, axis=1)
    keep = distance <= reach
    return _Feet(slave[s][keep], f[keep], x[keep], facet[keep], radius[f][keep], at[keep], foot[keep],
                 np.minimum(at.min(axis=1), 1.0 - at.sum(axis=1))[keep] >= -1e-9, distance[keep])


def side_distance(mesh: Mesh, dependent: Sequence[int], other: Sequence[int], reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The nodes of the dependent faces and how far (m) each is from the point of the other faces straight across from it.

    Infinite for a node that does not lie on the other side: there is no such point, it is farther away than ``reach``, or the
    faces there do not look at each other (a side of several faces has nodes on faces that stand on the joint).
    """
    below, above = mesh.face_tris(list(dependent)), mesh.face_tris(list(other))
    nodes = mesh.face_nodes(list(dependent))
    area, normal = mesh.tri_areas_normals(below)
    mean = np.zeros((nodes.size, 3))
    np.add.at(mean, np.searchsorted(nodes, mesh.tris[below]), (area[:, None] * normal)[:, None, :])
    mean /= np.maximum(np.linalg.norm(mean, axis=1), np.finfo(np.float64).tiny)[:, None]
    feet = _feet(mesh, nodes, mesh.tris[above].astype(np.int64), reach)
    at = np.searchsorted(nodes, feet.pair_node)
    use = feet.within & (np.einsum("pi,pi->p", mean[at], mesh.tri_areas_normals(above)[1][feet.pair_facet]) < TIE_FACING)
    distance = np.full(nodes.size, np.inf)
    np.minimum.at(distance, at[use], feet.distance[use])
    return nodes, distance


def tie_points(mesh: Mesh, ties: Sequence[tuple[Sequence[int], Sequence[int]]], tolerance: float | None = None) -> TiePoints:
    """Candidate points for ``ties``, each a pair (faces of the dependent side, faces of the other side).

    ``tolerance`` is the largest ``POSITION TOLERANCE`` of the cards in m.
    """
    parts: list[tuple[np.ndarray, ...]] = []
    both: list[np.ndarray] = [np.zeros(0, dtype=np.int64)]
    for dependent, other in ties:
        slave, tris = mesh.face_nodes(list(dependent)), mesh.tris[mesh.face_tris(list(other))].astype(np.int64)
        both += [slave, tris.ravel()]
        corners = mesh.nodes[tris]
        radius = np.linalg.norm(corners - corners.mean(axis=1)[:, None], axis=2).max()
        feet = _feet(mesh, slave, tris, max(TIE_REACH * float(radius), 1.01 * (tolerance or 0.0)))
        node, f, x, facet = feet.pair_node, feet.pair_facet, feet.x, feet.facet
        found = [(feet.at, feet.within, False)]
        corner = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        for k in range(3):
            start, way = corner[k], corner[(k + 1) % 3] - corner[k]
            line = np.broadcast_to(way[:, None], (node.size, 2, 1))
            at = _nearest_on_facet(x, facet, np.broadcast_to(start + 0.5 * way, (node.size, 2)).copy(), line)
            share = np.clip((at - start) @ way / (way @ way), 0.0, 1.0)
            found += [(start + share[:, None] * way, np.ones(node.size, dtype=bool), True),
                      (np.broadcast_to(start, (node.size, 2)), np.ones(node.size, dtype=bool), True)]
        for at, use, moved in found:
            shape = tri6_shape(at)
            point = np.einsum("na,nai->ni", shape, facet)
            keep = use
            if moved:
                keep = use & (np.linalg.norm(point - feet.foot, axis=1) <= TIE_EDGE_BAND * feet.size)
            parts.append((node[keep], tris[f[keep]], shape[keep], np.full(int(keep.sum()), moved),
                          np.linalg.norm(x - point, axis=1)[keep]))
    empty = (np.zeros(0, dtype=np.int64), np.zeros((0, 6), dtype=np.int64), np.zeros((0, 6)), np.zeros(0, dtype=bool), np.zeros(0))
    joined = [np.concatenate(column) for column in zip(empty, *parts, strict=True)]
    return TiePoints(*joined, nodes=np.unique(np.concatenate(both)), n_ties=len(ties))


def _followed(points: TiePoints, tied: np.ndarray, displacement: np.ndarray, unit: float) -> tuple[np.ndarray, np.ndarray]:
    """One candidate for each dependent node, and how far (m) its displacement is from that of the node.

    ``tied`` marks the components a tie can use; the others are the supports'. ``unit`` is the last printed digit.
    """
    moves = np.einsum("ca,cai->ci", points.weights, displacement[points.columns])
    miss = np.where(tied[points.node], np.abs(displacement[points.node] - moves), 0.0).max(axis=1, initial=0.0)
    order = np.lexsort((points.distance, points.moved, np.maximum(miss, TIE_FIT_DIGITS * unit), points.node))
    first = order[np.r_[True, points.node[order][1:] != points.node[order][:-1]]] if order.size else order
    return first, miss[first]


def tie_reaction(internal: np.ndarray, applied: np.ndarray, displacement: np.ndarray, supports: SupportMap, points: TiePoints,
                 *, digits: int) -> tuple[np.ndarray, TieBalance]:
    """Contract ``reaction_force`` (n_nodes, 3) of a run with ``*TIE``, and what the recovered equations leave over.

    ``internal`` minus ``applied`` is what supports and ties put on a node together. At a dependent node it is the tie
    force, in the components no support holds; the nodes it follows take it by their weights, and what then acts at a held
    node is the reaction. ``internal`` must be known on ``points.nodes`` as well as on the supported nodes, elsewhere it is
    not read. ``digits`` is the number of digits ``displacement`` was printed with.
    """
    rest = np.zeros_like(np.asarray(internal, dtype=np.float64))
    known = np.union1d(points.nodes, supports.nodes)
    rest[known] = internal[known] - applied[known]
    unit = 10.0 ** (1 - digits) * float(np.abs(displacement).max(initial=0.0))
    chosen, miss = _followed(points, ~supports.taken, displacement, unit)
    node, columns, weights = points.node[chosen], points.columns[chosen], points.weights[chosen]
    fits = miss <= TIE_FIT_DIGITS * unit

    # a dependent node held along an oblique direction: its equation takes one component of each direction held, the tie the
    # others, so the force of the support is known from the components the tie cannot use
    slope = np.isin(supports.nodes, np.intersect1d(supports.oblique_nodes, node))
    held, back = supports.nodes[slope], np.zeros((int(slope.sum()), 3, 3))
    for k, (n, projector) in enumerate(zip(held.tolist(), supports.projector[slope], strict=True)):
        w, v = np.linalg.eigh(projector)
        basis, free = v[:, w > 0.5], supports.taken[n]
        back[k][:, free] = basis @ np.linalg.pinv(basis[free])

    out = np.zeros_like(rest)
    uses = ~supports.taken[node]
    scale = float(np.abs(rest).max(initial=0.0))
    # a node of the dependent side that follows no candidate and carries no force was left out of the tie by CalculiX
    follows = fits | (np.abs(np.where(uses, rest[node], 0.0)).max(axis=1, initial=0.0) > TIE_FORCE_NOISE * scale)
    node, columns, weights, uses, fits = node[follows], columns[follows], weights[follows], uses[follows], fits[follows]
    carried = np.zeros(node.size)
    for _ in range(points.n_ties + 1):  # the nodes of one tie may follow through the next
        force = np.einsum("kij,kj->ki", back, rest[held])
        out[held] += force
        rest[held] -= force
        moving = np.where(uses, rest[node], 0.0)
        if not moving.any():
            break
        carried = np.maximum(carried, np.linalg.norm(moving, axis=1))
        rest[node] = np.where(uses, 0.0, rest[node])
        np.add.at(rest, columns, weights[:, :, None] * moving[:, None, :])
    out[supports.nodes] += np.einsum("kij,kj->ki", supports.projector, rest[supports.nodes])
    left = rest.copy()
    left[supports.nodes] -= np.einsum("kij,kj->ki", supports.projector, rest[supports.nodes])
    pulls = carried > TIE_FORCE_NOISE * scale
    return out, TieBalance(left=float(np.linalg.norm(left[points.nodes], axis=1).sum()), unexplained=float(carried[~fits].sum()),
                           n_unexplained=int((pulls & ~fits).sum()), n_moved=int((points.moved[chosen][follows] & pulls).sum()),
                           scale=max(scale, float(np.abs(out).max(initial=0.0))))


def fixed_temperature_nodes(mesh: Mesh, study: StudySpec) -> np.ndarray:
    """Sorted nodes on the faces of every fixed-temperature condition."""
    faces = sorted({f for c in study.thermal if isinstance(c, FixedTemperature) for f in face_ids(c.faces)})
    return mesh.face_nodes(faces) if faces else np.zeros(0, dtype=np.int64)


def applied_heat(mesh: Mesh, study: StudySpec, temperature: np.ndarray, *,
                 factor: Callable[[object], float] | None = None) -> dict[str, np.ndarray]:
    """Nodal heat (n_nodes,) in W put in by each kind of thermal condition except fixed temperatures.

    Keys: ``flux`` (heat flux and heat flow), ``internal`` (internal heat), ``film`` (convection at the given
    temperatures) and ``radiation``. Surface terms use CalculiX's rule (``CCX_SURFACE_RULE_DEGREE``), so the
    nodal shares match what CalculiX applied. ``factor`` gives the multiplier of a heat flux, heat flow or
    internal heat (its amplitude at a time of a transient); without it the full value is applied.
    """
    from fea.fem import thermal as th

    n = mesh.n_nodes
    degree = th.CCX_SURFACE_RULE_DEGREE
    T = np.asarray(temperature, dtype=np.float64)
    out = {key: np.zeros(n) for key in ("flux", "internal", "film", "radiation")}
    for c in study.thermal:
        scale = 1.0 if factor is None else float(factor(c))
        if isinstance(c, HeatFluxLoad):
            out["flux"] += scale * th.flux_vector(mesh, face_ids(c.faces), c.flux, degree=degree)
        elif isinstance(c, HeatFlow):
            out["flux"] += scale * th.heat_flow_vector(mesh, face_ids(c.faces), c.power, degree=degree)
        elif isinstance(c, InternalHeat):
            out["internal"] += scale * th.internal_heat_vector(mesh, body_ids(c.bodies, mesh), c.power)
        elif isinstance(c, Convection):
            H, rhs = th.convection_terms(mesh, face_ids(c.faces), c.coefficient, c.ambient_temperature, degree=degree)
            out["film"] += rhs - H @ T
        elif isinstance(c, Radiation):
            H, rhs = th.radiation_terms(mesh, face_ids(c.faces), c.effective_emissivity, c.ambient_temperature, T, degree=degree)
            out["radiation"] += rhs - H @ T
    return out


def stored_heat(mesh: Mesh, materials: Mapping[int, Material], rate: np.ndarray) -> np.ndarray:
    """Heat (n_nodes,) in W that warming at ``rate`` = dT/dt (K/s) takes up at each node, with CalculiX's capacity rule.

    CalculiX's ``RFL`` is ``K_T T`` in a transient too, without ``C dT/dt`` (measured on 2.24: at free nodes it equals
    the applied heat minus the stored heat). The heat a fixed temperature puts in includes what its nodes store, so
    in a transient pass ``applied - stored_heat(...)`` to ``reaction_heat``, with the rate of that increment,
    ``(T1 - T0) / dt``. Without it the reaction of a face that heats a cold body comes out too small.
    """
    from fea.fem import thermal as th

    capacity = th.assemble_capacity(mesh, dict(materials), rule_points=CCX_CAPACITY_RULE_POINTS)
    return np.asarray(capacity @ np.asarray(rate, dtype=np.float64))


def reaction_heat(internal: np.ndarray, applied: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Contract ``reaction_heat`` (n_nodes,): conducted minus applied nodal heat at the fixed-temperature nodes."""
    out = np.zeros(np.asarray(internal).shape[0], dtype=np.float64)
    if nodes.size:
        out[nodes] = internal[nodes] - applied[nodes]
    return out
