"""Error estimation for TET10 stress results: Zienkiewicz-Zhu estimate, refinement sizes, singularity suspects.

The energy norm used here is ``||s|| = sqrt(integral of s : C^-1 : s dV)`` for a stress field ``s``
(twice the strain energy, square-rooted), in sqrt(J).

The Zienkiewicz-Zhu estimate compares the raw element stress with a smoother "recovered" stress given at
the nodes and interpolated with the TET10 shape functions. It is an estimate, not a bound. Measured
effectivity (estimated over true energy-norm error) with ``recovery.patch_recover`` as the recovered
stress: 0.96 to 1.05 on a smooth manufactured solution (48 to 24,576 elements) and 0.73 to 0.79 at a
sharp re-entrant corner. With the plain nodal average instead: 0.51 to 0.73 and 0.61 to 0.65.
Those figures are for stress at the four stiffness points; with stiffness and stress at 15 points (the
``full`` integration preset) the smooth problem gives 0.90 to 0.95 (48 to 1,296 elements, straight and curved).

The raw element stress. Stress at up to four points per element is read as the linear field through those
points: exact for a straight-sided element under mechanical load, and the field the nodal results show.
What four points cannot carry is not seen: the quadratic part of the thermal stress of a quadratic
temperature field, and the curvature of the stress in a curved element. Stress at 14 points or more is
used as given.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, TET_FACES, Mesh
from fea.core.results import von_mises
from fea.fem.elemgeom import tet_jacobian_det, tri_geometry
from fea.fem.recovery import (
    BodyNodalField,
    _for_chunks,
    _ip_field,
    element_property,
    linear_fit_matrix,
    patch_recover,
)
from fea.fem.shape import TRI6_NODES, tet10_shape, tet_rule, tet_rule_degree, tri6_grad

__all__ = [
    "ErrorEstimate",
    "SingularitySuspects",
    "outer_triangles",
    "reentrant_edge_nodes",
    "refinement_indicator",
    "singularity_suspects",
    "zz_estimate",
]

#: Polynomial degree the error integral is exact for on straight-sided elements (recovered stress is quadratic).
ZZ_RULE_DEGREE = 4
#: Stress at up to this many points per element is read as the linear field through them; more are used as given.
LINEAR_FIT_MAX_POINTS = 4
#: Convergence order of the energy-norm error of TET10 where the solution is smooth.
ELEMENT_ORDER = 2
#: Default target for the relative energy-norm error (5 %).
DEFAULT_TARGET_ERROR = 0.05
#: Limits on the size factor one refinement pass may ask for.
MIN_SIZE_FACTOR = 0.25
MAX_SIZE_FACTOR = 2.0

#: Only nodes whose stress is at least this fraction of the model's peak are examined.
SINGULARITY_PEAK_FRACTION = 0.25
#: "Steep peak": stress at the node over the median stress two element rings away, at or above this.
SINGULARITY_GROWTH = 2.0
#: A boundary edge is sharp when the surface normal turns by at least this angle across it (degrees).
SHARP_EDGE_ANGLE_DEG = 30.0
#: Element rings around a suspect whose stresses are also not to be read as converged.
SINGULARITY_ZONE_RINGS = 2
#: ``SingularitySuspects.reason`` bit flags.
REASON_STEEP, REASON_REENTRANT_EDGE, REASON_CANDIDATE = 1, 2, 4


@dataclass(frozen=True, eq=False)
class ErrorEstimate:
    """Zienkiewicz-Zhu error estimate of a stress field."""

    element_error: np.ndarray  # (n_tets,) energy-norm error of each element, sqrt(J)
    element_energy_norm: np.ndarray  # (n_tets,) energy norm of the element stress, sqrt(J)
    element_volume: np.ndarray  # (n_tets,) m^3
    #: (n_tets,) the ``stress_error`` element field: error-energy density of the element, square-rooted,
    #: over the square root of the mean energy density of the whole model. Its volume-weighted RMS is
    #: ``relative_error``.
    stress_error: np.ndarray
    error_norm: float  # energy-norm error of the whole model, sqrt(J)
    energy_norm: float  # energy norm of the whole stress field, sqrt(J)
    relative_error: float  # error_norm / sqrt(energy_norm^2 + error_norm^2)


def _compliance_form(stress: np.ndarray, young: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """``s : C^-1 : s`` for isotropic elasticity; stress (ne, nq, 6), constants (ne,). Returns (ne, nq).

    Written as the deviatoric plus the volumetric part, ``((1 + nu) dev:dev + 3 (1 - 2 nu) mean^2) / E``:
    two squares, so nothing cancels as nu nears 0.5 and the result is never negative.
    """
    normal, shear = stress[..., :3], stress[..., 3:]
    mean = normal.sum(axis=2) / 3.0
    deviator = normal - mean[..., None]
    squares = np.einsum("eqc,eqc->eq", deviator, deviator) + 2.0 * np.einsum("eqc,eqc->eq", shear, shear)
    return ((1.0 + nu)[:, None] * squares + (3.0 * (1.0 - 2.0 * nu))[:, None] * mean**2) / young[:, None]


def _non_finite(what: str, count: int, of: str) -> InputError:
    return InputError(
        f"{what} is not finite (NaN or infinity) in {count} {of}", code="non_finite_stress",
        hint="the stress itself is broken, so no error estimate or screen can be made from it; check the solve that produced it",
        details={"count": int(count)},
    )


def zz_estimate(
    mesh: Mesh,
    materials: dict[int, Material],
    stress_ip: np.ndarray,
    stress_nodal: np.ndarray | BodyNodalField | None = None,
    *,
    rule_degree: int = ZZ_RULE_DEGREE,
) -> ErrorEstimate:
    """Zienkiewicz-Zhu energy-norm error estimate from integration-point stress and the recovered nodal stress.

    ``stress_nodal`` is the recovered stress: ``None`` (recommended) runs ``recovery.patch_recover`` here;
    a ``BodyNodalField`` is used as given (needed when bodies share nodes, so the stress jump at a material
    interface is not counted as error); a plain (n_nodes, 6) array also works. With the plain nodal average
    as the recovered stress the estimate is about half the true error on TET10; see the module tests.

    ``stress_ip`` at up to ``LINEAR_FIT_MAX_POINTS`` points per element is read as the linear field through
    them and integrated with a rule of ``rule_degree``. At 14, 15 or 24 points it is used as given and the
    integrals are taken at those points with their own weights (exact to degree 4, 5, 6); ``rule_degree``
    then plays no part. A stress that is not finite raises ``InputError`` (``non_finite_stress``); NaN at
    nodes that no element uses is ignored.
    """
    field = _ip_field(mesh, stress_ip)
    if field.shape[2] != 6:
        raise InputError(f"stress_ip has {field.shape[2]} components; expected 6", code="bad_shape")
    if not np.isfinite(field).all():
        raise _non_finite("stress_ip", int((~np.isfinite(field)).any(axis=(1, 2)).sum()), "element(s)")
    if stress_nodal is None:
        stress_nodal = patch_recover(mesh, field)
    if isinstance(stress_nodal, BodyNodalField):
        nodal, index = np.asarray(stress_nodal.values, dtype=np.float64), np.asarray(stress_nodal.tet_slots)
        n_slots = len(stress_nodal.slot_node)
        if nodal.shape != (n_slots, 6):
            raise InputError(f"stress_nodal holds values of shape {nodal.shape}; expected ({n_slots}, 6)", code="bad_shape")
        if (
            index.shape != mesh.tets.shape
            or (index.size and (index.min() < 0 or index.max() >= n_slots))
            or not np.array_equal(np.asarray(stress_nodal.slot_node)[index], mesh.tets)
        ):
            raise InputError(
                "stress_nodal was not built for this mesh: its rows do not match the element nodes", code="bad_shape",
                hint="recover the nodal stress on the same mesh the integration-point stress belongs to",
            )
    else:
        nodal, index = np.asarray(stress_nodal, dtype=np.float64), mesh.tets
        if nodal.shape != (mesh.n_nodes, 6):
            raise InputError(f"stress_nodal has shape {nodal.shape}; expected ({mesh.n_nodes}, 6)", code="bad_shape")

    n_ip = field.shape[1]
    if n_ip > LINEAR_FIT_MAX_POINTS:  # enough points to carry a stress that is not linear: no fit, no second rule
        points, weights = tet_rule(n_ip)
        fit = None
    else:
        points, weights = tet_rule_degree(rule_degree)
        fit = linear_fit_matrix(n_ip, points)  # (nz, n_ip)
    shape = tet10_shape(points)  # (nz, 10)
    young = element_property(mesh, materials, "youngs_modulus")
    nu = element_property(mesh, materials, "poisson_ratio")

    error_sq = np.empty(mesh.n_tets)
    energy_sq = np.empty(mesh.n_tets)
    volume = np.empty(mesh.n_tets)

    def work(sl: slice) -> None:
        wdet, _ = tet_jacobian_det(mesh.nodes, mesh.tets[sl], points, weights)
        raw = field[sl] if fit is None else np.einsum("zn,enk->ezk", fit, field[sl], optimize=True)
        recovered = np.einsum("za,eak->ezk", shape, nodal[index[sl]], optimize=True)
        error_sq[sl] = np.einsum("eq,eq->e", wdet, _compliance_form(recovered - raw, young[sl], nu[sl]))
        energy_sq[sl] = np.einsum("eq,eq->e", wdet, _compliance_form(raw, young[sl], nu[sl]))
        volume[sl] = wdet.sum(axis=1)

    _for_chunks(mesh.n_tets, len(weights), work)

    if not np.isfinite(error_sq).all():  # the stress at the points is finite, so this is the nodal stress
        raise _non_finite("stress_nodal", int((~np.isfinite(error_sq)).sum()), "element(s)")
    error_total, energy_total = float(error_sq.sum()), float(energy_sq.sum())
    total = error_total + energy_total
    if total > 0.0:
        relative = float(np.sqrt(error_total / total))
        stress_error = np.sqrt(error_sq / volume / (total / volume.sum()))
    else:
        relative, stress_error = 0.0, np.zeros(mesh.n_tets)
    return ErrorEstimate(
        element_error=np.sqrt(error_sq),
        element_energy_norm=np.sqrt(energy_sq),
        element_volume=volume,
        stress_error=stress_error,
        error_norm=float(np.sqrt(error_total)),
        energy_norm=float(np.sqrt(energy_total)),
        relative_error=relative,
    )


def refinement_indicator(
    estimate: ErrorEstimate,
    target_error: float = DEFAULT_TARGET_ERROR,
    *,
    order: float = ELEMENT_ORDER,
    min_factor: float = MIN_SIZE_FACTOR,
    max_factor: float = MAX_SIZE_FACTOR,
) -> np.ndarray:
    """Size factor per element (new size / current size) that aims at ``target_error`` everywhere.

    Equal error density: every element should end with ``stress_error == target_error``, and the local
    error is taken to fall as ``h ** order``. Below 1 means refine. Clipped to ``[min_factor, max_factor]``.
    """
    if not target_error > 0.0:
        raise InputError("target_error must be positive", code="bad_value")
    with np.errstate(divide="ignore"):
        factor = (target_error / estimate.stress_error) ** (1.0 / order)
    return np.clip(factor, min_factor, max_factor)


# --------------------------------------------------------------------------- singularity suspects
@dataclass(frozen=True, eq=False)
class SingularitySuspects:
    """Nodes whose stress should not be read as a converged value."""

    nodes: np.ndarray  # (n,) suspect corner nodes, strongest growth first
    growth: np.ndarray  # (n,) stress at the node over the median stress two element rings away (NaN if unknown)
    reason: np.ndarray  # (n,) bit flags: REASON_STEEP, REASON_REENTRANT_EDGE, REASON_CANDIDATE
    zone: np.ndarray  # sorted node indices (mid-edge nodes too) within the zone rings of any suspect
    peak_node: int  # node with the largest stress measure
    peak_in_zone: bool  # the model's peak lies in the zone, so it is mesh-dependent


def _corner_graph(mesh: Mesh) -> sp.csr_matrix:
    """Symmetric adjacency of corner nodes joined by an element edge (entries are 1)."""
    pairs = mesh.tets[:, TET_EDGES].reshape(-1, 2).astype(np.int64)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    graph.data[:] = 1
    return graph


def _row_median(matrix: sp.csr_matrix, values: np.ndarray) -> np.ndarray:
    """Median of ``values`` over the column indices of each row; NaN for an empty row."""
    counts = np.diff(matrix.indptr)
    row = np.repeat(np.arange(matrix.shape[0]), counts)
    data = values[matrix.indices]
    data = data[np.lexsort((data, row))]
    out = np.full(matrix.shape[0], np.nan)
    has = counts > 0
    start = matrix.indptr[:-1][has]
    out[has] = 0.5 * (data[start + (counts[has] - 1) // 2] + data[start + counts[has] // 2])
    return out


def _row_max(matrix: sp.csr_matrix, values: np.ndarray) -> np.ndarray:
    """Largest of ``values`` over the column indices of each row; -inf for an empty row."""
    out = np.full(matrix.shape[0], -np.inf)
    has = np.diff(matrix.indptr) > 0
    if has.any():
        out[has] = np.maximum.reduceat(values[matrix.indices], matrix.indptr[:-1][has])
    return out


def _ring_stats(mesh: Mesh, measure: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each node in ``rows``: max and median of ``measure`` over its first ring of corner neighbours,
    and the median over its second ring (graph distance exactly two)."""
    graph = _corner_graph(mesh)
    first = graph[rows]
    own = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (np.arange(len(rows)), rows)), shape=first.shape)
    second = sp.csr_matrix(first @ graph - (first + own) * (np.iinfo(np.int32).max // 4))
    second.data[second.data < 0] = 0
    second.eliminate_zeros()
    return _row_max(first, measure), _row_median(first, measure), _row_median(second, measure)


def outer_triangles(mesh: Mesh) -> np.ndarray:
    """(n_tris,) bool: the triangle lies on the outside of the part.

    Where two bodies share their nodes the mesh lists the side they have in common as well, once. Such a triangle is a
    side of two tetrahedra and is not part of the outer surface: with it, the edge where the outer faces of the two
    bodies meet would belong to three triangles, and an inside corner there would not be seen as an edge at all.
    """
    if mesh.n_tris == 0 or len(mesh.body_ids()) < 2:
        return np.ones(mesh.n_tris, dtype=bool)
    corners = np.sort(mesh.tris[:, :3].astype(np.int64), axis=1)
    listed = np.zeros(mesh.n_nodes, dtype=bool)
    listed[corners] = True
    near = listed[mesh.tets[:, :4]].sum(axis=1) >= 3  # only these tetrahedra can carry a listed triangle
    sides = np.sort(mesh.tets[near][:, TET_FACES[:, :3]].astype(np.int64), axis=2).reshape(-1, 3)
    sides = sides[listed[sides].all(axis=1)]
    _, inverse, count = np.unique(np.concatenate([corners, sides]), axis=0, return_inverse=True, return_counts=True)
    own = inverse.reshape(-1)[:len(corners)]
    return (count - np.bincount(own, minlength=len(count)))[own] < 2  # a side of one tetrahedron, not of two


def reentrant_edge_nodes(mesh: Mesh, angle_deg: float = SHARP_EDGE_ANGLE_DEG) -> np.ndarray:
    """Nodes on sharp re-entrant (concave) edges of the boundary, where elasticity theory gives a singular stress.

    The normals, and the directions that lead from the edge into its two triangles, are taken from the curved
    TRI6 surface at the middle of the shared edge. A fillet whose mid-edge nodes lie on the true surface is
    therefore not sharp as long as the elements resolve its radius. A rounding much smaller than the elements
    still reads as a sharp edge (two elements of size 1 across a radius of 0.1 meet at 73 degrees), and the
    stress there is indeed not resolved. The boundary is the outside of the part (``outer_triangles``), so an inside
    corner where the outer faces of two joined bodies meet is found like one inside a single body.
    """
    if mesh.n_tris == 0:
        return np.zeros(0, dtype=np.int64)
    tris = mesh.tris[outer_triangles(mesh)].astype(np.int64)
    _, _, normal, _ = tri_geometry(mesh.nodes, tris, TRI6_NODES[3:], np.ones(3))  # (nt, 3, 3) at local nodes 3, 4, 5
    ends = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1)  # (nt, 3, 2)
    key = np.sort(ends, axis=2).reshape(-1, 2)
    key = key[:, 0] * mesh.n_nodes + key[:, 1]
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    pair = np.flatnonzero(sorted_key[1:] == sorted_key[:-1])
    # keep edges shared by exactly two boundary triangles
    run_before = np.r_[False, sorted_key[1:] == sorted_key[:-1]]
    run_after = np.r_[sorted_key[1:] == sorted_key[:-1], False]
    pair = pair[~run_before[pair] & ~run_after[pair + 1]]
    a, b = order[pair], order[pair + 1]
    tri_a, loc_a, tri_b, loc_b = a // 3, a % 3, b // 3, b % 3
    n_a, n_b = normal[tri_a, loc_a], normal[tri_b, loc_b]
    # tangent of the surface at the middle of each edge that points towards the far corner of the triangle
    # (the chord to that corner for a flat triangle; on a curved one the chord can cross the neighbour's plane)
    towards = TRI6_NODES[[2, 0, 1]] - TRI6_NODES[3:]  # (3, 2) in reference coordinates
    into = np.einsum("lak,lk,tai->tli", tri6_grad(TRI6_NODES[3:]), towards, mesh.nodes[tris], optimize=True)  # (nt, 3, 3)
    into_a, into_b = into[tri_a, loc_a], into[tri_b, loc_b]
    concave = (np.einsum("ij,ij->i", n_b, into_a) > 0.0) & (np.einsum("ij,ij->i", n_a, into_b) > 0.0)
    sharp = np.einsum("ij,ij->i", n_a, n_b) <= np.cos(np.deg2rad(angle_deg))
    hit = concave & sharp
    return np.unique(np.concatenate([ends[tri_a[hit], loc_a[hit]].ravel(), tris[tri_a[hit], 3 + loc_a[hit]]]))


def singularity_suspects(
    mesh: Mesh,
    stress_nodal: np.ndarray,
    *,
    candidate_nodes: np.ndarray | None = None,
    peak_fraction: float = SINGULARITY_PEAK_FRACTION,
    growth: float = SINGULARITY_GROWTH,
    sharp_edge_angle_deg: float | None = SHARP_EDGE_ANGLE_DEG,
    zone_rings: int = SINGULARITY_ZONE_RINGS,
) -> SingularitySuspects:
    """Flag nodes where the stress is likely singular or too steep for the mesh, and the zone around them.

    ``stress_nodal`` is (n_nodes, 6) stress (von Mises is used) or a scalar (n_nodes,) measure. A corner
    node at or above ``peak_fraction`` of the model's peak is a suspect when

    * its stress keeps growing towards it: it is the largest among its first ring of corner neighbours,
      the median of that ring is above the median of the second ring, and node over second-ring median
      is at or above ``growth`` (a point load, a point constraint, or a peak the mesh does not resolve); or
    * it lies on a sharp re-entrant boundary edge (``sharp_edge_angle_deg``; ``None`` skips this); or
    * it is in ``candidate_nodes``, places the caller knows to be singular (edges of supports, point loads).

    This is a single-mesh screen: it gives suspects, not proof. Growth of the peak between two meshes
    is the confirming test. Nodes that no element uses take no part; a stress that is not finite at a node
    in use raises ``InputError`` (``non_finite_stress``).
    """
    values = np.asarray(stress_nodal, dtype=np.float64)
    measure = von_mises(values) if values.ndim == 2 else values
    if measure.shape != (mesh.n_nodes,):
        raise InputError(f"stress_nodal has shape {values.shape}; expected ({mesh.n_nodes}, 6) or ({mesh.n_nodes},)", code="bad_shape")
    is_corner = np.zeros(mesh.n_nodes, dtype=bool)
    is_corner[mesh.tets[:, :4]] = True
    used = np.zeros(mesh.n_nodes, dtype=bool)
    used[mesh.tets] = True
    broken = np.flatnonzero(used & ~np.isfinite(measure))
    if broken.size:
        exc = _non_finite("stress_nodal", broken.size, "node(s) that elements use")
        exc.details["nodes"] = broken[:20].tolist()
        raise exc
    measure = np.where(used, measure, 0.0)  # a node in no element (NaN in nodal fields) takes no part
    peak_node = int(np.argmax(measure)) if mesh.n_nodes else -1
    peak = measure[peak_node] if mesh.n_nodes else 0.0
    empty = np.zeros(0, dtype=np.int64)
    if not peak > 0.0:
        return SingularitySuspects(empty, np.zeros(0), np.zeros(0, dtype=np.int8), empty, peak_node, False)

    reason = np.zeros(mesh.n_nodes, dtype=np.int8)
    if sharp_edge_angle_deg is not None:
        reason[reentrant_edge_nodes(mesh, sharp_edge_angle_deg)] |= REASON_REENTRANT_EDGE
    if candidate_nodes is not None:
        reason[np.asarray(candidate_nodes, dtype=np.int64)] |= REASON_CANDIDATE

    rows = np.flatnonzero(is_corner & (measure >= peak_fraction * peak))
    first_max, first, second = _ring_stats(mesh, measure, rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = measure[rows] / second
    steep = (measure[rows] >= first_max) & (first > second) & (ratio >= growth)
    reason[rows[steep]] |= REASON_STEEP

    flagged = reason[rows] != 0
    nodes, ratio = rows[flagged], ratio[flagged]
    order = np.lexsort((nodes, -np.nan_to_num(ratio, nan=-np.inf)))
    nodes, ratio = nodes[order], ratio[order]

    in_zone = np.zeros(mesh.n_nodes, dtype=bool)
    in_zone[nodes] = True
    for _ in range(zone_rings if len(nodes) else 0):
        touched = in_zone[mesh.tets[:, :4]].any(axis=1)
        in_zone[mesh.tets[touched]] = True
    return SingularitySuspects(
        nodes=nodes,
        growth=ratio,
        reason=reason[nodes],
        zone=np.flatnonzero(in_zone),
        peak_node=peak_node,
        peak_in_zone=bool(in_zone[peak_node]),
    )
