"""An independent calculation of the mortar weights of a tie, for the tie tests. This file holds no tests.

Nothing here comes from ``fea.fem.ties`` or ``fea.fem.shape``: the shape functions are written out again,
the dual functions come from a mass matrix that is integrated and inverted numerically, two facets are cut by
Qhull (``scipy.spatial.HalfspaceIntersection``), not by the clipping of ``ties``, and the integrals use a
Gauss-Legendre rule folded onto the triangle, not the triangle rules of the engine. It is slow (one small
linear program per pair of facets) and meant for joints of a few tens of facets.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection

ALPHA = 0.2  # share of the two neighbouring mid-side functions that a corner function takes
EDGES = ((0, 1), (1, 2), (2, 0))  # ends of the edge of the mid-side nodes 3, 4, 5


def shape(points: np.ndarray) -> np.ndarray:
    """The six shape functions of the six-node triangle at reference points (..., 2): shape (..., 6)."""
    r, s = points[..., 0], points[..., 1]
    t = 1.0 - r - s
    return np.stack([t * (2 * t - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * t * r, 4 * r * s, 4 * s * t], axis=-1)


def modified(points: np.ndarray) -> np.ndarray:
    """The modified functions: a corner function plus ``ALPHA`` of its two neighbouring mid-side functions, a
    mid-side function times ``1 - 2 ALPHA``."""
    n = shape(points)
    out = np.empty_like(n)
    for corner in range(3):
        mids = [3 + k for k, ends in enumerate(EDGES) if corner in ends]
        out[..., corner] = n[..., corner] + ALPHA * (n[..., mids[0]] + n[..., mids[1]])
    out[..., 3:] = (1.0 - 2.0 * ALPHA) * n[..., 3:]
    return out


def gauss_triangle(order: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Points (n, 2) and weights (n,) on the reference triangle (weights add up to 1/2): a Gauss-Legendre rule in
    each direction of the unit square, folded onto the triangle. Exact for polynomials of degree 2 order - 2."""
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    a, b = np.meshgrid(x, x, indexing="ij")
    wa, wb = np.meshgrid(w, w, indexing="ij")
    return np.column_stack([a.ravel(), (b * (1.0 - a)).ravel()]), (wa * wb * (1.0 - a)).ravel()


def integrate(function, corners: np.ndarray, order: int = 8) -> np.ndarray:
    """Integral of ``function(points)`` over the flat triangle with the given corners (3, d), by ``gauss_triangle``."""
    points, weights = gauss_triangle(order)
    corners = np.asarray(corners, dtype=np.float64)
    e1, e2 = corners[1] - corners[0], corners[2] - corners[0]
    where = corners[0] + points[:, :1] * e1 + points[:, 1:] * e2
    twice = np.linalg.norm(np.cross(e1, e2)) if corners.shape[1] == 3 else abs(e1[0] * e2[1] - e1[1] * e2[0])
    return np.tensordot(weights * twice, function(where), axes=(0, 0))


REFERENCE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


def dual_matrix() -> np.ndarray:
    """The matrix A with ``dual = A @ modified``: integrals of the modified functions (as a diagonal matrix) times the
    inverse of their mass matrix, both integrated numerically over the reference triangle."""
    mass = integrate(lambda p: modified(p)[:, :, None] * modified(p)[:, None, :], REFERENCE)
    return np.diag(integrate(modified, REFERENCE)) @ np.linalg.inv(mass)


def dual(points: np.ndarray) -> np.ndarray:
    """The six dual functions at reference points (..., 2)."""
    return modified(points) @ dual_matrix().T


def modified_mass() -> np.ndarray:
    """Mass matrix of the modified functions over a triangle of area 1."""
    return 2.0 * integrate(lambda p: modified(p)[:, :, None] * modified(p)[:, None, :], REFERENCE)


def overlap(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    """Corners (k, 2), counter-clockwise, of the overlap of two triangles in the plane, or ``None`` when they do not
    overlap. The overlap is the set of points inside all six sides; Qhull finds its corners."""
    sides = []
    for tri in (first, second):
        centre = tri.mean(axis=0)
        for k in range(3):
            p, q = tri[k], tri[(k + 1) % 3]
            normal = np.array([q[1] - p[1], p[0] - q[0]])
            normal = normal / np.linalg.norm(normal)
            if normal @ (centre - p) > 0.0:
                normal = -normal
            sides.append([normal[0], normal[1], -normal @ p])  # normal . x + offset <= 0 inside
    sides = np.array(sides)
    # the point farthest inside all sides (largest circle that fits): a small linear program
    best = linprog([0.0, 0.0, -1.0], A_ub=np.column_stack([sides[:, :2], np.ones(6)]), b_ub=-sides[:, 2],
                   bounds=[(None, None), (None, None), (0.0, None)])
    size = min(np.ptp(first, axis=0).max(), np.ptp(second, axis=0).max())
    if best.status != 0 or best.x[2] <= 1e-9 * size:
        return None
    corners = HalfspaceIntersection(sides, best.x[:2]).intersections
    corners = corners[np.lexsort((corners[:, 1], corners[:, 0]))]
    corners = corners[np.r_[True, np.linalg.norm(np.diff(corners, axis=0), axis=1) > 1e-12 * size]]
    centre = corners.mean(axis=0)
    return corners[np.argsort(np.arctan2(corners[:, 1] - centre[1], corners[:, 0] - centre[0]))]


def reference_coordinates(tri: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Reference coordinates (n, 2) of points (n, 2) of the plane in the triangle with corners ``tri`` (3, 2)."""
    return np.linalg.solve(np.column_stack([tri[1] - tri[0], tri[2] - tri[0]]), (points - tri[0]).T).T


def mortar_weights(nodes: np.ndarray, tris_dep: np.ndarray, tris_ind: np.ndarray, order: int = 8, *, own: bool = False):
    """Dual mortar weights of flat six-node facets ``tris_dep`` (nd, 6) that follow ``tris_ind`` (ni, 6).

    Returns ``(dependent, weights, dual_area, covered)``: the node ids of the dependent side (sorted), the dense
    weights (n_dep, n_nodes), the integral of every dual function over the covered part, and the covered area of
    every dependent facet. Every facet of the other side is moved onto the plane of the dependent facet along the
    normal of that facet; all pairs are tried. With ``own`` the dual functions of each facet are made from the modified
    functions over the covered part of that facet, not over the whole of it.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    dependent = np.unique(tris_dep)
    row = {int(node): k for k, node in enumerate(dependent)}
    mortar = np.zeros((dependent.size, len(nodes)))
    covered = np.zeros(len(tris_dep))
    points, weights = gauss_triangle(order)
    to_dual = dual_matrix()
    for d, facet in enumerate(tris_dep):
        x = nodes[facet[:3]]
        e1 = x[1] - x[0]
        normal = np.cross(e1, x[2] - x[0])
        normal = normal / np.linalg.norm(normal)
        axes = np.stack([e1 / np.linalg.norm(e1), np.cross(normal, e1 / np.linalg.norm(e1))])  # an orthonormal frame of the facet
        flat_dep = (x - x[0]) @ axes.T
        mass, parts = np.zeros((6, 6)), []
        for other in tris_ind:
            flat_ind = (nodes[other[:3]] - x[0]) @ axes.T
            if (flat_ind.min(axis=0) >= flat_dep.max(axis=0)).any() or (flat_ind.max(axis=0) <= flat_dep.min(axis=0)).any():
                continue
            corners = overlap(flat_dep, flat_ind)
            if corners is None:
                continue
            for k in range(1, len(corners) - 1):
                piece = corners[[0, k, k + 1]]
                e, f = piece[1] - piece[0], piece[2] - piece[0]
                twice = abs(e[0] * f[1] - e[1] * f[0])
                where = piece[0] + points[:, :1] * e + points[:, 1:] * f
                at_dep = modified(reference_coordinates(flat_dep, where))
                n_other = shape(reference_coordinates(flat_ind, where))
                parts.append((other, np.einsum("q,qi,qk->ik", weights * twice, at_dep, n_other)))
                mass += np.einsum("q,qi,qk->ik", weights * twice, at_dep, at_dep)
                covered[d] += 0.5 * twice
        dual_of_facet = np.diag(mass.sum(axis=1)) @ np.linalg.inv(mass) if own else to_dual
        for other, block in parts:
            for i in range(6):
                np.add.at(mortar[row[int(facet[i])]], other, dual_of_facet[i] @ block)
    dual_area = mortar.sum(axis=1)
    modified_values = mortar / dual_area[:, None]
    weights_out = np.zeros_like(mortar)
    done = np.zeros(dependent.size, dtype=bool)
    for facet in tris_dep:
        for corner in facet[:3]:
            weights_out[row[int(corner)]] = modified_values[row[int(corner)]]
            done[row[int(corner)]] = True
        for k, (a, b) in enumerate(EDGES):
            mid = row[int(facet[3 + k])]
            weights_out[mid] = (1.0 - 2.0 * ALPHA) * modified_values[mid] + ALPHA * (
                modified_values[row[int(facet[a])]] + modified_values[row[int(facet[b])]])
            done[mid] = True
    assert done.all()
    return dependent, weights_out, dual_area, covered


def overlap_loads(nodes: np.ndarray, tris_dep: np.ndarray, tris_ind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nodal loads (n_nodes,) of a unit pressure on the overlap of two flat sides that lie in the plane z = 0, once spread
    over the nodes of the first side and once over those of the second."""
    nodes = np.asarray(nodes, dtype=np.float64)
    loads = np.zeros((2, len(nodes)))
    for facet in tris_dep:
        for other in tris_ind:
            first, second = nodes[facet[:3], :2], nodes[other[:3], :2]
            if (first.min(axis=0) >= second.max(axis=0)).any() or (first.max(axis=0) <= second.min(axis=0)).any():
                continue
            corners = overlap(first, second)
            if corners is None:
                continue
            for k in range(1, len(corners) - 1):
                piece = corners[[0, k, k + 1]]
                for load, tri, flat in ((loads[0], facet, first), (loads[1], other, second)):
                    np.add.at(load, tri, integrate(lambda p, flat=flat: shape(reference_coordinates(flat, p)), piece))
    return loads[0], loads[1]


def pressure_loads(nodes: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Nodal loads (n_nodes,) of a unit pressure on flat six-node facets: a third of the facet area on every
    mid-side node and nothing on the corners."""
    nodes = np.asarray(nodes, dtype=np.float64)
    x = nodes[tris[:, :3]]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    loads = np.zeros(len(nodes))
    np.add.at(loads, tris[:, 3:], area[:, None] / 3.0)
    return loads
