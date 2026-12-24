"""Mesh quality for TET10 meshes: a certified Jacobian bound, standard shape measures, and the gate.

The Jacobian bound (why it is certain)
--------------------------------------
A 10-node tetrahedron maps the reference element with quadratic shape functions, so each column
of its Jacobian ``J = dx/dxi`` is a linear polynomial and ``det J`` is a cubic polynomial in the
barycentric coordinates ``lambda``. Written in the Bernstein-Bezier basis of degree 3,

    det J(lambda) = sum_{|g| = 3} b_g B_g(lambda),   B_g = 3!/(g0! g1! g2! g3!) lambda^g,

the 20 basis functions are non-negative on the element and sum to one, so ``det J`` is a convex
combination of the coefficients at every point: ``min(b) <= det J <= max(b)`` everywhere inside
the element, including its faces and edges. No sampling is involved, so no inversion can hide
between sample points. The four corner coefficients ``b_(3e_i)`` equal ``det J`` at the corners
exactly, so they are also certain *upper* estimates of the minimum: when one is not positive the
element is certainly inverted (or singular) there.

The coefficients come from the trilinear form of the determinant. With the quadratic Bezier
control points ``P_ii = X_i`` (corners) and ``P_ij = 2 X_mid(ij) - (X_i + X_j)/2``, column ``k`` of
``J`` is ``D_k(lambda) = sum_m lambda_m D_k[m]`` with ``D_k[m] = 2 (P_mk - P_m0)``, and

    b_{ijk} = mean over the orderings (a, b, c) of {i, j, k} of det[D_1[a], D_2[b], D_3[c]].

How tight it is
---------------
The bound is exact for straight-sided elements (all 20 coefficients equal the corner Jacobian)
and whenever the smallest of the 20 coefficients is a corner one. (A minimum *of det J* at a corner
is not enough: another coefficient can still lie below it.) Moving one mid-edge node of a straight
element is a rank-one change of J, so det J stays linear in xi, every coefficient lies between the
corner values, and the bound flags at exactly the inversion point (t = L/4 for a move along the edge).
Otherwise the gap between ``min(b)`` and the true minimum shrinks like ``h^2`` under subdivision:
splitting the element into eight children (red refinement) and expanding ``det J`` on each child
(same formula, with ``D_k`` evaluated at the child's corners) cut the gap 2-6x per level in the
measured worst case (tests/mesh/test_quality.py: a mid-node sweep that truly inverts at 0.9865
edge lengths is flagged at 0.386, 0.881, 0.941 and 0.973 by levels 0-3; a 5456-point lattice
first sees a negative value at 0.988, the 4-point Gauss rule never). ``jacobian_bounds(subdivide=n)``
applies ``n`` uniform levels; the gate refines adaptively, only where the first bound is not
positive and no corner value is negative (``QualityThresholds.jacobian_refine_depth``), the
method behind Gmsh's ``minDetJac``. An element that is still undecided at the last level is
reported as *uncertain* and fails the gate: the bound never certifies an element it cannot prove.

Rounding: the coefficients are computed in float64 from coordinates relative to the element's first
corner, so the rounding error scales with the element's size and not with its distance from the
origin. A bound at or below ``JACOBIAN_ZERO_TOL`` times the element's size scale counts as zero, so flat
elements cannot pass on rounding noise; a positive Jacobian that small fails the gate too, and is
reported as flat rather than inverted.

Scaling: ``jacobian_bounds`` divides by the straight-sided (corner) Jacobian
``det[x1-x0, x2-x0, x3-x0]``. When the corners themselves are inverted or flat that number is no
scale, so the bound is divided by ``J_ref`` instead: the Jacobian of a regular tetrahedron with the
element's largest corner edge-length product (Verdict's normaliser, ``max_i prod(edges at i)/sqrt 2``).
That changes the scale only, not the sign: a curved element can be valid although its corners alone
form an inverted tetrahedron.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError, MeshError, ToolMissingError
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.results import Check

log = logging.getLogger(__name__)

Backend = Literal["cpu", "gpu"]

# ---------------------------------------------------------------- named defaults (owner reviews)
#: A Jacobian bound at or below this fraction of the element's size scale ``J_ref`` counts as zero.
JACOBIAN_ZERO_TOL = 1e-12
#: Threads for the CPU backend (the tests' default share of the machine).
DEFAULT_THREADS = 8
#: Elements per CPU work item at subdivision level 0 (divided by 8 per level). Measured on the 3990X
#: (384k elements): one thread is fastest at 2048 (2.5 us/element, cache-resident temporaries); with
#: threads, larger items amortise the GIL-held numpy dispatch (8 threads at 8192: 1.4 us/element).
CPU_CHUNK = 2048
CPU_CHUNK_THREADED = 8192
#: Most pieces one adaptive-refinement work item may hold (about 1 kB each): an undecided element
#: can need up to 8**depth pieces, so a work item takes REFINE_PIECES // 8**depth elements.
REFINE_PIECES = 2**17
#: Value used for measures that are infinite (e.g. the aspect ratio of a flat element), as in Verdict.
CAP = 1e30
#: Percentiles reported for every measure.
PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)
#: How many of the worst elements ``mesh_quality`` lists.
WORST_COUNT = 20
#: How many element ids a check message names.
MESSAGE_IDS = 10
#: Histogram bin edges per measure; values outside are counted as below/above.
HISTOGRAM_EDGES: dict[str, tuple[float, ...]] = {
    "jacobian_ratio_min": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    "jacobian_ratio_max": (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0),
    "scaled_jacobian": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    "scaled_jacobian_curved": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    "aspect_ratio": (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0),
    "dihedral_min_deg": (0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.6),
    "dihedral_max_deg": (70.5, 90.0, 110.0, 130.0, 150.0, 160.0, 170.0, 180.0),
    "curvature_deviation": (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5),
}
#: Element states in ``element_measures()["jacobian_state"]``. "Inverted" means that det J at some point is
#: not above the zero tolerance, so it covers singular and numerically flat elements as well.
STATE_VALID, STATE_UNCERTAIN, STATE_INVERTED = 0, 1, 2
STATE_NAMES = ("valid", "uncertain", "inverted")

SQRT2 = math.sqrt(2.0)
_ASPECT_COEF = math.sqrt(6.0) / 12.0

# ----------------------------------------------------------------------------- index tables
#: The 20 cubic multi-indices as sorted corner triples (i <= j <= k).
BEZIER_MULTI = np.array(list(itertools.combinations_with_replacement(range(4), 3)), dtype=np.int64)
_CORNER_COEF = np.array([int(np.flatnonzero((BEZIER_MULTI == i).all(axis=1))[0]) for i in range(4)])
#: Corner edges (indices into TET_EDGES) that meet at each corner.
_NODE_EDGES = np.array([(0, 2, 3), (0, 1, 4), (1, 2, 5), (3, 4, 5)], dtype=np.int64)


def _red_children() -> np.ndarray:
    """Barycentric corners of the eight children of a red-refined tetrahedron, (8, 4, 4)."""
    e = np.eye(4)
    m = {(a, b): 0.5 * (e[a] + e[b]) for a, b in itertools.combinations(range(4), 2)}
    kids = [
        (e[0], m[0, 1], m[0, 2], m[0, 3]),
        (m[0, 1], e[1], m[1, 2], m[1, 3]),
        (m[0, 2], m[1, 2], e[2], m[2, 3]),
        (m[0, 3], m[1, 3], m[2, 3], e[3]),
        # the inner octahedron, split along the diagonal m02-m13
        (m[0, 2], m[1, 3], m[0, 1], m[1, 2]),
        (m[0, 2], m[1, 3], m[1, 2], m[2, 3]),
        (m[0, 2], m[1, 3], m[2, 3], m[0, 3]),
        (m[0, 2], m[1, 3], m[0, 3], m[0, 1]),
    ]
    return np.array(kids, dtype=np.float64)


#: Rows are the barycentric coordinates (in the parent) of each child's four corners.
RED_CHILDREN = _red_children()

# --------------------------------------------------------------------------- kernels (numpy)
# Arrays here are structures of arrays: axis 0 is the x, y, z component and the last axis runs over
# elements. That keeps numpy's inner loops long and contiguous and the temporaries small
# (measured about 2x faster than the (n, ..., 3) layout).


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt(_dot(a, a))


def _column_map() -> np.ndarray:
    """(12, 10) matrix taking the ten node positions to the Jacobian control vectors ``D_k[m]``."""
    M = np.zeros((3, 4, 10))
    # quadratic Bezier control points: P_aa = X_a, P_ab = 2 X_mid(ab) - (X_a + X_b) / 2
    P = np.zeros((4, 4, 10))
    for a in range(4):
        P[a, a, a] = 1.0
    for e, (a, b) in enumerate(TET_EDGES.tolist()):
        P[a, b, 4 + e] = P[b, a, 4 + e] = 2.0
        P[a, b, a] = P[b, a, a] = P[a, b, b] = P[b, a, b] = -0.5
    for k in range(1, 4):
        M[k - 1] = 2.0 * (P[:, k] - P[:, 0])  # D_k[m] = 2 (P_mk - P_m0)
    return M.reshape(12, 10)


_COLUMN_MAP = _column_map()


def _coefficient_groups() -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """For multisets with 1, 3 and 6 distinct orderings: (positions in BEZIER_MULTI, flat T indices)."""
    groups = []
    for size in (1, 3, 6):
        pos = [g for g, t in enumerate(BEZIER_MULTI.tolist()) if len(set(itertools.permutations(t))) == size]
        idx = [sorted({a * 16 + b * 4 + c for (a, b, c) in itertools.permutations(BEZIER_MULTI[g].tolist())}) for g in pos]
        groups.append((np.array(pos, dtype=np.int64), np.array(idx, dtype=np.int64).reshape(-1)))
    return tuple(groups)


_GROUPS = _coefficient_groups()
#: Faces (rows of TET_FACES) that meet at each edge of TET_EDGES.
_EDGE_FACES = np.array([(0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (2, 3)], dtype=np.int64)


def element_coords(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Node coordinates of each element as a structure of arrays, (3, 10, n)."""
    return np.asarray(nodes, dtype=np.float64).T[:, np.asarray(tets).T]


def jacobian_columns(Xs: np.ndarray) -> np.ndarray:
    """Bezier control vectors of the Jacobian columns: ``D[:, k, m]`` = column k at corner m, (3, 3, 4, n).

    The columns do not depend on the origin; taking coordinates relative to the first corner keeps the
    rounding error proportional to the element's size.
    """
    return np.matmul(_COLUMN_MAP, Xs - Xs[:, :1]).reshape(3, 3, 4, -1)


def bezier_coefficients(D: np.ndarray) -> np.ndarray:
    """The 20 Bernstein coefficients of ``det J`` (order ``BEZIER_MULTI``) from ``jacobian_columns``, (20, n)."""
    n = D.shape[-1]
    a1, a2, a3 = D[:, 0], D[:, 1], D[:, 2]  # (3, 4, n)
    c = _cross(a2[:, :, None], a3[:, None, :])  # (3, 4, 4, n): D2[b] x D3[c]
    T = a1[0][:, None, None] * c[0][None] + a1[1][:, None, None] * c[1][None] + a1[2][:, None, None] * c[2][None]
    T = T.reshape(64, n)  # T[a, b, c] = det[D1[a], D2[b], D3[c]]
    b = np.empty((20, n))
    for (pos, idx), size in zip(_GROUPS, (1, 3, 6), strict=True):
        t = T[idx]
        b[pos] = t if size == 1 else t.reshape(-1, size, n).sum(axis=1) / size
    return b


def subdivide_columns(D: np.ndarray, levels: int = 1) -> np.ndarray:
    """Jacobian columns on the children after ``levels`` red refinements, (3, 3, 4, 8**levels * n), child-major."""
    for _ in range(levels):
        D = np.einsum("cpm,ikmn->ikpcn", RED_CHILDREN, D).reshape(3, 3, 4, -1)
    return D


def _corner_measures(Xs: np.ndarray) -> dict[str, np.ndarray]:
    """Straight-sided measures of each element from its corners (and the mid-edge offsets)."""
    c = Xs[:, :4]
    a, b = TET_EDGES[:, 0], TET_EDGES[:, 1]
    E = c[:, b] - c[:, a]  # (3, 6, n) edge vectors a -> b, TET_EDGES order: 01 12 02 03 13 23
    L = _norm(E)
    js = _dot(E[:, 0], _cross(E[:, 2], E[:, 3]))
    maxprod = L[_NODE_EDGES].prod(axis=1).max(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sj = np.where(maxprod > 0.0, SQRT2 * js / np.maximum(maxprod, np.abs(js)), 0.0)
    # outward face normals in TET_FACES order: S1 (0,2,1), S2 (0,1,3), S3 (1,2,3), S4 (0,3,2)
    N = _cross(E[:, [2, 0, 1, 3]], E[:, [0, 3, 4, 2]])
    twice_area = _norm(N).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        aspect = _ASPECT_COEF * L.max(axis=0) * twice_area / np.abs(js)
    aspect = np.where(np.isfinite(aspect), np.minimum(aspect, CAP), CAP)
    nf, ng = N[:, _EDGE_FACES[:, 0]], N[:, _EDGE_FACES[:, 1]]
    dihedral = 180.0 - np.degrees(np.arctan2(_norm(_cross(nf, ng)), _dot(nf, ng)))
    dev = _norm(Xs[:, 4:] - 0.5 * (c[:, a] + c[:, b]))
    with np.errstate(divide="ignore", invalid="ignore"):
        cdev = np.where(L > 0.0, dev / np.where(L > 0.0, L, 1.0), np.where(dev > 0.0, CAP, 0.0))
    # Verdict's TET10 normaliser: edge length along the two half-segments through the mid-edge node
    half = _norm(Xs[:, 4:] - c[:, a]) + _norm(c[:, b] - Xs[:, 4:])
    maxprod_c = half[_NODE_EDGES].prod(axis=1).max(axis=0)
    return {
        "jac_s": js, "maxprod": maxprod, "maxprod_c": maxprod_c, "sj": sj, "aspect": aspect,
        "emin": L.min(axis=0), "emax": L.max(axis=0),
        "dmin": dihedral.min(axis=0), "dmax": dihedral.max(axis=0), "cdev": cdev.max(axis=0),
    }


#: Per-element raw quantities every backend returns (``quality_gpu`` uses the same order).
RAW_KEYS = ("jac_s", "maxprod", "maxprod_c", "bmin", "bmax", "bcorner", "volume", "sj", "aspect", "emin", "emax", "dmin", "dmax", "cdev")


def _raw_chunk(Xs: np.ndarray, subdivide: int) -> dict[str, np.ndarray]:
    n = Xs.shape[-1]
    D = jacobian_columns(Xs)
    b0 = bezier_coefficients(D)
    out = _corner_measures(Xs)
    out["volume"] = b0.sum(axis=0) / 120.0  # (1/6) * mean of the 20 coefficients: exact curved volume
    b = b0[:, None, :] if subdivide == 0 else bezier_coefficients(subdivide_columns(D, subdivide)).reshape(20, -1, n)
    out["bmin"] = b.min(axis=(0, 1))
    out["bmax"] = b.max(axis=(0, 1))
    out["bcorner"] = b[_CORNER_COEF].min(axis=(0, 1))
    return out


def _parallel(fn, n: int, chunk: int, threads: int) -> None:
    """Call ``fn(i0, i1)`` over ``range(n)`` in chunks, on ``threads`` threads (numpy releases the GIL)."""
    starts = range(0, n, chunk)
    if threads > 1 and n > chunk:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(lambda i0: fn(i0, min(n, i0 + chunk)), starts))
    else:
        for i0 in starts:
            fn(i0, min(n, i0 + chunk))


def _cpu_raw(nodes: np.ndarray, tets: np.ndarray, subdivide: int, threads: int) -> dict[str, np.ndarray]:
    n = len(tets)
    out = {k: np.empty(n) for k in RAW_KEYS}
    nodes_t = np.ascontiguousarray(nodes.T)

    def work(i0: int, i1: int) -> None:
        r = _raw_chunk(nodes_t[:, tets[i0:i1].T], subdivide)
        for k in RAW_KEYS:
            out[k][i0:i1] = r[k]

    chunk = CPU_CHUNK if threads == 1 else CPU_CHUNK_THREADED
    _parallel(work, n, max(64, chunk // 8**subdivide), threads)
    return out


def _check_mesh(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tets = np.asarray(mesh.tets)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or tets.ndim != 2 or tets.shape[1] != 10:
        raise MeshError("mesh quality needs nodes (n, 3) and TET10 tets (n, 10)", code="bad_mesh_arrays")
    if len(tets) and (tets.min() < 0 or tets.max() >= len(nodes)):
        raise MeshError("tets reference nodes that do not exist", code="bad_mesh_arrays")
    return nodes, tets


def _check_backend(backend: str, subdivide: int) -> None:
    if backend not in ("cpu", "gpu"):
        raise InputError(f"unknown backend {backend!r}", hint="use 'cpu' or 'gpu'")
    if not 0 <= subdivide <= 3:
        raise InputError(f"subdivide must be 0..3, got {subdivide}", hint="each level costs 8x; 1 is usually enough")


def raw_measures(
    mesh: Mesh, *, subdivide: int = 0, backend: Backend = "cpu", threads: int | None = None, device: str | None = None
) -> dict[str, np.ndarray]:
    """Per-element raw quantities (``RAW_KEYS``): Bezier bounds, corner Jacobian, shape measures."""
    _check_backend(backend, subdivide)
    nodes, tets = _check_mesh(mesh)
    if backend == "gpu":
        from fea.mesh import quality_gpu

        return quality_gpu.raw_measures(nodes, tets, subdivide=subdivide, device=device)
    return _cpu_raw(nodes, tets, subdivide, DEFAULT_THREADS if threads is None else max(1, int(threads)))


def _ratios(raw: dict[str, np.ndarray], tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scale, min ratio, max ratio and level state from raw quantities."""
    jref = raw["maxprod"] / SQRT2
    scale = np.where(raw["jac_s"] > tol * jref, raw["jac_s"], jref)
    scale = np.where(scale > 0.0, scale, 1.0)  # zero-size element: every coefficient is zero as well
    state = np.where(
        raw["bmin"] > tol * jref, STATE_VALID, np.where(raw["bcorner"] <= tol * jref, STATE_INVERTED, STATE_UNCERTAIN)
    ).astype(np.int8)
    return scale, raw["bmin"] / scale, raw["bmax"] / scale, state


def _refine_chunk(Xs: np.ndarray, jref: np.ndarray, depth: int, tol: float) -> tuple[np.ndarray, np.ndarray]:
    n = Xs.shape[-1]
    D = jacobian_columns(Xs)
    owner = np.arange(n)
    lower = np.full(n, np.inf)
    inverted = np.zeros(n, dtype=bool)
    unresolved = np.zeros(n, dtype=bool)
    for level in range(depth + 1):
        b = bezier_coefficients(D)
        lo = b.min(axis=0)
        t = tol * jref[owner]
        inverted[owner[b[_CORNER_COEF].min(axis=0) <= t]] = True
        positive = lo > t
        last = level == depth
        done = positive | inverted[owner] | last
        np.minimum.at(lower, owner[done], lo[done])
        if last:
            unresolved[owner[~positive & ~inverted[owner]]] = True
        keep = ~done
        if not keep.any():
            break
        D = subdivide_columns(D[..., keep], 1)
        owner = np.tile(owner[keep], 8)
    state = np.where(inverted, STATE_INVERTED, np.where(unresolved, STATE_UNCERTAIN, STATE_VALID)).astype(np.int8)
    return lower, state


def _refine(nodes: np.ndarray, tets: np.ndarray, jref: np.ndarray, depth: int, tol: float, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive subdivision of undecided elements: (tighter lower bound, state) per element.

    A piece whose coefficients are all positive is done; a piece with a non-positive corner value
    (an exact value of ``det J``) proves the element inverted; the rest split into eight, up to
    ``depth`` levels. The lower bound is the minimum over a set of pieces that covers the element.
    """
    n = len(tets)
    lower, state = np.empty(n), np.empty(n, dtype=np.int8)
    nodes_t = np.ascontiguousarray(nodes.T)

    def work(i0: int, i1: int) -> None:
        lower[i0:i1], state[i0:i1] = _refine_chunk(nodes_t[:, tets[i0:i1].T], jref[i0:i1], depth, tol)

    _parallel(work, n, max(1, REFINE_PIECES // 8**depth), threads)
    return lower, state


# ------------------------------------------------------------------------------ public measures


def jacobian_bounds(
    mesh: Mesh, *, subdivide: int = 0, backend: Backend = "cpu", threads: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Certified (min, max) of ``det J`` over each element, divided by its straight-sided Jacobian.

    ``min_ratio <= det J(x) / J_corner <= max_ratio`` holds at every point of the element (see the
    module docstring for why). Both are exactly 1 for a straight-sided element. ``subdivide``
    (0..3) applies that many uniform red refinements, which tightens both bounds (2-6x per level
    in the measured case) at 8x the cost. Elements with inverted or flat corners are scaled by ``J_ref``
    instead of their corner Jacobian; the signs of both ratios are still those of the bounds.
    """
    raw = raw_measures(mesh, subdivide=subdivide, backend=backend, threads=threads)
    _, rmin, rmax, _ = _ratios(raw, JACOBIAN_ZERO_TOL)
    return rmin, rmax


def scaled_jacobian(mesh: Mesh, *, curved: bool = False, backend: Backend = "cpu") -> np.ndarray:
    """Verdict's scaled Jacobian per element, 1 for a regular tetrahedron.

    Definition (Verdict ``tet_scaled_jacobian``): ``sqrt(2) * J / max_i(product of the three edge
    lengths at corner i)``, with the denominator raised to ``|J|`` if smaller. ``curved=False`` uses
    the corner Jacobian and chord lengths (the straight-sided measure). ``curved=True`` follows
    Verdict's TET10 definition (edge lengths along the two half-segments through each mid-edge
    node) but replaces its minimum of ``det J`` over the ten nodes by the certified minimum over the
    whole element, so it is a guaranteed lower bound on Verdict's TET10 value.

    Range: [-1, 1] for ``curved=False``. For ``curved=True`` only the magnitude is limited, to
    ``sqrt(2)``; badly folded elements go below -1.
    """
    raw = raw_measures(mesh, backend=backend)
    if not curved:
        return raw["sj"]
    return _curved_sj(raw["bmin"], raw["maxprod_c"])


def _curved_sj(bmin: np.ndarray, maxprod: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        v = SQRT2 * bmin / np.maximum(maxprod, np.abs(bmin))
    return np.where(maxprod > 0.0, v, 0.0)


def aspect_ratio(mesh: Mesh) -> np.ndarray:
    """Verdict's tetrahedron aspect ratio ``L_max / (2 sqrt(6) r_in)`` from the corners; 1 is regular, ``CAP`` if flat."""
    nodes, tets = _check_mesh(mesh)
    return _corner_measures(element_coords(nodes, tets))["aspect"]


def edge_lengths(mesh: Mesh) -> np.ndarray:
    """Corner-to-corner (chord) length of the six edges of each element, in ``TET_EDGES`` order, (n, 6) m."""
    nodes, tets = _check_mesh(mesh)
    return np.linalg.norm(nodes[tets[:, TET_EDGES[:, 1]]] - nodes[tets[:, TET_EDGES[:, 0]]], axis=-1)


def dihedral_angles(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Smallest and largest of the six dihedral angles of each (straight-sided) element, in degrees."""
    nodes, tets = _check_mesh(mesh)
    m = _corner_measures(element_coords(nodes, tets))
    return m["dmin"], m["dmax"]


def curvature_deviation(mesh: Mesh) -> np.ndarray:
    """Distance of each mid-edge node from its chord midpoint over the chord length, (n, 6), ``TET_EDGES`` order."""
    nodes, tets = _check_mesh(mesh)
    a, b = nodes[tets[:, TET_EDGES[:, 0]]], nodes[tets[:, TET_EDGES[:, 1]]]
    L = np.linalg.norm(b - a, axis=-1)
    dev = np.linalg.norm(nodes[tets[:, 4:]] - 0.5 * (a + b), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(L > 0.0, dev / np.where(L > 0.0, L, 1.0), np.where(dev > 0.0, CAP, 0.0))


def element_measures(
    mesh: Mesh,
    *,
    backend: Backend = "cpu",
    refine_depth: int = 3,
    subdivide: int = 0,
    zero_tol: float = JACOBIAN_ZERO_TOL,
    threads: int | None = None,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Every per-element measure, as arrays of length ``n_tets``.

    Keys: ``jacobian_ratio_min``/``_max`` (certified bounds, see ``jacobian_bounds``; the minimum is
    refined adaptively up to ``refine_depth`` levels where it is not positive), ``jacobian_state``
    (0 valid, 1 uncertain, 2 inverted), ``scaled_jacobian`` (corners), ``scaled_jacobian_curved``
    (certified lower bound), ``aspect_ratio``, ``edge_min``/``edge_max`` (m), ``dihedral_min_deg``/
    ``dihedral_max_deg``, ``curvature_deviation`` (largest of the six), ``volume`` (curved, exact,
    m^3) and ``volume_corner`` (straight-sided, m^3). Adaptive refinement runs on the CPU.
    """
    nodes, tets = _check_mesh(mesh)
    raw = raw_measures(mesh, subdivide=subdivide, backend=backend, threads=threads, device=device)
    scale, rmin, rmax, state = _ratios(raw, zero_tol)
    bmin = raw["bmin"].copy()
    todo = np.flatnonzero(state == STATE_UNCERTAIN)
    if todo.size and refine_depth > 0:
        jref = raw["maxprod"][todo] / SQRT2
        n_threads = DEFAULT_THREADS if threads is None else max(1, int(threads))
        lower, st = _refine(nodes, tets[todo], jref, refine_depth, zero_tol, n_threads)
        better = lower > bmin[todo]
        bmin[todo[better]] = lower[better]
        state[todo] = st
        rmin = bmin / scale
        log.debug("refined %d undecided elements: %d valid, %d inverted, %d uncertain", todo.size,
                  int((st == STATE_VALID).sum()), int((st == STATE_INVERTED).sum()), int((st == STATE_UNCERTAIN).sum()))
    return {
        "jacobian_ratio_min": rmin,
        "jacobian_ratio_max": rmax,
        "jacobian_state": state,
        "scaled_jacobian": raw["sj"],
        "scaled_jacobian_curved": _curved_sj(bmin, raw["maxprod_c"]),
        "aspect_ratio": raw["aspect"],
        "edge_min": raw["emin"],
        "edge_max": raw["emax"],
        "dihedral_min_deg": raw["dmin"],
        "dihedral_max_deg": raw["dmax"],
        "curvature_deviation": raw["cdev"],
        "volume": raw["volume"],
        "volume_corner": raw["jac_s"] / 6.0,
    }


# ----------------------------------------------------------------------------- the report model


class QualityThresholds(BaseModel):
    """Gate limits. Every value is a suggestion for the owner to review."""

    model_config = ConfigDict(extra="forbid")

    jacobian_refine_depth: int = Field(3, ge=0, le=6, description="adaptive subdivision levels for undecided elements")
    jacobian_zero_tol: float = Field(JACOBIAN_ZERO_TOL, ge=0.0, description="bound / J_ref at or below this is zero")
    min_jacobian_ratio: float = Field(0.1, description="warn below: curved det J under 10% of straight (Gmsh HighOrderThresholdMin)")
    max_jacobian_ratio: float = Field(2.0, description="warn above: curved det J over twice straight (Gmsh HighOrderThresholdMax)")
    min_scaled_jacobian: float = Field(0.1, description="warn below, on the curved scaled Jacobian bound")
    poor_scaled_jacobian: float = Field(0.2, description="an element below this curved scaled Jacobian is poor")
    max_poor_fraction: float = Field(0.001, description="warn when more than this fraction of elements is poor")
    max_aspect_ratio: float = Field(10.0, description="warn above (Verdict aspect ratio, 1 is regular)")
    min_dihedral_deg: float = Field(5.0, description="warn below")
    max_dihedral_deg: float = Field(170.0, description="warn above")
    max_curvature_deviation: float = Field(0.1, description="warn above: mid-node offset over chord length")


class MeasureSummary(BaseModel):
    """Distribution of one per-element measure."""

    model_config = ConfigDict(extra="forbid")

    name: str
    unit: str = ""
    n: int
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    percentiles: dict[str, float] = Field(default_factory=dict)  # "p0.1", "p1", ... "p99.9"
    hist_edges: list[float] = Field(default_factory=list)
    hist_counts: list[int] = Field(default_factory=list)
    n_below: int = 0  # values below the first edge
    n_above: int = 0  # values above the last edge


class ElementReport(BaseModel):
    """One element, for the worst-element list."""

    model_config = ConfigDict(extra="forbid")

    id: int  # 0-based row of Mesh.tets
    body: int
    centroid: list[float]  # m, mean of the four corners
    state: str
    jacobian_ratio_min: float
    scaled_jacobian: float
    scaled_jacobian_curved: float
    aspect_ratio: float
    dihedral_min_deg: float
    dihedral_max_deg: float
    curvature_deviation: float
    reasons: list[str] = Field(default_factory=list)


class BodyQuality(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: int
    n_tets: int
    volume: float  # m^3, curved
    n_invalid: int
    n_poor: int
    jacobian_ratio_min: float
    scaled_jacobian_min: float  # curved bound
    aspect_ratio_max: float
    dihedral_min_deg: float
    dihedral_max_deg: float
    curvature_deviation_max: float


class FaceQuality(BaseModel):
    model_config = ConfigDict(extra="forbid")

    face: int
    n_tris: int
    area: float  # m^2, flat triangles from the corners
    n_tets: int  # distinct elements touching the face
    n_invalid: int
    jacobian_ratio_min: float
    scaled_jacobian_min: float  # curved bound, over the touching elements
    curvature_deviation_max: float  # of the triangle edges on the face


class MeshQuality(BaseModel):
    """Quality report of a TET10 mesh (JSON-safe)."""

    model_config = ConfigDict(extra="forbid")

    n_nodes: int
    n_tets: int
    n_tris: int
    n_bodies: int
    n_faces: int
    volume: float  # m^3, exact for the quadratic map
    volume_corner: float  # m^3, straight-sided
    n_valid: int
    n_inverted: int  # state "inverted": inverted, singular or numerically flat
    n_uncertain: int
    n_invalid: int  # inverted + uncertain: the gate fails on these
    n_poor: int  # below thresholds.poor_scaled_jacobian, invalid elements included
    backend: str
    measures: dict[str, MeasureSummary]
    worst: list[ElementReport]
    bodies: list[BodyQuality]
    faces: list[FaceQuality]
    checks: list[Check]
    thresholds: QualityThresholds
    timings: dict[str, float] = Field(default_factory=dict)  # seconds; the only part that varies between runs


_UNITS = {"edge_length": "m", "dihedral_min_deg": "deg", "dihedral_max_deg": "deg"}
_SUMMARISED = (
    "jacobian_ratio_min", "jacobian_ratio_max", "scaled_jacobian", "scaled_jacobian_curved", "aspect_ratio",
    "dihedral_min_deg", "dihedral_max_deg", "curvature_deviation",
)


def _summary(name: str, v: np.ndarray, edges: tuple[float, ...] | None = None) -> MeasureSummary:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return MeasureSummary(name=name, unit=_UNITS.get(name, ""), n=0)
    if edges is None:  # data-dependent, geometric bins
        lo, hi = float(v.min()), float(v.max())
        edges = tuple(np.geomspace(lo, hi, 11).tolist()) if lo > 0 and hi > lo else (lo, hi if hi > lo else lo + 1.0)
    e = np.asarray(edges, dtype=np.float64)
    counts, _ = np.histogram(np.clip(v, e[0], e[-1]), bins=e)
    below, above = int((v < e[0]).sum()), int((v > e[-1]).sum())
    counts[0] -= below
    counts[-1] -= above
    pct = np.percentile(v, PERCENTILES)
    return MeasureSummary(
        name=name, unit=_UNITS.get(name, ""), n=int(v.size), min=float(v.min()), max=float(v.max()),
        mean=float(v.mean()), percentiles={f"p{p:g}": float(x) for p, x in zip(PERCENTILES, pct, strict=True)},
        hist_edges=[float(x) for x in e], hist_counts=[int(c) for c in counts], n_below=below, n_above=above,
    )


def _unique_edge_lengths(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Chord length of every mesh edge once, found through its mid-edge node (no sort: O(n))."""
    mid = tets[:, 4:].ravel()
    where = np.full(len(nodes), -1, dtype=np.int64)
    where[mid] = np.arange(mid.size)  # one (any) occurrence of each mid-edge node
    sel = where[where >= 0]
    e, k = np.divmod(sel, 6)
    return np.linalg.norm(nodes[tets[e, TET_EDGES[k, 1]]] - nodes[tets[e, TET_EDGES[k, 0]]], axis=1)


def _flat(m: dict[str, np.ndarray], th: QualityThresholds) -> np.ndarray:
    """Elements in the inverted state whose bound is not negative: singular, or positive but within the zero tolerance."""
    return (m["jacobian_state"] == STATE_INVERTED) & (m["jacobian_ratio_min"] >= -th.jacobian_zero_tol)


def _poor(m: dict[str, np.ndarray], th: QualityThresholds) -> np.ndarray:
    """Elements below the poor-quality limit, the invalid ones included (every count of poor elements uses this)."""
    return m["scaled_jacobian_curved"] < th.poor_scaled_jacobian


def _reasons(m: dict[str, np.ndarray], i: int, th: QualityThresholds, flat: bool) -> list[str]:
    out = []
    if flat:
        out.append("jacobian zero to within the tolerance")
    elif m["jacobian_state"][i] != STATE_VALID:
        out.append(f"jacobian {STATE_NAMES[m['jacobian_state'][i]]}")
    if m["jacobian_ratio_min"][i] < th.min_jacobian_ratio:
        out.append("jacobian ratio low")
    if m["jacobian_ratio_max"][i] > th.max_jacobian_ratio:
        out.append("jacobian ratio high")
    if m["scaled_jacobian_curved"][i] < th.min_scaled_jacobian:
        out.append("scaled jacobian low")
    if m["aspect_ratio"][i] > th.max_aspect_ratio:
        out.append("aspect ratio high")
    if m["dihedral_min_deg"][i] < th.min_dihedral_deg:
        out.append("dihedral angle small")
    if m["dihedral_max_deg"][i] > th.max_dihedral_deg:
        out.append("dihedral angle large")
    if m["curvature_deviation"][i] > th.max_curvature_deviation:
        out.append("mid-edge node far from chord midpoint")
    return out


def _rank(m: dict[str, np.ndarray]) -> np.ndarray:
    """Element order from worst to best: inverted, uncertain, then rising curved scaled Jacobian."""
    return np.lexsort((np.arange(len(m["jacobian_state"])), m["scaled_jacobian_curved"], -m["jacobian_state"]))


def _centroids(mesh: Mesh, ids: np.ndarray) -> np.ndarray:
    return mesh.nodes[mesh.tets[ids, :4]].mean(axis=1)


def _where(mesh: Mesh, ids: np.ndarray) -> str:
    ids = np.asarray(ids)[:MESSAGE_IDS]
    cs = _centroids(mesh, ids)
    parts = [f"{int(i)} at ({c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g}) m" for i, c in zip(ids, cs, strict=True)]
    return "elements " + "; ".join(parts)


def _mid_node_checks(mesh: Mesh) -> list[Check]:
    """A failed check when an element edge has two mid nodes, or a node is the middle of two edges; nothing otherwise.

    Two elements that use different mid nodes on a common edge are not joined there: the solution can open a gap.
    Every element is sound by itself, so no other measure here can see it.
    """
    tets = np.asarray(mesh.tets)
    corners = tets[:, TET_EDGES].astype(np.int64)
    pair = (corners.min(axis=2) * len(mesh.nodes) + corners.max(axis=2)).ravel()
    mid = tets[:, 4:].ravel()

    def clashes(keys: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Positions where a key comes with another value than before it."""
        order = np.argsort(keys, kind="stable")
        k, v = keys[order], values[order]
        return order[1:][(k[1:] == k[:-1]) & (v[1:] != v[:-1])]

    of_node = np.full(len(mesh.nodes), -1, dtype=np.int64)
    of_node[mid] = pair
    of_node[tets[:, :4].ravel()] = -1  # a corner cannot be a mid node too
    two_mids, two_edges = clashes(pair, mid), np.flatnonzero(of_node[mid] != pair)
    if not two_mids.size and not two_edges.size:
        return []
    ids = np.unique(np.concatenate([two_mids, two_edges]) // 6)
    return [Check(name="mesh.mid_nodes", status="fail", value=float(ids.size), limit=0.0,
                  message=f"{ids.size} element(s) are not joined to their neighbours along an edge: {two_mids.size} edge(s) have more than one "
                          f"mid node, {two_edges.size} mid node(s) also belong to another edge or are a corner: {_where(mesh, ids)}")]


def _checks(mesh: Mesh, m: dict[str, np.ndarray], th: QualityThresholds, order: np.ndarray | None = None) -> list[Check]:
    n = len(m["jacobian_state"])
    if n == 0:
        return [Check(name="mesh.elements", status="fail", message="the mesh has no elements", value=0.0, limit=1.0)]
    order = _rank(m) if order is None else order
    out: list[Check] = []

    def bad_ids(mask: np.ndarray) -> np.ndarray:
        return order[mask[order]]

    state = m["jacobian_state"]
    invalid = state != STATE_VALID
    rmin = float(m["jacobian_ratio_min"].min())
    if invalid.any():
        n_flat, n_unc = int(_flat(m, th).sum()), int((state == STATE_UNCERTAIN).sum())
        n_inv = int((state == STATE_INVERTED).sum()) - n_flat
        out.append(Check(
            name="mesh.jacobian", status="fail", value=rmin, limit=0.0,
            message=(f"{int(invalid.sum())} of {n} elements have no certified positive Jacobian "
                     f"({n_inv} inverted or singular, {n_flat} flat: a Jacobian within {th.jacobian_zero_tol:g} of the size scale counts as zero, "
                     f"{n_unc} undecided after {th.jacobian_refine_depth} subdivision levels): "
                     f"{_where(mesh, bad_ids(invalid))}"),
        ))
    else:
        corners_ok = m["volume_corner"][int(np.argmin(m["jacobian_ratio_min"]))] > 0.0  # else scaled by J_ref
        scale = "the straight-sided value" if corners_ok else "a regular element's value (its corners alone are inverted or flat)"
        out.append(Check(name="mesh.jacobian", status="pass", value=rmin, limit=0.0,
                         message=f"all {n} elements have a certified positive Jacobian; the smallest bound is {rmin:.3g} of {scale}"))

    def limit_check(name: str, values: np.ndarray, limit: float, low: bool, what: str) -> None:
        mask = values < limit if low else values > limit
        worst = float(values.min() if low else values.max())
        if mask.any():
            out.append(Check(name=name, status="warn", value=worst, limit=limit,
                             message=f"{int(mask.sum())} of {n} elements have {what} {'below' if low else 'above'} {limit:g} "
                                     f"(worst {worst:.4g}): {_where(mesh, bad_ids(mask))}"))
        else:
            out.append(Check(name=name, status="pass", value=worst, limit=limit,
                             message=f"{what}: worst {worst:.4g}, limit {limit:g}"))

    limit_check("mesh.jacobian_ratio_min", m["jacobian_ratio_min"], th.min_jacobian_ratio, True, "a curved/straight Jacobian ratio")
    limit_check("mesh.jacobian_ratio_max", m["jacobian_ratio_max"], th.max_jacobian_ratio, False, "a curved/straight Jacobian ratio")
    limit_check("mesh.scaled_jacobian_min", m["scaled_jacobian_curved"], th.min_scaled_jacobian, True, "a curved scaled Jacobian")
    poor = _poor(m, th)
    frac = float(poor.sum()) / n
    out.append(Check(
        name="mesh.poor_fraction", status="warn" if frac > th.max_poor_fraction else "pass", value=frac, limit=th.max_poor_fraction,
        message=f"{int(poor.sum())} of {n} elements ({100 * frac:.3g}%) have a curved scaled Jacobian below {th.poor_scaled_jacobian:g}",
    ))
    limit_check("mesh.aspect_ratio_max", m["aspect_ratio"], th.max_aspect_ratio, False, "an aspect ratio")
    limit_check("mesh.dihedral_min", m["dihedral_min_deg"], th.min_dihedral_deg, True, "a dihedral angle (deg)")
    limit_check("mesh.dihedral_max", m["dihedral_max_deg"], th.max_dihedral_deg, False, "a dihedral angle (deg)")
    limit_check("mesh.curvature_deviation_max", m["curvature_deviation"], th.max_curvature_deviation, False, "a mid-node offset ratio")
    return out + _mid_node_checks(mesh)


def quality_checks(
    mesh: Mesh, *, thresholds: QualityThresholds | None = None, backend: Backend = "cpu", threads: int | None = None
) -> list[Check]:
    """The mesh quality gate: ``fail`` on any element without a certified positive Jacobian, ``warn`` on other limits."""
    th = thresholds or QualityThresholds()
    m = element_measures(mesh, backend=backend, refine_depth=th.jacobian_refine_depth,
                         zero_tol=th.jacobian_zero_tol, threads=threads)
    return _checks(mesh, m, th)


def _grouped(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unique keys, sort order, group starts) for ``ufunc.reduceat`` over ``values[order]``."""
    order = np.argsort(keys, kind="stable")
    uk, start = np.unique(keys[order], return_index=True)
    return uk, order, start


def mesh_quality(
    mesh: Mesh,
    *,
    backend: Backend = "cpu",
    thresholds: QualityThresholds | None = None,
    threads: int | None = None,
    device: str | None = None,
) -> MeshQuality:
    """Full quality report: counts, volumes, distributions, worst elements, per-body and per-face summaries, the gate."""
    th = thresholds or QualityThresholds()
    t0 = time.perf_counter()
    nodes, tets = _check_mesh(mesh)
    m = element_measures(mesh, backend=backend, refine_depth=th.jacobian_refine_depth,
                         zero_tol=th.jacobian_zero_tol, threads=threads, device=device)
    t1 = time.perf_counter()
    n = len(tets)
    state = m["jacobian_state"]
    poor = _poor(m, th)
    flat = _flat(m, th)
    invalid = state != STATE_VALID

    measures = {k: _summary(k, m[k], HISTOGRAM_EDGES.get(k)) for k in _SUMMARISED}
    measures["edge_length"] = _summary("edge_length", _unique_edge_lengths(nodes, tets) if n else np.empty(0))

    order = _rank(m)
    worst: list[ElementReport] = []
    if n:
        ids = order[:WORST_COUNT]
        cents = _centroids(mesh, ids)
        for i, c in zip(ids.tolist(), cents, strict=True):
            worst.append(ElementReport(
                id=i, body=int(mesh.tet_body[i]), centroid=[float(x) for x in c], state=STATE_NAMES[int(state[i])],
                jacobian_ratio_min=float(m["jacobian_ratio_min"][i]), scaled_jacobian=float(m["scaled_jacobian"][i]),
                scaled_jacobian_curved=float(m["scaled_jacobian_curved"][i]), aspect_ratio=float(m["aspect_ratio"][i]),
                dihedral_min_deg=float(m["dihedral_min_deg"][i]), dihedral_max_deg=float(m["dihedral_max_deg"][i]),
                curvature_deviation=float(m["curvature_deviation"][i]), reasons=_reasons(m, i, th, bool(flat[i])),
            ))

    bodies: list[BodyQuality] = []
    if n:
        body = np.asarray(mesh.tet_body)
        cols = {
            "n_tets": (np.ones(n), np.add), "volume": (m["volume"], np.add), "n_invalid": (invalid.astype(float), np.add),
            "n_poor": (poor.astype(float), np.add), "jacobian_ratio_min": (m["jacobian_ratio_min"], np.minimum),
            "scaled_jacobian_min": (m["scaled_jacobian_curved"], np.minimum), "aspect_ratio_max": (m["aspect_ratio"], np.maximum),
            "dihedral_min_deg": (m["dihedral_min_deg"], np.minimum), "dihedral_max_deg": (m["dihedral_max_deg"], np.maximum),
            "curvature_deviation_max": (m["curvature_deviation"], np.maximum),
        }
        uk, by_body, start = _grouped(body)
        red = {k: op.reduceat(v[by_body], start) for k, (v, op) in cols.items()}
        for j, b in enumerate(uk.tolist()):
            row = {k: float(red[k][j]) for k in cols}
            for k in ("n_tets", "n_invalid", "n_poor"):
                row[k] = round(row[k])
            bodies.append(BodyQuality(body=int(b), **row))

    faces: list[FaceQuality] = []
    if mesh.n_tris:
        tf = np.asarray(mesh.tri_face)
        area, _ = mesh.tri_areas_normals()
        tris = np.asarray(mesh.tris)
        ta, tb = tris[:, [0, 1, 2]], tris[:, [1, 2, 0]]
        L = np.linalg.norm(nodes[tb] - nodes[ta], axis=-1)
        dev = np.linalg.norm(nodes[tris[:, 3:]] - 0.5 * (nodes[ta] + nodes[tb]), axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tdev = np.where(L > 0, dev / np.where(L > 0, L, 1.0), np.where(dev > 0, CAP, 0.0)).max(axis=1)
        tt = np.asarray(mesh.tri_tet)
        for f in np.unique(tf).tolist():
            sel = np.flatnonzero(tf == f)
            el = np.unique(tt[sel])
            faces.append(FaceQuality(
                face=int(f), n_tris=int(sel.size), area=float(area[sel].sum()), n_tets=int(el.size),
                n_invalid=int(invalid[el].sum()), jacobian_ratio_min=float(m["jacobian_ratio_min"][el].min()),
                scaled_jacobian_min=float(m["scaled_jacobian_curved"][el].min()), curvature_deviation_max=float(tdev[sel].max()),
            ))

    checks = _checks(mesh, m, th, order)
    t2 = time.perf_counter()
    return MeshQuality(
        n_nodes=len(nodes), n_tets=n, n_tris=mesh.n_tris, n_bodies=len(np.unique(mesh.tet_body)),
        n_faces=len(np.unique(mesh.tri_face)), volume=float(m["volume"].sum()), volume_corner=float(m["volume_corner"].sum()),
        n_valid=int((state == STATE_VALID).sum()), n_inverted=int((state == STATE_INVERTED).sum()),
        n_uncertain=int((state == STATE_UNCERTAIN).sum()), n_invalid=int(invalid.sum()), n_poor=int(poor.sum()),
        backend=backend, measures=measures, worst=worst, bodies=bodies, faces=faces, checks=checks, thresholds=th,
        timings={"element_measures": t1 - t0, "summaries": t2 - t1},
    )


# ------------------------------------------------------------------------------ VTK cross-check


def verdict_scaled_jacobian(mesh: Mesh, *, linear: bool = False) -> np.ndarray:
    """The same mesh through VTK's Verdict-based ``vtkMeshQuality`` (scaled Jacobian), as an independent cross-check.

    ``linear=False`` passes VTK_QUADRATIC_TETRA cells. Verdict's TET10 path evaluates ``det J`` at
    the ten nodes only (corners and mid-edge nodes) and divides the smallest value by the edge-length
    product taken along the half-segments through the mid-edge nodes, so it sees curvature only where it happens to sample: an inversion
    between nodes (inside a face or the volume) is invisible to it, and its value is never below
    ``scaled_jacobian(curved=True)``. On straight-sided elements it equals the corner measure.
    ``linear=True`` passes the corners as VTK_TETRA cells (the classic straight-sided measure).
    """
    try:
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
        from vtkmodules.vtkFiltersVerdict import vtkMeshQuality
    except ImportError as exc:  # pragma: no cover - vtk is pinned
        raise ToolMissingError("VTK is not importable", hint="vtk==9.7.2 is pinned in pyproject.toml") from exc

    nodes, tets = _check_mesh(mesh)
    conn = (tets[:, :4] if linear else tets).astype(np.int64)
    npc = conn.shape[1]
    grid = vtkUnstructuredGrid()
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(nodes), deep=True))
    grid.SetPoints(pts)
    cells = vtkCellArray()
    offsets = np.arange(0, (len(conn) + 1) * npc, npc, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(conn.ravel().copy(), deep=True))
    cell_type = 10 if linear else 24  # VTK_TETRA, VTK_QUADRATIC_TETRA
    grid.SetCells(cell_type, cells)
    q = vtkMeshQuality()
    q.SetTetQualityMeasureToScaledJacobian()
    q.SetInputData(grid)
    q.Update()
    from vtkmodules.util.numpy_support import vtk_to_numpy

    return np.asarray(vtk_to_numpy(q.GetOutput().GetCellData().GetArray("Quality")), dtype=np.float64).copy()
