"""Queries on results: extremes and where they are, point probes, face and volume integrals, summaries.

Functions take a ``Mesh`` and plain arrays (node values ``(n_nodes, ...)``) or a ``ResultSet``; they
never read files. Fields are interpolated with the TET10/TRI6 shape functions, so a probe or an
integral sees the same field the solver produced.
"""

from __future__ import annotations

import logging
import math
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from fea.core.errors import FeaError, InputError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.results import FIELD_UNITS, ResultSet, ResultStep
from fea.fem.elemgeom import tet_jacobian_det, tri_geometry
from fea.fem.shape import tet10_grad, tet10_shape, tet_rule_degree, tri_rule_degree
from fea.results import derive
from fea.results.loads import critical_load
from fea.results.singular import (
    SHARP_EDGE_ANGLE_DEG,
    SLIDING_SUPPORT_SAFE_ANGLE_DEG,
    edge_support_nodes,
    singular_reasons,
)

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants
#: Midside nodes within this fraction of the mesh size of their edge midpoint count as straight.
STRAIGHT_TOL_REL = 1.0e-12
#: A point is inside an element when every barycentric coordinate is >= -this.
LOCATOR_INSIDE_TOL = 1.0e-9
#: Element bounding boxes are padded by this fraction of the mesh diagonal.
LOCATOR_PAD_REL = 1.0e-9
#: Grid cell edge, per axis, as a multiple of the median element bounding-box size along that axis.
LOCATOR_CELL_FACTOR = 0.6
#: At most this many grid cells per element (bounds memory on strongly graded meshes).
LOCATOR_MAX_CELLS_PER_TET = 4.0
#: Curved elements are tried by Newton only when their corner-tetrahedron guess is within this
#: barycentric distance (a valid TET10 bulges far less than this).
CURVED_AFFINE_SLACK = 0.5
#: Newton inverse map of curved elements: iteration cap and step tolerance in reference coordinates.
NEWTON_MAX_ITER = 30
NEWTON_TOL = 1.0e-14
#: Points located per batch (bounds memory).
LOCATOR_CHUNK = 32768
#: Quadrature degree for face integrals (TRI6 field x curved surface Jacobian).
FACE_QUAD_DEGREE = 4
#: Elements per batch in volume quadrature.
VOLUME_CHUNK = 20000
#: Load balance, of forces and of moments: relative imbalance above this is reported as a warning in the summary.
LOAD_BALANCE_WARN = 1.0e-3
#: Net forces below this share of what the supports carry count as none: a part that is only heated pushes its supports
#: against each other, and a relative balance of what is left would only compare round-off.
NET_FORCE_FLOOR = 1.0e-6
#: Heat balance from recovered nodal fluxes is approximate; above this relative imbalance it is flagged.
HEAT_BALANCE_WARN = 0.05
#: A heat balance from ``reaction_heat`` closes to solver accuracy; above this relative imbalance it is flagged.
REACTION_HEAT_BALANCE_WARN = 1.0e-3
#: Heat flows below this (W) count as none: a relative balance of them would only compare round-off.
HEAT_FLOW_FLOOR = 1.0e-9
#: Step ``meta`` in the summary: a list of more values than this (nested ones counted) is left out and named.
SUMMARY_META_LIST_MAX = 20

Kind = Literal["max", "min", "abs_max"]
_MODE_KINDS = ("mode", "buckling_mode")


# ------------------------------------------------------------------ helpers
def _js(x: Any) -> Any:
    """Make a value JSON-safe: numpy to Python, NaN and infinity to None."""
    if isinstance(x, dict):
        return {str(k): _js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, np.ndarray):
        return _js(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _mesh_size(mesh: Mesh) -> float:
    lo, hi = mesh.bbox()
    return float(np.linalg.norm(hi - lo)) or 1.0


_STRAIGHT_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def straight_elements(mesh: Mesh) -> np.ndarray:
    """True for each tetrahedron whose midside nodes sit on their straight edge midpoints (read-only).

    Cached per mesh while its ``nodes`` and ``tets`` arrays are the same objects; mesh arrays are
    treated as immutable, so do not edit them in place.
    """
    hit = _STRAIGHT_CACHE.get(mesh)
    if hit is not None and hit[0]() is mesh.nodes and hit[1]() is mesh.tets:
        return hit[2]
    nodes, tets = mesh.nodes, mesh.tets
    mid = 0.5 * (nodes[tets[:, TET_EDGES[:, 0]]] + nodes[tets[:, TET_EDGES[:, 1]]])
    dev = np.abs(nodes[tets[:, 4:]] - mid).max(axis=(1, 2)) if mesh.n_tets else np.zeros(0)
    out = dev <= STRAIGHT_TOL_REL * _mesh_size(mesh)
    out.flags.writeable = False
    _STRAIGHT_CACHE[mesh] = (weakref.ref(nodes), weakref.ref(tets), out)
    return out


def _node_mask(mesh: Mesh, faces=None, bodies=None) -> np.ndarray | None:
    if faces is None and bodies is None:
        return None
    mask = np.zeros(mesh.n_nodes, dtype=bool)
    if faces is not None:
        mask[mesh.face_nodes(faces)] = True
    if bodies is not None:
        ids = np.atleast_1d(np.asarray(bodies, dtype=np.int32))
        missing = np.setdiff1d(ids, mesh.tet_body)
        if missing.size:
            raise InputError(f"the mesh has no body {missing.tolist()}", code="unknown_body")
        bmask = np.zeros(mesh.n_nodes, dtype=bool)
        bmask[mesh.tets[mesh.body_tets(ids)].reshape(-1)] = True
        mask = bmask if faces is None else (mask & bmask)
    return mask


def node_faces(mesh: Mesh, node: int) -> list[int]:
    """CAD face ids of the boundary triangles that contain this node (empty for interior nodes)."""
    hit = np.any(mesh.tris == node, axis=1)
    return sorted({int(f) for f in mesh.tri_face[hit]})


def node_bodies(mesh: Mesh, node: int) -> list[int]:
    """Body ids of the elements that contain this node."""
    hit = np.any(mesh.tets == node, axis=1)
    return sorted({int(b) for b in mesh.tet_body[hit]})


def _location(mesh: Mesh, node: int) -> dict[str, Any]:
    return {"node": int(node), "coordinates": mesh.nodes[node].tolist(), "faces": node_faces(mesh, node),
            "bodies": node_bodies(mesh, node)}


def _scalar_nodes(mesh: Mesh, values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (mesh.n_nodes,):
        raise InputError(f"expected one value per node ({mesh.n_nodes}); got shape {v.shape}",
                         hint="pass a scalar field, e.g. derive.field(step, 'stress.von_mises')")
    return v


def _ranked(v: np.ndarray, kind: Kind) -> np.ndarray:
    """Keys whose descending order is the order of interest; NaN goes last."""
    if kind == "max":
        key = v.copy()
    elif kind == "min":
        key = -v
    elif kind == "abs_max":
        key = np.abs(v)
    else:
        raise InputError(f"unknown kind '{kind}'", hint="choices: max, min, abs_max")
    key[np.isnan(key)] = -np.inf
    return key


# ----------------------------------------------------------------- extremes
def extreme(mesh: Mesh, values: np.ndarray, *, kind: Kind = "max", faces=None, bodies=None) -> dict[str, Any]:
    """The largest (or smallest) nodal value, its node, coordinates, and CAD faces and bodies. JSON-safe."""
    out = top_n(mesh, values, 1, kind=kind, faces=faces, bodies=bodies)
    if not out:
        raise InputError("no node with a finite value in the selection")
    return out[0]


def top_n(mesh: Mesh, values: np.ndarray, n: int = 10, *, kind: Kind = "max", faces=None, bodies=None,
          min_separation: float | None = None) -> list[dict[str, Any]]:
    """The ``n`` most extreme nodes, best first. ``min_separation`` (m) keeps distinct hot spots apart."""
    v = _scalar_nodes(mesh, values)
    key = _ranked(v, kind)
    mask = _node_mask(mesh, faces, bodies)
    if mask is not None:
        key[~mask] = -np.inf
    key[~np.isfinite(v)] = -np.inf
    order = np.argsort(-key, kind="stable")
    order = order[np.isfinite(key[order])]
    if min_separation:
        from scipy.spatial import cKDTree

        tree = cKDTree(mesh.nodes[order])
        alive = np.ones(order.size, dtype=bool)
        picked = []
        i = 0
        while len(picked) < n and i < order.size:
            if alive[i]:
                picked.append(order[i])
                alive[tree.query_ball_point(mesh.nodes[order[i]], min_separation)] = False
            i += 1
        chosen = np.asarray(picked, dtype=np.int64)
    else:
        chosen = order[:n]
    return [_js({"value": float(v[i]), "kind": kind, "rank": r + 1, **_location(mesh, int(i))}) for r, i in enumerate(chosen)]


# ------------------------------------------------------------ point location
@dataclass(frozen=True)
class Located:
    """Where points fell: element (-1 outside), reference coordinates, and a found flag."""

    tet: np.ndarray  # (m,) int64
    xi: np.ndarray  # (m, 3)
    found: np.ndarray  # (m,) bool

    @property
    def outside(self) -> np.ndarray:
        return np.flatnonzero(~self.found)


class PointLocator:
    """Finds the TET10 element containing arbitrary points; build once per mesh, reuse across calls.

    A uniform grid over the elements' Bezier control-net bounding boxes (which contain curved elements)
    gives candidates; straight elements are inverted exactly, curved ones by Newton on the quadratic map.
    """

    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        X = mesh.nodes[mesh.tets]  # (ne, 10, 3)
        self._X = X
        self._straight = straight_elements(mesh)
        ctrl = X.copy()
        ctrl[:, 4:] = 2.0 * X[:, 4:] - 0.5 * (X[:, TET_EDGES[:, 0]] + X[:, TET_EDGES[:, 1]])
        pad = LOCATOR_PAD_REL * _mesh_size(mesh)
        self._lo = ctrl.min(axis=1) - pad
        self._hi = ctrl.max(axis=1) + pad
        x0 = X[:, 0]
        A = np.stack([X[:, 1] - x0, X[:, 2] - x0, X[:, 3] - x0], axis=2)  # columns = edge vectors
        self._Ainv = np.linalg.inv(A)
        self._build_grid()

    def _build_grid(self) -> None:
        ne = self._lo.shape[0]
        glo, ghi = self._lo.min(axis=0), self._hi.max(axis=0)
        span = np.maximum(ghi - glo, 1e-300)
        # per-axis cell size from the median element box, enlarged if the grid would get too big
        h = LOCATOR_CELL_FACTOR * np.median(self._hi - self._lo, axis=0) if ne else span.copy()
        h = np.maximum(h, 1e-12 * span.max())
        n_cells = float(np.prod(np.maximum(np.ceil(span / h), 1.0)))
        limit = max(LOCATOR_MAX_CELLS_PER_TET * ne, 1.0)
        if n_cells > limit:
            h = h * (n_cells / limit) ** (1.0 / 3.0)
        dims = np.maximum(np.ceil(span / h).astype(np.int64), 1)
        self._origin, self._h, self._dims = glo, h, dims
        i0 = self._cell_ijk(self._lo)
        i1 = self._cell_ijk(self._hi)
        size = i1 - i0 + 1
        cnt = size.prod(axis=1)
        tet_rep = np.repeat(np.arange(ne, dtype=np.int64), cnt)
        local = np.arange(int(cnt.sum()), dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sz = size[tet_rep]
        yz = sz[:, 1] * sz[:, 2]
        ix = i0[tet_rep, 0] + local // yz
        rem = local % yz
        iy = i0[tet_rep, 1] + rem // sz[:, 2]
        iz = i0[tet_rep, 2] + rem % sz[:, 2]
        cell = (ix * dims[1] + iy) * dims[2] + iz
        order = np.argsort(cell, kind="stable")
        self._cell_tets = tet_rep[order]
        self._offsets = np.zeros(int(dims.prod()) + 1, dtype=np.int64)
        np.cumsum(np.bincount(cell, minlength=int(dims.prod())), out=self._offsets[1:])

    def _cell_ijk(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((x - self._origin) / self._h).astype(np.int64), 0, self._dims - 1)

    def locate(self, points: np.ndarray) -> Located:
        """Element and reference coordinates of each point; ``found`` is False outside the mesh."""
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if p.shape[-1] != 3:
            raise InputError(f"points must have shape (m, 3); got {p.shape}")
        m = p.shape[0]
        tet = np.full(m, -1, dtype=np.int64)
        xi = np.full((m, 3), np.nan)
        for s in range(0, m, LOCATOR_CHUNK):
            sl = slice(s, min(s + LOCATOR_CHUNK, m))
            tet[sl], xi[sl] = self._locate_chunk(p[sl])
        return Located(tet=tet, xi=xi, found=tet >= 0)

    def _locate_chunk(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = p.shape[0]
        tet_out = np.full(m, -1, dtype=np.int64)
        xi_out = np.full((m, 3), np.nan)
        in_grid = np.all((p >= self._origin) & (p <= self._origin + self._h * self._dims), axis=1)
        ijk = self._cell_ijk(p)
        cell = (ijk[:, 0] * self._dims[1] + ijk[:, 1]) * self._dims[2] + ijk[:, 2]
        start = self._offsets[cell]
        n_cand = np.where(in_grid, self._offsets[cell + 1] - start, 0)
        if n_cand.sum() == 0:
            return tet_out, xi_out
        pair_pt = np.repeat(np.arange(m, dtype=np.int64), n_cand)
        local = np.arange(int(n_cand.sum()), dtype=np.int64) - np.repeat(np.cumsum(n_cand) - n_cand, n_cand)
        pair_tet = self._cell_tets[start[pair_pt] + local]
        pp = p[pair_pt]
        keep = np.all((pp >= self._lo[pair_tet]) & (pp <= self._hi[pair_tet]), axis=1)
        pair_pt, pair_tet, pp = pair_pt[keep], pair_tet[keep], pp[keep]
        if pair_pt.size == 0:
            return tet_out, xi_out
        # affine guess from the corners (exact for straight elements)
        xi = np.einsum("mij,mj->mi", self._Ainv[pair_tet], pp - self._X[pair_tet, 0])
        aff = _violation(xi)
        viol = aff.copy()
        curved = ~self._straight[pair_tet]
        if curved.any():
            viol[curved] = np.inf  # unknown until Newton has run
            resolved = np.zeros(m, dtype=bool)
            resolved[pair_pt[~curved & (aff <= LOCATOR_INSIDE_TOL)]] = True
            todo = curved & (aff < CURVED_AFFINE_SLACK)
            # pass 1: each unresolved point tries its curved candidate with the best affine guess;
            # pass 2: points still unresolved try all their remaining curved candidates.
            for first_pass in (True, False):
                idx = np.flatnonzero(todo & ~resolved[pair_pt])
                if idx.size == 0:
                    continue
                if first_pass:
                    o = np.lexsort((aff[idx], pair_pt[idx]))
                    idx = idx[o[np.unique(pair_pt[idx][o], return_index=True)[1]]]
                xi_c, ok = _newton(self._X[pair_tet[idx]], pp[idx], xi[idx])
                v = _violation(xi_c)
                v[~ok] = np.inf
                xi[idx], viol[idx] = xi_c, v
                todo[idx] = False
                resolved[pair_pt[idx[v <= LOCATOR_INSIDE_TOL]]] = True
        order = np.lexsort((viol, pair_pt))
        first = np.unique(pair_pt[order], return_index=True)[1]
        best = order[first]
        good = viol[best] <= LOCATOR_INSIDE_TOL
        best = best[good]
        tet_out[pair_pt[best]] = pair_tet[best]
        xi_out[pair_pt[best]] = xi[best]
        return tet_out, xi_out

    def interpolate(self, node_values: np.ndarray, where: Located) -> np.ndarray:
        """Interpolate nodal values at located points; NaN where a point was not found."""
        f = np.asarray(node_values, dtype=np.float64)
        if f.shape[0] != self.mesh.n_nodes:
            raise InputError(f"node_values needs one row per node ({self.mesh.n_nodes}); got {f.shape[0]}")
        out = np.full((where.tet.size, *f.shape[1:]), np.nan)
        ok = where.found
        if ok.any():
            N = tet10_shape(where.xi[ok])  # (k, 10)
            vals = f[self.mesh.tets[where.tet[ok]]]  # (k, 10, ...)
            out[ok] = np.einsum("ka,ka...->k...", N, vals)
        return out


def _violation(xi: np.ndarray) -> np.ndarray:
    """How far outside the reference tetrahedron: max of the negated barycentric coordinates."""
    L = np.column_stack([1.0 - xi.sum(axis=1), xi])
    return (-L).max(axis=1)


def _newton(X: np.ndarray, p: np.ndarray, xi0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert the quadratic map x(xi) = N(xi) X for each pair. Returns xi and a converged flag."""
    xi = xi0.copy()
    active = np.arange(xi.shape[0])
    ok = np.zeros(xi.shape[0], dtype=bool)
    for _ in range(NEWTON_MAX_ITER):
        if active.size == 0:
            break
        xa = xi[active]
        N = tet10_shape(xa)
        dN = tet10_grad(xa)
        Xa = X[active]
        r = p[active] - np.einsum("ma,mai->mi", N, Xa)
        J = np.einsum("mak,mai->mik", dN, Xa)
        try:
            d = np.linalg.solve(J, r[..., None])[..., 0]
        except np.linalg.LinAlgError:
            det = np.linalg.det(J)
            d = np.zeros_like(r)
            good = np.abs(det) > 0
            d[good] = np.linalg.solve(J[good], r[good][..., None])[..., 0]
        xa = np.clip(xa + d, -1.0, 2.0)
        xi[active] = xa
        done = np.abs(d).max(axis=1) <= NEWTON_TOL * (1.0 + np.abs(xa).max(axis=1))
        ok[active[done]] = True
        active = active[~done]
    return xi, ok


def probe(mesh: Mesh, node_values: np.ndarray, points: np.ndarray, *, locator: PointLocator | None = None,
          return_outside: bool = False):
    """Field values at arbitrary points by TET10 interpolation; NaN for points outside the mesh.

    Outside points are logged; with ``return_outside=True`` the call returns ``(values, outside_indices)``.
    Pass a ``PointLocator(mesh)`` to reuse the spatial index across calls.
    """
    loc = locator if locator is not None else PointLocator(mesh)
    where = loc.locate(points)
    values = loc.interpolate(node_values, where)
    outside = where.outside
    if outside.size:
        log.info("probe: %d of %d points are outside the mesh and return NaN", outside.size, where.tet.size)
    return (values, outside) if return_outside else values


def sample_line(mesh: Mesh, node_values: np.ndarray, start, end, n: int = 101, *,
                locator: PointLocator | None = None) -> dict[str, Any]:
    """Sample a field at ``n`` evenly spaced points from ``start`` to ``end`` (both included)."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    t = np.linspace(0.0, 1.0, int(n))
    pts = a[None] + t[:, None] * (b - a)[None]
    values, outside = probe(mesh, node_values, pts, locator=locator, return_outside=True)
    return {"distance": t * float(np.linalg.norm(b - a)), "points": pts, "values": values, "outside": outside}


# ------------------------------------------------------------ face integrals
def _face_quad(mesh: Mesh, face_ids, degree: int):
    tri_idx = mesh.face_tris(face_ids)
    pts, w = tri_rule_degree(degree)
    tris = mesh.tris[tri_idx]
    N, wdA, normal, xq = tri_geometry(mesh.nodes, tris, pts, w)
    return tris, N, wdA, normal, xq


def face_area(mesh: Mesh, face_ids, *, degree: int = FACE_QUAD_DEGREE) -> float:
    """Area of the CAD faces (curved TRI6 surface) in m^2."""
    _, _, wdA, _, _ = _face_quad(mesh, face_ids, degree)
    return float(wdA.sum())


def face_integral(mesh: Mesh, node_values: np.ndarray, face_ids, *, degree: int = FACE_QUAD_DEGREE):
    """Integral of a nodal field over CAD faces (float for scalars, array for vectors)."""
    f = np.asarray(node_values, dtype=np.float64)
    if f.shape[0] != mesh.n_nodes:
        raise InputError(f"node_values needs one row per node ({mesh.n_nodes}); got {f.shape[0]}")
    tris, N, wdA, _, _ = _face_quad(mesh, face_ids, degree)
    fq = np.einsum("qa,ta...->tq...", N, f[tris])
    out = np.einsum("tq,tq...->...", wdA, fq)
    return float(out) if out.ndim == 0 else out


def face_average(mesh: Mesh, node_values: np.ndarray, face_ids, *, degree: int = FACE_QUAD_DEGREE):
    """Area-weighted average of a nodal field over CAD faces."""
    return face_integral(mesh, node_values, face_ids, degree=degree) / face_area(mesh, face_ids, degree=degree)


def face_flux(mesh: Mesh, vector_values: np.ndarray, face_ids, *, degree: int = FACE_QUAD_DEGREE) -> float:
    """Outward flux of a nodal vector field through CAD faces, e.g. heat leaving through a face in W."""
    f = np.asarray(vector_values, dtype=np.float64)
    if f.shape != (mesh.n_nodes, 3):
        raise InputError(f"expected a (n_nodes, 3) vector field; got {f.shape}")
    tris, N, wdA, normal, _ = _face_quad(mesh, face_ids, degree)
    fq = np.einsum("qa,tai->tqi", N, f[tris])
    return float(np.einsum("tq,tqi,tqi->", wdA, fq, normal))


def face_resultant(mesh: Mesh, reaction_force: np.ndarray, face_ids, *, about=(0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Sum of nodal reactions on the faces' nodes (each node once) and their moment about a point."""
    r = np.asarray(reaction_force, dtype=np.float64)
    if r.shape != (mesh.n_nodes, 3):
        raise InputError(f"expected a (n_nodes, 3) reaction field; got {r.shape}")
    nodes = mesh.face_nodes(face_ids)
    p = np.asarray(about, dtype=np.float64)
    F = r[nodes].sum(axis=0)
    M = np.cross(mesh.nodes[nodes] - p, r[nodes]).sum(axis=0)
    return _js({"faces": sorted(int(f) for f in np.atleast_1d(face_ids)), "n_nodes": int(nodes.size),
                "force": F, "moment": M, "about": p, "force_unit": "N", "moment_unit": "N*m"})


# ----------------------------------------------------------- volume integrals
#: Integral of each TET10 shape function over a straight element, divided by its volume.
_TET10_MEAN = np.array([-0.05] * 4 + [0.2] * 6)
#: Quadrature degree on curved elements: a quadratic field times the cubic det J.
CURVED_FIELD_DEGREE = 5
#: Quadrature degree for the inertia of curved elements (integrand degree 7; the largest rule is 6).
CURVED_INERTIA_DEGREE = 6


def _tet_select(mesh: Mesh, bodies) -> np.ndarray:
    if bodies is None:
        return np.arange(mesh.n_tets)
    idx = mesh.body_tets(bodies)
    if idx.size == 0:
        raise InputError(f"the mesh has no elements in body {bodies}", code="unknown_body")
    return idx


def _corner_volume(mesh: Mesh, tet_idx: np.ndarray) -> np.ndarray:
    x = mesh.nodes[mesh.tets[tet_idx, :4]]
    return np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0


def _curved_quadrature(mesh: Mesh, tet_idx: np.ndarray, degree: int):
    """Yield (positions into tet_idx, wdet (k, nq), xq (k, nq, 3), N (nq, 10)) in chunks."""
    pts, w = tet_rule_degree(degree)
    N = tet10_shape(pts)
    for s in range(0, tet_idx.size, VOLUME_CHUNK):
        pos = np.arange(s, min(s + VOLUME_CHUNK, tet_idx.size))
        wdet, xq = tet_jacobian_det(mesh.nodes, mesh.tets[tet_idx[pos]], pts, w)
        yield pos, wdet, xq, N


def _element_integrals(mesh: Mesh, tet_idx: np.ndarray, node_values: np.ndarray | None):
    """Per element: volume and the integral of the nodal field (exact on straight and curved TET10)."""
    straight = straight_elements(mesh)[tet_idx]
    vol = np.empty(tet_idx.size)
    intf = None if node_values is None else np.empty((tet_idx.size, *node_values.shape[1:]))
    s_pos = np.flatnonzero(straight)
    if s_pos.size:
        V = _corner_volume(mesh, tet_idx[s_pos])
        vol[s_pos] = V
        if intf is not None:
            mean = np.einsum("a,ea...->e...", _TET10_MEAN, node_values[mesh.tets[tet_idx[s_pos]]])
            intf[s_pos] = V.reshape(-1, *([1] * (mean.ndim - 1))) * mean
    c_pos = np.flatnonzero(~straight)
    if c_pos.size:
        for pos, wdet, _, N in _curved_quadrature(mesh, tet_idx[c_pos], CURVED_FIELD_DEGREE):
            vol[c_pos[pos]] = wdet.sum(axis=1)
            if intf is not None:
                fq = np.einsum("qa,ea...->eq...", N, node_values[mesh.tets[tet_idx[c_pos[pos]]]])
                intf[c_pos[pos]] = np.einsum("eq,eq...->e...", wdet, fq)
    return vol, intf


def volume_integral(mesh: Mesh, values: np.ndarray, *, bodies=None, location: Literal["auto", "node", "element"] = "auto"):
    """Integral of a nodal (or per-element constant) field over the mesh or the given bodies."""
    v = np.asarray(values, dtype=np.float64)
    tet_idx = _tet_select(mesh, bodies)
    if location == "auto":
        location = "node" if v.shape[0] == mesh.n_nodes else "element" if v.shape[0] == mesh.n_tets else "bad"
    if location == "node" and v.shape[0] == mesh.n_nodes:
        _, intf = _element_integrals(mesh, tet_idx, v)
        out = intf.sum(axis=0)
    elif location == "element" and v.shape[0] == mesh.n_tets:
        vol, _ = _element_integrals(mesh, tet_idx, None)
        out = np.einsum("e,e...->...", vol, v[tet_idx])
    else:
        raise InputError(f"values need one row per node ({mesh.n_nodes}) or per element ({mesh.n_tets}); got {v.shape[0]}")
    return float(out) if np.ndim(out) == 0 else out


def volume(mesh: Mesh, *, bodies=None) -> float:
    """Volume of the mesh or of the given bodies in m^3 (curved elements included)."""
    vol, _ = _element_integrals(mesh, _tet_select(mesh, bodies), None)
    return float(vol.sum())


def volume_average(mesh: Mesh, values: np.ndarray, *, bodies=None, location: Literal["auto", "node", "element"] = "auto"):
    """Volume-weighted average of a field over the mesh or the given bodies."""
    return volume_integral(mesh, values, bodies=bodies, location=location) / volume(mesh, bodies=bodies)


def mass_and_centroid(mesh: Mesh, materials: Mapping[int, Material]) -> dict[str, Any]:
    """Mass, volume, centre of mass and inertia tensor about it, in total and per body. JSON-safe.

    Exact for straight elements (closed form); curved elements use quadrature, exact for volume and
    centroid, and a degree-6 rule for the inertia (integrand degree 7).
    """
    rho_body = {}
    for b in mesh.body_ids():
        mat = materials.get(int(b))
        if mat is None:
            raise InputError(f"no material for body {int(b)}", hint="pass materials as {body_id: Material}")
        rho_body[int(b)] = float(mat.density)
    lut = np.zeros(max(rho_body, default=0) + 1)
    for b, d in rho_body.items():
        lut[b] = d
    rho = lut[mesh.tet_body]
    vol = np.empty(mesh.n_tets)
    first = np.empty((mesh.n_tets, 3))
    second = np.zeros((3, 3))
    straight = straight_elements(mesh)
    s_idx = np.flatnonzero(straight)
    if s_idx.size:
        x = mesh.nodes[mesh.tets[s_idx, :4]]  # (k, 4, 3)
        V = _corner_volume(mesh, s_idx)
        vol[s_idx] = V
        sx = x.sum(axis=1)
        first[s_idx] = V[:, None] * sx / 4.0
        # integral of x x^T over a straight tetrahedron: V/20 (sum x_i x_i^T + (sum x_i)(sum x_i)^T)
        second += np.einsum("e,eij->ij", rho[s_idx] * V / 20.0,
                            np.einsum("eai,eaj->eij", x, x) + np.einsum("ei,ej->eij", sx, sx))
    c_idx = np.flatnonzero(~straight)
    if c_idx.size:
        for pos, wdet, xq, _ in _curved_quadrature(mesh, c_idx, CURVED_INERTIA_DEGREE):
            e = c_idx[pos]
            vol[e] = wdet.sum(axis=1)
            first[e] = np.einsum("eq,eqi->ei", wdet, xq)
            second += np.einsum("e,eq,eqi,eqj->ij", rho[e], wdet, xq, xq)
    mass = float((rho * vol).sum())
    centroid = (rho[:, None] * first).sum(axis=0) / mass if mass > 0 else np.full(3, np.nan)
    S = second - mass * np.outer(centroid, centroid)
    inertia = np.trace(S) * np.eye(3) - S
    per_body = []
    for b, d in rho_body.items():
        sel = mesh.tet_body == b
        v = float(vol[sel].sum())
        per_body.append({"body": b, "material": materials[b].name, "density": d, "volume": v, "mass": d * v,
                         "centroid": first[sel].sum(axis=0) / v if v > 0 else None})
    return _js({"mass": mass, "volume": float(vol.sum()), "centroid": centroid, "inertia": inertia,
                "units": {"mass": "kg", "volume": "m^3", "centroid": "m", "inertia": "kg*m^2"}, "bodies": per_body})


def deformed_extent(mesh: Mesh, u: np.ndarray, *, scale: float = 1.0) -> dict[str, Any]:
    """Bounding box of the deformed shape and how it changed from the undeformed one. JSON-safe, m."""
    d = np.asarray(u, dtype=np.float64)
    if d.shape != (mesh.n_nodes, 3):
        raise InputError(f"expected a (n_nodes, 3) displacement; got {d.shape}")
    x = mesh.nodes + scale * d
    lo0, hi0 = mesh.bbox()
    lo, hi = x.min(axis=0), x.max(axis=0)
    return _js({"min": lo, "max": hi, "size": hi - lo, "size_change": (hi - lo) - (hi0 - lo0),
                "undeformed_size": hi0 - lo0, "scale": scale, "unit": "m"})


# ------------------------------------------------------------- singularities
def _ids(sel: Any) -> set[int]:
    if isinstance(sel, Mapping) and sel.get("by") == "id":
        return {int(i) for i in sel.get("ids", [])}
    return set()


def stress_at_singularity_note(mesh: Mesh, node: int, *, study: Mapping[str, Any] | None = None,
                               reaction_force: np.ndarray | None = None) -> dict[str, Any]:
    """Say whether a stress peak at ``node`` likely sits on a singularity, so it is not a converged stress.

    The rule is ``fea.results.singular``, the one the confidence card uses: a sharp re-entrant edge, the rim of
    a sticking support, the rim of a sliding support that the part meets at more than a right angle, the rim of a
    contact face, an edge that an edge support holds, and the edge of a tangential load where the surface runs on
    smoothly. The inside of a supported face and the edge of a pressure are not singular. Limits: it
    cannot tell a small fillet that the mesh is too coarse to resolve from a true sharp edge, and a peak that is not
    flagged can still be mesh-dependent; only a refinement study proves convergence. ``limits`` names an edge support
    whose edge cannot be found in the mesh. Without a ``study`` the supports are not known; ``reaction_force`` is then
    only used to say so at a node that is held.
    """
    node = int(node)
    reasons = singular_reasons(mesh, node, study)
    likely = bool(reasons)
    limits = ("a screen on the mesh and the study: cannot tell an unresolved small fillet from a sharp edge, "
              "and an unflagged peak may still be mesh-dependent")
    for i, support in enumerate((study or {}).get("supports") or []):
        if support.get("kind") == "edge_displacement":
            try:
                edge_support_nodes(mesh, support)
            except FeaError as exc:
                limits += f"; the edge of support {i} is not screened: {exc.message}"
    if study is None and reaction_force is not None:
        r = np.asarray(reaction_force, dtype=np.float64)
        if r.shape == (mesh.n_nodes, 3) and np.any(r[node] != 0.0):
            limits += "; this node is held, and without the study it is not known whether it is on the rim of a support"
    return _js({
        "node": node, "coordinates": mesh.nodes[node], "faces": sorted(set(node_faces(mesh, node))), "likely_singular": likely,
        "reasons": reasons,
        "advice": ("Treat this peak as not converged. " + " ".join(dict.fromkeys(r["advice"] for r in reasons))) if likely else
                  "no singularity pattern found at this node; confirm convergence with a refinement study",
        "limits": limits,
        "thresholds": {"sharp_edge_angle_deg": SHARP_EDGE_ANGLE_DEG,
                       "sliding_support_safe_angle_deg": SLIDING_SUPPORT_SAFE_ANGLE_DEG},
    })


#: Name of the confidence card's check on the stress peak (``fea.studies.gates.STRESS_PEAK``; that package is above this one).
CARD_PEAK_CHECK = "stress_peak"


def card_peak_verdict(card: Any) -> dict[str, Any] | None:
    """What a stored confidence card found at the stress peak it graded; None without a card or when it graded no node.

    ``card`` is a ``ConfidenceCard`` or the same as plain data. Returns ``{"node", "likely_singular", "status", "message"}``.
    The card looks at the elements around the peak and at how the stress grows towards it; ``stress_at_singularity_note``
    looks at the one node. For the peak the card graded, its verdict is the one to repeat (``with_card_verdict``).
    """
    if card is None:
        return None
    data = card if isinstance(card, Mapping) else card.model_dump(mode="json")
    for check in data.get("checks") or []:
        details = check.get("details") or {}
        if check.get("name") == CARD_PEAK_CHECK and isinstance(details.get("node"), int) and isinstance(details.get("singular"), bool):
            return {"node": details["node"], "likely_singular": details["singular"], "status": check.get("status"),
                    "message": check.get("message") or ""}
    return None


def with_card_verdict(note: dict[str, Any], verdict: Mapping[str, Any] | None) -> dict[str, Any]:
    """``stress_at_singularity_note`` of a node, saying what the confidence card said when the card graded that very node.

    Where the two agree the note stays as it is. Where they differ the card's verdict is repeated, with the card's own
    sentence as the reason, and what the screen of the one node found is kept in the advice.
    """
    if verdict is None or note.get("node") != verdict["node"]:
        return note
    out = dict(note)
    out["graded_by_card"] = True
    if bool(note["likely_singular"]) == bool(verdict["likely_singular"]):
        return out
    said = str(verdict["message"]).strip()
    out["likely_singular"] = bool(verdict["likely_singular"])
    if verdict["likely_singular"]:
        out["reasons"] = [{"code": "confidence_card", "kind": "card", "name": "graded by the confidence card",
                           "text": f"the confidence card graded this peak: {said}",
                           "advice": "Read results.confidence; it says where to read the stress instead."}]
        out["advice"] = ("Treat this peak as not converged. The node itself shows no singularity pattern, but the confidence card, which looks at "
                         f"the elements around the peak, found one: {said}")
    else:
        found = "; ".join(r["text"] for r in note["reasons"])
        out["reasons"] = []
        out["advice"] = (f"the confidence card graded this peak and did not treat it as a singularity ({said}) although the node lies on a "
                         f"suspect place ({found}); confirm convergence with a refinement study")
    return out


# ------------------------------------------------------------------- summary
def _with_step(entry: dict[str, Any], step: ResultStep, unit: str) -> dict[str, Any]:
    entry = dict(entry)
    entry.pop("rank", None)
    entry["unit"] = unit
    entry["step"] = int(step.index)
    if step.kind == "time":
        entry["time"] = float(step.value)
    return entry


def _better(a: dict | None, b: dict, kind: str) -> dict:
    if a is None or a.get("value") is None:
        return b
    if b.get("value") is None:
        return a
    return b if (b["value"] > a["value"] if kind == "max" else b["value"] < a["value"]) else a


def _applied_force(mesh: Mesh, study: Mapping[str, Any], materials, notes: list[str]) -> np.ndarray | None:
    total = np.zeros(3)
    any_load = False
    for ld in study.get("loads", []) or []:
        kind = ld.get("kind")
        if kind == "force":
            total += np.asarray(ld["vector"], dtype=np.float64)
            any_load = True
        elif kind == "pressure":
            ids = sorted(_ids(ld.get("faces")))
            if not ids:
                notes.append("a pressure load has unresolved faces; load balance skipped")
                return None
            tris, N, wdA, normal, _ = _face_quad(mesh, ids, FACE_QUAD_DEGREE)
            total += -float(ld["magnitude"]) * np.einsum("tq,tqi->i", wdA, normal)
            any_load = True
        elif kind == "gravity":
            if not materials:
                notes.append("gravity needs materials for the mass; load balance skipped")
                return None
            m = mass_and_centroid(mesh, materials)["mass"]
            total += m * np.asarray(ld.get("acceleration", (0.0, 0.0, -9.80665)), dtype=np.float64)
            any_load = True
    return total if any_load else np.zeros(3)


@dataclass(frozen=True)
class _AppliedNodal:
    """The study's loads at load factor 1 in the form a balance of moments needs."""

    dead: np.ndarray  # (n_nodes, 3) N: forces that keep their direction and size
    couple: np.ndarray  # (3,) N*m: the moment loads, the same about every point
    follower: list[tuple[list[int], float]]  # pressures (faces, Pa) that stay normal to the deformed faces


def _applied_nodal(mesh: Mesh, study: Mapping[str, Any], materials, *, follower: bool) -> _AppliedNodal:
    """The nodal forces that the solvers make of the study's loads. Raises a ``FeaError`` when a load cannot be evaluated."""
    from fea.fem.loads import force_vector, gravity_vector, pressure_vector

    dead, couple, turning = np.zeros(mesh.n_dof), np.zeros(3), []
    for i, ld in enumerate(study.get("loads", []) or []):
        kind = ld.get("kind")
        if kind == "moment":
            couple += np.asarray(ld["vector"], dtype=np.float64)
        elif kind == "gravity":
            dead += gravity_vector(mesh, materials, ld.get("acceleration", (0.0, 0.0, -9.80665)))
        elif kind in ("force", "pressure"):
            ids = sorted(_ids(ld.get("faces")))
            if not ids:
                raise InputError(f"load {i} ({kind}) has unresolved faces", code="unresolved_selector")
            if kind == "force":
                dead += force_vector(mesh, ids, ld["vector"])
            elif follower:
                turning.append((ids, float(ld["magnitude"])))
            else:
                dead += pressure_vector(mesh, ids, float(ld["magnitude"]))
    return _AppliedNodal(dead.reshape(-1, 3), couple, turning)


def run_numbers(stored: Mapping[str, Any]) -> dict[str, Any]:
    """Headline numbers that the run wrote down and that cannot be read back from the fields, from the ``summary`` stored with it.

    ``heat_by_convection`` and ``heat_by_radiation`` (W, what leaves the part) and ``heat_by_own_conditions``, the share of the
    two that the study's own thermal conditions carry and not its environment. ``max_von_mises_over_time``: the highest stress of an explicit
    run at its stored times, with their number. ``wall_force_max``: the largest force a rigid wall carried in an explicit run (N, with
    time, the wall, the window of the average, the largest single record and a sentence). ``peak_stress_source``: where the peak
    stress was read, ``"integration_points"`` (nodal values cut back to what yielded material holds there) or ``"nodes"``
    (``fea.results.yield_limit``); ``result_summary`` says ``"nodes"`` for a result with a peak stress that does not name it.
    """
    out: dict[str, Any] = {name: {"value": stored[name], "unit": "W"} for name in ("heat_by_convection", "heat_by_radiation", "heat_by_own_conditions")
                           if stored.get(name) is not None}
    if stored.get("max_von_mises_over_time") is not None:
        out["max_von_mises_over_time"] = {"value": stored["max_von_mises_over_time"], "unit": "Pa", "time": stored.get("max_von_mises_time"),
                                          "stored_times": stored.get("max_von_mises_stored_times"), "time_steps": stored.get("time_steps")}
    wall = stored.get("wall_force_max")
    if isinstance(wall, Mapping) and wall.get("value") is not None:
        # value: the largest force averaged over 'window' s; peak: the largest single record, which can be a spike of the contact
        out["wall_force_max"] = {"value": wall["value"], "unit": "N", "peak": wall.get("peak"), "time": wall.get("time"),
                                 "wall": wall.get("wall"), "window": wall.get("window"), "text": wall.get("text")}
    if stored.get("peak_stress_source") is not None:
        out["peak_stress_source"] = stored["peak_stress_source"]
    return _js(out)


def result_summary(result: ResultSet, mesh: Mesh, materials: Mapping[int, Material] | None = None) -> dict[str, Any]:
    """Headline numbers for any study type, each with its unit and location. JSON-safe.

    Maxima are taken over every non-mode step and name the step. Mode and buckling steps give their
    frequencies or load factors; their shapes have no physical amplitude, so no stresses are reported.

    A step's row (or mode entry) carries its ``meta``; lists of more than ``SUMMARY_META_LIST_MAX`` values are left
    out and named in ``meta_skipped`` with their length. ``heat_balance["method"]`` says what the balance rests on:
    ``reaction_heat`` (exact, used when the step has the field) or ``recovered_flux`` (an estimate). NaN in
    ``reaction_heat`` is left out of the sums, counted in ``nodes_without_value`` and mentioned in ``notes``.
    Each row of ``heat_balance["outflow_by_face"]`` names its ``source`` (``heat_balance["outflow_note"]``); the faces that
    have only the recovered flux are listed with their common error under ``heat_balance["recovered_flux_faces"]``.

    ``load_balance`` compares the forces of the loads with the reactions, ``moment_balance`` their moments about the
    point ``about``; both are given for static steps and load increments. With large deformation a pressure that follows
    the part is taken on the deformed faces in both.

    A buckling result also has ``critical_load``: the applied load times the lowest positive factor
    (``fea.results.loads.critical_load``). ``run_numbers`` adds what the run wrote down besides its fields.

    On steps of kind "time" each peak also has its ``time`` (s). The energy record of a dynamic run is given as one
    row per energy under ``energy_history``, whatever its length; ``energy_history(result)`` returns all of it.
    """
    study = result.study or {}
    moments = _MomentBalance(mesh, study, materials, result.summary or {})
    notes: list[str] = []
    undefined_heat: list[int] = []  # steps with NaN in reaction_heat
    out: dict[str, Any] = {"study": {"name": study.get("name"), "type": study.get("type")}, "units": "SI",
                           "n_steps": len(result.steps)}
    if materials:
        try:
            mc = mass_and_centroid(mesh, materials)
            out["mass"] = {"value": mc["mass"], "unit": "kg"}
            out["volume"] = {"value": mc["volume"], "unit": "m^3"}
            out["centre_of_mass"] = {"value": mc["centroid"], "unit": "m"}
        except InputError as exc:
            notes.append(f"mass skipped: {exc.message}")
    physical = [s for s in result.steps if s.kind not in _MODE_KINDS]
    modes = [s for s in result.steps if s.kind == "mode"]
    buck = [s for s in result.steps if s.kind == "buckling_mode"]
    best: dict[str, dict | None] = dict.fromkeys(
        ("displacement_max", "velocity_max", "acceleration_max", "von_mises_max", "principal_max", "principal_min", "safety_factor_min", "temperature_max",
         "temperature_min", "plastic_strain_max"))
    per_step = []
    for st in physical:
        nf = st.node_fields
        row: dict[str, Any] = {"index": int(st.index), "kind": st.kind, "value": float(st.value), "label": st.label,
                               **_bounded_meta(st.meta)}
        if "displacement" in nf:
            e = _with_step(extreme(mesh, derive.displacement_magnitude(nf["displacement"])), st, "m")
            best["displacement_max"] = _better(best["displacement_max"], e, "max")
            row["displacement_max"] = e["value"]
        for name in ("velocity", "acceleration"):
            if name in nf:
                e = _with_step(extreme(mesh, derive.displacement_magnitude(nf[name])), st, FIELD_UNITS[name])
                best[f"{name}_max"] = _better(best[f"{name}_max"], e, "max")
                row[f"{name}_max"] = e["value"]
        if "stress" in nf:
            s = np.asarray(nf["stress"], dtype=np.float64)
            e = _with_step(extreme(mesh, derive.von_mises(s)), st, "Pa")
            best["von_mises_max"] = _better(best["von_mises_max"], e, "max")
            row["von_mises_max"] = e["value"]
            p = derive.principal_values(s)
            best["principal_max"] = _better(best["principal_max"], _with_step(extreme(mesh, p[:, 0]), st, "Pa"), "max")
            best["principal_min"] = _better(best["principal_min"], _with_step(extreme(mesh, p[:, 2], kind="min"), st, "Pa"), "min")
            if materials:
                try:
                    sf = derive.safety_factor_field(st, mesh, materials)
                    if sf.node >= 0:
                        e = _with_step({"value": sf.minimum, **_location(mesh, sf.node)}, st, "1")
                        e["criterion"] = "von_mises"
                        e["strength"] = float(derive.node_property(mesh, materials, "yield_strength")[sf.node])
                        e["strength_unit"] = "Pa"
                        if sf.minimum >= derive.SAFETY_FACTOR_CAP:  # the cap, not a value: the stress is next to nothing everywhere
                            e["capped"], e["text"] = True, derive.safety_factor_text(sf.minimum)
                        best["safety_factor_min"] = _better(best["safety_factor_min"], e, "min")
                        row["safety_factor_min"] = e["value"]
                except InputError as exc:
                    if f"safety factor skipped: {exc.message}" not in notes:
                        notes.append(f"safety factor skipped: {exc.message}")
            if "strain" in nf:
                sed = derive.strain_energy_density(s, nf["strain"])
                row["strain_energy"] = volume_integral(mesh, sed)
        if "temperature" in nf:
            T = np.asarray(nf["temperature"], dtype=np.float64)
            best["temperature_max"] = _better(best["temperature_max"], _with_step(extreme(mesh, T), st, "K"), "max")
            best["temperature_min"] = _better(best["temperature_min"], _with_step(extreme(mesh, T, kind="min"), st, "K"), "min")
            row["temperature_range"] = [float(np.nanmin(T)), float(np.nanmax(T))]
        if "plastic_strain" in nf:
            e = _with_step(extreme(mesh, nf["plastic_strain"]), st, "1")
            best["plastic_strain_max"] = _better(best["plastic_strain_max"], e, "max")
        if "reaction_force" in nf:
            row["reactions"] = _reactions(mesh, study, nf["reaction_force"], notes)
            if st.kind in ("static", "increment"):
                applied = _applied_force(mesh, study, materials, notes)
                if applied is not None:
                    placed, why_not = moments.nodal(st)
                    if placed is not None:
                        row["moment_balance"] = moments.row(st, *placed)
                    elif f"moment balance skipped: {why_not}" not in notes:
                        notes.append(f"moment balance skipped: {why_not}")
                    if moments.turning:  # the net force of a pressure changes with the faces it follows
                        applied = None if placed is None else placed[1].sum(axis=0)
                    if applied is not None:
                        # the step value is the load factor for static steps and increments
                        row["load_balance"] = _balance(float(st.value) * applied, row["reactions"]["total"]["value"], follower=moments.turning,
                                                       carried=float(np.nansum(np.linalg.norm(nf["reaction_force"], axis=1))))
                    elif f"load balance skipped: {why_not}" not in notes:
                        notes.append(f"load balance skipped: {why_not}")
        if "temperature" in nf and ("heat_flux" in nf or "reaction_heat" in nf):
            balance, why_not = _heat_balance(mesh, study, st, result.provenance.backend)
            if balance is not None:
                row["heat_balance"] = balance
                if balance.get("nodes_without_value"):
                    undefined_heat.append(int(st.index))
            elif f"heat balance skipped: {why_not}" not in notes:
                notes.append(f"heat balance skipped: {why_not}")
        per_step.append(row)
    for key, val in best.items():
        if val is not None:
            out[key] = val
    if best["von_mises_max"] is not None:
        st_index = best["von_mises_max"]["step"]
        st = next(s for s in physical if s.index == st_index)
        note = stress_at_singularity_note(mesh, best["von_mises_max"]["node"], study=study, reaction_force=st.node_fields.get("reaction_force"))
        out["von_mises_max"]["singularity"] = with_card_verdict(note, card_peak_verdict(result.confidence))
    if per_step:
        last = per_step[-1]
        for key in ("reactions", "load_balance", "moment_balance", "heat_balance", "strain_energy"):
            if key in last:
                out[key] = last[key] if key != "strain_energy" else {"value": last[key], "unit": "J", "step": last["index"]}
        if "load_balance" in out and out["load_balance"]["imbalance"] is not None and out["load_balance"]["imbalance"] > LOAD_BALANCE_WARN:
            notes.append(f"reactions do not balance the applied loads (relative imbalance {out['load_balance']['imbalance']:.2e})")
        if "moment_balance" in out and (out["moment_balance"]["imbalance"] or 0.0) > LOAD_BALANCE_WARN:
            notes.append("the moments of the reactions do not balance those of the applied loads "
                         f"(relative imbalance {out['moment_balance']['imbalance']:.2e})")
        if "heat_balance" in out:
            if out["heat_balance"]["outflow_by_face"]:  # said once here, not in the balance of every step
                out["heat_balance"] = {**out["heat_balance"], "outflow_note": FACE_SOURCE_NOTE}
            imbalance = out["heat_balance"].get("imbalance") or 0.0
            if out["heat_balance"]["method"] == "reaction_heat":
                if imbalance > REACTION_HEAT_BALANCE_WARN:
                    notes.append("the heat put in by the fixed temperatures does not balance the other thermal conditions "
                                 f"(relative imbalance {imbalance:.2e})")
            elif imbalance > HEAT_BALANCE_WARN:
                notes.append("heat balance from recovered nodal fluxes is off by more than "
                             f"{HEAT_BALANCE_WARN:.0%}; refine the mesh or check the thermal conditions")
        if undefined_heat:
            notes.append(f"reaction_heat has no value (NaN) at some fixed-temperature nodes in step(s) {', '.join(map(str, undefined_heat))}: "
                         "they are left out of the heat sums and the heat balance there is not judged. This is expected at the start "
                         "of a transient, where an imposed temperature jump has no finite heat flow")
        out["steps"] = per_step
        if best["velocity_max"] is not None or best["acceleration_max"] is not None:
            notes.append(f"peaks are taken at the {len(physical)} stored steps; a higher one between two of them is not seen")
    try:
        energy = energy_history(result)
    except InputError as exc:
        notes.append(f"energy history skipped: {exc.message}")
    else:
        if energy:
            out["energy_history"] = _energy_rows(energy)
    if modes:
        out["frequencies"] = {"value": [float(s.value) for s in modes], "unit": "Hz",
                              "modes": [_mode_entry(mesh, s) for s in modes]}
    if buck:
        lf = [float(s.value) for s in buck]
        pos = [v for v in lf if v > 0]
        out["load_factors"] = {"value": lf, "unit": "1", "critical": min(pos) if pos else None,
                               "modes": [_mode_entry(mesh, s) for s in buck]}
        critical = critical_load(study, min(pos)) if pos else None
        if critical is not None:
            out["critical_load"] = critical
        if any(v < 0 for v in lf):
            notes.append("negative buckling load factors mean buckling under the reversed load")
    out.update(run_numbers(result.summary or {}))
    if "von_mises_max" in out:
        from fea.results.yield_limit import NODES, limit_text

        # a result that does not say where its peak was read (a linear solver, or one stored before the engines said so) holds
        # the stress at its nodes as fitted, and the peak above was taken from that field
        out.setdefault("peak_stress_source", NODES)
        out["von_mises_max"]["source"] = out["peak_stress_source"]
        said = limit_text((result.summary or {}).get("yield_limit") or {})
        if said:
            notes.append(said)
    out["notes"] = notes
    return _js(out)


def energy_history(result: ResultSet) -> dict[str, np.ndarray]:
    """The full energy record of a dynamic run: ``time`` (s) and one array per energy (J), NaN where it has no value.

    Empty when the run kept none. ``energy_history_unit(name)`` gives an entry's unit. The same record is the SQL table
    ``energy_history`` of ``fea.results.tables``.
    """
    record = (result.summary or {}).get("energy_history")
    if not record:
        return {}
    bad = InputError("the energy history is not a set of equally long lists of numbers with a 'time' list", code="bad_energy_history",
                     hint="summary['energy_history'] is {'time': [...], 'kinetic': [...], ...}, one entry per record")
    if not isinstance(record, Mapping) or "time" not in record:
        raise bad
    try:
        out = {str(k): np.array(v, dtype=np.float64) for k, v in record.items()}  # None (a stored NaN) becomes NaN
    except (TypeError, ValueError) as exc:
        raise bad from exc
    if any(a.shape != (out["time"].size,) for a in out.values()):
        raise bad
    return out if out["time"].size else {}


def energy_history_unit(name: str) -> str:
    """Unit of one entry of the energy history: J, but s for ``time`` and "1" for the relative ``*balance_error`` entries."""
    return "s" if name == "time" else "1" if name.endswith("balance_error") else "J"


def _energy_rows(energy: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """The energy record in a size that does not grow with it: where each energy starts, ends, and has its extremes."""
    time = energy["time"]
    rows = {}
    for key, a in energy.items():
        if key == "time":
            continue
        row: dict[str, Any] = {"unit": energy_history_unit(key), "first": a[0], "last": a[-1]}
        if np.isfinite(a).any():
            low, high = int(np.nanargmin(a)), int(np.nanargmax(a))
            row.update(min=a[low], min_time=time[low], max=a[high], max_time=time[high])
        rows[key] = row
    return {"n_records": int(time.size), "start": time[0], "end": time[-1], "time_unit": energy_history_unit("time"), "energies": rows,
            "note": "every record is in the SQL table energy_history (columns time and the names here)"}


def _bounded_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The summary's ``meta`` entry, and ``meta_skipped`` (key path -> number of values) for lists that are too long."""
    skipped: dict[str, int] = {}

    def walk(part: Mapping[str, Any], path: str) -> dict[str, Any]:
        out = {}
        for key, value in part.items():
            if isinstance(value, Mapping):
                out[str(key)] = walk(value, f"{path}{key}.")
            elif isinstance(value, (list, tuple, np.ndarray)) and _n_values(value) > SUMMARY_META_LIST_MAX:
                skipped[f"{path}{key}"] = _n_values(value)
            else:
                out[str(key)] = value
        return out

    kept = walk(meta, "")
    return {**({"meta": kept} if kept else {}), **({"meta_skipped": skipped} if skipped else {})}


def _n_values(x: Any) -> int:
    if isinstance(x, np.ndarray):
        return int(x.size)
    if isinstance(x, Mapping):
        return sum(_n_values(v) for v in x.values())
    return sum(_n_values(v) for v in x) if isinstance(x, (list, tuple)) else 1


def _mode_entry(mesh: Mesh, st: ResultStep) -> dict[str, Any]:
    e: dict[str, Any] = {"index": int(st.index), "value": float(st.value), "label": st.label, **_bounded_meta(st.meta)}
    if "displacement" in st.node_fields:
        mx = extreme(mesh, derive.displacement_magnitude(st.node_fields["displacement"]))
        e["largest_motion"] = {"node": mx["node"], "coordinates": mx["coordinates"], "faces": mx["faces"], "scale": "relative"}
        u = np.asarray(st.node_fields["displacement"], dtype=np.float64)
        share = np.abs(u).sum(axis=0)
        e["dominant_direction"] = "xyz"[int(np.argmax(share))]
    return e


def _reactions(mesh: Mesh, study: Mapping[str, Any], reaction_force: np.ndarray, notes: list[str]) -> dict[str, Any]:
    """Reaction force and moment of each support, and of all nodes together.

    The row of an edge support sums over the nodes of its edge and names the edge by its faces (``edges``; ``faces`` is
    empty, because no face is held). A node that two supports hold counts in the rows of both, so the rows can add up
    to more than ``total``; an edge support names those supports in ``shared_with_supports``.
    """
    r = np.asarray(reaction_force, dtype=np.float64)
    supports = []
    given = study.get("supports", []) or []
    for i, s in enumerate(given):
        if s.get("kind") == "edge_displacement":
            try:
                nodes = edge_support_nodes(mesh, s)
            except FeaError as exc:
                note = f"support {i} holds an edge, and its own reaction is not reported: {exc.message}; the total reaction includes it"
                if note not in notes:
                    notes.append(note)
                continue
            force, moment = r[nodes].sum(axis=0), np.cross(mesh.nodes[nodes], r[nodes]).sum(axis=0)
            row = {"support": i, "kind": s["kind"], "faces": [],
                   "edges": {"faces_a": sorted(_ids(s["edges"]["faces_a"])), "faces_b": sorted(_ids(s["edges"]["faces_b"])),
                             "near": s["edges"].get("near"), "n_nodes": int(nodes.size)},
                   "force": {"value": force.tolist(), "unit": "N"},
                   "moment": {"value": moment.tolist(), "unit": "N*m", "about": [0.0, 0.0, 0.0]}}
            shared = [k for k, other in enumerate(given) if k != i and np.isin(nodes, _support_nodes(mesh, other)).any()]
            supports.append({**row, "shared_with_supports": shared} if shared else row)
            continue
        ids = sorted(_ids(s.get("faces")))
        if not ids:
            notes.append(f"support {i} has unresolved faces; its reaction is not reported")
            continue
        fr = face_resultant(mesh, r, ids)
        supports.append({"support": i, "kind": s.get("kind"), "faces": ids,
                         "force": {"value": fr["force"], "unit": "N"},
                         "moment": {"value": fr["moment"], "unit": "N*m", "about": fr["about"]}})
    total = r.sum(axis=0)
    moment = np.cross(mesh.nodes, r).sum(axis=0)
    return {"supports": supports, "total": {"value": total.tolist(), "unit": "N"},
            "total_moment": {"value": moment.tolist(), "unit": "N*m", "about": [0.0, 0.0, 0.0]}}


def _support_nodes(mesh: Mesh, support: Mapping[str, Any]) -> np.ndarray:
    """Nodes that a support holds; none when its faces or its edge are not known."""
    try:
        if support.get("kind") == "edge_displacement":
            return edge_support_nodes(mesh, support)
        ids = sorted(_ids(support.get("faces")))
        return mesh.face_nodes(ids) if ids else np.zeros(0, dtype=np.int64)
    except FeaError:
        return np.zeros(0, dtype=np.int64)


class _MomentBalance:
    """Moments of the loads against those of the reactions, step by step, about the centre of the undeformed part's box.

    With large deformation the balance holds on the deformed shape only: there the lever arms, and the faces a follower
    pressure acts on, are taken from the step's displacement. Every other step is solved on the undeformed shape.
    """

    def __init__(self, mesh: Mesh, study: Mapping[str, Any], materials, summary: Mapping[str, Any]):
        self.mesh, self.study, self.materials = mesh, study, materials
        options = study.get("nonlinear") or {}
        # what the run wrote down comes first: a material model for small strains keeps the first shape whatever the study says,
        # and a dead pressure can also be asked for by its older name in solver.extra
        large = summary.get("large_deformation")
        large = options.get("large_deformation", True) if large is None else large
        self.deformed = study.get("type") == "nonlinear_static" and bool(large)
        self.follower = self.deformed and (summary.get("pressure") or options.get("pressure", "auto")) != "dead"
        #: a pressure of the study follows the deformed faces
        self.turning = self.follower and any(ld.get("kind") == "pressure" for ld in study.get("loads", []) or [])
        lo, hi = mesh.bbox()
        self.about, self.size = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
        self.applied: _AppliedNodal | None = None  # made for the first step that needs it, and the same for all

    def nodal(self, step: ResultStep) -> tuple[tuple[np.ndarray, np.ndarray] | None, str | None]:
        """The node positions the balance holds on with the loads' nodal forces (N) at load factor 1, or None and why not."""
        x = self.mesh.nodes
        if self.deformed:
            if "displacement" not in step.node_fields:
                return None, "with large deformation it is taken on the deformed shape, and the step holds no displacement"
            x = x + np.asarray(step.node_fields["displacement"], dtype=np.float64)
        try:
            if self.applied is None:
                self.applied = _applied_nodal(self.mesh, self.study, self.materials, follower=self.follower)
            force = self.applied.dead
            if self.applied.follower:
                from fea.fem.loads import pressure_vector

                shape = replace(self.mesh, nodes=x)
                force = force + sum(pressure_vector(shape, ids, p) for ids, p in self.applied.follower).reshape(-1, 3)
        except FeaError as exc:
            return None, exc.message
        return (x, force), None

    def row(self, step: ResultStep, x: np.ndarray, force: np.ndarray) -> dict[str, Any]:
        """The step's row, from what ``nodal`` gave for the step."""
        arm, factor = x - self.about, float(step.value)  # the step value is the load factor
        r = np.asarray(step.node_fields["reaction_force"], dtype=np.float64)
        applied = factor * (np.cross(arm, force).sum(axis=0) + self.applied.couple)
        reaction = np.cross(arm, r).sum(axis=0)
        residual = applied + reaction
        net = max(float(np.linalg.norm(factor * force.sum(axis=0))), float(np.linalg.norm(r.sum(axis=0))))
        scale = max(float(np.linalg.norm(applied)), float(np.linalg.norm(reaction)), net * self.size)
        carried = float(np.nansum(np.linalg.norm(r, axis=1))) * self.size
        return {"applied": applied.tolist(), "reaction": reaction.tolist(), "residual": residual.tolist(), "unit": "N*m",
                "about": self.about.tolist(), "about_unit": "m", "positions": "deformed" if self.deformed else "undeformed",
                "imbalance": float(np.linalg.norm(residual) / scale) if scale > NET_FORCE_FLOOR * carried else None,
                "scale": scale,
                "note": ("moments about 'about', the centre of the undeformed part's bounding box, with the lever arms on the "
                         f"{'deformed' if self.deformed else 'undeformed'} node positions; applied = the study's loads times the step's load "
                         "factor, moment loads included; contact between bodies acts on both of them and is not added; imbalance = residual over 'scale', the largest of the "
                         "applied moment, the reaction moment and the net force times the diagonal of that box")}


def _balance(applied: np.ndarray, reaction: Sequence[float], *, carried: float = 0.0, follower: bool = False) -> dict[str, Any]:
    """Loads against reactions; ``carried`` is the sum of the sizes of the reactions at every node.

    ``follower``: ``applied`` holds a pressure taken on the deformed faces, which the note then says."""
    r = np.asarray(reaction, dtype=np.float64)
    resid = applied + r
    scale = max(float(np.linalg.norm(applied)), float(np.linalg.norm(r)))
    return {"applied": applied.tolist(), "reaction": r.tolist(), "residual": resid.tolist(), "unit": "N",
            "imbalance": float(np.linalg.norm(resid) / scale) if scale > NET_FORCE_FLOOR * carried else None,
            "note": ("applied = the study's loads times the step's load factor" + (", pressures on the deformed faces" if follower else "")
                     + "; contact between bodies acts on both of them, so it cancels in the sum and is not added")}


def _heat_balance(mesh: Mesh, study: Mapping[str, Any], step: ResultStep, backend: str) -> tuple[dict[str, Any] | None, str | None]:
    """The step's heat balance and None, or None and why there is none.

    With ``reaction_heat`` the heat every thermal condition puts in is added up; the assembled equations make
    that zero in a steady step, so the imbalance measures the solution. Without it (or when a condition cannot be
    evaluated) the recovered nodal fluxes are integrated over the faces, which is only an estimate.
    """
    rows, why_not = None, "the step has no reaction_heat"
    if "reaction_heat" in step.node_fields:
        rows, why_not = _heat_inputs(mesh, study, step, backend)
    if rows is None and "heat_flux" not in step.node_fields:
        return None, why_not

    by_face: list[dict[str, Any]] = []
    net = estimate = rest = None
    gen = sum(float(t.get("power", 0.0)) for t in study.get("thermal", []) or [] if t.get("kind") == "internal_heat")
    if "heat_flux" in step.node_fields:
        recovered = _recovered_outflow(mesh, step)
        scale = max(sum(abs(v) for v in recovered.values()), abs(gen))
        estimate = abs(sum(recovered.values()) - gen) / scale if scale > 0 else None
        by_face, rest = _outflow_by_face(mesh, study, step, backend, recovered, rows)
        net = float(sum(e["outflow"] for e in by_face))
    out: dict[str, Any] = {"outflow_by_face": by_face, "net_outflow": net, "generated": gen, "unit": "W", "recovered_flux_faces": rest}
    if rows is None:
        out.update(imbalance=estimate, method="recovered_flux",
                   note=f"from recovered nodal heat fluxes, so approximate; steady state assumed; reaction_heat not used: {why_not}")
        return out, None

    known = [r["heat_in"] for r in rows if r["heat_in"] is not None]
    total = sum(known)
    flow = max(sum(h for h in known if h > 0.0), -sum(h for h in known if h < 0.0), 0.0)
    out.update(method="reaction_heat", conditions=rows, recovered_flux_imbalance=estimate)
    faces_note = "outflow_by_face names the source of each face"
    missing = sum(r.get("nodes_without_value", 0) for r in rows)
    if missing:  # a sum without them is not the heat of the body, so it is no balance and no stored heat
        out.update(imbalance=None, nodes_without_value=missing, **{"stored" if step.kind == "time" else "residual": None},
                   note=f"heat put in by every thermal condition (positive in); reaction_heat is NaN at {missing} fixed-temperature "
                        f"node(s), which are left out, so the balance is not judged; {faces_note}")
    elif step.kind == "time":
        out.update(imbalance=None, stored=total,
                   note=f"heat put in by every thermal condition (positive in); in a transient their sum is the heat being stored; {faces_note}")
    else:
        out.update(imbalance=abs(total) / flow if flow > HEAT_FLOW_FLOOR else None, residual=total,
                   note=f"heat put in by every thermal condition (positive in), which adds up to zero in steady state; {faces_note}")
    return out, None


#: What ``source`` means in a row of ``outflow_by_face``: ``outflow_note`` of the summary's heat balance.
FACE_SOURCE_NOTE = ("a face with source 'condition' has its film, radiation or given heat flow integrated over it, which is exact for "
                    "the solved temperatures; source 'recovered_flux' is an estimate from the recovered nodal fluxes, and "
                    "recovered_flux_faces.error (W) is how far those faces together are from what the thermal conditions leave for them "
                    "(null when that is not known)")


def _recovered_outflow(mesh: Mesh, step: ResultStep) -> dict[int, float]:
    """Heat (W) leaving through each CAD face by the recovered nodal ``heat_flux``: an estimate."""
    q = np.asarray(step.node_fields["heat_flux"], dtype=np.float64)
    return {int(f): face_flux(mesh, q, [int(f)]) for f in mesh.face_ids()}


def _surface_rule(backend: str) -> int:
    """The face rule the solver used: sums close to round-off only with it."""
    from fea.fem.thermal import CCX_SURFACE_RULE_DEGREE, SURFACE_RULE_DEGREE

    return CCX_SURFACE_RULE_DEGREE if backend.startswith("ccx") else SURFACE_RULE_DEGREE


def _condition_outflow(mesh: Mesh, study: Mapping[str, Any], step: ResultStep, backend: str) -> dict[int, float]:
    """Heat (W) leaving through each face whose thermal conditions say it: ``{face id: outflow}``.

    A film ``h (T - T_air)`` and radiation are integrated over the face with the solved temperatures, a given heat flow
    or flux is taken as given, and the films an electronics-cooling run put on a face are read from the step
    (``meta["films"]``). All of that is what the solved equations hold, unlike the recovered nodal flux. Left out: a
    face held at a temperature (its heat is ``reaction_heat``), a face without any such condition, a face between two
    bodies, and a face with a condition that cannot be evaluated.
    """
    from fea.fem.thermal import STEFAN_BOLTZMANN

    degree = _surface_rule(backend)
    have = {int(f) for f in mesh.face_ids()}
    meta = mesh.meta if isinstance(mesh.meta, Mapping) else {}
    barred = {int(f) for pair in meta.get("interfaces") or () for f in pair} | {int(f) for f in meta.get("shared_faces") or ()}
    T = step.node_fields["temperature"] if "temperature" in step.node_fields else None
    T = None if T is None else np.asarray(T, dtype=np.float64)
    known = T is not None and bool(np.isfinite(T).all())
    out: dict[int, float] = {}

    def add(face: int, outflow: float) -> None:
        out[face] = out.get(face, 0.0) + float(outflow)

    for cond in study.get("thermal", []) or []:
        kind = cond.get("kind")
        if kind == "internal_heat":
            continue
        faces = sorted(_ids(cond.get("faces")))
        if not faces or not set(faces) <= have:
            return {}  # it is not known which faces this condition is on, so no face can be said to be complete
        if kind in ("convection", "radiation") and known:
            ambient = float(cond["ambient_temperature"])
            for f in faces:
                tris, N, wdA, _, _ = _face_quad(mesh, [f], degree)
                Tq = T[tris] @ N.T
                if kind == "convection":
                    density = float(cond["coefficient"]) * (Tq - ambient)
                else:
                    density = _effective_emissivity(cond) * STEFAN_BOLTZMANN * (Tq**4 - ambient**4)
                add(f, (wdA * density).sum())
        elif kind in ("heat_flow", "heat_flux") and _power_factor(study, cond, step) is not None:
            factor = _power_factor(study, cond, step)
            areas = {f: face_area(mesh, [f], degree=degree) for f in faces}
            flux = float(cond["flux"]) if kind == "heat_flux" else float(cond["power"]) / sum(areas.values())
            for f in faces:
                add(f, -factor * flux * areas[f])
        else:
            barred.update(faces)
    films = step.meta.get("films") if isinstance(step.meta, Mapping) else None
    for row in films if isinstance(films, Sequence) and not isinstance(films, str) else ():
        if not isinstance(row, Mapping) or row.get("face") not in have:
            continue
        given_off = [row.get("convection"), row.get("radiation")]
        if all(isinstance(p, (int, float)) and not isinstance(p, bool) and np.isfinite(p) for p in given_off):
            add(int(row["face"]), sum(given_off))
        else:
            barred.add(int(row["face"]))
    return {f: v for f, v in out.items() if f not in barred}


def _outflow_by_face(mesh: Mesh, study: Mapping[str, Any], step: ResultStep, backend: str, recovered: Mapping[int, float],
                     rows: Sequence[Mapping[str, Any]] | None) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """One row per face (``face``, ``outflow``, ``source``), and what is known about the faces left to the recovered flux.

    ``rows`` are the heat inputs of every condition (``_heat_inputs``), or None. With them the heat that the faces
    without a number of their own must carry together is known exactly: all that leaves through the boundary, less what
    the other faces carry. ``error`` is the distance of the recovered flux from that.
    """
    exact = _condition_outflow(mesh, study, step, backend)
    by_face = [{"face": f, "outflow": exact.get(f, v), "source": "condition" if f in exact else "recovered_flux"} for f, v in recovered.items()]
    rest = [e for e in by_face if e["source"] == "recovered_flux"]
    if not rest:
        return by_face, None
    said = float(sum(e["outflow"] for e in rest))
    block: dict[str, Any] = {"faces": [e["face"] for e in rest], "outflow": said, "expected": None, "error": None}
    meta = mesh.meta if isinstance(mesh.meta, Mapping) else {}
    boundary = [r.get("heat_in") for r in rows or () if r.get("kind") != "internal_heat"]
    if rows is not None and None not in boundary and not any(r.get("nodes_without_value") for r in rows) and not meta.get("shared_faces"):
        expected = -float(sum(boundary)) - float(sum(exact.values()))
        block.update(expected=expected, error=abs(said - expected))
    return by_face, block


def face_heat_flow(mesh: Mesh, study: Mapping[str, Any], step: ResultStep, face_ids: Sequence[int], *, backend: str = "") -> dict[str, Any]:
    """Heat (W) leaving the part through the given faces together, and what the number rests on.

    ``step`` needs ``heat_flux``; with ``temperature`` and ``reaction_heat`` more is known. Returns ``outflow``,
    ``source`` ("condition": every face has its film, radiation or given heat flow integrated over it, exact for the
    solved temperatures; "recovered_flux": an estimate from the recovered nodal flux; "mixed"), ``recovered`` (the
    estimate for these faces, whatever the source) and, unless the source is "condition", ``error``: how far the
    recovered flux is off over ``error_faces``, all the faces it is the only number for (None when not known).
    """
    rows = None
    if "reaction_heat" in step.node_fields and "temperature" in step.node_fields:
        rows, _ = _heat_inputs(mesh, study, step, backend)
    recovered = _recovered_outflow(mesh, step)
    by_face, rest = _outflow_by_face(mesh, study, step, backend, recovered, rows)
    asked = {int(f) for f in face_ids}
    mine = [e for e in by_face if e["face"] in asked]
    sources = {e["source"] for e in mine}
    out: dict[str, Any] = {"outflow": float(sum(e["outflow"] for e in mine)), "source": sources.pop() if len(sources) == 1 else "mixed",
                           "recovered": float(sum(recovered[e["face"]] for e in mine)), "unit": "W"}
    if out["source"] != "condition":
        out.update(error=rest["error"] if rest else None, error_faces=rest["faces"] if rest else [],
                   expected=rest["expected"] if rest else None, estimated=rest["outflow"] if rest else None)
    return _js(out)


def _heat_inputs(mesh: Mesh, study: Mapping[str, Any], step: ResultStep, backend: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Heat (W, positive into the body) of each thermal condition of the study, or None and the reason it is unknown."""
    from fea.fem.thermal import STEFAN_BOLTZMANN

    heat = np.asarray(step.node_fields["reaction_heat"], dtype=np.float64)
    T = np.asarray(step.node_fields["temperature"], dtype=np.float64)
    if not np.isfinite(T).all():
        return None, "the temperature has values that are not finite"
    degree = _surface_rule(backend)  # the balance closes to round-off only with the face rule the solver used
    rows: list[dict[str, Any]] = []
    owner = np.full(mesh.n_nodes, -1)
    for i, cond in enumerate(study.get("thermal", []) or []):
        kind = cond.get("kind")
        row: dict[str, Any] = {"condition": i, "kind": kind}
        rows.append(row)
        if kind != "internal_heat":
            row["faces"] = sorted(_ids(cond.get("faces")))
            if not row["faces"]:
                return None, f"thermal condition {i} ({kind}) has unresolved faces"
        if kind == "fixed_temperature":
            owner[mesh.face_nodes(row["faces"])] = i  # a node on two of them follows the last one
        elif kind in ("heat_flow", "heat_flux", "internal_heat"):
            factor = _power_factor(study, cond, step)
            if factor is None:
                return None, f"thermal condition {i} follows load history '{cond['amplitude']}' and its value at this step is unknown"
            size = float(cond["flux"]) * face_area(mesh, row["faces"], degree=degree) if kind == "heat_flux" else float(cond["power"])
            row["heat_in"] = factor * size
        elif kind in ("convection", "radiation"):
            tris, N, wdA, _, _ = _face_quad(mesh, row["faces"], degree)
            Tq, ambient = T[tris] @ N.T, float(cond["ambient_temperature"])
            if kind == "convection":
                density = float(cond["coefficient"]) * (ambient - Tq)
            else:
                density = _effective_emissivity(cond) * STEFAN_BOLTZMANN * (ambient**4 - Tq**4)
            row["heat_in"] = float((wdA * density).sum())
        else:
            return None, f"thermal condition {i} has the unknown kind {kind!r}"
    for row in rows:
        if row["kind"] == "fixed_temperature":
            row.update(_finite_sum(heat[owner == row["condition"]]))
    if np.any(heat[owner < 0]):  # the study does not say which condition holds these nodes
        rows.append({"condition": None, "kind": "fixed_temperature", **_finite_sum(heat[owner < 0])})
    rows.extend(_engine_heat_rows(step))
    return rows, None


def _engine_heat_rows(step: ResultStep) -> list[dict[str, Any]]:
    """Heat (W, positive in) of conditions the engine added itself, as the runner recorded them in the step.

    The electronics-cooling runner cools the faces through films that are not conditions of the study; it lists
    them under ``meta["heat_balance"]["by_condition"]`` with ``source == "environment"``. Without them the
    study's own heat sources would have nothing to balance against.
    """
    recorded = step.meta.get("heat_balance") if isinstance(step.meta, Mapping) else None
    entries = recorded.get("by_condition") if isinstance(recorded, Mapping) else None
    rows: list[dict[str, Any]] = []
    for entry in entries if isinstance(entries, Sequence) and not isinstance(entries, str) else ():
        if not isinstance(entry, Mapping) or entry.get("source") != "environment":
            continue
        power = entry.get("power")
        if isinstance(power, bool) or not isinstance(power, (int, float)) or not np.isfinite(power):
            continue
        rows.append({"condition": None, "kind": entry.get("kind"), "source": "environment",
                     "faces": sorted(int(i) for i in entry.get("ids") or ()), "heat_in": float(power)})
    return rows


def _effective_emissivity(cond: Mapping[str, Any]) -> float:
    """What the solvers use for a stored radiation condition: the emissivity with the view factor in it."""
    from fea.core.study import Radiation

    return Radiation.model_construct(emissivity=float(cond["emissivity"]), view_factor=float(cond.get("view_factor", 1.0))).effective_emissivity


def _finite_sum(heat: np.ndarray) -> dict[str, Any]:
    """The sum over the nodes that have a value (None when none has), and how many have not."""
    ok = np.isfinite(heat)
    out: dict[str, Any] = {"heat_in": float(heat[ok].sum()) if ok.any() or not heat.size else None}
    if not ok.all():
        out["nodes_without_value"] = int(heat.size - ok.sum())
    return out


def _power_factor(study: Mapping[str, Any], cond: Mapping[str, Any], step: ResultStep) -> float | None:
    """What the condition's load history multiplies its power by at this step; None when that cannot be told."""
    name = cond.get("amplitude")
    if name is None:
        return 1.0
    time = step.value if step.kind == "time" else step.meta.get("time")
    history = next((a for a in study.get("amplitudes", []) or [] if a.get("name") == name), None)
    if history is None or not isinstance(time, (int, float)):
        return None
    from fea.core.study import Amplitude
    from fea.fem.loads import amplitude_value

    return amplitude_value(Amplitude(**history), float(time))
