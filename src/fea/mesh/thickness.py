"""Wall-thickness map of a triangle surface, by ray casting on the GPU (NVIDIA Warp) or in NumPy.

Thin walls decide the mesh: a mesher that does not know a wall is 1 mm thick puts one element
through it and gets bending wrong. This module measures the wall thickness at sample points on the
surface before any meshing, so the engine can pick an element size, warn about walls too thin for
a chosen size, and say where the part is thinnest.

Input is a plain triangle surface: ``vertices (nv, 3)`` in metres, ``triangles (nt, 3)``, and
optionally one CAD face id per triangle. The surface should be closed and outward-oriented (the
normal ``(v1 - v0) x (v2 - v0)`` points out of the material), as ``Mesh.tris[:, :3]`` is.

Methods
-------
``ray``
    From each sample, cast a ray along the inward normal; the thickness is the distance to where
    the ray leaves the material. Exact for parallel walls.
``sphere``
    The diameter of the largest ball inside the material that touches the sample point, found by
    the shrinking-ball iteration (Ma, Bae, Choi, Ramanathan, 2012) started from half the ray
    value. Better than the ray in tapered walls and at junctions, where the ray runs along a rib
    or through a corner block. Costs one ray pass plus about ten nearest-point queries per sample.

How the classic failure cases are handled
-----------------------------------------
* Self hit: a ray that starts on its own triangle hits it at t = 0. Rays start a small distance
  (``SELF_HIT_OFFSET_REL`` of the bounding-box diagonal) inside the surface, and every hit distance
  is then recomputed in float64 from the true sample point against the plane of the hit triangle.
* Grazing rays and leaks: a ray through an edge or a crack of the far wall can slip past it and
  read far too much. Each sample also casts a ring of ``cone_rays - 1`` rays tilted by
  ``cone_half_angle_deg``. Ring rays that leave through a wall facing the sample (not through a
  side face near a convex edge) give depths projected on the normal; their median is the ring
  consensus. The central ray wins unless it failed or reads more than ``CONE_AGREE_REL`` above the
  consensus; then the consensus is used (status ``ring``).
* Concave corners: samples lie inside triangles, never on edges, so the inward normal is defined
  and the ring stays in the material. Near a re-entrant corner the ray crosses the corner block and
  reads its size, which is real material but more than the wall; the sphere method reads the
  inscribed ball there instead.
* Convex edges (sphere method): near a convex edge the ball touching the sample is pinched by the
  adjacent face (a branch of the medial axis that ends at the edge), so its diameter goes to zero at
  the edge although the wall is not thin there. A ball whose two contacts subtend less than
  ``SPHERE_MIN_SEPARATION_DEG`` at its centre is an edge ball and keeps the ray value; the
  shrinking stops as soon as a contact is of that kind. On a faceted convex curved surface (a
  tessellated cylinder, sphere or outer fillet) every facet edge is such an edge, so there the
  sphere method keeps the ray value, which is the right chord for a smooth convex wall.
* Narrow end faces (both methods): on the rim of a plate or the top of a rib, both methods read
  along the wall, not across it. The wall's thinness shows on its two large faces, which is where
  the minimum and the thin-region report find it.
* Open surfaces: a ray that leaves through a hole hits nothing (status ``miss``, thickness NaN).
  The surface topology (boundary and non-manifold edges) is checked and reported.
* Inward-oriented surfaces: a closed surface with negative enclosed volume is flipped and the flip
  is recorded. A ray whose first hit is the front of a face started outside the material (wrongly
  oriented patch, overlapping bodies): status ``front_hit``, thickness NaN unless the ring agrees.
* Precision: the GPU traverses in float32 on coordinates centred on the bounding box; distances are
  recomputed in float64, so GPU and NumPy agree to round-off when they hit the same plane.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from fea.core.errors import InputError, MeshError
from fea.core.gpu import build_once, cuda_available, device_name, warp
from fea.mesh.walls import FEWEST_ELEMENTS, SUGGESTED_DIVISIONS, SUGGESTED_ELEMENTS

log = logging.getLogger(__name__)

__all__ = [
    "STATUS",
    "ThicknessMap",
    "suggest_element_size",
    "surface_from_mesh",
    "thickness_map",
    "thin_region_report",
    "wall_thickness_summary",
]

# ------------------------------------------------------------------------------------------------
# Named defaults. Every number here is a suggestion the owner reviews.
# ------------------------------------------------------------------------------------------------
CONE_RAYS = 7  #: rays per sample: the inward normal plus a ring of six
CONE_HALF_ANGLE_DEG = 10.0  #: tilt of the ring rays from the inward normal
CONE_AGREE_REL = 0.10  #: the central ray may read at most this much above the ring consensus
CONE_MIN_RING_FRACTION = 0.5  #: share of ring rays that must reach a facing wall to form a consensus
OPPOSING_WALL_MAX_DEG = 60.0  #: a ring hit counts if the far wall's normal is within this of the ray
SELF_HIT_OFFSET_REL = 1e-6  #: ray start inside the surface, as a fraction of the bbox diagonal
RAY_MAX_DISTANCE_REL = 4.0  #: hits farther than this many bbox diagonals count as misses
SPHERE_MIN_SEPARATION_DEG = 120.0  #: smaller contact angles mark an edge ball (convex edge, not a wall)
SPHERE_MAX_ITER = 64  #: shrinking-ball iterations per sample
SPHERE_EPS_REL = 1e-6  #: surface closer than radius minus this (x bbox diagonal) is inside the ball
SPHERE_REFINE_ITER = 16  #: float64 tangency iterations on the final contact triangle
ELEMENTS_THROUGH_THICKNESS = SUGGESTED_ELEMENTS  #: elements through the thinnest wall
SIZE_CAP_DIAGONAL_DIVISOR = SUGGESTED_DIVISIONS  #: size never above bbox diagonal / this
THIN_WALL_MIN_ELEMENTS = float(FEWEST_ELEMENTS)  #: thin_region_report flags walls with fewer elements than this through them
SUMMARY_PERCENTILES = (1.0, 5.0, 50.0, 95.0)  #: area-weighted percentiles in summaries
AUTO_NUMPY_MAX_PAIRS = 4_000_000  #: device=None uses NumPy up to this many ray-triangle pairs
NUMPY_MAX_PAIRS = 2_000_000_000  #: refuse brute force beyond this many ray-triangle pairs
NUMPY_CHUNK_PAIRS = 1_000_000  #: pairs per NumPy chunk (bounds memory to a few hundred MB)
BVH_CONSTRUCTOR = "lbvh"  #: Warp BVH builder on the GPU ("lbvh", "sah", "median", "cubql")
WELD_TOL_REL = 2.0**-20  #: vertices closer than about this (x bbox diagonal) are one vertex for topology checks

#: Per-sample status codes. Negative codes carry thickness NaN.
STATUS = {
    "central": 0,  # the central ray along the inward normal
    "ring": 1,  # the central ray failed or leaked; the ring consensus was used
    "ball": 2,  # sphere method: inscribed-ball diameter
    "edge_ball": 3,  # sphere method: ball pinched at a convex edge, the ray value was kept
    "miss": -1,  # no hit: open surface or a leak the ring could not cover
    "front_hit": -2,  # the ray started outside the material (orientation or overlap problem)
    "degenerate": -3,  # zero-area triangle, no normal
}
_STATUS_NAME = {v: k for k, v in STATUS.items()}


# ------------------------------------------------------------------------------------------------
# Result
# ------------------------------------------------------------------------------------------------
@dataclass(eq=False)
class ThicknessMap:
    """Wall thickness sampled on a triangle surface, in metres."""

    method: str
    device: str
    points: np.ndarray  # (ns, 3) sample points on the surface
    normals: np.ndarray  # (ns, 3) outward unit normals at the samples
    sample_triangle: np.ndarray  # (ns,) triangle of each sample (samples_per_triangle per triangle)
    thickness: np.ndarray  # (ns,) wall thickness, NaN where there is no valid measurement
    ray_thickness: np.ndarray  # (ns,) the ray value (equal to thickness for method="ray")
    opposite: np.ndarray  # (ns, 3) the other side of the wall: ray exit or the ball's second contact
    status: np.ndarray  # (ns,) int8 codes from STATUS
    weights: np.ndarray  # (ns,) surface area each sample stands for, m^2
    triangle_thickness: np.ndarray  # (nt,) thinnest sample of each triangle, NaN if none valid
    face_ids: np.ndarray | None  # (nt,) CAD face id per triangle, if given
    n_rays: int  # rays cast
    n_point_queries: int  # nearest-point queries (sphere method)
    time_s: float  # wall time of thickness_map
    timings: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)  # bbox, topology, options
    adjacency: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))  # edge-sharing triangle pairs

    # ---------------------------------------------------------------- sizes and masks
    @property
    def n_samples(self) -> int:
        return int(self.thickness.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangle_thickness.shape[0])

    @property
    def valid(self) -> np.ndarray:
        """Mask of samples with a valid thickness."""
        return np.isfinite(self.thickness)

    @property
    def bbox_diagonal(self) -> float:
        return float(self.info["bbox_diagonal_m"])

    # ---------------------------------------------------------------- statistics
    @property
    def min_thickness(self) -> float:
        """Thinnest valid sample, metres (NaN if none)."""
        ok = self.valid
        return float(self.thickness[ok].min()) if ok.any() else float("nan")

    def percentile(self, q: float) -> float:
        """Area-weighted percentile ``q`` (0-100) of the valid samples, metres."""
        ok = self.valid
        return _weighted_percentile(self.thickness[ok], self.weights[ok], q)

    def thinnest(self) -> dict[str, Any]:
        """Where the wall is thinnest: point, opposite point, triangle, face, thickness."""
        ok = self.valid
        if not ok.any():
            return {"thickness_m": None}
        i = int(np.flatnonzero(ok)[np.argmin(self.thickness[ok])])
        return _sample_record(self, i)

    def status_counts(self) -> dict[str, int]:
        """Number of samples per status name."""
        codes, counts = np.unique(self.status, return_counts=True)
        return {_STATUS_NAME[int(c)]: int(n) for c, n in zip(codes, counts, strict=True)}

    def face_summaries(self) -> dict[int, dict[str, Any]]:
        """Per CAD face: area, sample counts, min, area-weighted percentiles, max, thinnest point."""
        if self.face_ids is None:
            return {}
        sample_face = self.face_ids[self.sample_triangle]
        out: dict[int, dict[str, Any]] = {}
        order = np.argsort(sample_face, kind="stable")
        ids, starts = np.unique(sample_face[order], return_index=True)
        bounds = np.append(starts, len(order))
        for fid, a, b in zip(ids, bounds[:-1], bounds[1:], strict=True):
            idx = order[a:b]
            t, w = self.thickness[idx], self.weights[idx]
            ok = np.isfinite(t)
            rec: dict[str, Any] = {
                "area_m2": float(w.sum()),
                "n_samples": int(idx.size),
                "n_valid": int(ok.sum()),
            }
            if ok.any():
                j = int(idx[ok][np.argmin(t[ok])])
                rec.update(
                    min_m=float(t[ok].min()),
                    p5_m=_weighted_percentile(t[ok], w[ok], 5.0),
                    median_m=_weighted_percentile(t[ok], w[ok], 50.0),
                    max_m=float(t[ok].max()),
                    thinnest_point_m=self.points[j].tolist(),
                )
            out[int(fid)] = rec
        return out


def _sample_record(tmap: ThicknessMap, i: int) -> dict[str, Any]:
    tri = int(tmap.sample_triangle[i])
    return {
        "thickness_m": float(tmap.thickness[i]),
        "point_m": tmap.points[i].tolist(),
        "opposite_m": tmap.opposite[i].tolist(),
        "normal": tmap.normals[i].tolist(),
        "triangle": tri,
        "face_id": None if tmap.face_ids is None else int(tmap.face_ids[tri]),
        "sample": i,
        "status": _STATUS_NAME[int(tmap.status[i])],
    }


# ------------------------------------------------------------------------------------------------
# Public functions
# ------------------------------------------------------------------------------------------------
def thickness_map(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    face_ids: np.ndarray | None = None,
    samples_per_triangle: int = 1,
    device: str | int | None = None,
    method: str = "ray",
    cone_rays: int = CONE_RAYS,
    cone_half_angle_deg: float = CONE_HALF_ANGLE_DEG,
) -> ThicknessMap:
    """Measure the wall thickness at sample points on a closed, outward-oriented triangle surface.

    ``samples_per_triangle`` must be a square (1, 4, 9, ...): the centroids of the triangle split
    into that many equal parts. ``device``: None picks NumPy for small inputs and the GPU
    ``settings().gpu_device`` otherwise; "numpy" is the float64 brute-force reference; "cuda",
    "cuda:N" or N use Warp on that GPU; "cpu" uses Warp's CPU BVH, which None also picks when this
    process has no GPU or may not use one. ``cone_rays=1`` casts only the central ray.
    """
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    if method not in ("ray", "sphere"):
        raise InputError(f"unknown thickness method {method!r}", code="bad_option", hint='use "ray" or "sphere"')
    if int(cone_rays) != cone_rays or cone_rays < 1:
        raise InputError("cone_rays must be a positive integer", code="bad_option")
    if not 0.0 < cone_half_angle_deg <= 45.0:
        raise InputError("cone_half_angle_deg must be in (0, 45]", code="bad_option")
    cone_rays = int(cone_rays)
    V, T, F = _as_surface(vertices, triangles, face_ids)
    pattern = _sample_pattern(samples_per_triangle)

    used = _used_vertices(T, V.shape[0])
    lo, hi = V[used].min(axis=0), V[used].max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if not diag > 0.0:
        raise InputError("the surface has zero extent", code="bad_surface")
    centre = 0.5 * (lo + hi)

    t0 = time.perf_counter()
    topo, adjacency = _topology(V, T, used, diag)
    timings["topology"] = time.perf_counter() - t0

    # samples, normals, weights; flip an inward-oriented closed surface first
    t0 = time.perf_counter()
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cross = np.cross(B - A, C - A)
    volume = float(np.einsum("ij,ij->", A - centre, cross) / 6.0)
    flipped = False
    if topo["closed"] and volume < 0.0:
        T, B, C, cross, volume, flipped = T[:, [0, 2, 1]], C, B, -cross, -volume, True
        log.warning("the surface was inward-oriented; flipped every triangle")
    elif not topo["closed"]:
        log.warning(
            "the surface is not closed (%d boundary, %d non-manifold edges): rays may escape and orientation is unchecked",
            topo["n_boundary_edges"], topo["n_nonmanifold_edges"],
        )
    twice_area = np.linalg.norm(cross, axis=1)
    degenerate = twice_area <= (1e-12 * diag) ** 2
    tri_normal = cross / np.where(degenerate, 1.0, twice_area)[:, None]
    k = pattern.shape[0]
    pts = (A[:, None, :] + pattern[None, :, 0, None] * (B - A)[:, None, :] + pattern[None, :, 1, None] * (C - A)[:, None, :])
    points = pts.reshape(-1, 3)
    sample_triangle = np.repeat(np.arange(len(T), dtype=np.int64), k)
    normals = tri_normal[sample_triangle]
    weights = (0.5 * twice_area / k)[sample_triangle]
    good = ~degenerate[sample_triangle]
    timings["sampling"] = time.perf_counter() - t0

    n_samples = points.shape[0]
    n_good = int(good.sum())
    n_rays = n_good * cone_rays
    dev = _resolve_device(device, n_rays * len(T))
    scene = _make_scene(dev, V, T, centre, timings)
    try:
        thick = np.full(n_samples, np.nan)
        opposite = np.full((n_samples, 3), np.nan)
        status = np.full(n_samples, STATUS["degenerate"], dtype=np.int8)
        sel = np.flatnonzero(good)
        rt, rs, ro = _ray_pass(scene, points[sel], -normals[sel], A, tri_normal, diag, cone_rays, cone_half_angle_deg, timings)
        thick[sel], status[sel], opposite[sel] = rt, rs, ro
        ray_thick = thick.copy()
        n_queries = 0
        if method == "sphere":
            ok = sel[np.isfinite(rt)]
            st, ss, so, n_queries = _sphere_pass(scene, points[ok], -normals[ok], ray_thick[ok], A, B, C, diag, timings)
            thick[ok], status[ok], opposite[ok] = st, ss, so
    finally:
        scene.close()

    t0 = time.perf_counter()
    per_tri = np.where(np.isfinite(thick), thick, np.inf).reshape(len(T), k).min(axis=1)
    per_tri[~np.isfinite(per_tri)] = np.nan
    timings["reduce"] = time.perf_counter() - t0

    info = {
        "bbox_min_m": lo.tolist(),
        "bbox_max_m": hi.tolist(),
        "bbox_diagonal_m": diag,
        "n_triangles": int(len(T)),
        "n_degenerate_triangles": int(degenerate.sum()),
        "enclosed_volume_m3": float(volume),
        "flipped_orientation": flipped,
        "samples_per_triangle": int(k),
        "cone_rays": cone_rays,
        "cone_half_angle_deg": float(cone_half_angle_deg),
        **topo,
    }
    tmap = ThicknessMap(
        method=method, device=dev, points=points, normals=normals, sample_triangle=sample_triangle,
        thickness=thick, ray_thickness=ray_thick, opposite=opposite, status=status, weights=weights,
        triangle_thickness=per_tri, face_ids=F, n_rays=int(n_rays), n_point_queries=int(n_queries),
        time_s=time.perf_counter() - t_start, timings=timings, info=info, adjacency=adjacency,
    )
    log.info(
        "thickness map (%s, %s): %d samples, %d rays, min %.4g m, %.3f s",
        method, dev, n_samples, n_rays, tmap.min_thickness, tmap.time_s,
    )
    return tmap


def surface_from_mesh(mesh, *, split_quadratic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The boundary of a ``Mesh`` as ``(vertices, triangles, face_ids)``; TRI6 split in four if asked."""
    if not split_quadratic:
        return mesh.nodes, np.ascontiguousarray(mesh.tris[:, :3]), mesh.tri_face
    t = mesh.tris
    sub = np.stack([t[:, [0, 3, 5]], t[:, [3, 1, 4]], t[:, [5, 4, 2]], t[:, [3, 4, 5]]], axis=1).reshape(-1, 3)
    return mesh.nodes, sub, np.repeat(mesh.tri_face, 4)


def wall_thickness_summary(tmap: ThicknessMap) -> dict[str, Any]:
    """A JSON-safe summary: minimum and where, percentiles, per-face table, counts and timings."""
    ok = tmap.valid
    out: dict[str, Any] = {
        "units": "m",
        "method": tmap.method,
        "device": tmap.device,
        "n_samples": tmap.n_samples,
        "n_valid": int(ok.sum()),
        "n_rays": tmap.n_rays,
        "n_point_queries": tmap.n_point_queries,
        "status_counts": tmap.status_counts(),
        "min_m": _f(tmap.min_thickness),
        "thinnest": _jsonable(tmap.thinnest()),
        "percentiles_m": {f"p{q:g}": _f(tmap.percentile(q)) if ok.any() else None for q in SUMMARY_PERCENTILES},
        "max_m": _f(tmap.thickness[ok].max()) if ok.any() else None,
        "faces": {str(k): _jsonable(v) for k, v in tmap.face_summaries().items()},
        "surface": _jsonable({k: tmap.info[k] for k in (
            "n_triangles", "closed", "n_boundary_edges", "n_nonmanifold_edges", "n_inconsistent_edges",
            "n_degenerate_triangles", "flipped_orientation", "enclosed_volume_m3", "bbox_diagonal_m",
        )}),
        "options": _jsonable({k: tmap.info[k] for k in ("samples_per_triangle", "cone_rays", "cone_half_angle_deg")}),
        "time_s": _f(tmap.time_s),
        "timings_s": {k: _f(v) for k, v in tmap.timings.items()},
    }
    return out


def suggest_element_size(
    tmap: ThicknessMap,
    *,
    elements_through_thickness: float | None = None,
    fidelity: str = "accurate",
) -> float:
    """Target element size in metres: thinnest wall / elements through it, capped by the part size.

    Defaults come from ``ELEMENTS_THROUGH_THICKNESS`` and ``SIZE_CAP_DIAGONAL_DIVISOR`` for the
    fidelity ("quick" or "accurate"); "custom" needs ``elements_through_thickness`` and has no cap.
    """
    if elements_through_thickness is None:
        if fidelity not in ELEMENTS_THROUGH_THICKNESS:
            raise InputError(
                f"fidelity {fidelity!r} has no default number of elements through the thickness",
                code="bad_option", hint="pass elements_through_thickness",
            )
        n = ELEMENTS_THROUGH_THICKNESS[fidelity]
    else:
        n = float(elements_through_thickness)
    if not n > 0.0:
        raise InputError("elements_through_thickness must be positive", code="bad_option")
    t = tmap.min_thickness
    if not math.isfinite(t):
        raise MeshError(
            "the thickness map has no valid measurement", code="no_thickness",
            hint="check that the surface is closed and outward-oriented",
        )
    h = t / n
    cap = SIZE_CAP_DIAGONAL_DIVISOR.get(fidelity)
    if cap:
        h = min(h, tmap.bbox_diagonal / cap)
    return float(h)


def thin_region_report(
    tmap: ThicknessMap,
    element_size: float,
    *,
    min_elements: float = THIN_WALL_MIN_ELEMENTS,
) -> list[dict[str, Any]]:
    """Connected surface regions whose wall gets fewer than ``min_elements`` elements at this size.

    Regions are edge-connected triangles whose thinnest sample is below ``min_elements *
    element_size``; they are sorted thinnest first. Every value is JSON-safe and in SI units.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not element_size > 0.0:
        raise InputError("element_size must be positive", code="bad_option")
    limit = min_elements * element_size
    tri_t = tmap.triangle_thickness
    flagged = np.isfinite(tri_t) & (tri_t < limit)
    if not flagged.any():
        return []
    nt = tmap.n_triangles
    adj = tmap.adjacency
    keep = flagged[adj[:, 0]] & flagged[adj[:, 1]] if adj.size else np.zeros(0, dtype=bool)
    edges = adj[keep]
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(nt, nt))
    _, labels = connected_components(graph, directed=False)
    tris = np.flatnonzero(flagged)
    region_of = labels[tris]
    k = tmap.n_samples // nt
    reports = []
    for lab in np.unique(region_of):
        rt = tris[region_of == lab]
        samples = (rt[:, None] * k + np.arange(k)[None, :]).ravel()
        t, w = tmap.thickness[samples], tmap.weights[samples]
        ok = np.isfinite(t)
        i = int(samples[ok][np.argmin(t[ok])])
        tmin = float(tmap.thickness[i])
        pts = tmap.points[samples]
        faces = None if tmap.face_ids is None else sorted(int(x) for x in np.unique(tmap.face_ids[rt]))
        where = f"face(s) {faces}" if faces is not None else f"{len(rt)} triangle(s)"
        reports.append({
            "face_ids": faces,
            "n_triangles": int(len(rt)),
            "area_m2": float(w.sum()),
            "min_thickness_m": tmin,
            "median_thickness_m": _weighted_percentile(t[ok], w[ok], 50.0),
            "elements_through": tmin / element_size,
            "element_size_m": float(element_size),
            "min_elements": float(min_elements),
            "thinnest": _jsonable(_sample_record(tmap, i)),
            "bbox_min_m": pts.min(axis=0).tolist(),
            "bbox_max_m": pts.max(axis=0).tolist(),
            "message": (
                f"wall {tmin * 1e3:.3g} mm thick on {where} gets {tmin / element_size:.2g} element(s) "
                f"through at {element_size * 1e3:.3g} mm; at least {min_elements:g} wanted"
            ),
        })
    reports.sort(key=lambda r: (r["min_thickness_m"], -r["area_m2"]))
    for n, r in enumerate(reports):
        r["region"] = n
    return reports


# ------------------------------------------------------------------------------------------------
# Input checks, sampling, topology
# ------------------------------------------------------------------------------------------------
def _as_surface(vertices, triangles, face_ids) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    V = np.ascontiguousarray(vertices, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3:
        raise InputError("vertices must have shape (nv, 3)", code="bad_surface")
    T = np.asarray(triangles)
    if T.ndim != 2 or T.shape[1] != 3:
        raise InputError("triangles must have shape (nt, 3)", code="bad_surface", hint="for TRI6 pass tris[:, :3]")
    if T.shape[0] == 0:
        raise InputError("the surface has no triangles", code="bad_surface")
    if not np.issubdtype(T.dtype, np.integer):
        raise InputError("triangles must hold integer vertex indices", code="bad_surface")
    T = np.ascontiguousarray(T, dtype=np.int64)
    if T.min() < 0 or T.max() >= V.shape[0]:
        raise InputError("triangles reference vertices that do not exist", code="bad_surface")
    if not np.isfinite(V[_used_vertices(T, V.shape[0])]).all():
        raise InputError("vertex coordinates contain NaN or infinity", code="bad_surface")
    F = None
    if face_ids is not None:
        F = np.ascontiguousarray(face_ids, dtype=np.int64).reshape(-1)
        if F.shape[0] != T.shape[0]:
            raise InputError("face_ids must have one entry per triangle", code="bad_surface")
    return V, T, F


def _sample_pattern(n: int) -> np.ndarray:
    """Barycentric weights (of v1, v2) of the centroids of a triangle split into ``n`` equal parts."""
    m = int(round(math.sqrt(n))) if n >= 1 else 0
    if m < 1 or m * m != n:
        raise InputError(
            f"samples_per_triangle must be a square number (1, 4, 9, ...), got {n}", code="bad_option",
        )
    up = [((i + 1 / 3) / m, (j + 1 / 3) / m) for i in range(m) for j in range(m - i)]
    down = [((i + 2 / 3) / m, (j + 2 / 3) / m) for i in range(m - 1) for j in range(m - 1 - i)]
    return np.array(up + down, dtype=np.float64)


def _used_vertices(T: np.ndarray, nv: int) -> np.ndarray:
    """Sorted indices of the vertices the triangles use (linear time, no sort)."""
    mask = np.zeros(nv, dtype=bool)
    mask[T.reshape(-1)] = True
    return np.flatnonzero(mask)


def _topology(V: np.ndarray, T: np.ndarray, used: np.ndarray, diag: float) -> tuple[dict[str, Any], np.ndarray]:
    """Weld coincident vertices, count boundary / non-manifold / misoriented edges, list adjacency."""
    # weld on a 21-bit grid per axis packed into one int64 key (1 / WELD_TOL_REL < 2**21)
    q = np.floor((V[used] - V[used].min(axis=0)) / (WELD_TOL_REL * diag) + 0.5).astype(np.int64)
    _, inv = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2], return_inverse=True)
    canon = np.zeros(V.shape[0], dtype=np.int64)
    canon[used] = inv.reshape(-1)
    W = canon[T]
    e = np.stack([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]], axis=1).reshape(-1, 2)  # use u is edge u % 3 of triangle u // 3
    lo, hi = e.min(axis=1), e.max(axis=1)
    key = np.where(lo != hi, lo * (int(inv.max()) + 1) + hi, -1 - np.arange(len(e)))  # collapsed edges never pair
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.ones(len(ks), dtype=bool)
    start[1:] = ks[1:] != ks[:-1]
    first = np.flatnonzero(start)
    counts = np.diff(np.append(first, len(ks)))
    real = ks[first] >= 0
    forward = np.add.reduceat((e[order, 0] < e[order, 1]).astype(np.int64), first)
    n_boundary = int(((counts == 1) & real).sum())
    n_nonmanifold = int(((counts > 2) & real).sum())
    n_inconsistent = int(((counts == 2) & real & (forward != 1)).sum())
    tri = order // 3
    same = ~start[1:]  # consecutive uses of one edge (collapsed edges are never equal)
    pairs = np.column_stack([tri[:-1][same], tri[1:][same]])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    topo = {
        "closed": bool(n_boundary == 0 and n_nonmanifold == 0),
        "n_boundary_edges": n_boundary,
        "n_nonmanifold_edges": n_nonmanifold,
        "n_inconsistent_edges": n_inconsistent,
    }
    return topo, pairs.astype(np.int64)


# ------------------------------------------------------------------------------------------------
# The two passes, shared by every backend
# ------------------------------------------------------------------------------------------------
def _ray_pass(scene, P, din, A, tri_normal, diag, cone_rays, half_angle_deg, timings):
    """Central ray plus ring per sample; returns (thickness, status, opposite point)."""
    t0 = time.perf_counter()
    ns = P.shape[0]
    k = cone_rays - 1
    cos_a, sin_a = math.cos(math.radians(half_angle_deg)), math.sin(math.radians(half_angle_deg))
    if k:
        e1, e2 = _orthonormal_basis(din)
        phi = 2.0 * math.pi * np.arange(k) / k
        ring = (cos_a * din[:, None, :]
                + sin_a * (np.cos(phi)[None, :, None] * e1[:, None, :] + np.sin(phi)[None, :, None] * e2[:, None, :]))
        D = np.concatenate([din[:, None, :], ring], axis=1).reshape(-1, 3)
    else:
        D = din.copy()
    Prep = np.repeat(P, cone_rays, axis=0)
    O = Prep + (SELF_HIT_OFFSET_REL * diag) * D
    timings["ray_setup"] = timings.get("ray_setup", 0.0) + time.perf_counter() - t0

    face = scene.cast(O, D, RAY_MAX_DISTANCE_REL * diag, timings)

    # float64 distance from the true sample point to the plane of the hit triangle
    t0 = time.perf_counter()
    hit = face >= 0
    f = np.where(hit, face, 0)
    fn = tri_normal[f]
    den = np.einsum("ij,ij->i", fn, D)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.einsum("ij,ij->i", fn, A[f] - Prep) / den
    usable = hit & (np.abs(den) > 1e-12)
    back = usable & (den > 0.0) & (t > 0.0)  # leaves the material through the back of a face
    front = usable & (den < 0.0)
    t = np.where(back, t, np.nan).reshape(ns, cone_rays)
    back = back.reshape(ns, cone_rays)
    front = front.reshape(ns, cone_rays)
    t_c = t[:, 0]
    central_ok = back[:, 0]
    if k:
        facing = (np.einsum("ij,ij->i", fn, np.repeat(din, cone_rays, axis=0)) >= math.cos(math.radians(OPPOSING_WALL_MAX_DEG)))
        ring_ok = back[:, 1:] & facing.reshape(ns, cone_rays)[:, 1:]
        consensus = _masked_median(t[:, 1:] * cos_a, ring_ok)
        has_consensus = ring_ok.sum(axis=1) >= max(1, math.ceil(CONE_MIN_RING_FRACTION * k))
        leak = has_consensus & (t_c > (1.0 + CONE_AGREE_REL) * consensus)
        use_central = central_ok & ~leak
        use_ring = ~use_central & has_consensus
    else:
        consensus = np.full(ns, np.nan)
        use_central = central_ok
        use_ring = np.zeros(ns, dtype=bool)
    thick = np.where(use_central, t_c, np.where(use_ring, consensus, np.nan))
    status = np.where(
        use_central, STATUS["central"],
        np.where(use_ring, STATUS["ring"], np.where(front[:, 0], STATUS["front_hit"], STATUS["miss"])),
    ).astype(np.int8)
    opposite = P + thick[:, None] * din
    timings["ray_refine"] = timings.get("ray_refine", 0.0) + time.perf_counter() - t0
    return thick, status, opposite


def _sphere_pass(scene, P, din, ray_t, A, B, C, diag, timings):
    """Shrinking ball from half the ray value; returns (thickness, status, opposite, n_queries)."""
    r0 = 0.5 * ray_t
    eps = SPHERE_EPS_REL * diag
    r, face, edge, n_queries = scene.shrink(P, din, r0, eps, SPHERE_MAX_ITER, _wall_cos(), timings)

    t0 = time.perf_counter()
    shrunk = (face >= 0) & ~edge  # edge balls keep the ray value: no need to refine them
    r = np.minimum(r, r0)
    q = P + (2.0 * r0)[:, None] * din  # unshrunk ball: second contact is the ray exit
    cos_sep = np.where(edge, 1.0, -1.0)
    if shrunk.any():
        idx = np.flatnonzero(shrunk)
        f = face[idx]
        rr, qq = _refine_ball(P[idx], din[idx], r[idx], r0[idx], A[f], B[f], C[f])
        r[idx] = rr
        q[idx] = qq
        c = P[idx] + rr[:, None] * din[idx]
        cq = qq - c
        cos_sep[idx] = -np.einsum("ij,ij->i", din[idx], cq) / np.maximum(np.linalg.norm(cq, axis=1), 1e-300)
    wall = cos_sep <= math.cos(math.radians(SPHERE_MIN_SEPARATION_DEG))
    thick = np.where(wall, 2.0 * r, ray_t)
    status = np.where(wall, STATUS["ball"], STATUS["edge_ball"]).astype(np.int8)
    opposite = np.where(wall[:, None], q, P + ray_t[:, None] * din)
    timings["sphere_refine"] = timings.get("sphere_refine", 0.0) + time.perf_counter() - t0
    return thick, status, opposite, n_queries


def _wall_cos() -> float:
    """A contact q of the ball touching p is a wall contact iff angle(q - p, inward normal) <= this angle.

    For a ball tangent at p through q, the contacts subtend 180 deg - 2 * angle(q - p, n) at the
    centre, so the separation rule is a cone of half-angle (180 - SPHERE_MIN_SEPARATION_DEG) / 2.
    """
    return math.cos(math.radians(0.5 * (180.0 - SPHERE_MIN_SEPARATION_DEG)))


def _refine_ball(P, n, r, rmax, a, b, c):
    """Float64 tangency of the ball touching P (normal n) with its contact triangle (a, b, c)."""
    for _ in range(SPHERE_REFINE_ITER):
        q = _closest_point_on_triangle(P + r[:, None] * n, a, b, c)
        dq = q - P
        den = 2.0 * np.einsum("ij,ij->i", n, dq)
        with np.errstate(divide="ignore", invalid="ignore"):
            rn = np.where(den > 0.0, np.einsum("ij,ij->i", dq, dq) / den, r)
        rn = np.minimum(np.where(np.isfinite(rn), rn, r), rmax)
        done = np.abs(rn - r) <= 1e-13 * np.maximum(r, 1e-300)
        r = rn
        if done.all():
            break
    q = _closest_point_on_triangle(P + r[:, None] * n, a, b, c)
    return r, q


# ------------------------------------------------------------------------------------------------
# Backends: NumPy brute force (float64 reference) and Warp BVH (GPU or CPU)
# ------------------------------------------------------------------------------------------------
def _resolve_device(device, n_pairs: int) -> str:
    if device is None:
        if n_pairs <= AUTO_NUMPY_MAX_PAIRS:
            return "numpy"
        return device_name() if cuda_available() else "cpu"
    if isinstance(device, (int, np.integer)):
        return device_name(int(device))
    d = str(device).strip().lower()
    if d == "numpy":
        if n_pairs > NUMPY_MAX_PAIRS:
            raise InputError(
                f"{n_pairs:.3g} ray-triangle pairs is too many for the NumPy brute force",
                code="too_large", hint='use device=None or "cuda"',
            )
        return d
    if d == "cpu":
        return d
    if d == "cuda" or d.startswith("cuda:"):
        return device_name(d)  # "cuda" is the machine's compute card
    raise InputError(f"unknown device {device!r}", code="bad_option", hint='use None, "numpy", "cpu", "cuda" or "cuda:N"')


def _make_scene(dev: str, V, T, centre, timings):
    if dev == "numpy":
        return _NumpyScene(V, T, timings)
    return _WarpScene(V, T, centre, dev, timings)


class _NumpyScene:
    """Brute-force float64 ray and nearest-point queries; the reference for small inputs."""

    def __init__(self, V, T, timings):
        t0 = time.perf_counter()
        self.A, self.B, self.C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        self.E1, self.E2 = self.B - self.A, self.C - self.A
        self.area2 = np.linalg.norm(np.cross(self.E1, self.E2), axis=1)
        timings["bvh_build"] = time.perf_counter() - t0

    def close(self) -> None:
        pass

    def cast(self, O, D, max_t, timings) -> np.ndarray:
        t0 = time.perf_counter()
        n, N = O.shape[0], self.A.shape[0]
        face = np.full(n, -1, dtype=np.int64)
        chunk = max(1, NUMPY_CHUNK_PAIRS // N)
        A, E1, E2 = self.A[None], self.E1[None], self.E2[None]
        tol = 1e-12  # barycentric slack: a ray through a shared edge hits one of the two triangles
        for s in range(0, n, chunk):
            o, d = O[s:s + chunk, None, :], D[s:s + chunk, None, :]
            pvec = np.cross(d, E2)
            det = np.einsum("ijk,ijk->ij", np.broadcast_to(E1, pvec.shape), pvec)
            ok = np.abs(det) > 1e-12 * self.area2[None, :]
            inv = 1.0 / np.where(ok, det, 1.0)
            tvec = o - A
            u = np.einsum("ijk,ijk->ij", tvec, pvec) * inv
            qvec = np.cross(tvec, E1)
            v = np.einsum("ijk,ijk->ij", np.broadcast_to(d, qvec.shape), qvec) * inv
            t = np.einsum("ijk,ijk->ij", np.broadcast_to(E2, qvec.shape), qvec) * inv
            hit = ok & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol) & (t >= 0.0) & (t <= max_t)
            tt = np.where(hit, t, np.inf)
            j = np.argmin(tt, axis=1)
            best = tt[np.arange(len(j)), j]
            face[s:s + chunk] = np.where(np.isfinite(best), j, -1)
        timings["ray_cast"] = timings.get("ray_cast", 0.0) + time.perf_counter() - t0
        return face

    def nearest(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Squared distance and triangle of the nearest surface point to each X."""
        n, N = X.shape[0], self.A.shape[0]
        d2 = np.full(n, np.inf)
        face = np.full(n, -1, dtype=np.int64)
        chunk = max(1, NUMPY_CHUNK_PAIRS // N)
        for s in range(0, n, chunk):
            x = X[s:s + chunk, None, :]
            Q = _closest_point_on_triangle(x, self.A[None], self.B[None], self.C[None])
            dd = np.einsum("ijk,ijk->ij", Q - x, Q - x)
            dd = np.where(np.isfinite(dd), dd, np.inf)
            j = np.argmin(dd, axis=1)
            d2[s:s + chunk] = dd[np.arange(len(j)), j]
            face[s:s + chunk] = j
        return d2, face

    def shrink(self, P, n, r0, eps, max_iter, wall_cos, timings):
        """Shrinking ball per sample; stops early (edge=True) once a contact leaves the wall cone."""
        t0 = time.perf_counter()
        r = r0.copy()
        face = np.full(len(P), -1, dtype=np.int64)
        edge = np.zeros(len(P), dtype=bool)
        active = np.ones(len(P), dtype=bool)
        queries = 0
        for _ in range(max_iter):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            c = P[idx] + r[idx, None] * n[idx]
            d2, f = self.nearest(c)
            queries += idx.size
            lim = r[idx] - eps
            inside = (lim > 0.0) & (d2 < lim * lim)
            fq = np.where(f >= 0, f, 0)
            q = _closest_point_on_triangle(c, self.A[fq], self.B[fq], self.C[fq])
            dq = q - P[idx]
            den = 2.0 * np.einsum("ij,ij->i", n[idx], dq)
            with np.errstate(divide="ignore", invalid="ignore"):
                rn = np.einsum("ij,ij->i", dq, dq) / den
            step = inside & (den > 0.0) & np.isfinite(rn) & (rn < r[idx])
            side = step & (0.5 * den < wall_cos * np.linalg.norm(dq, axis=1))
            r[idx[step]] = rn[step]
            face[idx[step]] = f[step]
            edge[idx[side]] = True
            active[idx[~step | side]] = False
        timings["sphere_shrink"] = timings.get("sphere_shrink", 0.0) + time.perf_counter() - t0
        return r, face, edge, queries


class _WarpScene:
    """Warp ``wp.Mesh`` (BVH) on a CUDA device or the CPU; float32 on box-centred coordinates."""

    def __init__(self, V, T, centre, dev, timings):
        k = _kernels()
        wp = self.wp = k.wp
        self.k, self.dev, self.centre = k, dev, centre
        t0 = time.perf_counter()
        for kern in (k.cast, k.shrink):
            wp.load_module(kern.module, device=dev)
        timings["kernel_load"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.points = wp.array((V - centre).astype(np.float32), dtype=wp.vec3, device=dev)
        self.indices = wp.array(T.astype(np.int32).reshape(-1), dtype=wp.int32, device=dev)
        wp.synchronize_device(dev)
        timings["mesh_upload"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        builder = BVH_CONSTRUCTOR if dev.startswith("cuda") else "sah"
        self.mesh = wp.Mesh(points=self.points, indices=self.indices, bvh_constructor=builder)
        wp.synchronize_device(dev)
        timings["bvh_build"] = time.perf_counter() - t0

    def close(self) -> None:
        self.mesh = self.points = self.indices = None

    def _vec3(self, X):
        return self.wp.array(np.ascontiguousarray(X, dtype=np.float32), dtype=self.wp.vec3, device=self.dev)

    def cast(self, O, D, max_t, timings) -> np.ndarray:
        wp, dev = self.wp, self.dev
        n = O.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        t0 = time.perf_counter()
        o, d = self._vec3(O - self.centre), self._vec3(D)
        face = wp.empty(n, dtype=wp.int32, device=dev)
        wp.synchronize_device(dev)
        t1 = time.perf_counter()
        wp.launch(self.k.cast, dim=n, inputs=[self.mesh.id, o, d, float(max_t)], outputs=[face], device=dev)
        wp.synchronize_device(dev)
        t2 = time.perf_counter()
        out = face.numpy().astype(np.int64)
        t3 = time.perf_counter()
        timings["ray_upload"] = timings.get("ray_upload", 0.0) + (t1 - t0)
        timings["ray_cast"] = timings.get("ray_cast", 0.0) + (t2 - t1)
        timings["ray_download"] = timings.get("ray_download", 0.0) + (t3 - t2)
        return out

    def shrink(self, P, n, r0, eps, max_iter, wall_cos, timings):
        wp, dev = self.wp, self.dev
        m = P.shape[0]
        if m == 0:
            return np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool), 0
        t0 = time.perf_counter()
        p, nn = self._vec3(P - self.centre), self._vec3(n)
        rr = wp.array(r0.astype(np.float32), dtype=wp.float32, device=dev)
        r_out = wp.empty(m, dtype=wp.float32, device=dev)
        f_out = wp.empty(m, dtype=wp.int32, device=dev)
        it_out = wp.empty(m, dtype=wp.int32, device=dev)
        wp.launch(self.k.shrink, dim=m, inputs=[self.mesh.id, p, nn, rr, int(max_iter), float(eps), float(wall_cos)],
                  outputs=[r_out, f_out, it_out], device=dev)
        wp.synchronize_device(dev)
        r = r_out.numpy().astype(np.float64)
        face = f_out.numpy().astype(np.int64)
        iters = it_out.numpy().astype(np.int64)
        edge = iters < 0  # the kernel marks an edge exit with a negative count
        queries = int(np.abs(iters).sum()) + m
        r = np.where(face >= 0, r, r0)  # an unshrunk ball keeps the exact float64 start radius
        timings["sphere_shrink"] = timings.get("sphere_shrink", 0.0) + time.perf_counter() - t0
        return r, face, edge, queries


@build_once
def _kernels() -> SimpleNamespace:
    """Warp and the two query kernels, defined on first use, for a GPU or Warp's CPU device."""
    wp = warp(cpu_only=True)  # ``_resolve_device`` checks that a GPU may be used before one is asked for

    @wp.kernel(enable_backward=False, module="unique")
    def cast_kernel(
        mesh: wp.uint64,
        origins: wp.array(dtype=wp.vec3),
        dirs: wp.array(dtype=wp.vec3),
        max_t: float,
        face: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        hit = wp.mesh_query_ray(mesh, origins[i], dirs[i], max_t)
        f = int(-1)  # noqa: UP018 - Warp needs a typed declaration to mutate a variable
        if hit.result:
            f = hit.face
        face[i] = f

    @wp.kernel(enable_backward=False, module="unique")
    def shrink_kernel(
        mesh: wp.uint64,
        points: wp.array(dtype=wp.vec3),
        normals: wp.array(dtype=wp.vec3),
        r0: wp.array(dtype=wp.float32),
        max_iter: int,
        eps: float,
        wall_cos: float,
        r_out: wp.array(dtype=wp.float32),
        face_out: wp.array(dtype=wp.int32),
        iter_out: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        p = points[i]
        n = normals[i]
        r = float(r0[i])
        face = int(-1)  # noqa: UP018 - typed so the loop can mutate it
        iters = int(0)  # noqa: UP018
        edge = int(0)  # noqa: UP018
        for _k in range(max_iter):
            lim = r - eps
            if lim <= 0.0:
                break
            c = p + r * n
            res = wp.mesh_query_point_no_sign(mesh, c, lim)
            if not res.result:
                break
            q = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
            dq = q - p
            den = 2.0 * wp.dot(n, dq)
            if den <= 0.0:
                break
            rn = wp.dot(dq, dq) / den
            if rn >= r:
                break
            r = rn
            face = res.face
            iters = iters + 1
            if 0.5 * den < wall_cos * wp.length(dq):  # contact outside the wall cone: an edge ball
                edge = 1
                break
        r_out[i] = r
        face_out[i] = face
        iter_out[i] = wp.where(edge == 1, -iters, iters)

    return SimpleNamespace(wp=wp, cast=cast_kernel, shrink=shrink_kernel)


# ------------------------------------------------------------------------------------------------
# Small numerical helpers
# ------------------------------------------------------------------------------------------------
def _orthonormal_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to each unit ``d`` (Duff et al. 2017, branch-free)."""
    sign = np.where(d[:, 2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (sign + d[:, 2])
    b = d[:, 0] * d[:, 1] * a
    e1 = np.column_stack([1.0 + sign * d[:, 0] ** 2 * a, sign * b, -sign * d[:, 0]])
    e2 = np.column_stack([b, sign + d[:, 1] ** 2 * a, -d[:, 1]])
    return e1, e2


def _closest_point_on_triangle(p, a, b, c) -> np.ndarray:
    """Closest point on triangle (a, b, c) to p, broadcasting over leading axes (Ericson 5.1.5)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = np.sum(ab * ap, axis=-1), np.sum(ac * ap, axis=-1)
    d3, d4 = np.sum(ab * bp, axis=-1), np.sum(ac * bp, axis=-1)
    d5, d6 = np.sum(ab * cp, axis=-1), np.sum(ac * cp, axis=-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v_in, w_in = vb / denom, vc / denom
        v_ab = d1 / (d1 - d3)
        w_ac = d2 / (d2 - d6)
        w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    conds = [
        (d1 <= 0) & (d2 <= 0),  # vertex a
        (d3 >= 0) & (d4 <= d3),  # vertex b
        (vc <= 0) & (d1 >= 0) & (d3 <= 0),  # edge ab
        (d6 >= 0) & (d5 <= d6),  # vertex c
        (vb <= 0) & (d2 >= 0) & (d6 <= 0),  # edge ac
        (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),  # edge bc
    ]
    v = np.select(conds, [0.0, 1.0, v_ab, 0.0, 0.0, 1.0 - w_bc], default=v_in)
    w = np.select(conds, [0.0, 0.0, 0.0, 1.0, w_ac, w_bc], default=w_in)
    return a + v[..., None] * ab + w[..., None] * ac


def _masked_median(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise median of the masked entries; NaN for rows with none."""
    x = np.sort(np.where(mask, values, np.inf), axis=1)
    cnt = mask.sum(axis=1)
    lo = np.clip((cnt - 1) // 2, 0, None)
    hi = np.clip(cnt // 2, 0, x.shape[1] - 1)
    rows = np.arange(x.shape[0])
    med = 0.5 * (x[rows, lo] + x[rows, hi])
    return np.where(cnt > 0, med, np.nan)


def _weighted_percentile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Smallest value whose cumulative weight reaches ``q`` percent of the total."""
    if x.size == 0:
        return float("nan")
    order = np.argsort(x, kind="stable")
    cw = np.cumsum(w[order])
    i = int(np.searchsorted(cw, q / 100.0 * cw[-1], side="left"))
    return float(x[order][min(i, x.size - 1)])


def _f(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _f(obj)
    return obj
