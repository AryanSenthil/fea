"""The certified Jacobian bound and the shape measures of ``fea.mesh.quality`` as an NVIDIA Warp kernel.

One GPU thread per element, float64 throughout, for meshes of millions of elements. The kernel
mirrors ``quality._raw_chunk`` term for term (same Bezier coefficients, same subdivision table),
so both backends agree to rounding. Use it through ``quality.*(..., backend="gpu")``.
Importing this module does not load Warp; the first call does.
"""

# No "from __future__ import annotations" here: Warp evaluates kernel annotations, and they name closure types.
import math
from typing import Any

import numpy as np

from fea.core.gpu import build_once, device_name, warp
from fea.mesh.quality import CAP, RAW_KEYS, RED_CHILDREN

#: Elements per kernel launch (bounds device memory: about 140 bytes per element plus the nodes).
GPU_CHUNK = 4_000_000


@build_once
def _kernel() -> Any:
    """The quality kernel, defined on first use."""
    wp = warp()
    mat43d = wp.types.matrix(shape=(4, 3), dtype=wp.float64)

    _F0 = wp.constant(wp.float64(0.0))
    _F2 = wp.constant(wp.float64(2.0))
    _FHALF = wp.constant(wp.float64(0.5))
    _SIXTH = wp.constant(wp.float64(1.0 / 6.0))
    _SQRT2 = wp.constant(wp.float64(math.sqrt(2.0)))
    _ASPECT = wp.constant(wp.float64(math.sqrt(6.0) / 12.0))
    _DEG = wp.constant(wp.float64(180.0 / math.pi))
    _F180 = wp.constant(wp.float64(180.0))
    _CAP = wp.constant(wp.float64(CAP))
    _BIG = wp.constant(wp.float64(1.0e300))

    @wp.func
    def _triple(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> wp.float64:
        return wp.dot(a, wp.cross(b, c))

    @wp.func
    def _coef(D1: mat43d, D2: mat43d, D3: mat43d, i: int, j: int, k: int) -> wp.float64:
        """Bernstein coefficient b_ijk: the mean of det[D1[a], D2[b], D3[c]] over the orderings of (i, j, k)."""
        s = _triple(D1[i], D2[j], D3[k]) + _triple(D1[i], D2[k], D3[j]) + _triple(D1[j], D2[i], D3[k])
        s = s + _triple(D1[j], D2[k], D3[i]) + _triple(D1[k], D2[i], D3[j]) + _triple(D1[k], D2[j], D3[i])
        return s * _SIXTH

    @wp.func
    def _ctrl(xm: wp.vec3d, xa: wp.vec3d, xb: wp.vec3d) -> wp.vec3d:
        """Bezier control point of a quadratic edge from its mid-edge node."""
        return _F2 * xm - _FHALF * (xa + xb)

    @wp.func
    def _dihedral(nf: wp.vec3d, ng: wp.vec3d) -> wp.float64:
        """Interior dihedral angle (degrees) between two faces from their outward normals."""
        return _F180 - wp.atan2(wp.length(wp.cross(nf, ng)), wp.dot(nf, ng)) * _DEG

    @wp.func
    def _half(xm: wp.vec3d, xa: wp.vec3d, xb: wp.vec3d) -> wp.float64:
        """Edge length along the two half-segments through the mid-edge node (Verdict's TET10 normaliser)."""
        return wp.length(xm - xa) + wp.length(xb - xm)

    @wp.func
    def _dev(xm: wp.vec3d, xa: wp.vec3d, xb: wp.vec3d) -> wp.float64:
        L = wp.length(xb - xa)
        d = wp.length(xm - _FHALF * (xa + xb))
        r = _F0
        if L > _F0:
            r = d / L
        elif d > _F0:
            r = _CAP
        return r

    @wp.kernel
    def quality_kernel(
        nodes: wp.array(dtype=wp.vec3d),
        tets: wp.array2d(dtype=wp.int32),
        children: wp.array(dtype=wp.mat44d),
        levels: int,
        n_leaves: int,
        out: wp.array2d(dtype=wp.float64),
    ):
        e = wp.tid()
        # relative to node 0, so a part far from the origin loses no digits (as quality._raw_chunk does)
        origin = nodes[tets[e, 0]]
        x0 = origin - origin
        x1 = nodes[tets[e, 1]] - origin
        x2 = nodes[tets[e, 2]] - origin
        x3 = nodes[tets[e, 3]] - origin
        m01 = nodes[tets[e, 4]] - origin
        m12 = nodes[tets[e, 5]] - origin
        m02 = nodes[tets[e, 6]] - origin
        m03 = nodes[tets[e, 7]] - origin
        m13 = nodes[tets[e, 8]] - origin
        m23 = nodes[tets[e, 9]] - origin
        q01 = _ctrl(m01, x0, x1)
        q12 = _ctrl(m12, x1, x2)
        q02 = _ctrl(m02, x0, x2)
        q03 = _ctrl(m03, x0, x3)
        q13 = _ctrl(m13, x1, x3)
        q23 = _ctrl(m23, x2, x3)
        # column k of J at corner m: D_k[m] = 2 (P_mk - P_m0)
        D1 = wp.matrix_from_rows(_F2 * (q01 - x0), _F2 * (x1 - q01), _F2 * (q12 - q02), _F2 * (q13 - q03))
        D2 = wp.matrix_from_rows(_F2 * (q02 - x0), _F2 * (q12 - q01), _F2 * (x2 - q02), _F2 * (q23 - q03))
        D3 = wp.matrix_from_rows(_F2 * (q03 - x0), _F2 * (q13 - q01), _F2 * (q23 - q02), _F2 * (x3 - q03))

        # level 0: exact curved volume (1/6 of the mean coefficient)
        vsum = _F0
        for i in range(4):
            for j in range(i, 4):
                for k in range(j, 4):
                    vsum = vsum + _coef(D1, D2, D3, i, j, k)

        bmin = _BIG
        bmax = -_BIG
        bcorner = _BIG
        for leaf in range(n_leaves):
            V = wp.identity(n=4, dtype=wp.float64)
            t = int(leaf)
            for _lvl in range(levels):
                V = children[t % 8] @ V
                t = t // 8
            E1 = V @ D1
            E2 = V @ D2
            E3 = V @ D3
            for i in range(4):
                for j in range(i, 4):
                    for k in range(j, 4):
                        c = _coef(E1, E2, E3, i, j, k)
                        bmin = wp.min(bmin, c)
                        bmax = wp.max(bmax, c)
                        if i == j and j == k:
                            bcorner = wp.min(bcorner, c)

        # straight-sided measures from the corners
        e01 = x1 - x0
        e12 = x2 - x1
        e02 = x2 - x0
        e03 = x3 - x0
        e13 = x3 - x1
        e23 = x3 - x2
        L0 = wp.length(e01)
        L1 = wp.length(e12)
        L2 = wp.length(e02)
        L3 = wp.length(e03)
        L4 = wp.length(e13)
        L5 = wp.length(e23)
        js = _triple(e01, e02, e03)
        maxprod = wp.max(wp.max(L0 * L2 * L3, L0 * L1 * L4), wp.max(L1 * L2 * L5, L3 * L4 * L5))
        H0 = _half(m01, x0, x1)
        H1 = _half(m12, x1, x2)
        H2 = _half(m02, x0, x2)
        H3 = _half(m03, x0, x3)
        H4 = _half(m13, x1, x3)
        H5 = _half(m23, x2, x3)
        maxprod_c = wp.max(wp.max(H0 * H2 * H3, H0 * H1 * H4), wp.max(H1 * H2 * H5, H3 * H4 * H5))
        sj = _F0
        if maxprod > _F0:
            sj = _SQRT2 * js / wp.max(maxprod, wp.abs(js))
        hmax = wp.max(wp.max(wp.max(L0, L1), wp.max(L2, L3)), wp.max(L4, L5))
        hmin = wp.min(wp.min(wp.min(L0, L1), wp.min(L2, L3)), wp.min(L4, L5))
        # outward face normals in TET_FACES order: S1 (0,2,1), S2 (0,1,3), S3 (1,2,3), S4 (0,3,2)
        n1 = wp.cross(e02, e01)
        n2 = wp.cross(e01, e03)
        n3 = wp.cross(e12, e13)
        n4 = wp.cross(e03, e02)
        area2 = wp.length(n1) + wp.length(n2) + wp.length(n3) + wp.length(n4)
        aspect = _CAP
        if wp.abs(js) > _F0:
            aspect = wp.min(_ASPECT * hmax * area2 / wp.abs(js), _CAP)
        # dihedral angle at each edge from the two faces that meet there (quality._EDGE_FACES)
        d0 = _dihedral(n1, n2)
        d1 = _dihedral(n1, n3)
        d2 = _dihedral(n1, n4)
        d3 = _dihedral(n2, n4)
        d4 = _dihedral(n2, n3)
        d5 = _dihedral(n3, n4)
        dmin = wp.min(wp.min(wp.min(d0, d1), wp.min(d2, d3)), wp.min(d4, d5))
        dmax = wp.max(wp.max(wp.max(d0, d1), wp.max(d2, d3)), wp.max(d4, d5))
        c0 = wp.max(_dev(m01, x0, x1), _dev(m12, x1, x2))
        c1 = wp.max(_dev(m02, x0, x2), _dev(m03, x0, x3))
        c2 = wp.max(_dev(m13, x1, x3), _dev(m23, x2, x3))
        cdev = wp.max(wp.max(c0, c1), c2)

        # columns in quality.RAW_KEYS order
        out[e, 0] = js
        out[e, 1] = maxprod
        out[e, 2] = maxprod_c
        out[e, 3] = bmin
        out[e, 4] = bmax
        out[e, 5] = bcorner
        out[e, 6] = vsum / wp.float64(120.0)
        out[e, 7] = sj
        out[e, 8] = aspect
        out[e, 9] = hmin
        out[e, 10] = hmax
        out[e, 11] = dmin
        out[e, 12] = dmax
        out[e, 13] = cdev

    return quality_kernel


def raw_measures(nodes: np.ndarray, tets: np.ndarray, *, subdivide: int = 0, device: int | str | None = None) -> dict[str, np.ndarray]:
    """Per-element ``quality.RAW_KEYS`` quantities computed on the GPU (float64)."""
    wp = warp()
    dev = device_name(device)
    n = len(tets)
    out = np.empty((n, len(RAW_KEYS)))
    if n:
        with wp.ScopedDevice(dev):
            x = wp.array(np.ascontiguousarray(nodes, dtype=np.float64), dtype=wp.vec3d)
            kids = wp.array(RED_CHILDREN, dtype=wp.mat44d)
            for i0 in range(0, n, GPU_CHUNK):
                i1 = min(n, i0 + GPU_CHUNK)
                t = wp.array(np.ascontiguousarray(tets[i0:i1], dtype=np.int32), dtype=wp.int32)
                o = wp.empty((i1 - i0, len(RAW_KEYS)), dtype=wp.float64)
                wp.launch(_kernel(), dim=i1 - i0, inputs=[x, t, kids, int(subdivide), int(8**subdivide)], outputs=[o])
                out[i0:i1] = o.numpy()
                del t, o
            del x, kids
    return {k: np.ascontiguousarray(out[:, j]) for j, k in enumerate(RAW_KEYS)}
