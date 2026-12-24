"""Matrix-free TET10 operators on the GPU: linear-elastic stiffness and steady heat conduction.

Each operator applies the assembled global matrix of a curved (isoparametric) TET10 mesh without storing it.
Kernels are NVIDIA Warp; vectors pass between NumPy, CuPy and Warp, and device arrays never visit the host.

Element data (``variant=``):

* ``"geometric"`` keeps, per element and quadrature point, ``Jhat = sqrt(w det J) J^-1`` (9 numbers; for heat the
  6 numbers of ``k w det J J^-1 J^-T``) and applies ``B^T D B`` on the fly. The P2 gradient is evaluated in
  barycentric form (``grad u = sum_m L_m C_m``), about half the multiply-adds of the textbook ``B`` loop.
* ``"dense"`` keeps the full 30x30 (heat: 10x10) element matrix and applies it, one thread per element row.

Summation into the global vector (``scatter=``):

* ``"gather"``: each element writes its 30 (10) contributions to its own slots; a second kernel sums, for every
  node, the slots of the elements that touch it, in a fixed order. Bit-reproducible run to run.
* ``"color"``: elements are coloured on the GPU (Jones-Plassmann-Luby, fixed seed) so that no two elements of a
  colour share a node, and colours run one after another. Bit-reproducible and needs no slot buffer, but each
  launch sees only one colour's elements, which leaves the GPU half idle.
* ``"atomic"``: one launch with unordered atomic adds. The last bits can change between runs.

Constraints: ``set_fixed_dofs`` makes the operator act as the constrained matrix (rows and columns of fixed dofs
zeroed, ones on their diagonal), which stays symmetric and matches the usual assembled treatment.

Degrees of freedom follow the engine convention: structural dof = 3 * node + component; thermal dof = node.
"""

# No "from __future__ import annotations": Warp resolves kernel annotations through closures, which needs
# Python 3.14's lazily evaluated (not stringified) annotations.
import logging
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np

from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.gpu import build_once, cupy, device_name, warp
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.fem.shape import CONDUCTIVITY_RULE_POINTS, STIFFNESS_RULE_POINTS, tet10_grad, tet_rule

log = logging.getLogger(__name__)

DTYPES = ("float64", "float32")
VARIANTS = ("geometric", "dense")
SCATTERS = ("gather", "color", "atomic")
#: Measured on an RTX A6000 (F7 report): geometric is faster than dense and about 20x smaller per element.
DEFAULT_VARIANT = "geometric"
#: Deterministic. Measured at 0.5-1M elements: 1.6x (float64) and 3x (float32) the time of unordered atomics,
#: still faster than a CuPy CSR SpMV; colouring is as slow or slower. See the F7 report.
DEFAULT_SCATTER = "gather"
#: Capture the launch sequence of one application in a CUDA graph (cuts Python launch overhead).
DEFAULT_USE_GRAPH = True
#: Quadrature sizes accepted (``fea.fem.shape.tet_rule``). One point under-integrates TET10 (zero-energy modes).
RULE_POINTS = (4, 14, 15, 24)
#: Upper bound on element colours (bit width of the per-node colour masks).
MAX_COLORS = 256
#: Seed of the colouring priorities; fixed so the colouring, and so the summation order, is reproducible.
COLOR_SEED = 20261221
#: Safety stop for the colouring rounds (each round colours at least one element).
MAX_COLOR_ROUNDS = 100_000

_MASK_WORDS = MAX_COLORS // 32
_NP_DTYPE = {"float64": np.float64, "float32": np.float32}


# ------------------------------------------------------------------------------------ fp64 setup kernels
@build_once
def _setup_kernels() -> SimpleNamespace:
    """Kernels that run once per operator (geometry, diagonals, CSR, colouring), always in float64."""
    wp = warp()
    mod = "fea_matfree_setup"
    f64 = wp.float64

    @wp.kernel(enable_backward=False, module=mod)
    def geometry(
        nodes: wp.array(dtype=wp.vec3d),
        conn: wp.array2d(dtype=wp.int32),
        dnref: wp.array2d(dtype=wp.vec3d),
        weights: wp.array(dtype=f64),
        jhat: wp.array2d(dtype=wp.mat33d),
        detj: wp.array2d(dtype=f64),
    ):
        e, q = wp.tid()
        jac = wp.mat33d()
        for a in range(10):
            jac += wp.outer(nodes[conn[e, a]], dnref[q, a])  # J[i, k] = d x_i / d xi_k
        d = wp.determinant(jac)
        detj[e, q] = d
        if d > f64(0.0):
            jhat[e, q] = wp.sqrt(weights[q] * d) * wp.inverse(jac)
        else:
            jhat[e, q] = wp.mat33d()

    @wp.func
    def elastic_block(e: int, a: int, b: int, lm: wp.vec2d, dnref: wp.array2d(dtype=wp.vec3d),
                      jhat: wp.array2d(dtype=wp.mat33d)):
        # K[(a,i),(b,j)] = sum_q lambda ga_i gb_j + mu ga_j gb_i + mu delta_ij ga.gb, g = sqrt(w det J) grad N
        eye = wp.identity(n=3, dtype=f64)
        blk = wp.mat33d()
        for q in range(dnref.shape[0]):
            jt = wp.transpose(jhat[e, q])
            ga = jt @ dnref[q, a]
            gb = jt @ dnref[q, b]
            blk += lm[0] * wp.outer(ga, gb) + lm[1] * wp.outer(gb, ga) + (lm[1] * wp.dot(ga, gb)) * eye
        return blk

    @wp.func
    def heat_entry(e: int, a: int, b: int, dnref: wp.array2d(dtype=wp.vec3d), jhat: wp.array2d(dtype=wp.mat33d)):
        s = f64(0.0)
        for q in range(dnref.shape[0]):
            jt = wp.transpose(jhat[e, q])
            s += wp.dot(jt @ dnref[q, a], jt @ dnref[q, b])
        return s

    # The diagonal and CSR kernels run one thread per node over its sorted element slots (slot = 10 e + a):
    # every sum has a fixed order, so the results are bit-reproducible.
    @wp.kernel(enable_backward=False, module=mod)
    def diag_elastic(
        inc_ptr: wp.array(dtype=wp.int32),
        inc: wp.array(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        lame: wp.array(dtype=wp.vec2d),
        dnref: wp.array2d(dtype=wp.vec3d),
        jhat: wp.array2d(dtype=wp.mat33d),
        blocks: wp.array(dtype=wp.mat33d),
    ):
        n = wp.tid()
        s = wp.mat33d()
        for k in range(inc_ptr[n], inc_ptr[n + 1]):
            e = inc[k] // 10
            a = inc[k] - 10 * e
            s += elastic_block(e, a, a, lame[mat[e]], dnref, jhat)
        blocks[n] = s

    @wp.kernel(enable_backward=False, module=mod)
    def diag_heat(
        inc_ptr: wp.array(dtype=wp.int32),
        inc: wp.array(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        cond: wp.array(dtype=f64),
        dnref: wp.array2d(dtype=wp.vec3d),
        jhat: wp.array2d(dtype=wp.mat33d),
        diag: wp.array(dtype=f64),
    ):
        n = wp.tid()
        s = f64(0.0)
        for k in range(inc_ptr[n], inc_ptr[n + 1]):
            e = inc[k] // 10
            a = inc[k] - 10 * e
            s += cond[mat[e]] * heat_entry(e, a, a, dnref, jhat)
        diag[n] = s

    @wp.func
    def lower_bound(cols: wp.array(dtype=wp.int32), start: int, stop: int, c: int):
        lo = start
        hi = stop
        while lo < hi:
            mid = (lo + hi) // 2
            if cols[mid] < c:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @wp.kernel(enable_backward=False, module=mod)
    def csr_elastic(
        inc_ptr: wp.array(dtype=wp.int32),
        inc: wp.array(dtype=wp.int32),
        conn: wp.array2d(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        lame: wp.array(dtype=wp.vec2d),
        dnref: wp.array2d(dtype=wp.vec3d),
        jhat: wp.array2d(dtype=wp.mat33d),
        bptr: wp.array(dtype=wp.int64),
        bcol: wp.array(dtype=wp.int32),
        data: wp.array(dtype=f64),
    ):
        n = wp.tid()
        lo = int(bptr[n])
        hi = int(bptr[n + 1])
        length = hi - lo
        for k in range(inc_ptr[n], inc_ptr[n + 1]):
            e = inc[k] // 10
            a = inc[k] - 10 * e
            lm = lame[mat[e]]
            for b in range(10):
                p = lower_bound(bcol, lo, hi, conn[e, b])
                blk = elastic_block(e, a, b, lm, dnref, jhat)
                base = 9 * lo + 3 * (p - lo)  # block (n, conn[e, b]), entry (0, 0); nnz < 2^31 checked on host
                for i in range(3):
                    for j in range(3):
                        idx = base + 3 * i * length + j
                        data[idx] = data[idx] + blk[i, j]

    @wp.kernel(enable_backward=False, module=mod)
    def csr_heat(
        inc_ptr: wp.array(dtype=wp.int32),
        inc: wp.array(dtype=wp.int32),
        conn: wp.array2d(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        cond: wp.array(dtype=f64),
        dnref: wp.array2d(dtype=wp.vec3d),
        jhat: wp.array2d(dtype=wp.mat33d),
        bptr: wp.array(dtype=wp.int64),
        bcol: wp.array(dtype=wp.int32),
        data: wp.array(dtype=f64),
    ):
        n = wp.tid()
        lo = int(bptr[n])
        hi = int(bptr[n + 1])
        for k in range(inc_ptr[n], inc_ptr[n + 1]):
            e = inc[k] // 10
            a = inc[k] - 10 * e
            for b in range(10):
                p = lower_bound(bcol, lo, hi, conn[e, b])
                data[p] = data[p] + cond[mat[e]] * heat_entry(e, a, b, dnref, jhat)

    @wp.kernel(enable_backward=False, module=mod)
    def jpl_max(
        conn: wp.array2d(dtype=wp.int32),
        prio: wp.array(dtype=wp.int32),
        color: wp.array(dtype=wp.int32),
        node_max: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if color[e] < 0:
            p = prio[e]
            for a in range(10):
                wp.atomic_max(node_max, conn[e, a], p)

    @wp.kernel(enable_backward=False, module=mod)
    def jpl_pick(
        conn: wp.array2d(dtype=wp.int32),
        prio: wp.array(dtype=wp.int32),
        color: wp.array(dtype=wp.int32),
        node_max: wp.array(dtype=wp.int32),
        node_mask: wp.array2d(dtype=wp.uint32),
        left: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if color[e] >= 0:
            return
        p = prio[e]
        win = int(1)  # noqa: UP018 - Warp needs int() for a variable mutated in a loop
        for a in range(10):
            if node_max[conn[e, a]] != p:
                win = 0
        if win == 0:
            wp.atomic_add(left, 0, 1)
            return
        # local maxima form an independent set: no two winners share a node, so plain mask writes are safe
        c = int(-1)  # noqa: UP018 - see above
        for w in range(node_mask.shape[1]):
            if c < 0:
                used = wp.uint32(0)
                for a in range(10):
                    used = used | node_mask[conn[e, a], w]
                if used != wp.uint32(0xFFFFFFFF):
                    b = int(0)  # noqa: UP018 - see above
                    while ((used >> wp.uint32(b)) & wp.uint32(1)) != wp.uint32(0):
                        b += 1
                    c = w * 32 + b
        if c < 0:
            wp.atomic_add(left, 1, 1)
            return
        color[e] = c
        bit = wp.uint32(1) << wp.uint32(c % 32)
        word = c // 32
        for a in range(10):
            n = conn[e, a]
            node_mask[n, word] = node_mask[n, word] | bit

    return SimpleNamespace(geometry=geometry, diag_elastic=diag_elastic, diag_heat=diag_heat, csr_elastic=csr_elastic,
                           csr_heat=csr_heat, jpl_max=jpl_max, jpl_pick=jpl_pick)


# ------------------------------------------------------------------------- kernels per working precision
@build_once
def _kernels(dtype: str) -> SimpleNamespace:
    """Element-setup, gather and helper kernels in the working precision ``dtype``."""
    wp = warp()
    mod = f"fea_matfree_{dtype}"
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)
    V6 = wp.types.vector(6, S)
    M = wp.types.matrix((3, 3), S)
    f64 = wp.float64

    @wp.kernel(enable_backward=False, module=mod)
    def dense_elastic(
        mat: wp.array(dtype=wp.int32),
        lame: wp.array(dtype=wp.vec2d),
        dnref: wp.array2d(dtype=wp.vec3d),
        jhat: wp.array2d(dtype=wp.mat33d),
        ke: wp.array2d(dtype=S),
    ):
        e, a, b = wp.tid()
        lm = lame[mat[e]]
        eye = wp.identity(n=3, dtype=f64)
        blk = wp.mat33d()
        for q in range(dnref.shape[0]):
            jt = wp.transpose(jhat[e, q])
            ga = jt @ dnref[q, a]
            gb = jt @ dnref[q, b]
            blk += lm[0] * wp.outer(ga, gb) + lm[1] * wp.outer(gb, ga) + (lm[1] * wp.dot(ga, gb)) * eye
        for i in range(3):
            for j in range(3):
                ke[e, (3 * a + i) * 30 + 3 * b + j] = S(blk[i, j])

    @wp.kernel(enable_backward=False, module=mod)
    def dense_heat(
        mat: wp.array(dtype=wp.int32),
        cond: wp.array(dtype=f64),
        dnref: wp.array2d(dtype=wp.vec3d),
        jhat: wp.array2d(dtype=wp.mat33d),
        ke: wp.array2d(dtype=S),
    ):
        e, a, b = wp.tid()
        s = f64(0.0)
        for q in range(dnref.shape[0]):
            jt = wp.transpose(jhat[e, q])
            s += wp.dot(jt @ dnref[q, a], jt @ dnref[q, b])
        ke[e, 10 * a + b] = S(cond[mat[e]] * s)

    @wp.kernel(enable_backward=False, module=mod)
    def cast_jhat(src: wp.array2d(dtype=wp.mat33d), dst: wp.array2d(dtype=M)):
        e, q = wp.tid()
        m = src[e, q]
        dst[e, q] = M(S(m[0, 0]), S(m[0, 1]), S(m[0, 2]), S(m[1, 0]), S(m[1, 1]), S(m[1, 2]),
                      S(m[2, 0]), S(m[2, 1]), S(m[2, 2]))

    @wp.kernel(enable_backward=False, module=mod)
    def heat_factors(
        mat: wp.array(dtype=wp.int32),
        cond: wp.array(dtype=f64),
        jhat: wp.array2d(dtype=wp.mat33d),
        ahat: wp.array2d(dtype=V6),
    ):
        e, q = wp.tid()
        j = jhat[e, q]
        a = cond[mat[e]] * (j @ wp.transpose(j))
        ahat[e, q] = V6(S(a[0, 0]), S(a[1, 1]), S(a[2, 2]), S(a[0, 1]), S(a[0, 2]), S(a[1, 2]))

    @wp.kernel(enable_backward=False, module=mod)
    def gather3(inc_ptr: wp.array(dtype=wp.int32), inc: wp.array(dtype=wp.int32), ye: wp.array(dtype=S),
                y: wp.array(dtype=S)):
        n = wp.tid()
        s = V()
        for k in range(inc_ptr[n], inc_ptr[n + 1]):
            slot = 3 * inc[k]
            s += V(ye[slot], ye[slot + 1], ye[slot + 2])
        y[3 * n] = s[0]
        y[3 * n + 1] = s[1]
        y[3 * n + 2] = s[2]

    @wp.kernel(enable_backward=False, module=mod)
    def gather1(inc_ptr: wp.array(dtype=wp.int32), inc: wp.array(dtype=wp.int32), ye: wp.array(dtype=S),
                y: wp.array(dtype=S)):
        n = wp.tid()
        s = S(0.0)
        for k in range(inc_ptr[n], inc_ptr[n + 1]):
            s += ye[inc[k]]
        y[n] = s

    @wp.kernel(enable_backward=False, module=mod)
    def fill_zero(y: wp.array(dtype=S)):
        y[wp.tid()] = S(0.0)

    @wp.kernel(enable_backward=False, module=mod)
    def stash_zero(x: wp.array(dtype=S), fixed: wp.array(dtype=wp.int32), stash: wp.array(dtype=S)):
        i = wp.tid()
        d = fixed[i]
        stash[i] = x[d]
        x[d] = S(0.0)

    @wp.kernel(enable_backward=False, module=mod)
    def restore(y: wp.array(dtype=S), fixed: wp.array(dtype=wp.int32), stash: wp.array(dtype=S)):
        i = wp.tid()
        y[fixed[i]] = stash[i]

    return SimpleNamespace(
        scalar=S, vec2=wp.types.vector(2, S), vec4=wp.types.vector(4, S), vec6=V6, mat33=M,
        dense_elastic=dense_elastic, dense_heat=dense_heat, cast_jhat=cast_jhat, heat_factors=heat_factors,
        gather3=gather3, gather1=gather1, fill_zero=fill_zero, stash_zero=stash_zero, restore=restore,
        apply={gather: _apply_kernels(dtype, gather) for gather in (False, True)},
    )


def _apply_kernels(dtype: str, gather: bool) -> SimpleNamespace:
    """Operator-application kernels. ``gather``: write per-element slots; else atomic-add into the vector."""
    wp = warp()
    mod = f"fea_matfree_{dtype}"
    tag = f"{'g' if gather else 'a'}_{dtype}"
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)
    V2 = wp.types.vector(2, S)
    V4 = wp.types.vector(4, S)
    V6 = wp.types.vector(6, S)
    M = wp.types.matrix((3, 3), S)

    @wp.func
    def load3(x: wp.array(dtype=S), n: int):
        return V(x[3 * n], x[3 * n + 1], x[3 * n + 2])

    @wp.func
    def put3(out: wp.array(dtype=S), e: int, a: int, n: int, f: V):
        if wp.static(gather):
            s = 30 * e + 3 * a
            out[s] = f[0]
            out[s + 1] = f[1]
            out[s + 2] = f[2]
        else:
            wp.atomic_add(out, 3 * n, f[0])
            wp.atomic_add(out, 3 * n + 1, f[1])
            wp.atomic_add(out, 3 * n + 2, f[2])

    @wp.func
    def put1(out: wp.array(dtype=S), e: int, a: int, n: int, f: S):
        if wp.static(gather):
            out[10 * e + a] = f
        else:
            wp.atomic_add(out, n, f)

    @wp.kernel(enable_backward=False, module=mod, name=f"fea_apply_elastic_{tag}")
    def apply_elastic(
        offset: int,
        conn: wp.array2d(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        lame: wp.array(dtype=V2),
        bary: wp.array(dtype=V4),
        jhat: wp.array2d(dtype=M),
        x: wp.array(dtype=S),
        out: wp.array(dtype=S),
    ):
        e = wp.tid() + offset
        n0 = conn[e, 0]
        n1 = conn[e, 1]
        n2 = conn[e, 2]
        n3 = conn[e, 3]
        n4 = conn[e, 4]
        n5 = conn[e, 5]
        n6 = conn[e, 6]
        n7 = conn[e, 7]
        n8 = conn[e, 8]
        n9 = conn[e, 9]
        u0 = load3(x, n0)
        u1 = load3(x, n1)
        u2 = load3(x, n2)
        u3 = load3(x, n3)
        u4 = load3(x, n4)
        u5 = load3(x, n5)
        u6 = load3(x, n6)
        u7 = load3(x, n7)
        u8 = load3(x, n8)
        u9 = load3(x, n9)
        four = S(4.0)
        # grad_ref u = sum_m L_m c_m: the P2 gradient in barycentric form (columns d/dxi, d/deta, d/dzeta)
        cc = wp.matrix_from_cols(u0 - u1, u0 - u2, u0 - u3)
        c0 = four * wp.matrix_from_cols(u4 - u0, u6 - u0, u7 - u0) + cc
        c1 = four * wp.matrix_from_cols(u1 - u4, u5 - u4, u8 - u4) + cc
        c2 = four * wp.matrix_from_cols(u5 - u6, u2 - u6, u9 - u6) + cc
        c3 = four * wp.matrix_from_cols(u8 - u7, u9 - u7, u3 - u7) + cc
        lm = lame[mat[e]]
        lam = lm[0]
        mu = lm[1]
        eye = wp.identity(n=3, dtype=S)
        q0 = M()
        q1 = M()
        q2 = M()
        q3 = M()
        for q in range(bary.shape[0]):
            bl = bary[q]
            jh = jhat[e, q]
            h = (bl[0] * c0 + bl[1] * c1 + bl[2] * c2 + bl[3] * c3) @ jh  # sqrt(w det J) grad u
            sig = mu * (h + wp.transpose(h)) + (lam * wp.trace(h)) * eye
            p = sig @ wp.transpose(jh)  # w det J sigma J^-T
            q0 += bl[0] * p
            q1 += bl[1] * p
            q2 += bl[2] * p
            q3 += bl[3] * p
        # f_a = sum_q p_q dN_a/dxi(q), regrouped by barycentric moments q_m = sum_q L_m p_q
        qs = q0 + q1 + q2 + q3
        a0 = wp.transpose(four * q0 - qs)
        a1 = wp.transpose(four * q1 - qs)
        a2 = wp.transpose(four * q2 - qs)
        a3 = wp.transpose(four * q3 - qs)
        t0 = wp.transpose(q0)
        t1 = wp.transpose(q1)
        t2 = wp.transpose(q2)
        t3 = wp.transpose(q3)
        put3(out, e, 0, n0, -(a0[0] + a0[1] + a0[2]))
        put3(out, e, 1, n1, a1[0])
        put3(out, e, 2, n2, a2[1])
        put3(out, e, 3, n3, a3[2])
        put3(out, e, 4, n4, four * (t0[0] - (t1[0] + t1[1] + t1[2])))
        put3(out, e, 5, n5, four * (t1[1] + t2[0]))
        put3(out, e, 6, n6, four * (t0[1] - (t2[0] + t2[1] + t2[2])))
        put3(out, e, 7, n7, four * (t0[2] - (t3[0] + t3[1] + t3[2])))
        put3(out, e, 8, n8, four * (t1[2] + t3[0]))
        put3(out, e, 9, n9, four * (t2[2] + t3[1]))

    @wp.kernel(enable_backward=False, module=mod, name=f"fea_apply_heat_{tag}")
    def apply_heat(
        offset: int,
        conn: wp.array2d(dtype=wp.int32),
        bary: wp.array(dtype=V4),
        ahat: wp.array2d(dtype=V6),
        x: wp.array(dtype=S),
        out: wp.array(dtype=S),
    ):
        e = wp.tid() + offset
        n0 = conn[e, 0]
        n1 = conn[e, 1]
        n2 = conn[e, 2]
        n3 = conn[e, 3]
        n4 = conn[e, 4]
        n5 = conn[e, 5]
        n6 = conn[e, 6]
        n7 = conn[e, 7]
        n8 = conn[e, 8]
        n9 = conn[e, 9]
        v0 = x[n0]
        v1 = x[n1]
        v2 = x[n2]
        v3 = x[n3]
        v4 = x[n4]
        v5 = x[n5]
        v6 = x[n6]
        v7 = x[n7]
        v8 = x[n8]
        v9 = x[n9]
        four = S(4.0)
        cc = V(v0 - v1, v0 - v2, v0 - v3)
        c0 = four * V(v4 - v0, v6 - v0, v7 - v0) + cc
        c1 = four * V(v1 - v4, v5 - v4, v8 - v4) + cc
        c2 = four * V(v5 - v6, v2 - v6, v9 - v6) + cc
        c3 = four * V(v8 - v7, v9 - v7, v3 - v7) + cc
        q0 = V()
        q1 = V()
        q2 = V()
        q3 = V()
        for q in range(bary.shape[0]):
            bl = bary[q]
            g = bl[0] * c0 + bl[1] * c1 + bl[2] * c2 + bl[3] * c3
            a = ahat[e, q]  # k w det J J^-1 J^-T as (xx, yy, zz, xy, xz, yz)
            p = V(a[0] * g[0] + a[3] * g[1] + a[4] * g[2],
                  a[3] * g[0] + a[1] * g[1] + a[5] * g[2],
                  a[4] * g[0] + a[5] * g[1] + a[2] * g[2])
            q0 += bl[0] * p
            q1 += bl[1] * p
            q2 += bl[2] * p
            q3 += bl[3] * p
        qs = q0 + q1 + q2 + q3
        r0 = four * q0 - qs
        r1 = four * q1 - qs
        r2 = four * q2 - qs
        r3 = four * q3 - qs
        put1(out, e, 0, n0, -(r0[0] + r0[1] + r0[2]))
        put1(out, e, 1, n1, r1[0])
        put1(out, e, 2, n2, r2[1])
        put1(out, e, 3, n3, r3[2])
        put1(out, e, 4, n4, four * (q0[0] - (q1[0] + q1[1] + q1[2])))
        put1(out, e, 5, n5, four * (q1[1] + q2[0]))
        put1(out, e, 6, n6, four * (q0[1] - (q2[0] + q2[1] + q2[2])))
        put1(out, e, 7, n7, four * (q0[2] - (q3[0] + q3[1] + q3[2])))
        put1(out, e, 8, n8, four * (q1[2] + q3[0]))
        put1(out, e, 9, n9, four * (q2[2] + q3[1]))

    def make_dense(dpn: int):
        nde = 10 * dpn

        @wp.kernel(enable_backward=False, module=mod, name=f"fea_apply_dense{dpn}_{tag}")
        def apply_dense(
            offset: int,
            conn: wp.array2d(dtype=wp.int32),
            ke: wp.array2d(dtype=S),
            x: wp.array(dtype=S),
            out: wp.array(dtype=S),
        ):
            t = wp.tid()
            e = offset + t // nde
            r = t % nde
            acc = S(0.0)
            for c in range(nde):
                # ke is symmetric: reading it column by column keeps a warp's loads contiguous
                acc += ke[e, c * nde + r] * x[dpn * conn[e, c // dpn] + c % dpn]
            if wp.static(gather):
                out[nde * e + r] = acc
            else:
                wp.atomic_add(out, dpn * conn[e, r // dpn] + r % dpn, acc)

        return apply_dense

    return SimpleNamespace(elastic=apply_elastic, heat=apply_heat, dense3=make_dense(3), dense1=make_dense(1))


# --------------------------------------------------------------------------------------------- colouring
def color_elements(tets: np.ndarray, n_nodes: int, device: int | str | None = None) -> np.ndarray:
    """Colour elements on the GPU so that no two elements of a colour share a node. Returns (n_tets,) int32."""
    wp = warp()
    dev = wp.get_device(device_name(device))
    k = _setup_kernels()
    tets = np.ascontiguousarray(tets, dtype=np.int32)
    ne = len(tets)
    if ne == 0:
        return np.zeros(0, dtype=np.int32)
    prio = np.random.default_rng(COLOR_SEED).permutation(ne).astype(np.int32)
    conn = wp.array(tets, dtype=wp.int32, device=dev)
    prio_d = wp.array(prio, dtype=wp.int32, device=dev)
    color = wp.full(ne, -1, dtype=wp.int32, device=dev)
    node_max = wp.empty(n_nodes, dtype=wp.int32, device=dev)
    node_mask = wp.zeros((n_nodes, _MASK_WORDS), dtype=wp.uint32, device=dev)
    left = wp.zeros(2, dtype=wp.int32, device=dev)
    for _ in range(MAX_COLOR_ROUNDS):
        node_max.fill_(-1)
        left.zero_()
        wp.launch(k.jpl_max, dim=ne, inputs=[conn, prio_d, color, node_max], device=dev)
        wp.launch(k.jpl_pick, dim=ne, inputs=[conn, prio_d, color, node_max, node_mask, left], device=dev)
        remaining, overflow = (int(v) for v in left.numpy())
        if overflow:
            raise NotSupportedError(f"the mesh needs more than {MAX_COLORS} element colours",
                                    hint="use scatter='gather' for this mesh")
        if remaining == 0:
            break
    else:  # pragma: no cover - each round colours at least the global priority maximum
        raise NotSupportedError("element colouring did not finish")
    return color.numpy()


# ----------------------------------------------------------------------------------------- the operators
def _material_table(mesh: Mesh, materials: Mapping[int, Material | str]) -> tuple[list[Material], np.ndarray]:
    """Materials in body-id order and each element's index into that list."""
    if not isinstance(materials, Mapping):
        raise InputError("materials must be a dict keyed by body id", hint="{body_id: get_material('steel')}")
    bodies = np.unique(mesh.tet_body)
    missing = [int(b) for b in bodies if int(b) not in materials]
    if missing:
        raise InputError(f"no material for body id(s) {missing}", code="missing_material",
                         hint=f"materials has keys {sorted(materials)}")
    table = [get_material(materials[int(b)]) for b in bodies]
    return table, np.searchsorted(bodies, mesh.tet_body).astype(np.int32)


def _to_backend(a, backend: str):
    """Return a CuPy array as CuPy, NumPy or Warp."""
    if backend == "cupy":
        return a
    if backend == "numpy":
        return a.get()
    if backend == "warp":
        return warp().from_dlpack(a)
    raise InputError(f"backend must be 'cupy', 'numpy' or 'warp', not {backend!r}")


class _TetOperator:
    """Shared machinery: geometry, element order, fixed dofs, array interop, graph capture."""

    dofs_per_node = 0

    def __init__(self, mesh: Mesh, materials: Mapping[int, Material | str], *, rule_points: int,
                 device: int | str | None = None, dtype: str = "float64", variant: str | None = None,
                 scatter: str | None = None, use_graph: bool | None = None):
        variant = DEFAULT_VARIANT if variant is None else variant
        scatter = DEFAULT_SCATTER if scatter is None else scatter
        if dtype not in DTYPES:
            raise InputError(f"dtype must be one of {DTYPES}, not {dtype!r}")
        if variant not in VARIANTS:
            raise InputError(f"variant must be one of {VARIANTS}, not {variant!r}")
        if scatter not in SCATTERS:
            raise InputError(f"scatter must be one of {SCATTERS}, not {scatter!r}")
        if rule_points not in RULE_POINTS:
            raise InputError(f"rule_points must be one of {RULE_POINTS}, not {rule_points!r}")
        if mesh.n_tets == 0 or mesh.tets.ndim != 2 or mesh.tets.shape[1] != 10:
            raise MeshError("the matrix-free operators need a non-empty TET10 mesh")
        wp = warp()
        self._wp = wp
        self.device = device_name(device)
        self._dev = wp.get_device(self.device)
        self._ordinal = int(self._dev.ordinal)
        self.dtype = np.dtype(_NP_DTYPE[dtype])
        self.variant = variant
        self.scatter = scatter
        self.rule_points = rule_points
        self.n_nodes = mesh.n_nodes
        self.n_elements = mesh.n_tets
        self.n_dof = self.dofs_per_node * mesh.n_nodes
        self.shape = (self.n_dof, self.n_dof)
        self._k = _kernels(dtype)
        self._ka = self._k.apply[scatter == "gather"]
        self._ks = _setup_kernels()
        self._use_graph = DEFAULT_USE_GRAPH if use_graph is None else bool(use_graph)
        self._graph = None
        self._streams: dict[int, Any] = {}
        self._fixed = None
        self._stash = None
        self._fixed_host = np.zeros(0, dtype=np.int64)

        table, matidx = _material_table(mesh, materials)
        tets = mesh.tets
        if scatter == "color":
            colors = color_elements(tets, mesh.n_nodes, self.device)
            order = np.argsort(colors, kind="stable")
            counts = np.bincount(colors)
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            self._ranges = [(int(s), int(c)) for s, c in zip(starts, counts, strict=True) if c > 0]
            tets, matidx = tets[order], matidx[order]
        else:
            self._ranges = [(0, mesh.n_tets)]
        self.n_colors = len(self._ranges) if scatter == "color" else 0

        points, weights = tet_rule(rule_points)
        bary = np.column_stack([1.0 - points.sum(axis=1), points])
        dev = self._dev
        S = self._k.scalar
        self._nodes = wp.array(mesh.nodes, dtype=wp.vec3d, device=dev)
        self._conn = wp.array(np.ascontiguousarray(tets, dtype=np.int32), dtype=wp.int32, device=dev)
        self._mat = wp.array(matidx, dtype=wp.int32, device=dev)
        self._bary = wp.array(bary.astype(self.dtype), dtype=self._k.vec4, device=dev)
        self._dnref = wp.array(tet10_grad(points), dtype=wp.vec3d, device=dev)
        self._weights = wp.array(weights, dtype=wp.float64, device=dev)
        # graph input/output buffers; without a graph, _xw is the scratch copy used when dofs are fixed
        self._xw = wp.zeros(self.n_dof, dtype=S, device=dev)
        self._yw = wp.zeros(self.n_dof, dtype=S, device=dev) if self._use_graph else None
        self._inc_ptr, self._inc = self._incidence()
        if scatter == "gather":
            self._ye = wp.empty(self.n_elements * 10 * self.dofs_per_node, dtype=S, device=dev)
        self._set_materials(table)
        jhat = self._geometry()
        self._build(jhat)
        del jhat
        if scatter != "gather":  # only the gather pass needs the lists after set-up
            self._inc_ptr = self._inc = None
        wp.synchronize_device(dev)
        log.debug("%s: %d elements, %d dofs, %s/%s/%s, %d colours", type(self).__name__, self.n_elements,
                  self.n_dof, dtype, variant, scatter, self.n_colors)

    # ------------------------------------------------------------------ hooks for the two physics
    def _set_materials(self, table: list[Material]) -> None:
        raise NotImplementedError

    def _build(self, jhat) -> None:
        """Element data for the chosen variant, and the float64 nodal diagonal blocks."""
        raise NotImplementedError

    def _apply_launch(self, offset: int, count: int, x, out):
        """(kernel, dim, inputs) applying the elements ``offset .. offset+count``."""
        raise NotImplementedError

    def _csr_launch(self, inc_ptr, inc, jhat, bptr, bcol, data):
        """(kernel, inputs) filling the float64 CSR values, one thread per node row."""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------- set-up
    def _geometry(self):
        """``Jhat = sqrt(w det J) J^-1`` per element and quadrature point, float64; raises on inverted elements."""
        wp = self._wp
        nq = self._weights.shape[0]
        jhat = wp.empty((self.n_elements, nq), dtype=wp.mat33d, device=self._dev)
        detj = wp.empty((self.n_elements, nq), dtype=wp.float64, device=self._dev)
        wp.launch(self._ks.geometry, dim=(self.n_elements, nq),
                  inputs=[self._nodes, self._conn, self._dnref, self._weights, jhat, detj], device=self._dev)
        bad = int((~(detj.numpy().min(axis=1) > 0.0)).sum())  # written so that NaN counts as bad
        if bad:
            raise MeshError(f"{bad} elements have a non-positive Jacobian", code="inverted_elements")
        return jhat

    def _incidence(self):
        """Node -> element-slot lists (slot = 10 * element + local node), each sorted: ``(ptr, slots)``."""
        cp = cupy()
        wp = self._wp
        with cp.cuda.Device(self._ordinal):
            node = cp.asarray(self._conn).reshape(-1).astype(cp.int64)
            slots = node.size
            order = cp.argsort(node * slots + cp.arange(slots, dtype=cp.int64))  # unique keys: one fixed order
            ptr = cp.zeros(self.n_nodes + 1, dtype=cp.int32)
            ptr[1:] = cp.cumsum(cp.bincount(node, minlength=self.n_nodes)).astype(cp.int32)
            return wp.from_dlpack(ptr), wp.from_dlpack(order.astype(cp.int32))

    # ------------------------------------------------------------------------------- fixed dofs
    def set_fixed_dofs(self, dofs) -> None:
        """Make the operator act as the constrained matrix: identity on ``dofs``, their rows and columns zeroed.

        ``dofs`` is an index array or a boolean mask of length ``n_dof``; an empty array clears the constraint.
        """
        d = np.asarray(dofs)
        if d.dtype == bool:
            if d.shape != (self.n_dof,):
                raise InputError(f"a boolean dof mask must have length {self.n_dof}")
            d = np.flatnonzero(d)
        d = np.unique(d.astype(np.int64).ravel())
        if d.size and (d[0] < 0 or d[-1] >= self.n_dof):
            raise InputError(f"fixed dofs must lie in [0, {self.n_dof})", code="dof_out_of_range")
        wp = self._wp
        self._fixed_host = d
        if d.size:
            self._fixed = wp.array(d.astype(np.int32), dtype=wp.int32, device=self._dev)
            self._stash = wp.zeros(d.size, dtype=self._k.scalar, device=self._dev)
        else:
            self._fixed = self._stash = None
        self._graph = None

    @property
    def fixed_dofs(self) -> np.ndarray:
        """Sorted fixed dof indices (a copy)."""
        return self._fixed_host.copy()

    # ------------------------------------------------------------------------------------ apply
    def _sequence(self, x, y, stream) -> None:
        """Enqueue ``y = K_c x``. When dofs are fixed ``x`` must be a scratch buffer (it is modified)."""
        wp, k = self._wp, self._k
        if self._fixed is not None:
            wp.launch(k.stash_zero, dim=self._fixed.shape[0], inputs=[x, self._fixed, self._stash], stream=stream)
        if self.scatter == "gather":
            kernel, dim, inputs = self._apply_launch(0, self.n_elements, x, self._ye)
            wp.launch(kernel, dim=dim, inputs=inputs, stream=stream)
            gather = k.gather3 if self.dofs_per_node == 3 else k.gather1
            wp.launch(gather, dim=self.n_nodes, inputs=[self._inc_ptr, self._inc, self._ye, y], stream=stream)
        else:
            wp.launch(k.fill_zero, dim=self.n_dof, inputs=[y], stream=stream)
            for offset, count in self._ranges:
                kernel, dim, inputs = self._apply_launch(offset, count, x, y)
                wp.launch(kernel, dim=dim, inputs=inputs, stream=stream)
        if self._fixed is not None:
            wp.launch(k.restore, dim=self._fixed.shape[0], inputs=[y, self._fixed, self._stash], stream=stream)

    def _capture(self):
        wp = self._wp
        stream = wp.Stream(self._dev)
        self._sequence(self._xw, self._yw, stream)  # loads the kernels before capturing
        wp.capture_begin(device=self._dev, stream=stream)
        try:
            self._sequence(self._xw, self._yw, stream)
        finally:
            graph = wp.capture_end(device=self._dev, stream=stream)
        wp.synchronize_stream(stream)
        return graph

    def _apply(self, xin, yout, stream) -> None:
        """``yout = K_c xin`` for Warp arrays on this device, enqueued on ``stream``."""
        wp = self._wp
        if self._use_graph:
            if self._graph is None:
                self._graph = self._capture()
            wp.copy(self._xw, xin, stream=stream)
            wp.capture_launch(self._graph, stream=stream)
            wp.copy(yout, self._yw, stream=stream)
            return
        x = xin
        if self._fixed is not None:
            wp.copy(self._xw, xin, stream=stream)
            x = self._xw
        self._sequence(x, yout, stream)

    def _cupy_stream(self):
        cp = cupy()
        ptr = int(cp.cuda.get_current_stream().ptr)
        if ptr not in self._streams:
            self._streams[ptr] = self._wp.Stream(self._dev, cuda_stream=ptr)
        return self._streams[ptr]

    def _wrap(self, a):
        """A Warp view of a contiguous 1-D CuPy array on this device."""
        return self._wp.array(ptr=a.data.ptr, shape=(a.size,), dtype=self._k.scalar, device=self._dev, copy=False)

    def matvec(self, x):
        """Return ``K x`` (constrained if dofs are fixed) as the same kind of array (NumPy, CuPy or Warp).

        Device inputs stay on the device and run on the caller's current CuPy stream or Warp's current stream.
        NumPy and CuPy inputs of the other precision are cast to the operator's ``dtype``, the output's dtype.
        Not thread-safe: one operator holds one set of work buffers.
        """
        wp = self._wp
        if isinstance(x, wp.array):
            return self._matvec_warp(x)
        if type(x).__module__.split(".")[0] == "cupy":
            return self._matvec_cupy(x)
        xh = np.asarray(x)
        if xh.size != self.n_dof:
            raise InputError(f"x has {xh.size} entries; the operator has {self.n_dof} dofs")
        xd = wp.array(np.ascontiguousarray(xh.reshape(-1), dtype=self.dtype), dtype=self._k.scalar, device=self._dev)
        yd = wp.empty(self.n_dof, dtype=self._k.scalar, device=self._dev)
        self._apply(xd, yd, wp.get_stream(self._dev))
        return yd.numpy().reshape(xh.shape)

    def _matvec_cupy(self, x):
        cp = cupy()
        if x.size != self.n_dof:
            raise InputError(f"x has {x.size} entries; the operator has {self.n_dof} dofs")
        if x.device.id != self._ordinal:
            raise InputError(f"x lives on cuda:{x.device.id}; the operator lives on {self.device}")
        with cp.cuda.Device(self._ordinal):
            xf = cp.ascontiguousarray(x.reshape(-1), dtype=self.dtype)
            y = cp.empty(self.n_dof, dtype=self.dtype)
            self._apply(self._wrap(xf), self._wrap(y), self._cupy_stream())
        return y.reshape(x.shape)

    def _matvec_warp(self, x):
        wp = self._wp
        if x.device != self._dev:
            raise InputError(f"x lives on {x.device}; the operator lives on {self.device}")
        if x.dtype != self._k.scalar:
            raise InputError(f"x has Warp dtype {x.dtype.__name__}; the operator works in {self.dtype}",
                             hint="cast the array first, or pass a CuPy or NumPy array")
        if x.size != self.n_dof or not x.is_contiguous:
            raise InputError(f"x must be a contiguous array with {self.n_dof} entries")
        xf = x.flatten() if x.ndim > 1 else x
        y = wp.empty(self.n_dof, dtype=self._k.scalar, device=self._dev)
        self._apply(xf, y, wp.get_stream(self._dev))
        return y.reshape(x.shape) if x.ndim > 1 else y

    __matmul__ = matvec

    # ---------------------------------------------------------------------------------- diagonals
    def _blocks64(self):
        """Unconstrained nodal diagonal blocks, float64, as a CuPy view (n_nodes, dpn, dpn)."""
        cp = cupy()
        with cp.cuda.Device(self._ordinal):
            return cp.asarray(self._diag_blocks).reshape(self.n_nodes, self.dofs_per_node, self.dofs_per_node)

    def block_diagonal(self, backend: str = "cupy"):
        """Nodal diagonal blocks (3x3; 1x1 for heat), shape (n_nodes, dpn, dpn), constrained like the operator."""
        cp = cupy()
        dpn = self.dofs_per_node
        with cp.cuda.Device(self._ordinal):
            b = self._blocks64().copy()
            if self._fixed_host.size:
                node = cp.asarray(self._fixed_host // dpn)
                comp = cp.asarray(self._fixed_host % dpn)
                b[node, comp, :] = 0.0
                b[node, :, comp] = 0.0
                b[node, comp, comp] = 1.0
            return _to_backend(b.astype(self.dtype), backend)

    def diagonal(self, backend: str = "cupy"):
        """Diagonal of the (constrained) operator, length ``n_dof``."""
        cp = cupy()
        with cp.cuda.Device(self._ordinal):
            d = cp.diagonal(self._blocks64(), axis1=1, axis2=2).reshape(-1).copy()
            if self._fixed_host.size:
                d[cp.asarray(self._fixed_host)] = 1.0
            return _to_backend(d.astype(self.dtype), backend)

    def block_jacobi(self, backend: str = "cupy"):
        """Block-Jacobi preconditioner (inverse nodal blocks) as a CuPy or SciPy ``LinearOperator``."""
        cp = cupy()
        n, dpn, dt = self.n_nodes, self.dofs_per_node, self.dtype
        with cp.cuda.Device(self._ordinal):
            b = self.block_diagonal("cupy").astype(np.float64)
            inv = (cp.linalg.inv(b) if dpn > 1 else 1.0 / b).astype(dt)
        if backend == "cupy":
            from cupyx.scipy.sparse.linalg import LinearOperator as CuLinearOperator

            def apply(r):
                with cp.cuda.Device(self._ordinal):
                    return cp.matmul(inv, r.reshape(n, dpn, 1).astype(dt, copy=False)).reshape(r.shape)

            return CuLinearOperator(self.shape, matvec=apply, rmatvec=apply, dtype=dt)
        if backend == "scipy":
            from scipy.sparse.linalg import LinearOperator

            inv_h = cp.asnumpy(inv)

            def apply_h(r):
                return np.matmul(inv_h, np.asarray(r, dtype=dt).reshape(n, dpn, 1)).reshape(np.shape(r))

            return LinearOperator(self.shape, matvec=apply_h, rmatvec=apply_h, dtype=dt)
        raise InputError(f"backend must be 'cupy' or 'scipy', not {backend!r}")

    def as_linear_operator(self, backend: str = "scipy"):
        """The operator as a ``scipy.sparse.linalg.LinearOperator`` (``'scipy'``) or CuPy's (``'cupy'``)."""
        if backend == "scipy":
            from scipy.sparse.linalg import LinearOperator

            return LinearOperator(self.shape, matvec=self.matvec, rmatvec=self.matvec, dtype=self.dtype)
        if backend == "cupy":
            from cupyx.scipy.sparse.linalg import LinearOperator as CuLinearOperator

            return CuLinearOperator(self.shape, matvec=self.matvec, rmatvec=self.matvec, dtype=self.dtype)
        raise InputError(f"backend must be 'scipy' or 'cupy', not {backend!r}")

    # ---------------------------------------------------------------------------------------- CSR
    def to_csr(self, dtype: str | None = None):
        """Assemble the same (constrained) matrix as a CuPy CSR on the operator's device (float64 sums).

        Both triangles stored, column indices sorted, int32 indices (so at most 2^31 - 1 entries). Used as the
        sparse baseline and a cross-check. Bit-reproducible (each row is summed by one thread in a fixed order).
        """
        cp = cupy()
        import cupyx.scipy.sparse as cusp

        wp = self._wp
        dpn = self.dofs_per_node
        n = self.n_nodes
        out_dtype = self.dtype if dtype is None else np.dtype(_NP_DTYPE[dtype])
        with cp.cuda.Device(self._ordinal):
            conn = cp.asarray(self._conn).astype(cp.int64)
            keys = cp.unique((conn[:, :, None] * n + conn[:, None, :]).reshape(-1))
            del conn
            brow = keys // n
            bcol = (keys % n).astype(cp.int32)
            del keys
            bptr = cp.zeros(n + 1, dtype=cp.int64)
            bptr[1:] = cp.cumsum(cp.bincount(brow, minlength=n))
            nnz = int(bptr[-1]) * dpn * dpn
            if nnz >= 2**31:
                raise NotSupportedError(f"the CSR matrix would have {nnz} entries; int32 indices allow 2^31 - 1")
            data = cp.zeros(nnz, dtype=cp.float64)
            jhat = self._geometry()
            inc_ptr, inc = (self._inc_ptr, self._inc) if self._inc is not None else self._incidence()
            kernel, inputs = self._csr_launch(inc_ptr, inc, jhat, wp.from_dlpack(bptr), wp.from_dlpack(bcol),
                                              wp.from_dlpack(data))
            wp.launch(kernel, dim=n, inputs=inputs, device=self._dev)
            wp.synchronize_device(self._dev)
            del jhat, inc_ptr, inc
            if dpn == 1:
                indptr, indices = bptr, bcol
            else:
                length = bptr[1:] - bptr[:-1]
                indptr = cp.empty(dpn * n + 1, dtype=cp.int64)
                indptr[:-1] = (dpn * dpn * bptr[:-1, None]
                               + dpn * cp.arange(dpn, dtype=cp.int64)[None, :] * length[:, None]).reshape(-1)
                indptr[-1] = nnz
                lenk = length[brow]
                start = dpn * dpn * bptr[brow] + dpn * (cp.arange(bcol.size, dtype=cp.int64) - bptr[brow])
                indices = cp.empty(nnz, dtype=cp.int32)
                for i in range(dpn):
                    for j in range(dpn):  # scalar row dpn*r + i, column dpn*bcol + j
                        indices[start + dpn * i * lenk + j] = dpn * bcol + j
                del lenk, start
            mat = cusp.csr_matrix((data, indices.astype(cp.int32), indptr.astype(cp.int32)), shape=self.shape)
            if self._fixed_host.size:
                fixed = cp.zeros(self.n_dof, dtype=bool)
                fixed[cp.asarray(self._fixed_host)] = True
                rows = cp.repeat(cp.arange(self.n_dof, dtype=cp.int32), cp.diff(mat.indptr).astype(cp.int64))
                cols = mat.indices
                mat.data[fixed[rows] | fixed[cols]] = 0.0
                mat.data[fixed[rows] & (rows == cols)] = 1.0
            return mat if out_dtype == np.float64 else mat.astype(out_dtype)

    # -------------------------------------------------------------------------------------- misc
    def memory_bytes(self) -> dict[str, int]:
        """Persistent device memory held by this operator, by array, in bytes."""
        return {name.lstrip("_"): int(v.capacity) for name, v in vars(self).items() if isinstance(v, self._wp.array)}

    def info(self) -> dict[str, Any]:
        """Sizes and settings, JSON-safe."""
        mem = self.memory_bytes()
        total = sum(mem.values())
        element = sum(mem.get(k, 0) for k in ("elem", "conn", "mat", "ye", "inc"))
        return {
            "operator": type(self).__name__, "device": self.device, "dtype": str(self.dtype),
            "variant": self.variant, "scatter": self.scatter, "rule_points": self.rule_points,
            "n_elements": self.n_elements, "n_nodes": self.n_nodes, "n_dof": self.n_dof,
            "n_colors": self.n_colors, "n_fixed": int(self._fixed_host.size), "use_graph": self._use_graph,
            "bytes_total": total, "bytes_per_element": total / self.n_elements,
            "bytes_element_data_per_element": element / self.n_elements,
        }

    def close(self) -> None:
        """Release device memory now instead of at garbage collection."""
        self._graph = None
        self._streams.clear()
        for name, value in list(vars(self).items()):
            if isinstance(value, self._wp.array):
                setattr(self, name, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class StiffnessOperator(_TetOperator):
    """Matrix-free linear-elastic stiffness of a TET10 mesh on the GPU, 3 dofs per node (dof = 3 * node + c)."""

    dofs_per_node = 3

    def __init__(self, mesh: Mesh, materials: Mapping[int, Material | str], *, device: int | str | None = None,
                 dtype: str = "float64", rule_points: int = STIFFNESS_RULE_POINTS, variant: str | None = None,
                 scatter: str | None = None, use_graph: bool | None = None):
        super().__init__(mesh, materials, device=device, dtype=dtype, rule_points=rule_points, variant=variant,
                         scatter=scatter, use_graph=use_graph)

    def _set_materials(self, table: list[Material]) -> None:
        wp = self._wp
        lame = np.array([(m.lame_lambda, m.shear_modulus) for m in table], dtype=np.float64)
        self._lame64 = wp.array(lame, dtype=wp.vec2d, device=self._dev)
        self._lame = wp.array(lame.astype(self.dtype), dtype=self._k.vec2, device=self._dev)

    def _build(self, jhat) -> None:
        wp, k, ks, dev = self._wp, self._k, self._ks, self._dev
        self._diag_blocks = wp.empty(self.n_nodes, dtype=wp.mat33d, device=dev)
        wp.launch(ks.diag_elastic, dim=self.n_nodes, device=dev,
                  inputs=[self._inc_ptr, self._inc, self._mat, self._lame64, self._dnref, jhat, self._diag_blocks])
        nq = jhat.shape[1]
        if self.variant == "geometric":
            if self.dtype == np.float64:
                self._elem = jhat
            else:
                self._elem = wp.empty((self.n_elements, nq), dtype=k.mat33, device=dev)
                wp.launch(k.cast_jhat, dim=(self.n_elements, nq), inputs=[jhat, self._elem], device=dev)
        else:
            self._elem = wp.empty((self.n_elements, 900), dtype=k.scalar, device=dev)
            wp.launch(k.dense_elastic, dim=(self.n_elements, 10, 10), device=dev,
                      inputs=[self._mat, self._lame64, self._dnref, jhat, self._elem])

    def _apply_launch(self, offset: int, count: int, x, out):
        if self.variant == "geometric":
            return self._ka.elastic, count, [offset, self._conn, self._mat, self._lame, self._bary, self._elem, x, out]
        return self._ka.dense3, count * 30, [offset, self._conn, self._elem, x, out]

    def _csr_launch(self, inc_ptr, inc, jhat, bptr, bcol, data):
        return self._ks.csr_elastic, [inc_ptr, inc, self._conn, self._mat, self._lame64, self._dnref, jhat, bptr,
                                      bcol, data]


class ConductivityOperator(_TetOperator):
    """Matrix-free steady heat-conduction matrix of a TET10 mesh on the GPU, 1 dof per node."""

    dofs_per_node = 1

    def __init__(self, mesh: Mesh, materials: Mapping[int, Material | str], *, device: int | str | None = None,
                 dtype: str = "float64", rule_points: int = CONDUCTIVITY_RULE_POINTS, variant: str | None = None,
                 scatter: str | None = None, use_graph: bool | None = None):
        super().__init__(mesh, materials, device=device, dtype=dtype, rule_points=rule_points, variant=variant,
                         scatter=scatter, use_graph=use_graph)

    def _set_materials(self, table: list[Material]) -> None:
        missing = [m.name for m in table if m.conductivity is None]
        if missing:
            raise InputError(f"material(s) {missing} have no thermal conductivity", code="missing_conductivity")
        self._cond64 = self._wp.array(np.array([m.conductivity for m in table], dtype=np.float64),
                                      dtype=self._wp.float64, device=self._dev)

    def _build(self, jhat) -> None:
        wp, k, ks, dev = self._wp, self._k, self._ks, self._dev
        self._diag_blocks = wp.empty(self.n_nodes, dtype=wp.float64, device=dev)
        wp.launch(ks.diag_heat, dim=self.n_nodes, device=dev,
                  inputs=[self._inc_ptr, self._inc, self._mat, self._cond64, self._dnref, jhat, self._diag_blocks])
        nq = jhat.shape[1]
        if self.variant == "geometric":
            self._elem = wp.empty((self.n_elements, nq), dtype=k.vec6, device=dev)
            wp.launch(k.heat_factors, dim=(self.n_elements, nq), inputs=[self._mat, self._cond64, jhat, self._elem],
                      device=dev)
        else:
            self._elem = wp.empty((self.n_elements, 100), dtype=k.scalar, device=dev)
            wp.launch(k.dense_heat, dim=(self.n_elements, 10, 10), device=dev,
                      inputs=[self._mat, self._cond64, self._dnref, jhat, self._elem])

    def _apply_launch(self, offset: int, count: int, x, out):
        if self.variant == "geometric":
            return self._ka.heat, count, [offset, self._conn, self._bary, self._elem, x, out]
        return self._ka.dense1, count * 10, [offset, self._conn, self._elem, x, out]

    def _csr_launch(self, inc_ptr, inc, jhat, bptr, bcol, data):
        return self._ks.csr_heat, [inc_ptr, inc, self._conn, self._mat, self._cond64, self._dnref, jhat, bptr, bcol,
                                   data]
