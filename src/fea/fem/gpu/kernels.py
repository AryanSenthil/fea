"""Warp kernels for isoparametric TET10 element matrices and the race-free gather into CSR values.

One Warp module per scalar type (float64, float32), built on first use and cached on disk by Warp.
Node coordinates are always read as float64; the element kernel subtracts the element's first node
in float64 before it casts, so float32 keeps its full relative precision on small elements far from
the origin.

Array layouts (``S`` is the scalar type, ``c`` the number of elements in a chunk, ``nq`` the rule size):

* ``G``     (c, nq, 10) vec3: physical shape-function gradients dN_a/dx at each quadrature point.
* ``wdet``  (c, nq) S: quadrature weight times Jacobian determinant.
* ``Ke``    (c, 10, 10) mat33: ``Ke[el, a, b][i, j]`` is the entry (3a+i, 3b+j) of the element matrix.
* ``Se``    (c, 10, 10) S: one scalar per local node pair (mass, conductivity, geometric stiffness).

The gather kernels run one thread per matrix block. Each thread adds the element entries of its
block in ascending element order, starting from the value already stored, so the sum has one fixed
order: results are bit-identical from run to run and do not depend on the chunk size.
"""

# No "from __future__ import annotations" here: Warp evaluates kernel annotations, and they name closure types.
from types import SimpleNamespace

from fea.core.gpu import build_once, warp


@build_once
def kernels(dtype: str) -> SimpleNamespace:
    """The kernel set for ``"float64"`` or ``"float32"``."""
    wp = warp()
    S = getattr(wp, dtype)
    mod = wp.get_module(f"fea.fem.gpu.kernels_{dtype}")
    vec3 = wp.types.vector(length=3, dtype=S)
    vec6 = wp.types.vector(length=6, dtype=S)
    vec10 = wp.types.vector(length=10, dtype=S)
    mat33 = wp.types.matrix(shape=(3, 3), dtype=S)
    mat103 = wp.types.matrix(shape=(10, 3), dtype=S)
    opts = {"module": mod, "enable_backward": False}

    # ------------------------------------------------------------------ element kernels
    @wp.kernel(**opts)
    def geometry(
        x: wp.array(dtype=wp.vec3d),
        tets: wp.array2d(dtype=wp.int32),
        e0: wp.int32,
        dN: wp.array(dtype=mat103),
        qw: wp.array(dtype=S),
        G: wp.array3d(dtype=vec3),
        wdet: wp.array2d(dtype=S),
        bad: wp.array(dtype=wp.int32),
    ):
        el = wp.tid()
        e = e0 + el
        X = mat103()
        x0 = x[tets[e, 0]]
        for a in range(1, 10):
            d = x[tets[e, a]] - x0
            X[a] = vec3(S(d[0]), S(d[1]), S(d[2]))
        Xt = wp.transpose(X)
        inverted = int(0)  # noqa: UP018  (Warp: a mutable local needs a constructor, not a literal)
        for q in range(dN.shape[0]):
            J = Xt * dN[q]  # J[i, k] = d x_i / d xi_k
            det = wp.determinant(J)
            if not (det > S(0.0)):
                inverted = 1
            g = dN[q] * wp.inverse(J)
            for a in range(10):
                G[el, q, a] = g[a]
            wdet[el, q] = qw[q] * det
        if inverted == 1:
            wp.atomic_add(bad, 0, 1)

    @wp.kernel(**opts)
    def stiffness(
        e0: wp.int32,
        G: wp.array3d(dtype=vec3),
        wdet: wp.array2d(dtype=S),
        lam: wp.array(dtype=S),
        mu: wp.array(dtype=S),
        Ke: wp.array3d(dtype=mat33),
    ):
        el, a, b = wp.tid()
        if b < a:
            return
        la = lam[e0 + el]
        m = mu[e0 + el]
        acc = mat33()
        for q in range(G.shape[1]):
            ga = G[el, q, a]
            gb = G[el, q, b]
            acc += wdet[el, q] * (la * wp.outer(ga, gb) + m * wp.outer(gb, ga) + wp.diag(vec3(m * wp.dot(ga, gb))))
        Ke[el, a, b] = acc
        if a != b:
            Ke[el, b, a] = wp.transpose(acc)

    @wp.kernel(**opts)
    def conductivity(
        e0: wp.int32,
        G: wp.array3d(dtype=vec3),
        wdet: wp.array2d(dtype=S),
        kappa: wp.array(dtype=S),
        Se: wp.array3d(dtype=S),
    ):
        el, a, b = wp.tid()
        if b < a:
            return
        acc = S(0.0)
        for q in range(G.shape[1]):
            acc += wdet[el, q] * wp.dot(G[el, q, a], G[el, q, b])
        acc = kappa[e0 + el] * acc
        Se[el, a, b] = acc
        Se[el, b, a] = acc

    @wp.kernel(**opts)
    def geometric(
        G: wp.array3d(dtype=vec3),
        wdet: wp.array2d(dtype=S),
        stress: wp.array2d(dtype=vec6),
        Se: wp.array3d(dtype=S),
    ):
        el, a, b = wp.tid()
        if b < a:
            return
        acc = S(0.0)
        for q in range(G.shape[1]):
            s = stress[el, q]  # xx, yy, zz, xy, yz, zx
            sigma = mat33(s[0], s[3], s[5], s[3], s[1], s[4], s[5], s[4], s[2])
            acc += wdet[el, q] * wp.dot(G[el, q, a], sigma * G[el, q, b])
        Se[el, a, b] = acc
        Se[el, b, a] = acc

    @wp.kernel(**opts)
    def mass(
        e0: wp.int32,
        N: wp.array2d(dtype=S),
        wdet: wp.array2d(dtype=S),
        rho: wp.array(dtype=S),
        Se: wp.array3d(dtype=S),
    ):
        el, a, b = wp.tid()
        if b < a:
            return
        acc = S(0.0)
        for q in range(N.shape[0]):
            acc += wdet[el, q] * (N[q, a] * N[q, b])
        acc = rho[e0 + el] * acc
        Se[el, a, b] = acc
        Se[el, b, a] = acc

    @wp.kernel(**opts)
    def mass_lumped(
        e0: wp.int32,
        N: wp.array2d(dtype=S),
        wdet: wp.array2d(dtype=S),
        rho: wp.array(dtype=S),
        Se: wp.array3d(dtype=S),
    ):
        # HRZ lumping: the diagonal of the consistent mass, scaled so the element mass is kept.
        el = wp.tid()
        vol = S(0.0)
        d = vec10()
        for q in range(N.shape[0]):
            w = wdet[el, q]
            vol += w
            for a in range(10):
                d[a] += w * (N[q, a] * N[q, a])
        total = S(0.0)
        for a in range(10):
            total += d[a]
        scale = rho[e0 + el] * vol / total
        for a in range(10):
            for b in range(10):
                Se[el, a, b] = S(0.0)
            Se[el, a, a] = scale * d[a]

    # ------------------------------------------------------------------- gather kernels
    @wp.kernel(**opts)
    def gather_full3(
        slot: wp.array(dtype=wp.int32),
        off: wp.array(dtype=wp.int32),
        ent: wp.array(dtype=wp.int32),
        tets: wp.array2d(dtype=wp.int32),
        e0: wp.int32,
        rowptr: wp.array(dtype=wp.int32),
        Ke: wp.array3d(dtype=mat33),
        vals: wp.array(dtype=S),
    ):
        t = wp.tid()
        k0 = off[t]
        k1 = off[t + 1]
        en = ent[k0]
        el = en // 100
        i = tets[e0 + el, (en - el * 100) // 10]
        r0 = rowptr[i]
        step = 3 * (rowptr[i + 1] - r0)  # entries per scalar row of this node
        base = 9 * r0 + 3 * (slot[t] - r0)
        acc = mat33(
            vals[base], vals[base + 1], vals[base + 2],
            vals[base + step], vals[base + step + 1], vals[base + step + 2],
            vals[base + 2 * step], vals[base + 2 * step + 1], vals[base + 2 * step + 2],
        )  # fmt: skip
        for k in range(k0, k1):
            en = ent[k]
            el = en // 100
            lp = en - el * 100
            acc += Ke[el, lp // 10, lp - (lp // 10) * 10]
        for a in range(3):
            for b in range(3):
                vals[base + a * step + b] = acc[a, b]

    @wp.kernel(**opts)
    def gather_diag3_full(
        slot: wp.array(dtype=wp.int32),
        off: wp.array(dtype=wp.int32),
        ent: wp.array(dtype=wp.int32),
        tets: wp.array2d(dtype=wp.int32),
        e0: wp.int32,
        rowptr: wp.array(dtype=wp.int32),
        Se: wp.array3d(dtype=S),
        vals: wp.array(dtype=S),
    ):
        # Scalar-per-node-pair operator written on the diagonal of each 3x3 block of the full layout.
        t = wp.tid()
        k0 = off[t]
        k1 = off[t + 1]
        en = ent[k0]
        el = en // 100
        i = tets[e0 + el, (en - el * 100) // 10]
        r0 = rowptr[i]
        step = 3 * (rowptr[i + 1] - r0)
        base = 9 * r0 + 3 * (slot[t] - r0)
        acc = vals[base]
        for k in range(k0, k1):
            en = ent[k]
            el = en // 100
            lp = en - el * 100
            acc += Se[el, lp // 10, lp - (lp // 10) * 10]
        for a in range(3):
            vals[base + a * step + a] = acc

    @wp.kernel(**opts)
    def gather_diag3(
        slot: wp.array(dtype=wp.int32),
        off: wp.array(dtype=wp.int32),
        ent: wp.array(dtype=wp.int32),
        tets: wp.array2d(dtype=wp.int32),
        e0: wp.int32,
        rowptr: wp.array(dtype=wp.int32),
        Se: wp.array3d(dtype=S),
        vals: wp.array(dtype=S),
    ):
        # Scalar-per-node-pair operator in the layout that stores only (3i+c, 3j+c).
        t = wp.tid()
        k0 = off[t]
        k1 = off[t + 1]
        en = ent[k0]
        el = en // 100
        i = tets[e0 + el, (en - el * 100) // 10]
        r0 = rowptr[i]
        step = rowptr[i + 1] - r0
        base = 3 * r0 + (slot[t] - r0)
        acc = vals[base]
        for k in range(k0, k1):
            en = ent[k]
            el = en // 100
            lp = en - el * 100
            acc += Se[el, lp // 10, lp - (lp // 10) * 10]
        for a in range(3):
            vals[base + a * step] = acc

    @wp.kernel(**opts)
    def gather_node(
        slot: wp.array(dtype=wp.int32),
        off: wp.array(dtype=wp.int32),
        ent: wp.array(dtype=wp.int32),
        Se: wp.array3d(dtype=S),
        vals: wp.array(dtype=S),
    ):
        t = wp.tid()
        s = slot[t]
        acc = vals[s]
        for k in range(off[t], off[t + 1]):
            en = ent[k]
            el = en // 100
            lp = en - el * 100
            acc += Se[el, lp // 10, lp - (lp // 10) * 10]
        vals[s] = acc

    @wp.kernel(**opts)
    def node_diagonal(
        rowptr: wp.array(dtype=wp.int32),
        cols: wp.array(dtype=wp.int32),
        vals: wp.array(dtype=S),
        diag: wp.array(dtype=S),
    ):
        # Copy the diagonal of a node-layout matrix to the three dofs of each node.
        i = wp.tid()
        d = S(0.0)
        for k in range(rowptr[i], rowptr[i + 1]):
            if cols[k] == i:
                d = vals[k]
        for c in range(3):
            diag[3 * i + c] = d

    return SimpleNamespace(
        geometry=geometry, stiffness=stiffness, conductivity=conductivity, geometric=geometric, mass=mass,
        mass_lumped=mass_lumped, gather_full3=gather_full3, gather_diag3_full=gather_diag3_full,
        gather_diag3=gather_diag3, gather_node=gather_node, node_diagonal=node_diagonal, module=mod,
    )  # fmt: skip


@build_once
def structure_kernels() -> SimpleNamespace:
    """Integer kernels that expand the node pattern into scalar CSR index arrays."""
    wp = warp()
    mod = wp.get_module("fea.fem.gpu.kernels_structure")
    opts = {"module": mod, "enable_backward": False}

    @wp.kernel(**opts)
    def fill_full3(
        rowptr: wp.array(dtype=wp.int32),
        cols: wp.array(dtype=wp.int32),
        indptr: wp.array(dtype=wp.int32),
        indices: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        r0 = rowptr[i]
        m = rowptr[i + 1] - r0
        for a in range(3):
            base = 9 * r0 + a * 3 * m
            indptr[3 * i + a] = base
            for p in range(m):
                c = 3 * cols[r0 + p]
                for b in range(3):
                    indices[base + 3 * p + b] = c + b

    @wp.kernel(**opts)
    def fill_diag3(
        rowptr: wp.array(dtype=wp.int32),
        cols: wp.array(dtype=wp.int32),
        indptr: wp.array(dtype=wp.int32),
        indices: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        r0 = rowptr[i]
        m = rowptr[i + 1] - r0
        for a in range(3):
            base = 3 * r0 + a * m
            indptr[3 * i + a] = base
            for p in range(m):
                indices[base + p] = 3 * cols[r0 + p] + a

    return SimpleNamespace(fill_full3=fill_full3, fill_diag3=fill_diag3, module=mod)
