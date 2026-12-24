"""Warp kernels of the nonlinear element: material point, internal force and tangent of a TET10 in float64.

The same mathematics as the NumPy kernel (``fea.nonlinear.kernels`` and the material modules it uses), written
per integration point; a test holds the two together to rounding. One evaluation is, per chunk of elements:

* ``fea.fem.gpu.kernels.geometry``: reference gradients ``G`` (dN_a/dX) and weights ``wdet`` (used as it is);
* a material kernel (one per family of models, see ``material_kernels``): strain, stress ``S`` (Cauchy at small
  strain, second Piola-Kirchhoff otherwise), its tangent ``D``, the deformation gradient ``F`` (the identity at
  small strain) and the new history;
* ``internal_force``: element nodal forces ``sum_q w F S dN_a/dX``;
* ``tangent``: node-pair blocks ``sum_q w (B_a^T D B_b + (dN_a . S dN_b) I)``, the upper half computed and
  mirrored, so an element matrix is exactly symmetric;
* ``fea.fem.gpu.kernels.gather_full3``: the blocks into the matrix values, in one fixed order.

``gather_force`` then adds the element forces at the nodes in ascending element order. No kernel adds with an
atomic to a float, so a rerun gives the same bits.

Differences in form from the NumPy code, none in the result beyond rounding: the principal axes of the
log-strain models come from Jacobi rotations (LAPACK there), and the pull-back of their tangent uses that the
J2 tangent is isotropic apart from one dyad, so only the dyad is rotated to the principal axes.

Voigt order is xx, yy, zz, xy, yz, zx; strains hold tensor components, ``D`` acts on engineering strain.
"""

# No "from __future__ import annotations" here: Warp evaluates kernel annotations, and they name closure types.
from types import SimpleNamespace

from fea.core.gpu import build_once, warp
from fea.nonlinear.logstrain import SERIES_SINH, SERIES_SPREAD
from fea.nonlinear.models import HENCKY, J2_LOG, J2_SMALL, LINEAR_ELASTIC, NEO_HOOKEAN, SVK
from fea.nonlinear.plasticity import YIELD_TOLERANCE

#: The kernel family that serves each model: an elastic model is its plastic one without hardening data.
FAMILY = {LINEAR_ELASTIC: "small", J2_SMALL: "small", SVK: "svk", NEO_HOOKEAN: "neo_hookean", HENCKY: "log_strain",
          J2_LOG: "log_strain"}
#: Jacobi sweeps allowed for the principal axes of a 3 x 3 matrix; four to six are used.
JACOBI_SWEEPS = 16
#: An off-diagonal entry below this times the largest entry counts as zero in the Jacobi sweeps.
JACOBI_ZERO = 1.0e-18


@build_once
def _types() -> SimpleNamespace:
    """Vector and matrix types, and the small functions that every kernel uses."""
    wp = warp()
    f64 = wp.float64
    vec6 = wp.types.vector(length=6, dtype=f64)
    mat33 = wp.mat33d
    mat66 = wp.types.matrix(shape=(6, 6), dtype=f64)
    mat63 = wp.types.matrix(shape=(6, 3), dtype=f64)

    @wp.func
    def to_mat(v: vec6):
        return mat33(v[0], v[3], v[5], v[3], v[1], v[4], v[5], v[4], v[2])

    @wp.func
    def to_vec(m: mat33):
        """Six components of a symmetric matrix."""
        return vec6(m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[1, 2], m[2, 0])

    return SimpleNamespace(wp=wp, f64=f64, vec6=vec6, mat33=mat33, mat66=mat66, mat63=mat63, to_mat=to_mat, to_vec=to_vec)


# ------------------------------------------------------------------------------ force, tangent, gather
@build_once
def element_kernels() -> SimpleNamespace:
    """``internal_force``, ``tangent`` and ``gather_force``: the same for every model."""
    t = _types()
    wp, f64, vec6, mat33, mat66, mat63, to_mat = t.wp, t.f64, t.vec6, t.mat33, t.mat66, t.mat63, t.to_mat
    opts = {"module": "fea_nonlinear_element", "enable_backward": False}

    @wp.func
    def b_block(g: wp.vec3d, f: mat33):
        """Variation of the engineering strain with the displacement of one node: rows Voigt, columns components."""
        b = mat63()
        for k in range(3):
            b[0, k] = g[0] * f[k, 0]
            b[1, k] = g[1] * f[k, 1]
            b[2, k] = g[2] * f[k, 2]
            b[3, k] = g[1] * f[k, 0] + g[0] * f[k, 1]
            b[4, k] = g[2] * f[k, 1] + g[1] * f[k, 2]
            b[5, k] = g[0] * f[k, 2] + g[2] * f[k, 0]
        return b

    @wp.kernel(**opts)
    def internal_force(
        e0: wp.int32,
        G: wp.array3d(dtype=wp.vec3d),
        wdet: wp.array2d(dtype=f64),
        S: wp.array2d(dtype=vec6),
        F: wp.array2d(dtype=mat33),
        floc: wp.array2d(dtype=wp.vec3d),
    ):
        el, a = wp.tid()
        acc = wp.vec3d()
        for q in range(G.shape[1]):
            acc += wdet[el, q] * (F[el, q] * (to_mat(S[el, q]) * G[el, q, a]))
        floc[e0 + el, a] = acc

    @wp.kernel(**opts)
    def tangent(
        G: wp.array3d(dtype=wp.vec3d),
        wdet: wp.array2d(dtype=f64),
        S: wp.array2d(dtype=vec6),
        D: wp.array2d(dtype=mat66),
        F: wp.array2d(dtype=mat33),
        geometric: wp.int32,
        Ke: wp.array3d(dtype=mat33),
    ):
        el, a, b = wp.tid()
        if b < a:
            return
        acc = mat33()
        for q in range(G.shape[1]):
            w = wdet[el, q]
            ga = G[el, q, a]
            gb = G[el, q, b]
            f = F[el, q]
            acc += w * (wp.transpose(b_block(ga, f)) * (D[el, q] * b_block(gb, f)))
            if geometric != 0:
                s = w * wp.dot(ga, to_mat(S[el, q]) * gb)
                acc += mat33(s, f64(0.0), f64(0.0), f64(0.0), s, f64(0.0), f64(0.0), f64(0.0), s)
        Ke[el, a, b] = acc
        if a != b:
            Ke[el, b, a] = wp.transpose(acc)

    @wp.kernel(**opts)
    def gather_force(
        off: wp.array(dtype=wp.int32),
        slot: wp.array(dtype=wp.int32),
        floc: wp.array2d(dtype=wp.vec3d),
        f_int: wp.array(dtype=wp.vec3d),
    ):
        i = wp.tid()
        acc = wp.vec3d()
        for k in range(off[i], off[i + 1]):
            e = slot[k] // 10
            acc += floc[e, slot[k] - 10 * e]
        f_int[i] = acc

    return SimpleNamespace(internal_force=internal_force, tangent=tangent, gather_force=gather_force)


# ------------------------------------------------------------------------------ material points
@build_once
def material_kernels() -> SimpleNamespace:
    """The material-point kernels of the model families: ``small``, ``svk``, ``neo_hookean`` and ``log_strain``.

    Every one has the same arguments. ``bad`` counts the points whose element is inverted (det F <= 0) or whose
    stress is not finite; nothing else is valid then. The hyperelastic ones have no history and leave it
    untouched. Each kernel is a Warp module of its own, so a run compiles only the one it uses.
    """
    t = _types()
    wp, f64, vec6, mat33, mat66, to_mat, to_vec = t.wp, t.f64, t.vec6, t.mat33, t.mat66, t.to_mat, t.to_vec
    opts = {"module": "unique", "enable_backward": False}
    vec10 = wp.types.vector(length=10, dtype=f64)
    third = f64(1.0 / 3.0)
    yield_margin = f64(1.0 + YIELD_TOLERANCE)
    series_sinh, series_spread = f64(SERIES_SINH), f64(SERIES_SPREAD)
    jacobi_zero, sweeps = f64(JACOBI_ZERO), int(JACOBI_SWEEPS)

    @wp.func
    def log1p(x: f64):
        """log(1 + x) to full precision for small x (Kahan's correction of the rounded sum)."""
        w = f64(1.0) + x
        y = x
        if w != f64(1.0):
            y = wp.log(w) * (x / (w - f64(1.0)))
        return y

    @wp.func
    def det_minus_one(h: mat33):
        """det(I + h) - 1 without cancellation."""
        tr = h[0, 0] + h[1, 1] + h[2, 2]
        tr2 = (h[0, 0] * h[0, 0] + h[1, 1] * h[1, 1] + h[2, 2] * h[2, 2]
               + f64(2.0) * (h[0, 1] * h[1, 0] + h[0, 2] * h[2, 0] + h[1, 2] * h[2, 1]))
        return tr + f64(0.5) * (tr * tr - tr2) + wp.determinant(h)

    @wp.func
    def green_lagrange(h: mat33):
        ht = wp.transpose(h)
        return f64(0.5) * (h + ht + ht * h)

    @wp.func
    def isotropic(d_dev: f64, d_vol: f64):
        """``d_dev`` times the deviatoric projector plus ``d_vol`` times the dyad of the identity."""
        d = mat66()
        for r in range(3):
            for c in range(3):
                d[r, c] = d_vol - d_dev * third
            d[r, r] = d_vol + d_dev * (f64(1.0) - third)
            d[r + 3, r + 3] = f64(0.5) * d_dev
        return d

    @wp.func
    def displacement_gradient(
        e: wp.int32, el: wp.int32, q: wp.int32, tets: wp.array2d(dtype=wp.int32), u: wp.array(dtype=wp.vec3d),
        G: wp.array3d(dtype=wp.vec3d),
    ):
        """du/dX from displacements relative to the first node (a rigid shift changes no gradient)."""
        h = mat33()
        u0 = u[tets[e, 0]]
        for a in range(1, 10):
            h += wp.outer(u[tets[e, a]] - u0, G[el, q, a])
        return h

    @wp.func
    def cauchy_of(h: mat33, jm1: f64, s: vec6):
        f = h + wp.identity(3, f64)
        return to_vec((f * to_mat(s) * wp.transpose(f)) / (f64(1.0) + jm1))

    @wp.func
    def finite6(s: vec6):
        good = True
        for r in range(6):
            if not wp.isfinite(s[r]):
                good = False
        return good

    # ---------------------------------------------------------------- J2 plasticity (fea.nonlinear.plasticity)
    @wp.func
    def segment(x: f64, k0: wp.int32, k1: wp.int32, xs: wp.array(dtype=f64)):
        """Last breakpoint at or below ``x`` (the first one when none is)."""
        i = k0
        while i + 1 < k1 and xs[i + 1] <= x:
            i += 1
        return i

    @wp.func
    def interpolate(x: f64, i: wp.int32, k1: wp.int32, xs: wp.array(dtype=f64), ys: wp.array(dtype=f64)):
        """Linear between breakpoints ``i`` and ``i + 1``, constant after the last one."""
        y = ys[i]
        if i + 1 < k1:
            y = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (x - xs[i]) + ys[i]
        return y

    @wp.func
    def j2(
        strain: vec6, ep: vec6, alpha: f64, bulk: f64, shear: f64, k0: wp.int32, k1: wp.int32,
        hard_eps: wp.array(dtype=f64), hard_sig: wp.array(dtype=f64), hard_psi: wp.array(dtype=f64),
    ):
        """Radial return. Returns the stress, the new history, whether it yields, and the tangent's three parts:
        ``isotropic(2 G beta, K) + c (s s^T)`` with the trial deviator ``s``. Without hardening data it is elastic."""
        ee = strain - ep
        tr = ee[0] + ee[1] + ee[2]
        s = f64(2.0) * shear * ee
        for r in range(3):
            s[r] = s[r] - f64(2.0) * shear * third * tr
        norm2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + f64(2.0) * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])
        q_trial = wp.sqrt(f64(1.5) * norm2)
        alpha_new = alpha
        ratio = f64(0.0)
        c = f64(0.0)
        flow = wp.int32(0)
        g3 = f64(3.0) * shear
        if k1 > k0:
            i = segment(alpha, k0, k1, hard_eps)
            if q_trial > interpolate(alpha, i, k1, hard_eps, hard_sig) * yield_margin:
                flow = 1
                y = q_trial + g3 * alpha  # psi(alpha_new) = y with psi = sigma_y + 3 G alpha, piecewise linear
                i = segment(y, k0, k1, hard_psi)
                if i + 1 < k1:
                    alpha_new = interpolate(y, i, k1, hard_psi, hard_eps)
                else:
                    alpha_new = hard_eps[i] + (y - hard_psi[i]) / g3
                ratio = (alpha_new - alpha) / q_trial
                slope = f64(0.0)
                i = segment(alpha_new, k0, k1, hard_eps)
                if i + 1 < k1:
                    slope = (hard_sig[i + 1] - hard_sig[i]) / (hard_eps[i + 1] - hard_eps[i])
                c = f64(6.0) * shear * shear * (ratio - f64(1.0) / (g3 + slope)) * f64(1.5) / (q_trial * q_trial)
        beta = f64(1.0) - g3 * ratio
        stress = beta * s
        for r in range(3):
            stress[r] = stress[r] + bulk * tr
        return stress, ep + (f64(1.5) * ratio) * s, alpha_new, flow, f64(2.0) * shear * beta, c, s

    # ---------------------------------------------------------------- principal axes and log strain (fea.nonlinear.logstrain)
    @wp.func
    def rotate(a: mat33, v: mat33, p: wp.int32, q: wp.int32):
        """One Jacobi rotation that annihilates ``a[p, q]``."""
        apq = a[p, q]
        size = wp.max(wp.abs(a[0, 0]), wp.max(wp.abs(a[1, 1]), wp.abs(a[2, 2])))
        b = a
        w = v
        if wp.abs(apq) <= jacobi_zero * size:
            b[p, q] = f64(0.0)
            b[q, p] = f64(0.0)
        else:
            theta = (a[q, q] - a[p, p]) / (f64(2.0) * apq)
            tn = f64(1.0) / (wp.abs(theta) + wp.sqrt(theta * theta + f64(1.0)))
            if theta < f64(0.0):
                tn = -tn
            c = f64(1.0) / wp.sqrt(tn * tn + f64(1.0))
            s = tn * c
            r = 3 - p - q
            b[p, p] = a[p, p] - tn * apq
            b[q, q] = a[q, q] + tn * apq
            b[p, q] = f64(0.0)
            b[q, p] = f64(0.0)
            arp = a[r, p]
            arq = a[r, q]
            b[r, p] = c * arp - s * arq
            b[p, r] = b[r, p]
            b[r, q] = s * arp + c * arq
            b[q, r] = b[r, q]
            for k in range(3):
                vp = v[k, p]
                vq = v[k, q]
                w[k, p] = c * vp - s * vq
                w[k, q] = s * vp + c * vq
        return b, w

    @wp.func
    def principal(a0: mat33):
        """Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix by Jacobi rotations."""
        a = a0
        v = wp.identity(3, f64)
        n = wp.int32(0)
        while n < sweeps and (a[0, 1] != f64(0.0) or a[0, 2] != f64(0.0) or a[1, 2] != f64(0.0)):
            a, v = rotate(a, v, 0, 1)
            a, v = rotate(a, v, 0, 2)
            a, v = rotate(a, v, 1, 2)
            n += 1
        i0 = wp.int32(0)
        i1 = wp.int32(1)
        i2 = wp.int32(2)
        if a[i1, i1] < a[i0, i0]:
            i0 = 1
            i1 = 0
        if a[i2, i2] < a[i1, i1]:
            i2 = i1
            i1 = 2
            if a[i1, i1] < a[i0, i0]:
                k = i0
                i0 = i1
                i1 = k
        e = wp.vec3d(a[i0, i0], a[i1, i1], a[i2, i2])
        axes = mat33(v[0, i0], v[0, i1], v[0, i2], v[1, i0], v[1, i1], v[1, i2], v[2, i0], v[2, i1], v[2, i2])
        return e, axes

    @wp.func
    def dd1(ha: f64, hb: f64):
        """First divided difference of ln(c)/2 at c = exp(2 h)."""
        x = ha - hb
        x2 = x * x
        y = f64(1.0) - x2 / f64(6.0) + f64(7.0) * x2 * x2 / f64(360.0) - f64(31.0) * x2 * x2 * x2 / f64(15120.0)
        if wp.abs(x) >= series_sinh:
            y = x / wp.sinh(x)
        return f64(0.5) * y * wp.exp(-(ha + hb))

    @wp.func
    def dd2(h: wp.vec3d, e: wp.vec3d, lo: wp.int32, mid: wp.int32, hi: wp.int32):
        """Second divided difference for eigenvalue indices in ascending order."""
        spread = f64(2.0) * (e[hi] - e[lo])
        mean = f64(1.0) + (f64(2.0) * third) * (e[lo] + e[mid] + e[hi])
        out = f64(0.0)
        if spread < series_spread * mean:
            d0 = f64(1.0) + f64(2.0) * e[lo] - mean
            d1 = f64(1.0) + f64(2.0) * e[mid] - mean
            d2 = f64(1.0) + f64(2.0) * e[hi] - mean
            m2 = mean * mean
            out = f64(-0.25) / m2 * (f64(1.0) + f64(0.25) * (d0 * d0 + d1 * d1 + d2 * d2) / m2
                                     - f64(0.4) * d0 * d1 * d2 / (m2 * mean))
        else:
            out = (dd1(h[hi], h[mid]) - dd1(h[mid], h[lo])) / spread
        return out

    @wp.func
    def triple(a: wp.int32, b: wp.int32, c: wp.int32):
        """Place of an unordered index triple in the list 000, 001, 002, 011, 012, 022, 111, 112, 122, 222."""
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        mid = a + b + c - lo - hi
        k = mid + hi  # lo = 0: 00 -> 0, 01 -> 1, 02 -> 2, 11 -> 3, 12 -> 4, 22 -> 5
        if lo == 0:
            if mid > 0:
                k = mid + hi + 1
        elif lo == 1:
            k = mid + hi + 4  # 11 -> 6, 12 -> 7, 22 -> 8
        else:
            k = 9
        return k

    @wp.func
    def curvature(t_p: mat33, f2: vec10, i: wp.int32, j: wp.int32, k: wp.int32, m: wp.int32):
        """Component ijkm of T : L before the minor symmetries, in principal axes."""
        out = f64(0.0)
        if j == k:
            out += t_p[i, m] * f2[triple(i, j, m)]
        if i == m:
            out += t_p[k, j] * f2[triple(k, i, j)]
        return out

    @wp.func
    def voigt_i(r: wp.int32):
        k = r
        if r > 2:
            k = r - 3
        return k

    @wp.func
    def voigt_j(r: wp.int32):
        k = r
        if r > 2:
            k = r - 2
            if r == 5:
                k = 0
        return k

    @wp.func
    def rotation(q: mat33):
        """R with voigt(Q S Q^T) = R voigt(S)."""
        out = mat66()
        for r in range(6):
            i = voigt_i(r)
            j = voigt_j(r)
            for c in range(6):
                a = voigt_i(c)
                b = voigt_j(c)
                x = q[i, a] * q[j, b]
                if c > 2:
                    x += q[i, b] * q[j, a]
                out[r, c] = x
        return out

    @wp.func
    def pull_back_tangent(h: wp.vec3d, e: wp.vec3d, axes: mat33, g: mat33, t_p: mat33, d_dev: f64, d_vol: f64, c: f64, s_p: vec6):
        """dS/dE of a stress T(H) = isotropic law plus the plastic dyad, from principal axes to global ones."""
        f2 = vec10()
        n = wp.int32(0)
        for lo in range(3):
            for mid in range(lo, 3):
                for hi in range(mid, 3):
                    f2[n] = f64(4.0) * dd2(h, e, lo, mid, hi)
                    n += 1
        p = to_vec(g)
        d = isotropic(d_dev, d_vol)
        for r in range(6):
            i = voigt_i(r)
            j = voigt_j(r)
            for s in range(r, 6):
                k = voigt_i(s)
                m = voigt_j(s)
                x = (d[r, s] + c * s_p[r] * s_p[s]) * p[r] * p[s]
                x += f64(0.25) * (curvature(t_p, f2, i, j, k, m) + curvature(t_p, f2, j, i, k, m)
                                  + curvature(t_p, f2, i, j, m, k) + curvature(t_p, f2, j, i, m, k))
                d[r, s] = x
                d[s, r] = x
        big = rotation(axes)
        return big * d * wp.transpose(big)

    # ---------------------------------------------------------------- the kernels
    @wp.kernel(**opts)
    def small(
        e0: wp.int32, tets: wp.array2d(dtype=wp.int32), u: wp.array(dtype=wp.vec3d), G: wp.array3d(dtype=wp.vec3d),
        mat: wp.array(dtype=wp.int32), bulk: wp.array(dtype=f64), shear: wp.array(dtype=f64), hard_off: wp.array(dtype=wp.int32),
        hard_eps: wp.array(dtype=f64), hard_sig: wp.array(dtype=f64), hard_psi: wp.array(dtype=f64), thermal: wp.array2d(dtype=f64),
        ep_n: wp.array2d(dtype=vec6), peeq_n: wp.array2d(dtype=f64), want_tangent: wp.int32,
        S: wp.array2d(dtype=vec6), D: wp.array2d(dtype=mat66), F: wp.array2d(dtype=mat33),
        ep_new: wp.array2d(dtype=vec6), peeq_new: wp.array2d(dtype=f64), flows: wp.array2d(dtype=wp.int8),
        cauchy: wp.array2d(dtype=vec6), strain: wp.array2d(dtype=vec6), bad: wp.array(dtype=wp.int32),
    ):
        el, q = wp.tid()
        e = e0 + el
        m = mat[e]
        h = displacement_gradient(e, el, q, tets, u, G)
        eps = to_vec(f64(0.5) * (h + wp.transpose(h)))
        x = thermal[e, wp.min(q, thermal.shape[1] - 1)]
        mech = eps - vec6(x, x, x, f64(0.0), f64(0.0), f64(0.0))
        s, ep, alpha, flow, d_dev, c, st = j2(mech, ep_n[e, q], peeq_n[e, q], bulk[m], shear[m], hard_off[m], hard_off[m + 1],
                                              hard_eps, hard_sig, hard_psi)
        if not finite6(s):
            wp.atomic_add(bad, 0, 1)
        S[el, q] = s
        F[el, q] = wp.identity(3, f64)
        cauchy[e, q] = s
        strain[e, q] = eps
        ep_new[e, q] = ep
        peeq_new[e, q] = alpha
        flows[e, q] = wp.int8(flow)
        if want_tangent != 0:
            D[el, q] = isotropic(d_dev, bulk[m]) + c * wp.outer(st, st)

    @wp.func
    def mechanical(h: mat33, x: f64):
        """Displacement gradient of F_m = F / (1 + x), the part of the deformation the material sees."""
        stretch = f64(1.0) + x
        shift = f64(1.0) / stretch - f64(1.0)
        return h / stretch + mat33(shift, f64(0.0), f64(0.0), f64(0.0), shift, f64(0.0), f64(0.0), f64(0.0), shift)

    @wp.kernel(**opts)
    def svk(
        e0: wp.int32, tets: wp.array2d(dtype=wp.int32), u: wp.array(dtype=wp.vec3d), G: wp.array3d(dtype=wp.vec3d),
        mat: wp.array(dtype=wp.int32), bulk: wp.array(dtype=f64), shear: wp.array(dtype=f64), hard_off: wp.array(dtype=wp.int32),
        hard_eps: wp.array(dtype=f64), hard_sig: wp.array(dtype=f64), hard_psi: wp.array(dtype=f64), thermal: wp.array2d(dtype=f64),
        ep_n: wp.array2d(dtype=vec6), peeq_n: wp.array2d(dtype=f64), want_tangent: wp.int32,
        S: wp.array2d(dtype=vec6), D: wp.array2d(dtype=mat66), F: wp.array2d(dtype=mat33),
        ep_new: wp.array2d(dtype=vec6), peeq_new: wp.array2d(dtype=f64), flows: wp.array2d(dtype=wp.int8),
        cauchy: wp.array2d(dtype=vec6), strain: wp.array2d(dtype=vec6), bad: wp.array(dtype=wp.int32),
    ):
        el, q = wp.tid()
        e = e0 + el
        m = mat[e]
        h = displacement_gradient(e, el, q, tets, u, G)
        jm1 = det_minus_one(h)
        x = thermal[e, wp.min(q, thermal.shape[1] - 1)]
        stretch = f64(1.0) + x
        green = to_vec(green_lagrange(mechanical(h, x)))
        s = f64(2.0) * shear[m] * green
        vol = (bulk[m] - f64(2.0) * shear[m] * third) * (green[0] + green[1] + green[2])
        for r in range(3):
            s[r] = s[r] + vol
        s = stretch * s
        if not (jm1 > f64(-1.0) and wp.isfinite(jm1) and finite6(s)):
            wp.atomic_add(bad, 0, 1)
        S[el, q] = s
        F[el, q] = h + wp.identity(3, f64)
        cauchy[e, q] = cauchy_of(h, jm1, s)
        strain[e, q] = to_vec(green_lagrange(h))
        if want_tangent != 0:
            D[el, q] = isotropic(f64(2.0) * shear[m], bulk[m]) / stretch

    @wp.kernel(**opts)
    def neo_hookean(
        e0: wp.int32, tets: wp.array2d(dtype=wp.int32), u: wp.array(dtype=wp.vec3d), G: wp.array3d(dtype=wp.vec3d),
        mat: wp.array(dtype=wp.int32), bulk: wp.array(dtype=f64), shear: wp.array(dtype=f64), hard_off: wp.array(dtype=wp.int32),
        hard_eps: wp.array(dtype=f64), hard_sig: wp.array(dtype=f64), hard_psi: wp.array(dtype=f64), thermal: wp.array2d(dtype=f64),
        ep_n: wp.array2d(dtype=vec6), peeq_n: wp.array2d(dtype=f64), want_tangent: wp.int32,
        S: wp.array2d(dtype=vec6), D: wp.array2d(dtype=mat66), F: wp.array2d(dtype=mat33),
        ep_new: wp.array2d(dtype=vec6), peeq_new: wp.array2d(dtype=f64), flows: wp.array2d(dtype=wp.int8),
        cauchy: wp.array2d(dtype=vec6), strain: wp.array2d(dtype=vec6), bad: wp.array(dtype=wp.int32),
    ):
        el, q = wp.tid()
        e = e0 + el
        m = mat[e]
        mu = shear[m]
        lam = bulk[m] - f64(2.0) * mu * third
        h = displacement_gradient(e, el, q, tets, u, G)
        jm1 = det_minus_one(h)
        x = thermal[e, wp.min(q, thermal.shape[1] - 1)]
        stretch = f64(1.0) + x
        h_m = mechanical(h, x)
        green = green_lagrange(h_m)
        ci = wp.inverse(f64(2.0) * green + wp.identity(3, f64))
        ci = f64(0.5) * (ci + wp.transpose(ci))
        log_j = log1p(det_minus_one(h_m))
        ci_e = ci * green
        s = to_vec(mu * (ci_e + wp.transpose(ci_e)) + (lam * log_j) * ci)
        s = stretch * s
        if not (jm1 > f64(-1.0) and wp.isfinite(jm1) and finite6(s)):
            wp.atomic_add(bad, 0, 1)
        S[el, q] = s
        F[el, q] = h + wp.identity(3, f64)
        cauchy[e, q] = cauchy_of(h, jm1, s)
        strain[e, q] = to_vec(green_lagrange(h))
        if want_tangent != 0:
            civ = to_vec(ci)
            d = mat66()
            for r in range(6):
                i = voigt_i(r)
                j = voigt_j(r)
                for c in range(6):
                    k = voigt_i(c)
                    n = voigt_j(c)
                    d[r, c] = (lam * civ[r] * civ[c] + (mu - lam * log_j) * (ci[i, k] * ci[j, n] + ci[i, n] * ci[j, k])) / stretch
            D[el, q] = d

    @wp.kernel(**opts)
    def log_strain(
        e0: wp.int32, tets: wp.array2d(dtype=wp.int32), u: wp.array(dtype=wp.vec3d), G: wp.array3d(dtype=wp.vec3d),
        mat: wp.array(dtype=wp.int32), bulk: wp.array(dtype=f64), shear: wp.array(dtype=f64), hard_off: wp.array(dtype=wp.int32),
        hard_eps: wp.array(dtype=f64), hard_sig: wp.array(dtype=f64), hard_psi: wp.array(dtype=f64), thermal: wp.array2d(dtype=f64),
        ep_n: wp.array2d(dtype=vec6), peeq_n: wp.array2d(dtype=f64), want_tangent: wp.int32,
        S: wp.array2d(dtype=vec6), D: wp.array2d(dtype=mat66), F: wp.array2d(dtype=mat33),
        ep_new: wp.array2d(dtype=vec6), peeq_new: wp.array2d(dtype=f64), flows: wp.array2d(dtype=wp.int8),
        cauchy: wp.array2d(dtype=vec6), strain: wp.array2d(dtype=vec6), bad: wp.array(dtype=wp.int32),
    ):
        el, q = wp.tid()
        e = e0 + el
        m = mat[e]
        h = displacement_gradient(e, el, q, tets, u, G)
        jm1 = det_minus_one(h)
        x = thermal[e, wp.min(q, thermal.shape[1] - 1)]
        stretch = f64(1.0) + x
        pe, axes = principal(green_lagrange(mechanical(h, x)))
        back = wp.transpose(axes)
        ph = wp.vec3d(f64(0.5) * log1p(f64(2.0) * pe[0]), f64(0.5) * log1p(f64(2.0) * pe[1]), f64(0.5) * log1p(f64(2.0) * pe[2]))
        eps = to_vec(axes * wp.diag(ph) * back)
        t_log, ep, alpha, flow, d_dev, c, st = j2(eps, ep_n[e, q], peeq_n[e, q], bulk[m], shear[m], hard_off[m], hard_off[m + 1],
                                                  hard_eps, hard_sig, hard_psi)
        g = mat33()  # dH_ab = g_ab dE_ab in principal axes
        for a in range(3):
            for b in range(3):
                g[a, b] = f64(2.0) * dd1(ph[a], ph[b])
        t_p = back * to_mat(t_log) * axes
        s = stretch * to_vec(axes * wp.cw_mul(g, t_p) * back)
        if not (jm1 > f64(-1.0) and wp.isfinite(jm1) and finite6(s)):
            wp.atomic_add(bad, 0, 1)
        S[el, q] = s
        F[el, q] = h + wp.identity(3, f64)
        cauchy[e, q] = cauchy_of(h, jm1, s)
        strain[e, q] = to_vec(green_lagrange(h))
        ep_new[e, q] = ep
        peeq_new[e, q] = alpha
        flows[e, q] = wp.int8(flow)
        if want_tangent != 0:
            s_p = to_vec(back * to_mat(st) * axes)
            D[el, q] = pull_back_tangent(ph, pe, axes, g, t_p, d_dev, bulk[m], c, s_p) / stretch

    return SimpleNamespace(small=small, svk=svk, neo_hookean=neo_hookean, log_strain=log_strain)
