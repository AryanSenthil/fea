"""Warp kernels of contact at integration points (``ContactOptions.scheme = "points"``), built once per working precision.

They take the place of ``pair_forces``, ``wall_forces`` and ``build_candidates`` in ``contact_kernels``; everything else there
is shared. A six-node surface triangle carries ``POINTS`` contact points. ``pair_points`` compares each point with the nearest
flat facet on its list, then with the curved triangle that facet is part of, and gives the force to the nodes of both triangles
by their quadratic shape functions. ``wall_points`` does the same against a rigid plane, all points of a triangle at once.
"""

# No "from __future__ import annotations" here: Warp reads the kernel argument annotations as objects.
from types import SimpleNamespace

from fea.core.gpu import build_once, warp
from fea.explicit import contact_kernels as CK
from fea.explicit.contact_surface import POINTS

#: Newton steps for the closest point on a curved triangle: 2 to 3 are enough on the meshes measured, a flat one needs none.
PROJECTION_STEPS = 6

#: A flat facet further in front of a point than this (squared, over twice the facet's area) is not looked at more closely.
FAR_IN_FRONT = 0.1

#: A closest point on the border of a triangle counts as inside it when the point lies beside the border by less than this
#: (squared, over twice the facet's area): that is rounding, and its direction would be noise.
BORDER_SLACK2 = 1.0e-10


@build_once
def point_kernels(dtype: str) -> SimpleNamespace:
    """The kernels for ``dtype`` (``"float32"`` or ``"float64"``)."""
    wp = warp(cpu_only=True)
    base = CK.kernels(dtype)
    mod = f"fea_contact_points_{dtype}"
    S, V = base.S, base.V
    f64, i64 = wp.float64, wp.int64
    V2, V6 = wp.types.vector(2, S), wp.types.vector(6, S)
    M63 = wp.types.matrix((6, 3), S)
    L63 = wp.types.matrix((6, 3), wp.int64)
    to_s, to_d, closest_bary, to_fixed, friction = base.to_s, base.to_d, base.closest_bary, base.to_fixed, base.friction
    nq = int(POINTS)
    small_step2 = 1.0e-24 if dtype == "float64" else 1.0e-13

    @wp.struct
    class Faces:
        """Six-node triangles that carry contact points or are looked at by them."""

        nodes: wp.array2d(dtype=wp.int32)  # (n, 6) contact node numbers
        weight: wp.array2d(dtype=S)  # (n, POINTS) area each point stands for, m^2
        inv_area: wp.array2d(dtype=S)  # (n, 6) one over the integral of |N| over the surface, 1/m^2
        rate: wp.array(dtype=S)  # (n,) highest frequency squared at unit stiffness per area, m^2/kg

    # ------------------------------------------------------------------ helpers
    @wp.func
    def tri6(x: S, y: S):
        """Shape functions of the six-node triangle at (x, y): corners, then mid-edge nodes (0,1), (1,2), (2,0)."""
        z = S(1.0) - x - y
        two, four, one = S(2.0), S(4.0), S(1.0)
        return V6(z * (two * z - one), x * (two * x - one), y * (two * y - one), four * z * x, four * x * y, four * y * z)

    @wp.func
    def parent_xy(sub: int, v: S, w: S):
        """Coordinates in the six-node triangle of the point ``a + v ab + w ac`` of its flat facet ``sub``."""
        h = S(0.5)
        if sub == 0:
            return V2(h * v, h * w)
        if sub == 1:
            return V2(h + h * v, h * w)
        if sub == 2:
            return V2(h * v, h + h * w)
        return V2(h - h * w, h * v + h * w)

    @wp.func
    def project(p: V, x1: V, x2: V, x3: V, x4: V, x5: V, start: V2):
        """Closest point of a curved triangle to p, all relative to its first node. Returns (x, y, region, difference p - closest,
        normal not of unit length); region 0 is inside, 1 to 3 on corner 0 to 2, 4 on edge 0-1, 5 on edge 2-0, 6 on edge 1-2."""
        one, two, four = S(1.0), S(2.0), S(4.0)
        # position = a x + b y + aa x^2 + ab x y + bb y^2
        a = four * x3 - x1
        b = four * x5 - x2
        aa = two * x1 - four * x3
        bb = two * x2 - four * x5
        ab = four * (x4 - x3 - x5)
        x = start[0]
        y = start[1]
        for _ in range(PROJECTION_STEPS):
            r = p - (x * a + y * b + x * x * aa + x * y * ab + y * y * bb)
            tx = a + two * x * aa + y * ab
            ty = b + two * y * bb + x * ab
            h11 = wp.dot(tx, tx) - two * wp.dot(r, aa)
            h12 = wp.dot(tx, ty) - wp.dot(r, ab)
            h22 = wp.dot(ty, ty) - two * wp.dot(r, bb)
            det = h11 * h22 - h12 * h12
            if det <= S(0.0):
                break
            g1 = wp.dot(r, tx)
            g2 = wp.dot(r, ty)
            dx = wp.clamp((h22 * g1 - h12 * g2) / det, S(-0.5), S(0.5))
            dy = wp.clamp((h11 * g2 - h12 * g1) / det, S(-0.5), S(0.5))
            x += dx
            y += dy
            if dx * dx + dy * dy < S(small_step2):
                break
        region = wp.int32(0)
        z = one - x - y
        if x < S(0.0) or y < S(0.0) or z < S(0.0):
            # outside: the closest point is on the border, on the edge that is crossed the furthest
            ox, oy, ex, ey = S(0.0), S(0.0), one, S(0.0)  # edge 0-1
            region = 4
            t = x
            if x <= y and x <= z:
                ex, ey = S(0.0), one  # edge 2-0
                region = 5
                t = y
            elif z <= x and z <= y:
                ox, ex, ey = one, -one, one  # edge 1-2
                region = 6
                t = y
            t = wp.clamp(t, S(0.0), one)
            curve = two * (ex * ex * aa + ex * ey * ab + ey * ey * bb)
            for _ in range(PROJECTION_STEPS):
                x = ox + t * ex
                y = oy + t * ey
                r = p - (x * a + y * b + x * x * aa + x * y * ab + y * y * bb)
                along = ex * (a + two * x * aa + y * ab) + ey * (b + two * y * bb + x * ab)
                h11 = wp.dot(along, along) - wp.dot(r, curve)
                if h11 <= S(0.0):
                    break
                last = t
                t = wp.clamp(t + wp.dot(r, along) / h11, S(0.0), one)
                if (t - last) * (t - last) < S(small_step2):
                    break
            x = ox + t * ex
            y = oy + t * ey
            if t == S(0.0):
                region = 1
                if ox == one:
                    region = 2
            elif t == one:
                region = 3
                if ey == S(0.0):
                    region = 2
        r = p - (x * a + y * b + x * x * aa + x * y * ab + y * y * bb)
        return x, y, region, r, wp.cross(a + two * x * aa + y * ab, b + two * y * bb + x * ab)

    @wp.func
    def quadratic_mean(at: wp.array(dtype=S), n0: int, n1: int, n2: int, x: S, y: S):
        """The square of a corner value interpolated linearly in a triangle."""
        a = (S(1.0) - x - y) * at[n0] + x * at[n1] + y * at[n2]
        return a * a

    # ------------------------------------------------------------------ per step
    @wp.kernel(enable_backward=False, module=mod)
    def pair_points(
        sec: Faces,
        prim: Faces,
        e_pair: wp.array(dtype=wp.int32),
        q_xy: wp.array(dtype=V2),
        cand: wp.array2d(dtype=wp.int32),
        f_nodes: wp.array(dtype=wp.vec3i),
        f_hpen: wp.array(dtype=S),
        m_flag: wp.array(dtype=wp.int32),
        p_kappa: wp.array(dtype=S),
        p_two: wp.array(dtype=wp.int32),
        p_mu: wp.array(dtype=S),
        p_kt: wp.array(dtype=S),
        area_c: wp.array(dtype=S),
        xref: wp.array(dtype=wp.vec3d),
        gid: wp.array(dtype=wp.int32),
        u: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=V),
        scal: wp.array(dtype=f64),
        inv_q: f64,
        units_scale: S,
        cone: S,
        slack2: S,
        s_ft: wp.array(dtype=V),
        s_es: wp.array(dtype=S),
        s_off: wp.array(dtype=S),
        s_en: wp.array(dtype=wp.vec2d),
        s_pen: wp.array(dtype=S),
        s_stat: wp.array(dtype=wp.int32),
        s_f: wp.array(dtype=V),
        s_imp: wp.array(dtype=wp.vec3d),
        s_hit: wp.array(dtype=wp.int32),
        acc: wp.array2d(dtype=i64),
        cunits: wp.array(dtype=wp.int32),
    ):
        """One contact point against the surface of the other side: penalty pressure along the normal of the curved triangle it is
        behind, friction, and the nodal forces of both sides by the shape functions. One thread per point, not per triangle: a
        surface has too few triangles to fill the card."""
        s = wp.tid()
        old = s_stat[s]
        if cand[s, 0] == -1 and old == 0:
            return
        e = s // nq
        q = s - e * nq
        origin = xref[sec.nodes[e, 0]] + u[gid[sec.nodes[e, 0]]]
        ns = tri6(q_xy[q][0], q_xy[q][1])
        at = V()  # the point, from the first node of its triangle
        for i in range(1, 6):
            at += ns[i] * to_s(xref[sec.nodes[e, i]] + u[gid[sec.nodes[e, i]]] - origin)
        dt = S(scal[1])
        p = e_pair[e]
        mu = p_mu[p]
        best = wp.int32(-1)
        best_d2 = S(1.0e30)
        best_side = S(0.0)
        best_area2 = S(1.0)
        blocked = wp.int32(0)
        bv = S(0.0)
        bw = S(0.0)
        for slot in range(cand.shape[1]):
            f = cand[s, slot]
            if f == -1:
                break
            blocker = wp.int32(0)
            if f < 0:  # a facet next to the point's own triangle: it never carries force
                blocker = 1
                f = -f - 2
            nd = f_nodes[f]
            xa = xref[nd[0]] + u[gid[nd[0]]]
            ap = to_s(origin - xa) + at
            ab = to_s(xref[nd[1]] + u[gid[nd[1]]] - xa)
            ac = to_s(xref[nd[2]] + u[gid[nd[2]]] - xa)
            vv, ww, region = closest_bary(ap, ab, ac)
            d = ap - vv * ab - ww * ac
            d2 = wp.dot(d, d)
            if d2 < best_d2 or (blocker == 1 and d2 == best_d2):
                normal = wp.cross(ab, ac)
                side = wp.dot(d, normal)
                if blocker == 1:
                    # it is in the way only if the point is behind it as it would be in a contact: round a sharp edge
                    if -side >= cone * wp.sqrt(d2) * wp.length(normal):
                        blocked = 1
                else:
                    best = f
                    best_d2 = d2
                    best_side = side
                    best_area2 = wp.length(normal)
                    bv = vv
                    bw = ww

        off = s_off[s]
        status = wp.int32(0)
        depth = S(0.0)
        edge = wp.int32(0)
        nrm = V()
        np = V6()
        px = S(0.0)
        py = S(0.0)
        m = wp.int32(0)
        if best >= 0 and blocked == 0 and (best_side < S(0.0) or best_d2 < S(FAR_IN_FRONT) * best_area2):
            m = best // 4
            x0 = xref[prim.nodes[m, 0]] + u[gid[prim.nodes[m, 0]]]
            x, y, region, d, normal = project(
                to_s(origin - x0) + at,
                to_s(xref[prim.nodes[m, 1]] + u[gid[prim.nodes[m, 1]]] - x0),
                to_s(xref[prim.nodes[m, 2]] + u[gid[prim.nodes[m, 2]]] - x0),
                to_s(xref[prim.nodes[m, 3]] + u[gid[prim.nodes[m, 3]]] - x0),
                to_s(xref[prim.nodes[m, 4]] + u[gid[prim.nodes[m, 4]]] - x0),
                to_s(xref[prim.nodes[m, 5]] + u[gid[prim.nodes[m, 5]]] - x0),
                parent_xy(best - 4 * m, bv, bw))
            px = x
            py = y
            nrm = wp.normalize(normal)
            depth = -wp.dot(d, nrm)
            if region > 0:
                d2 = wp.dot(d, d)
                beside2 = d2 - depth * depth
                if beside2 > S(BORDER_SLACK2) * best_area2:
                    edge = 1
                    away = wp.sqrt(d2)
                    # behind the triangle, and the closest point lies in front of the point within the cone about the normal
                    if depth < cone * away:
                        depth = S(-1.0)
                    elif (m_flag[m] >> (region - 1)) & 1 != 0 and beside2 > slack2 * best_area2:
                        depth = S(-1.0)  # beside the rim of the surface
                    else:
                        depth = away
                        nrm = -d / away
            if depth > S(1.0e-17):
                status = 1
                if depth > f_hpen[best]:
                    status = 3  # deeper than the cut-off: no force. Released, unless it has been so since the start.
                    if old == 2:
                        status = 2

        force = V()
        ft_new = V()
        es_new = S(0.0)
        energy = f64(0.0)
        lost = f64(0.0)
        if status == 1:
            np = tri6(px, py)
            share = S(1.0)
            if p_two[p] != 0:
                # the finer side carries more of the two passes: its points lie closer
                own2 = quadratic_mean(area_c, sec.nodes[e, 0], sec.nodes[e, 1], sec.nodes[e, 2], q_xy[q][0], q_xy[q][1])
                other2 = quadratic_mean(area_c, prim.nodes[m, 0], prim.nodes[m, 1], prim.nodes[m, 2], px, py)
                share = other2 / (own2 + other2)
            k = p_kappa[p] * share * sec.weight[e, q]
            vrel = V()
            for i in range(6):
                vrel += ns[i] * v[gid[sec.nodes[e, i]]] - np[i] * v[gid[prim.nodes[m, i]]]
            if old != 1 and dt > S(0.0):
                # as in pair_forces: what is deeper than this step's way did not come in from the front
                off = wp.max(S(0.0), depth - S(2.0) * dt * wp.length(vrel))
            if depth < off:
                off = depth
            de = depth - off
            fn = k * de
            force = fn * nrm
            energy = f64(S(0.5) * k * de * de)
            xa = xref[f_nodes[best][0]] + u[gid[f_nodes[best][0]]]
            ab = to_s(xref[f_nodes[best][1]] + u[gid[f_nodes[best][1]]] - xa)
            ac = to_s(xref[f_nodes[best][2]] + u[gid[f_nodes[best][2]]] - xa)
            longest2 = wp.max(wp.dot(ab, ab), wp.max(wp.dot(ac, ac), wp.dot(ac - ab, ac - ab)))
            e2 = depth * depth * longest2 / (best_area2 * best_area2)
            stiff = k * (sec.rate[e] + prim.rate[m]) * units_scale * (S(1.0) + wp.sqrt(e2) + e2)
            if mu > S(0.0):
                ft_new, es_new, lost = friction(s_ft[s], s_es[s], nrm, vrel, dt, p_kt[p] * k, mu * fn)
                force = force + ft_new
                energy += f64(es_new)
                if edge == 1:
                    stiff = stiff * (S(1.0) + p_kt[p])
                else:
                    stiff = stiff * wp.max(S(1.0), p_kt[p])
            for c in range(3):
                fi = to_fixed(force[c], inv_q)
                left_s = fi
                left_p = fi
                for i in range(1, 6):
                    part = i64(f64(ns[i]) * f64(fi))
                    wp.atomic_add(acc, sec.nodes[e, i], c, part)
                    left_s -= part
                    part = i64(f64(np[i]) * f64(fi))
                    wp.atomic_add(acc, prim.nodes[m, i], c, -part)
                    left_p -= part
                wp.atomic_add(acc, sec.nodes[e, 0], c, left_s)
                wp.atomic_add(acc, prim.nodes[m, 0], c, -left_p)
            for i in range(6):
                wp.atomic_add(cunits, sec.nodes[e, i], int(stiff * wp.abs(ns[i]) * sec.inv_area[e, i]) + 1)
                wp.atomic_add(cunits, prim.nodes[m, i], int(stiff * wp.abs(np[i]) * prim.inv_area[m, i]) + 1)
        else:
            off = S(0.0)
            lost = f64(s_es[s])
        s_pen[s] = depth
        s_hit[s] = best
        if status != 0 or old != 0:
            s_ft[s] = ft_new
            s_es[s] = es_new
            s_off[s] = off
            s_en[s] = wp.vec2d(energy, s_en[s][1] + lost)
            s_stat[s] = status
            s_imp[s] = s_imp[s] + f64(0.5) * scal[1] * to_d(s_f[s] + force)
            s_f[s] = force

    @wp.kernel(enable_backward=False, module=mod)
    def wall_points(
        face: Faces,
        w_wall: wp.array(dtype=wp.int32),
        q_xy: wp.array(dtype=V2),
        wall_p0: wp.array(dtype=wp.vec3d),
        wall_n: wp.array(dtype=wp.vec3d),
        wall_v: wp.array(dtype=wp.vec3d),
        wall_kappa: wp.array(dtype=S),
        wall_mu: wp.array(dtype=S),
        wall_kt: wp.array(dtype=S),
        xref: wp.array(dtype=wp.vec3d),
        gid: wp.array(dtype=wp.int32),
        u: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=V),
        scal: wp.array(dtype=f64),
        inv_q: f64,
        units_scale: S,
        w_ft: wp.array(dtype=V),
        w_es: wp.array(dtype=S),
        w_off: wp.array(dtype=S),
        w_fprev: wp.array(dtype=V),
        w_imp: wp.array(dtype=wp.vec3d),
        w_en: wp.array(dtype=wp.vec3d),
        w_pen: wp.array(dtype=S),
        w_stat: wp.array(dtype=wp.int32),
        acc: wp.array2d(dtype=i64),
        cunits: wp.array(dtype=wp.int32),
    ):
        """The contact points of one triangle against one rigid plane."""
        e = wp.tid()
        first = e * nq
        w = w_wall[e]
        normal = wall_n[w]
        p0 = wall_p0[w] + scal[0] * wall_v[w]
        deep = V6()
        largest = S(0.0)
        for i in range(6):
            cn = face.nodes[e, i]
            deep[i] = S(-wp.dot(xref[cn] + u[gid[cn]] - p0, normal))
            largest = wp.max(largest, wp.abs(deep[i]))
        dt = S(scal[1])
        vw = to_s(wall_v[w])
        nrm = to_s(normal)
        mu = wall_mu[w]
        vel = M63()
        if mu > S(0.0):
            for i in range(6):
                for c in range(3):
                    vel[i, c] = v[gid[face.nodes[e, i]]][c]
        sum_f = L63()
        sum_r = V6()
        active = wp.int32(0)
        for q in range(nq):
            s = first + q
            old = w_stat[s]
            ns = tri6(q_xy[q][0], q_xy[q][1])
            depth = wp.dot(ns, deep)  # the depth is linear in the position, so this is exact on a curved face too
            if depth <= S(0.0) and old == 0:
                continue
            off = w_off[s]
            force = V()
            ft_new = V()
            es_new = S(0.0)
            energy = f64(0.0)
            lost = f64(0.0)
            status = wp.int32(0)
            if depth > S(0.0):
                status = 1
                active = 1
                k = wall_kappa[w] * face.weight[e, q]
                if depth < off:
                    off = depth
                de = depth - off
                fn = k * de
                force = fn * nrm
                energy = f64(S(0.5) * k * de * de)
                stiff = k * face.rate[e] * units_scale
                if mu > S(0.0):
                    ft_new, es_new, lost = friction(w_ft[s], w_es[s], nrm, ns @ vel - vw, dt, wall_kt[w] * k, mu * fn)
                    force = force + ft_new
                    energy += f64(es_new)
                    stiff = stiff * wp.max(S(1.0), wall_kt[w])
                for c in range(3):
                    fi = to_fixed(force[c], inv_q)
                    left = fi
                    for i in range(1, 6):
                        part = i64(f64(ns[i]) * f64(fi))
                        sum_f[i, c] += part
                        left -= part
                    sum_f[0, c] += left
                for i in range(6):
                    sum_r[i] += stiff * wp.abs(ns[i])
            else:
                off = S(0.0)
                depth = S(0.0)
                lost = f64(w_es[s])
            # what the moving plane puts into the model: its velocity times the force it carries, by the trapezoid rule
            moved = f64(dt * wp.dot(vw, S(0.5) * (w_fprev[s] + force)))
            w_ft[s] = ft_new
            w_es[s] = es_new
            w_off[s] = off
            w_imp[s] = w_imp[s] + f64(0.5) * scal[1] * to_d(w_fprev[s] + force)
            w_fprev[s] = force
            w_en[s] = wp.vec3d(energy, w_en[s][1] + lost, w_en[s][2] + moved)
            w_pen[s] = depth
            w_stat[s] = status
        if active == 1:
            for i in range(6):
                cn = face.nodes[e, i]
                for c in range(3):
                    wp.atomic_add(acc, cn, c, sum_f[i, c])
                wp.atomic_add(cunits, cn, int(sum_r[i] * face.inv_area[e, i]) + 1)

    # ------------------------------------------------------------------ the search
    def point_list_kernel(beside: bool):
        """``build_point_lists``, without or with the lines for one surface against itself beside contact pairs: kernels from
        one text, the one with those lines in a module of its own (as ``candidates_kernel`` of the contact kernels)."""

        @wp.kernel(enable_backward=False, module=f"{mod}_beside" if beside else mod)
        def build_point_lists(
            bvh: wp.uint64,
            e_nodes: wp.array2d(dtype=wp.int32),
            e_target: wp.array(dtype=wp.int32),
            e_self: wp.array(dtype=wp.int32),
            skip_off: wp.array(dtype=wp.int32),
            skip_part: wp.array(dtype=wp.int32),
            f_part: wp.array(dtype=wp.int32),
            q_xy: wp.array(dtype=V2),
            f_nodes: wp.array(dtype=wp.vec3i),
            f_group: wp.array(dtype=wp.int32),
            f_list: wp.array(dtype=S),
            m_nodes: wp.array2d(dtype=wp.int32),
            xref: wp.array(dtype=wp.vec3d),
            gid: wp.array(dtype=wp.int32),
            u: wp.array(dtype=wp.vec3d),
            par: wp.array(dtype=S),
            cone: S,
            always: int,
            cand: wp.array2d(dtype=wp.int32),
            cand_d: wp.array2d(dtype=S),
            stat: wp.array(dtype=wp.int32),
        ):
            """``build_candidates`` for contact points: the facets that can become the nearest to each point, nearest first. In one
            surface against itself (``e_self``: the point's own triangle in ``m_nodes``, else -1) the triangles that share a node
            with the point's own carry no force; the nearest of them that the point is behind is listed last as ``-f - 2``.
            The kernel made with ``beside`` leaves out, for the points of each triangle, the facets of the parts on that
            triangle's list (``skip_part`` from ``skip_off`` on, ``f_part``), as ``build_candidates`` does for a node."""
            if always == 0 and stat[6] == 0:
                return
            s = wp.tid()
            e = s // nq
            ns = tri6(q_xy[s - e * nq][0], q_xy[s - e * nq][1])
            origin = xref[e_nodes[e, 0]] + u[gid[e_nodes[e, 0]]]
            at = V()
            for i in range(1, 6):
                at += ns[i] * to_s(xref[e_nodes[e, i]] + u[gid[e_nodes[e, i]]] - origin)
            for slot in range(cand.shape[1]):
                cand[s, slot] = -1
            room = cand.shape[1] - 1
            own = wp.int32(-1)
            own_d2 = S(1.0e30)
            count = wp.int32(0)
            dropped = wp.int32(0)
            point = wp.vec3(origin + to_d(at))
            query = wp.bvh_query_aabb(bvh, point, point)
            f = wp.int32(0)
            while wp.bvh_query_next(query, f):
                if f_group[f] != e_target[e]:
                    continue
                if wp.static(beside):
                    left = wp.int32(0)
                    for i in range(skip_off[e], skip_off[e + 1]):
                        if skip_part[i] == f_part[f]:
                            left = 1
                    if left == 1:
                        continue  # a facet of the part on the other side of a pair this triangle is in: that pair holds it there
                m = f // 4
                near_self = wp.int32(0)
                if e_self[e] >= 0:
                    if m == e_self[e]:
                        continue  # a facet of the triangle the point is on
                    for i in range(6):
                        for j in range(6):
                            if m_nodes[m, i] == e_nodes[e, j]:
                                near_self = 1
                nd = f_nodes[f]
                xa = xref[nd[0]] + u[gid[nd[0]]]
                ap = to_s(origin - xa) + at
                ab = to_s(xref[nd[1]] + u[gid[nd[1]]] - xa)
                ac = to_s(xref[nd[2]] + u[gid[nd[2]]] - xa)
                vv, ww, region = closest_bary(ap, ab, ac)
                d = ap - vv * ab - ww * ac
                d2 = wp.dot(d, d)
                limit = par[1] + f_list[f]
                if d2 > limit * limit:
                    continue
                if near_self == 1:
                    normal = wp.cross(ab, ac)
                    if -wp.dot(d, normal) < S(0.5) * cone * wp.sqrt(d2) * wp.length(normal):
                        continue  # beside the point or in front of it: not in the way
                    if d2 < own_d2 or (d2 == own_d2 and f < own):
                        own = f
                        own_d2 = d2
                    continue
                pos = count
                if count < room:
                    count += 1
                else:
                    dropped += 1
                    pos = room - 1
                    if d2 > cand_d[s, pos] or (d2 == cand_d[s, pos] and f > cand[s, pos]):
                        continue
                while pos > 0 and (cand_d[s, pos - 1] > d2 or (cand_d[s, pos - 1] == d2 and cand[s, pos - 1] > f)):
                    cand[s, pos] = cand[s, pos - 1]
                    cand_d[s, pos] = cand_d[s, pos - 1]
                    pos -= 1
                cand[s, pos] = f
                cand_d[s, pos] = d2
            if count > 0:
                keep = wp.sqrt(wp.min(cand_d[s, 0], own_d2)) + S(2.0) * par[1]
                keep2 = keep * keep
                real = wp.int32(0)
                for slot in range(count):
                    if cand_d[s, slot] > keep2:
                        cand[s, slot] = -1
                    else:
                        real += 1
                if dropped > 0 and cand_d[s, room - 1] <= keep2:
                    wp.atomic_add(stat, 3, 1)
                if real > 0 and own >= 0 and own_d2 <= keep2:
                    cand[s, real] = -own - 2

        return build_point_lists

    point_list_kernels = {beside: point_list_kernel(beside) for beside in (False, True)}
    build_point_lists = point_list_kernels[False]

    return SimpleNamespace(Faces=Faces, pair_points=pair_points, wall_points=wall_points, build_point_lists=build_point_lists, point_list_kernels=point_list_kernels, V2=V2)
