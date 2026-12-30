"""Warp kernels of the contact module, built once per working precision.

Per time step (inside the solver's captured step): ``build_candidates`` and ``snapshot`` (they return at once
unless the step before found that a node has used up half the search margin), ``pair_forces`` (each node of a
surface pair against the facets on its candidate list), ``wall_forces`` (each node against a rigid plane),
``finish`` (nodal force, contact work, bookkeeping) and ``fold`` (the contact frequency into the solver's
stable-step bound). Per chunk (outside the captured step): ``speed_max``, ``set_reach``, ``facet_bounds``, and
``build_candidates`` and ``snapshot`` without the condition. At record times: ``pair_report`` and ``wall_report``.

Positions are formed in float64 (reference coordinate plus the solver's float64 displacement) and differences
are cast to the working precision, so a gap keeps its digits in float32 however far the body has travelled.

Nodal forces are summed as whole numbers (int64 fixed point): the order of the atomic adds then does not
matter, a rerun gives the same bits, and the shares a facet's nodes receive add up to the node's force exactly.
"""

# No "from __future__ import annotations" here: Warp reads the kernel argument annotations as objects.
from types import SimpleNamespace

from fea.core.gpu import build_once, warp

#: Slots of the small int32 bookkeeping array: contact frequency of the step and its peak (in whole units), nodes
#: that moved further than the search tree allowed for, candidate lists that were too short, chunks in which a
#: node was fast enough to cross the cut-off depth of a facet within one step, "the lists must be rebuilt" as
#: found in this step and as handed to the next one, and how often they were rebuilt inside the steps.
STAT_UNITS_STEP, STAT_UNITS_PEAK, STAT_OVERRUN, STAT_DROPPED, STAT_FAST, STAT_STALE, STAT_REBUILD, STAT_SEARCHES = 0, 1, 2, 3, 4, 5, 6, 7
STAT_SIZE = 8

#: Slots of the small search array (working precision): largest nodal speed; reach of the candidate lists and
#: (reach / 2)^2; growth of the boxes of the search tree for the chunk and (growth / 2)^2.
PAR_SPEED, PAR_REACH, PAR_HALF2, PAR_GROW, PAR_GROW_HALF2 = 0, 1, 2, 3, 4
PAR_SIZE = 5

#: Status of a node-against-surface contact after a step. BEHIND: behind the nearest facet but deeper than the
#: cut-off, and so since the start (the far side of a thin part, or a start overlap that was reported): no force.
#: RELEASED: deeper than the cut-off during the run (it was in contact, or in front, one step earlier): no force.
OPEN, ACTIVE, BEHIND, RELEASED = 0, 1, 2, 3

#: Slots of the int32 report array.
REP_ACTIVE, REP_RELEASED = 0, 1


@build_once
def kernels(dtype: str) -> SimpleNamespace:
    """The contact kernels and vector types for ``dtype`` (``"float32"`` or ``"float64"``)."""
    wp = warp(cpu_only=True)  # defining kernels touches no card; the caller has asked fea.core.gpu for its device
    mod = f"fea_contact_{dtype}"
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)
    f64 = wp.float64
    i64 = wp.int64

    # ------------------------------------------------------------------ helpers
    @wp.func
    def to_s(d: wp.vec3d):
        """A float64 difference in the working precision."""
        return V(S(d[0]), S(d[1]), S(d[2]))

    @wp.func
    def to_d(a: V):
        """A vector of the working precision in float64."""
        return wp.vec3d(f64(a[0]), f64(a[1]), f64(a[2]))

    @wp.func
    def closest_bary(ap: V, ab: V, ac: V):
        """Closest point of triangle (a, b, c) to p as ``a + v ab + w ac``; ``ap = p - a``. Returns (v, w, region).

        The region tests of Ericson, Real-Time Collision Detection, section 5.1.5. ``region`` says where the
        closest point lies: 0 inside, 1 to 3 on corner a, b, c, 4 on edge a-b, 5 on edge a-c, 6 on edge b-c.
        """
        zero = S(0.0)
        one = S(1.0)
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= zero and d2 <= zero:
            return zero, zero, 1
        bp = ap - ab
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= zero and d4 <= d3:
            return one, zero, 2
        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero:
            return d1 / (d1 - d3), zero, 4
        cp = ap - ac
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= zero and d5 <= d6:
            return zero, one, 3
        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero:
            return zero, d2 / (d2 - d6), 5
        va = d3 * d6 - d5 * d4
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return one - w, w, 6
        denom = one / (va + vb + vc)
        return vb * denom, vc * denom, 0

    @wp.func
    def to_fixed(x: S, inv_q: f64):
        """A force component as a whole number of force quanta."""
        return i64(f64(x) * inv_q)

    @wp.func
    def friction(
        ft_old: V, es_old: S, nrm: V, vrel: V, dt: S, kt: S, fmax: S,
    ):
        """Coulomb friction with an elastic stick spring: trial force from the slip of this step, scaled back to the
        limit. Returns (tangential force, stored stick energy, energy dissipated in this step)."""
        vt = vrel - wp.dot(vrel, nrm) * nrm
        fo = ft_old - wp.dot(ft_old, nrm) * nrm  # the old force, turned into the current tangent plane
        tr = fo - kt * dt * vt
        size = wp.length(tr)
        if size > fmax:
            tr = tr * (fmax / size)
        es = S(0.5) * wp.dot(tr, tr) / kt
        # what the tangential force took out of the motion, less what the stick spring still holds
        lost = f64(-dt * wp.dot(vt, S(0.5) * (fo + tr))) - (f64(es) - f64(es_old))
        return tr, es, lost

    # ------------------------------------------------------------------ per step
    @wp.kernel(enable_backward=False, module=mod)
    def pair_forces(
        s_cn: wp.array(dtype=wp.int32),
        s_pair: wp.array(dtype=wp.int32),
        cand: wp.array2d(dtype=wp.int32),
        f_nodes: wp.array(dtype=wp.vec3i),
        f_hpen: wp.array(dtype=S),
        f_flag: wp.array(dtype=wp.int32),
        p_kfac: wp.array(dtype=S),
        p_mu: wp.array(dtype=S),
        p_kt: wp.array(dtype=S),
        xref: wp.array(dtype=wp.vec3d),
        gid: wp.array(dtype=wp.int32),
        minv: wp.array(dtype=S),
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
        """One node against the nearest facet on its list: penalty force toward the closest point, friction, scatter."""
        s = wp.tid()
        cn = s_cn[s]
        g = gid[cn]
        xs = xref[cn] + u[g]
        best = wp.int32(-1)
        best_d2 = S(1.0e30)
        best_region = wp.int32(0)
        blocked = wp.int32(0)
        bv = S(0.0)
        bw = S(0.0)
        bd = V()
        bn = V()
        for slot in range(cand.shape[1]):
            f = cand[s, slot]
            if f == -1:
                break
            blocker = wp.int32(0)
            if f < 0:  # a facet of the node's own neighbourhood: it can be the nearest, it never carries force
                blocker = 1
                f = -f - 2
            nd = f_nodes[f]
            xa = xref[nd[0]] + u[gid[nd[0]]]
            ap = to_s(xs - xa)
            ab = to_s(xref[nd[1]] + u[gid[nd[1]]] - xa)
            ac = to_s(xref[nd[2]] + u[gid[nd[2]]] - xa)
            vv, ww, region = closest_bary(ap, ab, ac)
            d = ap - vv * ab - ww * ac  # from the closest point to the node
            d2 = wp.dot(d, d)
            if d2 < best_d2 or (blocker == 1 and d2 == best_d2):
                best = f
                best_d2 = d2
                best_region = region
                blocked = blocker
                bv = vv
                bw = ww
                bd = d
                bn = wp.cross(ab, ac)

        dt = S(scal[1])
        ft_old = s_ft[s]
        es_old = s_es[s]
        off = s_off[s]
        status = wp.int32(0)
        depth = S(0.0)
        beside2 = S(0.0)  # how far the node lies beside the facet, squared
        if best >= 0 and blocked == 0:
            depth = wp.sqrt(best_d2)
            side = wp.dot(bd, bn)  # positive: the node is in front of the facet
            area2 = wp.length(bn)
            # behind the facet, and the closest point lies in front of the node within the cone about the normal:
            # a point beside the facet (off its edge) is not in contact with it
            # (and by more than rounding: the square of a depth of 1e-19 m is 0 in float32, and it has no direction)
            if side < S(0.0) and best_d2 > S(1.0e-34) and -side >= cone * depth * area2:
                status = 1
                if best_region > 0:
                    normal_part = side / area2
                    beside2 = best_d2 - normal_part * normal_part
                    # closest point on the rim of the surface: in contact only if the node is not beside the rim
                    if (f_flag[best] >> (best_region - 1)) & 1 != 0 and beside2 > slack2 * area2:
                        status = 0
                if status == 1 and depth > f_hpen[best]:
                    # deeper than the cut-off: no force. Released, unless it has been so since the start.
                    if s_stat[s] == 2:
                        status = 2
                    else:
                        status = 3

        force = V()
        ft_new = V()
        es_new = S(0.0)
        energy = f64(0.0)
        lost = f64(0.0)
        if status == 1:
            nd = f_nodes[best]
            nd_g = wp.vec3i(gid[nd[0]], gid[nd[1]], gid[nd[2]])
            wa = S(1.0) - bv - bw
            p = s_pair[s]
            # the stiffness is tied to the masses so that this contact adds a known fraction of the element frequency
            k = p_kfac[p] / (minv[cn] + wa * minv[nd[0]] + bv * minv[nd[1]] + bw * minv[nd[2]])
            vrel = v[g] - (wa * v[nd_g[0]] + bv * v[nd_g[1]] + bw * v[nd_g[2]])
            if s_stat[s] != 1 and dt > S(0.0):
                # New contact: a node that came in through the surface is no deeper than it moved in this step. What is
                # beyond that was not entered from the front (it came back from below the cut-off depth, or in from beside
                # an open surface): it is carried as an offset, so that a late find creates no energy.
                off = wp.max(S(0.0), depth - S(2.0) * dt * wp.length(vrel))
            if depth < off:
                off = depth  # a start penetration that is being left behind stays left behind
            de = depth - off
            nrm = -bd / depth
            fn = k * de
            force = fn * nrm
            energy = f64(S(0.5) * k * de * de)
            # Row sum of this contact's stiffness, 2 k |share|, raised by e + e^2 with e = depth / facet height: at a depth
            # near the facet size the turning of the facet and the sliding of the closest point add to it (measured, see
            # the report).
            xa = xref[nd[0]] + u[nd_g[0]]
            ab = to_s(xref[nd[1]] + u[nd_g[1]] - xa)
            ac = to_s(xref[nd[2]] + u[nd_g[2]] - xa)
            longest2 = wp.max(wp.dot(ab, ab), wp.max(wp.dot(ac, ac), wp.dot(ac - ab, ac - ab)))
            e2 = best_d2 * longest2 / wp.dot(bn, bn)
            stiff = S(2.0) * k * units_scale * (S(1.0) + wp.sqrt(e2) + e2)
            mu = p_mu[p]
            if mu > S(0.0):
                kt = p_kt[p] * k
                ft_new, es_new, lost = friction(ft_old, es_old, nrm, vrel, dt, kt, mu * fn)
                force = force + ft_new
                energy += f64(es_new)
                if beside2 > S(1.0e-4) * best_d2:
                    # pushed toward an edge or a corner at an angle: the penalty spring acts sideways too, beside the stick spring
                    stiff = stiff * (S(1.0) + p_kt[p])
                else:
                    stiff = stiff * wp.max(S(1.0), p_kt[p])
            for c in range(3):
                fi = to_fixed(force[c], inv_q)
                qa = i64(f64(wa) * f64(fi))
                qb = i64(f64(bv) * f64(fi))
                wp.atomic_add(acc, cn, c, fi)
                wp.atomic_add(acc, nd[0], c, -qa)
                wp.atomic_add(acc, nd[1], c, -qb)
                wp.atomic_add(acc, nd[2], c, qa + qb - fi)
            # row sums of the contact stiffness over the nodal mass, in whole units and rounded up
            wp.atomic_add(cunits, cn, int(stiff * minv[cn]) + 1)
            wp.atomic_add(cunits, nd[0], int(stiff * wa * minv[nd[0]]) + 1)
            wp.atomic_add(cunits, nd[1], int(stiff * bv * minv[nd[1]]) + 1)
            wp.atomic_add(cunits, nd[2], int(stiff * bw * minv[nd[2]]) + 1)
        else:
            off = S(0.0)
            lost = f64(es_old)  # what the stick spring held when the contact opened is gone
        s_ft[s] = ft_new
        s_es[s] = es_new
        s_off[s] = off
        s_en[s] = wp.vec2d(energy, s_en[s][1] + lost)
        s_pen[s] = depth
        s_stat[s] = status
        s_imp[s] = s_imp[s] + f64(0.5) * scal[1] * to_d(s_f[s] + force)
        s_f[s] = force
        s_hit[s] = best

    @wp.kernel(enable_backward=False, module=mod)
    def wall_forces(
        w_cn: wp.array(dtype=wp.int32),
        w_wall: wp.array(dtype=wp.int32),
        wall_p0: wp.array(dtype=wp.vec3d),
        wall_n: wp.array(dtype=wp.vec3d),
        wall_v: wp.array(dtype=wp.vec3d),
        wall_kfac: wp.array(dtype=S),
        wall_mu: wp.array(dtype=S),
        wall_kt: wp.array(dtype=S),
        xref: wp.array(dtype=wp.vec3d),
        gid: wp.array(dtype=wp.int32),
        minv: wp.array(dtype=S),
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
        """One node against one rigid plane: penalty force along the normal, friction against the plane's own motion."""
        e = wp.tid()
        cn = w_cn[e]
        w = w_wall[e]
        g = gid[cn]
        dt = S(scal[1])
        normal = wall_n[w]
        depth = S(-wp.dot(xref[cn] + u[g] - (wall_p0[w] + scal[0] * wall_v[w]), normal))
        ft_old = w_ft[e]
        es_old = w_es[e]
        off = w_off[e]
        force = V()
        ft_new = V()
        es_new = S(0.0)
        energy = f64(0.0)
        lost = f64(0.0)
        status = wp.int32(0)
        vw = to_s(wall_v[w])
        if depth > S(0.0):
            status = 1
            nrm = to_s(normal)
            k = wall_kfac[w] / minv[cn]
            if depth < off:
                off = depth
            de = depth - off
            fn = k * de
            force = fn * nrm
            energy = f64(S(0.5) * k * de * de)
            stiff = wall_kfac[w] * units_scale
            mu = wall_mu[w]
            if mu > S(0.0):
                kt = wall_kt[w] * k
                ft_new, es_new, lost = friction(ft_old, es_old, nrm, v[g] - vw, dt, kt, mu * fn)
                force = force + ft_new
                energy += f64(es_new)
                stiff = stiff * wp.max(S(1.0), wall_kt[w])
            for c in range(3):
                wp.atomic_add(acc, cn, c, to_fixed(force[c], inv_q))
            wp.atomic_add(cunits, cn, int(stiff) + 1)
        else:
            off = S(0.0)
            depth = S(0.0)
            lost = f64(es_old)
        # what the moving plane puts into the model: its velocity times the force it carries, by the trapezoid rule
        moved = f64(dt * wp.dot(vw, S(0.5) * (w_fprev[e] + force)))
        w_ft[e] = ft_new
        w_es[e] = es_new
        w_off[e] = off
        w_imp[e] = w_imp[e] + f64(0.5) * scal[1] * to_d(w_fprev[e] + force)
        w_fprev[e] = force
        w_en[e] = wp.vec3d(energy, w_en[e][1] + lost, w_en[e][2] + moved)
        w_pen[e] = depth
        w_stat[e] = status

    @wp.kernel(enable_backward=False, module=mod)
    def finish(
        gid: wp.array(dtype=wp.int32),
        held: wp.array(dtype=wp.int32),
        u: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=V),
        scal: wp.array(dtype=f64),
        q: f64,
        par: wp.array(dtype=S),
        ub: wp.array(dtype=wp.vec3d),
        uc: wp.array(dtype=wp.vec3d),
        acc: wp.array2d(dtype=i64),
        cunits: wp.array(dtype=wp.int32),
        force: wp.array(dtype=V),
        work: wp.array(dtype=wp.vec2d),
        stat: wp.array(dtype=wp.int32),
    ):
        """Nodal contact force from the whole-number sums, its work over the step, and the bookkeeping of the step."""
        cn = wp.tid()
        g = gid[cn]
        new = V(S(f64(acc[cn, 0]) * q), S(f64(acc[cn, 1]) * q), S(f64(acc[cn, 2]) * q))
        for c in range(3):
            acc[cn, c] = i64(0)
        old = force[g]
        vh = v[g]
        half = f64(0.5) * scal[1]
        mask = held[cn]
        free = f64(0.0)
        fixed = f64(0.0)
        for c in range(3):
            w = half * f64(vh[c]) * (f64(old[c]) + f64(new[c]))
            if (mask >> c) & 1 != 0:
                fixed += w
            else:
                free += w
        work[cn] = work[cn] + wp.vec2d(free, fixed)
        force[g] = new
        units = cunits[cn]
        if units != 0:
            cunits[cn] = 0
            if units > stat[0]:  # read first: the stored value only rises, so most threads skip the atomic
                wp.atomic_max(stat, 0, units)
        # The candidate lists hold while no node has moved more than half their reach since they were built. Look
        # one step ahead (a node does not double its speed in a step): if this node would pass that, the lists are
        # rebuilt at the start of the next step.
        ahead = wp.length(to_s(u[g] - ub[cn])) + S(2.0) * S(scal[1]) * wp.length(vh)
        if ahead * ahead > par[2] and stat[5] == 0:
            stat[5] = 1  # every thread that writes writes the same
        gone = to_s(u[g] - uc[cn])
        if wp.dot(gone, gone) > par[4]:
            wp.atomic_add(stat, 2, 1)  # further than the boxes of the search tree were grown for this chunk

    @wp.kernel(enable_backward=False, module=mod)
    def fold(scal: wp.array(dtype=f64), stat: wp.array(dtype=wp.int32), floor_units: int, unit_omega2: f64, inv_factor2: f64,
             b1: f64, beta: f64):
        """Put the contact frequency of this step into the solver's stable-step bound: 2 / sqrt(omega_e^2 + Omega^2).

        With stiffness damping ``beta`` of the elements (``b1``: their linear bulk viscosity) the factor between
        ``2 / omega`` and the step depends on ``omega``. The bound of the elements is taken back to their ``2 / omega``,
        the contact frequency added, and the factor of the sum applied: the contact stiffness is then counted as damped
        like that of the elements, which errs to the short side."""
        units = wp.max(stat[0], floor_units)
        bound = scal[2]
        if beta > f64(0.0):
            free = bound * (b1 + wp.sqrt(f64(1.0) + b1 * b1 + f64(2.0) * beta / bound))
            both = f64(1.0) / wp.sqrt(f64(1.0) / (free * free) + f64(0.25) * f64(units) * unit_omega2)
            xi = b1 + beta / both
            scal[2] = both / (wp.sqrt(f64(1.0) + xi * xi) + xi)
        else:
            scal[2] = f64(1.0) / wp.sqrt(f64(1.0) / (bound * bound) + f64(0.25) * f64(units) * unit_omega2 * inv_factor2)
        stat[1] = wp.max(stat[1], stat[0])
        stat[0] = 0
        # hand "the lists are stale" to the kernels at the start of the next step
        stat[6] = stat[5]
        stat[7] = stat[7] + stat[5]
        stat[5] = 0

    # ------------------------------------------------------------------ per chunk
    @wp.kernel(enable_backward=False, module=mod)
    def speed_max(gid: wp.array(dtype=wp.int32), v: wp.array(dtype=V), par: wp.array(dtype=S)):
        """Largest nodal speed among the contact nodes."""
        speed = wp.length(v[gid[wp.tid()]])
        if speed > par[0]:
            wp.atomic_max(par, 0, speed)

    @wp.kernel(enable_backward=False, module=mod)
    def set_reach(
        par: wp.array(dtype=S), reach: S, speed_factor: S, duration: S, fast_factor: S, step: S, depth_min: S,
        moved: S, stat: wp.array(dtype=wp.int32),
    ):
        """The reach of the candidate lists; how far the boxes of the search tree are grown so that they hold for the
        whole chunk; and whether a node could go from in front of a facet to beyond its cut-off depth within one
        step (then a contact can be passed over). ``moved``: the share of the reach a node may use up before the lists are
        rebuilt."""
        grow = reach + speed_factor * par[0] * duration
        par[1] = reach
        par[2] = moved * moved * reach * reach
        par[3] = grow
        par[4] = S(0.25) * grow * grow
        if fast_factor * par[0] * step > depth_min:
            stat[4] = stat[4] + 1
        stat[5] = 0
        stat[6] = 0

    @wp.kernel(enable_backward=False, module=mod)
    def facet_bounds(
        f_nodes: wp.array(dtype=wp.vec3i),
        f_list: wp.array(dtype=S),
        xref: wp.array(dtype=wp.vec3d),
        gid: wp.array(dtype=wp.int32),
        u: wp.array(dtype=wp.vec3d),
        par: wp.array(dtype=S),
        lowers: wp.array(dtype=wp.vec3),
        uppers: wp.array(dtype=wp.vec3),
    ):
        """Box of each facet, grown by what the chunk can move it, the reach of the lists and the distance it is listed at (and by
        what float32 rounding can move it)."""
        f = wp.tid()
        nd = f_nodes[f]
        xa = xref[nd[0]] + u[gid[nd[0]]]
        xb = xref[nd[1]] + u[gid[nd[1]]]
        xc = xref[nd[2]] + u[gid[nd[2]]]
        lo = wp.min(xa, wp.min(xb, xc))
        hi = wp.max(xa, wp.max(xb, xc))
        size = wp.max(wp.abs(lo), wp.abs(hi))
        grow = f64(par[3] + f_list[f]) + f64(4.0e-7) * (size[0] + size[1] + size[2])
        lowers[f] = wp.vec3(wp.float32(lo[0] - grow), wp.float32(lo[1] - grow), wp.float32(lo[2] - grow))
        uppers[f] = wp.vec3(wp.float32(hi[0] + grow), wp.float32(hi[1] + grow), wp.float32(hi[2] + grow))

    def candidates_kernel(beside: bool):
        """``build_candidates``, without or with the lines for one surface against itself beside contact pairs. They are
        kernels from one text (``wp.static``): a run without that combination compiles and runs the kernel without those
        lines, in the module of the other kernels; the kernel with them is a module of its own, built only where it is used."""

        @wp.kernel(enable_backward=False, module=f"{mod}_beside" if beside else mod)
        def build_candidates(
            bvh: wp.uint64,
            s_cn: wp.array(dtype=wp.int32),
            s_target: wp.array(dtype=wp.int32),
            excl_off: wp.array(dtype=wp.int32),
            excl_node: wp.array(dtype=wp.int32),
            skip_off: wp.array(dtype=wp.int32),
            skip_part: wp.array(dtype=wp.int32),
            f_part: wp.array(dtype=wp.int32),
            f_nodes: wp.array(dtype=wp.vec3i),
            f_group: wp.array(dtype=wp.int32),
            f_list: wp.array(dtype=S),
            xref: wp.array(dtype=wp.vec3d),
            gid: wp.array(dtype=wp.int32),
            u: wp.array(dtype=wp.vec3d),
            par: wp.array(dtype=S),
            always: int,
            cand: wp.array2d(dtype=wp.int32),
            cand_d: wp.array2d(dtype=S),
            stat: wp.array(dtype=wp.int32),
        ):
            """The facets of the other side that can become the nearest to each node while the lists hold, nearest first
            (ties in a fixed order). A facet next to the node on its own surface is listed as ``-f - 2``: it can be the
            nearest, which means "nothing is in contact", but it never carries force. Only the nearest of these is listed,
            after the others: they are around every node, and between two searches a node moves little against its own
            neighbourhood. Inside a step (``always`` 0) the kernel does nothing unless the step before asked for new lists.

            The kernel made with ``beside`` leaves out, for each node, the facets of the parts on its list (``skip_part`` from
            ``skip_off`` on; ``f_part``: the part of the mesh every facet lies on): the node is on a face of a contact pair
            whose other side lies on that part, and that pair holds it there. The kernel made without does not read the three."""
            if always == 0 and stat[6] == 0:
                return
            s = wp.tid()
            cn = s_cn[s]
            xs = xref[cn] + u[gid[cn]]
            for slot in range(cand.shape[1]):
                cand[s, slot] = -1
            room = cand.shape[1] - 1  # the last place is for the node's own neighbourhood
            own = wp.int32(-1)
            own_d2 = S(1.0e30)
            count = wp.int32(0)
            dropped = wp.int32(0)
            point = wp.vec3(wp.float32(xs[0]), wp.float32(xs[1]), wp.float32(xs[2]))
            query = wp.bvh_query_aabb(bvh, point, point)
            f = wp.int32(0)
            while wp.bvh_query_next(query, f):
                if f_group[f] != s_target[s]:
                    continue
                if wp.static(beside):
                    left = wp.int32(0)
                    for i in range(skip_off[s], skip_off[s + 1]):
                        if skip_part[i] == f_part[f]:
                            left = 1
                    if left == 1:
                        continue  # a facet of the part on the other side of a pair this node is in: that pair holds it there
                nd = f_nodes[f]
                if nd[0] == cn or nd[1] == cn or nd[2] == cn:
                    continue  # a facet the node belongs to
                near_self = wp.int32(0)
                for i in range(excl_off[s], excl_off[s + 1]):
                    x = excl_node[i]
                    if nd[0] == x or nd[1] == x or nd[2] == x:
                        near_self = 1  # a facet next to the node on its own surface: a blocker
                xa = xref[nd[0]] + u[gid[nd[0]]]
                ap = to_s(xs - xa)
                ab = to_s(xref[nd[1]] + u[gid[nd[1]]] - xa)
                ac = to_s(xref[nd[2]] + u[gid[nd[2]]] - xa)
                vv, ww, region = closest_bary(ap, ab, ac)
                d = ap - vv * ab - ww * ac
                d2 = wp.dot(d, d)
                limit = par[1] + f_list[f]
                if d2 > limit * limit:
                    continue
                if near_self == 1:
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
                        continue  # no nearer than everything kept
                while pos > 0 and (cand_d[s, pos - 1] > d2 or (cand_d[s, pos - 1] == d2 and cand[s, pos - 1] > f)):
                    cand[s, pos] = cand[s, pos - 1]
                    cand_d[s, pos] = cand_d[s, pos - 1]
                    pos -= 1
                cand[s, pos] = f
                cand_d[s, pos] = d2
            if count > 0:
                # While the lists hold, a node and a facet close in on each other by at most the reach, so a facet that is
                # now further than the nearest one by more than twice the reach cannot become the nearest: leave it out.
                keep = wp.sqrt(wp.min(cand_d[s, 0], own_d2)) + S(2.0) * par[1]
                keep2 = keep * keep
                real = wp.int32(0)
                for slot in range(count):
                    if cand_d[s, slot] > keep2:
                        cand[s, slot] = -1
                    else:
                        real += 1
                if dropped > 0 and cand_d[s, room - 1] <= keep2:
                    wp.atomic_add(stat, 3, 1)  # the list was too short to hold every facet that could become the nearest
                if real > 0 and own >= 0 and own_d2 <= keep2:
                    cand[s, real] = -own - 2

        return build_candidates

    candidate_kernels = {beside: candidates_kernel(beside) for beside in (False, True)}
    build_candidates = candidate_kernels[False]

    @wp.kernel(enable_backward=False, module=mod)
    def snapshot(gid: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.vec3d), always: int, stat: wp.array(dtype=wp.int32), ub: wp.array(dtype=wp.vec3d)):
        """Where each contact node was when the lists were built (inside a step: only if they were rebuilt)."""
        if always == 0 and stat[6] == 0:
            return
        cn = wp.tid()
        ub[cn] = u[gid[cn]]

    # ------------------------------------------------------------------ once, at the start
    @wp.kernel(enable_backward=False, module=mod)
    def inside_tets(
        bvh: wp.uint64,
        point: wp.array(dtype=wp.vec3d),
        node: wp.array(dtype=wp.int32),
        node_body: wp.array(dtype=wp.int32),
        corner: wp.array2d(dtype=wp.vec3d),
        tets: wp.array2d(dtype=wp.int32),
        tet_body: wp.array(dtype=wp.int32),
        margin: f64,
        body: wp.array(dtype=wp.int32),
    ):
        """The body whose straight-edged tetrahedra hold a point (0: none), other than the body of the point itself."""
        i = wp.tid()
        x = point[i]
        query = wp.bvh_query_aabb(bvh, wp.vec3(x), wp.vec3(x))
        e = wp.int32(0)
        found = wp.int32(0)
        while wp.bvh_query_next(query, e):
            if tet_body[e] == node_body[i] or tets[e, 0] == node[i] or tets[e, 1] == node[i] or tets[e, 2] == node[i] or tets[e, 3] == node[i]:
                continue
            a = corner[e, 1] - corner[e, 0]
            b = corner[e, 2] - corner[e, 0]
            c = corner[e, 3] - corner[e, 0]
            p = x - corner[e, 0]
            det = wp.dot(a, wp.cross(b, c))
            s1 = wp.dot(p, wp.cross(b, c)) / det
            s2 = wp.dot(a, wp.cross(p, c)) / det
            s3 = wp.dot(a, wp.cross(b, p)) / det
            low = wp.min(wp.min(s1, s2), wp.min(s3, f64(1.0) - s1 - s2 - s3))
            if low > margin and (found == 0 or tet_body[e] < found):
                found = tet_body[e]
        body[i] = found

    @wp.kernel(enable_backward=False, module=mod)
    def surface_distance(
        mesh: wp.uint64, point: wp.array(dtype=wp.vec3), farthest: wp.float32, distance: wp.array(dtype=wp.float32), facet: wp.array(dtype=wp.int32),
    ):
        """Distance of a point to the nearest facet of a surface, and that facet."""
        i = wp.tid()
        hit = wp.mesh_query_point_no_sign(mesh, point[i], farthest)
        facet[i] = -1
        if hit.result:
            distance[i] = wp.length(point[i] - wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v))
            facet[i] = hit.face

    # ------------------------------------------------------------------ at record times
    @wp.kernel(enable_backward=False, module=mod)
    def pair_report(
        s_stat: wp.array(dtype=wp.int32),
        s_pen: wp.array(dtype=S),
        s_f: wp.array(dtype=V),
        s_pair: wp.array(dtype=wp.int32),
        s_sign: wp.array(dtype=wp.int32),
        inv_q: f64,
        rep_i: wp.array(dtype=wp.int32),
        rep_pen: wp.array(dtype=S),
        rep_force: wp.array2d(dtype=i64),
    ):
        """Counts, largest penetration and the force between the two sides of each pair."""
        s = wp.tid()
        status = s_stat[s]
        if status == 1:
            wp.atomic_add(rep_i, 0, 1)
            wp.atomic_max(rep_pen, 0, s_pen[s])
            sign = i64(s_sign[s])
            for c in range(3):
                wp.atomic_add(rep_force, s_pair[s], c, sign * to_fixed(s_f[s][c], inv_q))
        elif status == 3:
            wp.atomic_add(rep_i, 1, 1)

    @wp.kernel(enable_backward=False, module=mod)
    def impulse_max(imp: wp.array(dtype=wp.vec3d), rep_imp_max: wp.array(dtype=f64)):
        """The largest impulse component of one contact since t = 0: the unit of the sums below follows from it."""
        a = wp.abs(imp[wp.tid()])
        top = wp.max(a[0], wp.max(a[1], a[2]))
        if top > rep_imp_max[0]:
            wp.atomic_max(rep_imp_max, 0, top)

    @wp.kernel(enable_backward=False, module=mod)
    def impulse_sum(
        imp: wp.array(dtype=wp.vec3d), row: wp.array(dtype=wp.int32), sign: wp.array(dtype=wp.int32), row0: int, units: f64,
        rep_imp_max: wp.array(dtype=f64), rep_imp: wp.array2d(dtype=i64),
    ):
        """The impulses of the contacts of each pair or wall, summed in whole parts (1 / units) of the largest one."""
        top = rep_imp_max[0]
        if top > f64(0.0):
            i = wp.tid()
            for c in range(3):
                part = i64(imp[i][c] / top * units)
                if sign[i] < 0:
                    part = -part
                wp.atomic_add(rep_imp, row0 + row[i], c, part)

    @wp.kernel(enable_backward=False, module=mod)
    def wall_report(
        w_stat: wp.array(dtype=wp.int32),
        w_pen: wp.array(dtype=S),
        w_fprev: wp.array(dtype=V),
        w_wall: wp.array(dtype=wp.int32),
        inv_q: f64,
        row0: int,
        rep_i: wp.array(dtype=wp.int32),
        rep_pen: wp.array(dtype=S),
        rep_force: wp.array2d(dtype=i64),
    ):
        """Counts, largest penetration and the force of each wall on the model."""
        e = wp.tid()
        if w_stat[e] == 1:
            wp.atomic_add(rep_i, 0, 1)
            wp.atomic_max(rep_pen, 0, w_pen[e])
            for c in range(3):
                wp.atomic_add(rep_force, row0 + w_wall[e], c, to_fixed(w_fprev[e][c], inv_q))

    return SimpleNamespace(
        S=S, V=V,
        to_s=to_s, to_d=to_d, closest_bary=closest_bary, to_fixed=to_fixed, friction=friction,
        pair_forces=pair_forces, wall_forces=wall_forces, finish=finish, fold=fold,
        speed_max=speed_max, set_reach=set_reach, facet_bounds=facet_bounds, build_candidates=build_candidates,
        candidate_kernels=candidate_kernels,
        snapshot=snapshot, pair_report=pair_report, wall_report=wall_report, impulse_max=impulse_max, impulse_sum=impulse_sum,
        inside_tets=inside_tets, surface_distance=surface_distance,
    )
