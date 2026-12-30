"""Warp kernels of the explicit core, built once per working precision.

One time step is four launches: ``begin_step`` (bookkeeping), ``kick_drift`` (half velocity update,
boundary conditions, displacement update), ``element_forces`` (stress update and element nodal
forces) and ``gather_update`` (nodal assembly, acceleration, second half velocity update, energy).
Nodal assembly is a gather over a fixed node-to-element list, so a rerun is bit-identical.
A run with loads that follow the deformed shape has more, in front of ``gather_update``. For pressures:
``pressure_faces`` (the forces of every loaded triangle on its deformed shape) and ``pressure_gather`` (their sum at
the nodes, again a gather over a fixed list). For every moment that keeps its direction: ``moment_rows``,
``moment_blocks``, ``moment_solve`` and ``moment_forces``; the sums a moment needs over its faces are taken block by
block and the blocks added in one thread, both in a fixed order, so these too repeat bit for bit.

Kinematics are total Lagrangian: gradients are taken with respect to the reference configuration
and strains come from the displacement gradient ``H`` (not from ``F - I``), so float32 keeps its
relative accuracy at small strain. Thermal strain is a given linear expansion ``x`` of every integration point: the
linear model takes it off its strain, the finite-strain models see ``F / (1 + x)`` (``element_forces_heat``, the element
kernel of a run that has it; ``element_forces`` is the same text compiled without those lines). Displacements are always stored in float64 and each element works with
displacements relative to its first node, so in float32 a long rigid flight does not eat the strain
digits (measured: without this a translating block gained 3 % energy in 66 000 steps). Stresses are Kirchhoff stresses ``tau = J sigma``; the nodal
force of node ``a`` is ``sum_q w_q tau_q F_q^{-T} grad_X N_a``.
"""

# No "from __future__ import annotations" here: Warp reads the kernel argument annotations as objects,
# and kernels defined inside a function need them evaluated (measured on Python 3.14 with Warp 1.20.1).
from types import SimpleNamespace

from fea.core.gpu import build_once, warp

#: Material model ids used inside the kernels.
MODEL_IDS = {"linear": 0, "neo_hookean": 1, "svk": 2, "j2": 3}

#: Slots of the small float64 control array shared by the kernels.
SCAL_TIME, SCAL_DT, SCAL_DT_LAST, SCAL_DT_CHUNK = 0, 1, 2, 3

#: "No bound yet" value for the time-step slots.
DT_UNSET = 1.0e300


@build_once
def kernels(dtype: str) -> SimpleNamespace:
    """The kernels and vector types for ``dtype`` (``"float32"`` or ``"float64"``)."""
    # cpu_only: defining kernels touches no card, and Warp's CPU device must work when GPU use is switched off.
    # The caller has already asked ``fea.core.gpu`` for the device it runs on.
    wp = warp(cpu_only=True)
    mod = f"fea_explicit_{dtype}"
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)
    V4 = wp.types.vector(4, S)
    V6 = wp.types.vector(6, S)
    M = wp.types.matrix((3, 3), S)
    M103 = wp.types.matrix((10, 3), S)
    M63 = wp.types.matrix((6, 3), S)
    E6 = wp.types.vector(6, wp.float64)
    f64 = wp.float64

    # ------------------------------------------------------------------ small helpers
    @wp.func
    def log1p_s(x: S):
        """log(1 + x) without cancellation for small x."""
        y = wp.log(S(1.0) + x)
        if wp.abs(x) < S(0.02):
            y = x * (S(1.0) - x * (S(0.5) - x * (S(1.0) / S(3.0) - x * (S(0.25) - x / S(5.0)))))
        return y

    @wp.func
    def pow_m23_m1(x: S):
        """(1 + x)^(-2/3) - 1 without cancellation for small x."""
        y = wp.pow(S(1.0) + x, S(-2.0) / S(3.0)) - S(1.0)
        if wp.abs(x) < S(0.02):
            y = x * (S(-2.0) / S(3.0) + x * (S(5.0) / S(9.0) + x * (S(-40.0) / S(81.0) + x * S(110.0) / S(243.0))))
        return y

    @wp.func
    def jminus1(h: M):
        """det(I + h) - 1 from the invariants of h."""
        i2 = (
            h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0] + h[0, 0] * h[2, 2] - h[0, 2] * h[2, 0]
            + h[1, 1] * h[2, 2] - h[1, 2] * h[2, 1]
        )
        return wp.trace(h) + i2 + wp.determinant(h)

    @wp.func
    def largest_eigenvalue(a: M):
        """Largest eigenvalue of a symmetric 3 x 3 matrix (the trigonometric closed form)."""
        q = wp.trace(a) / S(3.0)
        d0 = a[0, 0] - q
        d1 = a[1, 1] - q
        d2 = a[2, 2] - q
        p2 = d0 * d0 + d1 * d1 + d2 * d2 + S(2.0) * (a[0, 1] * a[0, 1] + a[0, 2] * a[0, 2] + a[1, 2] * a[1, 2])
        p = wp.sqrt(p2 / S(6.0))
        top = q
        if p > S(1.0e-7) * wp.abs(q):  # else the matrix is a multiple of the identity
            b = (a - q * wp.identity(3, S)) / p
            r = wp.clamp(wp.determinant(b) / S(2.0), S(-1.0), S(1.0))
            top = q + S(2.0) * p * wp.cos(wp.acos(r) / S(3.0))
        return top

    @wp.func
    def norm_inf(m: M):
        """Largest absolute row sum: an upper bound on the spectral norm of a symmetric matrix."""
        r0 = wp.abs(m[0, 0]) + wp.abs(m[0, 1]) + wp.abs(m[0, 2])
        r1 = wp.abs(m[1, 0]) + wp.abs(m[1, 1]) + wp.abs(m[1, 2])
        r2 = wp.abs(m[2, 0]) + wp.abs(m[2, 1]) + wp.abs(m[2, 2])
        return wp.max(r0, wp.max(r1, r2))

    @wp.func
    def sym6(m: M):
        """Symmetric matrix to (xx, yy, zz, xy, yz, zx)."""
        return V6(m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[1, 2], m[0, 2])

    @wp.func
    def mat6(v: V6):
        return M(v[0], v[3], v[5], v[3], v[1], v[4], v[5], v[4], v[2])

    @wp.func
    def radial_return(
        q_trial: S, mu3: S, alpha: S, k0: int, k1: int, hard_eps: wp.array(dtype=S), hard_sig: wp.array(dtype=S)
    ):
        """Plastic strain increment for a piecewise-linear hardening curve. Returns (d_alpha, yield after, yield before).

        Solves ``q_trial - mu3 * d = sigma_y(alpha + d)`` exactly, walking along the curve segments.
        Past the last point of the curve the yield stress stays constant.
        """
        i = k0
        while i + 1 < k1 and hard_eps[i + 1] <= alpha:
            i += 1
        slope = S(0.0)
        sy = hard_sig[k1 - 1]
        if i + 1 < k1:
            slope = (hard_sig[i + 1] - hard_sig[i]) / (hard_eps[i + 1] - hard_eps[i])
            sy = hard_sig[i] + slope * (alpha - hard_eps[i])
        d = S(0.0)
        sy_new = sy
        if q_trial > sy:
            d = (q_trial - sy) / (mu3 + slope)
            while i + 1 < k1 and alpha + d > hard_eps[i + 1]:
                i += 1
                slope = S(0.0)
                if i + 1 < k1:
                    slope = (hard_sig[i + 1] - hard_sig[i]) / (hard_eps[i + 1] - hard_eps[i])
                d = (q_trial - hard_sig[i] - slope * (alpha - hard_eps[i])) / (mu3 + slope)
            sy_new = q_trial - mu3 * d
        return d, sy_new, sy

    @wp.func
    def hyperelastic(md: int, la: S, mm: S, h: M):
        """Kirchhoff stress, J - 1 and the wave modulus of the elastic models from the displacement gradient."""
        eye = wp.identity(3, S)
        ht = wp.transpose(h)
        tau = M()
        jm1 = S(0.0)
        wave = la + S(2.0) * mm
        if md == 0:  # linear, small strain
            tau = la * wp.trace(h) * eye + mm * (h + ht)
        elif md == 1:  # compressible neo-Hookean: W = mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2
            jm1 = jminus1(h)
            lnj = log1p_s(jm1)
            tau = mm * (h + ht + h * ht) + la * lnj * eye
            wave = wp.max(la + S(2.0) * mm - S(2.0) * la * lnj, mm) + norm_inf(tau)
        else:  # St. Venant-Kirchhoff: S = lambda tr(E) I + 2 mu E
            jm1 = jminus1(h)
            e = S(0.5) * (h + ht + ht * h)
            f = eye + h
            tau = f * (la * wp.trace(e) * eye + S(2.0) * mm * e) * wp.transpose(f)
            nb = norm_inf(f * wp.transpose(f))
            wave = (la + S(2.0) * mm) * nb * nb + norm_inf(tau)
        return tau, jm1, wave

    @wp.func
    def log1p_d(x: f64):
        y = wp.log(f64(1.0) + x)
        if wp.abs(x) < f64(1.0e-4):
            y = x * (f64(1.0) - x * (f64(0.5) - x * (f64(1.0) / f64(3.0) - x * f64(0.25))))
        return y

    @wp.func
    def to_d(h: M):
        return wp.mat33d(
            f64(h[0, 0]), f64(h[0, 1]), f64(h[0, 2]), f64(h[1, 0]), f64(h[1, 1]), f64(h[1, 2]), f64(h[2, 0]), f64(h[2, 1]), f64(h[2, 2])
        )

    @wp.func
    def energy_d(md: int, la: f64, mm: f64, hd: wp.mat33d, ebd: wp.mat33d, x: f64):
        """Stored energy per reference volume, in float64, from the energy function of the material: at the displacement
        gradient ``hd``, the stored ``bbar_e - I`` of the plastic model ``ebd`` and the linear thermal expansion ``x``.
        The finite-strain models are taken at the mechanical deformation ``F / (1 + x)`` and times the volume the
        expansion gives the material. With ``x = 0`` it is the energy function at ``hd``, bit for bit."""
        half = f64(0.5)
        eye = wp.identity(3, f64)
        psi = f64(0.0)
        if md == 0:
            eps = half * (hd + wp.transpose(hd)) - x * eye
            psi = half * la * wp.trace(eps) * wp.trace(eps) + mm * wp.ddot(eps, eps)
        else:
            hm = (hd - x * eye) / (f64(1.0) + x)
            ht = wp.transpose(hm)
            if md == 2:
                eg = half * (hm + ht + ht * hm)
                psi = half * la * wp.trace(eg) * wp.trace(eg) + mm * wp.ddot(eg, eg)
            else:
                i2 = (
                    hm[0, 0] * hm[1, 1] - hm[0, 1] * hm[1, 0] + hm[0, 0] * hm[2, 2] - hm[0, 2] * hm[2, 0]
                    + hm[1, 1] * hm[2, 2] - hm[1, 2] * hm[2, 1]
                )
                jm1 = wp.trace(hm) + i2 + wp.determinant(hm)
                lnj = log1p_d(jm1)
                if md == 1:
                    psi = mm * (wp.trace(hm) + half * wp.ddot(hm, hm) - lnj) + half * la * lnj * lnj
                else:
                    ed = ebd - (wp.trace(ebd) / f64(3.0)) * eye
                    kap = la + f64(2.0) * mm / f64(3.0)
                    psi = half * kap * (jm1 + half * jm1 * jm1 - lnj) + half * mm * (half * wp.ddot(ed, ed) - wp.determinant(ed))
            psi = psi * (f64(1.0) + x) * (f64(1.0) + x) * (f64(1.0) + x)
        return psi

    @wp.func
    def mechanical(h: M, x: S):
        """Displacement gradient of F / (1 + x): the part of the deformation the material sees when heat alone would
        stretch every line by 1 + x. With x = 0 it is h, bit for bit."""
        r = S(1.0) / (S(1.0) + x)
        return r * h - (x * r) * wp.identity(3, S)

    @wp.func
    def volume_energy(kap: S, jm1: S):
        """Energy per volume of the volume change of the plastic model: kappa / 2 ((J^2 - 1) / 2 - ln J)."""
        return S(0.5) * kap * (jm1 + S(0.5) * jm1 * jm1 - log1p_s(jm1))

    @wp.func
    def stored_energy(md: int, la: S, mm: S, h: M):
        """Energy per volume of the elastic finite-strain models, in the working precision. It is used for the energy that
        heating puts into the material only, where it is the smaller term by the size of the strain."""
        ht = wp.transpose(h)
        psi = S(0.0)
        if md == 2:
            e = S(0.5) * (h + ht + ht * h)
            psi = S(0.5) * la * wp.trace(e) * wp.trace(e) + mm * wp.ddot(e, e)
        else:
            lnj = log1p_s(jminus1(h))
            psi = mm * (wp.trace(h) + S(0.5) * wp.ddot(h, h) - lnj) + S(0.5) * la * lnj * lnj
        return psi

    @wp.func
    def relative(u: wp.array(dtype=wp.vec3d), n: int, origin: wp.vec3d):
        """Displacement of node n relative to ``origin``, in the working precision."""
        d = u[n] - origin
        return V(S(d[0]), S(d[1]), S(d[2]))

    # ------------------------------------------------------------------ step kernels
    @wp.kernel(enable_backward=False, module=mod)
    def begin_step(scal: wp.array(dtype=f64), cnt: wp.array(dtype=wp.int32)):
        """Fold the last time-step bound into the chunk minimum, advance the step counter and the clock."""
        scal[3] = wp.min(scal[3], scal[2])
        scal[2] = f64(1.0e300)
        cnt[0] = cnt[0] + 1
        scal[0] = scal[0] + scal[1]

    @wp.kernel(enable_backward=False, module=mod)
    def kick_drift(
        u: wp.array(dtype=wp.vec3d),
        vel: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=V),
        acc: wp.array(dtype=V),
        bc_mask: wp.array(dtype=wp.int32),
        bc_amp: wp.array(dtype=wp.vec3i),
        bc_scale: wp.array(dtype=wp.vec3d),
        amp_bc: wp.array2d(dtype=f64),
        scal: wp.array(dtype=f64),
        cnt: wp.array(dtype=wp.int32),
        damping: S,
    ):
        """v(n+1/2) = v(n) + dt/2 a(n); impose fixed and prescribed dofs; u(n+1) = u(n) + dt v(n+1/2).

        ``vel`` is the velocity in float64 and ``v`` its copy in the working precision, which every other kernel reads.
        The sum has to be float64: in free fall one step adds g dt, about 1e-7 of the speed, and float32 rounds that to
        nothing or to twice its size (measured on a falling block: 0 to 1.5 times the gravity asked for).
        """
        i = wp.tid()
        dtd = scal[1]
        half = f64(0.5) * dtd
        j = cnt[0]
        ai = acc[i]
        vh = vel[i] * (f64(1.0) - half * f64(damping)) + half * wp.vec3d(f64(ai[0]), f64(ai[1]), f64(ai[2]))
        ui = u[i]
        mask = bc_mask[i]
        for c in range(3):
            if (mask >> c) & 1 != 0:
                k = bc_amp[i][c]
                target = f64(0.0)
                if k >= 0:
                    target = bc_scale[i][c] * amp_bc[j, k]
                vh[c] = (target - ui[c]) / dtd
                ui[c] = target
            else:
                ui[c] = ui[c] + dtd * vh[c]
        vel[i] = vh
        v[i] = V(S(vh[0]), S(vh[1]), S(vh[2]))
        u[i] = ui

    def element_kernel(heat: bool, damp: bool, peak: bool, wide: bool = False):
        """The element kernel, without or with thermal strain, without or with stiffness damping, and without or with
        the highest stress of every element. They are kernels from one text: where ``heat`` is false the lines for
        thermal strain are left out when the kernel is compiled, so a run without heat pays nothing for them (as one
        kernel with a test at run time it lost a fifth of its speed on the finite-strain models); the same holds for
        ``damp`` and the lines for stiffness damping, and for ``peak`` and the lines that keep the highest von Mises
        stress an element has seen (2 to 7 % of the speed, see ``extras``: ``explicit_peak_stress``; measured as 2.4 to
        6.6 % on 96,000 elements on one RTX A6000, linear and neo-Hookean material, single and double precision).

        Each of them is a module of its own, so that only the one a run uses is compiled: as kernels of the one module
        of the other kernels, all eight were built at the first run on a machine, used or not.

        ``wide`` makes the kernel of a step of the material law with no time in it (``internal_forces`` with the plastic
        model), which single precision needs. The kernels of the time loop read the velocity at the nodes in the working
        precision and take its differences inside the element, which costs the small steps of a run nothing. In a step
        with no time in it the velocity is the change of displacement of the whole step, and that may be a far turn
        of the body: its differences inside an element are then a small share of it, the smaller the more elements the
        body has across. The kernel made with ``wide`` reads it in double precision and takes the differences there, as
        every kernel does with the displacement. Measured in single precision on a yielded steel bar of 1600 elements
        along, turned by 137 degrees in one step: forces wrong by 6.1 % of their largest and stress by 4.1 % read in
        single precision (less its mean over the bar), by 0.02 % and 0.04 % read in double."""

        vel_type = wp.vec3d if wide else V  # the velocity array the kernel takes

        @wp.kernel(enable_backward=False, module=f"{mod}_element_{int(heat)}{int(damp)}{int(peak)}" + ("_wide" if wide else ""))
        def element_forces(
            conn: wp.array2d(dtype=wp.int32),
            mat: wp.array(dtype=wp.int32),
            model: wp.array(dtype=wp.int32),
            lam: wp.array(dtype=S),
            mu: wp.array(dtype=S),
            hard_off: wp.array(dtype=wp.int32),
            hard_eps: wp.array(dtype=S),
            hard_sig: wp.array(dtype=S),
            dnref: wp.array2d(dtype=V),
            jit: wp.array2d(dtype=M),
            wdet: wp.array(dtype=V4),
            gm: wp.array2d(dtype=V6),
            u: wp.array(dtype=wp.vec3d),
            v: wp.array(dtype=vel_type),
            scal: wp.array(dtype=f64),
            b1: S,
            b2: S,
            ebar: wp.array2d(dtype=V6),
            alpha: wp.array2d(dtype=S),
            dt_elem: wp.array(dtype=S),
            floc: wp.array2d(dtype=V),
            e_plast: wp.array(dtype=f64),
            e_visc: wp.array(dtype=f64),
            qv_ip: wp.array2d(dtype=S),
            cnt: wp.array(dtype=wp.int32),
            amp_therm: wp.array2d(dtype=S),
            therm: wp.array2d(dtype=V4),
            n_therm: int,
            x_ip: wp.array2d(dtype=S),
            g_ip: wp.array2d(dtype=S),
            e_heat: wp.array(dtype=f64),
            beta: S,
            sd_ip: wp.array2d(dtype=V6),
            e_damp: wp.array(dtype=f64),
            vm_peak: wp.array(dtype=S),
        ):
            """Stress update at the four integration points, element nodal forces and the element's stable step.

            Stiffness damping (the kernels made with ``damp``; ``beta`` in seconds): the stress ``beta C : d`` of the
            initial elastic moduli ``C`` on the rate of deformation ``d`` that the material sees, added to the stress
            of the material. For the linear model ``d`` is the rate of its strain, so the nodal forces are
            ``beta K v`` with the stiffness matrix ``K``. For the finite-strain models ``d`` is the symmetric part of
            the spatial velocity gradient and the stress a Kirchhoff stress: a rigid turn has no rate and is not damped.
            The rate is that of the half step before (the velocity the central differences have), which is what
            shortens the stable step by ``sqrt(1 + xi^2) - xi`` with ``xi = beta / (the element's step)`` on top of the
            bulk viscosity. ``sd_ip`` keeps the damping stress for its work by the trapezoid rule, ``e_damp`` adds it up.

            Thermal strain (the kernel made with ``heat``; the other one has none of this in it, and its arguments for it
            are not read): the linear expansion ``x`` of a point is the
            sum of ``therm[k, e][q]`` times the amplitude of history k at this step. The linear model takes ``x`` off the
            strain. The finite-strain models see ``F / (1 + x)`` and their Kirchhoff stress is scaled by ``(1 + x)^3``, the
            definition of ``fea.nonlinear``: the Cauchy stress is that of the material at the mechanical deformation.
            ``x_ip`` keeps ``x`` for the energy and stress kernels, and ``e_heat`` adds up what the change of ``x`` puts into
            the stored energy at a fixed shape, ``d psi / d x`` (kept in ``g_ip``) times the change, by the trapezoid rule
            (and the work of the viscous pressure on the expansion, which answers the volume rate the material sees):
            with it the leapfrog energy of a linear model at a fixed step stays constant to round-off, as it does without
            heat. At the evaluation of the start (no step yet, so no motion goes with the change) it is the difference of
            the energy function itself, so a temperature that is there from the start costs the balance nothing.
            """
            e = wp.tid()
            m = mat[e]
            md = model[m]
            la = lam[m]
            mm = mu[m]
            dt = S(scal[1])
            dte = dt_elem[e]
            eye = wp.identity(3, S)
            ue = M103()
            ve = M103()
            fe = M103()
            n0 = conn[e, 0]
            u0 = u[n0]
            v0 = v[n0]
            for a in range(10):
                n = conn[e, a]
                ue[a] = relative(u, n, u0)  # a rigid shift of the element changes no gradient
                if wp.static(wide):
                    ve[a] = relative(v, n, v0)  # the change of a whole step: its differences are taken in double precision
                else:
                    ve[a] = v[n] - v0
            w4 = wdet[e]
            moment = M()  # sum of w * wave * grad N_a (x) grad N_a / m_a, scaled: its largest eigenvalue bounds the frequency
            fwd = eye  # F^-1 at the integration point (the identity for the linear model)
            ev_min = S(0.0)
            d_plast = f64(0.0)
            d_visc = f64(0.0)
            d_heat = f64(0.0)
            d_damp = f64(0.0)
            vm_num = S(0.0)  # the highest von Mises stress of the four points, squared, as a fraction: no division at a point
            vm_den = S(1.0)
            for q in range(4):
                jt = jit[e, q]
                w = w4[q]
                gq = M103()
                h = M()
                hdot = M()
                for a in range(10):
                    g = jt * dnref[q, a]
                    gq[a] = g
                    h += wp.outer(ue[a], g)
                    hdot += wp.outer(ve[a], g)
                x = S(0.0)  # linear thermal expansion of this point at this step
                x3 = S(0.0)  # (1 + x)^3 - 1: the volume it adds
                xo = S(0.0)  # the expansion of the step before
                psi = S(0.0)  # stored energy per volume of the mechanical deformation
                if wp.static(heat):
                    for kth in range(n_therm):
                        x += amp_therm[cnt[0], kth] * therm[kth, e][q]
                    x3 = x * (S(3.0) + x * (S(3.0) + x))
                    xo = x_ip[e, q]
                tau = M()
                wave = la + S(2.0) * mm
                evr = wp.trace(hdot)
                finv_t = eye
                if md == 0:
                    tau, jm1, wave = hyperelastic(md, la, mm, h)
                    if wp.static(heat):
                        tau = tau - ((S(3.0) * la + S(2.0) * mm) * x) * eye
                else:
                    f = eye + h
                    finv = wp.inverse(f)
                    fwd = finv
                    finv_t = wp.transpose(finv)
                    evr = wp.trace(hdot * finv)
                    if md == 3:
                        # J2 flow with isotropic hardening, multiplicative split, radial return on the
                        # Kirchhoff stress (Simo 1988). State: ebar = bbar_e - I and the plastic strain.
                        dh = dt * hdot
                        hrel = dh * wp.inverse(f - dh)  # f_rel - I, with f_rel = F(n+1) F(n)^-1
                        c = pow_m23_m1(jminus1(hrel))
                        frel = eye + hrel
                        et = c * eye + (S(1.0) + c) * (
                            hrel + wp.transpose(hrel) + hrel * wp.transpose(hrel)
                            + frel * mat6(ebar[e, q]) * wp.transpose(frel)
                        )
                        tre = wp.trace(et) / S(3.0)
                        st = mm * (et - tre * eye)
                        qtr = wp.sqrt(S(1.5) * wp.ddot(st, st))
                        mub = mm * (S(1.0) + tre)
                        al = alpha[e, q]
                        dal, sy_new, sy_old = radial_return(qtr, S(3.0) * mub, al, hard_off[m], hard_off[m + 1], hard_eps, hard_sig)
                        if dal > S(0.0):
                            st = st * (sy_new / qtr)
                            alpha[e, q] = al + dal
                            lost = w * S(0.5) * (sy_old + sy_new) * dal
                            if wp.static(heat):
                                lost = (S(1.0) + x3) * lost  # per volume of the material, which the expansion has grown
                            d_plast += f64(lost)
                        # store bbar_e - I with det(bbar_e) = 1: trace/3 - 1 = |e|^2 / 6 - det(e) / 3 to third order in e.
                        # (Keeping the trial trace, as in the 1988 algorithm, lets the stored energy grow with plastic flow.)
                        ed = st / mm
                        ebar[e, q] = sym6(ed + (wp.ddot(ed, ed) / S(6.0) - wp.determinant(ed) / S(3.0)) * eye)
                        jm1 = jminus1(h)
                        if wp.static(heat):
                            # the flow above sees the shape change only, which an expansion alike in all directions leaves
                            # alone; the volume change is that of the mechanical deformation
                            jm1 = (jm1 - x3) / (S(1.0) + x3)
                        kap = la + S(2.0) * mm / S(3.0)
                        tau = S(0.5) * kap * jm1 * (jm1 + S(2.0)) * eye + st
                        jj = S(1.0) + jm1
                        wave = kap * wp.max(S(1.0), jj * jj) + S(4.0) * mub / S(3.0) + norm_inf(tau)
                        if wp.static(heat):
                            psi = volume_energy(kap, jm1) + S(0.5) * mm * (S(0.5) * wp.ddot(ed, ed) - wp.determinant(ed))
                    else:
                        hm = h
                        if wp.static(heat):
                            hm = mechanical(h, x)
                        tau, jm1, wave = hyperelastic(md, la, mm, hm)
                        if wp.static(heat):
                            psi = stored_energy(md, la, mm, hm)
                if wp.static(peak):
                    # the von Mises stress of the material (the Cauchy stress the results give: Kirchhoff over the volume
                    # ratio), squared, from the components ``sym6`` keeps; the highest of the four points goes to the
                    # element's peak
                    sa = tau[0, 0] - tau[1, 1]
                    sb = tau[1, 1] - tau[2, 2]
                    sc = tau[2, 2] - tau[0, 0]
                    vm2 = S(0.5) * (sa * sa + sb * sb + sc * sc) + S(3.0) * (tau[0, 1] * tau[0, 1] + tau[1, 2] * tau[1, 2] + tau[0, 2] * tau[0, 2])
                    vol2 = (S(1.0) + jm1) * (S(1.0) + jm1)
                    if vm2 * vm_den > vm_num * vol2:
                        vm_num = vm2
                        vm_den = vol2
                evm = evr  # the volume rate the material sees
                if wp.static(heat):
                    # d psi / d x at a fixed shape, per reference volume: -tr(sigma) for the linear model, and
                    # (1 + x)^2 (3 psi_m - tr(tau_m)) for psi = (1 + x)^3 psi_m(F / (1 + x))
                    gx = -wp.trace(tau)
                    if md != 0:
                        gx = (S(1.0) + x) * (S(1.0) + x) * (S(3.0) * psi - wp.trace(tau))
                        tau = (S(1.0) + x3) * tau
                        wave = (S(1.0) + x3) * wave  # the stiffness per reference volume grows with the stress
                    dx = x - xo
                    if dt > S(0.0):
                        d_heat += f64(w * S(0.5) * (g_ip[e, q] + gx) * dx)
                    else:  # the start: the energy function itself at this shape, with the expansion and with the one before
                        eb = wp.mat33d()
                        if md == 3:
                            eb = to_d(mat6(ebar[e, q]))
                        hd = to_d(h)
                        d_heat += f64(w) * (energy_d(md, f64(la), f64(mm), hd, eb, f64(x)) - energy_d(md, f64(la), f64(mm), hd, eb, f64(xo)))
                    g_ip[e, q] = gx
                    x_ip[e, q] = x
                    if dt > S(0.0):  # heat alone moves no material against its neighbours: take its volume rate off
                        if md != 0:
                            evm = evr - S(3.0) * dx / ((S(1.0) + x) * dt)
                        else:
                            evm = evr - S(3.0) * dx / dt
                # bulk viscosity: linear term in both directions, quadratic term in compression only
                qv = wave * dte * evm * (b1 - b2 * b2 * dte * wp.min(evm, S(0.0)))
                tau = tau + qv * eye
                # work of the viscous pressure over the step by the trapezoid rule, as the nodal forces do it.
                # (Using the new pressure alone overstates the loss of motion the step does not resolve.)
                # What it does on the volume the material sees is lost; what it does on the thermal expansion is part of
                # what the heating puts in, like the work of the other stresses on it.
                qm = S(0.5) * (qv_ip[e, q] + qv)
                d_visc += f64(w * qm * evm * dt)
                if wp.static(heat):
                    d_heat -= f64(w * qm * (evr - evm) * dt)
                qv_ip[e, q] = qv
                ev_min = wp.min(ev_min, evm)
                if wp.static(damp):
                    # the rate of deformation the material sees (heat alone moves no material against its neighbours)
                    rate = hdot * fwd
                    dm = S(0.5) * (rate + wp.transpose(rate)) + ((evm - evr) / S(3.0)) * eye
                    sd = beta * ((la * evm) * eye + (S(2.0) * mm) * dm)
                    if wp.static(heat):
                        if md != 0:
                            sd = (S(1.0) + x3) * sd  # per reference volume, like the stress of the material
                    tau = tau + sd
                    # its work over the step by the trapezoid rule, as the nodal forces do it
                    sm = S(0.5) * (mat6(sd_ip[e, q]) + sd)
                    d_damp += f64(w * wp.ddot(sm, dm) * dt)
                    if wp.static(heat):
                        d_heat -= f64(w * wp.trace(sm) * (evr - evm) / S(3.0) * dt)
                    sd_ip[e, q] = sym6(sd)
                if md != 0:
                    # the current gradients are F^-T grad_X N_a, so their moment is F^-T (the stored reference moment) F^-1
                    moment += (w * wave) * (finv_t * mat6(gm[e, q]) * fwd)
                for a in range(10):
                    g = gq[a]
                    if md != 0:
                        g = finv_t * g
                    fe[a] = fe[a] + w * (tau * g)
            for a in range(10):
                floc[e, a] = fe[a]
            if wp.static(peak):
                vm_peak[e] = wp.max(vm_peak[e], wp.sqrt(vm_num / vm_den))
            dt0 = dte  # the linear model keeps its reference gradients, and with them its step
            if md != 0:
                # the step follows the steepest direction of the current gradients: a flattened element is limited by its thickness
                dt0 = S(2.0) / wp.sqrt(largest_eigenvalue(moment))
            xi = b1 - b2 * b2 * dt0 * ev_min
            dt_elem[e] = dt0
            step = f64(dt0 * (wp.sqrt(S(1.0) + xi * xi) - xi))
            if wp.static(damp):
                # the damping ratio of the element's highest frequency grows by beta omega / 2 = beta / dt0. It can be
                # hundreds, so the factor is taken in the form that loses no digits.
                xi = xi + beta / dt0
                step = f64(dt0 / (wp.sqrt(S(1.0) + xi * xi) + xi))
            # The stored minimum only falls, so an element that is not below it can skip the atomic: without
            # this test a million threads contend for one address at the start of every step (measured 1.9 ms).
            if step < scal[2]:
                wp.atomic_min(scal, 2, step)
            e_plast[e] = e_plast[e] + d_plast
            e_visc[e] = e_visc[e] + d_visc
            if wp.static(heat):
                e_heat[e] = e_heat[e] + d_heat
            if wp.static(damp):
                e_damp[e] = e_damp[e] + d_damp

        return element_forces

    #: the element kernel by (thermal strain, stiffness damping, highest stress of every element)
    element_kernels = {(heat, damp, peak): element_kernel(heat, damp, peak)
                       for heat in (False, True) for damp in (False, True) for peak in (False, True)}

    @build_once
    def wide_kernel(heat: bool, peak: bool):
        """The element kernel of a step of the material law with no time in it, without or with thermal strain and
        without or with the highest stress of every element: the one that reads the change of displacement of the step
        in double precision. In double precision the kernels of the time loop do, so it is one of them. In single
        precision it is a kernel of its own, defined at its first use: a run uses none."""
        return element_kernels[heat, False, peak] if S is wp.float64 else element_kernel(heat, False, peak, True)

    element_forces = element_kernels[False, False, True]
    element_forces_heat = element_kernels[True, False, True]

    @wp.kernel(enable_backward=False, module=mod)
    def pressure_faces(
        tri: wp.array2d(dtype=wp.int32),
        xrel: wp.array2d(dtype=V),
        p_tri: wp.array(dtype=S),
        hist: wp.array(dtype=wp.int32),
        amp_press: wp.array2d(dtype=S),
        shp: wp.array2d(dtype=S),
        dshp_r: wp.array2d(dtype=S),
        dshp_s: wp.array2d(dtype=S),
        u: wp.array(dtype=wp.vec3d),
        cnt: wp.array(dtype=wp.int32),
        ploc: wp.array2d(dtype=V),
    ):
        """Nodal forces of a pressure on one six-node triangle in its deformed shape: f_a = -p sum_q w_q N_a (g1 x g2).

        ``g1 = dx/dr`` and ``g2 = dx/ds`` are taken from the current positions, so ``(g1 x g2) dr ds`` is the outward
        normal times the deformed area. ``xrel`` holds the reference positions relative to the triangle's first node
        and the displacements are taken relative to it too (a rigid shift changes no tangent), ``shp`` the shape
        functions times the weights of the rule, ``p_tri`` the pressure at amplitude 1 and ``hist`` its column in
        ``amp_press``.
        """
        t = wp.tid()
        p = p_tri[t] * amp_press[cnt[0], hist[t]]
        u0 = u[tri[t, 0]]
        x = M63()
        for b in range(6):
            x[b] = xrel[t, b] + relative(u, tri[t, b], u0)
        f = M63()
        for q in range(shp.shape[0]):
            g1 = V()
            g2 = V()
            for b in range(6):
                g1 += dshp_r[q, b] * x[b]
                g2 += dshp_s[q, b] * x[b]
            n = wp.cross(g1, g2)
            for a in range(6):
                f[a] = f[a] - (p * shp[q, a]) * n
        for a in range(6):
            ploc[t, a] = f[a]

    @wp.kernel(enable_backward=False, module=mod)
    def pressure_gather(
        node: wp.array(dtype=wp.int32),
        off: wp.array(dtype=wp.int32),
        slot: wp.array(dtype=wp.int32),
        ploc: wp.array2d(dtype=V),
        fol: wp.array(dtype=V),
    ):
        """Sum the triangle forces of ``pressure_faces`` at every loaded node, in a fixed order."""
        k = wp.tid()
        f = V()
        for p in range(off[k], off[k + 1]):
            s = slot[p]
            t = s // 6
            f += ploc[t, s - 6 * t]
        fol[node[k]] = f

    # ---- a moment that keeps its size and direction while its faces turn (FaceMoment)
    @wp.func
    def wide(v: V):
        return wp.vec3d(f64(v[0]), f64(v[1]), f64(v[2]))

    @wp.kernel(enable_backward=False, module=mod)
    def follower_clear(node: wp.array(dtype=wp.int32), fol: wp.array(dtype=V)):
        """Zero the follower force at the nodes of the moments. It runs before ``pressure_gather``, which sets its nodes, so
        that ``moment_forces`` can add to either."""
        fol[node[wp.tid()]] = V()

    @wp.kernel(enable_backward=False, module=mod)
    def moment_rows(
        node: wp.array(dtype=wp.int32),
        xrel: wp.array(dtype=V),
        off: wp.array(dtype=wp.int32),
        col: wp.array(dtype=wp.int32),
        val: wp.array(dtype=S),
        u: wp.array(dtype=wp.vec3d),
        yraw: wp.array(dtype=V),
    ):
        """Row ``a`` of ``m x``: ``m_ab = int N_a N_b dA`` over the undeformed faces of one moment (rows ``off``, columns
        ``col``), ``x`` the current positions of its nodes relative to the first of them."""
        a = wp.tid()
        u0 = u[node[0]]
        y = V()
        for p in range(off[a], off[a + 1]):
            b = col[p]
            y += val[p] * (xrel[b] + relative(u, node[b], u0))
        yraw[a] = y

    @wp.kernel(enable_backward=False, module=mod)
    def moment_blocks(
        node: wp.array(dtype=wp.int32),
        xrel: wp.array(dtype=V),
        share: wp.array(dtype=S),
        yraw: wp.array(dtype=V),
        u: wp.array(dtype=wp.vec3d),
        start: wp.array(dtype=wp.int32),
        sums: wp.array2d(dtype=wp.vec3d),
        outer: wp.array(dtype=wp.mat33d),
    ):
        """Sums over one block of the nodes of a moment, in float64 and in a fixed order: ``s_a x_a`` (``sums[b, 0]``),
        ``y_a`` (``sums[b, 1]``) and ``x_a y_a^T`` (``outer[b]``), with ``s_a = int N_a dA`` (``share``)."""
        b = wp.tid()
        u0 = u[node[0]]
        sx = wp.vec3d()
        sy = wp.vec3d()
        xy = wp.mat33d()
        for a in range(start[b], start[b + 1]):
            x = wide(xrel[a]) + u[node[a]] - u0
            y = wide(yraw[a])
            sx += f64(share[a]) * x
            sy += y
            xy += wp.outer(x, y)
        sums[b, 0] = sx
        sums[b, 1] = sy
        outer[b] = xy

    @wp.kernel(enable_backward=False, module=mod)
    def moment_solve(
        sums: wp.array2d(dtype=wp.vec3d),
        outer: wp.array(dtype=wp.mat33d),
        amp: wp.array2d(dtype=S),
        cnt: wp.array(dtype=wp.int32),
        column: int,
        area: f64,
        vector: wp.vec3d,
        par: wp.array(dtype=wp.vec3d),
    ):
        """The rotation vector ``w`` of the traction ``w x (x - c)`` that adds up to the moment on the current shape.

        One thread; the blocks are added in their order. With ``A`` the area and ``c = (sum s_a x_a) / A`` the centroid:
        ``Q = sum (x_a - c) y_a^T``, ``J = tr(Q) I - sym(Q)`` and ``J w = M``. ``par[0]`` is ``w``; ``par[1]`` is the mean
        of ``y`` per unit area, which ``moment_forces`` takes off so that the forces add up to none (it is ``c`` but for
        round-off).
        """
        sx = wp.vec3d()
        sy = wp.vec3d()
        xy = wp.mat33d()
        for b in range(outer.shape[0]):
            sx += sums[b, 0]
            sy += sums[b, 1]
            xy += outer[b]
        mean = sy / area
        q = xy - wp.outer(sx / area, sy)  # sum (x - c)(y - s mean)^T = sum x y^T - c (sum y)^T, as sum s (x - c) = 0
        j = wp.trace(q) * wp.identity(3, f64) - f64(0.5) * (q + wp.transpose(q))
        par[0] = wp.inverse(j) * (f64(amp[cnt[0], column]) * vector)
        par[1] = mean

    @wp.kernel(enable_backward=False, module=mod)
    def moment_forces(
        node: wp.array(dtype=wp.int32),
        share: wp.array(dtype=S),
        yraw: wp.array(dtype=V),
        par: wp.array(dtype=wp.vec3d),
        fol: wp.array(dtype=V),
    ):
        """Add the nodal forces ``w x y_a`` of one moment to the follower force (a node is listed once per moment)."""
        a = wp.tid()
        f = wp.cross(par[0], wide(yraw[a]) - f64(share[a]) * par[1])
        fol[node[a]] = fol[node[a]] + V(S(f[0]), S(f[1]), S(f[2]))

    @wp.kernel(enable_backward=False, module=mod)
    def gather_update(
        adj_off: wp.array(dtype=wp.int32),
        adj_slot: wp.array(dtype=wp.int32),
        floc: wp.array2d(dtype=V),
        mass: wp.array(dtype=S),
        load_pat: wp.array2d(dtype=V),
        amp_load: wp.array2d(dtype=S),
        load_free: wp.array(dtype=V),
        grav: wp.array(dtype=V),
        bc_mask: wp.array(dtype=wp.int32),
        vel: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=V),
        acc: wp.array(dtype=V),
        fint: wp.array(dtype=V),
        fext: wp.array(dtype=V),
        work: wp.array(dtype=wp.vec3d),
        scal: wp.array(dtype=f64),
        cnt: wp.array(dtype=wp.int32),
        damping: S,
        fcon: wp.array(dtype=V),
        has_contact: int,
        fol: wp.array(dtype=V),
        has_follower: int,
    ):
        """Assemble nodal forces, a(n+1) = (f_ext + f_contact - f_int) / m, v(n+1) = v(n+1/2) + dt/2 a(n+1), and add the work of the step.

        ``fcon`` is the contact object's nodal force (read only when ``has_contact`` is not zero). Its work is counted
        by the contact object, not here. ``fol`` is the force of the loads that follow the deformed shape (pressures, and
        moments that keep their direction; read only when ``has_follower`` is not zero): it is part of the external force,
        and its work part of the external work.
        ``vel`` is the velocity in float64, ``v`` its copy (see ``kick_drift``).
        """
        i = wp.tid()
        dtd = scal[1]
        j = cnt[0]
        f = V()
        for p in range(adj_off[i], adj_off[i + 1]):
            s = adj_slot[p]
            e = s // 10
            f += floc[e, s - 10 * e]
        m = mass[i]
        fx = m * grav[j] + load_free[i]
        for k in range(load_pat.shape[0]):
            fx += amp_load[j, k] * load_pat[k, i]
        if has_follower != 0:
            fx += fol[i]
        vh = vel[i]
        f_old = fint[i]
        fx_old = fext[i]
        mask = bc_mask[i]
        half = f64(0.5) * dtd
        damp = f64(damping)
        a = (fx - f) / m
        if has_contact != 0:
            a = (fx + fcon[i] - f) / m
        vn = vh
        dw = wp.vec3d()  # internal work, external work, mass-damping dissipation
        for c in range(3):
            wi = half * vh[c] * (f64(f_old[c]) + f64(f[c]))
            dw[0] += wi
            if (mask >> c) & 1 != 0:
                dw[1] += wi  # a constrained dof: the support does the work the internal force asks for
                a[c] = S(0.0)
            else:
                dw[1] += half * vh[c] * (f64(fx_old[c]) + f64(fx[c]))
                vn[c] = (vh[c] + half * f64(a[c])) / (f64(1.0) + half * damp)
                dw[2] += dtd * damp * f64(m) * vh[c] * vh[c]
        work[i] = work[i] + dw
        fint[i] = f
        fext[i] = fx
        acc[i] = a
        vel[i] = vn
        v[i] = V(S(vn[0]), S(vn[1]), S(vn[2]))

    @wp.kernel(enable_backward=False, module=mod)
    def slide_project(
        node: wp.array(dtype=wp.int32), keep: wp.array(dtype=wp.mat33d), vel: wp.array(dtype=wp.vec3d), v: wp.array(dtype=V),
        acc: wp.array(dtype=V),
    ):
        """Nodes that slide in a plane (or along a line) fixed in space: take the directions they are held in off the
        acceleration and the velocity that ``gather_update`` has just set. ``keep`` is the matrix that leaves what a node
        is free to have. The velocity of the half step before had none of the held directions in it, so this is the
        update with the force of the support in it, and that force does no work."""
        s = wp.tid()
        i = node[s]
        p = keep[s]
        vn = p * vel[i]
        a = acc[i]
        an = p * wp.vec3d(f64(a[0]), f64(a[1]), f64(a[2]))
        vel[i] = vn
        v[i] = V(S(vn[0]), S(vn[1]), S(vn[2]))
        acc[i] = V(S(an[0]), S(an[1]), S(an[2]))

    @wp.kernel(enable_backward=False, module=mod)
    def largest_of(values: wp.array(dtype=S), out: wp.array(dtype=S)):
        """The largest entry of ``values`` in ``out[0]`` (set it to the smallest number first)."""
        wp.atomic_max(out, 0, values[wp.tid()])

    @wp.kernel(enable_backward=False, module=mod)
    def von_mises_of_points(sig_ip: wp.array2d(dtype=V6), out: wp.array(dtype=S)):
        """The largest von Mises stress of the four integration points of every element, from the recovered stresses."""
        e = wp.tid()
        top = S(0.0)
        for q in range(4):
            s = mat6(sig_ip[e, q])
            dev = s - (wp.trace(s) / S(3.0)) * wp.identity(3, S)
            top = wp.max(top, wp.sqrt(S(1.5) * wp.ddot(dev, dev)))
        out[e] = top

    # ------------------------------------------------------------------ reporting kernels
    @wp.kernel(enable_backward=False, module=mod)
    def node_energy(
        mass: wp.array(dtype=S), v: wp.array(dtype=V), acc: wp.array(dtype=V), bc_mask: wp.array(dtype=wp.int32),
        work: wp.array(dtype=wp.vec3d), scal: wp.array(dtype=f64), out: wp.array(dtype=E6),
    ):
        """Per node: kinetic energy, kinetic energy of constrained dofs, nodal internal work, external work, damping
        loss, and m a^2 / 8 (times dt^2: what the kinetic energy at a step has over the leapfrog product)."""
        i = wp.tid()
        m = f64(mass[i])
        ke = f64(0.0)
        kec = f64(0.0)
        shadow = f64(0.0)
        for c in range(3):
            k = f64(0.5) * m * f64(v[i][c]) * f64(v[i][c])
            ke += k
            if (bc_mask[i] >> c) & 1 != 0:
                kec += k
            shadow += f64(0.125) * m * f64(acc[i][c]) * f64(acc[i][c])
        out[i] = E6(ke, kec, work[i][0], work[i][1], work[i][2], shadow)

    @wp.kernel(enable_backward=False, module=mod)
    def body_kinetic(
        start: wp.array(dtype=wp.int32), item: wp.array(dtype=wp.int32), share: wp.array(dtype=f64), node_e: wp.array(dtype=E6),
        out: wp.array(dtype=f64),
    ):
        """Per block of nodes of one body: their kinetic energy (``share``: the part of a node's mass that belongs to the body)."""
        b = wp.tid()
        total = f64(0.0)
        for p in range(start[b], start[b + 1]):
            total += share[p] * node_e[item[p]][0]
        out[b] = total

    @wp.kernel(enable_backward=False, module=mod)
    def body_internal(
        start: wp.array(dtype=wp.int32), item: wp.array(dtype=wp.int32), elem_e: wp.array(dtype=wp.vec3d), out: wp.array(dtype=f64),
    ):
        """Per block of elements of one body: stored elastic energy plus plastic dissipation."""
        b = wp.tid()
        total = f64(0.0)
        for p in range(start[b], start[b + 1]):
            total += elem_e[item[p]][0] + elem_e[item[p]][1]
        out[b] = total

    @wp.kernel(enable_backward=False, module=mod)
    def elem_energy(
        conn: wp.array2d(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        model: wp.array(dtype=wp.int32),
        lam: wp.array(dtype=S),
        mu: wp.array(dtype=S),
        dnref: wp.array2d(dtype=V),
        jit: wp.array2d(dtype=M),
        wdet: wp.array(dtype=V4),
        u: wp.array(dtype=wp.vec3d),
        ebar: wp.array2d(dtype=V6),
        e_plast: wp.array(dtype=f64),
        e_visc: wp.array(dtype=f64),
        out: wp.array(dtype=wp.vec3d),
        x_ip: wp.array2d(dtype=S),
        has_therm: int,
    ):
        """Per element: stored elastic energy from the energy function of its material, plastic and viscous dissipation.

        The energy function is evaluated in float64 whatever the working precision, so the energy
        balance measures the solution and not the arithmetic of the check. With thermal strain (``has_therm``) it is
        that of the mechanical deformation, times the volume the expansion ``x_ip`` gives the material.
        """
        e = wp.tid()
        m = mat[e]
        md = model[m]
        la = f64(lam[m])
        mm = f64(mu[m])
        total = f64(0.0)
        u0 = u[conn[e, 0]]
        for q in range(4):
            jt = jit[e, q]
            h = M()
            for a in range(10):
                h += wp.outer(relative(u, conn[e, a], u0), jt * dnref[q, a])
            x = f64(0.0)
            if has_therm != 0:
                x = f64(x_ip[e, q])
            eb = wp.mat33d()
            if md == 3:
                eb = to_d(mat6(ebar[e, q]))
            total += f64(wdet[e][q]) * energy_d(md, la, mm, to_d(h), eb, x)
        out[e] = wp.vec3d(total, e_plast[e], e_visc[e])

    @wp.kernel(enable_backward=False, module=mod)
    def recover_stress(
        conn: wp.array2d(dtype=wp.int32),
        mat: wp.array(dtype=wp.int32),
        model: wp.array(dtype=wp.int32),
        lam: wp.array(dtype=S),
        mu: wp.array(dtype=S),
        dnref: wp.array2d(dtype=V),
        jit: wp.array2d(dtype=M),
        u: wp.array(dtype=wp.vec3d),
        ebar: wp.array2d(dtype=V6),
        alpha: wp.array2d(dtype=S),
        sig_ip: wp.array2d(dtype=V6),
        sig_loc: wp.array2d(dtype=V6),
        eps_loc: wp.array2d(dtype=S),
        x_ip: wp.array2d(dtype=S),
        has_therm: int,
    ):
        """Cauchy stress at the integration points, and stress and plastic strain extrapolated to the ten nodes. With
        thermal strain (``has_therm``) it is the stress of the material at the mechanical deformation (``x_ip``)."""
        e = wp.tid()
        m = mat[e]
        md = model[m]
        la = lam[m]
        mm = mu[m]
        eye = wp.identity(3, S)
        total = V6()
        ptotal = S(0.0)
        u0 = u[conn[e, 0]]
        for q in range(4):
            jt = jit[e, q]
            h = M()
            for a in range(10):
                h += wp.outer(relative(u, conn[e, a], u0), jt * dnref[q, a])
            tau = M()
            jm1 = S(0.0)
            x = S(0.0)
            if has_therm != 0:
                x = x_ip[e, q]
            if md == 3:
                eb = mat6(ebar[e, q])
                x3 = x * (S(3.0) + x * (S(3.0) + x))
                jm1 = (jminus1(h) - x3) / (S(1.0) + x3)
                kap = la + S(2.0) * mm / S(3.0)
                tau = S(0.5) * kap * jm1 * (jm1 + S(2.0)) * eye + mm * (eb - (wp.trace(eb) / S(3.0)) * eye)
                ptotal += alpha[e, q]
            elif md == 0:
                tau, jm1, wave = hyperelastic(md, la, mm, h)
                tau = tau - ((S(3.0) * la + S(2.0) * mm) * x) * eye
            else:
                tau, jm1, wave = hyperelastic(md, la, mm, mechanical(h, x))
            s = sym6(tau) / (S(1.0) + jm1)
            sig_ip[e, q] = s
            total += s
        # the integration points sit on the lines from the centroid to the corners: extrapolate linearly
        ca = wp.sqrt(S(5.0))  # 1 / (A - B) for the four-point rule, whose points have one barycentric
        cb = (ca - S(1.0)) / S(4.0)  # coordinate A = (5 + 3 sqrt 5) / 20 and three equal to B = (5 - sqrt 5) / 20
        for a in range(4):
            sig_loc[e, a] = ca * sig_ip[e, a] - cb * total
            p = S(0.0)
            if md == 3:
                p = wp.max(ca * alpha[e, a] - cb * ptotal, S(0.0))
            eps_loc[e, a] = p
        for a in range(6):
            c0 = 0
            c1 = 1
            if a == 1:
                c0 = 1
                c1 = 2
            elif a == 2:
                c1 = 2
            elif a == 3:
                c1 = 3
            elif a == 4:
                c0 = 1
                c1 = 3
            elif a == 5:
                c0 = 2
                c1 = 3
            sig_loc[e, 4 + a] = S(0.5) * (sig_loc[e, c0] + sig_loc[e, c1])
            eps_loc[e, 4 + a] = S(0.5) * (eps_loc[e, c0] + eps_loc[e, c1])

    @wp.kernel(enable_backward=False, module=mod)
    def node_average(
        adj_off: wp.array(dtype=wp.int32),
        adj_slot: wp.array(dtype=wp.int32),
        sig_loc: wp.array2d(dtype=V6),
        eps_loc: wp.array2d(dtype=S),
        sig_node: wp.array(dtype=V6),
        eps_node: wp.array(dtype=S),
    ):
        """Average the element values that meet at each node."""
        i = wp.tid()
        s = V6()
        p = S(0.0)
        for k in range(adj_off[i], adj_off[i + 1]):
            slot = adj_slot[k]
            e = slot // 10
            s += sig_loc[e, slot - 10 * e]
            p += eps_loc[e, slot - 10 * e]
        n = S(adj_off[i + 1] - adj_off[i])
        sig_node[i] = s / n
        eps_node[i] = p / n

    return SimpleNamespace(
        S=S, V=V, V4=V4, V6=V6, M=M, E6=E6,
        begin_step=begin_step, kick_drift=kick_drift, element_forces=element_forces, element_forces_heat=element_forces_heat,
        element_kernels=element_kernels, wide_kernel=wide_kernel,
        gather_update=gather_update, slide_project=slide_project,
        follower_clear=follower_clear, pressure_faces=pressure_faces, pressure_gather=pressure_gather,
        moment_rows=moment_rows, moment_blocks=moment_blocks, moment_solve=moment_solve, moment_forces=moment_forces,
        node_energy=node_energy, body_kinetic=body_kinetic, body_internal=body_internal, elem_energy=elem_energy, recover_stress=recover_stress, node_average=node_average,
        largest_of=largest_of, von_mises_of_points=von_mises_of_points,
    )
