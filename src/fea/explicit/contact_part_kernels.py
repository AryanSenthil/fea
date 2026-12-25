"""Warp kernels that give the force of one surface against itself (general contact) part by part, built once per working
precision in a module of their own: only a run with such a surface that spans several parts launches them.

One surface against itself has one row in the contact record, and in it the force on a part and the opposite force on
the part it touches cancel. These kernels sort every contact of that surface by the parts of its two sides instead: the
part of the node (or contact point), and the part of the facet it is held against. Per time step ``part_forces`` adds the
contact forces to one row per pair of parts, as whole numbers like the nodal forces (the order of the adds does not
matter, a rerun gives the same bits), and ``part_impulses`` adds the step to the impulse of every row by the trapezoid
rule the single contacts use. A contact with both sides in one part belongs to no pair of parts: the size of its force
goes to a row of that part.
"""

# No "from __future__ import annotations" here: Warp reads the kernel argument annotations as objects.
from types import SimpleNamespace

from fea.core.gpu import build_once, warp
from fea.explicit import contact_kernels as CK


@build_once
def part_kernels(dtype: str) -> SimpleNamespace:
    """The kernels for ``dtype`` (``"float32"`` or ``"float64"``)."""
    wp = warp(cpu_only=True)
    base = CK.kernels(dtype)
    mod = f"fea_contact_parts_{dtype}"
    S, V = base.S, base.V
    f64, i64 = wp.float64, wp.int64
    to_fixed = base.to_fixed

    @wp.kernel(enable_backward=False, module=mod)
    def part_forces(
        first: int,
        s_key: wp.array(dtype=wp.int32),
        s_part: wp.array(dtype=wp.int32),
        f_part: wp.array(dtype=wp.int32),
        row_of: wp.array(dtype=wp.int32),
        s_stat: wp.array(dtype=wp.int32),
        s_hit: wp.array(dtype=wp.int32),
        s_f: wp.array(dtype=V),
        inv_q: f64,
        row_f: wp.array2d(dtype=i64),
        row_n: wp.array(dtype=wp.int32),
    ):
        """One contact of a surface against itself into the row of its two parts. ``row_of[s_key + part of the facet]`` is the
        row plus one, negative when the part of the node is the second of the pair: a row holds the force on its first part.
        Both sides in one part: the size of the force, in the row of that part."""
        s = first + wp.tid()
        if s_stat[s] != 1:
            return
        other = f_part[s_hit[s]]
        row = row_of[s_key[s] + other]
        force = s_f[s]
        if other == s_part[s]:
            wp.atomic_add(row_f, row - 1, 0, to_fixed(wp.length(force), inv_q))
            wp.atomic_add(row_n, row - 1, 1)
            return
        sign = i64(1)
        if row < 0:
            sign = i64(-1)
            row = -row
        for c in range(3):
            wp.atomic_add(row_f, row - 1, c, sign * to_fixed(force[c], inv_q))
        wp.atomic_add(row_n, row - 1, 1)

    @wp.kernel(enable_backward=False, module=mod)
    def part_impulses(
        scal: wp.array(dtype=f64),
        q: f64,
        row_f: wp.array2d(dtype=i64),
        row_n: wp.array(dtype=wp.int32),
        row_force: wp.array2d(dtype=i64),
        row_active: wp.array(dtype=wp.int32),
        row_imp: wp.array(dtype=wp.vec3d),
    ):
        """The impulse of every row over this step (half the step times the force before it and the force now, as each single
        contact sums its own), then the force and the number of contacts of this step put by for the next step and the record."""
        r = wp.tid()
        half = f64(0.5) * scal[1] * q
        gained = wp.vec3d()
        for c in range(3):
            gained[c] = half * (f64(row_force[r, c]) + f64(row_f[r, c]))
            row_force[r, c] = row_f[r, c]
            row_f[r, c] = i64(0)
        row_imp[r] = row_imp[r] + gained
        row_active[r] = row_n[r]
        row_n[r] = 0

    return SimpleNamespace(S=S, V=V, part_forces=part_forces, part_impulses=part_impulses)
