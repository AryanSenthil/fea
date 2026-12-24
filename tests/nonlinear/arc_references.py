"""Reference paths for the arc-length tests, each computed without the finite element code.

* ``inclined_bar_path``: a shallow inclined bar, clamped at its foot and held against rotation and horizontal
  motion at its top (half of a symmetric two-bar frame), as a geometrically exact (Reissner) beam with axial,
  shear and bending strain. The top is moved down step by step (displacement control, which passes the limit
  load without difficulty) and the two-point boundary value problem is solved by collocation
  (``scipy.integrate.solve_bvp``). The load is a force at the top or a pressure on the upper side that stays
  normal to the bent bar.
* ``elastica``: a cantilever column under an end force that keeps its direction, in closed form with elliptic
  integrals (the elastica of Timoshenko and Gere, Theory of Elastic Stability, section 2.7, with the load line
  tilted by the side load). With no side load it is the buckled branch of the perfect column.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_bvp
from scipy.special import ellipe, ellipeinc, ellipk, ellipkinc

#: Shear correction factor of a rectangular cross-section.
SHEAR_FACTOR = 5.0 / 6.0


def inclined_bar_path(drops: np.ndarray, *, youngs: float, poisson: float, span: float, rise: float, depth: float,
                      width: float, pressure: bool = False) -> np.ndarray:
    """Load at each downward displacement of the top in ``drops`` [m], which must grow from near zero.

    ``depth`` is the thickness of the bar across its axis and ``width`` its size out of the plane. Returns the
    downward force at the top [N], or with ``pressure=True`` the pressure on the upper side [Pa] (the top
    then carries no vertical force, as on the symmetry plane of a two-bar frame).
    Solved without dimensions: lengths over the bar length, forces over ``E I / L^2``.
    """
    length = float(np.hypot(span, rise))
    ei = youngs * width * depth**3 / 12.0
    ea = youngs * width * depth * length**2 / ei
    ga = youngs / (2.0 * (1.0 + poisson)) * width * depth * SHEAR_FACTOR * length**2 / ei
    angle = np.arctan2(rise, span)

    def rhs(s, y, p):
        phi, m, hx, vy = y[2], y[3], y[4], y[5]
        a = angle + phi
        n = hx * np.cos(a) + vy * np.sin(a)
        q = -hx * np.sin(a) + vy * np.cos(a)
        eps, gam = n / ea, q / ga
        dx = (1.0 + eps) * np.cos(a) - gam * np.sin(a)
        dy = (1.0 + eps) * np.sin(a) + gam * np.cos(a)
        if pressure:  # a load p[0] per deformed length, normal to the bar and pointing down: -p (t x e_z) = p (-dy, dx) turned
            fx, fy = p[0] * dy, -p[0] * dx
        else:
            fx = fy = np.zeros_like(s)
        return np.vstack([dx, dy, m, -(dx * vy - dy * hx), -fx, -fy])

    s = np.linspace(0.0, 1.0, 81)
    guess = np.vstack([s * np.cos(angle), s * np.sin(angle), 0 * s, 0 * s, 0 * s, 0 * s])
    par = np.zeros(1)
    out = []
    for drop in drops:
        def bc(ya, yb, p, drop=drop):
            top = [yb[0] - span / length, yb[2], yb[1] - (rise - drop) / length]
            # a force at the top: no load along the bar, and p[0] is the vertical force there; a pressure: none there
            return np.array([ya[0], ya[1], ya[2], *top, yb[5] if pressure else yb[5] - p[0]])

        sol = solve_bvp(rhs, bc, s, guess, p=par, tol=1e-8, max_nodes=20000)
        if not sol.success:
            raise RuntimeError(f"the beam reference did not converge at a drop of {drop}: {sol.message}")
        s, guess, par = sol.x, sol.y, sol.p
        out.append(par[0] * ei / length**3 / width if pressure else -par[0] * ei / length**2)
    return np.array(out)


def elastica(side: float = 0.0, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """(axial load / Euler load, tip deflection / length) along the path of a cantilever column, deflection growing.

    The end force keeps its direction: the axial load plus ``side`` times it across the column. ``side = 0`` is
    the buckled branch of the perfect column, which starts at the Euler load ``pi^2 E I / (4 L^2)``.
    """
    beta = np.arctan(side)
    tip = np.linspace(beta, 0.95 * np.pi, n + 1)[1:]  # angle of the tip tangent to the load line
    k = np.sin(0.5 * tip)
    m = k * k
    start = np.arcsin(np.clip(np.sin(0.5 * beta) / k, 0.0, 1.0))
    root = ellipk(m) - ellipkinc(start, m)  # sqrt(R L^2 / (E I)) for the force R
    across = np.sqrt(2.0 * (np.cos(beta) - np.cos(tip))) / root
    along = (2.0 * (ellipe(m) - ellipeinc(start, m)) - root) / root
    ratio = root**2 * np.cos(beta) * 4.0 / np.pi**2
    deflection = across * np.cos(beta) - along * np.sin(beta)
    top = int(np.argmax(deflection))
    return ratio[:top], deflection[:top]
