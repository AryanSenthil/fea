"""Small-strain J2 plasticity against closed forms: a uniaxial bar and a thick-walled cylinder."""

import numpy as np
import pytest
from nonlinear_helpers import face_dofs, pressure_vector, quarter_cylinder, traction_vector, uniaxial_supports

from fea.core.errors import ConvergenceError
from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.core.testing import box_mesh
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule
from fea.nonlinear import NewtonControls, solve_nonlinear

#: Uniaxial stress and strain against the closed form, relative.
UNIAXIAL_TOL = 1.0e-8
#: The finite-element limit pressure of the cylinder must lie within this of the closed form.
LIMIT_PRESSURE_TOL = 0.01
#: Elastic-plastic radius against the closed form, relative.
PLASTIC_RADIUS_TOL = 0.01

E, NU, SY, H = 200e9, 0.3, 250e6, 10e9
ET = E * H / (E + H)  # tangent modulus of the stress-strain curve after yield


def _bar_history(t: float) -> float:
    """Axial strain against load factor: load to 0.4 %, unload to 0.25 %, reload to 0.8 %."""
    return float(np.interp(t, [0.0, 0.3, 0.6, 1.0], [0.0, 0.004, 0.0025, 0.008]))


def _bar_closed_form(t: float) -> tuple[float, float]:
    """Axial stress and plastic strain of the bar at load factor ``t`` (linear hardening)."""
    eps = _bar_history(t)

    def monotonic(e):  # the virgin loading curve
        return E * e if e <= SY / E else SY + ET * (e - SY / E)

    if t <= 0.3:
        sigma = monotonic(eps)
    else:
        peak = monotonic(0.004)
        elastic_line = peak - E * (0.004 - eps)  # unloading and reloading are elastic about the first peak
        sigma = elastic_line if eps <= 0.004 else monotonic(eps)
    return sigma, eps - sigma / E


def test_uniaxial_bar_follows_the_closed_form_through_unloading_and_reloading():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    mat = Material(name="linear hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + H, 1.0)])
    pulled = face_dofs(mesh, 2, 0)
    fixed = np.concatenate([uniaxial_supports(mesh), pulled])

    def values(t):
        out = np.zeros(fixed.size)
        out[-pulled.size :] = 2.0 * _bar_history(t)
        return out

    res = solve_nonlinear(mesh, {1: mat}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model="j2_small",
                          options=NonlinearOptions(initial_increment=0.05, max_increment=0.05),
                          controls=NewtonControls(load_points=(0.3, 0.6)))
    assert {0.3, 0.6, 1.0} <= {round(s.value, 12) for s in res.steps}
    worst = 0.0
    for step in res.steps:
        sigma, ep = _bar_closed_form(step.value)
        stress = step.elem_fields["stress_ip"]
        strain = step.elem_fields["strain_ip"]
        peeq = step.elem_fields["plastic_strain_ip"]
        lateral = -NU * sigma / E - 0.5 * ep
        errors = [
            np.abs(stress[..., 0] - sigma).max() / SY,
            np.abs(stress[..., 1:]).max() / SY,
            np.abs(strain[..., 1] - lateral).max() / 0.004,
            np.abs(strain[..., 2] - lateral).max() / 0.004,
            np.abs(peeq - ep).max() / 0.004,
            abs(step.node_fields["reaction_force"][mesh.face_nodes(2), 0].sum() - sigma) / SY,  # area is 1 m^2
        ]
        worst = max(worst, *errors)
    print(f"uniaxial bar: worst relative deviation from the closed form over {len(res.steps)} increments: {worst:.2e}")
    assert worst < UNIAXIAL_TOL
    # the path really has the three regimes
    yielding = {round(r.load_factor, 3): r.yielding_points for r in res.reports}
    assert yielding[0.3] == mesh.n_tets * 4 and yielding[0.6] == 0 and yielding[1.0] == mesh.n_tets * 4
    last = res.steps[-1]
    assert last.node_fields["plastic_strain"].shape == (mesh.n_nodes,)
    assert np.allclose(last.node_fields["stress"][:, 0], _bar_closed_form(1.0)[0], rtol=1e-8)


@pytest.mark.parametrize("rule_points", [4, 14, 15, 24])
def test_force_controlled_bar_gives_the_same_curve(rule_points):
    """Force control, and every integration rule: the homogeneous state does not depend on the rule."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    mat = Material(name="linear hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + H, 1.0)])
    sigma = 300e6
    res = solve_nonlinear(mesh, {1: mat}, f_ext=traction_vector(mesh, 2, (sigma, 0.0, 0.0)), fixed_dofs=uniaxial_supports(mesh),
                          model="j2_small", options=NonlinearOptions(initial_increment=0.25), controls=NewtonControls(rule_points=rule_points))
    eps = SY / E + (sigma - SY) / ET
    u_end = res.u[mesh.face_nodes(2), 0]
    assert res.state.peeq.shape == (mesh.n_tets, rule_points)
    assert np.abs(u_end - 2.0 * eps).max() < UNIAXIAL_TOL * 2.0 * eps
    assert np.abs(res.state.peeq - (eps - sigma / E)).max() < UNIAXIAL_TOL * eps
    last = res.steps[-1].node_fields
    assert np.abs(last["stress"][:, 0] - sigma).max() < UNIAXIAL_TOL * sigma  # nodal recovery by least squares for the larger rules
    assert np.abs(last["plastic_strain"] - (eps - sigma / E)).max() < UNIAXIAL_TOL * eps


@pytest.mark.parametrize("curve", ["perfect", "piecewise"])
def test_yield_strength_alone_is_perfectly_plastic_and_a_curve_is_followed(curve):
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    points = [(SY, 0.0), (300e6, 0.01), (320e6, 0.03)]
    if curve == "perfect":
        mat = Material(name="epp", youngs_modulus=E, poisson_ratio=NU, density=7800.0, yield_strength=SY)
    else:
        mat = Material(name="curve", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=points)
    pulled = face_dofs(mesh, 2, 0)
    fixed = np.concatenate([uniaxial_supports(mesh), pulled])
    values = np.concatenate([np.zeros(fixed.size - pulled.size), np.full(pulled.size, 0.06)])
    res = solve_nonlinear(mesh, {1: mat}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model="j2_small",
                          options=NonlinearOptions(initial_increment=0.1, max_increment=0.1))
    for step in res.steps:
        stress = step.elem_fields["stress_ip"][..., 0]
        peeq = step.elem_fields["plastic_strain_ip"]
        if curve == "perfect":
            expected = min(E * 0.06 * step.value, SY)
        else:  # the stress sits on the hardening curve at the computed plastic strain, flat after the last point
            expected = np.interp(peeq, [p[1] for p in points], [p[0] for p in points])
            assert peeq.max() == pytest.approx(0.06 * step.value - stress.max() / E, rel=1e-9)
        if step.value * 0.06 > SY / E:
            assert np.abs(stress - expected).max() < UNIAXIAL_TOL * SY
    assert res.state.peeq.max() > 0.03  # went past the last point of the curve


def _cylinder(divisions, nu=0.3):
    inner, outer = 1.0, 2.0
    mesh = quarter_cylinder(inner, outer, (outer - inner) / divisions[0], divisions)
    mat = Material(name="epp", youngs_modulus=E, poisson_ratio=nu, density=7800.0, yield_strength=SY)
    fixed = np.concatenate([face_dofs(mesh, 3, 1), face_dofs(mesh, 4, 0), face_dofs(mesh, 5, 2), face_dofs(mesh, 6, 2)])
    return mesh, mat, fixed, inner, outer


def _limit_pressure_bracket(divisions, resolution=5e-4):
    """Largest converged and smallest failed pressure over the closed-form limit, found by cutting increments."""
    mesh, mat, fixed, inner, outer = _cylinder(divisions)
    p_limit = 2.0 * SY / np.sqrt(3.0) * np.log(outer / inner)
    top = 1.05
    with pytest.raises(ConvergenceError) as info:
        solve_nonlinear(mesh, {1: mat}, f_ext=pressure_vector(mesh, 1, top * p_limit), fixed_dofs=fixed, model="j2_small",
                        options=NonlinearOptions(initial_increment=0.25, max_increment=0.25, min_increment=resolution / top),
                        controls=NewtonControls(max_iterations=12))
    err = info.value
    assert err.details["reports"] and err.reports[-1].converged is False
    low = err.details["last_load_factor"]
    high = min(r.load_factor for r in err.reports if not r.converged and r.load_factor > low)
    return low * top, high * top


def test_cylinder_limit_pressure_coarse_mesh():
    """Elastic, perfectly plastic thick cylinder in plane strain: p_limit = 2 sy / sqrt(3) ln(b / a)."""
    low, high = _limit_pressure_bracket((4, 6, 1))
    print(f"cylinder (4, 6, 1): limit pressure / closed form lies in [{low:.5f}, {high:.5f}]")
    assert 1.0 - LIMIT_PRESSURE_TOL < low < high < 1.0 + LIMIT_PRESSURE_TOL


@pytest.mark.slow
def test_cylinder_limit_pressure_fine_mesh():
    low, high = _limit_pressure_bracket((8, 12, 1))
    print(f"cylinder (8, 12, 1): limit pressure / closed form lies in [{low:.5f}, {high:.5f}]")
    assert 1.0 - LIMIT_PRESSURE_TOL < low < high < 1.0 + LIMIT_PRESSURE_TOL


@pytest.mark.parametrize("divisions", [(4, 6, 1), pytest.param((8, 12, 1), marks=pytest.mark.slow)])
def test_cylinder_plastic_radius_at_an_intermediate_pressure(divisions):
    """At p = k (1 - c^2/b^2 + 2 ln(c/a)), k = sy / sqrt(3), the plastic zone reaches radius c (here 1.5)."""
    mesh, mat, fixed, inner, outer = _cylinder(divisions)
    k, c = SY / np.sqrt(3.0), 1.5
    p = k * (1.0 - c**2 / outer**2 + 2.0 * np.log(c / inner))
    res = solve_nonlinear(mesh, {1: mat}, f_ext=pressure_vector(mesh, 1, p), fixed_dofs=fixed, model="j2_small",
                          options=NonlinearOptions(initial_increment=0.25, max_increment=0.25))
    points, weights = tet_rule(4)
    xq = tet_geometry(mesh.nodes, mesh.tets, points, weights)[2]
    r = np.hypot(xq[..., 0], xq[..., 1])
    peeq = res.state.peeq
    size = (outer - inner) / divisions[0]
    assert r[peeq > 0].max() < c + 0.5 * size and r[peeq == 0].min() > c - 0.5 * size
    # in the elastic zone (s_theta - s_r) r^2 = 2 k c^2 (Lame), which gives c from every elastic point
    s = res.steps[-1].elem_fields["stress_ip"]
    cs, sn = xq[..., 0] / r, xq[..., 1] / r
    s_r = s[..., 0] * cs**2 + s[..., 1] * sn**2 + 2.0 * s[..., 3] * cs * sn
    s_t = s[..., 0] * sn**2 + s[..., 1] * cs**2 - 2.0 * s[..., 3] * cs * sn
    elastic = (peeq == 0) & (r > c + 0.5 * size)
    c_fe = float(np.mean(r[elastic] * np.sqrt((s_t - s_r)[elastic] / (2.0 * k))))
    print(f"cylinder {divisions}: plastic radius {c_fe:.5f} (closed form {c}); plastic points reach r = {r[peeq > 0].max():.4f}")
    assert abs(c_fe - c) < PLASTIC_RADIUS_TOL * c
    # the radial stress at the bore equals the applied pressure (nodal recovery, 3 % on this mesh)
    bore = mesh.face_nodes(1)
    sig = res.steps[-1].node_fields["stress"][bore]
    xb = mesh.nodes[bore]
    rb = np.hypot(xb[:, 0], xb[:, 1])
    s_rb = sig[:, 0] * (xb[:, 0] / rb) ** 2 + sig[:, 1] * (xb[:, 1] / rb) ** 2 + 2.0 * sig[:, 3] * xb[:, 0] * xb[:, 1] / rb**2
    assert np.abs(s_rb.mean() + p) < 0.05 * p


def test_closed_forms_used_here_agree_with_the_analytic_reference_library():
    """The limit pressure and the pressure for a plastic radius, against ``fea.verify.analytic``."""
    analytic = pytest.importorskip("fea.verify.analytic")
    inner, outer, c = 1.0, 2.0, 1.5
    ref = analytic.elastic_plastic_cylinder(inner, outer, SY, plastic_radius=c, ends="plane_strain", poisson_ratio=0.3, youngs_modulus=E)
    k = SY / np.sqrt(3.0)
    assert ref.values["limit_pressure"] == pytest.approx(2.0 * k * np.log(outer / inner), rel=1e-12)
    assert ref.values["pressure"] == pytest.approx(k * (1.0 - c**2 / outer**2 + 2.0 * np.log(c / inner)), rel=1e-12)
