"""Targets: complete records, values re-derived here, and a targets file that matches the code."""

from __future__ import annotations

import math

import pytest
from scipy.optimize import brentq

pytest.importorskip("build123d")

from test_impact_cases import EXPECTED as IMPACT  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.verify import cases as api  # noqa: E402
from fea.verify.cases import targets_io  # noqa: E402

CASES = api.all_cases()
TARGETS = {f"{c.id}.{t.name}": t for c in CASES.values() for t in c.targets}
UNITS = {"displacement": "m", "velocity": "m/s", "stress": "Pa", "von_mises": "Pa", "temperature": "K", "plastic_strain": "1"}

#: Published numbers, typed here again from the cited pages: a slip in either place fails the test.
PUBLISHED = {
    "nafems_le1.sigma_yy_D": 92.7e6,
    "nafems_le1_plane_stress_3d.sigma_yy_D_mean": 92.7e6,
    "nafems_le10.sigma_yy_D": -5.38e6,
    "nafems_le11.szz_A": -105e6,
    **{f"nafems_fv32.f{i}": f for i, f in enumerate((44.623, 130.03, 162.70, 246.05, 379.90, 391.44), 1)},
    **{f"nafems_fv52.f{i}": f for i, f in enumerate((45.897, 109.44, 109.44, 167.89, 193.59, 206.19, 206.19), 1)},
}


def _closed_forms() -> dict[str, float]:
    """Every closed-form target worked out again from the problem data, without the case modules."""
    E, nu, rho, alpha = 210e9, 0.3, 7850.0, 12e-6
    pi = math.pi
    out: dict[str, float] = {}
    # block in tension: 100 x 40 x 20 mm at 100 MPa
    s = 100e6
    out |= {f"patch_uniaxial.{k}": v for k, v in {
        "sxx_max": s, "sxx_min": s, "syy_zero": 0, "szz_zero": 0, "sxy_zero": 0, "syz_zero": 0, "szx_zero": 0,
        "ux_corner": s / E * 0.1, "uy_corner": -nu * s / E * 0.04, "uz_corner": -nu * s / E * 0.02,
        "reaction_x": -s * 0.04 * 0.02}.items()}
    # bar 1000 x 30 x 20 mm: static, modal, buckling
    A, Iz, Iy = 6e-4, 0.03 * 0.02**3 / 12, 0.02 * 0.03**3 / 12
    G = E / 2.6
    out |= {"cantilever_static.tip_uz": -(100 / (3 * E * Iz) + 100 / (5 / 6 * G * A)),
            "cantilever_static.sxx_mid_top": 100 * 0.5 * 0.01 / Iz, "cantilever_static.root_reaction_z": 100.0}
    for i, (beta, inertia) in enumerate(((1.875104069, Iz), (1.875104069, Iy), (4.694091133, Iz), (4.694091133, Iy)), 1):
        out[f"cantilever_modal.f{i}"] = beta**2 / (2 * pi) * math.sqrt(E * inertia / (rho * A))
    euler = [pi**2 * E * inertia / 4 / 1000 for inertia in (Iz, Iy)]
    kappa = 10 * (1 + nu) / (12 + 11 * nu)
    out |= {"euler_column.factor_1": euler[0], "euler_column.factor_2": euler[1],
            "euler_column.factor_1_shear": euler[0] / (1 + 1000 * euler[0] / (kappa * G * A))}
    # thick cylinders in plane strain
    for case, p, a, b, e, n in (("lame_cylinder", 100e6, 0.1, 0.2, E, nu),
                                ("macneal_harder_cylinder", 1e6, 0.03, 0.09, 1e9, 0.4999)):
        k = p * a * a / (b * b - a * a)

        def ur(r, k=k, b=b, e=e, n=n):
            return (1 + n) / e * k * ((1 - 2 * n) * r + b * b / r)

        out |= {f"{case}.ur_bore": ur(a), f"{case}.ur_outer": ur(b), f"{case}.hoop_bore": k * (1 + b * b / a / a),
                f"{case}.radial_bore": -p, f"{case}.hoop_outer": 2 * k, f"{case}.axial_mid": 2 * n * k}
    out |= {"kirsch_plate.kt_hole_top": 3 * s, "kirsch_plate.hoop_hole_side": -s, "kirsch_plate.reaction_x": -s * 0.2 * 0.01}
    out["plate_buckling_ss.factor_1"] = 4 * pi**2 * E / (12 * (1 - nu**2)) * (5 / 500) ** 2 / 1e6
    out |= {"free_free_block.rigid_modes": 6, "free_free_block.total_mass": rho * 0.1 * 0.06 * 0.04,
            "nafems_fv52.rigid_modes": 3}
    # heat
    q = 80 / (0.1 / 50 + 1 / 100)
    out |= {"slab_1d_convection.t_cooled": 373.15 - q * 0.1 / 50, "slab_1d_convection.t_mid": 373.15 - q * 0.05 / 50,
            "slab_1d_convection.heat_in_hot": q * 0.05**2, "slab_1d_convection.heat_in_cooled": -q * 0.05**2}
    g = 250 / (0.1 * 0.05**2)
    out |= {"slab_1d_generation.t_centre": 293.15 + g * 0.05**2 / 100,
            "slab_1d_generation.t_quarter": 293.15 + g * 0.025 * 0.075 / 100,
            "slab_1d_generation.heat_in_x0": -125.0, "slab_1d_generation.heat_in_x1": -125.0}
    m = math.sqrt(4 * 25 / (200 * 0.01))
    out |= {"pin_fin.t_tip": 293.15 + 80 / math.cosh(0.1 * m),
            "pin_fin.t_mid": 293.15 + 80 * math.cosh(0.05 * m) / math.cosh(0.1 * m),
            "pin_fin.heat_in_base": 200 * pi * 0.005**2 * m * 80 * math.tanh(0.1 * m)}
    # aluminium cube of 20 mm cooling from 100 to 20 degC air, film 20 W/(m^2 K): tau = rho c V / (h A) = 405 s
    tau = 2700 * 900 * 0.02**3 / (20 * 6 * 0.02**2)
    cooled = {"t_centre_half_tau": 0.5 * tau, "t_centre_tau": tau, "t_corner_tau": tau, "t_centre_end": 2 * tau}
    out |= {f"lumped_block_cooling.{k}": 293.15 + 80 * math.exp(-t / tau) for k, t in cooled.items()}
    # cooled plates: air at one atmosphere between the 300 K and 350 K rows of Incropera's Table A.4, typed again here
    def air(T):  # nu, alpha, k, Pr
        share = (T - 300) / 50
        return [a + share * (b - a) for a, b in ((15.89e-6, 20.92e-6), (22.5e-6, 29.9e-6), (26.3e-3, 30.0e-3), (0.707, 0.700))]

    def still(T):  # W leaving both faces of a 100 x 120 mm plate at T: Churchill and Chu, and radiation at 0.85
        nu, diffusivity, k, pr = air((T + 293.15) / 2)
        ra = 9.80665 * (T - 293.15) * 0.12**3 / ((T + 293.15) / 2 * nu * diffusivity)
        film = k / 0.12 * (0.825 + 0.387 * ra ** (1 / 6) / (1 + (0.492 / pr) ** (9 / 16)) ** (8 / 27)) ** 2
        return 2 * 0.1 * 0.12 * (film * (T - 293.15) + 0.85 * 5.670374419e-8 * (T**4 - 293.15**4))

    def blown(T):  # W/m^2 leaving a face 100 mm long at T into air at 303.15 K and 3 m/s, laminar
        nu, _, k, pr = air((T + 303.15) / 2)
        return 0.664 * math.sqrt(3 * 0.1 / nu) * pr ** (1 / 3) * k / 0.1 * (T - 303.15)

    t_face = brentq(lambda T: blown(T) - 8 / 0.1**2, 310, 390, xtol=1e-12)
    inside = 12 / (0.1 * 0.004 * 0.12) * 0.004**2 / (8 * 200)  # the mid-plane above the faces, with 200 W/(m K)
    out |= {"plate_in_still_air.t_plate": brentq(lambda T: still(T) - 12, 300, 400, xtol=1e-12) + inside,
            "plate_in_still_air.q_front": -6, "plate_in_still_air.q_back": -6,
            "wall_in_air_stream.t_cooled_face": t_face, "wall_in_air_stream.t_heated_face": t_face + 800 * 0.02 / 2,
            "wall_in_air_stream.q_cooled": -8}
    # thermal strain
    e_free = alpha * 100
    out |= {"free_expansion.von_mises_max": 0.0, "free_expansion.ux_corner": e_free * 0.1,
            "free_expansion.uy_corner": e_free * 0.05, "free_expansion.uz_corner": e_free * 0.02,
            "restrained_bar.sxx_centre": -E * e_free, "restrained_bar.uy_free_side": 1.3 * e_free * 0.02,
            "restrained_bar.wall_reaction_x": -E * e_free * 0.02**2}
    # nonlinear
    out["epp_thick_cylinder.limit_pressure"] = 2 / math.sqrt(3) * 240e6 * math.log(2)
    out |= {"end_moment_cantilever.ux_half": -1.0, "end_moment_cantilever.uz_half": 2 / pi,
            "end_moment_cantilever.ux_full": -1.0, "end_moment_cantilever.uz_full": 0.0}
    e_star = E / (2 * (1 - nu**2))
    out |= {"hertz_sphere_flat.szz_contact": -((6 * 10e3 * e_star**2 / (pi**3 * 0.05**2)) ** (1 / 3)),
            "hertz_sphere_flat.block_reaction_z": 2500.0}
    # quasi-static: a ring of 100 mm bore and 200 mm outer radius with free ends, yielding at 240 MPa (von Mises, no
    # hardening), takes 160 MPa at its bore and is unloaded. In the plastic zone write sigma_r = q cos(phi + pi/6) and
    # sigma_t = q cos(phi - pi/6) with q = 2 Y / sqrt 3: that is at yield for every phi, and equilibrium keeps
    # r^2 sin(phi) exp(sqrt 3 phi) the same at every radius. Beyond the plastic radius c the ring is Lame's and just
    # yields at c, where tan(phi) = sqrt 3 b^2 / c^2. Unloading takes Lame's stresses of the whole pressure off again
    def ring():
        a, b, Y, p = 0.1, 0.2, 240e6, 160e6
        root3 = math.sqrt(3)
        q = 2 * Y / root3

        def kept(r, phi):
            return r**2 * math.sin(phi) * math.exp(root3 * phi)

        phi_bore = math.acos(-p / q) - pi / 6  # the bore carries the pressure: sigma_r = -p
        c = brentq(lambda r: kept(r, math.atan2(root3 * b**2, r**2)) - kept(a, phi_bore), a, b, xtol=1e-15)
        A, K = Y * c**2 / math.sqrt(c**4 + 3 * b**4), p * a**2 / (b**2 - a**2)
        hoop_bore = q * math.cos(phi_bore - pi / 6)
        return {"ur_outer_loaded": 2 * A * b / E, "hoop_outer_loaded": 2 * A, "hoop_plastic_radius_loaded": A * (1 + b**2 / c**2),
                "hoop_bore_loaded": hoop_bore, "plastic_strain_elastic_zone": 0.0,
                "residual_hoop_bore": hoop_bore - K * (1 + b**2 / a**2),
                "residual_hoop_plastic_radius": (A - K) * (1 + b**2 / c**2), "residual_hoop_outer": 2 * (A - K),
                "residual_ur_outer": 2 * (A - K) * b / E}

    out |= {f"autofrettage_ring.{k}": v for k, v in ring().items()}
    return out


CLOSED_FORMS = _closed_forms()


# ------------------------------------------------------------ complete records
@pytest.mark.parametrize("key", TARGETS)
def test_target_record_is_complete(key):
    t = TARGETS[key]
    assert t.quantity and t.unit and t.confirmation and t.citation.document and t.citation.access in ("free", "paid")
    assert t.status in ("confirmed", "unconfirmed")
    assert math.isfinite(t.value)
    fails = [tol for tol in t.tolerances if tol.kind == "fail"]
    warns = [tol for tol in t.tolerances if tol.kind == "warn"]
    assert len(warns) <= 1
    if t.status == "confirmed":
        assert len(fails) == 1, "a confirmed target needs one fail band"
        assert fails[0].band(t.value) > 0
        assert all(w.band(t.value) < fails[0].band(t.value) for w in warns)
    else:
        assert not fails, "an unconfirmed target must not fail a run"
    if t.basis == "published":
        assert t.citation.url and t.citation.access == "free", "a published number needs a page anyone can open"
    else:
        assert t.formula


def _history_unit(rule) -> str:
    if "time" in rule.reduce or rule.reduce == "duration":
        return "s"
    if rule.reduce == "impulse":
        return "N s"
    if not isinstance(rule.series, str):
        return UNITS[rule.series.field]
    return {"wall_force": "N", "pair_force": "N", "max_penetration": "m"}.get(rule.series, "J")


@pytest.mark.parametrize("key", TARGETS)
def test_unit_fits_the_extraction(key):
    t = TARGETS[key]
    rule = t.extraction
    if rule.kind == "history":
        assert t.unit == _history_unit(rule)
        return
    if rule.kind == "combined":  # a ratio of two readings of one field, or their difference
        assert t.unit == (UNITS[rule.of.field] if rule.over is None else "1")
        return
    expected = {
        "mode_frequency": "Hz", "rigid_mode_count": "1", "buckling_factor": "1", "reaction_resultant": "N",
        "heat_flow": "W", "total_mass": "kg", "limit_load": "Pa",
    }.get(rule.kind) or UNITS[rule.field]
    assert t.unit == expected
    if getattr(rule, "field", None) in ("displacement", "stress"):
        assert rule.component is not None


# ---------------------------------------------------------------------- values
def test_every_target_is_checked_here():
    assert set(PUBLISHED) == {k for k, t in TARGETS.items() if t.basis == "published"}
    # the impact numbers come from time integrations and a bar model: test_impact_cases derives every one of them
    impact = {k for k in TARGETS if k.partition(".")[0] in IMPACT}
    assert {k.partition(".")[0] for k in impact} == {c.id for c in api.cases_for("dynamic")} == set(IMPACT)
    assert set(CLOSED_FORMS) | impact == {k for k, t in TARGETS.items() if t.basis == "closed_form"}


@pytest.mark.parametrize("key", PUBLISHED)
def test_published_value(key):
    assert TARGETS[key].value == PUBLISHED[key]


@pytest.mark.parametrize("key", CLOSED_FORMS)
def test_closed_form_value(key):
    assert TARGETS[key].value == pytest.approx(CLOSED_FORMS[key], rel=1e-8, abs=1e-12)


def test_older_closed_forms_agree_with_the_analytic_module():
    """The cases that evaluate their own formula against the shared closed-form library."""
    analytic = pytest.importorskip("fea.verify.analytic")
    E, nu = 210e9, 0.3
    kGA = 5 / 6 * E / 2.6 * 6e-4
    beam = analytic.cantilever_beam(1.0, E, 0.03 * 0.02**3 / 12, end_force=100.0, shear_stiffness=kGA)
    assert -TARGETS["cantilever_static.tip_uz"].value == pytest.approx(
        beam["deflection"](1.0), rel=1e-12)
    for case, p, a, b, e, n in (("lame_cylinder", 100e6, 0.1, 0.2, E, nu),
                                ("macneal_harder_cylinder", 1e6, 0.03, 0.09, 1e9, 0.4999)):
        ref = analytic.lame_cylinder(a, b, inner_pressure=p, youngs_modulus=e, poisson_ratio=n)
        pairs = {"ur_bore": "radial_displacement_inner", "ur_outer": "radial_displacement_outer",
                 "hoop_bore": "hoop_inner", "hoop_outer": "hoop_outer", "radial_bore": "radial_inner",
                 "axial_mid": "axial_uniform"}
        for mine, theirs in pairs.items():
            assert TARGETS[f"{case}.{mine}"].value == pytest.approx(ref[theirs], rel=1e-10)
    kirsch = analytic.kirsch_plate(100e6, 0.01)
    assert TARGETS["kirsch_plate.kt_hole_top"].value == pytest.approx(kirsch["hoop_at_90deg"])
    assert TARGETS["kirsch_plate.hoop_hole_side"].value == pytest.approx(kirsch["hoop_at_0deg"])


def test_fv52_bending_targets_agree_with_thick_plate_theory():
    analytic = pytest.importorskip("fea.verify.analytic")
    ref = analytic.plate_frequencies_ss(10.0, 10.0, 1.0, 200e9, 0.3, 8000.0, n_modes=4, shear_coefficient=5 / 6)
    for i in range(1, 5):
        assert PUBLISHED[f"nafems_fv52.f{i}"] == pytest.approx(ref[f"f{i}"], rel=2e-3)


def test_corrected_numbers_name_what_they_replace():
    corrected = {k for k, t in TARGETS.items() if t.correction}
    assert corrected == {"nafems_le10.sigma_yy_D", "nafems_le11.szz_A", *(f"nafems_fv52.f{i}" for i in range(1, 8))}


# ---------------------------------------------------------------- targets.yaml
def test_checked_in_file_matches_the_code():
    path = targets_io.default_path()
    assert path.is_file(), "write it with: python -m fea.verify.cases"
    assert path.read_text(encoding="utf-8") == targets_io.targets_text(), "stale: run python -m fea.verify.cases"


def test_file_round_trips(tmp_path):
    path = api.write_targets_yaml(tmp_path / "deep" / "targets.yaml")
    assert api.load_targets_yaml(path) == TARGETS
    assert b"\r\n" not in path.read_bytes()


def test_file_covers_every_case():
    doc = api.targets_document()
    assert [c["id"] for c in doc["cases"]] == list(CASES)
    for c in doc["cases"]:
        for t in c["targets"]:
            assert {"name", "quantity", "value", "unit", "tolerances", "citation", "status"} <= set(t)


def test_foreign_file_is_refused(tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("schema_version: 99\ncases: []\n", encoding="utf-8")
    with pytest.raises(InputError, match="schema version"):
        api.load_targets_yaml(other)
