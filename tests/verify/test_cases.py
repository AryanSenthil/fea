"""The case catalogue: lookups, study specs, mesh levels, extensions and extraction rules."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("build123d")

from pydantic import ValidationError  # noqa: E402

from fea.core.errors import NotFoundError  # noqa: E402
from fea.core.study import StudySpec, StudyType  # noqa: E402
from fea.verify import cases as api  # noqa: E402
from fea.verify.cases import base  # noqa: E402
from fea.verify.cases.registry import CASE_MODULES  # noqa: E402

CASES = api.all_cases()
#: Assignment: static, modal, buckling, thermal and thermal stress, electronics cooling, nonlinear, impact, quasi-static.
EXPECTED = {
    StudyType.STATIC: {"patch_uniaxial", "cantilever_static", "lame_cylinder", "kirsch_plate", "macneal_harder_cylinder",
                       "nafems_le1", "nafems_le1_plane_stress_3d", "nafems_le10", "free_expansion"},
    StudyType.BUCKLING: {"euler_column", "plate_buckling_ss"},
    StudyType.MODAL: {"free_free_block", "cantilever_modal", "nafems_fv32", "nafems_fv52"},
    StudyType.THERMAL: {"slab_1d_convection", "slab_1d_generation", "pin_fin", "lumped_block_cooling"},
    StudyType.THERMAL_STRESS: {"restrained_bar", "nafems_le11"},
    StudyType.ELECTRONICS_COOLING: {"plate_in_still_air", "wall_in_air_stream"},
    StudyType.NONLINEAR_STATIC: {"epp_thick_cylinder", "end_moment_cantilever", "hertz_sphere_flat"},
    StudyType.DYNAMIC: {"impact_bar_wall", "impact_two_bars_equal", "impact_two_bars_unequal", "impact_hertz_sphere",
                        "impact_hertz_sphere_points", "impact_ball_drop", "impact_sliding_block", "impact_block_slope_holds",
                        "impact_block_slope_slides", "impact_taylor_bar"},
    StudyType.QUASI_STATIC: {"autofrettage_ring"},
}
each_case = pytest.mark.parametrize("case", CASES.values(), ids=list(CASES))


# -------------------------------------------------------------------- registry
def test_registry_holds_every_assigned_case():
    assert tuple(CASES) == CASE_MODULES
    for kind, ids in EXPECTED.items():
        assert {c.id for c in api.cases_for(kind)} == ids
        assert {c.id for c in api.cases_for(kind.value)} == ids
    # no typed count: two branches that each add a case would merge into a wrong one without a conflict; EXPECTED pins the content
    assert sum(len(ids) for ids in EXPECTED.values()) == len(CASES) == len(CASE_MODULES)


def test_tiers_are_cumulative():
    t0, t1, t2 = ({c.id for c in api.cases_for_tier(t)} for t in ("T0", "T1", "T2"))
    assert t0 < t1 < t2 == set(CASES)
    assert t2 - t1 == {"impact_hertz_sphere", "impact_hertz_sphere_points", "impact_ball_drop", "impact_taylor_bar"}, (
        "minutes each on the finer meshes")
    assert not t0 & (EXPECTED[StudyType.DYNAMIC] | EXPECTED[StudyType.QUASI_STATIC]), "the per-commit tier must not need a GPU"
    assert {c.id for c in api.cases_for_tier("T1", cumulative=False)} == t1 - t0
    assert not any(c.needs_ccx for c in api.cases_for_tier("T0")), "the per-commit tier must not need CalculiX"


def test_unknown_lookups_say_what_exists():
    with pytest.raises(NotFoundError) as case_error:
        api.get_case("nafems_le99")
    assert "nafems_le10" in case_error.value.hint
    with pytest.raises(NotFoundError):
        api.cases_for_tier("T9")


def test_lookups_return_independent_copies():
    first = api.get_case("cantilever_static")
    first.targets[0].value = 1.0
    first.study.loads.clear()
    again = api.get_case("cantilever_static")
    assert again.targets[0].value != 1.0 and again.study.loads


def test_nonlinear_cases_are_marked_for_calculix():
    assert {c.id for c in CASES.values() if c.needs_ccx} == {"epp_thick_cylinder", "hertz_sphere_flat"}


# ------------------------------------------------------------ studies and data
@each_case
def test_case_survives_json(case):
    again = api.BenchmarkCase.model_validate_json(case.model_dump_json())
    assert again == case


@each_case
def test_study_is_a_valid_spec_with_sources(case):
    study = StudySpec.model_validate_json(case.study.model_dump_json())
    assert study.type == case.study_type
    assert study.assumptions and case.traps and case.summary
    assert case.source.document
    for m in study.materials:
        assert not isinstance(m.material, str), "a benchmark carries its own material values, not a library name"
    if study.type in (StudyType.STATIC, StudyType.BUCKLING, StudyType.NONLINEAR_STATIC, StudyType.THERMAL_STRESS):
        assert study.supports
    if study.type in (StudyType.THERMAL, StudyType.THERMAL_STRESS):
        assert study.thermal or any(e.kind == "temperature_field" for e in case.extensions)


@each_case
def test_mesh_levels_refine_steadily(case):
    recipes = [case.study_for(level).mesh for level in ("coarse", "medium", "fine")]
    sizes = [r.size for r in recipes]
    assert sizes[0] > sizes[1] > sizes[2] > 0
    for i, hint in enumerate(case.mesh.local):
        assert hint.sizes[0] > hint.sizes[1] > hint.sizes[2] > 0
        assert all(local < size for local, size in zip(hint.sizes, sizes, strict=True)), i
    assert all(r.conformal_interfaces == (not case.study.contacts) for r in recipes)


@each_case
def test_model_fraction_matches_the_symmetry_planes(case):
    """Each symmetry plane halves the part, except plane-strain ends, which cut a slice from a long body."""
    normals = {tuple(p.normal) for p in case.symmetry}
    slices = {(0, 0, 1)} if sum(tuple(p.normal) == (0, 0, 1) for p in case.symmetry) == 2 else set()
    assert case.model_fraction == pytest.approx(0.5 ** len(normals - slices))


@each_case
def test_requested_modes_cover_the_targets(case):
    for t in case.targets:
        rule = t.extraction
        if isinstance(rule, api.ModeFrequency):
            assert rule.rigid_modes + max(rule.mode, rule.search_modes or 0) <= case.study.modal.n_modes
            assert (rule.match == "nearest") == (rule.search_modes is not None)
        elif isinstance(rule, api.BucklingFactor):
            assert rule.mode <= case.study.buckling.n_modes
        elif isinstance(rule, api.RigidModeCount):
            assert case.study.modal.n_modes > t.value


def test_mesh_recipe_carries_point_sizes_and_layers():
    recipe = api.get_case("hertz_sphere_flat").study_for("fine").mesh
    (point,) = recipe.point_sizes
    assert point.point == (0.0, 0.0, 0.0) and point.size < point.radius < recipe.size
    assert set(recipe.extra) == {"benchmark_level"}, "a size left in 'extra' reaches no mesher"
    assert api.get_case("cantilever_static").study_for("coarse").mesh.extra["min_layers"] == 2
    kirsch = api.get_case("kirsch_plate").study_for("medium").mesh
    assert kirsch.refinements[0].faces.names == ["hole"] and kirsch.refinements[0].size == 0.001


# ------------------------------------------------------------------ extensions
def test_contract_gaps_are_listed_as_extensions():
    kinds = {c.id: sorted({e.kind for e in c.extensions}) for c in CASES.values() if c.extensions}
    assert kinds == {"nafems_le10": ["edge_support"], "nafems_fv52": ["edge_support"],
                     "nafems_le11": ["temperature_field"]}


def test_edge_supports_hold_only_uz_on_the_stated_edges():
    held = {c.id: {(*e.between, e.ux, e.uy, e.uz) for e in c.extensions if e.kind == "edge_support"} for c in CASES.values()}
    assert held["nafems_le10"] == {("outer_lower", "outer_upper", None, None, 0.0)}
    sides = ("side_x0", "side_x1", "side_y0", "side_y1")
    assert held["nafems_fv52"] == {("bottom", side, None, None, 0.0) for side in sides}


def test_published_cases_use_the_published_materials():
    """E, nu and what else enters the answer, typed again from the cited pages."""
    def material(case_id):
        return CASES[case_id].study.materials[0].material

    for case_id in ("nafems_le1", "nafems_le1_plane_stress_3d", "nafems_le10", "nafems_le11"):
        assert (material(case_id).youngs_modulus, material(case_id).poisson_ratio) == (210e9, 0.3)
    assert material("nafems_le11").thermal_expansion == 2.3e-4
    for case_id in ("nafems_fv32", "nafems_fv52"):
        m = material(case_id)
        assert (m.youngs_modulus, m.poisson_ratio, m.density) == (200e9, 0.3, 8000.0)
    epp = CASES["epp_thick_cylinder"].study
    assert epp.materials[0].material.yield_strength == 240e6 and epp.materials[0].material.plastic_curve is None
    assert not epp.nonlinear.large_deformation and CASES["end_moment_cantilever"].study.nonlinear.large_deformation
    assert material("end_moment_cantilever").poisson_ratio == 0.0


def test_le11_temperature_field_in_kelvin():
    case = api.get_case("nafems_le11")
    (field,) = case.extensions
    assert field.kelvin(1.0, 0.0, 0.0) == pytest.approx(274.15)  # 1 degC at point A
    assert field.kelvin(np.array([0.6, 0.0]), np.array([0.8, 0.0]), np.array([0.5, 1.79])) == pytest.approx(
        [274.65, 274.94])
    assert case.study.reference_temperature == 273.15


def test_end_moment_closes_the_circle_and_turns_the_tip_up():
    case = api.get_case("end_moment_cantilever")
    (load,) = case.study.loads
    assert load.kind == "moment" and load.faces.names == ["tip"] and case.study.solver.extra == {"nl_load_points": [0.5]}
    inertia = 0.01**4 / 12
    assert load.vector == pytest.approx((0.0, -2 * math.pi * 210e9 * inertia / 1.0, 0.0))
    turn = np.cross(load.vector, (1.0, 0.0, 0.0))
    assert turn[2] > 0 and case.target("uz_half").value > 0


def _bent_strip(height: float, curvature: float) -> tuple[float, float]:
    """A solid strip bent to a circle at finite strain (nu = 0, stress = E x Green strain, E = 1), exact through the height.

    A fibre lies at radius r(z): its stretches are ``curvature`` r along the strip and r' through the height. Returns the
    moment per width and the stretch of the middle fibre.
    """
    from scipy.integrate import solve_bvp

    def slope(p):  # r' from the stress through the height: r' (r'^2 - 1) / 2 = p
        g = 1 + p
        for _ in range(20):
            g = g - (g * (g * g - 1) / 2 - p) / ((3 * g * g - 1) / 2)
        return g

    def balance(_, y):
        t = curvature * y[0]
        return np.vstack([slope(y[1]), curvature * t * (t * t - 1) / 2])

    z = np.linspace(-height / 2, height / 2, 41)
    found = solve_bvp(balance, lambda a, b: np.array([a[1], b[1]]), z, np.vstack([1 / curvature + z, 0 * z]), tol=1e-11, max_nodes=9999)
    assert found.success
    z = np.linspace(-height / 2, height / 2, 2001)
    r = found.sol(z)[0]
    t = curvature * r
    return float(np.trapezoid(t * (t * t - 1) / 2 * r, z)), float(curvature * found.sol(0.0)[0])


@pytest.mark.parametrize("fraction", [0.5, 1.0])
def test_a_solid_strip_misses_the_beam_formula_by_the_stated_amount(fraction):
    """What the case text says no mesh can remove: the finite strain of a section 1/100 of the length high."""
    from scipy.optimize import brentq

    from fea.verify.cases.end_moment_cantilever import SOLID_TIP_OFFSET, tip_position

    h, beam = 0.01, 2 * math.pi * fraction  # length 1
    curvature = brentq(lambda k: _bent_strip(h, k)[0] - h**3 / 12 * beam, 0.995 * beam, 1.005 * beam, xtol=1e-12)
    assert curvature / beam - 1 == pytest.approx((beam * h) ** 2 / 2, rel=0.01)
    radius = _bent_strip(h, curvature)[1] / curvature
    ux, uz = tip_position(fraction, 1.0)
    off = (radius * math.sin(curvature) - 1 - ux, radius * (1 - math.cos(curvature)) - uz)
    assert max(abs(v) for v in off) == pytest.approx(SOLID_TIP_OFFSET[0 if fraction == 0.5 else 1], abs=5e-6)


# ------------------------------------------------------------- data validation
def test_tolerance_bands():
    assert api.Tolerance(kind="fail", relative=0.02, absolute=0.5).band(10.0) == 0.5
    assert api.Tolerance(kind="fail", relative=0.02, absolute=0.5).band(-100.0) == 2.0
    with pytest.raises(ValidationError):
        api.Tolerance(kind="fail")
    warn, fail = base.exact_bands(-100.0)
    assert 0 < warn.absolute < fail.absolute


def test_bad_case_data_is_refused():
    case = CASES["cantilever_static"]
    data = case.model_dump()
    with pytest.raises(ValidationError, match="does not match"):
        api.BenchmarkCase.model_validate({**data, "study_type": "modal"})
    with pytest.raises(ValidationError, match="unique"):
        api.BenchmarkCase.model_validate({**data, "targets": [data["targets"][0]] * 2})
    with pytest.raises(ValidationError):
        api.MeshGuidance(sizes=(0.1, 0.2, 0.05))
    with pytest.raises(ValidationError):
        api.LocalSizeHint(sizes=(3, 2, 1))
    with pytest.raises(ValidationError, match="radius"):
        api.LocalSizeHint(near_point=(0, 0, 0), sizes=(3, 2, 1))


def test_importing_the_package_does_not_load_cad():
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys, fea.verify.cases; assert 'build123d' not in sys.modules and 'gmsh' not in sys.modules"
    src = Path(api.__file__).resolve().parents[3]
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(src)}, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr
