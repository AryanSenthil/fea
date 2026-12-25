"""The autofrettage case: its closed form checked numerically, its load history, and runs through the harness.

The case is built here by its module, not looked up in the catalogue, so these tests do not need it listed there.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("build123d")

from scipy.integrate import quad, solve_ivp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.verify import analytic  # noqa: E402
from fea.verify.cases import autofrettage_ring as ring  # noqa: E402

#: The problem data, typed again: bore and outer radius [m], yield stress and peak pressure [Pa], steel.
A, B, Y, P, E, NU = 0.1, 0.2, 240e6, 160e6, 210e9, 0.3
CASE = ring.case()
REF = ring.reference()
C = REF["plastic_radius"]
LAME = P * A**2 / (B**2 - A**2)  # Lame's constant of the elastic ring under the peak pressure


def mises(sr, st, sz=0.0):
    return np.sqrt(0.5 * ((sr - st) ** 2 + (st - sz) ** 2 + (sz - sr) ** 2))


# ------------------------------------------------------------------------------------ the closed form, worked out again
def ring_by_integration(a: float, b: float, sy: float, p: float, youngs: float) -> tuple[float, dict[str, float]]:
    """The plastic radius and the targets of the case without its closed form: the plastic zone is integrated.

    Only three things go in: equilibrium ``d sigma_r / dr = (sigma_t - sigma_r) / r``, the von Mises condition in plane
    stress (``sigma_t`` is its larger root for a given ``sigma_r``) and Lame's elastic ring with a free outside.
    """
    def elastic_constant(c: float) -> float:  # Lame's ring c..b that just yields at its inner edge r = c
        return sy / math.sqrt(1.0 + 3.0 * b**4 / c**4)

    def bore_pressure(c: float) -> float:
        def slope(r, s):
            return [(0.5 * (s[0] + math.sqrt(4.0 * sy**2 - 3.0 * s[0] ** 2)) - s[0]) / r]

        start = elastic_constant(c) * (1.0 - b**2 / c**2)
        return -float(solve_ivp(slope, (c, a), [start], method="DOP853", rtol=1e-13, atol=1e-3).y[0, -1])

    c = brentq(lambda x: bore_pressure(x) - p, a, b, xtol=1e-15, rtol=1e-15)
    ae, k = elastic_constant(c), p * a**2 / (b**2 - a**2)
    hoop_bore = 0.5 * (math.sqrt(4.0 * sy**2 - 3.0 * p**2) - p)  # the yield condition with sigma_r = -p
    return c, {
        "ur_outer_loaded": 2.0 * ae * b / youngs, "hoop_outer_loaded": 2.0 * ae,
        "hoop_plastic_radius_loaded": ae * (1.0 + b**2 / c**2), "hoop_bore_loaded": hoop_bore,
        "plastic_strain_elastic_zone": 0.0, "residual_hoop_bore": hoop_bore - k * (1.0 + b**2 / a**2),
        "residual_hoop_plastic_radius": (ae - k) * (1.0 + b**2 / c**2), "residual_hoop_outer": 2.0 * (ae - k),
        "residual_ur_outer": 2.0 * (ae - k) * b / youngs,
    }


def test_closed_form_agrees_with_an_integration_of_the_plastic_zone():
    c, again = ring_by_integration(A, B, Y, P, E)
    assert C == pytest.approx(c, rel=1e-10)
    assert A < C < B
    assert (C - A) / (B - A) == pytest.approx(0.397, abs=0.001)  # "the inner 40 % of the wall"
    assert {t.name: t.value for t in CASE.targets} == pytest.approx(again, rel=1e-8, abs=1e-12)


def test_reference_is_in_equilibrium_in_both_zones():
    sr, st = REF["radial_stress"], REF["hoop_stress"]
    for lo, hi in ((A, C), (C, B)):
        r = np.linspace(lo, hi, 43)[1:-1]
        step = 1e-6 * r
        slope = (sr(r + step) - sr(r - step)) / (2.0 * step)
        np.testing.assert_allclose(slope, (st(r) - sr(r)) / r, rtol=1e-6)


def test_reference_meets_the_pressure_at_the_bore_and_nothing_at_the_outside():
    sr = REF["radial_stress"]
    assert float(sr(A)) == pytest.approx(-P, rel=1e-12)
    assert float(sr(B)) == pytest.approx(0.0, abs=1e-9 * Y)
    assert REF["yield_onset_pressure"] == pytest.approx(Y * (B**2 - A**2) / math.sqrt(A**4 + 3.0 * B**4), rel=1e-12)
    assert REF["yield_onset_pressure"] < P < REF["limit_pressure"]


def test_reference_is_continuous_at_the_plastic_radius():
    for field in ("radial_stress", "hoop_stress", "residual_radial", "residual_hoop"):
        f = REF[field]
        assert float(f(C * (1 - 1e-12))) == pytest.approx(float(f(C * (1 + 1e-12))), rel=1e-9), field


def test_reference_is_at_yield_in_the_plastic_zone_and_below_it_outside():
    sr, st = REF["radial_stress"], REF["hoop_stress"]
    inside, outside = np.linspace(A, C, 41), np.linspace(C, B, 41)[1:]
    np.testing.assert_allclose(mises(sr(inside), st(inside)), Y, rtol=1e-10)
    assert np.all(mises(sr(outside), st(outside)) < Y)
    assert np.all(np.diff(mises(sr(outside), st(outside))) < 0)  # and falling all the way to the outside


def test_hoop_force_across_the_wall_balances_the_pressure():
    """Cut the ring along a diameter: the hoop stress over the wall carries p a under load and nothing after unloading."""
    for field, force in (("hoop_stress", P * A), ("residual_hoop", 0.0)):
        f = REF[field]
        total = sum(quad(lambda r, f=f: float(f(r)), lo, hi, epsabs=1e-3, epsrel=1e-12)[0] for lo, hi in ((A, C), (C, B)))
        assert total == pytest.approx(force, abs=1e-9 * P * A), field


def test_unloading_is_elastic_and_leaves_the_bore_in_compression():
    r = np.linspace(A, B, 201)
    lame_r, lame_t = LAME * (1.0 - B**2 / r**2), LAME * (1.0 + B**2 / r**2)
    res_r, res_t = REF["residual_radial"](r), REF["residual_hoop"](r)
    np.testing.assert_allclose(res_r, REF["radial_stress"](r) - lame_r, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(res_t, REF["hoop_stress"](r) - lame_t, rtol=1e-12, atol=1e-6)
    assert res_r[0] == pytest.approx(0.0, abs=1e-9 * Y)
    assert res_r[-1] == pytest.approx(0.0, abs=1e-9 * Y)
    # no yield on the way back: the state after unloading lies inside the yield surface at every radius
    left = mises(res_r, res_t)
    assert left.max() == pytest.approx(left[0]) == pytest.approx(-res_t[0])
    assert left.max() < 0.65 * Y
    assert REF["reverse_yield"] == 0.0
    assert res_t[0] < 0.0 < float(REF["residual_hoop"](C))
    # the highest tension that stays is at the plastic radius: the hoop stress rises up to it and falls beyond it
    assert np.all(np.diff(REF["residual_hoop"](np.linspace(A, C, 81))) > 0)
    assert np.all(np.diff(REF["residual_hoop"](np.linspace(C, B, 81))) < 0)


def test_growth_of_the_outside_follows_from_its_hoop_stress():
    """The outside is free and elastic, so its hoop strain u / b is the hoop stress over E, under load and after."""
    assert REF["outer_displacement"] == pytest.approx(B * float(REF["hoop_stress"](B)) / E, rel=1e-12)
    spring_back = 2.0 * LAME * B / E  # Lame's growth of the outside under the peak pressure
    assert ring.residual_outer_displacement() == pytest.approx(REF["outer_displacement"] - spring_back, rel=1e-12)
    # the step from the hoop stress to the displacement is this module's, and the record of that one target says so
    notes = {t.name: t.citation.note for t in CASE.targets}
    assert "residual_outer_displacement" in notes["residual_ur_outer"]
    assert all("residual_outer_displacement" not in note for name, note in notes.items() if name != "residual_ur_outer")


def test_the_plane_strain_form_breaks_the_yield_condition_of_this_material():
    """Why the case has free ends: with held ends the textbook form is over yield next to its own plastic radius."""
    held = analytic.elastic_plastic_cylinder(A, B, Y, pressure=P, criterion="mises", youngs_modulus=E, poisson_ratio=NU,
                                             ends="plane_strain")
    c = held["plastic_radius"]
    sr, st = float(held["radial_stress"](c * (1 + 1e-12))), float(held["hoop_stress"](c * (1 + 1e-12)))
    over = float(mises(sr, st, NU * (sr + st))) / Y  # plane strain: the elastic zone carries nu (sigma_r + sigma_t) along z
    assert over == pytest.approx(math.sqrt(1.0 + (1.0 - 2.0 * NU) ** 2 * c**4 / (3.0 * B**4)), rel=1e-9)
    assert 1.005 < over < 1.008
    assert float(mises(REF["radial_stress"](C), REF["hoop_stress"](C))) == pytest.approx(Y, rel=1e-10)  # free ends: on it


# ------------------------------------------------------------------------------------ the part
def test_points_of_the_part_are_where_the_targets_read():
    points = CASE.expected_geometry().points
    assert points["bore"] == (100.0, 0.0, 5.0) and points["outer"] == (200.0, 0.0, 5.0)
    assert points["plastic_radius"] == pytest.approx((C * 1e3, 0.0, 5.0))
    # the reading that must show no plastic strain: half a coarse element beyond the plastic radius, inside the wall
    assert points["elastic"] == pytest.approx((C * 1e3 + 10.0, 0.0, 5.0)) and points["elastic"][0] < 200.0
    assert CASE.mesh.sizes[0] / 2 == ring.ELASTIC_PROBE == 0.010
    (probe,) = [t.extraction.point for t in CASE.targets if t.name == "plastic_strain_elastic_zone"]
    assert probe == pytest.approx((C + 0.010, 0.0, 0.005))


def test_points_of_another_ring_follow_its_radii():
    """A ring with a bore of 90 mm: every point is that ring's, with the plastic radius of that ring at this pressure."""
    facts = CASE.expected_geometry(inner_radius=90.0)
    c = 1e3 * analytic.elastic_plastic_cylinder(0.09, B, Y, pressure=P, criterion="mises", youngs_modulus=E, poisson_ratio=NU,
                                                ends="plane_stress")["plastic_radius"]
    assert 90.0 < c < C * 1e3 - 20.0  # the thicker wall yields less far: 115.8 mm against 139.7 mm
    expected = {"bore": (90.0, 0.0, 5.0), "plastic_radius": (c, 0.0, 5.0), "elastic": (c + 10.0, 0.0, 5.0),
                "outer": (200.0, 0.0, 5.0)}
    assert set(facts.points) == set(expected)
    for name, point in expected.items():
        assert facts.points[name] == pytest.approx(point), name
    assert facts.volume == pytest.approx(math.pi / 4 * (200.0**2 - 90.0**2) * 10.0)
    # a ring that cannot carry the peak pressure has no plastic radius to point at, and says so
    with pytest.raises(InputError, match="limit pressure"):
        CASE.expected_geometry(inner_radius=120.0)


# ------------------------------------------------------------------------------------ the study
def test_load_history_is_the_smooth_step_in_straight_pieces():
    (history,) = CASE.study.amplitudes
    t, share = np.array(history.points).T
    assert np.all(np.diff(t) > 0) and t[0] == 0.0 and t[-1] == CASE.study.transient.duration == ring.DURATION
    n = ring.RAMP_PIECES
    assert n == 64 and len(t) == 2 * (n + 1) + 1
    s = np.arange(n + 1) / n
    cubic = 3 * s**2 - 2 * s**3
    # the rise meets the cubic at the end of every piece, the fall is its mirror image, and the two holds are flat
    np.testing.assert_allclose(t[: n + 1], s * ring.RAMP, rtol=0, atol=1e-15)
    np.testing.assert_allclose(share[: n + 1], cubic, rtol=0, atol=1e-15)
    np.testing.assert_allclose(t[n + 1 : 2 * n + 2], ring.RAMP + ring.HOLD + s * ring.RAMP, rtol=0, atol=1e-15)
    np.testing.assert_allclose(share[n + 1 : 2 * n + 2], 1.0 - cubic, rtol=0, atol=1e-15)
    assert share[n] == share[n + 1] == 1.0 and share[2 * n + 1] == share[-1] == 0.0
    # between its points a history is straight, so the rate of loading changes in steps; in units of 1 / RAMP it
    # starts and ends at 0.046, is 1.5 at most, and changes by at most 0.091 from one piece to the next
    rate = np.diff(cubic) * n
    assert rate[0] == pytest.approx(rate[-1]) == pytest.approx(0.0464, abs=1e-4)
    assert rate.max() == pytest.approx(1.4995, abs=1e-4)
    assert np.abs(np.diff(rate)).max() == pytest.approx(0.0908, abs=1e-4)
    coarse = np.diff(np.array(ring.load_history(pieces=16).points)[:17, 1]) * 16  # the 16 pieces the case text compares with
    assert coarse[0] == pytest.approx(0.1797, abs=1e-4) and np.abs(np.diff(coarse)).max() == pytest.approx(0.3281, abs=1e-4)
    (load,) = CASE.study.loads
    assert load.amplitude == history.name == ring.HISTORY and load.magnitude == P


def test_targets_are_read_at_stored_times():
    step = CASE.study.transient.output_interval
    loaded = ring.RAMP + ring.HOLD
    assert step == pytest.approx(ring.HOLD / 2)
    assert loaded / step == pytest.approx(round(loaded / step), abs=1e-9)
    assert CASE.study.transient.duration / step == pytest.approx(ring.OUTPUTS, abs=1e-9)
    when = {t.name: t.extraction.at for t in CASE.targets}
    assert {name for name, at in when.items() if at == "last"} == {n for n in when if n.startswith("residual_")}
    assert {at for name, at in when.items() if not name.startswith("residual_")} == {loaded}


def test_study_is_the_event_the_closed_form_is_for():
    study = CASE.study
    assert study.type.value == "quasi_static" and study.transient.scheme == "explicit"
    assert study.nonlinear.large_deformation and study.nonlinear.plasticity and study.nonlinear.pressure == "dead"
    assert sorted(name for s in study.supports for name in s.faces.names) == ["end_z0", "sym_x", "sym_y"]  # end_z1 is free
    (assigned,) = study.materials
    assert (assigned.material.youngs_modulus, assigned.material.poisson_ratio, assigned.material.yield_strength) == (E, NU, Y)
    assert assigned.material.plastic_curve is None  # no hardening
    assert ring.PARAMS == {"inner_radius": A * 1e3, "outer_radius": B * 1e3, "height": 10.0}
    # the event: ramps of 16 ms and holds of 1 ms, in steps of 0.2 microseconds
    assert (ring.RAMP, ring.HOLD) == (16e-3, 1e-3) and study.transient.duration == pytest.approx(34e-3)
    assert study.solver.extra == {"explicit_quasi_static_steps": 170_000}
    assert study.transient.duration / study.solver.extra["explicit_quasi_static_steps"] == pytest.approx(ring.TIME_STEP) == 2.0e-7


def test_case_passes_the_check_before_a_run(tmp_path):
    """The check every study of the app gets before it runs, on the imported part: nothing may block the case."""
    from fea.core.study import resolve_study
    from fea.core.workspace import Workspace
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step
    from fea.studies.preflight import blocking, check_study

    model = import_step(CASE.build_geometry(tmp_path / "step"), Workspace(tmp_path / "ws").ensure(), name=CASE.id)
    faces, bodies = resolver_for(model)
    found = check_study(resolve_study(CASE.study_for("coarse"), faces, bodies), geometry=model)
    assert found
    assert not [(c.name, c.message) for c in blocking(found)]


# ------------------------------------------------------------------------------------ runs through the harness
LOADED = ring.RAMP + ring.HOLD
LEVELS = ("coarse", "medium", "fine")
_KEPT: dict[tuple[str, str, int], tuple] = {}


def _slower(case, times: int):
    """The case with every time of its event ``times`` as long, at the same time step, read after unloading only.

    The harness takes the targets of a listed case from verify/targets.yaml, with the times written there. A reading
    under load would then be taken at the case's own time, in the middle of the longer ramp, so the copy keeps only
    the targets that read the last result; a test that needs the state under load reads it from the result.
    """
    study = case.study
    (history,) = study.amplitudes
    transient = study.transient
    study = study.model_copy(update={
        "amplitudes": [history.model_copy(update={"points": [(t * times, share) for t, share in history.points]})],
        "transient": transient.model_copy(update={"duration": transient.duration * times,
                                                  "output_interval": transient.output_interval * times}),
        "solver": study.solver.model_copy(update={"extra": {"explicit_quasi_static_steps": ring.STEPS * times}})})
    return case.model_copy(update={"study": study, "targets": [t for t in case.targets if t.extraction.at == "last"]})


def _run(level: str, tmp_path_factory, pressure: str = "dead", times: int = 1):
    """The case on the explicit engine, once per mesh level, kind of pressure and length of the event: (report, mesh, result)."""
    from fea.verify import harness

    key = (level, pressure, times)
    if key not in _KEPT:
        seen = {}

        def runner(mesh, study, materials, **options):
            seen["mesh"] = mesh
            seen["result"] = harness.DEFAULT_RUNNERS["inhouse"](mesh, study, materials, **options)
            return seen["result"]

        case = CASE if times == 1 else _slower(CASE, times)
        study = case.study.model_copy(update={"nonlinear": case.study.nonlinear.model_copy(update={"pressure": pressure})})
        report = harness.run_case(case.model_copy(update={"study": study}),
                                  workdir=tmp_path_factory.mktemp(f"{level}_{pressure}_{times}"), backends=("inhouse",),
                                  levels=(level,), integration=("standard",), runners={"inhouse": runner})
        assert [m.status for m in report.meshes] == ["meshed"], report.meshes[0].reason
        assert [r.status for r in report.runs] == ["ran"], report.runs[0].reason
        _KEPT[key] = (report, seen["mesh"], seen["result"])
    return _KEPT[key]


def _step(result, time: float):
    """The stored step at a time of the event."""
    (step,) = [s for s in result.steps if abs(float(s.value) - time) < 1e-9]
    return step


def _radial(mesh, step, radius: float) -> float:
    """Mean radial displacement of the nodes on the cylinder of a radius (the bore or the outside)."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    r = np.hypot(x, y)
    on = np.abs(r - radius) < 1e-6
    u = np.asarray(step.node_fields["displacement"])
    return float(((u[on, 0] * x[on] + u[on, 1] * y[on]) / r[on]).mean())


@pytest.mark.gpu
@pytest.mark.parametrize("level", LEVELS)
def test_case_meets_its_targets_on_the_explicit_engine(level, tmp_path_factory):
    report, _, result = _run(level, tmp_path_factory)
    assert not report.runs[0].failed_checks
    bad = {r.target: (r.value, r.reference, r.fail_band, r.reason) for r in report.results if r.verdict != "pass"}
    assert not bad
    assert len(report.results) == len(CASE.targets) == 9
    # the reading at the kink of the hoop stress is the one that comes near its band (measured: -1.0, -5.6 and -3.6 %)
    assert {r.target for r in report.results if r.warn} <= {"residual_hoop_plastic_radius"}
    # half a coarse element beyond the plastic radius no node has yielded: the reading is 0 to the last digit on all three
    assert {r.target: r.value for r in report.results}["plastic_strain_elastic_zone"] == 0.0
    summary = result.summary
    assert summary["pressure"] == "dead"
    # the time step is the one asked for, and holding it adds little mass: 0.14, 0.55 and 8.4 % measured
    assert ring.STEPS <= summary["time_steps"] < 1.01 * ring.STEPS
    assert summary["mass_added"] < 0.09 * summary["mass"]
    # The share of kinetic energy says how fast the event is; it goes with 1 / ramp^2. Whether that is slow enough for
    # a target is another question, which the test with doubled ramps answers. Measured 6.2e-5, 6.3e-5 and 6.8e-5; the
    # limit is one and a half times the largest, so ramps a fifth shorter trip it
    assert summary["kinetic_energy_share"] < 1.0e-4
    assert summary["energy_balance_error"] < 0.001  # measured: 0.038 % on all three
    assert [round(float(s.value) / CASE.study.transient.output_interval) for s in result.steps] == list(range(ring.OUTPUTS + 1))
    # the nodes carry no more than the material can (240.02 MPa measured), and what stays is highest at the bore, where
    # the closed form leaves 150.7 MPa of hoop stress alone (measured: 149.5, 150.1 and 150.5 MPa)
    assert summary["max_von_mises_over_time"] == pytest.approx(Y, rel=1e-3)
    assert summary["yield_limit"]["peak_stress_source"] == "integration_points"
    assert summary["max_von_mises"] == pytest.approx(-float(REF["residual_hoop"](A)), rel=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize("level", LEVELS)
def test_plastic_zone_ends_at_the_plastic_radius(level, tmp_path_factory):
    """The largest radius with plastic strain at the peak pressure, to half an element (nodal values spread that far)."""
    _, mesh, result = _run(level, tmp_path_factory)
    plastic = np.asarray(_step(result, LOADED).node_fields["plastic_strain"])
    r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    yielded = plastic > ring.TOL_NO_PLASTIC_STRAIN * Y / E
    size = CASE.mesh.sizes[LEVELS.index(level)]
    assert abs(r[yielded].max() - C) < 0.5 * size  # measured: 3.7, 2.1 and 1.0 mm beyond it, of 10, 6.7 and 3.3 mm
    # no node beyond the reading of the target carries any plastic strain (the last one that does: 4.6, 3.5, 1.8 mm beyond c)
    assert r[plastic > 0].max() < C + ring.ELASTIC_PROBE
    assert r[int(np.argmax(plastic))] == pytest.approx(A, abs=1e-6)  # the bore has yielded most
    assert np.all(np.asarray(result.steps[-1].node_fields["plastic_strain"]) == plastic)  # and nothing yields on the way back


@pytest.mark.gpu
def test_ring_is_at_rest_at_the_end_of_each_hold(tmp_path_factory):
    """No ringing: over the second half of each hold the outside moves by less than 0.001 % of its growth under load."""
    _, mesh, result = _run("medium", tmp_path_factory)
    half = CASE.study.transient.output_interval
    peak = _radial(mesh, _step(result, LOADED), B)
    for end in (LOADED, ring.DURATION):  # measured: 7.3e-7 and 3.0e-7 of the growth under load
        assert abs(_radial(mesh, _step(result, end), B) - _radial(mesh, _step(result, end - half), B)) < 1e-5 * peak


@pytest.mark.gpu
@pytest.mark.slow
def test_event_twice_as_slow_leaves_the_same_growth(tmp_path_factory):
    """Slow enough for its most sensitive target: every time of the event doubled, at the same time step.

    The growth of the outside that stays is the target that feels the speed of the event most (see the traps of the
    case). It may change by a twentieth of its band; the growth under load by a hundredth of the same share (1 %).
    """
    report, mesh, result = _run("medium", tmp_path_factory)
    slower_report, slower_mesh, slower = _run("medium", tmp_path_factory, times=2)
    assert slower.summary["time_steps"] == pytest.approx(2 * result.summary["time_steps"], rel=0.01)
    assert [round(float(s.value) * 1e3) for s in slower.steps] == list(range(2 * round(ring.DURATION * 1e3) + 1))  # every ms
    was, now = ({r.target: r for r in rep.results} for rep in (report, slower_report))
    assert set(now) == {name for name in was if name.startswith("residual_")} and len(now) == 4
    assert not [name for name, r in now.items() if r.verdict != "pass"]
    # measured: 0.045 % above the closed form with the case's event, 0.034 % with the doubled one: 1.1 % of the band
    stays = "residual_ur_outer"
    assert abs(now[stays].value - was[stays].value) < 0.05 * was[stays].fail_band
    # the other three that stay, hoop stresses, move by less than 0.01 % of their closed forms (measured); held to 0.05 %
    for name in set(now) - {stays}:
        assert abs(now[name].value - was[name].value) < 5e-4 * abs(was[name].reference), name
    # under load, at the end of the hold at the peak of each event: the mean growth of the outside (measured: 0.0014 %
    # of the closed form apart)
    loaded, slower_loaded = _radial(mesh, _step(result, LOADED), B), _radial(slower_mesh, _step(slower, 2 * LOADED), B)
    assert abs(slower_loaded - loaded) < 0.01 * 0.01 * REF["outer_displacement"]
    # and the kinetic energy is a quarter, as it must be at half the speed (measured: 1.5e-5 of 6.3e-5)
    assert slower.summary["kinetic_energy_share"] == pytest.approx(result.summary["kinetic_energy_share"] / 4, rel=0.2)


@pytest.mark.gpu
def test_pressure_that_follows_the_bore_loads_the_ring_more(tmp_path_factory):
    """What large deformation does to the comparison, and why the case states a dead pressure.

    A pressure that follows the bore acts on the grown bore: the load is larger by the growth of the bore's area. The
    closed form at that larger pressure says how much more the outside then grows, and how much more of it stays.
    """
    _, mesh, dead = _run("medium", tmp_path_factory)
    _, _, follower = _run("medium", tmp_path_factory, pressure="follower")
    assert follower.summary["pressure"] == "follower"
    h = ring.PARAMS["height"] * 1e-3
    step = _step(follower, LOADED)
    top_of_bore = (np.abs(np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1]) - A) < 1e-6) & (np.abs(mesh.nodes[:, 2] - h) < 1e-9)
    thickness_strain = float(np.asarray(step.node_fields["displacement"])[top_of_bore, 2].mean()) / h
    area = _radial(mesh, step, A) / A + thickness_strain
    assert area == pytest.approx(0.0020, abs=0.0002)  # the bore's area has grown by 0.20 %
    more = analytic.elastic_plastic_cylinder(A, B, Y, pressure=P * (1 + area), criterion="mises", youngs_modulus=E,
                                             poisson_ratio=NU, ends="plane_stress")["outer_displacement"]
    stays, more_stays = ring.residual_outer_displacement(), more - 2.0 * LAME * (1 + area) * B / E
    for when, expected in ((LOADED, more / REF["outer_displacement"] - 1.0), (ring.DURATION, more_stays / stays - 1.0)):
        measured = _radial(mesh, _step(follower, when), B) / _radial(mesh, _step(dead, when), B) - 1.0
        assert measured == pytest.approx(expected, rel=0.05)  # measured 0.45 % and 1.6 %, as expected
    assert expected > 0.01  # more than the 1 % band of a displacement: the growth that stays would miss with this pressure


# ------------------------------------------------------------------------------------ a second code
_CALCULIX: dict[bool, dict] = {}


def _static_copy(*, large_deformation: bool):
    """The study as CalculiX can run it: solved statically, with small strains or with a pressure that follows.

    A static solve does not feel the speed of the event, so the copy keeps the loads and drops what only the explicit
    run needs: 8 pieces per ramp for 64, and results at the two times the targets read for 68. CalculiX ends an
    increment at every point of the history and at every result, so this is what its run time goes with: 12 s a run
    here, against 32 s with 16 pieces and 20 results, which moved no figure of these tests by more than 0.03 % of the
    closed form.
    """
    study = CASE.study
    nonlinear = study.nonlinear.model_copy(
        update={"large_deformation": True, "pressure": "follower"} if large_deformation else {"large_deformation": False})
    transient = study.transient.model_copy(update={"scheme": "implicit", "rayleigh_alpha": 0.0, "output_interval": LOADED})
    return study.model_copy(update={"amplitudes": [ring.load_history(pieces=8)], "transient": transient, "nonlinear": nonlinear})


def _with_calculix(tmp_path_factory, *, large_deformation: bool) -> dict:
    """The static copy on the medium mesh in CalculiX, once per kind: its results by target."""
    from fea.verify import harness

    if large_deformation not in _CALCULIX:
        case = CASE.model_copy(update={"study": _static_copy(large_deformation=large_deformation)})
        report = harness.run_case(case, workdir=tmp_path_factory.mktemp(f"ccx_{large_deformation}"), backends=("ccx",),
                                  levels=("medium",))
        assert [r.status for r in report.runs] == ["ran"], report.runs[0].reason
        _CALCULIX[large_deformation] = {r.target: r for r in report.results}
    return _CALCULIX[large_deformation]


@pytest.mark.ccx
def test_calculix_with_small_strains_agrees_with_the_closed_form(tmp_path_factory):
    """A second code, statically and with small strains, which is what the closed form is for."""
    results = _with_calculix(tmp_path_factory, large_deformation=False)
    assert not {name: (r.value, r.reference, r.fail_band, r.reason) for name, r in results.items() if r.verdict != "pass"}
    assert abs(results["ur_outer_loaded"].relative_error) < 1e-3  # measured: -0.010 %
    assert abs(results["residual_ur_outer"].relative_error) < 2e-3  # measured: -0.044 %
    # the kink of the hoop stress reads low here as well (measured: -0.93 % under load, -5.4 % after unloading)
    assert results["hoop_plastic_radius_loaded"].relative_error == pytest.approx(-0.0093, abs=0.002)
    assert results["residual_hoop_plastic_radius"].relative_error == pytest.approx(-0.054, abs=0.005)


@pytest.mark.ccx
def test_calculix_with_large_deformation_has_a_pressure_that_follows(tmp_path_factory):
    """The figures the case's text gives for CalculiX: large deformation with a following pressure, the only kind it has.

    Its growth of the outside is compared with its own small-strain run and with the closed form, under load and after
    unloading. Both differences are mostly the following pressure (0.45 % and 1.6 % by the closed form at the larger
    load), and the second one is more than the band of the target: that is why the case states a dead pressure.
    """
    small = _with_calculix(tmp_path_factory, large_deformation=False)
    large = _with_calculix(tmp_path_factory, large_deformation=True)
    more = {name: large[name].value / small[name].value - 1.0 for name in ("ur_outer_loaded", "residual_ur_outer")}
    assert more["ur_outer_loaded"] == pytest.approx(0.0058, abs=0.0003)  # measured: 0.578 %
    assert more["residual_ur_outer"] == pytest.approx(0.0162, abs=0.0005)  # measured: 1.618 %
    assert large["ur_outer_loaded"].relative_error == pytest.approx(0.0057, abs=0.0003)  # measured: 0.568 %
    assert large["residual_ur_outer"].relative_error == pytest.approx(0.0157, abs=0.0005)  # measured: 1.573 %
    assert large["residual_ur_outer"].verdict == "miss" and large["ur_outer_loaded"].verdict == "pass"


@pytest.mark.ccx
def test_calculix_refuses_the_case_as_written(tmp_path):
    """CalculiX has no dead pressure with large deformation, and says so: the case runs on the explicit engine only."""
    from fea.verify import harness

    report = harness.run_case(CASE, workdir=tmp_path, backends=("ccx",), levels=("medium",))
    assert [r.status for r in report.runs] == ["refused"]
    assert "its pressure always follows the deformed face" in report.runs[0].reason
    assert {r.verdict for r in report.results} == {"not_run"}
