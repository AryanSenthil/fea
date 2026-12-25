"""The impact cases: targets derived again from first principles, the times they are read at, and runs through the harness."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("build123d")

from test_impact_references import _bars_fe, _hertz_ode, _taylor_rod  # noqa: E402

from fea.verify.cases import _impact_block as blk  # noqa: E402
from fea.verify.cases import cases_for  # noqa: E402

G = 9.80665
CASES = {c.id: c for c in cases_for("dynamic")}
IDS = ("impact_bar_wall", "impact_two_bars_equal", "impact_two_bars_unequal", "impact_hertz_sphere", "impact_hertz_sphere_points",
       "impact_ball_drop", "impact_sliding_block", "impact_block_slope_holds", "impact_block_slope_slides", "impact_taylor_bar")
#: The one case that names a contact method: an engine key and no physics.
AT_POINTS = "impact_hertz_sphere_points"
each_case = pytest.mark.parametrize("name", IDS)


# ------------------------------------------------------------------------------------ targets, typed again
def _wall_targets() -> dict[str, float]:
    E, rho, v, L, A = 210e9, 7850.0, 2.0, 0.1, 1e-4
    c = math.sqrt(E / rho)
    return {
        "stress_xx_middle_loaded": -rho * c * v, "stress_xx_middle_released": 0.0,
        "free_end_ux_at_transit": -v * L / c, "free_end_ux_after_rebound": v * L / c,
        "wall_force": rho * c * v * A, "contact_time": 2 * L / c, "rebound_speed": v, "wall_impulse": 2 * rho * A * L * v,
    }


def _equal_bar_targets() -> dict[str, float]:
    E, rho, v, L, A = 210e9, 7850.0, 4.0, 0.1, 1e-4
    c = math.sqrt(E / rho)
    T = L / c
    # the struck bar's far end starts at T and moves at v; the run lasts 4 T; the striker's far end moves at v until T
    return {
        "striker_stress_xx_first_plateau": -rho * c * v / 2, "target_stress_xx_first_plateau": -rho * c * v / 2,
        "striker_free_end_ux_final": v * T, "target_free_end_ux_final": 3 * v * T,
        "striker_final_speed": 0.0, "target_final_speed": v, "restitution": 1.0, "contact_time": 2 * T,
        "first_contact_force": -rho * c * v / 2 * A, "striker_final_energy": 0.0, "target_final_energy": rho * A * L * v * v / 2,
    }


def _unequal_bar_targets() -> dict[str, float]:
    """By the one-dimensional bar model of the reference tests: 400 elements a bar, good to about a percent."""
    A, v = 1e-4, 4.0
    c1, c2 = math.sqrt(210e9 / 7850.0), math.sqrt(70e9 / 2700.0)
    z1, z2, t1, t2 = 7850.0 * c1 * A, 2700.0 * c2 * A, 0.05 / c1, 0.15 / c2
    end = CASES["impact_two_bars_unequal"].study.transient.duration
    fe = _bars_fe(z1, t1, v, z2, t2, 0.0, n=400, t_end=end * (1 + 1e-9), probes=(end * (1 - 1e-4),))
    (snap,) = fe["snaps"].values()
    force = z1 * z2 * v / (z1 + z2)
    return {
        "striker_stress_xx_first_plateau": -force / A, "target_stress_xx_first_plateau": -force / A,
        "striker_free_end_ux_final": float(snap["ua"][0]), "target_free_end_ux_final": float(snap["ub"][-1]),
        "striker_final_speed": fe["V1"], "target_final_speed": fe["V2"], "restitution": (fe["V2"] - fe["V1"]) / v,
        "contact_time": fe["force_end"], "first_contact_force": -force,
        "striker_final_energy": z1 * t1 * fe["V1"] ** 2 / 2 + fe["vib1"],  # Z L / c = rho A L, the mass
        "target_final_energy": z2 * t2 * fe["V2"] ** 2 / 2 + fe["vib2"],
    }


def _hertz_event(E: float, nu: float, rho: float, R: float, v: float) -> dict[str, float]:
    """A ball on a rigid plane as a mass on the Hertz spring, integrated in time."""
    es, m = E / (1 - nu * nu), 4 / 3 * math.pi * rho * R**3
    K = 4 / 3 * es * math.sqrt(R)
    guess = 3.0 * (m / (K * math.sqrt(v))) ** 0.4  # about the contact time
    t = np.linspace(0.0, 1.5 * guess, 400001)
    depth, _ = _hertz_ode(K, m, v, 1.5 * guess).sol(t)
    left = t[(depth <= 0) & (t > 0.2 * guess)][0]
    d = float(depth.max())
    return {"d": d, "t": float(left), "F": K * d**1.5, "p": 2 * es / math.pi * math.sqrt(d / R), "m": m}


def _hertz_targets() -> dict[str, float]:
    v = 5.0
    hit = _hertz_event(210e9, 0.3, 7850.0, 0.010, v)
    return {
        "contact_szz_at_peak": -hit["p"], "top_uz_after_rebound": v * hit["t"],
        "peak_floor_force": hit["F"] / 4, "contact_time": hit["t"], "peak_approach": -hit["d"], "rebound_speed": v,
        "floor_impulse": 2 * hit["m"] * v / 4,
    }


def _drop_targets() -> dict[str, float]:
    h = 0.005
    fall, v = math.sqrt(2 * h / G), math.sqrt(2 * G * h)
    hit = _hertz_event(50e6, 0.4, 1000.0, 0.010, v)
    apex = 2 * fall + hit["t"]
    read = round(apex / (fall / 64)) * fall / 64
    return {
        "centre_uz_half_fall": -h / 4, "centre_uz_at_touch": -h, "centre_uz_at_apex": -G * (read - apex) ** 2 / 2,
        "first_touch_time": fall, "impact_speed": v, "restitution": 1.0, "bottom_uz_highest_after_bounce": 0.0,
        "contact_time": hit["t"],
        "peak_floor_force": hit["F"] / 4,
    }


def _stop_targets() -> dict[str, float]:
    v, mu, m = 0.3, 0.5, 1000.0 * 0.040 * 0.020 * 0.010
    stop = v * v / (2 * mu * G)
    return {
        "centre_ux_half_way": 0.75 * stop, "centre_ux_at_rest": stop, "stopping_time": 0.95 * v / (mu * G),  # above 5 % of the start speed
        "friction_force": -mu * m * G, "normal_force": m * G, "friction_work": m * v * v / 2,
    }


def _held_targets() -> dict[str, float]:
    m, angle = 0.008, math.atan(0.2) - math.radians(5.0)
    assert math.tan(angle) < 0.2
    return {"centre_ux_held": 0.0, "holding_friction_force": -m * G * math.sin(angle), "normal_force": m * G * math.cos(angle)}


def _slope_motion(mu: float, angle: float, ramp: float, t_end: float, n: int = 600_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A rigid block from rest under Coulomb friction while gravity grows over ``ramp``: small steps, midpoint rule."""
    dt = t_end / n
    on = np.minimum((np.arange(n) + 0.5) * dt / ramp, 1.0)
    pull, grip = on * G * math.sin(angle), on * mu * G * math.cos(angle)
    v = np.concatenate([[0.0], np.cumsum(np.maximum(pull - grip, 0.0) * dt)])
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    return np.linspace(0.0, t_end, n + 1), x, v


def _slope_targets() -> dict[str, float]:
    m, mu, angle = 0.008, 0.2, math.atan(0.2) + math.radians(5.0)
    _, x, v = _slope_motion(mu, angle, 0.010, 0.060)
    return {
        "centre_ux_half_time": float(x[x.size // 2]), "centre_ux_final": float(x[-1]), "final_speed": float(v[-1]),
        "friction_force": -mu * m * G * math.cos(angle),
    }


def _taylor_targets() -> dict[str, float]:
    total, _, _ = _taylor_rod(8930.0 * 227.0**2 / 400e6)
    return {"length_change": (total - 1) * 32.4e-3}


#: Case -> (independent numbers, relative tolerance, absolute tolerance as a share of the largest number of the same unit).
EXPECTED = {
    "impact_bar_wall": (_wall_targets, 1e-12, 1e-12),
    "impact_two_bars_equal": (_equal_bar_targets, 1e-9, 1e-9),
    "impact_two_bars_unequal": (_unequal_bar_targets, 0.012, 0.01),
    "impact_hertz_sphere": (_hertz_targets, 2e-5, 1e-9),
    "impact_hertz_sphere_points": (_hertz_targets, 2e-5, 1e-9),
    "impact_ball_drop": (_drop_targets, 2e-5, 2e-6),
    "impact_sliding_block": (_stop_targets, 1e-12, 1e-12),
    "impact_block_slope_holds": (_held_targets, 1e-12, 1e-12),
    "impact_block_slope_slides": (_slope_targets, 1e-8, 1e-9),
    "impact_taylor_bar": (_taylor_targets, 1e-6, 1e-9),
}


@each_case
def test_every_number_of_the_case_is_derived_again(name):
    build, rel, share = EXPECTED[name]
    want, targets = build(), {t.name: t for t in CASES[name].targets}
    assert set(targets) == set(want)
    for key, target in targets.items():
        scale = max(abs(t.value) for t in targets.values() if t.unit == target.unit)
        assert target.value == pytest.approx(want[key], rel=rel, abs=share * scale + 1e-300), key


# ------------------------------------------------------------------------------------ what is read, and when
def test_the_cases_are_registered_in_order():
    assert tuple(CASES) == IDS == tuple(EXPECTED)


@each_case
def test_study_is_explicit_and_keeps_its_physics_out_of_the_engine_keys(name):
    study = CASES[name].study
    assert study.transient.scheme == "explicit" and study.initial_velocity or study.loads
    method = {"explicit_contact_scheme"} if name == AT_POINTS else set()  # how contact is computed is no physics either
    assert set(study.solver.extra) <= {"explicit_energy_interval"} | method, "how often to record is no physics; walls and velocities are"


def _parts(rule) -> list:
    """The rule and the single readings inside it."""
    return [rule, *(x for x in (getattr(rule, part, None) for part in ("series", "of", "minus", "over")) if hasattr(x, "kind"))]


@each_case
def test_targets_are_read_at_times_the_run_writes(name):
    case, study = CASES[name], CASES[name].study.transient
    assert study.duration / study.output_interval == pytest.approx(round(study.duration / study.output_interval), abs=1e-9)
    bodies = set(case.expected_geometry().bodies)
    for target in case.targets:
        for rule in _parts(target.extraction):
            at = rule.at if rule.kind == "point" else getattr(rule, "time", None)
            if at not in (None, "last"):
                assert 0 < at <= study.duration * (1 + 1e-12)
                k = at / study.output_interval
                between_outputs = (name, target.name) == ("impact_ball_drop", "restitution") and at == target.extraction.over.time
                assert between_outputs or k == pytest.approx(round(k), abs=1e-9), target.name
            if rule.kind == "history":
                assert 0 <= (rule.since or 0.0) < (rule.until or study.duration) <= study.duration
                assert rule.of is None or rule.of in bodies
            if rule.kind == "body_mean":
                assert set(rule.bodies.names) <= bodies


def test_the_drop_compares_speeds_at_equal_times_from_the_middle_of_the_contact():
    case = CASES["impact_ball_drop"]
    step, rule = case.study.transient.output_interval, case.target("restitution").extraction
    fall, contact = math.sqrt(2 * 0.005 / G), _hertz_event(50e6, 0.4, 1000.0, 0.010, math.sqrt(2 * G * 0.005))["t"]
    before, after = rule.over.time, rule.of.time
    assert (before + after) / 2 == pytest.approx(fall + contact / 2, rel=1e-6)
    assert after - step > fall + contact, "the output before the late one must be in free flight too"
    assert math.ceil(before / step) * step <= fall * (1 + 1e-12), "linear between two outputs of the fall: exact for a free fall"
    assert case.study.solver.extra["explicit_energy_interval"] == pytest.approx(contact / 40, rel=1e-4)


@pytest.mark.parametrize("name", ["impact_bar_wall", "impact_two_bars_equal", "impact_two_bars_unequal"])
def test_plateau_forces_are_averaged_inside_the_plateau(name):
    case = CASES[name]
    lengths = [v * 1e-3 for k, v in case.geometry.params.items() if k.startswith("length")]
    speeds = [math.sqrt(m.material.youngs_modulus / m.material.density) for m in case.study.materials]
    plateau = 2 * min(x / c for x, c in zip(lengths, speeds * (len(lengths) // len(speeds)), strict=True))
    rule = case.target("wall_force" if name == "impact_bar_wall" else "first_contact_force").extraction
    assert (rule.since, rule.until) == pytest.approx((0.1 * plateau, 0.9 * plateau), rel=1e-12)


@pytest.mark.parametrize("name", ["impact_bar_wall", "impact_two_bars_equal", "impact_two_bars_unequal"])
def test_bar_stresses_are_read_between_wave_fronts(name):
    """A stress read on a front does not converge: every front must be some way off, whether theory has a step there or not."""
    case, params = CASES[name], CASES[name].geometry.params
    speeds = {m.material.name: math.sqrt(m.material.youngs_modulus / m.material.density) for m in case.study.materials}
    c = list(speeds.values())
    bars = [("stress_xx", params["length"] * 1e-3 / c[0], params["length"] * 1e-3 / c[0])] if name == "impact_bar_wall" else [
        ("striker", params["length_1"] * 1e-3 / c[0], None), ("target", params["length_2"] * 1e-3 / c[-1], None)]
    for prefix, transit, _ in bars:
        for target in case.targets:
            if getattr(target.extraction, "field", None) == "stress" and target.name.startswith(prefix):
                at = target.extraction.at / transit  # fronts of the bar's own waves pass its middle at 1/2, 3/2, 5/2 ...
                assert abs(at - math.floor(at) - 0.5) > 0.15, target.name


def test_the_ramp_formula_of_the_slope_cases():
    for angle, mu in ((0.3, 0.2), (0.6, 0.5)):
        accel = G * (math.sin(angle) - mu * math.cos(angle))
        t, x, v = _slope_motion(mu, angle, blk.RAMP, 0.05)
        for at in (blk.RAMP, 0.02, 0.05):
            i = int(np.argmin(np.abs(t - at)))
            assert blk.ramped_slide(accel, float(t[i])) == pytest.approx((x[i], v[i]), rel=1e-7)
    with pytest.raises(ValueError, match="ramp"):
        blk.ramped_slide(1.0, 0.5 * blk.RAMP)


# ------------------------------------------------------------------------------------ the check before a run
@each_case
def test_case_passes_the_check_before_a_run(name, tmp_path):
    """The check every study of the app gets before it runs, on the imported part: nothing may block the case."""
    from fea.core.study import resolve_study
    from fea.core.workspace import Workspace
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step
    from fea.studies.preflight import blocking, check_study

    case = CASES[name]
    model = import_step(case.build_geometry(tmp_path / "step"), Workspace(tmp_path / "ws").ensure(), name=name)
    faces, bodies = resolver_for(model)
    found = check_study(resolve_study(case.study_for("coarse"), faces, bodies), geometry=model)
    assert found
    assert not [(c.name, c.message) for c in blocking(found)]


# ------------------------------------------------------------------------------------ runs through the harness
def _run(case, tmp_path, level="coarse"):
    from fea.verify.harness import run_case

    return run_case(case, workdir=tmp_path, backends=("inhouse",), levels=(level,), integration=("standard",))


@pytest.mark.gpu
@each_case
def test_case_meshes_and_starts(name, tmp_path):
    """Import, coarse mesh and the first two outputs of the event, through the same path as a full run."""
    case = CASES[name]
    step = case.study.transient.output_interval
    study = case.study.model_copy(update={"transient": case.study.transient.model_copy(update={"duration": 2 * step})})
    report = _run(case.model_copy(update={"study": study}), tmp_path)
    assert [m.status for m in report.meshes] == ["meshed"], report.meshes[0].reason
    assert [r.status for r in report.runs] == ["ran"], report.runs[0].reason


def _meets_every_target(name, level, tmp_path):
    """Every number of the case in its band. An energy of one body stays open while the engine records only model totals."""
    report = _run(CASES[name], tmp_path, level)
    assert report.runs[0].status == "ran", report.runs[0].reason
    bad = {r.target: (r.value, r.reference, r.fail_band, r.reason) for r in report.results if r.verdict != "pass"}
    unstored = {k for k, (value, *_, why) in bad.items() if value is None and "summary['body_energy_history'] is missing" in why}
    assert unstored <= {"striker_final_energy", "target_final_energy"}
    assert not {k: v for k, v in bad.items() if k not in unstored}


@pytest.mark.gpu
@pytest.mark.parametrize(("name", "level"), [("impact_bar_wall", "medium"), ("impact_two_bars_unequal", "coarse"),
                                             ("impact_hertz_sphere", "coarse"), ("impact_hertz_sphere_points", "coarse")])
def test_quick_impact_cases_meet_their_targets(name, level, tmp_path):
    _meets_every_target(name, level, tmp_path)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("name", ["impact_two_bars_equal", "impact_ball_drop", "impact_sliding_block", "impact_block_slope_holds",
                                  "impact_block_slope_slides", "impact_taylor_bar"])
def test_slower_impact_cases_meet_their_targets(name, tmp_path):
    _meets_every_target(name, "coarse", tmp_path)
