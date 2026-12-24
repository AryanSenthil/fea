"""Forces of explicit events with contact: the largest force of a rigid wall is an average over a short window, the largest
single record is given beside it as what it is, and a contact that chatters is warned of.

The records in ``data/wall_records.json`` are those of three runs of the fourth check of the app: before, the bar on a wall
reported the spike of first contact (22.7 kN where 16.2 to 18.8 kN is right) and the leaf spring one instant of a ringing
force (48.0 N where 3 E I d / L^3 = 37.3 N), with every check passed.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import ResultStep
from fea.core.study import (
    Fixed,
    InitialVelocity,
    MaterialAssignment,
    RigidWall,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import run_explicit_study
from fea.explicit import study_contact as sc

RECORDS = json.loads((Path(__file__).parent / "data" / "wall_records.json").read_text(encoding="utf-8"))
STEEL = get_material("steel")
#: A bar that hits a rigid wall end on carries rho c v A until the wave comes back; up to 16 % more with the face held sideways.
BAR_SIDE, BAR_LENGTH, BAR_SPEED = 0.02, 0.1, 1.0
BAR_FORCE = STEEL.density * math.sqrt(STEEL.youngs_modulus / STEEL.density) * BAR_SPEED * BAR_SIDE**2
LEAF_FORCE = 37.3


def records(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    case = RECORDS[name]
    return np.array(case["time"]), np.array(case["force"])[:, None, :], np.array(case["impulse"])[:, None, :]


def top_of(name: str, wall: str = "pusher") -> dict:
    time, force, impulse = records(name)
    return sc.wall_force_max(sc._peaks(force, impulse, time, [wall]))


def outcome_of(name: str, *, energy: float = 0.0369, mass: float = 20.97, moved: float = 1.095e-6) -> SimpleNamespace:
    """What ``_steady_check`` reads of a run: the contact records, the stored elastic energy, the mass and one stored state."""
    time, force, impulse = records(name)
    none = np.zeros((time.size, 0, 3))
    shift = np.full((4, 3), math.sqrt(moved / 3.0))
    return SimpleNamespace(
        contact={"time": time, "wall_force": force, "wall_impulse": impulse, "pair_force": none, "pair_impulse": none},
        energy={"time": np.array([0.0, time[-1]]), "strain": np.array([0.0, energy])}, mass_total=mass,
        steps=[ResultStep(index=0, kind="time", value=float(time[-1]), node_fields={"displacement": shift})])


def study_of(kind: str, alpha: float = 0.0) -> StudySpec:
    return StudySpec(name="pushed", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")],
                     transient=TransientOptions(duration=1.0, scheme="explicit", rayleigh_alpha=alpha))


WALL_OPTIONS = {sc.WALLS_KEY: [{"name": "pusher"}]}


# ------------------------------------------------------------------ the number
def test_the_bar_on_a_wall_reports_the_force_it_carried_and_not_the_spike_of_first_contact():
    top = top_of("bar_on_wall", "wall 0")
    assert set(top) == {"value", "peak", "time", "wall", "window", "text"}
    assert BAR_FORCE == pytest.approx(16241.0, rel=1e-4)
    assert BAR_FORCE <= top["value"] <= 1.16 * BAR_FORCE  # 17.84 kN; before: 22.68 kN, the first-contact spike
    assert top["peak"] == pytest.approx(22683.55, rel=1e-6) and top["peak"] > 1.2 * top["value"]
    assert top["window"] == pytest.approx(4 * 4.8e-7, rel=1e-6) and top["wall"] == "wall 0"
    assert top["text"] == ("Rigid wall 'wall 0' carried 17,840 N at most, averaged over 1.92e-06 s around t = 1.744e-05 s; the largest "
                           "single record, 22,680 N at t = 1.088e-05 s, is a spike of the contact (27 % above that average) and not a "
                           "force the wall carried for any length of time.")


def test_the_leaf_spring_reports_the_force_of_its_deflection_and_not_one_instant_of_a_ringing_one():
    top = top_of("leaf_push")
    assert top["value"] == pytest.approx(LEAF_FORCE, rel=0.03)  # 36.6 N; before: 48.03 N
    assert top["peak"] == pytest.approx(48.03, rel=1e-3) and top["time"] == pytest.approx(0.99, abs=0.011)
    assert "is a spike of the contact (31 % above that average)" in top["text"]
    damped = top_of("leaf_push_damped")
    assert damped["value"] == pytest.approx(LEAF_FORCE, rel=0.03) and damped["peak"] == pytest.approx(damped["value"], rel=0.02)
    assert "so the contact did not spike" in damped["text"]


def test_the_average_is_the_gain_in_impulse_over_the_window_however_the_records_fall():
    time = np.array([0.0, 1.0, 2.0, 2.5, 4.0, 6.0, 7.0, 8.0])
    # 10 N until t = 4 and 12 N after it, and one record that happens to fall on a spike of 500 N
    impulse = np.zeros((8, 1, 3))
    impulse[:, 0, 2] = np.where(time <= 4.0, 10.0 * time, 40.0 + 12.0 * (time - 4.0))
    force = np.zeros((8, 1, 3))
    force[:, 0, 2] = np.where(time <= 4.0, 10.0, 12.0)
    force[3, 0, 2] = 500.0
    row = sc._peaks(force, impulse, time, ["floor"])[0]
    assert row["peak_force"] == 500.0 and row["peak_time"] == 2.5
    # the best four record intervals are the last: from t = 2.5 to 8, where the impulse grows from 25 to 88 N s
    assert row["window_force"] == pytest.approx(63.0 / 5.5) and row["window"] == pytest.approx(5.5)
    assert row["window_time"] == pytest.approx(5.25)
    top = sc.wall_force_max([row])
    assert (top["value"], top["peak"], top["wall"]) == (pytest.approx(63.0 / 5.5), 500.0, "floor")
    # fewer records than the window: the whole run is the window; one record: nothing to average over, and it says so
    short = sc._peaks(force[:3], impulse[:3], time[:3], ["floor"])[0]
    assert short["window"] == pytest.approx(2.0) and short["window_force"] == pytest.approx(10.0)
    single = sc.wall_force_max(sc._peaks(force[3:4], impulse[3:4], time[3:4], ["floor"]))
    assert single["value"] == single["peak"] == 500.0 and single["window"] == 0.0 and single["time"] == 2.5
    assert "the one record of the wall force there is, so it is not an average" in single["text"]


def test_the_wall_with_the_largest_average_is_named_and_a_wall_nothing_touched_says_so():
    walls = [{"name": "floor", "peak_force": 900.0, "peak_time": 6.0e-6, "window_force": 400.0, "window_time": 2.0e-5, "window": 4.0e-6},
             {"name": "side", "peak_force": 520.0, "peak_time": 2.0e-5, "window_force": 500.0, "window_time": 3.0e-5, "window": 4.0e-6}]
    top = sc.wall_force_max(walls)
    assert top == {"value": 500.0, "peak": 520.0, "time": 3.0e-5, "wall": "side", "window": 4.0e-6, "text": (
        "Rigid wall 'side' carried 500 N at most, averaged over 4e-06 s around t = 3e-05 s (the largest of 2 walls); the largest "
        "single record, 520 N at t = 2e-05 s, is within 4 % of that average, so the contact did not spike.")}
    none = sc.wall_force_max([{"name": "floor", "peak_force": 0.0, "peak_time": 0.0, "window_force": 0.0, "window_time": 0.0, "window": 1.0}])
    assert none == {"value": 0.0, "peak": 0.0, "time": None, "wall": "floor", "window": 0.0,
                    "text": "Nothing touched rigid wall 'floor' during the run."}


# ------------------------------------------------------------------- the check
def test_a_chattering_push_is_warned_of_and_the_hint_names_a_damping_that_fits_the_study():
    check = sc._steady_check(outcome_of("leaf_push"), study_of("quasi_static"), WALL_OPTIONS)
    assert check.name == sc.CHECK_FORCE_STEADY == "contact_force_steady" and check.status == "warn"
    assert check.value == pytest.approx(0.15, abs=0.01) and check.limit == sc.FORCE_SWING_PASS == 0.1
    assert "stays within 15 % of the largest averaged force" in check.message and "The contact chatters" in check.message
    assert "summary['wall_force_max']" in check.message
    # sqrt(2 U / (m <u^2>)) = 56.7 rad/s = 9 Hz for these numbers of the leaf spring; the tester found 50 1/s to work
    assert ("set transient.rayleigh_alpha to about 60 1/s, a damping ratio of 0.5 for the slowest motion of the part, estimated at "
            "9 Hz with the scaled mass.") in check.message
    assert check.details["rayleigh_alpha_suggested"] == 60.0 and check.details["rayleigh_alpha"] == 0.0


def test_the_damped_push_and_the_bar_pass():
    damped = sc._steady_check(outcome_of("leaf_push_damped"), study_of("quasi_static", 50.0), WALL_OPTIONS)
    assert damped.status == "pass" and damped.value < 0.01 and "rayleigh_alpha" not in damped.message
    # one spike at first contact is not chatter: three quarters of the records are within 3 % of their moving mean
    bar = sc._steady_check(outcome_of("bar_on_wall"), study_of("dynamic"), WALL_OPTIONS)
    assert bar.status == "pass" and bar.value == pytest.approx(0.028, abs=0.005)


def test_a_dynamic_event_that_chatters_is_warned_of_without_a_damping_to_set():
    """Damping by mass is for quasi-static events: in a dynamic one it would change the event."""
    check = sc._steady_check(outcome_of("leaf_push"), study_of("dynamic"), WALL_OPTIONS)
    assert check.status == "warn" and "rayleigh_alpha" not in check.message and "rayleigh_alpha" not in check.details


def test_a_push_that_is_damped_already_is_not_told_to_set_what_it_has():
    check = sc._steady_check(outcome_of("leaf_push"), study_of("quasi_static", 80.0), WALL_OPTIONS)
    assert check.status == "warn" and "set transient.rayleigh_alpha" not in check.message
    assert "Damping by mass (transient.rayleigh_alpha, 80 1/s now) calms it" in check.message
    assert "solver.extra['explicit_quasi_static_steps']" in check.message


def test_the_damping_is_sized_for_the_slowest_motion_of_the_part():
    """A mass m on a spring k, moved by u: U = k u^2 / 2, so the estimate is sqrt(k / m) exactly."""
    k, m, u = 9.0e4, 2.5, 1.0e-3
    run = outcome_of("leaf_push", energy=0.5 * k * u * u, mass=m, moved=u * u)
    alpha, hertz = sc.fitting_alpha(run)
    omega = math.sqrt(k / m)
    assert omega == pytest.approx(189.74, rel=1e-4) and alpha == 200.0  # 2 x 0.5 x omega to one digit: it is an estimate
    assert hertz == pytest.approx(omega / (2 * math.pi))
    assert sc.fitting_alpha(outcome_of("leaf_push", energy=0.0)) is None  # nothing stored: no estimate, and no value in the hint
    still = sc._steady_check(outcome_of("leaf_push", energy=0.0), study_of("quasi_static"), WALL_OPTIONS)
    assert still.status == "warn" and "Damping by mass (transient.rayleigh_alpha) calms it" in still.message


def test_too_few_records_with_contact_make_no_check():
    time, force, impulse = records("leaf_push")
    assert sc._swing(force[:19, 0], impulse[:19, 0], time[:19]) is None
    touched = np.zeros_like(force[:, 0])
    assert sc._swing(touched, touched, time) is None  # nothing touched
    run = outcome_of("leaf_push")
    run.contact = {key: value[:19] for key, value in run.contact.items()}
    assert sc._steady_check(run, study_of("quasi_static"), WALL_OPTIONS) is None


# ------------------------------------------------------------------- real runs
def bar_study() -> StudySpec:
    return StudySpec(
        name="bar on a wall", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")],
        initial_velocity=[InitialVelocity(bodies=BodiesById(ids=[1]), velocity=(0.0, 0.0, -BAR_SPEED))],
        rigid_walls=[RigidWall(name="anvil", point=(0.0, 0.0, -1.0e-5), normal=(0.0, 0.0, 1.0))],
        transient=TransientOptions(duration=80.0e-6, scheme="explicit"))


@pytest.mark.gpu
def test_a_bar_that_hits_a_wall_carries_rho_c_v_a():
    result = run_explicit_study(box_mesh((BAR_SIDE, BAR_SIDE, BAR_LENGTH), (4, 4, 20)), bar_study(), {1: STEEL})
    top, wall = result.summary["wall_force_max"], result.summary["contact"]["walls"][0]
    assert set(top) == {"value", "peak", "time", "wall", "window", "text"} and top["wall"] == "anvil"
    assert BAR_FORCE <= top["value"] <= 1.16 * BAR_FORCE and top["value"] <= top["peak"] == wall["peak_force"]
    assert (top["value"], top["time"], top["window"]) == (wall["window_force"], wall["window_time"], wall["window"])
    history = result.summary["contact_history"]
    assert len(history["time"]) == result.summary["contact"]["records"]  # all of them are in the summary
    time, impulse = np.array(history["time"]), np.array(history["wall_impulse"])[:, 0]
    first = int(np.argmin(np.abs(time - (top["time"] - 0.5 * top["window"]))))
    gain = impulse[first + sc.FORCE_WINDOW_RECORDS] - impulse[first]
    assert time[first + sc.FORCE_WINDOW_RECORDS] - time[first] == pytest.approx(top["window"], rel=1e-9)
    assert np.linalg.norm(gain) / top["window"] == pytest.approx(top["value"], rel=1e-9)  # the impulse the wall gave in that window
    check = next(c for c in result.checks if c.name == sc.CHECK_FORCE_STEADY)
    assert check.status == "pass" and check.value < sc.FORCE_SWING_PASS


@pytest.mark.gpu
def test_a_strip_pushed_slowly_by_a_wall_carries_the_force_of_its_deflection():
    length, width, height, push = 0.04, 0.01, 0.005, 2.0e-4
    hand = 3.0 * STEEL.youngs_modulus * (width * height**3 / 12.0) * push / length**3
    wall = {"name": "pusher", "point": [0.0, 0.0, height], "normal": [0.0, 0.0, -1.0], "velocity": [0.0, 0.0, -push], "faces": [BOX_FACES["x1"]]}
    study = StudySpec(
        name="strip pushed by a wall", type="quasi_static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")],
        supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))], transient=TransientOptions(duration=1.0, scheme="explicit"),
        solver=SolverOptions(extra={"explicit_quasi_static_steps": 20000, "explicit_rigid_walls": [wall]}))
    result = run_explicit_study(box_mesh((length, width, height), (8, 2, 1)), study, {1: STEEL})
    top = result.summary["wall_force_max"]
    assert top["wall"] == "pusher" and top["value"] == pytest.approx(hand, rel=0.08)  # 4 % above, on 96 elements
    assert top["time"] > 0.9 and top["window"] == pytest.approx(0.004, rel=1e-6)
    assert [c.status for c in result.checks if c.name == sc.CHECK_FORCE_STEADY] == ["pass"]
