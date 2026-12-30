"""The contact side of the explicit study adapter: what a drop-test study may ask for, what it is told when the set-up is
wrong (a wall that faces away, parts that overlap, parts that never meet, a stiff penalty, a missed contact), and its result."""

import json

import numpy as np
import pytest
from explicit_cases import material
from impact_cases import join

from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Contact,
    GeneralContact,
    Gravity,
    InitialVelocity,
    MaterialAssignment,
    NonlinearOptions,
    RigidWall,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import contact, lumped_mass, run_explicit_study, supported
from fea.explicit.study_contact import (
    CONTACT_DEFAULTS,
    SCHEME_CHOICES,
    contact_setup,
    element_size,
    explain_missed,
    pair_names,
)
from fea.explicit.study_plan import plan_study

pytestmark = pytest.mark.gpu

STEEL = material(name="steel")
SIDE = 0.02
TOP, BOTTOM = BOX_FACES["z1"], BOX_FACES["z0"]
FLOOR = {"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 2.0], "name": "floor"}  # the normal need not have unit length
DOWN = [0.0, 0.0, -5.0]


def cube(z: float, divisions: int = 2):
    return box_mesh((SIDE,) * 3, (divisions,) * 3, origin=(0.0, 0.0, z))


def event(bodies: int = 1, *, duration: float = 1.0e-4, contacts=(), loads=(), **extra) -> StudySpec:
    return StudySpec(
        name="drop", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[b + 1]), material=STEEL) for b in range(bodies)],
        contacts=list(contacts), loads=list(loads), nonlinear=NonlinearOptions(large_deformation=False, plasticity=False),
        transient=TransientOptions(duration=duration, scheme="explicit"), solver=SolverOptions(extra={f"explicit_{k}": v for k, v in extra.items()}))


def pair(kind: str, a: int, b: int, **more) -> Contact:
    return Contact(kind=kind, faces_a=FacesById(ids=[a]), faces_b=FacesById(ids=[b]), **more)


def run(mesh, study):
    return run_explicit_study(mesh, study, {int(b): STEEL for b in mesh.body_ids()})


def refusal(mesh, study, error=InputError):
    with pytest.raises(error) as info:
        run(mesh, study)
    return info.value


def check(result, name: str):
    return next(c for c in result.checks if c.name == name)


# ------------------------------------------------------------------------------------------ what is asked for
def test_pairs_walls_and_options_reach_the_contact_module():
    mesh = join([cube(1e-3), cube(1e-3 + SIDE + 1e-3)])
    study = event(2, contacts=[pair("bonded", BOX_FACES["x0"], BOX_FACES["x0"]), pair("frictional", TOP, 6 + BOTTOM, friction=0.2)],
                  rigid_walls=[FLOOR | {"friction": 0.4, "velocity": [0.0, 0.0, 1.0], "faces": [BOTTOM], "penalty": 0.1}],
                  contact_penalty=0.07, contact_max_candidates=24, contact_initial_penetration="offset")
    options = plan_study(study).options
    setup = contact_setup(mesh, study, options)
    assert setup.pairs == (contact.SurfacePair(faces_a=(TOP,), faces_b=(6 + BOTTOM,), friction=0.2),)  # the bonded one is not a sliding pair
    assert setup.walls == (contact.RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), velocity=(0.0, 0.0, 1.0), friction=0.4, penalty=0.1,
                                             faces=(BOTTOM,), name="floor"),)
    assert setup.options == contact.ContactOptions(penalty=0.07, max_candidates=24, initial_penetration="offset")
    assert pair_names(study, options) == ["contacts[1] (frictional)"]

    everything = event(2, general_contact={"friction": 0.1})
    setup = contact_setup(mesh, everything, plan_study(everything).options)
    assert setup.pairs == (contact.SurfacePair(faces_a=tuple(range(1, 13)), friction=0.1),) and setup.options is None  # the module's defaults
    one = event(2, general_contact={"bodies": [2]})
    assert contact_setup(mesh, one, plan_study(one).options).pairs[0].faces_a == tuple(range(7, 13))
    assert contact_setup(mesh, event(2), plan_study(event(2)).options) is None
    # a frictionless pair does not use a friction coefficient, and the owner is told
    slick = event(2, contacts=[pair("frictionless", TOP, 6 + BOTTOM, friction=0.2)])
    assert contact_setup(mesh, slick, plan_study(slick).options).pairs[0].friction == 0.0 and "is not used" in plan_study(slick).notes[0]


def test_every_contact_option_of_the_module_can_be_set_from_a_study():
    fields = set(contact.ContactOptions.__dataclass_fields__)
    assert fields == {name.removeprefix("explicit_contact_") for name in CONTACT_DEFAULTS if name.startswith("explicit_contact_")}
    assert set(SCHEME_CHOICES) == set(contact.SCHEMES)
    assert contact_setup(cube(0.0), event(rigid_walls=[FLOOR]), plan_study(event(rigid_walls=[FLOOR], contact_scheme="points")).options).options.scheme == "points"
    assert "must be one of nodes, points" in refusal(cube(0.0), event(rigid_walls=[FLOOR], contact_scheme="edges")).message


def test_the_flush_edge_warning_belongs_to_contact_at_nodes_only():
    stacked = join([cube(0.0), cube(SIDE + 1e-6, 3)])
    result = run(stacked, event(2, duration=2e-6, general_contact=True, contact_scheme="points"))
    assert "contact_flush_edges" not in [c.name for c in result.checks] and check(result, "contact_edges_crossed").status == "pass"
    said = " ".join(a.text for a in result.assumptions)
    assert "contact point" in said and "lies flush" not in said


def test_friction_with_contact_at_points_is_warned_about():
    """Near the friction angle that scheme slides too fast (scratch/explicit_contact/REPORT.md, section 12): the result says so."""
    def names(**options):
        result = run(cube(1e-7), event(duration=2e-5, initial_velocity=[0.0, 0.0, -1.0], **options))
        assert result.summary["contact_history"] is not None
        return {c.name: c for c in result.checks}

    rough = FLOOR | {"friction": 0.4}
    c = names(rigid_walls=[rough], contact_scheme="points")["contact_points_friction"]
    assert c.status == "warn" and c.value == 0.4 and "'nodes'" in c.message
    assert "contact_points_friction" not in names(rigid_walls=[FLOOR], contact_scheme="points")
    assert "contact_points_friction" not in names(rigid_walls=[rough])


BAD = {
    "a wall without a normal": ({"rigid_walls": [{"point": [0, 0, 0]}]}, "'normal'"),
    "a normal of no length": ({"rigid_walls": [FLOOR | {"normal": [0, 0, 0]}]}, "cannot be zero"),
    "a misspelt wall key": ({"rigid_walls": [FLOOR | {"fricton": 0.2}]}, "optional keys"),
    "negative friction": ({"general_contact": {"friction": -0.1}}, "0 or more"),
    "an unknown start choice": ({"contact_initial_penetration": "ignore"}, "refuse, offset, allow"),
    "a penalty of zero": ({"contact_penalty": 0.0}, "positive"),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_a_bad_contact_option_is_refused_with_its_form(name):
    extra, words = BAD[name]
    ok, reason = supported(event(**extra))
    assert not ok and words.strip("'") in reason
    assert refusal(cube(1e-3), event(**extra)).code == "bad_option"


def test_contacts_the_mesh_or_the_study_rule_out():
    # a contact pair beside general contact: general contact keeps all twelve faces and is told which pair it stands beside
    apart = join([cube(0.0), cube(0.03)])
    both = event(2, contacts=[pair("frictionless", TOP, 6 + BOTTOM)], general_contact={"friction": 0.1})
    assert supported(both) == (True, "")
    assert contact_setup(apart, both, plan_study(both).options).pairs == (
        contact.SurfacePair(faces_a=(TOP,), faces_b=(6 + BOTTOM,)),
        contact.SurfacePair(faces_a=tuple(range(1, 13)), friction=0.1, beside=(((TOP,), (6 + BOTTOM,)),)))
    assert pair_names(both, plan_study(both).options) == ["contacts[0] (frictionless)", "general contact"]
    alone = event(2, general_contact={"friction": 0.1})  # without a pair it is told of none
    assert contact_setup(apart, alone, plan_study(alone).options).pairs == (contact.SurfacePair(faces_a=tuple(range(1, 13)), friction=0.1),)
    # general contact limited to a body the mesh does not have
    error = refusal(apart, event(2, general_contact={"bodies": [3]}))
    assert error.code == "general_contact_no_such_body" and "body id(s) [3]" in error.message and "its bodies are [1, 2]" in error.message
    # a sliding pair on a mesh whose sides share their nodes: they are one mesh there
    joined = cube(0.0)
    joined.tri_face[joined.tri_face == BOX_FACES["x1"]] = 7
    corner = event(contacts=[pair("frictionless", BOX_FACES["y0"], 7)])
    error = refusal(joined, corner)
    assert error.code == "contact_on_shared_nodes" and "conformal_interfaces" in error.hint
    glued = refusal(join([cube(0.0), cube(SIDE)]), event(2, contacts=[pair("bonded", TOP, 6 + BOTTOM)]), NotSupportedError)
    assert glued.code == "contact_not_supported" and "'ccx'" in glued.hint


# ------------------------------------------------------------------------------------------ a start that is wrong
def test_a_wall_that_faces_away_is_named_and_the_right_normal_is_given():
    error = refusal(cube(1e-3), event(rigid_walls=[FLOOR | {"normal": [0.0, 0.0, -1.0]}], initial_velocity=DOWN))
    assert error.code == "wall_facing_away" and "'floor'" in error.message and "(0, 0, 1)" in error.hint
    # one of two parts behind an infinite plane: the plane needs the faces that are to touch it
    two = join([cube(1e-3), cube(-0.05)])
    error = refusal(two, event(2, rigid_walls=[FLOOR]))
    assert error.code == "wall_facing_away" and "body id(s) [2]" in error.message and "'faces'" in error.hint
    assert supported(event(2, rigid_walls=[FLOOR | {"faces": [BOTTOM]}]), mesh=two, materials={1: STEEL, 2: STEEL}) == (True, "")


def test_a_start_with_overlap_is_refused_with_the_place_the_depth_and_the_way_out():
    error = refusal(cube(-1e-4), event(rigid_walls=[FLOOR], initial_velocity=DOWN))
    assert error.code == "initial_penetration"
    for words in ("25 node(s)", "0.0001 m", "rigid wall 'floor'"):
        assert words in error.message
    assert "along (0, 0, 1) by 0.0001 m" in error.hint and "explicit_contact_initial_penetration" in error.hint and "'offset'" in error.hint
    assert error.details["max_depth"] == pytest.approx(1e-4) and len(error.details["worst"]) == 20

    pressed = join([cube(0.0), cube(SIDE - 1e-4)])
    error = refusal(pressed, event(2, contacts=[pair("frictionless", TOP, 6 + BOTTOM)]))
    assert error.code == "initial_penetration" and "contacts[0] (frictionless)" in error.message and "CAD face" in error.message
    assert "meshed apart" in error.hint  # 0.9 % of an element: what two meshes of one curved surface do
    # the way out the hint names: the overlap is where the contact starts
    result = run(pressed, event(2, contacts=[pair("frictionless", TOP, 6 + BOTTOM)], contact_initial_penetration="offset"))
    assert np.abs(result.steps[-1].node_fields["velocity"]).max() < 1e-6 and any("started inside another surface" in a.text for a in result.assumptions)


# ------------------------------------------------------------------------------------------ what a run says
def test_a_run_that_ends_before_the_impact_says_so_and_how_long_it_needs():
    result = run(cube(5e-3), event(rigid_walls=[FLOOR], initial_velocity=DOWN))
    made = check(result, "contact_made")
    assert made.status == "warn" and "Nothing touched" in made.message and "transient.duration" in made.message
    assert made.details["never_touched"]["floor" if "floor" in made.details["never_touched"] else "rigid wall 'floor'"] == pytest.approx(4.5e-3)
    assert "0.0009 s more" in made.message  # 4.5 mm at 5 m/s
    assert "contact_penetration" not in [c.name for c in result.checks]  # there is no contact to judge

    # under gravity from rest: the time of the fall, not distance over the speed it has now
    fall = check(run(cube(5e-3), event(rigid_walls=[FLOOR], loads=[Gravity(acceleration=(0.0, 0.0, -9.81))])), "contact_made")
    assert f"{np.sqrt(2 * 5e-3 / 9.81) - 1e-4:.3g} s more" in fall.message
    away = check(run(cube(5e-3), event(rigid_walls=[FLOOR], initial_velocity=[0.0, 0.0, 1.0])), "contact_made")
    assert away.status == "warn" and "does not move towards it" in away.message
    parts = check(run(join([cube(0.0), cube(SIDE + 2e-3)]), event(2, contacts=[pair("frictionless", TOP, 6 + BOTTOM)])), "contact_made")
    assert parts.status == "warn" and "0.002 m apart" in parts.message


def test_a_stiff_penalty_is_named_as_the_reason_for_a_small_step():
    common = dict(rigid_walls=[FLOOR], initial_velocity=DOWN, duration=5.0e-5)
    usual = run(cube(1e-4), event(**common))
    step = check(usual, "contact_time_step")
    assert step.status == "pass" and step.value == pytest.approx(1.0 / np.sqrt(1.0 + contact.DEFAULT_PENALTY), rel=1e-3)
    stiff = run(cube(1e-4), event(contact_penalty=20.0, **common))
    step = check(stiff, "contact_time_step")
    assert step.status == "warn" and step.value == pytest.approx(1.0 / np.sqrt(21.0), rel=1e-3)
    assert "4.6 times as many steps" in step.message and "explicit_contact_penalty" in step.message
    assert stiff.summary["time_steps"] > 4.0 * usual.summary["time_steps"]


def test_a_contact_that_may_have_been_missed_stops_the_run_with_the_reason():
    # a cube at 9 km/s into a sheet of 1 mm: in one step it can cross half the sheet
    sheet = join([box_mesh((0.04, 0.04, 0.001), (8, 8, 1)), box_mesh((0.01,) * 3, (2, 2, 2), origin=(0.0152, 0.0147, 0.0012))])
    study = event(2, duration=2.0e-5, general_contact=True, initial_velocity={"2": [0.0, 0.0, -9000.0]}, material_model="neo_hookean")
    error = refusal(sheet, study, SolverError)
    assert error.code == "contact_search" and "within one time step" in error.message
    assert "explicit_dt_safety" in error.hint and error.partial.summary["completed"] is False
    assert check(error.partial, "run_completed").status == "fail"
    advice = explain_missed("raise the contact options search_margin and max_candidates")
    assert "explicit_contact_search_margin" in advice and "explicit_contact_max_candidates" in advice


def test_a_drop_study_reports_the_blow_its_time_and_its_impulse():
    mesh, speed = cube(1e-4), 5.0
    mass = lumped_mass(mesh, {1: STEEL})
    result = run(mesh, event(rigid_walls=[FLOOR | {"friction": 0.3}], initial_velocity=DOWN))
    summary = result.summary
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    blow = summary["contact"]["walls"][0]
    assert blow["name"] == "floor" and blow["peak_force"] > 0.0 and summary["contact"]["pairs"] == []
    gained = mass @ result.steps[-1].node_fields["velocity"][:, 2] + mass.sum() * speed
    assert blow["impulse"][2] == pytest.approx(gained, rel=0.01)  # the floor gave the momentum the cube has gained
    made = check(result, "contact_made")
    assert made.status == "pass" and made.value == pytest.approx(1e-4 / speed, abs=2.0 * summary["contact"]["record_interval"])
    assert blow["first_contact"] == made.value and blow["first_contact"] < blow["peak_time"] < blow["last_contact"] < 5e-5  # it rebounds
    history = summary["contact_history"]
    assert max(np.linalg.norm(history["wall_force"], axis=2)[:, 0]) == blow["peak_force"]
    assert history["wall_impulse"][-1][0] == blow["impulse"]
    assert set(history) == set(summary["contact_units"]) and len({len(v) for v in history.values()}) == 1
    assert history["time"] == summary["energy_history"]["time"]
    assert {"contact_work", "contact_friction"} <= set(summary["energy_units"])
    names = [c.name for c in result.checks]
    assert names == ["energy_balance", "explicit_time_step", "mass_scaling", "contact_made", "contact_time_step", "contact_penetration",
                     "contact_energy", "contact_released"]
    assert all(c.status == "pass" for c in result.checks)
    said = " ".join(a.text for a in result.assumptions if a.topic == "contact")
    assert "Rigid wall 'floor'" in said and "Coulomb" in said and "No contact" not in said
    assert summary["contact"]["max_penetration"] < 0.1 * element_size(mesh)


def test_a_moving_wall_pushes_a_part_and_its_work_is_in_the_energy_record():
    speed = 2.0
    result = run(cube(0.0), event(duration=2.0e-4, rigid_walls=[FLOOR | {"velocity": [0.0, 0.0, speed]}]))
    mass = lumped_mass(cube(0.0), {1: STEEL})
    v = mass @ result.steps[-1].node_fields["velocity"][:, 2] / mass.sum()
    assert v == pytest.approx(2.0 * speed, rel=0.05)  # an elastic part leaves a moving wall at twice its speed
    energy = {key: np.array(values) for key, values in result.summary["energy_history"].items()}
    assert energy["contact_wall_work"][-1] == pytest.approx(0.5 * mass.sum() * (2.0 * speed) ** 2, rel=0.05)
    assert energy["contact_wall_work"][-1] == pytest.approx(speed * result.summary["contact"]["walls"][0]["impulse"][2], rel=0.02)
    assert check(result, "energy_balance").status == "pass"


def test_parts_that_no_contact_keeps_apart_are_named():
    mesh = join([cube(0.0), cube(SIDE + 1e-4), cube(2 * SIDE + 1e-2)])
    result = run(mesh, event(3, duration=2.0e-5, contacts=[pair("frictionless", TOP, 6 + BOTTOM)]))
    parts = check(result, "separate_parts")
    assert parts.status == "warn" and parts.details["without_contact"] == [[[1], [3]], [[2], [3]]] and "pass through each other" in parts.message
    covered = run(mesh, event(3, duration=2.0e-5, general_contact=True))
    assert "separate_parts" not in [c.name for c in covered.checks]


def test_the_force_between_two_parts_comes_from_a_named_pair_or_from_general_contact():
    mesh = join([cube(0.0), cube(SIDE + 1e-5)])
    mass, upper = lumped_mass(mesh, {1: STEEL, 2: STEEL}), mesh.body_tets(2)
    nodes = np.unique(mesh.tets[upper])
    start = {"2": DOWN}
    named = run(mesh, event(2, duration=5e-5, contacts=[pair("frictionless", TOP, 6 + BOTTOM)], initial_velocity=start))
    pushed = named.summary["contact"]["pairs"][0]
    gained = mass[nodes] @ named.steps[-1].node_fields["velocity"][nodes, 2] + mass[nodes].sum() * 5.0  # by the upper cube, side b
    assert pushed["impulse"][2] == pytest.approx(-gained, rel=1e-4) and pushed["peak_force"] > 1e4
    # general contact gives the same blow as the force on the first part from the second, summed over its contacts in every step
    every = run(mesh, event(2, duration=5e-5, general_contact=True, initial_velocity=start))
    (got,) = every.summary["contact"]["pairs"]
    assert got["name"] == "general contact: body 1 and body 2" and (got["bodies_a"], got["bodies_b"]) == ([1], [2]) and "why_no_force" not in got
    gained = mass[nodes] @ every.steps[-1].node_fields["velocity"][nodes, 2] + mass[nodes].sum() * 5.0
    # measured in single precision: 1.2e-8 of the momentum off (the named pair above: 9.3e-9)
    assert got["impulse"][2] == pytest.approx(-gained, rel=1.2e-7) and got["peak_force"] > 1e4
    # the two blows are not the same: on these flush cubes general contact does not carry on the rim nodes (measured: 2.5 % apart)
    assert got["impulse"][2] == pytest.approx(pushed["impulse"][2], rel=0.05)
    assert got["first_contact"] == pytest.approx(pushed["first_contact"], abs=1e-6) and check(every, "contact_made").status == "pass"
    history = every.summary["contact_history"]
    assert np.array(history["pair_force"]).shape == (len(history["time"]), 1, 3) and np.array(history["pair_impulse"])[-1, 0].tolist() == got["impulse"]
    assert every.steps[-1].meta["contact"]["pair_force"] == history["pair_force"][-1]
    assert "force on the first-named part from the second" in every.summary["contact"]["general"]["how_summed"]


def test_a_thinned_history_keeps_the_peak_and_both_ends_of_a_contact(monkeypatch):
    monkeypatch.setattr("fea.explicit.study.MAX_ENERGY_HISTORY", 30)
    result = run(cube(1e-4), event(rigid_walls=[FLOOR], initial_velocity=DOWN, energy_interval=2.0e-7))
    blow, history = result.summary["contact"]["walls"][0], result.summary["contact_history"]
    assert result.summary["energy_records"] > 400 and len(history["time"]) < 60
    at = history["time"].index(blow["peak_time"])
    assert history["wall_force"][at][0] == blow["peak_force_vector"] and np.linalg.norm(history["wall_force"][at][0]) == blow["peak_force"]
    assert blow["first_contact"] in history["time"] and blow["last_contact"] in history["time"]


def test_a_blow_between_two_records_is_not_taken_for_a_miss():
    """The cube meets the floor 2 us after the start and leaves it 8 us later; the only records are at 0 and 100 us."""
    study = event(initial_velocity=DOWN, rigid_walls=[FLOOR], energy_interval=1.0e-4)
    study = study.model_copy(update={"transient": study.transient.model_copy(update={"output_interval": 1.0e-4})})
    result = run(cube(1e-5), study)
    wall = result.summary["contact"]["walls"][0]
    assert wall["peak_force"] == 0.0 and result.summary["contact"]["records"] == 2
    made = check(result, "contact_made")
    assert made.status == "pass" and "Never touched" not in made.message
    gained = float(STEEL.density * SIDE**3 * (np.mean(result.steps[-1].node_fields["velocity"][:, 2]) + 5.0))
    assert wall["impulse"][2] == pytest.approx(gained, rel=0.05) and wall["peak_mean_force"] == pytest.approx(wall["impulse"][2] / 1.0e-4, rel=1e-3)


# ------------------------------------------------------------------------------------------ the study's own fields
F1, F2 = {"by": "id", "ids": [1]}, {"by": "id", "ids": [2]}


def test_the_fields_of_the_study_do_what_the_older_keys_do():
    mesh = join([cube(1e-4), cube(1e-4 + SIDE + 1e-4)])
    older = event(2, initial_velocity=DOWN, rigid_walls=[{**FLOOR, "friction": 0.3, "velocity": [0.0, 0.0, 1.0]}],
                  general_contact={"friction": 0.1, "bodies": [1, 2]})
    fields = event(2).model_copy(update={
        "initial_velocity": [InitialVelocity(bodies=BodiesById(ids=[1, 2]), velocity=DOWN)],
        "rigid_walls": [RigidWall(point=(0, 0, 0), normal=(0, 0, 2), name="floor", friction=0.3, velocity=(0, 0, 1.0))],
        "general_contact": GeneralContact(friction=0.1, bodies=BodiesById(ids=[1, 2]))})
    plans = [plan_study(study, mesh, {1: STEEL, 2: STEEL}) for study in (older, fields)]
    assert not plans[0].problems and not plans[1].problems
    assert np.array_equal(plans[0].initial_velocity, plans[1].initial_velocity)
    assert contact_setup(mesh, older, plans[0].options) == contact_setup(mesh, fields, plans[1].options)
    one, other = run(mesh, older), run(mesh, fields)
    assert other.summary["contact"]["walls"] == one.summary["contact"]["walls"]
    text = " ".join(a.text for a in other.assumptions)  # and the result says where each was given
    assert "lies flush with an edge of another part" in text  # a limit of general contact between stacked parts
    assert "(rigid_walls)" in text and "(general_contact)" in text and "(initial_velocity)" in text and "solver.extra" not in text


def test_a_body_can_start_with_a_spin_about_its_centre_of_mass():
    mesh, spin, speed = cube(0.0), np.array([0.0, 100.0, 50.0]), np.array([1.0, 0.0, -2.0])
    study = event(duration=2e-6).model_copy(update={"initial_velocity": [
        InitialVelocity(bodies=BodiesById(ids=[1]), velocity=tuple(speed), angular_velocity=tuple(spin))]})
    result = run(mesh, study)
    mass, v = lumped_mass(mesh, {1: STEEL}), result.steps[0].node_fields["velocity"]
    assert mass @ v / mass.sum() == pytest.approx(speed, abs=1e-6)  # the velocity given is that of the centre of mass
    assert v == pytest.approx(speed + np.cross(spin, mesh.nodes - np.full(3, SIDE / 2)), abs=1e-5)
    assert any("turning at (0, 100, 50) rad/s about their centre of mass" in a.text for a in result.assumptions)


@pytest.mark.parametrize(("field", "value", "key", "older"), [
    ("initial_velocity", [InitialVelocity(bodies=BodiesById(ids=[1]), velocity=DOWN)], "initial_velocity", DOWN),
    ("rigid_walls", [RigidWall(point=(0, 0, 0), normal=(0, 0, 1))], "rigid_walls", [FLOOR]),
    ("general_contact", GeneralContact(bodies=BodiesById(ids=[1])), "general_contact", True),
])
def test_an_input_given_as_a_field_and_as_the_older_key_is_refused(field, value, key, older):
    error = refusal(cube(1e-3), event(**{key: older}).model_copy(update={field: value}))  # a copy is not checked by the contract
    assert error.code == "given_twice" and field in error.message and f"explicit_{key}" in error.message


def test_new_inputs_the_engine_does_not_have_are_refused_by_name():
    base = event().model_dump(mode="json")
    for change, words in (
        ({"nonlinear": {"max_iterations": 30}}, "nonlinear.max_iterations = 30"),
        ({"nonlinear": {"load_stiffness": "full"}}, "nonlinear.load_stiffness = 'full'"),
    ):
        study = StudySpec.model_validate({**base, **change})
        assert not supported(study)[0] and words in supported(study)[1]
        assert words in refusal(cube(1e-3), study, NotSupportedError).message


def test_how_a_pressure_turns_is_read_from_the_study():
    push = {"kind": "pressure", "faces": F1, "magnitude": 1.0e5}
    base = event().model_dump(mode="json")
    for large, choice, runs, words, planned in (
            (True, "dead", True, "", "dead"), (True, "follower", True, "", "follower"), (True, "auto", True, "", "follower"),
            (False, "auto", True, "", "dead"), (False, "dead", True, "", "dead"),
            (False, "follower", False, "nonlinear.pressure = 'follower' asks for a pressure that follows the deformed surface, and large deformation is off", None)):
        study = StudySpec.model_validate({**base, "loads": [push], "nonlinear": {"large_deformation": large, "pressure": choice}})
        assert supported(study)[0] is runs and words in supported(study)[1]
        assert planned is None or plan_study(study).pressure == planned


def test_a_moment_and_a_support_on_an_edge_reach_the_engine():
    """A block hinged on one bottom edge and turned by a moment on its top: it starts to turn about that edge as a rigid body."""
    mesh, moment, time = cube(0.0, 3), 0.5, 2.0e-4
    edge = {"faces_a": {"by": "id", "ids": [BOX_FACES["x0"]]}, "faces_b": {"by": "id", "ids": [BOTTOM]}}
    study = StudySpec.model_validate({**event(duration=time).model_dump(mode="json"),
                                      "supports": [{"kind": "edge_displacement", "edges": edge, "ux": 0.0, "uy": 0.0, "uz": 0.0}],
                                      "loads": [{"kind": "moment", "faces": {"by": "id", "ids": [TOP]}, "vector": [0.0, moment, 0.0]}]})
    last = run(mesh, study).steps[-1].node_fields
    on_edge = (mesh.nodes[:, 0] < 1e-12) & (mesh.nodes[:, 2] < 1e-12)
    assert on_edge.sum() == 7 and np.all(last["displacement"][on_edge] == 0.0)
    mass, arm = lumped_mass(mesh, {1: STEEL}), mesh.nodes * [1.0, 0.0, 1.0]
    angular = (mass[:, None] * np.cross(arm, last["velocity"])).sum(axis=0)[1]
    assert angular == pytest.approx(moment * time, rel=1e-3)  # the hinge has no moment about its own edge


# ------------------------------------------------------------------------------------------ what contact does not see
def ridge(axis: int, up: bool, divisions: int = 3):
    """A cube turned by 45 degrees about ``axis`` (0 or 1) with its lowest (``up``) or highest edge on z = 0, a quarter element off centre."""
    mesh = cube(0.0, divisions)
    x, c, turn = mesh.nodes - SIDE / 2, np.sqrt(0.5), 1.0 if axis == 0 else -1.0
    y, other = x.copy(), 1 - axis
    y[:, other], y[:, 2] = c * (x[:, other] - turn * x[:, 2]), c * (turn * x[:, other] + x[:, 2])
    y[:, 2] -= y[:, 2].min() if up else y[:, 2].max()
    y[:, axis] += 0.25 * SIDE / divisions + (SIDE / 6 if divisions == 3 else 0.0)
    mesh.nodes[:] = y
    return mesh


def test_general_contact_warns_about_parts_with_flush_edges_and_names_them():
    stacked = join([cube(0.0), cube(SIDE + 1e-6, 3)])  # meshes that do not match: 2 and 3 elements along the shared edges
    result = run(stacked, event(2, duration=2e-6, general_contact=True))
    flush = check(result, "contact_flush_edges")
    assert flush.status == "warn" and flush.details["pairs"][0]["bodies"] == [1, 2]
    assert "bodies 1 and 2" in flush.message and "contact pairs in study.contacts" in flush.message
    small = join([cube(0.0), box_mesh((0.4 * SIDE,) * 3, (2,) * 3, origin=(0.31 * SIDE, 0.27 * SIDE, SIDE + 1e-6))])
    assert check(run(small, event(2, duration=2e-6, general_contact=True)), "contact_flush_edges").status == "pass"
    named = run(stacked, event(2, duration=2e-6, contacts=[pair("frictionless", TOP, 6 + BOTTOM)]))
    assert "contact_flush_edges" not in [c.name for c in named.checks]  # a named pair holds these nodes


def test_edges_that_cross_between_their_nodes_are_reported_with_place_and_time():
    mesh, speed, time = join([ridge(0, False), ridge(1, True)]), 20.0, 4.0e-5  # 0.8 mm together, element edge 6.7 mm
    study = event(2, duration=time, general_contact=True, initial_velocity={"2": [0.0, 0.0, -speed]})
    study.transient.output_interval = time / 8
    crossed = check(run(mesh, study), "contact_edges_crossed")
    assert crossed.status == "warn" and {crossed.details["body"], crossed.details["inside"]} == {1, 2}
    assert crossed.details["time"] == pytest.approx(time) and 0.0 < crossed.details["first_time"] < time
    assert crossed.details["depth"] == pytest.approx(speed * time / np.sqrt(2.0), rel=0.05)  # to the nearest side of a right-angled ridge
    assert np.abs(crossed.details["place"][:2]).max() < 1e-4 and abs(crossed.details["place"][2]) < 1.1 * speed * time
    assert "both ends of that piece of edge outside" in crossed.message and "smaller elements" in crossed.message
    apart = run(join([cube(0.0), cube(2.0 * SIDE)]), event(2, duration=2e-6, general_contact=True))
    assert check(apart, "contact_edges_crossed").status == "pass"


def test_ordinary_contact_is_not_taken_for_crossed_edges():
    # the nodes of the small block push into the faces of the coarse one, whose element edges then run through the small block
    small = box_mesh((0.4 * SIDE,) * 3, (3,) * 3, origin=(0.31 * SIDE, 0.27 * SIDE, SIDE + 1e-5))
    result = run(join([cube(0.0), small]), event(2, duration=2e-5, general_contact=True, initial_velocity={"2": DOWN}))
    assert result.summary["contact"]["max_penetration"] > 1e-7
    assert check(result, "contact_edges_crossed").status == "pass"


@pytest.mark.parametrize("shared", [False, True])
def test_the_energy_of_every_body_is_recorded_and_adds_up(shared):
    if shared:  # one block, its upper half another body: the nodes between them belong to both
        mesh = cube(0.0)
        mesh.tet_body[mesh.nodes[mesh.tets[:, :4], 2].mean(axis=1) > SIDE / 2] = 2
        study = event(2, duration=2e-5, initial_velocity=DOWN, rigid_walls=[FLOOR])
    else:
        mesh = join([cube(0.0), cube(SIDE + 1e-5)])
        study = event(2, duration=2e-5, contacts=[pair("frictionless", TOP, 6 + BOTTOM)], initial_velocity={"2": DOWN})
    result = run(mesh, study)
    by_body, total = result.summary["body_energy_history"], result.summary["energy_history"]
    assert set(by_body) == {"1", "2"}
    for key in ("kinetic", "internal"):
        assert all(len(by_body[b][key]) == len(total["time"]) for b in by_body)
        assert np.sum([by_body[b][key] for b in by_body], axis=0) == pytest.approx(np.array(total[key]), rel=1e-12, abs=1e-15)
    half = 0.5 * STEEL.density * SIDE**3 / (2.0 if shared else 1.0) * 25.0
    assert by_body["2"]["kinetic"][0] == pytest.approx(half, rel=1e-6)
    assert by_body["1"]["kinetic"][0] == pytest.approx(half if shared else 0.0, rel=1e-6)
    assert by_body["1"]["internal"][-1] > 0.0 and by_body["2"]["internal"][-1] > 0.0


def test_a_single_body_has_its_energies_under_its_own_id():
    result = run(cube(1e-4), event(duration=1e-5, rigid_walls=[FLOOR], initial_velocity=DOWN))
    history = result.summary["energy_history"]
    assert result.summary["body_energy_history"] == {"1": {"kinetic": history["kinetic"], "internal": history["internal"]}}


def test_high_friction_comes_with_a_word_about_chatter():
    def said(friction):
        result = run(cube(1e-6), event(duration=1e-6, rigid_walls=[FLOOR | {"friction": friction}]))
        return any("shake itself" in a.text for a in result.assumptions)

    assert said(0.5) and not said(0.2)
