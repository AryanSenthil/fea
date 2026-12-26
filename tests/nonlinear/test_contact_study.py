"""Contact without friction through the study adapter: asked for by ``nl_contact_method``, refused by code, checked against hand values.

Without the key nothing changes: such a contact is refused in the words it always was, and studies without one give bit for bit what
they gave (``contact_study_records.json``).
"""

from __future__ import annotations

import dataclasses
import json
import platform
from pathlib import Path

import contact_cases as cc
import contact_study_cases as csc
import event_cases as ec
import numpy as np
import pytest
import scipy
import tie_nl_cases as tc
from nonlinear_helpers import faces

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    GeneralContact,
    PressureLoad,
    RigidWall,
    StudySpec,
    TemperatureChange,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.nonlinear import contact as kernel
from fea.nonlinear import study as adapter
from fea.nonlinear.driver import NewtonControls
from fea.nonlinear.extras import CONTACT_METHOD, CONTACT_OPTION, CONTACT_PREFIX, EXTRA_OPTIONS
from fea.nonlinear.study import plan_study, refusal, supported

#: A uniform stress or a pressure against the hand value, relative (the design's gate).
UNIFORM_TOL = 1.0e-9
#: A history of one axis with plasticity against the hand value, relative to the yield stress (the design's gate).
HISTORY_TOL = 1.0e-6
TOP = 12
AREA = tc.SIDE**2
NO_CONTACT = "contact 0 is frictionless: the in-house nonlinear solver has no contact"
NOT_SUPPORTED = "nonlinear_study_not_supported"
EVERYTHING = GeneralContact(bodies=BodiesById(ids=[1, 2]))


def pressed(contacts=None, pressure: float = cc.P, **fields) -> StudySpec:
    """Two blocks between smooth walls with a pressure on the top, small deformation; the contact alone holds the upper one along z."""
    fields.setdefault("nonlinear", cc.steps_of(0.5, large_deformation=False))
    return cc.study([Frictionless(faces=faces(*cc.GUIDES))], contacts, loads=[PressureLoad(faces=faces(TOP), magnitude=pressure)], **fields)


def says(study, mesh=None, **more):
    return supported(study, mesh=mesh, materials=tc.materials_of(study) if mesh is not None else None, **more)


def with_extra(study, **extra):
    return study.model_copy(update={"solver": study.solver.model_copy(update={"extra": extra})})


# --------------------------------------------------------------------------------------------- the options
def test_the_contact_options_are_those_of_the_contact_module_under_the_prefix_of_this_solver():
    fields = {CONTACT_PREFIX + field.name: getattr(kernel.ContactOptions(), field.name) for field in dataclasses.fields(kernel.ContactOptions)}
    mine = {key: EXTRA_OPTIONS[key][0] for key in EXTRA_OPTIONS if key.startswith(CONTACT_PREFIX)}
    assert mine == {**fields, CONTACT_OPTION: None}
    assert CONTACT_METHOD in EXTRA_OPTIONS[CONTACT_OPTION][1] and "refused" in EXTRA_OPTIONS[CONTACT_OPTION][1]
    assert all(CONTACT_OPTION in EXTRA_OPTIONS[key][1] for key in fields)
    assert f"{kernel.SLIP_LIMIT:g}" in EXTRA_OPTIONS["nl_contact_slip_limit"][1] and f"{kernel.SLIP_LIMIT_MAX:g}" in EXTRA_OPTIONS["nl_contact_slip_limit"][1]
    assert adapter.CONTACT_OPTION_CODE == kernel.OPTION
    assert set(adapter.CONTACT_SAYS) == {kernel.GENERAL, kernel.RIGID_WALL, kernel.LINEAR_STUDY}


def test_without_the_key_a_contact_is_refused_as_it_always_was():
    mesh, study = tc.two_blocks(), pressed()
    assert plan_study(study).contacts is False
    for asked in (study, with_extra(study, nl_contact_following="auto", nl_contact_stiffness_factor=10.0)):  # defaults say nothing
        assert says(asked) == says(asked, mesh) == (False, NO_CONTACT)
        with pytest.raises(NotSupportedError) as err:
            csc.run(mesh, asked)
        assert err.value.code == NOT_SUPPORTED and NO_CONTACT in err.value.message
    ok, reason = says(with_extra(study, nl_contact_reach=1e-3), mesh)
    assert not ok and NO_CONTACT in reason and "nl_contact_reach applies only with nl_contact_method" in reason


WRONG_OPTIONS = [
    ({CONTACT_OPTION: "mortar"}, "must be 'stiffness', got 'mortar'"),
    ({CONTACT_OPTION: None}, "must be 'stiffness', got None"),
    ({CONTACT_OPTION: CONTACT_METHOD, "nl_contact_following": "c"}, "nl_contact_following"),
    ({CONTACT_OPTION: CONTACT_METHOD, "nl_contact_stiffness": -1.0}, "nl_contact_stiffness"),
    ({CONTACT_OPTION: CONTACT_METHOD, "nl_contact_stiffness_factor": None}, "nl_contact_stiffness_factor"),
    ({CONTACT_OPTION: CONTACT_METHOD, "nl_contact_reach": "1 mm"}, "nl_contact_reach"),
    ({CONTACT_OPTION: CONTACT_METHOD, "nl_contact_slip_limit": 0.31}, "nl_contact_slip_limit"),
    ({CONTACT_OPTION: CONTACT_METHOD, "nl_contact_stiffness": 1e15, "nl_contact_stiffness_factor": 20.0}, "both set the contact stiffness"),
]


@pytest.mark.parametrize(("extra", "words"), WRONG_OPTIONS)
def test_a_wrong_option_is_an_error_of_its_own_code(extra, words):
    mesh, study = tc.two_blocks(), with_extra(pressed(), **extra)
    for asked in (None, mesh):
        ok, reason = says(study, asked)
        assert not ok and words in reason and "has no contact" not in reason
    with pytest.raises(InputError) as err:
        csc.run(mesh, study)
    assert err.value.code == "contact_option" and words in err.value.message and err.value.hint


def test_a_contact_option_that_nothing_reads_is_an_error():
    mesh = box_mesh((tc.SIDE, tc.SIDE, tc.HEIGHT), (2, 2, 1))
    study = with_extra(cc.study([Fixed(faces=faces(5))], [], {1: cc.STEEL}, loads=[PressureLoad(faces=faces(6), magnitude=cc.P)]), nl_contact_reach=1e-3)
    assert not says(study)[0]
    with pytest.raises(InputError) as err:
        csc.run(mesh, study)
    assert err.value.code == "contact_option"
    unknown = csc.asking(pressed(), nl_contact_colour="red")
    ok, reason = says(unknown)
    assert not ok and reason.count("nl_contact_colour") == 1 and "unknown option" in reason


# ------------------------------------------------------------------------------ the refusals by name
def _shared():
    mesh = box_mesh((0.02, 0.02, 0.02), (2, 2, 2))
    mesh.tet_body[mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 2] > 0.01] = 2
    halves = mesh.nodes[mesh.tris[:, :3]].mean(axis=1)[:, 2]
    mesh.tri_face[(mesh.tri_face == 1) & (halves > 0.01)] = 7
    return mesh, cc.study([Fixed(faces=faces(5))], [cc.touching((1,), (7,))])


def _arc():
    study = pressed()
    return tc.two_blocks(), study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"arc_length": True})})


REFUSED = {
    "contact_general": lambda: (tc.two_blocks(), pressed().model_copy(update={"general_contact": EVERYTHING})),
    "contact_self": lambda: (tc.two_blocks(), pressed([cc.touching((6,), (5,))])),
    "contact_same_face": lambda: (tc.two_blocks(), pressed([cc.touching(*cc.JOINT), cc.touching((6,), (8,))])),
    "contact_rigid_wall": lambda: (tc.two_blocks(), pressed().model_copy(update={"rigid_walls": [RigidWall(point=(0, 0, 0), normal=(0, 0, 1))]})),
    "contact_linear_study": lambda: (tc.two_blocks(), pressed(type="static")),
    "contact_arc_length": _arc,
    "contact_shared_nodes": _shared,
    "contact_no_facing_area": lambda: (tc.two_blocks(gap=0.05), pressed()),
    "contact_free_motion": lambda: (tc.two_blocks(), cc.study([Fixed(faces=faces(5))], loads=[PressureLoad(faces=faces(TOP), magnitude=cc.P)])),
}
#: What only the mesh can tell; without it the answer is yes.
NEEDS_MESH = {"contact_self", "contact_shared_nodes", "contact_no_facing_area", "contact_free_motion"}


@pytest.mark.parametrize("code", list(REFUSED))
def test_the_answer_and_the_run_refuse_the_same_by_the_same_code(code):
    mesh, study = REFUSED[code]()
    study = csc.asking(study)
    materials = tc.materials_of(study)
    ok, reason = supported(study, mesh=mesh, materials=materials)
    assert ok is False
    with pytest.raises((InputError, NotSupportedError)) as err:
        csc.run(mesh, study)
    error = err.value
    assert error.code == code and error.hint and error.details["reasons"] == [reason]
    assert error.message in reason and error.hint in reason
    same = refusal(study, mesh=mesh, materials=materials)
    assert (type(same), same.code, same.message, same.hint) == (type(error), error.code, error.message, error.hint)
    assert supported(study, mesh=mesh)[0] is False  # the materials are not needed to say no
    assert supported(study)[0] is (code in NEEDS_MESH)


def test_a_loose_block_is_named_with_its_motions():
    mesh, study = REFUSED["contact_free_motion"]()
    error = refusal(csc.asking(study), mesh=mesh)
    assert error.details["free_motions"] == ["body 2: translation along x", "body 2: translation along y", "body 2: rotation about z"]


def test_arc_length_from_the_controls_of_the_caller_is_refused_too():
    mesh, study = tc.two_blocks(), csc.asking(pressed())
    controls = NewtonControls(arc_length=True)
    assert says(study, mesh, controls=controls)[0] is False
    with pytest.raises(NotSupportedError) as err:
        csc.run(mesh, study, controls=controls)
    assert err.value.code == "contact_arc_length"


def test_a_contact_with_friction_is_accepted():
    """It was refused before friction was built; how it is solved is the matter of ``test_friction_study.py``."""
    mesh, study = tc.two_blocks(), csc.asking(pressed([cc.touching(*cc.JOINT, kind="frictional", friction=0.2)]))
    assert says(study) == says(study, mesh) == (True, "") and refusal(study, mesh=mesh) is None
    assert csc.run(mesh, study).summary["contact"]["pairs"][0]["friction"] == 0.2


def test_more_than_one_problem():
    mesh = tc.two_blocks()
    # two contacts with a problem each: the code of the first, and the words of both
    study = csc.asking(pressed([cc.touching((6,), (5,)), cc.touching((2,), (1,))]))
    error = refusal(study, mesh=mesh)
    assert error.code == "contact_self" and len(error.details["reasons"]) == 2
    itself = "contact {}: both sides belong to body(ies) [{}], and a body that touches itself is not built here"
    assert itself.format(0, 1) in error.message and itself.format(1, 1) in error.message
    # a problem of another kind beside it: the general refusal with both
    study = csc.asking(pressed([cc.touching((6,), (5,))]), nl_colour="red")
    error = refusal(study, mesh=mesh)
    assert error.code == NOT_SUPPORTED and itself.format(0, 1) in error.message and "nl_colour" in error.message
    # general contact and a wall: each is said once
    both = csc.asking(pressed().model_copy(update={"general_contact": EVERYTHING, "rigid_walls": [RigidWall(point=(0, 0, 0), normal=(0, 0, 1))]}))
    reason = says(both, mesh)[1]
    assert reason.count("general contact") == 1 and reason.count("rigid wall") == 1
    # a missing material is said once, by the rule for every study
    ok, reason = supported(csc.asking(pressed()), mesh=mesh, materials={1: cc.STEEL})
    assert not ok and reason == "no material was given for body id(s) [2]"


def test_the_study_runner_sends_the_study_here_only_with_the_key():
    from fea.studies import run as runner

    mesh, study = tc.two_blocks(), pressed()
    cell = runner.supported(study, mesh, tc.materials_of(study))["nonlinear_static"]["inhouse"]
    assert cell.status == "no" and NO_CONTACT in cell.reason
    asked = csc.asking(study)
    assert runner.supported(asked, mesh, tc.materials_of(study))["nonlinear_static"]["inhouse"].status == "yes"
    result = runner.run_study(mesh, asked, tc.materials_of(study), backend="auto", confidence=False)
    assert result.summary["backend"].startswith("inhouse") and result.summary["contact"]["pairs"][0]["status"] == "closed"


# ------------------------------------------------------------------------------------------- end to end
@pytest.mark.parametrize("following", ["a", "b"])
def test_two_blocks_under_a_pressure_by_hand(following):
    """Everything the result says about the contact, on a state that is uniform: sigma = - P n n."""
    mesh, stiffness = tc.two_blocks(), 4.0e14
    study = csc.asking(pressed(), nl_contact_following=following, nl_contact_stiffness=stiffness)
    assert says(study) == says(study, mesh) == (True, "")
    result = csc.run(mesh, study)
    last, summary = result.steps[-1], result.summary
    json.dumps(summary)
    off = cc.off_uniform(last, cc.P)
    side = mesh.face_nodes(tc.LOWER_TOP if following == "a" else tc.UPPER_BOTTOM)
    pressure, opening = last.node_fields["contact_pressure"], last.node_fields["contact_opening"]
    print(f"\nfollowing {following}: stress {off:.1e}, pressure {np.abs(pressure[side] / cc.P - 1).max():.1e}, opening "
          f"{np.abs(opening[side] / (-cc.P / stiffness) - 1).max():.1e}")
    assert off < UNIFORM_TOL
    assert np.abs(pressure[side] / cc.P - 1.0).max() < UNIFORM_TOL and np.abs(opening[side] * stiffness / -cc.P - 1.0).max() < UNIFORM_TOL
    assert np.isnan(np.delete(pressure, side)).all() and np.isnan(np.delete(opening, side)).all()

    row, = summary["contact"]["pairs"]
    force = cc.P * AREA
    assert row["force"] == pytest.approx([0.0, 0.0, -force], abs=UNIFORM_TOL * force)  # on side a, the lower block: downwards
    assert row["force_b"] == pytest.approx([0.0, 0.0, force], abs=UNIFORM_TOL * force)
    assert row["max_pressure"] == pytest.approx(cc.P, rel=UNIFORM_TOL) and row["max_overlap"] == pytest.approx(cc.P / stiffness, rel=UNIFORM_TOL)
    assert row["closed_area"] == pytest.approx(AREA, rel=UNIFORM_TOL) and row["status"] == "closed" and row["n_closed"] == row["n_points"]
    assert (row["stiffness"], row["following"], row["index"]) == (stiffness, following, 0)
    assert row["peak_force"] == pytest.approx(force, rel=UNIFORM_TOL) and row["peak_load_factor"] == 1.0
    assert summary["contact"]["max_pressure"] == pytest.approx(cc.P, rel=UNIFORM_TOL) and "contact_history" not in summary
    assert set(summary["contact_units"]) >= {"force", "max_pressure", "max_overlap", "stiffness"}
    # the upper block goes down by its own compression, that of the lower one, and the overlap
    down = last.node_fields["displacement"][mesh.face_nodes(TOP), 2]
    assert np.allclose(down, -(2 * tc.HEIGHT * cc.P / cc.E + cc.P / stiffness), rtol=UNIFORM_TOL)
    assert np.asarray(summary["reaction_total"])[2] == pytest.approx(force, rel=UNIFORM_TOL)

    checks = {check.name: check for check in result.checks}
    assert checks["contact_force_balance"].status == "pass" and checks["contact_force_balance"].value < 1e-12
    assert checks["equilibrium"].status == "pass" and checks["contact_slip"].status == "pass"
    assert checks["rigid_body_restraint"].status == "info" and "Contact holds them" in checks["rigid_body_restraint"].message
    notes = result.provenance.notes
    assert any("on side " + following in note and "set by nl_contact_stiffness" in note for note in notes)
    assert any("held by contact alone" in note and "body 2: translation along z" in note for note in notes)
    assert any("CalculiX takes another one by default" in note for note in notes) and any("contact 0 at the end: closed" in note for note in notes)
    assert not any("share their nodes" in note for note in notes)
    assert result.provenance.options["contact"]["method"] == CONTACT_METHOD


@pytest.mark.parametrize("model", ["svk", "auto"])
def test_a_large_deformation_study_turns_the_normals(model):
    """The pressure follows the face, so the state is uniform; the model named by ``nl_model`` alone counts as large too."""
    mesh, study = tc.two_blocks(), pressed()
    if model == "auto":
        study = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"large_deformation": True})})
        result = csc.run(mesh, csc.asking(study))
        assert cc.off_uniform(result.steps[-1], cc.P) < UNIFORM_TOL
        size = np.ptp((mesh.nodes + result.steps[-1].node_fields["displacement"])[mesh.face_nodes(TOP)], axis=0)
        force = cc.P * size[0] * size[1]  # the pressure times the top as it is now
        assert abs(force / (cc.P * AREA) - 1.0) > 1e-4  # the difference is there to be seen
    else:
        result = csc.run(mesh, csc.asking(study, nl_model="svk"))  # a dead load: the pressure times the first area
        force = cc.P * AREA
    assert result.summary["model"] == "svk" and result.summary["contact"]["large_deformation"] is True
    assert result.summary["contact"]["pairs"][0]["force"][2] == pytest.approx(-force, rel=UNIFORM_TOL)


def test_the_check_of_the_two_forces_fails_when_they_do_not_cancel(monkeypatch):
    report = kernel.ContactSet.report

    def wrong(self, u):
        rows = report(self, u)
        rows[0]["force_b"][2] *= 1.0 + 1e-6
        return rows

    monkeypatch.setattr(kernel.ContactSet, "report", wrong)
    assert csc.statuses(csc.run(tc.two_blocks(), csc.asking(pressed())))["contact_force_balance"] == "fail"


def test_a_slide_above_a_hundredth_of_an_edge_is_a_warning():
    """The top is moved aside; without friction the small block follows it as a whole."""
    mesh = cc.small_on_large()
    edge = 0.005  # the shorter edges: legs of the facets of the small block (10 mm in 2 cells)
    supports = [Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=0.02 * edge, uy=0.0)]
    study = csc.asking(cc.study(supports, loads=[PressureLoad(faces=faces(TOP), magnitude=1e6)]))
    result = csc.run(mesh, study)
    check = next(c for c in result.checks if c.name == "contact_slip")
    assert check.status == "warn" and check.value == pytest.approx(0.02, rel=0.02) and "0.03 of an edge" in check.message
    raised = csc.run(mesh, csc.asking(study, nl_contact_slip_limit=0.2))
    assert any("slip limit was raised" in note for note in raised.provenance.notes)


def test_a_rough_pressure_is_a_warning():
    """Rings whose mid-side nodes lie on straight edges: the facets no longer fit each other."""
    from fea.core.mesh import TET_EDGES

    mesh = cc.rings((1, 4, 1), (1, 6, 1))
    nodes = mesh.nodes.copy()
    for k, (a, b) in enumerate(TET_EDGES):
        nodes[mesh.tets[:, 4 + k]] = 0.5 * (mesh.nodes[mesh.tets[:, a]] + mesh.nodes[mesh.tets[:, b]])
    straight = dataclasses.replace(mesh, nodes=nodes, meta={})
    study = csc.asking(cc.study([Frictionless(faces=faces(*cc.PLANES))], [cc.touching((cc.INNER_SIDE,), (cc.OUTER_SIDE,))],
                                loads=[PressureLoad(faces=faces(cc.BORE_FACE), magnitude=cc.P)]))
    result = csc.run(straight, study)
    check = next(c for c in result.checks if c.name == "contact_roughness")
    assert check.status == "warn" and check.value > 0.25


def test_a_friction_value_on_a_contact_without_friction_is_said_to_be_unused():
    result = csc.run(tc.two_blocks(), csc.asking(pressed([cc.touching(*cc.JOINT, friction=0.3)])))
    assert any("contact 0 is frictionless: its friction value 0.3 is not used" in note for note in result.provenance.notes)


# ------------------------------------------------------------------------------------------- beside ties
def test_a_contact_listed_before_a_tie_and_the_numbers_of_both():
    """Blocks 1 and 2 are tied, block 3 falls on block 2. By hand: a uniform stress."""
    mesh = cc.stack(0.0, 1e-5)
    contacts = [cc.touching((12,), (17,)), Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))]
    study = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], contacts, {body: cc.STEEL for body in (1, 2, 3)},
                     loads=[PressureLoad(faces=faces(18), magnitude=cc.P)])
    ok, reason = says(csc.asking(study), mesh)  # the contact alone is asked for: the tie is still refused, in its own words
    assert not ok and "bonded contact 1 joins faces that do not share their nodes" in reason and "contact 0" not in reason
    both = csc.asking(study, nl_tie_method="mortar")
    assert says(both) == says(both, mesh) == (True, "")
    result = csc.run(mesh, both)
    assert cc.off_uniform(result.steps[-1], cc.P) < UNIFORM_TOL
    assert result.summary["contact"]["pairs"][0]["index"] == 0 and [tie["index"] for tie in result.summary["ties"]] == [1]
    assert result.summary["contact"]["held_by_contact"] == ["body 3: translation along z"]
    notes = result.provenance.notes
    assert any(note.startswith("bonded contact 1 joins separate meshes and was tied") for note in notes)
    assert not any("share their nodes" in note or "nothing was tied" in note for note in notes)
    # a tie that cannot be built keeps its code beside a contact that can
    with pytest.raises(NotSupportedError) as err:
        csc.run(cc.stack(1e-3, 0.0), both)
    assert err.value.code == "tie_faces_apart"


@pytest.mark.parametrize("dependent", ["a", "b"])
def test_nodes_that_are_tied_and_in_contact(dependent):
    """Two blocks tied side by side stand on a long one: the nodes at the lower edge of the tie are in both."""
    a, h = 0.02, 0.01
    mesh = tc.merge_meshes([
        box_mesh((2 * a, a, h), (5, 3, 1), body=1), tc.shift_faces(box_mesh((a, a, h), (2, 2, 1), origin=(0, 0, h), body=2), 6),
        tc.shift_faces(box_mesh((a, a, h), (3, 4, 2), origin=(a, 0, h), body=3), 12)])
    study = cc.study([Frictionless(faces=faces(1, 7, 3, 9, 15, 5))], [cc.touching((6,), (11, 17)), Contact(kind="bonded", faces_a=faces(8), faces_b=faces(13))],
                     {body: cc.STEEL for body in (1, 2, 3)}, loads=[PressureLoad(faces=faces(12, 18), magnitude=cc.P)])
    result = csc.run(mesh, csc.asking(study, nl_tie_method="mortar", nl_tie_dependent=dependent))
    off = cc.off_uniform(result.steps[-1], cc.P)
    print(f"\ndependent {dependent}: {off:.1e}")
    assert off < UNIFORM_TOL and csc.statuses(result)["equilibrium"] == "pass"


@pytest.mark.parametrize("rise", [40.0, -40.0])
def test_a_temperature_beside_a_tie_and_a_contact(rise):
    """Three blocks between two smooth walls, the upper two tied, the lower joint free to open. By hand: heated, they press on each other with the
    expansion that has no room, ``alpha dT L = p (L / E + 1 / K)``; cooled, the joint opens by the whole shrinkage and nothing is stressed."""
    mesh, stiffness, alpha, length = cc.stack(0.0, 0.0), 4.0e14, 12e-6, 3 * tc.HEIGHT
    material = cc.NO_LATERAL.model_copy(update={"thermal_expansion": alpha})
    supports = [Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5, 18))]
    study = cc.study(supports, [cc.touching(*cc.JOINT), Contact(kind="bonded", faces_a=faces(12), faces_b=faces(17))], {body: material for body in (1, 2, 3)},
                     loads=[TemperatureChange(bodies=BodiesById(ids=[1, 2, 3]), delta=rise)], nonlinear=cc.steps_of(0.5, large_deformation=False))
    result = csc.run(mesh, csc.asking(study, nl_tie_method="mortar", nl_contact_stiffness=stiffness, nl_contact_following="a"))
    last, (row,) = result.steps[-1], result.summary["contact"]["pairs"]
    moved, pressure = alpha * rise * length, max(0.0, alpha * rise * length / (length / cc.E + 1.0 / stiffness))
    size = cc.E * alpha * abs(rise)
    off = np.abs(cc.stress_of(last) + pressure * np.outer([0, 0, 1], [0, 0, 1])).max() / size
    opening = last.node_fields["contact_opening"][mesh.face_nodes(tc.LOWER_TOP)]
    print(f"\n{rise:+} K: pressure {pressure:.4g} Pa, stress off by {off:.1e}, opening {opening.min():.4g} to {opening.max():.4g} m")
    assert off < 1e-8 and row["status"] == ("closed" if rise > 0.0 else "open")
    assert opening == pytest.approx(-pressure / stiffness if rise > 0.0 else -moved, rel=1e-8)
    assert row["force"][2] == pytest.approx(-pressure * AREA, abs=1e-8 * size * AREA) and csc.statuses(result)["equilibrium"] == "pass"


def test_a_bonded_contact_on_shared_nodes_is_counted_alone():
    parts = [box_mesh((tc.SIDE, tc.SIDE, tc.HEIGHT), (2, 2, 1), origin=(0.0, 0.0, k * tc.HEIGHT), body=k + 1) for k in range(2)]
    pair, _ = tc.welded(tc.merge_meshes([parts[0], tc.shift_faces(parts[1], 6)]))
    mesh = tc.merge_meshes([pair, tc.shift_faces(box_mesh((tc.SIDE, tc.SIDE, tc.HEIGHT), (3, 3, 1), origin=(0.0, 0.0, 2 * tc.HEIGHT), body=3), 12)])
    study = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [cc.touching((12,), (17,)), Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))],
                     {body: cc.STEEL for body in (1, 2, 3)}, loads=[PressureLoad(faces=faces(18), magnitude=cc.P)])
    result = csc.run(mesh, csc.asking(study))
    assert cc.off_uniform(result.steps[-1], cc.P) < UNIFORM_TOL
    assert sum(note.startswith("1 bonded contact(s) join faces that share their nodes") for note in result.provenance.notes) == 1


def test_the_key_with_nothing_that_can_slide_changes_nothing_but_a_note():
    mesh, study = csc.recorded_plastic()
    result = csc.run(mesh, csc.asking(study))
    assert np.array_equal(result.steps[-1].node_fields["displacement"], csc.run(mesh, study).steps[-1].node_fields["displacement"])
    assert "contact" not in result.summary and any("no contact that can open or slide: nothing was added" in note for note in result.provenance.notes)


# ------------------------------------------------------------------------------------------------ events
@pytest.mark.parametrize("study_type", ec.EVENT_TYPES)
def test_an_event_that_closes_holds_opens_and_closes_again(study_type):
    """Two held blocks and a push past yield, through the gap and back. One axis, by hand; the times are in seconds."""
    gap, end = 5e-6, 10.0
    at, push = np.array([0.0, 3.0, 5.0, 8.0, 10.0]), np.array([0.0, 4.0e-5, 4.0e-5, -1.0e-5, 6.0e-5])
    mesh = tc.two_blocks(gap=gap)
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES)), Displacement(faces=faces(TOP), uz=-6.0e-5, amplitude="push")],
                     materials={1: tc.HARDENING, 2: tc.HARDENING}, type=study_type,
                     amplitudes=[ec.amplitude("push", *zip(at.tolist(), (push / 6.0e-5).tolist(), strict=True))],
                     transient=TransientOptions(duration=end), nonlinear=cc.steps_of(0.1, plasticity=True, large_deformation=False))
    stiffness = 1.0e15
    result = csc.run(mesh, csc.asking(study, nl_contact_stiffness=stiffness))
    want, plastic = cc.uniaxial_joint(push, gap, 2 * tc.HEIGHT, stiffness)
    assert plastic[-1] > plastic[1] > 1e-4
    worst = 0.0
    for seconds, p, ep in zip(at[1:], want[1:], plastic[1:], strict=True):
        step = next(s for s in result.steps if s.value == pytest.approx(seconds))
        worst = max(worst, np.abs(cc.stress_of(step) + p * np.outer([0, 0, 1], [0, 0, 1])).max() / cc.SY,
                    np.abs(step.elem_fields["plastic_strain_ip"] - ep).max() / 1e-3)
        assert step.meta["contacts"][0]["status"] == ("closed" if p > 0.0 else "open")
    print(f"\n{study_type}: off by {worst:.1e} of the yield stress")
    assert worst < HISTORY_TOL
    summary = result.summary
    history = summary["contact_history"]
    assert history["time"] == [step.value for step in result.steps] and history["time"][-1] == end
    assert history["pair_force"][-1][0][2] == pytest.approx(-want[-1] * AREA, rel=1e-5)
    row, = summary["contact"]["pairs"]
    assert row["peak_time"] == end and row["peak_force"] == pytest.approx(want.max() * AREA, rel=1e-5)
    assert csc.statuses(result)["rigid_body_restraint"] == "pass" and summary["contact"]["held_by_contact"] == []


def test_an_event_that_pulls_a_body_off_stops_at_a_time():
    """The force goes back through zero at 7.5 s of 10 s."""
    mesh = tc.two_blocks()
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES))], type="quasi_static", amplitudes=[ec.amplitude("pull", (0.0, 0.0), (5.0, 1.0), (10.0, -1.0))],
                     loads=[ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -cc.P * AREA), amplitude="pull")],
                     transient=TransientOptions(duration=10.0), nonlinear=cc.steps_of(0.1))
    with pytest.raises(ConvergenceError) as err:
        csc.run(mesh, csc.asking(study))
    error = err.value
    assert error.code == "contact_lost" and "body 2: translation along z" in error.message and error.hint
    assert error.details["time_reached"] == pytest.approx(7.5, abs=1e-3) and error.details["time_stopped"] >= error.details["time_reached"]
    assert "load_factor" not in error.details
    partial = error.partial
    assert partial.summary["completed"] is False and partial.summary["restart"] is not None and partial.summary["contact"]["pairs"][0]["peak_time"] == 5.0


def overlapping(overlap: float, up: float, first: float, *, plastic: bool = True, corner: float = 1.0) -> tuple:
    """Two blocks between smooth walls that overlap by ``overlap`` yield strains of their height at the start; the top moves up by ``up`` of them
    until ``corner`` of the event. ``up`` 0: it is held still."""
    strain, height = tc.SY / tc.E, 2 * tc.HEIGHT
    top = Displacement(faces=faces(TOP), uz=up * strain * height, **({"amplitude": "up"} if up else {}))
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES)), top], materials={1: tc.HARDENING, 2: tc.HARDENING}, type="quasi_static",
                     amplitudes=[ec.amplitude("up", (0.0, 0.0), (corner * 12.0, 1.0), (12.0 + corner, 1.0))] if up else [],
                     transient=TransientOptions(duration=12.0, output_interval=3.0), nonlinear=cc.steps_of(first, plasticity=plastic, large_deformation=False))
    result = csc.run(tc.two_blocks(gap=-overlap * strain * height), csc.asking(study))
    return result, float(result.steps[-1].elem_fields["plastic_strain_ip"].max()), next((c for c in result.checks if c.name == "load_at_time_zero"), None)


def test_an_overlap_at_the_start_counts_as_a_load_of_time_zero():
    """The overlap presses in full from time zero, and the top that goes up takes it away: the first increment never sees all of it, and what is
    left of the plastic strain depends on its size. With the top held still nothing is passed over, and every size gives the same."""
    left, still = [], []
    for first in (0.25, 0.1, 0.02):
        result, strain, check = overlapping(1.8, 1.7, first)
        left.append(strain)
        assert check.status == "warn" and "contacts[0] (its starting overlap) has 1 at time 0 and 1" in check.message
        assert check.details["factors"] == {"supports[1]": pytest.approx([0.0, first]), "contacts[0] (its starting overlap)": [1.0, 1.0]}
        assert any("contacts[0] (its starting overlap)" in note for note in result.provenance.notes)
        result, strain, check = overlapping(1.8, 0.0, first)
        still.append(strain)
        assert check is None and not any("starting overlap)" in note for note in result.provenance.notes)
    print(f"\nplastic strain at the end: {left} with the top going up, {still} with it held")
    assert left[0] < 0.7 * left[1] < 0.7 * left[2] < 0.7 * still[0] and np.ptp(still) < 1e-9 * still[0]


def test_an_overlap_that_is_gone_after_the_first_increment():
    """The part is elastic in every state of the run, so the state of time zero, in which no load acts, is solved for: past yield or below it."""
    for overlap, warned in ((1.8, True), (1.0, False)):
        result, strain, check = overlapping(overlap, 1.7, 0.25, corner=0.25)
        assert strain == 0.0 and (check is not None) == warned
        assert any("contacts[0] (its starting overlap)" in note for note in result.provenance.notes)
    result, _, check = overlapping(1.8, 1.7, 0.25, plastic=False)  # an elastic part forgets it: the note stays, the warning does not
    assert check is None and any("contacts[0] (its starting overlap)" in note for note in result.provenance.notes)


@pytest.mark.parametrize(("over_edge", "warned"), [(1.1e-6, False), (1e-5, False), (1e-3, False), (6.3e-3, True)])
def test_a_small_overlap_under_a_first_increment_that_yields(over_edge, warned):
    """The top is pressed down past yield in the first increment. The overlap is noted; it is a warning only where it makes the part yield by itself."""
    mesh = tc.two_blocks()
    plan, = cc.contact_set(mesh, cc.study([Frictionless(faces=faces(*cc.GUIDES)), Fixed(faces=faces(TOP))])).plans
    strains = over_edge * plan.edge / (tc.SY / tc.E * 2 * tc.HEIGHT)
    result, strain, check = overlapping(strains, -4.0, 0.5)
    print(f"\n{over_edge:g} of an edge, {strains:.3g} yield strains: plastic strain {strain:.3g}")
    assert strain > 0.0 and result.summary["contact"]["pairs"][0]["edge"] == pytest.approx(plan.edge, rel=1e-3)
    assert any("contacts[0] (its starting overlap)" in note for note in result.provenance.notes)
    assert (check is not None) is warned


def test_an_overlap_that_bends_a_thin_plate_past_yield():
    """A block overlaps a plate of 40 x 4 x 1 mm that is held at its ends, and goes up by twice the overlap. The contact is soft: the most it can press with,
    stiffness times overlap, is 0.05 of the yield stress. But that bends the plate past yield, so what is left depends on the first increment."""
    overlap, stiffness = 1e-4, 2e11
    plate = box_mesh((0.04, 0.004, 0.001), (20, 2, 2), body=1)
    block = box_mesh((0.04, 0.004, 0.002), (4, 2, 1), origin=(0.0, 0.0, 0.001 - overlap), body=2)
    mesh = tc.merge_meshes([plate, tc.shift_faces(block, 6)])
    metal = Material(name="metal", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=400e6, plastic_curve=[(400e6, 0.0), (2.4e9, 1.0)])
    assert stiffness * overlap <= 0.05 * 400e6 * (1.0 + 1e-12)
    left, checks = [], []
    for first in (0.25, 0.01):
        study = cc.study([Fixed(faces=faces(1, 2)), Displacement(faces=faces(TOP), ux=0.0, uy=0.0, uz=2.0 * overlap, amplitude="up")], materials={1: metal, 2: metal},
                         type="quasi_static", amplitudes=[ec.amplitude("up", (0.0, 0.0), (12.0, 1.0))], transient=TransientOptions(duration=12.0),
                         nonlinear=cc.steps_of(first, plasticity=True, large_deformation=False))
        result = csc.run(mesh, csc.asking(study, nl_contact_stiffness=stiffness))
        left.append(float(result.steps[-1].elem_fields["plastic_strain_ip"].max()))
        checks.append(next((c for c in result.checks if c.name == "load_at_time_zero"), None))
    print(f"\nplastic strain left behind: {left}")
    assert left[1] > 1e-4 and left[0] < 0.9 * left[1]
    assert all(check is not None and check.status == "warn" and "contacts[0] (its starting overlap)" in check.message for check in checks)


def test_a_field_that_leaves_out_a_part_of_the_force_is_said():
    """A light load on curved faces: the row has the share, a note says it, and the force of the row is that of the load. On faces in full contact
    the share is 1 and nothing is said."""
    mesh, pressure = cc.rings((2, 5, 2), (3, 8, 3)), 1e7
    study = cc.study([Frictionless(faces=faces(*cc.PLANES))], [cc.touching((cc.INNER_SIDE,), (cc.OUTER_SIDE,))],
                     loads=[PressureLoad(faces=faces(cc.BORE_FACE), magnitude=pressure)], nonlinear=cc.steps_of(1.0, large_deformation=False))
    for case, said in ((csc.run(mesh, csc.asking(study)), True), (csc.run(tc.two_blocks(), csc.asking(pressed())), False)):
        row, = case.summary["contact"]["pairs"]
        notes = [note for note in case.provenance.notes if "the nodal pressures that are shown add up to" in note]
        assert (abs(row["pressure_force_share"] - 1.0) > adapter.PRESSURE_FORCE_SAID) == said == bool(notes)
        assert all("modified functions of the six-node facets" in note for note in notes)
        assert case.summary["contact_units"]["pressure_force_share"] == "1" and row["max_pressure"] > 0.0
        assert not said or f"{100.0 * row['pressure_force_share']:.3g} %" in notes[0]


def test_a_tangent_that_goes_through_the_host_is_said(monkeypatch):
    """A stand-in for a card without room: the first two tangents with contact are refused, made on the host, and the answer is the same."""
    mesh, study = tc.two_blocks(gap=1e-5), csc.asking(pressed())
    want, join, calls = csc.run(mesh, study), kernel.ContactLink.join, []

    def crowded(self, tangent, ev):
        calls.append(1)
        if len(calls) in (1, 3):  # the second call is the one on the host
            raise MemoryError("no room")
        return join(self, tangent, ev)

    monkeypatch.setattr(kernel.ContactLink, "join", crowded)
    got = csc.run(mesh, study)
    assert np.array_equal(got.steps[-1].node_fields["displacement"], want.steps[-1].node_fields["displacement"])
    said = [note for note in got.provenance.notes if "the card had no room" in note]
    assert len(said) == 1 and "2 time(s)" in said[0] and not any("the card had no room" in note for note in want.provenance.notes)


# --------------------------------------------------------------------------------- stops that keep what was reached
def test_a_slide_over_the_limit_keeps_the_increments_before_it():
    mesh = cc.small_on_large()
    study = cc.study([Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=1e-3, uy=0.0)], loads=[PressureLoad(faces=faces(TOP), magnitude=cc.P)],
                     nonlinear=cc.steps_of(0.05))
    with pytest.raises(ConvergenceError) as err:
        csc.run(mesh, csc.asking(study))
    error = err.value
    assert error.code == "contact_slid_too_far" and "nl_contact_slip_limit" in error.hint
    summary = error.partial.summary
    assert summary["completed"] is False and 0.0 < summary["contact"]["slip_over_edge"] <= kernel.SLIP_LIMIT and summary["load_factor"] > 0.0
    assert csc.statuses(error.partial)["contact_slip"] == "warn"


def test_a_gap_that_closes_from_the_end_of_the_reach():
    mesh = tc.two_blocks(gap=9.5e-4)
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES)), Displacement(faces=faces(TOP), uz=-1e-3)], nonlinear=cc.steps_of(0.2))
    with pytest.raises(ConvergenceError) as err:
        csc.run(mesh, csc.asking(study, nl_contact_reach=1e-3))
    assert err.value.code == "contact_reach_too_small" and err.value.partial.summary["increments"] == 4


# ------------------------------------------------------------------------------------- without a contact
@pytest.mark.parametrize("name", list(csc.RECORDED))
def test_a_study_without_a_contact_gives_what_it_gave(name):
    """Against what the adapter gave before it knew of contacts (``made`` in the file says how)."""
    stored = json.loads((Path(__file__).parent / "contact_study_records.json").read_text(encoding="ascii"))
    mesh, study = csc.RECORDED[name]()
    want, got = stored["runs"][name], json.loads(json.dumps(csc.record_of(csc.run(mesh, study))))
    assert got["increments"] == want["increments"] and got["summary_names"] == want["summary_names"] and got["step_names"] == want["step_names"]
    if {"processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__} == stored["machine"]:
        assert got == want
        return
    for field, values in want["picked"].items():  # another machine: its last digits differ
        a = np.array([float.fromhex(v) for _, v in values])
        b = np.array([float.fromhex(v) for _, v in got["picked"][field]])
        assert np.abs(a - b).max() <= 1e-14 * np.abs(a).max(), field


def test_a_contact_run_that_stops_is_not_offered_arc_length():
    """Blocks without hardening under 1.5 times their yield stress. Arc length is refused with a contact, so the hint must not send there."""
    soft = Material(name="soft", youngs_modulus=cc.E, poisson_ratio=cc.NU, density=7800.0, yield_strength=cc.SY)
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES))], materials={1: soft, 2: soft}, loads=[PressureLoad(faces=faces(TOP), magnitude=1.5 * cc.SY)],
                     nonlinear=cc.steps_of(0.25, plasticity=True, large_deformation=False, min_increment=0.01))
    with pytest.raises(ConvergenceError) as err:
        csc.run(tc.two_blocks(), csc.asking(study))
    error = err.value
    assert error.details["arc_length_offered"] is False and 0.5 <= error.details["last_load_factor"] <= 1.0 / 1.5
    assert "cannot follow a path with contact" in error.hint and "nonlinear.arc_length" not in error.hint
    assert "smaller first increment" in error.hint and "prescribed displacement" in error.hint and "nl_restart_from" in error.hint
    refused = csc.asking(study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"arc_length": True})}))
    assert says(refused, tc.two_blocks())[0] is False
