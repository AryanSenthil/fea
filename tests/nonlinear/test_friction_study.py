"""Friction through the study adapter: what the study gets, what the result says, what the checks grade, and what is refused.

The uniform joint is known by hand: the shear is the load, and the top moves by the shear of the blocks and by the give of the stick stiffness.
Studies without friction give bit for bit what they gave (``friction_study_records.json``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import platform
from pathlib import Path

import contact_cases as cc
import contact_study_cases as csc
import event_cases as ec
import friction_study_cases as fsc
import numpy as np
import pytest
import scipy
import scipy.sparse as sp
import tie_nl_cases as tc
from nonlinear_helpers import faces
from scipy.optimize import linprog

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    PressureLoad,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.nonlinear import contact as kernel
from fea.nonlinear import study as adapter
from fea.nonlinear.study import refusal, supported
from fea.results import store, tables

#: Stress and shear over the pressure, forces over the pressing force, movement over the movement (the gates of the design).
PATCH_TOL, FORCE_TOL = 1.0e-6, 1.0e-6
#: The share of the friction limit against the hand value.
SHARE_TOL = 1.0e-3
#: Pull-out of a press fit against ``mu p A`` with the pressure of Lame.
FIT_TOL = 0.02
P, MU, TOP, AREA = fsc.P, fsc.MU, fsc.TOP, fsc.AREA
G = cc.E / 2.0  # of the material without lateral strain
STORED = json.loads((Path(__file__).parent / "friction_study_records.json").read_text(encoding="ascii"))


def says(study, mesh=None):
    return supported(study, mesh=mesh, materials=tc.materials_of(study) if mesh is not None else None)


def check_of(result, name: str):
    found, = [check for check in result.checks if check.name == name]
    return found


def stop_of(mesh, study) -> ConvergenceError:
    with pytest.raises(ConvergenceError) as info:
        csc.run(mesh, study)
    print(f"\n{info.value.code}: {info.value.message}")
    return info.value


# ------------------------------------------------------------------------------------------------------- without friction
def assert_same(got: dict, want: dict, bits: bool = True) -> None:
    if bits and {"processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__} == STORED["machine"]:
        assert got == want
        return
    assert got["increments"] == want["increments"] and got["summary_names"] == want["summary_names"] and got["step_names"] == want["step_names"]
    for field, values in want["picked"].items():  # another machine, or a mesh so large that BLAS uses threads: the last digits differ
        a, b = (np.array([float.fromhex(v) for _, v in side]) for side in (values, got["picked"][field]))
        assert np.abs(a - b).max() <= 1e-9 * np.abs(a).max(), field


@pytest.mark.parametrize("name", [name for name in fsc.RECORDED_STUDIES if name != "hertz"])
def test_a_study_without_friction_gives_what_it_gave(name):
    mesh, study = fsc.RECORDED_STUDIES[name]()
    assert_same(fsc.friction_record_of(fsc.outcome(mesh, study), mesh), STORED["runs"][name])


@pytest.mark.slow
def test_the_study_of_the_coarse_ball_gives_what_it_gave(tmp_path):
    mesh, study, materials = fsc.recorded_hertz(tmp_path)
    if mesh.content_hash() != STORED["runs"]["hertz"]["mesh"]:
        pytest.skip("the mesher of this machine makes another mesh of the ball")
    # Not bit for bit: with 1, 4 and 8 threads of BLAS the same code gives three different sets of last digits, and the record does not say its number.
    assert_same(fsc.friction_record_of(fsc.outcome(mesh, study, materials), mesh), STORED["runs"]["hertz"], bits=False)


# ----------------------------------------------------------------------------------------------------- who runs the study
def test_a_frictional_contact_runs_here_only_with_the_key():
    from fea.studies import run as runner

    mesh, study = fsc.joint_mesh(), fsc.uniform_joint(0.5)
    said = "contact 0 is frictional: the in-house nonlinear solver has no contact"
    assert says(study) == says(study, mesh) == (False, said)
    with pytest.raises(NotSupportedError) as info:
        csc.run(mesh, study)
    assert info.value.code == "nonlinear_study_not_supported" and said in info.value.message
    asked = csc.asking(study)
    assert says(asked) == says(asked, mesh) == (True, "") and refusal(asked, mesh=mesh) is None
    materials = tc.materials_of(study)
    cells = [runner.supported(spec, mesh, materials)["nonlinear_static"]["inhouse"] for spec in (study, asked)]
    assert [cell.status for cell in cells] == ["no", "yes"] and said in cells[0].reason
    result = runner.run_study(mesh, asked, materials, backend="auto", confidence=False)
    assert result.summary["backend"].startswith("inhouse") and result.summary["contact"]["pairs"][0]["friction"] == MU


STIFFNESS_KEY, STICK, RATIO = "nl_contact_stiffness", "nl_contact_stick_stiffness", "nl_contact_stick_ratio"


@pytest.mark.parametrize(("extra", "words"), [
    ({STICK: 0.0}, STICK), ({STICK: math.inf}, STICK), ({STICK: True}, STICK), ({RATIO: -1.0}, RATIO), ({RATIO: None}, RATIO),
    ({STICK: 1e13, RATIO: 0.5}, "both set the stick stiffness")])
def test_a_wrong_stick_option_is_an_error_of_its_own_code(extra, words):
    mesh, study = fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.5), **extra)
    assert words in says(study)[1] and words in says(study, mesh)[1]
    with pytest.raises(InputError) as info:
        csc.run(mesh, study)
    assert info.value.code == "contact_option" and words in info.value.message and info.value.hint


def test_a_stick_option_that_nothing_reads_is_an_error():
    mesh, study = fsc.joint_mesh(), fsc.uniform_joint(0.5)
    smooth = cc.guided().model_copy(update={"loads": [PressureLoad(faces=faces(TOP), magnitude=P)]})
    for idle in (csc.asking(smooth, **{RATIO: 0.5}), csc.asking(fsc.uniform_joint(0.0, friction=0.0), **{STICK: 1e14})):
        error = refusal(idle, mesh=mesh)
        assert error.code == "contact_option" and "no contact has friction" in error.message
    assert says(csc.asking(smooth, **{RATIO: 1.0}), mesh) == (True, "")  # a default says nothing
    without = study.model_copy(update={"solver": study.solver.model_copy(update={"extra": {RATIO: 0.5}})})
    assert f"{RATIO} applies only with nl_contact_method" in says(without)[1] and "to solve frictional contacts in this solver" in says(without)[1]


def test_the_other_refusals_stand_beside_friction():
    mesh, study = fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.5))
    arc = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"arc_length": True})})
    assert refusal(arc, mesh=mesh).code == "contact_arc_length"
    same = study.model_copy(update={"contacts": [cc.rubbing(sides=((6,), (5,)))]})
    assert refusal(same, mesh=mesh).code == "contact_self"
    loose = study.model_copy(update={"supports": []})
    assert refusal(loose, mesh=mesh).code == "contact_free_motion"


def test_a_coefficient_of_zero_is_a_contact_without_friction():
    mesh = tc.two_blocks()
    loads = [PressureLoad(faces=faces(TOP), magnitude=P)]
    runs = [csc.run(mesh, csc.asking(cc.guided(contacts=[contact]).model_copy(update={"loads": loads}))) for contact in (cc.rubbing(0.0), cc.touching(*cc.JOINT))]
    for name, value in runs[0].steps[-1].node_fields.items():
        assert np.array_equal(value, runs[1].steps[-1].node_fields[name], equal_nan=True)
    assert any("coefficient 0" in note for note in runs[0].provenance.notes)
    assert not {"contact_stick_stiffness", "contact_near_sliding"} & set(csc.statuses(runs[0])) and "friction" not in runs[0].summary["contact_units"]


# ------------------------------------------------------------------------------------------------------ the uniform joint
@pytest.mark.parametrize("following", ["a", "b"])
def test_a_sticking_joint_by_hand(following):
    """Everything the result says of the friction, on a state that is uniform."""
    mesh, stiffness, stick, q = fsc.joint_mesh(), 4.0e14, 1.0e14, 0.5
    shear = q * MU * P
    result = csc.run(mesh, csc.asking(fsc.uniform_joint(q), nl_contact_following=following, nl_contact_stiffness=stiffness, nl_contact_stick_stiffness=stick))
    last, summary = result.steps[-1], result.summary
    json.dumps(summary)
    shift = shear * (2 * tc.HEIGHT / G + 1.0 / stick)
    off = {"stress": cc.off_sheared(last, P, shear), "shift": np.abs(last.node_fields["displacement"][mesh.face_nodes(TOP), 0] / shift - 1.0).max()}

    sign = 1.0 if following == "a" else -1.0  # the upper block moves along x: friction pulls the lower one (side a) that way
    side = mesh.face_nodes(tc.LOWER_TOP if following == "a" else tc.UPPER_BOTTOM)
    traction, slide = last.node_fields["contact_shear"], last.node_fields["contact_slip"]
    off["field of the shear"] = np.abs(traction[side] - [sign * shear, 0.0, 0.0]).max() / P
    off["field of the slide"] = np.abs(slide[side] - [-sign * shear / stick, 0.0, 0.0]).max() / (shear / stick)
    assert np.isnan(np.delete(traction, side, axis=0)).all() and np.isnan(np.delete(slide, side, axis=0)).all()

    row, = summary["contact"]["pairs"]
    want = np.array([shear, 0.0, -P]) * AREA
    off["force"] = max(np.abs(np.subtract(row["force"], want)).max(), np.abs(np.add(row["force_b"], want)).max(),
                       np.abs(np.subtract(row["friction_force"], [want[0], 0, 0])).max(), np.abs(np.add(row["friction_force_b"], [want[0], 0, 0])).max()) / (P * AREA)
    off["reaction"] = np.abs(np.add(summary["reaction_total"], want)).max() / (P * AREA)
    print(f"\nfollowing {following}: {({k: f'{v:.1e}' for k, v in off.items()})}, share {summary['contact']['sliding_share']:.8f}")
    assert max(off["stress"], off["shift"], off["field of the shear"], off["field of the slide"]) < PATCH_TOL and max(off["force"], off["reaction"]) < FORCE_TOL
    assert (row["friction"], row["stick_stiffness"], row["sliding_area"]) == (MU, stick, 0.0)
    assert row["sticking_area"] == pytest.approx(AREA, rel=PATCH_TOL) and row["friction_used"] == pytest.approx(q, rel=PATCH_TOL)
    assert row["max_shear"] == pytest.approx(shear, rel=PATCH_TOL) and row["max_elastic_slip"] == pytest.approx(shear / stick, rel=PATCH_TOL)
    assert "max_shear_note" not in row
    assert [summary["contact"][name] for name in ("sliding_share", "max_sliding_share")] == pytest.approx([q, q], abs=SHARE_TOL)
    assert summary["contact"]["held_by_friction"] == ["body 2: translation along x", "body 2: translation along y", "body 2: rotation about z"]
    units = summary["contact_units"]
    assert set(row) - {"name", "index", "contact", "status", "following", "n_points", "n_closed", "slip_limit", "peak_force_vector", "peak_load_factor"} <= set(units)
    assert (units["contact_shear"], units["contact_slip"], units["sliding_share"], units["friction_force"]) == ("Pa", "m", "1", "N")


def test_what_the_checks_and_the_notes_say():
    result = csc.run(fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.5)))
    stick, near = check_of(result, "contact_stick_stiffness"), check_of(result, "contact_near_sliding")
    # by hand: G = E / 2 without lateral strain, Kt = K = 10 E / h
    assert stick.status == "pass" and stick.value == pytest.approx(0.05, rel=1e-9) and stick.limit == 0.1
    assert near.status == "pass" and near.value == pytest.approx(0.5, abs=SHARE_TOL) and near.limit == 0.95 and "friction alone holds" in near.message
    statuses = csc.statuses(result)
    assert statuses["contact_force_balance"] == statuses["equilibrium"] == statuses["contact_slip"] == "pass"
    assert "friction can carry the loads along it (body 2: translation along x" in check_of(result, "rigid_body_restraint").message
    notes = result.provenance.notes
    for words in ("friction with the coefficient 0.3", "1 times the contact stiffness (the default)", "CalculiX takes 0.01 times by default", "order of the loads",
                  "the check contact_slip compares", "held by friction alone: body 2: translation along x", "factors it as a general matrix", "friction puts ("):
        assert sum(words in note for note in notes) == 1, words
    assert not any("follower" in note or "without friction" in note or "leaves a moment" in note for note in notes)


def test_a_soft_stick_stiffness_is_a_warning():
    result = csc.run(fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.5), nl_contact_stick_ratio=0.1))
    check = check_of(result, "contact_stick_stiffness")
    assert check.status == "warn" and check.value == pytest.approx(0.5, rel=1e-9) and "nl_contact_stick_stiffness" in check.message
    assert check.message in result.provenance.notes and any("0.1 times the contact stiffness (set by an option)" in note for note in result.provenance.notes)
    steel = csc.run(fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.0, material=cc.STEEL), nl_contact_stick_ratio=0.1))
    assert check_of(steel, "contact_stick_stiffness").value == pytest.approx(1.0 / 2.6, rel=1e-9)


def test_the_softer_side_sets_the_give_of_a_joint():
    soft = cc.plain(cc.E / 4.0, "soft")
    study = cc.study([Fixed(faces=faces(5))], [cc.rubbing()], {1: cc.NO_LATERAL, 2: soft}, loads=[ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -P * AREA))])
    result = csc.run(fsc.joint_mesh(), csc.asking(study, nl_contact_stiffness=1e15))
    edge = result.summary["contact"]["pairs"][0]["edge"]
    assert check_of(result, "contact_stick_stiffness").value == pytest.approx(cc.E / 8.0 / (1e15 * edge), rel=1e-9)


def test_near_the_limit_is_a_warning_that_names_the_increments():
    result = csc.run(fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.97)))
    check = check_of(result, "contact_near_sliding")
    assert check.status == "warn" and check.value == pytest.approx(0.97, abs=SHARE_TOL)
    assert "about to slide" in check.message and "several per cent" in check.message and f"this run had {result.summary['increments']}." in check.message
    assert "no safety factor" in check.message and check.message in result.provenance.notes


def test_a_joint_that_is_driven_to_slide_is_not_about_to_come_loose():
    """The top is held and moved: nothing rests on friction alone, and the whole face slides by intent."""
    supports = [Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=2e-5, uy=0.0)]
    study = cc.study(supports, [cc.rubbing()], loads=[PressureLoad(faces=faces(TOP), magnitude=P)], nonlinear=cc.steps_of(0.25, large_deformation=False))
    result = csc.run(cc.pushed_block(), csc.asking(study))
    check, row = check_of(result, "contact_near_sliding"), result.summary["contact"]["pairs"][0]
    assert check.status == "warn" and check.value == pytest.approx(1.0, abs=1e-6) and "slides over its whole area" in check.message
    assert "about to slide" not in check.message and "Friction alone holds no body" in check.message
    assert "sliding_share" not in result.summary["contact"] and result.summary["contact"]["held_by_friction"] == []
    # the points do not all slide the same way (the block spreads under the pressure), so the sum of the vectors is a little below mu N
    assert row["sticking_area"] == 0.0 and 0.99 < abs(row["friction_force"][0]) / (MU * P * fsc.SMALL_AREA) <= 1.0 + 1e-9


def beside_walls(push, *, side: bool = False, one: bool = False, behind: bool = False, large: bool = False):
    """A block of 12 x 10 x 6 mm pressed on a base, with a wall 20 micrometres beside it in x that it does not reach; with ``side`` one beside it in
    y too. ``one``: base and wall are the other side of one contact. ``behind``: the push goes away from the wall. ``push`` are the forces along x and y over what friction can hold."""
    area, pressure = 0.012 * 0.01, 8.0e7
    parts = [box_mesh((0.03, 0.03, 0.01), (6, 6, 2), body=1), box_mesh((0.012, 0.01, 0.006), (4, 4, 2), origin=(0.005, 0.008, 0.01), body=2),
             box_mesh((0.005, 0.012, 0.006), (2, 3, 2), origin=(0.01702, 0.007, 0.0101), body=3)]
    contacts = [cc.rubbing(sides=((6, 13), (11, 8)))] if one else [cc.rubbing(), cc.touching((8,), (13,))]
    if side:
        parts.append(box_mesh((0.014, 0.005, 0.006), (3, 2, 2), origin=(0.004, 0.01802, 0.0101), body=4))
        contacts.append(cc.touching((10,), (21,)))
    mesh = tc.merge_meshes([tc.shift_faces(part, 6 * k) for k, part in enumerate(parts)])
    force, way = pressure * area, -1.0 if behind else 1.0
    study = cc.study([Fixed(faces=faces(5, 14, *([20] if side else [])))], contacts, {k + 1: cc.STEEL for k in range(len(parts))},
                     loads=[ForceLoad(faces=faces(TOP), vector=(way * push[0] * MU * force, push[1] * MU * force, -force))], nonlinear=cc.steps_of(0.25, large_deformation=large))
    return csc.run(mesh, csc.asking(study))


@pytest.mark.parametrize("behind", [False, True])
@pytest.mark.parametrize(("push", "status"), [(0.97, "warn"), (0.5, "pass")])
def test_a_base_and_an_open_stop_in_one_contact(push, status, behind):
    """The contact as a whole presses, and its points on the wall do not: the share counts the points that press, by hand that of the push."""
    result = beside_walls((push, 0.0), one=True, behind=behind)
    check, last = check_of(result, "contact_near_sliding"), result.steps[-1].meta
    row, = result.summary["contact"]["pairs"]
    assert row["status"] == "partly closed" and last["sliding_share"] < 1e-9
    assert last["sliding_share_beside_open"] == pytest.approx(push, abs=SHARE_TOL) and last["open_contacts"] == [0]
    assert last["open_contacts_in_the_way"] == ([] if behind else [0])
    assert check.status == status and check.value == pytest.approx(push, abs=SHARE_TOL) and "press on a part of their faces" in check.message
    assert ("catch the body" in check.message) is not behind and ("not in the way" in check.message) is behind


@pytest.mark.parametrize("one", [False, True])
def test_a_stop_behind_does_not_hide_why_the_body_slides(one):
    """Pushed away from an open wall at 1.02 of what friction holds: the message names the push and its share, as without the wall."""
    with pytest.raises(ConvergenceError) as info:
        beside_walls((1.02, 0.0), one=one, behind=True)
    error = info.value
    print(f"\n{error.code}: {error.message}")
    assert error.code == "contact_slides" and error.details["free_motions"] == ["body 2: translation along x"]
    assert error.details["sliding_share"] == pytest.approx(1.02, abs=SHARE_TOL) and "the loads use 1.02 of what friction can hold" in error.message


def test_a_stop_ahead_catches_the_body():
    """Pushed at 1.02 towards the wall the block slides over the gap and is held there: the run ends, and no stop is called a slide."""
    result = beside_walls((1.02, 0.0), large=False)
    assert result.steps[-1].meta["contacts"][1]["n_closed"] > 0 and result.summary["load_factor"] == 1.0


@pytest.mark.parametrize(("side", "held", "named"), [(False, ["body 2: translation along y"], "Contact(s) 1 would"), (True, [], "Contact(s) 1, 2 would")])
def test_an_open_stop_does_not_hide_the_share(side, held, named):
    """The walls would hold the block, so with every point closed only y is left to friction, or nothing. But they are open, and the block slides
    until it meets them: the share is that of the push over what friction holds, by hand (a push through the middle makes no turn)."""
    push = (0.97, 0.10)
    result = beside_walls(push, side=side)
    check, contact, last = check_of(result, "contact_near_sliding"), result.summary["contact"], result.steps[-1].meta
    assert contact["held_by_friction"] == held and all(row["n_closed"] == 0 for row in contact["pairs"][1:])
    assert last.get("sliding_share") == (None if side else pytest.approx(push[1], abs=SHARE_TOL))
    assert last["sliding_share_beside_open"] == pytest.approx(math.hypot(*push), abs=SHARE_TOL) and last["open_contacts"] == ([1, 2] if side else [1])
    assert check.status == "warn" and check.value == contact["max_sliding_share_beside_open"] == pytest.approx(math.hypot(*push), abs=SHARE_TOL)
    assert named in check.message and "are open there" in check.message and "about to slide" in check.message and "holds no body" not in check.message


def test_an_open_stop_far_from_the_limit_passes():
    check = check_of(beside_walls((0.5, 0.0), side=True), "contact_near_sliding")
    assert check.status == "pass" and check.value == pytest.approx(0.5, abs=SHARE_TOL) and "Contact(s) 1 would hold it too but are open there" in check.message
    assert "Contact(s) 2 are open there and not in the way" in check.message  # the wall beside the push catches nothing


#: A block that swells against a wall at its side: pressed down by ``PRESS`` in the first second, pushed after that.
PRESS, SLIPPERY = 9600.0, 0.05
SWELLS = Material(name="nearly incompressible", youngs_modulus=2e11, poisson_ratio=0.45, density=7800.0)


def beside_a_touching_wall(q: float, *, one: bool = False, ahead: bool = False, side: int = TOP, gap: float = 0.0, **extra):
    """The block of ``beside_walls`` with the wall ``gap`` beside it, pressed and then pushed along x with ``q`` of what friction can hold: away from
    the wall, or towards it with ``ahead``. ``side``: the face of the block that the push acts on."""
    parts = [box_mesh((0.03, 0.03, 0.01), (6, 6, 2), body=1), box_mesh((0.012, 0.01, 0.006), (4, 4, 2), origin=(0.005, 0.008, 0.01), body=2),
             box_mesh((0.005, 0.012, 0.006), (2, 3, 2), origin=(0.017 + gap, 0.007, 0.0101), body=3)]
    mesh = tc.merge_meshes([tc.shift_faces(part, 6 * k) for k, part in enumerate(parts)])
    contacts = [cc.rubbing(SLIPPERY, sides=((6, 13), (11, 8)))] if one else [cc.rubbing(SLIPPERY), cc.touching((8,), (13,))]
    amplitudes = [ec.amplitude("press", (0.0, 0.0), (1.0, 1.0), (2.0, 1.0)), ec.amplitude("push", (0.0, 0.0), (1.0, 0.0), (2.0, q))]
    way = 1.0 if ahead else -1.0
    loads = [ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -PRESS), amplitude="press"), ForceLoad(faces=faces(side), vector=(way * SLIPPERY * PRESS, 0.0, 0.0), amplitude="push")]
    study = cc.study([Fixed(faces=faces(5, 14))], contacts, {body: SWELLS for body in (1, 2, 3)}, type="quasi_static", loads=loads, amplitudes=amplitudes,
                     transient=TransientOptions(duration=2.0), nonlinear=cc.steps_of(0.125, large_deformation=False))
    return mesh, csc.asking(study, **extra)


@pytest.mark.parametrize("one", [False, True])
@pytest.mark.parametrize("q", [0.9, 0.97, 0.99])
def test_a_wall_behind_that_still_presses_a_little_does_not_hide_the_share(q, one):
    """The block swelled against the wall when it was pressed, and the wall still pushes it along when it is pushed away. By hand: the wall opens with the
    first movement, so the push alone stands against the friction of the base. Counted as a hold both ways it hid the push: a share of 1e-16."""
    result = csc.run(*beside_a_touching_wall(q, one=one))
    check, last, row = check_of(result, "contact_near_sliding"), result.steps[-1].meta, result.summary["contact"]["pairs"][-1]
    print(f"\n{check.message}")
    assert row["n_closed"] > (780 if one else 0) and last["sliding_share"] < 1e-9  # the wall presses: 780 points are the base
    assert last["sliding_share_beside_open"] == pytest.approx(q, abs=SHARE_TOL) and last["contacts_left_behind"] == [row["index"]]
    assert last["open_contacts_in_the_way"] == []
    assert check.value == pytest.approx(q, abs=SHARE_TOL) and check.status == ("warn" if q > adapter.NEAR_SLIDING_WARN else "pass")
    assert f"Contact(s) {row['index']} press there with a face that lies behind this motion" in check.message and "catch the body" not in check.message


def test_a_wall_ahead_that_presses_holds_the_body():
    """The same pressure of the wall, and a push towards it: nothing rests on friction along x, and none of it is reported."""
    result = csc.run(*beside_a_touching_wall(0.97, ahead=True))
    assert result.steps[-1].meta["contacts"][1]["n_closed"] > 0 and "sliding_share_beside_open" not in result.steps[-1].meta
    assert check_of(result, "contact_near_sliding").status == "pass"


@pytest.mark.parametrize(("side", "one"), [(9, False), (10, True), (8, False)])
def test_the_share_beside_pressing_points_against_a_linear_programme(side, one, monkeypatch):
    """A push beside the middle turns the block about the edge of the wall, which it may leave and not press into. An independent solver looks for the
    best motion under which no pressing point closes; it takes the length of a slide along 120 directions, short by at most ``1 - cos(1.5 degrees)``."""
    mesh, study = beside_a_touching_wall(0.5, side=side, one=one)
    kept = fsc.watched_run(monkeypatch, mesh, study)
    contacts, (u, state) = kept.contacts, kept.states[-1]
    pressure = contacts.weight * contacts.pressure(contacts.gap(u))
    presses, rough = pressure > 0.0, (pressure > 0.0) & (contacts.friction > 0.0)
    across, along = contacts._loose, contacts._loose_along
    shear = state.elastic * contacts.stick_stiffness[:, None]
    loads = np.einsum("n,ni,nim->m", contacts.weight[rough], shear[rough], along[rough]) - pressure @ across  # what comes from outside
    holds, moves = (contacts.friction * pressure)[rough], along[rough]
    angles = 2.0 * np.pi * np.arange(120) / 120
    rows = np.einsum("kd,ndq->nkq", np.stack([np.cos(angles), np.sin(angles)], axis=1), moves * holds[:, None, None] / holds.max()).reshape(-1, loads.size)
    n, m = holds.size, loads.size
    table = sp.vstack([sp.hstack([sp.csr_array(rows), -sp.kron(sp.eye_array(n), np.ones((120, 1)))]), sp.csr_array(np.r_[np.zeros(m), np.ones(n)][None]),
                       sp.hstack([sp.csr_array(-across[presses]), sp.csr_array((int(presses.sum()), n))])]).tocsr()
    found = linprog(np.r_[-loads / holds.max(), np.zeros(n)], A_ub=table, b_ub=np.r_[np.zeros(len(rows)), 1.0, np.zeros(int(presses.sum()))],
                    bounds=[(None, None)] * m + [(0.0, None)] * n, method="highs")
    got = kept.result.steps[-1].meta["sliding_share_beside_open"]
    print(f"\npushed at face {side}: {got:.6f}, the programme {-found.fun:.6f}")
    assert found.status == 0 and got > 0.499 and -found.fun * (math.cos(math.radians(1.5)) - 1e-5) <= got <= -found.fun * (1.0 + 1e-5)


def between_base_and_plate(q: float, gap: float):
    """The block of ``beside_walls`` clamped by a plate without friction that moves down by 4 micrometres, an open wall ``gap`` beside it in x, and then
    a push along y of ``q`` times the friction of 7350 N."""
    parts = [box_mesh((0.03, 0.03, 0.01), (6, 6, 2), body=1), box_mesh((0.012, 0.01, 0.006), (4, 4, 2), origin=(0.005, 0.008, 0.01), body=2),
             box_mesh((0.005, 0.012, 0.006), (2, 3, 2), origin=(0.017 + gap, 0.007, 0.0101), body=3), box_mesh((0.016, 0.014, 0.004), (4, 4, 1), origin=(0.003, 0.006, 0.016), body=4)]
    mesh = tc.merge_meshes([tc.shift_faces(part, 6 * k) for k, part in enumerate(parts)])
    study = cc.study([Fixed(faces=faces(5, 14)), Displacement(faces=faces(24), ux=0.0, uy=0.0, uz=-4e-6, amplitude="press")],
                     [cc.rubbing(), cc.touching((8,), (13,)), cc.touching((12,), (23,))], {body: cc.STEEL for body in (1, 2, 3, 4)}, type="quasi_static",
                     loads=[ForceLoad(faces=faces(9), vector=(0.0, MU * 7350.0, 0.0), amplitude="push")], transient=TransientOptions(duration=2.0),
                     amplitudes=[ec.amplitude("press", (0.0, 0.0), (1.0, 1.0), (2.0, 1.0)), ec.amplitude("push", (0.0, 0.0), (1.0, 0.0), (2.0, q))],
                     nonlinear=cc.steps_of(0.125, large_deformation=False))
    return mesh, csc.asking(study)


@pytest.mark.parametrize("gap", [1e-3, 2e-5])
def test_an_open_wall_beside_the_way_does_not_take_the_name_from_a_slide(gap):
    """The push goes along the wall. The block turns by a hair as it slides, which closes the wall by a hair: that is not in the way."""
    error = stop_of(*between_base_and_plate(1.1, gap))
    assert error.code == "contact_slides" and error.details["free_motions"] == ["body 2: translation along y"]
    assert error.details["sliding_share"] == pytest.approx(1.0, abs=5 * SHARE_TOL) and "open_contacts_in_the_way" not in error.details
    last = error.partial.steps[-1].meta
    assert last["open_contacts"] == [1] and last["open_contacts_in_the_way"] == []


def test_a_stop_before_an_open_wall_names_the_wall():
    """The friction is used up and the wall is not met yet, and the run is given too few iterations to get there: no slide, but the message says what
    the body rests on and what will catch it."""
    error = stop_of(*beside_a_touching_wall(1.2, ahead=True, gap=2e-5, nl_max_iterations=5))
    assert error.code != "contact_slides" and error.details["open_contacts_in_the_way"] == [1]
    assert error.details["free_motions"] == ["body 2: translation along x"] and error.details["sliding_share"] == pytest.approx(1.0, abs=0.02)
    assert "until contact(s) 1, open now, are met" in error.message


def test_a_share_that_is_not_known_well_is_judged_by_its_bound(monkeypatch):
    """With one step for the search the two bounds are far apart: the step keeps both, and the check judges the upper one and says so."""
    mesh, study = fsc.joint_mesh(), csc.asking(fsc.uniform_joint(0.5, ForceLoad(faces=faces(8), vector=(0.0, 0.3 * MU * P * AREA, 0.0))))
    well = csc.run(mesh, study)
    assert "sliding_share_bound" not in well.steps[-1].meta and "lie between" not in check_of(well, "contact_near_sliding").message
    monkeypatch.setattr(kernel, "SHARE_STEPS", 1)
    last, check = (result := csc.run(mesh, study)).steps[-1].meta, check_of(result, "contact_near_sliding")
    print(f"\n{well.steps[-1].meta['sliding_share']:.6f}; {check.message}")
    assert last["sliding_share"] < last["sliding_share_bound"] and check.value == pytest.approx(last["sliding_share_bound"], rel=1e-9)
    assert last["sliding_share"] <= well.steps[-1].meta["sliding_share"] * (1.0 + 1e-9) <= last["sliding_share_bound"] * (1.0 + 2e-9)
    assert "is known only to lie between" in check.message and "the larger number is judged" in check.message
    assert (check.status == "warn") is (check.value > adapter.NEAR_SLIDING_WARN)


def test_round_off_is_nothing_of_the_friction():
    check = check_of(beside_walls((0.0, 0.0)), "contact_near_sliding")
    assert check.status == "pass" and check.value < 1e-9 and "use nothing of what friction can hold" in check.message
    assert "e-1" not in check.message and "are open there" not in check.message and "(load factor 1)" in check.message


def test_a_block_that_is_only_pressed_uses_nothing_of_the_friction():
    result = csc.run(cc.pushed_block(), csc.asking(fsc.small_block(0.0)))
    check = check_of(result, "contact_near_sliding")
    assert all(0.0 <= step.meta["sliding_share"] < 1e-9 for step in result.steps) and result.summary["contact"]["max_sliding_share"] < 1e-9
    assert check.status == "pass" and check.value < 1e-9 and "on the motions that friction alone holds" in check.message and "holds no body" not in check.message
    assert result.summary["contact"]["held_by_friction"] == ["body 2: translation along x", "body 2: translation along y", "body 2: rotation about z"]


def test_the_loads_that_friction_cannot_carry_stop_the_run():
    """Loads that grow together slide at every size, so the run ends at the start. Pressed first, the block holds until the push is 1.0."""
    error = stop_of(cc.pushed_block(), csc.asking(fsc.small_block(1.01)))
    assert error.code == "contact_slides" and "body 2: translation along x" in error.message and "prescribed movement" in error.hint
    assert error.details["sliding_share"] == pytest.approx(1.01, abs=SHARE_TOL) and error.details["last_load_factor"] == 0.0
    error = stop_of(cc.pushed_block(), csc.asking(fsc.pressed_then_pushed(1.25)))
    assert error.code == "contact_slides" and 1.25 * (error.details["time_reached"] - 1.0) == pytest.approx(1.0, abs=0.01)
    summary = error.partial.summary
    assert summary["completed"] is False and summary["restart"]["contact_points"] == summary["contact"]["n_points"]


def test_an_event_that_pushes_too_hard_stops_at_a_time():
    """Pressed for 2 s, then pushed: the friction is used up at 7 s of 10 s."""
    amplitudes = [ec.amplitude("press", (0.0, 0.0), (2.0, 1.0), (10.0, 1.0)), ec.amplitude("push", (0.0, 0.0), (2.0, 0.0), (10.0, 1.6))]
    shear = MU * P  # the push reaches 1.0 at 7 s
    loads = [ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -P * AREA), amplitude="press"), ForceLoad(faces=faces(TOP), vector=(shear * AREA, 0.0, 0.0), amplitude="push"),
             *fsc.shear_forces(shear, amplitude="push")]
    study = cc.base_held(loads=loads, type="quasi_static", amplitudes=amplitudes, transient=TransientOptions(duration=10.0), nonlinear=cc.steps_of(0.1, large_deformation=False))
    error = stop_of(fsc.joint_mesh(), csc.asking(study))
    assert error.code == "contact_slides" and error.details["time_reached"] == pytest.approx(7.0, abs=0.01) and "7" in error.message
    assert error.partial.summary["contact"]["max_sliding_share"] == pytest.approx(1.0, abs=0.01)
    assert check_of(error.partial, "contact_near_sliding").status == "warn"


@pytest.mark.parametrize("large", [False, True])
def test_a_starting_gap_leaves_a_moment_with_small_deformation(large):
    """Friction acts on the two undeformed faces, which lie ``gap`` apart: the moment ``T gap`` is left over, and the note says how much."""
    gap = 1e-5
    result = csc.run(fsc.joint_mesh(gap), csc.asking(fsc.uniform_joint(0.5, large=large)))
    said = [note for note in result.provenance.notes if "leaves a moment" in note]
    if large:
        assert not said
        return
    note, = said
    moment = [float(part) for part in note.split("moment of (")[1].split(")")[0].split(",")]
    row, = result.summary["contact"]["pairs"]
    print(f"\n{note}")
    assert np.linalg.norm(moment) == pytest.approx(abs(row["friction_force"][0]) * gap, rel=1e-3) and abs(moment[1]) == max(map(abs, moment))
    left = np.add(check_of(result, "equilibrium").details["applied_moment"], check_of(result, "equilibrium").details["reaction_moment"])
    assert np.abs(left).max() == pytest.approx(np.linalg.norm(moment), rel=1e-3)


# ------------------------------------------------------------------------------------------------- beside other things
def test_friction_beside_a_tie():
    """Block 2 rubs on block 1 and is tied to block 3: the uniform state of the hand passes all three."""
    mesh, q = cc.stack(0.0, 0.0), 0.5
    shear = q * MU * P
    loads = [ForceLoad(faces=faces(18), vector=(shear * AREA, 0.0, -P * AREA)), *fsc.shear_forces(shear, 3)]
    study = cc.base_held(contacts=[cc.rubbing(), Contact(kind="bonded", faces_a=faces(12), faces_b=faces(17))], bodies=(1, 2, 3), loads=loads,
                         nonlinear=cc.steps_of(0.5, large_deformation=False))
    result = csc.run(mesh, csc.asking(study, nl_tie_method="mortar"))
    off = cc.off_sheared(result.steps[-1], P, shear)
    print(f"\nbeside a tie: {off:.1e}")
    assert off < PATCH_TOL and csc.statuses(result)["equilibrium"] == "pass"


def test_the_note_on_the_tangent_names_friction_and_the_pressure_that_follows():
    study = cc.base_held(loads=[PressureLoad(faces=faces(TOP), magnitude=P)], nonlinear=cc.steps_of(0.5, large_deformation=True))
    notes = csc.run(cc.pushed_block(), csc.asking(study, nl_load_stiffness="full")).provenance.notes
    assert sum("friction is in the tangent in full" in note for note in notes) == 1 and sum("the full load stiffness of the follower pressure" in note for note in notes) == 1
    notes = csc.run(cc.pushed_block(), csc.asking(study, nl_load_stiffness="symmetric")).provenance.notes
    assert sum("friction is in the tangent in full" in note for note in notes) == 1 and not any("full load stiffness" in note for note in notes)


INTERFERENCE, FIT_MU = 1.5e-5, 0.15


def press_fit():
    """Two rings of one length, the inner one too large by ``INTERFERENCE`` in radius, and the pressure between them by Lame."""
    a, b, c = cc.BORE, cc.MIDDLE, cc.OUTER
    mesh = cc.rings((3, 6, 3), (4, 8, 4))
    nodes, inner = mesh.nodes.copy(), tc.body_nodes(mesh, 1)
    r = np.hypot(nodes[inner, 0], nodes[inner, 1])
    nodes[inner, :2] *= (1.0 + INTERFERENCE / r * (r - a) / (b - a))[:, None]
    pressure = cc.E * INTERFERENCE * (c**2 - b**2) * (b**2 - a**2) / (2.0 * b**3 * (c**2 - a**2))
    return dataclasses.replace(mesh, nodes=nodes, meta={}), pressure, FIT_MU * pressure * 0.5 * math.pi * b * cc.LENGTH


def pulled_out(q: float, limit: float):
    supports = [Frictionless(faces=faces(3, 4, 9, 10, 11))]
    return csc.asking(cc.study(supports, [cc.rubbing(FIT_MU, ((cc.INNER_SIDE,), (cc.OUTER_SIDE,)))], {1: cc.NO_LATERAL, 2: cc.NO_LATERAL}, type="quasi_static",
                               loads=[ForceLoad(faces=faces(6), vector=(0.0, 0.0, q * limit), amplitude="pull")], amplitudes=[ec.amplitude("pull", (0.0, 0.0), (1.0, 0.0), (2.0, 1.0))],
                               transient=TransientOptions(duration=2.0), nonlinear=cc.steps_of(0.25, large_deformation=False)))


@pytest.mark.parametrize("q", [0.5, 0.9])
def test_a_press_fit_that_holds(q):
    mesh, pressure, limit = press_fit()
    result = csc.run(mesh, pulled_out(q, limit))
    row, = result.summary["contact"]["pairs"]
    mean = np.abs(row["friction_force"][2]) / (q * limit)
    print(f"\npulled with {q} of mu p A: share {result.summary['contact']['sliding_share']:.5f}, force {mean:.6f}, roughness {row['roughness']:.3g}")
    assert result.summary["contact"]["sliding_share"] == pytest.approx(q, rel=FIT_TOL) and mean == pytest.approx(1.0, rel=FORCE_TOL)
    assert "scatters with the pressure" in row["max_shear_note"]


@pytest.mark.slow
def test_a_press_fit_that_is_pulled_apart():
    mesh, _, limit = press_fit()
    error = stop_of(mesh, pulled_out(1.2, limit))
    reached = 1.2 * (error.details["time_reached"] - 1.0)
    print(f"pulled apart at {reached:.4f} of mu p A")
    assert error.code == "contact_slides" and reached == pytest.approx(1.0, rel=FIT_TOL)


# ----------------------------------------------------------------------------------------------------- stored and loaded
def test_a_result_with_friction_is_stored_and_loaded(tmp_path):
    mesh = cc.pushed_block()
    result = csc.run(mesh, csc.asking(fsc.small_block(0.8)))
    loaded = store.load_result(tmp_path, store.save_result(tmp_path, result, mesh, dtype="float64"))
    for mine, theirs in zip(result.steps, loaded.steps, strict=True):
        for name in ("contact_shear", "contact_slip", "contact_pressure"):
            assert np.array_equal(mine.node_fields[name], theirs.node_fields[name], equal_nan=True)
        assert theirs.meta["sliding_share"] == mine.meta["sliding_share"] and theirs.meta["contacts"] == mine.meta["contacts"]
    assert loaded.summary["contact"] == json.loads(json.dumps(result.summary["contact"]))
    assert {check.name for check in loaded.checks} >= {"contact_stick_stiffness", "contact_near_sliding"}


def test_the_state_of_a_stopped_run_makes_no_columns_in_the_tables(tmp_path):
    mesh = cc.pushed_block()
    partial = stop_of(mesh, csc.asking(fsc.pressed_then_pushed(1.25))).partial
    assert partial.steps[-1].elem_fields["contact_elastic_slip_ip"].ndim == 3
    tables.write_tables(partial, mesh, tmp_path / "tables")
    said = "\n".join(path.read_text(encoding="utf-8") for path in (tmp_path / "tables").glob("*.json"))
    assert "contact_elastic_slip_ip" in said and "contact_elastic_slip_ip_0" not in said


def test_the_codes_and_constants_are_those_of_the_contact_module():
    from fea.nonlinear import restart

    assert restart.CONTACT_STATE_MISSING == kernel.STATE_MISSING
    assert adapter.NEAR_SLIDING_WARN < kernel.SLIDING_SHARE
    assert not set(adapter.FRICTION_UNITS) & set(adapter.CONTACT_UNITS)
