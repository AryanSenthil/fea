"""Going on from a run with contact that was stopped: it ends where the run in one go ends, and only with the same contacts.

The displacement is all that is stored of a contact. The slide is measured from the undeformed mesh and the set of closed points follows from
the gaps, so nothing else is needed; the way a contact was set up is among the marks that both runs must share.
"""

from __future__ import annotations

import contact_cases as cc
import contact_study_cases as csc
import event_cases as ec
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces

from fea.core.errors import ConvergenceError, InputError
from fea.core.study import Displacement, Frictionless, PressureLoad, TransientOptions
from fea.nonlinear.extras import RESTART_OPTION
from fea.nonlinear.restart import input_marks
from fea.results import store

#: The end of the continued run against that of the run in one go, over the largest displacement (the design's gate).
END_TOL = 1.0e-8
#: Against the hand values at the end, relative to the yield stress (the gate of a history of one axis).
HAND_TOL = 1.0e-6
TOP, GAP, STIFFNESS = 12, 5e-6, 1.0e15
#: Closes, holds, opens, and closes again farther: seconds, and how far the top is pushed down (m).
AT, PUSH = np.array([0.0, 3.0, 5.0, 8.0, 10.0]), np.array([0.0, 4.0e-5, 4.0e-5, -1.0e-5, 6.0e-5])


def event(folder=None, limit: int = 200, **extra):
    """Two held blocks that yield, pushed together through a gap, apart and together again."""
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES)), Displacement(faces=faces(TOP), uz=-PUSH[-1], amplitude="push")],
                     materials={1: tc.HARDENING, 2: tc.HARDENING}, type="quasi_static",
                     amplitudes=[ec.amplitude("push", *zip(AT.tolist(), (PUSH / PUSH[-1]).tolist(), strict=True))],
                     transient=TransientOptions(duration=AT[-1], output_interval=AT[-1] / 2),
                     nonlinear=cc.steps_of(0.05, plasticity=True, large_deformation=False, max_increments=limit))
    more = {} if folder is None else {RESTART_OPTION: str(folder)}
    return csc.asking(study, **{"nl_contact_stiffness": STIFFNESS, **more, **extra})


def falling(folder=None, limit: int = 200, **extra):
    """A block that contact alone holds, pressed down through a gap by one load factor, with large deformation."""
    study = cc.study([Frictionless(faces=faces(*cc.GUIDES))], loads=[PressureLoad(faces=faces(TOP), magnitude=cc.P)],
                     nonlinear=cc.steps_of(0.2, max_increments=limit))
    return csc.asking(study, **({} if folder is None else {RESTART_OPTION: str(folder)}), **extra)


def stop(workspace, mesh, study):
    """Run a study that runs out of increments and store what it reached: the folder and the error."""
    with pytest.raises(ConvergenceError) as info:
        csc.run(mesh, study)
    return workspace / "results" / store.save_result(workspace, info.value.partial, mesh, dtype="float64"), info.value


def apart(a, b) -> float:
    one, other = (step.node_fields["displacement"] for step in (a.steps[-1], b.steps[-1]))
    return float(np.abs(one - other).max() / np.abs(other).max())


@pytest.mark.parametrize(("limit", "status"), [(8, "closed"), (16, "open")])
def test_a_history_stopped_with_the_contact_closed_or_open_goes_on_to_the_same_end(tmp_path, limit, status):
    mesh = tc.two_blocks(gap=GAP)
    whole = csc.run(mesh, event())
    folder, error = stop(tmp_path, mesh, event(limit=limit))
    assert error.partial.steps[-1].meta["contacts"][0]["status"] == status
    rest = csc.run(mesh, event(folder))
    off = apart(rest, whole)

    want, plastic = cc.uniaxial_joint(PUSH, GAP, 2 * tc.HEIGHT, STIFFNESS)
    last = rest.steps[-1]
    by_hand = np.abs(cc.stress_of(last) + want[-1] * np.outer([0, 0, 1], [0, 0, 1])).max() / cc.SY
    strain = np.abs(last.elem_fields["plastic_strain_ip"] - plastic[-1]).max() / 1e-3
    print(f"\nstopped {status} at {error.details['time_reached']:g} s: end {off:.1e}, stress by hand {by_hand:.1e}, plastic strain {strain:.1e}")
    assert off <= END_TOL
    assert max(by_hand, strain) <= HAND_TOL and plastic[-1] > 1e-4
    assert rest.summary["completed"] is True and rest.steps[0].value > error.details["time_reached"] and last.value == AT[-1]
    assert rest.summary["contact"]["pairs"][0]["force"][2] == pytest.approx(-want[-1] * tc.SIDE**2, rel=HAND_TOL)


def test_a_block_held_by_contact_alone_goes_on_under_its_load(tmp_path):
    mesh = tc.two_blocks(gap=1e-5)
    whole = csc.run(mesh, falling())
    folder, _ = stop(tmp_path, mesh, falling(limit=2))
    rest = csc.run(mesh, falling(folder))
    off = apart(rest, whole)
    print(f"\nheld by contact alone: {off:.1e}")
    assert off <= END_TOL
    assert rest.summary["contact"]["held_by_contact"] == ["body 2: translation along z"]
    assert rest.summary["model"] == "svk" and cc.off_uniform(rest.steps[-1], cc.P) < 1e-9


OTHER = {"another stiffness": {"nl_contact_stiffness": 2.0e15}, "the other side": {"nl_contact_following": "a"},
         "another reach": {"nl_contact_reach": 2e-3}, "another slip limit": {"nl_contact_slip_limit": 0.02}}


@pytest.fixture(scope="module")
def stopped(tmp_path_factory):
    mesh = tc.two_blocks(gap=GAP)
    return mesh, stop(tmp_path_factory.mktemp("stopped"), mesh, event(limit=8, nl_contact_following="b"))[0]


@pytest.mark.parametrize("case", list(OTHER))
def test_another_contact_is_refused(stopped, case):
    mesh, folder = stopped
    with pytest.raises(InputError) as info:
        csc.run(mesh, event(folder, **{"nl_contact_following": "b", **OTHER[case]}))
    assert info.value.code == "restart_study_mismatch" and info.value.details["differs"] == ["contacts"]


def test_the_same_contact_said_in_other_words_goes_on(stopped):
    """The marks hold what the contact was solved with, not the options: the side the rule takes may be named."""
    mesh, folder = stopped
    assert csc.run(mesh, event(folder, nl_contact_following="b", nl_contact_slip_limit=0.03)).summary["completed"] is True


def test_the_marks_of_a_study_without_a_contact_are_what_they_were():
    _, study = csc.recorded_plastic()
    materials = tc.materials_of(study)
    before = input_marks(study, materials, {})
    assert before == input_marks(study, materials, {}, None, None, None)
    assert before["contacts"] != input_marks(study, materials, {}, None, None, [{"contact": 0}])["contacts"]
