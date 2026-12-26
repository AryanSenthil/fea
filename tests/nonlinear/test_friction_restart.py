"""A stopped run with friction goes on from its stored result: which way the joint was sheared is part of what is stored.

The displacement does not say it: the same place is reached with a shear forth and with a shear back.
"""

from __future__ import annotations

import json

import contact_cases as cc
import contact_study_cases as csc
import event_cases as ec
import friction_study_cases as fsc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces

from fea.core.errors import ConvergenceError, InputError
from fea.core.study import Displacement, ForceLoad, TransientOptions
from fea.nonlinear import restart
from fea.results import store

#: The end of the run in two parts against the run in one, over the largest value, by the float type of the stored result.
SAME = {"float64": 1.0e-8, "float32": 1.0e-6}
P, MU, TOP = fsc.P, fsc.MU, fsc.TOP


def back_a_little(**options):
    """The uniform joint of ``test_friction_history``: pressed, pushed to 0.8 mu P and moved half the way back, which leaves 0.4 mu P by hand."""
    stiffness = 4.0e14
    amplitudes = [ec.amplitude("press", (0.0, 0.0), (0.25, 1.0), (1.0, 1.0)), ec.amplitude("push", (0.0, 0.0), (0.25, 0.0), (0.5, 1.0), (1.0, 0.5))]
    shear = 0.8 * MU * P
    give = 2 * tc.HEIGHT / (cc.E / 2.0) + 1.0 / stiffness
    loads = [ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -P * fsc.AREA), amplitude="press"), *fsc.shear_forces(shear, amplitude="push")]
    study = cc.base_held(Displacement(faces=faces(TOP), ux=shear * give, uy=0.0, amplitude="push"), loads=loads, type="quasi_static", amplitudes=amplitudes,
                         transient=TransientOptions(duration=1.0, output_interval=1.0), nonlinear=cc.steps_of(0.0625, large_deformation=False))
    return fsc.joint_mesh(), csc.asking(study, nl_contact_stiffness=stiffness, **options)


def forth_and_back(large: bool, **options):
    """The small block pressed, moved until its whole face slides, and moved back: the turn is at 0.75 s."""
    amplitudes = [ec.amplitude("press", (0.0, 0.0), (0.25, 1.0), (1.0, 1.0)), ec.amplitude("move", (0.0, 0.0), (0.25, 0.0), (0.75, 1.0), (1.0, 0.5))]
    study = cc.base_held(Displacement(faces=faces(TOP), ux=2.0e-5, uy=0.0, amplitude="move"), material=cc.STEEL, type="quasi_static", amplitudes=amplitudes,
                         loads=[ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -P * fsc.SMALL_AREA), amplitude="press")],
                         transient=TransientOptions(duration=1.0, output_interval=1.0), nonlinear=cc.steps_of(0.0625, large_deformation=large))
    return cc.pushed_block(), csc.asking(study, **options)


def limited(study, increments: int):
    """The study cut short. An event may always take two increments for each of its output times, so these have one output time."""
    return study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"max_increments": increments})})


def continued(study, folder):
    return study.model_copy(update={"solver": study.solver.model_copy(update={"extra": {**study.solver.extra, "nl_restart_from": str(folder)}})})


def stop_after(mesh, study, increments: int):
    with pytest.raises(ConvergenceError) as info:
        csc.run(mesh, limited(study, increments))
    return info.value.partial


def stored(tmp_path, mesh, study, increments: int, dtype: str = "float64"):
    partial = stop_after(mesh, study, increments)
    return partial, tmp_path / "results" / store.save_result(tmp_path, partial, mesh, dtype=dtype)


def apart(one, other) -> dict[str, float]:
    """Displacement and shear at the end, over the largest value of each."""
    out = {}
    for name in ("displacement", "contact_shear"):
        a, b = (np.nan_to_num(result.steps[-1].node_fields[name]) for result in (one, other))
        out[name] = float(np.abs(a - b).max() / np.abs(a).max())
    return out


@pytest.mark.parametrize("dtype", list(SAME))
def test_a_joint_that_was_pushed_goes_back_a_little(tmp_path, dtype):
    mesh, study = back_a_little()
    whole = csc.run(mesh, study)
    partial, folder = stored(tmp_path, mesh, study, 8, dtype)
    assert partial.steps[-1].value == pytest.approx(0.5) and partial.summary["contact"]["pairs"][0]["friction_used"] == pytest.approx(0.8, rel=1e-6)
    result = csc.run(mesh, continued(study, folder))
    off, row = apart(whole, result), result.summary["contact"]["pairs"][0]
    print(f"\n{dtype}: {({k: f'{v:.1e}' for k, v in off.items()})} apart, {row['friction_used']:.8f} of the limit at the end")
    assert max(off.values()) < SAME[dtype]
    assert row["friction_used"] == pytest.approx(0.4, rel=1e-5)  # by hand; without the state it would be 0.4 the other way


@pytest.mark.parametrize("dtype", list(SAME))
@pytest.mark.parametrize(("increments", "at"), [(10, 0.625), (12, 0.75)], ids=["while it slides", "at the turn"])
@pytest.mark.parametrize("large", [False, True])
def test_a_face_that_slides_goes_on_and_turns(tmp_path, monkeypatch, large, increments, at, dtype):
    """The shear is judged at the points, over the largest it can be. Stopped at a turn, every point starts to stick again from the stored place, and
    float32 rounds that place: the stick stiffness makes a shear of up to one rounding of the largest movement, which is more than 1e-6 of the limit. The shear at
    the points is printed and not judged for that case; the displacement is judged for all."""
    mesh, study = forth_and_back(large)
    whole = fsc.watched_run(monkeypatch, mesh, study)
    partial, folder = stored(tmp_path, mesh, study, increments, dtype)
    row = partial.summary["contact"]["pairs"][0]
    assert partial.steps[-1].value == pytest.approx(at) and row["sticking_area"] == 0.0 and row["sliding_area"] > 0.0
    parts = fsc.watched_run(monkeypatch, mesh, continued(study, folder))
    off = apart(whole.result, parts.result)
    one, other = (cc.point_shear(run.contacts, run.states[-1][1]) for run in (whole, parts))
    points = float(np.abs(one - other).max() / (MU * P))
    rounding = float(np.finfo(np.float32).eps * np.abs(whole.states[-1][0]).max() * row["stick_stiffness"] / (MU * P))
    print(f"\n{'large' if large else 'small'}, stopped at {at} s, {dtype}: {({k: f'{v:.1e}' for k, v in off.items()})} apart, shear at the points {points:.1e} of mu P, one rounding {rounding:.1e}")
    assert off["displacement"] < SAME[dtype]
    if (dtype, at) != ("float32", 0.75):
        assert points < SAME[dtype]


def test_what_a_stopped_run_stores():
    mesh, study = back_a_little()
    partial = stop_after(mesh, study, 8)
    record, points = partial.summary["restart"], partial.summary["contact"]["n_points"]
    field = partial.steps[-1].elem_fields[restart.CONTACT_FIELD]
    assert (record["contact_elastic_field"], record["contact_points"]) == (restart.CONTACT_FIELD, points)
    assert field.shape == (mesh.n_tets, -(-points // mesh.n_tets), 2) and not field.reshape(-1, 2)[points:].any()
    assert np.linalg.norm(field.reshape(-1, 2)[:points], axis=1) == pytest.approx(0.8 * MU * P / 4.0e14, rel=1e-6)
    assert all(restart.CONTACT_FIELD not in step.elem_fields for step in partial.steps[:-1])


def test_a_run_without_friction_stores_nothing_of_it():
    mesh, study = fsc.RECORDED_STUDIES["stopped event"]()
    partial = fsc.outcome(mesh, study)
    assert not any(name.startswith("contact") for name in partial.summary["restart"])
    assert all(restart.CONTACT_FIELD not in step.elem_fields for step in partial.steps)


# ---------------------------------------------------------------------------------------------------------- refusals
def refused(mesh, study, folder) -> InputError:
    with pytest.raises(InputError) as info:
        csc.run(mesh, continued(study, folder))
    return info.value


def test_other_friction_is_another_run(tmp_path):
    mesh, study = back_a_little()
    _, folder = stored(tmp_path, mesh, study, 7)
    rougher = study.model_copy(update={"contacts": [cc.rubbing(0.4)]})
    for other in (rougher, back_a_little(nl_contact_stick_ratio=0.5)[1], back_a_little(nl_contact_following="a")[1]):
        error = refused(mesh, other, folder)
        assert error.code == restart.STUDY_MISMATCH and error.details["differs"] == ["contacts"]


@pytest.mark.parametrize("case", ["not named", "not there", "not finite", "too many points"])
def test_a_stored_state_that_lacks_the_friction_or_is_damaged(tmp_path, case):
    mesh, study = back_a_little()
    partial = stop_after(mesh, study, 8)
    fields, record = partial.steps[-1].elem_fields, partial.summary["restart"]
    if case == "not named":
        del record["contact_elastic_field"], record["contact_points"], fields[restart.CONTACT_FIELD]
    elif case == "not there":
        del fields[restart.CONTACT_FIELD]
    elif case == "not finite":
        fields[restart.CONTACT_FIELD][0, 0, 0] = np.nan
    else:
        record["contact_points"] += 1
    folder = tmp_path / "results" / store.save_result(tmp_path, partial, mesh)
    json.loads((folder / store.RESULT_JSON).read_text(encoding="utf-8"))
    error = refused(mesh, study, folder)
    print(f"\n{case}: {error.code}: {error.message}")
    assert error.code == (restart.CONTACT_STATE_MISSING if case == "not named" else restart.STATE_DAMAGED)
    assert "from the start" in error.hint


def test_the_elastic_slip_goes_into_the_field_and_back():
    slips = np.random.default_rng(3).normal(size=(17, 2))
    for n_tets in (3, 17, 40):
        field = restart._packed(slips, n_tets)
        assert field.shape[0] == n_tets and field.ndim == 3 and np.array_equal(restart._unpacked(field, 17, n_tets), slips)
        with pytest.raises(ValueError, match="points"):
            restart._unpacked(field, 16, n_tets)
