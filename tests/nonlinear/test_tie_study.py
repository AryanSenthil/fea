"""A nonlinear_static study whose bonded contacts join separate meshes, through the study adapter.

The adapter ties such a contact only when the study says so with ``nl_tie_method``; without the key its refusal is
the one it always gave. The answers are compared with ``tie_nl_cases.linear_tied_solve`` (the linear path's stiffness
and loads, the composed map and SuperLU), with the applied load, with Euler's closed form and with the run in one go.
"""

import dataclasses
import json
import types

import numpy as np
import pytest
import tie_nl_cases as tc

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
from fea.core.geometry import BodiesById
from fea.core.study import Contact, Displacement, Fixed, ForceLoad, MaterialAssignment
from fea.core.testing import box_mesh
from fea.fem import ties
from fea.nonlinear import arclength, restart
from fea.nonlinear.extras import EXTRA_OPTIONS, RESTART_OPTION, TIE_OPTION, TIE_PREFIX
from fea.nonlinear.study import plan_study, run_nonlinear_study, supported
from fea.results import store

faces = tc.faces

#: The sentence the adapter always had for a bonded contact between separate meshes; it stays for a study without the key.
NO_TIE = ("bonded contact 0 joins faces that do not share their nodes (0 of 25 are common): the in-house nonlinear solver "
          "has no tie between separate meshes")
#: The general refusal of the adapter, with every reason in its message.
NOT_SUPPORTED = "nonlinear_study_not_supported"
#: Reaction resultant against the applied load, and a linear material against the linear tied solve, relative (the plan's gates).
BALANCE_TOL = 1.0e-8
LINEAR_TOL = 1.0e-8
#: A continued run against the run in one go, relative to the largest value (the plan's gate; measured 5e-16 to 4e-15).
RESTART_TOL = 1.0e-12
#: The buckling load of a column of two tied halves against Euler's closed form (the gate of the plan's third amendment).
EULER_TOL = 0.01
LOAD = (30.0, 10.0, 100.0)


def _blocks(loads=None, **options):
    """``two_blocks`` on a fixed base with a force on its top: the upper block is held through the joint alone."""
    loads = [ForceLoad(faces=faces(12), vector=LOAD)] if loads is None else loads
    return tc.two_blocks(), tc.tie_study([Fixed(faces=faces(5))], loads, **options)


def _run(mesh, study):
    return run_nonlinear_study(mesh, study, tc.materials_of(study))


def _says(study, mesh=None):
    return supported(study, mesh=mesh, materials=tc.materials_of(study) if mesh is not None else None)


def _apart(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def _statuses(result) -> dict[str, str]:
    return {check.name: check.status for check in result.checks}


# --------------------------------------------------------------------------------------------- the options
def test_the_tie_options_are_those_of_the_tie_builder_under_the_prefix_of_this_solver():
    assert TIE_PREFIX == ties.NONLINEAR_PREFIX == "nl_tie_" and TIE_OPTION == TIE_PREFIX + "method"
    mine = {key: EXTRA_OPTIONS[key] for key in EXTRA_OPTIONS if key.startswith(TIE_PREFIX)}
    theirs = {TIE_PREFIX + key[len(ties.EXTRA_PREFIX):]: entry for key, entry in ties.EXTRA_OPTIONS.items()}
    assert set(mine) == set(theirs) == {"nl_tie_method", "nl_tie_dependent", "nl_tie_position_tolerance"}
    _, study = _blocks()
    assert ties.option_prefix(study) == TIE_PREFIX  # the builder reads these very keys for a nonlinear_static study
    # no default for the method: the key is what asks for a tie. The others are the builder's defaults.
    assert mine[TIE_OPTION][0] is None
    assert mine["nl_tie_dependent"][0] == theirs["nl_tie_dependent"][0] == "auto"
    assert mine["nl_tie_position_tolerance"][0] is None and theirs["nl_tie_position_tolerance"][0] is None
    assert all(method in mine[TIE_OPTION][1] for method in ties.METHODS)
    assert all(f" {side}" in mine["nl_tie_dependent"][1] for side in ties.DEPENDENT_CHOICES)
    assert "Not given" in mine[TIE_OPTION][1] and "refused" in mine[TIE_OPTION][1]
    for key in mine:
        if key != TIE_OPTION:
            assert TIE_OPTION in mine[key][1], key  # says that it counts only with the method


def test_without_the_key_a_bonded_contact_between_separate_meshes_is_refused_as_it_always_was():
    mesh, study = _blocks()
    assert plan_study(study).ties is False
    assert _says(study, mesh) == (False, NO_TIE)
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, study)
    assert err.value.code == NOT_SUPPORTED and NO_TIE in err.value.message and "backend 'ccx'" in err.value.hint
    # a tie key at its default says nothing and changes nothing
    default = study.model_copy(update={"solver": study.solver.model_copy(update={"extra": {"nl_tie_dependent": "auto"}})})
    assert _says(default, mesh) == (False, NO_TIE) and _says(default) == (True, "")
    # any other value would be left unread without the method: that is said
    for extra, words in (({"nl_tie_dependent": "a"}, "nl_tie_dependent applies only with nl_tie_method"),
                         ({"nl_tie_dependent": "a", "nl_tie_position_tolerance": 1e-4},
                          "nl_tie_dependent, nl_tie_position_tolerance apply only with nl_tie_method")):
        idle = study.model_copy(update={"solver": study.solver.model_copy(update={"extra": extra})})
        ok, reason = _says(idle, mesh)
        assert ok is False and NO_TIE in reason and words in reason
        ok, reason = _says(idle)
        assert ok is False and words in reason and "do not share" not in reason


def test_the_study_runner_sends_the_study_to_this_solver_only_with_the_key():
    from fea.studies import run as runner

    mesh, study = _blocks()
    cells = runner.supported(study, mesh, tc.materials_of(study))["nonlinear_static"]
    assert cells["inhouse"].status == "no" and NO_TIE in cells["inhouse"].reason
    asking = tc.asking_for_ties(study)
    cells = runner.supported(asking, mesh, tc.materials_of(study))["nonlinear_static"]
    assert cells["inhouse"].status == "yes"
    result = runner.run_study(mesh, asking, tc.materials_of(study), backend="auto", confidence=False)
    assert result.summary["backend"].startswith("inhouse") and len(result.summary["ties"]) == 1
    assert _statuses(result)["equilibrium"] == "pass"


# ------------------------------------------------------------------------------------------- end to end
@pytest.mark.parametrize("method", ties.METHODS)
def test_a_tied_study_runs_end_to_end(method):
    mesh, plain = _blocks()
    study = tc.asking_for_ties(plain, method)
    assert plan_study(study).ties is True
    assert _says(study) == (True, "") and _says(study, mesh) == (True, "")
    result = _run(mesh, study)
    summary = result.summary
    json.dumps(summary)

    statuses = _statuses(result)
    assert statuses["equilibrium"] == "pass" and statuses["rigid_body_restraint"] == "pass"
    assert statuses["nonlinear_converged"] == "pass" and summary["completed"] is True
    total = np.asarray(summary["reaction_total"], dtype=np.float64)
    balance = np.abs(total + np.asarray(LOAD)).max() / np.abs(LOAD).max()
    assert balance < BALANCE_TOL and np.allclose(summary["applied_total"], LOAD, rtol=1e-12)

    tied = tc.tied_constraints(mesh, study)
    report = tied.reports[0]
    assert report.method == method
    (entry,) = summary["ties"]
    assert entry["method"] == method and entry["dependent"] == report.dependent == "b" and entry["reason"] == "finer mesh"
    assert entry["n_tied"] == entry["n_total"] == entry["n_dependent_nodes"] == 49
    assert (entry["transfer_defect"] < 1e-12) == (method == "mortar")  # mortar hands a uniform pressure over exactly
    reduced = summary["tie"]
    assert reduced["n_unknowns"] == summary["n_free"] == tied.n_free and reduced["n_dependent_dofs"] == tied.n_tied_dofs == 147
    assert reduced["moved_masters"] is False and reduced["tangent"] == "host"

    u, reaction, _ = tc.linear_tied_solve(mesh, study, tied)
    last = result.steps[-1].node_fields
    du, dr = _apart(last["displacement"].reshape(-1), u), _apart(last["reaction_force"].reshape(-1), reaction)
    print(f"{method}: reaction resultant against the load {balance:.1e}; against the linear tied solve displacement {du:.1e}, "
          f"reaction {dr:.1e}; transfer defect {entry['transfer_defect']:.1e}")
    assert du < LINEAR_TOL and dr < LINEAR_TOL

    notes = result.provenance.notes
    assert sum(f"bonded contact 0 joins separate meshes and was tied by {method} ({TIE_OPTION})" in note for note in notes) == 1
    assert any("49 of the 49 nodes of side b follow side a (finer mesh)" in note for note in notes)
    assert any(note.startswith("tie: with a tie the tangent is reduced to its unknowns") for note in notes)
    assert any(note.startswith("tie: bonded contact 0 is tied by collocation") for note in notes) == (method == "collocation")
    assert not any("share their nodes" in note or "nothing was tied" in note for note in notes)


def test_the_dependent_side_and_the_tolerance_reach_the_tie_builder():
    mesh, plain = _blocks()
    result = _run(mesh, tc.asking_for_ties(plain, nl_tie_dependent="a"))
    (entry,) = result.summary["ties"]
    assert entry["dependent"] == "a" and entry["n_tied"] == 25 and entry["reason"] == "set by nl_tie_dependent"
    assert result.summary["tie"]["n_dependent_dofs"] == 75 and _statuses(result)["equilibrium"] == "pass"
    lifted = tc.two_blocks(gap=1e-3)  # the same gap everywhere: a small-deformation run may bridge it when it is told to
    study = tc.asking_for_ties(plain, nl_tie_position_tolerance=2e-3)
    assert _says(study, lifted) == (True, "")
    result = _run(lifted, study)
    (entry,) = result.summary["ties"]
    assert entry["tolerance"] == 2e-3 and entry["max_shift"] == pytest.approx(1e-3, rel=1e-9)
    total = np.asarray(result.summary["reaction_total"], dtype=np.float64)
    assert np.abs(total + np.asarray(LOAD)).max() < BALANCE_TOL * np.abs(LOAD).max()


def test_the_key_with_nothing_to_tie_changes_nothing_but_a_note():
    mesh = box_mesh((tc.SIDE, tc.SIDE, tc.HEIGHT), (2, 2, 1))
    _, both = _blocks([ForceLoad(faces=faces(6), vector=LOAD)])
    plain = both.model_copy(update={"contacts": [], "materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=tc.STEEL)],
                                    "solver": both.solver.model_copy(update={"device": "cpu"})})
    asking = tc.asking_for_ties(plain)
    assert _says(asking, mesh) == (True, "")
    without, with_key = run_nonlinear_study(mesh, plain, {1: tc.STEEL}), run_nonlinear_study(mesh, asking, {1: tc.STEEL})
    assert np.array_equal(without.steps[-1].node_fields["displacement"], with_key.steps[-1].node_fields["displacement"])
    assert with_key.summary["ties"] == [] and "tie" not in with_key.summary
    assert "ties" not in without.summary and "tie" not in without.summary  # a study without the key has the summary it had
    said = "nl_tie_method is set and no bonded contact of the study joins separate meshes: nothing was tied"
    assert said in with_key.provenance.notes and not any("tie" in note for note in without.provenance.notes)
    assert restart.tie_marks(types.SimpleNamespace(ties=[], reports=[])) is None


# ---------------------------------------------------------------------------------------------- refusals
def test_a_gap_that_varies_over_the_joint_is_refused_where_the_bodies_can_turn_far():
    flat, plain = _blocks([ForceLoad(faces=faces(12), vector=(0.0, 0.0, 100.0))])
    report = tc.tied_constraints(flat, plain).reports[0]
    rise = 0.5 * report.tolerance  # half the position tolerance: every node is still found
    mesh = tc.wedge_blocks(rise)
    spread = rise * np.hypot(1.0, rise / tc.SIDE)  # the gap at the far edge, along the normal of the sheared face

    small = tc.asking_for_ties(plain)
    assert _says(small, mesh) == (True, "")  # small deformations: the tie holds the gap as it is
    result = _run(mesh, small)
    (entry,) = result.summary["ties"]
    assert entry["shift_spread"] == pytest.approx(spread, rel=1e-9) and _statuses(result)["equilibrium"] == "pass"
    assert any(note.startswith("tie: the gap between the two sides varies by") for note in result.provenance.notes)

    large = small.model_copy(update={"nonlinear": small.nonlinear.model_copy(update={"large_deformation": True})})
    named = tc.asking_for_ties(plain, nl_model="svk")  # follows large rotations with large_deformation off as well
    for study, advice in ((large, "set nonlinear.large_deformation to false"), (named, "nl_model 'linear_elastic' or 'j2_small'")):
        ok, reason = _says(study, mesh)
        assert ok is False and "the gap between the two sides varies by" in reason and "large rotation" in reason and advice in reason
        with pytest.raises(NotSupportedError) as err:
            _run(mesh, study)
        error = err.value
        assert error.code == "tie_shift_large_rotation" and error.details["contacts"] == [0]
        assert error.details["shift_spread"] == pytest.approx(spread, rel=1e-9)
        assert "parallel" in error.hint and advice in error.hint and error.details["reasons"] == [reason]
        assert _says(study, flat) == (True, "")  # the same study on faces that lie on each other is taken
    assert "nl_model 'svk' follows large rotations" in _says(named, mesh)[1]
    # a small-deformation model named for a study with large_deformation on keeps the kinematics small
    kept_small = tc.asking_for_ties(large, nl_model="linear_elastic")
    assert _says(kept_small, mesh) == (True, "")


def test_a_tie_that_cannot_be_built_is_refused_with_the_code_and_the_hint_of_the_tie_builder():
    mesh, plain = _blocks()
    asking = tc.asking_for_ties(plain)
    apart = tc.two_blocks(gap=1e-3)
    ok, reason = _says(asking, apart)
    assert ok is False and "0.001 m apart" in reason and "nl_tie_position_tolerance" in reason
    with pytest.raises(NotSupportedError) as err:
        _run(apart, asking)
    assert err.value.code == "tie_faces_apart" and "nl_tie_position_tolerance" in err.value.hint
    assert _says(asking) == (True, "")  # without the mesh the options alone are judged

    for extra, words in (({TIE_OPTION: "glue"}, "unknown tie method 'glue'"), ({TIE_OPTION: None}, "unknown tie method None"),
                         ({"nl_tie_dependent": "c"}, "the dependent side of a tie must be"),
                         ({"nl_tie_position_tolerance": -1.0}, "the position tolerance of a tie must be a length above zero")):
        study = tc.asking_for_ties(plain, **extra)
        for said in (_says(study), _says(study, mesh)):
            assert said[0] is False and words in said[1] and "solver.extra['nl_tie_" in said[1]
        with pytest.raises(InputError) as err:
            _run(mesh, study)
        assert err.value.code == "tie_option_invalid" and words in err.value.message

    # an unknown key is named once, by the rule for every option of this solver
    unknown = tc.asking_for_ties(plain, nl_tie_colour="red")
    ok, reason = _says(unknown, mesh)
    assert ok is False and reason.count("nl_tie_colour") == 1 and "unknown option 'nl_tie_colour' in solver.extra" in reason
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, unknown)
    assert err.value.code == NOT_SUPPORTED


def test_other_contacts_and_other_problems_keep_the_words_of_the_adapter():
    mesh, plain = _blocks()
    sliding = plain.model_copy(update={"contacts": [*plain.contacts, Contact(kind="frictionless", faces_a=faces(2), faces_b=faces(8))]})
    said = "contact 1 is frictionless: the in-house nonlinear solver has no contact"
    assert _says(tc.asking_for_ties(sliding), mesh) == (False, said)
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, tc.asking_for_ties(sliding))
    assert err.value.code == NOT_SUPPORTED and said in err.value.message
    # two problems: the general refusal names both, the tie's with its hint
    ok, reason = _says(tc.asking_for_ties(sliding, "glue"), mesh)
    assert ok is False and said in reason and "unknown tie method 'glue'" in reason
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, tc.asking_for_ties(sliding, "glue"))
    assert err.value.code == NOT_SUPPORTED and "unknown tie method 'glue'" in err.value.message


def test_a_model_that_is_not_held_through_its_ties_is_refused_by_name():
    mesh = tc.two_blocks()
    loose = tc.asking_for_ties(tc.tie_study([], [ForceLoad(faces=faces(12), vector=LOAD)]))
    with pytest.raises(InputError) as err:
        _run(mesh, loose)
    assert err.value.code == "unconstrained" and err.value.details["rigid_body_modes"] == 6
    assert "with the ties in place" in err.value.message


# -------------------------------------------------------------------------------------------- arc length
def test_arc_length_through_the_adapter_finds_the_euler_load_of_a_tied_column():
    factor = 1.5
    mesh, euler = tc.tied_column()
    plain = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.0, 0.0, -factor * euler))],
                         material=tc.STEEL_NO_LATERAL, large=True, increment=0.2)
    study = tc.asking_for_ties(plain.model_copy(update={"nonlinear": plain.nonlinear.model_copy(update={"arc_length": True})}))
    assert _says(study, mesh) == (True, "")
    result = _run(mesh, study)
    summary = result.summary
    found = factor * summary["bifurcation_load_factor"]
    print(f"bifurcation at {found:.5f} Euler loads ({100.0 * (found - 1.0):+.3f} %)")
    assert abs(found - 1.0) < EULER_TOL
    (point,) = summary["critical_points"]
    assert point["kind"] == "bifurcation" and point["negative_pivots"] == [0, 1]
    assert summary["path_end"] == "full_load" and summary["bifurcations_not_checked"] == []
    assert len(summary["ties"]) == 1 and summary["tie"]["moved_masters"] is False
    assert any("bifurcation (buckling) point was passed" in note for note in result.provenance.notes)
    total = np.asarray(summary["reaction_total"], dtype=np.float64)
    assert abs(total[2] - factor * euler) < BALANCE_TOL * factor * euler and _statuses(result)["equilibrium"] == "pass"


def test_arc_length_with_a_moved_face_that_tied_nodes_follow_is_refused_by_name():
    mesh = tc.two_blocks()
    plain = tc.tie_study([Fixed(faces=faces(5)), Displacement(faces=faces(tc.LOWER_TOP), uz=-1e-5)], increment=0.25)
    under_load = tc.asking_for_ties(plain)
    assert _statuses(_run(mesh, under_load))["equilibrium"] == "pass"  # load control carries the moved face across the tie
    by_arc = tc.asking_for_ties(plain.model_copy(update={"nonlinear": plain.nonlinear.model_copy(update={"arc_length": True})}))
    # the check of the study says no before the run does, in the same words
    ok, reason = _says(by_arc, mesh)
    refusal = arclength.moved_master_refusal()
    assert ok is False and reason == f"{refusal.message} ({refusal.hint})"
    assert _says(by_arc) == (True, "")  # which nodes follow is known with the mesh only
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, by_arc)
    assert err.value.code == arclength.TIE_MOVED_MASTER == "tie_arc_length_moved_master" and "load control" in err.value.hint
    assert err.value.details["reasons"] == [reason]
    from fea.studies import run as runner

    cell = runner.supported(by_arc, mesh, tc.materials_of(by_arc))["nonlinear_static"]["inhouse"]
    assert cell.status == "no" and refusal.message in cell.reason
    # with another problem beside it the general refusal names both
    both = by_arc.model_copy(update={"solver": by_arc.solver.model_copy(update={"extra": {**by_arc.solver.extra, "nl_colour": 1}})})
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, both)
    assert err.value.code == NOT_SUPPORTED and refusal.message in err.value.message and "nl_colour" in err.value.message
    # a face that no tied node follows may be moved by arc length: the answer is yes and the run goes through
    top = tc.tie_study([Fixed(faces=faces(5)), Displacement(faces=faces(12), uz=1e-5)], increment=0.25)
    top = tc.asking_for_ties(top.model_copy(update={"nonlinear": top.nonlinear.model_copy(update={"arc_length": True})}))
    assert _says(top, mesh) == (True, "") and _run(mesh, top).summary["path_end"] == "full_load"


# ----------------------------------------------------------------------------------------------- restart
def _yielding(method: str = "mortar", *, large: bool = False, max_increments: int | None = None, **extra):
    """``two_blocks`` pulled past yield with a sideways share, in five increments. Newton goes on in every increment until
    its last correction is below 1e-10 of the increment, so two runs that end in the same state agree to round-off and
    the comparison measures the continuation, not the place where the iteration happened to stop."""
    pull = 1.3 * tc.SY * tc.SIDE**2
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.3 * pull, 0.0, pull))], material=tc.HARDENING,
                         plasticity=True, increment=0.2, large=large)
    nonlinear = {"correction_tolerance": 1e-10} | ({} if max_increments is None else {"max_increments": max_increments})
    study = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update=nonlinear)})
    return tc.asking_for_ties(study, method, nl_linear_bypass=1e-30, **extra)


def _stopped(workspace, method: str = "mortar", *, large: bool = False):
    """Stop the run of ``_yielding`` after four of its five increments and store what it reached: (folder, error)."""
    mesh = tc.two_blocks()
    study = _yielding(method, large=large, max_increments=4)
    with pytest.raises(ConvergenceError) as info:
        _run(mesh, study)
    return workspace / "results" / store.save_result(workspace, info.value.partial, mesh, dtype="float64"), info.value


@pytest.mark.parametrize(("method", "large"), [("mortar", False), ("mortar", True), ("collocation", False)])
def test_a_continued_run_with_the_same_tie_ends_where_the_run_in_one_go_ends(tmp_path, method, large):
    mesh = tc.two_blocks()
    whole = _run(mesh, _yielding(method, large=large))
    folder, error = _stopped(tmp_path, method, large=large)
    record = error.partial.summary["restart"]
    assert record["load_factor"] == pytest.approx(0.8) and error.partial.summary["max_plastic_strain"] > 1e-3
    assert len(error.partial.summary["ties"]) == 1  # the stopped run says what it had tied

    rest = _run(mesh, _yielding(method, large=large, **{RESTART_OPTION: str(folder)}))
    assert [step.value for step in rest.steps] == pytest.approx([1.0]) and len(whole.steps) == 5
    end, reference = rest.steps[-1], whole.steps[-1]
    u = _apart(end.node_fields["displacement"], reference.node_fields["displacement"])
    strain = _apart(end.elem_fields["plastic_strain_ip"], reference.elem_fields["plastic_strain_ip"])
    reaction = _apart(end.node_fields["reaction_force"], reference.node_fields["reaction_force"])
    print(f"{method}, large={large}: displacement {u:.1e}, plastic strain {strain:.1e}, reaction {reaction:.1e} (relative)")
    assert max(u, strain, reaction) < RESTART_TOL
    assert rest.summary["completed"] is True and rest.summary["continued_from"]["load_factor"] == pytest.approx(0.8)
    assert rest.summary["ties"] == whole.summary["ties"] and _statuses(rest)["equilibrium"] == "pass"
    assert any("continued from load factor 0.8" in note for note in rest.provenance.notes)


def test_a_run_is_not_continued_with_another_tie(tmp_path):
    mesh = tc.two_blocks()
    folder, error = _stopped(tmp_path)
    marks = error.partial.summary["restart"]["inputs"]
    go_on = {RESTART_OPTION: str(folder)}
    for other in (_yielding("collocation", **go_on), _yielding(nl_tie_dependent="a", **go_on)):
        with pytest.raises(InputError) as err:
            _run(mesh, other)
        assert err.value.code == restart.STUDY_MISMATCH and err.value.details["differs"] == ["contacts"]
        assert "the contacts" in err.value.message
    # the tie that was built counts, not how it was asked for: a tolerance that finds the same nodes is no other tie
    rest = _run(mesh, _yielding(nl_tie_position_tolerance=1e-4, **go_on))
    assert rest.summary["completed"] is True
    # without the key the study is one this solver does not run at all
    no_key = _yielding(**go_on)
    extra = {key: value for key, value in no_key.solver.extra.items() if key != TIE_OPTION}
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, no_key.model_copy(update={"solver": no_key.solver.model_copy(update={"extra": extra})}))
    assert err.value.code == NOT_SUPPORTED and NO_TIE in err.value.message
    assert set(marks) == set(restart.INPUT_GROUPS)


def test_the_tie_plan_is_part_of_the_mark_of_the_contacts():
    mesh, plain = _blocks()
    materials = tc.materials_of(plain)
    mortar = tc.tied_constraints(mesh, tc.asking_for_ties(plain))
    collocation = tc.tied_constraints(mesh, tc.asking_for_ties(plain, "collocation"))
    other_side = tc.tied_constraints(mesh, tc.asking_for_ties(plain, nl_tie_dependent="a"))
    plan = restart.tie_marks(mortar)
    json.dumps(plan)
    (entry,) = plan
    assert entry["contact"] == 0 and entry["method"] == "mortar" and entry["dependent"] == "b" and entry["n_nodes"] == 49
    assert restart.tie_marks(tc.tied_constraints(mesh, tc.asking_for_ties(plain))) == plan  # built again: the same plan
    assert restart.tie_marks(collocation)[0]["weights"] != entry["weights"]
    assert restart.tie_marks(collocation)[0]["nodes"] == entry["nodes"]  # the same nodes follow, with other weights
    assert restart.tie_marks(other_side)[0]["nodes"] != entry["nodes"]

    # last digits that another machine may compute differently are no other tie; a weight that moved is
    relation = mortar.ties[0]
    weights = relation.weights.copy()
    weights.data = weights.data * (1.0 + 1e-13 * np.cos(np.arange(weights.data.size)))
    same = types.SimpleNamespace(ties=[dataclasses.replace(relation, weights=weights)], reports=mortar.reports)
    assert np.abs(weights.data - relation.weights.data).max() > 0.0 and restart.tie_marks(same) == plan
    weights = relation.weights.copy()
    first = int(weights.indptr[np.flatnonzero(np.diff(weights.indptr) >= 2)[0]])  # two weights of one node: their sum stays 1
    weights.data[first] += 4.0 * restart.TIE_WEIGHT_STEP
    weights.data[first + 1] -= 4.0 * restart.TIE_WEIGHT_STEP
    moved = types.SimpleNamespace(ties=[dataclasses.replace(relation, weights=weights)], reports=mortar.reports)
    assert restart.tie_marks(moved)[0]["weights"] != entry["weights"] and restart.tie_marks(moved)[0]["nodes"] == entry["nodes"]
    assert restart.TIE_WEIGHT_STEP == 2.0**-20

    rules = {"pressure": "follower"}
    before = restart.input_marks(plain, materials, rules)
    assert restart.input_marks(plain, materials, rules, None) == before  # a run without a tie has the marks it had
    tied = restart.input_marks(plain, materials, rules, plan)
    assert {group for group in before if before[group] != tied[group]} == {"contacts"}
    assert restart.input_marks(plain, materials, rules, restart.tie_marks(collocation))["contacts"] != tied["contacts"]
