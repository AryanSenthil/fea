"""Going on from a stopped run: the same answer as the run in one go, and a refusal by name for a state that does not fit."""

import json

import numpy as np
import pytest
from nonlinear_helpers import assigned, face_dofs, faces, rotated_mesh, rotation_matrix, traction_vector
from test_study_adapter import EPP, HARDENING, SY, _bar_study

from fea.core.errors import ConvergenceError, InputError, NotFoundError, NotSupportedError
from fea.core.geometry import BodiesById
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    LinearTemperature,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import box_mesh
from fea.nonlinear import NewtonControls, restart, solve_nonlinear
from fea.nonlinear.extras import RESTART_OPTION
from fea.nonlinear.study import run_nonlinear_study, supported
from fea.results import store

#: Continued against one go, relative to the largest value, when the state is kept bit for bit (measured: 2e-14 at most).
EXACT_TOL = 1.0e-10
#: The same through a result stored as float32, the default of the store.
FLOAT32_TOL = 1.0e-6


def _mesh(divisions=(3, 2, 2)):
    return box_mesh((2.0, 1.0, 1.0), divisions)


def _study(*, max_increments: int = 200, stress: float = 1.2 * SY, large: bool = False, **extra) -> StudySpec:
    """A bar held fully at one end and pulled past yield with a sideways share: stress and plastic strain vary in space."""
    return StudySpec(
        name="held bar", type="nonlinear_static", materials=[assigned(HARDENING)], supports=[Fixed(faces=faces(1))],
        loads=[ForceLoad(faces=faces(2), vector=(stress, 0.0, 0.05 * stress))],
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=True, initial_increment=0.2, max_increment=0.2,
                                   max_increments=max_increments),
        solver=SolverOptions(device="cpu", extra=extra))


def _stop(mesh, study, workspace, *, dtype="float64", materials=None):
    """Run a study that stops, store what it reached and return (folder, error)."""
    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, study, materials or {1: HARDENING})
    result_id = store.save_result(workspace, info.value.partial, mesh, dtype=dtype)
    return workspace / "results" / result_id, info.value


def _apart(a, b) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.fixture(scope="module")
def stopped(tmp_path_factory):
    """The folder of the stored result of ``_study`` stopped after four of its five increments, past yield."""
    folder, _ = _stop(_mesh(), _study(max_increments=4), tmp_path_factory.mktemp("stopped"))
    return folder


# ------------------------------------------------------------------------------------------- the same answer
@pytest.mark.parametrize(("large", "dtype", "tol"), [(False, "float64", EXACT_TOL), (True, "float64", EXACT_TOL),
                                                     (False, "float32", FLOAT32_TOL)])
def test_a_continued_run_ends_where_the_run_in_one_go_ends(tmp_path, large, dtype, tol):
    mesh = _mesh()
    whole = run_nonlinear_study(mesh, _study(large=large), {1: HARDENING})
    folder, error = _stop(mesh, _study(max_increments=4, large=large), tmp_path, dtype=dtype)
    record = error.partial.summary["restart"]
    assert record["load_factor"] == pytest.approx(0.8) and record["next_increment"] > 0.0
    assert error.partial.summary["max_plastic_strain"] > 1e-4  # it stopped past yield: the history counts

    rest = run_nonlinear_study(mesh, _study(large=large, **{RESTART_OPTION: str(folder)}), {1: HARDENING})
    assert [s.value for s in whole.steps] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert [s.value for s in rest.steps] == pytest.approx([1.0])  # the increments after the state, and only those
    end, reference = rest.steps[-1], whole.steps[-1]
    u = _apart(end.node_fields["displacement"], reference.node_fields["displacement"])
    peeq = _apart(end.elem_fields["plastic_strain_ip"], reference.elem_fields["plastic_strain_ip"])
    stress = _apart(end.elem_fields["stress_ip"], reference.elem_fields["stress_ip"])
    print(f"large={large}, stored as {dtype}: displacement {u:.1e}, plastic strain {peeq:.1e}, stress {stress:.1e} (relative)")
    assert max(u, peeq, stress) < tol

    assert rest.summary["completed"] is True and rest.summary["load_factor"] == 1.0
    assert rest.summary["continued_from"]["load_factor"] == pytest.approx(0.8)
    assert rest.summary["continued_from"]["stored_as"] == dtype
    notes = rest.provenance.notes
    assert any("continued from load factor 0.8" in note and str(folder) in note for note in notes)
    assert any("stored as float32" in note for note in notes) == (dtype == "float32")
    assert {c.name: c.status for c in rest.checks}["equilibrium"] == "pass"
    json.dumps(rest.summary)


def test_the_plastic_strain_tensor_is_needed_for_the_same_answer(stopped):
    """The history matters in this case: from the same displacement without it the run ends somewhere else."""
    mesh = _mesh()
    whole = run_nonlinear_study(mesh, _study(), {1: HARDENING})
    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, _study(max_increments=4), {1: HARDENING})
    state = info.value.nonlinear_result.state
    state.plastic_strain[:] = 0.0
    state.peeq[:] = 0.0
    total = traction_vector(mesh, 2, (1.2 * SY, 0.0, 0.06 * SY))
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)])
    rest = solve_nonlinear(mesh, {1: HARDENING}, f_ext=total, fixed_dofs=fixed, model="j2_small", options=_study().nonlinear,
                           controls=NewtonControls(element_device="cpu"), initial_state=state, resume=True)
    assert _apart(rest.steps[-1].elem_fields["plastic_strain_ip"], whole.steps[-1].elem_fields["plastic_strain_ip"]) > 1e3 * EXACT_TOL


def test_a_run_can_be_stopped_and_continued_more_than_once(tmp_path):
    mesh = _mesh()
    whole = run_nonlinear_study(mesh, _study(), {1: HARDENING})
    first, _ = _stop(mesh, _study(max_increments=2), tmp_path)
    second, error = _stop(mesh, _study(max_increments=2, **{RESTART_OPTION: str(first)}), tmp_path)
    assert error.details["last_load_factor"] == pytest.approx(0.8)
    assert error.partial.summary["continued_from"]["load_factor"] == pytest.approx(0.4)
    rest = run_nonlinear_study(mesh, _study(**{RESTART_OPTION: str(second)}), {1: HARDENING})
    assert _apart(rest.steps[-1].node_fields["displacement"], whole.steps[-1].node_fields["displacement"]) < EXACT_TOL
    assert _apart(rest.steps[-1].elem_fields["plastic_strain_ip"], whole.steps[-1].elem_fields["plastic_strain_ip"]) < EXACT_TOL


def test_follower_pressure_and_temperature_are_taken_up_at_the_load_factor_of_the_state(tmp_path):
    mesh = _mesh()

    def study(**more):
        base = _study(large=True, **more)
        return base.model_copy(update={"loads": [
            PressureLoad(faces=faces(6), magnitude=0.03 * SY), ForceLoad(faces=faces(2), vector=(1.1 * SY, 0.0, 0.0)),
            LinearTemperature(bodies=BodiesById(ids=[1]), temperature=330.0, gradient=(10.0, 0.0, 0.0))]})

    whole = run_nonlinear_study(mesh, study(), {1: HARDENING})
    folder, _ = _stop(mesh, study(max_increments=4), tmp_path)
    rest = run_nonlinear_study(mesh, study(**{RESTART_OPTION: str(folder)}), {1: HARDENING})
    assert whole.summary["max_plastic_strain"] > 1e-4
    assert _apart(rest.steps[-1].node_fields["displacement"], whole.steps[-1].node_fields["displacement"]) < EXACT_TOL
    assert _apart(rest.steps[-1].elem_fields["plastic_strain_ip"], whole.steps[-1].elem_fields["plastic_strain_ip"]) < EXACT_TOL
    # these temperatures strain by their difference from the stress-free one: another one is another load
    colder = study(**{RESTART_OPTION: str(folder)}).model_copy(update={"reference_temperature": 280.0})
    with pytest.raises(InputError) as info:
        run_nonlinear_study(mesh, colder, {1: HARDENING})
    assert info.value.code == restart.STUDY_MISMATCH and info.value.details["differs"] == ["loads"]


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("case", ["prescribed", "sliding", "oblique"])
def test_moved_and_sliding_supports_are_taken_up_at_the_load_factor_of_the_state(tmp_path, case, large):
    """Prescribed displacements, sliding planes, and the same planes on a turned mesh (rotated nodal axes)."""
    turn = rotation_matrix((1.0, 2.0, 3.0), 0.7) if case == "oblique" else np.eye(3)
    mesh = rotated_mesh(_mesh(), turn) if case == "oblique" else _mesh()
    if case == "prescribed":
        change = {"supports": [Fixed(faces=faces(1)), Displacement(faces=faces(2), ux=6.0e-3, uz=2.0e-3)], "loads": []}
    else:
        force = turn @ np.array([1.4 * SY, 0.1 * SY, 0.0])
        change = {"supports": [Frictionless(faces=faces(k)) for k in (1, 3, 5)],
                  "loads": [ForceLoad(faces=faces(2), vector=tuple(float(v) for v in force))]}

    def study(**more):
        return _study(large=large, **more).model_copy(update=change)

    whole = run_nonlinear_study(mesh, study(), {1: HARDENING})
    folder, error = _stop(mesh, study(max_increments=4), tmp_path)
    assert error.partial.summary["max_plastic_strain"] > 1e-4
    rest = run_nonlinear_study(mesh, study(**{RESTART_OPTION: str(folder)}), {1: HARDENING})
    assert (rest.provenance.constraints["n_oblique_nodes"] > 0) == (case == "oblique")
    assert [s.value for s in rest.steps] == pytest.approx([1.0])
    end, reference = rest.steps[-1], whole.steps[-1]
    for name in ("displacement", "reaction_force"):
        assert _apart(end.node_fields[name], reference.node_fields[name]) < EXACT_TOL, name
    assert _apart(end.elem_fields["plastic_strain_ip"], reference.elem_fields["plastic_strain_ip"]) < EXACT_TOL


def test_the_state_is_kept_when_output_every_would_have_passed_over_it(tmp_path):
    mesh = _mesh()
    folder, error = _stop(mesh, _study(max_increments=4, nl_output_every=3), tmp_path)
    assert [s.value for s in error.partial.steps] == pytest.approx([0.6, 0.8])
    assert [restart.RESTART_FIELD in s.elem_fields for s in error.partial.steps] == [False, True]
    rest = run_nonlinear_study(mesh, _study(**{RESTART_OPTION: str(folder)}), {1: HARDENING})
    assert rest.summary["continued_from"]["load_factor"] == pytest.approx(0.8)


def test_a_result_of_the_study_runner_can_be_continued_through_it(tmp_path):
    """The path a stored study takes: ``run_study`` finishes the partial result, the store keeps it, ``run_study`` goes on."""
    from fea.studies.run import run_study

    mesh = _mesh()
    with pytest.raises(ConvergenceError) as info:
        run_study(mesh, _study(max_increments=4), {1: HARDENING}, backend="inhouse", confidence=False)
    folder = tmp_path / "results" / store.save_result(tmp_path, info.value.partial, mesh)
    result = run_study(mesh, _study(**{RESTART_OPTION: str(folder)}), {1: HARDENING}, backend="inhouse", confidence=False)
    assert result.summary["completed"] is True and result.summary["continued_from"]["result_id"] == folder.name


# ------------------------------------------------------------------------------------------- refusals
def test_a_state_of_another_mesh_is_refused(stopped):
    study = _study(**{RESTART_OPTION: str(stopped)})
    with pytest.raises(InputError) as info:
        run_nonlinear_study(_mesh((4, 2, 2)), study, {1: HARDENING})
    assert info.value.code == restart.MESH_MISMATCH and "another mesh" in info.value.message and info.value.hint
    # the same counts with one node moved a little is another mesh too
    moved = _mesh()
    moved.nodes[int(np.argmax(moved.nodes[:, 0]))] += 1e-6
    with pytest.raises(InputError) as info:
        run_nonlinear_study(moved, study, {1: HARDENING})
    assert info.value.code == restart.MESH_MISMATCH and "coordinates" in info.value.message


def _other_inputs():
    softer = HARDENING.model_copy(update={"youngs_modulus": 0.9 * HARDENING.youngs_modulus})
    return {
        "loads": (_study(stress=1.1 * SY), HARDENING, "the loads"),
        "supports": (_study().model_copy(update={"supports": [Fixed(faces=faces(1)), Fixed(faces=faces(3))]}), HARDENING, "the supports"),
        "materials": (_study(), softer, "the materials"),
        "model": (_study(large=True), HARDENING, "the material model"),
        "integration_points": (_study(nl_rule_points=15), HARDENING, "the integration points per element"),
    }


@pytest.mark.parametrize("group", sorted(_other_inputs()))
def test_a_state_of_a_study_with_other_inputs_is_refused_and_says_what_differs(stopped, group):
    study, material, words = _other_inputs()[group]
    study = study.model_copy(update={"solver": study.solver.model_copy(
        update={"extra": {**study.solver.extra, RESTART_OPTION: str(stopped)}})})
    with pytest.raises(InputError) as info:
        run_nonlinear_study(_mesh(), study, {1: material})
    assert info.value.code == restart.STUDY_MISMATCH and words in info.value.message
    assert info.value.details["differs"] == [group]


def test_increments_and_tolerances_may_change(stopped):
    study = _study(**{RESTART_OPTION: str(stopped)})
    finer = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"max_increment": 0.05, "initial_increment": 0.05,
                                                                                    "residual_tolerance": 1e-9})})
    result = run_nonlinear_study(_mesh(), finer, {1: HARDENING})
    assert [s.value for s in result.steps] == pytest.approx([0.85, 0.9, 0.95, 1.0])


def _first_step(folder, **increments):
    """Size of the first increment of a continuation in which only the given increments differ, and what its notes say of it."""
    study = _study(**{RESTART_OPTION: str(folder)})
    study = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update=increments)})
    result = run_nonlinear_study(_mesh(), study, {1: HARDENING})
    said = [note for note in result.provenance.notes if "nonlinear.initial_increment" in note]
    return result.summary["increment_history"][0]["increment"], said


def test_a_smaller_initial_increment_is_the_first_step_of_the_continuation(stopped):
    """Only ``initial_increment`` changes: the stopped run had room for larger steps, and the small one is taken."""
    assert _first_step(stopped, initial_increment=0.02) == (pytest.approx(0.02), [])


def test_a_size_the_stopped_run_had_come_down_to_is_kept_and_said(tmp_path, stopped):
    import shutil

    folder = tmp_path / "cut"
    shutil.copytree(stopped, folder)
    doc = json.loads((folder / store.RESULT_JSON).read_text(encoding="utf-8"))
    doc["summary"]["restart"]["next_increment"] = 0.03
    (folder / store.RESULT_JSON).write_text(json.dumps(doc), encoding="utf-8")
    step, (said,) = _first_step(folder)
    assert step == pytest.approx(0.03) and "0.03" in said and "(0.2)" in said
    # never below the smallest increment allowed
    step, (said,) = _first_step(folder, min_increment=0.05)
    assert step == pytest.approx(0.05) and "0.05" in said


def test_what_is_not_the_result_of_a_stopped_run_is_refused(tmp_path, stopped):
    mesh = _mesh()

    def refused(kind, folder, **more):
        with pytest.raises(kind) as info:
            run_nonlinear_study(mesh, _study(**{RESTART_OPTION: str(folder)}, **more), {1: HARDENING})
        assert info.value.hint
        return info.value.code

    assert refused(NotFoundError, tmp_path / "nothing") == restart.NOT_FOUND
    done = run_nonlinear_study(mesh, _study(), {1: HARDENING})
    finished = tmp_path / "results" / store.save_result(tmp_path, done, mesh)
    assert refused(InputError, finished) == restart.NOTHING_LEFT
    assert refused(NotSupportedError, stopped, nl_arc_length=True) == restart.WITH_ARC_LENGTH

    def changed(name, change):
        """A copy of the stopped result whose ``result.json`` was changed."""
        import shutil

        folder = tmp_path / name
        shutil.copytree(stopped, folder)
        doc = json.loads((folder / store.RESULT_JSON).read_text(encoding="utf-8"))
        change(doc)
        (folder / store.RESULT_JSON).write_text(json.dumps(doc), encoding="utf-8")
        return folder

    assert refused(NotSupportedError, changed("old", lambda d: d["summary"].pop("restart"))) == restart.NO_STATE
    assert refused(InputError, changed("linear", lambda d: d["summary"].update(study_type="static"))) == restart.NOT_A_STOPPED_RUN
    assert refused(InputError, changed("wrong", lambda d: d["summary"]["restart"].update(load_factor=0.5))) == restart.STATE_DAMAGED
    broken = changed("broken", lambda d: None)
    (broken / store.RESULT_JSON).write_text("{", encoding="utf-8")
    assert refused(InputError, broken) == restart.STATE_DAMAGED


@pytest.mark.gpu
def test_a_run_on_the_gpu_element_kernel_is_continued_too(tmp_path):
    from fea.nonlinear.linsolve import gpu_usable

    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    mesh = _mesh()

    def study(**more):
        base = _study(nl_element_device="gpu", **more)
        return base.model_copy(update={"solver": base.solver.model_copy(update={"device": "auto"})})

    whole = run_nonlinear_study(mesh, _study(), {1: HARDENING})
    folder, _ = _stop(mesh, study(max_increments=4), tmp_path)
    rest = run_nonlinear_study(mesh, study(**{RESTART_OPTION: str(folder)}), {1: HARDENING})
    assert rest.summary["element_device"].startswith("cuda")
    assert _apart(rest.steps[-1].node_fields["displacement"], whole.steps[-1].node_fields["displacement"]) < EXACT_TOL
    assert _apart(rest.steps[-1].elem_fields["plastic_strain_ip"], whole.steps[-1].elem_fields["plastic_strain_ip"]) < EXACT_TOL


@pytest.mark.parametrize("value", ["", "  ", 3, None])
def test_the_option_takes_the_folder_as_text(value):
    with pytest.raises(InputError) as info:
        run_nonlinear_study(_mesh(), _study(**{RESTART_OPTION: value}), {1: HARDENING})
    assert info.value.code == restart.BAD_FOLDER and RESTART_OPTION in info.value.hint
    assert RESTART_OPTION in info.value.message and "as text" in info.value.message


def _cannot_continue(name: str) -> tuple[StudySpec, type, str]:
    """A study that asks to go on from a stopped run and cannot, on backend 'auto', with the error it must get."""
    if name == "bad folder":
        return _study(**{RESTART_OPTION: "  "}), InputError, restart.BAD_FOLDER
    study = _study(**{RESTART_OPTION: "somewhere"})
    if name == "arc length":
        return study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"arc_length": True})}), NotSupportedError, restart.WITH_ARC_LENGTH
    if name == "older arc length":
        return _study(**{RESTART_OPTION: "somewhere"}, nl_arc_length=True), NotSupportedError, restart.WITH_ARC_LENGTH
    contact = Contact(faces_a=faces(3), faces_b=faces(4), kind="frictionless")
    return study.model_copy(update={"contacts": [contact]}), NotSupportedError, "nonlinear_study_not_supported"


@pytest.mark.parametrize("name", ["bad folder", "arc length", "older arc length", "contact"])
def test_a_continuation_that_cannot_run_is_never_passed_on_to_another_solver(monkeypatch, name):
    """The question before the run and the run give the same error, and 'auto' does not start the study again on CalculiX."""
    from fea.studies import run as runner

    mesh = _mesh()
    study, kind, code = _cannot_continue(name)
    monkeypatch.setattr(runner, "_ccx_cell", lambda *args, **more: runner.Support("yes", "stands in for CalculiX"))
    monkeypatch.setattr(runner, "_run_ccx", lambda *args, **more: pytest.fail("the study was started again on CalculiX"))
    for ask in (lambda: supported(study), lambda: supported(study, mesh=mesh, materials={1: HARDENING}),
                lambda: run_nonlinear_study(mesh, study, {1: HARDENING}),
                lambda: runner.supported(study, mesh, {1: HARDENING}),
                lambda: runner.run_study(mesh, study, {1: HARDENING}, backend="auto", confidence=False)):
        with pytest.raises(kind) as info:
            ask()
        assert info.value.code == code and "backend 'ccx'" not in info.value.hint
    # a study that names CalculiX itself is not held up: the in-house answer is a plain no beside CalculiX's own
    named = study.model_copy(update={"solver": study.solver.model_copy(update={"backend": "ccx"})})
    ok, why = supported(named, mesh=mesh, materials={1: HARDENING})
    assert ok is False and why


def test_a_stopped_arc_length_run_says_that_it_cannot_be_continued(tmp_path):
    mesh = _mesh()
    folder, error = _stop(mesh, _study(max_increments=1, nl_arc_length=True), tmp_path)
    assert error.partial.summary["restart"] is None and RESTART_OPTION not in error.hint
    assert any("cannot be continued" in note and "arc length" in note for note in error.partial.provenance.notes)
    with pytest.raises(NotSupportedError) as info:
        run_nonlinear_study(mesh, _study(**{RESTART_OPTION: str(folder)}), {1: HARDENING})
    assert info.value.code == restart.FROM_ARC_LENGTH


def test_the_driver_refuses_a_resume_it_cannot_do():
    mesh = _mesh((1, 1, 1))
    given = {"f_ext": np.zeros(mesh.n_dof), "fixed_dofs": np.arange(12), "model": "j2_small"}
    with pytest.raises(InputError, match="needs its state"):
        solve_nonlinear(mesh, {1: HARDENING}, resume=True, **given)
    done = solve_nonlinear(mesh, {1: HARDENING}, **given)
    with pytest.raises(InputError, match="nothing is left"):
        solve_nonlinear(mesh, {1: HARDENING}, initial_state=done.state, resume=True, **given)
    with pytest.raises(NotSupportedError) as info:
        solve_nonlinear(mesh, {1: HARDENING}, initial_state=done.state, resume=True, controls=NewtonControls(arc_length=True), **given)
    assert info.value.code == "resume_arc_length"


# ------------------------------------------------------------------------------------------- the hint of the error
def test_the_hint_of_a_stopped_run_names_the_option_when_there_is_a_state():
    mesh = _mesh()
    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, _study(max_increments=2), {1: HARDENING})
    assert RESTART_OPTION in info.value.hint
    assert any(RESTART_OPTION in note and "0.4" in note for note in info.value.partial.provenance.notes)
    # nothing converged: no state, so the option is not offered
    bar = _bar_study(3.0 * SY, EPP).model_copy(update={"nonlinear": NonlinearOptions(
        large_deformation=False, plasticity=True, initial_increment=0.9, min_increment=0.5)})
    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, bar, {1: EPP})
    assert info.value.details["last_load_factor"] == 0.0 and RESTART_OPTION not in info.value.hint
    assert info.value.partial.summary["restart"] is None


# ------------------------------------------------------------------------------------------- perturbed pivots
class _CountingSolve:
    """A direct solve that reports the statistics of a GPU run in which cuDSS replaced pivots ``perturbed`` times."""

    def __init__(self, perturbed: int):
        self.symmetric, self.info = True, {}
        self.stats = {"by_backend": {"cudss": 7}, "gpu_device": 0, "gpu_precision": "double", "gpu_perturbed_pivots": perturbed, "notes": []}

    def __call__(self, a, b):
        import scipy.sparse.linalg as spla

        return spla.spsolve(a.tocsc(), b)


@pytest.mark.parametrize("count", [0, 3])
def test_perturbed_gpu_pivots_are_shown_as_a_note_and_only_then(count):
    """A note and the count, and no check: how such a run is graded is the owner's decision."""
    result = run_nonlinear_study(_mesh((1, 1, 1)), _study(stress=0.5 * SY), {1: HARDENING}, linear_solve=_CountingSolve(count))
    notes = [note for note in result.provenance.notes if "perturbed" in note]
    assert not [check for check in result.checks if "pivot" in check.name or "pivot" in check.message]
    assert result.summary["linear_solves"]["gpu_perturbed_pivots"] == count
    if not count:
        assert notes == []
        return
    assert len(notes) == 1
    assert "pivots were perturbed" in notes[0] and "nearby matrix" in notes[0] and "3 of the 7" in notes[0]
