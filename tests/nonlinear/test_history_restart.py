"""Going on from a run that stopped within its load history: test B12 of research/synthesis/stream-1-load-history-design.md.

The sphere of ``test_autofrettage.py`` is stopped on its way back from the peak, its partial result is stored, and the run that goes on from
the stored result must end where the run in one go ends. A study that does not share the history of the stopped one is refused.
"""

import json

import event_cases as ec
import pytest
import sphere_cases as sc
from history_cases import TIGHT

from fea.core.errors import ConvergenceError, InputError
from fea.core.study import Displacement
from fea.fem import ties
from fea.nonlinear.extras import RESTART_OPTION
from fea.nonlinear.study import run_nonlinear_study
from fea.results import store

#: Against the run in one go, relative to the largest value: a result stored as float64, and the default of the store, float32.
EXACT_TOL, FLOAT32_TOL = 1.0e-12, 1.0e-6
SPHERE = sc.Sphere(H=10e9)
T = ec.DURATION


def _study(study_type: str = "quasi_static", folder=None, **options):
    """Increments of at most a tenth of the event; a quasi_static run keeps the states at its quarters only."""
    extra = {} if folder is None else {RESTART_OPTION: str(folder)}
    return ec.sphere_study(SPHERE, study_type, output=0.25 if study_type == "quasi_static" else None, extra=extra, **options)


def _mesh():
    return ec.octant(SPHERE, 3, 4)


def _stop(workspace, study, *, dtype="float64", mesh=None):
    """Run a study that runs out of increments, store what it reached: the folder and the error."""
    mesh = _mesh() if mesh is None else mesh
    with pytest.raises(ConvergenceError) as info:
        ec.run(mesh, study, controls=TIGHT)
    name = store.save_result(workspace, info.value.partial, mesh, dtype=dtype)
    return workspace / "results" / name, info.value


def _apart(a, b) -> dict[str, float]:
    return {name: ec.largest_apart(getattr(a, kind)[name], getattr(b, kind)[name])
            for kind, name in (("node_fields", "displacement"), ("elem_fields", "stress_ip"), ("elem_fields", "plastic_strain_ip"))}


@pytest.fixture(scope="module")
def stopped(tmp_path_factory):
    """The folder and the error of a quasi_static run that ran out of increments on the way back."""
    return _stop(tmp_path_factory.mktemp("event"), _study(nonlinear={"max_increments": 8}))


@pytest.mark.parametrize(("dtype", "gate"), [("float64", EXACT_TOL), ("float32", FLOAT32_TOL)])
@pytest.mark.parametrize("study_type", ec.EVENT_TYPES)
def test_b12_a_run_stopped_on_the_way_back_goes_on_to_the_same_end(tmp_path, study_type, dtype, gate):
    mesh = _mesh()
    whole = ec.run(mesh, _study(study_type), controls=TIGHT)
    folder, error = _stop(tmp_path, _study(study_type, nonlinear={"max_increments": 8}), dtype=dtype)
    record, reached = error.partial.summary["restart"], error.details["time_reached"]
    assert 0.5 * T < reached < T and record["step_value"] == error.partial.steps[-1].value == reached
    assert record["study_type"] == study_type and record["load_factor"] == error.details["event_fraction"]

    rest = ec.run(mesh, _study(study_type, folder), controls=TIGHT)
    off = _apart(rest.steps[-1], whole.steps[-1])
    print(f"\nB12, {study_type}, stopped at {reached:g} s, stored as {dtype}: " + ", ".join(f"{k} {v:.1e}" for k, v in off.items()))
    assert max(off.values()) <= gate
    assert rest.steps[0].value > reached and rest.steps[-1].value == T and rest.summary["completed"] is True
    assert rest.summary["continued_from"]["load_factor"] == record["load_factor"]
    notes = rest.provenance.notes
    assert any(f"the run continued from time {reached:.6g} s" in note for note in notes)
    assert any("stored as float32" in note and "seven digits" in note for note in notes) == (dtype == "float32")
    assert ec.status(rest)["equilibrium"] == "pass"


def test_a_continued_run_still_warns_of_a_factor_that_fell_from_time_zero(tmp_path):
    """The stopped run and the one that goes on from it: the second takes the end of the first increment from the record of the stopped run."""
    falls = ((0.0, 1.0), (T, 0.0))
    folder, error = _stop(tmp_path, _study(points=falls, nonlinear={"max_increments": 8}))
    rest = ec.run(_mesh(), _study(folder=folder, points=falls), controls=TIGHT)
    for result, said in ((error.partial, "in this run"), (rest, "in the stopped run this one goes on from")):
        check = next(c for c in result.checks if c.name == "load_at_time_zero")
        assert check.status == "warn" and said in check.message and "at the latest" not in check.message and check.details["first_increment_ends"] == pytest.approx(0.1 * T)
    whole = ec.run(_mesh(), _study(), controls=TIGHT)  # a load that starts at zero: nothing is said
    assert "load_at_time_zero" not in ec.status(whole)

def _others():
    way = [list(point) for point in ec.UP_AND_DOWN]
    return {
        "peak at another time": ({"points": [way[0], [0.4 * T, 1.0], way[2]]}, ["loads"]),
        "higher peak": ({"points": [way[0], [0.5 * T, 1.1], way[2]]}, ["loads"]),
        "longer event": ({"duration": 1.5 * T}, ["loads", "supports"]),
    }


@pytest.mark.parametrize("case", sorted(_others()))
def test_b12_another_history_or_duration_is_refused(stopped, case):
    options, differs = _others()[case]
    with pytest.raises(InputError) as info:
        ec.run(_mesh(), _study(folder=stopped[0], **options), controls=TIGHT)
    assert info.value.code == "restart_study_mismatch" and info.value.details["differs"] == differs


def test_b12_the_other_study_type_and_a_study_without_a_history_are_refused(stopped, tmp_path):
    with pytest.raises(InputError) as info:
        ec.run(_mesh(), _study("nonlinear_static", stopped[0]), controls=TIGHT)
    assert info.value.code == "restart_study_mismatch" and info.value.details["differs"] == ["study_type"]
    assert "the study type ('quasi_static' there, 'nonlinear_static' here)" in info.value.message

    def plain(folder=None, **options):  # every load grows with one load factor
        study = _study("nonlinear_static", folder, **options)
        return study.model_copy(update={"loads": [load.model_copy(update={"amplitude": None}) for load in study.loads]})

    folder, _ = _stop(tmp_path, _study("nonlinear_static", nonlinear={"max_increments": 7}))
    with pytest.raises(InputError) as info:
        ec.run(_mesh(), plain(folder), controls=TIGHT)
    assert info.value.code == "restart_study_mismatch" and info.value.details["differs"] == ["loads", "supports"]
    # and the other way round
    folder, _ = _stop(tmp_path / "plain", plain(nonlinear={"max_increments": 7}))
    with pytest.raises(InputError) as info:
        ec.run(_mesh(), _study("nonlinear_static", folder), controls=TIGHT)
    assert info.value.code == "restart_study_mismatch" and info.value.details["differs"] == ["loads", "supports"]


def test_b12_a_record_from_before_the_histories_still_works(tmp_path):
    """The record of a run without a history has neither the time nor the study type, as it was before there were histories."""
    study = _study("nonlinear_static", nonlinear={"max_increments": 7})
    study = study.model_copy(update={"loads": [load.model_copy(update={"amplitude": None}) for load in study.loads], "transient": None})
    folder, error = _stop(tmp_path, study)
    record = error.partial.summary["restart"]
    assert not {"step_value", "study_type"} & set(record) and "last_load_factor" in error.details
    assert set(record) == {"load_factor", "next_increment", "force_scale", "plastic_strain_field", "model", "integration_points", "inputs", "option"}
    go_on = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"max_increments": 200}),
                                     "solver": study.solver.model_copy(update={"extra": {RESTART_OPTION: str(folder)}})})
    rest = ec.run(_mesh(), go_on, controls=TIGHT)
    assert rest.summary["completed"] is True and rest.steps[-1].kind == "increment" and rest.steps[-1].value == 1.0


def test_b12_a_last_step_that_is_not_at_the_recorded_time_is_damaged(stopped, tmp_path):
    source, _ = stopped
    folder = tmp_path / "changed"
    folder.mkdir()
    for name in (store.RESULT_JSON, store.FIELDS_FILE):
        (folder / name).write_bytes((source / name).read_bytes())
    doc = json.loads((folder / store.RESULT_JSON).read_text(encoding="utf-8"))
    doc["summary"]["restart"]["step_value"] *= 1.01
    (folder / store.RESULT_JSON).write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(InputError) as info:
        ec.run(_mesh(), _study(folder=folder), controls=TIGHT)
    assert info.value.code == "restart_state_damaged"


def test_a_tied_event_goes_on_within_its_history(tmp_path):
    import tie_nl_cases as tc

    from fea.core.study import Frictionless, StudyType, TransientOptions

    mesh, way = tc.two_blocks(), ec.amplitude("lift", *ec.UP_AND_DOWN)
    supports = [Frictionless(faces=tc.faces(1, 7)), Frictionless(faces=tc.faces(3, 9)), Frictionless(faces=tc.faces(5)),
                Displacement(faces=tc.faces(tc.LOWER_TOP), uz=6e-3 * tc.HEIGHT, amplitude="lift"),
                Displacement(faces=tc.faces(12), uz=1e-2 * tc.HEIGHT, amplitude="lift")]
    base = tc.tie_study(supports[:3], material=tc.HARDENING, plasticity=True, increment=0.1)

    def study(limit=200, **extra):
        out = tc.asking_for_ties(base, ties.METHODS[0], nl_tie_dependent="b", **extra)
        return out.model_copy(update={"type": StudyType.QUASI_STATIC, "supports": supports, "amplitudes": [way],
                                      "transient": TransientOptions(duration=T, output_interval=0.5 * T),
                                      "nonlinear": out.nonlinear.model_copy(update={"max_increments": limit})})

    materials = tc.materials_of(base)
    whole = run_nonlinear_study(mesh, study(), materials, controls=TIGHT)
    folder, error = _stop(tmp_path, study(7), mesh=mesh)
    assert error.details["time_reached"] > 0.5 * T
    rest = run_nonlinear_study(mesh, study(**{RESTART_OPTION: str(folder)}), materials, controls=TIGHT)
    off = _apart(rest.steps[-1], whole.steps[-1])
    print("\ntied event, continued: " + ", ".join(f"{k} {v:.1e}" for k, v in off.items()))
    assert max(off.values()) <= EXACT_TOL


def _said(result) -> tuple[float, float]:
    check = next(c for c in result.checks if c.name == "load_at_time_zero")
    assert check.status == "warn"
    return check.details["first_increment_ends"], check.details["factors"]["loads[0]"][1]


def test_a_continued_run_with_smaller_increments_names_the_first_increment_of_the_stopped_one(tmp_path):
    """The pressure falls from 1 to 0. The first increment ended at 0.2 of the event, whatever the runs that go on from there use, also when
    one of them stops again. A record that does not say it is answered with the latest it can be."""
    kind, falls = "nonlinear_static", ((0.0, 1.0), (T, 0.0))  # it keeps every increment, so the limit of increments is taken as given
    folder, error = _stop(tmp_path / "one", _study(kind, points=falls, step=0.2, nonlinear={"max_increments": 2, "max_increment": 0.2}))
    assert _said(error.partial) == pytest.approx((0.2 * T, 0.8))
    assert error.partial.summary["restart"]["first_increment"] == {"load_factor": pytest.approx(0.2), "yielded": True}
    fine = {"max_increment": 0.02}
    again, second = _stop(tmp_path / "two", _study(kind, folder, points=falls, step=0.02, nonlinear={**fine, "max_increments": 3}))
    rest = ec.run(_mesh(), _study(kind, again, points=falls, step=0.02, nonlinear=fine), controls=TIGHT)
    for result in (second.partial, rest):
        assert _said(result) == pytest.approx((0.2 * T, 0.8))
    path = folder / store.RESULT_JSON
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["summary"]["restart"]["first_increment"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    rest = ec.run(_mesh(), _study(kind, folder, points=falls, step=0.02, nonlinear=fine), controls=TIGHT)
    assert _said(rest)[0] == pytest.approx(error.details["time_reached"])
    assert any("at the latest, in the stopped run" in note for note in rest.provenance.notes)
