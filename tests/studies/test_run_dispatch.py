"""``run_study`` and ``supported()``: which backend runs what, the documented refusals, cancel, the joins.

The pieces written elsewhere (CalculiX runner, nonlinear adapter, cooling adapter, confidence card) are replaced
here by stand-ins through ``fea.studies.run._join``, so these tests say what the dispatcher does whether or not a
piece is present on disk. The real CalculiX path is exercised in ``test_run_parity_ccx.py``.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

import fea.studies.run as run_module
from fea.core.errors import ConvergenceError, InputError, JobCancelled, NotSupportedError, SolverError
from fea.core.geometry import BodiesAll, BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import Check, ConfidenceCard, Provenance, ResultSet
from fea.core.study import (
    Contact,
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    MaterialAssignment,
    ModalOptions,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import AUTO_BACKEND, AUTO_BACKEND_EXPLICIT, BACKENDS, run_study, supported

STEEL = get_material("steel")
MATERIALS = {1: STEEL}
INHOUSE_LINEAR = ("static", "modal", "buckling", "thermal", "thermal_stress")


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def minimal(kind: str, **kw) -> StudySpec:
    """The smallest sensible resolved study of each type on a box."""
    hold = [Fixed(faces=faces("x0"))]
    push = [ForceLoad(faces=faces("x1"), vector=(0.0, 100.0, 0.0))]
    heat = [FixedTemperature(faces=faces("x0"), temperature=350.0),
            Convection(faces=faces("x1"), coefficient=50.0, ambient_temperature=300.0)]
    parts = {
        "static": {"supports": hold, "loads": push},
        "modal": {"supports": hold},
        "buckling": {"supports": hold, "loads": [PressureLoad(faces=faces("x1"), magnitude=1.0e6)]},
        "thermal": {"thermal": heat},
        "thermal_stress": {"supports": hold, "thermal": heat},
        "nonlinear_static": {"supports": hold, "loads": push},
        "quasi_static": {"supports": hold, "loads": push, "transient": TransientOptions(duration=1.0)},
        "dynamic": {"supports": hold, "loads": push, "transient": TransientOptions(duration=1.0e-3)},
        "electronics_cooling": {"thermal": heat},
    }[kind]
    parts.update(kw)
    return StudySpec(name=kind, type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)], **parts)


@pytest.fixture(scope="module")
def mesh():
    return box_mesh((1.0, 0.1, 0.1), (4, 1, 1))


class Stand:
    """Stand-ins for the joins: each records its call and returns an empty ``ResultSet`` naming itself."""

    def __init__(self, monkeypatch, **present):
        self.calls: list[tuple[str, tuple, dict]] = []
        self.studies: list[StudySpec] = []
        self.nonlinear_verdict = (True, "")
        self.cooling_verdict = (True, "")
        self.explicit_verdict = (True, "")
        real = run_module._join
        table = {
            "ccx": self._runner("ccx"), "nonlinear": self._runner("nonlinear"), "cooling": self._runner("cooling"),
            "explicit": self._runner("explicit"), "explicit_supported": lambda study, **known: self.explicit_verdict,
            "nonlinear_supported": self._nonlinear_supported,
            "cooling_supported": lambda study: self.cooling_verdict,
            "thermal_stress": real("thermal_stress"), "card": None,
        }
        table.update(present)
        monkeypatch.setattr(run_module, "_join", lambda key: table[key])
        monkeypatch.setattr(run_module, "_ccx_executable", lambda build: Path(__file__))  # "installed"

    def _nonlinear_supported(self, study, **known):
        self.known = known
        return self.nonlinear_verdict

    def _runner(self, name: str):
        def runner(mesh, study, materials, *args, **kw):
            self.calls.append((name, args, kw))
            self.studies.append(study)
            return ResultSet(study=study.model_dump(mode="json"), steps=[], provenance=Provenance(backend=f"stand-in-{name}"))

        return runner


def refused(mesh, study, **kw) -> NotSupportedError:
    with pytest.raises(NotSupportedError) as caught:
        run_study(mesh, study, MATERIALS, **kw)
    return caught.value


# --------------------------------------------------------------------------------- the table
def test_supported_covers_every_type_and_backend(monkeypatch):
    Stand(monkeypatch)
    table = supported()
    assert set(table) == {t.value for t in StudyType}
    for row in table.values():
        assert set(row) == set(BACKENDS)
        for cell in row.values():
            assert cell.status in ("yes", "no", "pending") and cell.reason
            assert (cell.code is None) == (cell.status == "yes")
    status = {kind: {b: c.status for b, c in row.items()} for kind, row in table.items()}
    assert all(status[kind] == {"inhouse": "yes", "ccx": "yes"} for kind in INHOUSE_LINEAR)
    assert status["nonlinear_static"] == {"inhouse": "yes", "ccx": "yes"}
    for kind in ("quasi_static", "dynamic"):  # in-house: the explicit scheme only, and the reason says so
        assert status[kind] == {"inhouse": "yes", "ccx": "yes"}
        assert "transient.scheme is 'explicit'" in table[kind]["inhouse"].reason
    assert status["electronics_cooling"] == {"inhouse": "yes", "ccx": "no"}
    assert set(AUTO_BACKEND) == set(StudyType) and all(set(row) <= set(BACKENDS) for row in AUTO_BACKEND.values())
    assert set(AUTO_BACKEND_EXPLICIT) == {StudyType.DYNAMIC, StudyType.QUASI_STATIC}


def test_supported_reports_missing_pieces_as_pending(monkeypatch):
    Stand(monkeypatch, ccx=None, nonlinear=None, cooling=None, thermal_stress=None, explicit=None)
    table = supported()
    codes = {kind: {b: (c.status, c.code) for b, c in row.items()} for kind, row in table.items()}
    assert codes["static"] == {"inhouse": ("yes", None), "ccx": ("pending", "ccx_runner_missing")}
    assert codes["thermal_stress"]["inhouse"] == ("pending", "thermal_stress_missing")
    assert codes["nonlinear_static"]["inhouse"] == ("pending", "nonlinear_adapter_missing")
    assert codes["electronics_cooling"] == {"inhouse": ("pending", "cooling_adapter_missing"),
                                            "ccx": ("no", "study_type_not_supported")}
    for kind in ("quasi_static", "dynamic"):
        assert codes[kind]["inhouse"] == ("pending", "explicit_dynamics_pending")
        assert "fea.explicit.study.run_explicit_study is not built yet" in table[kind]["inhouse"].reason
    assert "fea.ccx.solve.run_ccx_study" in table["static"]["ccx"].reason


def test_supported_says_when_calculix_is_not_installed(monkeypatch, tmp_path):
    Stand(monkeypatch)
    monkeypatch.setattr(run_module, "_ccx_executable", lambda build: tmp_path / "no-ccx.exe")
    cell = supported()["static"]["ccx"]
    assert (cell.status, cell.code) == ("no", "ccx_not_installed")


# --------------------------------------------------------------------------------- every type, every backend
@pytest.mark.parametrize("kind", [t.value for t in StudyType])
@pytest.mark.parametrize("backend", ["auto", "inhouse", "ccx"])
def test_every_study_type_gives_a_result_or_the_documented_refusal(monkeypatch, mesh, kind, backend):
    stand = Stand(monkeypatch)
    study = minimal(kind)
    name = AUTO_BACKEND[StudyType(kind)][0] if backend == "auto" else backend
    cell = supported(study, mesh)[kind][name]
    if cell.status != "yes":
        error = refused(mesh, study, backend=backend)
        assert error.code == cell.code and error.hint
        assert error.details["study_type"] == kind and error.details["backend"] == name
        return
    result = run_study(mesh, study, MATERIALS, backend=backend, geometry="the geometry model")
    assert isinstance(result, ResultSet) and result.study["type"] == kind
    if name == "ccx":
        assert result.provenance.backend == "stand-in-ccx" and stand.calls[0][0] == "ccx"
    elif kind == "nonlinear_static":
        assert result.provenance.backend == "stand-in-nonlinear"
    elif kind == "electronics_cooling":
        assert result.provenance.backend == "stand-in-cooling" and stand.calls[0][1] == ("the geometry model",)
    else:
        assert result.provenance.backend == "inhouse-cpu" and result.steps and not stand.calls
        json.dumps(result.summary, allow_nan=False)
        json.dumps(result.provenance.model_dump(mode="json"), allow_nan=False)


def test_documented_refusals(monkeypatch, mesh):
    Stand(monkeypatch)
    assert refused(mesh, minimal("quasi_static"), backend="inhouse").code == "implicit_scheme_not_supported"
    assert refused(mesh, minimal("dynamic"), backend="inhouse").code == "implicit_scheme_not_supported"
    assert refused(mesh, minimal("electronics_cooling"), backend="ccx").code == "study_type_not_supported"
    # a thermal stress study that asks for a transient: CalculiX runs it, the in-house chain is steady
    timed = {"thermal_options": ThermalOptions(transient=True), "transient": TransientOptions(duration=1.0)}
    error = refused(mesh, minimal("thermal_stress", **timed), backend="inhouse")
    assert error.code == "transient_thermal_stress" and "backend 'ccx'" in error.hint and "temperature=" in error.hint
    assert refused(mesh, minimal("thermal_stress", **timed)).code == "transient_thermal_stress"  # "auto" stays in-house
    # temperature= is read by the in-house thermal stress run only: CalculiX must not drop it without a word
    with pytest.raises(InputError) as caught:
        run_study(mesh, minimal("thermal_stress"), MATERIALS, backend="ccx", temperature=350.0)
    assert caught.value.code == "ccx_given_temperature" and "inhouse" in caught.value.hint
    Stand(monkeypatch, ccx=None, nonlinear=None, cooling=None, explicit=None)
    assert refused(mesh, minimal("static"), backend="ccx").code == "ccx_runner_missing"
    assert refused(mesh, explicit("dynamic"), backend="inhouse").code == "explicit_dynamics_pending"
    assert refused(mesh, minimal("nonlinear_static"), backend="inhouse").code == "nonlinear_adapter_missing"
    assert refused(mesh, minimal("electronics_cooling")).code == "cooling_adapter_missing"
    # nothing in the row can run: the refusal is the first choice's, and it lists what was tried
    error = refused(mesh, minimal("nonlinear_static"))
    assert error.code == "nonlinear_adapter_missing" and len(error.details["tried"]) == 2


def test_transient_heat_is_routed_to_both_backends(monkeypatch, mesh):
    """Transient thermal runs on both backends; transient thermal stress on CalculiX, and in-house with the
    temperatures of one time given."""
    stand = Stand(monkeypatch)
    timed = {"thermal_options": ThermalOptions(transient=True, initial_temperature=300.0),
             "transient": TransientOptions(duration=10.0, initial_increment=5.0)}
    heat, stress = minimal("thermal", **timed), minimal("thermal_stress", **timed)
    table = supported(heat)["thermal"]
    assert {b: c.status for b, c in table.items()} == {"inhouse": "yes", "ccx": "yes"}
    table = supported(stress)["thermal_stress"]
    assert {b: c.status for b, c in table.items()} == {"inhouse": "no", "ccx": "yes"}
    assert table["inhouse"].code == "transient_thermal_stress"

    for study in (heat, stress):
        result = run_study(mesh, study, MATERIALS, backend="ccx")
        assert result.provenance.backend == "stand-in-ccx" and stand.studies[-1] is study
    own = run_study(mesh, heat, MATERIALS, confidence=False)  # "auto": in-house, as for every thermal study
    assert own.provenance.backend == "inhouse-cpu" and own.summary["transient"] and [s.value for s in own.steps] == [0.0, 5.0, 10.0]
    assert own.provenance.notes[0] == "backend 'auto' chose 'inhouse' for a thermal study"
    given = run_study(mesh, stress, MATERIALS, temperature=350.0, confidence=False)  # one time of a transient, given
    assert given.provenance.backend == "inhouse-cpu" and len(given.steps) == 1 and given.summary["temperature_source"] == "given"


def test_auto_takes_the_first_backend_that_can_run(monkeypatch, mesh):
    stand = Stand(monkeypatch)
    result = run_study(mesh, minimal("nonlinear_static"), MATERIALS)
    assert result.provenance.backend == "stand-in-nonlinear"
    assert result.provenance.notes == ["backend 'auto' chose 'inhouse' for a nonlinear_static study"]

    stand.nonlinear_verdict = (False, "contact is not covered")
    result = run_study(mesh, minimal("nonlinear_static"), MATERIALS)
    assert result.provenance.backend == "stand-in-ccx"
    assert result.provenance.notes[0] == "backend 'auto' chose 'ccx' for a nonlinear_static study"
    assert "contact is not covered" in result.provenance.notes[1]
    assert refused(mesh, minimal("nonlinear_static"), backend="inhouse").code == "nonlinear_study_not_supported"

    Stand(monkeypatch, nonlinear=None)
    result = run_study(mesh, minimal("nonlinear_static"), MATERIALS)
    assert result.provenance.backend == "stand-in-ccx" and "is not present" in result.provenance.notes[1]


def test_nonlinear_adapter_is_asked_with_what_is_known(monkeypatch, mesh):
    stand = Stand(monkeypatch)
    study = minimal("nonlinear_static")
    supported(study)
    assert stand.known == {}
    supported(study, mesh, MATERIALS)
    assert stand.known == {"mesh": mesh, "materials": MATERIALS}
    run_study(mesh, study, MATERIALS)
    assert stand.known == {"mesh": mesh, "materials": MATERIALS}


def explicit(kind: str, **kw) -> StudySpec:
    duration = 1.0 if kind == "quasi_static" else 1.0e-3
    return minimal(kind, transient=TransientOptions(duration=duration, scheme="explicit"), **kw)


def test_events_in_time_are_routed_by_scheme(monkeypatch, mesh):
    stand = Stand(monkeypatch)
    # implicit (the default): CalculiX, and nothing was passed over
    result = run_study(mesh, minimal("dynamic"), MATERIALS)
    assert result.provenance.backend == "stand-in-ccx"
    assert result.provenance.notes == ["backend 'auto' chose 'ccx' for a dynamic study"]
    # explicit: the in-house explicit solver first
    for kind in ("dynamic", "quasi_static"):
        study = explicit(kind)
        assert supported(study, mesh)[kind]["inhouse"].status == "yes"
        result = run_study(mesh, study, MATERIALS)
        assert result.provenance.backend == "stand-in-explicit"
        assert result.provenance.notes == [f"backend 'auto' chose 'inhouse' for a {kind} study"]
    assert stand.calls[-1] == ("explicit", (), {"progress": None, "cancel": None})
    assert refused(mesh, explicit("quasi_static"), backend="ccx").code == "ccx_scheme_not_supported"
    assert run_study(mesh, explicit("dynamic"), MATERIALS, backend="ccx").provenance.backend == "stand-in-ccx"


def test_an_explicit_event_is_handed_the_stored_temperatures_its_loads_name(monkeypatch, mesh):
    """A load of kind temperature_result in an explicit event: the in-house explicit engine strains the bodies by those
    temperatures, so the runner must get them, as the nonlinear one does. Without such a load nothing is handed over."""
    pytest.importorskip("fea.explicit.study")
    stand = Stand(monkeypatch, explicit_supported=run_module._join("explicit_supported"))  # the real adapter's verdict
    nodal = np.full(mesh.n_nodes, 350.0)
    heated = explicit("dynamic", loads=[TemperatureFromResult(result_id="res_1", bodies=BodiesById(ids=[1]))])
    assert supported(heated, mesh, MATERIALS)["dynamic"]["inhouse"].status == "yes"
    result = run_study(mesh, heated, MATERIALS, temperatures={"res_1": nodal})
    assert result.provenance.backend == "stand-in-explicit"
    name, args, kw = stand.calls[-1]
    assert (name, args, sorted(kw)) == ("explicit", (), ["cancel", "progress", "temperatures"])
    assert list(kw["temperatures"]) == ["res_1"] and kw["temperatures"]["res_1"] is nodal
    with pytest.raises(InputError) as caught:  # the dispatcher still asks for what the study names
        run_study(mesh, heated, MATERIALS)
    assert caught.value.code == "temperature_missing"
    run_study(mesh, explicit("dynamic"), MATERIALS)
    assert stand.calls[-1] == ("explicit", (), {"progress": None, "cancel": None})


def test_explicit_adapter_refusal_is_passed_through(monkeypatch, mesh):
    """The explicit adapter has the last word on a study, and its reason is what the caller reads."""
    stand = Stand(monkeypatch)
    stand.explicit_verdict = (False, "a remote load is not covered: the explicit solver has no remote loads")
    study = explicit("dynamic")
    cell = supported(study, mesh)["dynamic"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "explicit_study_not_supported") and "has no remote loads" in cell.reason
    error = refused(mesh, study, backend="inhouse")
    assert error.code == "explicit_study_not_supported" and "has no remote loads" in error.message
    result = run_study(mesh, study, MATERIALS)  # "auto": CalculiX runs the explicit event instead, and says why
    assert result.provenance.backend == "stand-in-ccx"
    assert result.provenance.notes[0] == "backend 'auto' chose 'ccx' for a dynamic study"
    assert "has no remote loads" in result.provenance.notes[1]
    # a quasi-static event has no second backend for the explicit scheme: the refusal lists both
    error = refused(mesh, explicit("quasi_static"))
    assert error.code == "explicit_study_not_supported" and len(error.details["tried"]) == 2
    assert "implicitly" in error.details["tried"][1]


def test_explicit_adapter_not_built_yet(monkeypatch, mesh):
    Stand(monkeypatch, explicit=None)
    result = run_study(mesh, explicit("dynamic"), MATERIALS)
    assert result.provenance.backend == "stand-in-ccx" and "is not built yet" in result.provenance.notes[1]
    assert refused(mesh, explicit("quasi_static")).code == "explicit_dynamics_pending"  # CalculiX: implicit only


def test_backend_argument_beats_the_study(monkeypatch, mesh):
    Stand(monkeypatch)
    by_study = minimal("static", solver=SolverOptions(backend="ccx"))
    assert run_study(mesh, by_study, MATERIALS).provenance.backend == "stand-in-ccx"
    assert run_study(mesh, by_study, MATERIALS, backend="inhouse").provenance.backend == "inhouse-cpu"
    with pytest.raises(InputError) as caught:
        run_study(mesh, minimal("static"), MATERIALS, backend="abaqus")
    assert caught.value.code == "backend_unknown"


def test_calculix_work_folder(monkeypatch, mesh, tmp_path):
    stand = Stand(monkeypatch)
    progress, cancel = (lambda fraction, message: None), (lambda: False)
    run_study(mesh, minimal("static"), MATERIALS, backend="ccx", workdir=tmp_path, progress=progress, cancel=cancel)
    assert stand.calls[0][2] == {"workdir": tmp_path, "progress": progress, "cancel": cancel}
    run_study(mesh, minimal("static"), MATERIALS, backend="ccx")
    temporary = stand.calls[1][2]
    assert temporary["keep_files"] is False and not Path(temporary["workdir"]).exists()  # removed after the read


def test_cooling_needs_the_geometry(monkeypatch, mesh):
    Stand(monkeypatch)
    with pytest.raises(InputError) as caught:
        run_study(mesh, minimal("electronics_cooling"), MATERIALS)
    assert caught.value.code == "geometry_missing"


def test_cooling_adapter_states_its_own_refusals(monkeypatch, mesh):
    """When the adapter says no, ``supported()`` repeats its reason and ``run_study`` lets the adapter raise."""

    def refusing(mesh, study, materials, geometry, **kw):
        raise InputError("the study has no cooling environment", code="missing_environment", hint="give study.environment")

    stand = Stand(monkeypatch, cooling=refusing)
    stand.cooling_verdict = (False, "the study has no cooling environment")
    study = minimal("electronics_cooling")
    cell = supported(study)["electronics_cooling"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "cooling_study_not_supported") and "no cooling environment" in cell.reason
    with pytest.raises(InputError) as caught:
        run_study(mesh, study, MATERIALS, geometry="the geometry model")
    assert caught.value.code == "missing_environment"
    # an adapter that says no and then does not raise: the refusal is still an error, never a silent run
    stand = Stand(monkeypatch)
    stand.cooling_verdict = (False, "not covered")
    assert refused(mesh, study, geometry="the geometry model").code == "cooling_study_not_supported"


def test_backend_argument_reaches_the_cooling_adapter(monkeypatch, mesh):
    """The adapter refuses a study that names CalculiX; the caller's ``backend`` argument comes first."""
    stand = Stand(monkeypatch)
    study = minimal("electronics_cooling", solver=SolverOptions(backend="ccx"))
    assert refused(mesh, study, geometry="the geometry model").code == "study_type_not_supported"
    result = run_study(mesh, study, MATERIALS, backend="inhouse", geometry="the geometry model")
    assert result.provenance.backend == "stand-in-cooling" and stand.studies[0].solver.backend == "inhouse"


# --------------------------------------------------------------------------------- bad input
def test_unresolved_study_missing_material(mesh):
    unresolved = StudySpec(name="t", type="static", materials=[MaterialAssignment(bodies=BodiesAll(), material=STEEL)],
                           supports=[Fixed(faces=faces("x0"))])
    with pytest.raises(InputError) as caught:
        run_study(mesh, unresolved, MATERIALS)
    assert caught.value.code == "study_not_resolved"
    for backend in ("inhouse", "ccx", "auto"):  # checked before any backend is asked
        with pytest.raises(InputError) as caught:
            run_study(mesh, minimal("static"), {}, backend=backend)
        assert caught.value.code == "missing_material" and "[1]" in caught.value.message
    with pytest.raises(InputError) as caught:
        run_study(mesh, minimal("static", supports=[]), MATERIALS, backend="inhouse")
    assert caught.value.code == "unconstrained"


# --------------------------------------------------------------------------------- contact on the in-house path
def contact(kind: str, a: str, b: str) -> Contact:
    return Contact(kind=kind, faces_a=faces(a), faces_b=faces(b))


def test_contact_rule(monkeypatch, mesh):
    Stand(monkeypatch)
    # bonded, the two sides share their nodes (here: the same face named twice): nothing to add, and it runs
    joined = run_study(mesh, minimal("static", contacts=[contact("bonded", "x1", "x1")]), MATERIALS, backend="inhouse",
                       confidence=False)
    assert any("already one mesh" in note for note in joined.provenance.notes)
    assert joined.study["contacts"]  # the result keeps the study as it was given
    # bonded between faces with no common node: a tie, which the in-house path does not have
    apart = refused(mesh, minimal("static", contacts=[contact("bonded", "x0", "x1")]), backend="inhouse")
    # the way out is one that works: CalculiX takes no contact in a static study either (was: "use backend 'ccx' for a tied contact")
    assert apart.code == "contact_not_supported" and "backend 'ccx'" not in apart.hint
    assert apart.hint == ("mesh the bodies with mesh.conformal_interfaces true, so that they share their nodes there and are one piece, "
                          "or use a nonlinear_static study with this contact: CalculiX ties the faces there")
    # sliding contact: not in-house at all
    sliding = minimal("static", contacts=[contact("frictionless", "x0", "x1")])
    assert refused(mesh, sliding).code == "contact_not_supported"
    assert supported(sliding, mesh)["static"]["inhouse"].status == "no"
    assert supported(sliding)["static"]["inhouse"].status == "no"  # known without the mesh too
    # sliding contact between faces that share nodes: the setup is wrong on any backend
    with pytest.raises(InputError) as caught:
        run_study(mesh, minimal("static", contacts=[contact("frictional", "x1", "x1")]), MATERIALS)
    assert caught.value.code == "contact_on_shared_nodes" and "conformal_interfaces=False" in caught.value.hint


@pytest.mark.parametrize("kind", INHOUSE_LINEAR)
def test_no_backend_takes_a_contact_in_a_linear_study_and_no_hint_sends_it_to_one(monkeypatch, mesh, kind):
    """CalculiX has contact in its nonlinear steps only: the table, the hints and the run say so, as its deck writer does."""
    from fea.ccx.steps_linear import build_steps, transient_thermal_steps

    stand = Stand(monkeypatch)
    sliding = minimal(kind, contacts=[contact("frictionless", "x0", "x1")])
    tied = minimal(kind, contacts=[contact("bonded", "x0", "x1")])
    for study, word in ((sliding, "frictionless"), (tied, "bonded")):
        with pytest.raises(NotSupportedError, match="contacts are not supported in the linear CalculiX steps"):
            build_steps(study, mesh, MATERIALS)  # what the run on CalculiX would say
        row = supported(study, mesh)[kind]
        assert row["ccx"].status == "no" and row["ccx"].code == "ccx_input_not_supported"  # was: "yes"
        assert row["ccx"].reason == (f"CalculiX cannot run this study as asked: contact 0 is {word}, and CalculiX takes a contact in its "
                                     f"nonlinear steps only, not in a {kind} study")
        assert supported(study)[kind]["ccx"].status == "no"  # known without the mesh
        error = refused(mesh, study, backend="ccx")
        assert error.code == "ccx_input_not_supported" and not stand.calls  # refused before CalculiX is started
        for cell in row.values():  # no hint names a backend as the way out, because none is
            assert cell.status == "no" and "backend 'ccx'" not in cell.hint and "use backend" not in cell.hint
        assert refused(mesh, study).details["tried"] == [f"backend 'auto' passed over 'inhouse': {row['inhouse'].reason}"]
    static = kind == "static"
    hint = supported(sliding, mesh)[kind]["inhouse"].hint
    assert hint == supported(sliding, mesh)[kind]["ccx"].hint
    assert hint == (("use a nonlinear_static study with this contact: it runs on CalculiX. Or, if the bodies are joined there, " if static else
                     f"no engine takes a sliding contact in a {kind} study. If the bodies are joined there, ")
                    + "mesh them with mesh.conformal_interfaces true, so that they share their nodes there, and remove the contact")
    assert ("nonlinear_static" in supported(tied, mesh)[kind]["inhouse"].hint) == static
    assert "(solver.backend 'auto') takes a bonded contact on shared nodes as it is" in supported(tied, mesh)[kind]["ccx"].hint
    # sides that share their nodes cannot slide: said without sending the study to CalculiX as it is
    shared = supported(minimal(kind, contacts=[contact("frictional", "x1", "x1")]), mesh)[kind]["inhouse"]
    assert shared.code == "contact_on_shared_nodes" and "then use backend" not in shared.hint
    assert ("conformal_interfaces=False" in shared.hint) == static and "remove the contact: bodies that share their nodes are one piece already" in shared.hint
    if kind in ("thermal", "thermal_stress"):  # the transient step of CalculiX refuses a contact too
        heat = minimal(kind, contacts=[contact("bonded", "x0", "x1")], thermal_options=ThermalOptions(transient=True),
                       transient=TransientOptions(duration=10.0))
        with pytest.raises(NotSupportedError, match="contacts are not supported in the transient thermal CalculiX step"):
            transient_thermal_steps(heat, mesh, MATERIALS)
        assert supported(heat)[kind]["ccx"].status == "no"


def test_a_contact_in_a_nonlinear_study_is_still_calculix_s(monkeypatch, mesh):
    stand = Stand(monkeypatch)
    stand.nonlinear_verdict = (False, "contact 0 is frictionless, and the in-house nonlinear solver has no contact")
    study = minimal("nonlinear_static", contacts=[contact("frictionless", "x0", "x1")])
    assert supported(study, mesh)["nonlinear_static"]["ccx"].status == "yes"
    assert run_study(mesh, study, MATERIALS).provenance.backend == "stand-in-ccx"


def test_the_reason_of_a_backend_that_runs_a_study_is_a_sentence_about_the_engine(monkeypatch):
    """Was: 'runs through fea.cooling.study.run_cooling_study (needs geometry=)' and the like, the names of functions."""
    Stand(monkeypatch)
    table = supported()
    said = {(kind, name): cell.reason for kind, row in table.items() for name, cell in row.items() if cell.status == "yes"}
    assert len(said) == 17  # every study type on both backends, but electronics cooling on CalculiX
    for reason in said.values():
        assert "fea." not in reason and "run_" not in reason and "geometry=" not in reason and "runs through" not in reason
    assert {said[kind, "ccx"] for kind in table if (kind, "ccx") in said} == {"CalculiX runs it, on the CPU"}
    assert {said[kind, "inhouse"] for kind in INHOUSE_LINEAR} == {"the in-house solver of the platform runs it"}
    assert said["nonlinear_static", "inhouse"] == "the in-house nonlinear solver runs it"
    assert said["electronics_cooling", "inhouse"] == (
        "the in-house cooling engine runs it: it works out the film coefficients from the shape of the part and solves the heat "
        "conduction, so it reads the geometry of the part as well as the mesh")
    assert said["dynamic", "inhouse"] == ("the in-house explicit dynamics engine runs it when transient.scheme is 'explicit' (the "
                                          "implicit scheme is CalculiX's); a study is judged when it is given")
    assert supported(explicit("dynamic"))["dynamic"]["inhouse"].reason == "the in-house explicit dynamics engine runs it"


def test_an_explicit_engine_passed_over_for_a_following_pressure_alone_names_the_setting(monkeypatch, mesh):
    """With large deformation a pressure follows the surface, and the explicit engine does that (it used to refuse it). What it
    refuses is a pressure asked to follow while large deformation is off; nonlinear.pressure = 'dead' is the one setting that
    lets it run, and the automatic choice keeps only the reason of an engine it passed over."""
    pytest.importorskip("fea.explicit.study")
    Stand(monkeypatch, explicit_supported=run_module._join("explicit_supported"))  # the real adapter's verdict
    pushed = explicit("dynamic", loads=[PressureLoad(faces=faces("x1"), magnitude=1.0e6)])
    for choice in ("auto", "follower", "dead"):  # at default settings, and with either word, the event stays in-house
        study = pushed.model_copy(update={"nonlinear": NonlinearOptions(pressure=choice)})
        assert supported(study, mesh, MATERIALS)["dynamic"]["inhouse"].status == "yes"
        assert run_study(mesh, study, MATERIALS).provenance.backend == "stand-in-explicit"
    small = pushed.model_copy(update={"nonlinear": NonlinearOptions(large_deformation=False, plasticity=False, pressure="follower")})
    cell = supported(small, mesh, MATERIALS)["dynamic"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "explicit_study_not_supported")
    assert cell.reason.endswith("asks for a pressure that follows the deformed surface, and large deformation is off: without it the "
                                "engine keeps the undeformed shape, on which a pressure cannot turn; that is all this engine refuses "
                                "here: with nonlinear.pressure = 'dead' (the pressure keeps its first direction and area) it runs the study")
    result = run_study(mesh, small, MATERIALS)  # 'auto' goes on to CalculiX, and its note says what would keep the event in-house
    assert result.provenance.backend == "stand-in-ccx"
    assert result.provenance.notes[1] == f"backend 'auto' passed over 'inhouse': {cell.reason}"
    # the setting does what the reason says
    dead = small.model_copy(update={"nonlinear": NonlinearOptions(large_deformation=False, plasticity=False, pressure="dead")})
    assert supported(dead, mesh, MATERIALS)["dynamic"]["inhouse"].status == "yes"
    assert run_study(mesh, dead, MATERIALS).provenance.backend == "stand-in-explicit"
    # with something else in the way as well, the setting alone is not offered as the way
    full = small.model_copy(update={"solver": small.solver.model_copy(update={"integration": "full"})})
    cell = supported(full, mesh, MATERIALS)["dynamic"]["inhouse"]
    assert cell.status == "no" and "large deformation is off" in cell.reason and "that is all this engine refuses" not in cell.reason
    assert "set nonlinear.pressure to 'dead'" in cell.hint  # the hint lists the way for each input, as before


def test_an_in_house_modal_run_says_how_many_modes_it_found():
    """4 modes asked for below a frequency that only the first pair lies under: the row says so (was: 'The first 4 modes are computed')."""
    bar = box_mesh((0.2, 0.02, 0.01), (8, 2, 1))
    free = minimal("modal", modal=ModalOptions(n_modes=4))
    lowest = [s.value for s in run_study(bar, free, MATERIALS, backend="inhouse", confidence=False).steps]
    assert len(lowest) == 4 and lowest[1] > 1.5 * lowest[0]
    limit = 0.5 * (lowest[0] + lowest[1])
    result = run_study(bar, minimal("modal", modal=ModalOptions(n_modes=4, max_frequency=limit)), MATERIALS, backend="inhouse", confidence=False)
    assert result.summary["n_modes"] == 1 and result.summary["n_modes_requested"] == 4
    rows = [a.text for a in result.assumptions if "modes" in a.text and "asked for" in a.text]
    assert len(rows) == 1 and rows[0].startswith("4 modes were asked for (as given); 1 lies below ")
    assert not any(a.text.startswith("The first 4 modes are computed") for a in result.assumptions)
    # every mode found: the row is as it was
    whole = run_study(bar, free, MATERIALS, backend="inhouse", confidence=False)
    assert any(a.text == "The first 4 modes are computed (as given); higher modes are not reported." for a in whole.assumptions)


# --------------------------------------------------------------------------------- progress and cancel
def test_progress_runs_from_zero_to_one(mesh):
    seen = []
    run_study(mesh, minimal("static"), MATERIALS, backend="inhouse", confidence=False,
              progress=lambda fraction, message: seen.append((fraction, message)))
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and fractions[0] == 0.0 and seen[-1] == (1.0, "done")
    assert all(isinstance(m, str) and m for _, m in seen) and len(seen) >= 6


@pytest.mark.parametrize("kind", INHOUSE_LINEAR)
def test_cancel_between_stages(mesh, kind):
    seen = []
    with pytest.raises(JobCancelled) as caught:
        run_study(mesh, minimal(kind), MATERIALS, backend="inhouse", progress=lambda f, m: seen.append(m),
                  cancel=lambda: len(seen) >= 2)
    assert caught.value.code == "cancelled" and 2 <= len(seen) <= 3


def test_cancel_forms(mesh):
    stop = threading.Event()
    stop.set()
    with pytest.raises(JobCancelled):
        run_study(mesh, minimal("static"), MATERIALS, backend="inhouse", cancel=stop)

    def raising():
        raise JobCancelled("stopped by the caller")

    with pytest.raises(JobCancelled, match="stopped by the caller"):
        run_study(mesh, minimal("static"), MATERIALS, backend="inhouse", cancel=raising)


def children() -> set[int]:
    return {p.pid for p in psutil.Process().children(recursive=True) if p.is_running() and p.status() != psutil.STATUS_ZOMBIE}


def wait_until_gone(pids: set[int], seconds: float = 10.0) -> set[int]:
    """Those of ``pids`` that are still child processes after at most ``seconds``."""
    deadline = time.monotonic() + seconds
    while pids & children() and time.monotonic() < deadline:
        time.sleep(0.1)
    return pids & children()


def no_idle_workers() -> set[int]:
    """End the solver workers earlier tests left idle in the dispatcher's pool; the child processes that remain."""
    from fea.solvers.api import close_pooled_solvers

    was = children()
    close_pooled_solvers()
    time.sleep(0.2)
    wait_until_gone(was, 3.0)  # whatever is not a pooled worker stays, and is in the returned set
    return children()


@pytest.mark.parametrize("kind", ["static", "buckling"])
def test_cancel_during_the_solve_leaves_no_worker_process(mesh, kind):
    """MUMPS runs in a worker process. Cancel while its factorization is alive: the worker must be gone after."""
    from fea.solvers.api import available_backends

    if available_backends().get("mumps") != "ok":
        pytest.skip("MUMPS is not available")
    before = no_idle_workers()
    seen = []
    started = []

    def cancel() -> bool:
        if any(m.startswith("solving") for m in seen):
            started.append(children() - before)  # the worker is up when the solve is interrupted
            return True
        return False

    study = minimal(kind, solver=SolverOptions(linear_solver="mumps"))
    with pytest.raises(JobCancelled):
        run_study(mesh, study, MATERIALS, backend="inhouse", progress=lambda f, m: seen.append(m), cancel=cancel)
    assert started and started[-1], "the solver worker was not running when the run was cancelled"
    assert wait_until_gone(started[-1]) == set()
    assert children() - before == set()


def test_cancelled_run_ends_its_own_worker_and_no_other(mesh):
    """An idle CHOLMOD worker left by a finished run stays when a MUMPS run is cancelled; the MUMPS worker ends."""
    from fea.solvers.api import WORKER_POOL, available_backends

    if any(available_backends().get(name) != "ok" for name in ("mumps", "cholmod")):
        pytest.skip("MUMPS and CHOLMOD are both needed")
    before = no_idle_workers()
    run_study(mesh, minimal("static", solver=big_enough(linear_solver="cholmod", device="cpu")), MATERIALS,
              backend="inhouse", confidence=False)
    kept = children() - before
    assert kept and "cholmod" in WORKER_POOL.idle()  # the finished run's worker, idle for whoever comes next
    seen, started = [], []

    def cancel() -> bool:
        if any(m.startswith("solving") for m in seen):
            started.append(children() - before - kept)
            return True
        return False

    with pytest.raises(JobCancelled):
        run_study(mesh, minimal("static", solver=SolverOptions(linear_solver="mumps")), MATERIALS, backend="inhouse",
                  progress=lambda f, m: seen.append(m), cancel=cancel)
    assert started and started[-1], "the MUMPS worker was not running when the run was cancelled"
    assert wait_until_gone(started[-1]) == set()  # the cancelled run's own worker
    assert children() - before == kept and WORKER_POOL.idle()["cholmod"].worker_pid in kept  # the other one stays
    assert getattr(WORKER_POOL.idle()["cholmod"], "closed", False) is not True
    assert no_idle_workers() - before == set()


# --------------------------------------------------------------------------------- devices and solver workers
def big_enough(**solver) -> SolverOptions:
    """Solver options under which the small test systems take the route of a large one."""
    extra = {"small_system_dofs": 0, "gpu_solve_min_dofs": 0, "gpu_assembly_min_elements": 0}
    return SolverOptions(**{"extra": extra, **solver})


def test_gpu_switched_off_means_cpu(monkeypatch, mesh):
    """``FEA_GPU_DEVICE=none``: nothing asks for a card, whatever the study says, and the result says why."""
    monkeypatch.setattr("fea.core.gpu.gpu_allowed", lambda: False)
    monkeypatch.setenv("FEA_GPU_DEVICE", "none")
    from fea.studies.inhouse import find_gpu_card

    assert find_gpu_card() == (None, "GPU use is switched off for this process (FEA_GPU_DEVICE is none)")
    for device in ("auto", "gpu"):
        result = run_study(mesh, minimal("static", solver=big_enough(device=device)), MATERIALS, backend="inhouse",
                           confidence=False)
        p = result.provenance
        assert (p.backend, p.device, p.assembly_device, p.solve_device) == ("inhouse-cpu", "cpu", "cpu", "cpu")
        assert p.linear_solver in ("cholmod", "mumps", "superlu") and p.fallback_from is None
        assert p.linear_systems[0]["gpu_card"] is None
        assert sum("GPU use is switched off for this process" in note for note in p.notes) == 2  # assembly, solve
        assert any("device 'gpu' was asked for" in note for note in p.notes) == (device == "gpu")


SWITCHED_OFF_CHILD = """
import json, sys
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, SolverOptions, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import run_study

steel = get_material("steel")
mesh = box_mesh((1.0, 0.1, 0.1), (4, 1, 1))
out = {}
for name in (None, "cudss"):
    extra = {"small_system_dofs": 0, "gpu_solve_min_dofs": 0, "gpu_assembly_min_elements": 0}
    study = StudySpec(name="t", type="static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=steel)],
                      supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))],
                      loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(0.0, 100.0, 0.0))],
                      solver=SolverOptions(device="gpu", linear_solver=name, extra=extra))
    p = run_study(mesh, study, {1: steel}, backend="inhouse", confidence=False).provenance
    out[str(name)] = [p.backend, p.device, p.linear_solver, p.fallback_from]
out["gpu_modules"] = sorted(m for m in ("warp", "cupy", "nvmath", "pynvml") if m in sys.modules)
print(json.dumps(out))
"""


def test_gpu_switched_off_in_a_process_of_its_own():
    """The real switch: a CPU-lane worker (``FEA_GPU_DEVICE=none``) solves on the CPU and loads no GPU library."""
    import os
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-c", SWITCHED_OFF_CHILD], env={**os.environ, "FEA_GPU_DEVICE": "none"},
                          capture_output=True, text=True, timeout=180, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    backend, device, solver, fallback = out["None"]
    assert (backend, device, fallback) == ("inhouse-cpu", "cpu", None) and solver in ("cholmod", "mumps", "superlu")
    # a GPU solver named by the owner cannot run: the CPU chain takes over, and the result says what was asked for
    backend, device, solver, fallback = out["cudss"]
    assert (backend, device, fallback) == ("inhouse-cpu", "cpu", "cudss") and solver in ("cholmod", "mumps", "superlu")
    assert out["gpu_modules"] == []


def test_solve_device_is_the_card_that_ran(mesh):
    from fea.studies.inhouse import Run, StudySolver

    solver = StudySolver(Run(mesh, minimal("static"), MATERIALS))
    assert solver.device_of({"backend": "cudss", "gpu_card": 0}) == "cuda:0"  # card 0 stood in for a missing card
    assert solver.device_of({"backend": "cholmod", "gpu_card": 1}) == "cpu"  # the GPU solver failed, CHOLMOD finished
    assert solver.device_of({"backend": "superlu", "gpu_card": None}) == "cpu"


@pytest.mark.parametrize("name", ["cholmod", "mumps"])
def test_one_solver_worker_serves_every_factorization_of_a_run(mesh, name):
    """Starting a worker process costs about a second. ``StudySolver.solve`` with a new matrix each time (the
    film iterations of a cooling run) goes through the dispatcher's pool, so one worker serves them all."""
    from fea.fem.assembly import assemble_stiffness
    from fea.fem.constraints import build_constraints
    from fea.solvers.api import WORKER_POOL, available_backends
    from fea.studies.inhouse import Run, StudySolver

    if available_backends().get(name) != "ok":
        pytest.skip(f"{name} is not available")
    study = minimal("static", solver=SolverOptions(linear_solver=name, device="cpu"))
    stiffness = build_constraints(mesh, study).reduce_matrix(assemble_stiffness(mesh, MATERIALS))
    rhs = np.ones(stiffness.shape[0])
    before = no_idle_workers()
    solver = StudySolver(Run(mesh, study, MATERIALS))
    try:
        workers, answers = [], []
        for scale in (1.0, 2.0, 4.0):  # three matrices, so three factorizations
            answers.append(solver.solve((stiffness * scale).tocsr(), rhs))
            workers.append(children() - before)
        assert workers[0] and workers[1] == workers[0] and workers[2] == workers[0]
        # three factorizations: each its own record, or one record refactorized twice where the solver can
        assert sum(1 + r.get("refactorizations", 0) for r in solver.records) == 3
        assert {r["backend"] for r in solver.records} == {name} and all(r["converged"] for r in solver.records)
        assert np.abs(answers[0] - 2.0 * answers[1]).max() < 1e-9 * np.abs(answers[0]).max()
        assert np.abs(answers[0] - 4.0 * answers[2]).max() < 1e-9 * np.abs(answers[0]).max()
    finally:
        solver.close()
    solver.close()  # twice is fine
    assert name in WORKER_POOL.idle() and children() - before == workers[0]  # idle, for the next run
    assert no_idle_workers() - before == set()


def test_new_values_on_the_same_pattern_are_refactorized_where_the_system_can(mesh, monkeypatch):
    """``StudySolver.solve`` keeps the analysis through ``refactorize`` when the factored system has one and the
    new matrix has the same pattern (the Newton steps of a radiation run, the film iterations of a cooling run);
    another pattern, or a system without it, is factored afresh. The stand-in adds ``refactorize`` as the solver
    contract describes it (``refactorize(A_new) -> self``) to the dispatcher's own system."""
    import fea.solvers.api as api
    from fea.fem.assembly import assemble_stiffness
    from fea.fem.constraints import build_constraints
    from fea.studies.inhouse import Run, StudySolver

    real, calls = api.factorize, {"factorize": 0, "refactorize": 0}

    class Refactoring:
        def __init__(self, system, options):
            self._system, self._options = system, options

        def __getattr__(self, name):
            return getattr(self._system, name)

        def refactorize(self, A_new):
            calls["refactorize"] += 1
            self._system.free()
            self._system = real(A_new, **self._options)
            return self

    def factorize(A, **options):
        calls["factorize"] += 1
        return Refactoring(real(A, **options), options)

    study = minimal("static")
    stiffness = build_constraints(mesh, study).reduce_matrix(assemble_stiffness(mesh, MATERIALS))
    rhs = np.ones(stiffness.shape[0])
    plain = StudySolver(Run(mesh, study, MATERIALS))  # the dispatcher's system as it is
    try:
        reference = plain.solve(stiffness, rhs)
        plain.solve((stiffness * 2.0).tocsr(), rhs)
        factored_plain = sum(1 + r.get("refactorizations", 0) for r in plain.records)
    finally:
        plain.close()
    monkeypatch.setattr(api, "factorize", factorize)
    solver = StudySolver(Run(mesh, study, MATERIALS))
    try:
        first = solver.solve(stiffness, rhs)
        assert solver.solve(stiffness, rhs) is not None and calls == {"factorize": 1, "refactorize": 0}  # same matrix
        second = solver.solve((stiffness * 2.0).tocsr(), rhs)  # new values, same pattern
        assert calls == {"factorize": 1, "refactorize": 1}
        smaller = stiffness[:-3, :-3].tocsr()  # another pattern: factored afresh
        third = solver.solve(smaller, rhs[:-3])
        assert calls == {"factorize": 2, "refactorize": 1}
    finally:
        solver.close()
    assert factored_plain == 2
    assert np.abs(first - reference).max() < 1e-12 * np.abs(reference).max()
    assert np.abs(first - 2.0 * second).max() < 1e-9 * np.abs(first).max()
    assert np.abs(smaller @ third - rhs[:-3]).max() < 1e-8
    assert [r.get("refactorizations", 0) for r in solver.records] == [1, 0] and solver.records[0]["n_solves"] == 3


def test_auto_on_the_cpu_keeps_its_worker_too(mesh):
    """Thermal stress solves two systems; with the default chain on the CPU both go through one CHOLMOD worker."""
    from fea.solvers.api import available_backends

    if available_backends().get("cholmod") != "ok":
        pytest.skip("CHOLMOD is not available")
    before = no_idle_workers()
    seen: list[set[int]] = []
    spec = minimal("thermal_stress", solver=big_enough(device="cpu"))
    result = run_study(mesh, spec, MATERIALS, backend="inhouse", confidence=False,
                       progress=lambda fraction, message: seen.append(children() - before))
    reference = run_study(mesh, minimal("thermal_stress"), MATERIALS, backend="inhouse", confidence=False)  # SuperLU
    assert [r["backend"] for r in result.provenance.linear_systems] == ["cholmod", "cholmod"]
    assert [r["requested"] for r in result.provenance.linear_systems] == ["auto", "auto"]
    assert result.provenance.fallback_from is None
    a, b = result.step(0).node_fields["displacement"], reference.step(0).node_fields["displacement"]
    assert np.abs(a - b).max() < 1e-9 * np.abs(b).max()
    assert len({frozenset(w) for w in seen if w}) == 1  # the worker processes never changed during the run
    assert no_idle_workers() - before == set()


# --------------------------------------------------------------------------------- the adapters as they are
def test_the_real_nonlinear_adapter_runs_through_run_study(mesh):
    pytest.importorskip("fea.nonlinear.study")
    linear = run_study(mesh, minimal("static"), MATERIALS, confidence=False)
    result = run_study(mesh, minimal("nonlinear_static"), MATERIALS, confidence=False)
    assert result.provenance.backend.startswith("inhouse") and result.study["type"] == "nonlinear_static"
    assert "backend 'auto' chose 'inhouse' for a nonlinear_static study" in result.provenance.notes
    tip, reference = result.steps[-1].node_fields["displacement"], linear.step(0).node_fields["displacement"]
    assert np.abs(tip - reference).max() < 1e-3 * np.abs(reference).max()  # a small load: the linear answer


@pytest.mark.gpu
def test_the_real_explicit_adapter_runs_through_run_study(mesh):
    pytest.importorskip("fea.explicit.study")
    for kind in ("dynamic", "quasi_static"):
        result = run_study(mesh, explicit(kind), MATERIALS, confidence=False)
        assert result.provenance.backend.startswith("inhouse") and result.study["type"] == kind
        assert f"backend 'auto' chose 'inhouse' for a {kind} study" in result.provenance.notes
        assert len(result.steps) > 1 and "displacement" in result.steps[-1].node_fields


def test_the_real_explicit_adapter_says_why_not(mesh):
    """What the explicit engine cannot run reaches the caller in the engine's own words.

    The refusal used here is one that holds whatever contact the engine learns: a bonded pair whose two sides
    share no nodes needs a tie between separate meshes, which the engine does not have. The study alone cannot
    tell (the answer needs the mesh), so the cell is "yes" without one.
    """
    pytest.importorskip("fea.explicit.study")
    study = explicit("dynamic", contacts=[contact("bonded", "x0", "x1")])
    assert supported(study)["dynamic"]["inhouse"].status == "yes"
    cell = supported(study, mesh, MATERIALS)["dynamic"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "explicit_study_not_supported")
    assert "no tie between separate meshes" in cell.reason
    error = refused(mesh, study, backend="inhouse")
    assert error.code == "explicit_study_not_supported" and "no tie between separate meshes" in error.message
    # a study-only refusal: the explicit engine has one integration rule. (It used to be a temperature change, which the
    # engine takes now: it strains the bodies by their expansion.)
    heated = explicit("dynamic", loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=10.0)])
    assert supported(heated)["dynamic"]["inhouse"].status == "yes"
    full = explicit("dynamic", solver=SolverOptions(integration="full"))
    cell = supported(full)["dynamic"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "explicit_study_not_supported") and "the explicit engine has one rule" in cell.reason
    implicit = supported(minimal("dynamic"), mesh, MATERIALS)["dynamic"]["inhouse"]
    assert (implicit.status, implicit.code) == ("no", "implicit_scheme_not_supported")


# --------------------------------------------------------------------------------- the confidence card join
def test_card_missing_is_a_note(monkeypatch, mesh):
    Stand(monkeypatch)
    result = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse")
    note = result.checks[-1]
    assert (note.name, note.status, note.kind) == ("confidence_card", "info", "note")
    assert "fea.studies.evidence.card_for_result" in note.message and result.confidence is None
    quiet = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse", confidence=False)
    assert all(c.name != "confidence_card" for c in quiet.checks)


def test_card_is_built_through_the_join(monkeypatch, mesh):
    calls = []
    card = ConfidenceCard(status="pass", fidelity="standard")

    def card_for_result(*args):
        calls.append(args)
        return card

    Stand(monkeypatch, card=card_for_result)
    study = minimal("static")
    result = run_study(mesh, study, MATERIALS, backend="inhouse")
    assert result.confidence is card and "confidence" in result.provenance.timings
    assert calls[0][0] is mesh and calls[0][1] is study and calls[0][2] is MATERIALS and calls[0][3] is result
    assert all(c.name != "confidence_card" for c in result.checks)
    # also on a result that another piece built
    assert run_study(mesh, study, MATERIALS, backend="ccx").confidence is card
    run_study(mesh, study, MATERIALS, backend="inhouse", confidence=False)
    assert len(calls) == 2


def test_card_gets_what_the_caller_has(monkeypatch, mesh):
    """Geometry model, stored mesh report and mesh quality go to the card builder under their own names."""
    seen = []

    def card_for_result(*args, **kw):
        seen.append(kw)
        return ConfidenceCard(status="pass", fidelity="standard")

    Stand(monkeypatch, card=card_for_result)
    report = {"usable": "ask_owner"}
    off = minimal("static", solver=SolverOptions(extra={"error_estimate": False}))
    run_study(mesh, off, MATERIALS, backend="inhouse")
    run_study(mesh, off, MATERIALS, backend="inhouse", geometry="the geometry model")
    run_study(mesh, minimal("static"), MATERIALS, backend="ccx", mesh_report=report, quality="a quality report")
    assert seen == [{}, {"geometry": "the geometry model"}, {"mesh_report": report, "quality": "a quality report"}]


def test_card_gets_the_error_estimate_of_the_run(monkeypatch, mesh):
    """The stress error estimate is made once: the run hands its own to a card builder that takes ``estimate``."""
    seen = []

    def card_for_result(*args, estimate=None):
        seen.append(estimate)
        return ConfidenceCard(status="pass", fidelity="standard")

    Stand(monkeypatch, card=card_for_result)
    for kind in ("static", "thermal_stress", "modal"):
        result = run_study(mesh, minimal(kind), MATERIALS, backend="inhouse")
        if kind == "modal":
            assert seen[-1] is None  # no stress, no estimate
            continue
        estimate = seen[-1]
        assert float(estimate.relative_error) == result.summary["stress_error_relative"]
        assert np.array_equal(estimate.stress_error, result.step(0).elem_fields["stress_error"])
    run_study(mesh, minimal("static", solver=SolverOptions(extra={"error_estimate": False})), MATERIALS, backend="inhouse")
    assert seen[-1] is None  # switched off: the card is not handed one, and makes none (see test_card_settings.py)


def test_mesh_verdict_reaches_the_real_card(mesh):
    """With the stored mesh report the card carries the mesh verdict; without it the card says it had none."""
    pytest.importorskip("fea.studies.evidence")
    plain = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse")
    refused = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse", mesh_report={"usable": "no"})
    assert isinstance(refused.confidence, ConfidenceCard) and isinstance(plain.confidence, ConfidenceCard)
    assert refused.confidence.model_dump(mode="json") != plain.confidence.model_dump(mode="json")


@pytest.mark.parametrize("kind", INHOUSE_LINEAR)
def test_the_real_card_is_built_on_every_in_house_result(mesh, kind):
    pytest.importorskip("fea.studies.evidence")
    result = run_study(mesh, minimal(kind), MATERIALS, backend="inhouse")
    card = result.confidence
    assert isinstance(card, ConfidenceCard) and card.status in ("pass", "warn", "fail") and card.checks
    assert all(c.name != "confidence_card" for c in result.checks)
    run_level = {c.name for c in result.checks}
    assert run_level <= {c.name for c in card.checks}  # every run-level check is on the card
    assert result.provenance.timings["confidence"] >= 0.0


def test_failing_card_does_not_lose_the_result(monkeypatch, mesh):
    def card_for_result(*args):
        raise ValueError("no evidence")

    Stand(monkeypatch, card=card_for_result)
    result = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse")
    note = result.checks[-1]
    assert (note.name, note.status, note.kind) == ("confidence_card", "warn", "note") and "no evidence" in note.message
    assert result.confidence is None and result.steps


# --------------------------------------------------------------------------------- provenance
def test_provenance_is_filled(mesh):
    result = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse", confidence=False)
    p = result.provenance
    assert (p.backend, p.linear_solver, p.precision, p.device) == ("inhouse-cpu", "superlu", "fp64", "cpu")
    assert (p.assembly_device, p.solve_device, p.fallback_from) == ("cpu", "cpu", None)
    assert (p.n_nodes, p.n_elements, p.n_dof) == (mesh.n_nodes, mesh.n_tets, mesh.n_dof)
    assert p.integration == "standard"
    assert p.integration_points == {"stiffness": 4, "geometric": 4, "mass": 15, "conductivity": 4, "capacity": 15}
    assert set(p.timings) == {"assemble", "constrain", "solve", "recover", "total"}
    assert all(v >= 0.0 for v in p.timings.values()) and p.timings["total"] >= p.timings["solve"]
    assert p.residual is not None and p.residual < 1e-8 and p.backward_error < 1e-12
    assert p.threads >= 1 and p.iterations is not None
    assert {"fea", "python", "numpy", "scipy"} <= set(p.versions)
    assert p.started < p.finished and p.study_type == "static"
    assert p.options == {"gpu_assembly_min_elements": 100_000, "small_system_dofs": 6_000, "gpu_solve_min_dofs": 50_000,
                         "error_estimate": True}
    assert p.linear_systems[0]["n"] == result.summary["n_free"] and p.linear_systems[0]["accepted_by"]
    assert result.summary["backend"] == "inhouse-cpu" and result.assumptions


def test_named_solver_and_bad_options(mesh):
    named = run_study(mesh, minimal("static", solver=SolverOptions(linear_solver="pcg_amg", device="cpu")), MATERIALS,
                      backend="inhouse", confidence=False)
    assert named.provenance.linear_solver == "pcg_amg" and named.provenance.iterations > 0
    assert {c.name: c.status for c in named.checks}["solver_residual"] == "pass"
    with pytest.raises(InputError) as caught:
        run_study(mesh, minimal("static", solver=SolverOptions(extra={"small_system_dofs": -1})), MATERIALS, backend="inhouse")
    assert caught.value.code == "bad_option"


def test_card_module_that_does_not_import_keeps_the_result(mesh, monkeypatch):
    """A card builder with a broken import of its own is a failing card: the finished run is returned with a note."""
    import fea.studies.run as runner

    real = runner._join

    def join(key):
        if key == "card":
            raise ImportError("cannot import name 'missing_piece' from 'fea.studies.errorband'")
        return real(key)

    monkeypatch.setattr(runner, "_join", join)
    result = run_study(mesh, minimal("static"), MATERIALS, backend="inhouse")
    check = {c.name: c for c in result.checks}["confidence_card"]
    assert result.confidence is None and check.status == "warn" and "missing_piece" in check.message
    assert result.steps and "confidence" in result.provenance.timings


# --------------------------------------------------------------------------------- a run that stops early
def test_run_that_stops_at_a_limit_load_keeps_its_partial_result_with_a_card():
    """A perfectly plastic bar pulled 20 % above its yield load has no equilibrium beyond load factor 1 / 1.2.

    The nonlinear adapter raises ``ConvergenceError`` with ``partial``; ``run_study`` re-raises the same error
    with the partial result finished: a failed ``run_completed`` check that names the load factor, and the card.
    """
    pytest.importorskip("fea.nonlinear.study")
    from fea.core.materials import Material
    from fea.core.study import Frictionless, NonlinearOptions

    sy = 250.0e6
    epp = Material(name="epp", youngs_modulus=200.0e9, poisson_ratio=0.3, density=7800.0, yield_strength=sy)
    bar = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    study = StudySpec(
        name="bar", type="nonlinear_static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=epp)],
        supports=[Frictionless(faces=faces(k)) for k in ("x0", "y0", "z0")],
        loads=[ForceLoad(faces=faces("x1"), vector=(1.2 * sy, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=True, initial_increment=0.25, min_increment=1e-4))
    with pytest.raises(ConvergenceError) as caught:
        run_study(bar, study, {1: epp})
    error = caught.value
    last = error.details["last_load_factor"]
    assert error.code == "not_converged" and 1.0 / 1.2 - 2e-3 < last <= 1.0 / 1.2 + 1e-12
    partial = error.partial
    assert isinstance(partial, ResultSet) and partial.steps and partial.summary["completed"] is False
    stopped = {c.name: c for c in partial.checks}["run_completed"]
    assert stopped.status == "fail" and stopped.value == pytest.approx(last) and stopped.limit == 1.0
    assert f"stopped at load factor {last:.6g} of 1" in stopped.message and "did not converge" in stopped.message
    assert stopped.details == {"code": "not_converged", "steps_kept": len(partial.steps)}
    assert isinstance(partial.confidence, ConfidenceCard) and partial.confidence.status == "fail"
    assert [c.message for c in partial.confidence.checks if c.name == "run_completed"] == [stopped.message]
    assert "backend 'auto' chose 'inhouse' for a nonlinear_static study" in partial.provenance.notes
    json.dumps(partial.summary, allow_nan=False)


@pytest.mark.gpu
def test_explicit_run_that_stops_early_keeps_its_partial_result_with_a_card(mesh):
    """The same handling with the real explicit engine: an energy limit no run can meet stops it at its first check.

    The adapter writes the ``run_completed`` check itself (with the time reached); the runner adds the card and
    raises the adapter's own error.
    """
    pytest.importorskip("fea.explicit.study")
    study = minimal("dynamic", transient=TransientOptions(duration=2.0e-4, scheme="explicit", output_interval=2.0e-5),
                    solver=SolverOptions(extra={"explicit_energy_balance_limit": 1.0e-12}))
    with pytest.raises(SolverError) as caught:
        run_study(mesh, study, MATERIALS)
    error, partial = caught.value, caught.value.partial
    assert error.code == "energy_balance" and isinstance(partial, ResultSet) and partial.steps
    stopped = [c for c in partial.checks if c.name == "run_completed"]
    assert len(stopped) == 1 and stopped[0].status == "fail"
    assert stopped[0].value == error.details["time_reached"] < stopped[0].limit == 2.0e-4 and "stopped at" in stopped[0].message
    assert isinstance(partial.confidence, ConfidenceCard) and partial.confidence.status == "fail"
    assert [c.message for c in partial.confidence.checks if c.name == "run_completed"] == [stopped[0].message]
    assert "backend 'auto' chose 'inhouse' for a dynamic study" in partial.provenance.notes


def test_partial_result_of_any_adapter_is_finished_and_the_error_stays(monkeypatch, mesh):
    """The explicit adapter writes its own ``run_completed`` check: it is not doubled. A card that fails, or an
    error without a partial result, changes nothing about the error the caller sees."""
    cards = []

    def card(mesh, study, materials, result, **more):
        cards.append(result)
        if result.provenance.backend == "breaks-the-card":
            raise RuntimeError("the card builder broke")
        return ConfidenceCard(status="warn", fidelity="standard")

    def stopping(backend: str, checks: list[Check], error=SolverError):
        def runner(mesh, study, materials, **kw):
            exc = error("the time step collapsed", code="unstable", details={"time_reached": 2.5e-4})
            exc.partial = ResultSet(study=study.model_dump(mode="json"), steps=[], checks=list(checks),
                                    provenance=Provenance(backend=backend), summary={"target": 1.0e-3})
            raise exc
        return runner

    own = Check(name="run_completed", status="fail", message="The run stopped at 0.00025 s of 0.001 s: unstable.")
    Stand(monkeypatch, card=card, explicit=stopping("stand-in-explicit", [own]))
    with pytest.raises(SolverError) as caught:
        run_study(mesh, explicit("dynamic"), MATERIALS)
    partial = caught.value.partial
    assert caught.value.code == "unstable" and [c.name for c in partial.checks] == ["run_completed"]
    assert partial.checks[0] is not None and partial.checks[0].message == own.message  # the adapter's own, once
    assert partial.confidence is not None and cards == [partial]
    assert "backend 'auto' chose 'inhouse' for a dynamic study" in partial.provenance.notes

    Stand(monkeypatch, card=card, explicit=stopping("stand-in-explicit", []))  # no check of its own: one is written
    with pytest.raises(SolverError) as caught:
        run_study(mesh, explicit("dynamic"), MATERIALS)
    written = caught.value.partial.checks[0]
    assert (written.name, written.status, written.value, written.limit, written.unit) == ("run_completed", "fail", 2.5e-4, 1.0e-3, "s")
    assert "stopped at time 0.00025 of 0.001: the time step collapsed" in written.message

    Stand(monkeypatch, card=card, explicit=stopping("stand-in-explicit", []))
    with pytest.raises(SolverError) as caught:  # confidence=False: no card on the partial result either
        run_study(mesh, explicit("dynamic"), MATERIALS, confidence=False)
    assert caught.value.partial.confidence is None and caught.value.partial.checks[0].name == "run_completed"

    Stand(monkeypatch, card=card, explicit=stopping("breaks-the-card", []))
    with pytest.raises(SolverError) as caught:
        run_study(mesh, explicit("dynamic"), MATERIALS)
    names = [c.name for c in caught.value.partial.checks]
    assert caught.value.code == "unstable" and names == ["run_completed", "confidence_card"]

    def plain(mesh, study, materials, **kw):
        raise SolverError("nothing was reached", code="singular_system")

    Stand(monkeypatch, card=card, explicit=plain)
    with pytest.raises(SolverError) as caught:
        run_study(mesh, explicit("dynamic"), MATERIALS)
    assert caught.value.code == "singular_system" and getattr(caught.value, "partial", None) is None

    Stand(monkeypatch, card=card, explicit=stopping("stand-in-explicit", [], error=JobCancelled))
    count = len(cards)
    with pytest.raises(JobCancelled) as caught:  # a cancelled run: the partial result is passed on as it is
        run_study(mesh, explicit("dynamic"), MATERIALS)
    assert caught.value.partial.checks == [] and caught.value.partial.confidence is None and len(cards) == count
