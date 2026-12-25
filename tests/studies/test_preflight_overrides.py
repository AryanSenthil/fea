"""A run past a failing check is offered only where it can work: each case here is checked and then run past the check.

``PreflightCheck.final`` says that no override is offered. The engine is the judge: it must refuse the run exactly when
the check is final.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fea.core.config import settings
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material, get_material
from fea.core.study import (
    Amplitude,
    BucklingOptions,
    Contact,
    Convection,
    CoolingEnvironment,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    LocalSize,
    MaterialAssignment,
    MeshRecipe,
    ModalOptions,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.preflight import check_study
from fea.studies.run import run_study

MESH = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))  # face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
JOINED = dataclasses.replace(MESH, tet_body=np.where(MESH.nodes[MESH.tets[:, :4]].mean(axis=1)[:, 0] > 0.1, 2, 1).astype(np.int32))
STEEL = get_material("steel")
NO_EXPANSION, NO_CONDUCTIVITY, NO_HEAT = (STEEL.model_copy(update={name: None}) for name in ("thermal_expansion", "conductivity", "specific_heat"))
OWN, CCX = "inhouse", "ccx"


def F(*ids):
    return FacesById(ids=list(ids))


BODY = BodiesById(ids=[1])
FIXED, TIP = Fixed(faces=F(1)), ForceLoad(faces=F(2), vector=(0, 0, -100.0))
HEAT, AIR = HeatFlow(faces=F(2), power=5.0), Convection(faces=F(3), coefficient=10.0, ambient_temperature=298.15)
SINK = FixedTemperature(faces=F(1), temperature=300.0)
WARM = dict(supports=[], loads=[], thermal=[HEAT, AIR])
IN_TIME = dict(thermal_options=ThermalOptions(transient=True), transient=TransientOptions(duration=10.0))


def study(type_: str = "static", solver: dict | None = None, **kw) -> StudySpec:
    base = dict(name="s", type=type_, materials=[MaterialAssignment(bodies=BODY, material="steel")], supports=[FIXED], loads=[TIP])
    if type_ == "thermal":
        base |= WARM
    return StudySpec(**{**base, "solver": SolverOptions(**{"device": "cpu", **(solver or {})}), **kw})


def event(scheme: str = "explicit", type_: str = "dynamic", solver: dict | None = None, **kw) -> StudySpec:
    time = {"duration": 2e-5 if scheme == "explicit" else 1.0, "scheme": scheme, **kw.pop("transient", {})}
    return study(type_, solver, transient=TransientOptions(**time), **kw)


def slow(solver: dict | None = None, **kw) -> StudySpec:
    return event("implicit", "quasi_static", solver, **kw)


def warm(**kw) -> StudySpec:
    return study("thermal", **kw)


def made_of(material: Material) -> list[MaterialAssignment]:
    return [MaterialAssignment(bodies=BODY, material=material)]


def steps(**kw) -> NonlinearOptions:
    return NonlinearOptions(**kw)


#: name of the failing check, the study, and the engines that refuse a run past it / that give a result
CASES = [
    # what no engine can do without
    ("support_empty", study(supports=[FIXED, Displacement(faces=F(3))]), (OWN, CCX), ()),
    ("support_conflict", study(supports=[FIXED, Displacement(faces=F(1), ux=1e-5)]), (OWN, CCX), ()),
    ("thermal_level_fixed", warm(thermal=[HEAT]), (OWN, CCX), ()),
    ("thermal_source_present", study("thermal_stress", loads=[]), (OWN, CCX), ()),
    ("thermal_source_present", study("thermal_stress", loads=[TemperatureChange(bodies=BODY, delta=30.0)]), (OWN, CCX), ()),
    ("time_options_present", warm(thermal_options=ThermalOptions(transient=True)), (OWN, CCX), ()),
    ("backend_support", study("nonlinear_static", loads=[TIP.model_copy(update={"amplitude": "up"})], amplitudes=[Amplitude(name="up", points=[(0, 0), (1, 1)])]), (OWN, CCX), ()),
    ("material_property_missing", study(loads=[TemperatureChange(bodies=BODY, delta=20.0)], materials=made_of(NO_EXPANSION)), (OWN, CCX), ()),
    ("material_property_missing", study("nonlinear_static", loads=[TemperatureChange(bodies=BODY, delta=20.0)], materials=made_of(NO_EXPANSION)), (OWN, CCX), ()),
    ("material_property_missing", study("thermal_stress", loads=[], thermal=[SINK, AIR], materials=made_of(NO_EXPANSION)), (OWN, CCX), ()),
    ("material_property_missing", warm(materials=made_of(NO_CONDUCTIVITY)), (OWN, CCX), ()),
    ("material_property_missing", warm(**IN_TIME, materials=made_of(NO_HEAT)), (OWN, CCX), ()),
    # a wrong selection: refused where the item is read, and by CalculiX everywhere
    ("unknown_face", study(loads=[TIP, ForceLoad(faces=F(99), vector=(0, 0, 1.0))]), (OWN, CCX), ()),
    ("unknown_face", study(supports=[FIXED, Fixed(faces=F(99))]), (OWN, CCX), ()),
    ("unknown_face", study("modal", loads=[ForceLoad(faces=F(99), vector=(0, 0, 1.0))]), (CCX,), (OWN,)),
    ("unknown_face", study(mesh=MeshRecipe(refinements=[LocalSize(faces=F(99), size=0.001)])), (), (OWN, CCX)),
    ("empty_selection", study(loads=[TIP, ForceLoad(faces=F(), vector=(0, 0, 1.0))]), (OWN, CCX), ()),
    ("unknown_body", study(loads=[TemperatureChange(bodies=BodiesById(ids=[7]), delta=5.0)]), (OWN, CCX), ()),
    # an answer comes, a poor one or a zero one
    ("loads_present", study(loads=[]), (), (OWN, CCX)),
    ("temperature_plausible", warm(thermal=[HEAT, AIR.model_copy(update={"ambient_temperature": 25.0})]), (), (OWN, CCX)),
    ("temperature_change_range", study(loads=[TemperatureChange(bodies=BODY, delta=-400.0)]), (), (OWN, CCX)),
    ("reference_load_present", study("buckling", loads=[]), (OWN, CCX), ()),
    ("reference_load_present", study("buckling", loads=[], supports=[FIXED, Displacement(faces=F(2), ux=-1e-5)]), (), (OWN, CCX)),
    ("thermal_conditions_present", warm(thermal=[]), (OWN, CCX), ()),
    ("thermal_conditions_present", warm(thermal=[], **IN_TIME), (), (OWN, CCX)),
    ("modal_range", study("modal", loads=[], modal=ModalOptions(min_frequency=-5.0)), (), (OWN, CCX)),
    ("mode_count", study("modal", loads=[], modal=ModalOptions(n_modes=9000)), (OWN,), (CCX,)),
    ("mode_count", study("buckling", buckling=BucklingOptions(n_modes=9000)), (OWN,), ()),
    # increments
    ("increment_options", study("nonlinear_static", nonlinear=steps(initial_increment=0.0)), (OWN, CCX), ()),
    ("increment_options", study("nonlinear_static", nonlinear=steps(initial_increment=0.5, max_increment=0.1)), (CCX,), (OWN,)),
    ("increment_options", study("nonlinear_static", nonlinear=steps(max_increment=2.0)), (), (OWN, CCX)),
    ("increment_options", study("nonlinear_static", nonlinear=steps(max_increments=0)), (OWN, CCX), ()),
    ("increment_options", study("nonlinear_static", nonlinear=steps(max_increments=2)), (OWN,), (CCX,)),
    ("increment_options", event(nonlinear=steps(initial_increment=0.0)), (), (OWN,)),
    ("increment_options", event(nonlinear=steps(max_increments=0)), (), (OWN,)),
    ("increment_options", slow(nonlinear=steps(initial_increment=0.0)), (CCX,), ()),
    ("increment_options", slow(nonlinear=steps(initial_increment=0.0), transient={"initial_increment": 0.1}), (), (CCX,)),
    # time
    ("transient_options", slow(transient={"duration": 0.0}), (CCX,), ()),
    ("transient_options", slow(transient={"initial_increment": 50.0}), (CCX,), ()),
    ("transient_options", event(transient={"output_interval": 0.0}), (OWN,), ()),
    ("transient_options", event(transient={"initial_increment": -1.0}), (), (OWN,)),
    ("transient_options", event(transient={"rayleigh_alpha": -1.0}), (OWN,), ()),
    ("transient_options", event(transient={"rayleigh_beta": 1e-9}), (CCX,), ()),  # the in-house explicit engine takes it
    ("transient_options", event(type_="quasi_static", transient={"rayleigh_beta": 1e-9}), (CCX,), ()),
    ("transient_options", warm(**{**IN_TIME, "transient": TransientOptions(duration=0.0)}), (OWN, CCX), ()),
    ("transient_options", warm(**{**IN_TIME, "transient": TransientOptions(duration=10.0, initial_increment=50.0)}), (), (OWN, CCX)),
    ("transient_options", warm(**{**IN_TIME, "transient": TransientOptions(duration=10.0, output_interval=0.0)}), (), (OWN, CCX)),
    ("transient_options", warm(**{**IN_TIME, "transient": TransientOptions(duration=10.0, scheme="explicit")}), (OWN, CCX), ()),
    # the equation solver
    ("solver_options", study(solver={"tolerance": 0.0}), (OWN,), (CCX,)),
    ("solver_options", study("nonlinear_static", {"tolerance": 0.0}), (), (OWN, CCX)),
    ("solver_options", event(solver={"tolerance": 0.0}), (), (OWN,)),
    ("solver_options", study(solver={"threads": 0}), (OWN, CCX), ()),
    ("solver_options", study("nonlinear_static", {"threads": 0}), (CCX,), (OWN,)),
    ("solver_options", study(solver={"threads": 5000}), (), (OWN, CCX)),
    ("solver_options", study(solver={"linear_solver": "pardiso"}), (OWN,), (CCX,)),
    ("solver_options", study("nonlinear_static", {"linear_solver": "cudss"}), (OWN,), ("auto",)),
    ("solver_options", study("nonlinear_static", {"extra": {"nl_typo": 1}}), (OWN,), ("auto",)),
    # contacts
    ("contact_same_body", study("nonlinear_static", contacts=[Contact(faces_a=F(3), faces_b=F(4))]), (OWN, CCX), ()),
    ("contact_same_body", event(contacts=[Contact(kind="frictionless", faces_a=F(3), faces_b=F(4))]), (), (OWN,)),
    ("contact_overlap", event(contacts=[Contact(kind="frictionless", faces_a=F(3), faces_b=F(3))]), (OWN,), ()),
]


def _cases() -> list:
    out = []
    for name, spec, refuse, work in CASES:
        for backend, final in [*((b, True) for b in refuse), *((b, False) for b in work)]:
            marks = [pytest.mark.ccx] if backend != OWN else []
            out.append(pytest.param(name, spec, backend, final, marks=marks, id=f"{name}-{spec.type.value}-{backend}-{'refused' if final else 'runs'}"))
    return out


#: The studies above without their fault: they run, so what stops a run above is the fault.
SOUND = [*((spec, b) for spec in (study(), study("nonlinear_static"), study("modal", loads=[]), study("buckling"), warm(), warm(**IN_TIME)) for b in (OWN, CCX)),
         *((study("thermal_stress", loads=[], thermal=[SINK, AIR]), b) for b in (OWN, CCX)), (event(), OWN), (event(type_="quasi_static"), OWN), (slow(), CCX),
         (event(transient={"rayleigh_beta": 1e-9}), OWN), (event(type_="quasi_static", transient={"rayleigh_beta": 1e-9}), OWN)]


@pytest.mark.parametrize(("spec", "backend"), [
    pytest.param(spec, b, marks=[pytest.mark.ccx] if b == CCX else [], id=f"{spec.type.value}-{b}-{i}") for i, (spec, b) in enumerate(SOUND)])
def test_the_studies_run_without_their_fault(spec, backend):
    if backend == CCX and not settings().ccx_multisolver.is_file():
        pytest.skip("CalculiX is not installed")
    spec = spec.model_copy(update={"solver": spec.solver.model_copy(update={"backend": backend})})
    assert not [c for c in check_study(spec, mesh=MESH, materials={1: STEEL}) if c.status == "fail"]
    assert run_study(MESH, spec, {1: STEEL}, backend=backend).steps


@pytest.mark.parametrize(("name", "spec", "backend", "final"), _cases())
def test_no_override_exactly_where_the_engine_refuses(name, spec, backend, final):
    if backend != OWN and not settings().ccx_multisolver.is_file():
        pytest.skip("CalculiX is not installed")
    spec = spec.model_copy(update={"solver": spec.solver.model_copy(update={"backend": backend})})
    given = spec.materials[0].material
    table = {1: given if isinstance(given, Material) else STEEL}
    failed = [c for c in check_study(spec, mesh=MESH, materials=table) if c.status == "fail"]
    assert name in {c.name for c in failed}
    assert any(c.final for c in failed) is final, failed
    assert not [c for c in failed if "silently" in c.message]  # no engine drops any of this without a word
    try:
        steps_done = len(run_study(MESH, spec, table, backend=backend).steps)
    except Exception as exc:  # whatever stops the engine is a refusal
        assert final, exc
    else:
        assert steps_done and not final


def test_no_override_where_the_run_would_answer_nothing():
    """A frequency range that holds no mode: the in-house solver returns no modes at all, CalculiX stops."""
    for options in (ModalOptions(max_frequency=0.0), ModalOptions(min_frequency=500.0, max_frequency=100.0)):
        c, = [c for c in check_study(study("modal", loads=[], modal=options), mesh=MESH) if c.name == "modal_range"]
        assert c.status == "fail" and c.final


def test_a_bond_of_a_body_with_itself_stops_only_the_engines_that_refuse_it():
    """In-house, a bond needs shared nodes and is then no work: a face bonded to itself runs in the linear solver."""
    self_bond = study(contacts=[Contact(faces_a=F(3), faces_b=F(3))])
    assert len(run_study(MESH, self_bond, {1: STEEL}, backend=OWN).steps) == 1
    for backend, final in ((OWN, False), (CCX, True)):
        spec = self_bond.model_copy(update={"solver": SolverOptions(backend=backend)})
        assert {c.final for c in check_study(spec, mesh=MESH) if c.status == "fail" and c.name.startswith("contact_")} == {final}


def test_cooling_checks_that_stop_every_run():
    room = CoolingEnvironment(air_temperature="25 degC", emissivity=0.8)
    cooled = dict(type_="electronics_cooling", supports=[], loads=[], thermal=[HEAT])
    for name, spec in {
        "cooling_environment_present": study(**cooled),
        "cooling_steady_only": study(**cooled, environment=room, **IN_TIME),
        "cooling_backend": study(**cooled, environment=room, solver={"backend": CCX}),
        "cooling_contacts": study(**cooled, environment=room, contacts=[Contact(kind="frictionless", faces_a=F(1), faces_b=F(2))]),
        "cooled_faces_present": study(**{**cooled, "thermal": [HeatFlow(faces=F(1, 2, 3, 4, 5, 6), power=5.0)]}, environment=room),
    }.items():
        c = next(c for c in check_study(spec, mesh=MESH) if c.name == name)
        assert c.status == "fail" and c.final, name


def test_a_warning_is_never_final():
    spec = study(solver={"tolerance": 1e-6, "device": "gpu", "extra": {"ccx_max_cutbacks": 9}})
    checks = check_study(spec, mesh=JOINED)
    assert [c for c in checks if c.status == "warn"] and not [c for c in checks if c.final and c.status != "fail"]
