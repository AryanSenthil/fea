"""A solver setting is used, or refused, or named: nothing the owner sets may be dropped without a word before a run."""

from __future__ import annotations

import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.study import (
    BucklingOptions,
    Contact,
    Convection,
    CoolingEnvironment,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    HeatFlow,
    MaterialAssignment,
    ModalOptions,
    NonlinearOptions,
    Radiation,
    RigidWall,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies import extras, preflight
from fea.studies.preflight import PreflightLimits, blocking, check_study

BAR = (0.2, 0.02, 0.02)  # box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
MESH = box_mesh(BAR, (10, 2, 2))
MIDDLE = box_mesh(BAR, (30, 4, 4))  # about 15,000 unknowns: more than SuperLU gets, fewer than the linear solver sends to the GPU
BIG = box_mesh(BAR, (40, 8, 8))  # about 70,000 unknowns: the linear solve goes to the GPU


def F(*ids):
    return FacesById(ids=list(ids))


def bar(type_="static", solver=None, **kw) -> StudySpec:
    base = dict(name="bar", type=type_, materials=[MaterialAssignment(material="steel")], supports=[Fixed(faces=F(1))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))], solver=SolverOptions(**(solver or {})))
    base.update(kw)
    return StudySpec(**base)


def event(scheme="explicit", type_="dynamic", solver=None, **kw) -> StudySpec:
    return bar(type_, solver, transient=TransientOptions(duration=1e-4, scheme=scheme, **kw.pop("transient", {})), **kw)


def heated(solver=None) -> StudySpec:
    return bar("thermal", solver, supports=[], loads=[], thermal=[FixedTemperature(faces=F(1), temperature="100 degC"),
                                                                  Convection(faces=F(2), coefficient=20.0, ambient_temperature="20 degC")])


def findings(study, name="setting_not_used", mesh=MESH, **kw):
    return [c for c in check_study(study, mesh=mesh, **kw) if c.name == name and c.status != "pass"]


def said(study, mesh=MESH):
    return {c.subject: c.message for c in findings(study, mesh=mesh)}


# ------------------------------------------------------------------------------------------- keys of solver.extra
def test_the_tables_hold_every_option_of_every_engine_with_its_default():
    from fea.ccx.contact import ContactOptions
    from fea.ccx.steps_nonlinear import NonlinearControls
    from fea.cooling.study import EXTRA_DEFAULTS as cooling
    from fea.studies.inhouse import EXTRA_DEFAULTS as inhouse

    tables, known = extras.option_tables(), preflight.known_solver_extra()
    assert {key: default for key, (default, _) in tables["linear"].items()} == dict(inhouse)
    assert set(cooling) <= known and {"film_band", "film_tolerance", "film_max_iterations", "film_relaxation", "critical_reynolds"} <= known
    assert {f"ccx_{name}" for name in NonlinearControls.__dataclass_fields__} | {f"ccx_contact_{name}" for name in ContactOptions.__dataclass_fields__} <= known
    assert all(meaning.endswith(".") and len(meaning) < 260 for table in tables.values() for _, meaning in table.values())


@pytest.mark.parametrize("key", ["film_band", "film_tolerance", "film_max_iterations", "film_relaxation"])
def test_a_cooling_option_is_known_in_a_cooling_study(key):
    value = {"film_band": False, "film_max_iterations": 20}.get(key, 0.5)
    study = StudySpec(name="sink", type="electronics_cooling", materials=[MaterialAssignment(material="steel")],
                      environment=CoolingEnvironment(air_temperature="25 degC"), solver=SolverOptions(extra={key: value}))
    assert not findings(study, "solver_options") and not findings(study)
    assert "in-house cooling solver" in said(bar(solver={"extra": {key: value}}))[f"solver.extra.{key}"]  # and named where it does nothing


@pytest.mark.parametrize(("study", "key", "engine"), [
    (event("implicit", solver={"extra": {"explicit_dt_safety": 0.5}}), "explicit_dt_safety", "CalculiX"),
    (bar(solver={"extra": {"ccx_hht_alpha": -0.1}}), "ccx_hht_alpha", "the in-house linear solver"),
    (bar("nonlinear_static", {"extra": {"ccx_max_cutbacks": 9}}), "ccx_max_cutbacks", "the in-house nonlinear solver"),
    (bar("nonlinear_static", {"backend": "ccx", "extra": {"nl_growth_factor": 1.2}}), "nl_growth_factor", "CalculiX"),
    (event(solver={"extra": {"nl_growth_factor": 1.2}}), "nl_growth_factor", "the in-house explicit solver"),
    (event(solver={"backend": "ccx", "extra": {"explicit_dt_safety": 0.5}}), "explicit_dt_safety", "CalculiX"),
])
def test_a_key_of_another_engine_is_named_with_the_engine_that_runs(study, key, engine):
    c = next(c for c in findings(study) if c.subject == f"solver.extra.{key}")
    assert c.status == "warn" and f"solver.extra.{key} = " in c.message and "not used" in c.message and engine in c.message
    assert f"'{key}': null" in c.hint  # how to take it out


def test_a_key_that_sends_the_run_to_another_solver_says_so():
    """An arc length option without arc length is refused in-house, and with backend 'auto' CalculiX ran the study in its place."""
    c, = findings(bar("nonlinear_static", {"extra": {"nl_arc_stop_displacement": 0.1}}))
    assert "runs on CalculiX" in c.message and "passed over" in c.message and "set nonlinear.arc_length to true" in c.message


def test_a_key_the_engine_reads_is_not_named():
    for study in (event(solver={"extra": {"explicit_dt_safety": 0.5}}), bar(solver={"extra": {"small_system_dofs": 0}}),
                  bar("nonlinear_static", {"extra": {"nl_growth_factor": 1.2}}), bar("buckling", {"backend": "ccx", "extra": {"ccx_buckle_accuracy": 1e-4}}),
                  bar(solver={"backend": "ccx", "extra": {"ccx_frd_binary": True, "error_estimate": False}})):
        assert not [m for m in said(study).values() if "not used" in m], said(study)


def test_a_key_of_another_study_type_and_an_older_name_are_named():
    c, = findings(bar(solver={"extra": {"buckling_negative_modes": 2}}))
    assert "another kind of study" in c.message
    c, = findings(bar("nonlinear_static", {"backend": "inhouse", "extra": {"ccx_residual_tolerance": 1e-4}}))
    assert "nonlinear.residual_tolerance" in c.hint


@pytest.mark.parametrize("backend", ["auto", "own"])
@pytest.mark.parametrize(("make", "own", "key", "right"), [
    (lambda s: bar("nonlinear_static", s), "inhouse", "nl_growth_facto", "nl_growth_factor"),
    (lambda s: event(solver=s), "inhouse", "explicit_dt_safty", "explicit_dt_safety"),
    (lambda s: event("implicit", solver=s), "ccx", "ccx_hht_alfa", "ccx_hht_alpha"),
])
def test_a_misspelt_key_its_engine_refuses_blocks_the_run(make, own, key, right, backend):
    """With backend 'auto' the in-house engine was passed over for the typo and the run went to CalculiX."""
    c, = findings(make({"backend": own if backend == "own" else "auto", "extra": {key: 0.5}}), "solver_options")
    assert c.status == "fail" and c.subject == f"solver.extra.{key}" and f"did you mean '{right}'?" in c.message and "refuses" in c.message
    passed_over = backend == "auto" and own == "inhouse"
    assert ("would go to CalculiX" in c.message) is passed_over and c.final is not passed_over


# ------------------------------------------------------------------------------------------- fields of solver
@pytest.mark.parametrize(("study", "mesh", "path", "why"), [
    (bar(solver={"tolerance": 1e-6}), MESH, "solver.tolerance", "factors the matrix"),
    (bar(solver={"tolerance": 1e-6, "linear_solver": "mumps"}), BIG, "solver.tolerance", "factors the matrix"),
    (bar(solver={"precision": "emulated"}), MESH, "solver.precision", "double precision"),
    (bar(solver={"device": "gpu"}), MESH, "solver.device", "not used for the solve: the linear solver this study gets runs on the CPU: 1,575 unknowns are few, and solved faster there. Only the matrices"),
    (heated({"device": "gpu"}), MESH, "solver.device", "not used for the solve: the linear solver this study gets runs on the CPU"),
    (heated({"device": "gpu"}), MESH, "solver.device", "Only the matrices are assembled on the GPU"),
    (bar(solver={"device": "gpu", "linear_solver": "superlu"}), BIG, "solver.device", "Only the matrices are assembled on the GPU"),
    (bar(solver={"ccx_build": "conda"}), MESH, "solver.ccx_build", "in-house"),
    (bar("nonlinear_static", {"tolerance": 1e-6}), MESH, "solver.tolerance", "two tolerances of its own"),
    (bar("nonlinear_static", {"precision": "emulated"}), MESH, "solver.precision", "double precision"),
    (bar("nonlinear_static", {"device": "gpu", "linear_solver": "mumps"}), MESH, "solver.device", "is not used: the linear solver 'mumps' runs on the CPU"),
    (bar("nonlinear_static", {"device": "gpu", "linear_solver": "superlu"}), MIDDLE, "solver.device", "Only the elements are worked out on the GPU"),
    (bar("nonlinear_static", {"device": "gpu", "linear_solver": "superlu", "extra": {"nl_element_device": "cpu"}}), MIDDLE, "solver.device", "is not used: the"),
    (bar(solver={"device": "gpu", "linear_solver": "pcg_amg"}), BIG, "solver.device", "not used for the solve: the linear solver 'pcg_amg' runs on the CPU"),
    (bar(solver={"precision": "emulated", "linear_solver": "pcg_amg"}), BIG, "solver.precision", "on the CPU, always in double precision"),
    (event(solver={"precision": "emulated"}), MESH, "solver.precision", "single precision"),
    (event(solver={"threads": 2}), MESH, "solver.threads", "no equation system"),
    (event(nonlinear=NonlinearOptions(initial_increment=0.05)), MESH, "nonlinear.initial_increment", "smallest element"),
    (event(transient={"initial_increment": 1e-6}), MESH, "transient.initial_increment", "smallest element"),
    (bar("buckling", buckling=BucklingOptions(accuracy=1e-4)), MESH, "buckling.accuracy", "1e-10"),
    (bar(solver={"backend": "ccx", "integration": "full"}), MESH, "solver.integration", "own integration rule"),
    (bar(solver={"backend": "ccx", "device": "gpu"}), MESH, "solver.device", "CPU"),
    (bar(solver={"backend": "ccx", "precision": "emulated"}), MESH, "solver.precision", "FP64"),
    (bar(solver={"backend": "ccx", "linear_solver": "cudss"}), MESH, "solver.linear_solver", "own equation solver"),
    (event("implicit", nonlinear=NonlinearOptions(initial_increment=0.05)), MESH, "nonlinear.initial_increment", "transient.initial_increment"),
])
def test_a_setting_that_does_nothing_is_named(study, mesh, path, why):
    c = next((c for c in findings(study, mesh=mesh) if f"{path} = " in c.message), None)
    assert c is not None and c.status == "warn" and "not used" in c.message and why in c.message and c.hint, findings(study, mesh=mesh)


@pytest.mark.parametrize(("study", "mesh"), [
    (bar(solver={"tolerance": 1e-6, "linear_solver": "pcg_amg"}), MESH),
    (bar(solver={"precision": "double"}), BIG),
    (bar(solver={"precision": "double", "device": "cpu"}), BIG),  # double asked, double runs: these three were called 'not used'
    (bar(solver={"precision": "double"}), MIDDLE),
    (bar("nonlinear_static", {"precision": "double"}), MESH),
    (bar(solver={"precision": "double", "linear_solver": "pcg_amg"}), BIG),
    (bar("nonlinear_static", {"precision": "double"}), MIDDLE),
    (bar("nonlinear_static", {"precision": "double", "device": "gpu"}), MESH),
    (bar(solver={"precision": "double", "extra": {"gpu_solve_min_dofs": 9000}}), MIDDLE),
    (bar(solver={"integration": "full"}), MESH),
    (bar(solver={"threads": 1}), MESH),
    (event(solver={"precision": "double"}), MESH),
    (event("implicit", transient={"initial_increment": 1e-6}), MESH),
    (bar("buckling", {"backend": "ccx"}, buckling=BucklingOptions(accuracy=1e-4)), MESH),
    (bar("buckling", buckling=BucklingOptions(accuracy=1e-12)), MESH),
    (bar(), MESH),
])
def test_a_setting_that_acts_is_not_named(study, mesh):
    assert not findings(study, mesh=mesh)


OLD_KEYS = {"ccx_max_iterations": "nonlinear.max_iterations", "nl_arc_length": "nonlinear.arc_length", "ccx_buckle_accuracy": "buckling.accuracy",
            "critical_reynolds": "environment.critical_reynolds", "explicit_initial_velocity": "initial_velocity", "explicit_general_contact": "general_contact"}


@pytest.mark.parametrize("key", OLD_KEYS)
@pytest.mark.parametrize("make", [lambda s: bar(solver=s), lambda s: bar("modal", s, loads=[]), lambda s: bar("buckling", s), lambda s: bar("nonlinear_static", s), heated,
                                  lambda s: event(solver=s), lambda s: event("implicit", solver=s), lambda s: event("implicit", "quasi_static", solver=s)])
def test_the_field_a_hint_names_is_one_the_study_takes(make, key):
    """"Write nonlinear.max_iterations in place of ccx_max_iterations" was said in a static study, which refuses that field."""
    study = make({"extra": {key: 5}})
    named = [c for c in findings(study) if c.subject == f"solver.extra.{key}"]
    for c in named:
        assert f"'{key}': null" in c.hint
        if f"Write {OLD_KEYS[key]} in place" in c.hint:
            group, _, field = OLD_KEYS[key].partition(".")
            value = {"nonlinear.max_iterations": {"max_iterations": 7}, "nonlinear.arc_length": {"arc_length": True}, "buckling.accuracy": {"accuracy": 1e-3},
                     "environment.critical_reynolds": {"critical_reynolds": 1e5}, "initial_velocity": [{"velocity": [0, 0, -1.0]}], "general_contact": {}}[OLD_KEYS[key]]
            StudySpec.model_validate({**make({}).model_dump(exclude_none=True), group: value})  # the contract takes it


def test_a_misspelt_key_is_not_said_to_vanish_without_a_message():
    """The result names it now (``settings_not_used``)."""
    c, = findings(bar(solver={"extra": {"small_system_dof": 5}}), "solver_options")
    assert c.status == "warn" and "did you mean 'small_system_dofs'?" in c.message and c.message.endswith("It is not used, and the default applies.")


def test_the_cases_of_the_hint_that_named_a_field_the_study_refuses():
    c, = findings(bar(solver={"extra": {"ccx_max_iterations": 30}}))
    assert "nonlinear.max_iterations" not in c.hint and "'ccx_max_iterations': null" in c.hint
    c, = findings(bar("nonlinear_static", {"backend": "inhouse", "extra": {"ccx_max_iterations": 30}}))
    assert "Write nonlinear.max_iterations in place of ccx_max_iterations" in c.hint
    c, = findings(event(solver={"extra": {"ccx_max_iterations": 30}}))  # the explicit solver refuses that control
    assert "nonlinear.max_iterations" not in c.hint


@pytest.mark.parametrize(("study", "mesh"), [
    (bar("modal", {"precision": "emulated"}, loads=[]), BIG), (bar("buckling", {"precision": "emulated"}), BIG), (bar("nonlinear_static", {"precision": "emulated"}), MIDDLE)])
def test_a_precision_that_is_the_default_is_information(study, mesh):
    """It was warned of as "not used"; it is used, and the run is the same without it."""
    checks = check_study(study, mesh=mesh)
    c, = [c for c in checks if c.subject == "solver.precision"]
    assert (c.name, c.status) == ("setting_is_default", "info") and "by default, so it changes nothing" in c.message and "not used" not in c.message
    assert not [c for c in check_study(study.model_copy(update={"solver": SolverOptions()}), mesh=mesh) if c.name == "setting_is_default"]


@pytest.mark.parametrize(("study", "still"), [
    (bar(solver={"device": "gpu"}), True), (bar("modal", {"device": "gpu"}, loads=[]), True), (bar("buckling", {"device": "gpu"}), True), (heated({"device": "gpu"}), True),
    (bar("thermal_stress", {"device": "gpu"}, loads=[], thermal=[FixedTemperature(faces=F(1), temperature="100 degC"), Convection(faces=F(2), coefficient=20.0, ambient_temperature="20 degC")]), True)])
def test_the_gpu_is_said_to_assemble_only_where_it_does(study, still):
    """A small thermal stress study was once said to assemble its matrices on the GPU while it ran wholly on the CPU. Heat matrices and
    the stiffness of a thermal stress study are assembled on the run's device now, so every kind here does. The run is the judge."""
    from fea.core.gpu import gpu_allowed
    from fea.core.materials import get_material
    from fea.studies.run import run_study

    c, = [c for c in findings(study) if c.subject == "solver.device"]
    assert ("Only the matrices are assembled on the GPU" in c.message) is still and ("is not used for the solve:" in c.message) is still
    if not gpu_allowed():
        pytest.skip("GPU use is switched off")
    whole = study.model_copy(update={"materials": [MaterialAssignment(material="steel", bodies=BodiesById(ids=[1]))]})
    ran = run_study(MESH, whole, {1: get_material("steel")}, backend="inhouse").provenance.model_dump()
    assert ran["solve_device"] == "cpu" and ran["assembly_device"].startswith("cuda") is still


@pytest.mark.parametrize("backend", ["ccx", "inhouse"])
def test_the_start_temperature_of_steady_radiation_is_read_by_calculix(backend):
    """CalculiX starts its iteration there, and finds no answer from 100,000 K; it was told to be of no effect."""
    glow = [HeatFlow(faces=F(2), power=5.0), Convection(faces=F(3), coefficient=10.0, ambient_temperature=298.15), Radiation(faces=F(4), emissivity=0.8, ambient_temperature=298.15)]
    def study(*conditions):
        return bar("thermal", {"backend": backend}, supports=[], loads=[], thermal=list(conditions), thermal_options=ThermalOptions(initial_temperature=600.0))
    said_so = [c.subject for c in findings(study(*glow), "ignored_by_study_type")]
    assert said_so == ([] if backend == "ccx" else ["thermal_options.initial_temperature"])
    assert [c.subject for c in findings(study(*glow[:2]), "ignored_by_study_type")] == ["thermal_options.initial_temperature"]  # no radiation: one linear solve
    far = study(*glow).model_copy(update={"thermal_options": ThermalOptions(initial_temperature=25.0)})
    c, = findings(far, "temperature_plausible")
    assert c.status == "warn" and ("only starts its iteration" in c.message) is (backend == "ccx")


@pytest.mark.parametrize("backend", ["inhouse", "ccx"])
def test_the_error_estimate_switch_is_named_only_where_it_switches_nothing(backend):
    """It takes the error bands off the card of a static study, whoever solves; a modal card has a band of its own."""
    off = {"backend": backend, "extra": {"error_estimate": False}}
    assert not findings(bar(solver=off))
    c, = findings(bar("modal", off, loads=[]))
    assert c.status == "warn" and c.subject == "solver.extra.error_estimate"


def test_switching_the_error_estimate_off_does_what_the_option_says():
    from fea.studies.extras import LINEAR_OPTIONS
    from fea.studies.run import run_study

    assert "error of every element" in LINEAR_OPTIONS["error_estimate"][1] and "no error band for stress and displacement" in LINEAR_OPTIONS["error_estimate"][1]
    whole = [MaterialAssignment(material=SOFT, bodies=BodiesById(ids=[1]))]
    on, off = (run_study(MESH, bar(materials=whole, solver={"extra": extra}), {1: SOFT}, backend="inhouse") for extra in ({}, {"error_estimate": False}))
    assert "stress_error" in on.steps[-1].elem_fields and "stress_error" not in off.steps[-1].elem_fields
    assert on.confidence.error_band["displacement"] is not None and off.confidence.error_band == {"stress": None, "displacement": None}


def test_option_groups_of_another_study_type_are_named():
    study = bar(modal=ModalOptions(n_modes=3), nonlinear=NonlinearOptions(plasticity=False), thermal_options=ThermalOptions(initial_temperature="50 degC"))
    named = {c.subject: c.message for c in findings(study, "ignored_by_study_type")}
    assert "modal.n_modes" in named and "nonlinear.plasticity" in named and "thermal_options.initial_temperature" in named
    assert not findings(bar("modal", loads=[], modal=ModalOptions(n_modes=3)), "ignored_by_study_type")


def test_the_gpu_solver_on_the_cpu_blocks_before_the_run():
    for type_ in ("static", "nonlinear_static"):
        c, = findings(bar(type_, {"linear_solver": "cudss", "device": "cpu"}), "solver_options")
        assert c.status == "fail" and c.subject == "solver.linear_solver" and "GPU" in c.message and "'cpu'" in c.message and "solver.device" in c.hint
    assert not blocking(check_study(bar(solver={"linear_solver": "cudss"}), mesh=MESH))
    assert not findings(bar(solver={"backend": "ccx", "linear_solver": "cudss", "device": "cpu"}), "solver_options")  # not read there: said above


# ------------------------------------------------------------------------------------------- the contact stiffness
def touching(**extra) -> StudySpec:
    return event(solver={"extra": extra}, rigid_walls=[RigidWall(point=(0, 0, -0.001), normal=(0, 0, 1))])


@pytest.mark.parametrize(("value", "words"), [(50.0, ("above", "time step")), (1e-4, ("below", "sink"))])
def test_a_contact_stiffness_far_outside_what_was_measured_is_named(value, words):
    c, = findings(touching(explicit_contact_penalty=value), "contact_penalty_range")
    assert c.status == "warn" and c.subject == "solver.extra.explicit_contact_penalty" and all(w in c.message for w in words) and "0.05" in c.message and c.hint
    walls = [{"point": [0, 0, -0.001], "normal": [0, 0, 1], "penalty": value}]
    c, = findings(event(solver={"extra": {"explicit_rigid_walls": walls}}), "contact_penalty_range")
    assert c.subject == "solver.extra.explicit_rigid_walls[0].penalty"


def test_the_measured_contact_stiffnesses_are_silent():
    for value in (0.01, 0.05, 0.2, 1.0):
        assert not findings(touching(explicit_contact_penalty=value), "contact_penalty_range")
    alone = event(solver={"extra": {"explicit_contact_penalty": 50.0}})
    c, = findings(alone)
    assert "nothing can touch" in c.message and not findings(alone, "contact_penalty_range")


# ------------------------------------------------------------------------------------------- an override that cannot work
def test_the_solvers_refuse_a_part_that_is_not_held_so_no_way_past_is_offered():
    from fea.core.errors import InputError
    from fea.core.materials import get_material
    from fea.studies.run import run_study

    for supports, names in (([], {"supports_present", "rigid_body_free"}), ([Frictionless(faces=F(1))], {"rigid_body_free"})):
        study = bar(supports=supports, solver={"device": "cpu"}, materials=[MaterialAssignment(material="steel", bodies=BodiesById(ids=[1]))])
        blocks = {c.name: c for c in blocking(check_study(study, mesh=MESH))}
        assert set(blocks) == names and all(c.final for c in blocks.values())
        with pytest.raises(InputError, match="not held"):
            run_study(MESH, study, {1: get_material("steel")})
    loose = {c.name: c for c in blocking(check_study(bar(supports=[], loads=[]), mesh=MESH))}
    assert not loose["loads_present"].final  # a run without a load works, so this one the owner may override
    event_ = {c.name: c.final for c in blocking(check_study(event(type_="quasi_static", supports=[]), mesh=MESH))}
    assert event_ == {"supports_present": False, "rigid_body_free": False}  # the explicit solver runs a free part
    assert "final" not in blocks["rigid_body_free"].model_dump()


# ------------------------------------------------------------------------------------------- a bare temperature
@pytest.mark.parametrize("kelvin", [174.0, 200.0, 230.0, 253.0])
def test_a_bare_number_between_minus_100_and_minus_20_is_named(kelvin):
    study = bar("thermal", supports=[], loads=[], thermal=[FixedTemperature(faces=F(1), temperature=kelvin), Convection(faces=F(3), coefficient=10, ambient_temperature="25 degC")])
    c, = findings(study, "temperature_plausible")
    assert c.status == "warn" and c.subject == "thermal[0].temperature" and c.value == kelvin
    assert f"was read as {kelvin:g} K" in c.message and "°C" in c.message and f"'{kelvin:g} degC'" in c.hint and not blocking([c])
    assert study.thermal[0].temperature == kelvin  # how a number is read has not changed


def test_a_cool_temperature_with_its_unit_or_outside_the_range_is_silent():
    for value in ("-50 degC", "-30 degC", "0 degF", 254.0, 293.15):
        study = bar("thermal", supports=[], loads=[], thermal=[FixedTemperature(faces=F(1), temperature=value), Convection(faces=F(3), coefficient=10, ambient_temperature="25 degC")])
        assert not findings(study, "temperature_plausible"), value
    c, = findings(bar(reference_temperature=200.0, loads=[TemperatureChange(delta=5.0)]), "temperature_plausible")
    assert "changes nothing here" in c.message
    off = PreflightLimits(cool_temperature_range=(0.0, 0.0))
    assert not findings(bar(reference_temperature=200.0), "temperature_plausible", limits=off)


# ------------------------------------------------------------------------------------------- a pull along the axis
SOFT = Material(name="soft steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7850, yield_strength=250e6)
SYMMETRY = [Frictionless(faces=F(1)), Frictionless(faces=F(3)), Frictionless(faces=F(5))]


@pytest.mark.parametrize("supports", [[Fixed(faces=F(1))], SYMMETRY, [Displacement(faces=F(1), ux=0), Displacement(faces=F(3), uy=0), Displacement(faces=F(5), uz=0)]])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_an_axial_pull_is_the_force_over_the_section(supports, sign):
    """300 MPa on a bar held on symmetry planes was called a cantilever at 1.1 GPa: the arm ran from the middle of its side."""
    force = 300e6 * 0.02 * 0.02
    study = bar(materials=[MaterialAssignment(material=SOFT)], supports=supports, loads=[ForceLoad(faces=F(2), vector=(sign * force, 0, 0))])
    c, = findings(study, "beyond_yield")
    assert c.value == pytest.approx(300.0 / 250.0, rel=1e-3)
    assert f"a bar {'pulled' if sign > 0 else 'pushed'} along its length" in c.message and "cantilever" not in c.message and "|N|/(b·h)" in c.message
    assert not findings(study, "large_deflection")


def test_a_tip_load_beside_a_symmetry_plane_keeps_its_whole_arm():
    study = bar(materials=[MaterialAssignment(material=SOFT)], supports=[Fixed(faces=F(1)), Frictionless(faces=F(3))], loads=[ForceLoad(faces=F(2), vector=(0, 0, -3000))])
    c, = findings(study, "beyond_yield")
    assert "a cantilever beam (a = 200 mm" in c.message and c.value == pytest.approx(3000 * 0.2 / (0.02**3 / 6) / 250e6, rel=1e-3)


def test_a_bar_held_on_two_faces_of_one_end_is_pulled_straight():
    # fixed on both long sides: the middle between them is on the axis, one of them alone is not
    study = bar(materials=[MaterialAssignment(material=SOFT)], supports=[Fixed(faces=F(3, 4))], loads=[ForceLoad(faces=F(2), vector=(120e3, 0, 0))])
    c, = findings(study, "beyond_yield")
    assert "pulled along its length" in c.message and c.value == pytest.approx(300.0 / 250.0, rel=1e-3)


def test_contacts_count_as_something_to_touch():
    study = event(contacts=[Contact(faces_a=F(2), faces_b=F(4), kind="frictionless")], solver={"extra": {"explicit_contact_penalty": 0.1}})
    assert not findings(study)
