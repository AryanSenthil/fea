"""The pre-run check names every senseless value the study contract lets through, before an engine sees it.

Each case here reached an engine before the fix: as a raw or uncoded error, as a run that silently did something
else, or as a wrong number. ``scratch/fix_preflight/REPORT.md`` lists what each engine did with it.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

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
    InternalHeat,
    LocalSize,
    MaterialAssignment,
    MeshRecipe,
    ModalOptions,
    NonlinearOptions,
    Radiation,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies import preflight
from fea.studies.preflight import PreflightLimits, blocking, check_study

BAR = (0.2, 0.02, 0.02)  # box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
MESH = box_mesh(BAR, (10, 2, 2))
STEEL = [MaterialAssignment(material="steel")]
RAMP = [Amplitude(name="ramp", points=[(0.0, 0.0), (0.001, 1.0)])]
TIP = ForceLoad(faces=FacesById(ids=[2]), vector=(0, 0, -100), amplitude="ramp")


def F(*ids):
    return FacesById(ids=list(ids))


def bar(**kw) -> StudySpec:
    """A steel cantilever: fixed at x = 0, 100 N down at the tip."""
    base = dict(name="bar", type="static", materials=STEEL, supports=[Fixed(faces=F(1))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    base.update(kw)
    return StudySpec(**base)


def event(type_="dynamic", **transient) -> StudySpec:
    """A 1 ms event with the tip load on a ramp."""
    return bar(type=type_, loads=[TIP], amplitudes=RAMP, transient=TransientOptions(**{"duration": 0.001, **transient}))


def heat(*conditions, **kw) -> StudySpec:
    """A thermal study: 5 W into the tip, plus the conditions given."""
    return bar(type="thermal", supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power=5.0), *conditions], **kw)


SINK = FixedTemperature(faces=F(1), temperature="25 degC")
STILL_AIR = Convection(faces=F(3), coefficient=10.0, ambient_temperature="25 degC")


def problems(checks):
    return {(c.name, c.status) for c in checks if c.status in ("warn", "fail")}


def the(study, name, *, mesh=MESH, **kw):
    """The one finding with this name."""
    out = [c for c in check_study(study, mesh=mesh, **kw) if c.name == name]
    assert len(out) == 1, f"{len(out)} '{name}' findings in {sorted(problems(check_study(study, mesh=mesh, **kw)))}"
    return out[0]


def clean(study, *, mesh=MESH) -> bool:
    return not problems(check_study(study, mesh=mesh))


def two_bodies():
    """One conformal mesh of two unit boxes side by side along X: bodies 1 and 2."""
    mesh = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    centre = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    mesh.tet_body = np.where(centre[:, 0] < 1.0, 1, 2).astype(np.int32)
    return mesh


# ------------------------------------------------------------------------------------------ time options
def test_the_studies_these_cases_are_built_from_are_clean():
    assert clean(bar()) and clean(event()) and clean(event("quasi_static"))
    assert clean(heat(SINK)) and clean(heat(STILL_AIR))


@pytest.mark.parametrize("value", [0.0, -1e-5])
@pytest.mark.parametrize(("field", "study"), [
    ("initial_increment", lambda **tr: event(**tr)),  # CalculiX refused it (bad_increments)
    ("initial_increment", lambda **tr: event(scheme="explicit", **tr)),  # in-house ignored it; CalculiX's deck carried -1e-05
    ("initial_increment", lambda **tr: heat(SINK, thermal_options=ThermalOptions(transient=True),
                                            transient=TransientOptions(**{"duration": 100.0, **tr}))),
    ("output_interval", lambda **tr: event(**tr)),
    ("output_interval", lambda **tr: heat(SINK, thermal_options=ThermalOptions(transient=True),  # both engines ran, saving every step
                                          transient=TransientOptions(**{"duration": 100.0, **tr}))),
])
def test_a_time_step_or_output_interval_that_is_not_positive_blocks(field, study, value):
    c = the(study(**{field: value}), "transient_options")
    assert c.status == "fail" and c.subject == f"transient.{field}" and "positive" in c.message and c.hint


def test_the_duration_names_its_field():
    c = the(event("quasi_static").model_copy(update={"transient": TransientOptions(duration=0.0)}), "transient_options")
    assert c.status == "fail" and c.subject == "transient.duration"


@pytest.mark.parametrize(("type_", "field"), [("dynamic", "rayleigh_alpha"), ("dynamic", "rayleigh_beta"),
                                              ("quasi_static", "rayleigh_alpha")])  # CalculiX ran the quasi-static one
def test_negative_damping_blocks(type_, field):
    c = the(event(type_, **{field: -50.0}), "transient_options")
    assert c.status == "fail" and c.subject == f"transient.{field}" and "negative" in c.message


def test_damping_where_nothing_moves_is_said_to_do_nothing():
    c = the(event("quasi_static", rayleigh_alpha=5.0), "transient_options")
    assert c.status == "warn" and c.subject == "transient.rayleigh_alpha" and "no effect" in c.message
    assert clean(event(rayleigh_alpha=5.0, rayleigh_beta=1e-6))  # a dynamic study uses both


def test_the_explicit_scheme_in_a_transient_thermal_study_blocks():
    study = heat(SINK, thermal_options=ThermalOptions(transient=True), transient=TransientOptions(duration=100.0, scheme="explicit"))
    c = the(study, "transient_options")
    assert c.status == "fail" and c.subject == "transient.scheme" and "implicit" in c.hint


def test_time_values_in_the_wrong_unit_are_named():
    slow = heat(SINK, thermal_options=ThermalOptions(transient=True))
    c = the(slow.model_copy(update={"transient": TransientOptions(duration=3600.0, initial_increment=1e-6)}), "transient_options")
    assert c.status == "warn" and c.subject == "transient.initial_increment" and c.value == pytest.approx(3.6e9)
    c = the(slow.model_copy(update={"transient": TransientOptions(duration=3600.0, output_interval=1e-3)}), "transient_options")
    assert c.status == "warn" and c.subject == "transient.output_interval" and "3.6e+06 saved states" in c.message


# ----------------------------------------------------------------------------------------- solver options
@pytest.mark.parametrize("value", [0.0, -1.0, 1.0, 5.0])  # in-house: "tol must be in (0, 1)" with no code; CalculiX ignored it
def test_a_solver_tolerance_outside_0_to_1_blocks(value):
    c = the(bar(solver=SolverOptions(tolerance=value)), "solver_options")
    assert c.status == "fail" and c.subject == "solver.tolerance" and "between 0 and 1" in c.message


def test_a_temperature_that_was_written_with_its_unit_is_not_called_a_bare_number():
    """25 K and 3000 degC can be meant and written with their unit: the study keeps the kelvin only."""
    for written in ("25 K", "3000 degC", "230 K"):
        c = temperature(heat(SINK, Convection(faces=F(3), coefficient=10.0, ambient_temperature=written)))
        assert "bare number" not in c.message and "f it was written without a unit, it was read as kelvin" in c.message


def test_a_loose_solver_tolerance_warns():
    c = the(bar(solver=SolverOptions(tolerance=0.5, linear_solver="pcg_amg")), "solver_options")  # that solver stops at it
    assert c.status == "warn" and c.subject == "solver.tolerance" and c.limit == PreflightLimits().solver_tolerance_max
    # factored on the CPU, it is not read: "looser than" and "not used" were both said, and only one of them was true
    assert problems(check_study(bar(solver=SolverOptions(tolerance=0.5)), mesh=MESH)) == {("setting_not_used", "warn")}
    tight = bar(solver=SolverOptions(tolerance=1e-8))
    assert problems(check_study(tight, mesh=MESH)) == {("setting_not_used", "warn")}  # tight enough, but a system this small is factored
    assert the(tight, "setting_not_used").subject == "solver.tolerance"


@pytest.mark.parametrize(("study", "name", "subject"), [
    (lambda n: bar(solver=SolverOptions(threads=n)), "solver_options", "solver.threads"),
    (lambda n: bar(mesh=MeshRecipe(threads=n)), "mesh_recipe", "mesh.threads"),
])
def test_thread_counts(study, name, subject, monkeypatch):
    monkeypatch.setattr(preflight.os, "cpu_count", lambda: 8)
    for count in (0, -4):  # the in-house nonlinear solver ran with -4
        c = the(study(count), name)
        assert c.status == "fail" and c.subject == subject and "at least one thread" in c.message
    c = the(study(100_000), name)  # CalculiX crashed (return code 3221225725)
    assert c.status == "fail" and c.limit == PreflightLimits().threads_max
    c = the(study(16), name)
    assert c.status == "warn" and "8 logical cores" in c.message
    assert clean(study(8)) and clean(study(None))


def test_an_unknown_linear_solver_blocks():
    c = the(bar(solver=SolverOptions(linear_solver="nonsense")), "solver_options")
    assert c.status == "fail" and c.subject == "solver.linear_solver" and "pcg_amg" in c.message
    assert clean(bar(solver=SolverOptions(linear_solver="pcg_amg"))) and clean(bar(solver=SolverOptions(linear_solver="auto")))


# ------------------------------------------------------------------------------------------- mesh recipe
@pytest.mark.parametrize(("recipe", "subject"), [
    (dict(size="-2 mm"), "mesh.size"),
    (dict(size=0.0), "mesh.size"),
    (dict(min_size=-1e-3), "mesh.min_size"),
    (dict(size="2 mm", min_size="5 mm"), "mesh.min_size"),
    (dict(elements_per_circle=2), "mesh.elements_per_circle"),
    (dict(elements_per_circle=-8), "mesh.elements_per_circle"),
    (dict(fidelity="custom"), "mesh.size"),
    (dict(refinements=[LocalSize(faces=FacesById(ids=[2]), size="-1 mm")]), "mesh.refinements[0].size"),
])
def test_mesh_recipe_values_the_mesher_refuses_block(recipe, subject):
    c = the(bar(mesh=MeshRecipe(**recipe)), "mesh_recipe")  # no solver reads the recipe, so every engine ran these
    assert c.status == "fail" and c.subject == subject and "mesher refuses" in c.message and c.hint


def test_mesh_recipe_values_that_are_fine():
    fine = MeshRecipe(fidelity="custom", size="2 mm", min_size="0.5 mm", elements_per_circle=0, threads=1,
                      refinements=[LocalSize(faces=F(2), size="1 mm")])
    assert clean(bar(mesh=fine))


def test_an_element_size_in_the_wrong_unit_warns():
    c = the(bar(mesh=MeshRecipe(size=2)), "mesh_recipe")  # 2 m on a 200 mm bar
    assert c.status == "warn" and c.subject == "mesh.size" and "'2 mm'" in c.message
    c = the(bar(mesh=MeshRecipe(size="1 um")), "mesh_recipe")
    assert c.status == "warn" and "elements" in c.message and c.value > PreflightLimits().mesh_elements_max


# ------------------------------------------------------------------------------------- nonlinear controls
@pytest.mark.parametrize("count", [0, -3])  # in-house: "not converged" after 0 increments
@pytest.mark.parametrize("type_", ["nonlinear_static", "quasi_static"])
def test_no_increments_allowed_blocks(type_, count):
    study = bar(type=type_, nonlinear=NonlinearOptions(max_increments=count)) if type_ == "nonlinear_static" else \
        event(type_).model_copy(update={"nonlinear": NonlinearOptions(max_increments=count)})
    c = the(study, "increment_options")
    assert c.status == "fail" and c.subject == "nonlinear.max_increments"


def test_too_few_increments_to_reach_the_full_load_blocks():
    # CalculiX returned the state at 0.2 of the load (1.9e-05 m in place of 9.4e-05 m); in-house stopped at 0.25
    c = the(bar(type="nonlinear_static", nonlinear=NonlinearOptions(max_increments=2)), "increment_options")
    assert c.status == "fail" and c.subject == "nonlinear.max_increments" and c.value == pytest.approx(0.25)
    assert "0.25 of the load" in c.message
    assert clean(bar(type="nonlinear_static", nonlinear=NonlinearOptions(max_increments=7)))  # 0.1 * (1.5^7 - 1) / 0.5 = 3.2
    assert clean(bar(type="nonlinear_static", nonlinear=NonlinearOptions(initial_increment=0.5, max_increments=2)))
    # the solver's own growth setting is honoured, and an event in time raises the count by itself
    fast = SolverOptions(extra={"nl_growth_factor": 20.0})
    assert clean(bar(type="nonlinear_static", nonlinear=NonlinearOptions(max_increments=2), solver=fast))
    raised = event("quasi_static").model_copy(update={"nonlinear": NonlinearOptions(max_increments=2)})
    assert problems(check_study(raised, mesh=MESH)) == {("setting_not_used", "warn")}  # it runs, with 20 increments all the same
    assert the(raised, "setting_not_used").subject == "nonlinear.max_increments"


def test_an_event_does_not_say_that_no_increment_is_allowed():
    """An event runs with max_increments 0: CalculiX gets the count its duration needs, the explicit solver has none."""
    for scheme in ("implicit", "explicit"):
        c = the(event("dynamic", scheme=scheme).model_copy(update={"nonlinear": NonlinearOptions(max_increments=0)}), "increment_options")
        assert c.status == "fail" and "stops at once" not in c.message and "whatever is given here" in c.message


def test_damping_of_a_quasi_static_study_is_read_by_the_explicit_scheme():
    """An explicit quasi-static run has inertia: alpha = 1e6 took its tip from 7.0 to 0.25 micrometres, and was called unread."""
    slow, fast = (check_study(event("quasi_static", scheme=s, rayleigh_alpha=100.0), mesh=MESH) for s in ("implicit", "explicit"))
    assert [c for c in slow if "rayleigh_alpha" in (c.subject or "")] and not [c for c in fast if "rayleigh_alpha" in (c.subject or "")]


def test_load_reach():
    reach = preflight._load_reach
    assert reach(0.1, 1.0, 2, 1.5) == pytest.approx(0.25)
    assert reach(0.1, 0.1, 5, 1.5) == pytest.approx(0.5)  # never grows past the largest increment
    assert reach(0.1, 0.2, 4, 1.5) == pytest.approx(0.1 + 0.15 + 0.2 + 0.2)
    assert reach(0.1, 1.0, 500, 1.5) == 1.0
    assert reach(1e-6, 1e-6, 10**9, 1.5) == 1.0  # a closed form: no loop over the increments
    assert reach(0.1, 1.0, 3, 1.0) == pytest.approx(0.3)


# ------------------------------------------------------------------------------------ modal and buckling
@pytest.mark.parametrize(("options", "subject"), [
    (dict(min_frequency=-50.0), "modal.min_frequency"),
    (dict(max_frequency=-50.0), "modal.max_frequency"),  # in-house returned an empty result with no error
    (dict(max_frequency=0.0), "modal.max_frequency"),
])
def test_modal_range_bounds_that_cannot_hold_a_mode_block(options, subject):
    c = the(bar(type="modal", loads=[], modal=ModalOptions(**options)), "modal_range")
    assert c.status == "fail" and c.subject == subject
    assert clean(bar(type="modal", loads=[], modal=ModalOptions(min_frequency=0.0, max_frequency=5000.0)))


@pytest.mark.parametrize(("type_", "options"), [("modal", dict(modal=ModalOptions(n_modes=100_000), loads=[])),
                                                 ("buckling", dict(buckling=BucklingOptions(n_modes=100_000)))])
def test_more_modes_than_degrees_of_freedom_block(type_, options):
    c = the(bar(type=type_, **options), "mode_count")
    assert c.status == "fail" and c.subject == f"{type_}.n_modes" and c.limit == 3 * MESH.n_nodes - 2
    assert not [c for c in check_study(bar(type=type_, **options)) if c.name == "mode_count"]  # needs the mesh


def test_buckling_accuracy():
    c = the(bar(type="buckling", buckling=BucklingOptions(accuracy=5.0)), "buckling_accuracy")
    assert c.status == "fail" and c.subject == "buckling.accuracy"
    c = the(bar(type="buckling", buckling=BucklingOptions(accuracy=0.01)), "buckling_accuracy")
    assert c.status == "warn" and c.limit == PreflightLimits().buckling_accuracy_max
    assert clean(bar(type="buckling"))


# -------------------------------------------------------------------------------------------- amplitudes
def test_an_empty_amplitude_name_on_an_item_blocks():
    # both engines read '' as "no amplitude" and applied the load in full from time zero: 1.79e-05 m for 1.16e-05 m
    study = event().model_copy(update={"loads": [TIP.model_copy(update={"amplitude": ""})]})
    c = the(study, "amplitude_reference")
    assert c.status == "fail" and c.subject == "loads[0].amplitude" and "full size" in c.message
    named = event().model_copy(update={"amplitudes": [Amplitude(name="", points=[(0.0, 0.0), (0.001, 1.0)])],
                                       "loads": [TIP.model_copy(update={"amplitude": ""})]})
    c = the(named, "amplitude_name")
    assert c.status == "fail" and c.subject == "amplitudes[0].name"
    assert the(named, "amplitude_reference").status == "fail"


def test_an_amplitude_the_study_does_not_define_blocks():
    # the contract refuses it, but a copy with changed fields is not validated again
    study = event().model_copy(update={"amplitudes": []})
    c = the(study, "amplitude_reference")
    assert c.status == "fail" and c.subject == "loads[0].amplitude" and "'ramp'" in c.message
    twice = event().model_copy(update={"amplitudes": RAMP * 2})
    c = the(twice, "amplitude_name")
    assert c.status == "fail" and c.subject == "amplitudes[1].name"


def test_amplitude_factors_that_cannot_be_meant_warn():
    zero = event("quasi_static").model_copy(update={"amplitudes": [Amplitude(name="ramp", points=[(0.0, 0.0), (0.001, 0.0)])]})
    c = the(zero, "amplitude_points")  # CalculiX ran it: every result was zero
    assert c.status == "warn" and c.subject == "amplitudes[0]" and "loads[0] is never applied" in c.message
    huge = event("quasi_static").model_copy(update={"amplitudes": [Amplitude(name="ramp", points=[(0.0, 0.0), (0.001, 1e6)])]})
    c = the(huge, "amplitude_points")
    assert c.status == "warn" and c.value == 1e6 and c.limit == PreflightLimits().amplitude_factor_max


def test_an_amplitude_nothing_follows_warns():
    spare = Amplitude(name="spare", points=[(0.0, 0.0), (0.001, 1.0)])
    c = the(event().model_copy(update={"amplitudes": [*RAMP, spare]}), "amplitude_unused")
    assert c.status == "warn" and c.subject == "amplitudes[1]" and "'spare'" in c.message


# ------------------------------------------------------------------------------------- the study's label
@pytest.mark.parametrize("version", [99, 0])
def test_a_contract_version_this_program_does_not_read_blocks(version):
    c = the(bar(schema_version=version), "schema_version")
    assert c.status == "fail" and c.subject == "schema_version"


def test_a_study_without_a_name_warns():
    c = the(bar(name="  "), "study_name")
    assert c.status == "warn" and c.subject == "name"


# ----------------------------------------------------------------------------- supports, loads, contacts
def test_a_temperature_change_to_below_absolute_zero_blocks():
    cool = lambda delta, **kw: bar(loads=[TemperatureChange(delta=delta)], **kw)  # noqa: E731
    c = the(cool(-400.0), "temperature_change_range")  # both engines ran it: 1.5 GPa
    assert c.status == "fail" and c.subject == "loads[0].delta" and "-106.85 K" in c.message and "absolute zero" in c.message
    c = the(cool(-216.0), "temperature_change_range")  # a cooldown to 77 K is real, and its constant expansion is an assumption
    assert c.status == "warn" and c.value == pytest.approx(77.15)
    assert c.limit == PreflightLimits().cold_temperature
    assert not [c for c in check_study(cool(-50.0), mesh=MESH) if c.name == "temperature_change_range"]
    # a stress-free temperature that is itself a bare number is the finding; the end of the change is not said twice
    names = {c.name for c in check_study(cool(-50.0, reference_temperature=20), mesh=MESH)}
    assert "temperature_plausible" in names and "temperature_change_range" not in names


def test_a_prescribed_displacement_far_larger_than_the_part_warns():
    pull = lambda ux: bar(supports=[Fixed(faces=F(1)), Displacement(faces=F(2), ux=ux)], loads=[])  # noqa: E731
    c = the(pull(5), "displacement_magnitude")  # both engines ran it: 5.9e12 Pa
    assert c.status == "warn" and c.subject == "supports[1]" and "'5 mm'" in c.message and c.value == pytest.approx(25.0)
    assert not [c for c in check_study(pull("0.5 mm"), mesh=MESH) if c.name == "displacement_magnitude"]


def test_a_heat_input_of_zero_is_named():
    c = the(heat(SINK, InternalHeat(bodies=BodiesById(ids=[1]), power=0.0)), "zero_load")
    assert c.status == "warn" and c.subject == "thermal[2]"


def test_friction_values_that_cannot_be_meant_warn():
    def joined(**contact):
        return bar(contacts=[Contact(faces_a=F(2), faces_b=F(7), **contact)], type="nonlinear_static")

    c = the(joined(kind="frictional", friction=15.0), "contact_friction", mesh=None)
    assert c.status == "warn" and c.subject == "contacts[0].friction" and "0.15" in c.message
    c = the(joined(kind="bonded", friction=0.3), "contact_kind_fit", mesh=None)
    assert c.status == "warn" and c.subject == "contacts[0].friction" and "no effect" in c.message
    names = {c.name for c in check_study(joined(kind="frictional", friction=0.3))}
    assert "contact_friction" not in names and "contact_kind_fit" not in names


# --------------------------------------------------------------------------------------------- materials
def custom(**kw) -> Material:
    base = dict(name="alloy", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0, thermal_expansion=23e-6,
                conductivity=160.0, specific_heat=900.0, yield_strength=250e6)
    base.update(kw)
    return Material(**base)


def test_material_values_that_cannot_be_meant_warn():
    def said(material):
        return [c.message for c in check_study(bar(materials=[MaterialAssignment(material=material)]), mesh=MESH)
                if c.name == "material_plausible"]

    assert said(custom()) == []
    slip, = said(custom(yield_strength=None, ultimate_strength=5.0))  # 5 Pa: MPa written without its unit
    assert "ultimate strength" in slip and "5 MPa" in slip
    falling, = said(custom(plastic_curve=[(250e6, 0.0), (300e6, 0.05), (200e6, 0.2)]))
    assert "falls from 300 MPa to 200 MPa" in falling


def test_equal_materials_given_as_separate_objects_are_reported_once():
    """Library entries are shared objects; a copy has the same values in another object and is the same material."""
    mesh = two_bodies()
    steel = get_material("steel")
    copies = {1: steel.model_copy(), 2: steel.model_copy()}
    study = StudySpec(name="pair", type="static", materials=STEEL, supports=[Fixed(faces=F(1))],
                      loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    for materials in (copies, {1: steel, 2: steel.model_copy()}):
        generic = [c for c in check_study(study, mesh=mesh, materials=materials) if c.name == "material_generic"]
        assert len(generic) == 1 and "(body 1, 2)" in generic[0].message
    # the same through the study's own assignments, one inline copy for each body
    inline = study.model_copy(update={"materials": [MaterialAssignment(bodies=BodiesById(ids=[b]), material=custom(yield_strength=None))
                                                    for b in (1, 2)]})
    missing = [c for c in check_study(inline, mesh=mesh) if c.name == "material_yield_missing"]
    assert len(missing) == 1 and "(body 1, 2)" in missing[0].message
    # materials that differ in one value stay two
    other = {1: steel.model_copy(), 2: steel.model_copy(update={"density": 7700.0})}
    assert len([c for c in check_study(study, mesh=mesh, materials=other) if c.name == "material_generic"]) == 2


# ------------------------------------------------------------------------------------------ temperatures
def temperature(study, **kw):
    return the(study, "temperature_plausible", **kw)


def test_a_bare_temperature_says_what_it_was_read_as_and_how_to_write_it():
    c = temperature(heat(SINK, Convection(faces=F(3), coefficient=10.0, ambient_temperature=25)))
    assert c.subject == "thermal[2].ambient_temperature" and c.value == 25.0
    for part in ("was read as 25 K", "-248.1 °C", "if it was written without a unit, it was read as kelvin", "write '25 degC' (298.15 K)"):
        assert part in c.message, part
    assert len(c.message) + len(c.hint) < 700  # the commands cut what they say at once to 700 characters


@pytest.mark.parametrize(("study", "subject"), [
    # the field 25 K + rise in place of 298 K + rise: every temperature shifted by 273.15 K
    (lambda: heat(Convection(faces=F(3), coefficient=10.0, ambient_temperature=25)), "thermal[1].ambient_temperature"),
    (lambda: heat(FixedTemperature(faces=F(1), temperature=80)), "thermal[1].temperature"),
    (lambda: heat(STILL_AIR, Radiation(faces=F(4), emissivity=0.8, ambient_temperature=25)), "thermal[2].ambient_temperature"),
    # the transient ran from 25 K: 25.7 to 36.0 K in place of 298 to 309 K
    (lambda: heat(STILL_AIR, thermal_options=ThermalOptions(transient=True, initial_temperature=25),
                  transient=TransientOptions(duration=100.0, initial_increment=5.0)), "thermal_options.initial_temperature"),
    # thermal stress counted from 20 K: 1.42 GPa in place of 50 MPa
    (lambda: bar(type="thermal_stress", loads=[], thermal=[SINK, HeatFlow(faces=F(2), power=5.0)], reference_temperature=20),
     "reference_temperature"),
    # between 100 K and -100 degC nothing was said at all: a bare 120 for a hot plate at 120 degC
    (lambda: heat(FixedTemperature(faces=F(1), temperature=120)), "thermal[1].temperature"),
])
def test_a_bare_temperature_that_enters_the_solve_blocks(study, subject):
    c = temperature(study())
    assert c.status == "fail" and c.subject == subject and "It blocks the run" in c.message
    assert "reference_temperature" in c.hint  # how a cryogenic study goes ahead
    assert c.limit == PreflightLimits().cold_temperature


def test_a_bare_temperature_of_the_cooling_environment_blocks():
    def cooled(**env):
        return bar(type="electronics_cooling", supports=[], loads=[], thermal=[InternalHeat(power=2.0)],
                   environment=CoolingEnvironment(**{"emissivity": 0.9, **env}))

    assert temperature(cooled(air_temperature=25)).status == "fail"
    c = temperature(cooled(surroundings_temperature=25))
    assert c.status == "fail" and c.subject == "environment.surroundings_temperature"
    c = temperature(cooled(surroundings_temperature=25, emissivity=None))  # nothing radiates: it changes no number
    assert c.status == "warn" and "does not block" in c.message


@pytest.mark.parametrize(("study", "subject", "reason"), [
    # no thermal strain is counted from it
    (lambda: bar(reference_temperature=20), "reference_temperature", "only a thermal stress study"),
    # a steady study does not start from it
    (lambda: heat(SINK, thermal_options=ThermalOptions(initial_temperature=25)), "thermal_options.initial_temperature",
     "only a transient thermal study"),
    # a radiation sink with no fluid around the part: deep space
    (lambda: heat(SINK, Radiation(faces=F(4), emissivity=0.8, ambient_temperature=3)), "thermal[2].ambient_temperature",
     "real in space"),
    # the owner's material states data for 77 K: cryogenic work
    (lambda: heat(FixedTemperature(faces=F(1), temperature=77), materials=[MaterialAssignment(material=custom(reference_temperature=77))]),
     "thermal[1].temperature", "states data for 77 K"),
    # written with its unit: -150 degC reads as 123.15 K
    (lambda: heat(FixedTemperature(faces=F(1), temperature="-150 degC")), "thermal[1].temperature", "-150 °C"),
    # thermal conditions that a structural study does not solve
    (lambda: bar(thermal=[FixedTemperature(faces=F(3), temperature=25)]), "thermal[0].temperature", "does not solve heat"),
])
def test_where_a_cold_temperature_stays_a_warning(study, subject, reason):
    found = [c for c in check_study(study(), mesh=MESH) if c.name == "temperature_plausible" and c.subject == subject]
    assert len(found) == 1 and found[0].status == "warn" and reason in found[0].message, [c.message for c in found]


def test_a_material_reference_temperature_is_checked_and_never_blocks():
    study = heat(SINK, materials=[MaterialAssignment(material=custom(reference_temperature=20))])
    c = temperature(study)
    assert c.status == "warn" and c.subject == "materials[0].material.reference_temperature"
    assert "was read as 20 K" in c.message and "changes no number" in c.message


def test_written_with_unit():
    for kelvin in (123.15, 77.15, 273.15 - 195.5, (-320.0 + 459.67) / 1.8):  # -150 degC, -196 degC, -195.5 degC, -320 degF
        assert preflight._written_with_unit(kelvin), kelvin
    for kelvin in (25.0, 20.0, 80.0, 120.0, 0.0, 4.2, 77.0, 77.36, 25.5, 150.0):
        assert not preflight._written_with_unit(kelvin), kelvin


def test_a_temperature_above_the_range_still_warns():
    c = temperature(heat(FixedTemperature(faces=F(1), temperature=2500.0)))
    assert c.status == "warn" and "above 2000 K" in c.message and c.limit == 2000.0


def test_temperature_findings_come_first():
    checks = check_study(heat(Convection(faces=F(3), coefficient=1e7, ambient_temperature=25)), mesh=MESH)
    assert checks[0].name == "temperature_plausible" and "film_coefficient_range" in {c.name for c in checks}


def test_the_cold_limit_is_the_owners_to_change():
    study = heat(FixedTemperature(faces=F(1), temperature=120))
    assert blocking(check_study(study, mesh=MESH))
    relaxed = PreflightLimits(cold_temperature=100.0)  # the earlier lower bound
    assert not [c for c in check_study(study, mesh=MESH, limits=relaxed) if c.name == "temperature_plausible"]


# -------------------------------------------------------------------------------------------------- cost
def test_a_thousand_loads_and_amplitudes_are_checked_quickly():
    """The check runs before every run. This took 0.2 s when written; the bound only catches a change of order."""
    amplitudes = [Amplitude(name=f"a{i}", points=[(0.0, 0.0), (0.001, 1.0)]) for i in range(1000)]
    loads = [ForceLoad(faces=F(2), vector=(0, 0, -100.0 - i), amplitude=f"a{i}") for i in range(1000)]
    study = bar(type="dynamic", loads=loads, amplitudes=amplitudes, transient=TransientOptions(duration=0.001))
    check_study(study, mesh=MESH)
    start = time.perf_counter()
    checks = check_study(study, mesh=MESH)
    assert time.perf_counter() - start < 5.0 and not blocking(checks)


def test_a_convection_that_carries_no_heat_does_not_fix_the_temperature_level():
    # in-house refused it (unanchored_thermal) and CalculiX cut back until it gave up; the check only warned about the value
    dead = heat(Convection(faces=F(3), coefficient=0.0, ambient_temperature="25 degC"))
    c = the(dead, "thermal_level_fixed")
    assert c.status == "fail" and c.subject == "thermal[1]" and "film coefficient of zero" in c.message
    assert the(heat(SINK, Convection(faces=F(3), coefficient=0.0, ambient_temperature="25 degC")), "thermal_level_fixed").status == "pass"


def test_thermal_conditions_beside_a_stored_temperature_result_are_said_to_do_nothing():
    study = bar(type="thermal_stress", loads=[], thermal=[SINK, HeatFlow(faces=F(2), power=5.0)], temperature_from="res_0123456789")
    c = the(study, "ignored_by_study_type")
    assert c.status == "warn" and c.subject == "thermal[0]" and "temperature_from" in c.message and "res_0123456789" in c.message


def test_a_mesh_quality_gate_the_caller_already_has_is_not_worked_out_again(monkeypatch):
    from fea.mesh import quality

    gate = quality.quality_checks(MESH)
    plain = check_study(bar(), mesh=MESH)
    monkeypatch.setattr(quality, "quality_checks", lambda *a, **kw: pytest.fail("the gate was worked out again"))
    given = check_study(bar(), mesh=MESH, mesh_checks=gate)
    assert [(c.name, c.status, c.message) for c in given] == [(c.name, c.status, c.message) for c in plain]
    assert any(c.name == "mesh.jacobian" for c in given)
