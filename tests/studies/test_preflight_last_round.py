"""What the last fix round changed in the check before a run (``fea.studies.preflight``).

* The range warning of a material value shows an example of the value's own kind.
* The number of modes is checked from the node count alone, and a count that is a large share of the unknowns, or far above
  the usual, is named with the time it may take.
* A stress-free temperature that no strain is counted from is named.
* A quasi-static event with a rigid wall is not sent to the implicit scheme, which refuses the wall.
* An explicit event with a contact that would run on CalculiX is named with its time and the way to the in-house engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.study import (
    Amplitude,
    BucklingOptions,
    Contact,
    Fixed,
    ForceLoad,
    MaterialAssignment,
    ModalOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import box_mesh
from fea.core.units import to_si
from fea.studies.preflight import PreflightLimits, check_study

BAR = (0.2, 0.02, 0.02)  # box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
MESH = box_mesh(BAR, (10, 2, 2))
METAL = {"name": "metal", "youngs_modulus": 210e9, "poisson_ratio": 0.3, "density": 7850.0, "thermal_expansion": 12e-6, "conductivity": 50.0,
         "specific_heat": 460.0, "yield_strength": 250e6, "ultimate_strength": 400e6}


def F(*ids):
    return FacesById(ids=list(ids))


def bar(**kw) -> StudySpec:
    base = dict(name="bar", type="static", materials=[MaterialAssignment(material="steel")], supports=[Fixed(faces=F(1))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    return StudySpec(**{**base, **kw})


def findings(study, name, mesh=MESH, **kw):
    return [c for c in check_study(study, mesh=mesh, **kw) if c.name == name and c.status in ("warn", "fail")]


def one(study, name, mesh=MESH, **kw):
    found = findings(study, name, mesh, **kw)
    assert len(found) == 1, [c.message for c in found]
    assert found[0].hint and found[0].message.isprintable()
    return found[0]


# ----------------------------------------------------------------------------------- the range warning of a material value
#: property: (a value outside its range, the SI unit of the property, the label in the message)
OUTSIDE = {
    "youngs_modulus": (210.0, "Pa", "Young's modulus"),
    "density": (7.85e-9, "kg/m^3", "density"),  # t/mm^3 written without its unit
    "thermal_expansion": (12.0, "1/K", "thermal expansion"),
    "conductivity": (0.0005, "W/(m*K)", "conductivity"),
    "specific_heat": (0.46, "J/(kg*K)", "specific heat"),
    "yield_strength": (250.0, "Pa", "yield strength"),
    "ultimate_strength": (400.0, "Pa", "ultimate strength"),
}


@pytest.mark.parametrize("prop", list(OUTSIDE))
def test_the_range_warning_shows_an_example_of_the_values_own_kind(prop):
    """It ended "write it with its unit, e.g. '68.9 GPa'" for a density and a thermal expansion too."""
    value, unit, label = OUTSIDE[prop]
    study = bar(materials=[MaterialAssignment(material=Material(**{**METAL, prop: value}))])
    hints = [c.hint for c in findings(study, "material_plausible") if f"has {label} " in c.message]
    assert len(hints) == 1, hints
    example = hints[0].split("e.g. '")[1].rstrip("'.")
    si = to_si(example, unit, delta=unit == "1/K")  # the example reads as that kind of value: a density is no '68.9 GPa'
    lo, hi = {"Pa": (1e6, 1e12), "kg/m^3": (500, 20000), "1/K": (1e-6, 1e-4), "W/(m*K)": (1, 500), "J/(kg*K)": (100, 2000)}[unit]
    assert lo < si < hi, (example, si)
    assert not findings(bar(materials=[MaterialAssignment(material=Material(**{**METAL, prop: example}))]), "material_plausible"), example
    assert ("GPa" in example) == (prop == "youngs_modulus")


# ----------------------------------------------------------------------------------- the number of modes
def modal(n: int) -> StudySpec:
    return bar(type="modal", loads=[], modal=ModalOptions(n_modes=n))


def buckling(n: int) -> StudySpec:
    return bar(type="buckling", loads=[ForceLoad(faces=F(2), vector=(-100, 0, 0))], buckling=BucklingOptions(n_modes=n))


@pytest.mark.parametrize("study", [modal(100000), buckling(100000), modal(6983)])
def test_more_modes_than_the_mesh_has_are_refused_from_the_node_count_alone(study):
    """study.check reads the record of the mesh, not the mesh: it said YES to 100,000 modes of 6,984 degrees of freedom, and
    the run then refused them."""
    c = one(study, "mode_count", mesh=None, mesh_nodes=2328)
    assert c.status == "fail" and "6984 degrees of freedom" in c.message and c.limit == 6982
    assert one(study, "mode_count", mesh=box_mesh(BAR, (10, 2, 2))).status == "fail"  # and with the mesh itself, as before
    assert not findings(study, "mode_count", mesh=None)  # nothing is known of the mesh: nothing is said


@pytest.mark.parametrize(("study", "nodes", "share", "time"), [
    (modal(5000), 2328, "72 % of the 6,984 degrees of freedom", "about 12 minutes"),  # the run sat at 'finding 5000 modes' for 11 minutes
    (buckling(5000), 3191, "52 % of the 9,573 degrees of freedom", "about 24 minutes"),  # 7.5 minutes until it was cancelled
    (modal(1600), 2673, "20 % of the 8,019 degrees of freedom", "about 2 minutes"),  # timed: 98 s
    (modal(200), 525, "13 % of the 1,575 degrees of freedom", "less than a second"),
])
def test_a_mode_count_that_is_a_large_share_of_the_unknowns_is_named_with_its_time(study, nodes, share, time):
    c = one(study, "mode_count", mesh=None, mesh_nodes=nodes)
    assert c.status == "warn" and share in c.message and f"may take {time}" in c.message, c.message
    assert "only its lowest modes" in c.message and "the modes you need" in c.hint and c.limit == 0.1
    assert c.subject == f"{study.type}.n_modes"


def test_a_mode_count_far_above_the_usual_is_named_with_its_time():
    c = one(modal(300), "mode_count", mesh=None, mesh_nodes=100_000)
    assert c.status == "warn" and "far above the usual 6 to 20" in c.message and "may take about 4 minutes" in c.message
    assert c.value == 300 and c.limit == 200 and "lowest modes" not in c.message  # 0.1 % of the unknowns: nothing about the mesh


@pytest.mark.parametrize(("study", "nodes"), [(modal(6), 525), (modal(20), 525), (modal(157), 525), (modal(200), 100_000), (buckling(3), 525),
                                              (modal(200), 667)])
def test_a_usual_mode_count_is_silent(study, nodes):
    assert not findings(study, "mode_count", mesh=None, mesh_nodes=nodes)  # 157 of 1,575 and 200 of 2,001 are just inside


@pytest.mark.parametrize(("unknowns", "modes", "measured", "factor"), [
    (8019, 200, 4.64, 1.0), (8019, 400, 10.72, 1.0), (8019, 800, 35.03, 1.0), (8019, 1600, 98.48, 1.0),
    (32955, 200, 20.02, 1.0), (32955, 400, 45.04, 1.0), (32955, 800, 115.01, 1.0),
    (8019, 400, 18.02 - 2.4, 1.5), (8019, 800, 47.86 - 2.4, 1.5),  # buckling, less its static solve
])
def test_the_time_of_a_mode_count_follows_the_timed_runs(unknowns, modes, measured, factor):
    """Seconds of in-house runs on 4 processor threads (scratch/fourth_fix/core-check/time_modes.py, time_buckling.py)."""
    lim = PreflightLimits()
    linear, square = lim.mode_seconds
    assert factor in (1.0, lim.buckling_mode_time_factor)
    assert factor * unknowns * (linear * modes + square * modes**2) == pytest.approx(measured, rel=0.2)
    assert (lim.mode_share_max, lim.mode_count_max) == (0.1, 200)


# ----------------------------------------------------------------------------------- the stress-free temperature
SINK = {"kind": "fixed_temperature", "faces": {"by": "id", "ids": [1]}, "temperature": 300.0}
WARM = {"kind": "heat_flow", "faces": {"by": "id", "ids": [2]}, "power": 5.0}
FIELD = {"kind": "temperature_linear", "temperature": "80 degC", "gradient": [100, 0, 0]}
RAMP = {"amplitudes": [Amplitude(name="ramp", points=[(0.0, 0.0), (0.0005, 1.0)])],
        "loads": [ForceLoad(faces=F(2), vector=(0, 0, -100), amplitude="ramp")], "transient": {"duration": 0.001}}
NOT_READ = {
    "static": {},
    "modal": {"type": "modal", "loads": []},
    "buckling": {"type": "buckling", "loads": [ForceLoad(faces=F(2), vector=(-100, 0, 0))]},
    "thermal": {"type": "thermal", "supports": [], "loads": [], "thermal": [SINK, WARM]},
    "dynamic": {"type": "dynamic", **RAMP},
    "nonlinear_static": {"type": "nonlinear_static"},
    "a temperature change": {"loads": [{"kind": "temperature_change", "delta": 50.0}]},
    "modal with a field it does not read": {"type": "modal", "loads": [FIELD]},
}
READ = {
    "a temperature field": {"loads": [FIELD]},
    "thermal stress that solves": {"type": "thermal_stress", "loads": [], "thermal": [SINK, WARM]},
    "thermal stress that reads": {"type": "thermal_stress", "loads": [], "temperature_from": "res_1"},
}


@pytest.mark.parametrize("case", list(NOT_READ))
def test_a_stress_free_temperature_that_nothing_reads_is_named(case):
    """study.update took reference_temperature '50 degC' in thermal, modal, buckling and dynamic studies and in a static one with
    no temperature load, and no check named it."""
    study = bar(reference_temperature="50 degC", **NOT_READ[case])
    found = [c for c in findings(study, "ignored_by_study_type") if c.subject == "reference_temperature"]
    assert len(found) == 1 and found[0].status == "warn", [c.message for c in check_study(study, mesh=MESH) if c.status != "pass"]
    assert f"The stress-free temperature (reference_temperature) has no effect in a {study.type} study" in found[0].message
    assert "remove=['reference_temperature']" in found[0].hint
    assert ("a temperature change load is a difference and does not read it" in found[0].message) is (case == "a temperature change")
    # at its default it is no setting of the owner's, and nothing is said
    assert not [c for c in findings(bar(**NOT_READ[case]), "ignored_by_study_type") if c.subject == "reference_temperature"]


@pytest.mark.parametrize("case", list(READ))
def test_a_stress_free_temperature_that_is_read_is_not_named(case):
    study = bar(reference_temperature="50 degC", **READ[case])
    assert not [c for c in check_study(study, mesh=MESH) if c.subject == "reference_temperature" and c.status != "pass"]


# ----------------------------------------------------------------------------------- a quasi-static event with a rigid wall
WALL = {"point": [0.25, 0, 0], "normal": [-1, 0, 0]}


def slow(**kw) -> StudySpec:
    return bar(type="quasi_static", transient={"duration": 1.0, "scheme": "explicit"}, **kw)


@pytest.mark.parametrize(("extra", "named"), [({"rigid_walls": [WALL]}, "a rigid wall (rigid_walls)"),
                                              ({"general_contact": {"friction": 0.2}}, "general contact (general_contact)"),
                                              ({"rigid_walls": [WALL], "general_contact": {}}, "a rigid wall (rigid_walls) and general contact (general_contact)")])
def test_a_quasi_static_event_with_a_wall_is_not_sent_to_the_implicit_scheme(extra, named):
    """It warned "Use scheme 'implicit' for quasi-static"; with the implicit scheme the check said NO, "CalculiX does not take a
    rigid wall. Set transient.scheme to explicit"."""
    checks = check_study(slow(**extra), mesh=MESH)
    assert not [c for c in checks if c.status in ("warn", "fail") and "implicit" in f"{c.message} {c.hint}"], [c.hint for c in checks]
    note, = [c for c in checks if c.name == "transient_options" and c.subject == "transient.scheme"]
    assert note.status == "info" and f"has {named}, which only the in-house explicit engine takes" in note.message
    assert "the explicit scheme is the intended way" in note.message and "mass scaling" in note.message
    assert "explicit_quasi_static_steps" in note.hint and "transient.rayleigh_alpha" in note.hint


def test_a_quasi_static_event_that_the_implicit_scheme_takes_keeps_its_advice():
    c, = [c for c in findings(slow(), "transient_options") if c.subject == "transient.scheme"]
    assert c.status == "warn" and "Use scheme 'implicit'" in c.hint


# ----------------------------------------------------------------------------------- an explicit event with a contact on CalculiX
def two_boxes(n: int = 4) -> Mesh:
    """Two 10 mm cubes side by side, body 2 with faces 7 to 12: face 2 of body 1 meets face 7 of body 2."""
    a = box_mesh((0.01, 0.01, 0.01), (n, n, n))
    b = box_mesh((0.01, 0.01, 0.01), (n, n, n), origin=(0.01, 0.0, 0.0), body=2)
    k = a.n_nodes
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + k]), tet_body=np.concatenate([a.tet_body, b.tet_body]),
                tris=np.vstack([a.tris, b.tris + k]), tri_face=np.concatenate([a.tri_face, b.tri_face + 6]),
                tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]), tri_local=np.concatenate([a.tri_local, b.tri_local]),
                meta={"mesher": "box_mesh", "curved": False})


PAIR_MESH = two_boxes()
PAIR = {1: get_material("steel"), 2: get_material("steel")}


def slide(duration="0.4 ms", backend="auto", load="pressure", contact=True, **kw) -> StudySpec:
    """The block of the finding in small: pressed on, with a frictional contact, as an explicit event."""
    press = (PressureLoad(faces=F(8), magnitude="1 MPa", amplitude="press") if load == "pressure" else
             ForceLoad(faces=F(8), vector=(-1000.0, 0, 0), amplitude="press"))
    return StudySpec(name="pair", type="dynamic", materials=[MaterialAssignment(material="steel", bodies=BodiesById(ids=[1, 2]))],
                     contacts=[Contact(kind="frictional", faces_a=F(2), faces_b=F(7), friction=0.3)] if contact else [],
                     supports=[Fixed(faces=F(1))], loads=[press], amplitudes=[Amplitude(name="press", points=[(0, 0), ("0.02 ms", 1), (duration, 1)])],
                     transient={"duration": duration, "scheme": "explicit"}, solver=SolverOptions(backend=backend), **kw)


def slow_run(study) -> list:
    return [c for c in check_study(study, mesh=PAIR_MESH, materials=PAIR) if c.name == "explicit_run_time"]


def test_an_explicit_event_with_a_contact_on_calculix_is_named_with_its_time_and_the_way_round():
    """The check said YES with no word on time; CalculiX then chose a step of 4 ns and did 353 increments in 11.5 minutes of about
    100,000. With nonlinear.pressure = 'dead' the in-house engine ran the event in 18 s.

    That study had large deformation on, and the explicit engine refused its pressure. It takes it now (the pressure follows the
    surface), so the study of the finding stays in-house and needs no way round. An event still reaches CalculiX for what the
    explicit engine refuses and CalculiX takes: the 'full' integration preset here. (A temperature change, the example
    before, strains the bodies in-house now.)"""
    assert not slow_run(slide())  # at default settings the in-house engine takes the event
    heated = slide().model_copy(update={"loads": [*slide().loads, TemperatureChange(bodies=BodiesById(ids=[1, 2]), delta=10.0)]})
    assert not slow_run(heated)
    full = slide().model_copy(update={"solver": slide().solver.model_copy(update={"integration": "full"})})
    c, = slow_run(full)
    assert c.status == "warn" and "would run on CalculiX (solver.backend is 'auto')" in c.message
    assert "may take about 43 minutes" in c.message and "2.4e+04 time increments" in c.message and "smallest element height 1.8 mm" in c.message
    assert c.hint.startswith("The in-house explicit engine, which steps on the GPU, was passed over:") and "the explicit engine has one rule" in c.hint
    assert c.hint.endswith("Or shorten the event, or coarsen the smallest elements.")
    assert c.value == pytest.approx(2578, rel=0.01) and c.limit == 1800.0 and c.subject == "transient"


def test_the_way_round_is_the_backend_when_calculix_was_asked_for():
    c, = slow_run(slide(backend="ccx", load="force"))
    assert "would run on CalculiX and may take" in c.message and c.hint.startswith("Set solver.backend to 'auto' or 'inhouse'")


@pytest.mark.parametrize("study", [slide(duration="0.2 ms"), slide(contact=False), slide(load="force"), slide(backend="inhouse", load="force")])
def test_an_event_that_ends_in_time_or_runs_in_house_gets_no_word_on_time(study):
    assert not slow_run(study)


def test_the_time_of_an_explicit_calculix_run_follows_the_measured_run():
    """ccx_explicit_job.log of the block on a plate: Courant step 1.243e-8 s, step with the contact 3.93e-9 to 4.08e-9 s, and 353
    increments of 14,063 elements in 690 s."""
    lim = PreflightLimits()
    assert 1.243e-8 * lim.ccx_contact_step_factor == pytest.approx(4.0e-9, rel=0.03)
    assert 14063 * lim.ccx_explicit_seconds == pytest.approx(690 / 353, rel=0.03)
    assert lim.ccx_explicit_time_max == 1800.0


# ----------------------------------------------------------------------------------- a fluid far outside its property formulas
@pytest.mark.parametrize("environment", [
    {"fluid": "water", "air_temperature": "500 degC", "velocity": [1, 0, 0]},  # the correlations refused it: 'Ra must be zero or a positive number'
    {"fluid": "water", "air_temperature": 2000.0, "velocity": [1, 0, 0]},
    {"fluid": "air", "air_temperature": 3800.0, "velocity": [1, 0, 0]},
    {"fluid": "air", "air_temperature": 4000.0, "velocity": [30, 0, 0], "emissivity": 0.9},
])
def test_a_fluid_far_outside_its_formulas_is_named_and_the_check_does_not_stop(environment):
    """The check before a run raised from its estimate of the flow regime, so study.check gave no verdict at all."""
    study = bar(type="electronics_cooling", supports=[], loads=[], thermal=[{"kind": "internal_heat", "power": 2.0}], environment=environment)
    found = [c for c in check_study(study, mesh=MESH) if c.status in ("warn", "fail") and c.subject == "environment.air_temperature"]
    assert found and all(c.hint for c in found), [c.name for c in check_study(study, mesh=MESH)]
    assert {c.name for c in found} <= {"fluid_temperature_range", "temperature_plausible"}


def test_a_fluid_inside_its_formulas_still_gets_its_flow_regime():
    study = bar(type="electronics_cooling", supports=[], loads=[], thermal=[{"kind": "internal_heat", "power": 2.0}],
                environment={"air_temperature": "40 degC", "velocity": [1, 0, 0], "emissivity": 0.9})
    assert [c for c in check_study(study, mesh=MESH) if c.name == "flow_regime"]
