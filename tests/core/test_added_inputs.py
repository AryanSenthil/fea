"""The inputs added to the contract after studies were stored: old dumps stay the same bytes, every selector is
resolved, an input that a study type could only ignore is refused, and an engine can ask what it does not know."""

import json
import math

import pytest
from pydantic import ValidationError

from fea.core.errors import NotSupportedError
from fea.core.geometry import EdgesBetween, FaceInfo
from fea.core.results import BodyMean, FieldSelection, ValueAtPoint
from fea.core.study import (
    NONLINEAR_CONTROLS,
    Contact,
    CoolingEnvironment,
    InitialVelocity,
    MeshRecipe,
    MomentLoad,
    NonlinearOptions,
    PointSize,
    Radiation,
    RigidWall,
    StudySpec,
    added_inputs,
    is_resolved,
    refuse_unhandled,
    resolve_study,
)

F1, F2 = {"by": "id", "ids": [1]}, {"by": "id", "ids": [2]}
TOP = {"by": "extreme", "direction": [0, 0, 1]}


def study(kind="static", **changes) -> StudySpec:
    base = {"name": "s", "type": kind, "materials": [{"material": "steel"}]}
    if kind in ("dynamic", "quasi_static"):
        base["transient"] = {"duration": 1.0}
    return StudySpec.model_validate({**base, **changes})


#: Every added input away from its default, with the study type it is for, keyed by its name in ``added_inputs``.
USED = {
    "loads.moment": ("static", {"loads": [{"kind": "moment", "faces": F1, "vector": [0, 0, "12 N*m"]}]}),
    "loads.temperature_linear": ("static", {"loads": [{"kind": "temperature_linear", "temperature": "40 degC", "gradient": [0, 0, "5 K/mm"]}]}),
    "loads.temperature_result": ("static", {"loads": [{"kind": "temperature_result", "result_id": "res_1"}]}),
    "supports.edge_displacement": ("static", {"supports": [{"kind": "edge_displacement", "edges": {"faces_a": F1, "faces_b": F2}, "uz": 0}]}),
    "thermal.view_factor": ("thermal", {"thermal": [{"kind": "radiation", "faces": F1, "emissivity": 0.8, "ambient_temperature": 300, "view_factor": 0.5}]}),
    "initial_velocity": ("dynamic", {"initial_velocity": [{"velocity": [0, 0, -5], "angular_velocity": [0, "60 rpm", 0]}]}),
    "rigid_walls": ("dynamic", {"rigid_walls": [{"point": [0, 0, 0], "normal": [0, 0, 2]}]}),
    "general_contact": ("dynamic", {"general_contact": {"friction": 0.2}}),
    "nonlinear.residual_tolerance": ("nonlinear_static", {"nonlinear": {"residual_tolerance": 1e-6}}),
    "nonlinear.correction_tolerance": ("nonlinear_static", {"nonlinear": {"correction_tolerance": 1e-4}}),
    "nonlinear.max_iterations": ("nonlinear_static", {"nonlinear": {"max_iterations": 30}}),
    "nonlinear.arc_length": ("nonlinear_static", {"nonlinear": {"arc_length": True}}),
    "nonlinear.load_stiffness": ("nonlinear_static", {"nonlinear": {"load_stiffness": "full"}}),
    "nonlinear.pressure": ("nonlinear_static", {"nonlinear": {"pressure": "dead"}}),
    "environment.critical_reynolds": ("electronics_cooling", {"environment": {"critical_reynolds": 1e5}}),
    "contacts.conductance": ("thermal", {"contacts": [{"faces_a": F1, "faces_b": F2, "conductance": "5 kW/(m^2*K)"}]}),
}


def test_a_study_that_uses_none_of_them_dumps_as_before():
    """The exact text a study dumped to before the fields existed; ids are hashes of this text."""
    old = ('{"schema_version":1,"name":"s","type":"static","geometry_id":null,"materials":[{"bodies":{"by":"all"},"material":"steel"}],'
           '"supports":[],"loads":[],"thermal":[],"contacts":[],"amplitudes":[],"reference_temperature":293.15,"temperature_from":null,'
           '"mesh":{"fidelity":"accurate","size":null,"min_size":null,"elements_per_circle":null,"refinements":[],"curved":true,'
           '"conformal_interfaces":true,"deterministic":true,"threads":null,"elements_through_thickness":null,"extra":{}},'
           '"solver":{"backend":"auto","device":"auto","precision":"mixed","integration":"standard","linear_solver":null,"tolerance":1e-10,'
           '"threads":null,"ccx_build":"multisolver","extra":{}},"modal":{"n_modes":6,"min_frequency":null,"max_frequency":null},'
           '"buckling":{"n_modes":3,"accuracy":1e-6},"nonlinear":{"large_deformation":true,"plasticity":true,"initial_increment":0.1,'
           '"min_increment":1e-6,"max_increment":1.0,"max_increments":500},"transient":null,"thermal_options":{"transient":false,'
           '"initial_temperature":293.15},"environment":null,"assumptions":[]}')
    assert json.loads(study().model_dump_json()) == json.loads(old)
    assert list(study().model_dump()) == list(json.loads(old))
    assert added_inputs(study()) == {}
    assert "critical_reynolds" not in CoolingEnvironment().model_dump()
    assert "view_factor" not in Radiation(faces=F1, emissivity=0.5, ambient_temperature=300).model_dump()
    assert "conductance" not in Contact(faces_a=F1, faces_b=F2).model_dump()
    assert "perimeter" not in FaceInfo(id=1, body=1, surface_type="plane", area=1, centroid=(0, 0, 0), bbox=(0,) * 6).model_dump()


@pytest.mark.parametrize("name", USED)
def test_every_added_input_is_dumped_read_back_and_named(name):
    kind, given = USED[name]
    spec = study(kind, **given)
    assert list(added_inputs(spec)) == [name]
    again = StudySpec.model_validate_json(spec.model_dump_json())
    assert again == spec and list(added_inputs(again)) == [name]
    refuse_unhandled(spec, "engine X", handled=[name])
    with pytest.raises(NotSupportedError, match="engine X cannot use") as e:
        refuse_unhandled(spec, "engine X", handled=[n for n in USED if n != name])
    assert e.value.details == {"engine": "engine X", "inputs": [name]}


def test_the_mesh_fields_are_dumped_only_when_used():
    assert {"point_sizes", "envelope"} & set(MeshRecipe().model_dump()) == set()
    recipe = MeshRecipe(point_sizes=[{"point": ["1 mm", 0, 0], "size": "0.2 mm", "radius": "1 mm"}], envelope="0.05 mm")
    assert recipe.point_sizes[0] == PointSize(point=(0.001, 0, 0), size=0.0002, radius=0.001) and recipe.envelope == pytest.approx(5e-5)
    assert MeshRecipe.model_validate_json(recipe.model_dump_json()) == recipe
    for bad in ({"point_sizes": [{"point": [0, 0, 0], "size": 0}]}, {"envelope": -1}, {"point_sizes": [{"point": [0, 0, 0], "size": 1, "radius": 0}]}):
        with pytest.raises(ValidationError):
            MeshRecipe.model_validate(bad)


def test_every_new_selector_is_resolved():
    spec = study("dynamic", supports=[{"kind": "edge_displacement", "edges": {"faces_a": TOP, "faces_b": F2, "near": ["1 mm", 0, 0]}, "ux": 0}],
                 loads=[{"kind": "moment", "faces": TOP, "vector": [1, 0, 0]}, {"kind": "temperature_linear", "temperature": 300}],
                 initial_velocity=[{"velocity": [1, 0, 0]}], general_contact={})
    done = resolve_study(spec, lambda sel: [7] if sel.by != "id" else sel.ids, lambda sel: [2, 1])
    assert not is_resolved(spec) and is_resolved(done)
    edge = done.supports[0].edges
    assert (edge.faces_a.ids, edge.faces_b.ids, edge.near) == ([7], [2], (0.001, 0.0, 0.0))
    assert done.initial_velocity[0].bodies.ids == done.general_contact.bodies.ids == done.loads[1].bodies.ids == [1, 2]
    for change in ({"initial_velocity": spec.initial_velocity}, {"general_contact": spec.general_contact}, {"supports": spec.supports}):
        assert not is_resolved(done.model_copy(update=change)), change


@pytest.mark.parametrize("name", [n for n, (kind, _) in USED.items() if kind in ("dynamic", "nonlinear_static")])
def test_an_input_the_study_type_could_only_ignore_is_refused(name):
    kind, given = USED[name]
    for other in ("static", "modal", "buckling", "thermal"):
        with pytest.raises(ValidationError, match=f"{name} has no meaning in a {other} study"):
            study(other, **given)
    if name in ("initial_velocity", "nonlinear.arc_length"):
        with pytest.raises(ValidationError, match="no meaning"):
            study("quasi_static", **given)


@pytest.mark.parametrize(("name", "key"), [("initial_velocity", "explicit_initial_velocity"), ("rigid_walls", "explicit_rigid_walls"),
                                           ("general_contact", "explicit_general_contact"), ("nonlinear.pressure", "nl_pressure"),
                                           ("nonlinear.arc_length", "nl_arc_length"), ("nonlinear.max_iterations", "ccx_max_iterations"),
                                           ("nonlinear.residual_tolerance", "nl_residual_tolerance")])
def test_an_input_given_here_and_as_an_older_key_is_refused(name, key):
    kind, given = USED[name]
    with pytest.raises(ValidationError, match="give it once"):
        study(kind, **given, solver={"extra": {key: 1}})
    assert study(kind, solver={"extra": {key: 1}}).solver.extra == {key: 1}  # the older key alone still works


def test_wrong_values_are_refused():
    for bad in ({"supports": [{"kind": "edge_displacement", "edges": {"faces_a": F1, "faces_b": F2}}]},  # holds nothing
                {"loads": [{"kind": "moment", "faces": F1, "vector": [0, 0, "5 N"]}]},  # a force
                {"loads": [{"kind": "temperature_linear", "temperature": -5}]},  # below absolute zero
                {"loads": [{"kind": "moment", "faces": F1, "vector": [0, 0, 1], "amplitude": "none"}]},
                {"thermal": [{"kind": "radiation", "faces": F1, "emissivity": 0.8, "ambient_temperature": 300, "view_factor": 0}]}):
        with pytest.raises(ValidationError):
            study(**bad)
    with pytest.raises(ValidationError, match="temperature_from"):
        study("thermal_stress", loads=[{"kind": "temperature_linear", "temperature": 300}])
    with pytest.raises(ValidationError, match="zero vector"):
        RigidWall(point=(0, 0, 0), normal=(0, 0, 0))
    with pytest.raises(ValidationError, match="angular_velocity"):
        InitialVelocity(about=(0, 0, 0))
    with pytest.raises(ValidationError, match="unique"):
        study("dynamic", rigid_walls=[{"name": "a", "point": [0, 0, 0], "normal": [0, 0, 1]}] * 2)
    assert MomentLoad(faces=F1, vector=(0, 0, "12 N*mm")).vector[2] == pytest.approx(0.012)
    assert InitialVelocity(angular_velocity=(0, 0, "60 rpm")).angular_velocity[2] == pytest.approx(2 * math.pi)


def test_a_contact_conductance_is_for_the_study_types_that_solve_temperatures():
    """Heat per area and per kelvin across a joint. A study type with no temperatures could only ignore it, so it is refused there."""
    joint = {"faces_a": F1, "faces_b": F2, "conductance": "0.2 W/(cm^2*K)"}
    for kind in ("thermal", "thermal_stress", "electronics_cooling"):
        assert study(kind, contacts=[joint]).contacts[0].conductance == pytest.approx(2000.0)  # W/(m^2 K)
    for kind in ("static", "modal", "buckling", "nonlinear_static", "dynamic", "quasi_static"):
        with pytest.raises(ValidationError, match=f"contacts.conductance has no meaning in a {kind} study"):
            study(kind, contacts=[joint])
        assert study(kind, contacts=[{"faces_a": F1, "faces_b": F2}]).contacts[0].conductance is None  # a contact without one is as before
    for bad in (0, -5.0, "5 W/m^2", "0 W/(m^2*K)", math.inf):  # nothing, less than nothing, a flux, no number
        with pytest.raises(ValidationError):
            Contact(faces_a=F1, faces_b=F2, conductance=bad)
    assert Contact(kind="frictionless", faces_a=F1, faces_b=F2, conductance=800).conductance == 800.0  # any kind of contact may give one
    # The description promises a use only where a solver has one. A thermal stress study takes the field, so that the solvers
    # can refuse it by name (tests/studies/test_run_thermal_contact.py); the text said it was used there.
    said = Contact.model_fields["conductance"].description
    assert "in thermal and electronics_cooling studies" in said and "thermal, thermal_stress and" not in said
    assert "A thermal_stress study accepts the field and every solver refuses it by name for now." in said


def test_effective_emissivity_is_that_of_the_opening_of_a_grey_cavity():
    full = Radiation(faces=F1, emissivity=0.37, ambient_temperature=300)
    assert full.effective_emissivity == 0.37  # the same number, not one that went through a division
    half = Radiation(faces=F1, emissivity=0.8, ambient_temperature=300, view_factor=0.5)
    assert half.effective_emissivity == pytest.approx(1 / (0.25 + 2.0))
    black = Radiation(faces=F1, emissivity=1.0, ambient_temperature=300, view_factor=0.3)
    assert black.effective_emissivity == pytest.approx(0.3)  # a black face loses exactly the share it sees


def test_the_nonlinear_controls_are_listed():
    before = {"large_deformation", "plasticity", "initial_increment", "min_increment", "max_increment", "max_increments"}
    assert set(NonlinearOptions.model_fields) - before == set(NONLINEAR_CONTROLS)


def test_field_selections():
    from pydantic import TypeAdapter

    read = TypeAdapter(FieldSelection).validate_python
    assert read({"kind": "value_at_point", "field": "velocity", "component": "z", "point": ["1 mm", 0, 0], "time": "2 ms"}) == ValueAtPoint(
        field="velocity", component="z", point=(0.001, 0, 0), time=0.002)
    assert read({"kind": "body_mean", "field": "temperature"}) == BodyMean(field="temperature")
    for bad in ({"field": "velocity"}, {"field": "temperature", "component": "x"}, {"field": "stress", "component": "x"}):
        with pytest.raises(ValidationError):
            read({"kind": "body_mean", **bad})
    assert EdgesBetween(faces_a=F1, faces_b=F2).near is None


def test_the_wall_setting_says_what_it_counts_from():
    """It had no description, so a schema reader could not know that it alone can leave a thin wall with one element."""
    text = MeshRecipe.model_json_schema()["properties"]["elements_through_thickness"]["description"]
    assert "mesh.extra.wall_thickness when given, else an estimate" in text and "only make the elements smaller" in text
