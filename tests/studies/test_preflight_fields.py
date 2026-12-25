"""Every field of a study and of a material, a senseless value for it, and what names that value before a run.

``TABLE`` is the record: one row per field of the contract (``fea.core.study``, ``fea.core.materials``). A row holds
the check that covers the field, the status it gives, and a study with a senseless value, which the test runs. A
field that is added to the contract makes ``test_every_field_has_a_row`` fail until it has a row here.
``scratch/fix_preflight/field_table.py`` prints the table for the report.
"""

from __future__ import annotations

import typing
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

import fea.core.study as contract
from fea.core.geometry import BodiesById, FacesById, GateReport, GeometryModel
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.studies.preflight import check_study

BAR = (0.2, 0.02, 0.02)  # box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
MESH = box_mesh(BAR, (10, 2, 2))
OTHER = GeometryModel(id="geo_b", name="b", source_path="b.step", source_sha256="0", length_unit="mm", unit_scale_to_m=1e-3, bodies=[], faces=[],
                      gate=GateReport(passed=True, checks=[]), brep_path="unused.brep", bbox=(0, 0, 0, 0.2, 0.02, 0.02))
REFUSED = "the contract refuses it"
CHOICE = "a fixed choice: the contract refuses anything else"
TEXT = "free text: no value is senseless"
GROUP = "a group of fields: see its own rows"

ONE = {"by": "id", "ids": [1]}
END = {"by": "id", "ids": [2]}
NOWHERE = {"by": "id", "ids": [99]}
FIXED = {"kind": "fixed", "faces": ONE}
TIP = {"kind": "force", "faces": END, "vector": [0, 0, -100]}
FILM = {"kind": "convection", "faces": ONE, "coefficient": 50.0, "ambient_temperature": "25 degC"}
WARM = {"kind": "heat_flow", "faces": END, "power": 5.0}
SINK = {"kind": "fixed_temperature", "faces": ONE, "temperature": 300.0}
EDGE = {"kind": "edge_displacement", "edges": {"faces_a": END, "faces_b": {"by": "id", "ids": [5]}}, "uz": 0}
MOMENT = {"kind": "moment", "faces": END, "vector": [0, 10, 0]}
FIELD = {"kind": "temperature_linear", "temperature": "80 degC", "gradient": [100, 0, 0]}
STORED = {"kind": "temperature_result", "result_id": "res_1"}
WALL = {"point": [0.25, 0, 0], "normal": [-1, 0, 0]}
RAMP = [{"name": "ramp", "points": [[0, 0], [0.001, 1]]}]
METAL = {"name": "metal", "youngs_modulus": 210e9, "poisson_ratio": 0.3, "density": 7850.0, "thermal_expansion": 12e-6, "conductivity": 50.0,
         "specific_heat": 460.0, "yield_strength": 250e6, "ultimate_strength": 400e6}


def study(**kw) -> StudySpec:
    return StudySpec(**{"name": "bar", "type": "static", "materials": [{"material": "steel"}], "supports": [FIXED], "loads": [TIP], **kw})


def heat(*conditions, **kw) -> StudySpec:
    return study(**{"type": "thermal", "supports": [], "loads": [], "thermal": list(conditions or (WARM, FILM)), **kw})


def warming(**kw) -> StudySpec:
    return heat(thermal_options={"transient": True, "initial_temperature": "25 degC"}, **{"transient": {"duration": 100.0}, **kw})


def event(**transient) -> StudySpec:
    return study(type="dynamic", loads=[{**TIP, "amplitude": "ramp"}], amplitudes=RAMP, transient={"duration": 0.001, **transient})


def load(**item) -> StudySpec:
    return study(loads=[item])


def cooled(**environment) -> StudySpec:
    return heat({"kind": "internal_heat", "power": 2.0}, type="electronics_cooling", environment={"emissivity": 0.9, **environment})


def metal(**kw) -> StudySpec:
    return study(materials=[{"material": {**METAL, **kw}}])


def nonlinear(**kw) -> StudySpec:
    return study(type="nonlinear_static", nonlinear=kw)


def contact(**kw) -> StudySpec:
    return study(contacts=[{"faces_a": {"by": "id", "ids": [3]}, "faces_b": {"by": "id", "ids": [4]}, **kw}])


def pushed(**kw) -> StudySpec:
    """An event with a start velocity instead of a load, unless the case gives other inputs."""
    return study(**{"type": "dynamic", "loads": [], "supports": [], "initial_velocity": [{"velocity": [5, 0, 0]}], "transient": {"duration": 0.02}, **kw})


def on_edge(**kw) -> StudySpec:
    return study(supports=[FIXED, {**EDGE, **kw}])


def on_ccx(spec: StudySpec) -> StudySpec:
    return spec.model_copy(update={"solver": contract.SolverOptions(backend="ccx")})


def shine(**kw) -> StudySpec:
    return heat(WARM, FILM, {"kind": "radiation", "emissivity": 0.9, "ambient_temperature": 293, "faces": ONE, **kw})


Row = tuple[str, str, Callable[[], Any] | None]
#: "Model.field": (check name or reason, status, a study with a senseless value in that field)
TABLE: dict[str, Row] = {
    "StudySpec.schema_version": ("schema_version", "fail", lambda: study(schema_version=99)),
    "StudySpec.name": ("study_name", "warn", lambda: study(name="  ")),
    "StudySpec.type": (CHOICE, "", lambda: study(type="statik")),
    "StudySpec.geometry_id": ("geometry_mismatch", "fail", lambda: study(geometry_id="geo_a")),
    "StudySpec.materials": ("material_missing", "fail", lambda: study(materials=[])),
    "StudySpec.supports": ("supports_present", "fail", lambda: study(supports=[])),
    "StudySpec.loads": ("loads_present", "fail", lambda: study(loads=[])),
    "StudySpec.thermal": ("thermal_conditions_present", "fail", lambda: study(type="thermal", supports=[], loads=[])),
    "StudySpec.contacts": ("contact_same_body", "fail", lambda: contact()),
    "StudySpec.amplitudes": ("amplitude_unused", "warn", lambda: study(amplitudes=RAMP)),
    "StudySpec.reference_temperature": ("temperature_plausible", "fail", lambda: study(type="thermal_stress", thermal=[SINK], reference_temperature=20)),
    "StudySpec.temperature_from": (REFUSED, "", lambda: study(type="thermal_stress", temperature_from="")),  # was the check temperature_from_empty
    "StudySpec.transient": ("time_options_present", "fail", lambda: warming(transient=None)),
    "StudySpec.environment": ("cooling_environment_present", "fail", lambda: heat({"kind": "internal_heat", "power": 2.0}, type="electronics_cooling")),
    "StudySpec.assumptions": (TEXT, "", None),
    **{f"StudySpec.{name}": (GROUP, "", None) for name in ("mesh", "solver", "modal", "buckling", "nonlinear", "thermal_options")},
    "Fixed.faces": ("unknown_face", "fail", lambda: study(supports=[{**FIXED, "faces": NOWHERE}])),
    "Displacement.faces": ("unknown_face", "fail", lambda: study(supports=[FIXED, {"kind": "displacement", "ux": 0, "faces": NOWHERE}])),
    **{f"Displacement.{u}": ("displacement_magnitude", "warn", lambda u=u: study(supports=[FIXED, {"kind": "displacement", "faces": END, u: 0.5}]))
       for u in ("ux", "uy", "uz")},
    "Displacement.amplitude": ("amplitude_reference", "fail", lambda: study(supports=[FIXED, {"kind": "displacement", "faces": END, "ux": 0, "amplitude": ""}])),
    "Frictionless.faces": ("unknown_face", "fail", lambda: study(supports=[FIXED, {"kind": "frictionless", "faces": NOWHERE}])),
    "EdgeDisplacement.edges": ("edge_not_found", "fail", lambda: on_edge(edges={"faces_a": ONE, "faces_b": END})),
    **{f"EdgeDisplacement.{u}": ("displacement_magnitude", "warn", lambda u=u: on_edge(**{u: 0.5})) for u in ("ux", "uy", "uz")},
    "EdgeDisplacement.amplitude": ("amplitude_reference", "fail", lambda: on_edge(amplitude="")),
    "ForceLoad.faces": ("unknown_face", "fail", lambda: load(**{**TIP, "faces": NOWHERE})),
    "ForceLoad.vector": ("load_magnitude", "warn", lambda: load(**{**TIP, "vector": [0, 0, -1e8]})),
    "ForceLoad.amplitude": ("amplitude_reference", "fail", lambda: load(**{**TIP, "amplitude": ""})),
    "PressureLoad.faces": ("unknown_face", "fail", lambda: load(kind="pressure", magnitude=1e5, faces=NOWHERE)),
    "PressureLoad.magnitude": ("pressure_magnitude", "warn", lambda: load(kind="pressure", magnitude=2, faces=END)),
    "PressureLoad.amplitude": ("amplitude_reference", "fail", lambda: load(kind="pressure", magnitude=1e5, faces=END, amplitude="")),
    "MomentLoad.faces": ("unknown_face", "fail", lambda: load(**{**MOMENT, "faces": NOWHERE})),
    "MomentLoad.vector": ("load_magnitude", "warn", lambda: load(**{**MOMENT, "vector": [0, 10000, 0]})),
    "MomentLoad.amplitude": ("amplitude_reference", "fail", lambda: load(**{**MOMENT, "amplitude": ""})),
    "Gravity.acceleration": ("gravity_magnitude", "warn", lambda: load(kind="gravity", acceleration=[0, 0, -9810])),
    "Gravity.amplitude": ("amplitude_reference", "fail", lambda: load(kind="gravity", amplitude="")),
    "TemperatureChange.bodies": ("unknown_body", "fail", lambda: load(kind="temperature_change", delta=50, bodies=NOWHERE)),
    "TemperatureChange.delta": ("temperature_change_range", "fail", lambda: load(kind="temperature_change", delta=-400)),
    "TemperatureChange.amplitude": ("amplitude_reference", "fail", lambda: load(kind="temperature_change", delta=50, amplitude="")),
    "LinearTemperature.bodies": ("unknown_body", "fail", lambda: load(**{**FIELD, "bodies": NOWHERE})),
    "LinearTemperature.point": ("temperature_field_range", "fail", lambda: load(**{**FIELD, "point": [200, 0, 0]})),
    "LinearTemperature.temperature": ("temperature_plausible", "fail", lambda: load(**{**FIELD, "temperature": 80})),
    "LinearTemperature.gradient": ("temperature_field_range", "warn", lambda: load(**{**FIELD, "gradient": [100_000, 0, 0]})),
    "LinearTemperature.amplitude": ("amplitude_reference", "fail", lambda: load(**{**FIELD, "amplitude": ""})),
    "TemperatureFromResult.result_id": (REFUSED, "", lambda: load(**{**STORED, "result_id": " "})),  # was the check temperature_from_empty
    "TemperatureFromResult.time": ("temperature_result_time", "fail", lambda: load(**{**STORED, "time": -1})),
    "TemperatureFromResult.bodies": ("unknown_body", "fail", lambda: load(**{**STORED, "bodies": NOWHERE})),
    "TemperatureFromResult.amplitude": ("amplitude_reference", "fail", lambda: load(**{**STORED, "amplitude": ""})),
    "FixedTemperature.faces": ("unknown_face", "fail", lambda: heat(WARM, {**SINK, "faces": NOWHERE})),
    "FixedTemperature.temperature": ("temperature_plausible", "fail", lambda: heat(WARM, {**SINK, "temperature": 25})),
    "HeatFlow.faces": ("unknown_face", "fail", lambda: heat({**WARM, "faces": NOWHERE}, FILM)),
    "HeatFlow.power": ("heat_balance", "fail", lambda: heat({**WARM, "power": -50}, FILM)),
    "HeatFlow.amplitude": ("amplitude_reference", "fail", lambda: warming(thermal=[{**WARM, "amplitude": ""}, FILM])),
    "HeatFluxLoad.faces": ("unknown_face", "fail", lambda: heat({"kind": "heat_flux", "flux": 1e4, "faces": NOWHERE}, FILM)),
    "HeatFluxLoad.flux": ("heat_balance", "warn", lambda: heat({"kind": "heat_flux", "flux": 1e7, "faces": END}, FILM)),
    "HeatFluxLoad.amplitude": ("amplitude_reference", "fail", lambda: warming(thermal=[{"kind": "heat_flux", "flux": 1e4, "faces": END, "amplitude": ""}, FILM])),
    "Convection.faces": ("unknown_face", "fail", lambda: heat(WARM, {**FILM, "faces": NOWHERE})),
    "Convection.coefficient": ("film_coefficient_range", "warn", lambda: heat(WARM, {**FILM, "coefficient": 1e7})),
    "Convection.ambient_temperature": ("temperature_plausible", "fail", lambda: heat(WARM, {**FILM, "ambient_temperature": 25})),
    "Radiation.faces": ("unknown_face", "fail", lambda: heat(WARM, FILM, {"kind": "radiation", "emissivity": 0.9, "ambient_temperature": 293, "faces": NOWHERE})),
    "Radiation.emissivity": (REFUSED, "", lambda: heat(WARM, {"kind": "radiation", "emissivity": 90, "ambient_temperature": 293, "faces": ONE})),
    "Radiation.ambient_temperature": ("temperature_plausible", "fail",
                                      lambda: heat(WARM, FILM, {"kind": "radiation", "emissivity": 0.9, "ambient_temperature": 25, "faces": END})),
    "Radiation.view_factor": (REFUSED, "", lambda: shine(view_factor=40)),
    "InternalHeat.bodies": ("unknown_body", "fail", lambda: heat({"kind": "internal_heat", "power": 5, "bodies": NOWHERE}, FILM)),
    "InternalHeat.power": ("heat_balance", "warn", lambda: heat({"kind": "internal_heat", "power": 5000}, FILM)),
    "InternalHeat.amplitude": ("amplitude_reference", "fail", lambda: warming(thermal=[{"kind": "internal_heat", "power": 5, "amplitude": ""}, FILM])),
    "Contact.faces_a": ("unknown_face", "fail", lambda: contact(faces_a=NOWHERE)),
    "Contact.faces_b": ("unknown_face", "fail", lambda: contact(faces_b=NOWHERE)),
    "Contact.friction": ("contact_friction", "warn", lambda: contact(kind="frictional", friction=30)),
    # 2e-4 is the resistance of a joint of 5000 W/(m^2 K), typed where the conductance belongs
    "Contact.conductance": ("contact_conductance_range", "warn", lambda: heat(contacts=[{"faces_a": ONE, "faces_b": END, "conductance": 2e-4}])),
    "Amplitude.name": ("amplitude_name", "fail", lambda: study(amplitudes=[{"name": "", "points": [[0, 0], [1, 1]]}])),
    "Amplitude.points": ("amplitude_points", "fail", lambda: study(amplitudes=[{"name": "a", "points": [[1, 0], [0, 1]]}])),
    "MaterialAssignment.bodies": ("unknown_body", "fail", lambda: study(materials=[{"material": "steel", "bodies": {"by": "id", "ids": [1, 9]}}])),
    "MaterialAssignment.material": ("material_unknown", "fail", lambda: study(materials=[{"material": "unobtainium"}])),
    "LocalSize.faces": ("unknown_face", "fail", lambda: study(mesh={"refinements": [{"faces": NOWHERE, "size": 0.001}]})),
    "LocalSize.size": ("mesh_recipe", "fail", lambda: study(mesh={"refinements": [{"faces": END, "size": -1}]})),
    "MeshRecipe.size": ("mesh_recipe", "fail", lambda: study(mesh={"size": 0})),
    "MeshRecipe.min_size": ("mesh_recipe", "fail", lambda: study(mesh={"min_size": 0.01, "size": 0.005})),
    "MeshRecipe.elements_per_circle": ("mesh_recipe", "fail", lambda: study(mesh={"elements_per_circle": 2})),
    "MeshRecipe.refinements": (GROUP, "", None),
    "MeshRecipe.threads": ("mesh_recipe", "fail", lambda: study(mesh={"threads": 0})),
    "MeshRecipe.elements_through_thickness": ("mesh_recipe", "warn", lambda: study(mesh={"elements_through_thickness": 500})),
    "MeshRecipe.point_sizes": (GROUP, "", None),
    "PointSize.point": ("mesh_recipe", "warn", lambda: study(mesh={"point_sizes": [{"point": [200, 0, 0], "size": 0.001}]})),
    "PointSize.size": ("mesh_recipe", "warn", lambda: study(mesh={"point_sizes": [{"point": [0, 0, 0], "size": 1}]})),
    "PointSize.radius": ("mesh_recipe", "warn", lambda: study(mesh={"point_sizes": [{"point": [0, 0, 0], "size": 1e-4, "radius": 5}]})),
    "MeshRecipe.envelope": ("mesh_recipe", "warn", lambda: study(mesh={"envelope": 0.1})),
    "MeshRecipe.extra": ("mesh_recipe", "warn", lambda: study(mesh={"extra": {"wall_thicknes": 0.002}})),
    "SolverOptions.linear_solver": ("solver_options", "fail", lambda: study(solver={"linear_solver": "nonsense"})),
    "SolverOptions.tolerance": ("solver_options", "fail", lambda: study(solver={"tolerance": 0})),
    "SolverOptions.threads": ("solver_options", "fail", lambda: study(solver={"threads": 100000})),
    "SolverOptions.extra": ("solver_options", "warn", lambda: study(solver={"extra": {"nonsense": 1}})),
    "ModalOptions.n_modes": ("mode_count", "fail", lambda: study(type="modal", loads=[], modal={"n_modes": 100000})),
    "ModalOptions.min_frequency": ("modal_range", "fail", lambda: study(type="modal", loads=[], modal={"min_frequency": -5})),
    "ModalOptions.max_frequency": ("modal_range", "fail", lambda: study(type="modal", loads=[], modal={"max_frequency": 0})),
    "BucklingOptions.n_modes": ("mode_count", "fail", lambda: study(type="buckling", buckling={"n_modes": 100000})),
    "BucklingOptions.accuracy": ("buckling_accuracy", "fail", lambda: study(type="buckling", buckling={"accuracy": 5})),
    "NonlinearOptions.initial_increment": ("increment_options", "fail", lambda: nonlinear(initial_increment=0)),
    "NonlinearOptions.min_increment": ("increment_options", "fail", lambda: nonlinear(min_increment=0.5)),
    "NonlinearOptions.max_increment": ("increment_options", "fail", lambda: nonlinear(max_increment=2)),
    "NonlinearOptions.max_increments": ("increment_options", "fail", lambda: nonlinear(max_increments=2)),
    "NonlinearOptions.residual_tolerance": ("nonlinear_tolerance", "warn", lambda: nonlinear(residual_tolerance=0.5)),
    "NonlinearOptions.correction_tolerance": ("nonlinear_tolerance", "warn", lambda: nonlinear(correction_tolerance=0.5)),
    "NonlinearOptions.max_iterations": ("nonlinear_tolerance", "warn", lambda: nonlinear(max_iterations=1)),
    "TransientOptions.duration": ("transient_options", "fail", lambda: event(duration=0)),
    "TransientOptions.initial_increment": ("transient_options", "fail", lambda: event(initial_increment=-1e-5)),
    "TransientOptions.output_interval": ("transient_options", "fail", lambda: event(output_interval=0)),
    "TransientOptions.rayleigh_alpha": ("damping_magnitude", "warn", lambda: event(rayleigh_alpha=1e7)),
    "TransientOptions.rayleigh_beta": ("damping_magnitude", "warn", lambda: event(rayleigh_beta=0.02)),
    "ThermalOptions.initial_temperature": ("temperature_plausible", "fail",
                                           lambda: warming().model_copy(update={"thermal_options": contract.ThermalOptions(transient=True, initial_temperature=25)})),
    "CoolingEnvironment.air_temperature": ("temperature_plausible", "fail", lambda: cooled(air_temperature=25)),
    "CoolingEnvironment.pressure": ("air_pressure_range", "warn", lambda: cooled(pressure=101.3)),
    "CoolingEnvironment.gravity": ("gravity_magnitude", "warn", lambda: cooled(gravity=[0, 0, -9810])),
    "CoolingEnvironment.velocity": ("fluid_speed", "warn", lambda: cooled(velocity=[2000, 0, 0])),
    "CoolingEnvironment.surroundings_temperature": ("temperature_plausible", "fail", lambda: cooled(surroundings_temperature=25)),
    "CoolingEnvironment.emissivity": (REFUSED, "", lambda: cooled(emissivity=90)),
    "CoolingEnvironment.faces": ("unknown_face", "fail", lambda: cooled(faces=NOWHERE)),
    "CoolingEnvironment.critical_reynolds": ("critical_reynolds_range", "warn", lambda: cooled(critical_reynolds=5, velocity=[2, 0, 0])),
    **{f"StudySpec.{name}": (GROUP, "", None) for name in ("initial_velocity", "rigid_walls", "general_contact")},
    "InitialVelocity.bodies": ("unknown_body", "fail", lambda: pushed(initial_velocity=[{"velocity": [5, 0, 0], "bodies": NOWHERE}])),
    "InitialVelocity.velocity": ("start_speed", "warn", lambda: pushed(initial_velocity=[{"velocity": [5000, 0, 0]}])),
    "InitialVelocity.angular_velocity": ("start_speed", "warn", lambda: pushed(initial_velocity=[{"angular_velocity": [0, 0, 1e5]}])),
    "InitialVelocity.about": ("start_speed", "warn", lambda: pushed(initial_velocity=[{"angular_velocity": [0, 0, 100], "about": [200, 0, 0]}])),
    "RigidWall.name": (TEXT, "", None),
    "RigidWall.point": ("rigid_wall_reach", "warn", lambda: pushed(rigid_walls=[{**WALL, "point": [250, 0, 0]}])),
    "RigidWall.normal": ("rigid_wall_side", "fail", lambda: pushed(rigid_walls=[{**WALL, "normal": [1, 0, 0]}])),
    "RigidWall.velocity": ("start_speed", "warn", lambda: pushed(rigid_walls=[{**WALL, "velocity": [-5000, 0, 0]}])),
    "RigidWall.friction": ("contact_friction", "warn", lambda: pushed(rigid_walls=[{**WALL, "friction": 30}])),
    "GeneralContact.friction": ("contact_friction", "warn", lambda: pushed(general_contact={"friction": 30})),
    "GeneralContact.bodies": ("unknown_body", "fail", lambda: pushed(general_contact={"bodies": NOWHERE})),
    "Material.name": (TEXT, "", None),
    "Material.source": (TEXT, "", None),
    "Material.youngs_modulus": ("material_plausible", "warn", lambda: metal(youngs_modulus=210)),
    "Material.poisson_ratio": (REFUSED, "", lambda: metal(poisson_ratio=0.5)),
    "Material.density": ("material_plausible", "warn", lambda: metal(density=7.85)),
    "Material.thermal_expansion": ("material_plausible", "warn", lambda: metal(thermal_expansion=12)),
    "Material.conductivity": ("material_plausible", "warn", lambda: metal(conductivity=5e4)),
    "Material.specific_heat": ("material_plausible", "warn", lambda: metal(specific_heat=0.46)),
    "Material.yield_strength": ("material_plausible", "warn", lambda: metal(yield_strength=250)),
    "Material.ultimate_strength": ("material_plausible", "warn", lambda: metal(ultimate_strength=400)),
    "Material.plastic_curve": ("material_plausible", "warn", lambda: metal(plastic_curve=[[250e6, 0], [400e6, 20]])),
    "Material.reference_temperature": ("temperature_plausible", "warn", lambda: metal(reference_temperature=20)),
}


def contract_fields() -> dict[str, Any]:
    """Every field of every model a study can hold, "Model.field": its annotation, found by walking from ``StudySpec``."""
    out: dict[str, Any] = {}
    seen: set[type] = set()

    def walk(annotation: Any) -> None:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if annotation in seen or annotation.__module__ not in (contract.__name__, Material.__module__):
                return  # the selectors belong to the geometry contract and are covered by "faces" and "bodies"
            seen.add(annotation)
            for name, info in annotation.model_fields.items():
                out[f"{annotation.__name__}.{name}"] = info.annotation
                walk(info.annotation)
        for inner in typing.get_args(annotation):
            walk(inner)

    walk(StudySpec)
    return out


FIELDS = contract_fields()


def is_choice(annotation: Any) -> bool:
    """A yes/no switch or a fixed list of words (None allowed)."""
    parts = [a for a in typing.get_args(annotation) if a is not type(None)] if typing.get_origin(annotation) is not typing.Literal else []
    return annotation is bool or typing.get_origin(annotation) is typing.Literal or bool(parts) and all(is_choice(a) for a in parts)


def test_every_field_has_a_row():
    missing = [f for f, annotation in FIELDS.items() if f not in TABLE and not is_choice(annotation)]
    assert not missing, f"new fields of the contract without a senseless value and a check that names it: {missing}"
    assert not set(TABLE) - set(FIELDS), "rows of fields that are gone"


@pytest.mark.parametrize("name", [f for f, row in TABLE.items() if row[2] is not None])
def test_a_senseless_value_is_named_before_the_run(name):
    check, status, build = TABLE[name]
    if check in (REFUSED, CHOICE):
        with pytest.raises(ValidationError):
            build()
        return
    spec = build()
    given = OTHER if check == "geometry_mismatch" else None
    found = [c for c in check_study(spec, mesh=MESH, geometry=given) if c.name == check and c.status in ("fail", "warn")]
    assert status in [c.status for c in found], [(c.name, c.status, c.message) for c in found]
    assert all(c.message and c.hint for c in found)
    if check not in ("supports_present", "loads_present", "thermal_conditions_present", "time_options_present"):  # nothing there to point at
        assert any(c.subject for c in found), name


@pytest.mark.parametrize("build", [study, heat, warming, event, cooled, metal, nonlinear, lambda: study(type="modal", loads=[]),
                                   lambda: study(type="buckling", loads=[{**TIP, "vector": [-100, 0, 0]}]), on_edge, shine,
                                   lambda: load(**MOMENT), lambda: on_ccx(load(**FIELD)), lambda: on_ccx(load(**STORED)), pushed,
                                   lambda: pushed(rigid_walls=[WALL], general_contact={"friction": 0.2}, transient={"duration": 0.02, "scheme": "explicit"}),
                                   lambda: cooled(critical_reynolds=1e5, velocity=[2, 0, 0]),
                                   lambda: nonlinear(residual_tolerance=0.005, correction_tolerance=0.01, max_iterations=20, pressure="dead", arc_length=True),
                                   lambda: study(mesh={"envelope": 1e-4, "point_sizes": [{"point": [0, 0, 0], "size": 0.001, "radius": 0.01}]})])
def test_the_studies_the_rows_start_from_are_sound(build):
    assert not [(c.name, c.message) for c in check_study(build(), mesh=MESH) if c.status in ("fail", "warn")]


def test_bodies_and_faces_given_by_id_exist():
    assert MESH.body_ids().tolist() == [1] and BodiesById(**{"ids": [1]}).ids == FacesById(**ONE).ids
