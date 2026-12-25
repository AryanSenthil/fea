"""Preflight for electronics cooling: a well-posed study passes, and each check fires on a study built to break it."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from fea.core.geometry import BodyInfo, FaceInfo, FacesById, FacesByPlane, GateReport, GeometryModel
from fea.core.materials import Material
from fea.core.mesh import TET_FACES, Mesh, boundary_tris
from fea.core.study import (
    Contact,
    Convection,
    CoolingEnvironment,
    Fixed,
    FixedTemperature,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    Radiation,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.describe import StudyFacts, cooled_face_ids
from fea.studies.preflight import PreflightLimits, blocking, check_study

SIZE = (0.1, 0.06, 0.02)  # m; faces x0 1, x1 2, y0 3, y1 4, z0 5, z1 6, as in box_mesh
MESH = box_mesh(SIZE, (10, 6, 3))


def F(*ids):
    return FacesById(ids=list(ids))


def box_geometry(size=SIZE, *, hole: float | None = None) -> GeometryModel:
    """A box as a CAD model without a CAD kernel; ``hole`` adds face 7, a hole of that radius along Z."""
    faces = []
    for axis in range(3):
        for side in range(2):
            low, high, normal = [0.0] * 3, list(size), [0.0] * 3
            low[axis] = high[axis] = side * size[axis]
            normal[axis] = 2.0 * side - 1.0
            faces.append(FaceInfo(id=2 * axis + side + 1, body=1, surface_type="plane", area=math.prod(size) / size[axis],
                                  centroid=tuple((a + b) / 2 for a, b in zip(low, high, strict=True)), bbox=(*low, *high),
                                  normal=tuple(normal), n_edges=4))
    if hole:
        x, y, z = size[0] / 2, size[1] / 2, size[2]
        faces.append(FaceInfo(id=7, body=1, surface_type="cylinder", area=2 * math.pi * hole * z, centroid=(x, y, z / 2),
                              bbox=(x - hole, y - hole, 0.0, x + hole, y + hole, z), axis_origin=(x, y, 0.0),
                              axis_direction=(0.0, 0.0, 1.0), radius=hole, is_hole=True, n_edges=2))
    box = (0.0, 0.0, 0.0, *size)
    body = BodyInfo(id=1, volume=math.prod(size), centroid=tuple(s / 2 for s in size), bbox=box, face_ids=[f.id for f in faces])
    return GeometryModel(id="g", name="plate", source_path="plate.step", source_sha256="", length_unit="mm",
                         unit_scale_to_m=1e-3, bodies=[body], faces=faces, gate=GateReport(passed=True, checks=[]), brep_path="",
                         bbox=box)


GEOMETRY = box_geometry()


def air(**kw) -> CoolingEnvironment:
    return CoolingEnvironment(**{"emissivity": 0.9, "air_temperature": "40 degC", **kw})


def cooling(environment="air", **kw) -> StudySpec:
    """An aluminum plate, 15 W through its underside, in still air at 40 °C with painted faces."""
    base = dict(name="amplifier", type="electronics_cooling", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                thermal=[HeatFlow(faces=F(5), power="15 W")], environment=air() if environment == "air" else environment)
    base.update(kw)
    return StudySpec(**base)


def unchecked(**kw) -> StudySpec:
    """The same study with values the contract would refuse, as a spec built without validation can hold."""
    return cooling(air().model_copy(update=kw))


def named(checks, name):
    out = [c for c in checks if c.name == name]
    assert out, f"no '{name}' check in {[(c.name, c.status) for c in checks]}"
    return out


def names(checks):
    return {c.name for c in checks}


def problems(checks):
    return {(c.name, c.status) for c in checks if c.status in ("warn", "fail")}


# --------------------------------------------------------------------------------------------- well posed
@pytest.mark.parametrize("model", [dict(mesh=MESH, geometry=GEOMETRY), dict(geometry=GEOMETRY), dict(mesh=MESH), {}])
@pytest.mark.parametrize("environment", [
    air(), air(velocity=("2 m/s", 0, 0)), air(faces=F(1, 2, 3, 4, 6)), air(surroundings_temperature="25 degC"),
    CoolingEnvironment(fluid="water", velocity=(0.2, 0, 0)),
])
def test_a_well_posed_cooling_study_has_no_problems(environment, model):
    checks = check_study(cooling(environment), **model)
    assert problems(checks) == set()
    passed = {c.name for c in checks if c.status == "pass"}
    assert {"cooling_environment_present", "heat_source_present", "thermal_level_fixed"} <= passed


def test_every_finding_says_what_to_do():
    bad = [cooling(None, thermal=[]), unchecked(emissivity=90.0), cooling(CoolingEnvironment()),
           cooling(air(velocity=(0.4, 0, 0))), cooling(air(velocity=(80, 0, 0), pressure=101.325))]
    for study in bad:
        for c in check_study(study, mesh=MESH, geometry=GEOMETRY):
            if c.status in ("warn", "fail"):
                assert c.hint and c.message.endswith((".", ")")), c


# ------------------------------------------------------------------------------------------- completeness
def test_missing_environment_blocks():
    checks = check_study(cooling(None), mesh=MESH)
    c = named(checks, "cooling_environment_present")[0]
    assert (c.status, c.subject) == ("fail", "environment") and "thermal study" in c.hint
    assert "thermal_conditions_present" not in names(check_study(cooling(None, thermal=[]), mesh=MESH))


@pytest.mark.parametrize("type_, extra", [
    ("thermal", {}), ("static", dict(thermal=[], supports=[Fixed(faces=F(1))])), ("modal", dict(thermal=[])),
])
def test_an_environment_is_reported_on_study_types_that_ignore_it(type_, extra):
    checks = check_study(cooling(type=type_, **extra), mesh=MESH, geometry=GEOMETRY)
    hits = [c for c in named(checks, "ignored_by_study_type") if c.subject == "environment"]
    assert len(hits) == 1 and hits[0].status == "warn" and "electronics_cooling" in hits[0].message
    assert not names(checks) & {"cooling_environment_present", "heat_source_present", "cooling_temperature_estimate"}


def test_an_ignored_environment_does_not_count_as_a_way_out_for_the_heat():
    assert named(check_study(cooling(type="thermal"), mesh=MESH), "thermal_level_fixed")[0].status == "fail"


def test_heat_source():
    c = named(check_study(cooling(thermal=[]), mesh=MESH), "heat_source_present")[0]
    assert c.status == "fail" and "air" in c.message
    zero = cooling(thermal=[InternalHeat(power=0.0)])
    assert named(check_study(zero, mesh=MESH), "heat_source_present")[0].status == "fail"
    same = cooling(thermal=[FixedTemperature(faces=F(5), temperature="40 degC")])
    assert named(check_study(same, mesh=MESH), "heat_source_present")[0].status == "fail"
    plate = cooling(thermal=[FixedTemperature(faces=F(5), temperature="80 degC")])
    assert named(check_study(plate, mesh=MESH), "heat_source_present")[0].status == "info"
    c = named(check_study(cooling(thermal=[HeatFlow(faces=F(5), power="-15 W")]), mesh=MESH), "heat_source_present")[0]
    assert (c.status, c.subject) == ("warn", "thermal[0]") and "positive" in c.hint
    for source in (InternalHeat(power="15 W"), HeatFluxLoad(faces=F(5), flux=2500.0)):
        assert named(check_study(cooling(thermal=[source]), mesh=MESH), "heat_source_present")[0].status == "pass"


def test_a_cooling_study_in_time_needs_its_time_options_and_the_implicit_scheme():
    in_time = ThermalOptions(transient=True)
    checks = check_study(cooling(thermal_options=in_time, transient=TransientOptions(duration="60 s")), mesh=MESH, geometry=GEOMETRY)
    assert not blocking(checks) and named(checks, "time_options_present")[0].status == "pass"
    c, = blocking(check_study(cooling(thermal_options=in_time), mesh=MESH, geometry=GEOMETRY))
    assert c.name == "time_options_present" and c.final and "duration" in c.hint
    explicit = cooling(thermal_options=in_time, transient=TransientOptions(duration="60 s", scheme="explicit"))
    c, = blocking(check_study(explicit, mesh=MESH, geometry=GEOMETRY))
    assert c.name == "transient_options" and c.final and c.subject == "transient.scheme"


def test_a_cool_down_needs_no_heat_source():
    """In time the start temperature can drive the run: a part that starts warmer or colder than the air has something to show."""
    def source_check(start):
        study = cooling(thermal=[], thermal_options=ThermalOptions(transient=True, initial_temperature=start), transient=TransientOptions(duration="60 s"))
        return named(check_study(study, mesh=MESH), "heat_source_present")[0]

    c = source_check("90 degC")
    assert c.status == "info" and "starts at 90 °C" in c.message and "towards 40 °C" in c.message
    assert source_check("40 degC").status == "fail"  # at the air temperature and with no heat, nothing happens


# ------------------------------------------------------------------------------------------------- values
@pytest.mark.parametrize("value", [90.0, 1.2, 0.0, -0.1, math.nan])
def test_emissivity_outside_0_to_1_blocks(value):
    with pytest.raises(ValidationError):
        air(emissivity=value)
    checks = check_study(unchecked(emissivity=value), mesh=MESH, geometry=GEOMETRY)
    c = named(checks, "emissivity_range")[0]
    assert c in blocking(checks) and c.subject == "environment.emissivity"
    assert ("write 0.9" in c.hint) == (value == 90.0)
    assert "cooling_temperature_estimate" not in names(checks)


def test_radiation_left_out_warns_in_still_air_only():
    c = named(check_study(cooling(air(emissivity=None)), mesh=MESH), "radiation_left_out")[0]
    assert c.status == "warn" and "too hot" in c.message
    for env in (air(emissivity=None, velocity=(2, 0, 0)), CoolingEnvironment(fluid="water"), air()):
        assert "radiation_left_out" not in names(check_study(cooling(env), mesh=MESH))


def test_settings_that_do_nothing_or_harm():
    checks = check_study(cooling(air(emissivity=None, surroundings_temperature="10 degC")), mesh=MESH)
    c = named(checks, "environment_setting_ignored")[0]
    assert (c.status, c.subject) == ("warn", "environment.surroundings_temperature")
    assert ("radiation_in_water", "warn") in problems(check_study(cooling(air(fluid="water")), mesh=MESH))


@pytest.mark.parametrize("env, status", [
    (air(fluid="water", emissivity=None, air_temperature="120 degC"), "fail"),
    (air(fluid="water", emissivity=None, air_temperature="-5 degC"), "fail"), (air(air_temperature="-50 degC"), "warn"),
])
def test_fluid_temperature_range(env, status):
    c = named(check_study(cooling(env), mesh=MESH, geometry=GEOMETRY), "fluid_temperature_range")[0]
    assert (c.status, c.subject) == (status, "environment.air_temperature")


def test_fluid_ranges_are_those_of_the_cooling_model():
    fluids = pytest.importorskip("fea.cooling.fluids")
    lim = PreflightLimits()
    assert (lim.air_temperature_range, lim.water_temperature_range) == (fluids.AIR_RANGE_K, fluids.WATER_RANGE_K)
    assert lim.air_pressure_range == fluids.AIR_PRESSURE_RANGE


def test_unit_slips():
    def hit(env, name):
        return named(check_study(cooling(env), mesh=MESH, geometry=GEOMETRY), name)[0]

    c = hit(air(pressure=101.325), "air_pressure_range")
    assert c.status == "warn" and "as kPa it would be 101.3 kPa" in c.message
    c = hit(air(velocity=(0, 60, 80)), "fluid_speed")
    assert (c.status, c.value) == ("warn", 100.0) and "360 km/h" in c.message
    c = hit(air(gravity=(0, 0, -9810)), "gravity_magnitude")
    assert (c.status, c.subject) == ("warn", "environment.gravity")
    assert hit(air(air_temperature=25), "temperature_plausible").subject == "environment.air_temperature"
    assert hit(air(surroundings_temperature=25), "temperature_plausible").subject == "environment.surroundings_temperature"


def test_still_air_without_gravity_warns():
    checks = check_study(cooling(air(gravity=(0, 0, 0))), mesh=MESH, geometry=GEOMETRY)
    assert problems(checks) == {("no_convection_drive", "warn")}
    fan = check_study(cooling(air(gravity=(0, 0, 0), velocity=(2, 0, 0))), mesh=MESH, geometry=GEOMETRY)
    assert problems(fan) == set() and "flow_regime" not in names(fan)


# --------------------------------------------------------------------------------- air speed and gravity
@pytest.mark.parametrize("env, status, word", [
    (air(velocity=(3, 0, 0)), "info", "forced convection"),
    (air(velocity=(0.4, 0, 0)), "warn", "Gravity is the default"),
    (air(velocity=(0.4, 0, 0), gravity=(0, -9.81, 0)), "info", "mixed convection"),
    (air(velocity=(0, -0.4, 0), gravity=(0, -9.81, 0)), "warn", "against the rising warm air"),
    (air(velocity=(0.02, 0, 0), gravity=(0, -9.81, 0)), "warn", "natural convection"),
])
@pytest.mark.parametrize("model", [dict(mesh=MESH, geometry=GEOMETRY), dict(mesh=MESH), {}])
def test_flow_regime(env, status, word, model):
    pytest.importorskip("fea.cooling")
    c = named(check_study(cooling(env), **model), "flow_regime")[0]
    assert c.status == status and word in c.message


def test_the_regime_number_is_grashof_over_reynolds_squared():
    """By hand for air at 40 °C and a 0.1 m wall 30 K warmer: film 55 °C, nu 1.847e-5 m²/s (Incropera, Table A.4)."""
    pytest.importorskip("fea.cooling")
    c = named(check_study(cooling(air(velocity=(0.4, 0, 0)))), "flow_regime")[0]
    grashof = 9.80665 * 30.0 / 328.15 * 0.1**3 / 1.847e-5**2
    assert c.value == pytest.approx(grashof / (0.4 * 0.1 / 1.847e-5) ** 2, rel=0.02)


# -------------------------------------------------------------------------------------------- which faces
def test_faces_with_two_conditions():
    env = air(faces=F(1, 2, 3, 5))
    study = cooling(env, thermal=[InternalHeat(power="15 W"), Convection(faces=F(1), coefficient=10, ambient_temperature="40 degC"),
                                  Radiation(faces=F(2), emissivity=0.5, ambient_temperature="40 degC"),
                                  FixedTemperature(faces=F(3), temperature="60 degC")])
    checks = check_study(study, mesh=MESH, geometry=GEOMETRY)
    assert [(c.subject, c.faces) for c in named(checks, "cooled_twice")] == [("thermal[1]", [1])]
    assert [(c.subject, c.faces, c.status) for c in named(checks, "backend_support")] == [("thermal[2]", [2], "fail")]  # radiation twice is refused
    c = named(checks, "heat_on_fixed_temperature")[0]
    assert (c.subject, c.faces) == ("environment.faces", [3])
    # without an emissivity the environment does not radiate, so a radiation condition is not doubled
    quiet = study.model_copy(update={"environment": env.model_copy(update={"emissivity": None})})
    assert [c.subject for c in named(check_study(quiet, mesh=MESH), "cooled_twice")] == ["thermal[1]"]


def test_radiation_given_twice_blocks_with_the_hint_of_the_cooling_solver():
    """The study passed this check, and the run was refused with "choose another backend": no other one cools a part."""
    from fea.cooling.study import refusal_hint

    glow = Radiation(faces=F(1, 2), emissivity=0.5, ambient_temperature="40 degC")
    study = cooling(air(faces=F(1, 2, 3)), thermal=[InternalHeat(power="15 W"), glow])
    c, = named(check_study(study, mesh=MESH, geometry=GEOMETRY), "backend_support")
    assert (c.status, c.subject, c.faces, c.final) == ("fail", "thermal[1]", [1, 2], True)
    engine = refusal_hint(study)
    assert engine and c.hint.lower().rstrip(".") == engine.lower().replace("condition(s)", "condition").rstrip(".")
    # either way of the hint is taken, by this check and by the solver
    for fixed in (study.model_copy(update={"environment": study.environment.model_copy(update={"emissivity": None})}), study.model_copy(update={"thermal": study.thermal[:1]})):
        assert not refusal_hint(fixed) and not blocking(check_study(fixed, mesh=MESH, geometry=GEOMETRY))


@pytest.mark.parametrize("emissivity", [None, 0.8])
def test_a_radiation_condition_that_takes_the_air_off_a_face_is_named(emissivity):
    """With no faces listed, only outer faces without a condition of their own are cooled: added radiation made a sink hotter."""
    glow = Radiation(faces=F(3, 4), emissivity=0.5, ambient_temperature="40 degC")
    study = cooling(air(emissivity=emissivity), thermal=[HeatFlow(faces=F(5), power="15 W"), glow])
    c, = named(check_study(study, mesh=MESH, geometry=GEOMETRY), "radiating_faces_not_cooled")
    assert (c.status, c.subject, c.faces) == ("warn", "thermal[1]", [3, 4]) and "The air does not cool faces 3 and 4" in c.message
    assert "A part warmer than the air comes out hotter" in c.message and "{" not in c.message + c.hint
    assert "remove thermal[1]" in c.hint and "environment.emissivity" in c.hint and "list every cooled face in environment.faces" in c.hint
    # both ways it names do what they say: the two faces are cooled and radiate, and nothing stops the run
    from fea.cooling.study import refusal_hint

    listed = study.model_copy(update={"environment": study.environment.model_copy(update={"emissivity": None, "faces": F(1, 2, 3, 4, 6)})})
    everywhere = study.model_copy(update={"thermal": study.thermal[:1], "environment": study.environment.model_copy(update={"emissivity": 0.8})})
    for fixed in (listed, everywhere):
        checks = check_study(fixed, mesh=MESH, geometry=GEOMETRY)
        assert "radiating_faces_not_cooled" not in names(checks) and not blocking(checks) and not refusal_hint(fixed)
        assert {3, 4} <= set(cooled_face_ids(fixed, StudyFacts(fixed, mesh=MESH, geometry=GEOMETRY)))


@pytest.mark.parametrize("emissivity", [None, 0.8])
def test_a_face_with_heat_and_radiation_is_offered_only_what_cools_it(emissivity):
    """The hint also offered to remove the radiation condition. The heat input is a condition of the face's own too, so that left it uncooled."""
    from fea.cooling.study import refusal_hint

    def cooled(study):
        return set(cooled_face_ids(study, StudyFacts(study, mesh=MESH, geometry=GEOMETRY)))

    study = cooling(air(emissivity=emissivity), thermal=[HeatFlow(faces=F(5), power="15 W"), Radiation(faces=F(5), emissivity=0.5, ambient_temperature="40 degC")])
    c, = named(check_study(study, mesh=MESH, geometry=GEOMETRY), "radiating_faces_not_cooled")
    assert c.faces == [5] and "{" not in c.hint and "list every cooled face in environment.faces, this one too" in c.hint
    removed = study.model_copy(update={"thermal": study.thermal[:1], "environment": study.environment.model_copy(update={"emissivity": 0.8})})
    assert 5 not in cooled(removed)  # the way that does not help ...
    assert "Removing thermal[1] alone does not help: heat enters through face 5" in c.hint  # ... is named as such, and not offered
    assert "or remove thermal[1] and give" not in c.hint and "To have both, remove" not in c.hint
    listed = study.environment.model_copy(update={"faces": F(1, 2, 3, 4, 5, 6)})
    ways = [study.model_copy(update={"environment": listed.model_copy(update={"emissivity": None})})]
    if emissivity is not None:  # with an emissivity for all faces, radiation has to be given once: either way the hint names
        assert "remove thermal[1], because environment.emissivity (0.8) lets every listed face radiate, or leave environment.emissivity out" in c.hint
        ways.append(study.model_copy(update={"thermal": study.thermal[:1], "environment": listed}))
    else:
        assert "environment.emissivity" not in c.hint
    for fixed in ways:
        checks = check_study(fixed, mesh=MESH, geometry=GEOMETRY)
        assert "radiating_faces_not_cooled" not in names(checks) and not blocking(checks) and not refusal_hint(fixed) and 5 in cooled(fixed)


def test_a_face_that_lost_the_air_to_another_condition_is_not_blamed_on_radiation():
    """Faces with a film or a temperature of their own, and faces the owner lists, are cooled or left out on purpose."""
    glow = Radiation(faces=F(3), emissivity=0.5, ambient_temperature="40 degC")
    own = Convection(faces=F(3), coefficient=10.0, ambient_temperature="40 degC")
    for study in (cooling(air(emissivity=None), thermal=[HeatFlow(faces=F(5), power="15 W"), glow, own]),
                  cooling(air(emissivity=None, faces=F(1, 2)), thermal=[HeatFlow(faces=F(5), power="15 W"), glow]), cooling()):
        assert "radiating_faces_not_cooled" not in names(check_study(study, mesh=MESH, geometry=GEOMETRY))


def test_heat_input_on_a_listed_face_is_fine():
    assert problems(check_study(cooling(air(faces=F(5, 6))), mesh=MESH, geometry=GEOMETRY)) == set()


def test_heated_faces_are_not_cooled_by_default():
    c = named(check_study(cooling(), mesh=MESH), "heated_faces_not_cooled")[0]
    assert (c.status, c.faces) == ("info", [5])


def test_no_face_left_to_cool_blocks():
    study = cooling(thermal=[HeatFlow(faces=F(1, 2, 3, 4, 5, 6), power="15 W")])
    for model in (dict(mesh=MESH), dict(geometry=GEOMETRY)):
        assert ("cooled_faces_present", "fail") in problems(check_study(study, **model))


def test_bad_face_selections_in_the_environment():
    checks = check_study(cooling(air(faces=F(6, 99))), mesh=MESH, geometry=GEOMETRY)
    c = named(checks, "unknown_face")[0]
    assert (c.status, c.subject, c.faces) == ("fail", "environment.faces", [99]) and "cooling environment" in c.message
    empty = cooling().model_copy(update={"environment": air().model_copy(update={"faces": FacesById.model_construct(ids=[])})})
    assert ("empty_selection", "fail") in problems(check_study(empty, mesh=MESH))
    loose = check_study(cooling(air(faces=FacesByPlane(normal=(0, 0, 1)))), mesh=MESH, geometry=GEOMETRY)
    assert "environment.faces" in named(loose, "unresolved_selector")[0].message


def test_hole_faces_get_no_cooling():
    pytest.importorskip("fea.cooling")
    model = box_geometry(hole=0.004)
    assert ("cooled_faces_present", "fail") in problems(check_study(cooling(air(faces=F(7))), geometry=model))
    c = named(check_study(cooling(), geometry=model), "hole_faces_not_cooled")[0]
    assert (c.status, c.faces) == ("info", [7])
    c = named(check_study(cooling(air(faces=F(6, 7))), geometry=model), "hole_faces_not_cooled")[0]
    assert (c.status, c.faces) == ("warn", [7]) and "listed" in c.message


def joined_mesh() -> Mesh:
    """Two bodies that share nodes along X; face 7 is the interface between them."""
    m = box_mesh((0.2, 0.1, 0.1), (4, 2, 2))
    m.tet_body = np.where(m.nodes[m.tets[:, :4]].mean(axis=1)[:, 0] < 0.1, 1, 2).astype(np.int32)
    local = m.tets[:, TET_FACES]  # (n, 4, 6)
    flat = np.isclose(m.nodes[local[:, :, :3]][..., 0], 0.1).all(axis=2) & (m.tet_body == 1)[:, None]
    tet, side = np.nonzero(flat)
    assert len(tet)
    return Mesh(nodes=m.nodes, tets=m.tets, tet_body=m.tet_body, tris=np.vstack([m.tris, local[tet, side]]),
                tri_face=np.r_[m.tri_face, np.full(len(tet), 7)], tri_tet=np.r_[m.tri_tet, tet], tri_local=np.r_[m.tri_local, side])


def hollow_mesh() -> Mesh:
    """A closed box, 0.3 m outside with walls of 0.05 m; face 7 is the surface of the cavity."""
    m = box_mesh((0.3, 0.3, 0.3), (6, 6, 6))
    solid = (np.abs(m.nodes[m.tets[:, :4]].mean(axis=1) - 0.15) > 0.1).any(axis=1)
    tets = m.tets[solid]
    used, inverse = np.unique(tets, return_inverse=True)
    nodes, tets = m.nodes[used], inverse.reshape(tets.shape).astype(np.int32)
    tris, tet, side = boundary_tris(tets)
    x = nodes[tris[:, :3]]
    face = np.full(len(tris), 7, dtype=np.int32)
    for axis in range(3):
        for end, at in enumerate((0.0, 0.3)):
            face[np.isclose(x[:, :, axis], at).all(axis=1)] = 2 * axis + end + 1
    return Mesh(nodes=nodes, tets=tets, tet_body=np.ones(len(tets), dtype=np.int32), tris=tris, tri_face=face, tri_tet=tet,
                tri_local=side)


def two_part_mesh() -> Mesh:
    """Two boxes that touch at x = 0.1 but share no nodes: faces 1 to 6 and 7 to 12."""
    a, b = box_mesh((0.1, 0.1, 0.1), (2, 2, 2)), box_mesh((0.1, 0.1, 0.1), (2, 2, 2), (0.1, 0.0, 0.0), 2)
    n, t = a.n_nodes, a.n_tets
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + n]), tet_body=np.r_[a.tet_body, b.tet_body],
                tris=np.vstack([a.tris, b.tris + n]), tri_face=np.r_[a.tri_face, b.tri_face + 6],
                tri_tet=np.r_[a.tri_tet, b.tri_tet + t], tri_local=np.r_[a.tri_local, b.tri_local])


def test_covered_faces():
    checks = check_study(cooling(air(faces=F(6, 7))), mesh=joined_mesh())
    c = named(checks, "covered_faces")[0]
    assert (c.status, c.faces, c.subject) == ("warn", [7], "environment.faces")
    assert ("cooled_faces_present", "fail") in problems(check_study(cooling(air(faces=F(7))), mesh=joined_mesh()))
    assert "covered_faces" not in names(check_study(cooling(), mesh=joined_mesh()))


def test_a_closed_cavity_is_not_cooled_by_the_outside_air():
    study, mesh = cooling(), hollow_mesh()
    assert cooled_face_ids(study, StudyFacts(study, mesh=mesh)) == [1, 2, 3, 4, 6]
    c = named(check_study(study, mesh=mesh), "cavity_faces")[0]
    assert (c.status, c.faces) == ("info", [7]) and "too hot" in c.message
    c = named(check_study(cooling(air(faces=F(6, 7))), mesh=mesh), "cavity_faces")[0]
    assert (c.status, c.faces) == ("warn", [7]) and "colder than it is" in c.message


def test_contacts_and_separate_parts():
    mesh = two_part_mesh()
    loose = named(check_study(cooling(), mesh=mesh), "cooling_separate_parts")[0]
    assert loose.status == "warn" and "no heat passes" in loose.message.lower()
    assert "lie against each other in 1 place (0.01 m² in all)" in loose.message and "not cooled there" in loose.message
    # a contact between the faces that touch passes heat from one mesh to the other, as perfect contact or with a conductance
    for joint in (Contact(faces_a=F(2), faces_b=F(7)), Contact(kind="frictionless", faces_a=F(2), faces_b=F(7), conductance="2 kW/(m^2*K)")):
        assert not names(check_study(cooling(contacts=[joint]), mesh=mesh)) & {"cooling_contacts", "cooling_separate_parts"}
    # between faces that do not touch no heat can cross (was: every bonded contact without shared nodes was refused)
    apart = cooling(contacts=[Contact(faces_a=F(1), faces_b=F(8))])
    c = named(check_study(apart, mesh=mesh), "cooling_contacts")[0]
    assert (c.status, c.subject, c.faces) == ("fail", "contacts[0]", [1, 8]) and "do not lie against each other" in c.message
    assert "cooling_contacts" not in names(check_study(apart))  # only the mesh shows it
    # a contact that can part has no perfect thermal contact: it must say how much heat crosses
    sliding = cooling(contacts=[Contact(kind="frictionless", faces_a=F(2), faces_b=F(7))])
    c = named(check_study(sliding), "cooling_contacts")[0]
    assert c.status == "fail" and "gives no conductance" in c.message and "conductance" in c.hint
    # without a mesh the recipe is read: with conformal_interfaces true (the default) a conductance will meet shared nodes
    given = cooling(contacts=[Contact(faces_a=F(2), faces_b=F(7), conductance=500.0)])
    c, = named(check_study(given), "cooling_contacts")
    assert c.status == "fail" and "mesh.conformal_interfaces is true" in c.message and c.hint.startswith("Set mesh.conformal_interfaces to false")
    assert "cooling_contacts" not in names(check_study(given.model_copy(update={"mesh": given.mesh.model_copy(update={"conformal_interfaces": False})})))
    assert "cooling_contacts" not in names(check_study(given, mesh=mesh))  # the mesh at hand has its own nodes on each side
    # a conductance between faces that share their nodes: the temperature cannot differ across one mesh
    one = cooling(contacts=[Contact(faces_a=F(7), faces_b=F(7), conductance=500.0)])
    c = named(check_study(one, mesh=joined_mesh()), "cooling_contacts")[0]
    assert c.status == "fail" and "share 25 of 25 nodes" in c.message and "conformal_interfaces false" in c.hint
    assert not names(check_study(cooling(), mesh=joined_mesh())) & {"cooling_contacts", "cooling_separate_parts"}


def test_one_contact_does_not_silence_the_other_places_where_parts_touch():
    """Three boxes in a row, each with its own nodes, and a contact between the first two only. The finding on parts that
    lie against each other was made only for a study with no contact at all, so this one contact silenced it for the
    second joint."""
    boxes = [box_mesh((0.1, 0.1, 0.1), (2, 2, 2), (0.1 * k, 0.0, 0.0), k + 1) for k in range(3)]
    nodes = np.cumsum([0] + [b.n_nodes for b in boxes])
    tets = np.cumsum([0] + [b.n_tets for b in boxes])
    mesh = Mesh(nodes=np.vstack([b.nodes for b in boxes]), tets=np.vstack([b.tets + n for b, n in zip(boxes, nodes, strict=False)]),
                tet_body=np.concatenate([b.tet_body for b in boxes]), tris=np.vstack([b.tris + n for b, n in zip(boxes, nodes, strict=False)]),
                tri_face=np.concatenate([b.tri_face + 6 * k for k, b in enumerate(boxes)]),
                tri_tet=np.concatenate([b.tri_tet + t for b, t in zip(boxes, tets, strict=False)]), tri_local=np.concatenate([b.tri_local for b in boxes]))
    first = Contact(faces_a=F(2), faces_b=F(7))
    c, = named(check_study(cooling(contacts=[first]), mesh=mesh), "cooling_separate_parts")
    assert (c.status, c.faces) == ("warn", [8, 13]) and "face 8 and face 13 (0.01 m²)" in c.message and "face 2" not in c.message
    assert "no contact of the study joins these faces" in c.message and "not cooled there" in c.message
    both = cooling(contacts=[first, Contact(faces_a=F(13), faces_b=F(8), conductance=500.0)])  # the second one written the other way round
    assert "cooling_separate_parts" not in names(check_study(both, mesh=mesh))
    # two contacts on the same pair of faces: the conductance given is lost beside the perfect contact
    twice = cooling(contacts=[first, Contact(faces_a=F(2), faces_b=F(7), conductance=500.0)])
    c, = named(check_study(twice, mesh=mesh), "contact_on_same_faces")
    assert c.status == "fail" and "nothing is left of the 500 W/(m^2 K) that contacts[1] gives" in c.message


@pytest.mark.parametrize("study", [
    cooling(None), cooling(thermal_options=ThermalOptions(transient=True)),
    cooling(thermal_options=ThermalOptions(transient=True), transient=TransientOptions(duration="60 s", scheme="explicit")),
    cooling(solver=SolverOptions(backend="ccx")),
    cooling(contacts=[Contact(kind="frictional", friction=0.2, faces_a=F(2), faces_b=F(7))]),
])
def test_preflight_blocks_whatever_the_cooling_run_refuses(study):
    runner = pytest.importorskip("fea.cooling.study")
    assert not runner.supported(study)[0]
    failed = blocking(check_study(study, mesh=two_part_mesh()))
    assert len(failed) == 1, [c.name for c in failed]  # one reason, with no second message that contradicts it


def test_a_face_between_two_bodies_is_not_an_outer_face():
    study = cooling()
    assert cooled_face_ids(study, StudyFacts(study, mesh=joined_mesh())) == [1, 2, 3, 4, 6]
    g = box_geometry()
    second = g.bodies[0].model_copy(update={"id": 2, "face_ids": [2]})
    shared = g.model_copy(update={"bodies": [g.bodies[0], second]})
    assert cooled_face_ids(study, StudyFacts(study, geometry=shared)) == [1, 3, 4, 6]


# -------------------------------------------------------------------------------- the estimate beforehand
def estimate(study, **model):
    pytest.importorskip("fea.cooling")
    return named(check_study(study, **(model or dict(geometry=GEOMETRY))), "cooling_temperature_estimate")[0]


@pytest.mark.parametrize("env", [air(), air(velocity=(2, 0, 0)), air(emissivity=None), air(surroundings_temperature="20 degC"),
                                 air(faces=F(1, 2, 6)), CoolingEnvironment(fluid="water")])
def test_the_estimate_solves_the_real_conduction_problem(env):
    """Films taken at the estimated temperature, put into the platform's conduction solver, must give that temperature back.

    The conductivity is so high that the part has no gradient, which is what the estimate assumes.
    """
    c, thermal = pytest.importorskip("fea.cooling"), pytest.importorskip("fea.fem.thermal")
    study = cooling(env)
    T = estimate(study).value
    faces = cooled_face_ids(study, StudyFacts(study, geometry=GEOMETRY))
    films = c.conditions_for_faces(GEOMETRY, faces, c.Environment.from_contract(env), surface_temperature_guess=T)
    plain = study.model_copy(update={"type": "thermal", "environment": None, "thermal": [*study.thermal, *films.conditions]})
    conductor = Material(name="ideal", youngs_modulus=7e10, poisson_ratio=0.3, density=2700.0, conductivity=1e5)
    solved = thermal.solve_steady(thermal.assemble_thermal(MESH, plain, {1: conductor}))
    assert solved.min() == pytest.approx(T, abs=0.2) and solved.max() == pytest.approx(T, abs=0.2)


def test_a_power_slip_shows_in_the_estimate():
    c = estimate(cooling())
    assert c.status == "info" and 370 < c.value < 385 and "by radiation" in c.message
    c = estimate(cooling(thermal=[HeatFlow(faces=F(5), power="60 W")]))
    assert c.status == "warn" and "electronics rarely survive" in c.message
    c = estimate(cooling(thermal=[HeatFlow(faces=F(5), power="15 kW")]))
    assert c.status == "warn" and "almost certainly wrong" in c.message
    c = estimate(cooling(CoolingEnvironment(fluid="water"), thermal=[HeatFlow(faces=F(5), power="15 kW")]))
    assert c.status == "warn" and "boils" in c.message


def test_the_estimate_counts_every_heat_path():
    flux = estimate(cooling(thermal=[HeatFluxLoad(faces=F(5), flux=15.0 / 0.006)]))
    assert flux.value == pytest.approx(estimate(cooling()).value, abs=0.1)
    extra = [HeatFlow(faces=F(5), power="15 W"), Convection(faces=F(6), coefficient=100.0, ambient_temperature="40 degC")]
    assert estimate(cooling(thermal=extra)).value < estimate(cooling()).value - 20.0


def test_no_estimate_when_it_would_mislead():
    pinned = cooling(thermal=[InternalHeat(power="15 W"), FixedTemperature(faces=F(5), temperature="50 degC")])
    assert "cooling_temperature_estimate" not in names(check_study(pinned, geometry=GEOMETRY))
    checks = check_study(cooling(), mesh=MESH)
    assert "cooling_temperature_estimate" not in names(checks)
    assert named(checks, "cooling_needs_geometry")[0].status == "info"


def test_a_failure_inside_the_cooling_model_does_not_stop_preflight(monkeypatch):
    c = pytest.importorskip("fea.cooling")
    from fea.core.errors import InputError

    def broken(*args, **kw):
        raise InputError("not today")

    monkeypatch.setattr(c, "film_reevaluator", broken)
    checks = check_study(cooling(), mesh=MESH, geometry=GEOMETRY)
    assert problems(checks) == set() and "cooling_temperature_estimate" not in names(checks)
