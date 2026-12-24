"""Plain-language restatement: units, three whole studies read back number by number, and differences."""

from __future__ import annotations

import re
from typing import get_args

import numpy as np
import pytest

from fea.core.geometry import BodyInfo, FaceInfo, FacesById, FacesByName, GateReport, GeometryModel
from fea.core.materials import get_material
from fea.core.study import (
    Amplitude,
    Contact,
    Convection,
    CoolingEnvironment,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    MeshRecipe,
    NonlinearOptions,
    PressureLoad,
    Radiation,
    StudySpec,
    TemperatureChange,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.core.units import to_si
from fea.studies.describe import (
    describe_study,
    diff_studies,
    format_quantity,
    format_vector,
    item_text,
    study_text,
)

MESH = box_mesh((0.2, 0.02, 0.02), (20, 2, 2))  # faces: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6


def F(*ids):
    return FacesById(ids=list(ids))


def static_study(**kw) -> StudySpec:
    base = dict(name="bracket arm", type="static", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                supports=[Fixed(faces=F(1))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, "-500 N")), PressureLoad(faces=F(6), magnitude="0.2 MPa"), Gravity()],
                assumptions=["The bolted end is treated as fully rigid."])
    base.update(kw)
    return StudySpec(**base)


def numbers(text: str, unit: str) -> list[float]:
    """Every number written directly before a unit, in SI."""
    si = {"N": "N", "kPa": "Pa", "MPa": "Pa", "GPa": "Pa", "mm²": "m^2", "g": "kg", "W": "W", "kW/m²": "W/m^2", "mm": "m",
          "W/(m²·K)": "W/(m^2*K)", "ms": "s", "s": "s", "kN": "N", "m/s²": "m/s^2"}[unit]
    found = re.findall(r"(-?\d+(?:\.\d+)?(?:e-?\d+)?) " + re.escape(unit) + r"(?![\w/·²³(])", text)
    return [to_si(f"{x} {unit}", si) for x in found]


# ------------------------------------------------------------------------------------------------ units
@pytest.mark.parametrize("value, kind, expect", [
    (500.0, "force", "500 N"), (48_000.0, "force", "48 kN"), (2.0e5, "pressure", "200 kPa"), (276e6, "pressure", "276 MPa"),
    (68.9e9, "pressure", "68.9 GPa"), (3.4e-4, "area", "340 mm²"), (0.004, "length", "4 mm"), (2.0, "length", "2 m"),
    (293.15, "temperature", "20 °C"), (0.216, "mass", "216 g"), (0.1, "time", "100 ms"), (0.0, "pressure", "0 MPa"),
])
def test_format_quantity(value, kind, expect):
    assert format_quantity(value, kind) == expect


def test_every_quantity_reads_back_through_the_unit_parser():
    units = {"force": "N", "pressure": "Pa", "length": "m", "area": "m^2", "mass": "kg", "power": "W", "density": "kg/m^3",
             "conductivity": "W/(m*K)", "heat_flux": "W/m^2", "film": "W/(m^2*K)", "time": "s", "frequency": "Hz",
             "acceleration": "m/s^2"}
    rng = np.random.default_rng(7)
    for kind, unit in units.items():
        for value in 10.0 ** rng.uniform(-4, 5, 40):
            text = format_quantity(value, kind, 6)
            assert to_si(text, unit) == pytest.approx(value, rel=5.1e-6), (kind, value, text)


def test_vectors_name_the_axis_or_the_direction():
    assert format_vector((0, 0, -500.0), "force") == "500 N in -Z"
    assert format_vector((300.0, 0, -400.0), "force") == "(300, 0, -400) N (magnitude 500 N)"


# ------------------------------------------------------------------------------------- three whole studies
def test_static_text_reads_back():
    text = study_text(static_study(), mesh=MESH)
    lines = text.splitlines()
    assert lines[0] == "Static stress study of 'bracket arm'."
    assert "Fixed: face 1 (400 mm²), all three displacements zero." in lines
    assert "Force: 500 N in -Z spread over face 2 (400 mm²), about 1.25 MPa on average." in lines
    assert "Pressure: 200 kPa on face 6 (4000 mm²), pushing into the part, net force 800 N in -Z." in lines
    assert "Stated assumptions: (1) The bolted end is treated as fully rigid." == lines[-1]
    assert "aluminum 6061-T6 (generic values: E 68.9 GPa, ν 0.33, ρ 2700 kg/m³, yield 276 MPa)" in text
    # the numbers, back in SI, against independent values
    force = next(x for x in lines if x.startswith("Force"))
    assert numbers(force, "N") == pytest.approx([500.0]) and numbers(force, "MPa") == pytest.approx([500.0 / 4e-4])
    pressure = next(x for x in lines if x.startswith("Pressure"))
    assert numbers(pressure, "kPa") == pytest.approx([0.2e6]) and numbers(pressure, "N") == pytest.approx([0.2e6 * 0.2 * 0.02])
    mass = 0.2 * 0.02 * 0.02 * get_material("aluminum_6061_t6").density
    assert numbers(next(x for x in lines if x.startswith("Mass")), "g") == pytest.approx([mass], rel=1e-3)
    assert numbers(next(x for x in lines if x.startswith("Gravity")), "N") == pytest.approx([mass * 9.80665], rel=2e-3)


def test_thermal_stress_text_reads_back():
    s = StudySpec(name="heated bar", type="thermal_stress", materials=[MaterialAssignment(material="steel")],
                  supports=[Frictionless(faces=F(1)), Frictionless(faces=F(3)), Frictionless(faces=F(5))],
                  thermal=[HeatFlow(faces=F(2), power="25 W"),
                           Convection(faces=F(4, 6), coefficient="40 W/(m^2*K)", ambient_temperature="25 degC"),
                           FixedTemperature(faces=F(1), temperature="60 degC")],
                  mesh=MeshRecipe(size="4 mm", elements_through_thickness=3))
    text = study_text(s, mesh=MESH)
    assert "Heat flow: 25 W into face 2 (400 mm²), about 62.5 kW/m²." in text
    assert "Convection: 40 W/(m²·K) to 25 °C ambient on faces 4 and 6 (8000 mm² in total)." in text
    assert "Fixed temperature: 60 °C on face 1 (400 mm²)." in text
    assert "Frictionless support: face 3 (4000 mm²), normal -Y;" in text
    assert "stress-free at 20 °C" in text and "Steady-state temperatures." in text
    assert "element size 4 mm, about 3 elements through the thinnest walls" in text
    assert "α 12 µm/(m·K), k 50 W/(m·K))" in text  # no specific heat: a steady study does not use it
    assert numbers(text, "W") == pytest.approx([25.0]) and numbers(text, "kW/m²") == pytest.approx([25.0 / 4e-4])


def test_quasi_static_text_reads_back():
    s = StudySpec(name="press fit pull", type="quasi_static", materials=[MaterialAssignment(material="steel")],
                  supports=[Fixed(faces=F(1)), Displacement(faces=F(2), ux="0.3 mm", amplitude="ramp")],
                  loads=[PressureLoad(faces=F(6), magnitude="12 MPa", amplitude="ramp")],
                  amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (2.0, 1.0)])],
                  nonlinear=NonlinearOptions(initial_increment=0.05), transient=TransientOptions(duration="2 s", output_interval="0.1 s"))
    text = study_text(s, mesh=MESH)
    assert "ux = 0.3 mm, uy free, uz free, following amplitude 'ramp'" in text
    assert "Pressure: 12 MPa on face 6 (4000 mm²), pushing into the part, net force 48 kN in -Z, following amplitude 'ramp'." in text
    assert "Amplitude 'ramp': 0 at 0 s, 1 at 2 s." in text
    assert "increments start at 5% of the step (between 0.0001% and 100% of the step, at most 500)" in text
    assert "Time: 2 s, implicit, results every 100 ms." in text
    assert numbers(text, "kN") == pytest.approx([12e6 * 4e-3])
    # a dynamic event takes its increments from the time options, so the step fractions are not shown
    dyn = study_text(s.model_copy(update={"type": "dynamic"}), mesh=MESH)
    assert "increments start at" not in dyn and "first increment chosen by the solver" in dyn and "no damping" in dyn


# ---------------------------------------------------------------------------------------- the dict form
def test_describe_study_keeps_si_values_and_paths():
    d = describe_study(static_study(), mesh=MESH)
    assert d["type"] == "static" and d["mass_kg"] == pytest.approx(0.216)
    force = d["loads"][0]
    assert force["path"] == "loads[0]" and force["values"]["vector"] == [0.0, 0.0, -500.0]
    assert force["faces"] == [2] and force["area_m2"] == pytest.approx(4e-4)
    assert d["owner_assumptions"] == ["The bolted end is treated as fully rigid."]
    assert d["materials"][0]["generic"] is True
    assert "\n".join(d["sentences"]) == study_text(static_study(), mesh=MESH)


def test_text_without_a_model_still_names_every_item():
    text = study_text(static_study())
    assert "Fixed: face 1, all three displacements zero." in text
    assert "Force: 500 N in -Z spread over face 2." in text
    assert "mm²" not in text  # no area is known, so none is claimed


def test_geometry_names_and_unit():
    faces = [FaceInfo(id=1, body=1, name="mount", surface_type="plane", area=4e-4, centroid=(0, 0.01, 0.01),
                      bbox=(0, 0, 0, 0, 0.02, 0.02), normal=(-1, 0, 0)),
             FaceInfo(id=2, body=1, surface_type="plane", area=4e-4, centroid=(0.2, 0.01, 0.01),
                      bbox=(0.2, 0, 0, 0.2, 0.02, 0.02), normal=(1, 0, 0))]
    g = GeometryModel(id="g", name="arm", source_path="C:/parts/arm.step", source_sha256="0", length_unit="mm", unit_scale_to_m=1e-3,
                      bodies=[BodyInfo(id=1, volume=8e-5, centroid=(0.1, 0.01, 0.01), bbox=(0, 0, 0, 0.2, 0.02, 0.02), face_ids=[1, 2])],
                      faces=faces, gate=GateReport(passed=True, checks=[]), brep_path="g.brep", bbox=(0, 0, 0, 0.2, 0.02, 0.02))
    text = study_text(static_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))]), geometry=g)
    assert "Geometry: 'arm' from arm.step (lengths in mm), 1 body, 200 × 20 × 20 mm" in text
    assert "mount" in text


def test_every_item_kind_has_words_and_its_amplitude():
    items = [TemperatureChange(delta="50 K", amplitude="a"), HeatFlow(faces=F(2), power="5 W", amplitude="a"),
             HeatFluxLoad(faces=F(2), flux="2 kW/m^2", amplitude="a"), InternalHeat(power="3 W", amplitude="a"),
             ForceLoad(faces=F(2), vector=(1, 0, 0), amplitude="a"), PressureLoad(faces=F(2), magnitude=1e5, amplitude="a"),
             Gravity(amplitude="a"), Displacement(faces=F(2), ux=1e-3, amplitude="a")]
    for item in items:
        assert item_text(item).endswith(", following amplitude 'a'"), item_text(item)
    assert item_text(items[0]).startswith("Temperature change: +50 K on all bodies")
    assert item_text(PressureLoad(faces=F(2), magnitude=-1e5)).endswith("pulling out of the part (suction)")
    assert "emissivity 0.8" in item_text(Radiation(faces=F(2), emissivity=0.8, ambient_temperature="20 degC"))
    assert item_text(Contact(kind="frictional", faces_a=F(2), faces_b=F(7), friction=0.2)) == \
        "Frictional contact (friction coefficient 0.2): face 2 against face 7"
    assert "[object" not in item_text(Fixed(faces=FacesByName(names=["mount"]))) and "mount" in item_text(Fixed(faces=FacesByName(names=["mount"])))


# ------------------------------------------------------------------------------------------- differences
def test_diff_reports_a_changed_load_and_a_changed_material():
    a = static_study()
    b = static_study(materials=[MaterialAssignment(material="steel")],
                     loads=[ForceLoad(faces=F(2), vector=(0, 0, "-750 N")), PressureLoad(faces=F(6), magnitude="0.2 MPa"), Gravity()])
    assert diff_studies(a, a) == []
    d = diff_studies(a, b)
    assert len(d) == 2
    assert d[0] == "Material on all bodies changed from aluminum 6061-T6 (generic values) to steel (generic values)."
    assert d[1].startswith("Load changed: Force: 500 N in -Z spread over face 2") and "-> Force: 750 N in -Z spread over face 2" in d[1]


def test_diff_reports_added_removed_and_settings():
    a = static_study()
    b = static_study(type="nonlinear_static", supports=[Fixed(faces=F(1)), Frictionless(faces=F(3))], loads=a.loads[:1],
                     mesh=MeshRecipe(size="2 mm", elements_through_thickness=2), assumptions=[],
                     reference_temperature="30 degC")
    d = diff_studies(a, b)
    assert "Study type changed from static to nonlinear_static." in d
    assert "Stress-free reference temperature changed from 20 °C to 30 °C." in d
    assert "Mesh element size changed from not set to 2 mm." in d
    assert "Elements through thin walls changed from not set to 2." in d
    assert any(x.startswith("Support added: Frictionless support: face 3") for x in d)
    assert any(x.startswith("Load removed: Pressure: 200 kPa on face 6") for x in d)
    assert any(x.startswith("Load removed: Gravity") for x in d)
    assert 'Stated assumption removed: "The bolted end is treated as fully rigid.".' in d
    assert len(d) == 8


def test_diff_covers_every_setting_of_the_study():
    """A setting added to the contract must be added to the diff too, or two different studies would read as equal."""
    from fea.studies.describe import _DIFF_FIELDS

    covered = {path for path, _, _ in _DIFF_FIELDS}
    by_hand = {"schema_version", "materials", "supports", "loads", "thermal", "contacts", "amplitudes", "assumptions", "mesh.refinements",
               "mesh.point_sizes", "solver.extra", "initial_velocity", "rigid_walls", "general_contact"}  # test_describe_gaps.py checks these five
    for name, info in StudySpec.model_fields.items():
        # a block of settings, or an optional one such as ``TransientOptions | None``
        model = next((t for t in (info.annotation, *get_args(info.annotation)) if hasattr(t, "model_fields")), None)
        if name in by_hand:
            continue
        for path in ([f"{name}.{sub}" for sub in model.model_fields] if model else [name]):
            assert path in covered | by_hand, path


# --------------------------------------------------------------------------------- electronics cooling
def cooling_study(environment, **kw) -> StudySpec:
    base = dict(name="amplifier", type="electronics_cooling", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                thermal=[HeatFlow(faces=F(5), power="15 W")], environment=environment)
    base.update(kw)
    return StudySpec(**base)


def cooling_line(study, **model) -> str:
    return next(s for s in study_text(study, **model).splitlines() if s.startswith("Cooling:"))


def test_still_air_in_plain_words():
    env = CoolingEnvironment(air_temperature="40 degC", emissivity=0.9)
    assert cooling_line(cooling_study(env), mesh=MESH) == (
        "Cooling: air at 40 °C and 101.3 kPa, natural convection in still air, with gravity of 9.807 m/s² in -Z. Radiation: "
        "emissivity 0.9 to surroundings at 40 °C (the air temperature). Faces cooled: every outer face without a thermal "
        "condition of its own.")


def test_forced_air_in_plain_words():
    env = CoolingEnvironment(air_temperature="25 degC", velocity=(0, "2 m/s", 0), gravity=(0, "-9.81 m/s^2", 0), emissivity=0.1,
                             surroundings_temperature="60 degC", pressure="80 kPa", faces=F(1, 6))
    line = cooling_line(cooling_study(env), mesh=MESH)
    assert line == (
        "Cooling: air at 25 °C and 80 kPa, forced convection at 2 m/s in +Y, combined with natural convection under gravity of "
        "9.81 m/s² in -Y. Radiation: emissivity 0.1 to surroundings at 60 °C. Faces cooled: faces 1 and 6 (4400 mm² in total).")
    row = describe_study(cooling_study(env), mesh=MESH)["environment"]
    assert row["text"] == line and row["faces"] == [1, 6] and row["area_m2"] == pytest.approx(4.4e-3)
    assert row["values"]["velocity"] == [0.0, 2.0, 0.0] and row["path"] == "environment"


def test_cooling_special_cases_are_said_plainly():
    line = cooling_line(cooling_study(CoolingEnvironment(velocity=(0, 0, 0))))
    assert "natural convection in still air" in line and "Radiation: left out (no emissivity given)" in line
    assert "no convection (still water and zero gravity)" in cooling_line(
        cooling_study(CoolingEnvironment(fluid="water", gravity=(0, 0, 0))))
    assert "(none: gravity is zero)" in cooling_line(cooling_study(CoolingEnvironment(velocity=(1, 0, 0), gravity=(0, 0, 0))))
    text = study_text(cooling_study(CoolingEnvironment()))
    assert "the air flow itself is not solved" in text
    assert describe_study(cooling_study(CoolingEnvironment()), mesh=MESH)["environment"]["faces"] == [1, 2, 3, 4, 6]
    missing = describe_study(cooling_study(None))
    assert missing["environment"] is None and "Cooling: no environment given." in missing["sentences"]
    assert "A thermal study ignores these cooling settings." in study_text(cooling_study(CoolingEnvironment(), type="thermal"))
    assert "Cooling" not in study_text(static_study())


def test_diff_names_each_changed_cooling_setting():
    base = CoolingEnvironment()
    changes = {
        "fluid": ("water", "Cooling fluid changed from air to water."),
        "air_temperature": ("40 degC", "Cooling fluid temperature changed from 20 °C to 40 °C."),
        "pressure": ("80 kPa", "Cooling fluid pressure changed from 101.3 kPa to 80 kPa."),
        "gravity": ((0, -9.81, 0), "Gravity for cooling changed from 9.807 m/s² in -Z to 9.81 m/s² in -Y."),
        "velocity": (("2 m/s", 0, 0), "Cooling fluid velocity changed from none (still) to 2 m/s in +X."),
        "emissivity": (0.9, "Emissivity changed from none (radiation left out) to 0.9."),
        "surroundings_temperature": (
            "60 degC", "Temperature the faces radiate to changed from the cooling fluid temperature to 60 °C."),
        "faces": (F(1, 6), "Faces cooled by the environment changed from every outer face without a thermal condition of its own "
                           "to faces 1 and 6."),
        "critical_reynolds": (1e5, "Reynolds number where the flow turns turbulent changed from 500000 to 100000."),
    }
    assert set(changes) == set(CoolingEnvironment.model_fields)
    for name, (value, sentence) in changes.items():
        assert diff_studies(cooling_study(base), cooling_study(CoolingEnvironment(**{name: value}))) == [sentence]
    everything = CoolingEnvironment(**{name: value for name, (value, _) in changes.items()})
    assert sorted(diff_studies(cooling_study(base), cooling_study(everything))) == sorted(s for _, s in changes.values())
    assert diff_studies(cooling_study(base), cooling_study(CoolingEnvironment())) == []


def test_diff_says_when_the_whole_environment_comes_or_goes():
    env = CoolingEnvironment(emissivity=0.9)
    added = diff_studies(cooling_study(None), cooling_study(env))
    removed = diff_studies(cooling_study(env), cooling_study(None))
    assert len(added) == len(removed) == 1
    assert added[0].startswith("Cooling environment added: Cooling: air at 20 °C") and "emissivity 0.9" in added[0]
    assert removed[0].startswith("Cooling environment removed: ")
