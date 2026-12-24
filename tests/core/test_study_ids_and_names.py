"""What a study refuses when it is written: a result id that is not an id, a name that is no name, a cooling
temperature that no air or water has.

Before this, ``study.update`` stored ``result_id: 'res_7aa4b3d66a '`` (a space after it) and a path, and the next
``study.check`` was itself refused with ``bad_id`` and no field named.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fea.core.materials import Material
from fea.core.study import StudySpec, TemperatureFromResult

STEEL = [{"material": "steel"}]


def study(**kw) -> StudySpec:
    return StudySpec(**{"name": "bar", "type": "static", "materials": STEEL, **kw})


def refusal(**kw) -> tuple[tuple, str]:
    with pytest.raises(ValidationError) as err:
        study(**kw)
    errors = err.value.errors()
    assert len(errors) == 1, errors
    return errors[0]["loc"], errors[0]["msg"]


# ----------------------------------------------------------------------------------- a result id inside a study
@pytest.mark.parametrize(("given", "written"), [
    ("res_7aa4b3d66a ", "res_7aa4b3d66a"), (" res_7aa4b3d66a", "res_7aa4b3d66a"), ("RES_7AA4B3D66A", "res_7aa4b3d66a"),
    ("Res_7aa4b3d66a\n", "res_7aa4b3d66a"),
])
def test_a_result_id_with_a_space_or_a_capital_is_refused_with_its_field_and_the_id_to_write(given, written):
    loc, msg = refusal(type="thermal_stress", temperature_from=given)
    assert loc == ("temperature_from",)
    assert f"{given!r} is not the id of a result" in msg and msg.endswith(f"write '{written}'")
    loc, msg = refusal(loads=[{"kind": "temperature_result", "result_id": given}])
    assert loc == ("loads", 0, "temperature_result", "result_id") and msg.endswith(f"write '{written}'")
    assert study(type="thermal_stress", temperature_from=written).temperature_from == written  # the hint works


@pytest.mark.parametrize("given", ["..\\..\\res_7aa4b3d66a", "../res_7aa4b3d66a", "results/res_7aa4b3d66a", "C:\\ws\\results\\res_1", "res 1", "res.1",
                                   " ", "\t", "res_1;res_2", "r" * 129])
def test_a_path_or_any_other_text_that_is_no_id_is_refused_with_its_field(given):
    loc, msg = refusal(type="thermal_stress", temperature_from=given)
    assert loc == ("temperature_from",) and "is not the id of a result: ids look like 'res_3f9a1c2b7d'" in msg and "results.list" in msg
    loc, msg = refusal(loads=[{"kind": "temperature_result", "result_id": given}])
    assert loc == ("loads", 0, "temperature_result", "result_id") and "is not the id of a result" in msg


def test_an_empty_result_id_is_refused():
    assert refusal(type="thermal_stress", temperature_from="")[0] == ("temperature_from",)
    assert refusal(loads=[{"kind": "temperature_result", "result_id": ""}])[0] == ("loads", 0, "temperature_result", "result_id")


@pytest.mark.parametrize("good", ["res_7aa4b3d66a", "res_thermal", "result-17", "r-1", "earlier", "0"])
def test_an_id_as_the_store_writes_it_is_taken(good):
    assert study(type="thermal_stress", temperature_from=good).temperature_from == good
    assert study(loads=[{"kind": "temperature_result", "result_id": good}]).loads[0].result_id == good
    assert TemperatureFromResult(result_id=good).result_id == good


def test_no_temperature_source_is_still_none_and_the_schema_is_as_it_was():
    assert study().temperature_from is None and "temperature_from" in study().model_dump()
    assert StudySpec.model_json_schema()["properties"]["temperature_from"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert TemperatureFromResult.model_json_schema()["properties"]["result_id"]["type"] == "string"


# ----------------------------------------------------------------------------------- the example of a pressure load
def test_the_example_of_a_pressure_load_is_a_pressure_and_not_a_stiffness():
    """The hint of a mistyped pressure load read "... 'magnitude': '200 GPa'": Young's modulus of steel as a load."""
    from fea.core.study import PressureLoad

    faces = {"by": "id", "ids": [1]}
    assert PressureLoad.model_json_schema()["properties"]["magnitude"]["description"] == "A number in Pa, or text with units such as '2 MPa'."
    assert PressureLoad(faces=faces, magnitude="2 MPa").magnitude == 2e6 and PressureLoad(faces=faces, magnitude=5.0).magnitude == 5.0
    assert PressureLoad(faces=faces, magnitude="2 MPa").model_dump()["magnitude"] == 2e6
    with pytest.raises(ValidationError, match="wrong kind of unit; expected something convertible to Pa"):
        PressureLoad(faces=faces, magnitude="2 mm")
    assert "'200 GPa'" in Material.model_json_schema()["properties"]["youngs_modulus"]["description"]  # a stiffness keeps its own


# ----------------------------------------------------------------------------------- names and notes
def test_a_study_name_has_1_to_120_characters():
    """study.update took an empty name and one of 3000 characters, which then filled every verdict, card and picture."""
    from fea.core.study import STUDY_NAME_MAX

    assert STUDY_NAME_MAX == 120
    assert refusal(name="") == (("name",), "String should have at least 1 character")
    assert refusal(name="x" * 121) == (("name",), "String should have at most 120 characters")
    assert refusal(name="x" * 3000)[0] == ("name",)
    for good in ("b", "x" * 120, "Bracket, load case 3 (bolts tight)", "Träger 20×20 – Variante β", "支架 静力"):
        assert study(name=good).name == good
    schema = StudySpec.model_json_schema()["properties"]["name"]
    assert (schema["minLength"], schema["maxLength"]) == (1, 120) and "1 to 120 characters on one line" in schema["description"]


CONTROL = ["a\x00b", "two\nlines", "a\tb", "carriage\rreturn", "bell\x07", "esc\x1b[31m", "del\x7f", "c1\x85"]


@pytest.mark.parametrize("text", CONTROL)
def test_a_control_character_is_refused_in_names_and_notes(text):
    """A name "a\\x00b\\nc" was stored and shown in every later answer; a line break in a name starts a new line of a solver deck."""
    steel = {"name": "m", "youngs_modulus": 2e11, "poisson_ratio": 0.3, "density": 7850.0}
    event = {"type": "dynamic", "transient": {"duration": 0.001}}
    cases = {
        ("name",): {"name": text},
        ("assumptions", 1): {"assumptions": ["The bolts are tight.", text]},
        ("amplitudes", 0, "name"): {"amplitudes": [{"name": text, "points": [[0, 0], [1, 1]]}]},
        ("rigid_walls", 0, "name"): {**event, "rigid_walls": [{"name": text, "point": [0, 0, 0], "normal": [0, 0, 1]}]},
    }
    for where, given in cases.items():
        loc, msg = refusal(**given)
        assert loc == where and "holds a control character" in msg and "write it on one line" in msg, (where, msg)
    for field in ("name", "source"):
        with pytest.raises(ValidationError, match="holds a control character"):
            Material(**{**steel, field: text})
    with pytest.raises(ValidationError, match="holds a control character"):
        study(materials=[{"material": {**steel, "name": text}}])


def test_plain_names_and_notes_are_taken_as_they_are():
    from fea.core.materials import get_material

    spec = study(type="dynamic", transient={"duration": 0.001}, assumptions=["The bolts are tight.", "Ölfilm vernachlässigt – µ = 0.1"],
                 amplitudes=[{"name": "ramp up", "points": [[0, 0], [1, 1]]}], rigid_walls=[{"name": "floor #1", "point": [0, 0, 0], "normal": [0, 0, 1]}, {"point": [0, 0, 1], "normal": [0, 0, -1]}])
    assert spec.assumptions[1] == "Ölfilm vernachlässigt – µ = 0.1" and spec.amplitudes[0].name == "ramp up"
    assert [w.name for w in spec.rigid_walls] == ["floor #1", None]
    assert all(m.name.isprintable() and m.source.isprintable() for m in map(get_material, ("steel", "copper", "abs")))  # the library passes its own rule


# ----------------------------------------------------------------------------------- temperatures around a cooled part
def cooled(**environment) -> StudySpec:
    return study(type="electronics_cooling", thermal=[{"kind": "internal_heat", "power": 2.0}], environment=environment)


@pytest.mark.parametrize("field", ["air_temperature", "surroundings_temperature"])
@pytest.mark.parametrize("given", [1e30, 1e300, 4000.01, "5000 K", "3800 degC", "1e6 degF"])
def test_a_cooling_temperature_that_no_part_could_be_in_is_refused(field, given):
    """air_temperature 1e30 was stored, and the checks before a run then stopped with 'Ra must be zero or a positive number'."""
    from fea.core.study import COOLING_TEMPERATURE_MAX

    assert COOLING_TEMPERATURE_MAX == 4000.0
    with pytest.raises(ValidationError) as err:
        cooled(**{field: given})
    error, = err.value.errors()
    assert error["loc"] == ("environment", field)
    assert "K is above 4000 K, where no solid part is left to cool" in error["msg"] and "a bare number is kelvin" in error["msg"]


@pytest.mark.parametrize(("given", "kelvin"), [(4000, 4000.0), ("4000 K", 4000.0), ("85 degC", 358.15), (293.15, 293.15), (20, 20.0), (0, 0.0), ("-40 degC", 233.15)])
def test_a_cooling_temperature_up_to_the_limit_is_taken_as_before(given, kelvin):
    env = cooled(air_temperature=given, surroundings_temperature=given).environment
    assert env.air_temperature == pytest.approx(kelvin) and env.surroundings_temperature == pytest.approx(kelvin)
    plain = cooled().environment  # nothing given: the defaults, and the same dump as before
    assert (plain.air_temperature, plain.surroundings_temperature, plain.pressure, plain.gravity) == (293.15, None, 101325.0, (0.0, 0.0, -9.80665))
    assert plain.model_dump() == {"air_temperature": 293.15, "pressure": 101325.0, "gravity": (0.0, 0.0, -9.80665), "velocity": None,
                                  "surroundings_temperature": None, "emissivity": None, "fluid": "air", "faces": None}


def test_the_other_refusals_of_a_cooling_temperature_keep_their_words():
    for given, says in (("2 mm", "wrong kind of unit; expected something convertible to K"), (-5, "below absolute zero"),
                        ("20 delta_degC", "is a temperature difference, and a temperature is asked here")):
        with pytest.raises(ValidationError, match=says):
            cooled(air_temperature=given)
