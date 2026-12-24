"""Fields of the study contract that had no description: a schema reader could not tell what they do.

Two fields are the same thing under two names (what a face radiates to): each description names the other.
"""

from __future__ import annotations

import pytest

from fea.core.geometry import FacesById
from fea.core.materials import Material
from fea.core.study import (
    Amplitude,
    CoolingEnvironment,
    MeshRecipe,
    ModalOptions,
    Radiation,
    StudySpec,
    ThermalOptions,
)

UNITS = "A number in K, or text with units such as '25 degC'."


@pytest.mark.parametrize(("model", "field", "says"), [
    (ModalOptions, "n_modes", ["natural frequencies", "lowest first", "Default: 6."]),
    (CoolingEnvironment, "emissivity", ["also radiates", "above 0 and up to 1", "Default: radiation is left out"]),
    (CoolingEnvironment, "fluid", ["'air' or 'water'", "Default: 'air'."]),
    (CoolingEnvironment, "critical_reynolds", ["turns turbulent", "only with a velocity", "Default: 5e5."]),
    (CoolingEnvironment, "surroundings_temperature", ["radiate to", "calls the same thing ambient_temperature", "Default: the air temperature.", UNITS]),
    (Radiation, "ambient_temperature", ["radiate to", "calls the same thing environment.surroundings_temperature", UNITS]),
    # the last round: 'fea schema study.update' had no text for these
    (Material, "plastic_curve", ["[[true stress, equivalent plastic strain], ...] starting at [yield, 0]", "[['276 MPa', 0], ['310 MPa', 0.08]]",
                                 "fraction", "stays constant", "Default: none"]),
    (CoolingEnvironment, "air_temperature", ["air or water", "far from the part", "At most 4000 K.", "Default: 293.15 K (20 degC).", UNITS]),
    (CoolingEnvironment, "pressure", ["Pressure of the air", "density", "Default: 101325 Pa (sea level).", "A number in Pa, or text with units such as '101.3 kPa'."]),
    (CoolingEnvironment, "gravity", ["[gx, gy, gz]", "tops, sides and bottoms", "text with units such as '9.81 m/s^2'", "Default: [0, 0, -9.80665], down along -Z."]),
    (MeshRecipe, "fidelity", ["quick: about 25 elements along the part's diagonal and 8 around a full circle", "accurate: about 60 and 16, and 3 through",
                              "custom:", "'size' is needed", "Default: accurate."]),
    (MeshRecipe, "size", ["Target element size", "Default: chosen from the size of the part", "A number in m, or text with units such as '2 mm'."]),
    (Amplitude, "name", ["gives as its 'amplitude'"]),
    (Amplitude, "points", ["[[time, factor], ...]", "[[0, 0], ['5 ms', 1]]", "multiplies the value", "linear between the points", "text with units such as '5 ms'"]),
    (ThermalOptions, "transient", ["followed in time from initial_temperature", "steady state", "Default: false."]),
    (ThermalOptions, "initial_temperature", ["at time zero of a transient thermal study", "Default: 293.15 K (20 degC).", UNITS]),
    (Radiation, "emissivity", ["above 0 and up to 1", "About 0.9 for paint", "below 0.1 for bare polished metal"]),
    (StudySpec, "name", ["1 to 120 characters on one line"]),
])
def test_the_field_says_what_it_does(model, field, says):
    text = model.model_json_schema()["properties"][field].get("description", "")
    assert all(part in text for part in says), text
    assert model.model_fields[field].description == text


def test_the_descriptions_reach_the_schema_of_a_study_and_change_no_default():
    defs = StudySpec.model_json_schema()["$defs"]
    assert "description" in defs["ModalOptions"]["properties"]["n_modes"] and "description" in defs["CoolingEnvironment"]["properties"]["fluid"]
    env = CoolingEnvironment()
    assert (env.emissivity, env.fluid, env.critical_reynolds, env.surroundings_temperature, ModalOptions().n_modes) == (None, "air", 5e5, None, 6)
    assert "critical_reynolds" not in env.model_dump()  # still left out of a dump at its default: ids stay the same
    assert Radiation.model_fields["ambient_temperature"].is_required()


@pytest.mark.parametrize(("model", "given"), [
    (CoolingEnvironment, {"ambient_temperature": "30 degC"}),
    (Radiation, {"faces": FacesById(ids=[1]), "emissivity": 0.5, "surroundings_temperature": "30 degC"}),
])
def test_each_name_is_taken_only_where_it_belongs(model, given):
    """No alias: in an environment 'ambient' would as well mean the air, so the other name is refused, not guessed at."""
    with pytest.raises(ValueError):
        model(**given)


def test_the_new_descriptions_change_no_default_and_no_dump():
    """A description is words only: what a study holds, and so what is stored and compared, is as it was."""
    assert (MeshRecipe().fidelity, MeshRecipe().size, ThermalOptions().transient, ThermalOptions().initial_temperature) == ("accurate", None, False, 293.15)
    env = CoolingEnvironment()
    assert (env.air_temperature, env.pressure, env.gravity) == (293.15, 101325.0, (0.0, 0.0, -9.80665))
    assert Material(name="m", youngs_modulus=2e11, poisson_ratio=0.3, density=7850.0).plastic_curve is None
    assert Radiation.model_fields["emissivity"].is_required() and Amplitude.model_fields["name"].is_required() and Amplitude.model_fields["points"].is_required()
    assert MeshRecipe().model_dump()["fidelity"] == "accurate" and ThermalOptions().model_dump() == {"transient": False, "initial_temperature": 293.15}
    amplitude = Amplitude(name="ramp", points=[[0, 0], ["5 ms", 1]])
    assert amplitude.model_dump() == {"name": "ramp", "points": [(0.0, 0.0), (0.005, 1.0)]}


def test_the_example_of_a_plastic_curve_is_one_the_material_takes():
    made = Material(name="m", youngs_modulus="69 GPa", poisson_ratio=0.33, density="2700 kg/m^3", yield_strength="276 MPa",
                    plastic_curve=[["276 MPa", 0], ["310 MPa", 0.08]])
    assert made.plastic_curve == [(276e6, 0.0), (310e6, 0.08)]


def test_the_numbers_of_the_fidelity_text_are_the_meshers():
    recipes = pytest.importorskip("fea.mesh.recipes")
    quick, accurate = recipes.FIDELITY_DEFAULTS["quick"], recipes.FIDELITY_DEFAULTS["accurate"]
    assert (quick.bbox_divisions, quick.elements_per_circle) == (25, 8)
    assert (accurate.bbox_divisions, accurate.elements_per_circle, accurate.elements_through_thickness) == (60, 16, 3)
