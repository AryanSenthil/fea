"""Materials: a library that one caller cannot change for the next, and values that cannot be physical
(review findings 3, 19, 20, 21)."""

import copy

import pytest
from pydantic import ValidationError

from fea.core.materials import LIBRARY, Material, get_material


def make(**kw) -> Material:
    return Material(**{"name": "x", "youngs_modulus": 200e9, "poisson_ratio": 0.3, "density": 7800.0, **kw})


# ------------------------------------------------------------------- the shared library (finding 3)
def test_a_library_material_cannot_be_changed_in_place():
    steel = get_material("steel")
    with pytest.raises(TypeError, match="read-only"):
        steel.youngs_modulus = 70e9  # used to change steel for every later study in the process
    with pytest.raises(TypeError, match="read-only"):
        LIBRARY["copper"].yield_strength = 1.0
    assert get_material("steel").youngs_modulus == pytest.approx(210e9)  # handbook value, by hand: 210 GPa
    assert get_material("copper").yield_strength == pytest.approx(70e6)


def test_the_same_name_still_gives_the_same_object():
    # engines group bodies by material object, so the library must keep handing out one object per name
    assert get_material("steel") is get_material("Steel") is LIBRARY["steel"]
    assert get_material("Aluminum 6061-T6") is LIBRARY["aluminum_6061_t6"]


def test_a_copy_of_a_library_material_is_free_to_change():
    mine = get_material("steel").model_copy(update={"youngs_modulus": 70e9})
    mine.density = 1.0
    deep = copy.deepcopy(get_material("steel"))
    deep.name = "my steel"
    dumped = Material.model_validate(get_material("steel").model_dump())
    dumped.poisson_ratio = 0.25
    steel = get_material("steel")
    assert (steel.youngs_modulus, steel.density, steel.name, steel.poisson_ratio) == (210e9, 7850.0, "steel", 0.30)
    assert mine.youngs_modulus == 70e9 and mine == mine.model_copy() and dumped != steel


def test_a_material_of_the_callers_own_stays_mutable_and_passes_through():
    own = make()
    own.youngs_modulus = 1e9
    assert get_material(own) is own and own.youngs_modulus == 1e9


# ----------------------------------------------------------------------- values (findings 19, 20, 21)
@pytest.mark.parametrize("field", ["youngs_modulus", "density", "thermal_expansion", "conductivity", "specific_heat",
                                   "yield_strength", "ultimate_strength", "reference_temperature"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), "1e999"])
def test_a_property_must_be_a_finite_number(field, value):
    with pytest.raises(ValidationError):
        make(**{field: value})  # NaN used to pass the "<= 0" test, and "1e999" became infinity


@pytest.mark.parametrize("field", ["conductivity", "specific_heat", "yield_strength", "ultimate_strength"])
@pytest.mark.parametrize("value", [-50.0, 0.0, "-460 J/(kg*K)"])
def test_conductivity_heat_capacity_and_strengths_must_be_positive(field, value):
    if isinstance(value, str) and field != "specific_heat":
        value = -1.0
    with pytest.raises(ValidationError, match="positive"):
        make(**{field: value})


def test_what_may_be_negative_or_absent_still_is():
    m = make(thermal_expansion=-1e-6, poisson_ratio=-0.2)  # some ceramics shrink when heated; auxetic foams
    assert m.thermal_expansion == -1e-6 and m.conductivity is None and m.yield_strength is None
    full = make(conductivity="167 W/(m*K)", specific_heat="0.9 J/(g*K)", yield_strength="276 MPa", ultimate_strength="310 MPa")
    assert (full.conductivity, full.specific_heat, full.yield_strength, full.ultimate_strength) == (
        pytest.approx(167.0), pytest.approx(900.0), pytest.approx(276e6), pytest.approx(310e6))


@pytest.mark.parametrize("curve", [
    [(-100e6, 0.0), (150e6, 0.02)],  # a negative yield stress
    [(0.0, 0.0), (150e6, 0.02)],
    [(250e6, 0.0), (-1.0, 0.02)],
    [(250e6, 0.0), (300e6, float("nan"))],  # NaN passed the "must increase" test
    [(250e6, 0.0), (300e6, float("inf"))],
    [(250e6, 0.0), (300e6, float("nan")), (400e6, 0.2)],  # a NaN between two valid points
    [(250e6, 0.0), (float("nan"), 0.1)],
])
def test_a_plastic_curve_needs_positive_stresses_and_finite_strains(curve):
    with pytest.raises(ValidationError):
        make(plastic_curve=curve)


def test_plastic_curves_that_were_valid_still_are():
    hardening = make(yield_strength="250 MPa", plastic_curve=[("250 MPa", 0), ("300 MPa", 0.02), (400e6, 0.2)])
    assert hardening.plastic_curve == [(250e6, 0.0), (300e6, 0.02), (400e6, 0.2)]
    softening = make(plastic_curve=[(250e6, 0.0), (1e6, 1e-6)])  # a falling curve is the solver's to judge
    assert softening.plastic_curve[1] == (1e6, 1e-6)
    assert make(plastic_curve=[]).plastic_curve == [] and make(plastic_curve=None).plastic_curve is None
    with pytest.raises(ValidationError):
        make(plastic_curve=[(250e6, 0.01), (300e6, 0.02)])  # must start at zero plastic strain (as before)
