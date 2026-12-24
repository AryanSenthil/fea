"""The material commands: the library as a list, one material in full, and a custom material tested against the contract."""

from __future__ import annotations

import pytest
from test_study_parts import AIM_CHARS, ask, chars

import fea.commands.materials  # noqa: F401 - registers the commands
from fea.core.errors import InputError, NotFoundError
from fea.core.materials import LIBRARY
from fea.core.study import StudyType

ALLOY = {"name": "cast_alloy_from_supplier", "youngs_modulus": "71 GPa", "poisson_ratio": 0.33, "density": "2.68 g/cm^3", "yield_strength": "165 MPa",
         "source": "supplier data sheet, batch average"}


def test_the_library_is_listed_with_numbers_and_words(workspace):
    out = ask(workspace, "materials.list")
    assert [row.name for row in out.materials] == list(LIBRARY) and len(out.materials) >= 5
    steel = next(row for row in out.materials if row.name == "steel")
    assert steel.youngs_modulus == pytest.approx(210e9) and steel.density == pytest.approx(7850.0) and steel.yield_strength == pytest.approx(250e6)
    assert "210 GPa" in steel.text and "7850 kg/m³" in steel.text and "250 MPa" in steel.text
    assert "generic" in out.note.lower() or "handbook" in out.note.lower()  # what a library value is worth goes with the list
    assert chars(out) < AIM_CHARS


@pytest.mark.parametrize("name", list(LIBRARY))
def test_every_library_material_is_shown_in_full(workspace, name):
    out = ask(workspace, "materials.get", name=name)
    material = LIBRARY[name]
    assert out.name == name and out.properties["youngs_modulus"] == pytest.approx(material.youngs_modulus)
    assert set(out.properties) | set(out.not_given) >= {"youngs_modulus", "poisson_ratio", "density", "yield_strength", "conductivity", "thermal_expansion"}
    assert not set(out.properties) & set(out.not_given) and out.source
    uses = {use.study_type: use for use in out.usable_for}
    assert set(uses) >= {t.value for t in StudyType} and uses["static"].usable and uses["modal"].usable
    assert all(use.usable or use.needs for use in out.usable_for)  # a "no" always says what is missing
    assert chars(out) < AIM_CHARS


def test_what_get_returns_can_be_checked_and_assigned(workspace):
    """The properties of a library material, renamed and changed, are a custom material: materials.check takes them as they are."""
    properties = {**ask(workspace, "materials.get", name="steel").properties, "name": "steel_measured", "youngs_modulus": "205 GPa", "source": "tensile test"}
    out = ask(workspace, "materials.check", material=properties)
    assert out.valid and out.problems == [] and out.material.properties["youngs_modulus"] == pytest.approx(205e9)
    made = ask(workspace, "study.create", name="Custom material", type="static")
    done = ask(workspace, "study.update", study_id=made.study_id, replace={"materials": [{"material": properties}]})
    assert done.changed and "replace={'materials'" in out.assign_with


def test_a_custom_material_is_told_what_it_can_be_used_for(workspace):
    out = ask(workspace, "materials.check", material=ALLOY)
    assert out.valid and out.material.name == "cast_alloy_from_supplier" and out.material.source == "supplier data sheet, batch average"
    assert out.material.properties["youngs_modulus"] == pytest.approx(71e9) and out.material.properties["density"] == pytest.approx(2680.0)  # read into SI
    uses = {use.study_type: use for use in out.material.usable_for}
    assert uses["static"].usable and uses["modal"].usable and uses["buckling"].usable
    assert not uses["thermal"].usable and any("conductivity" in need for need in uses["thermal"].needs)
    assert not uses["thermal_stress"].usable and any("expansion" in need for need in uses["thermal_stress"].needs)
    assert {"conductivity", "thermal_expansion", "specific_heat"} <= set(out.material.not_given)
    assert chars(out) < AIM_CHARS


def test_a_value_in_the_wrong_unit_is_questioned_not_refused(workspace):
    """210 for 210 GPa: the contract takes it (a bare number is Pa), so the answer has to say what it looks like."""
    out = ask(workspace, "materials.check", material={"name": "typed_in_gpa", "youngs_modulus": 210, "poisson_ratio": 0.3, "density": 7850})
    assert out.valid and out.material.warnings and any("210" in w and "Pa" in w for w in out.material.warnings), out.material.warnings


def test_a_library_name_with_other_values_is_pointed_out(workspace):
    out = ask(workspace, "materials.check", material={"name": "steel", "youngs_modulus": "190 GPa", "poisson_ratio": 0.3, "density": 7850})
    assert out.valid and "also a library material" in out.material.warnings[0]


BAD = [
    ({"name": "x", "youngs_modulus": "70 GPa", "poisson_ratio": 0.7, "density": 2700}, "poisson_ratio"),
    ({"name": "x", "youngs_modulus": "70 GPa", "poisson_ratio": 0.3, "density": "2700 kg/m"}, "density"),
    ({"name": "x", "youngs_modulus": "-70 GPa", "poisson_ratio": 0.3, "density": 2700}, "youngs_modulus"),
    ({"name": "x", "poisson_ratio": 0.3, "density": 2700}, "youngs_modulus"),
    ({"name": "x", "youngs_modulus": "70 GPa", "poisson_ratio": 0.3, "density": 2700, "colour": "grey"}, "colour"),
    # refused by the contract since its review
    ({"name": "x", "youngs_modulus": "70 GPa", "poisson_ratio": 0.3, "density": 2700, "conductivity": -50}, "conductivity"),
    ({"name": "x", "youngs_modulus": "70 GPa", "poisson_ratio": 0.3, "density": 2700, "specific_heat": 0}, "specific_heat"),
    ({"name": "x", "youngs_modulus": "70 GPa", "poisson_ratio": 0.3, "density": 2700, "yield_strength": "-1 MPa"}, "yield"),
    ({"name": "x", "youngs_modulus": "1e999 Pa", "poisson_ratio": 0.3, "density": 2700}, "youngs_modulus"),
]


@pytest.mark.parametrize(("material", "word"), BAD, ids=[f"{i}-{b[1]}" for i, b in enumerate(BAD)])
def test_a_material_the_contract_refuses_gets_an_answer_not_an_error(workspace, material, word):
    out = ask(workspace, "materials.check", material=material)
    assert not out.valid and out.material is None and out.assign_with is None and out.problems
    said = " ".join(f"{p.field} {p.message} {p.hint}" for p in out.problems)
    assert word in said, said
    assert "pydantic" not in said.lower() and all(p.message for p in out.problems)


def test_bad_calls_are_project_errors(workspace):
    with pytest.raises(NotFoundError) as unknown:
        ask(workspace, "materials.get", name="unobtainium")
    assert unknown.value.code == "unknown_material" and "steel" in unknown.value.hint and "materials.check" in unknown.value.hint
    for name, args in (("materials.get", {}), ("materials.check", {}), ("materials.check", {"material": "steel"}), ("materials.list", {"all": True})):
        with pytest.raises(InputError) as bad:
            ask(workspace, name, **args)
        assert bad.value.code == "invalid_input" and bad.value.hint
    with pytest.raises(InputError) as not_a_number:  # the engine refuses a number that is not finite before any command sees it
        ask(workspace, "materials.check", material={"name": "x", "youngs_modulus": float("nan"), "poisson_ratio": 0.3, "density": 2700})
    assert "material.youngs_modulus" in not_a_number.value.message and "finite" in not_a_number.value.message


def test_a_library_material_cannot_be_changed_by_a_command(workspace):
    """The library is shared by every study of the process; the commands hand out numbers, never the object itself."""
    before = LIBRARY["steel"].model_dump()
    out = ask(workspace, "materials.get", name="steel")
    out.properties["youngs_modulus"] = 1.0
    ask(workspace, "materials.check", material={**before, "name": "steel", "youngs_modulus": "1 GPa"})
    assert LIBRARY["steel"].model_dump() == before and ask(workspace, "materials.get", name="steel").properties["youngs_modulus"] == pytest.approx(210e9)
