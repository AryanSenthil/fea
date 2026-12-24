"""A cooling run without gravity has no natural convection, and none of its rows says it has."""

from cooling_models import box_model

from fea.cooling.model import Environment, _environment_assumptions
from fea.cooling.study import run_cooling_study
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import CoolingEnvironment, InternalHeat, MaterialAssignment, StudySpec
from fea.core.testing import box_mesh

ALUMINIUM = get_material("aluminum_6061_t6")


def plate_study(**environment) -> StudySpec:
    env = CoolingEnvironment(emissivity=0.85, faces=FacesById(ids=[3, 4]), **environment)
    return StudySpec(type="electronics_cooling", name="plate", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
                     thermal=[InternalHeat(bodies=BodiesById(ids=[1]), power=2.0)], environment=env)


def said(**environment) -> list[str]:
    H, W, t = 0.12, 0.10, 0.004
    result = run_cooling_study(box_mesh((W, t, H), (4, 1, 4)), plate_study(**environment), {1: ALUMINIUM}, box_model(W, t, H))
    return [a.text for a in result.assumptions]


def test_no_row_of_a_weightless_run_speaks_of_natural_convection_as_if_it_cooled():
    """Before: 'no convection (still air and zero gravity)' beside 'only natural convection can carry heat away' and
    'Faces 3, 4: natural convection, 0.149 W/(m^2 K)'."""
    rows = said(gravity=(0.0, 0.0, 0.0))
    assert any("no convection (still air and zero gravity), only conduction into the air" in t for t in rows)
    assert any(t.startswith("The air is still: no fan, wind or draught (none given). Gravity is zero, so nothing drives natural convection either") for t in rows)
    film = [t for t in rows if t.startswith("Faces 3, 4:")]
    assert len(film) == 1 and film[0].startswith("Faces 3, 4: no convection without gravity, only conduction into the still air, ")
    assert " at zero buoyancy; within about " in film[0]
    for t in rows:
        assert "only natural convection" not in t and "natural convection only" not in t and ": natural convection," not in t, t
    # still air that was given as a velocity of zero: the engine's own row
    given = said(gravity=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
    assert "Still air: gravity is zero, so no convection, only conduction into the air, no fan or draught." in given
    assert not any("natural convection only" in t for t in given)


def test_with_gravity_the_rows_are_the_old_ones():
    rows = said()
    assert "The air is still: no fan, wind or draught (none given), so only natural convection can carry heat away." in rows
    assert any(t.startswith("Faces 3, 4: natural convection, ") and "zero buoyancy" not in t for t in rows)
    assert not any("Gravity is zero" in t or "without gravity" in t for t in rows)


def test_the_engine_s_own_row_on_still_fluid():
    def still(**values) -> str:
        (row,) = [a.text for a in _environment_assumptions(Environment(**values)) if a.text.startswith("Still ")]
        return row

    assert still() == "Still air: natural convection only, no fan or draught."
    assert still(gravity=(0.0, 0.0, 0.0)) == "Still air: gravity is zero, so no convection, only conduction into the air, no fan or draught."
    assert still(fluid="water", gravity=(0.0, 0.0, 0.0)) == "Still water: gravity is zero, so no convection, only conduction into the water, no fan or draught."
