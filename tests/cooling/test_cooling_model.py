"""Film coefficients of surfaces and CAD faces: orientation, regime, inputs, and the assumptions that go with them."""

import math

import numpy as np
import pytest
from cooling_models import box_model, cylinder_face, model_of

from fea.cooling import Environment, Surface, conditions_for_faces, film_coefficient, surface_from_face
from fea.cooling import correlations as corr
from fea.cooling.fluids import air
from fea.core.errors import InputError, SelectionError
from fea.core.geometry import FaceInfo
from fea.core.study import Convection, MaterialAssignment, Radiation, StudySpec

STILL = Environment(air_temperature="20 degC")
HOT = 333.15


def plate(normal, size=0.1, **kw):
    return Surface(kind="plate", normal=normal, area=size * size, **kw)


def tilted(deg):
    """Normal of a plate tilted ``deg`` from vertical towards facing up."""
    a = math.radians(deg)
    return (math.cos(a), 0.0, math.sin(a))


# ------------------------------------------------------------------ one surface
def test_vertical_plate_is_the_correlation_at_film_temperature():
    r = film_coefficient(plate((1, 0, 0)), STILL, surface_temperature=HOT)
    s = air((HOT + 293.15) / 2)
    c = corr.vertical_plate(corr.rayleigh(40.0, 0.1, s), s.prandtl)
    assert r.coefficient == pytest.approx(c.nusselt * s.conductivity / 0.1, rel=1e-12)
    assert r.regime == "natural" and r.correlations[0].name == c.name and not r.flags


def test_incropera_9_2_with_our_own_air():
    """End to end: the fireplace door of Incropera 9.2 (h = 7.0 W/m2K, 1060 W) with this module's air properties."""
    door = Surface(normal=(1, 0, 0), area=0.71 * 1.02, height=0.71)
    r = film_coefficient(door, Environment(air_temperature=296.15), surface_temperature=505.15)
    assert r.coefficient == pytest.approx(7.0, rel=0.01)
    assert r.coefficient * 0.71 * 1.02 * 209 == pytest.approx(1060, rel=0.01)


def test_orientation_order_and_symmetry():
    up, side, down = (film_coefficient(plate(n), STILL, surface_temperature=HOT).coefficient for n in ((0, 0, 1), (1, 0, 0), (0, 0, -1)))
    assert up > side > down
    # a cold plate mirrors a hot one
    cold_down = film_coefficient(plate((0, 0, -1)), STILL, surface_temperature=253.15)
    assert cold_down.natural.name == "horizontal plate, hot face up"
    # turning gravity round turns the answer round
    flipped = film_coefficient(plate((0, 0, -1)), STILL.model_copy(update={"gravity": (0, 0, 9.80665)}), surface_temperature=HOT)
    assert flipped.coefficient == pytest.approx(up, rel=1e-12)


def test_tilt_is_continuous_and_meets_both_ends():
    h = np.array([film_coefficient(plate(tilted(t)), STILL, surface_temperature=HOT).coefficient for t in np.linspace(-90, 90, 1441)])
    fine, coarse = np.max(np.abs(np.diff(h))), np.max(np.abs(np.diff(h[::2])))
    assert fine < 0.6 * coarse  # a jump would keep its size when the steps are halved
    assert h[0] == pytest.approx(film_coefficient(plate((0, 0, -1)), STILL, surface_temperature=HOT).coefficient)
    assert h[-1] == pytest.approx(film_coefficient(plate((0, 0, 1)), STILL, surface_temperature=HOT).coefficient)
    assert film_coefficient(plate(tilted(45)), STILL, surface_temperature=HOT).uncertainty == 0.25


def test_heat_flux_input_balances_convection_and_radiation():
    for q in (500.0, 50.0, -100.0):
        r = film_coefficient(plate((0, 0, 1)), STILL, heat_flux=q, emissivity=0.8)
        Ts = r.surface_temperature
        carried = r.coefficient * (Ts - 293.15) + corr.radiation_coefficient(0.8, Ts, 293.15) * (Ts - 293.15)
        assert carried == pytest.approx(q, rel=1e-6)
    bare = film_coefficient(plate((0, 0, 1)), STILL, heat_flux=500.0)
    assert bare.coefficient * (bare.surface_temperature - 293.15) == pytest.approx(500.0, rel=1e-6)
    with pytest.raises(InputError):
        film_coefficient(plate((0, 0, 1)), STILL)


def test_forced_flow_along_a_plate_is_the_flat_plate_law():
    env = Environment(air_temperature=293.15, velocity=("5 m/s", 0, 0))
    r = film_coefficient(plate((0, 0, 1)), env, surface_temperature=HOT)
    s = air((HOT + 293.15) / 2)
    h = 0.664 * math.sqrt(5 * 0.1 / s.nu) * s.prandtl ** (1 / 3) * s.conductivity / 0.1
    assert r.regime == "forced" and r.forced_coefficient == pytest.approx(h, rel=1e-12)
    assert h <= r.coefficient < 1.05 * h  # natural convection adds a little
    thin = film_coefficient(plate((0, 0, 1)), env.model_copy(update={"pressure": 50e3}), surface_temperature=HOT)
    assert thin.forced_coefficient == pytest.approx(h * math.sqrt(50e3 / 101325), rel=1e-9)  # altitude lowers h


@pytest.mark.parametrize("surface", [
    Surface(kind="cylinder", axis=(1, 0, 0), diameter=0.01, length=0.1), Surface(normal=(0, 1, 0), area=0.01)], ids=["rod", "plate"])
def test_flow_angle_makes_no_jump(surface):
    def h(deg):
        a = math.radians(deg)
        env = Environment(velocity=(5 * math.cos(a), -5 * math.sin(a), 0))
        return film_coefficient(surface, env, surface_temperature=HOT).coefficient

    values = np.array([h(t) for t in np.linspace(5, 90, 1361)])
    fine, coarse = np.max(np.abs(np.diff(values))), np.max(np.abs(np.diff(values[::2])))
    assert fine < 0.6 * coarse + 1e-9
    assert h(90) >= h(45) >= h(5)


def test_faces_across_the_flow_are_flagged():
    env = Environment(velocity=(3.0, 0, 0))
    front, back, side = (film_coefficient(plate(n), env, surface_temperature=HOT) for n in ((-1, 0, 0), (1, 0, 0), (0, 1, 0)))
    assert "strikes" in front.flags[0] and "wake" in back.flags[0] and not side.flags
    assert front.uncertainty == back.uncertainty == 0.50 > side.uncertainty


def test_mixed_convection_direction():
    def at(w):
        return film_coefficient(plate((1, 0, 0)), Environment(velocity=(0, 0, w)), surface_temperature=HOT)

    up, down = at(0.3), at(-0.3)
    assert up.regime == down.regime == "mixed"
    assert up.direction == "assisting" and down.direction == "opposing"
    big = max(up.natural_coefficient, up.forced_coefficient)
    assert up.coefficient > big > down.coefficient >= 0.75 * big
    assert len(up.correlations) == 2


def test_cylinders_and_spheres():
    pipe = Surface(kind="cylinder", axis=(0, 1, 0), diameter=0.1, length=1.0)
    # Incropera 9.4 (Waterloo worksheet: h = 7.228); the book's air table is for 1 bar
    r = film_coefficient(pipe, Environment(air_temperature=296.15, pressure=1e5), surface_temperature=438.15)
    assert r.coefficient == pytest.approx(7.228, rel=0.01)
    post = film_coefficient(Surface(kind="cylinder", axis=(0, 0, 1), diameter=0.01, length=0.1), STILL, surface_temperature=HOT)
    assert post.natural.name == "vertical cylinder"
    wind = Environment(air_temperature=299.35, velocity=(10, 0, 0))
    rod = film_coefficient(Surface(kind="cylinder", axis=(0, 1, 0), diameter=0.0127, length=0.094), wind, surface_temperature=401.55)
    assert rod.coefficient == pytest.approx(96.0, rel=0.01)  # Incropera 7.4, Churchill-Bernstein
    ball = film_coefficient(Surface(kind="sphere", diameter=0.15), Environment(air_temperature=303.15, velocity=(6, 0, 0)),
                            surface_temperature=573.15)
    assert ball.forced_coefficient == pytest.approx(25.12, rel=0.015)  # Cengel 12-70


def test_no_gravity_and_equal_temperature_still_answer():
    free = film_coefficient(plate((1, 0, 0)), Environment(gravity=(0, 0, 0)), surface_temperature=HOT)
    assert free.coefficient > 0 and any("no gravity" in f for f in free.flags)
    assert film_coefficient(plate((0, 0, 1)), STILL, surface_temperature=293.15).coefficient > 0


# ------------------------------------------------------------------ CAD faces
def test_box_faces_get_the_right_coefficients():
    model = box_model(0.12, 0.08, 0.05)
    out = conditions_for_faces(model, [1, 2, 3, 4, 5, 6], STILL, surface_temperature_guess=HOT)
    h = {c.faces.ids[0]: c.coefficient for c in out.conditions}
    assert h[6] > h[1] > h[5]  # top, side, bottom
    assert h[1] == h[2] == h[3] == h[4]  # all sides are equally tall
    top, side = out.films[6], out.films[1]
    assert side.natural_length == pytest.approx(0.05)
    assert top.natural_length == pytest.approx(0.12 * 0.08 / (2 * (0.12 + 0.08)))
    assert all(isinstance(c, Convection) and c.ambient_temperature == pytest.approx(293.15) for c in out.conditions)


def test_box_flow_lengths_follow_the_air():
    model = box_model(0.12, 0.08, 0.05)
    out = conditions_for_faces(model, [3, 6, 1], Environment(velocity=(4, 0, 0)), surface_temperature_guess=HOT)
    assert out.films[3].forced_length == out.films[6].forced_length == pytest.approx(0.12)
    assert out.films[1].flags  # the air strikes x0
    out = conditions_for_faces(model, [6], Environment(velocity=(0, 4, 0)), surface_temperature_guess=HOT)
    assert out.films[6].forced_length == pytest.approx(0.08)


def test_assumptions_are_complete_and_say_who_decided():
    model = box_model(0.12, 0.08, 0.05)
    env = Environment(air_temperature="35 degC")
    out = conditions_for_faces(model, range(1, 7), env, surface_temperature_guess=HOT)
    texts = [a.text for a in out.assumptions]
    for i, film in out.films.items():
        mine = [t for t in texts if t.startswith(f"Face {i},")]
        assert len(mine) == 1
        c = film.correlations[0]
        for needed in (c.name, c.source, f"{film.coefficient:.3g} W/(m^2 K)", f"+/-{100 * film.uncertainty:.0f} %",
                       f"Ra = {c.inputs['Ra']:.3g}", f"{HOT - 273.15:.1f} degC"):
            assert needed in mine[0]
    by_text = {a.text: a.source for a in out.assumptions}
    assert next(s for t, s in by_text.items() if t.startswith("Air temperature 35.0")) == "owner"
    assert next(s for t, s in by_text.items() if t.startswith("Gravity")) == "default"
    for phrase in ("not from a flow solution", "Radiation is left out", "bounding boxes", "natural convection only", "pressure 101.3 kPa"):
        assert any(phrase in t for t in texts), phrase


def test_radiation_conditions_and_view_factors():
    model = box_model(0.1, 0.1, 0.1)
    env = Environment(air_temperature=300.0, surroundings_temperature=290.0)
    out = conditions_for_faces(model, [1, 6], env, surface_temperature_guess={1: 330.0, 6: 340.0}, emissivity={1: 0.9, 6: 0.3},
                               view_factors={1: 0.5})
    rad = {c.faces.ids[0]: c for c in out.conditions if isinstance(c, Radiation)}
    assert rad[6].emissivity == pytest.approx(0.3) and rad[6].ambient_temperature == 290.0
    assert (rad[1].emissivity, rad[1].view_factor) == (0.9, 0.5)
    assert rad[1].effective_emissivity == pytest.approx(1 / (0.1 / 0.9 + 2))
    assert out.surface_temperatures == {1: 330.0, 6: 340.0}
    assert sum("emissivity" in a.text and a.text.startswith("Face") for a in out.assumptions) == 2


def test_conditions_fit_a_study():
    model = box_model(0.1, 0.1, 0.1)
    out = conditions_for_faces(model, [1, 6], STILL, surface_temperature_guess=HOT, emissivity=0.9)
    study = StudySpec(name="cooling", type="electronics_cooling", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                      thermal=out.conditions)
    assert StudySpec.model_validate(study.model_dump()).thermal == out.conditions


def test_round_faces():
    pin, bore, fillet = cylinder_face(1, 0.01, 0.05), cylinder_face(2, 0.003, 0.05, is_hole=True), cylinder_face(3, 0.002, 0.05, share=0.25)
    ball = FaceInfo(id=4, body=1, surface_type="sphere", area=4 * math.pi * 0.02**2, centroid=(0, 0, 0), bbox=(-0.02,) * 3 + (0.02,) * 3, radius=0.02)
    blob = FaceInfo(id=5, body=1, surface_type="bspline", area=0.004, centroid=(0, 0, 0), bbox=(0, 0, 0, 0.05, 0.01, 0.08))
    model = model_of([pin, bore, fillet, ball, blob])
    out = conditions_for_faces(model, [1, 2, 3, 4, 5], STILL, surface_temperature_guess=HOT)
    assert out.skipped == (2,) and any("insides of holes (faces 2)" in a.text for a in out.assumptions)
    assert out.films[1].natural.name == "vertical cylinder"
    strip = surface_from_face(fillet, STILL)
    assert strip.kind == "plate" and strip.normal == pytest.approx((1, 0, 0)) and strip.height == pytest.approx(0.05)
    assert out.films[4].natural.name.startswith("sphere")
    assert out.films[5].uncertainty == 0.40 and out.films[5].natural_length == pytest.approx(0.08)
    forced = conditions_for_faces(model, [2], STILL, surface_temperature_guess=HOT, holes="external")
    assert forced.films[2].uncertainty == 1.0


def test_bad_faces_are_refused():
    model = box_model(0.1, 0.1, 0.1)
    with pytest.raises(SelectionError):
        conditions_for_faces(model, [7], STILL, surface_temperature_guess=HOT)
    with pytest.raises(SelectionError):
        conditions_for_faces(model, [], STILL, surface_temperature_guess=HOT)
    with pytest.raises(InputError):
        conditions_for_faces(model, [1, 2], STILL, surface_temperature_guess={1: HOT})


def test_the_stated_accuracy_is_what_a_study_applies():
    """The module text and the study's assumption give the range of the table rows a study reaches, and the judgement values."""
    import inspect

    from fea.cooling import model
    from fea.studies.assumptions import ENGINE_ASSUMPTIONS

    out_of_reach = {"air_layer": "corr.air_layer(", "jet": "corr.jet_", "duct_laminar": "corr.duct(", "duct_transition": "corr.duct(",
                    "duct_turbulent": "corr.duct("}
    source = inspect.getsource(model)
    assert not [call for call in set(out_of_reach.values()) if call in source]  # a study calls none of these: update the texts if it does
    reached = [u for key, (u, _) in corr.UNCERTAINTY.items() if key not in out_of_reach]
    by_formula = f"{100 * min(reached):.0f} to {100 * max(reached):.0f} %"
    assert by_formula == "10 to 30 %" and model.BLOCKED_GAP_UNCERTAINTY == model.STRUCK_FACE_UNCERTAINTY
    said = next(e.text for e in ENGINE_ASSUMPTIONS if e.key == "cooling_films")
    for text in (" ".join(model.__doc__.split()), said):
        assert by_formula in text
        assert f"{100 * model.CURVED_FACE_UNCERTAINTY:.0f} %" in text and f"{100 * model.STRUCK_FACE_UNCERTAINTY:.0f} %" in text
