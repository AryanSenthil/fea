"""The study inputs added for cooling: a measured perimeter, the transition Reynolds number and the view factor of radiation."""

import math

import pytest
from cooling_models import box_model, model_of

from fea.cooling import Environment, conditions_for_faces, film_coefficient, surface_from_face
from fea.cooling.fluids import air
from fea.core.geometry import FaceInfo
from fea.core.study import CoolingEnvironment, Radiation

COLD, HOT = 293.15, 333.15
#: The film coefficient against its formula written out here.
FORMULA = 1e-9


def ring(outer: float, inner: float, perimeter: float | None = None) -> FaceInfo:
    """A flat ring facing down, z = 0."""
    return FaceInfo(id=1, body=1, surface_type="plane", area=math.pi * (outer**2 - inner**2), centroid=(0, 0, 0), normal=(0, 0, -1),
                    bbox=(-outer, -outer, 0, outer, outer, 0), n_edges=2, perimeter=perimeter)


def test_a_measured_perimeter_sets_the_length_of_a_horizontal_face():
    """Hot face down: ``Nu = 0.52 Ra^(1/5)`` on ``L = area / perimeter``. The bounding box of a ring knows nothing of its hole."""
    R, r, env = 0.1, 0.06, Environment(air_temperature=COLD)
    area, border = math.pi * (R**2 - r**2), 2 * math.pi * (R + r)
    s = air((HOT + COLD) / 2)

    def h(length):
        rayleigh = 9.80665 * s.expansion * (HOT - COLD) * length**3 / (s.nu * s.alpha)
        return 0.52 * rayleigh**0.2 * s.conductivity / length

    measured = film_coefficient(surface_from_face(ring(R, r, border), env), env, surface_temperature=HOT).coefficient
    guessed = film_coefficient(surface_from_face(ring(R, r), env), env, surface_temperature=HOT).coefficient
    assert measured == pytest.approx(h(area / border), rel=FORMULA)
    assert guessed == pytest.approx(h(area / (8 * R)), rel=FORMULA)  # the box: what is used without a measurement
    assert measured > 1.05 * guessed


def test_the_assumptions_say_whether_perimeters_were_measured():
    env = Environment(air_temperature=COLD)
    model = box_model(0.1, 0.1, 0.02)
    known = model_of([f.model_copy(update={"perimeter": 0.4 if f.id > 4 else 0.24}) for f in model.faces])
    said = [" ".join(a.text for a in conditions_for_faces(m, [1, 2, 3, 4, 5, 6], env, surface_temperature_guess=HOT).assumptions) for m in (model, known)]
    assert "perimeters come from bounding boxes" in said[0] and "were measured" not in said[0]
    assert "Perimeters of flat faces were measured" in said[1] and "perimeters come from" not in said[1]


def test_the_transition_reynolds_number_of_the_study_is_used():
    """Laminar ``0.664 Re^(1/2) Pr^(1/3)``; past the transition ``(0.037 Re^(4/5) - A) Pr^(1/3)``, continuous there."""
    L, face = 0.3, box_model(0.3, 0.3, 0.01).faces[5]
    s = air((HOT + COLD) / 2)
    speed = 3e5 * s.nu / L
    laminar = 0.664 * 3e5**0.5
    mixed = 0.037 * 3e5**0.8 - (0.037 * 1e5**0.8 - 0.664 * 1e5**0.5)
    found = []
    for critical in (None, 1e5):
        given = {} if critical is None else {"critical_reynolds": critical}
        env = Environment.from_contract(CoolingEnvironment(air_temperature=COLD, velocity=(speed, 0, 0), gravity=(0, 0, 0), **given))
        found.append(film_coefficient(surface_from_face(face, env), env, surface_temperature=HOT).coefficient * L / s.conductivity / s.prandtl ** (1 / 3))
    assert found == pytest.approx([laminar, mixed], rel=1e-6)


def test_the_view_factor_goes_into_the_study_beside_the_emissivity():
    env = Environment(air_temperature=COLD, emissivity=0.8)
    made = conditions_for_faces(box_model(0.1, 0.1, 0.1), [1, 2], env, surface_temperature_guess=HOT, view_factors={1: 0.4, 2: 1.0})
    first, second = (c for c in made.conditions if isinstance(c, Radiation))
    assert (first.emissivity, first.view_factor) == (0.8, 0.4) and (second.emissivity, second.view_factor) == (0.8, 1.0)
    assert first.effective_emissivity == pytest.approx(1 / (0.2 / 0.8 + 1 / 0.4)) and second.effective_emissivity == 0.8
