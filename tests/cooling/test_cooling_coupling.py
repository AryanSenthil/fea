"""The film iteration on lumped, one-dimensional and meshed conduction models."""

import numpy as np
import pytest
from cooling_models import box_model
from scipy.optimize import brentq

from fea.cooling import (
    CoolingConditions,
    Environment,
    StudyThermalSolve,
    film_reevaluator,
    iterate_film,
)
from fea.cooling import correlations as corr
from fea.core.errors import ConvergenceError, InputError
from fea.core.geometry import FacesById
from fea.core.materials import get_material
from fea.core.study import Convection, HeatFlow, InternalHeat, MaterialAssignment, StudySpec
from fea.core.testing import box_mesh

TA = 293.15


def power_law(C, exponent):
    """Films with h = C dT^exponent on face 1: the case with a closed-form answer."""
    def conditions(temperatures):
        h = C * abs(temperatures[1] - TA) ** exponent
        return CoolingConditions([Convection(faces=FacesById(ids=[1]), coefficient=h, ambient_temperature=TA)], [], {}, dict(temperatures))
    return conditions


@pytest.mark.parametrize("exponent", [0.0, 0.25, 1 / 3])
@pytest.mark.parametrize("start", [TA + 1.0, TA + 500.0])
def test_lumped_body_reaches_the_closed_form(exponent, start):
    """P = C A dT^(1+n), so dT = (P / (C A))^(1/(1+n))."""
    P, A, C = 12.0, 0.03, 1.4
    films = power_law(C, exponent)
    r = iterate_film(lambda conds: {1: TA + P / (conds[0].coefficient * A)}, films({1: start}), films, tolerance=1e-7)
    assert r.surface_temperatures[1] - TA == pytest.approx((P / (C * A)) ** (1 / (1 + exponent)), abs=1e-6)
    assert r.iterations <= 30 and r.check.status == "pass" and len(r.history) == r.iterations


def test_lumped_box_with_real_correlations_matches_a_direct_root():
    """A box at one temperature losing 8 W by natural convection and radiation from all faces."""
    model, env = box_model(0.12, 0.08, 0.05), Environment(air_temperature=TA)
    faces = range(1, 7)
    area = {f.id: f.area for f in model.faces}

    def heat(T, conditions):
        return sum((c.coefficient * (T - TA) if c.kind == "convection"
                    else c.emissivity * corr.STEFAN_BOLTZMANN * (T**4 - c.ambient_temperature**4)) * area[c.faces.ids[0]] for c in conditions)

    def solve(conditions):
        T = brentq(lambda t: heat(t, conditions) - 8.0, TA, TA + 2000, xtol=1e-11)
        return dict.fromkeys(faces, T)

    films = film_reevaluator(model, faces, env, emissivity=0.85)
    r = iterate_film(solve, films(dict.fromkeys(faces, 400.0)), films, tolerance=1e-6)
    direct = brentq(lambda t: heat(t, films(dict.fromkeys(faces, t)).conditions) - 8.0, TA + 1, TA + 500, xtol=1e-11)
    assert r.surface_temperatures[6] == pytest.approx(direct, abs=1e-5)
    assert heat(direct, r.cooling.conditions) == pytest.approx(8.0, rel=1e-6)


def test_bad_inputs_and_divergence():
    films = power_law(1.4, 0.25)
    with pytest.raises(ConvergenceError) as err:
        iterate_film(lambda conds: {1: TA + 1e3 / conds[0].coefficient}, films({1: TA + 1.0}), films, max_iterations=2)
    assert len(err.value.details["history"]) == 2
    with pytest.raises(InputError):
        iterate_film(lambda conds: {}, films({1: 300.0}), films)
    with pytest.raises(InputError):
        iterate_film(lambda conds: {1: 300.0}, CoolingConditions([], []), films)


def _study(*thermal):
    return StudySpec(name="t", type="thermal", materials=[MaterialAssignment(material="stainless_304")], thermal=list(thermal))


def test_meshed_slab_matches_the_wall_formula():
    """A slab heated on z0 and cooled by still air on z1: the top follows from the power, the bottom from q L / k."""
    pytest.importorskip("fea.fem.thermal")
    analytic = pytest.importorskip("fea.verify.analytic")
    size, P = (0.1, 0.1, 0.02), 6.0
    material = get_material("stainless_304")
    model, mesh = box_model(*size), box_mesh(size, (3, 3, 2))
    films = film_reevaluator(model, [6], Environment(air_temperature=TA))
    solve = StudyThermalSolve(mesh, _study(HeatFlow(faces=FacesById(ids=[5]), power=P)), {1: material}, [6])
    r = iterate_film(solve, films({6: 330.0}), films, tolerance=1e-6)
    q = P / 0.01
    h = r.cooling.films[6].coefficient
    top = r.surface_temperatures[6]
    assert h * (top - TA) == pytest.approx(q, rel=1e-6)
    bottom = solve.temperature[np.abs(mesh.nodes[:, 2]) < 1e-9]
    assert bottom == pytest.approx(top + q * 0.02 / material.conductivity, abs=1e-5)
    wall = analytic.slab_conduction(0.02, material.conductivity, left=("flux", q), right=("film", h, TA)).fields["temperature"]
    assert top == pytest.approx(float(np.asarray(wall(0.02)).ravel()[0]), abs=1e-5)


def test_meshed_box_with_internal_heat_balances():
    """All six faces cooled by natural convection and radiation: heat out equals heat in, at the lumped-body temperature."""
    thermal = pytest.importorskip("fea.fem.thermal")
    size, P = (0.12, 0.08, 0.05), 8.0
    model, mesh = box_model(*size), box_mesh(size, (3, 2, 2))
    faces = list(range(1, 7))
    films = film_reevaluator(model, faces, Environment(air_temperature=TA), emissivity=0.85)
    solve = StudyThermalSolve(mesh, _study(InternalHeat(power=P)), {1: get_material("aluminum_6061_t6")}, faces)
    r = iterate_film(solve, films(dict.fromkeys(faces, 330.0)), films, tolerance=1e-4)
    balance = thermal.heat_balance(solve.system, solve.temperature)
    assert balance.power_in == pytest.approx(P, rel=1e-9)
    assert balance.relative < 1e-8
    kinds = [e["kind"] for e in balance.by_condition]
    assert kinds == ["internal_heat", "convection", "radiation"]  # one term each for all cooled faces ...
    leaving = solve.heat_leaving()  # ... and the heat of every face on its own
    assert sorted(leaving) == faces and all(c > 0.0 and r > 0.0 for c, r in leaving.values())
    assert sum(c + r for c, r in leaving.values()) == pytest.approx(P, rel=1e-8)
    area = {f.id: f.area for f in model.faces}

    def lumped(T):
        conditions = films(dict.fromkeys(faces, T)).conditions
        return sum((c.coefficient * (T - TA) if c.kind == "convection"
                    else c.emissivity * corr.STEFAN_BOLTZMANN * (T**4 - TA**4)) * area[c.faces.ids[0]] for c in conditions) - P

    one_temperature = brentq(lumped, TA + 1, TA + 500)
    mean = sum(r.surface_temperatures[i] * area[i] for i in faces) / sum(area.values())
    assert mean == pytest.approx(one_temperature, abs=0.05)  # aluminium is nearly one temperature
    assert max(r.surface_temperatures.values()) - min(r.surface_temperatures.values()) < 1.0
