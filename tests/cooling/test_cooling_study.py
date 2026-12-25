"""The electronics cooling study runner: closed forms, a worked heat sink example, balances and refusals."""

import json
import threading

import numpy as np
import pytest
from cooling_models import box_model, cylinder_face
from cooling_parts import block_part, faces_with, plate_fin_part
from scipy.optimize import brentq

from fea.cooling import (
    Environment,
    PlateFinHeatSink,
    air,
    film_coefficient,
    heat_sink_estimate,
    surface_from_face,
)
from fea.cooling.study import run_cooling_study, supported
from fea.core.errors import FeaError, InputError, JobCancelled, SelectionError
from fea.core.geometry import BodiesById, FacesById, FacesByPlane
from fea.core.materials import get_material
from fea.core.study import (
    Contact,
    Convection,
    CoolingEnvironment,
    FixedTemperature,
    HeatFlow,
    InternalHeat,
    MaterialAssignment,
    Radiation,
    SolverOptions,
    StudySpec,
    ThermalOptions,
)
from fea.core.testing import box_mesh

pytest.importorskip("fea.fem.thermal")
pytest.importorskip("fea.studies.inhouse")

TA = 293.15
SIGMA = 5.670374419e-8
ALUMINIUM = get_material("aluminum_6061_t6")


def faces(*ids) -> FacesById:
    return FacesById(ids=list(ids))


def study_of(*thermal, environment=None, **more) -> StudySpec:
    parts = [MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")]
    more = {"type": "electronics_cooling", "name": "cooling", "materials": parts, **more}
    return StudySpec(thermal=list(thermal), environment=environment or CoolingEnvironment(), **more)


def heat(power, body=1) -> InternalHeat:
    return InternalHeat(bodies=BodiesById(ids=[body]), power=power)


def by_face(result) -> dict[int, dict]:
    return {row["face"]: row for row in result.steps[0].meta["films"]}


# ------------------------------------------------------------------ closed forms
def test_plate_with_known_heat_load():
    """A vertical plate in still air: P = 2 A [h (T - Ta) + eps sigma (T^4 - Ta^4)], h from Churchill and Chu's
    formula for all Ra (Incropera eq. 9.26), written out here."""
    H, W, t, P, eps = 0.12, 0.10, 0.004, 12.0, 0.85
    mesh, model = box_mesh((W, t, H), (4, 1, 4)), box_model(W, t, H)
    r = run_cooling_study(mesh, study_of(heat(P), environment=CoolingEnvironment(emissivity=eps, faces=faces(3, 4)),
                                         solver=SolverOptions(extra={"film_tolerance": 1e-4})), {1: ALUMINIUM}, model)

    def leaving(T):
        a = air((T + TA) / 2)
        nu, alpha = a.viscosity / a.density, a.conductivity / (a.density * a.specific_heat)
        Ra = 9.80665 * (T - TA) / ((T + TA) / 2) * H**3 / (nu * alpha)
        Pr = nu / alpha
        h = a.conductivity / H * (0.825 + 0.387 * Ra ** (1 / 6) / (1 + (0.492 / Pr) ** (9 / 16)) ** (8 / 27)) ** 2
        return h, 2 * W * H * (h * (T - TA) + eps * SIGMA * (T**4 - TA**4))

    T = brentq(lambda x: leaving(x)[1] - P, TA + 1, TA + 300)
    rows = by_face(r)
    assert sorted(rows) == [3, 4]
    for row in rows.values():
        assert row["surface_temperature"] == pytest.approx(T, abs=0.01)
        assert row["film_coefficient"] == pytest.approx(leaving(T)[0], rel=1e-3)
        assert row["convection"] + row["radiation"] == pytest.approx(P / 2, rel=1e-6)
    assert r.summary["heat_by_radiation"] + r.summary["heat_by_convection"] == pytest.approx(P, rel=1e-8)


def _two_sided_plate(*thermal, extra=None, **environment):
    """12 W in the plate of the test above, both sides cooled by still air; (mesh, study, materials, model)."""
    size = (0.10, 0.004, 0.12)
    study = study_of(heat(12.0), *thermal, environment=CoolingEnvironment(faces=faces(3, 4), **environment),
                     solver=SolverOptions(device="cpu", extra=extra or {}))
    return box_mesh(size, (4, 1, 4)), study, {1: ALUMINIUM}, box_model(*size)


def _radiates(*ids, **more) -> Radiation:
    return Radiation(faces=faces(*ids), emissivity=0.85, ambient_temperature=TA, **more)


def test_radiation_given_twice_is_refused_by_name():
    """Both together were solved: 322.9 K instead of 334.9 K, with every check passed."""
    case = _two_sided_plate(_radiates(3), emissivity=0.85)
    ok, reason = supported(case[1])
    assert not ok
    with pytest.raises(InputError) as e:
        run_cooling_study(*case)
    for text in (reason, e.value.message):
        assert "face 3 would radiate twice" in text and "environment.emissivity (0.85)" in text and "thermal[1]" in text
    assert e.value.code == "radiation_given_twice" and "leave out environment.emissivity" in e.value.hint


def test_radiation_given_twice_is_found_after_the_rules_are_settled():
    size = (0.10, 0.004, 0.12)
    side = FacesByPlane(normal=(0.0, -1.0, 0.0))
    study = study_of(heat(12.0), Radiation(faces=side, emissivity=0.85, ambient_temperature=TA),
                     environment=CoolingEnvironment(faces=faces(3, 4), emissivity=0.85))
    with pytest.raises(InputError, match="face 3 would radiate twice"):
        run_cooling_study(box_mesh(size, (2, 1, 2)), study, {1: ALUMINIUM}, box_model(*size))


def test_radiation_on_faces_the_environment_does_not_cool_is_not_twice():
    """Without environment.faces a face with a condition of its own is left to that condition."""
    mesh, study, materials, model = _two_sided_plate(_radiates(3), emissivity=0.85)
    study = study.model_copy(update={"environment": CoolingEnvironment(emissivity=0.85)})
    assert supported(study) == (True, "") and run_cooling_study(mesh, study, materials, model).summary["heat_by_own_conditions"]["radiation"] > 0.0


@pytest.mark.parametrize("view_factor, expected", [(1.0, 334.87), (0.5, 344.62)])
def test_a_radiation_condition_of_the_study_is_counted_and_stated(view_factor, expected):
    r = run_cooling_study(*_two_sided_plate(_radiates(3, 4, view_factor=view_factor)))
    s = r.summary
    assert s["max_temperature"] == pytest.approx(expected, abs=0.02)
    assert s["heat_by_radiation"] > 4.0 and s["heat_by_radiation"] + s["heat_by_convection"] == pytest.approx(12.0, rel=1e-6)
    assert s["heat_by_own_conditions"] == {"convection": 0.0, "radiation": s["heat_by_radiation"]}
    stated = [a.text for a in r.assumptions if "adiat" in a.text]
    assert not any(t.startswith("Radiation from the cooled faces is left out") for t in stated)
    assert any(f"emissivity 0.85 with a view factor of {view_factor:g}" in t for t in stated)
    if view_factor == 1.0:  # the same physics as the environment's own emissivity
        same = run_cooling_study(*_two_sided_plate(emissivity=0.85)).summary
        assert s["max_temperature"] == pytest.approx(same["max_temperature"], abs=1e-3)
        assert s["heat_by_radiation"] == pytest.approx(same["heat_by_radiation"], rel=1e-4)
        assert same["heat_by_own_conditions"] == {"convection": 0.0, "radiation": 0.0}


def test_radiation_of_one_side_only_says_that_the_other_has_none():
    r = run_cooling_study(*_two_sided_plate(_radiates(3)))
    assert r.summary["heat_by_radiation"] + r.summary["heat_by_convection"] == pytest.approx(12.0, rel=1e-6)
    assert any("only the faces with a radiation condition of their own" in a.text for a in r.assumptions)


def test_convection_of_the_study_is_counted_too():
    own = Convection(faces=faces(1), coefficient=50.0, ambient_temperature=TA)
    s = run_cooling_study(*_two_sided_plate(own, emissivity=0.85)).summary
    assert s["heat_by_own_conditions"]["convection"] > 0.1
    assert s["heat_by_radiation"] + s["heat_by_convection"] == pytest.approx(12.0, rel=1e-6)


def test_a_misspelt_film_option_is_refused_and_keys_of_other_engines_are_named():
    with pytest.raises(InputError, match="unknown option 'film_tolerence'") as e:
        run_cooling_study(*_two_sided_plate(extra={"film_tolerence": 1.0}))
    assert "film_tolerance" in e.value.hint
    r = run_cooling_study(*_two_sided_plate(extra={"nl_max_iterations": 5, "small_system_dofs": 10, "film_band": False}))
    (note,) = [n for n in r.provenance.notes if n.startswith("solver.extra:")]
    assert note == "solver.extra: nl_max_iterations was not used by this cooling study"


def _part_with_a_bore(*cooled, **extra):
    """2 W in a block that stands 50 mm high; the geometry calls face 2 the inside of an upright 8 mm hole. (mesh, study, materials, model)."""
    size = (0.04, 0.04, 0.05)
    model = box_model(*size)
    bore = cylinder_face(2, 0.004, 0.05, is_hole=True)
    model = model.model_copy(update={"faces": [bore if f.id == 2 else f for f in model.faces]})
    study = study_of(heat(2.0), environment=CoolingEnvironment(faces=faces(*cooled)), solver=SolverOptions(device="cpu", extra=extra))
    return box_mesh(size, (2, 2, 3)), study, {1: ALUMINIUM}, model


def test_the_inside_of_a_hole_is_cooled_only_when_asked():
    """``film_holes`` reaches the formulas: 'external' is the outside of a cylinder of the hole's size, at 100 %."""
    plain = run_cooling_study(*_part_with_a_bore(1, 2))
    assert sorted(by_face(plain)) == [1] and plain.steps[0].meta["not_cooled"] == [2]
    assert any("insides of holes (faces 2) get no cooling" in a.text for a in plain.assumptions)
    assert plain.provenance.options["film_holes"] == "skip"

    mesh, study, materials, model = _part_with_a_bore(1, 2, film_holes="external")
    r = run_cooling_study(mesh, study, materials, model)
    row = by_face(r)[2]
    assert r.steps[0].meta["not_cooled"] == [] and row["uncertainty"] == 1.0
    assert any("inside of a hole treated as the outside of a cylinder" in flag for flag in row["flags"])
    env = Environment.from_contract(study.environment)
    same = film_coefficient(surface_from_face(model.faces[1], env, holes="external"), env, surface_temperature=row["evaluated_at"])
    assert row["film_coefficient"] == pytest.approx(same.coefficient, rel=1e-12) and same.natural.name == "vertical cylinder"
    assert sum(x["convection"] for x in by_face(r).values()) == pytest.approx(2.0, rel=1e-8)
    assert r.summary["max_temperature"] < plain.summary["max_temperature"] - 1.0
    check = next(c for c in r.checks if c.name == "film_correlations")
    assert check.status == "warn" and check.details["rough_estimate"] == [2]
    said = [a for a in r.assumptions if "insides of holes (faces 2) are cooled like the outside of a cylinder" in a.text]
    assert len(said) == 1 and said[0].source == "owner" and "ceiling" in said[0].text


def test_a_part_cooled_through_holes_alone_keeps_a_temperature_at_the_low_end_of_the_band():
    """A film at 100 % would vanish at the low end and leave the conduction system without an anchor."""
    with pytest.raises(SelectionError, match="insides of holes") as e:
        run_cooling_study(*_part_with_a_bore(2))
    assert "film_holes" in e.value.hint
    r = run_cooling_study(*_part_with_a_bore(2, film_holes="external"))
    s, surface = r.summary, by_face(r)[2]["surface_temperature"]
    assert s["max_temperature_low"] < s["max_temperature"] < s["max_temperature_high"] < 2000.0
    assert s["max_temperature_high"] - TA == pytest.approx(10.0 * (surface - TA), rel=0.01)  # a tenth of the film, ten times the rise
    assert s["max_temperature_low"] - TA == pytest.approx(0.5 * (surface - TA), rel=0.01)


def test_an_unknown_way_to_treat_holes_is_refused():
    with pytest.raises(InputError, match="film_holes") as e:
        run_cooling_study(*_part_with_a_bore(1, 2, film_holes="duct"))
    assert e.value.code == "bad_option" and "'skip' or 'external'" in e.value.hint


def test_wall_between_a_heater_and_a_fan():
    """Heat in on one face, air along the other: the film carries q, and the wall adds q t / k."""
    size, P = (0.1, 0.1, 0.02), 40.0
    mesh, model = box_mesh(size, (3, 3, 2)), box_model(*size)
    k = ALUMINIUM.conductivity / 100
    wall = ALUMINIUM.model_copy(update={"conductivity": k})
    env = CoolingEnvironment(velocity=(3.0, 0, 0), air_temperature="30 degC", faces=faces(6), gravity=(0, 0, 0))
    r = run_cooling_study(mesh, study_of(HeatFlow(faces=faces(5), power=P), environment=env), {1: wall}, model)
    row, q = by_face(r)[6], P / 0.01
    assert row["surface_temperature"] - 303.15 == pytest.approx(q / row["film_coefficient"], rel=1e-8)
    assert r.summary["max_temperature"] - row["surface_temperature"] == pytest.approx(q * 0.02 / k, rel=1e-8)
    a = air((row["evaluated_at"] + 303.15) / 2)
    Re = 3.0 * 0.1 * a.density / a.viscosity
    Pr = a.viscosity * a.specific_heat / a.conductivity
    # conduction into still air (all that is left without gravity) adds (h_still / h_fan)^3 / 3, about 6e-6
    assert row["film_coefficient"] == pytest.approx(0.664 * Re**0.5 * Pr ** (1 / 3) * a.conductivity / 0.1, rel=1e-5)
    q_nodes = r.steps[0].node_fields["heat_flux"]
    assert q_nodes[:, 2] == pytest.approx(np.full(mesh.n_nodes, q), rel=1e-6)


# ------------------------------------------------------------------ the SimScale plate-fin example
SINK = {"width": 0.1, "length": 0.1, "height": 0.03, "thickness": 0.0015, "count": 15, "base": 0.005}


@pytest.fixture(scope="module")
def heat_sink():
    """Printed: 50 W, air 25 degC at 2.58 m/s between the fins, R 0.433 K/W, base at 46.6 degC (see test_cooling_heatsink)."""
    mesh, model = plate_fin_part(**SINK)
    material = ALUMINIUM.model_copy(update={"conductivity": 209.0})
    underside = faces_with(model, (0, 0, -1))

    def run(cooled=None, **more):
        env = CoolingEnvironment(air_temperature="25 degC", velocity=(0, 2.58, 0), faces=None if cooled is None else faces(*cooled))
        return run_cooling_study(mesh, study_of(HeatFlow(faces=faces(*underside), power=50.0), environment=env, **more), {1: material}, model)

    return model, run


def test_heat_sink_worked_example(heat_sink):
    """Cooling only what the worked example counts (fin sides and the floors between them) gives its base temperature.

    Expected before running: a little warmer than printed, because the outer sides of the outer fins get the
    lower open-plate coefficient here (2 of 30 fin sides, about 20 % lower) and the base conducts (0.002 K/W).
    """
    model, run = heat_sink
    counted = faces_with(model, (1, 0, 0)) + faces_with(model, (-1, 0, 0)) + faces_with(model, (0, 0, 1), at=SINK["base"])
    r = run(counted)
    resistance = (r.summary["max_temperature"] - 298.15) / 50.0
    assert resistance == pytest.approx(0.433, rel=0.03)
    assert r.summary["max_temperature"] - 273.15 == pytest.approx(46.6, abs=0.7)
    channel = [row for row in by_face(r).values() if row["gap"]]
    assert len(channel) == 28 + 14
    assert all(row["film_coefficient"] == pytest.approx(24.3, rel=0.02) for row in channel)
    sink = PlateFinHeatSink(base_width=0.1, length=0.1, fin_height=0.03, fin_thickness=0.0015, fin_count=15, base_thickness=0.005, conductivity=209)
    own = heat_sink_estimate(sink, channel_velocity=2.58, power=50.0, air_temperature=298.15)
    assert resistance == pytest.approx(own.resistance, rel=0.03)


def test_heat_sink_with_every_face_cooled(heat_sink):
    """Tips, ends and base sides add about 13 % area, so the sink runs cooler than the worked example, but not by more than that."""
    model, run = heat_sink
    r = run()
    resistance = (r.summary["max_temperature"] - 298.15) / 50.0
    assert 0.433 / 1.2 < resistance < 0.433
    rows = by_face(r)
    assert faces_with(model, (0, 0, -1))[0] not in rows  # it carries the heat flow
    struck = faces_with(model, (0, -1, 0))
    check = next(c for c in r.checks if c.name == "film_correlations")
    assert check.status == "warn" and set(struck) <= set(check.details["rough_estimate"])
    s = r.summary
    assert s["max_temperature_low"] < s["max_temperature"] < s["max_temperature_high"]
    assert r.steps[0].meta["heat_balance"]["relative"] < 1e-8


# ------------------------------------------------------------------ balance and report
def test_balance_fields_and_metadata():
    size, P = (0.12, 0.08, 0.05), 8.0
    mesh, model = box_mesh(size, (3, 2, 2)), box_model(*size)
    r = run_cooling_study(mesh, study_of(heat(P), FixedTemperature(faces=faces(1), temperature=305.0),
                                         environment=CoolingEnvironment(emissivity=0.9, velocity=(0, 0, 0.8))), {1: ALUMINIUM}, model)
    step = r.steps[0]
    fields = step.node_fields
    assert {k: v.shape for k, v in fields.items()} == {"temperature": (mesh.n_nodes,), "heat_flux": (mesh.n_nodes, 3), "reaction_heat": (mesh.n_nodes,)}
    balance = step.meta["heat_balance"]
    assert balance["relative"] < 1e-8
    rows = by_face(r)
    out = sum(row["convection"] + row["radiation"] for row in rows.values())
    assert P + fields["reaction_heat"].sum() == pytest.approx(out, rel=1e-8)
    assert [(e["source"], e["kind"]) for e in balance["by_condition"]] == [
        ("study", "internal_heat"), ("study", "fixed_temperature"), ("environment", "convection"), ("environment", "radiation")]
    assert sorted(rows) == [2, 3, 4, 5, 6]  # face 1 has a condition of its own
    assert sum(row["area"] for row in rows.values()) == pytest.approx(2 * (0.12 * 0.08 + 0.12 * 0.05 + 0.08 * 0.05) - 0.08 * 0.05)
    for row in rows.values():
        assert row["film_coefficient"] > 0 and 0 < row["uncertainty"] <= 0.5 and row["correlations"]
        for c in row["correlations"]:
            assert c["name"] and c["source"] and c["validity"] and c["uncertainty_basis"]
    assert step.meta["film_iterations"] == len(step.meta["film_history"]) == r.provenance.film_iterations
    json.dumps([step.meta, r.summary, r.provenance.model_dump(mode="json"), r.study], allow_nan=False)
    assert StudySpec.model_validate(r.study).thermal == study_of(heat(P), FixedTemperature(faces=faces(1), temperature=305.0)).thermal
    assert {c.name for c in r.checks} >= {"solver_residual", "thermal_balance", "film_iteration", "film_correlations", "film_uncertainty"}
    assert all(c.status != "fail" for c in r.checks)
    text = " ".join(a.text for a in r.assumptions)
    assert "not recognised" not in text and text.count("Air pressure") + text.count("air pressure") <= 1


def test_heat_goes_only_through_open_surface():
    """A hot block on a plate: nothing leaves through the shared patch, and the plate's partly covered top only through its open part."""
    body = np.zeros((3, 3, 2), dtype=int)
    body[:, :, 0], body[1, 1, 1] = 1, 2
    grid = [0, 0.02, 0.04, 0.06]
    mesh, model = block_part(grid, grid, [0, 0.004, 0.012], body)
    r = run_cooling_study(mesh, study_of(heat(3.0, body=2)), {1: ALUMINIUM, 2: ALUMINIUM}, model)
    rows = by_face(r)
    top = faces_with(model, (0, 0, 1), at=0.004)[0]
    shared = next(f.id for f in model.faces if f.body == 2 and f.normal == (0, 0, -1))
    assert shared not in rows
    assert rows[top]["area"] == pytest.approx(0.06**2 - 0.02**2)
    assert r.summary["heat_out"] == pytest.approx(3.0, rel=1e-8)
    assert any("11 % covered" in n for n in r.provenance.notes)


def test_leaving_the_range_of_the_data_is_reported():
    """Far too much power still gives an answer, but the film check says that it cannot be trusted."""
    size = (0.05, 0.05, 0.01)
    mesh, model = box_mesh(size, (2, 2, 1)), box_model(*size)
    r = run_cooling_study(mesh, study_of(heat(400.0)), {1: ALUMINIUM}, model)
    check = next(c for c in r.checks if c.name == "film_correlations")
    assert r.summary["max_temperature"] > 2000 and check.status == "warn" and check.details["outside_range"] == [1, 2, 3, 4, 5, 6]


def test_loose_part_is_reported():
    mesh, model = block_part([0, 0.02, 0.03, 0.05], [0, 0.02], [0, 0.02], np.array([1, 0, 2]).reshape(3, 1, 1))
    r = run_cooling_study(mesh, study_of(heat(1.0)), {1: ALUMINIUM, 2: ALUMINIUM}, model)
    check = next(c for c in r.checks if c.name == "separate_parts")
    # the two blocks are 10 mm apart: they touch nowhere, and no heat passes from one to the other
    assert check.status == "warn" and check.details == {"bodies": [[1], [2]], "groups_without_heat_exchange": 2, "gap_limit_share": 0.1,
                                                        "touching_without_contact": []}
    assert "No faces of different parts were found to lie against each other." in check.message
    assert "2 parts that exchange no heat with each other" in check.message
    assert r.summary["min_temperature"] == pytest.approx(TA, abs=0.05)  # the second block has no heat


def _plate_beside_a_wall(*thermal, **environment):
    """A 4 mm plate with 3 W in it stands 3 mm from a second plate that shares no node with it. (mesh, study, materials, model)"""
    mesh, model = block_part([0, 0.004, 0.007, 0.011], np.linspace(0, 0.06, 4), np.linspace(0, 0.08, 5), np.array([1, 0, 2]).reshape(3, 1, 1).repeat(3, 1).repeat(4, 2))
    both = [MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="aluminum_6061_t6")]
    study = study_of(heat(3.0), *thermal, environment=CoolingEnvironment(**environment), materials=both, solver=SolverOptions(device="cpu"))
    return mesh, study, {1: ALUMINIUM, 2: ALUMINIUM}, model


def test_a_plate_beside_a_wall_that_gets_no_heat_is_cooled_as_a_channel_with_one_heated_wall():
    mesh, study, materials, model = _plate_beside_a_wall()
    inner = faces_with(model, (1, 0, 0), at=0.004)[0]  # the heated plate's side of the gap
    across = faces_with(model, (-1, 0, 0), at=0.007)[0]
    r = run_cooling_study(mesh, study, materials, model)
    row = by_face(r)[inner]
    assert row["gap"]["across"] == across and row["gap"]["heated_walls"] == 1
    (used,) = row["correlations"]
    assert used["name"].startswith("vertical parallel-plate channel") and used["inputs"]["heated walls"] == 1
    a = air((row["evaluated_at"] + TA) / 2)
    Ra = 9.80665 * (row["evaluated_at"] - TA) / ((row["evaluated_at"] + TA) / 2) * 0.003**3 * a.density**2 * a.specific_heat / (a.viscosity * a.conductivity)
    El = Ra * 0.003 / 0.08
    assert row["film_coefficient"] == pytest.approx((144 / El**2 + 2.87 / El**0.5) ** -0.5 * a.conductivity / 0.003, rel=1e-9)
    # both faces of the gap are cooled faces, the plate's and the wall's
    assert any("2 of them lie in gaps with a wall that gets no heat" in a.text for a in r.assumptions)
    assert r.summary["min_temperature"] == pytest.approx(TA, abs=0.05)  # the wall stays at the air's temperature

    # with heat in the wall too, both walls are heated and the plate is cooled less
    warm = run_cooling_study(*_plate_beside_a_wall(heat(1e-6, body=2)))
    assert by_face(warm)[inner]["gap"]["heated_walls"] == 2 and "heated walls" not in by_face(warm)[inner]["correlations"][0]["inputs"]
    assert by_face(warm)[inner]["film_coefficient"] < row["film_coefficient"]
    assert warm.summary["max_temperature"] > r.summary["max_temperature"] + 0.5
    assert not any("gets no heat" in a.text for a in warm.assumptions)


@pytest.mark.parametrize("more, heated_walls", [
    ({}, 1),
    ({"emissivity": 0.9}, 1),  # it radiates to surroundings at the air's temperature: still not heated
    ({"emissivity": 0.9, "surroundings_temperature": TA - 10.0}, 1),
    ({"emissivity": 0.9, "surroundings_temperature": TA + 10.0}, 2),  # warm surroundings heat it
])
def test_a_wall_counts_as_heated_when_the_surroundings_warm_it(more, heated_walls):
    mesh, study, materials, model = _plate_beside_a_wall(**more)
    inner = faces_with(model, (1, 0, 0), at=0.004)[0]
    assert by_face(run_cooling_study(mesh, study, materials, model))[inner]["gap"]["heated_walls"] == heated_walls


def test_a_condition_on_the_wall_makes_it_count_as_heated():
    """Any thermal condition of the study on a part can heat it, so its walls count as heated: the cooler estimate is not taken on a guess."""
    mesh, study, materials, model = _plate_beside_a_wall()
    outer = faces_with(model, (1, 0, 0), at=0.011)[0]  # the far side of the second plate
    inner = faces_with(model, (1, 0, 0), at=0.004)[0]
    study = study.model_copy(update={"thermal": [*study.thermal, Convection(faces=faces(outer), coefficient=5.0, ambient_temperature=TA)]})
    assert by_face(run_cooling_study(mesh, study, materials, model))[inner]["gap"]["heated_walls"] == 2


def test_solution_does_not_depend_on_the_solver_path():
    size = (0.05, 0.05, 0.01)
    mesh, model = box_mesh(size, (4, 4, 2)), box_model(*size)
    runs = [run_cooling_study(mesh, study_of(heat(2.0), solver=SolverOptions(device="cpu", linear_solver=name)), {1: ALUMINIUM}, model)
            for name in (None, "cholmod")]
    a, b = (r.steps[0].node_fields["temperature"] for r in runs)
    assert np.abs(a - b).max() < 1e-6


# ------------------------------------------------------------------ callbacks and the platform's runner
def test_progress_and_cancel():
    size = (0.05, 0.05, 0.01)
    mesh, model, seen = box_mesh(size, (2, 2, 1)), box_model(*size), []
    args = mesh, study_of(heat(1.0)), {1: ALUMINIUM}, model
    run_cooling_study(*args, progress=lambda f, text: seen.append((f, text)))
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and 0.0 <= fractions[0] and fractions[-1] <= 1.0
    assert any("film update" in text for _, text in seen)
    stop = threading.Event()
    with pytest.raises(JobCancelled):
        run_cooling_study(*args, progress=lambda f, text: stop.set() if "film update 2" in text else None, cancel=stop)


def test_runs_through_the_study_runner():
    run = pytest.importorskip("fea.studies.run")
    size = (0.05, 0.05, 0.01)
    mesh, model = box_mesh(size, (2, 2, 1)), box_model(*size)
    r = run.run_study(mesh, study_of(heat(1.0)), {1: ALUMINIUM}, geometry=model)
    assert r.summary["heat_out"] == pytest.approx(1.0, rel=1e-8)
    if r.confidence is not None:  # the largest known error of a cooling result must reach the owner's card
        assert {"film_uncertainty", "film_correlations", "film_iteration"} <= {c.name for c in r.confidence.checks}


def test_face_rules_in_the_environment_are_resolved():
    """A selector that is not a list of ids is looked up in the geometry; one that matches nothing is refused."""
    size = (0.05, 0.05, 0.01)
    mesh, model = box_mesh(size, (2, 2, 1)), box_model(*size)
    top = CoolingEnvironment(faces=FacesByPlane(normal=(0, 0, 1)))
    r = run_cooling_study(mesh, study_of(heat(1.0), environment=top), {1: ALUMINIUM}, model)
    assert sorted(by_face(r)) == [6] and r.study["environment"]["faces"]["ids"] == [6]
    nothing = CoolingEnvironment(faces=FacesByPlane(normal=(1, 1, 1)))
    with pytest.raises(SelectionError):
        run_cooling_study(mesh, study_of(heat(1.0), environment=nothing), {1: ALUMINIUM}, model)


def test_standing_fins_run_cooler_than_lying_fins():
    """In still air the ranking of two mounting positions must come out right."""
    mesh, model = plate_fin_part(**SINK, along=2, up=2)
    peak = {}
    for name, gravity in {"standing": (0, -9.80665, 0), "lying": (-9.80665, 0, 0)}.items():
        env = CoolingEnvironment(gravity=gravity, emissivity=0.85)
        peak[name] = run_cooling_study(mesh, study_of(heat(20.0), environment=env), {1: ALUMINIUM}, model).summary["max_temperature"]
    assert peak["standing"] < peak["lying"]


# ------------------------------------------------------------------ refusals
@pytest.mark.parametrize("change, code, words", [
    ({"environment": None}, "missing_environment", "no cooling environment"),
    ({"thermal_options": ThermalOptions(transient=True)}, "missing_transient", "no time options"),
    ({"type": "static"}, "study_type_not_supported", "static"),
    ({"solver": SolverOptions(backend="ccx")}, "backend_not_supported", "CalculiX"),
    # a contact that can part has no perfect thermal contact: it must say how much heat crosses (tests/cooling/test_cooling_contact.py)
    ({"contacts": [Contact(kind="frictionless", faces_a=faces(1), faces_b=faces(2))]}, "contact_conductance_missing", "frictionless"),
])
def test_refused_studies(change, code, words):
    size = (0.05, 0.05, 0.01)
    study = study_of(heat(1.0)).model_copy(update=change)
    if "type" in change:
        study = study_of(heat(1.0), type="static")
    ok, reason = supported(study)
    assert not ok and words in reason
    with pytest.raises(FeaError) as e:
        run_cooling_study(box_mesh(size, (1, 1, 1)), study, {1: ALUMINIUM}, box_model(*size))
    assert e.value.code == code and words in e.value.message and e.value.hint


def test_refused_inputs():
    size = (0.05, 0.05, 0.01)
    mesh, model, study = box_mesh(size, (1, 1, 1)), box_model(*size), study_of(heat(1.0))
    assert supported(study) == (True, "")
    for bad_model, code in ((None, "geometry_missing"), (box_model(50, 50, 10), "geometry_mismatch")):
        with pytest.raises(InputError) as e:
            run_cooling_study(mesh, study, {1: ALUMINIUM}, bad_model)
        assert e.value.code == code
    other = box_mesh(size, (1, 1, 1))
    other.meta["geometry_id"] = "an older version of the part"
    with pytest.raises(InputError, match="another geometry"):
        run_cooling_study(other, study, {1: ALUMINIUM}, model)
    with pytest.raises(InputError, match="no material"):
        run_cooling_study(mesh, study, {}, model)
    with pytest.raises(InputError, match="film_tolerance"):
        run_cooling_study(mesh, study_of(heat(1.0), solver=SolverOptions(extra={"film_tolerance": -1})), {1: ALUMINIUM}, model)
    with pytest.raises(SelectionError, match="no face is left"):
        run_cooling_study(mesh, study_of(FixedTemperature(faces=faces(1, 2, 3, 4, 5, 6), temperature=300.0)), {1: ALUMINIUM}, model)
    apart, two = block_part([0, 0.02, 0.03, 0.05], [0, 0.02], [0, 0.02], np.array([1, 0, 2]).reshape(3, 1, 1))
    bond = Contact(kind="bonded", faces_a=faces(2), faces_b=faces(7))  # two faces that look at each other across a 10 mm gap
    with pytest.raises(InputError, match="do not lie against each other") as e:
        run_cooling_study(apart, study_of(heat(1.0), contacts=[bond]), {1: ALUMINIUM, 2: ALUMINIUM}, two)
    assert e.value.code == "contact_faces_apart"


# ------------------------------------------------------------------ what the result says of its settings
def pressure_rows(environment) -> list[tuple[str, str]]:
    stored = CoolingEnvironment.model_validate(environment.model_dump())  # as a study reads it back: every field is set
    r = run_cooling_study(box_mesh((0.1, 0.004, 0.1), (3, 1, 3)), study_of(heat(5.0), environment=stored), {1: ALUMINIUM}, box_model(0.1, 0.004, 0.1))
    return [(a.source, a.text) for a in r.assumptions if "air pressure" in a.text.lower()]


def test_the_air_pressure_is_the_owner_s_only_when_it_was_given():
    ((source, text),) = pressure_rows(CoolingEnvironment())
    assert source == "default" and "101.3 kPa (the default, sea level)" in text
    ((source, text),) = pressure_rows(CoolingEnvironment(pressure=80e3))
    assert (source, text) == ("owner", "Air pressure 80 kPa.")


def test_a_part_at_the_temperature_of_the_air_has_a_heat_balance_that_passes():
    """Nothing flows, and what rounding leaves is not graded against itself; a flow of 5 W is, and it balances."""
    mesh, model = box_mesh((0.1, 0.02, 0.1), (6, 2, 6)), box_model(0.1, 0.02, 0.1)
    held = FixedTemperature(faces=faces(1), temperature=TA)
    row = next(c for c in run_cooling_study(mesh, study_of(held, environment=CoolingEnvironment(emissivity=0.8)), {1: ALUMINIUM}, model).checks if c.name == "thermal_balance")
    assert row.status == "pass" and row.value == 0.0 and row.message.startswith("No heat flows in or out."), row.message
    flowing = next(c for c in run_cooling_study(mesh, study_of(held, heat(5.0)), {1: ALUMINIUM}, model).checks if c.name == "thermal_balance")
    assert flowing.status == "pass" and "No heat flows" not in flowing.message


def test_a_refusal_has_a_hint_and_a_study_that_runs_has_none():
    from fea.cooling.study import refusal_hint

    assert refusal_hint(study_of(heat(5.0))) == ""
    assert "environment" in refusal_hint(study_of(heat(5.0)).model_copy(update={"environment": None}))


@pytest.mark.gpu
def test_the_conductivity_matrix_is_assembled_on_the_gpu_when_the_gpu_is_asked_for():
    """Device 'gpu' on a study this small solves on the CPU; the matrix of the solid is assembled on the card, and the answer is the CPU's."""
    mesh, study, materials, model = _two_sided_plate(emissivity=0.85)
    on_cpu = run_cooling_study(mesh, study, materials, model)
    asked = study.model_copy(update={"solver": study.solver.model_copy(update={"device": "gpu"})})
    on_gpu = run_cooling_study(mesh, asked, materials, model)
    assert (on_cpu.provenance.backend, on_cpu.provenance.assembly_device, on_cpu.provenance.solve_device) == ("inhouse-cpu", "cpu", "cpu")
    assert on_gpu.provenance.assembly_device.startswith("cuda") and on_gpu.provenance.solve_device == "cpu"
    assert on_gpu.provenance.backend == "inhouse-gpu" and on_gpu.provenance.device == on_gpu.provenance.assembly_device
    a, b = on_cpu.steps[0].node_fields["temperature"], on_gpu.steps[0].node_fields["temperature"]
    assert np.abs(a - b).max() < 1e-9 * a.max()
    assert on_gpu.summary["max_temperature"] == pytest.approx(on_cpu.summary["max_temperature"], rel=1e-10)
