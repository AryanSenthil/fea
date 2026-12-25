"""Channels between facing faces, the exposed skin of a mesh, and the environment contract."""

import dataclasses

import numpy as np
import pytest
from cooling_models import box_model
from cooling_parts import block_part, faces_with, plate_fin_part

from fea.cooling import Environment, Surface, air, conditions_for_faces, film_coefficient
from fea.cooling import correlations as corr
from fea.cooling.exposure import classify_surface
from fea.cooling.gaps import find_gaps, rows_across
from fea.cooling.study import run_cooling_study
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import CoolingEnvironment, HeatFlow, MaterialAssignment, SolverOptions, StudySpec

SIDES = [(axis, end) for axis in range(3) for end in (0, 1)]
FINS = {"width": 0.05, "length": 0.08, "height": 0.02, "thickness": 0.002, "count": 5, "base": 0.004}
SPACING = (0.05 - 5 * 0.002) / 4


# ------------------------------------------------------------------ view factors
def test_box_view_factor_known_cases():
    s, H, L = 0.006, 0.03, 0.1
    fin_channel = [(1, 0), (1, 1), (2, 1)]  # x across the gap, y along the fins, open at both ends and the top
    assert corr.box_opening_view_factor((s, L, H), fin_channel) == pytest.approx(corr.view_factor_fin_channel(s, H, L), rel=1e-9)
    # two facing plates see the outside with what they do not see of each other
    plates = [side for side in SIDES if side[0] != 0]
    assert corr.box_opening_view_factor((s, L, H), plates) == pytest.approx(1.0 - corr.view_factor_parallel(L, H, s), rel=1e-9)
    # a cube open on one side: the five closed sides (area 5) send 1 - 0 = all that the opening receives, 1/5 of their view
    assert corr.box_opening_view_factor((1.0, 1.0, 1.0), [(2, 1)]) == pytest.approx(0.2, rel=1e-9)
    assert corr.box_opening_view_factor((1.0, 1.0, 1.0), []) == 0.0


# ------------------------------------------------------------------ finding gaps
def test_finds_fin_channels():
    _, model = plate_fin_part(**FINS)
    gaps = find_gaps(model)
    outer = faces_with(model, (-1, 0, 0), at=0.0) + faces_with(model, (1, 0, 0), at=0.05)
    walls = [i for i in faces_with(model, (1, 0, 0)) + faces_with(model, (-1, 0, 0)) if i not in outer]
    floors = faces_with(model, (0, 0, 1), at=FINS["base"])
    assert len(walls) == 8 and len(floors) == 4
    assert sorted(gaps) == sorted(walls + floors)  # tips, ends, underside and the outer fins stay in the open
    for i in walls:
        assert gaps[i].width == pytest.approx(SPACING) and gaps[i].wall == i and gaps[i].closed == ((0.0, 0.0, 1.0),)
        assert gaps[i].view_factor == pytest.approx(corr.view_factor_fin_channel(SPACING, FINS["height"], FINS["length"]), rel=1e-6)
    assert all(gaps[i].wall in walls and gaps[i].across in walls for i in floors)


def test_convex_part_has_no_gaps():
    assert find_gaps(box_model(0.1, 0.05, 0.02)) == {}


# ------------------------------------------------------------------ films in gaps
def wall(gap=None, *, closed=(), normal=(1, 0, 0), **sizes):
    return Surface(normal=normal, area=0.1 * 0.1, height=0.1, flow_length=0.1, gap=gap, gap_closed=closed, **sizes)


def test_natural_convection_in_a_gap():
    still = Environment()
    free = film_coefficient(wall(), still, surface_temperature=330.0)
    narrow = film_coefficient(wall(0.004), still, surface_temperature=330.0)
    wide = film_coefficient(wall(0.05), still, surface_temperature=330.0)
    assert narrow.coefficient < 0.5 * free.coefficient
    assert "channel" in narrow.natural.name.lower()
    assert wide.coefficient == pytest.approx(free.coefficient, rel=0.12) and wide.coefficient <= free.coefficient
    assert narrow.uncertainty < 0.5
    blocked = film_coefficient(wall(0.004, closed=((0, 0, 1),)), still, surface_temperature=330.0)
    flat = film_coefficient(wall(0.004, normal=(0, 0, 1)), still, surface_temperature=330.0)
    assert blocked.uncertainty == flat.uncertainty == 0.5
    assert any("closed above or below" in f for f in blocked.flags) and any("horizontal gap" in f for f in flat.flags)


def test_a_gap_with_one_heated_wall_uses_the_form_for_one_wall():
    """Bar-Cohen & Rohsenow with one wall insulated: twice the film of two heated walls in a narrow gap, the open plate in a wide one."""
    still, T = Environment(), 330.0
    both = film_coefficient(wall(0.002), still, surface_temperature=T)
    one = film_coefficient(wall(0.002, gap_heated_walls=1), still, surface_temperature=T)
    s = air(one.film_temperature)
    c = corr.vertical_channel(corr.rayleigh(T - 293.15, 0.002, s), 0.002 / 0.1, heated_walls=1)
    assert one.coefficient == pytest.approx(c.nusselt * s.conductivity / 0.002, rel=1e-12)
    assert one.coefficient == pytest.approx(2.0 * both.coefficient, rel=0.01)  # all the air's heat comes from one wall, not two
    assert one.natural.inputs["heated walls"] == 1 and "heated walls" not in both.natural.inputs
    assert any(flag.startswith("the wall across this gap gets no heat") for flag in one.flags) and not both.flags
    assert "heated walls = 1" in one.describe()
    free = film_coefficient(wall(), still, surface_temperature=T)
    wide = film_coefficient(wall(0.05, gap_heated_walls=1), still, surface_temperature=T)
    assert film_coefficient(wall(0.05), still, surface_temperature=T).coefficient <= wide.coefficient <= free.coefficient
    assert wide.natural.name == free.natural.name and not wide.flags  # the open plate governs: nothing to say about the other wall


def test_moving_air_in_a_gap_with_one_heated_wall_keeps_the_value_for_two_and_says_so():
    fan = Environment(velocity=(0, 3.0, 0), gravity=(0, 0, 0))
    both = film_coefficient(wall(0.0005), fan, surface_temperature=330.0)
    one = film_coefficient(wall(0.0005, gap_heated_walls=1), fan, surface_temperature=330.0)
    assert one.coefficient == both.coefficient
    assert any("is for two heated walls, so this value is on the low side" in flag for flag in one.flags)
    assert not any("heated walls" in flag for flag in both.flags)


@pytest.mark.parametrize("gap", [0.003, 0.006, 0.012, 0.05])
def test_turning_fins_on_their_side_never_looks_better(gap):
    """The value of a gap falls, or stays, as it tilts from upright to flat, and does so without a jump."""
    still = Environment()
    tilts = np.radians(np.arange(0.0, 90.5, 0.5))
    for sign in (1, -1):
        h = [film_coefficient(wall(gap, normal=(np.cos(a), 0, sign * np.sin(a))), still, surface_temperature=330.0).coefficient for a in tilts]
        assert max(h) <= h[0] * (1 + 1e-9)
        assert np.abs(np.diff(h)).max() < 0.03 * h[0]


def test_a_gap_on_its_short_side_breathes_best():
    """A 100 x 30 mm wall: lying flat it gets no more than standing on either side."""
    def film(normal, height, gap=0.0055):
        s = Surface(normal=normal, area=0.003, perimeter=0.26, height=height, gap=gap)
        return film_coefficient(s, Environment(), surface_temperature=340.0)

    short, tall, flat = film((1, 0, 0), 0.03), film((1, 0, 0), 0.1), film((0, 0, 1), None)
    assert flat.coefficient <= tall.coefficient * (1 + 1e-9) < short.coefficient
    # a gap wider than it is long is open air again, without the caution
    far = film((0, 0, 1), None, gap=0.2)
    assert far.coefficient == film((0, 0, 1), None, gap=None).coefficient and not any("horizontal gap" in f for f in far.flags)


def test_forced_convection_in_a_gap():
    fan = Environment(velocity=(0, 3.0, 0))
    free = film_coefficient(wall(), fan, surface_temperature=330.0)
    narrow = film_coefficient(wall(0.0005), fan, surface_temperature=330.0)
    wide = film_coefficient(wall(0.05), fan, surface_temperature=330.0)
    # in a very narrow gap the air leaves at the wall temperature: 2 h L = rho cp U S
    a = air(narrow.film_temperature)
    assert narrow.regime == "forced"
    assert narrow.coefficient == pytest.approx(a.density * a.specific_heat * 3.0 * 0.0005 / (2 * 0.1), rel=0.01)
    # a gap far beyond the published range must not fall below the open plate
    assert wide.coefficient >= free.coefficient * (1 - 1e-9)
    # a gap that is open to the flow has no caution; one closed at an end has
    assert not any("closed at an end" in f for f in narrow.flags)
    assert any("closed at an end" in f for f in film_coefficient(wall(0.002, closed=((0, 1, 0),)), fan, surface_temperature=330.0).flags)


def _fin_wall(gap, degrees, speed=3.0):
    """The wall of a 300 x 20 mm fin (normal x, long side y) in air that comes at an angle to its long side."""
    a = np.radians(degrees)
    s = Surface(normal=(1, 0, 0), area=0.3 * 0.02, perimeter=0.64, height=0.02, flow_length=0.3, gap=gap)
    return film_coefficient(s, Environment(velocity=(speed * np.sin(a), speed * np.cos(a), 0)), surface_temperature=330.0)


@pytest.mark.parametrize("gap", [0.002, 0.004, 0.008, 0.02])
def test_air_across_a_gap_never_looks_better_than_air_along_it(gap):
    """The value of a gap falls, or stays, as the air turns from along the fins to across them, and does so without a jump."""
    films = [_fin_wall(gap, t) for t in np.arange(0.0, 90.5, 0.5)]
    h = np.array([f.forced_coefficient for f in films])
    assert np.all(np.diff(h) <= 1e-9 * h[0]) and np.abs(np.diff(h)).max() < 0.03 * h[0]
    assert h[-1] == pytest.approx(h[0] / 1.5, rel=1e-9)  # the share of a gap that is closed at an end
    assert films[-1].uncertainty == 0.5 and any("meets the walls of this gap at 90 deg" in f for f in films[-1].flags)
    assert not any("strikes" in f or "wake" in f for f in films[-1].flags)
    assert not any("meets the walls" in f for f in films[0].flags)


def test_a_wide_gap_across_the_air_is_two_open_faces():
    """Walls further apart than they are long do not shelter each other."""
    far, free = _fin_wall(0.4, 90.0), _fin_wall(None, 90.0)
    assert far.coefficient == free.coefficient and far.flags == free.flags and any("wake" in f for f in far.flags)


def test_finds_the_row_of_fin_tips():
    _, model = plate_fin_part(**FINS)
    gaps = find_gaps(model)
    tips = faces_with(model, (0, 0, 1), at=FINS["base"] + FINS["height"])
    across = rows_across(model, gaps, 0)
    assert len(tips) == 5 and sorted(across) == sorted(tips)  # the comb-shaped ends are one face each; the outer fins face the open
    assert all(row == pytest.approx((0.0, FINS["width"])) for row in across.values())
    assert rows_across(model, gaps, 1) == rows_across(model, gaps, 2) == {}  # nothing lies in a row along the fins
    far = {i: dataclasses.replace(g, width=1.0) for i, g in gaps.items()}
    assert rows_across(model, far, 0) == {}


@pytest.mark.parametrize("speed", [1.0, 3.0, 10.0])
@pytest.mark.parametrize("fins", [FINS, {**FINS, "count": 9}, {**FINS, "count": 3}, {**FINS, "length": 0.05, "height": 0.03}],
                         ids=["10 mm gaps", "4 mm gaps", "22 mm gaps", "short and tall"])
def test_air_across_the_fins_takes_less_heat_from_them_than_air_along_them(fins, speed):
    """The fins of a heat sink, tips and channel floors included. The outer fins are open faces."""
    _, model = plate_fin_part(**fins)
    gaps = find_gaps(model)
    ids = sorted({*gaps, *faces_with(model, (0, 0, 1), at=fins["base"] + fins["height"])})
    area = {f.id: f.area for f in model.faces}

    def conductance(velocity):
        r = conditions_for_faces(model, ids, Environment(velocity=velocity), surface_temperature_guess=330.0)
        return sum(r.films[i].coefficient * area[i] for i in ids), r

    along, across = conductance((0, speed, 0)), conductance((speed, 0, 0))
    assert across[0] < along[0]
    stated = [" ".join(a.text for a in r.general_assumptions) for _, r in (along, across)]
    assert "whose walls meet the air" not in stated[0] and f"{len(gaps)} of them lie in gaps whose walls meet the air" in stated[1]


def test_the_heat_sink_of_the_first_user_is_hotter_with_the_wind_across_its_fins():
    """10 W into 4 fins of 40 x 15 x 2 mm with 4 mm gaps at 3 m/s: 326.1 K across against 333.9 K along, before."""
    size = {"width": 0.02, "length": 0.04, "height": 0.015, "thickness": 0.002, "count": 4, "base": 0.004}
    mesh, model = plate_fin_part(**size)
    aluminum = get_material("aluminum_6061_t6")

    def hottest(velocity):
        study = StudySpec(
            name="sink", type="electronics_cooling", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
            thermal=[HeatFlow(faces=FacesById(ids=faces_with(model, (0, 0, -1))), power=10.0)],
            environment=CoolingEnvironment(air_temperature=298.15, velocity=velocity), solver=SolverOptions(device="cpu"))
        return run_cooling_study(mesh, study, {1: aluminum}, model).summary["max_temperature"]

    along, across = hottest((0, 3.0, 0)), hottest((3.0, 0, 0))
    print(f"along the fins {along:.2f} K, across {across:.2f} K")
    assert across > along


def test_mixed_regime_uses_one_length():
    """The Richardson number of a channel must equal g beta dT L / U^2 of its flow length, whatever the gap."""
    env = Environment(velocity=(0, 0.3, 0))
    a, b = (film_coefficient(wall(gap), env, surface_temperature=330.0).richardson for gap in (None, 0.006))
    assert a == pytest.approx(b, rel=1e-9)
    assert a == pytest.approx(9.80665 * (330 - 293.15) / ((330 + 293.15) / 2) * 0.1 / 0.3**2, rel=1e-6)


def test_radiation_in_a_gap_uses_its_view_factor():
    _, model = plate_fin_part(**FINS)
    ids = [f.id for f in model.faces]
    r = conditions_for_faces(model, ids, Environment(emissivity=0.9), surface_temperature_guess=330.0)
    applied = {c.faces.ids[0]: c.effective_emissivity for c in r.conditions if c.kind == "radiation"}
    F = corr.view_factor_fin_channel(SPACING, FINS["height"], FINS["length"])
    for i in ids:
        assert applied[i] == pytest.approx(corr.effective_emissivity(0.9, F) if i in r.gaps else 0.9, rel=1e-6)
    as_open = conditions_for_faces(model, ids, Environment(emissivity=0.9), surface_temperature_guess=330.0, gaps={})
    assert not as_open.gaps
    assert [c.emissivity for c in as_open.conditions if c.kind == "radiation"] == pytest.approx([0.9] * len(ids))


def test_a_gap_whose_other_wall_gets_no_heat_says_what_its_radiation_leaves_out():
    _, model = plate_fin_part(**{**FINS, "count": 13})  # 2 mm between the fins: the channel formula governs, not the open plate
    ids = [f.id for f in model.faces]
    found = find_gaps(model)
    first = min(found)
    marked = {**found, first: dataclasses.replace(found[first], heated_walls=1)}
    r = conditions_for_faces(model, ids, Environment(emissivity=0.9), surface_temperature_guess=330.0, gaps=marked)
    plain = conditions_for_faces(model, ids, Environment(emissivity=0.9), surface_temperature_guess=330.0, gaps=found)
    assert r.films[first].coefficient > plain.films[first].coefficient
    assert all(r.films[i].coefficient == plain.films[i].coefficient for i in ids if i != first)
    told = [a.text for a in r.face_assumptions if "radiation to it is left out" in a.text]
    assert len(told) == 1 and told[0].startswith(f"Face {first}")
    assert any("1 of them lie in gaps with a wall that gets no heat" in a.text for a in r.general_assumptions)
    assert not any("gets no heat" in a.text for a in plain.assumptions)


# ------------------------------------------------------------------ which triangles touch the air
def test_exposure_full_and_partial_cover():
    # a small block (body 2) on a plate (body 1): x 0..3, block over the middle third
    body = np.zeros((3, 1, 2), dtype=int)
    body[:, :, 0], body[1, :, 1] = 1, 2
    mesh, model = block_part([0, 1, 2, 3], [0, 1], [0, 1, 2], body)
    e = classify_surface(mesh)
    shares = e.shares(mesh)
    top, block_bottom = faces_with(model, (0, 0, 1), at=1.0), [i for i in faces_with(model, (0, 0, -1)) if model.face(i).body == 2]
    assert shares[top[0]] == pytest.approx((1 / 3, 0.0)) and shares[block_bottom[0]] == (1.0, 0.0)
    assert e.covered.sum() == 4 and not e.enclosed.any() and e.separate_groups == [[1, 2]]
    assert all(shares[i] == (0.0, 0.0) for i in shares if i not in top + block_bottom)


def test_exposure_cavity_and_loose_body():
    body = np.ones((5, 5, 5), dtype=int)
    body[1:4, 1:4, 1:4] = 0
    body[2, 2, 2] = 2  # a loose block inside the closed box
    mesh, model = block_part(*[np.arange(6.0)] * 3, body)
    e = classify_surface(mesh)
    outside = {f.id for f in model.faces if f.body == 1 and max(map(abs, np.array(f.centroid) - 2.5)) > 2.4}
    assert len(outside) == 6
    assert {i for i, (_, inside) in e.shares(mesh).items() if inside == 0.0} == outside
    assert e.separate_groups == [[1], [2]]


# ------------------------------------------------------------------ the contract is the only source
def test_environment_comes_from_the_contract():
    contract = CoolingEnvironment(air_temperature="40 degC", velocity=(0, 2, 0), emissivity=0.8)
    env = Environment.from_contract(contract)
    assert isinstance(env, CoolingEnvironment)
    assert set(Environment.model_fields) == set(CoolingEnvironment.model_fields)
    assert env.model_dump() == contract.model_dump()
    assert env.model_fields_set == contract.model_fields_set  # what the owner said stays told apart from defaults
    assert Environment.from_contract(contract, critical_reynolds=1e5).critical_reynolds == 1e5
