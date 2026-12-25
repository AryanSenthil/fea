"""The electronics cooling cases: their reference formulas, the runs, and where the small miss comes from.

The references take the air properties from a textbook table and the engine from formulas of its own. The two
differ by 1 to 3 %, and that is the whole miss: with the engine's properties put into the same reference formulas
the runs are met to a millikelvin.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from fea.cooling.fluids import air
from fea.core.errors import InputError
from fea.verify.cases import _cooled_plates as plates
from fea.verify.cases import get_case
from fea.verify.cases import plate_in_still_air as plate
from fea.verify.cases import wall_in_air_stream as wall
from fea.verify.cases.base import TOL_HEAT_FLOW, TOL_TEMPERATURE_SPAN
from fea.verify.harness import run_case

THREADS = 4
VARIANT = "inhouse:standard"
LEVELS = ("coarse", "medium")
#: With the engine's air properties in the reference formula, a run must be met this closely [K]. Measured: 1.2e-4
#: for the wall and 2.4e-5 for the plate, with the films settled to 1e-3 K.
SAME_FORMULA = 1.0e-3
#: The table and the engine's formulas for air may differ by this share between 250 and 450 K. Measured: 2.9 % at
#: most (thermal diffusivity at 450 K); 1.7 % at the film temperatures of the two cases.
PROPERTY_SPREAD = 0.03


def engine_air(temperature: float) -> tuple[float, float, float, float]:
    """nu, alpha, k and Pr of air as the cooling module works them out."""
    state = air(temperature)
    return state.nu, state.alpha, state.conductivity, state.prandtl


# ------------------------------------------------------------------ the references
def test_the_still_air_reference_reproduces_the_textbook_example():
    """Incropera example 9.2: a glass door 0.71 m high and 1.02 m wide at 232 degC in a room at 23 degC gives off
    1060 W by convection, with Ra = 1.813e9, Nu = 147 and h = 7.0 W/(m^2 K). The reference is asked the question
    the other way round: which temperature carries 1060 W from each of two faces."""
    ref = plates.plate_in_still_air(0.71, 1.02, 2 * 1060.0, 23.0 + 273.15)
    assert ref["surface_temperature"] == pytest.approx(232.0 + 273.15, abs=0.5)
    assert ref["film_coefficient"] == pytest.approx(7.0, rel=0.005)
    assert ref["nusselt"] == pytest.approx(147.0, rel=0.005)
    assert ref["rayleigh"] == pytest.approx(1.813e9, rel=0.01), "the book rounds g to 9.8 and the film temperature to 400 K"
    assert ref["heat_by_radiation"] == 0.0 and ref["heat_by_convection"] == pytest.approx(2120.0, rel=1e-12)


def test_the_references_balance_the_heat_they_are_given():
    ref = plates.plate_in_still_air(0.12, 0.10, 12.0, 293.15, emissivity=0.85)
    rise = ref["surface_temperature"] - 293.15
    assert ref["heat_by_convection"] + ref["heat_by_radiation"] == pytest.approx(12.0, rel=1e-12)
    assert ref["heat_by_convection"] == pytest.approx(2 * 0.12 * 0.10 * ref["film_coefficient"] * rise, rel=1e-12)
    assert ref["heat_by_radiation"] == pytest.approx(
        2 * 0.12 * 0.10 * 0.85 * 5.670374419e-8 * (ref["surface_temperature"] ** 4 - 293.15**4), rel=1e-12)
    assert 0.45 < ref["heat_by_radiation"] / 12.0 < 0.55, "about half of the heat of this plate leaves by radiation"
    # warmer surroundings take less, so the plate runs hotter; a blown face carries exactly its flux
    warmer = plates.plate_in_still_air(0.12, 0.10, 12.0, 293.15, emissivity=0.85, surroundings_temperature=313.15)
    assert warmer["surface_temperature"] > ref["surface_temperature"] + 5.0
    blown = plates.plate_in_air_stream(0.1, 3.0, 800.0, 303.15)
    assert blown["film_coefficient"] * (blown["surface_temperature"] - 303.15) == pytest.approx(800.0, rel=1e-12)


def test_the_blown_face_reference_at_a_table_row_is_the_formula_by_hand():
    """At a film temperature of 300 K the table gives nu = 15.89e-6 m^2/s, k = 26.3e-3 W/(m K) and Pr = 0.707."""
    reynolds = 3.0 * 0.1 / 15.89e-6
    film = 0.664 * math.sqrt(reynolds) * 0.707 ** (1 / 3) * 26.3e-3 / 0.1
    ref = plates.plate_in_air_stream(0.1, 3.0, film * 20.0, 290.0)  # a flux that puts the face 20 K above the air
    assert ref["surface_temperature"] == pytest.approx(310.0, abs=1e-9) and ref["film_temperature"] == pytest.approx(300.0, abs=1e-9)
    assert ref["reynolds"] == pytest.approx(reynolds, rel=1e-9) and ref["film_coefficient"] == pytest.approx(film, rel=1e-9)
    assert not ref.notes
    assert "not laminar" in plates.plate_in_air_stream(1.0, 30.0, 500.0, 290.0).notes[0], "Re_L = 1.9e6"


def _wall_gradient(prandtl: float) -> float:
    """d(theta)/d(eta) at the wall of the laminar layer along a flat plate at one temperature, by integration.

    Blasius: f''' + f f'' / 2 = 0 with f = f' = 0 at the wall and f' -> 1 far away; energy: theta'' + Pr f theta' / 2
    = 0 with theta = 0 at the wall and 1 far away. With f''(0) = 1 the far velocity comes out as c, and the wanted
    f''(0) is c^(-3/2). The energy equation is linear, so theta'(0) = 1 is rescaled by the far value it reaches.
    """
    far = 20.0

    def layer(eta, y):
        f, df, ddf, theta, dtheta = y
        return [df, ddf, -0.5 * f * ddf, dtheta, -0.5 * prandtl * f * dtheta]

    trial = solve_ivp(layer, (0.0, far), [0.0, 0.0, 1.0, 0.0, 0.0], rtol=1e-11, atol=1e-13)
    shear = trial.y[1, -1] ** -1.5
    assert shear == pytest.approx(0.33206, abs=1e-5), "the wall shear of Blasius's solution"
    true = solve_ivp(layer, (0.0, far), [0.0, 0.0, shear, 0.0, 1.0], rtol=1e-11, atol=1e-13)
    return 1.0 / true.y[3, -1]


@pytest.mark.parametrize(("prandtl", "fit"), [(0.7, 0.01), (1.0, 0.001), (7.0, 0.02)])
def test_the_blown_face_formula_is_the_boundary_layer_solution(prandtl, fit):
    """Nu_L = 0.664 Re_L^(1/2) Pr^(1/3) is a fit to the similarity solution: the average over a length is twice the
    local value at its end, 2 theta'(0) Re_L^(1/2). The fit is 0.7 % high for air (the cases here), exact at Pr = 1 and
    1.7 % low for water."""
    assert 2.0 * _wall_gradient(prandtl) == pytest.approx(0.664 * prandtl ** (1 / 3), rel=fit)
    if prandtl == 1.0:  # heat and momentum spread alike: the temperature profile is the velocity profile
        assert _wall_gradient(prandtl) == pytest.approx(0.33206, abs=1e-5)


def test_the_references_use_that_formula_with_the_table_values():
    ref = plates.plate_in_air_stream(0.1, 3.0, 800.0, 303.15)
    nu, _, k, pr = plates.table_air(ref["film_temperature"])
    assert ref["reynolds"] == pytest.approx(3.0 * 0.1 / nu, rel=1e-12)
    assert ref["nusselt"] == pytest.approx(0.664 * math.sqrt(ref["reynolds"]) * pr ** (1 / 3), rel=1e-12)
    assert ref["film_coefficient"] == pytest.approx(ref["nusselt"] * k / 0.1, rel=1e-12)


@pytest.mark.parametrize("temperature", np.arange(250.0, 451.0, 25.0))
def test_the_air_table_and_the_engine_formulas_agree(temperature):
    """Two sources that share nothing: a printed table, and the ideal gas with Sutherland's formulas."""
    for table, engine in zip(plates.table_air(temperature), engine_air(temperature), strict=True):
        assert engine == pytest.approx(table, rel=PROPERTY_SPREAD)


def test_the_air_table_reads_its_rows_and_refuses_what_it_does_not_cover():
    assert plates.table_air(300.0) == pytest.approx((15.89e-6, 22.5e-6, 26.3e-3, 0.707), rel=1e-12)
    assert plates.table_air(325.0) == pytest.approx((18.405e-6, 26.2e-6, 28.15e-3, 0.7035), rel=1e-12)
    for row in plates.AIR_TABLE:  # Pr = nu / alpha holds in the printed rows to their last digit
        assert row[1] / row[2] == pytest.approx(row[4], rel=0.012)
    with pytest.raises(InputError, match="air table covers 250 to 450 K"):
        plates.table_air(500.0)
    with pytest.raises(InputError, match="no surface temperature"):
        plates.plate_in_still_air(0.12, 0.10, 5000.0, 293.15)
    with pytest.raises(InputError, match="emissivity"):
        plates.plate_in_still_air(0.12, 0.10, 12.0, 293.15, emissivity=1.5)
    with pytest.raises(InputError, match="power must be a positive number"):
        plates.plate_in_still_air(0.12, 0.10, 0.0, 293.15)


# ------------------------------------------------------------------------ the runs
@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("cooling_cases")


@pytest.fixture(scope="module")
def plate_report(workdir):
    return run_case(plate.CASE_ID, backends=("inhouse",), levels=LEVELS, workdir=workdir / "plate", integration="standard",
                    threads=THREADS)


@pytest.fixture(scope="module")
def wall_report(workdir):
    return run_case(wall.CASE_ID, backends=("inhouse",), levels=LEVELS, workdir=workdir / "wall", integration="standard",
                    threads=THREADS)


def _all_pass(report, case_id: str) -> None:
    targets = get_case(case_id).targets
    assert report.status == "ran" and [(r.level, r.status) for r in report.runs] == [(level, "ran") for level in LEVELS]
    assert len(report.results) == len(LEVELS) * len(targets)
    for r in report.results:
        assert r.verdict == "pass" and not r.warn and r.reason is None, r.target


def test_the_plate_in_still_air_passes_on_every_mesh(plate_report):
    _all_pass(plate_report, plate.CASE_ID)
    case = get_case(plate.CASE_ID)
    rise = case.targets[0].value - plate.T_AIR
    assert 41.0 < rise < 43.0, "the plate settles about 42 K above the air"
    for level in LEVELS:
        r = plate_report.result("t_plate", level, VARIANT)
        assert r.fail_band == pytest.approx(TOL_TEMPERATURE_SPAN * rise, rel=1e-3)
        assert -0.5 * r.fail_band < r.error < 0.0, "measured -0.15 K against a band of 0.42 K: the engine's air is thinner"
        for face in ("q_front", "q_back"):  # half of the 12 W through each face, whatever the film coefficient
            q = plate_report.result(face, level, VARIANT)
            assert q.value == pytest.approx(-plate.POWER / 2, rel=1e-6) and q.fail_band == pytest.approx(TOL_HEAT_FLOW * plate.POWER / 2)


def test_the_wall_in_an_air_stream_passes_on_every_mesh(wall_report):
    _all_pass(wall_report, wall.CASE_ID)
    drop = wall.POWER / 0.1**2 * 0.02 / wall.MATERIAL.conductivity
    assert drop == pytest.approx(8.0)
    for level in LEVELS:
        cooled, heated = (wall_report.result(name, level, VARIANT) for name in ("t_cooled_face", "t_heated_face"))
        assert heated.value - cooled.value == pytest.approx(drop, abs=1e-6), "conduction through the wall is exact on any mesh"
        assert -0.8 * cooled.fail_band < cooled.error < 0.0, "measured -0.33 K against a band of 0.46 K"
        assert wall_report.result("q_cooled", level, VARIANT).value == pytest.approx(-wall.POWER, rel=1e-6)


def test_the_miss_of_the_plate_is_the_air_properties(plate_report):
    """The same balance with the engine's air instead of the table's lands on the run."""
    same = plates.plate_in_still_air(0.12, 0.10, plate.POWER, plate.T_AIR, emissivity=plate.EMISSIVITY, properties=engine_air)
    inside = plate.POWER * 0.004 / (8.0 * plate.MATERIAL.conductivity * 0.10 * 0.12)
    assert inside == pytest.approx(2.5e-3)
    for level in LEVELS:
        assert plate_report.result("t_plate", level, VARIANT).value == pytest.approx(same["surface_temperature"] + inside, abs=SAME_FORMULA)


def test_the_miss_of_the_wall_is_the_air_properties(wall_report):
    same = plates.plate_in_air_stream(0.1, wall.SPEED, wall.POWER / 0.1**2, wall.T_AIR, properties=engine_air)
    table = plates.plate_in_air_stream(0.1, wall.SPEED, wall.POWER / 0.1**2, wall.T_AIR)
    assert same["film_coefficient"] / table["film_coefficient"] - 1.0 == pytest.approx(0.009, abs=0.002), "0.9 % more film"
    for level in LEVELS:
        assert wall_report.result("t_cooled_face", level, VARIANT).value == pytest.approx(same["surface_temperature"], abs=SAME_FORMULA)
