"""Plate-fin heat sinks and fan operating points against published examples and closed forms."""

import math

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from fea.cooling import (
    PlateFinHeatSink,
    air,
    bypass_split,
    fan_operating_point,
    heat_sink_estimate,
    heat_sink_pressure_drop,
    split_duct_flow,
    spreading_resistance,
    system_curve,
)
from fea.cooling import correlations as corr
from fea.cooling.fluids import FluidState
from fea.cooling.heatsink import SMALLEST_SOURCE_RATIO, fin_channel_friction, fin_efficiency
from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem import thermal

CFM = 4.719474e-4  # m^3/s


def fluid(density, viscosity, conductivity, prandtl, temperature=300.0):
    return FluidState("given", temperature, 101325.0, density, viscosity, conductivity, prandtl * conductivity / viscosity, 1 / temperature)


SIMONS_AIR = fluid(1.177, 1.85e-5, 0.0263, 0.707)


def simons(n, height, conductivity=200.0):
    """The 50 x 50 mm aluminium heat sink of Simons's 2003 articles (0.5 mm fins); its conductivity is assumed."""
    return PlateFinHeatSink(base_width=0.05, length=0.05, fin_height=height, fin_thickness=5e-4, fin_count=n, conductivity=conductivity)


def test_simscale_worked_example():
    """15 fins, 100 x 100 mm, 2 m/s, 50 W; printed s 5.54 mm, V 2.58 m/s, h 24.3, eta 0.954, R 0.433 K/W, T_base 46.6 degC."""
    sink = PlateFinHeatSink(base_width="100 mm", length="100 mm", fin_height="30 mm", fin_thickness="1.5 mm", fin_count=15,
                            base_thickness="5 mm", conductivity=209)
    nu = 2.58 * 5.54e-3 / 865  # from the printed Reynolds number
    air = fluid(1.146, 1.146 * nu, 24.3 * 5.54e-3 / 5.02, 0.711)
    r = heat_sink_estimate(sink, approach_velocity=2.0, power=50.0, air_temperature=298.15, fluid=air)
    assert sink.spacing * 1000 == pytest.approx(5.54, rel=0.002)
    assert r.channel_velocity == pytest.approx(2.58, rel=0.002)
    assert r.film_coefficient == pytest.approx(24.3, rel=0.005)
    assert r.fin_efficiency == pytest.approx(0.954, abs=0.001)
    assert r.resistance == pytest.approx(0.433, rel=0.005)
    assert r.base_temperature - 273.15 == pytest.approx(46.6, abs=0.1)
    assert r.air_temperature_rise == pytest.approx(7.2, rel=0.01)


# Simons (Feb. 2003), Fig. 2 at 2.5 m/s between the fins; values read off the plot, about +/-5 %
@pytest.mark.parametrize("n, height, printed", [
    (10, 0.0125, 2.15), (10, 0.025, 1.30), (10, 0.0375, 1.05), (10, 0.050, 0.95),
    (30, 0.0125, 0.85), (30, 0.025, 0.49), (30, 0.0375, 0.39), (30, 0.050, 0.35)])
def test_simons_resistance_figure(n, height, printed):
    r = heat_sink_estimate(simons(n, height), channel_velocity=2.5, fluid=SIMONS_AIR, tip="adiabatic")
    assert r.resistance == pytest.approx(printed, rel=0.13)
    if height <= 0.025:
        assert r.resistance == pytest.approx(printed, rel=0.05)


# Simons (May 2003), Fig. 2: (fins, height, flow in CFM, pressure in Pa) at the fan's operating points, read off the plot
SIMONS_PRESSURE = [(30, 0.050, 3.7, 8.0), (30, 0.025, 2.3, 10.4), (30, 0.0125, 1.4, 13.0), (10, 0.025, 6.6, 3.9),
                   (10, 0.050, 8.6, 1.9), (10, 0.0125, 4.1, 7.0)]


@pytest.mark.parametrize("n, height, cfm, printed", SIMONS_PRESSURE)
def test_simons_pressure_drop_figure(n, height, cfm, printed):
    """Simons divides the flow by N channels; N fins leave N - 1, so his speed is reproduced by scaling the flow."""
    dp = heat_sink_pressure_drop(simons(n, height), cfm * CFM * (n - 1) / n, SIMONS_AIR)
    assert dp == pytest.approx(printed, rel=0.09)


def test_cengel_natural_convection_heat_sink():
    """Cengel's optimum-spacing example: h = 4.863 at 7.45 mm. With 14 fins on 120 mm the real gap is 8.15 mm."""
    air = fluid(1.0, 1.847e-5, 0.02772, 0.7215, 328.0)
    sink = PlateFinHeatSink(base_width=0.12, length=0.18, fin_height=0.024, fin_thickness=0.001, fin_count=14, conductivity=200.0)
    r = heat_sink_estimate(sink, base_temperature=353.15, air_temperature=303.15, fluid=air)
    assert r.optimum_spacing * 1000 == pytest.approx(7.45, rel=0.002)
    printed_heat = 29.4  # W, from both sides of the fins only, at the optimum gap and with perfect fins
    ours = r.film_coefficient * 2 * 14 * 0.18 * 0.024 * 50.0
    assert ours == pytest.approx(printed_heat, rel=0.09)  # the wider gap raises h by 7.7 %


def test_fin_efficiency_against_the_reference_fin():
    analytic = pytest.importorskip("fea.verify.analytic")
    h, k, t, H, w = 35.0, 180.0, 1e-3, 0.04, 10.0  # very wide fin, so the perimeter is two sides
    ref = analytic.straight_fin(H, k, 2 * w, w * t, h, 350.0, 300.0, tip="adiabatic")
    assert fin_efficiency(h, k, t, H) == pytest.approx(ref["efficiency"], rel=1e-10)


def test_estimate_lies_between_the_simple_fin_limits():
    for flow in (None, 1e-3, 2e-2):
        kw = {"flow_rate": flow} if flow else {"base_temperature": 340.0}
        for k in (15.0, 200.0):
            r = heat_sink_estimate(simons(12, 0.03, k), **kw)
            assert r.limits["perfect_fins"] < r.resistance < r.limits["bare_base"]
            # the corrected-length efficiency against the exact convecting-tip fin
            assert r.resistance == pytest.approx(r.limits["exact_convective_tip"], rel=0.002)
            if flow:
                assert r.resistance > r.limits["air_capacity"]
    good = heat_sink_estimate(simons(12, 0.03, 1e7), flow_rate=1e-3)
    assert good.resistance == pytest.approx(good.limits["perfect_fins"], rel=1e-4)
    assert good.fin_efficiency == pytest.approx(1.0, abs=1e-4)


def test_radiation_lowers_the_resistance_and_uses_the_channel_view():
    sink = simons(12, 0.03)
    still = heat_sink_estimate(sink, base_temperature=340.0)
    painted = heat_sink_estimate(sink, base_temperature=340.0, emissivity=0.9)
    assert painted.resistance < still.resistance
    # neighbouring fins hide each other: far less than the open-plate value of about 6.6 W/m2K
    assert 0.5 < painted.radiation_coefficient < 3.0
    assert any("Radiation is included" in a.text for a in painted.assumptions)
    assert any("left out" in a.text for a in still.assumptions)


def test_power_and_base_temperature_agree():
    sink = simons(10, 0.03)
    by_power = heat_sink_estimate(sink, power=5.0, emissivity=0.8)
    back = heat_sink_estimate(sink, base_temperature=by_power.base_temperature, emissivity=0.8)
    assert back.power == pytest.approx(5.0, rel=1e-6)
    assert by_power.base_temperature - 293.15 == pytest.approx(5.0 * by_power.resistance, rel=1e-6)


def test_bad_heat_sinks_are_refused():
    with pytest.raises(ValueError):
        PlateFinHeatSink(base_width=0.05, length=0.05, fin_height=0.02, fin_thickness=0.01, fin_count=5, conductivity=200)
    with pytest.raises(InputError):
        heat_sink_estimate(simons(10, 0.02))
    with pytest.raises(InputError):
        heat_sink_estimate(simons(10, 0.02), flow_rate=1e-3, channel_velocity=1.0)


# ------------------------------------------------------------------ fans
def test_fan_point_matches_the_closed_form():
    """Fan p0 (1 - (Q/Qm)^2) on a system K Q^2 meets it at Q = Qm / sqrt(1 + K Qm^2 / p0)."""
    p0, qm, k = 50.0, 0.01, 1e6
    exact = qm / math.sqrt(1 + k * qm**2 / p0)
    fan = lambda q: p0 * (1 - (q / qm) ** 2)  # noqa: E731
    by_function = fan_operating_point(fan, system_curve(k), max_flow=qm)
    assert by_function.flow_rate == pytest.approx(exact, rel=1e-10)
    assert by_function.pressure == pytest.approx(k * exact**2, rel=1e-10)
    table = [(qm * i / 10, fan(qm * i / 10)) for i in range(11)]
    assert fan_operating_point(table, system_curve(k)).flow_rate == pytest.approx(exact, rel=1e-3)
    linear = fan_operating_point([(0.0, 40.0), (0.02, 0.0)], system_curve(1000.0, 1.0))
    assert linear.flow_rate == pytest.approx(40.0 / 3000.0, rel=1e-10) and not linear.flags


def test_simons_fan_against_heat_sinks():
    """The search lands on the plotted operating points.

    The fan curve is drawn through those same points, so this checks the search, not the pressure-drop formula again.
    """
    curve = [(0.0, 14.5), (1.4 * CFM, 13.0), (2.3 * CFM, 10.4), (3.7 * CFM, 8.0), (6.6 * CFM, 3.9), (8.6 * CFM, 1.9), (10 * CFM, 0.0)]
    for n, height, cfm in ((30, 0.05, 3.7), (30, 0.025, 2.3), (10, 0.025, 6.6), (10, 0.05, 8.6)):
        sink = simons(n, height)
        point = fan_operating_point(curve, lambda q, s=sink, m=n: heat_sink_pressure_drop(s, q * (m - 1) / m, SIMONS_AIR))
        assert point.flow_rate / CFM == pytest.approx(cfm, rel=0.05)


def test_stall_and_no_crossing():
    dip = [(0.0, 60.0), (0.002, 35.0), (0.004, 45.0), (0.006, 40.0), (0.01, 0.0)]
    r = fan_operating_point(dip, lambda q: 36.0 + 1000 * q)
    assert r.flow_rate > 0.004 and any("more than once" in f for f in r.flags)
    with pytest.raises(InputError, match="do not cross"):
        fan_operating_point([(0.0, 10.0), (0.01, 5.0)], system_curve(1.0))
    with pytest.raises(InputError):
        fan_operating_point(lambda q: 1.0, lambda q: q)


# ------------------------------------------------------------------ what the estimator gave before bypass, spreading and the blend
def plain_sink(**changed):
    """15 fins of 1.5 mm on a base of 100 x 100 mm, 30 mm high: the heat sink of the command tests."""
    sizes = dict(base_width=0.1, length=0.1, fin_height=0.03, fin_thickness=0.0015, fin_count=15, base_thickness=0.005, conductivity=209.0)
    return PlateFinHeatSink(**{**sizes, **changed})


#: The answers of commit a660855, before a duct, a heat source or the friction blend existed, with every digit.
#: A case with none of the new inputs has to give them again, number for number.
BEFORE = {
    "still air, power": ({"power": 10.0}, "natural", {
        "resistance": 2.789805041546892, "film_coefficient": 3.6115416113830294, "fin_efficiency": 0.9928007667251595,
        "base_temperature": 321.048050415469, "power": 10.0, "optimum_spacing": 0.006933583873685771},
        {"perfect_fins": 2.7712930179611286, "exact_convective_tip": 2.789804774652141, "bare_base": 27.691399079132815}),
    "still air, base temperature, radiation": (
        {"base_temperature": 343.15, "emissivity": 0.9, "surroundings_temperature": 308.15}, "natural", {
            "resistance": 1.70951037092822, "film_coefficient": 4.979273849410575, "fin_efficiency": 0.9882600504672043,
            "base_temperature": 343.15, "power": 29.24814078363929, "radiation_coefficient": 0.9426873923754439,
            "optimum_spacing": 0.006241042776294361},
        {"perfect_fins": 1.6910221061108524, "exact_convective_tip": 1.709510105457204, "bare_base": 16.888689960630053}),
    "approach velocity, power": ({"power": 50.0, "approach_velocity": 2.0, "air_temperature": 298.15}, "forced, laminar", {
        "resistance": 0.43108479338225236, "film_coefficient": 24.366992999959706, "fin_efficiency": 0.9537226982142979,
        "base_temperature": 319.7042396691126, "power": 50.0, "channel_velocity": 2.5806451612903225, "flow_rate": 0.006,
        "reynolds": 1459.045900713787, "pressure_drop": 6.221454581181388, "air_temperature_rise": 7.013064442456901},
        {"perfect_fins": 0.4127835651138132, "exact_convective_tip": 0.43108453895538146, "bare_base": 4.1063045506596625,
         "air_capacity": 0.14509788402958182}),
    "channel velocity, base temperature": ({"base_temperature": 333.15, "channel_velocity": 4.0}, "forced, laminar", {
        "resistance": 0.36004371130575663, "film_coefficient": 29.463672109910416, "fin_efficiency": 0.9446847150156449,
        "base_temperature": 333.15, "power": 111.09762160525882, "channel_velocity": 4.0, "flow_rate": 0.009300000000000001,
        "reynolds": 2208.0314225128195, "pressure_drop": 12.227108897258447, "air_temperature_rise": 9.892056727513966},
        {"perfect_fins": 0.3417933520399226, "exact_convective_tip": 0.3600434598324536, "bare_base": 3.3964024199207565,
         "air_capacity": 0.09483087360032451}),
    "flow rate alone": ({"flow_rate": 0.02}, "forced, turbulent", {
        "resistance": 0.21211217312312738, "film_coefficient": 58.72159924600609, "fin_efficiency": 0.8965571535285952,
        "channel_velocity": 8.602150537634408, "flow_rate": 0.02, "reynolds": 5336.195131134339, "pressure_drop": 32.61939425475836},
        {"perfect_fins": 0.19422710441837726, "exact_convective_tip": 0.21211193877519724, "bare_base": 1.7261287661739395,
         "air_capacity": 0.04140328399322152}),
    "thin warm air": ({"power": 50.0, "flow_rate": 0.01, "air_temperature": 313.15, "pressure": 80e3}, "forced, laminar", {
        "resistance": 0.38383373962574363, "film_coefficient": 27.53517539427634, "fin_efficiency": 0.9480800763505138,
        "base_temperature": 332.3416869812922, "power": 50.0, "channel_velocity": 4.301075268817204, "flow_rate": 0.01,
        "reynolds": 1777.6281773336727, "pressure_drop": 11.916956272179977, "air_temperature_rise": 5.585079118015112},
        {"perfect_fins": 0.3655641731426023, "exact_convective_tip": 0.3838334870397391, "bare_base": 3.6341106309475544,
         "air_capacity": 0.11495694576980452}),
    # between laminar and turbulent the pressure drop is the one number that was meant to change: 12.661548758829701 Pa before
    "between laminar and turbulent": ({"power": 50.0, "flow_rate": 0.012}, "forced, transition", {
        "resistance": 0.33864166311044, "film_coefficient": 35.56106431336956, "fin_efficiency": 0.9341404595906304,
        "base_temperature": 310.08208315552196, "power": 50.0, "channel_velocity": 5.161290322580645, "flow_rate": 0.012,
        "reynolds": 3044.213687233145, "air_temperature_rise": 3.4502736661017934},
        {"perfect_fins": 0.3205419668069538, "exact_convective_tip": 0.3386414162726041, "bare_base": 2.8500603794476156,
         "air_capacity": 0.07090943030532182}),
}
#: Before and now are the same arithmetic. Measured: 0 for every number of every case.
UNCHANGED = 1e-12
NUMBERS = ("resistance", "film_coefficient", "fin_efficiency", "base_temperature", "power", "radiation_coefficient", "channel_velocity",
           "flow_rate", "reynolds", "pressure_drop", "air_temperature_rise", "optimum_spacing")


@pytest.mark.parametrize("case", list(BEFORE))
def test_a_case_without_the_new_inputs_gives_the_numbers_of_before(case):
    asked, regime, numbers, limits = BEFORE[case]
    r = heat_sink_estimate(plain_sink(), **asked)
    assert r.regime == regime and r.flags == ()
    for name in NUMBERS:
        if name == "pressure_drop" and regime == "forced, transition":
            continue  # see test_the_pressure_drop_of_before_outside_the_blend
        before = numbers.get(name, 0.0 if name == "radiation_coefficient" else None)
        assert getattr(r, name) == (before if before is None else pytest.approx(before, rel=UNCHANGED)), name
    assert r.limits == pytest.approx(limits, rel=UNCHANGED) and set(r.limits) == set(limits)
    assert r.spacing == pytest.approx(0.0775 / 14, rel=UNCHANGED) and r.wetted_area == pytest.approx(0.1, rel=UNCHANGED)
    assert len(r.assumptions) == 3 and "The base is at one temperature (no spreading resistance from a small heat source)." in r.assumptions[1].text


# ------------------------------------------------------------------ from laminar to turbulent between the fins
#: Pressure drop [Pa] of commit a660855 by flow [m^3/s], air at 20 degC, for the 15-fin heat sink (Re 2300 at 0.00862, Re 4000 at 0.01499).
PRESSURE_BEFORE = {1e-4: 0.036281101576642744, 1e-3: 0.4987880011607112, 5e-3: 4.753250216041987, 0.008: 9.807306573281801,
                   0.0085: 10.786535017353046, 0.015: 19.309052608557078, 0.02: 32.61939425475836, 0.05: 177.75087940464527}
#: The same between Re 2300 and 4000, where the friction stepped down to Petukhov's value at Re 3000: (before, with the blend).
PRESSURE_IN_THE_BLEND = {0.009: (7.3494211280431045, 11.437271079032337), 0.011: (10.978764894977973, 13.767467856151942),
                         0.013: (14.900929947346675, 16.38923223149734), 0.0148: (18.84441518715254, 18.998110465791243)}


def test_the_pressure_drop_of_before_outside_the_blend():
    sink, entering = plain_sink(), air(293.15, 101325.0)
    for flow, before in PRESSURE_BEFORE.items():
        assert heat_sink_pressure_drop(sink, flow, entering) == pytest.approx(before, rel=UNCHANGED), flow  # measured: 0
    for flow, (before, blended) in PRESSURE_IN_THE_BLEND.items():
        now = heat_sink_pressure_drop(sink, flow, entering)
        assert now == pytest.approx(blended, rel=1e-9) and now > before, flow  # up by 55.6 %, 25.4 %, 10.0 % and 0.8 %
    in_between = heat_sink_estimate(sink, power=50.0, flow_rate=0.012)
    assert in_between.pressure_drop == pytest.approx(15.3533, rel=1e-4) and in_between.pressure_drop > 12.661548758829701  # warmer air than above


def channel(sink):
    """Hydraulic diameter over length, and the aspect ratio, of one channel between two fins."""
    b, H = sink.spacing, sink.fin_height
    return 2.0 * b * H / (b + H) / sink.length, min(b, H) / max(b, H)


def test_friction_is_each_formula_outside_the_blend_and_has_no_step():
    slender, aspect = channel(plain_sink())  # D_h / L = 0.0935
    for Re in (10.0, 500.0, 2299.0, 2300.0):
        assert fin_channel_friction(Re, slender, aspect) == corr.channel_apparent_friction(Re, slender, aspect)
    for Re in (4000.0, 4001.0, 1e4, 1e5):
        assert fin_channel_friction(Re, slender, aspect) == corr.petukhov_friction(Re) / 4.0
    # the blend is a straight line in f Re^2: halfway in Re it is the mean of the two ends
    laminar, turbulent = corr.channel_apparent_friction(2300.0, slender, aspect) * 2300.0**2, corr.petukhov_friction(4000.0) / 4.0 * 4000.0**2
    assert fin_channel_friction(3150.0, slender, aspect) * 3150.0**2 == pytest.approx(0.5 * (laminar + turbulent), rel=1e-12)  # measured: 0
    assert fin_channel_friction(2725.0, slender, aspect) * 2725.0**2 == pytest.approx(0.75 * laminar + 0.25 * turbulent, rel=1e-12)
    # no step at either end. One part in 1e9 of Re to each side moves f by 2.1e-9 at Re 2300 and 1.7e-9 at Re 4000 (measured),
    # which is its slope; before, the step at Re 2300 was -51.5 % in f here.
    for Re in (2300.0, 4000.0):
        below, above = fin_channel_friction(Re * (1 - 1e-9), slender, aspect), fin_channel_friction(Re * (1 + 1e-9), slender, aspect)
        assert abs(above / below - 1.0) < 2e-8, Re


SWEEP = np.geomspace(50.0, 2e4, 12001)  # Reynolds numbers, each 0.05 % above the last


def slopes(sink):
    """d ln(pressure drop) / d ln(flow) between neighbouring flows of the sweep."""
    slender, _ = channel(sink)
    flows = SWEEP * SIMONS_AIR.nu / (slender * sink.length) * sink.flow_area
    drops = np.array([heat_sink_pressure_drop(sink, flow, SIMONS_AIR) for flow in flows])
    return np.diff(np.log(drops)) / np.diff(np.log(flows))


@pytest.mark.parametrize("sink, lowest", [(plain_sink(), 0.83), (simons(10, 0.025), 0.31)])
def test_the_pressure_drop_rises_without_a_step_from_laminar_to_turbulent(sink, lowest):
    """With the flow, the pressure drop grows as flow to a power between 1 (slow, developed) and 2 (fast). A step would
    show as a huge power between two neighbouring flows: before the blend it was about -990 at Re 2300 for the first heat
    sink (a drop of 38.9 % within 0.05 % of flow)."""
    power = slopes(sink)
    assert power.max() < 2.0  # measured: 1.88 and 1.85, at the fast end
    assert power.min() == pytest.approx(lowest, abs=0.01)  # at Re 2300, where the blend starts; the second sink is 6.0 D_h long
    assert power.min() > 0.0  # it rises everywhere


def test_the_pressure_drop_of_very_short_fins_falls_a_little_across_the_blend_and_says_so():
    """Fins 1.46 hydraulic diameters long: the turbulent formula at Re 4000 gives less friction than the laminar one at
    Re 2300, so no blend between them can rise. It is in the description of ``fin_channel_friction``; still no step."""
    short = short_sink()
    power = slopes(short)
    assert power.min() == pytest.approx(-0.243, abs=0.01) and power.max() < 2.0  # measured: -0.2427 at Re 2300, 1.90
    assert "falls across the range" in fin_channel_friction.__doc__


def short_sink():
    """Six fins of 0.5 mm on 50 mm, 25 mm high and 20 mm long: 1.46 hydraulic diameters."""
    return PlateFinHeatSink(base_width=0.05, length=0.02, fin_height=0.025, fin_thickness=5e-4, fin_count=6, conductivity=200.0)


def at_reynolds(sink, Re, entering):
    """The flow [m^3/s] between the fins that has this Reynolds number on their hydraulic diameter."""
    slender, _ = channel(sink)
    return Re * entering.nu / (slender * sink.length) * sink.flow_area


def test_an_estimate_where_the_friction_of_short_fins_falls_says_so():
    """The answer itself has to say what the description of ``fin_channel_friction`` says: between Re 2300 and 4000 the
    pressure drop of fins shorter than about 6 hydraulic diameters is not reliable. Measured for the short heat sink with
    air at 20 degC: 1.5963 Pa at Re 2300 and 1.4421 Pa at Re 4000, 9.7 % less pressure for 74 % more air."""
    short, entering = short_sink(), air(293.15, 101325.0)
    ends = [heat_sink_pressure_drop(short, at_reynolds(short, Re, entering), entering) for Re in (2300, 4000)]
    assert ends == pytest.approx([1.5963, 1.4421], rel=1e-4)
    drop = {Re: heat_sink_estimate(short, flow_rate=at_reynolds(short, Re, entering), fluid=entering) for Re in (2000, 2299, 2301, 2700, 3100, 3500, 3999, 4001, 4500)}
    for Re, found in drop.items():
        said = [flag for flag in found.flags if "not reliable" in flag]
        assert len(said) == (1 if 2300 < Re < 4000 else 0), Re  # each formula alone, at and beyond the ends, is as it was
        if said:
            assert said[0].startswith(f"the flow is between laminar and turbulent (Re {Re}) and the fins are only 1.5 hydraulic diameters long")
            assert "the loss to friction falls as the flow rises, and the pressure drop is not reliable here" in said[0]
    assert drop[2700].flags == (drop[2700].flags[0],) and "not reliable" in drop[2700].flags[0]  # the only caution there
    # fins 3.8 hydraulic diameters long: the pressure drop still rises with the flow (by 38.5 % from Re 2300 to 4000, measured),
    # but the friction part of it falls, so the same is said
    stub = PlateFinHeatSink(base_width=0.06, length=0.04, fin_height=0.03, fin_thickness=1e-3, fin_count=9, base_thickness=0.004, conductivity=200.0)
    rising = [heat_sink_pressure_drop(stub, at_reynolds(stub, Re, entering), entering) for Re in (2300, 4000)]
    assert rising[1] / rising[0] - 1.0 == pytest.approx(0.385, abs=0.005)
    assert "only 3.8 hydraulic diameters long" in heat_sink_estimate(stub, flow_rate=at_reynolds(stub, 3000, entering), fluid=entering).flags[0]
    # fins long enough for the two formulas to be in order say nothing: 6.0 and 10.7 hydraulic diameters
    for sink in (simons(10, 0.025), plain_sink()):
        assert heat_sink_estimate(sink, flow_rate=at_reynolds(sink, 3000, entering), fluid=entering).flags == ()
    # with air around the fins it is the Reynolds number of the air between them that counts
    ducted = heat_sink_estimate(short, flow_rate=0.007, fluid=entering, duct_width=0.07, duct_height=0.03)  # Re 5402 if all of it passed between the fins
    assert ducted.reynolds == pytest.approx(2998, rel=1e-3) and ducted.bypass_fraction == pytest.approx(0.445, rel=1e-3)
    assert [flag[:52] for flag in ducted.flags if "not reliable" in flag] == ["the flow is between laminar and turbulent (Re 2998) "]


def test_a_fan_that_meets_falling_fins_more_than_once_is_not_blamed_for_a_stall():
    """A fan curve that only falls, with a flat stretch (1.56 Pa at 0.0029 m^3/s, 1.47 Pa at 0.0053 m^3/s), against the short
    heat sink, whose pressure drop falls from 1.5963 Pa at 0.002980 m^3/s (Re 2300) to 1.4421 Pa at 0.005183 m^3/s (Re 4000):
    they cross three times. Before, the only caution was the one for a fan that stalls."""
    short, entering = short_sink(), air(293.15, 101325.0)
    flat = [(0.0, 4.0), (0.0029, 1.56), (0.0053, 1.47), (0.0064, 0.0)]
    point = fan_operating_point(flat, lambda flow: heat_sink_pressure_drop(short, flow, entering))
    assert point.flow_rate == pytest.approx(0.005246, rel=1e-3) and len(point.flags) == 2 and "more than once" in point.flags[0]
    assert point.flags[1] == ("between the crossings the system loses less pressure as the flow rises (0.002982 to 0.005181 m^3/s): "
                              "the curves can cross more than once because of that, without a stall of the fan")
    # the flows named are those of the search grid (steps of 0.0000032 m^3/s) next to Re 2300 and Re 4000
    assert at_reynolds(short, 2300, entering) == pytest.approx(0.002982, abs=3.2e-6) and at_reynolds(short, 4000, entering) == pytest.approx(0.005181, abs=3.2e-6)
    # the estimate at that flow is at Re 4049 with air as it enters, past the range. With 5 W on it the air between the fins is
    # warmer and at Re 3830 (measured), and the estimate then says that its pressure drop is not reliable
    assert heat_sink_estimate(short, flow_rate=point.flow_rate, fluid=entering).reynolds == pytest.approx(4049, rel=1e-3)
    warm = heat_sink_estimate(short, power=5.0, flow_rate=point.flow_rate)
    assert warm.reynolds == pytest.approx(3830, rel=2e-3) and any("not reliable" in flag for flag in warm.flags)
    # a fan that does dip, on a system that rises, is told what it was told before: one caution
    dip = [(0.0, 60.0), (0.002, 35.0), (0.004, 45.0), (0.006, 40.0), (0.01, 0.0)]
    assert fan_operating_point(dip, lambda flow: 36.0 + 1000 * flow).flags == ("the curves cross more than once: the fan can settle at a lower flow (stall)",)
    # and so is the same fan on fins whose pressure drop rises all the way
    sink = plain_sink()
    on_fins = fan_operating_point([(0.0, 60.0), (0.004, 1.0), (0.008, 30.0), (0.012, 25.0), (0.02, 0.0)], lambda flow: heat_sink_pressure_drop(sink, flow, entering))
    assert on_fins.flags == ("the curves cross more than once: the fan can settle at a lower flow (stall)",)


STALL = "the curves cross more than once: the fan can settle at a lower flow (stall)"
#: What ``fan_operating_point`` says of a point that it finds where the system curve falls.
FALLS_HERE = ("the system loses less pressure as the flow rises at this point: a real resistance loses more at a higher flow, "
              "so the system curve is not reliable here, and neither is the point found on it")


def test_a_fan_that_meets_falling_fins_once_is_told_that_the_point_is_not_reliable():
    """A straight fan line meets the short heat sink once, between Re 2300 and 4000, where its pressure drop falls from
    1.5963 to 1.4421 Pa. Before, such a point came without a word: a falling system was only looked for where the curves
    cross more than once. Measured: the line from 10 Pa to 0.00375 m^3/s meets the fins at 0.0031598 m^3/s and 1.5739 Pa
    (Re 2439), the line from 4 Pa to 0.0065 m^3/s at 0.0040853 m^3/s and 1.4859 Pa (Re 3153)."""
    short, entering = short_sink(), air(293.15, 101325.0)

    def fins(flow):
        return heat_sink_pressure_drop(short, flow, entering)

    for line, flow, pressure in (([(0.0, 10.0), (0.00375, 0.0)], 0.0031598, 1.5739), ([(0.0, 4.0), (0.0065, 0.0)], 0.0040853, 1.4859)):
        point = fan_operating_point(line, fins)
        assert point.flow_rate == pytest.approx(flow, rel=1e-4) and point.pressure == pytest.approx(pressure, rel=1e-4)
        assert point.flags == (FALLS_HERE,)
        assert fins(1.001 * point.flow_rate) < point.pressure < fins(0.999 * point.flow_rate)  # less pressure for more air
    # A line through the pressure drop of the fins at a chosen Reynolds number: 5 times that pressure at no flow, none at 1.25
    # times that flow. One step of the search is then 1.4 in Re at Re 2300 and 2.5 at Re 4000 (measured), and a point one in Re
    # inside either end of the falling stretch is told, one outside it is not.
    said = {}
    for Re in (1500, 2299, 2301, 3000, 3999, 4001, 6000):
        flow = at_reynolds(short, Re, entering)
        point = fan_operating_point([(0.0, 5.0 * fins(flow)), (1.25 * flow, 0.0)], fins)
        assert point.flow_rate == pytest.approx(flow, rel=1e-11)  # the search stops within 1e-12 of the flow; measured: at most 2.2e-16
        said[Re] = point.flags
    assert said == {Re: ((FALLS_HERE,) if 2300 < Re < 4000 else ()) for Re in said}
    # the fins of the other tests lose more pressure at every higher flow: nothing is said at Re 3000 (14.07 Pa at 0.011244 m^3/s, measured)
    sink = plain_sink()
    flow = at_reynolds(sink, 3000, entering)
    rising = fan_operating_point([(0.0, 5.0 * heat_sink_pressure_drop(sink, flow, entering)), (1.25 * flow, 0.0)], lambda q: heat_sink_pressure_drop(sink, q, entering))
    assert rising.flow_rate == pytest.approx(flow, rel=1e-11) and rising.flags == ()


def test_a_fan_that_meets_falling_fins_three_times_and_settles_where_they_fall_is_told_all_of_it():
    """The cautions do not stand in for each other. This fan falls steeply, runs flat and falls again, all between Re 2300
    and 4000 of the short heat sink: it meets the fins at 0.0029385 (Re 2268, stable), 0.0039591 (Re 3055, not stable) and
    0.0046941 m^3/s (Re 3623, stable), as measured on 200001 points. The highest stable crossing is returned, and it lies
    where the pressure drop of the fins falls."""
    short, entering = short_sink(), air(293.15, 101325.0)
    fan = [(0.0, 4.0), (0.0034, 1.50), (0.0044, 1.49), (0.0049, 1.40), (0.0058, 0.0)]
    point = fan_operating_point(fan, lambda flow: heat_sink_pressure_drop(short, flow, entering))
    assert point.flow_rate == pytest.approx(0.0046941, rel=1e-4) and point.pressure == pytest.approx(1.4535, rel=1e-4)
    assert point.flags == (STALL, "between the crossings the system loses less pressure as the flow rises (0.002981 to 0.004695 m^3/s): "
                                  "the curves can cross more than once because of that, without a stall of the fan", FALLS_HERE)


def test_a_system_that_falls_only_outside_the_crossings_is_not_given_as_their_cause():
    """'Between the crossings' is what the second caution of a fan that crosses more than once looks at. A fan with a stall
    dip crosses each of these two systems three times, where both rise; one system falls before the first crossing and
    one after the last. Looked for over the whole curve, the fall would be given as the cause of the crossings."""
    dip = [(0.0, 60.0), (0.002, 35.0), (0.004, 45.0), (0.006, 40.0), (0.01, 0.0)]
    # falls from 0.0005 to 0.001 m^3/s; the curves cross at 0.00186, 0.00264 and 0.00609 m^3/s (measured on the search grid)
    before = [(0.0, 0.0), (0.0005, 20.0), (0.001, 15.0), (0.002, 36.5), (0.006, 39.5), (0.012, 80.0)]
    # falls from 0.008 to 0.009 m^3/s; the curves cross at 0.00166, 0.00259 and 0.00608 m^3/s
    after = [(0.0, 30.0), (0.002, 36.5), (0.006, 39.5), (0.008, 60.0), (0.009, 50.0), (0.012, 80.0)]
    for system, flow, pressure in ((before, 0.006094, 39.631), (after, 0.006077, 39.700)):
        point = fan_operating_point(dip, system)
        assert point.flow_rate == pytest.approx(flow, rel=1e-3) and point.pressure == pytest.approx(pressure, rel=1e-4)
        assert point.flags == (STALL,)


def test_a_fan_settles_at_a_flow_that_moves_smoothly_through_the_change():
    """Straight fan lines from p0 at no flow to nothing at 0.03 m^3/s, p0 from 10 to 60 Pa in steps of 0.1 Pa: the flow at
    which each meets the fins goes from Re 1830 to Re 4637. Before the blend the system curve fell by a third at Re 2300,
    so the fan met it three times there and the answer jumped."""
    sink, entering = plain_sink(), air(293.15, 101325.0)
    flows = []
    for shut_off in np.linspace(10.0, 60.0, 501):
        point = fan_operating_point([(0.0, shut_off), (0.03, 0.0)], lambda flow: heat_sink_pressure_drop(sink, flow, entering))
        assert not point.flags, (shut_off, point.flags)  # one crossing, every time
        flows.append(point.flow_rate)
    step = np.diff(flows) / np.array(flows[1:])
    assert flows[0] == pytest.approx(0.006858, rel=1e-3) and flows[-1] == pytest.approx(0.017380, rel=1e-3)
    assert 0.0 < step.min() and step.max() < 0.02  # measured: 0.05 % to 0.54 % per step, the largest at the slow end


# ------------------------------------------------------------------ a heat source smaller than the base
def block_with_a_heated_patch(size, divisions, conductivity, film, patch, offset=(0.0, 0.0)):
    """Spreading resistance [K/W] of a block by finite elements: 1 W enters evenly over ``patch`` on the face z = 0, a film
    cools the whole face z = t, the edges are insulated. The mean temperature of the patch, less the resistance the block
    has when the heat enters over the whole face. The patch has to end on lines of the mesh."""
    W, L, t = size
    mesh = box_mesh(size, divisions)
    middle = mesh.nodes[mesh.tris[:, :3]].mean(axis=1)
    heated = ((mesh.tri_face == 5) & (np.abs(middle[:, 0] - 0.5 * W - offset[0]) < 0.5 * patch[0])
              & (np.abs(middle[:, 1] - 0.5 * L - offset[1]) < 0.5 * patch[1]))
    face = mesh.tri_face.copy()
    face[heated] = 7  # the patch as a face of its own; 5 is z = 0 and 6 is z = t
    marked = Mesh(nodes=mesh.nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=face, tri_tet=mesh.tri_tet,
                  tri_local=mesh.tri_local)
    assert thermal.surface_area(marked, [7]) == pytest.approx(patch[0] * patch[1], rel=1e-12)
    solid = Material(name="block", youngs_modulus=1e9, poisson_ratio=0.3, density=2700.0, conductivity=conductivity, specific_heat=900.0)
    cooled, _ = thermal.convection_terms(marked, [6], film, 0.0)  # the air is at 0
    heat = thermal.heat_flow_vector(marked, [7], 1.0)  # (1 W / area) times the integral of each shape function over the patch
    temperature = spla.spsolve((thermal.assemble_conductivity(marked, {1: solid}) + cooled).tocsc(), heat)
    assert float(np.ones(mesh.n_nodes) @ (cooled @ temperature)) == pytest.approx(1.0, rel=1e-9)  # the film carries the watt away
    return float(heat @ temperature) - (t / (conductivity * W * L) + 1.0 / (film * W * L))


@pytest.mark.parametrize("patch, offset, coarse, fine, extrapolated", [
    ((0.02, 0.01), (0.0, 0.0), -0.0212, -0.0052, 8.7e-5),  # in the middle: series 0.119625 K/W
    ((0.02, 0.01), (0.015, -0.01), -0.0123, -0.0030, 4.2e-5),  # towards a corner: series 0.205793 K/W
    ((0.06, 0.01), (0.0, 0.005), -0.0149, -0.0037, 6.1e-5),  # a strip across the whole width, off the middle: series 0.037758 K/W
])
def test_spreading_series_against_a_block_solved_by_finite_elements(patch, offset, coarse, fine, extrapolated):
    """A 60 x 40 x 8 mm block of 200 W/(m K) with a film of 800 W/(m^2 K), solved by the repository's own heat conduction
    on 12 x 8 x 2 cubes of six 10-node tetrahedra (2125 nodes) and on 24 x 16 x 4 (14553 nodes). The finite elements come
    from below and their distance to the series falls to a quarter with each halving (measured on 48 x 32 x 8 too:
    -0.13 %, -0.07 %, -0.09 %), so the two meshes are also extrapolated."""
    size, conductivity, film = (0.06, 0.04, 0.008), 200.0, 800.0
    series = spreading_resistance(*size, conductivity, film, *patch, offset)
    first = block_with_a_heated_patch(size, (12, 8, 2), conductivity, film, patch, offset)
    second = block_with_a_heated_patch(size, (24, 16, 4), conductivity, film, patch, offset)
    assert first / series - 1.0 == pytest.approx(coarse, abs=2e-4) and second / series - 1.0 == pytest.approx(fine, abs=1e-4)
    assert first < second < series
    limit = second + (second - first) / 3.0
    assert limit == pytest.approx(series, rel=6e-4)  # measured: 8.7e-5, 4.2e-5 and 6.1e-5 above the series
    assert limit / series - 1.0 == pytest.approx(extrapolated, abs=2e-5)


def test_spreading_series_is_the_printed_one_for_a_source_in_the_middle():
    """Yovanovich, Muzychka & Culham (1999) as eq. 4.64 of Hossain's thesis (University of Waterloo, 2006) prints it, typed
    here from the print: a base 2c x 2d with a source 2a x 2b in its middle,

        R = 1/(2 a^2 c d k) sum sin^2(a dm) phi(dm) / dm^3 + 1/(2 b^2 c d k) sum sin^2(b ln) phi(ln) / ln^3
            + 1/(a^2 b^2 c d k) sum sum sin^2(a dm) sin^2(b ln) phi(bmn) / (dm^2 ln^2 bmn),
        dm = m pi / c, ln = n pi / d, bmn = sqrt(dm^2 + ln^2), phi(z) = (r e^(2 z t) + 1) / (r e^(2 z t) - 1), r = (z + h/k) / (z - h/k).

    The library's waves m pi / (2c) with odd m have no mean over a source in the middle, so its 200 waves are the first 100 here."""
    a, b, c, d, t, k, h = 0.015, 0.010, 0.05, 0.05, 0.005, 209.0, 250.0
    dm, ln = np.arange(1, 101) * math.pi / c, np.arange(1, 101) * math.pi / d

    def phi(z):
        r = (z + h / k) / (z - h / k)
        return (r * np.exp(2.0 * z * t) + 1.0) / (r * np.exp(2.0 * z * t) - 1.0)

    bmn = np.hypot(dm[:, None], ln[None, :])
    printed = (float((np.sin(a * dm) ** 2 * phi(dm) / dm**3).sum()) / (2.0 * a * a * c * d * k)
               + float((np.sin(b * ln) ** 2 * phi(ln) / ln**3).sum()) / (2.0 * b * b * c * d * k)
               + float((np.outer(np.sin(a * dm) ** 2 / dm**2, np.sin(b * ln) ** 2 / ln**2) * phi(bmn) / bmn).sum()) / (a * a * b * b * c * d * k))
    assert spreading_resistance(2 * c, 2 * d, t, k, h, 2 * a, 2 * b) == pytest.approx(printed, rel=1e-12)  # measured: no difference; 0.145109 K/W


def test_no_spreading_when_the_source_covers_the_block():
    assert spreading_resistance(0.06, 0.04, 0.008, 200.0, 800.0, 0.06, 0.04) == 0.0
    by_elements = block_with_a_heated_patch((0.06, 0.04, 0.008), (12, 8, 2), 200.0, 800.0, (0.06, 0.04))
    assert abs(by_elements) < 1e-13  # measured: -7e-15 K/W, against 0.0625 K/W for the block itself


def test_spreading_series_against_a_strip_on_a_thin_plate_worked_by_hand():
    """A strip of length l across the whole width of a thin plate: the plate is a fin along its length x, with
    k t T'' = h T - q under the strip (|x| < a = l/2) and k t T'' = h T beside it, and no heat through the ends |x| = c.
    T = q/h + A cosh(m x) under the strip and B cosh(m (c - x)) beside it, m^2 = h / (k t); equal value and slope at x = a
    give A = -(q/h) sinh(m (c - a)) / sinh(m c), so the mean under the strip is (q/h) [1 - sinh(m (c - a)) sinh(m a) / (m a sinh(m c))].
    The thin plate has no resistance through its thickness; the series comes to it as the plate gets thinner."""
    W, L, k, h, l = 0.1, 0.1, 209.0, 50.0, 0.02
    off = {}
    for t in (0.0005, 0.001, 0.002):
        m, a, c = math.sqrt(h / (k * t)), 0.5 * l, 0.5 * L
        mean = (1.0 - math.sinh(m * (c - a)) * math.sinh(m * a) / (m * a * math.sinh(m * c))) / h
        off[t] = spreading_resistance(W, L, t, k, h, W, l) / (mean / (l * W) - 1.0 / (h * L * W)) - 1.0
    assert off[0.0005] == pytest.approx(7.3e-4, abs=1e-4) and off[0.001] == pytest.approx(2.7e-3, abs=2e-4) and off[0.002] == pytest.approx(1.0e-2, abs=5e-4)
    assert 0.0 < off[0.0005] < 5e-3  # measured: 7.3e-4 at 0.5 mm (0.4623 K/W), falling as the thickness squared


def test_spreading_in_a_plate_without_thickness_is_the_film_over_the_source_alone():
    """Nothing spreads in a plate of no thickness: the heat leaves through the film right over the source, 1 / (h A_s), in
    place of 1 / (h A). Wherever the source lies. Without thickness the series falls off only as one over the number of
    waves (with thickness: squared), so it is short by 0.90 % and 0.41 % here."""
    W, L, h = 0.1, 0.1, 250.0
    for (w, l, offset), short in (((0.03, 0.02, (0.0, 0.0)), -0.0090), ((0.03, 0.02, (0.02, -0.03)), -0.0090), ((0.05, 0.1, (0.0, 0.0)), -0.0041)):
        by_hand = (1.0 / (w * l) - 1.0 / (W * L)) / h
        assert spreading_resistance(W, L, 0.0, 209.0, h, w, l, offset) / by_hand - 1.0 == pytest.approx(short, abs=2e-4)


def test_spreading_grows_as_the_source_shrinks_or_moves_to_the_edge_and_the_series_is_summed_far_enough():
    plate = (0.1, 0.1, 0.005, 209.0, 250.0)
    by_size = [spreading_resistance(*plate, side, side) for side in (0.1, 0.09, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005)]
    assert by_size[0] == 0.0 and all(a < b for a, b in zip(by_size, by_size[1:], strict=False))
    assert by_size[2] == pytest.approx(0.048134, rel=1e-4) and by_size[4] == pytest.approx(0.32932, rel=1e-4)
    # Against eight thousand waves each way, summed here in the plain way. The library sums 400 waves for a source of a tenth
    # of the base and 2000, its most, for the smallest it takes. Measured: short by 5.8e-5 and by 1.21e-3. (The long sum is
    # short itself: from 2000 to 4000 to 8000 waves it grew by 9.7e-4 and 2.5e-4 for the smallest source, so about 8e-5.)
    def long_sum(side, waves=8000):
        z = np.arange(1, waves + 1) * math.pi / 0.1
        mean2 = (2.0 * np.cos(z * 0.05) * np.sin(0.5 * z * side) / (z * side)) ** 2

        def weight(z):
            tanh = np.tanh(z * 0.005)
            return (z + 250.0 / 209.0 * tanh) / (z * tanh + 250.0 / 209.0) / z

        both = sum(4.0 * mean2[i] * float((mean2 * weight(np.hypot(z[i], z))).sum()) for i in range(waves))
        return (2.0 * 2.0 * float((mean2 * weight(z)).sum()) + both) / (209.0 * 0.1 * 0.1)

    for side, short, within in ((0.01, -5.8e-5, 1e-5), (0.0005, -1.21e-3, 1e-4)):
        assert spreading_resistance(*plate, side, side) / long_sum(side) - 1.0 == pytest.approx(short, abs=within)
    middle, off_centre = spreading_resistance(*plate, 0.03, 0.02), spreading_resistance(*plate, 0.03, 0.02, (0.03, -0.035))
    assert off_centre > 2.0 * middle  # measured: 0.3671 against 0.1458 K/W
    assert spreading_resistance(*plate, 0.03, 0.02, (-0.03, 0.035)) == pytest.approx(off_centre, rel=1e-12)  # the mirror image
    with pytest.raises(InputError, match="reaches beyond the base"):
        spreading_resistance(*plate, 0.03, 0.02, (0.04, 0.0))
    with pytest.raises(NotSupportedError, match="under 1/200 of the side of the base") as tiny:
        spreading_resistance(*plate, 0.9 * SMALLEST_SOURCE_RATIO * 0.1, 0.02)
    assert tiny.value.code == "tiny_heat_source_not_supported" and "conduction study" in tiny.value.hint


@pytest.mark.parametrize("moving", [{"flow_rate": 0.006}, {}])
def test_a_small_heat_source_adds_the_spreading_of_the_base_plate_and_leaves_the_fins_alone(moving):
    """50 W into the 15-fin heat sink through 30 x 20 mm of its 100 x 100 mm base, with a fan and in still air."""
    sink, source = plain_sink(), {"source_width": 0.03, "source_length": 0.02}
    whole = heat_sink_estimate(sink, power=50.0, **moving)
    small = heat_sink_estimate(sink, power=50.0, **source, **moving)
    assert whole.spreading_resistance == 0.0 and small.spreading_resistance > 0.0
    # the fins and the air are an even film on the plate: the film that has the resistance of everything above the plate
    plate = 0.005 / (209.0 * 0.1 * 0.1)
    film = 1.0 / ((whole.resistance - plate) * 0.1 * 0.1)
    by_hand = spreading_resistance(0.1, 0.1, 0.005, 209.0, film, 0.03, 0.02)
    assert small.spreading_resistance == pytest.approx(by_hand, rel=1e-12)  # measured: 0; 0.14546 K/W with the fan, 0.14919 in still air
    assert small.spreading_resistance == pytest.approx(0.14546 if moving else 0.14919, rel=1e-4)
    assert small.resistance == pytest.approx(whole.resistance + by_hand, rel=1e-12)
    assert small.base_temperature == pytest.approx(whole.base_temperature + 50.0 * by_hand, rel=1e-12)  # the source is that much warmer
    for name in ("film_coefficient", "fin_efficiency", "pressure_drop", "reynolds", "flow_rate", "air_temperature_rise", "optimum_spacing"):
        assert getattr(small, name) == getattr(whole, name), name  # the fins see the base as it was
    assert small.limits["perfect_fins"] < small.resistance < small.limits["bare_base"]  # each bound with its own spreading
    assert small.limits["bare_base"] > whole.limits["bare_base"] and small.limits.get("air_capacity") == whole.limits.get("air_capacity")
    said = small.assumptions[1].text
    assert "over 30 x 20 mm, in the middle of the base" in said and "mean over the heat source" in said and "no spreading resistance" not in said
    # the temperature of the source in place of the power gives the power back
    back = heat_sink_estimate(sink, base_temperature=small.base_temperature, **source, **moving)
    # the search for the base temperature stops within 1e-10 K, which is 3e-12 of these rises; measured: 1.3e-15 and 4e-16
    assert back.power == pytest.approx(50.0, rel=3e-11) and back.resistance == pytest.approx(small.resistance, rel=3e-11)
    aside = heat_sink_estimate(sink, power=50.0, **source, source_offset=(0.03, -0.035), **moving)
    assert aside.spreading_resistance > 2.0 * small.spreading_resistance  # measured: 0.3707 and 0.4126 K/W
    assert "its middle 30 mm across the fins and -35 mm along them from the middle of the base" in aside.assumptions[1].text


def test_other_ways_of_giving_a_heat_source():
    sink = plain_sink()
    strip = heat_sink_estimate(sink, flow_rate=0.01, source_width=0.03)  # the length left out: along the whole base
    assert strip.spreading_resistance == pytest.approx(0.038758, rel=1e-4) and strip.base_temperature is None and "30 x 100 mm" in strip.assumptions[1].text
    covering = heat_sink_estimate(sink, flow_rate=0.01, source_width=0.1, source_length=0.1)
    assert covering.spreading_resistance == 0.0 and covering.resistance == heat_sink_estimate(sink, flow_rate=0.01).resistance
    cold = heat_sink_estimate(sink, base_temperature=280.0, flow_rate=0.01, source_width=0.03, source_length=0.02)  # a cold plate
    assert cold.power == pytest.approx(-24.820, rel=1e-4) and cold.power == pytest.approx((280.0 - 293.15) / cold.resistance, rel=1e-12)
    glowing = heat_sink_estimate(sink, base_temperature=343.15, emissivity=0.9, surroundings_temperature=308.15, source_width=0.03, source_length=0.02)
    assert glowing.power == pytest.approx(25.904, rel=1e-4) and glowing.spreading_resistance == pytest.approx(0.14929, rel=1e-4)
    refused = {
        "a heat source smaller than the base needs base_thickness": dict(sink=plain_sink(base_thickness=0.0), power=5.0, source_width=0.03),
        "the heat source is larger than the base": dict(sink=sink, power=5.0, source_width=0.2),
        "the heat source reaches beyond the base": dict(sink=sink, power=5.0, source_width=0.03, source_offset=(0.04, 0.0)),
        "source_offset is given without a heat source": dict(sink=sink, power=5.0, source_offset=(0.01, 0.0)),
    }
    for words, asked in refused.items():
        with pytest.raises(InputError, match=words) as wrong:
            heat_sink_estimate(asked.pop("sink"), **asked)
        assert type(wrong.value) is InputError and wrong.value.hint
    with pytest.raises(NotSupportedError) as tiny:
        heat_sink_estimate(sink, power=5.0, source_width=0.0004)
    assert tiny.value.code == "tiny_heat_source_not_supported"


def test_a_heat_source_off_the_middle_of_a_base_that_is_not_square_against_finite_elements():
    """Which side is which. A base 60 mm across the fins and 40 mm along them, 8 mm thick; 5 W enter over 20 mm (across) x
    10 mm (along), the middle of that 15 mm across and -10 mm along from the middle of the base. The fins and the air are
    the even film that has their resistance. The block of the tests above, with that film and the patch laid out by its
    coordinates (x across, y along), is solved by finite elements: the series has no part in it.

    Every other heat source of an estimate in these tests lies on a square base. On this one the series gives 4.8 % more
    with the sides of the source swapped and 10.0 % more with the two numbers of its place swapped, and with the sides of
    the base swapped the source no longer fits (measured)."""
    sink = PlateFinHeatSink(base_width=0.06, length=0.04, fin_height=0.025, fin_thickness=0.001, fin_count=9, base_thickness=0.008, conductivity=200.0)
    whole = heat_sink_estimate(sink, power=5.0, flow_rate=0.004)
    small = heat_sink_estimate(sink, power=5.0, flow_rate=0.004, source_width=0.02, source_length=0.01, source_offset=(0.015, -0.01))
    film = 1.0 / ((whole.resistance - 0.008 / (200.0 * 0.06 * 0.04)) * 0.06 * 0.04)  # 307.30 W/(m^2 K): everything above the base plate
    block, patch, place = (0.06, 0.04, 0.008), (0.02, 0.01), (0.015, -0.01)
    first = block_with_a_heated_patch(block, (12, 8, 2), 200.0, film, patch, place)
    second = block_with_a_heated_patch(block, (24, 16, 4), 200.0, film, patch, place)
    found = small.spreading_resistance
    assert found == pytest.approx(0.215248, rel=1e-5)
    assert first / found - 1.0 == pytest.approx(-0.01177, abs=2e-4) and second / found - 1.0 == pytest.approx(-0.00291, abs=1e-4)  # as for the blocks above
    assert first < second < found
    assert second + (second - first) / 3.0 == pytest.approx(found, rel=4e-4)  # the two meshes extrapolated; measured: 4.1e-5 above
    # and the series called by hand with the sides in their places gives the estimate's number. Measured: no difference.
    assert found == pytest.approx(spreading_resistance(0.06, 0.04, 0.008, 200.0, film, 0.02, 0.01, (0.015, -0.01)), rel=1e-12)
    assert small.resistance == pytest.approx(whole.resistance + found, rel=1e-12) and small.base_temperature == pytest.approx(whole.base_temperature + 5.0 * found, rel=1e-12)
    assert "over 20 x 10 mm, its middle 15 mm across the fins and -10 mm along them from the middle of the base" in small.assumptions[1].text


def oblong_sink():
    """Nine fins of 1 mm on a base 60 mm across them and 40 mm along them, 8 mm thick: the base of the test above."""
    return PlateFinHeatSink(base_width=0.06, length=0.04, fin_height=0.025, fin_thickness=0.001, fin_count=9, base_thickness=0.008, conductivity=200.0)


@pytest.mark.parametrize("given, patch, spreading, coarse, fine, extrapolated", [
    ({"source_width": 0.02}, (0.02, 0.04), 0.0438354, -0.00473, -0.00117, 1.7e-5),  # the length left out: along the whole 40 mm
    ({"source_length": 0.01}, (0.06, 0.01), 0.0320491, -0.01751, -0.00432, 7.4e-5),  # the width left out: across the whole 60 mm
], ids=["the width alone", "the length alone"])
def test_a_side_of_the_heat_source_that_is_left_out_is_its_own_side_of_a_base_that_is_not_square(given, patch, spreading, coarse, fine, extrapolated):
    """Which side a size left out stands for. Every estimate with one side of the source left out was on a square base, where
    the two sides of the base are one number. On the base 60 x 40 mm a source of which only the width is given runs along
    the whole 40 mm, and one of which only the length is given lies across the whole 60 mm. The block with that strip, laid
    out by its coordinates (x across, y along), is solved by finite elements as in the test above.

    With the other side of the base taken for the side left out, the first source would be 20 x 60 mm, which is not on the
    base, and the second 40 x 10 mm, for which the series gives 0.054162 K/W in place of 0.032049 (measured)."""
    sink = oblong_sink()
    whole = heat_sink_estimate(sink, power=5.0, flow_rate=0.004)
    small = heat_sink_estimate(sink, power=5.0, flow_rate=0.004, **given)
    film = 1.0 / ((whole.resistance - 0.008 / (200.0 * 0.06 * 0.04)) * 0.06 * 0.04)  # 307.30 W/(m^2 K), as above
    found = small.spreading_resistance
    assert found == pytest.approx(spreading, rel=1e-5)
    block = (0.06, 0.04, 0.008)
    first, second = (block_with_a_heated_patch(block, cubes, 200.0, film, patch) for cubes in ((12, 8, 2), (24, 16, 4)))
    assert first / found - 1.0 == pytest.approx(coarse, abs=2e-4) and second / found - 1.0 == pytest.approx(fine, abs=1e-4)
    assert first < second < found
    assert (second + (second - first) / 3.0) / found - 1.0 == pytest.approx(extrapolated, abs=2e-5)  # the two meshes extrapolated
    # the series called by hand with the whole side written out gives the estimate's number. Measured: no difference.
    assert found == pytest.approx(spreading_resistance(0.06, 0.04, 0.008, 200.0, film, *patch), rel=1e-12)
    assert small.resistance == pytest.approx(whole.resistance + found, rel=1e-12)
    assert f"over {1e3 * patch[0]:.0f} x {1e3 * patch[1]:.0f} mm, in the middle of the base" in small.assumptions[1].text


def test_larger_than_the_base_is_asked_of_each_side_of_the_heat_source_on_its_own_side_of_the_base():
    """On the base 60 mm across the fins and 40 mm along them, 50 mm fits across and does not fit along. Measured on a copy
    that asks each side of the source against the other side of the base: the two sources below that fit are refused as
    larger than the base, and the one of 30 x 50 mm is turned away only later and in other words, by the series
    ('reaches beyond the base')."""
    sink = oblong_sink()
    across = heat_sink_estimate(sink, power=5.0, flow_rate=0.004, source_width=0.05)
    assert across.spreading_resistance == pytest.approx(0.00301281, rel=1e-5) and "over 50 x 40 mm, in the middle of the base" in across.assumptions[1].text
    both = heat_sink_estimate(sink, power=5.0, flow_rate=0.004, source_width=0.05, source_length=0.03)
    assert both.spreading_resistance == pytest.approx(0.00698774, rel=1e-5) and "over 50 x 30 mm, in the middle of the base" in both.assumptions[1].text
    for too_large in ({"source_length": 0.05}, {"source_width": 0.03, "source_length": 0.05}, {"source_width": 0.07}, {"source_width": 0.07, "source_length": 0.03}):
        with pytest.raises(InputError, match="the heat source is larger than the base") as wrong:
            heat_sink_estimate(sink, power=5.0, flow_rate=0.004, **too_large)
        assert type(wrong.value) is InputError and "source_width lies across the fins, along base_width" in wrong.value.hint


def test_a_place_of_the_heat_source_that_is_no_number_is_refused():
    """A NaN passes every comparison of a range check as false, so it has to be asked for by name: before, the estimate
    answered a resistance of NaN for it."""
    sink = plain_sink()
    for place in ((float("nan"), 0.0), (0.0, float("nan")), (float("inf"), 0.0), (0.0, float("-inf"))):
        with pytest.raises(InputError, match="source_offset must be two finite numbers") as wrong:
            heat_sink_estimate(sink, flow_rate=0.006, source_width=0.03, source_offset=place)
        assert type(wrong.value) is InputError and wrong.value.code == "bad_value"
        with pytest.raises(InputError, match="source_offset must be two finite numbers"):
            heat_sink_estimate(sink, flow_rate=0.006, source_offset=place)  # also where no heat source is given
        with pytest.raises(InputError, match="offset must be two finite numbers"):
            spreading_resistance(0.1, 0.1, 0.005, 209.0, 250.0, 0.03, 0.02, place)
    for place in ((0.0, 0.0, 0.0), (0.01,), 0.01, ("across", 0.0)):
        with pytest.raises(InputError, match="source_offset must be two numbers"):
            heat_sink_estimate(sink, flow_rate=0.006, source_width=0.03, source_offset=place)


def test_a_size_one_float_away_from_the_heat_sink_is_the_heat_sink():
    """The same length written in another unit can be one float away: '10.16 cm' is 0.10160000000000001 m and '4 in' is
    0.1016 m. A duct or a heat source within one part in 1e9 of the size of the heat sink is that size: no duct, no source.
    Before, the larger float was a duct with a room of 7e-15 mm and a caution about it, or a heat source 'larger than the
    base', and the smaller one a duct 'narrower than the base'."""
    sink = plain_sink()
    above, below = (lambda size: math.nextafter(size, math.inf)), (lambda size: math.nextafter(size, 0.0))
    alone = heat_sink_estimate(sink, power=50.0, flow_rate=0.01)
    for near in (above, below, lambda size: size * (1.0 + 5e-10), lambda size: size * (1.0 - 5e-10)):
        assert near(0.1) != 0.1
        for same in ({"duct_width": near(0.1), "duct_height": near(0.03)}, {"duct_width": near(0.1)}, {"duct_height": near(0.03)},
                     {"source_width": near(0.1), "source_length": near(0.1)}, {"source_width": near(0.1)}, {"source_length": near(0.1)},
                     {"duct_width": near(0.1), "duct_height": near(0.035), "base_in_duct": True}):
            assert heat_sink_estimate(sink, power=50.0, flow_rate=0.01, **same) == alone, same  # every field, the words and the flags too
        fitted = bypass_split(sink, 0.01, air(293.15, 101325.0), duct_width=near(0.1), duct_height=near(0.03))
        assert fitted.fin_flow == 0.01 and fitted.bypass_velocity == 0.0
        assert spreading_resistance(0.1, 0.1, 0.005, 209.0, 250.0, near(0.1), near(0.1)) == 0.0
    still = heat_sink_estimate(sink, power=5.0)
    assert heat_sink_estimate(sink, power=5.0, duct_width=above(0.1), duct_height=below(0.03), source_width=above(0.1)) == still  # no duct in still air either
    # three parts in 1e9 away is another size: a sliver of room, and what does not fit is refused as before
    sliver = heat_sink_estimate(sink, power=50.0, flow_rate=0.01, duct_width=0.1 * (1.0 + 3e-9))
    assert sliver.bypass_fraction == pytest.approx(5.7e-9, rel=0.05) and len(sliver.flags) == 1 and "narrower than the gap" in sliver.flags[0]
    speck = heat_sink_estimate(sink, power=50.0, flow_rate=0.01, source_width=0.1 * (1.0 - 3e-9))
    assert 0.0 < speck.spreading_resistance < 1e-15 and "The heat enters the base over" in speck.assumptions[1].text  # measured: 1.1e-18 K/W
    with pytest.raises(InputError, match="narrower than the base"):
        heat_sink_estimate(sink, power=50.0, flow_rate=0.01, duct_width=0.1 * (1.0 - 3e-9))
    with pytest.raises(InputError, match="larger than the base"):
        heat_sink_estimate(sink, power=50.0, flow_rate=0.01, source_width=0.1 * (1.0 + 3e-9))


# ------------------------------------------------------------------ a duct larger than the fins: air passes around them
FT, LBF_PER_FT2, LB_PER_FT3 = 0.3048, 47.880259, 16.018463  # m, Pa, kg/m^3


def test_bypass_worked_example_of_simons_and_schmidt():
    """Table 1 of their article (Electronics Cooling, May 1997), a Mathcad sheet in feet and pounds: a 6 x 3.5 in duct, a heat
    sink 4 in wide with 20 fins of 0.105 in, 3 in high, on a base of 0.625 in; air of 0.0725 lb/ft^3; 8.33 ft/s between the
    fins lose 0.33 lb/ft^2. Printed: A_f 0.04, A_b 0.045, A_d 0.146 ft^2; duct velocity 8.2 and bypass velocity 19 ft/s;
    71.3 CFM in the duct, 19.8 between the fins, 51.5 around them."""
    fins, room, duct = 3 * (4 - 20 * 0.105) / 144 * FT**2, (6 * 3.5 - 4 * (3 + 0.625)) / 144 * FT**2, 6 * 3.5 / 144 * FT**2
    # each number below is held to the last digit that is printed: half a unit of it is the limit
    assert (fins / FT**2, room / FT**2, duct / FT**2) == pytest.approx((0.04, 0.045, 0.146), abs=6e-4)  # 0.03958, 0.04514, 0.14583
    density, speed, lost = 0.0725 * LB_PER_FT3, 8.33 * FT, 0.33 * LBF_PER_FT2
    asked = split_duct_flow(0.0, fins, room, density, lambda flow: lost, fin_flow=speed * fins)  # their way round: the duct flow for a fin speed
    assert asked.duct_flow / duct / FT == pytest.approx(8.2, abs=0.05) and asked.bypass_velocity / FT == pytest.approx(19.0, abs=0.5)  # 8.152 and 19.03
    assert asked.duct_flow / CFM == pytest.approx(71.3, abs=0.05) and asked.fin_flow / CFM == pytest.approx(19.8, abs=0.05)  # 71.33 and 19.78
    assert (asked.duct_flow - asked.fin_flow) / CFM == pytest.approx(51.5, abs=0.05) and asked.pressure_drop == lost  # 51.55
    # the way round that the estimate needs: the fin speed for a duct flow, with fins that lose their 0.33 lb/ft^2 at their speed
    grows = lost / (speed * fins) ** 2
    found = split_duct_flow(asked.duct_flow, fins, room, density, lambda flow: grows * flow**2)
    # the search stops within 1e-14 of the flow; measured: 2e-16
    assert found.fin_flow == pytest.approx(asked.fin_flow, rel=1e-13) and found.bypass_velocity == pytest.approx(asked.bypass_velocity, rel=1e-13)
    printed = split_duct_flow(71.3 * CFM, fins, room, density, lambda flow: grows * flow**2)
    assert printed.fin_flow / fins / FT == pytest.approx(8.33, rel=1e-3) and printed.pressure_drop / LBF_PER_FT2 == pytest.approx(0.33, rel=2e-3)  # 8.326, 0.3297
    assert printed.bypass_fraction == pytest.approx(51.5 / 71.3, rel=1e-3)  # 0.7227 against 0.7223


#: Simons, Electronics Cooling, Feb. 2004: the 50 x 50 mm heat sink with 25 mm fins in a duct 70 mm wide and 32 mm high, "10 mm
#: clearance on either side". (fins, duct flow in CFM read off Fig. 2 to +/- 0.1, flow between the fins and resistance of Table 2
#: with bypass, the same two without bypass)
SIMONS_BYPASS = [(10, 8.3, 4.9, 1.48, 6.6, 1.31), (20, 6.6, 2.6, 0.91, 4.1, 0.74), (30, 5.2, 1.1, 1.76, 2.4, 0.80)]


@pytest.mark.parametrize("n, duct_cfm, fin_cfm, resistance, alone_cfm, alone_resistance", SIMONS_BYPASS)
def test_simons_bypass_table(n, duct_cfm, fin_cfm, resistance, alone_cfm, alone_resistance):
    """The article gives no room above the fins and does not print the thickness of the base, so the room is taken as the
    two sides over the height of the duct, 2 x 10 x 32 mm. (With 70 x 32 less 50 x 25 mm the flows between the fins come
    to 3.6, 1.8 and 0.6 CFM: not his.) His pressure drop is the library's at (N - 1) / N of the flow, as in the tests above."""
    sink, room = simons(n, 0.025), 2 * 0.010 * 0.032
    found = split_duct_flow(duct_cfm * CFM, sink.flow_area, room, SIMONS_AIR.density,
                            lambda flow: heat_sink_pressure_drop(sink, flow * (n - 1) / n, SIMONS_AIR))
    assert found.fin_flow / CFM == pytest.approx(fin_cfm, rel=0.08)  # measured: 4.56, 2.63 and 1.15 CFM: -7.0 %, +1.2 % and +4.5 %
    # and the resistance at the flow he prints, with and without bypass: measured -4.8 %, -0.7 %, -5.9 % and -4.2 %, -5.5 %, +1.2 %
    for flow, printed in ((fin_cfm, resistance), (alone_cfm, alone_resistance)):
        r = heat_sink_estimate(sink, flow_rate=flow * CFM * (n - 1) / n, fluid=SIMONS_AIR, tip="adiabatic")
        assert r.resistance == pytest.approx(printed, rel=0.07)


#: The same table through the inputs of ``bypass_split`` and of the estimate: (fins, flow between the fins in CFM, resistance
#: in K/W without the base plate), as measured. Against the print: -8.9 %, -0.9 %, +2.3 % and -5.2 %, -3.3 %, -10.8 %.
SIMONS_STANDING = [(10, 4.464, 1.4023), (20, 2.577, 0.8798), (30, 1.125, 1.5699)]


@pytest.mark.parametrize("row, measured", list(zip(SIMONS_BYPASS, SIMONS_STANDING, strict=True)))
def test_simons_bypass_table_with_the_heat_sink_standing_in_the_duct(row, measured):
    """What a caller gives: the duct by its inside width and height, 70 x 32 mm, and ``base_in_duct``, because Table 1 of the
    article (read for this test: electronics-cooling.com, February 2004) takes the bypass area as A_b = W_d H_d - W_hs (H_f + t_b),
    the whole face of the heat sink with its base. The article does not print the thickness of the base; 7 mm is taken,
    which fills the 32 mm of the duct under 25 mm fins, as "10 mm clearance on either side" and nothing above suggests.
    The pressure drop is the library's own here, without the (N - 1) / N of the test above, which was worth 2 % of the flow
    between the fins (measured: 4.557, 2.628 and 1.149 CFM with it)."""
    n, duct_cfm, fin_cfm, resistance, _, _ = row
    _, found_cfm, found_resistance = measured
    sink, duct = simons(n, 0.025).model_copy(update={"base_thickness": 0.007}), {"duct_width": 0.070, "duct_height": 0.032, "base_in_duct": True}
    split = bypass_split(sink, duct_cfm * CFM, SIMONS_AIR, **duct)
    assert split.fin_flow / CFM == pytest.approx(found_cfm, rel=1e-3) and split.fin_flow / CFM == pytest.approx(fin_cfm, rel=0.09)
    # the room is the printed one: the split with the areas of Table 1 worked out here. Measured: no difference.
    room = 0.070 * 0.032 - 0.050 * (0.025 + 0.007)  # A_b; 640 mm^2
    by_areas = split_duct_flow(duct_cfm * CFM, 0.025 * (0.050 - n * 0.0005), room, SIMONS_AIR.density, lambda flow: heat_sink_pressure_drop(sink, flow, SIMONS_AIR))
    assert split.fin_flow == pytest.approx(by_areas.fin_flow, rel=1e-12) and room == pytest.approx(640e-6, rel=1e-12)
    # The estimate with the same inputs: the same split, and the printed resistance. With 30 fins the resistance is within
    # 1.4 % of what the heat capacity of the air allows (1 / (m c_p) = 1.592 K/W, measured), so it follows the flow: 1.125 CFM
    # here against 1.1 x 29/30 = 1.063 CFM in the test above, which was 5.9 % under the print.
    r = heat_sink_estimate(sink, flow_rate=duct_cfm * CFM, fluid=SIMONS_AIR, tip="adiabatic", **duct)
    assert r.flow_rate == pytest.approx(split.fin_flow, rel=1e-12) and r.duct_flow_rate == duct_cfm * CFM
    to_air = r.resistance - 0.007 / (200.0 * 0.05 * 0.05)  # "heat sink to air": without the 0.014 K/W of the base plate
    assert to_air == pytest.approx(found_resistance, rel=1e-3) and to_air == pytest.approx(resistance, rel=0.11)
    assert "(70 x 32 mm with the base in it)" in r.assumptions[1].text and "the heat sink stands on the floor of the duct, so the room beside its base counts too" in r.assumptions[1].text
    # the base let into the floor is another duct: 500 mm^2 of room in place of 640, and more air between the fins than printed
    flush = bypass_split(sink, duct_cfm * CFM, SIMONS_AIR, duct_width=0.070, duct_height=0.025)
    assert flush.fin_flow / fin_cfm / CFM - 1.0 == pytest.approx({10: 0.020, 20: 0.177, 30: 0.350}[n], abs=0.002)


def test_the_duct_velocity_of_simons_as_printed():
    """Table 1 of the same article gives the duct velocity for a velocity between the fins in closed form, typed here from
    the print: V_d = (-b + sqrt(b^2 - 4 a c)) / (2 a) with a = (A_d / A_b)^2, b = -2 A_d A_f V_f / A_b^2 and
    c = -[(1 - (A_f / A_b)^2) V_f^2 + 2 dP / rho]; the duct flow is V_d A_d."""
    for n, fin_cfm in ((10, 4.9), (20, 2.6), (30, 1.1)):
        sink = simons(n, 0.025)
        fins, room, duct = 0.025 * (0.050 - n * 0.0005), 0.070 * 0.032 - 0.050 * (0.025 + 0.007), 0.070 * 0.032
        speed, lost = fin_cfm * CFM / fins, heat_sink_pressure_drop(sink, fin_cfm * CFM, SIMONS_AIR)
        a, b = (duct / room) ** 2, -2.0 * duct * fins * speed / room**2
        c = -((1.0 - (fins / room) ** 2) * speed**2 + 2.0 * lost / SIMONS_AIR.density)
        printed = (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a) * duct
        ours = split_duct_flow(0.0, fins, room, SIMONS_AIR.density, lambda flow, lost=lost: lost, fin_flow=fin_cfm * CFM)
        assert ours.duct_flow == pytest.approx(printed, rel=1e-12)  # measured: 2e-16; 9.05, 6.65 and 5.12 CFM
        assert sink.flow_area == pytest.approx(fins, rel=1e-12)  # his A_f = H_f (W_hs - N_f t_f) is the open area between N fins


def test_a_heat_sink_that_stands_in_the_duct_with_its_base():
    """``base_in_duct``: the duct is measured from under the base, and the room beside the base counts."""
    sink, entering = plain_sink(), air(293.15, 101325.0)  # fins 100 x 30 mm on a base 5 mm thick
    standing = heat_sink_estimate(sink, power=50.0, flow_rate=0.012, duct_width=0.14, duct_height=0.045, base_in_duct=True)
    flush = heat_sink_estimate(sink, power=50.0, flow_rate=0.012, duct_width=0.14, duct_height=0.04)  # the same room above the fins, the base in the floor
    assert standing.bypass_fraction == pytest.approx(0.67658, rel=1e-4) and flush.bypass_fraction == pytest.approx(0.65789, rel=1e-4)
    room = 0.14 * 0.045 - 0.1 * 0.035  # 2800 mm^2; flush: 2600 mm^2
    by_areas = split_duct_flow(0.012, sink.flow_area, room, entering.density, lambda flow: heat_sink_pressure_drop(sink, flow, entering))
    assert bypass_split(sink, 0.012, entering, duct_width=0.14, duct_height=0.045, base_in_duct=True).fin_flow == pytest.approx(by_areas.fin_flow, rel=1e-12)
    assert "(140 x 45 mm with the base in it)" in standing.assumptions[1].text and "(140 x 40 mm at the fins)" in flush.assumptions[1].text
    assert "the base lies in the floor of the duct" in flush.assumptions[1].text and "stands on the floor" not in flush.assumptions[1].text
    # the height left out is the fins and the base: room beside the heat sink only
    beside = heat_sink_estimate(sink, power=50.0, flow_rate=0.012, duct_width=0.14, base_in_duct=True)
    assert "(140 x 35 mm with the base in it)" in beside.assumptions[1].text and beside.bypass_fraction == pytest.approx(0.49272, rel=1e-4)
    # a base without thickness stands in no duct: the two ways of measuring are one
    thin = plain_sink(base_thickness=0.0)
    assert heat_sink_estimate(thin, flow_rate=0.012, duct_width=0.14, duct_height=0.04, base_in_duct=True).bypass_fraction == \
        heat_sink_estimate(thin, flow_rate=0.012, duct_width=0.14, duct_height=0.04).bypass_fraction
    # no room: a duct that is the face of the heat sink with its base changes nothing when the flow is given, or the speed between the fins
    for moving in ({"flow_rate": 0.006}, {"channel_velocity": 2.5}):
        assert heat_sink_estimate(sink, power=50.0, duct_width=0.1, duct_height=0.035, base_in_duct=True, **moving) == heat_sink_estimate(sink, power=50.0, **moving)
    # the speed in the duct is the speed in front of that whole face, so with no room all of it passes between the fins,
    # and a sliver of room takes almost nothing away
    filled = heat_sink_estimate(sink, power=50.0, approach_velocity=2.0, duct_width=0.1, duct_height=0.035, base_in_duct=True)
    assert filled.flow_rate == pytest.approx(2.0 * 0.1 * 0.035, rel=1e-12) and filled.bypass_fraction is None and filled.duct_flow_rate is None
    sliver = heat_sink_estimate(sink, power=50.0, approach_velocity=2.0, duct_width=0.1 + 2e-6, duct_height=0.035 + 1e-6, base_in_duct=True)
    assert sliver.duct_flow_rate == pytest.approx(2.0 * (0.1 + 2e-6) * (0.035 + 1e-6), rel=1e-12) and sliver.flow_rate == pytest.approx(filled.flow_rate, rel=1e-4)
    assert sliver.bypass_fraction == pytest.approx(1.16e-4, rel=0.01)
    # the room above the fins is what is left over them: 2 mm here, less than the gap between two fins
    tight = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=0.006, duct_width=0.102, duct_height=0.037, base_in_duct=True)
    assert tight.flags == ("the room of 1 mm beside the fins and 2 mm above the fins is narrower than the gap between two fins (5.54 mm): "
                           "friction in it, which is left out, lets less air pass around the fins than estimated",)
    # what is refused
    for call in (lambda **given: heat_sink_estimate(sink, flow_rate=0.012, **given), lambda **given: bypass_split(sink, 0.012, entering, **given)):
        with pytest.raises(InputError, match="base_in_duct is given without a duct") as alone:
            call(base_in_duct=True)
        assert alone.value.code == "missing_value" and "give duct_width or duct_height" in alone.value.hint
        with pytest.raises(InputError, match="the duct is lower than the fins and the base together") as low:
            call(duct_height=0.032, base_in_duct=True)  # 30 mm of fins on 5 mm of base
        assert "at least fin_height + base_thickness" in low.value.hint
        with pytest.raises(InputError, match="narrower than the base"):
            call(duct_width=0.09, base_in_duct=True)
    with pytest.raises(NotSupportedError) as still:
        heat_sink_estimate(sink, power=5.0, duct_width=0.14, base_in_duct=True)
    assert still.value.code == "duct_in_still_air_not_supported"
    assert heat_sink_estimate(sink, power=5.0, duct_width=0.1, duct_height=0.035, base_in_duct=True) == heat_sink_estimate(sink, power=5.0)  # no room: no duct


def test_a_duct_the_size_of_the_fins_changes_nothing_and_a_sliver_of_room_almost_nothing():
    sink = plain_sink()
    for moving in ({"flow_rate": 0.006}, {"approach_velocity": 2.0}, {"channel_velocity": 2.5}):
        alone = heat_sink_estimate(sink, power=50.0, **moving)
        fitted = heat_sink_estimate(sink, power=50.0, duct_width=0.1, duct_height=0.03, **moving)
        assert fitted == alone and fitted.duct_flow_rate is None and fitted.bypass_fraction is None  # every field, the words too
    alone = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=0.006)
    assert "All air passes between the fins" in alone.assumptions[1].text
    sliver = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=0.006, duct_width=0.1 + 2e-6, duct_height=0.03 + 1e-6)
    assert sliver.bypass_fraction == pytest.approx(1.11e-4, rel=0.01) and sliver.resistance == pytest.approx(alone.resistance, rel=1e-4)  # measured: 4e-5 above
    assert sliver.flow_rate + sliver.bypass_fraction * 0.006 == pytest.approx(0.006, rel=1e-12) and sliver.duct_flow_rate == 0.006


def test_the_air_between_the_fins_and_the_air_around_them_end_at_one_pressure():
    """What ``split_duct_flow`` solves, worked out again from the answer: rho V_b^2 / 2 = rho V_f^2 / 2 + dp_f, with the
    air at the mean of base and entering air as the estimate takes it. And more room sends more air around."""
    sink, flow, shares = plain_sink(), 0.006, []
    for room in (1e-4, 1e-3, 5e-3, 0.02, 0.1):
        wide, high = 0.1 + 2 * room, 0.03 + room  # that much room on each side and above
        r = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=flow, duct_width=wide, duct_height=high)
        film_air = air(0.5 * (320.0 + 293.15), 101325.0)
        around = (r.duct_flow_rate - r.flow_rate) / (wide * high - 0.1 * 0.03)
        left = 0.5 * film_air.density * around**2
        right = 0.5 * film_air.density * r.channel_velocity**2 + heat_sink_pressure_drop(sink, r.flow_rate, film_air)
        # The search stops within 1e-14 of the flow between the fins. With the least room here 1.1 % of the air passes around,
        # and its speed is that small difference: up to 2e-12 of the balance. Measured: at most 1.2e-14.
        assert left == pytest.approx(right, rel=5e-12)
        assert r.pressure_drop == heat_sink_pressure_drop(sink, r.flow_rate, film_air) and r.duct_flow_rate == flow
        assert r.bypass_fraction == pytest.approx(1.0 - r.flow_rate / flow, rel=1e-12) and r.channel_velocity == r.flow_rate / sink.flow_area
        shares.append(r.bypass_fraction)
    assert shares == pytest.approx([0.01106, 0.10293, 0.39110, 0.79516, 0.99289], rel=1e-3) and shares == sorted(shares)
    tight = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=flow, duct_width=0.102, duct_height=0.032)
    roomy = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=flow, duct_width=0.14, duct_height=0.05)
    alone = heat_sink_estimate(sink, base_temperature=320.0, flow_rate=flow)
    assert alone.resistance < tight.resistance < roomy.resistance and alone.power > tight.power > roomy.power  # less air between the fins cools less
    assert tight.flags == ("the room of 1 mm beside the fins and 2 mm above the fins is narrower than the gap between two fins (5.54 mm): "
                           "friction in it, which is left out, lets less air pass around the fins than estimated",) and roomy.flags == ()
    said = roomy.assumptions[1].text
    assert "Of the air in the duct (140 x 50 mm at the fins), 80 % passes around the fins" in said and "Simons & Schmidt" in said
    assert "Friction around the fins is left out, side and top room count alike, and the base lies in the floor of the duct" in said
    assert "All air passes between the fins" not in said


def test_in_a_very_large_duct_the_fins_take_what_the_speed_of_the_air_drives_through_them():
    """Almost all the air passes around the fins, at the speed it came with. What passes between them is driven by the pressure
    that this speed makes where it is stopped: rho V_f^2 / 2 + dp_f = rho V_d^2 / 2, the heat sink in an open stream."""
    sink, entering, speed = plain_sink(), air(293.15, 101325.0), 2.0
    off = []
    for times in (10, 100, 1000):
        split = bypass_split(sink, speed * 0.1 * times * 0.03 * times, entering, duct_width=0.1 * times, duct_height=0.03 * times)
        between = split.fin_flow / sink.flow_area
        off.append((0.5 * entering.density * between**2 + split.pressure_drop) / (0.5 * entering.density * speed**2) - 1.0)
        assert split.bypass_velocity == pytest.approx(speed, rel=0.01) and split.pressure_drop == heat_sink_pressure_drop(sink, split.fin_flow, entering)
    assert off == pytest.approx([1.18e-2, 1.17e-4, 1.17e-6], rel=0.02)  # the duct 10, 100 and 1000 times the fins each way
    assert split.bypass_fraction == pytest.approx(1.0 - 4.16e-7, abs=1e-8) and between == pytest.approx(1.0738, rel=1e-4)  # 1.07 m/s from 2 m/s
    fitted = bypass_split(sink, 0.006, entering)  # no room: everything between the fins
    assert fitted.fin_flow == fitted.duct_flow == 0.006 and fitted.bypass_fraction == 0.0 and fitted.pressure_drop == heat_sink_pressure_drop(sink, 0.006, entering)
    assert bypass_split(sink, 0.0, entering, duct_width=0.2).fin_flow == 0.0


def test_the_three_ways_of_giving_the_air_in_a_duct():
    sink, duct = plain_sink(), {"duct_width": 0.14, "duct_height": 0.04}
    by_speed = heat_sink_estimate(sink, power=50.0, approach_velocity=2.0, **duct)  # the speed in the duct, over its whole section
    assert by_speed.duct_flow_rate == pytest.approx(2.0 * 0.14 * 0.04, rel=1e-12) and by_speed.bypass_fraction == pytest.approx(0.66107, rel=1e-4)
    by_flow = heat_sink_estimate(sink, power=50.0, flow_rate=by_speed.duct_flow_rate, **duct)
    assert by_flow == by_speed
    assert by_speed.air_temperature_rise == pytest.approx(10.907, rel=1e-4)  # of the air between the fins, which is all that is warmed
    alone = heat_sink_estimate(sink, power=50.0, flow_rate=by_speed.flow_rate)  # the same air between the fins, no duct
    for name in ("resistance", "film_coefficient", "base_temperature", "pressure_drop", "air_temperature_rise", "reynolds"):
        assert getattr(by_speed, name) == pytest.approx(getattr(alone, name), rel=1e-12), name
    # the speed between the fins is the speed between the fins, duct or not; the duct flow it takes follows, as Simons & Schmidt use it
    between = heat_sink_estimate(sink, power=50.0, channel_velocity=2.5, **duct)
    same = heat_sink_estimate(sink, power=50.0, channel_velocity=2.5)
    assert between.resistance == same.resistance and between.flow_rate == same.flow_rate and same.duct_flow_rate is None
    assert between.duct_flow_rate == pytest.approx(0.016370, rel=1e-4) and between.bypass_fraction == pytest.approx(0.64493, rel=1e-4)
    back = heat_sink_estimate(sink, power=50.0, flow_rate=between.duct_flow_rate, **duct)
    assert back.channel_velocity == pytest.approx(2.5, rel=1e-13) and back.resistance == pytest.approx(between.resistance, rel=1e-13)  # measured: 2e-16
    top_only = heat_sink_estimate(sink, power=50.0, flow_rate=0.006, duct_height=0.04)  # the width left out: no room beside the fins
    assert "(100 x 40 mm at the fins)" in top_only.assumptions[1].text and 0.0 < top_only.bypass_fraction < by_speed.bypass_fraction


def test_ducts_that_are_refused():
    sink = plain_sink()
    with pytest.raises(NotSupportedError, match="a duct around the heat sink in still air is not built") as still:
        heat_sink_estimate(sink, power=5.0, duct_width=0.2)
    assert still.value.code == "duct_in_still_air_not_supported" and "give a fan" in still.value.hint
    assert heat_sink_estimate(sink, power=5.0, duct_width=0.1, duct_height=0.03).resistance == heat_sink_estimate(sink, power=5.0).resistance  # no room: no duct
    for words, asked in (("narrower than the base", {"duct_width": 0.05}), ("lower than the fins", {"duct_height": 0.01})):
        with pytest.raises(InputError, match=words) as wrong:
            heat_sink_estimate(sink, flow_rate=0.01, **asked)
        assert "at least" in wrong.value.hint
        with pytest.raises(InputError, match=words):
            bypass_split(sink, 0.01, air(293.15, 101325.0), **asked)
