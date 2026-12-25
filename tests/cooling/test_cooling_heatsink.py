"""Plate-fin heat sinks and fan operating points against published examples and closed forms."""

import math

import numpy as np
import pytest

from fea.cooling import (
    PlateFinHeatSink,
    air,
    fan_operating_point,
    heat_sink_estimate,
    heat_sink_pressure_drop,
    system_curve,
)
from fea.cooling import correlations as corr
from fea.cooling.fluids import FluidState
from fea.cooling.heatsink import fin_channel_friction, fin_efficiency
from fea.core.errors import InputError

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
    short = PlateFinHeatSink(base_width=0.05, length=0.02, fin_height=0.025, fin_thickness=5e-4, fin_count=6, conductivity=200.0)
    power = slopes(short)
    assert power.min() == pytest.approx(-0.243, abs=0.01) and power.max() < 2.0  # measured: -0.2427 at Re 2300, 1.90
    assert "falls across the range" in fin_channel_friction.__doc__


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
