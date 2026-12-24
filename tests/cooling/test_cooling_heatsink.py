"""Plate-fin heat sinks and fan operating points against published examples and closed forms."""

import math

import pytest

from fea.cooling import (
    PlateFinHeatSink,
    fan_operating_point,
    heat_sink_estimate,
    heat_sink_pressure_drop,
    system_curve,
)
from fea.cooling.fluids import FluidState
from fea.cooling.heatsink import fin_efficiency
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
