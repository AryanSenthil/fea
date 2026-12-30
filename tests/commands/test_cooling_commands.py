"""The cooling commands: a plate-fin heat sink estimated from published formulas, and a fan set against what it blows through.

The physics is tested where it lives (``tests/cooling/test_cooling_heatsink.py``). Here each command is asked the same
thing as the library function and has to pass on every field of its answer, and two cases are written down by hand: the
textbook straight fin for the resistance, and a straight fan curve against a system curve for the operating point.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys

import pytest
from test_study_parts import AIM_CHARS, ask, chars

import fea.commands.cooling  # noqa: F401 - registers the commands
from fea.cooling import (
    PlateFinHeatSink,
    air,
    bypass_split,
    fan_operating_point,
    heat_sink_estimate,
    heat_sink_pressure_drop,
    system_curve,
)
from fea.core.errors import FeaError, InputError, NotFoundError, NotSupportedError, UnitError
from fea.core.materials import LIBRARY
from fea.engine.registry import command_schemas, get_command, load_commands

# ---- the heat sink of the tests, SI: 15 fins of 1.5 mm on a base of 100 mm x 100 mm, 30 mm high
WIDTH, LENGTH, HEIGHT, THICK, FINS, BASE, K = 0.1, 0.1, 0.03, 0.0015, 15, 0.005, 209.0
SINK_SI = {"base_width": WIDTH, "length": LENGTH, "fin_height": HEIGHT, "fin_thickness": THICK, "fin_count": FINS, "base_thickness": BASE,
           "conductivity": K}
SINK = {"base_width": "100 mm", "length": "100 mm", "fin_height": "30 mm", "fin_thickness": "1.5 mm", "fin_count": FINS, "base_thickness": "5 mm",
        "conductivity": "209 W/(m*K)"}
# ---- the fan of the tests: a straight line from 40 Pa at no flow to no pressure at 0.02 m^3/s (72 m^3/h)
SHUT_OFF, FREE_FLOW = 40.0, 0.02
FAN_SI = [(0.0, SHUT_OFF), (FREE_FLOW, 0.0)]
FAN = [[0, "40 Pa"], ["72 m^3/h", 0]]
T_AIR, P_AIR = 293.15, 101325.0  # the defaults of both commands
#: Two answers from the same arithmetic. Measured: 0 for every field of every case below.
SAME = 1e-12
#: A crossing found by a root search against its closed form. Measured: at most 2.3e-16; the library's own test allows 1e-10.
CROSSING = 1e-9
COMMANDS = ("cooling.heat_sink", "cooling.fan_point")


def library_sink(**changed) -> PlateFinHeatSink:
    return PlateFinHeatSink(**{**SINK_SI, **changed})


def refusal(ws, name: str, kind: type[FeaError] = InputError, /, **args) -> FeaError:
    with pytest.raises(kind) as refused:
        ask(ws, name, **args)
    assert type(refused.value) is kind, refused.value  # UnitError and the others are kinds of InputError: the exact one is meant
    return refused.value


def passed_on(out, found) -> None:
    """Every field of the library's estimate is in the command's answer with the same value. A field added to the library later
    fails here until the command reports it."""
    for field in dataclasses.fields(found):
        mine, theirs = getattr(out, field.name), getattr(found, field.name)
        if field.name == "correlation":
            for part in dataclasses.fields(theirs):
                said, meant = getattr(mine, part.name), getattr(theirs, part.name)
                if part.name == "validity":  # an open end is null in JSON
                    assert said == {key: [None if math.isinf(v) else v for v in pair] for key, pair in meant.items()}
                elif part.name == "inputs":
                    assert said == pytest.approx(dict(meant), rel=SAME)
                elif part.name == "flags":
                    assert said == list(meant)
                else:
                    assert said == (pytest.approx(meant, rel=SAME) if isinstance(meant, float) else meant), part.name
            assert mine.in_range == theirs.in_range
        elif field.name == "assumptions":  # the library's rows come first, word for word; the command adds its own after them
            assert [(row.text, row.source, row.topic) for row in mine[:len(theirs)]] == [(a.text, a.source, a.topic) for a in theirs]
        elif field.name == "flags":  # the library's cautions come first; with a fan curve those of the fan point follow
            assert mine[:len(theirs)] == list(theirs) and (out.fan is not None or len(mine) == len(theirs))
        elif field.name == "limits":
            assert mine == pytest.approx(dict(theirs), rel=SAME)
        elif isinstance(theirs, float):
            assert mine == pytest.approx(theirs, rel=SAME), field.name
        else:
            assert mine == theirs, field.name  # None stays None, words stay words


# --------------------------------------------------------------------------- the heat sink: the library's numbers
ESTIMATES = {  # what is asked with units, and the same in SI for the library
    "still air, power": ({"power": "10 W"}, {"power": 10.0}),
    "still air, base temperature, radiation": ({"base_temperature": "70 degC", "emissivity": 0.9, "surroundings_temperature": "35 degC"},
                                               {"base_temperature": 343.15, "emissivity": 0.9, "surroundings_temperature": 308.15}),
    "approach velocity, power": ({"power": "50 W", "approach_velocity": "2 m/s", "air_temperature": "25 degC"},
                                 {"power": 50.0, "approach_velocity": 2.0, "air_temperature": 298.15}),
    "channel velocity, base temperature": ({"base_temperature": "60 degC", "channel_velocity": "4 m/s"}, {"base_temperature": 333.15, "channel_velocity": 4.0}),
    "flow rate alone": ({"flow_rate": "72 m^3/h"}, {"flow_rate": 0.02}),
    "thin warm air": ({"power": "50 W", "flow_rate": "36 m^3/h", "air_temperature": "40 degC", "pressure": "80 kPa"},
                      {"power": 50.0, "flow_rate": 0.01, "air_temperature": 313.15, "pressure": 80e3}),
    "a duct larger than the fins": ({"power": "50 W", "approach_velocity": "2 m/s", "duct_width": "140 mm", "duct_height": "40 mm"},
                                    {"power": 50.0, "approach_velocity": 2.0, "duct_width": 0.14, "duct_height": 0.04}),
    "a small heat source, still air": ({"power": "10 W", "source_width": "30 mm", "source_length": "20 mm", "source_offset": ["20 mm", "-10 mm"]},
                                       {"power": 10.0, "source_width": 0.03, "source_length": 0.02, "source_offset": (0.02, -0.01)}),
    "a duct and a strip of heat": ({"base_temperature": "60 degC", "flow_rate": "36 m^3/h", "duct_height": "45 mm", "source_length": "25 mm"},
                                   {"base_temperature": 333.15, "flow_rate": 0.01, "duct_height": 0.045, "source_length": 0.025}),
}
#: The resistance [K/W] of the cases that were there before the duct and the heat source, from the library at commit a660855.
BEFORE = {"still air, power": 2.789805041546892, "still air, base temperature, radiation": 1.70951037092822,
          "approach velocity, power": 0.43108479338225236, "channel velocity, base temperature": 0.36004371130575663,
          "flow rate alone": 0.21211217312312738, "thin warm air": 0.38383373962574363}
#: The duct and the heat source given as the heat sink itself: a duct the size of the fins' face, a source the size of the base.
NO_ROOM, WHOLE_BASE = {"duct_width": "100 mm", "duct_height": "30 mm"}, {"source_width": "100 mm", "source_length": "100 mm", "source_offset": [0, 0]}


@pytest.mark.parametrize("case", list(ESTIMATES))
def test_the_estimate_is_the_librarys_in_every_field(workspace, case):
    given, si = ESTIMATES[case]
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, **given)
    found = heat_sink_estimate(library_sink(), **si)
    passed_on(out, found)
    assert out.conductivity == pytest.approx(K, rel=SAME) and out.air_temperature == pytest.approx(si.get("air_temperature", T_AIR), rel=SAME)
    if found.base_temperature is None:  # no power and no base temperature: the resistance alone
        assert out.base_temperature_rise is None and out.power is None and "no temperature to quote" in out.text
    else:
        assert out.base_temperature_rise == pytest.approx(found.base_temperature - out.air_temperature, rel=SAME)
    assert out.fan is None and f"{found.resistance:.3g} K/W" in out.text and found.regime in out.text
    assert chars(out) < AIM_CHARS  # measured: 2305 to 2625 characters, and 2803 to 3327 with a duct or a heat source


@pytest.mark.parametrize("case", list(BEFORE))
def test_without_a_duct_and_a_heat_source_the_answer_is_the_one_of_before(workspace, case):
    """The inputs for the duct and the heat source, left out or given as the heat sink itself, change no number."""
    given, _ = ESTIMATES[case]
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, **given)
    assert out.resistance == pytest.approx(BEFORE[case], rel=SAME)  # measured: 0 off
    assert out.spreading_resistance == 0.0 and out.duct_flow_rate is None and out.bypass_fraction is None
    said = out.assumptions[1].text
    assert "no spreading resistance" in said and ("All air passes between the fins" in said) == (out.flow_rate is not None)
    as_itself = {**WHOLE_BASE, **(NO_ROOM if out.flow_rate is not None else {})}  # a duct is for a fan
    assert ask(workspace, "cooling.heat_sink", heat_sink=SINK, **given, **as_itself) == out  # every field, the words too


def test_the_resistance_is_the_textbook_straight_fin(workspace):
    """50 W into the heat sink, air at 25 degC arriving at 2 m/s: the worked example of SimScale that the library is tested
    against. The film coefficient h is the one number taken from the answer; the rest is written out: a fin with an insulated
    tip of height H + t/2 has the efficiency tanh(m Hc) / (m Hc) with m = sqrt(2 h / (k t)), and the fins, the base between
    them and the base plate add up to the resistance."""
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s", air_temperature="25 degC")
    gap = (WIDTH - FINS * THICK) / (FINS - 1)
    assert out.spacing == pytest.approx(gap, rel=SAME) and gap == pytest.approx(5.5357e-3, rel=1e-4)  # 77.5 mm of gaps shared by 14
    assert out.flow_rate == pytest.approx(2.0 * WIDTH * HEIGHT, rel=SAME)  # 0.006 m^3/s through the face of the fins
    assert out.channel_velocity == pytest.approx(2.0 * WIDTH / (WIDTH - FINS * THICK), rel=SAME)  # 2.5806 m/s: the fins block 22.5 %
    h = out.film_coefficient  # measured: 24.367 W/(m^2 K)
    tall = HEIGHT + THICK / 2
    m = math.sqrt(2 * h / (K * THICK))  # measured: 12.47 1/m
    efficiency = math.tanh(m * tall) / (m * tall)
    assert out.fin_efficiency == pytest.approx(efficiency, rel=SAME)  # measured: 0.95372, difference 0
    fins, between = 2 * FINS * tall * LENGTH, (FINS - 1) * gap * LENGTH  # 0.09225 m^2 and 0.00775 m^2
    assert out.wetted_area == pytest.approx(fins + between, rel=SAME)  # 0.1 m^2
    resistance = BASE / (K * WIDTH * LENGTH) + 1 / (h * (efficiency * fins + between))  # 0.00239 K/W of base plate + 0.42869 K/W of fins
    assert out.resistance == pytest.approx(resistance, rel=SAME)  # measured: 0.431085 K/W both ways, difference 0
    # SimScale prints 0.433 K/W and a base at 46.6 degC with its own air properties; measured with the library's: 0.43108 K/W (0.44 % below), 46.55 degC
    assert out.resistance == pytest.approx(0.433, rel=0.01) and out.base_temperature - 273.15 == pytest.approx(46.6, abs=0.1)
    assert out.base_temperature_rise == pytest.approx(50.0 * out.resistance, rel=SAME)  # measured: 21.554 K, difference 7e-16
    assert out.base_temperature == pytest.approx(298.15 + 50.0 * resistance, rel=SAME) and out.power == pytest.approx(50.0)
    assert out.regime == "forced, laminar" and out.reynolds == pytest.approx(1459.0, rel=0.01)  # measured: 1459.05
    assert out.limits["perfect_fins"] < out.resistance < out.limits["bare_base"]  # the simpler formulas bound it
    for said in ("0.431 K/W", "With 50 W the base is at 46.6 °C", "21.6 K above the air at 25 °C", "0.006 m³/s", "2.58 m/s", "typical error of 10 %"):
        assert said in out.text, (said, out.text)


def test_text_with_units_and_plain_si_numbers_are_the_same_question(workspace):
    asked = {
        "SI numbers": dict(heat_sink=SINK_SI, power=50.0, flow_rate=0.006, air_temperature=298.15, pressure=101325.0),
        "the usual units": dict(heat_sink=SINK, power="50 W", flow_rate="21.6 m^3/h", air_temperature="25 degC", pressure="101.325 kPa"),
        "other units": dict(heat_sink={**SINK, "base_width": "10 cm", "fin_height": "0.03 m", "conductivity": "0.209 kW/(m*K)"}, power="0.05 kW",
                            flow_rate="6 l/s", air_temperature="298.15 K", pressure="1 atm"),
    }
    got = {how: ask(workspace, "cooling.heat_sink", **args) for how, args in asked.items()}
    first = got["SI numbers"]
    for how, out in got.items():
        for name in ("resistance", "base_temperature", "base_temperature_rise", "film_coefficient", "fin_efficiency", "pressure_drop", "channel_velocity",
                     "air_temperature_rise", "reynolds", "spacing", "conductivity", "flow_rate"):
            assert getattr(out, name) == pytest.approx(getattr(first, name), rel=1e-9), (how, name)  # measured: at most 2.3e-16
    assert first.resistance == pytest.approx(0.431085, rel=1e-5)  # the case worked by hand above, given by its flow rate
    wrong = refusal(workspace, "cooling.heat_sink", UnitError, heat_sink={**SINK, "fin_thickness": "3 N"}, power="50 W")
    assert "heat_sink.fin_thickness" in wrong.message and "'3 N'" in wrong.message and "number in m" in wrong.hint
    wrong = refusal(workspace, "cooling.heat_sink", UnitError, heat_sink=SINK, power="50 W", fan_curve=[[0, "40 mm"], ["72 m^3/h", 0]])
    assert "fan_curve[0][1]" in wrong.message and "number in Pa" in wrong.hint and "'40 Pa'" in wrong.hint  # a fan's pressure, not a stiffness
    wrong = refusal(workspace, "cooling.heat_sink", UnitError, heat_sink=SINK, power="50 W", air_temperature="-300 degC")
    assert "below absolute zero" in wrong.message


def test_a_library_material_gives_its_conductivity_and_says_what_that_is_worth(workspace):
    named = ask(workspace, "cooling.heat_sink", heat_sink={**{k: v for k, v in SINK.items() if k != "conductivity"}, "material": "aluminum_6061_t6"}, power="10 W")
    conductivity = LIBRARY["aluminum_6061_t6"].conductivity  # 167 W/(m K)
    passed_on(named, heat_sink_estimate(library_sink(conductivity=conductivity), power=10.0))
    assert named.conductivity == conductivity
    said = [row for row in named.assumptions if row.topic == "material"]
    assert len(said) == 1 and said[0].source == "default" and "'aluminum_6061_t6'" in said[0].text and "167 W/(m·K)" in said[0].text
    assert "generic library value" in said[0].text and "not a supplier's data sheet" in said[0].text
    given = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="10 W")
    assert not [row for row in given.assumptions if row.topic == "material"]  # a conductivity the owner gave is no assumption

    both = refusal(workspace, "cooling.heat_sink", heat_sink={**SINK, "material": "copper"}, power="10 W")
    assert both.code == "bad_value" and "material and conductivity are both given" in both.message and "give one of the two" in both.hint
    neither = refusal(workspace, "cooling.heat_sink", heat_sink={k: v for k, v in SINK.items() if k != "conductivity"}, power="10 W")
    assert neither.code == "missing_value" and "neither material nor conductivity" in neither.message and "materials.list" in neither.hint
    unknown = refusal(workspace, "cooling.heat_sink", NotFoundError, heat_sink={**SINK, "conductivity": None, "material": "unobtainium"}, power="10 W")
    assert unknown.code == "unknown_material" and "'unobtainium'" in unknown.message
    assert all(name in unknown.hint for name in LIBRARY) and "heat_sink.conductivity" in unknown.hint


def test_what_the_estimate_rests_on_comes_with_it(workspace):
    """The library says what it leaves out; the command adds the defaults nobody chose. Nothing of either is dropped."""
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s")
    found = heat_sink_estimate(library_sink(), power=50.0, approach_velocity=2.0)
    texts = [row.text for row in out.assumptions]
    assert texts[:len(found.assumptions)] == [a.text for a in found.assumptions] and len(found.assumptions) == 3
    everything = " ".join(texts)
    for said in ("no spreading resistance", "no duct larger than the fins is given", "Radiation is left out", "Teertstra"):
        assert said in everything, said
    defaults = [row for row in out.assumptions if row.source == "default"]
    assert [row.topic for row in defaults] == ["load", "load"]
    assert "20 °C (the default)" in defaults[0].text and "101.3 kPa (the default, sea level)" in defaults[1].text
    assert out.uncertainty == found.uncertainty == 0.1 and out.correlation.uncertainty == 0.1  # this formula: typically 10 % off
    assert out.correlation.name == found.correlation.name and "Teertstra" in out.correlation.source
    assert out.correlation.uncertainty_basis == found.correlation.uncertainty_basis and out.correlation.in_range
    assert set(out.limits) == {"perfect_fins", "exact_convective_tip", "bare_base", "air_capacity"} == set(found.limits)

    chosen = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s", air_temperature="20 degC", pressure="101325 Pa")
    assert not [row for row in chosen.assumptions if row.source == "default"]  # the same values, chosen: no longer assumptions
    assert chosen.resistance == pytest.approx(out.resistance, rel=SAME) and len(chosen.assumptions) == 3


def test_cautions_of_the_library_reach_the_answer(workspace):
    slow = ask(workspace, "cooling.heat_sink", heat_sink=SINK, channel_velocity="1 mm/s")
    found = heat_sink_estimate(library_sink(), channel_velocity=1e-3)
    assert found.flags and slow.flags == list(found.flags) and "outside the correlation's range" in slow.flags[0]  # Re* = 0.0203, range 0.1 to 175
    assert not slow.correlation.in_range and slow.correlation.flags == list(found.correlation.flags)
    assert slow.correlation.validity == {"Re*": [0.1, 175.0]} and slow.correlation.inputs["Re*"] == pytest.approx(0.02034, rel=1e-3)
    assert "Read 'flags' before quoting it: 1 caution." in slow.text

    hot = ask(workspace, "cooling.heat_sink", heat_sink=SINK, base_temperature="1300 K", air_temperature="1100 K")
    found = heat_sink_estimate(library_sink(), base_temperature=1300.0, air_temperature=1100.0)
    assert hot.flags == list(found.flags) and any("air properties at 1200 K are outside" in flag for flag in hot.flags)

    stubby = ask(workspace, "cooling.heat_sink", heat_sink={**SINK, "fin_height": "2 mm"}, power="1 W")
    assert stubby.flags == list(heat_sink_estimate(library_sink(fin_height=0.002), power=1.0).flags) and "doubtful" in stubby.flags[0]


def test_a_base_colder_than_the_air_is_said_in_words_that_fit(workspace):
    """The library takes a cold plate as it takes a hot one: the heat then flows from the air into the base."""
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, base_temperature="280 K", flow_rate="36 m^3/h")
    passed_on(out, heat_sink_estimate(library_sink(), base_temperature=280.0, flow_rate=0.01))
    assert out.power < 0 and out.base_temperature_rise == pytest.approx(280.0 - T_AIR, rel=SAME) and out.air_temperature_rise < 0  # measured: -34.33 W, -13.15 K
    assert "A base at 6.85 °C, 13.1 K below the air at 20 °C, takes up 34.3 W." in out.text and "; it leaves 2.84 K colder." in out.text
    assert "-" not in out.text  # no minus sign is left in the sentences; the numbers keep theirs


# --------------------------------------------------------------------------- the heat sink with a fan curve
def test_a_fan_curve_gives_the_flow_at_which_the_fan_meets_the_fins(workspace):
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", fan_curve=FAN)
    sink, entering = library_sink(), air(T_AIR, P_AIR)
    point = fan_operating_point(FAN_SI, lambda flow: heat_sink_pressure_drop(sink, flow, entering))
    assert out.fan.flow_rate == pytest.approx(point.flow_rate, rel=SAME) and out.fan.pressure == pytest.approx(point.pressure, rel=SAME)
    assert out.fan.air_power == pytest.approx(point.air_power, rel=SAME) and out.fan.flags == list(point.flags) == []
    # measured: 0.0122885 m^3/s, 15.4231 Pa. Before the friction between the fins was made continuous from Re 2300 to 4000 (this
    # point is at Re 3279): 0.0127779 m^3/s, 14.4442 Pa
    assert out.fan.flow_rate == pytest.approx(0.012288, rel=1e-4) and out.fan.pressure == pytest.approx(15.423, rel=1e-4)
    assert out.fan.pressure == pytest.approx(SHUT_OFF * (1 - out.fan.flow_rate / FREE_FLOW), rel=CROSSING)  # on the straight fan line; measured: 2e-16 off
    assert out.fan.air_power == pytest.approx(out.fan.flow_rate * out.fan.pressure, rel=SAME)  # 0.18953 W
    passed_on(out, heat_sink_estimate(sink, power=50.0, flow_rate=point.flow_rate))  # the estimate is the library's at that flow
    assert out.flow_rate == pytest.approx(point.flow_rate, rel=SAME) and out.regime == "forced, transition"
    assert out.duct_flow_rate is None and out.bypass_fraction is None  # no duct larger than the fins: all the air of the fan between them
    # the fins warm the air, which makes it thinner and stickier; between Re 2300 and 4000 the stickier air loses more, so the
    # estimate's own pressure drop at that flow is a little above the fan's: measured 15.723 Pa against 15.423 Pa, +1.95 %
    # (before the friction was made continuous: 14.192 Pa against 14.444 Pa, -1.74 %)
    assert 0 < out.pressure_drop / out.fan.pressure - 1 < 0.03
    said = " ".join(row.text for row in out.assumptions)
    for words in ("found for air as it enters", "(15.7 Pa)", "(15.4 Pa)", "smooth line through its 2 points", "nothing else stands in its way"):
        assert words in said, words
    assert "at which the fan meets the fins, at 15.4 Pa on its curve" in out.text and chars(out) < AIM_CHARS  # measured: 3397 characters

    alone = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK)  # the other command, asked for the same crossing
    assert (alone.flow_rate, alone.pressure, alone.air_power) == pytest.approx((out.fan.flow_rate, out.fan.pressure, out.fan.air_power), rel=SAME)


def test_a_fan_in_a_duct_larger_than_the_fins_meets_the_fins_at_the_part_that_passes_between_them(workspace):
    """A duct 140 mm wide and 40 mm high around fins 100 mm wide and 30 mm high. The fan sees the pressure drop of the fins at
    the flow that passes between them, and its own flow is all the air in the duct."""
    duct = {"duct_width": "140 mm", "duct_height": "40 mm"}
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", fan_curve=FAN, **duct)
    sink, entering = library_sink(), air(T_AIR, P_AIR)
    point = fan_operating_point(FAN_SI, lambda flow: bypass_split(sink, flow, entering, duct_width=0.14, duct_height=0.04).pressure_drop)
    assert (out.fan.flow_rate, out.fan.pressure) == pytest.approx((point.flow_rate, point.pressure), rel=SAME)
    assert out.fan.flow_rate == pytest.approx(0.016834, rel=1e-4) and out.fan.pressure == pytest.approx(6.3319, rel=1e-4)  # measured: 0.0168340 m^3/s, 6.33192 Pa
    assert out.fan.pressure == pytest.approx(SHUT_OFF * (1 - out.fan.flow_rate / FREE_FLOW), rel=CROSSING)  # on the straight fan line; measured: 7e-16 off
    passed_on(out, heat_sink_estimate(sink, power=50.0, flow_rate=point.flow_rate, duct_width=0.14, duct_height=0.04))
    assert out.duct_flow_rate == pytest.approx(out.fan.flow_rate, rel=SAME) and out.flow_rate == pytest.approx(out.duct_flow_rate * (1 - out.bypass_fraction), rel=SAME)
    assert out.bypass_fraction == pytest.approx(0.64387, rel=1e-4) and out.regime == "forced, laminar"  # 0.005995 of 0.016834 m^3/s between the fins
    alone = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", fan_curve=FAN)  # the same fan, all its air between the fins
    assert out.resistance > alone.resistance and out.base_temperature_rise == pytest.approx(21.596, rel=1e-4) and alone.base_temperature_rise == pytest.approx(16.570, rel=1e-4)
    said = " ".join(row.text for row in out.assumptions)
    for words in ("Of the air in the duct (140 x 40 mm at the fins), 64 % passes around the fins", "Simons & Schmidt", "Friction around the fins is left out",
                  "Part of the air of the fan passes around the fins", "nothing else stands in its way", "(6.23 Pa)", "(6.33 Pa)"):
        assert words in said, words
    assert "of the 0.01683 m³/s in the duct, 64 % passes around them" in out.text and "The flow in the duct is the flow at which the fan meets the fins" in out.text
    assert chars(out) < AIM_CHARS  # measured: 4071 characters

    point_alone = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK, **duct)  # the other command, asked for the same crossing
    assert (point_alone.flow_rate, point_alone.pressure) == pytest.approx((out.fan.flow_rate, out.fan.pressure), rel=SAME)
    split = bypass_split(sink, point.flow_rate, entering, duct_width=0.14, duct_height=0.04)
    assert point_alone.bypass_fraction == pytest.approx(split.bypass_fraction, rel=SAME) and split.pressure_drop == pytest.approx(point.pressure, rel=CROSSING)
    assert point_alone.bypass_fraction == pytest.approx(0.64154, rel=1e-4)  # for air as it enters; the estimate above warms it: 0.64387
    assert "in a duct that lets 64 % of the air pass around the fins" in point_alone.system and point_alone.system in point_alone.text
    assert "Part of the air of the fan passes around the fins" in " ".join(row.text for row in point_alone.assumptions)
    fitted = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK, **NO_ROOM)  # a duct the size of the fins: as without one
    assert fitted == ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK) and fitted.bypass_fraction is None


def test_a_small_heat_source_is_said_in_the_answer(workspace):
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s", source_width="30 mm", source_length="20 mm")
    whole = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s")
    assert out.spreading_resistance == pytest.approx(0.14546, rel=1e-4) and out.resistance == pytest.approx(whole.resistance + out.spreading_resistance, rel=SAME)
    assert out.base_temperature_rise == pytest.approx(whole.base_temperature_rise + 50.0 * out.spreading_resistance, rel=SAME)  # 28.86 K against 21.59 K
    assert "0.577 K/W, from the underside of the base to the entering air, of which 0.145 K/W is the spreading from the heat source into the base" in out.text
    assert "spreading" not in whole.text and "The heat enters the base over 30 x 20 mm, in the middle of the base" in out.assumptions[1].text
    assert out.film_coefficient == whole.film_coefficient and out.pressure_drop == whole.pressure_drop  # the fins and the air are as they were


def test_in_a_duct_the_air_between_the_fins_can_be_the_slower(workspace):
    """Without a duct the fins narrow the way of the air, which is then faster between them than in front of them: 2.58 m/s
    from 2 m/s. In a duct 140 mm wide and 40 mm high two thirds of the air pass around the fins, and what passes between them
    is slower than the air in the duct. The description of channel_velocity said that it is the higher of the two."""
    duct = {"duct_width": "140 mm", "duct_height": "40 mm"}
    alone = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s")
    ducted = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", approach_velocity="2 m/s", **duct)
    assert alone.channel_velocity == pytest.approx(2.5806, rel=1e-4) and ducted.channel_velocity == pytest.approx(1.6327, rel=1e-4)
    assert ducted.bypass_fraction == pytest.approx(0.66107, rel=1e-4) and ducted.duct_flow_rate == pytest.approx(2.0 * 0.14 * 0.04, rel=SAME)
    between = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", channel_velocity="2.5 m/s", **duct)
    assert between.channel_velocity == pytest.approx(2.5, rel=SAME) and between.duct_flow_rate / (0.14 * 0.04) == pytest.approx(2.9232, rel=1e-4)  # m/s in the duct
    said = get_command("cooling.heat_sink").input_model.model_fields["channel_velocity"].description
    assert said.startswith("A fan, by the speed of the air between the fins: ") and "higher" not in said and "in front" not in said


#: The heat sink in one unit, then a duct the size of its fins and a heat source the size of its base in another: (the sizes of
#: the heat sink, its side again, its fin height again). '4 in' is 0.1016 m and '10.16 cm' is 0.10160000000000001 m.
OTHER_UNITS = {
    "inches, then cm": ({"base_width": "4 in", "length": "4 in", "fin_height": "1.2 in"}, "10.16 cm", "3.048 cm"),
    "cm, then inches": ({"base_width": "10.16 cm", "length": "10.16 cm", "fin_height": "3.048 cm"}, "4 in", "1.2 in"),
    "mm, then inches": ({"base_width": "76.2 mm", "length": "76.2 mm", "fin_height": "25.4 mm"}, "3 in", "1 in"),
    "inches, then mm": ({"base_width": "3 in", "length": "3 in", "fin_height": "1 in"}, "76.2 mm", "25.4 mm"),
}


@pytest.mark.parametrize("case", list(OTHER_UNITS))
def test_the_size_of_the_heat_sink_in_another_unit_is_no_duct_and_no_heat_source(workspace, case):
    """The same size written in another unit can be one float away. It is still the size of the heat sink: no duct and no
    heat source, every field as without them. Before, the larger float was a duct with 'a room of 6.94e-15 mm' and a caution,
    or a heat source 'larger than the base', and the smaller one a duct 'narrower than the base'."""
    sizes, side, height = OTHER_UNITS[case]
    sink = {**SINK, **sizes}
    duct, source = {"duct_width": side, "duct_height": height}, {"source_width": side, "source_length": side}
    read = get_command("cooling.heat_sink").input_model.model_validate({"heat_sink": sink, **duct, **source})
    assert (read.duct_width, read.duct_height) != (read.heat_sink.base_width, read.heat_sink.fin_height)  # not the same floats: that is the case
    plain = ask(workspace, "cooling.heat_sink", heat_sink=sink, power="50 W", flow_rate="36 m^3/h")
    assert plain.bypass_fraction is None and plain.duct_flow_rate is None and plain.spreading_resistance == 0.0 and plain.flags == []
    for same in (duct, source, {**duct, **source}):
        assert ask(workspace, "cooling.heat_sink", heat_sink=sink, power="50 W", flow_rate="36 m^3/h", **same) == plain, same
    point = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=sink)
    assert ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=sink, **duct) == point and point.bypass_fraction is None


def test_a_caution_of_the_fan_point_is_a_caution_of_the_estimate(workspace):
    """A fan whose curve dips to 1 Pa at 0.004 m^3/s, where the fins need 3.4 Pa: the curves cross three times."""
    dip = [(0.0, 60.0), (0.004, 1.0), (0.008, 30.0), (0.012, 25.0), (0.02, 0.0)]
    out = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", fan_curve=dip)
    sink, entering = library_sink(), air(T_AIR, P_AIR)
    point = fan_operating_point(dip, lambda flow: heat_sink_pressure_drop(sink, flow, entering))
    assert point.flags and "more than once" in point.flags[0] and out.fan.flags == list(point.flags)
    assert out.fan.flow_rate == pytest.approx(point.flow_rate, rel=SAME) and out.fan.flow_rate > 0.012  # measured: 0.0147362 m^3/s, past the hump
    found = heat_sink_estimate(sink, power=50.0, flow_rate=point.flow_rate)
    passed_on(out, found)
    assert out.flags == [*found.flags, *point.flags] and "Read 'flags' before quoting it: 1 caution." in out.text  # the estimate itself has none here
    # air too hot for its property table is a caution of the estimate and of the fan point: said once
    hot = ask(workspace, "cooling.heat_sink", heat_sink=SINK, fan_curve=FAN, air_temperature="1100 K")
    assert hot.flags == hot.fan.flags == ["air properties at 1100 K are outside 250-1000 K"] and "1 caution." in hot.text


def test_short_fins_between_laminar_and_turbulent_are_a_caution_and_no_stall_of_the_fan(workspace):
    """Six fins 20 mm long, 1.5 hydraulic diameters: between Re 2300 and 4000 their pressure drop falls as the flow rises (the
    library says why). A fan curve that only falls, with a flat stretch, meets it three times. Before, the one caution was
    'the fan can settle at a lower flow (stall)', and the estimate at a flow in that range had none."""
    short = {"base_width": "50 mm", "length": "20 mm", "fin_height": "25 mm", "fin_thickness": "0.5 mm", "fin_count": 6, "conductivity": 200.0}
    sink = PlateFinHeatSink(base_width=0.05, length=0.02, fin_height=0.025, fin_thickness=5e-4, fin_count=6, conductivity=200.0)
    flat = [[0, 4.0], [0.0029, 1.56], [0.0053, 1.47], [0.0064, 0.0]]
    out = ask(workspace, "cooling.heat_sink", heat_sink=short, power="5 W", fan_curve=flat)
    passed_on(out, heat_sink_estimate(sink, power=5.0, flow_rate=out.fan.flow_rate))
    assert out.fan.flow_rate == pytest.approx(0.005246, rel=1e-3) and out.reynolds == pytest.approx(3830, rel=2e-3) and len(out.flags) == 3
    assert out.flags[0].startswith("the flow is between laminar and turbulent (Re 3830) and the fins are only 1.5 hydraulic diameters long")
    assert out.flags[0].endswith("the pressure drop is not reliable here") and "more than once" in out.flags[1]
    assert out.flags[2] == ("between the crossings the system loses less pressure as the flow rises (0.002982 to 0.005181 m^3/s): "
                            "the curves can cross more than once because of that, without a stall of the fan")
    assert out.fan.flags == out.flags[1:] and "Read 'flags' before quoting it: 3 cautions." in out.text
    # with little heat the air between the fins stays cold and is past the range at that flow (Re 4044): the estimate has no
    # caution of its own, and the fan point still says that the fins are the cause
    cool = ask(workspace, "cooling.heat_sink", heat_sink=short, power="0.1 W", fan_curve=flat)
    assert cool.reynolds == pytest.approx(4044, rel=2e-3) and cool.flags == out.flags[1:] and "2 cautions." in cool.text
    point = ask(workspace, "cooling.fan_point", fan_curve=flat, heat_sink=short)
    assert point.flags == out.flags[1:] and point.flow_rate == pytest.approx(out.fan.flow_rate, rel=SAME) and "2 cautions." in point.text
    assert "a system that loses less pressure as the flow rises" in get_command("cooling.fan_point").output_model.model_fields["flags"].description
    by_flow = ask(workspace, "cooling.heat_sink", heat_sink=short, flow_rate=0.004)  # no fan curve: the estimate's own caution
    assert by_flow.reynolds == pytest.approx(3087, rel=2e-3) and len(by_flow.flags) == 1 and "not reliable" in by_flow.flags[0]


def test_a_fan_that_meets_short_fins_once_where_their_pressure_drop_falls_is_a_caution_in_both_commands(workspace):
    """The fan line from 10 Pa to 0.00375 m^3/s meets the six short fins once, at 0.0031598 m^3/s and 1.5739 Pa: Re 2439 for
    the air as it enters, where the pressure drop of these fins falls as the flow rises. Before, cooling.fan_point answered
    it with no flags. So did cooling.heat_sink once the fins warm the air: with 12 W and 25 W the estimate is at Re 2162 and
    1916 (measured), laminar, where it has no caution of its own for the pressure drop, although the flow was found where
    that pressure drop is not reliable."""
    short = {"base_width": "50 mm", "length": "20 mm", "fin_height": "25 mm", "fin_thickness": "0.5 mm", "fin_count": 6, "conductivity": 200.0}
    sink, entering = PlateFinHeatSink(base_width=0.05, length=0.02, fin_height=0.025, fin_thickness=5e-4, fin_count=6, conductivity=200.0), air(T_AIR, P_AIR)
    line = [[0, 10.0], [0.00375, 0]]
    falls = ("the system loses less pressure as the flow rises at this point: a real resistance loses more at a higher flow, "
             "so the system curve is not reliable here, and neither is the point found on it")
    library = fan_operating_point(line, lambda flow: heat_sink_pressure_drop(sink, flow, entering))
    assert library.flags == (falls,)
    point = ask(workspace, "cooling.fan_point", fan_curve=line, heat_sink=short)
    assert (point.flow_rate, point.pressure) == pytest.approx((library.flow_rate, library.pressure), rel=SAME)
    assert point.flow_rate == pytest.approx(0.0031598, rel=1e-4) and point.pressure == pytest.approx(1.5739, rel=1e-4)
    assert point.flags == [falls] and "Read 'flags' before quoting it: 1 caution." in point.text
    for power, reynolds, regime, own in (("0.2 W", 2431, "forced, transition", "the pressure drop is not reliable here"),
                                         ("12 W", 2162, "forced, laminar", "outside the correlation's range"), ("25 W", 1916, "forced, laminar", "outside the correlation's range")):
        out = ask(workspace, "cooling.heat_sink", heat_sink=short, power=power, fan_curve=line)
        passed_on(out, heat_sink_estimate(sink, power=float(power.split()[0]), flow_rate=library.flow_rate))
        assert out.reynolds == pytest.approx(reynolds, rel=2e-3) and out.regime == regime
        assert out.fan.flags == [falls] and len(out.flags) == 2 and own in out.flags[0] and out.flags[1] == falls
        assert "Read 'flags' before quoting it: 2 cautions." in out.text
    # in a duct larger than the fins the fan is set against the fins at the part of its air that passes between them: the same caution
    ducted = ask(workspace, "cooling.fan_point", fan_curve=[[0, 10.0], [0.0075, 0]], heat_sink=short, duct_width="70 mm", duct_height="30 mm")
    assert ducted.flow_rate == pytest.approx(0.0063466, rel=1e-4) and ducted.bypass_fraction == pytest.approx(0.45110, rel=1e-4)  # 0.003484 m^3/s between the fins, Re 2689
    assert ducted.flags == [falls]
    # and fins that lose more pressure at every higher flow are told nothing, between laminar and turbulent too (Re 3279)
    assert ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK).flags == []


# --------------------------------------------------------------------------- the fan point: closed forms
def test_a_straight_fan_curve_meets_a_square_law_system_at_the_golden_section(workspace):
    """The fan gives p0 (1 - Q/Qm). A system that would need all of p0 at the fan's free flow Qm is p0 (Q/Qm)^2. They are equal
    where x = Q/Qm solves x^2 + x - 1 = 0: x = (sqrt(5) - 1) / 2 = 0.618034, and the pressure is p0 x^2 = p0 (3 - sqrt(5)) / 2."""
    out = ask(workspace, "cooling.fan_point", fan_curve=FAN, system={"pressure": "40 Pa", "flow": "72 m^3/h"})
    x = (math.sqrt(5) - 1) / 2
    assert out.flow_rate == pytest.approx(FREE_FLOW * x, rel=CROSSING)  # 0.01236068 m^3/s; measured: 1.1e-16 off
    assert out.pressure == pytest.approx(SHUT_OFF * (3 - math.sqrt(5)) / 2, rel=CROSSING)  # 15.27864 Pa; measured: 0 off
    assert out.air_power == pytest.approx(FREE_FLOW * x * SHUT_OFF * x * x, rel=CROSSING)  # 0.1888544 W
    assert out.flags == []
    point = fan_operating_point(FAN_SI, system_curve(SHUT_OFF / FREE_FLOW**2))  # K = 1e5 Pa s^2/m^6
    assert (out.flow_rate, out.pressure, out.air_power) == pytest.approx((point.flow_rate, point.pressure, point.air_power), rel=SAME)
    assert out.text.startswith("The fan settles at 0.01236 m³/s and 15.3 Pa, against a system that drops 40 Pa at 0.02 m³/s")
    assert "189 mW" in out.text and out.system in out.text and chars(out) < AIM_CHARS  # measured: 806 characters


@pytest.mark.parametrize("system, flow, pressure", [
    # exponent 1, K = 20 / 0.01 = 2000 Pa s/m^3: 40 - 2000 Q = 2000 Q, so Q = 0.01 m^3/s and p = 20 Pa
    ({"pressure": 20.0, "flow": 0.01, "exponent": 1.0}, 0.01, 20.0),
    # exponent 2, K = 25 / 0.01^2 = 2.5e5: K Q^2 + 2000 Q - 40 = 0, so Q = (-2000 + sqrt(2000^2 + 160 K)) / (2 K) = 0.00926650 m^3/s, p = 21.4670 Pa
    ({"pressure": 25.0, "flow": 0.01}, (-2000.0 + math.sqrt(2000.0**2 + 160.0 * 2.5e5)) / 5e5, 40.0 - 2000.0 * (-2000.0 + math.sqrt(2000.0**2 + 160.0 * 2.5e5)) / 5e5),
    # nothing in the way: the fan runs at its free flow
    ({"pressure": 0.0, "flow": 0.01}, FREE_FLOW, 0.0),
])
def test_a_straight_fan_curve_meets_other_systems_where_the_algebra_says(workspace, system, flow, pressure):
    out = ask(workspace, "cooling.fan_point", fan_curve=FAN_SI, system=system)
    assert out.flow_rate == pytest.approx(flow, rel=CROSSING)  # measured: 0 off in all three
    assert out.pressure == pytest.approx(pressure, rel=CROSSING, abs=1e-9)  # measured: at most 1.7e-16 off; abs for the pressure that is 0
    assert out.air_power == pytest.approx(flow * pressure, rel=CROSSING, abs=1e-9)
    point = fan_operating_point(FAN_SI, system_curve(system["pressure"] / system["flow"] ** system.get("exponent", 2.0), system.get("exponent", 2.0)))
    assert (out.flow_rate, out.pressure) == pytest.approx((point.flow_rate, point.pressure), rel=SAME, abs=1e-12) and out.flags == list(point.flags)


def test_the_fan_curve_and_the_system_take_units(workspace):
    plain = ask(workspace, "cooling.fan_point", fan_curve=FAN_SI, system={"pressure": 25.0, "flow": 0.01})
    for curve, system in (([[0, "40 Pa"], ["72 m^3/h", 0]], {"pressure": "25 Pa", "flow": "36 m^3/h"}),
                          ([["0 l/s", "0.4 mbar"], ["20 l/s", "0 Pa"]], {"pressure": "0.25 hPa", "flow": "600 l/min", "exponent": 2})):
        out = ask(workspace, "cooling.fan_point", fan_curve=curve, system=system)
        assert (out.flow_rate, out.pressure) == pytest.approx((plain.flow_rate, plain.pressure), rel=1e-9)  # measured: at most 2.3e-16
    wrong = refusal(workspace, "cooling.fan_point", UnitError, fan_curve=[[0, "40 Pa"], ["72 m^3", 0]], system={"pressure": 25.0, "flow": 0.01})
    assert "fan_curve[1][0]" in wrong.message and "number in m^3/s" in wrong.hint
    wrong = refusal(workspace, "cooling.fan_point", UnitError, fan_curve=FAN, system={"pressure": "25 W", "flow": 0.01})
    assert "system.pressure" in wrong.message and "number in Pa" in wrong.hint and "'40 Pa'" in wrong.hint


def test_a_heat_sink_as_the_system_is_the_pressure_drop_of_its_fins(workspace):
    out = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK, air_temperature="40 degC", pressure="80 kPa")
    sink, entering = library_sink(), air(313.15, 80e3)
    point = fan_operating_point(FAN_SI, lambda flow: heat_sink_pressure_drop(sink, flow, entering))
    assert (out.flow_rate, out.pressure, out.air_power) == pytest.approx((point.flow_rate, point.pressure, point.air_power), rel=SAME)
    assert out.pressure == pytest.approx(heat_sink_pressure_drop(sink, out.flow_rate, entering), rel=CROSSING)  # the fins drop what the fan gives; measured: 0 off
    usual = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK)
    # The thin warm air stays laminar between these fins (Re 2252), where it is the stickiness of the air that costs pressure and
    # not its weight; the usual air is between laminar and turbulent (Re 3279) and loses a little less. Measured: 0.012013
    # against 0.012288 m^3/s. Before the friction was made continuous the thin air was past a step at Re 2300: 0.013703 against 0.012778.
    assert out.flow_rate == pytest.approx(0.012013, rel=1e-4) and usual.flow_rate == pytest.approx(0.012288, rel=1e-4)
    assert out.bypass_fraction is None and usual.bypass_fraction is None
    assert "15 fins, 5.54 mm apart, 30 mm high and 100 mm long" in out.system and "40 °C" in out.system and "80 kPa" in out.system
    said = " ".join(row.text for row in out.assumptions)
    assert "nothing else stands in its way" in said and "cooling.heat_sink with the same fan_curve adds the heat" in said
    assert not [row for row in out.assumptions if row.source == "default"] and len(out.assumptions) == 2  # the air was chosen
    defaults = [row.text for row in usual.assumptions if row.source == "default"]  # and here it was not
    assert len(defaults) == 2 and "20 °C (the default)" in defaults[0] and "101.3 kPa (the default, sea level)" in defaults[1]
    assert "the fan curve has to be for the same air" in defaults[1]
    # the pressure drop does not depend on the material: another conductivity or a library material, the same point, and no row about it
    for made_of in ({"conductivity": "50 W/(m*K)"}, {"conductivity": None, "material": "copper"}):
        other = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink={**SINK, **made_of})
        assert other.flow_rate == pytest.approx(usual.flow_rate, rel=SAME) and not [row for row in other.assumptions if row.topic == "material"]
    hot = ask(workspace, "cooling.fan_point", fan_curve=FAN, heat_sink=SINK, air_temperature="1100 K")
    assert hot.flags == ["air properties at 1100 K are outside 250-1000 K"] == list(air(1100.0, P_AIR).flags) and "Read 'flags'" in hot.text


def test_a_fan_with_a_stall_dip_says_that_it_can_settle_lower(workspace):
    dip = [(0.0, 60.0), (0.002, 10.0), (0.004, 45.0), (0.006, 40.0), (0.01, 0.0)]
    out = ask(workspace, "cooling.fan_point", fan_curve=dip, system={"pressure": 32.0, "flow": 0.004, "exponent": 1.0})  # 8000 Q: above the dip, below the hump
    point = fan_operating_point(dip, system_curve(8000.0, 1.0))
    assert (out.flow_rate, out.pressure) == pytest.approx((point.flow_rate, point.pressure), rel=SAME)  # measured: 0.0053104 m^3/s, 42.483 Pa
    assert out.flow_rate > 0.004 and out.flags == list(point.flags) and "more than once" in out.flags[0] and "stall" in out.flags[0]
    assert "Read 'flags' before quoting it: 1 caution." in out.text


def test_a_fan_curve_that_starts_above_no_flow_keeps_its_first_pressure_below_it(workspace):
    """The library holds the first pressure down to no flow. A system so tight that it meets the fan there: K Q^2 = 40 Pa with
    K = 1e5 Pa / (0.01 m^3/s)^2 = 1e9, so Q = sqrt(40 / 1e9) = 2e-4 m^3/s, below the first point of the curve at 5e-3."""
    out = ask(workspace, "cooling.fan_point", fan_curve=[[0.005, 40.0], [0.02, 0.0]], system={"pressure": 1e5, "flow": 0.01})
    assert out.flow_rate == pytest.approx(math.sqrt(40.0 / 1e9), rel=CROSSING) and out.pressure == pytest.approx(40.0, rel=CROSSING)  # measured: 0 and 0 off
    assert "Below its first point the fan keeps the pressure of that point." in out.assumptions[0].text
    from_zero = ask(workspace, "cooling.fan_point", fan_curve=FAN_SI, system={"pressure": 1e5, "flow": 0.01})
    assert "Below its first point" not in from_zero.assumptions[0].text  # nothing to say when the curve starts at no flow


def test_curves_that_do_not_meet_are_refused_with_the_reason(workspace):
    short = refusal(workspace, "cooling.fan_point", fan_curve=[[0, "40 Pa"], ["72 m^3/h", "35 Pa"]], system={"pressure": "10 Pa", "flow": "72 m^3/h"})
    assert short.code == "no_operating_point" and "do not cross" in short.message and "extend the fan curve to zero pressure" in short.hint
    weak = refusal(workspace, "cooling.fan_point", fan_curve=[[0, 0], ["72 m^3/h", 0]], system={"pressure": "10 Pa", "flow": "72 m^3/h"})
    assert weak.code == "no_operating_point" and "weaker than the system at every flow" in weak.hint
    with pytest.raises(InputError) as theirs:  # both are the library's refusals, word for word
        fan_operating_point([(0.0, 40.0), (0.02, 35.0)], system_curve(10.0 / 0.02**2))
    assert (short.code, short.message, short.hint) == (theirs.value.code, theirs.value.message, theirs.value.hint)
    through_fins = refusal(workspace, "cooling.heat_sink", heat_sink=SINK, power="50 W", fan_curve=[[0, "40 Pa"], ["36 m^3/h", "38 Pa"]])
    assert through_fins.code == "no_operating_point" and "extend the fan curve" in through_fins.hint


# --------------------------------------------------------------------------- refusals and wrong input, by name
def test_what_is_not_built_is_refused_by_name(workspace):
    lying = refusal(workspace, "cooling.heat_sink", NotSupportedError, heat_sink=SINK, power="10 W", orientation="horizontal")
    assert lying.code == "fin_orientation_not_supported" and "'horizontal'" in lying.message and "upright" in lying.message
    assert "fan" in lying.hint and "electronics cooling study" in lying.hint
    blown = ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="10 W", flow_rate=0.01, orientation="horizontal")  # a fan does not care
    assert blown.resistance == pytest.approx(ask(workspace, "cooling.heat_sink", heat_sink=SINK, power="10 W", flow_rate=0.01).resistance, rel=SAME)
    series = refusal(workspace, "cooling.fan_point", NotSupportedError, fan_curve=FAN, heat_sink=SINK, system={"pressure": 10.0, "flow": 0.01})
    assert series.code == "series_resistance_not_supported" and "in series" in series.message and "system alone" in series.hint
    closed_in = refusal(workspace, "cooling.heat_sink", NotSupportedError, heat_sink=SINK, power="10 W", duct_width="140 mm")
    assert closed_in.code == "duct_in_still_air_not_supported" and "in still air is not built" in closed_in.message and "give a fan" in closed_in.hint
    speck = refusal(workspace, "cooling.heat_sink", NotSupportedError, heat_sink=SINK, power="10 W", source_width="0.4 mm")  # under 100 mm / 200
    assert speck.code == "tiny_heat_source_not_supported" and "under 1/200 of the side of the base is not built" in speck.message and "conduction study" in speck.hint


HEAT_SINK_MISTAKES = {  # the mistake: (arguments on top of the heat sink, code, words of the message, words of the hint)
    "two ways of moving the air": ({"power": 10.0, "flow_rate": 0.01, "channel_velocity": 2.0}, "bad_value", "flow_rate, channel_velocity are given together",
                                   "none of them for still air"),
    "a fan curve and a speed": ({"power": 10.0, "fan_curve": FAN, "approach_velocity": 2.0}, "bad_value", "approach_velocity, fan_curve are given together", "give one of"),
    "still air and nothing that warms it": ({}, "missing_value", "in still air the estimate needs power or base_temperature", "'10 W'"),
    "power and base temperature": ({"power": 10.0, "base_temperature": 350.0}, "bad_value", "power and base_temperature are both given", "give the power to get"),
    "surroundings without an emissivity": ({"power": 10.0, "surroundings_temperature": 300.0}, "missing_value", "counts only with emissivity", "give emissivity"),
    "more power than a heat sink can take": ({"power": "5 MW"}, "no_solution", "more than 2000 K above the air", "check the power and the dimensions"),
    "surroundings hotter than the base": ({"base_temperature": "30 degC", "emissivity": 0.9, "surroundings_temperature": "400 degC"}, "no_solution",
                                          "radiation from the surroundings exceeds the convective cooling", "check surroundings_temperature"),
    "a fan curve that runs backwards": ({"power": 10.0, "fan_curve": [["72 m^3/h", 0], [0, "40 Pa"]]}, "bad_value", "flows must be increasing", "by rising flow"),
    "a fan curve of one point": ({"power": 10.0, "fan_curve": [[0, "40 Pa"]]}, "invalid_input", "fan_curve: List should have at least 2 items", "'fan_curve' takes"),
    "a fan curve point of three numbers": ({"power": 10.0, "fan_curve": [[0, 40, 3], [0.02, 0]]}, "invalid_input", "fan_curve[0]", "'fan_curve[0]' takes"),
    "a negative power": ({"power": "-5 W"}, "invalid_input", "power: Input should be greater than 0", "'power' takes"),
    "an emissivity above one": ({"power": 10.0, "emissivity": 1.5}, "invalid_input", "emissivity: Input should be less than or equal to 1", "above 0 and up to 1"),
    "a way to stand that does not exist": ({"power": 10.0, "orientation": "sideways"}, "invalid_input",
                                           "orientation: Input should be 'vertical' or 'horizontal'", "'orientation' takes"),
    "an argument that does not exist": ({"power": 10.0, "fluid": "water"}, "invalid_input", "fluid: Extra inputs are not permitted", "the arguments of 'cooling.heat_sink' are"),
    "air hotter than anything solid": ({"power": 10.0, "air_temperature": "5000 K"}, "invalid_input", "5000 K is above 4000 K", "'air_temperature' takes"),
    "a duct narrower than the base": ({"flow_rate": 0.01, "duct_width": "50 mm"}, "bad_value", "the duct is narrower than the base", "at least base_width"),
    "a duct lower than the fins, with a fan curve": ({"fan_curve": FAN, "duct_height": "10 mm"}, "bad_value", "the duct is lower than the fins", "at least fin_height"),
    "a heat source larger than the base": ({"power": 10.0, "source_width": "200 mm"}, "bad_value", "the heat source is larger than the base", "along base_width"),
    "a heat source that reaches beyond the base": ({"power": 10.0, "source_width": "30 mm", "source_offset": ["40 mm", 0]}, "bad_value",
                                                   "the heat source reaches beyond the base", "make the source smaller or move it"),
    "a place without a heat source": ({"power": 10.0, "source_offset": ["10 mm", 0]}, "missing_value", "source_offset is given without a heat source",
                                      "give source_width or source_length"),
    "a place of three numbers": ({"power": 10.0, "source_width": "30 mm", "source_offset": [0, 0, 0]}, "invalid_input",
                                 "source_offset: List should have at most 2 items", "'source_offset' takes"),
    "a duct of no width": ({"flow_rate": 0.01, "duct_width": 0}, "invalid_input", "duct_width: Input should be greater than 0", "'duct_width' takes"),
}


@pytest.mark.parametrize("mistake", list(HEAT_SINK_MISTAKES))
def test_a_wrong_estimate_request_is_an_input_error_with_a_hint(workspace, mistake):
    args, code, message, hint = HEAT_SINK_MISTAKES[mistake]
    wrong = refusal(workspace, "cooling.heat_sink", heat_sink=SINK, **args)
    assert wrong.code == code and message in wrong.message and wrong.hint and hint in wrong.hint, (wrong.code, wrong.message, wrong.hint)


def test_a_heat_sink_that_cannot_be_built_is_an_input_error_with_a_hint(workspace):
    for command, more in (("cooling.heat_sink", {"power": 10.0}), ("cooling.fan_point", {"fan_curve": FAN})):  # the same object in both commands
        solid = refusal(workspace, command, heat_sink={**SINK, "fin_thickness": "8 mm"}, **more)  # 15 x 8 mm = 120 mm of fins on 100 mm
        assert solid.code == "bad_value" and "the fins fill the whole base" in solid.message
        assert "15 fins of 8 mm" in solid.hint and "100 mm wide" in solid.hint and "fewer or thinner fins" in solid.hint
        one = refusal(workspace, command, heat_sink={**SINK, "fin_count": 1}, **more)
        assert one.code == "invalid_input" and "heat_sink.fin_count" in one.message and "at least 2" in one.hint
        flat = refusal(workspace, command, heat_sink={**SINK, "fin_height": 0}, **more)
        assert flat.code == "invalid_input" and "heat_sink.fin_height" in flat.message
        pins = refusal(workspace, command, heat_sink={**SINK, "fins": "pin"}, **more)
        assert "heat_sink.fins: Extra inputs are not permitted" in pins.message and "fin_count" in pins.hint
    missing = refusal(workspace, "cooling.heat_sink", power=10.0)
    assert "heat_sink: Field required" in missing.message and "'base_width': '100 mm'" in missing.hint


FAN_POINT_MISTAKES = {
    "nothing to blow through": ({}, "missing_value", "neither heat_sink nor system is given", "{'pressure': '25 Pa', 'flow': '50 m^3/h'}"),
    "air for a system that has none": ({"system": {"pressure": 10.0, "flow": 0.01}, "air_temperature": 300.0, "pressure": 9e4}, "bad_value",
                                       "air_temperature, pressure count only with heat_sink", "leave air_temperature, pressure out"),
    "one air value for a system": ({"system": {"pressure": 10.0, "flow": 0.01}, "pressure": 9e4}, "bad_value", "pressure counts only with heat_sink", "leave pressure out"),
    "a duct for a system": ({"system": {"pressure": 10.0, "flow": 0.01}, "duct_width": "140 mm"}, "bad_value", "duct_width counts only with heat_sink", "leave duct_width out"),
    "a duct narrower than the base": ({"heat_sink": SINK, "duct_width": "50 mm"}, "bad_value", "the duct is narrower than the base", "at least base_width"),
    "an exponent beyond the square law": ({"system": {"pressure": 10.0, "flow": 0.01, "exponent": 3}}, "invalid_input",
                                          "system.exponent: Input should be less than or equal to 2", "from 1 to 2"),
    "a system known at no flow": ({"system": {"pressure": 10.0, "flow": 0}}, "invalid_input", "system.flow: Input should be greater than 0", "'system.flow' takes"),
    "a system that gives pressure": ({"system": {"pressure": -10.0, "flow": 0.01}}, "invalid_input", "system.pressure: Input should be greater than or equal to 0",
                                     "'system.pressure' takes"),
}


@pytest.mark.parametrize("mistake", list(FAN_POINT_MISTAKES))
def test_a_wrong_fan_point_request_is_an_input_error_with_a_hint(workspace, mistake):
    args, code, message, hint = FAN_POINT_MISTAKES[mistake]
    wrong = refusal(workspace, "cooling.fan_point", fan_curve=FAN, **args)
    assert wrong.code == code and message in wrong.message and wrong.hint and hint in wrong.hint, (wrong.code, wrong.message, wrong.hint)


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")  # SciPy says so before it refuses the absurd curve below
def test_a_fan_point_without_a_proper_fan_curve_is_an_input_error(workspace):
    system = {"pressure": 10.0, "flow": 0.01}
    none = refusal(workspace, "cooling.fan_point", system=system)
    assert "fan_curve: Field required" in none.message and "[[0, '40 Pa'], ['36 m^3/h', '25 Pa'], ['72 m^3/h', 0]]" in none.hint
    backwards = refusal(workspace, "cooling.fan_point", fan_curve=[[0.02, 0], [0, 40]], system=system)
    assert backwards.code == "bad_value" and "flows must be increasing and not negative" in backwards.message and "by rising flow" in backwards.hint
    negative = refusal(workspace, "cooling.fan_point", fan_curve=[[-0.01, 50], [0.02, 0]], system=system)
    assert negative.code == "bad_value" and "not negative" in negative.message and "starting at zero flow or above" in negative.hint
    one = refusal(workspace, "cooling.fan_point", fan_curve=[[0, 40]], system=system)
    assert one.code == "invalid_input" and "at least 2 items" in one.message
    # numbers far from any fan: an input error with a hint, not a crash of the search
    absurd = refusal(workspace, "cooling.fan_point", fan_curve=[[0, 1e300], [1e-300, 0]], system={"pressure": 1e300, "flow": 1e-3})
    assert absurd.code == "bad_value" and "could not be compared" in absurd.message and "flows are numbers in m^3/s and pressures in Pa" in absurd.hint
    no_flow = refusal(workspace, "cooling.fan_point", fan_curve=FAN, system={"pressure": 10.0, "flow": 1e-200})  # 1e-200 squared is 0 to a computer
    assert no_flow.code == "bad_value" and "1e-200 m^3/s is too small a flow" in no_flow.message and "'flow': '50 m^3/h'" in no_flow.hint


# --------------------------------------------------------------------------- the commands as the interfaces see them
def test_both_commands_are_short_read_only_and_described():
    jsonschema = pytest.importorskip("jsonschema")
    found = load_commands()  # no list names them: the module is found in fea/commands
    for name in COMMANDS:
        spec = get_command(name)
        assert found[name] is spec and spec.handler.__module__ == "fea.commands.cooling"
        assert spec.summary.endswith(".") and len(spec.summary) < 120 and spec.summary.count(". ") == 0, (name, spec.summary)
        assert spec.description and len(spec.description) < 1000, name  # measured: 925 and 689 characters
        assert spec.read_only and not spec.long_running and not spec.gpu and not spec.exclusive and not spec.is_destructive, name
        assert spec.tags == ("cooling",), name
        given, _ = command_schemas(spec, titles=False)  # what a model reads in a tool list
        assert len(json.dumps(given, separators=(",", ":"))) < 8_000, name  # the bound of the other short commands; measured: 7968 and 5711 characters
        for model, mode in ((spec.input_model, "validation"), (spec.output_model, "serialization")):
            schema = model.model_json_schema(mode=mode)
            jsonschema.Draft202012Validator.check_schema(schema)
            for piece in (schema, *schema.get("$defs", {}).values()):  # the arguments, and the fields of the objects inside them
                if mode == "validation":
                    for field, prop in piece.get("properties", {}).items():
                        assert prop.get("description"), f"{name}: {field} has no description"


def test_every_number_says_its_unit():
    """Arguments say the unit a bare number is in and show text with units; the numbers of an answer name their SI unit."""
    takes = {"power": ("number in W", "'50 W'"), "base_temperature": ("number in K", "'70 degC'"), "air_temperature": ("number in K", "'25 degC'"),
             "pressure": ("number in Pa", "'101.3 kPa'"), "flow_rate": ("number in m^3/s", "'20 m^3/h'"), "approach_velocity": ("number in m/s", "'2 m/s'"),
             "channel_velocity": ("number in m/s", "'2.5 m/s'"), "surroundings_temperature": ("number in K", "'25 degC'"),
             "duct_width": ("number in m", "'140 mm'"), "duct_height": ("number in m", "'40 mm'"), "source_width": ("number in m", "'30 mm'"),
             "source_length": ("number in m", "'20 mm'"), "source_offset": ("[across, along]", "['20 mm', 0]")}
    fields = get_command("cooling.heat_sink").input_model.model_fields
    for name, words in takes.items():
        assert all(word in fields[name].description for word in words), name
    assert "m^3/s" in fields["fan_curve"].description and "Pa" in fields["fan_curve"].description and "[[0, '40 Pa']" in fields["fan_curve"].description
    sink = fields["heat_sink"].annotation.model_fields
    for name in ("base_width", "length", "fin_height", "fin_thickness", "base_thickness"):
        assert "number in m" in sink[name].description and " mm'" in sink[name].description, name
    assert "W/(m*K)" in sink["conductivity"].description and "materials.list" in sink["material"].description
    point = get_command("cooling.fan_point").input_model.model_fields
    assert point["fan_curve"].description in fields["fan_curve"].description  # one wording for the curve in both commands
    for name in ("duct_width", "duct_height"):  # and one for the duct
        assert point[name].description.removeprefix("With heat_sink: ") == fields[name].description.removeprefix("With a fan: ")
    # the duct of the commands has the base of the heat sink in its floor, and both places say what that leaves out
    assert "above the foot of the fins" in fields["duct_height"].description and "room beside the base is not counted" in fields["duct_height"].description
    assert "The base is taken to lie in the floor of the duct, so room beside the base is not counted." in " ".join(get_command("cooling.heat_sink").description.split())
    assert "{'pressure': '25 Pa', 'flow': '50 m^3/h'}" in point["system"].description

    given = get_command("cooling.heat_sink").output_model.model_fields
    units = {"resistance": "K/W", "base_temperature": "K", "base_temperature_rise": "K", "power": "W", "air_temperature": "K", "film_coefficient": "W/(m^2*K)",
             "radiation_coefficient": "W/(m^2*K)", "spacing": "m", "optimum_spacing": "m", "wetted_area": "m^2", "conductivity": "W/(m*K)", "flow_rate": "m^3/s",
             "channel_velocity": "m/s", "pressure_drop": "Pa", "air_temperature_rise": "K", "limits": "K/W", "spreading_resistance": "K/W",
             "duct_flow_rate": "m^3/s"}
    for name, unit in units.items():
        assert given[name].description.startswith(unit), (name, given[name].description)
    assert "0.1 is 10 %" in given["uncertainty"].description and "no band on the resistance" in given["uncertainty"].description
    answer = get_command("cooling.fan_point").output_model.model_fields
    assert answer["flow_rate"].description == "m^3/s" and answer["pressure"].description.startswith("Pa") and answer["air_power"].description.startswith("W")
    assert list(get_command("cooling.fan_point").output_model.model_fields)[:3] == ["flow_rate", "pressure", "air_power"]


def test_the_help_index_reads_both_from_source():
    """``fea --help`` lists commands without importing anything: names and summaries must be literals in the module."""
    from fea.interfaces.cli import static_index

    index = {entry.name: entry for entry in static_index()}
    for name in COMMANDS:
        assert index[name].summary == get_command(name).summary and not index[name].long_running, name


_LISTED = """
import sys
import fea.commands.cooling
from fea.engine.service import heavy_loaded
print(sorted(name for name in sys.modules if name == "fea.cooling" or name.startswith("fea.cooling.")), heavy_loaded())
"""


def test_listing_the_commands_does_not_load_the_cooling_library():
    """The formulas load when a command is called. Tried in a fresh process, because this one has them already."""
    src = next(p for p in sys.path if p.replace("\\", "/").endswith("/src"))
    done = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {src!r})\n{_LISTED}"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[] []"
