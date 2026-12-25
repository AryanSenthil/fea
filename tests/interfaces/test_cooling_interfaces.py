"""The cooling commands through the command line, HTTP and MCP: each interface lists both, gives the engine's numbers, and
passes a refusal on with its name, its message and its hint."""

import asyncio
import json
import math
from typing import Any

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client

from fea.cli import cli_fingerprint, main
from fea.core.errors import FeaError
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, load_commands
from fea.interfaces import http, mcp
from fea.interfaces.cli import static_index

load_commands()
TOKEN = "t" * 40
COMMANDS = {"cooling.heat_sink": ("cooling_heat_sink", "fea cooling heat-sink"), "cooling.fan_point": ("cooling_fan_point", "fea cooling fan-point")}
SINK = {"base_width": "100 mm", "length": "100 mm", "fin_height": "30 mm", "fin_thickness": "1.5 mm", "fin_count": 15, "base_thickness": "5 mm",
        "material": "aluminum_6061_t6"}
FAN = [[0, "40 Pa"], ["72 m^3/h", 0]]  # a straight line from 40 Pa at no flow to no pressure at 0.02 m^3/s
INTERFACES = pytest.mark.parametrize("interface", ["cli", "http", "mcp"])


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))  # no engine to find: --local runs in this process
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """One engine behind an HTTP app and an MCP server."""
    engine = LocalEngine(Workspace(tmp_path_factory.mktemp("ws")))
    web = TestClient(http.create_app(engine, token=TOKEN, allowed_hosts=["testserver"]), headers={"Authorization": f"Bearer {TOKEN}"})
    yield engine, web, mcp.create_mcp(engine)
    engine.close()


def over_mcp(server, call):
    async def go():
        async with Client(server) as client:
            return await call(client)

    return asyncio.run(go())


@pytest.fixture
def ask(served, capsys):
    """``ask(interface, command, args)``: the answer as JSON, or the refusal as (code, message, hint, how the interface marks it)."""
    engine, web, server = served

    def asked(interface: str, command: str, args: dict[str, Any]):
        if interface == "engine":
            try:
                return engine.call(command, args).model_dump(mode="json")
            except FeaError as exc:
                return exc.code, exc.message, exc.hint or "", type(exc).__name__
        if interface == "http":
            answer = web.post(f"/api/commands/{command}", json=args)
            if answer.status_code == 200:
                return answer.json()
            error = answer.json()["error"]
            return error["code"], error["message"], error.get("hint") or "", answer.status_code
        if interface == "mcp":
            result = over_mcp(server, lambda client: client.call_tool(COMMANDS[command][0], args, raise_on_error=False))
            if not result.is_error:
                return result.structured_content
            head, _, hint = result.content[0].text.partition("\nhint: ")
            code, _, message = head.partition(": ")
            return code, message, hint, "is_error"
        capsys.readouterr()
        exit_code = main(["--local", "--output", "json", *COMMANDS[command][1].split()[1:], "--json", json.dumps(args)])
        out, _ = capsys.readouterr()
        data = json.loads(out)
        if exit_code == 0:
            return data
        return data["error"]["code"], data["error"]["message"], data["error"].get("hint") or "", exit_code

    return asked


def test_every_interface_lists_both_commands(served, capsys):
    engine, web, server = served
    assert set(COMMANDS) <= set(REGISTRY)
    # the command line: the list it prints, and the index that --help reads from the source without importing a command
    assert main(["commands"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)["commands"]}
    index = {entry.name: entry for entry in static_index()}
    for name, (_, cli) in COMMANDS.items():
        assert rows[name]["cli"] == cli and rows[name]["summary"] == REGISTRY[name].summary == index[name].summary
        assert rows[name]["read_only"] and not rows[name]["long_running"] and not rows[name]["gpu"]
    assert main(["cooling", "--help"]) == 0
    helped = capsys.readouterr().out
    assert "heat-sink: Estimate a plate-fin heat sink" in helped and "fan-point: Find the flow and pressure" in helped
    assert main(["cooling", "fan-point", "--help"]) == 0
    helped = capsys.readouterr().out
    assert "--fan-curve" in helped and "--heat-sink" in helped and "--system" in helped and "[[0, '40 Pa']" in helped
    # HTTP: the list, one command in full, and the route in the OpenAPI document
    listed = {row["name"]: row for row in web.get("/api/commands").json()}
    paths = web.get("/openapi.json").json()["paths"]
    for name, (tool, _) in COMMANDS.items():
        assert listed[name]["tool_name"] == tool and listed[name]["summary"] == REGISTRY[name].summary and listed[name]["tags"] == ["cooling"]
        assert listed[name]["read_only"] and not listed[name]["long_running"]
        detail = web.get(f"/api/commands/{name}").json()
        assert detail["description"] == REGISTRY[name].description and "fan_curve" in detail["input_schema"]["properties"]
        assert "flow_rate" in detail["output_schema"]["properties"]
        assert list(paths[f"/api/commands/{name}"]) == ["post"]
    # MCP: the tools, with the summary first in what a model reads, and marked as reading only
    tools = {tool.name: tool for tool in over_mcp(server, lambda client: client.list_tools())}
    for name, (tool, _) in COMMANDS.items():
        assert tools[tool].description.startswith(REGISTRY[name].summary) and tools[tool].annotations.read_only_hint
        assert "fan_curve" in tools[tool].input_schema["properties"] and "flow_rate" in tools[tool].output_schema["properties"]
    # and all three were made from the same schemas
    prints = http.registry_fingerprint(list(COMMANDS))
    assert {name: mcp.tool_fingerprint(server)[name] for name in COMMANDS} == prints == {name: cli_fingerprint()[name] for name in COMMANDS}
    assert {name: listed[name]["fingerprint"] for name in COMMANDS} == prints


@INTERFACES
def test_the_fan_point_is_the_same_through_every_interface(ask, interface):
    """A straight fan curve against a system that needs the fan's shut-off pressure at its free flow: they meet at the golden
    section, Q = Qm (sqrt(5) - 1) / 2 and p = p0 (3 - sqrt(5)) / 2."""
    args = {"fan_curve": FAN, "system": {"pressure": "40 Pa", "flow": "72 m^3/h"}}
    out, engine = ask(interface, "cooling.fan_point", args), ask("engine", "cooling.fan_point", args)
    assert out == engine  # every field, the words included
    assert out["flow_rate"] == pytest.approx(0.02 * (math.sqrt(5) - 1) / 2, rel=1e-9)  # 0.01236068 m^3/s; measured: 1.1e-16 off
    assert out["pressure"] == pytest.approx(40.0 * (3 - math.sqrt(5)) / 2, rel=1e-9)  # 15.27864 Pa; measured: 0 off
    assert out["flags"] == [] and len(out["assumptions"]) == 2 and "15.3 Pa" in out["text"]


@INTERFACES
def test_the_heat_sink_estimate_is_the_same_through_every_interface(ask, interface):
    args = {"heat_sink": SINK, "power": "50 W", "fan_curve": FAN, "air_temperature": "25 degC", "emissivity": 0.9}
    out, engine = ask(interface, "cooling.heat_sink", args), ask("engine", "cooling.heat_sink", args)
    assert out == engine  # every field: the numbers, the formula, the limits, the flags and the assumptions
    # measured: 0.333551 K/W and 0.0122346 m^3/s. Before the friction between the fins was made continuous from Re 2300 to 4000,
    # where this fan settles: 0.320341 K/W and 0.0128174 m^3/s
    assert out["resistance"] == pytest.approx(0.33355, rel=1e-3) and out["base_temperature_rise"] == pytest.approx(50.0 * out["resistance"], rel=1e-9)
    assert out["fan"]["flow_rate"] == pytest.approx(0.012235, rel=1e-3) and out["conductivity"] == 167.0  # the library's aluminium
    assert out["correlation"]["name"] and out["limits"]["perfect_fins"] < out["resistance"] and len(out["assumptions"]) == 7
    assert [row["source"] for row in out["assumptions"]].count("default") == 2  # the library material and the air pressure nobody chose
    assert out["spreading_resistance"] == 0.0 and out["duct_flow_rate"] is None and out["bypass_fraction"] is None  # neither was asked for


@INTERFACES
def test_a_duct_and_a_small_heat_source_go_through_every_interface(ask, interface):
    """The same fan in a duct 140 mm wide and 40 mm high, with the heat entering over 30 x 20 mm off the middle of the base."""
    args = {"heat_sink": SINK, "power": "50 W", "fan_curve": FAN, "air_temperature": "25 degC", "duct_width": "140 mm", "duct_height": "40 mm",
            "source_width": "30 mm", "source_length": "20 mm", "source_offset": ["20 mm", "-10 mm"]}
    out, engine = ask(interface, "cooling.heat_sink", args), ask("engine", "cooling.heat_sink", args)
    assert out == engine  # every field
    assert out["resistance"] == pytest.approx(0.66426, rel=1e-3) and out["spreading_resistance"] == pytest.approx(0.22759, rel=1e-3)  # measured: 0.664260 and 0.227591 K/W
    assert out["bypass_fraction"] == pytest.approx(0.64492, rel=1e-3) and out["duct_flow_rate"] == out["fan"]["flow_rate"] == pytest.approx(0.016852, rel=1e-3)
    assert out["flow_rate"] == pytest.approx(out["duct_flow_rate"] * (1 - out["bypass_fraction"]), rel=1e-9)  # 0.005984 m^3/s between the fins
    assert "64 % passes around them" in out["text"] and "0.228 K/W is the spreading" in out["text"] and len(out["assumptions"]) == 7


def test_the_command_line_takes_the_arguments_as_options(capsys):
    assert main(["--local", "--output", "json", "cooling", "fan-point", "--fan-curve", "[[0, '40 Pa'], ['72 m^3/h', 0]]",
                 "--system", "{'pressure': '20 Pa', 'flow': '36 m^3/h', 'exponent': 1}"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["flow_rate"] == pytest.approx(0.01, rel=1e-9) and out["pressure"] == pytest.approx(20.0, rel=1e-9)  # 40 - 2000 Q = 2000 Q
    assert main(["--local", "--output", "text", "cooling", "heat-sink", "--heat-sink", json.dumps(SINK), "--power", "10 W", "--air-temperature", "30 degC"]) == 0
    shown = capsys.readouterr().out
    assert "Thermal resistance 2.94 K/W" in shown and "With 10 W the base is at 59.4 °C" in shown and "generic library value" in shown  # measured: 2.9378 K/W


REFUSALS = {  # what is asked: (command, arguments, code, words of the message, words of the hint, exit code, HTTP status)
    "fins that lie flat in still air": ("cooling.heat_sink", {"heat_sink": SINK, "power": "10 W", "orientation": "horizontal"},
                                        "fin_orientation_not_supported", "is not built", "electronics cooling study", 3, 501),
    "a heat sink in series with a system": ("cooling.fan_point", {"fan_curve": FAN, "heat_sink": SINK, "system": {"pressure": "10 Pa", "flow": "36 m^3/h"}},
                                            "series_resistance_not_supported", "in series", "system alone", 3, 501),
    "a fan curve that ends above the system": ("cooling.fan_point", {"fan_curve": [[0, "40 Pa"], ["72 m^3/h", "35 Pa"]], "system": {"pressure": "10 Pa", "flow": "72 m^3/h"}},
                                               "no_operating_point", "do not cross", "extend the fan curve to zero pressure", 2, 422),
    "a duct around the fins in still air": ("cooling.heat_sink", {"heat_sink": SINK, "power": "10 W", "duct_width": "140 mm"},
                                            "duct_in_still_air_not_supported", "is not built", "give a fan", 3, 501),
    "a heat source of a speck": ("cooling.heat_sink", {"heat_sink": SINK, "power": "10 W", "source_width": "0.4 mm"},
                                 "tiny_heat_source_not_supported", "is not built", "conduction study", 3, 501),
    "a heat source larger than the base": ("cooling.heat_sink", {"heat_sink": SINK, "power": "10 W", "source_length": "200 mm"},
                                           "bad_value", "larger than the base", "along the fins", 2, 422),
    "fins that fill the base": ("cooling.heat_sink", {"heat_sink": {**SINK, "fin_thickness": "8 mm"}, "power": "10 W"},
                                "bad_value", "the fins fill the whole base", "fewer or thinner fins", 2, 422),
    "a material that is not in the library": ("cooling.heat_sink", {"heat_sink": {**SINK, "material": "unobtainium"}, "power": "10 W"},
                                              "unknown_material", "no material 'unobtainium'", "aluminum_6061_t6", 2, 404),
    "a pressure where a flow belongs": ("cooling.fan_point", {"fan_curve": [["40 Pa", 0], ["72 m^3/h", 0]], "system": {"pressure": "10 Pa", "flow": "72 m^3/h"}},
                                        "unit_error", "fan_curve[0][0]", "'20 l/min'", 2, 422),
}


@INTERFACES
@pytest.mark.parametrize("asked", list(REFUSALS))
def test_a_refusal_keeps_its_name_and_its_hint_through_every_interface(ask, interface, asked):
    command, args, code, message, hint, exit_code, status = REFUSALS[asked]
    got = ask(interface, command, args)
    assert isinstance(got, tuple), got
    assert got[0] == code and message in got[1] and hint in got[2], got
    assert got[3] == {"cli": exit_code, "http": status, "mcp": "is_error"}[interface]
    theirs = ask("engine", command, args)
    assert got[1] == theirs[1]  # the engine's message, word for word
    # and its hint, except where an interface words it for its own caller: the command line writes arguments as its options,
    # and each interface checks units itself before the command is called
    if interface != "cli" and code != "unit_error":
        assert got[2] == theirs[2]
