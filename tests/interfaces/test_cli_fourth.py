"""Fourth fix round at the interfaces: ``--sql @file``, the hint that names a field, ``fea --help`` with one space,
true where a number is asked, 'nan', and the schema of results.fields in ``fea schema``, HTTP and MCP."""

import asyncio
import json

import pytest
from test_client_support import TOKEN

from fea.cli import cli_fingerprint, main
from fea.core.errors import InputError
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, load_commands
from fea.interfaces import cli as icli
from fea.interfaces.cli_text import cli_words

load_commands()


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def fea(capsys, *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(list(argv))
    said = capsys.readouterr()
    return code, said.out, said.err


def _plan(name: str):
    spec = REGISTRY[name]
    return icli.plan_parameters(icli.schema_pair(spec)[0], name, by_place=spec.input_model.model_json_schema().get("required", ()))


# ----------------------------------------------------------------------------- --sql @file
QUERY = "SELECT node, max(von_mises) AS \"worst\"\nFROM nodal WHERE step = 0 -- 'quotes' and \"more\"\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])  # utf-16: what `>` writes in Windows PowerShell 5.1
def test_sql_is_read_from_a_file_like_the_json_options(tmp_path, encoding):
    path = tmp_path / "query.sql"
    path.write_bytes(QUERY.encode(encoding))
    data = icli.collect_input(_plan("results.sql"), {"result_id": "res_1", "sql": f"@{path}"})
    assert data == {"result_id": "res_1", "sql": QUERY}  # before the fix: sql was the text '@...query.sql', a parser error near '@'
    assert icli.collect_input(_plan("results.sql"), {"result_id": "res_1", "sql": "SELECT 1"})["sql"] == "SELECT 1"


def test_a_sql_file_that_cannot_be_read_is_named_and_other_text_options_keep_their_at_sign(tmp_path, capsys):
    with pytest.raises(InputError, match="--sql: cannot read .*missing.sql"):
        icli.collect_input(_plan("results.sql"), {"result_id": "res_1", "sql": f"@{tmp_path / 'missing.sql'}"})
    assert icli.collect_input(_plan("study.create"), {"name": "@home bracket"})["name"] == "@home bracket"
    assert icli.TEXT_FROM_FILE == {"sql"}
    code, out, _ = fea(capsys, "results", "sql", "--help")
    line = next(text for text in out.splitlines() if "--sql" in text)
    assert code == 0 and 'Or "@path" of a file that holds it.' in line


# ----------------------------------------------------------------------------- hints
def test_the_hint_for_a_mistake_inside_an_option_names_the_field_as_fea_schema_takes_it(capsys):
    code, _, err = fea(capsys, "mesh", "plan", "geo_1", "--point-sizes", "[{'nope': 1}]", "--output", "text")
    assert code == 2
    # before the fix: "`fea schema mesh.plan --point-sizes` explains ...", a line that fea schema refuses
    assert "hint: `fea schema mesh.plan point_sizes` explains the fields of --point-sizes" in err
    code, out, _ = fea(capsys, "schema", "mesh.plan", "point_sizes")
    assert code == 0 and json.loads(out)  # the line the hint names works


def test_cli_words_keeps_the_field_after_fea_schema_and_still_names_options_elsewhere():
    commands, keys = {"mesh.plan", "study.update"}, {"point_sizes", "thermal_options", "mesh_id"}
    said = cli_words("`fea schema study.update thermal_options` explains the fields of thermal_options; pass mesh_id", commands, keys, hint=True)
    assert said == "`fea schema study.update thermal_options` explains the fields of --thermal-options; pass --mesh-id"


def test_a_mistyped_group_is_answered_with_one_space_before_help(capsys):
    code, _, err = fea(capsys, "geomtry", "list", "--output", "text")
    assert code == 2 and "`fea` does not take 'geomtry' and 'list'" in err and "hint: see `fea --help`" in err
    assert "fea  " not in err and "`fea `" not in err  # before the fix: "see `fea  --help`"
    code, _, err = fea(capsys, "version", "now")
    assert code == 2 and "`fea version` does not take 'now'" in err


# ----------------------------------------------------------------------------- true for a number, 'nan'
def test_the_command_line_refuses_true_for_a_number_and_names_nan(capsys):
    code, _, err = fea(capsys, "--local", "system", "sleep", "--json", "{'seconds': true}", "--output", "text")
    assert code == 2 and "seconds: Input should be a number, not true" in err  # before the fix: slept one second
    code, _, err = fea(capsys, "--local", "system", "sleep", "--json", "{'seconds': 'nan'}", "--output", "text")
    assert code == 2 and "seconds: Input should be a finite number" in err and "3600" not in err


# ----------------------------------------------------------------------------- results.fields: what is required
def test_fea_schema_and_the_help_show_result_id_as_it_is_used(capsys):
    code, out, _ = fea(capsys, "schema", "results.fields")
    assert code == 0 and "required" not in json.loads(out)["input"]  # before the fix: ["result_id"]
    plan = _plan("results.fields")
    assert [p.name for p in plan.params if p.kind is p.POSITIONAL_OR_KEYWORD] == ["result_id"]  # still taken by place
    code, out, _ = fea(capsys, "results", "fields", "--help")
    line = next(text for text in out.splitlines() if "--result-id" in text)
    assert code == 0 and line.lstrip().startswith("RESULT-ID, --result-id") and "[required]" not in line
    code, out, _ = fea(capsys, "results", "info", "--help")
    assert "[required]" in next(text for text in out.splitlines() if "--result-id" in text)  # where it is needed, it says so
    code, out, err = fea(capsys, "--local", "results", "fields")
    assert code == 0 and json.loads(out), err  # and the command runs without one


def test_http_and_mcp_publish_the_same_schema_and_the_fingerprints_agree(tmp_path):
    from fea.interfaces.http import create_app, registry_fingerprint, schema_fingerprint
    from fea.interfaces.mcp import create_mcp

    engine = LocalEngine(Workspace(tmp_path / "ws"))
    try:
        app = create_app(engine, token=TOKEN)
        doc = app.openapi()
        body = doc["paths"]["/api/commands/results.fields"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        body = doc["components"]["schemas"][body["$ref"].rsplit("/", 1)[-1]]
        assert "result_id" in body["properties"] and "required" not in body  # before the fix: required ["result_id"]
        faces = doc["paths"]["/api/commands/geometry.faces"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        assert doc["components"]["schemas"][faces["$ref"].rsplit("/", 1)[-1]]["required"] == ["geometry_id"]
        tools = {tool.name: tool for tool in asyncio.run(create_mcp(engine).list_tools())}
        assert "required" not in tools["results_fields"].to_mcp_tool(name="results_fields").input_schema
        names = ["results.fields", "geometry.faces", "results.sql"]
        from_registry = registry_fingerprint(names)
        assert {n: schema_fingerprint(app)[n] for n in names} == from_registry
        assert {n: cli_fingerprint()[n] for n in names} == from_registry
    finally:
        engine.close()
