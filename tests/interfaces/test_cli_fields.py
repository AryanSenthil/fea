"""``fea schema <command> <field>``: what goes inside one field, and the help texts that name it. Values without an option."""

import asyncio
import json

import pytest

from fea.cli import main
from fea.core.study import SolverOptions, StudySpec
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, load_commands
from fea.interfaces.cli_schema import OPEN_OBJECTS, explain_field
from fea.interfaces.mcp import create_mcp

load_commands()


def fea(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    said = capsys.readouterr()
    return code, said.out, said.err


def field(capsys, *argv: str) -> dict:
    code, out, _ = fea(capsys, "schema", *argv)
    assert code == 0
    return json.loads(out)


@pytest.mark.parametrize("words", [["study.create", "solver.extra"], ["study.update", "solver.extra"], ["study", "update", "solver.extra"],
                                   ["study_create", "study.solver.extra"], ["study.update.solver.extra"]])
def test_every_option_of_the_solver_is_listed_with_its_default_and_meaning(capsys, words):
    found = field(capsys, *words)
    options = SolverOptions.model_json_schema()["properties"]["extra"]["properties"]
    rows = {row["name"]: row for row in found["fields"]}
    assert set(rows) == set(options) and len(rows) > 90 and found["field"].endswith("solver.extra")
    assert all(rows[name]["meaning"] == " ".join(option["description"].split()) for name, option in options.items())
    assert all(rows[name]["default"] == option.get("default") for name, option in options.items())


def test_an_mcp_client_finds_the_same_in_the_schema_of_the_tool(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    try:
        tools = {tool.name: tool for tool in asyncio.run(create_mcp(engine).list_tools())}
    finally:
        engine.close()
    schema = tools["study_update"].to_mcp_tool(name="study_update").input_schema
    listed = explain_field("study.update", schema, ["solver", "extra"])["fields"]
    assert listed == explain_field("study.update", REGISTRY["study.update"].input_model.model_json_schema(), ["solver", "extra"])["fields"]
    assert len(listed) > 90 and all(row["meaning"] for row in listed)


def test_the_text_form_is_a_table_a_person_can_read(capsys):
    code, out, _ = fea(capsys, "schema", "study.update", "solver", "--output", "text")
    lines = out.splitlines()
    assert code == 0 and lines[0] == "solver of fea study update"
    assert [w for w in lines[3].split()] == ["name", "takes", "default", "meaning"]
    row = next(line for line in lines if line.startswith("device "))
    assert "auto | cpu | gpu" in row and "Where the in-house solvers compute" in row
    assert "`fea schema study.update solver.extra`" in lines[-1]
    code, out, _ = fea(capsys, "schema", "study.create", "solver.extra", "--output", "text")
    row = next(line for line in out.splitlines() if line.startswith("error_estimate "))
    assert row.split()[1] == "true" and "takes" not in out.splitlines()[3]  # the value as it is typed; an empty column is left out


def test_a_choice_of_entries_lists_the_kinds_and_each_kind_its_fields(capsys):
    kinds = field(capsys, "study.update", "add.loads")
    assert [row["name"] for row in kinds["fields"]][:3] == ["force", "pressure", "moment"] and "add.loads.force" in kinds["more"]
    force = {row["name"]: row for row in field(capsys, "study.update", "add.loads[0].force")["fields"]}
    assert force["vector"]["required"] and "'500 N'" in force["vector"]["meaning"] and force["vector"]["takes"] == "list of 3"
    code, _, err = fea(capsys, "schema", "study.update", "add.loads.vector")
    assert code == 2 and "not the same in force and moment" in err and "add.loads.force.vector" in err


def test_a_field_that_does_not_exist_names_its_neighbours(capsys):
    code, _, err = fea(capsys, "schema", "study.create", "solver.tolrance")
    assert code == 2 and "did you mean 'tolerance'?" in err and "linear_solver" in err
    code, _, err = fea(capsys, "schema", "study.update", "name.first")
    assert code == 2 and "'name' has no fields of its own" in err
    code, _, err = fea(capsys, "schema", "study.nope", "solver")
    assert code == 2 and "unknown command" in err


def test_every_path_named_as_having_more_leads_somewhere():
    def walk(command, schema, path, depth=0):
        found = explain_field(command, schema, path.split("."))
        assert found["fields"], (command, path)
        for more in found["more"] if depth < 3 else []:
            walk(command, schema, more, depth + 1)

    for command, spec in REGISTRY.items():
        schema = spec.input_model.model_json_schema()
        for name in schema.get("properties", {}):
            walk(command, schema, name)


def test_an_open_argument_is_read_with_the_model_the_command_checks_it_with():
    assert set(OPEN_OBJECTS) == {(name, key) for name, spec in REGISTRY.items() for key, info in spec.input_model.model_fields.items()
                                 if "dict[str, typing.Any]" in str(info.annotation) and key != "extra"}
    rows = explain_field("study.create", REGISTRY["study.create"].input_model.model_json_schema(), ["study"])["fields"]
    assert [row["name"] for row in rows] == list(StudySpec.model_fields)


@pytest.mark.parametrize(("command", "named"), [("update", ["solver", "add", "nonlinear", "thermal_options"]), ("create", ["study", "transient"])])
def test_the_help_of_an_option_names_the_line_that_explains_it(capsys, command, named):
    code, out, _ = fea(capsys, "study", command, "--help")
    assert code == 0
    for name in named:
        line = next(line for line in out.splitlines() if line.strip().startswith(f"--{name.replace('_', '-')} "))
        assert f"`fea schema study.{command} {name}` explains its fields" in line
        assert field(capsys, f"study.{command}", name)["fields"]
    assert "fea schema" not in next(line for line in out.splitlines() if line.strip().startswith("--note "))
    assert "fea schema study.update solver.extra" in fea(capsys, "--help")[1]


def test_a_mistake_inside_an_option_names_the_line_that_explains_it(capsys):
    face = "{'by': 'name', 'name': 'top'}"
    code, _, err = fea(capsys, "study", "update", "study_1", "--add", f"{{'supports': [{{'kind': 'fixed', 'faces': {face}}}]}}", "--output", "text")
    assert code == 2 and "did you mean 'names'?" in err
    assert "hint: `fea schema study.update add` explains the fields of --add" in err


@pytest.mark.parametrize(("line", "said"), [
    (["study", "create", "My bracket"], ['write --name "My bracket"']),
    (["study", "create", "Bracket", "static"], ["write --name Bracket", "write --type static"]),
    (["study", "create", "Bracket", "--name", "x"], ["write --geometry-id Bracket"]),
    (["study", "list", "static"], ["write --type static"]),
    (["mesh", "generate", "geo_1", "2mm"], ["write --size 2mm"]),
    (["study", "update", "study_1", "{'loads': []}"], ["JSON goes to one of --add, --replace"]),
])
def test_a_value_without_its_option_is_told_which_one_takes_it(capsys, line, said):
    code, _, err = fea(capsys, *line)
    assert code == 2 and "a value needs its option in front of it" in err and "Unused Tokens" not in err
    assert all(text in err for text in said) and f"`fea {line[0]} {line[1]} --help` lists the options" in err


def test_a_value_for_a_command_that_takes_none(capsys):
    code, _, err = fea(capsys, "version", "now")
    assert code == 2 and "`fea version` does not take 'now'" in err


def test_the_face_rule_of_a_result_lists_its_kinds(capsys):
    """``results.face`` said that 'faces' has no fields of its own."""
    kinds = [row["name"] for row in field(capsys, "results.face", "faces")["fields"]]
    assert kinds == ["id", "name", "plane", "extreme", "cylinder", "box", "nearest"]
    assert {"normal", "offset", "tolerance"} <= {row["name"] for row in field(capsys, "results.face", "faces.plane")["fields"]}


def test_the_help_of_mcp_stdio_says_what_guards_the_workspace(capsys):
    text = " ".join(fea(capsys, "mcp-stdio", "--help")[1].split())
    assert "refused while another engine has the same one" in text and "--local nothing checks that" in text
