"""JSON and file paths on the command line: the forms an option takes, what Windows PowerShell 5.1 and cmd do to them, and
relative paths. The shells are real ones."""

import base64
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import test_cli_cmds  # noqa: F401 - registers the test commands

from fea.cli import main
from fea.engine.api import JobRecord
from fea.interfaces import cli as icli
from fea.interfaces import cli_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="a Windows shell")
ECHO = ("--local", "clitest", "echo", "hi", "2 mm")


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds")
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), str(HERE)]))
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def fea(capsys, *args: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


# --------------------------------------------------------------------------- the forms


def test_every_json_option_takes_text_a_file_and_standard_input(capsys, tmp_path, monkeypatch):
    wanted = {"a": 5, "tags": ["x y"]}
    file = tmp_path / "nested.json"
    monkeypatch.chdir(tmp_path)
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):  # Windows PowerShell's Out-File writes the last one
        file.write_text(json.dumps(wanted), encoding=encoding)
        code, out, err = fea(capsys, *ECHO, "--nested", "@nested.json")
        assert code == 0 and json.loads(out)["nested"] == wanted, err
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(wanted)))
    code, out, err = fea(capsys, *ECHO, "--nested", "-", "--points", "[1, 2]")
    assert code == 0 and json.loads(out)["nested"] == wanted and json.loads(out)["points"] == [1, 2], err
    for text in ("{'a': 5, 'tags': ['x y']}", json.dumps(wanted), "{'a': 5, \"tags\": ['x y']}"):
        assert json.loads(fea(capsys, *ECHO, "--nested", text)[1])["nested"] == wanted
    code, out, _ = fea(capsys, "--local", "clitest", "echo", "--json", "{'label': 'it\\'s', 'size': '3 mm'}")
    assert code == 0 and json.loads(out)["label"] == "it's"


def test_what_cannot_be_read_is_refused_with_a_form_that_works(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, _, err = fea(capsys, *ECHO, "--nested", "@none.json")
    assert code == 2 and "--nested: cannot read none.json" in err
    (tmp_path / "bad.json").write_text("{'a': }", encoding="utf-8")
    code, _, err = fea(capsys, *ECHO, "--nested", "@bad.json")
    assert code == 2 and "bad.json is not valid JSON" in err
    code, _, err = fea(capsys, *ECHO, "--points", "1,2")
    assert code == 2 and '--points "[1, 2, 3]"' in err and '--points "@input.json"' in err
    code, _, err = fea(capsys, *ECHO, "--points", "-", "--nested", "-")
    assert code == 2 and "only one option can read standard input" in err
    for number in ("NaN", "1e999"):
        assert fea(capsys, *ECHO, "--points", f"[{number}, '']")[0] == 2


@pytest.mark.parametrize("text", ["[true, false]", "[1e5]", "{}", "[]", "{'a': 1}", '["a"]', "iso", "", "'", "[1, 2"])
def test_text_that_kept_its_quotes_is_not_called_stripped(text):
    assert not cli_json.stripped(text)


@pytest.mark.parametrize("text", ["{", "{a", "{a:", "[a", "{a: [}", "{a: }", "{: 1}", "{a: C:\\x}", "{a: $b}", "{a: 1}}", "{a: 1} b"])
def test_a_form_is_only_suggested_when_it_is_sure(text):
    assert cli_json.working_form(text, "the example") == "the example"


# --------------------------------------------------------------------------- real shells


def powershell(command: str) -> subprocess.CompletedProcess:
    """Run a line in Windows PowerShell 5.1, with ``fea`` standing for this build's command line."""
    line = f"function fea {{ $input | & '{sys.executable}' -m fea.cli @args }}; {command}; exit $LASTEXITCODE"
    encoded = base64.b64encode(line.encode("utf-16-le")).decode()
    return subprocess.run([shutil.which("powershell.exe") or "powershell.exe", "-NoProfile", "-EncodedCommand", encoded],
                          capture_output=True, text=True, timeout=120)


@windows_only
def test_powershell_5_removes_the_quotes_and_the_message_shows_what_works(tmp_path):
    split = powershell("""fea geometry faces geo_1 --select '{"by": "cylinder", "radius": "4.5 mm", "holes_only": true}'""")
    assert split.returncode == 2 and "PowerShell 5.1" in split.stderr
    works = "--select \"{'by': 'cylinder', 'radius': '4.5 mm', 'holes_only': true}\""
    assert works in split.stderr
    swallowed = powershell("""fea geometry faces --select '{"by": "cylinder", "radius": "4.5 mm", "holes_only": true}'""")
    assert swallowed.returncode == 2 and works in swallowed.stderr  # the pieces filled the place of the geometry id
    whole = powershell("""fea geometry faces geo_1 --select '{"by":"id","ids":[3]}'""")
    assert whole.returncode == 2 and "--select \"{'by': 'id', 'ids': [3]}\"" in whole.stderr
    typed = powershell(f"fea geometry faces geo_1 {works}")
    assert "engine_not_running" in typed.stderr  # it was understood: only the engine is missing here


@windows_only
def test_the_other_forms_through_powershell_5(tmp_path):
    wanted = {"a": 5, "tags": ["x y"]}
    file = tmp_path / "nested.json"
    for command in (
        "fea --local clitest echo hi '2 mm' --nested \"{'a': 5, 'tags': ['x y']}\"",
        f"""Set-Location '{tmp_path}'; '{json.dumps(wanted)}' | Out-File nested.json; fea --local clitest echo hi '2 mm' --nested "@nested.json" """,
        f"""'{json.dumps(wanted)}' | fea --local clitest echo hi '2 mm' --nested -""",
    ):
        done = powershell(command)
        assert done.returncode == 0 and json.loads(done.stdout)["nested"] == wanted, done.stderr
    assert file.is_file()


@windows_only
def test_cmd_keeps_single_quotes_and_both_cases_are_understood():
    def cmd(line: str) -> subprocess.CompletedProcess:
        return subprocess.run(f'"{sys.executable}" -m fea.cli {line}', shell=True, capture_output=True, text=True, timeout=120)

    done = cmd("""--local clitest echo hi "2 mm" --points '[1,2]'""")
    assert done.returncode == 0 and json.loads(done.stdout)["points"] == [1, 2], done.stderr
    done = cmd("""--local clitest echo hi "2 mm" --nested '{"a": 5, "tags": ["x"]}'""")
    assert done.returncode == 2 and "--nested \"{'a': 5, 'tags': ['x']}\"" in done.stderr


# --------------------------------------------------------------------------- names in place of JSON, and file paths


def test_a_choice_between_names_is_typed_as_a_word():
    schema = {"anyOf": [{"const": "auto", "type": "string"}, {"enum": ["iso", "front"], "type": "string"}], "default": "auto"}
    assert icli.schema_kind(schema, {}) == ("enum", ("auto", "iso", "front"))
    assert icli.schema_kind({"anyOf": [{"const": "auto", "type": "string"}, {"type": "array"}]}, {})[0] == "json"


class OneJob:
    """An engine that keeps what it was sent."""

    def __init__(self):
        self.sent: list[tuple[str, dict]] = []

    def submit(self, command, args, **_):
        self.sent.append((command, args))
        return JobRecord(id="job_1", command=command, args=args, state="queued")

    def close(self):
        pass


def test_a_relative_file_path_counts_from_the_callers_folder(capsys, tmp_path, monkeypatch):
    engine = OneJob()
    monkeypatch.setattr(icli, "open_engine", lambda g: engine)
    monkeypatch.chdir(tmp_path)
    full = str(tmp_path / "parts" / "bracket.step")
    for args in (["parts/bracket.step"], ["--path", "./parts/bracket.step"], ["--json", "{'path': 'parts/bracket.step'}"], [full]):
        code, _, err = fea(capsys, "--no-wait", "geometry", "import", *args)
        assert code == 0, err
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    fea(capsys, "--no-wait", "geometry", "import", "~/parts/bracket.step")
    assert [args["path"] for _, args in engine.sent] == [full] * 5
    assert "relative path counts from the current folder" in fea(capsys, "geometry", "import", "--help")[1]


def test_view_names_are_accepted_where_json_was_asked_for(capsys, monkeypatch):
    engine = OneJob()
    monkeypatch.setattr(icli, "open_engine", lambda g: engine)
    code, _, err = fea(capsys, "--no-wait", "geometry", "render", "geo_1", "--view", "front")
    assert code == 0 and engine.sent[0][1]["view"] == "front", err
