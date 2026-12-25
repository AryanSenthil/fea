"""Text output of the command line: nothing is cut, nothing is printed twice, and hints speak the command line's language."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_cli_cmds  # noqa: F401 - registers the test commands

import fea.cli
import fea.commands.study_cards  # noqa: F401 - registers results.export_card
from fea.cli import main
from fea.commands.results import ConfidenceOutput
from fea.engine.registry import REGISTRY
from fea.interfaces import cli as icli
from fea.interfaces import cli_text
from fea.interfaces.cli_text import cli_words, render_text, table, wrap_report

LONG = ("The geometry is the CAD model as imported and meshed: every feature the mesh keeps is modelled, and nothing is "
        "defeatured before the run.")
ROWS = [{"text": LONG, "source": "engine"}, {"text": "Short.", "source": "owner"}]


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds")
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))


def words(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------- the encoding of the streams


def test_the_streams_are_utf8_also_when_they_pass_for_a_terminal(monkeypatch):
    """On Windows the null device says it is a terminal and has the ANSI code page: 'ν' and 'δ' could not be written."""

    class Null(io.BytesIO):
        def isatty(self) -> bool:
            return True

    streams = [io.TextIOWrapper(Null(), encoding="cp1252") for _ in range(2)]
    monkeypatch.setattr(sys, "stdout", streams[0])
    monkeypatch.setattr(sys, "stderr", streams[1])
    fea.cli._utf8_streams()
    for stream in streams:
        stream.write("ν 0.3, δ 2 mm")
        stream.flush()
        assert stream.buffer.getvalue() == "ν 0.3, δ 2 mm".encode()


def test_a_command_whose_output_goes_to_the_null_device_ends_well(tmp_path):
    """`fea materials get steel > NUL` ended with "internal_error: UnicodeEncodeError" and exit code 1; a study update
    did so after its change was stored."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING", "FEA_EXTRA_COMMAND_MODULES")}
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"), FEA_WORKSPACE=str(tmp_path / "ws"), FEA_STATE_DIR=str(tmp_path / "state"))
    done = subprocess.run([sys.executable, "-m", "fea.cli", "--local", "materials", "get", "steel", "--output", "text"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, timeout=120)
    assert done.returncode == 0 and b"UnicodeEncodeError" not in done.stderr, done.stderr
    shown = subprocess.run([sys.executable, "-m", "fea.cli", "--local", "materials", "get", "steel", "--output", "text"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, timeout=120)
    assert shown.returncode == 0 and "ν 0.3" in shown.stdout.decode("utf-8")  # a pipe gets UTF-8, as before


# --------------------------------------------------------------------------- width


@pytest.mark.parametrize("width", [None, 200, 120, 80, 40])
def test_no_text_is_cut_at_any_width(width):
    text = render_text({"assumptions": ROWS, "notes": [LONG, "Short."], "verdict": LONG}, width=width)
    if width:
        assert max(map(len, text.splitlines())) <= width
    else:
        assert sum(LONG in line for line in text.splitlines()) == 3  # a pipe gets whole lines
    flat = "".join(text.split()).replace("engine", "").replace("source:", "").replace("-", "")
    assert flat.count("".join(LONG.split())) >= 2  # the list and the plain value; the table may interleave its columns
    for word in LONG.split():
        assert text.count(word) >= 3, (width, word)


def test_the_command_line_prints_long_texts_whole(capsys, monkeypatch):
    icli.emit(icli.Globals(output="text"), {"assumptions": ROWS, "description": [LONG, "Short."]})
    out = capsys.readouterr().out
    assert out.count(LONG) == 2 and f"  - {LONG}\n" in out
    monkeypatch.setattr(icli, "text_width", lambda: 70)
    icli.emit(icli.Globals(output="text"), {"assumptions": ROWS, "description": [LONG]})
    assert max(map(len, capsys.readouterr().out.splitlines())) <= 70


def test_a_table_stays_a_table_when_it_fits_and_wraps_its_text_column():
    lines = table(ROWS, width=80)
    assert lines[0].split() == ["text", "source"] and all(len(line) <= 80 for line in lines)
    column = " ".join(line[: lines[0].index("source")].strip() for line in lines[2:])
    assert words(column) == LONG + " Short."
    ids = [{"id": "job_" + "a" * 40, "message": LONG}]
    assert any("job_" + "a" * 40 in line for line in table(ids, width=60))  # an id is never broken


def test_a_long_last_column_keeps_a_piped_table_one_row_per_line():
    lines = table([{"cli": "fea x", "summary": LONG}, {"cli": "fea y", "summary": "Short."}])
    assert len(lines) == 4 and lines[2] == f"fea x  {LONG}"


def test_the_width_is_the_terminals_and_a_pipe_has_none(monkeypatch):
    monkeypatch.setattr(cli_text.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setenv("COLUMNS", "90")
    assert cli_text.text_width() == 89
    monkeypatch.setattr(cli_text.sys, "stdout", SimpleNamespace(isatty=lambda: False))
    assert cli_text.text_width() is None


def test_a_report_wraps_under_its_list_items():
    lines = wrap_report(f"Title\n- {LONG}\n\n1. {LONG}", 70).split("\n")
    assert all(len(line) <= 70 for line in lines) and lines[1].startswith("- The") and lines[2].startswith("  ")
    assert words(" ".join(lines)) == f"Title - {LONG} 1. {LONG}"


# --------------------------------------------------------------------------- once


def test_the_confidence_report_is_printed_once_and_whole(capsys):
    checks = [{"name": "mesh", "status": "pass", "message": LONG}]
    out = ConfidenceOutput(result_id="res_1", has_card=True, status="warn", text=f"Status: WARN.\n\nAssumptions (1):\n- {LONG}\n- mesh.info says more.",
                           card={"assumptions": ROWS, "checks": checks}, checks=checks, assumptions=ROWS)
    g = icli.Globals(output="text")
    icli.emit_output(g, REGISTRY["results.confidence"], out.model_dump(mode="json"))
    text = capsys.readouterr().out
    assert text.count(LONG) == 1 and text.startswith("Status: WARN.") and "fea mesh info says more" in text
    icli.emit_output(icli.Globals(output="json"), REGISTRY["results.confidence"], out.model_dump(mode="json"))
    assert json.loads(capsys.readouterr().out) == out.model_dump(mode="json")  # JSON still has everything


@pytest.mark.parametrize("text", ["# Card\n\n| Check | Message |\n|---|---|\n| mesh | mesh.info says more, " + LONG + " |", json.dumps({"note": "mesh.info " + LONG})])
def test_an_exported_card_is_printed_as_it_is(capsys, monkeypatch, text):
    """It goes into a file: a line break in a Markdown table or in JSON would spoil it."""
    monkeypatch.setattr(icli, "text_width", lambda: 60)
    icli.emit_output(icli.Globals(output="text"), REGISTRY["results.export_card"], {"result_id": "res_1", "format": "markdown", "status": "pass", "text": text})
    assert capsys.readouterr().out == text + "\n"


def test_other_outputs_with_a_text_field_keep_their_other_fields(capsys):
    icli.emit_output(icli.Globals(output="text"), REGISTRY["results.face"], {"text": "a\nb", "average": 2.0})
    assert "average: 2" in capsys.readouterr().out


# --------------------------------------------------------------------------- names as typed here

COMMANDS = {"geometry.faces", "mesh.plan", "study.update", "study.check", "render.field"}
KEYS = {"mesh_id", "size", "override_checks", "expect"}


@pytest.mark.parametrize(("text", "wanted"), [
    ("geometry.faces lists every face", "fea geometry faces lists every face"),
    ("for example size='2 mm'; mesh.plan estimates the time.", 'for example --size "2 mm"; fea mesh plan estimates the time.'),
    ("pass mesh_id=mesh_1", "pass --mesh-id mesh_1"),
    ("pass mesh_id; or leave out 'expect'", "pass --mesh-id; or leave out --expect"),
    ("say so: override_checks=['a', 'b']", "say so: --override-checks \"['a', 'b']\""),
    ("study.update with add={'loads': [{'kind': 'force'}]}", "fea study update with --add \"{'loads': [{'kind': 'force'}]}\""),
    ("study.check with deep=true or deep=false.", "fea study check with --deep or --no-deep."),
    ("write {'size': 1} in it", "write {'size': 1} in it"),
    ("see `fea schema study.update` for it", "see `fea schema study.update` for it"),
    ("the file C:\\a\\mesh.plan stays, k=0.5 too", "the file C:\\a\\mesh.plan stays, k=0.5 too"),
    ("field 'stress.von_mises' isn't there", "field 'stress.von_mises' isn't there"),
    ("a [bracket and 'quote that do not end", "a [bracket and 'quote that do not end"),
])
def test_hints_name_commands_and_arguments_as_they_are_typed(text, wanted):
    assert cli_words(text, COMMANDS, KEYS, hint=True) == wanted


def test_hints_of_an_engine_error_are_translated_in_text_and_in_json(capsys, monkeypatch):
    from fea.core.errors import InputError

    def refuse(g):
        raise InputError("two meshes", hint="pass mesh_id='mesh_1'; mesh.list shows them")

    monkeypatch.setattr(icli, "open_engine", refuse)
    assert main(["study", "run", "study_1"]) == 2
    out, err = capsys.readouterr()
    wanted = "pass --mesh-id mesh_1; fea mesh list shows them"
    assert f"hint: {wanted}" in err and json.loads(out)["error"]["hint"] == wanted


def test_a_missing_argument_is_named_as_an_option(capsys):
    assert main(["study", "check", "--output", "text"]) == 2
    err = capsys.readouterr().err
    assert "give --study-id" in err and "`fea study check --help`" in err


def test_the_help_of_a_time_does_not_speak_of_millimetres(capsys):
    assert main(["mesh", "generate", "--help"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if "--timeout QUANTITY" in line)
    assert "mm" not in line and "5 min" in line
