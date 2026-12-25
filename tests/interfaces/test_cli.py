"""The ``fea`` command line: generated commands, global options, JSON and text output, exit codes, jobs.

Runs the app in process (``fea.cli.main`` and the cyclopts app itself) and as a real subprocess
(``python -m fea.cli``), with ``--local`` and against HTTP engines (a small Starlette app and,
when present, the real ``fea.interfaces.http`` app).
"""

import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import test_cli_cmds
from test_client_support import TOKEN, mini_app, real_app, running

from fea.cli import cli_fingerprint, main
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, ImageOutput
from fea.interfaces import cli as icli

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
#: Packages that ``fea --help`` and ``fea version`` must not import.
HEAVY = ("numpy", "scipy", "pint", "warp", "cupy", "nvmath", "OCP", "gmsh", "vtk", "pyvista", "h5py", "fastapi", "fea.core", "fea.engine")


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds")
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))  # no discovery file unless a test writes one
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def fea(capsys, *args: str) -> tuple[int, str, str]:
    """Run ``fea <args>`` in this process; returns (exit code, stdout, stderr)."""
    capsys.readouterr()
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def one_json(out: str):
    """Standard output must hold exactly one JSON document."""
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1, out
    return json.loads(lines[0])


@pytest.fixture(scope="module", params=["mini", "real"])
def engine_http(request, tmp_path_factory):
    """(url, token file, engine) of an HTTP engine serving the test commands."""
    folder = tmp_path_factory.mktemp(f"http_{request.param}")
    engine = LocalEngine(Workspace(folder / "ws"), max_workers=4)
    token_file = folder / "token"
    token_file.write_text(TOKEN, encoding="utf-8")
    app = mini_app(engine) if request.param == "mini" else real_app(engine)
    with running(app) as url:
        yield url, str(token_file), engine
    engine.close()


def http_args(engine_http) -> list[str]:
    return ["--url", engine_http[0], "--token-file", engine_http[1]]


# ------------------------------------------------------------ in process
def test_flags_positionals_json_output(capsys):
    code, out, err = fea(capsys, "--local", "clitest", "echo", "hi", "2 mm", "--count", "4", "--scale", "-2.5", "--finish", "fine",
                         "--flag", "--nested", '{"a": 5, "tags": ["x"]}', "--points", "[1, 2.5]")
    assert code == 0, err
    data = test_cli_cmds.EchoOut.model_validate(one_json(out))
    assert data.size_m == pytest.approx(0.002, rel=1e-12) and data.count == 4 and data.scale == -2.5
    assert data.finish == "fine" and data.flag and data.nested.a == 5 and data.nested.tags == ["x"] and data.points == [1.0, 2.5]


def test_options_by_name_and_trailing_globals(capsys):
    code, out, _ = fea(capsys, "clitest", "echo", "--label", "hi", "--size", "0.5 in", "--no-flag", "--local", "--output", "json")
    assert code == 0 and one_json(out)["size_m"] == pytest.approx(0.0127, rel=1e-12)


def test_the_cyclopts_app_runs_with_an_argument_list(capsys, tmp_path):
    app = icli.build_app()
    assert app(["clitest", "echo", "x", "3 mm", "--local", "--output", "json"]) == 0
    assert one_json(capsys.readouterr().out)["size_m"] == pytest.approx(0.003)
    assert app(["clitest", "deep", "make-thing", "--local"]) == 0
    assert one_json(capsys.readouterr().out) == {"pong": True}


def test_json_input_three_forms(capsys, tmp_path, monkeypatch):
    doc = {"label": "j", "size": "3 mm", "nested": {"a": 2}}
    code, out, _ = fea(capsys, "--local", "clitest", "echo", "--json", json.dumps(doc))
    assert code == 0 and one_json(out)["size_m"] == pytest.approx(0.003) and one_json(out)["nested"]["a"] == 2
    path = tmp_path / "in.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    code, out, _ = fea(capsys, "--local", "clitest", "echo", "--json", f"@{path}", "--count", "9")  # options override the file
    assert code == 0 and one_json(out)["count"] == 9 and one_json(out)["label"] == "j"
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({**doc, "label": "stdin"})))
    code, out, _ = fea(capsys, "--local", "clitest", "echo", "--json", "-")
    assert code == 0 and one_json(out)["label"] == "stdin"


def test_text_output(capsys):
    code, out, _ = fea(capsys, "--local", "--output", "text", "clitest", "echo", "hi", "2 mm", "--points", "[1, 2]")
    assert code == 0 and "label: hi" in out and "size_m: 0.002" in out and "points: 1, 2" in out
    code, out, _ = fea(capsys, "--local", "--output", "text", "clitest", "image", "--name", "pic")
    assert code == 0 and out.startswith("image written: ") and out.strip().endswith("(1x1) - a test view")
    assert Path(out.split("image written: ")[1].split(" (")[0]).read_bytes()[:4] == b"\x89PNG"
    code, out, _ = fea(capsys, "--local", "clitest", "image")
    ImageOutput.model_validate(one_json(out))


def test_text_output_uses_the_commands_own_report(capsys, engine_http):
    from fea.studies.confidence import card_text

    want = {"report": "REPORT demo\n* one\n* two\n", "card": card_text(test_cli_cmds.make_card()) + "\n"}
    for where in (["--local"], http_args(engine_http)):  # in process and over HTTP; `report` is a job, `card` a direct call
        for name, text in want.items():
            code, out, _ = fea(capsys, *where, "--output", "text", "clitest", name)
            assert code == 0 and out == text
        code, out, _ = fea(capsys, *where, "clitest", "report")
        assert code == 0 and one_json(out) == {"title": "demo", "lines": ["one", "two"]}


def test_a_failing_text_report_falls_back_to_the_fields(capsys, monkeypatch, caplog):
    def broken(self):
        raise RuntimeError("no text today")

    monkeypatch.setattr(test_cli_cmds.ReportOut, "text", broken)
    code, out, _ = fea(capsys, "--local", "--output", "text", "clitest", "report")
    assert code == 0 and "title: demo" in out and "lines: one, two" in out and "no text today" in caplog.text


def test_doctor_alias(capsys):
    from fea.engine.doctor import DoctorReport

    for path in (["doctor"], ["system", "doctor"]):
        code, out, err = fea(capsys, "--local", *path, "--areas", '["runtime"]')
        assert code == 0, err
        assert {c.area for c in DoctorReport.model_validate(one_json(out)).checks} == {"runtime"}
    code, out, _ = fea(capsys, "--local", "--output", "text", "doctor", "--areas", '["runtime"]')
    assert code == 0 and out.startswith("fea doctor: ") and "Runtime environment" in out
    code, out, _ = fea(capsys, "doctor", "--help")
    assert code == 0 and "Short for `fea system doctor`." in out and "--deep" in out
    assert "\n  doctor" in fea(capsys, "--help")[1]
    assert one_json(fea(capsys, "schema", "doctor")[1])["name"] == "system.doctor"


def test_an_alias_gives_way_to_a_registered_name_and_needs_its_target(monkeypatch):
    echo = REGISTRY["clitest.echo"]
    monkeypatch.setattr(icli, "ALIASES", {"clitest": "clitest.echo", "gone": "no.such", "echo": "clitest.echo"})
    app = icli.build_app({echo.name: echo})
    assert app["clitest"]["echo"] is not None and app["clitest"].default_command is None
    assert "gone" not in app and "echo" in app


def test_unit_error_exits_2_with_a_hint(capsys):
    code, out, err = fea(capsys, "--local", "clitest", "echo", "hi", "2 bananas")
    assert code == 2
    assert "error [unit_error]: size: unknown unit in '2 bananas'" in err and "hint:" in err and "'2 mm'" in err
    assert one_json(out)["error"]["code"] == "unit_error"
    code, out, err = fea(capsys, "--local", "clitest", "echo", "hi", "2 s")  # a time is not a length
    assert code == 2 and "wrong kind of unit" in err


@pytest.mark.parametrize(("args", "code", "error_code"), [
    (["clitest", "fail", "--kind", "input"], 2, "invalid_input"),
    (["clitest", "fail", "--kind", "not_supported"], 3, "not_supported"),
    (["clitest", "fail", "--kind", "crash"], 1, "internal_error"),
    (["clitest", "fail", "--kind", "bogus"], 2, "invalid_input"),  # not one of the choices (cyclopts)
    (["clitest", "echo", "hi"], 2, "invalid_input"),  # the required size is missing (pydantic)
    (["clitest", "echo", "hi", "1", "--count", "3.5"], 2, "invalid_input"),
    (["clitest", "echo", "hi", "1", "--nested", "{oops"], 2, "invalid_input"),
    (["clitest", "echo", "--json", "[1, 2]"], 2, "invalid_input"),
    (["clitest", "nope"], 2, "invalid_input"),
    (["--output", "xml", "clitest", "echo"], 2, "invalid_input"),
    (["--timeout", "soon", "version"], 2, "invalid_input"),
])
def test_exit_codes(capsys, args, code, error_code):
    got, out, err = fea(capsys, "--local", "--output", "json", *args) if args[0] != "--output" else fea(capsys, *args)
    assert got == code, err
    assert err.startswith("error [")
    if args[:2] != ["--timeout", "soon"]:
        assert one_json(out)["error"]["code"] == error_code


def test_errors_in_text_mode_stay_off_stdout(capsys):
    code, out, err = fea(capsys, "--local", "--output", "text", "clitest", "fail", "--kind", "not_supported")
    assert code == 3 and out == "" and "not_supported" in err


def test_long_running_waits_with_progress_on_stderr(capsys):
    code, out, err = fea(capsys, "--local", "clitest", "sleep", "--seconds", "0.3", "--steps", "3")
    assert code == 0 and one_json(out) == {"slept": 0.3, "steps": 3}
    assert " 33% step 1 of 3" in err and "100% step 3 of 3" in err and "] succeeded" in err
    code, out, err = fea(capsys, "--local", "--quiet", "clitest", "sleep", "--seconds", "0.05", "--steps", "1")
    assert code == 0 and err == ""


def test_failed_job_exit_code(capsys):
    code, out, err = fea(capsys, "--local", "clitest", "sleep", "--seconds", "0.05", "--steps", "1", "--fail")
    assert code == 3 and one_json(out)["error"]["code"] == "not_supported"


def test_no_wait_needs_a_server(capsys):
    code, out, err = fea(capsys, "--local", "--no-wait", "clitest", "sleep")
    assert code == 2 and "--no-wait needs the running engine" in err


def test_local_job_commands_are_refused(capsys):
    code, out, err = fea(capsys, "--local", "job", "list")
    assert code == 2 and one_json(out)["error"]["code"] == "invalid_input" and "needs the running engine" in err


def test_local_wait_timeout_cancels_the_job(capsys, monkeypatch):
    seen = []
    real_cancel = LocalEngine.cancel
    monkeypatch.setattr(LocalEngine, "cancel", lambda self, job_id: (seen.append((self, job_id)), real_cancel(self, job_id))[1])
    code, out, err = fea(capsys, "--local", "--timeout", "0.3", "clitest", "sleep", "--seconds", "5", "--steps", "50")
    error = one_json(out)["error"]
    assert code == 124 and error["code"] == "wait_timeout" and "it was cancelled" in error["message"]
    engine, job_id = seen[0]
    assert job_id == error["details"]["job_id"] and engine.get_job(job_id).state == "cancelled"


def test_engine_not_running(capsys):
    code, out, err = fea(capsys, "clitest", "echo", "hi", "1")
    assert code == 1 and one_json(out)["error"]["code"] == "engine_not_running"
    assert "fea serve" in err and "--local" in err


# ------------------------------------------------------------------ HTTP
def test_http_call_and_wait(capsys, engine_http):
    code, out, _ = fea(capsys, *http_args(engine_http), "clitest", "echo", "hi", "4 mm")
    assert code == 0 and one_json(out)["size_m"] == pytest.approx(0.004)
    code, out, err = fea(capsys, *http_args(engine_http), "clitest", "sleep", "--seconds", "0.3", "--steps", "3")
    assert code == 0 and one_json(out) == {"slept": 0.3, "steps": 3} and "100% step 3 of 3" in err


def test_http_unit_error_from_flags(capsys, engine_http):
    code, out, err = fea(capsys, *http_args(engine_http), "clitest", "echo", "hi", "2 bananas")
    assert code == 2 and one_json(out)["error"]["code"] == "unit_error"


def test_no_wait_then_job_commands(capsys, engine_http):
    code, out, err = fea(capsys, *http_args(engine_http), "--no-wait", "clitest", "sleep", "--seconds", "0.4", "--steps", "4")
    assert code == 0
    record = one_json(out)
    job_id = record["id"]
    assert record["command"] == "clitest.sleep" and record["state"] in ("queued", "running") and f"fea job wait {job_id}" in err
    code, out, _ = fea(capsys, *http_args(engine_http), "job", "get", job_id)
    assert code == 0 and one_json(out)["id"] == job_id
    code, out, err = fea(capsys, *http_args(engine_http), "job", "wait", job_id)
    assert code == 0 and one_json(out)["state"] == "succeeded" and one_json(out)["result"] == {"slept": 0.4, "steps": 4}
    code, out, _ = fea(capsys, *http_args(engine_http), "job", "events", job_id, "--after", "2")
    events = one_json(out)
    assert events and all(e["seq"] > 2 for e in events) and events[-1]["message"] == "succeeded"
    code, out, _ = fea(capsys, *http_args(engine_http), "job", "list", "--state", "succeeded")
    assert code == 0 and job_id in [j["id"] for j in one_json(out)]
    code, out, _ = fea(capsys, *http_args(engine_http), "job", "get", job_id, "--events")
    assert len(one_json(out)["events"]) >= 6
    code, out, _ = fea(capsys, *http_args(engine_http), "--output", "text", "job", "events", job_id, "--follow")
    assert code == 0 and "succeeded" in out


def test_job_cancel_and_wait_exit_code(capsys, engine_http):
    code, out, _ = fea(capsys, *http_args(engine_http), "--no-wait", "clitest", "sleep", "--seconds", "5", "--steps", "50")
    job_id = one_json(out)["id"]
    code, out, _ = fea(capsys, *http_args(engine_http), "job", "cancel", job_id)
    assert code == 0 and one_json(out)["id"] == job_id
    code, out, err = fea(capsys, *http_args(engine_http), "job", "wait", job_id)
    assert code == 1 and one_json(out)["state"] == "cancelled" and "cancelled" in err
    code, out, _ = fea(capsys, *http_args(engine_http), "job", "get", "job_nothere")
    assert code == 2 and one_json(out)["error"]["code"] == "not_found"


def test_wait_timeout_exits_124(capsys, engine_http):
    code, out, err = fea(capsys, *http_args(engine_http), "--timeout", "0.3", "clitest", "sleep", "--seconds", "5", "--steps", "50")
    error = one_json(out)["error"]
    assert code == 124 and error["code"] == "wait_timeout" and "keeps running" in error["message"]
    engine_http[2].cancel(error["details"]["job_id"])


def test_ctrl_c_cancels_the_job_in_process(capsys, engine_http, monkeypatch):
    from fea.interfaces.client import EngineClient

    real_events = EngineClient.events
    calls = {"n": 0}

    def interrupting(self, job_id, after=0):
        calls["n"] += 1
        if calls["n"] == 3:
            calls["job"] = job_id
            raise KeyboardInterrupt
        return real_events(self, job_id, after)

    monkeypatch.setattr(EngineClient, "events", interrupting)
    code, out, err = fea(capsys, *http_args(engine_http), "clitest", "sleep", "--seconds", "5", "--steps", "50")
    assert code == 130 and "asking the engine to cancel" in err
    assert engine_http[2].wait(calls["job"], timeout=10).state == "cancelled"


@pytest.mark.skipif(sys.platform != "win32", reason="Ctrl+Break is a Windows console event")
def test_ctrl_break_cancels_the_job_in_a_subprocess(engine_http):
    proc = subprocess.Popen(
        [PY, "-m", "fea.cli", *http_args(engine_http), "clitest", "sleep", "--seconds", "20", "--steps", "200"],
        cwd=ROOT, env=_sub_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    job_id = None
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        line = proc.stderr.readline()
        if "%" in line:
            job_id = line.split("]")[0].lstrip("[")
            break
    assert job_id, "the CLI never showed progress"
    proc.send_signal(signal.CTRL_BREAK_EVENT)
    out, err = proc.communicate(timeout=30)
    assert proc.returncode == 130, err
    assert json.loads(out)["error"]["code"] == "interrupted"
    assert engine_http[2].wait(job_id, timeout=10).state == "cancelled"


# ------------------------------------------------- commands, schema, help
def test_commands_lists_every_registered_command(capsys):
    code, out, _ = fea(capsys, "commands")
    rows = one_json(out)["commands"]
    assert code == 0 and {r["name"] for r in rows} == set(REGISTRY)
    echo = next(r for r in rows if r["name"] == "clitest.echo")
    assert echo["cli"] == "fea clitest echo" and echo["summary"] == "Echo the input back (test command)."
    code, out, _ = fea(capsys, "commands", "--debug")
    data = one_json(out)
    assert "load_errors" in data and data["modules"]["clitest.echo"] == "test_cli_cmds"


def test_a_broken_command_module_fails_the_list_and_not_the_other_commands(capsys, monkeypatch, tmp_path):
    (tmp_path / "broken_cli_mod.py").write_text("raise ImportError('this module is broken on purpose')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds,broken_cli_mod")
    monkeypatch.setattr(icli, "_LOADED", False)
    monkeypatch.setattr(icli, "_LOAD_ERRORS", {})
    code, out, err = fea(capsys, "commands", "--debug")
    assert code == 1 and "broken on purpose" in one_json(out)["load_errors"]["broken_cli_mod"]
    code, out, err = fea(capsys, "commands")
    assert code == 1 and "failed to load" in err  # a list that lacks commands is not a success
    assert "clitest.echo" in {row["name"] for row in one_json(out)["commands"]}  # what there is, is listed all the same
    code, out, _ = fea(capsys, "--local", "clitest", "deep", "make-thing")
    assert code == 0


def test_schema_prints_valid_json_schemas(capsys):
    import jsonschema

    code, out, _ = fea(capsys, "schema", "clitest.echo")
    doc = one_json(out)
    assert code == 0 and doc["name"] == "clitest.echo" and doc["long_running"] is False
    jsonschema.Draft202012Validator.check_schema(doc["input"])
    jsonschema.Draft202012Validator.check_schema(doc["output"])
    jsonschema.validate({"label": "a", "size": "2 mm"}, doc["input"])
    code, out, _ = fea(capsys, "schema", "clitest", "echo")
    assert one_json(out)["input"] == doc["input"]
    code, out, _ = fea(capsys, "schema")
    everything = one_json(out)["commands"]
    assert set(everything) == set(REGISTRY)
    for entry in everything.values():
        jsonschema.Draft202012Validator.check_schema(entry["input"])
        if entry["output"] is not None:
            jsonschema.Draft202012Validator.check_schema(entry["output"])


def _paths() -> tuple[list[list[str]], list[list[str]]]:
    leaves = [[icli.cli_segment(s) for s in name.split(".")] for name in sorted(REGISTRY)]
    groups = sorted({tuple(p[:k]) for p in leaves for k in range(1, len(p))})
    builtin = [["version"], ["commands"], ["schema"], ["serve"], ["stop"], ["mcp-headers"], ["job"], *[["job", c] for c in ("get", "list", "cancel", "wait", "events")]]
    return leaves + builtin, [list(g) for g in groups]


def test_help_for_every_command_and_group(capsys):
    leaves, groups = _paths()
    for path in [[], *groups, *leaves]:
        code, out, err = fea(capsys, *path, "--help")
        assert code == 0 and out.startswith("Usage: fea"), (path, err)
        assert "error" not in err.lower(), (path, err)
    code, out, _ = fea(capsys, "clitest", "echo", "--help")
    assert "LABEL, --label" in out and "--finish CHOICE" in out and "[choices: rough, fine]" in out
    assert "--flag, --no-flag" in out and "--json JSON|@FILE|-" in out and "--nested JSON" in out
    code, out, _ = fea(capsys, "clitest", "sleep", "--help")
    assert "Runs as a job" in out
    code, out, _ = fea(capsys, "--help")
    assert "Global options:" in out and "--local" in out and "clitest" in out


def test_version(capsys):
    from fea import __version__

    assert fea(capsys, "version")[1].strip() == json.dumps({"version": __version__})
    assert fea(capsys, "--output", "text", "version")[1].strip() == f"fea {__version__}"
    assert one_json(fea(capsys, "version", "--output", "json")[1]) == {"version": __version__}


def test_fingerprints_match_the_registry():
    prints = cli_fingerprint()
    assert set(prints) == set(REGISTRY)
    from fea.interfaces import http

    assert prints == http.registry_fingerprint()


def test_options_are_exactly_the_schema_fields():
    for spec in REGISTRY.values():
        schema, _ = icli.schema_pair(spec)
        plan = icli.plan_parameters(schema)
        assert {o.key for o in plan.opts.values()} == set(schema.get("properties", {})), spec.name


def test_static_index_matches_the_registry():
    icli.load_commands_tolerant()
    index = icli.static_index()
    assert index is not None
    found = {e.name: (e.summary, e.long_running) for e in index}
    modules = {"test_cli_cmds"} | {n for n in icli._LOAD_ERRORS} | {f"fea.commands.{p.stem}" for p in (ROOT / "src/fea/commands").glob("*.py")}
    expected = {s.name: (s.summary, s.long_running) for s in REGISTRY.values() if s.handler.__module__ in modules}
    assert found == expected


def test_help_only_decides_the_fast_path():
    index = [icli.IndexEntry("geometry.import", "x"), icli.IndexEntry("study.run.now", "y")]
    assert icli.help_only([], index) and icli.help_only(["--help"], index) and icli.help_only(["version"], index)
    assert icli.help_only(["geometry", "--help"], index) and icli.help_only(["study", "run", "-h"], index)
    assert icli.help_only(["job", "wait", "--help"], index) and icli.help_only(["serve", "--help"], index)
    assert not icli.help_only(["geometry", "import", "--help"], index)
    assert not icli.help_only(["geometry", "import", "a.step"], index) and not icli.help_only(["commands"], index)


def test_render_text():
    text = icli.render_text({"a": 1.23456789, "rows": [{"x": 1, "y": "b"}, {"x": 2}], "img": {"path": "p.png", "mime_type": "image/png"}})
    assert "a: 1.23457" in text and "image written: p.png" in text
    assert [line.split() for line in text.splitlines()[2:4]] == [["x", "y"], ["-", "-"]]


# ------------------------------------------------------------- subprocess
def _sub_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env.update(extra)
    return env


def run_fea(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([PY, "-m", "fea.cli", *args], cwd=ROOT, env=_sub_env(), input=stdin, capture_output=True, text=True, timeout=120)


def test_subprocess_local_flags_json_and_text():
    res = run_fea("--local", "clitest", "echo", "hi", "2 mm", "--count", "2", "--nested", '{"a": 3}')
    assert res.returncode == 0, res.stderr
    assert test_cli_cmds.EchoOut.model_validate_json(res.stdout).nested.a == 3
    res = run_fea("--local", "clitest", "echo", "--json", "-", "--output", "text", stdin=json.dumps({"label": "in", "size": "1 cm"}))
    assert res.returncode == 0 and "size_m: 0.01" in res.stdout and "label: in" in res.stdout


def test_subprocess_unit_error():
    res = run_fea("--local", "clitest", "echo", "hi", "2 bananas")
    assert res.returncode == 2 and "unknown unit in '2 bananas'" in res.stderr and "hint:" in res.stderr
    assert json.loads(res.stdout)["error"]["code"] == "unit_error"


def test_subprocess_long_running_local():
    res = run_fea("--local", "clitest", "sleep", "--seconds", "0.2", "--steps", "2")
    assert res.returncode == 0 and json.loads(res.stdout) == {"slept": 0.2, "steps": 2} and " 50% step 1 of 2" in res.stderr


def test_subprocess_no_wait_then_job_get(engine_http):
    res = run_fea(*http_args(engine_http), "--no-wait", "clitest", "sleep", "--seconds", "0.2", "--steps", "2")
    assert res.returncode == 0, res.stderr
    job_id = json.loads(res.stdout)["id"]
    res = run_fea(*http_args(engine_http), "job", "wait", job_id)
    assert res.returncode == 0 and json.loads(res.stdout)["state"] == "succeeded"


_PROBE = """
import io, json, sys, time, contextlib
t = time.perf_counter()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    from fea.cli import main
    code = main(sys.argv[1:])
heavy = sorted({m for m in sys.modules for h in HEAVY if m == h or m.startswith(h + ".")})
print(json.dumps({"code": code, "heavy": heavy, "seconds": time.perf_counter() - t, "out": buf.getvalue()[:200]}))
"""


@pytest.mark.parametrize("args", [["--help"], ["version"], ["clitest", "--help"], ["system", "--help"], ["job", "wait", "--help"], []])
def test_help_and_version_import_nothing_heavy(args):
    probe = f"HEAVY = {HEAVY!r}\n" + _PROBE
    res = subprocess.run([PY, "-c", probe, *args], cwd=ROOT, env=_sub_env(), capture_output=True, text=True, timeout=120)
    report = json.loads(res.stdout.strip().splitlines()[-1])
    assert report["code"] == 0 and report["heavy"] == [], report


def _wall(args: list[str], repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        subprocess.run([PY, "-m", "fea.cli", *args], cwd=ROOT, env=_sub_env(), capture_output=True, timeout=120, check=True)
        best = min(best, time.perf_counter() - t)
    return best


#: Generous ceiling for the cold start of `fea --help` (seconds, best of 3); the machine is shared during tests.
COLD_START_LIMIT_S = 3.0


def test_cold_start_time():
    times = {"fea --help": _wall(["--help"]), "fea version": _wall(["version"])}
    print(f"\ncold start, best of 3: {json.dumps({k: round(v, 3) for k, v in times.items()})}")
    assert all(t < COLD_START_LIMIT_S for t in times.values()), times


def test_fea_serve_then_commands_find_it_through_discovery(tmp_path):
    state = tmp_path / "state"
    env = _sub_env(FEA_STATE_DIR=str(state), FEA_WORKSPACE=str(tmp_path / "ws"))
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    server = subprocess.Popen([PY, "-m", "fea.cli", "--local", "serve", "--port", "0", "--no-mcp", "--log-level", "warning"],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=flags)

    def fea_sub(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run([PY, "-m", "fea.cli", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)

    try:
        deadline = time.monotonic() + 90
        while not (state / "engine.json").is_file():
            assert server.poll() is None and time.monotonic() < deadline, server.stderr.read() if server.poll() is not None else "timeout"
            time.sleep(0.1)
        res = fea_sub("clitest", "echo", "hi", "2 mm")
        assert res.returncode == 0, res.stderr
        assert json.loads(res.stdout)["size_m"] == pytest.approx(0.002)
        res = fea_sub("--no-wait", "clitest", "sleep", "--seconds", "0.2", "--steps", "2")
        job_id = json.loads(res.stdout)["id"]
        res = fea_sub("job", "wait", job_id)
        assert res.returncode == 0 and json.loads(res.stdout)["result"] == {"slept": 0.2, "steps": 2}
        assert fea_sub("system", "ping").returncode == 0
    finally:
        if sys.platform == "win32":
            server.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            server.terminate()
        try:
            server.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.communicate()
    assert not (state / "engine.json").exists()


def test_the_limits_of_a_job_are_options_of_the_commands_that_run_as_jobs(capsys, monkeypatch, tmp_path):
    seen = []
    submit = LocalEngine.submit

    def noting(self, command, args, *, idempotency_key=None, **limits):
        seen.append(limits)
        return submit(self, command, args, idempotency_key=idempotency_key)

    monkeypatch.setattr(LocalEngine, "submit", noting)
    sleep = ("--local", "clitest", "sleep", "--seconds", "0.05", "--steps", "1")
    assert fea(capsys, *sleep)[0] == 0
    assert fea(capsys, *sleep, "--job-time-limit", "600", "--job-memory-limit", "0")[0] == 0
    assert seen == [{}, {"time_limit_s": 600.0, "memory_limit_gb": 0.0}]
    for wrong in ("-5", "nan"):
        code, _, err = fea(capsys, *sleep, f"--job-time-limit={wrong}")
        assert code == 2 and "--job-time-limit" in err
    assert len(seen) == 2
    monkeypatch.undo()
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds")
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    code, _, err = fea(capsys, *sleep, "--job-time-limit", "600")
    assert code != 0 and "cannot have a time or memory limit" in err
    code, _, err = fea(capsys, "--local", "clitest", "echo", "hi", "2 mm", "--job-time-limit", "600")  # a short command has no such option
    assert code == 2 and "--job-time-limit" in err
