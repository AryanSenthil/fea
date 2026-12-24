"""The ``fea`` command line when something goes wrong around a command: lost progress, late answers, odd input
and output, colliding option names; and which modules one command line imports.
"""

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import test_cli_cmds  # noqa: F401 - registers the test commands
from test_client_support import TOKEN
from test_client_trust import Recorder

from fea.cli import main
from fea.core.errors import FeaError
from fea.engine.api import JobEvent, JobRecord
from fea.engine.local import LocalEngine
from fea.interfaces import cli as icli
from fea.interfaces import client

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds")
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def fea(capsys, *args: str) -> tuple[int, str, str]:
    """Run ``fea <args>`` in this process; returns (exit code, stdout, stderr)."""
    capsys.readouterr()
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def one_json(out: str):
    """Standard output must hold exactly one JSON document, and a strict one."""
    def refuse(literal):
        raise AssertionError(f"{literal} is not JSON")

    assert len(out.splitlines()) == 1, out
    return json.loads(out, parse_constant=refuse)


class FakeEngine:
    """An engine whose job goes through ``states``, one per question; every method can be replaced."""

    def __init__(self, *states: str, **methods):
        self.states = list(states)
        self.cancelled = self.closed = 0
        vars(self).update(methods)

    def _job(self) -> JobRecord:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return JobRecord(id="J", command="clitest.sleep", args={}, state=state, result={"slept": 1.0, "steps": 1} if state == "succeeded" else None,
                         error={"code": "not_supported", "message": "no"} if state == "failed" else None)

    def call(self, command, args):
        return {"ok": True}

    def submit(self, command, args, idempotency_key=None):
        return JobRecord(id="J", command=command, args=args, state="queued")

    def wait(self, job_id, timeout=None):
        time.sleep(min(timeout or 0, 0.02))
        return self._job()

    def events(self, job_id, after=0):
        return []

    def cancel(self, job_id):
        self.cancelled += 1
        return JobRecord(id="J", command="x", args={}, state="running")

    def close(self):
        self.closed += 1


@pytest.fixture
def use(monkeypatch):
    def go(engine):
        monkeypatch.setattr(icli, "open_engine", lambda g: engine)
        return engine

    return go


def failing(exc):
    def method(*args, **kwargs):
        raise exc

    return method


# --------------------------------------------------------------------------- following a job (2, 3, 4)


def test_lost_progress_does_not_lose_the_result(capsys, use):
    use(FakeEngine("running", "running", "succeeded", events=failing(FeaError("events are broken", code="internal_error"))))
    code, out, err = fea(capsys, "clitest", "sleep")
    assert code == 0 and one_json(out) == {"slept": 1.0, "steps": 1}
    assert err.count("progress is not available: events are broken") == 1


def test_progress_comes_back_after_a_failure(capsys, use):
    answers = [FeaError("busy"), [JobEvent(seq=1, time="t", kind="progress", fraction=0.5, message="half")]]

    def events(job_id, after=0):
        answer = answers.pop(0) if answers else []
        if isinstance(answer, Exception):
            raise answer
        return answer

    use(FakeEngine("running", "running", "succeeded", events=events))
    code, _, err = fea(capsys, "clitest", "sleep")
    assert code == 0 and "50% half" in err


def test_quiet_does_not_ask_for_progress(capsys, use):
    use(FakeEngine("running", "succeeded", events=failing(AssertionError("asked"))))
    assert fea(capsys, "--quiet", "clitest", "sleep")[::2] == (0, "")


def test_the_timeout_holds_when_the_engine_answers_late(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(client, "DEADLINE_GRACE_S", 0.3)
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    done = {"id": "J", "command": "x", "args": {}, "state": "succeeded"}
    with Recorder(body=done, delay=6) as slow:
        started = time.monotonic()
        code, out, _ = fea(capsys, "--url", slow.url, "--token-file", str(token_file), "job", "wait", "J", "--timeout", "0.1")
        took = time.monotonic() - started
    error = one_json(out)["error"]
    assert code == 124 and error["code"] == "wait_timeout" and error["details"] == {"job_id": "J", "state": "unknown"}
    assert "did not answer in time" in error["message"] and "keeps running" not in error["message"] and took < 4


@pytest.mark.parametrize(("end", "code"), [("succeeded", 0), ("failed", 3)])
def test_a_local_job_that_ends_just_as_the_timeout_passes_is_reported_as_it_ended(capsys, use, end, code):
    engine = use(FakeEngine("running", end))
    got, out, err = fea(capsys, "--local", "--timeout", "0", "clitest", "sleep")
    assert got == code and engine.cancelled == 1 and "was cancelled" not in out + err
    assert one_json(out) == {"slept": 1.0, "steps": 1} if end == "succeeded" else one_json(out)["error"]["code"] == "not_supported"


@pytest.mark.parametrize(("end", "words"), [("cancelled", "it was cancelled"), ("running", "was still running")])
def test_a_local_timeout_names_the_state_that_was_confirmed(capsys, use, end, words):
    use(FakeEngine("running", end))
    code, out, _ = fea(capsys, "--local", "--timeout", "0", "clitest", "sleep")
    error = one_json(out)["error"]
    assert code == 124 and error["details"]["state"] == end and words in error["message"]


# --------------------------------------------------------------------------- options (5, 11, 18)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1", "1e999"])
@pytest.mark.parametrize("leading", [True, False])
def test_an_unusable_timeout_is_refused_before_anything_runs(capsys, use, value, leading):
    engine = use(FakeEngine("running", "succeeded"))
    option = [f"--timeout={value}"]
    code, out, err = fea(capsys, *(option if leading else []), "--output", "json", "clitest", "sleep", *([] if leading else option))
    assert code == 2 and "--timeout" in err and engine.closed == 0
    assert one_json(out)["error"]["code"] == "invalid_input" if out else leading


@pytest.mark.parametrize("args", [
    ["job", "get", "--output", "json"], ["job", "get", "--output=json"], ["clitest", "echo", "a", "1", "--nope", "--output", "json"],
    ["clitest", "nope", "--output", "json"],
])
def test_a_parse_error_keeps_the_output_format_given_after_the_command(capsys, monkeypatch, args):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    code, out, err = fea(capsys, *args)
    assert code == 2 and one_json(out)["error"]["code"] == "invalid_input" and err.startswith("error [")
    assert fea(capsys, *[a for a in args if "json" not in a and a != "--output"])[1] == ""  # a terminal gets text by default


def test_a_field_named_output_is_not_taken_for_the_format():
    from cyclopts import App

    app = App()
    plan = icli.plan_parameters({"properties": {"output": {"type": "string"}, "n": {"type": "integer"}}})
    app.command(icli._cli_function("x", plan.params, lambda g, v: 0, reserved=plan.flags), name="x")
    assert icli._trailing_output(app, ["x", "--output", "json", "--bad"]) is None
    app.command(icli._cli_function("y", [], lambda g, v: 0), name="y")
    assert icli._trailing_output(app, ["y", "--output", "json", "--bad"]) == "json"


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_a_job_limit_below_one_is_refused(capsys, use, limit):
    engine = use(FakeEngine("running", list_jobs=failing(AssertionError("asked"))))
    code, out, _ = fea(capsys, "job", "list", f"--limit={limit}")
    assert code == 2 and "--limit must be at least 1" in one_json(out)["error"]["message"] and engine.closed == 0


# --------------------------------------------------------------------------- one valid JSON document (12, 13)


@pytest.mark.parametrize("args", [["clitest", "echo", "a", "1"], ["clitest", "sleep"], ["job", "get", "J"]])
def test_a_failure_to_close_the_engine_does_not_add_a_second_document(capsys, use, args):
    use(FakeEngine("succeeded", close=failing(OSError("the pool is stuck")), get_job=lambda job_id, with_events=False: JobRecord(
        id="J", command="x", args={}, state="succeeded")))
    code, out, err = fea(capsys, *args)
    assert code == 0 and "error" not in {k for k, v in one_json(out).items() if v}
    assert "warning: closing the engine failed: OSError: the pool is stuck" in err


def test_the_commands_own_error_survives_a_failure_to_close(capsys, use):
    use(FakeEngine("failed", close=failing(OSError("stuck"))))
    code, out, _ = fea(capsys, "clitest", "sleep")
    assert code == 3 and one_json(out)["error"]["code"] == "not_supported"


def test_non_finite_results_are_printed_as_null_with_a_warning(capsys, use):
    nan, inf = float("nan"), float("inf")
    use(FakeEngine("running", call=lambda command, args: {"a": nan, "b": [1.5, -inf, {"c": inf}], "t": (nan,), "ok": 2.0}))
    code, out, err = fea(capsys, "clitest", "echo", "a", "1")
    assert code == 0 and one_json(out) == {"a": None, "b": [1.5, None, {"c": None}], "t": [None], "ok": 2.0} and "printed as null" in err


@pytest.mark.parametrize("args", [
    ["--scale", "nan"], ["--scale", "1e999"], ["--scale=-inf"], ["--points", "[1, NaN]"], ["--points", "[1e999]"], ["--nested", '{"a": -Infinity}'],
    ["--json", '{"scale": NaN}'], ["--json", '{"points": [1, -1e999]}'], ["--size", "nan"], ["--size", "1e999 mm"],
])
def test_non_finite_input_is_refused(capsys, args):
    code, out, _ = fea(capsys, "--local", "clitest", "echo", "a", *([] if "--size" in args else ["1"]), *args)
    assert code == 2 and one_json(out)["error"]["code"] in ("invalid_input", "unit_error")


@pytest.mark.parametrize("args", [["commands"], ["schema"], ["clitest", "nope"]])
def test_a_reader_that_goes_away_gets_no_traceback(tmp_path, args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(HERE)])}
    proc = subprocess.Popen([sys.executable, "-m", "fea.cli", *args], env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    proc.stdout.close()  # long before the first byte
    err = proc.stderr.read()
    assert proc.wait(60) in (1, 2) and "Traceback" not in err and "Exception ignored" not in err, err
    assert err.startswith("error [output_failed]" if args != ["clitest", "nope"] else "error [invalid_input]"), err


# --------------------------------------------------------------------------- JSON from files and pipes (14)


class Pipe(io.TextIOWrapper):
    """Standard input as Windows opens a pipe: text decoded with a legacy code page."""

    def __init__(self, content: bytes):
        super().__init__(io.BytesIO(content), encoding="cp1252", errors="replace")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le"])
@pytest.mark.parametrize("source", ["pipe", "file"])
def test_json_input_keeps_its_characters(capsys, monkeypatch, tmp_path, encoding, source):
    content = json.dumps({"label": "café 日本.step", "size": "1 mm"}, ensure_ascii=False).encode(encoding)
    path = tmp_path / "in.json"
    path.write_bytes(content)
    monkeypatch.setattr(sys, "stdin", Pipe(content))
    code, out, err = fea(capsys, "--local", "clitest", "echo", "--json", "-" if source == "pipe" else f"@{path}")
    assert code == 0, err
    assert one_json(out)["label"] == "café 日本.step"


@pytest.mark.parametrize("source", ["pipe", "file"])
def test_json_input_in_a_legacy_code_page_is_an_input_error(capsys, monkeypatch, tmp_path, source):
    content = '{"label": "café", "size": 1}'.encode("cp1252")
    path = tmp_path / "in.json"
    path.write_bytes(content)
    monkeypatch.setattr(sys, "stdin", Pipe(content))
    code, out, _ = fea(capsys, "--local", "clitest", "echo", "--json", "-" if source == "pipe" else f"@{path}")
    assert code == 2 and one_json(out)["error"]["code"] == "invalid_input" and "UTF-8" in one_json(out)["error"]["message"]


# --------------------------------------------------------------------------- schema -> options (15, 16, 17)


def options_of(plan: icli._Plan) -> list[str]:
    """Every option name the planned parameters answer to, generated ``--no-`` names included."""
    names = []
    for opt in plan.opts.values():
        names += [opt.flag, *(["--no-" + opt.flag[2:]] if opt.kind == "bool" else [])]
    return [*names, plan.json_flag]


@pytest.mark.parametrize("fields", [
    {"json": "string", "input_json": "string"}, {"json": "string", "input_json": "string", "whole_input_json": "string"},
    {"cache": "boolean", "no_cache": "boolean"}, {"no_cache": "string", "cache": "boolean"}, {"a_b": "string", "a-b": "string", "field_a_b": "string"},
    {"help": "string", "field_help": "string"}, {"x": "boolean", "no_x": "string", "field_no_x": "string"},
])
def test_every_field_gets_an_option_of_its_own(capsys, fields):
    from cyclopts import App

    plan = icli.plan_parameters({"properties": {k: {"type": t} for k, t in fields.items()}})
    names = options_of(plan)
    assert len(names) == len(set(names)) and [o.key for o in plan.opts.values()] == list(fields)
    seen = {}
    app = App(result_action="return_value", exit_on_error=False, print_error=False)
    app.default(icli._cli_function("x", plan.params, lambda g, v: seen.update(icli.collect_input(plan, v)) or 0, reserved=plan.flags))
    for opt in plan.opts.values():  # and that option sets that field only
        seen.clear()
        app([opt.flag] if opt.kind == "bool" else [opt.flag, "v"])
        assert seen == {opt.key: True if opt.kind == "bool" else "v"}


def test_a_schema_that_is_a_reference_still_gets_its_options():
    schema = {"$ref": "#/$defs/Input", "$defs": {"Input": {"type": "object", "properties": {"name": {"type": "string"}, "next": {"$ref": "#/$defs/Input"}},
                                                          "required": ["name"]}}}
    plan = icli.plan_parameters(schema)
    assert [(o.key, o.kind) for o in plan.opts.values()] == [("name", "string"), ("next", "json")]


def test_a_union_with_a_list_of_types_is_given_as_json():
    assert icli.schema_kind({"anyOf": [{"type": ["integer", "null"]}, {"type": "string"}]}, {}) == ("json", ())
    assert icli.schema_kind({"anyOf": [{"type": "number"}, {"type": "string"}, {"type": "null"}]}, {}) == ("quantity", ())


# --------------------------------------------------------------------------- one module per command


PROBE = """
import contextlib, io, json, sys
from fea.interfaces import cli
leading, rest = cli.split_leading_globals(sys.argv[1:])
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    code = cli.run(cli.app_for(rest, cli.static_index()), rest, leading)
names = ("numpy", "fastmcp", "fastapi", "uvicorn", "fea.core", "fea.engine", "fea.engine.registry")
print(json.dumps({"code": code, "out": out.getvalue(), "loaded": [n for n in names if n in sys.modules],
                  "commands": sorted(m for m in sys.modules if m.startswith("fea.commands.") or m == "test_cli_cmds")}))
"""


def probe(tmp_path, *args: str) -> dict:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(HERE)])}
    done = subprocess.run([sys.executable, "-c", PROBE, *args], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_job_commands_import_no_command_module(tmp_path):
    got = probe(tmp_path, "job", "list")
    assert got["code"] == 1 and "engine_not_running" in got["out"] and got["commands"] == [] and got["loaded"] == ["fea.core", "fea.engine"]


def test_a_command_that_lists_the_others_still_finds_them_all(tmp_path):
    got = probe(tmp_path, "--local", "system", "commands")
    assert got["code"] == 0 and "clitest.echo" in got["out"] and "geometry.import" in got["out"]


def test_serve_loads_every_command_first(monkeypatch):
    """The server offers what is registered when it starts, extra modules included."""
    loaded = []
    monkeypatch.setattr(icli, "_full_app", lambda: loaded.append(True))
    icli.app_for(["serve", "--port", "0"], icli.static_index())
    assert loaded == [True]


@pytest.mark.parametrize("args", [
    ["--local", "clitest", "echo", "a", "2 mm"], ["clitest", "echo", "--help"], ["--local", "clitest", "deep", "make-thing"],
])
def test_a_command_imports_only_its_own_module(tmp_path, args):
    got = probe(tmp_path, *args)
    assert got["code"] == 0 and got["commands"] == ["test_cli_cmds"]
    assert not {"fastmcp", "fastapi", "uvicorn"} & set(got["loaded"])


@pytest.mark.parametrize("args", [
    ["clitest", "echo", "--help"], ["clitest", "sleep", "-h"], ["doctor", "--help"], ["system", "ping", "--help"], ["clitest", "--help"], ["job", "wait", "--help"],
    ["clitest", "nope"], ["nope"], ["clitest", "echo"], ["--local", "clitest", "echo", "a", "2 bananas"], ["--local", "clitest", "echo", "a", "1", "--nope"], ["commands"],
    ["schema", "clitest.echo"], ["--help"], [], ["version"], ["job", "get"], ["job", "nope"], ["-x"],
])
def test_loading_one_module_changes_no_answer(capsys, monkeypatch, args):
    from fea.engine.registry import REGISTRY

    icli.load_commands_tolerant()
    known = {e.name for e in icli.static_index()}  # other test files of this process leave their own commands registered
    for name in [n for n in REGISTRY if n not in known]:
        monkeypatch.delitem(REGISTRY, name)
    leading, rest = icli.split_leading_globals(args)

    def answer(app):
        capsys.readouterr()
        return icli.run(app, rest, leading), *capsys.readouterr()

    assert answer(icli.app_for(rest, icli.static_index())) == answer(icli.build_app(load_errors=icli.load_commands_tolerant()))


def test_a_broken_module_is_reported_as_before(capsys, monkeypatch, tmp_path):
    (tmp_path / "fx_broken_cmds.py").write_text(
        "from fea.engine.registry import command\ncommand('fxbroken.go', summary='x', input=None)\nimport no_such_package_here\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "fx_broken_cmds")
    index = icli.static_index()
    assert "fxbroken.go" in [e.name for e in index]
    assert icli.run(icli.app_for(["fxbroken", "go"], index), ["fxbroken", "go"]) == 2
    assert LocalEngine and "error [invalid_input]" in capsys.readouterr().err
