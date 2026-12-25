"""The options of ``fea serve`` that admit an origin, a host or another address, and ``fea mcp-stdio``."""

import contextlib
import logging
import subprocess
import sys
import threading
import time

import pytest
from test_mcp_http import StdioChild, assert_only_protocol_frames
from test_security_live import raw, request_bytes

from fea.cli import main
from fea.core.workspace import Workspace
from fea.engine.service import EngineService
from fea.interfaces import auth, server
from fea.interfaces import cli as icli

ORIGIN, OTHER = "http://tauri.localhost", "http://second.localhost:5173"


@pytest.fixture
def handed_on(monkeypatch):
    """What ``fea serve <options>`` and ``python -m fea.interfaces.server <options>`` give to ``serve``, which does not start."""

    def run(entry, *options: str) -> dict:
        seen = {}

        def serve(engine=None, *, host="127.0.0.1", port=None, workspace=None, state_dir=None, local=False, allowed_origins=None, allowed_hosts=None,
                  allow_non_loopback=False, mcp="auto", log_level="info"):
            seen.update({k: v for k, v in locals().items() if k not in ("seen", "engine")})
            return 0

        monkeypatch.setattr(server, "serve", serve)
        assert entry(options) == 0
        return {k: v or None for k, v in seen.items()}  # an empty list and None both admit nothing

    return run


def by_cli(options) -> int:
    return main(["serve", *options])


def by_module(options) -> int:
    return server.main(list(options))


@pytest.mark.parametrize("options", [
    (), ("--allow-origin", ORIGIN), ("--allow-origin", ORIGIN, "--allow-origin", OTHER, "--no-mcp"),
    ("--host", "0.0.0.0", "--allow-non-loopback", "--allow-host", "fea.lan:47815", "--allow-host", "10.0.0.5"),
])
def test_both_ways_to_start_the_engine_mean_the_same(handed_on, options):
    given = handed_on(by_cli, *options)
    assert given == handed_on(by_module, *options)
    assert given["allowed_origins"] == ([o for o in options if o in (ORIGIN, OTHER)] or None)
    if not options:
        assert given["host"] == "127.0.0.1" and given["allow_non_loopback"] is None and given["allowed_hosts"] is None


def test_the_help_lists_the_options(capsys):
    assert main(["serve", "--help"]) == 0
    said = capsys.readouterr().out
    assert all(option in said for option in ("--allow-origin", "--allow-host", "--allow-non-loopback"))
    assert "--no-allow" not in said and "--empty-allow" not in said


@pytest.mark.parametrize(("options", "code", "named"), [
    (("--host", "0.0.0.0"), 2, "refusing to listen on 0.0.0.0"),
    (("--host", "0.0.0.0", "--allow-host", "fea.lan", "--allow-origin", ORIGIN), 2, "refusing to listen on 0.0.0.0"),  # neither is the switch
    (("--allow-origin", "*"), 1, "wildcard origins are not allowed"),
    (("--allow-origin", ORIGIN, "--allow-origin", "http://*.example.com"), 1, "wildcard origins are not allowed"),
])
def test_what_the_server_refuses_fea_serve_refuses(tmp_path, caplog, options, code, named):
    with caplog.at_level(logging.ERROR, logger="fea.interfaces.server"):
        assert main(["--local", "serve", "--port", "0", "--no-mcp", "--workspace", str(tmp_path / "ws"), "--state-dir", str(tmp_path / "state"), *options]) == code
    assert named in caplog.text and not (tmp_path / "state" / auth.DISCOVERY_FILENAME).exists()


@contextlib.contextmanager
def started(folder, monkeypatch, *options: str):
    """``fea serve <options>`` in a thread, for real, on a free loopback port."""
    built, real = [], server.build_server
    monkeypatch.setattr(server, "build_server", lambda *a, **k: built.append(real(*a, **k)) or built[-1])
    line = ["--local", "--quiet", "serve", "--port", "0", "--no-mcp", "--workspace", str(folder / "ws"), "--state-dir", str(folder / "state"), *options]
    thread = threading.Thread(target=main, args=(line,), daemon=True)
    thread.start()
    end = time.monotonic() + 60
    while not (built and built[0].uvicorn.started):
        assert thread.is_alive() and time.monotonic() < end, "the server did not start"
        time.sleep(0.02)
    live = built[0]
    live.token = auth.read_token(folder / "state" / auth.TOKEN_FILENAME)
    try:
        yield live
    finally:
        live.request_shutdown()
        thread.join(timeout=20)


def test_only_a_named_origin_is_admitted_and_it_still_needs_the_token(tmp_path, monkeypatch):
    with started(tmp_path, monkeypatch, "--allow-origin", ORIGIN) as live:
        assert live.host == "127.0.0.1"
        status, text = raw(live, request_bytes(live, f"Origin: {ORIGIN}"))
        assert status == 200 and f"access-control-allow-origin: {ORIGIN}" in text.lower()
        assert raw(live, request_bytes(live, f"Origin: {ORIGIN}", with_token=False))[0] == 401
        for other in (OTHER, "null", f"{ORIGIN}.evil.example.com"):
            assert raw(live, request_bytes(live, f"Origin: {other}"))[0] == 403
        assert raw(live, request_bytes(live, host=f"tauri.localhost:{live.port}"))[0] == 421  # an origin is not a host


def test_without_options_no_origin_is_admitted(tmp_path, monkeypatch):
    with started(tmp_path, monkeypatch) as live:
        assert live.host == "127.0.0.1" and raw(live, request_bytes(live))[0] == 200
        assert raw(live, request_bytes(live, f"Origin: {ORIGIN}"))[0] == 403


def test_a_named_host_is_admitted_and_no_other(tmp_path, monkeypatch):
    with started(tmp_path, monkeypatch, "--allow-host", "fea.lan") as live:
        assert raw(live, request_bytes(live, host="fea.lan"))[0] == 200
        assert raw(live, request_bytes(live, host="fea.lan", with_token=False))[0] == 401
        assert raw(live, request_bytes(live, host="other.lan"))[0] == 421


# --------------------------------------------------------------------------- fea mcp-stdio


class CliChild(StdioChild):
    """``fea mcp-stdio`` as a client starts it."""

    def __init__(self, *words: str):
        real = subprocess.Popen
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(subprocess, "Popen", lambda _args, **io: real([sys.executable, "-m", "fea.cli", *words], **io))
            super().__init__(words[-1])


@pytest.mark.parametrize("words", [("mcp-stdio",), ("--local", "mcp-stdio")])
def test_mcp_on_stdio_runs_commands_and_jobs_and_says_nothing_else(tmp_path, words):
    child = CliChild(*words, "--workspace", str(tmp_path / "ws"))
    try:
        assert child.call(1, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
                          timeout=120)["result"]["serverInfo"]["name"] == "fea"
        child.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        ping = child.call(2, "tools/call", {"name": "system_ping", "arguments": {}})["result"]
        job = child.call(3, "tools/call", {"name": "system_sleep", "arguments": {"seconds": 0.2, "steps": 2}})["result"]["structuredContent"]
        state = "queued"
        for n in range(4, 10):  # a job of the engine service first starts a worker process
            state = child.call(n, "tools/call", {"name": "job_wait", "arguments": {"job_id": job["id"], "timeout": 20}})["result"]["structuredContent"]["state"]
            if state not in ("queued", "running"):
                break
        lines = child.close()
    finally:
        child.process.kill()
    assert ping["isError"] is False and state == "succeeded" and child.process.returncode == 0, child.stderr()
    assert_only_protocol_frames(lines)


def test_mcp_on_stdio_beside_another_engine_is_refused_in_words(tmp_path):
    with EngineService(Workspace(tmp_path / "ws"), load_commands=False):
        done = subprocess.run([sys.executable, "-m", "fea.cli", "mcp-stdio", "--workspace", str(tmp_path / "ws")], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and done.stdout == "" and "Traceback" not in done.stderr
    assert "another engine process is already serving the workspace" in done.stderr and "/mcp" in done.stderr


def test_an_engine_that_cannot_be_made_leaves_standard_output_empty(monkeypatch, capsys):
    from fea.core.errors import InputError

    def refuse(workspace, *, local):
        raise InputError("a setting is wrong", hint="correct it")

    monkeypatch.setattr(server, "make_engine", refuse)
    assert main(["mcp-stdio"]) == 2
    said = capsys.readouterr()
    assert said.out == "" and "the engine did not start: a setting is wrong" in said.err and "hint: correct it" in said.err
    assert "mcp-stdio" in icli.BUILTINS
