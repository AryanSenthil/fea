"""The engine launcher: loopback-only bind, discovery file, MCP mounted at /mcp, clean shutdown."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil
import pytest
import test_http_commands as shared

from fea.core.errors import InputError
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.interfaces import auth
from fea.interfaces.server import EngineAlreadyRunning, build_server

# fixtures shared with the other interface test modules
engine = shared.engine
http_commands = shared.http_commands

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
#: Seconds a started engine process gets to write its discovery file.
START_TIMEOUT_S = 90.0


def _wait_for(predicate, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


def test_refuses_non_loopback_bind_without_override(engine, tmp_path):
    for host in ("0.0.0.0", "192.168.1.10", "::", "example.com"):
        with pytest.raises(InputError, match="loopback only"):
            build_server(engine, host=host, port=0, state_dir=tmp_path, mcp=None)
    assert not (tmp_path / auth.TOKEN_FILENAME).exists()


def test_refuses_when_another_engine_is_running(engine, tmp_path):
    parent = psutil.Process().parent()
    record = {"pid": parent.pid, "process_create_time": parent.create_time(), "url": "http://127.0.0.1:1"}
    auth.discovery_path(tmp_path).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(EngineAlreadyRunning):
        build_server(engine, port=0, state_dir=tmp_path, mcp=None)
    # a stale record (dead process) does not block a start
    record["pid"] = 2**31 - 5
    auth.discovery_path(tmp_path).write_text(json.dumps(record), encoding="utf-8")
    server = build_server(engine, port=0, state_dir=tmp_path, mcp=None)
    server._socket.close()


def _toy_mcp():
    fastmcp = pytest.importorskip("fastmcp")
    mcp = fastmcp.FastMCP("toy")

    @mcp.tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    return mcp


def test_in_process_server_with_mcp_mounted(tmp_path, http_commands):
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    eng = LocalEngine(Workspace(tmp_path / "ws"))
    state = tmp_path / "state"
    server = build_server(eng, port=0, state_dir=state, mcp=_toy_mcp(), log_level="warning")
    assert server.host == "127.0.0.1" and server.port > 0
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        record = _wait_for(lambda: auth.read_discovery(state), 20, "the discovery file")
        assert record["port"] == server.port and record["pid"] == os.getpid() and record["mcp_url"].endswith("/mcp")
        token = auth.read_token(record["token_file"])
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(base_url=record["url"], timeout=10) as http:
            assert http.get("/api/health").json()["mcp"] is True
            assert http.post("/mcp", json={}).status_code == 401
            assert http.post("/mcp", json={}, headers={**headers, "Origin": "http://evil.example.com"}).status_code == 403
            assert http.get("/api/commands", headers=headers).status_code == 200
            assert "/api/engine/shutdown" in http.get("/openapi.json", headers=headers).json()["paths"]
            # the event stream through real uvicorn ends when the job ends
            job = http.post("/api/commands/testhttp.sleep", json={"seconds": 0.4, "steps": 4}, headers=headers).json()
            with http.stream("GET", f"/api/jobs/{job['id']}/stream", headers=headers) as stream:
                lines = [line for line in stream.iter_lines() if line.startswith("event:")]
            assert lines.count("event: progress") == 4 and lines[-1] == "event: end"

        async def use_mcp():
            async with Client(StreamableHttpTransport(record["mcp_url"], headers=headers)) as client:
                tools = await client.list_tools()
                result = await client.call_tool("add", {"a": 2, "b": 3})
                return [t.name for t in tools], result

        import asyncio

        names, result = asyncio.run(use_mcp())
        assert names == ["add"] and result.data == 5
    finally:
        server.request_shutdown()
        thread.join(timeout=20)
    assert not thread.is_alive()
    assert not auth.discovery_path(state).exists()
    assert server._engine_stopped


def _start_engine(tmp_path: Path, *extra: str, state_name: str = "state") -> tuple[subprocess.Popen, Path]:
    state = tmp_path / state_name
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop(auth.STATE_DIR_ENV, None)
    log = open(tmp_path / ("engine.log" if state_name == "state" else f"{state_name}.log"), "wb")  # noqa: SIM115 - closed by the caller via the process
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [str(PYTHON), "-m", "fea.interfaces.server", "--port", "0", "--state-dir", str(state),
         "--workspace", str(tmp_path / "ws"), "--log-level", "info", *extra],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
    )
    log.close()
    return proc, state


def _check_running_engine(proc: subprocess.Popen, state: Path, tmp_path: Path, engine_name: str = "LocalEngine") -> dict:
    def ready():
        if proc.poll() is not None:
            raise AssertionError(f"engine exited early:\n{(tmp_path / 'engine.log').read_text(errors='replace')}")
        return auth.read_discovery(state)

    record = _wait_for(ready, START_TIMEOUT_S, "the engine's discovery file")
    # the venv's python.exe is a launcher that runs the real interpreter as its child
    family = {proc.pid} | {c.pid for c in psutil.Process(proc.pid).children(recursive=True)}
    assert record["pid"] in family and record["host"] == "127.0.0.1" and record["engine"] == engine_name
    assert auth.is_private(auth.discovery_path(state)) and auth.is_private(record["token_file"])
    listening = [c for c in psutil.Process(record["pid"]).net_connections(kind="inet") if c.status == psutil.CONN_LISTEN]
    assert listening, "the engine has no listening socket"
    assert {c.laddr.ip for c in listening} == {"127.0.0.1"}
    assert {c.laddr.port for c in listening} == {record["port"]}
    token = auth.read_token(record["token_file"])
    with httpx.Client(base_url=record["url"], timeout=10) as http:
        assert http.get("/api/health").status_code == 200
        assert http.get("/api/commands").status_code == 401
        listed = http.get("/api/commands", headers={"Authorization": f"Bearer {token}"})
        assert listed.status_code == 200
        names = {c["name"] for c in listed.json()}
        assert http.get("/api/jobs", headers={"Authorization": f"Bearer {token}", "Host": "evil.example.com"}).status_code == 421
    return {"record": record, "token": token, "commands": names}


def test_engine_process_stops_cleanly_on_shutdown_request(tmp_path):
    proc, state = _start_engine(tmp_path, "--local", "--no-mcp")
    try:
        info = _check_running_engine(proc, state, tmp_path)
        if "system.ping" in info["commands"]:
            with httpx.Client(base_url=info["record"]["url"], timeout=30) as http:
                r = http.post("/api/commands/system.ping", json={}, headers={"Authorization": f"Bearer {info['token']}"})
                assert r.status_code == 200, r.text
        with httpx.Client(base_url=info["record"]["url"], timeout=10) as http:
            r = http.post("/api/engine/shutdown", headers={"Authorization": f"Bearer {info['token']}"})
            assert r.status_code == 202
        assert proc.wait(timeout=30) == 0
        assert not auth.discovery_path(state).exists()
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="Ctrl+Break is a Windows console signal")
def test_engine_process_stops_cleanly_on_ctrl_break(tmp_path):
    proc, state = _start_engine(tmp_path, "--local", "--no-mcp")
    try:
        _check_running_engine(proc, state, tmp_path)
        try:
            os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
        except OSError as exc:  # no console shared with the child (e.g. a detached test runner)
            pytest.skip(f"cannot send Ctrl+Break here: {exc}")
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pytest.skip("Ctrl+Break did not reach the child (no shared console)")
        log_text = (tmp_path / "engine.log").read_text(errors="replace")
        assert code == 0, log_text
        assert not auth.discovery_path(state).exists()
        assert "Shutting down" in log_text
    finally:
        if proc.poll() is None:
            proc.kill()


def test_port_in_use_is_reported(tmp_path):
    import socket

    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    try:
        eng = LocalEngine(Workspace(tmp_path / "ws"))
        with pytest.raises(OSError):
            build_server(eng, port=holder.getsockname()[1], state_dir=tmp_path / "s", mcp=None)
        eng.close()
    finally:
        holder.close()


def test_real_mcp_tools_match_http_schemas(tmp_path):
    """Cross-interface conformance: every MCP tool's schemas hash equal to the registry and to /openapi.json."""
    pytest.importorskip("fea.interfaces.mcp")
    import asyncio

    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    from fea.engine.registry import REGISTRY
    from fea.interfaces.http import (
        canonical_schema,
        output_from_job_schema,
        registry_fingerprint,
        schema_fingerprint,
        schema_hash,
    )
    from fea.interfaces.server import load_command_modules

    load_command_modules()
    eng = LocalEngine(Workspace(tmp_path / "ws"))
    state = tmp_path / "state"
    server = build_server(eng, port=0, state_dir=state, mcp="auto", log_level="warning")
    assert server.mcp_app is not None, "fea.interfaces.mcp exists but create_mcp did not give a server"
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        record = _wait_for(lambda: auth.read_discovery(state), 20, "the discovery file")
        headers = {"Authorization": f"Bearer {auth.read_token(record['token_file'])}"}

        async def tools():
            async with Client(StreamableHttpTransport(record["mcp_url"], headers=headers)) as client:
                return await client.list_tools()

        listed = {t.name: t for t in asyncio.run(tools())}
        by_tool = {spec.tool_name: name for name, spec in REGISTRY.items() if name in server.app.state.commands}
        expected = registry_fingerprint(by_tool.values())
        from_http = schema_fingerprint(server.app)
        doc = server.app.openapi()
        components = doc["components"]["schemas"]
        mismatched = {}
        for tool_name, name in by_tool.items():
            tool = listed.get(tool_name)
            spec = REGISTRY[name]
            if tool is None:
                got = "missing"
            elif spec.long_running:  # the tool answers with a job record whose result is the command's output
                output = output_from_job_schema(tool.output_schema) if spec.output_model is not None else None
                got = schema_hash(tool.input_schema, output)
            else:
                got = schema_hash(tool.input_schema, tool.output_schema)
            if not (got == expected[name] == from_http[name]):
                mismatched[name] = (got, expected[name], from_http[name])
            if tool is not None and spec.long_running:  # the job records themselves agree too, wording aside
                accepted = doc["paths"][f"/api/commands/{name}"]["post"]["responses"]["202"]
                http_job = canonical_schema(accepted["content"]["application/json"]["schema"], components)
                mcp_job = canonical_schema(tool.output_schema)
                http_job.pop("description", None)
                mcp_job.pop("description", None)
                assert http_job == mcp_job, name
        assert not mismatched, mismatched
    finally:
        server.request_shutdown()
        thread.join(timeout=20)


def test_real_engine_service_end_to_end(tmp_path):
    """The default engine (durable jobs in worker processes) with the real ``system.*`` commands, MCP mounted."""
    pytest.importorskip("fea.engine.service")
    proc, state = _start_engine(tmp_path)
    try:
        info = _check_running_engine(proc, state, tmp_path, engine_name="EngineService")
        assert {"system.ping", "system.settings", "system.commands", "system.sleep"} <= info["commands"]
        headers = {"Authorization": f"Bearer {info['token']}"}
        with httpx.Client(base_url=info["record"]["url"], timeout=60, headers=headers) as http:
            assert http.get("/api/health").json()["mcp"] is True
            for name in ("system.ping", "system.settings", "system.commands", "system.version"):
                r = http.post(f"/api/commands/{name}", json={})
                assert r.status_code == 200, (name, r.text)
            # progress through the event stream
            r = http.post("/api/commands/system.sleep", json={"seconds": 0.5, "steps": 5}, headers={"Idempotency-Key": "a"})
            assert r.status_code == 202
            job = r.json()["id"]
            assert http.post("/api/commands/system.sleep", json={"seconds": 0.5, "steps": 5},
                             headers={"Idempotency-Key": "a"}).json()["id"] == job
            with http.stream("GET", f"/api/jobs/{job}/stream") as stream:
                lines = list(stream.iter_lines())
            kinds = [line.removeprefix("event: ") for line in lines if line.startswith("event:")]
            assert kinds.count("progress") >= 5 and kinds[-1] == "end"
            end = json.loads([line for line in lines if line.startswith("data:")][-1].removeprefix("data:"))
            assert end["state"] == "succeeded" and end["result"]["steps"] == 5
            # cancel
            job = http.post("/api/commands/system.sleep", json={"seconds": 60, "steps": 600}).json()["id"]
            _wait_for(lambda: http.get(f"/api/jobs/{job}").json()["state"] == "running", 60, "the job to run")
            assert http.post(f"/api/jobs/{job}/cancel").status_code == 200
            assert http.get(f"/api/jobs/{job}", params={"wait": 30}).json()["state"] == "cancelled"
            # a second engine on the same workspace is refused with a plain message
            second, state2 = _start_engine(tmp_path, "--no-mcp", state_name="state2")
            assert second.wait(timeout=START_TIMEOUT_S) == 1
            said = (tmp_path / "state2.log").read_text(errors="replace")
            assert "already serving the workspace" in said and "hint:" in said and "Traceback" not in said, said
            assert not auth.discovery_path(state2).exists()
            # stop while a job runs: every process goes away
            job = http.post("/api/commands/system.sleep", json={"seconds": 60, "steps": 600}).json()["id"]
            _wait_for(lambda: http.get(f"/api/jobs/{job}").json()["state"] == "running", 60, "the job to run")
            family = psutil.Process(proc.pid).children(recursive=True)
            assert len(family) >= 2  # the interpreter behind the venv launcher, and at least one worker
            assert http.post("/api/engine/shutdown").status_code == 202
        assert proc.wait(timeout=60) == 0
        _gone, alive = psutil.wait_procs(family, timeout=5)
        assert not alive, alive
        assert not auth.discovery_path(state).exists()
    finally:
        if proc.poll() is None:
            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
            proc.kill()
