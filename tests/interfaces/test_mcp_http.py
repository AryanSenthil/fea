"""The MCP interface over real HTTP (uvicorn on an ephemeral loopback port) and over stdio (a child process)."""

from __future__ import annotations

import base64
import contextlib
import http.client
import json
import queue
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import test_mcp_support as support
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp import Client as McpClient
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import Route
from test_mcp_support import run

from fea.interfaces import mcp as imcp

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def engine(workspace):
    with support.engine_for(workspace) as eng:
        yield eng


def post(url: str, body: dict, headers: dict[str, str] | None = None) -> tuple[int, str]:
    """One plain HTTP POST, without following redirects."""
    parts = urlsplit(url)
    connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=20)
    try:
        connection.request("POST", parts.path, body=json.dumps(body), headers={
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream", **(headers or {}),
        })
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8", "replace")
    finally:
        connection.close()


def test_the_http_app_lists_and_calls_tools_over_a_real_port(engine):
    progress: list[tuple[float, float | None, str | None]] = []

    async def on_progress(value, total, message):
        progress.append((value, total, message))

    async def main(url: str):
        async with McpClient(url) as client:
            started = time.perf_counter()
            tools = (await client.list_tools()).tools
            listed_in = time.perf_counter() - started
            started = time.perf_counter()
            echo = await client.call_tool("mcptest_echo", {"text": "over http", "length": "5 cm"})
            called_in = time.perf_counter() - started
            picture = await client.call_tool("mcptest_image", {})
            unit = await client.call_tool("mcptest_echo", {"text": "x", "length": "2 bananas"})
            job = await client.call_tool("mcptest_sleep", {"seconds": 1.0, "steps": 5})
            done = await client.call_tool("job_wait", {"job_id": job.structured_content["id"], "timeout": 20}, progress_callback=on_progress)
            return tools, echo, picture, unit, job, done, listed_in, called_in

    app = imcp.http_app(engine, commands=support.SPECS)
    assert app.state.path == imcp.MCP_PATH == "/mcp"
    with support.serving(app) as base:
        tools, echo, picture, unit, job, done, listed_in, called_in = run(main(base + "/mcp"))
        wrong_host, _ = post(base + "/mcp", {}, {"Host": "evil.example"})
        wrong_origin, _ = post(base + "/mcp", {}, {"Origin": "https://evil.example"})

    assert [tool.name for tool in tools] == sorted(spec.tool_name for spec in support.SPECS) + list(support.JOB_TOOLS)
    assert echo.structured_content == {"text": "over http", "length_m": 0.05, "words": ["over", "http"]}
    (image,) = [block for block in picture.content if block.type == "image"]
    assert image.mime_type == "image/png" and support.png_size(base64.b64decode(image.data)) == support.PNG_SIZE
    assert unit.is_error is True and unit.content[0].text.startswith("unit_error: length: unknown unit in '2 bananas'")
    assert job.structured_content["state"] in ("queued", "running")
    assert done.structured_content["state"] == "succeeded"
    # over HTTP the official client sends a progress token, and the job's progress comes back as notifications
    values = [value for value, _, _ in progress]
    assert len(values) >= 2 and values == sorted(set(values))
    # FastMCP's Host and Origin guard is on for this app (off by default in FastMCP itself)
    assert wrong_host == 421 and wrong_origin == 403
    print(f"\n[measured] HTTP tools/list {listed_in * 1000:.0f} ms, echo call {called_in * 1000:.0f} ms")


def test_an_answer_with_large_pictures_reaches_a_default_client_that_waited_for_it(engine):
    """render.modes, then job_wait: "SSE stream failed: Server-sent event exceeded the 1048576 byte limit".

    An answer that follows progress notifications is one event on the stream, and a fastmcp client with default
    settings takes 1 MB in one event. job_get had the same pictures and arrived, as plain JSON.
    """
    sizes = [275_000, 267_000, 315_000, 294_000, 320_000]  # the five animated modes of the first-use trial

    async def main(url: str):
        async with Client(url) as client:  # default settings
            job = await client.call_tool("mcptest_gallery_job", {"sizes": sizes, "pause": 0.25})
            waited = await client.call_tool("job_wait", {"job_id": job.structured_content["id"], "timeout": 40})
            looked = await client.call_tool("job_get", {"job_id": job.structured_content["id"]})
            return waited, looked

    with support.gallery_registered() as gallery, support.serving(imcp.http_app(engine, commands=[*support.SPECS, *gallery])) as base:
        waited, looked = run(main(base + "/mcp"))
    for answer in (waited, looked):
        assert answer.structured_content["state"] == "succeeded"
        shown = [block for block in answer.content if block.type == "image"]
        text = "".join(block.text for block in answer.content if block.type == "text")
        carried = sum(len(block.data) for block in shown) + len(text) + len(json.dumps(answer.structured_content))
        assert len(shown) == 2 and carried < 900_000  # well under the 1,048,576 of one event
        assert text.count("not shown: ") == 3 and "700,000 bytes together" in text
        paths = [shot["path"] for shot in answer.structured_content["result"]["pictures"]]
        assert len(paths) == 5 and all(Path(path).is_file() and path in text for path in paths)  # nothing is lost: every file is named


def test_tasks_work_over_http(engine):
    fastmcp_tasks = pytest.importorskip("fastmcp_tasks")

    async def main(url: str):
        async with Client(url) as client:
            task = await fastmcp_tasks.call_tool_task(client, "mcptest_sleep", {"seconds": 0.8, "steps": 4})
            first = await task.status()
            result = await task.result()
            stopped = await fastmcp_tasks.call_tool_task(client, "mcptest_sleep", {"seconds": 30, "steps": 300})
            await stopped.cancel()
            final = await stopped.wait(timeout=20)
            return task.task_id, first, result, stopped.task_id, final

    with support.serving(imcp.http_app(engine, commands=support.SPECS)) as base:
        task_id, first, result, stopped_id, final = run(main(base + "/mcp"))
    assert first.status in ("working", "completed") and first.task_id == task_id
    assert result.structured_content["id"] == task_id and result.structured_content["result"] == {"slept": 0.8, "steps": 4}
    assert final.status == "cancelled" and engine.get_job(stopped_id).state == "cancelled"
    assert sorted(job.id for job in engine.list_jobs()) == sorted([task_id, stopped_id])


def test_mounted_at_mcp_behind_the_engine_token(engine):
    """The mount the docstring of ``http_app`` describes: an exact route, the parent runs the lifespan and checks the token."""
    auth = pytest.importorskip("fea.interfaces.auth")
    token = secrets.token_urlsafe(32)  # made up for this test; no real token is ever written down
    mcp_app = imcp.http_app(engine, commands=support.SPECS, host_origin_protection=False)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with mcp_app.lifespan(mcp_app):
            yield

    parent = Starlette(
        routes=[Route("/mcp", endpoint=mcp_app, methods=None)], lifespan=lifespan,
        middleware=[Middleware(auth.BearerAuth, token=token)],
    )
    headers = {"Authorization": f"Bearer {token}"}  # what `.mcp.json` sends: "Bearer ${FEA_ENGINE_TOKEN}"

    async def main(url: str):
        async with Client(StreamableHttpTransport(url, headers=headers)) as client:
            tools = await client.list_tools()
            echo = await client.call_tool_mcp("mcptest_echo", {"text": "mounted"})
        with pytest.raises(Exception, match="error response"):  # the client's wording for the 401 checked below
            async with Client(StreamableHttpTransport(url)) as client:
                await client.list_tools()
        return tools, echo

    with support.serving(parent) as base:
        tools, echo = run(main(base + "/mcp"))
        no_token, body = post(base + "/mcp", {})
        with_token, _ = post(base + "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers)
    assert len(tools) == len(support.SPECS) + 4 and echo.structured_content["text"] == "mounted"
    assert no_token == 401 and "unauthorized" in body
    assert with_token not in (307, 308, 401, 404)  # `/mcp` itself answers: no redirect to `/mcp/`


# --------------------------------------------------------------------------- stdio

_STDIO_CHILD = r"""
import os, sys
sys.path[:0] = [sys.argv[2], sys.argv[3]]
import test_mcp_support as support
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, CommandSpec
from fea.interfaces import mcp as imcp

def noisy(ctx, args):
    print("NOISE from print", flush=True)       # a careless library
    os.write(1, b"NOISE from descriptor 1\n")    # a C library or a child process
    return support.EchoOut(text="quiet", length_m=1.0)

specs = [CommandSpec("mcptest.noisy", "Write to standard output while running (test command).", support.EmptyIn, support.EchoOut, noisy)]
if sys.argv[4] == "real":
    from fea.engine.registry import load_commands
    specs += [spec for name, spec in load_commands().items() if name.startswith("system.")]
REGISTRY[specs[0].name] = specs[0]
imcp.run_stdio(LocalEngine(Workspace(sys.argv[1])), commands=specs)
"""


class StdioChild:
    """A child process serving MCP on stdio, driven with hand-written JSON-RPC frames."""

    def __init__(self, workspace: Path, registry: str = "test"):
        self.process = subprocess.Popen(
            [sys.executable, "-c", _STDIO_CHILD, str(workspace), str(ROOT / "src"), str(ROOT / "tests" / "interfaces"), registry],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(ROOT),
        )
        self.lines: list[bytes] = []
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._errors: list[bytes] = []
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=lambda: self._errors.extend(self.process.stderr), daemon=True).start()

    def _pump_stdout(self) -> None:
        for line in self.process.stdout:
            self._queue.put(line)
        self._queue.put(None)  # end of output

    def send(self, frame: dict) -> None:
        self.process.stdin.write(json.dumps(frame).encode("utf-8") + b"\n")
        self.process.stdin.flush()

    def answer(self, request_id: int, timeout: float = 60) -> dict:
        """Read standard output until the response to ``request_id`` arrives; every line read is kept."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self._queue.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                raise AssertionError(f"no answer to request {request_id}; stderr: {self.stderr()[-2000:]}") from None
            if line is None:
                raise AssertionError(f"the server exited; stderr: {self.stderr()[-2000:]}")
            self.lines.append(line)
            try:
                frame = json.loads(line)
            except ValueError:
                continue  # kept in self.lines, where the test finds it
            if isinstance(frame, dict) and frame.get("id") == request_id:
                return frame

    def call(self, request_id: int, method: str, params: dict | None = None, timeout: float = 60) -> dict:
        self.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        return self.answer(request_id, timeout)

    def handshake(self) -> dict:
        info = self.call(1, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "stdio-test", "version": "0"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return info

    def stderr(self) -> str:
        return b"".join(self._errors).decode("utf-8", "replace")

    def close(self) -> list[bytes]:
        """Close standard input, wait for the server to stop, and return every line it wrote to standard output."""
        self.process.stdin.close()
        self.process.wait(timeout=30)
        while True:
            try:
                line = self._queue.get(timeout=5)
            except queue.Empty:
                break
            if line is None:
                break
            self.lines.append(line)
        return self.lines


def assert_only_protocol_frames(lines: list[bytes]) -> None:
    assert lines, "the server wrote nothing to standard output"
    for line in lines:
        frame = json.loads(line)  # a line that is not JSON fails here
        assert isinstance(frame, dict) and frame.get("jsonrpc") == "2.0", line


def test_stdio_stdout_carries_only_protocol_frames_while_a_command_prints(tmp_path):
    child = StdioChild(tmp_path / "ws")
    try:
        info = child.handshake()
        listed = child.call(2, "tools/list")
        called = child.call(3, "tools/call", {"name": "mcptest_noisy", "arguments": {}})
        wrong = child.call(4, "tools/call", {"name": "mcptest_nope", "arguments": {}})
        lines = child.close()
    finally:
        child.process.kill()
    assert info["result"]["serverInfo"]["name"] == "fea"
    assert [tool["name"] for tool in listed["result"]["tools"]] == ["mcptest_noisy", *support.JOB_TOOLS]
    assert called["result"]["structuredContent"] == {"text": "quiet", "length_m": 1.0, "words": []}
    assert wrong["error"]["code"] == -32602
    assert_only_protocol_frames(lines)
    assert len(lines) == 4  # exactly the four answers
    # what the command printed went to standard error instead
    assert "NOISE from print" in child.stderr() and "NOISE from descriptor 1" in child.stderr()


def test_stdio_stdout_stays_clean_while_real_commands_run(tmp_path):
    """The engine's own commands (they import the numeric and GPU libraries) must not leak onto standard output."""
    pytest.importorskip("fea.commands.system")
    child = StdioChild(tmp_path / "ws", registry="real")
    try:
        child.handshake()
        started = time.perf_counter()
        ping = child.call(2, "tools/call", {"name": "system_ping", "arguments": {}})
        version = child.call(3, "tools/call", {"name": "system_version", "arguments": {}})
        doctor = child.call(4, "tools/call", {"name": "system_doctor", "arguments": {}}, timeout=240)
        job = child.call(5, "tools/call", {"name": "system_sleep", "arguments": {"seconds": 0.4, "steps": 4}})
        job_id = job["result"]["structuredContent"]["id"]
        waited = child.call(6, "tools/call", {"name": "job_wait", "arguments": {"job_id": job_id, "timeout": 20}})
        took = time.perf_counter() - started
        lines = child.close()
    finally:
        child.process.kill()
    assert ping["result"]["isError"] is False and ping["result"]["structuredContent"]["engine_version"]
    assert version["result"]["structuredContent"]["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}")
    assert doctor["result"]["isError"] is False, doctor["result"]["content"][0]["text"]
    assert waited["result"]["structuredContent"]["state"] == "succeeded"
    assert_only_protocol_frames(lines)
    assert len(lines) == 6
    print(f"\n[measured] stdio: ping, version, doctor, sleep job and job_wait took {took:.1f} s; stdout had {len(lines)} frames")


def test_a_task_on_the_wire_has_the_fields_the_specification_names(tmp_path):
    """Raw 2026-07-28 frames (no handshake; every request carries its own envelope), read exactly as sent."""
    pytest.importorskip("fea.commands.system")
    envelope = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "raw-test", "version": "0"},
        "io.modelcontextprotocol/clientCapabilities": {"extensions": {"io.modelcontextprotocol/tasks": {}}},
    }
    plain = {**envelope, "io.modelcontextprotocol/clientCapabilities": {}}
    child = StdioChild(tmp_path / "ws", registry="real")
    try:
        discover = child.call(1, "server/discover", {"_meta": envelope})["result"]
        sleep = {"name": "system_sleep", "arguments": {"seconds": 0.3, "steps": 3}}
        created = child.call(2, "tools/call", {**sleep, "_meta": envelope})["result"]
        task_id = created["taskId"]
        got = child.call(3, "tasks/get", {"taskId": task_id, "_meta": envelope})["result"]
        while got["status"] == "working":
            time.sleep(0.1)
            got = child.call(3, "tasks/get", {"taskId": task_id, "_meta": envelope})["result"]
        cancelled = child.call(4, "tasks/cancel", {"taskId": task_id, "_meta": envelope})["result"]
        without = child.call(5, "tasks/get", {"taskId": task_id, "_meta": plain})["error"]
        at_once = child.call(6, "tools/call", {**sleep, "_meta": plain})["result"]
        lines = child.close()
    finally:
        child.process.kill()
    assert discover["supportedVersions"] == ["2026-07-28"]
    assert discover["capabilities"]["extensions"]["io.modelcontextprotocol/tasks"] == {}
    assert discover["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "fea"
    assert set(created) - {"_meta"} == {"resultType", "taskId", "status", "statusMessage", "createdAt", "lastUpdatedAt", "ttlMs", "pollIntervalMs"}
    assert created["resultType"] == "task" and created["status"] == "working" and task_id.startswith("job_")
    assert created["ttlMs"] is None and created["pollIntervalMs"] == 1000  # the key is there, with null
    assert got["status"] == "completed" and got["resultType"] == "complete" and got["ttlMs"] is None
    assert got["result"]["isError"] is False and got["result"]["structuredContent"]["id"] == task_id
    assert got["result"]["structuredContent"]["result"]["steps"] == 3
    assert set(cancelled) - {"_meta"} == {"resultType"}  # an empty acknowledgement
    assert without["code"] == -32021 and "requiredCapabilities" in without["data"]
    # the same call from a client that did not declare tasks: the job record, at once, as an ordinary result
    assert at_once["resultType"] == "complete" and at_once["structuredContent"]["state"] in ("queued", "running")
    assert_only_protocol_frames(lines)
