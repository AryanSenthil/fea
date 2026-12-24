"""Attacks on the engine port, performed against the real server on an ephemeral loopback port.

Requests that an HTTP library would tidy up (missing or repeated headers, odd ports, odd paths) are
written to the socket byte by byte. The token is generated for each run and never printed.
"""

import contextlib
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import test_http_commands as shared
from test_http_commands import PNG_1X1

from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.interfaces import auth
from fea.interfaces import http as ihttp
from fea.interfaces import server as iserver
from fea.interfaces.server import build_server

# fixture shared with the other interface test modules
http_commands = shared.http_commands

ORIGIN = "http://tauri.localhost"
WINDOWS = sys.platform == "win32"


@contextlib.contextmanager
def serving(folder: Path, **kwargs):
    """The real server around a ``LocalEngine``, running in a thread; yields what an attacker and a client need."""
    engine = LocalEngine(Workspace(folder / "ws"), max_workers=4)
    server = build_server(engine, port=0, state_dir=folder / "state", log_level=kwargs.pop("log_level", "debug"), **kwargs)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.uvicorn.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the server did not start"
        time.sleep(0.02)
    token = auth.read_token(folder / "state" / auth.TOKEN_FILENAME)
    try:
        yield SimpleNamespace(server=server, engine=engine, port=server.port, url=server.url, token=token, host=server.host,
                              headers={"Authorization": f"Bearer {token}"}, root=engine.workspace.root, thread=thread)
    finally:
        server.request_shutdown()
        thread.join(timeout=20)


@pytest.fixture(scope="module")
def live(tmp_path_factory, http_commands):
    """The server as it ships: MCP mounted, one trusted browser origin."""
    pytest.importorskip("fea.interfaces.mcp")
    with serving(tmp_path_factory.mktemp("live"), mcp="auto", allowed_origins=[ORIGIN]) as s:
        yield s


def raw(live, request: bytes, *, timeout: float = 10.0) -> tuple[int, str]:
    """Send bytes as they are; returns (status, everything the server said)."""
    with socket.create_connection((live.host, live.port), timeout=timeout) as sock:
        sock.sendall(request)
        chunks = []
        with contextlib.suppress(TimeoutError, ConnectionError):
            while data := sock.recv(65536):
                chunks.append(data)
    text = b"".join(chunks).decode("latin-1")
    assert text.startswith("HTTP/1.1 "), text[:200]
    return int(text.split(" ", 2)[1]), text


def request_bytes(live, *lines: str, method: str = "GET", target: str = "/api/jobs", host: str | None = "ok", version: str = "1.1",
                  with_token: bool = True, body: bytes = b"") -> bytes:
    head = [f"{method} {target} HTTP/{version}"]
    if host is not None:
        head.append(f"Host: {f'127.0.0.1:{live.port}' if host == 'ok' else host}")
    if with_token:
        head.append(f"Authorization: Bearer {live.token}")
    head += [*lines, f"Content-Length: {len(body)}", "Connection: close"]
    return "\r\n".join(head).encode("latin-1") + b"\r\n\r\n" + body


# --------------------------------------------------------------------------- token


def _every_route(app) -> list[tuple[str, str]]:
    out = []
    for route in app.router.routes:
        path = route.path.replace("{name:path}", "x").replace("{name}", "x").replace("{job_id}", "x")
        for method in route.methods or ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
            out.append((method, path))
    return out


def test_every_route_but_health_needs_the_token(live):
    routes = _every_route(live.server.app)
    paths = {p for _, p in routes}
    assert {"/mcp", "/api/engine/shutdown", "/openapi.json", "/api/files", "/api/jobs/x/stream", "/api/jobs/x/cancel"} <= paths
    assert len(routes) > 20
    public = []
    for method, path in routes:
        for token_line in ((), ("Authorization: Bearer ",), ("Authorization: Bearer " + "x" * 43,)):
            status, text = raw(live, request_bytes(live, *token_line, method=method, target=path, with_token=False))
            if status != 401:
                public.append((method, path, status))
            assert live.token not in text
    assert {(m, p) for m, p, _ in public} == {("GET", "/api/health")}
    assert live.thread.is_alive() and not live.server.uvicorn.should_exit


@pytest.mark.parametrize("target", [
    "/api/health/", "//api/health", "/api//health", "/API/HEALTH", "/api/health/../jobs", "/api/health/..%2fjobs", "/api/health%2f..%2fjobs",
    "/api/health;/../jobs", "/api/health%00", "/api/./health/%2e%2e/jobs", "/mcp/", "//mcp", "/mcp/../api/health/../../mcp", "/MCP",
    "/mcp?token=x", "/api/jobs?access_token=x", "/api/jobs#/api/health", "*",
])
def test_no_path_spelling_reaches_a_route_without_the_token(live, target):
    status, text = raw(live, request_bytes(live, target=target, with_token=False))
    assert status in (400, 401, 404), text[:300]


@pytest.mark.parametrize("target", ["/api/health", "/api%2Fhealth", "/%61pi/health", "/api/health?token=x"])
def test_the_public_path_only_ever_answers_health(live, target):
    status, text = raw(live, request_bytes(live, target=target, with_token=False))
    assert status == 200 and json.loads(text.split("\r\n\r\n", 1)[1])["status"] == "ok"


def test_an_absolute_request_target_does_not_replace_the_host_check(live):
    status, _ = raw(live, request_bytes(live, target=f"http://127.0.0.1:{live.port}/api/jobs", host="evil.example.com"))
    assert status == 421
    status, _ = raw(live, request_bytes(live, target="http://evil.example.com/api/jobs", with_token=False))
    assert status in (400, 401, 404)


@pytest.mark.parametrize("lines", [
    ("Authorization: Bearer wrong", "Authorization: Bearer {token}"), ("Authorization: Bearer {token}", "Authorization: Bearer {token}"),
    ("Authorization: Bearer {token},Bearer x",), ("Authorization: {token}",), ("Authorization: Basic {token}",),
    ("Proxy-Authorization: Bearer {token}",), ("X-Authorization: Bearer {token}",), ("Cookie: token={token}",),
])
def test_only_one_well_formed_bearer_header_is_accepted(live, lines):
    lines = [line.format(token=live.token) for line in lines]
    status, text = raw(live, request_bytes(live, *lines, with_token=False))
    assert status == 401 and live.token not in text


def test_token_comparison_does_not_depend_on_where_the_difference_is(monkeypatch):
    """Every presented value of any length goes through ``hmac.compare_digest`` exactly once, whole."""
    seen = []
    real = auth.hmac.compare_digest
    monkeypatch.setattr(auth.hmac, "compare_digest", lambda a, b: seen.append((len(a), len(b))) or real(a, b))
    token = auth.new_token()
    guard = auth.BearerAuth(None, token=token)
    for value in ("x", token[:-1], "y" + token[1:], token[:-1] + "!", token + "z", token):
        assert guard.authorized(f"Bearer {value}") is (value == token)
    assert [b for _, b in seen] == [len(token)] * 6


# --------------------------------------------------------------------------- Host and Origin


@pytest.mark.parametrize("host", [
    None, "", "evil.example.com", "evil.example.com:{port}", "127.0.0.1", "localhost", "127.0.0.1.:{port}", "localhost.:{port}",
    "127.0.0.1:{port}.", "127.0.0.1:", "127.0.0.1:{other}", "127.0.0.1:+{port}", "127.0.0.1:-1", "127.1:{port}", "2130706433:{port}",
    "0x7f.0.0.1:{port}", "0.0.0.0:{port}", "[::]:{port}", "[::ffff:127.0.0.1]:{port}", "::1:{port}", "[::1:{port}", "[::1]{port}",
    "user@127.0.0.1:{port}", "127.0.0.1:{port}@evil.example.com", "127.0.0.1:{port}, evil.example.com", "127.0.0.1:{port} evil",
    "127.0.0.1.nip.io:{port}", "localhost.evil.example.com:{port}", "http://127.0.0.1:{port}", "127.0.0.1:{port}/", "127.0.0.1:{port}#",
    "localhost:\xb2", "127.0.0.1:\xb9\xb2", "127.0.0.1:" + "1" * 5000, "[::1]:\xb2", "127.0.0.1:99999999",
])
@pytest.mark.parametrize("version", ["1.1", "1.0"])
def test_a_foreign_missing_or_odd_host_is_refused(live, host, version, caplog):
    host = host.format(port=live.port, other=live.port + 1) if host is not None else None
    with caplog.at_level(logging.ERROR):
        status, text = raw(live, request_bytes(live, host=host, version=version))
    assert status in (400, 421), (host, status)  # 400: the HTTP parser refused it first
    assert "Traceback" not in text and not [r for r in caplog.records if r.exc_info], "the check crashed instead of refusing"


def test_repeated_host_headers_are_refused_and_forwarded_ones_ignored(live):
    ok = f"Host: 127.0.0.1:{live.port}"
    assert raw(live, request_bytes(live, "Host: evil.example.com"))[0] in (400, 421)
    assert raw(live, request_bytes(live, ok))[0] in (400, 421)
    for line in ("X-Forwarded-Host", "Forwarded", "X-Original-Host"):
        assert raw(live, request_bytes(live, f"{line}: 127.0.0.1:{live.port}", host="evil.example.com"))[0] == 421


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "LocalHost:{port}", "[::1]:{port}"])
def test_loopback_names_pass(live, host):
    assert raw(live, request_bytes(live, host=host.format(port=live.port)))[0] == 200


@pytest.mark.parametrize("lines", [
    ("Origin: http://evil.example.com",), ("ORIGIN: http://evil.example.com",), ("Origin: null",), ("Origin: ",), ("Origin: file://",),
    (f"Origin: {ORIGIN}", "Origin: http://evil.example.com"), ("Origin: http://evil.example.com", f"Origin: {ORIGIN}"),
    (f"Origin: {ORIGIN}, http://evil.example.com",), (f"Origin: {ORIGIN}.evil.example.com",), (f"Origin: {ORIGIN}:80",),
    ("Origin: https://tauri.localhost",), ("Origin: http://127.0.0.1:{port}",), ("Origin: http://localhost:{port}",),
])
@pytest.mark.parametrize("target", ["/api/jobs", "/api/health", "/mcp"])
def test_an_unlisted_origin_is_refused_with_the_right_token(live, lines, target):
    status, text = raw(live, request_bytes(live, *[line.format(port=live.port) for line in lines], target=target))
    assert status == 403 and "access-control-allow-origin" not in text.lower()


def test_a_dns_rebinding_page_gets_nothing(live):
    """A rebound page is same-origin to itself: its Host names the attacker's domain, and it has no token."""
    host = f"rebind.evil.example.com:{live.port}"
    for with_token in (False, True):
        for lines in ((), (f"Origin: http://{host}",)):
            for target in ("/api/health", "/api/jobs", "/mcp", "/openapi.json"):
                assert raw(live, request_bytes(live, *lines, target=target, host=host, with_token=with_token))[0] == 421


def test_a_missing_origin_never_replaces_the_token(live):
    """An <img> or navigation from a web page carries no Origin; it still needs the token."""
    assert raw(live, request_bytes(live, "Sec-Fetch-Site: cross-site", "Sec-Fetch-Mode: no-cors", with_token=False))[0] == 401


# --------------------------------------------------------------------------- shutdown


def test_shutdown_needs_token_host_and_origin(live):
    for request, wanted in [
        (request_bytes(live, method="POST", target="/api/engine/shutdown", with_token=False), 401),
        (request_bytes(live, "Origin: http://evil.example.com", method="POST", target="/api/engine/shutdown"), 403),
        (request_bytes(live, method="POST", target="/api/engine/shutdown", host="evil.example.com"), 421),
        (request_bytes(live, method="GET", target="/api/engine/shutdown"), 405),
    ]:
        assert raw(live, request)[0] == wanted
    assert not live.server.uvicorn.should_exit and raw(live, request_bytes(live))[0] == 200


# --------------------------------------------------------------------------- /mcp


def test_mcp_is_served_only_behind_the_token(live):
    assert live.server.mcp_app is not None
    assert live.server.uvicorn.config.app is live.server.app  # what listens is the guarded app, not the MCP sub-app
    call = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
    lines = ("Content-Type: application/json", "Accept: application/json, text/event-stream")
    status, text = raw(live, request_bytes(live, *lines, method="POST", target="/mcp", with_token=False, body=call))
    assert status == 401 and "tools" not in text
    assert raw(live, request_bytes(live, *lines, "Mcp-Session-Id: x", method="POST", target="/mcp", with_token=False, body=call))[0] == 401
    status, _ = raw(live, request_bytes(live, *lines, method="POST", target="/mcp", body=call))
    assert status != 401


def test_mcp_cannot_be_mounted_or_served_without_the_token_check(http_commands, tmp_path):
    fastapi = pytest.importorskip("fastapi")
    fastmcp = pytest.importorskip("fastmcp")
    bare = fastapi.FastAPI()
    with pytest.raises(RuntimeError, match="token check"):
        iserver.mount_mcp(bare, fastmcp.FastMCP("toy"))
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    with socket.socket() as sock, pytest.raises(RuntimeError, match="token check"):
        iserver.EngineServer(engine=engine, app=bare, sock=sock, host="127.0.0.1", port=1, token_file=None, state_dir=tmp_path, mcp_app=None)
    from fea.interfaces.mcp import http_app

    with pytest.raises(AttributeError):  # the stand-alone MCP app is not something build_server can serve
        build_server(engine, port=0, state_dir=tmp_path / "s", mcp=http_app(engine))
    engine.close()


# --------------------------------------------------------------------------- request size


def test_an_oversized_body_is_refused_before_it_is_read(live, monkeypatch):
    limit = ihttp.MAX_BODY_BYTES
    assert limit >= 1024 * 1024
    for target in ("/api/commands/testhttp.status", "/mcp"):
        head = (f"POST {target} HTTP/1.1\r\nHost: 127.0.0.1:{live.port}\r\nAuthorization: Bearer {live.token}\r\n"
                f"Content-Type: application/json\r\nConnection: close\r\n").encode()
        status, text = raw(live, head + f"Content-Length: {limit + 1}\r\n\r\n".encode() + b"[")
        assert status == 413 and "request_too_large" in text, text[:300]


def test_a_chunked_body_is_counted_as_it_arrives(tmp_path, http_commands, monkeypatch):
    monkeypatch.setattr(ihttp, "MAX_BODY_BYTES", 10_000)
    with serving(tmp_path, mcp=None) as s:
        head = (f"POST /api/commands/testhttp.echo HTTP/1.1\r\nHost: 127.0.0.1:{s.port}\r\nAuthorization: Bearer {s.token}\r\n"
                "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").encode()
        big = json.dumps({"length": 1, "label": "x" * 20_000}).encode()
        chunks = b"".join(f"{len(big[i:i + 1000]):x}\r\n".encode() + big[i:i + 1000] + b"\r\n" for i in range(0, len(big), 1000)) + b"0\r\n\r\n"
        status, text = raw(s, head + chunks)
        assert status == 413 and "request_too_large" in text
        small = json.dumps({"length": 1, "label": "x" * 5_000}).encode()
        r = httpx.post(f"{s.url}/api/commands/testhttp.echo", content=small, headers={**s.headers, "Content-Type": "application/json"})
        assert r.status_code == 200 and len(r.json()["label"]) == 5_000


# --------------------------------------------------------------------------- malformed numbers


@pytest.mark.parametrize("value", ["\xb2", "1" * 5000, "-1", "1.5", "abc", " "])
def test_an_odd_last_event_id_is_ignored(live, value):
    job = httpx.post(f"{live.url}/api/commands/testhttp.sleep", params={"wait": 10}, json={"seconds": 0, "steps": 1}, headers=live.headers).json()
    status, text = raw(live, request_bytes(live, f"Last-Event-ID: {value}", target=f"/api/jobs/{job['id']}/stream"))
    assert status == 200 and "event: end" in text and text.count("event: progress") == 1


# --------------------------------------------------------------------------- what is written where


def test_the_token_is_in_no_log_line_url_or_answer(tmp_path, http_commands, caplog):
    pytest.importorskip("fea.interfaces.mcp")
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    from fea.interfaces.client import EngineClient

    with caplog.at_level(logging.DEBUG), serving(tmp_path, mcp="auto", log_level="debug") as s:
        said = []
        for path in ("/api/health", "/api/commands", "/api/jobs", "/openapi.json", "/api/nothing", "/api/files?path=x.png"):
            r = httpx.get(s.url + path, headers=s.headers)
            said.append(r.text + str(r.headers))
        for name in ("testhttp.crash", "testhttp.fail", "testhttp.echo"):
            r = httpx.post(f"{s.url}/api/commands/{name}", json={"length": "2 bananas"}, headers=s.headers)
            said.append(r.text + str(r.headers))
        said.append(httpx.get(f"{s.url}/api/jobs", headers={"Authorization": f"Basic {s.token}"}).text)
        said.append(httpx.get(f"{s.url}/api/jobs", headers={**s.headers, "Origin": "http://evil.example.com"}).text)

        async def tools():
            async with Client(StreamableHttpTransport(f"{s.url}/mcp", headers=s.headers)) as client:
                return await client.list_tools()

        import asyncio

        assert asyncio.run(tools())
        with EngineClient(s.url, s.token) as client:
            client.list_jobs()
            said.append(repr(client))
        said += [repr(s.server), repr(s.server.app), repr(s.server.app.user_middleware), json.dumps(s.server.discovery_record()),
                 str(vars(s.server))]
    assert len(caplog.records) > 20
    assert s.token not in caplog.text
    assert not [i for i, text in enumerate(said) if s.token in text]


# --------------------------------------------------------------------------- files


def get_file(live, path: str) -> httpx.Response:
    return httpx.get(f"{live.url}/api/files", params={"path": path}, headers=live.headers)


@pytest.fixture
def secret(live, tmp_path) -> Path:
    """A picture outside the workspace (a served type, so only its place can refuse it)."""
    path = tmp_path / "outside" / "secret.png"
    path.parent.mkdir()
    path.write_bytes(b"outside the workspace")
    return path


@pytest.mark.parametrize("path", [
    "%2e%2e/secret.png", "..%5csecret.png", "....//secret.png", "/Windows/win.ini", "\\Windows\\win.ini", "\\\\.\\C:\\Windows\\win.ini",
    "//?/C:/Windows/win.ini", "\\\\localhost\\c$\\Windows\\win.ini", "\\??\\C:\\Windows\\win.ini", "file:///C:/Windows/win.ini",
    "results/../../state/engine.json", "catalog.json.", "catalog.json ", "catalog.json::$DATA", "results/x.png:$DATA", "aux.png", "CONIN$",
    "C:", "C:\\", ".", "results", "~/x.png", "%LOCALAPPDATA%\\fea\\engine.json", "a\nb.png", "x" * 4000 + ".png",
])
def test_no_spelling_leaves_the_workspace(live, path):
    (live.root / "catalog.json").write_text("{}", encoding="utf-8")
    r = get_file(live, path)
    assert r.status_code in (403, 404, 422), (path, r.status_code)
    assert r.json()["error"]["code"] in ("access_denied", "not_found", "invalid_input")


def test_a_directory_link_that_leads_outside_is_refused(live, secret):
    link = live.root / "results" / f"link{time.monotonic_ns()}"
    link.parent.mkdir(exist_ok=True)
    if WINDOWS:  # a junction needs no special right, so any process that can write to the workspace can make one
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(secret.parent)], check=True, capture_output=True)
    else:
        link.symlink_to(secret.parent, target_is_directory=True)
    try:
        for path in (f"results/{link.name}/secret.png", str(link / "secret.png")):
            r = get_file(live, path)
            assert r.status_code == 403 and r.json()["error"]["code"] == "access_denied"
    finally:
        os.rmdir(link) if WINDOWS else link.unlink()


def test_a_file_link_that_leads_outside_is_refused(live, secret):
    link = live.root / f"link{time.monotonic_ns()}.png"
    try:
        link.symlink_to(secret)
    except OSError as exc:
        pytest.skip(f"this account may not create symbolic links: {exc.strerror}")
    try:
        assert get_file(live, link.name).status_code == 403
    finally:
        link.unlink()


@pytest.mark.skipif(not WINDOWS, reason="junctions")
def test_a_folder_swapped_for_a_link_after_the_check_is_not_served(live, secret, monkeypatch):
    """The path is checked, then a folder in it becomes a junction to somewhere else before the file is opened."""
    folder = live.root / "results" / f"swap{time.monotonic_ns()}"
    folder.mkdir(parents=True)
    (folder / "secret.png").write_bytes(PNG_1X1)
    real = ihttp.resolve_workspace_file

    def resolve_then_swap(*args, **kwargs):
        resolved = real(*args, **kwargs)
        folder.rename(folder.with_name(folder.name + "-old"))
        subprocess.run(["cmd", "/c", "mklink", "/J", str(folder), str(secret.parent)], check=True, capture_output=True)
        return resolved

    monkeypatch.setattr(ihttp, "resolve_workspace_file", resolve_then_swap)
    try:
        r = get_file(live, f"results/{folder.name}/secret.png")
        assert b"outside the workspace" not in r.content
        assert r.status_code == 403 and r.json()["error"]["code"] == "access_denied"
    finally:
        os.rmdir(folder)


def test_served_files_support_ranges_and_are_closed_afterwards(live):
    data = bytes(range(256)) * 2000
    path = live.root / "results" / "ranges.h5"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    r = get_file(live, "results/ranges.h5")
    assert r.status_code == 200 and r.content == data and r.headers["content-length"] == str(len(data))
    r = httpx.get(f"{live.url}/api/files", params={"path": "RESULTS/Ranges.H5" if WINDOWS else "results/ranges.h5"},
                  headers={**live.headers, "Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == data[10:20] and r.headers["content-range"] == f"bytes 10-19/{len(data)}"
    r = httpx.get(f"{live.url}/api/files", params={"path": "results/ranges.h5"}, headers={**live.headers, "Range": f"bytes={len(data)}-"})
    assert r.status_code == 416
    with contextlib.suppress(httpx.HTTPError), httpx.stream("GET", f"{live.url}/api/files", params={"path": "results/ranges.h5"},
                                                             headers=live.headers) as stream:
        next(stream.iter_raw(1024))  # hang up in the middle of the download
    deadline = time.monotonic() + 10
    while True:  # Windows refuses to delete a file that is still open
        try:
            path.unlink()
            break
        except PermissionError:
            assert time.monotonic() < deadline, "the server kept the file open"
            time.sleep(0.05)
