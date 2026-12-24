"""Where the client sends the token, and what it makes of answers that are not an engine's.

``Recorder`` is a listener that writes down every request it gets and answers with fixed bytes: it plays
another program on the port, a proxy, a redirecting server or a broken engine.
"""

import contextlib
import json
import socket
import threading
import time

import httpx
import psutil
import pytest
import test_cli_cmds  # noqa: F401 - registers the test commands
from test_client_support import TOKEN, real_app, running

from fea.core.errors import FeaError, InputError, ToolMissingError
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.interfaces import auth, client
from fea.interfaces.client import EngineClient, connect

JOB = {"id": "J", "command": "x", "args": {}, "state": "succeeded", "result": {"ok": True}}


class Recorder:
    """Answers every connection with ``answer(first line)`` and keeps what it was sent."""

    def __init__(self, status: str = "200 OK", body: object = None, headers: tuple[str, ...] = (), delay: float = 0.0, host: str = "127.0.0.1"):
        self.status, self.body, self.headers, self.delay = status, body, headers, delay
        self.requests: list[str] = []
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._sock = socket.create_server((host, 0), family=family)
        self.port = self._sock.getsockname()[1]
        self.url = f"http://{f'[{host}]' if ':' in host else host}:{self.port}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._answer, args=(conn,), daemon=True).start()

    def _answer(self, conn: socket.socket) -> None:
        with conn, contextlib.suppress(OSError):
            conn.settimeout(10)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                data += chunk
            head, _, body = data.partition(b"\r\n\r\n")
            length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")), 0)
            while len(body) < length:  # closing a socket with unread data resets the connection, and the client loses the answer
                body += conn.recv(65536) or b"\0" * length
            self.requests.append(data.decode("latin-1"))
            time.sleep(self.delay)
            body = self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode()
            head = [f"HTTP/1.1 {self.status}", "Content-Type: application/json", f"Content-Length: {len(body)}", "Connection: close", *self.headers]
            conn.sendall("\r\n".join(head).encode() + b"\r\n\r\n" + body)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._sock.close()


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def announce(tmp_path):
    """Write a discovery record as the engine does; returns the token it names."""

    def go(url: str, *, with_token_file: bool = True) -> str:
        token, path = auth.load_or_create_token(tmp_path / "state")
        proc = psutil.Process()
        record = {"url": url, "port": int(url.rsplit(":", 1)[1]), "pid": proc.pid, "process_create_time": proc.create_time(),
                  "token_file": str(path), "workspace": str(tmp_path / "ws")}
        auth.write_private_text(auth.discovery_path(tmp_path / "state"), json.dumps(record))
        if not with_token_file:
            path.unlink()
        return token

    return go


@pytest.fixture(scope="module")
def real_url(tmp_path_factory):
    engine = LocalEngine(Workspace(tmp_path_factory.mktemp("trust") / "ws"))
    with running(real_app(engine)) as url:
        yield url
    engine.close()


# --------------------------------------------------------------------------- who gets the token


@pytest.mark.parametrize("how", ["argument", "environment"])
def test_the_discovered_token_is_not_sent_to_another_address(announce, monkeypatch, how):
    with Recorder(body=[]) as engine, Recorder(body=[]) as other:
        token = announce(engine.url)
        if how == "environment":
            monkeypatch.setenv("FEA_ENGINE_URL", other.url)
        with connect(other.url if how == "argument" else None) as c:
            c.list_jobs()
            assert c.workspace is None
        assert len(other.requests) == 1 and token not in other.requests[0] and "authorization" not in other.requests[0].lower()
        with connect(engine.url) as c:  # the engine it belongs to does get it
            c.list_jobs()
        assert f"Bearer {token}" in engine.requests[0]


def test_other_spellings_of_the_discovered_address_still_find_the_token(announce):
    with Recorder(body=[]) as engine:
        token = announce(engine.url)
        for url in (engine.url + "/", f"http://localhost:{engine.port}", f"HTTP://LocalHost:{engine.port}/"):
            with connect(url) as c:
                assert c.base_url == engine.url  # never "localhost", which another program may own on ::1
                c.list_jobs()
        assert len(engine.requests) == 3 and all(f"Bearer {token}" in r for r in engine.requests)


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:{port}", "http://127.0.0.2:{port}", "http://127.0.0.1:{other}", "http://127.0.0.1:{port}/proxy", "http://user@127.0.0.1:{port}",
    "http://127.0.0.1:{port}@evil.example.com", "http://127.0.0.1.evil.example.com:{port}", "http://127.0.0.1", "http://127.0.0.1:x",
])
def test_addresses_that_only_look_like_the_discovered_one(url):
    assert not client._same_engine(url.format(port=47815, other=47816), "http://127.0.0.1:47815")


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "ALL_PROXY"])
def test_a_proxy_never_sees_a_request_to_a_loopback_engine(real_url, monkeypatch, variable):
    with Recorder(body=[]) as proxy:
        monkeypatch.setenv(variable, proxy.url)
        with EngineClient(real_url, TOKEN) as c:
            assert isinstance(c.list_jobs(), list)
        assert proxy.requests == []


def test_the_windows_proxy_setting_does_not_apply_to_a_loopback_engine(real_url, monkeypatch):
    import httpx._utils

    with Recorder(body=[]) as proxy:
        monkeypatch.setattr(httpx._utils, "getproxies", lambda: {"http": proxy.url})  # what the Internet Settings give
        with EngineClient(real_url.replace("127.0.0.1", "localhost"), TOKEN) as c:
            c.list_jobs()
        assert proxy.requests == []


def test_a_redirect_is_an_error_and_is_not_followed():
    with Recorder(body={"detail": "moved"}) as elsewhere:
        with Recorder("307 Temporary Redirect", {"detail": "redirect"}, (f"Location: {elsewhere.url}/new",)) as moved:
            with EngineClient(moved.url, TOKEN) as c:
                for action in (lambda: c.call("clitest.echo", {}), lambda: c.submit("clitest.sleep", {}), lambda: c.get_job("J")):
                    with pytest.raises(FeaError, match="307") as info:
                        action()
                    assert info.value.code == "bad_response" and info.value.exit_code == 1
        assert elsewhere.requests == []


# --------------------------------------------------------------------------- the token in messages


@pytest.mark.parametrize("ending", ["\r\n", "\n", " "])
def test_a_token_with_a_line_end_works(real_url, monkeypatch, ending):
    """PowerShell: ``$env:FEA_ENGINE_TOKEN = Get-Content -Raw <file>`` keeps the line end."""
    monkeypatch.setenv("FEA_ENGINE_TOKEN", TOKEN + ending)
    with connect(real_url) as c:
        assert isinstance(c.list_jobs(), list)


@pytest.mark.parametrize("bad", ["{0}\r\nX-Other: 1", "{0} {0}", "{0}\x00", "{0}é", "\ufeff{0}x\x01"])
def test_an_unusable_token_is_not_quoted_in_the_error(real_url, bad):
    secret = auth.new_token()
    with pytest.raises(InputError) as info, EngineClient(real_url, bad.format(secret)) as c:
        c.list_jobs()
    text = str(info.value) + json.dumps(info.value.to_dict()) + repr(info.value)
    assert secret not in text and "token" in info.value.message


def test_an_unreadable_token_file_is_a_plain_error(tmp_path):
    path = tmp_path / "token"
    path.write_bytes(b"\xff\xfe\x00\x01" * 20)
    for token_file in (path, tmp_path / "missing"):
        with pytest.raises(ToolMissingError, match="token file"):
            connect("http://127.0.0.1:1", token_file)


def test_a_deleted_discovery_token_file_does_not_matter_with_a_token_given(announce, monkeypatch):
    with Recorder(body=[]) as engine:
        announce(engine.url, with_token_file=False)
        mine = auth.new_token()
        monkeypatch.setenv("FEA_ENGINE_TOKEN", mine)
        with connect() as c:
            c.list_jobs()
        assert f"Bearer {mine}" in engine.requests[0]
        monkeypatch.delenv("FEA_ENGINE_TOKEN")
        with pytest.raises(ToolMissingError, match="token file"):
            connect()


# --------------------------------------------------------------------------- what the engine answered


@pytest.mark.parametrize("body", [[], None, "text", 7, {"id": "J"}, {**JOB, "state": "dancing"}])
def test_a_malformed_job_record_is_the_engines_fault(body):
    with Recorder(body=body) as engine, EngineClient(engine.url, TOKEN) as c:
        with pytest.raises(FeaError) as info:
            c.get_job("J")
    assert info.value.code == "bad_response" and info.value.exit_code == 1


@pytest.mark.parametrize("body", [{"items": [JOB]}, None, "text", {"jobs": None}, {"jobs": "abc"}, 0])
def test_a_malformed_list_is_an_error_not_an_empty_list(body):
    with Recorder(body=body) as engine, EngineClient(engine.url, TOKEN) as c:
        for action in (c.list_jobs, lambda: c.events("J")):
            with pytest.raises(FeaError) as info:
                action()
            assert info.value.code == "bad_response"


def test_lists_may_be_wrapped_and_carry_unknown_fields():
    with Recorder(body={"jobs": [{**JOB, "added_later": 1}]}) as engine, EngineClient(engine.url, TOKEN) as c:
        assert [j.id for j in c.list_jobs()] == ["J"]


@pytest.mark.parametrize("job_id", ["../engine/shutdown", "J/../../engine/shutdown?x=", "a b", "J#x", "%2e%2e", "é"])
def test_a_job_id_stays_one_path_segment(job_id):
    with Recorder(body=JOB) as engine, EngineClient(engine.url, TOKEN) as c:
        c.cancel(job_id)
        c.get_job(job_id)
    for request, ending in zip(engine.requests, ("/cancel", ""), strict=True):
        target = request.split(" ")[1]
        assert target.startswith("/api/jobs/") and target.endswith(ending)
        assert target.removeprefix("/api/jobs/").removesuffix("/cancel").count("/") == 0 and "?" not in target, target


# --------------------------------------------------------------------------- no connection, no answer


def test_only_a_refused_connection_says_the_engine_is_not_running(real_url, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with EngineClient(f"http://127.0.0.1:{port}", TOKEN) as c, pytest.raises(ToolMissingError) as info:
        c.list_jobs()
    assert info.value.code == "engine_not_running"
    with EngineClient(real_url.replace("http://", "https://"), TOKEN) as c:  # plain HTTP where TLS is expected
        with pytest.raises(ToolMissingError) as info:
            c.list_jobs()
    assert info.value.code == "engine_unreachable" and "ssl" in info.value.message.lower()

    def no_answer(*args, **kwargs):
        raise httpx.ConnectTimeout("timed out")

    with EngineClient("http://127.0.0.1:1", TOKEN) as c:
        monkeypatch.setattr(c._http, "request", no_answer)
        with pytest.raises(ToolMissingError) as info:
            c.list_jobs()
    assert info.value.code == "engine_unreachable" and "no connection within 3 s" in info.value.message


@pytest.mark.parametrize("url", ["http://[bad", "http://127.0.0.1:99999999", "http://a:b:c", "http://", "ftp://127.0.0.1:1", "127.0.0.1:47815", "http://127.0.0.1:0"])
def test_an_address_that_is_not_one_is_an_input_error(url):
    with pytest.raises(InputError, match="not an engine address"):
        EngineClient(url, TOKEN)


def test_queries_answer_by_the_deadline(monkeypatch):
    monkeypatch.setattr(client, "DEADLINE_GRACE_S", 0.3)
    with Recorder(body=[], delay=5) as slow, EngineClient(slow.url, TOKEN) as c:
        for action in (lambda: c.wait("J", timeout=0.1), lambda: c.events("J"), c.list_jobs, lambda: c.cancel("J")):
            c.deadline = time.monotonic() + 0.1
            started = time.monotonic()
            with pytest.raises(FeaError) as info:
                action()
            assert info.value.code == "engine_timeout" and time.monotonic() - started < 1.5
