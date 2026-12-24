"""The state folder: who may read the token, who may plant a discovery record, and one engine per folder."""

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil
import pytest

from fea.core.errors import InputError
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.interfaces import auth, client
from fea.interfaces import server as iserver
from fea.interfaces.server import EngineAlreadyRunning, build_server, serve

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
READ, MODIFY = 0x120089, 0x1301BF  # FILE_GENERIC_READ, and what Explorer calls "Modify"


def allow(path: Path, sid: str, rights: int) -> None:
    """Add an entry to the access list of ``path`` (S-1-1-0 is Everyone, S-1-5-11 any signed-in user)."""
    import win32security

    info = win32security.DACL_SECURITY_INFORMATION
    dacl = win32security.GetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT, info).GetSecurityDescriptorDacl()
    flags = 3 if path.is_dir() else 0  # inherited by files and folders inside
    dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, flags, rights, win32security.ConvertStringSidToSid(sid))
    win32security.SetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT, info, None, None, dacl, None)


def discovery(url: str, **changes) -> str:
    proc = psutil.Process()
    record = {"url": url, "port": 1, "pid": proc.pid, "process_create_time": proc.create_time()}
    return json.dumps({**record, **changes})


@pytest.fixture
def local_engine(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    yield engine
    engine.close()


@pytest.fixture
def start(tmp_path, local_engine):
    """Build servers without MCP on a free port; whatever was built is closed at the end."""
    built = []

    def go(**kwargs):
        kwargs = {"port": 0, "state_dir": tmp_path / "state", "mcp": None, "log_level": "warning", **kwargs}
        built.append(build_server(local_engine, **kwargs))
        return built[-1]

    yield go
    for server in built:
        server.close()


# --------------------------------------------------------------------------- the token file


@windows_only
@pytest.mark.parametrize("sid", ["S-1-1-0", "S-1-5-11", "S-1-5-32-545"])  # Everyone, Authenticated Users, Users
def test_a_token_other_users_could_read_is_replaced(tmp_path, caplog, sid):
    state = tmp_path / "state"
    old, path = auth.load_or_create_token(state)
    allow(path, sid, READ)
    new, _ = auth.load_or_create_token(state)
    assert new != old and auth.read_token(path) == new and auth.is_private(path)
    assert "readable by other" in caplog.text and "FEA_ENGINE_TOKEN" in caplog.text
    assert old not in caplog.text and new not in caplog.text
    assert auth.load_or_create_token(state)[0] == new  # once is enough


@windows_only
def test_a_token_written_by_hand_in_a_private_folder_is_kept(tmp_path):
    """Inherited access for this user, SYSTEM and Administrators exposes nothing: keep the token, narrow the list."""
    state = tmp_path / "state"
    state.mkdir()
    mine = auth.new_token()
    (state / auth.TOKEN_FILENAME).write_text(mine + "\r\n", encoding="utf-8-sig")  # what Windows editors and shells write
    assert auth.load_or_create_token(state)[0] == mine and auth.is_private(state / auth.TOKEN_FILENAME)
    assert client.read_token(state / auth.TOKEN_FILENAME) == mine


@pytest.mark.parametrize("stored", ["A" * 40 + " B", "A" * 40 + "\x07", "é" * 40, "A" * 20 + "\n" + "A" * 20, "A" * 31])
def test_a_stored_token_no_client_could_present_is_replaced(tmp_path, stored):
    state = auth.ensure_state_dir(tmp_path / "state")
    auth.write_private_text(state / auth.TOKEN_FILENAME, stored)
    token, _ = auth.load_or_create_token(state)
    assert token != stored and auth.BearerAuth(None, token=token).authorized(f"Bearer {token}")


def test_a_token_file_that_is_not_text_is_replaced(tmp_path):
    state = auth.ensure_state_dir(tmp_path / "state")
    (state / auth.TOKEN_FILENAME).write_bytes(b"\xff\xfe\x00" * 30)
    assert len(auth.load_or_create_token(state)[0]) >= auth.MIN_TOKEN_LENGTH


@pytest.mark.parametrize("token", ["A" * 32 + " ", " " + "A" * 32, "A" * 20 + " " + "A" * 20, "A" * 32 + "\n", "A" * 32 + "\x00", "ü" * 32, 7])
def test_an_unusable_token_is_refused_at_start(token):
    with pytest.raises(ValueError, match="token") as info:
        auth.check_token_strength(token)
    assert str(token) not in str(info.value) or token == 7


# --------------------------------------------------------------------------- the state folder


@windows_only
@pytest.mark.parametrize("sid", ["S-1-1-0", "S-1-5-11"])
def test_a_state_folder_other_users_can_write_to_is_refused(tmp_path, start, sid):
    state = tmp_path / "shared"
    state.mkdir()
    allow(state, sid, MODIFY)
    with pytest.raises(InputError, match="other users") as info:
        start(state_dir=state)
    assert info.value.hint and not (state / auth.TOKEN_FILENAME).exists()


@windows_only
def test_a_planted_discovery_record_does_not_get_the_token(tmp_path, monkeypatch):
    """Another user who can write to the state folder names their own listener and this user's token file."""
    home, shared = tmp_path / "home", tmp_path / "shared"
    token, token_file = auth.load_or_create_token(home)
    shared.mkdir()
    allow(shared, "S-1-5-11", MODIFY)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        (shared / auth.DISCOVERY_FILENAME).write_text(discovery(url, token_file=str(token_file)), encoding="utf-8")
        monkeypatch.setenv("FEA_STATE_DIR", str(shared))
        assert auth.read_discovery(shared) is None
        assert client.discover() is None
    assert token


def test_a_new_or_ordinary_state_folder_is_accepted(tmp_path, start):
    (tmp_path / "plain").mkdir()
    for name in ("plain", "new"):
        start(state_dir=tmp_path / name)
        assert auth.is_private(tmp_path / name / auth.TOKEN_FILENAME)


# --------------------------------------------------------------------------- one engine per state folder


def test_two_first_starts_at_once_leave_the_running_engine_reachable(tmp_path, start, monkeypatch):
    """The second start happens while the first is writing its new token: the file must hold the token in use."""
    real = auth.write_private_text
    second = []

    def write_then_race(path, text):
        if Path(path).name == auth.TOKEN_FILENAME and not second:
            second.append(None)
            try:
                second[0] = start()
            except EngineAlreadyRunning as exc:
                second[0] = exc
        real(path, text)

    monkeypatch.setattr(auth, "write_private_text", write_then_race)
    first = start()
    stored = auth.read_token(tmp_path / "state" / auth.TOKEN_FILENAME)
    from starlette.testclient import TestClient

    for server in [first, *(s for s in second if not isinstance(s, Exception))]:
        http = TestClient(server.app, base_url=server.url)
        assert http.get("/api/jobs", headers={"Authorization": f"Bearer {stored}"}).status_code == 200
    assert isinstance(second[0], EngineAlreadyRunning) and second[0].hint


def test_a_second_server_cannot_share_the_state_folder(tmp_path, start):
    first = start()
    first.write_discovery()
    with pytest.raises(EngineAlreadyRunning):
        start()
    assert auth.read_discovery(tmp_path / "state")["port"] == first.port
    first.close()
    second = start()  # free again once the first is closed
    second.write_discovery()
    first.close()  # closing twice does not touch the second one's record
    assert auth.read_discovery(tmp_path / "state")["port"] == second.port


def test_a_failed_start_frees_the_state_folder(tmp_path, start):
    with socket.create_server(("127.0.0.1", 0)) as holder, pytest.raises(OSError):
        start(port=holder.getsockname()[1])
    start()


# --------------------------------------------------------------------------- bound addresses


@pytest.mark.parametrize(("host", "netloc"), [
    ("127.0.0.2", "127.0.0.2"), ("::1", "[::1]"), ("[::1]", "[::1]"), ("0:0:0:0:0:0:0:1", "[::1]"), ("LocalHost", "127.0.0.1"),
])
def test_the_address_the_engine_announces_passes_its_own_host_check(tmp_path, start, host, netloc):
    try:
        server = start(host=host)
    except OSError as exc:
        pytest.skip(f"cannot bind {host} here: {exc}")
    assert server.url == f"http://{netloc}:{server.port}"
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.uvicorn.started:
        assert thread.is_alive() and time.monotonic() < deadline
        time.sleep(0.02)
    try:
        assert httpx.get(f"{server.url}/api/health", trust_env=False).status_code == 200
    finally:
        server.request_shutdown()
        thread.join(20)


def test_a_non_loopback_ipv6_address_is_added_with_brackets():
    assert auth.authority("fd00::5", 80) == "[fd00::5]:80" and auth.authority("192.168.1.10", 80) == "192.168.1.10:80"
    guard = auth.LocalGuard(None, allowed_hosts=[auth.authority("fd00::5", 80)])
    assert guard.host_allowed("[fd00::5]:80") and not guard.host_allowed("[fd00::6]:80")


# --------------------------------------------------------------------------- shutdown and failures


class _Engine:
    """An engine that counts how often it is closed."""

    def __init__(self, root: Path, *, fail_start: bool = False):
        self.workspace = Workspace(root).ensure()
        self.closed = 0
        self.fail_start = fail_start

    def start(self) -> None:
        if self.fail_start:
            raise InputError("the workspace is locked")

    def close(self) -> None:
        self.closed += 1


def test_the_engine_stops_even_when_the_discovery_file_cannot_be_removed(tmp_path, monkeypatch, caplog):
    engine = _Engine(tmp_path / "ws")
    server = build_server(engine, port=0, state_dir=tmp_path / "state", mcp=None)
    server.write_discovery()
    real = Path.unlink

    def busy(self, missing_ok=False):
        if self.name == auth.DISCOVERY_FILENAME:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", busy)
    server.close()
    assert engine.closed == 1 and "discovery file" in caplog.text
    build_server(engine, port=0, state_dir=tmp_path / "state", mcp=None).close()  # and the folder is free again


@windows_only
def test_a_reader_holding_the_discovery_file_for_a_moment_does_not_matter(tmp_path, start):
    server = start()
    server.write_discovery()
    for action in (server.write_discovery, server.remove_discovery):
        reader = open(server.discovery_file, encoding="utf-8")  # noqa: SIM115 - closed by the timer
        threading.Timer(0.1, reader.close).start()
        action()
    assert not server.discovery_file.exists()


@pytest.mark.parametrize("fails", ["start", "build"])
def test_an_engine_that_did_not_start_is_closed_exactly_once(tmp_path, monkeypatch, fails):
    engine = _Engine(tmp_path / "ws", fail_start=True)
    monkeypatch.setattr(iserver, "make_engine", lambda *a, **k: engine)
    monkeypatch.setattr(iserver, "load_command_modules", lambda: ([], {}))
    kwargs = {"host": "192.168.1.10"} if fails == "build" else {}
    assert serve(port=0, state_dir=tmp_path / "state", mcp=None, **kwargs) == 2
    assert engine.closed == 1


# --------------------------------------------------------------------------- malformed discovery records


@pytest.mark.parametrize("changes", [
    {"process_create_time": "unknown"}, {"process_create_time": [1]}, {"process_create_time": True}, {"process_create_time": float("nan")},
    {"process_create_time": float("inf")}, {"process_create_time": None}, {"pid": True}, {"pid": -1}, {"pid": 0}, {"pid": 10**30},
    {"pid": "7"}, {"pid": 1.5},
])
def test_a_malformed_discovery_record_counts_as_none(tmp_path, start, changes):
    state = auth.ensure_state_dir(tmp_path / "state")
    auth.write_private_text(auth.discovery_path(state), discovery("http://127.0.0.1:1", **changes))
    assert auth.read_discovery(state) is None
    start()  # and does not keep the engine from starting


@windows_only
def test_an_engine_that_stops_while_its_record_is_read_counts_as_none(tmp_path, monkeypatch):
    """The file goes away between reading it and asking for its access list."""
    auth.write_private_text(auth.discovery_path(tmp_path), discovery("http://127.0.0.1:1"))
    real = auth.others_can_write

    def after_it_stopped(path):
        auth.discovery_path(tmp_path).unlink(missing_ok=True)
        return real(path)

    assert auth.read_discovery(tmp_path) is not None
    monkeypatch.setattr(auth, "others_can_write", after_it_stopped)
    assert auth.read_discovery(tmp_path) is None
    for check in (auth.is_private, auth.others_can_read, auth.restrict_to_current_user):
        with pytest.raises(FileNotFoundError):
            check(tmp_path / "gone")


@pytest.mark.parametrize("text", ["", "[]", "null", "7", '"x"', "\x00\x01", "{" * 50])
def test_a_discovery_file_that_is_not_a_record_counts_as_none(tmp_path, text):
    auth.discovery_path(tmp_path).write_text(text, encoding="utf-8")
    assert auth.read_discovery(tmp_path) is None


def test_the_state_folder_is_private_when_the_engine_creates_it(tmp_path):
    assert auth.is_private(auth.ensure_state_dir(tmp_path / "a" / "b"))
    assert os.path.isdir(tmp_path / "a" / "b")
