"""Token, Host and Origin checks, and the private token file."""

import sys

import pytest
import test_http_commands as shared
from fastapi.testclient import TestClient
from test_http_commands import AUTH, BASE_URL, PORT, TOKEN

from fea.interfaces import auth
from fea.interfaces.http import create_app

# fixtures shared with the other interface test modules
engine = shared.engine
http_commands = shared.http_commands


@pytest.fixture(scope="module")
def guarded(engine):
    app = create_app(engine, token=TOKEN, allowed_hosts=auth.loopback_hosts(PORT),
                     allowed_origins=["http://tauri.localhost"])
    with TestClient(app, base_url=BASE_URL, raise_server_exceptions=False) as c:
        yield c


def test_no_token_is_401_everywhere_but_health(guarded):
    for method, path in [("post", "/api/commands/testhttp.status"), ("get", "/api/jobs"), ("get", "/api/commands"),
                         ("get", "/openapi.json"), ("get", "/api/files?path=x.png"), ("get", "/api/nothing"),
                         ("post", "/mcp")]:
        r = getattr(guarded, method)(path)
        assert r.status_code == 401, (path, r.status_code)
        assert r.json()["error"]["code"] == "unauthorized" and r.headers["www-authenticate"].startswith("Bearer")
    assert guarded.get("/api/health").status_code == 200


@pytest.mark.parametrize("header", [
    f"Bearer {TOKEN[:-1]}x", f"Bearer {TOKEN}x", "Bearer ", "Bearer", f"Basic {TOKEN}", TOKEN, f"Token {TOKEN}",
])
def test_wrong_token_is_401(guarded, header):
    r = guarded.post("/api/commands/testhttp.status", headers={"Authorization": header})
    assert r.status_code == 401 and TOKEN not in r.text


def test_right_token_passes_case_insensitive_scheme(guarded):
    assert guarded.post("/api/commands/testhttp.status", headers=AUTH).status_code == 200
    assert guarded.post("/api/commands/testhttp.status", headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200


@pytest.mark.parametrize("host", [
    "evil.example.com", f"evil.example.com:{PORT}", "127.0.0.1", f"127.0.0.1:{PORT + 1}", f"localhost:{PORT}0",
    f"192.168.1.10:{PORT}", f"127.0.0.1.nip.io:{PORT}", "::1", f"127.0.0.1:{PORT}:1",
])
def test_foreign_host_is_rejected_even_with_token(guarded, host):
    r = guarded.post("/api/commands/testhttp.status", headers={**AUTH, "Host": host})
    assert r.status_code == 421, host
    assert r.json()["error"]["code"] == "forbidden_host"
    assert guarded.get("/api/health", headers={"Host": host}).status_code == 421


@pytest.mark.parametrize("host", [f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"[::1]:{PORT}", f"LOCALHOST:{PORT}"])
def test_loopback_hosts_with_right_port_pass(guarded, host):
    assert guarded.post("/api/commands/testhttp.status", headers={**AUTH, "Host": host}).status_code == 200


@pytest.mark.parametrize("origin", ["http://evil.example.com", "null", "http://localhost:3000", "http://tauri.localhost.evil.com"])
def test_foreign_origin_is_rejected_even_with_token(guarded, origin):
    r = guarded.post("/api/commands/testhttp.status", headers={**AUTH, "Origin": origin})
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden_origin"
    assert "access-control-allow-origin" not in r.headers
    pre = guarded.options("/api/commands/testhttp.status", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    assert pre.status_code == 403


def test_listed_origin_gets_cors_but_still_needs_the_token(guarded):
    origin = "http://tauri.localhost"
    pre = guarded.options("/api/commands/testhttp.status", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == origin
    r = guarded.post("/api/commands/testhttp.status", headers={**AUTH, "Origin": origin})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == origin
    assert guarded.post("/api/commands/testhttp.status", headers={"Origin": origin}).status_code == 401


def test_default_app_has_no_cors_and_refuses_every_origin(engine):
    app = create_app(engine, token=TOKEN)
    with TestClient(app, base_url=BASE_URL) as c:
        r = c.get("/api/health", headers={"Origin": "http://tauri.localhost"})
        assert r.status_code == 403


def test_wildcards_and_weak_tokens_are_refused(engine):
    with pytest.raises(ValueError, match="wildcard"):
        create_app(engine, token=TOKEN, allowed_origins=["*"])
    with pytest.raises(ValueError, match="wildcard"):
        create_app(engine, token=TOKEN, allowed_origins=["http://*.example.com"])
    with pytest.raises(ValueError, match="at least"):
        create_app(engine, token="short")


def test_split_host():
    assert auth.split_host("LocalHost:47815") == ("localhost", 47815)
    assert auth.split_host("[::1]:80") == ("[::1]", 80)
    assert auth.split_host("[::1]") == ("[::1]", None)
    assert auth.split_host("127.0.0.1:x")[1] == -1
    assert auth.split_host("::1")[1] == -1


def test_token_file_is_created_once_private_and_persistent(tmp_path):
    state = tmp_path / "state"
    token, path = auth.load_or_create_token(state)
    assert len(token) >= auth.MIN_TOKEN_LENGTH and path == state / auth.TOKEN_FILENAME
    assert auth.is_private(path) and auth.is_private(state)
    again, _ = auth.load_or_create_token(state)
    assert again == token and auth.read_token(path) == token
    assert not list(state.glob(".*.tmp"))
    path.unlink()
    assert auth.load_or_create_token(state)[0] != token


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
def test_token_file_access_list_names_only_the_current_user(tmp_path):
    import win32security

    _token, path = auth.load_or_create_token(tmp_path / "s")
    sd = win32security.GetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT, win32security.DACL_SECURITY_INFORMATION)
    dacl = sd.GetSecurityDescriptorDacl()
    sids = {win32security.ConvertSidToStringSid(dacl.GetAce(i)[2]) for i in range(dacl.GetAceCount())}
    assert sids == {win32security.ConvertSidToStringSid(auth._current_user_sid())}
    # a file with the default (inherited) access list is detected and fixed on load
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / auth.TOKEN_FILENAME).write_text("x" * 50, encoding="utf-8")
    assert not auth.is_private(loose / auth.TOKEN_FILENAME)
    assert auth.load_or_create_token(loose)[0] == "x" * 50
    assert auth.is_private(loose / auth.TOKEN_FILENAME)


def test_short_stored_token_is_replaced(tmp_path):
    state = tmp_path / "s"
    state.mkdir()
    auth.write_private_text(state / auth.TOKEN_FILENAME, "abc\n")
    token, _ = auth.load_or_create_token(state)
    assert token != "abc" and len(token) >= auth.MIN_TOKEN_LENGTH


def test_token_never_logged(tmp_path, caplog):
    with caplog.at_level("DEBUG"):
        token, _ = auth.load_or_create_token(tmp_path / "s")
    assert token not in caplog.text
    assert token not in repr(auth.BearerAuth(None, token=token))


def test_token_compare_uses_constant_time(monkeypatch):
    calls = []
    real = auth.hmac.compare_digest
    monkeypatch.setattr(auth.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    assert auth.token_matches(TOKEN, TOKEN) and not auth.token_matches("x", TOKEN)
    assert len(calls) == 2


def test_stale_discovery_is_ignored(tmp_path):
    import json
    import os

    path = auth.discovery_path(tmp_path)
    path.write_text(json.dumps({"pid": 2**31 - 5, "port": 1}), encoding="utf-8")
    assert auth.read_discovery(tmp_path) is None
    path.write_text(json.dumps({"pid": os.getpid(), "port": 1, "process_create_time": 0.0}), encoding="utf-8")
    assert auth.read_discovery(tmp_path) is None  # pid reused by another process
    path.write_text("{broken", encoding="utf-8")
    assert auth.read_discovery(tmp_path) is None
