"""The HTTP client (``fea.interfaces.client``) against a small Starlette app and against the real HTTP app."""

import json
import os
import socket
import time

import psutil
import pytest
import test_cli_cmds  # noqa: F401 - registers the test commands
from test_client_support import TOKEN, mini_app, real_app, running

from fea.core.errors import (
    FeaError,
    GateFailure,
    InputError,
    JobCancelled,
    NotFoundError,
    NotSupportedError,
    ToolMissingError,
    UnitError,
)
from fea.core.workspace import Workspace
from fea.engine.api import Engine
from fea.engine.local import LocalEngine
from fea.interfaces.client import EngineClient, connect, discover, discovery_path, error_from_dict


@pytest.fixture(scope="module", params=["mini", "real"])
def served(request, tmp_path_factory):
    """(base URL, engine) for the mini Starlette app and for the real ``fea.interfaces.http`` app."""
    if request.param == "real":
        pytest.importorskip("fea.interfaces.http")
    engine = LocalEngine(Workspace(tmp_path_factory.mktemp(f"ws_{request.param}")), max_workers=4)
    app = mini_app(engine) if request.param == "mini" else real_app(engine)
    with running(app) as url:
        yield url, engine
    engine.close()


@pytest.fixture
def client(served):
    with EngineClient(served[0], TOKEN) as c:
        yield c


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_is_an_engine(client):
    assert isinstance(client, Engine)


def test_call_short_command(client):
    out = client.call("clitest.echo", {"label": "a", "size": "2 mm", "nested": {"a": 7}})
    assert out["size_m"] == pytest.approx(0.002, rel=1e-12)
    assert out["nested"] == {"a": 7, "tags": []} and out["label"] == "a"


def test_submit_wait_events(client):
    job = client.submit("clitest.sleep", {"seconds": 0.3, "steps": 3})
    assert job.state in ("queued", "running", "succeeded") and job.command == "clitest.sleep"
    done = client.wait(job.id, timeout=20)
    assert done.state == "succeeded" and done.result == {"slept": 0.3, "steps": 3}
    events = client.events(job.id)
    fractions = [e.fraction for e in events if e.kind == "progress"]
    assert fractions == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert [e.message for e in events if e.kind == "state"][-1] == "succeeded"
    assert client.events(job.id, after=events[-2].seq) == events[-1:]
    assert client.get_job(job.id, with_events=True).events == events
    assert job.id in [j.id for j in client.list_jobs(limit=100)]
    assert all(j.state == "succeeded" for j in client.list_jobs(state="succeeded"))


def test_idempotency_key(client):
    first = client.submit("clitest.sleep", {"seconds": 0.05, "steps": 1}, idempotency_key="same-key-1")
    second = client.submit("clitest.sleep", {"seconds": 0.05, "steps": 1}, idempotency_key="same-key-1")
    assert first.id == second.id
    client.wait(first.id, timeout=20)


def test_wait_timeout_returns_unfinished_record(client):
    job = client.submit("clitest.sleep", {"seconds": 3, "steps": 30})
    t0 = time.monotonic()
    rec = client.wait(job.id, timeout=0.3)
    elapsed = time.monotonic() - t0
    assert not rec.done and 0.25 < elapsed < 2.0
    client.cancel(job.id)
    assert client.wait(job.id, timeout=20).state == "cancelled"


def test_cancel(client):
    job = client.submit("clitest.sleep", {"seconds": 5, "steps": 50})
    time.sleep(0.2)
    client.cancel(job.id)
    assert client.wait(job.id, timeout=20).state == "cancelled"


def test_call_long_running_waits_for_the_result(client):
    assert client.call("clitest.sleep", {"seconds": 0.1, "steps": 2}) == {"slept": 0.1, "steps": 2}


def test_failed_job_error_round_trips(client):
    job = client.submit("clitest.sleep", {"seconds": 0.05, "steps": 1, "fail": True})
    done = client.wait(job.id, timeout=20)
    assert done.state == "failed"
    err = error_from_dict(done.error)
    assert isinstance(err, NotSupportedError) and err.exit_code == 3 and err.hint
    with pytest.raises(NotSupportedError):
        client.call("clitest.sleep", {"seconds": 0.05, "steps": 1, "fail": True})


def test_submit_short_command_gives_finished_record(client):
    job = client.submit("clitest.echo", {"label": "x", "size": 1})
    assert job.state == "succeeded" and job.result["size_m"] == 1.0
    assert client.get_job(job.id) == job and client.wait(job.id).state == "succeeded" and client.events(job.id) == []


@pytest.mark.parametrize(("args", "cls", "code"), [
    ({"kind": "input"}, InputError, "invalid_input"),
    ({"kind": "not_supported"}, NotSupportedError, "not_supported"),
])
def test_command_errors_come_back_as_fea_errors(client, args, cls, code):
    with pytest.raises(cls) as info:
        client.call("clitest.fail", args)
    assert info.value.code == code and info.value.exit_code == cls.exit_code


def test_input_error_keeps_hint_and_details(client):
    with pytest.raises(InputError) as info:
        client.call("clitest.fail", {"kind": "input"})
    assert info.value.hint == "give the right thing" and info.value.details == {"field": "thing"}


def test_unit_error_is_a_unit_error(client):
    with pytest.raises(UnitError) as info:
        client.call("clitest.echo", {"label": "a", "size": "2 bananas"})
    assert info.value.code == "unit_error" and info.value.exit_code == 2 and "size" in info.value.message


def test_crash_is_internal_error(client):
    with pytest.raises(FeaError) as info:
        client.call("clitest.fail", {"kind": "crash"})
    assert info.value.code == "internal_error" and info.value.exit_code == 1


def test_unknown_command_and_job(client):
    with pytest.raises(InputError):
        client.call("clitest.nope", {})
    with pytest.raises(NotFoundError):
        client.get_job("job_doesnotexist")


def test_bad_token(served):
    with EngineClient(served[0], "wrong-token-" * 4) as c:
        with pytest.raises(FeaError) as info:
            c.list_jobs()
    assert info.value.code == "unauthorized" and info.value.exit_code == 1 and info.value.hint


def test_engine_not_running():
    with EngineClient(f"http://127.0.0.1:{_free_port()}", TOKEN) as c:
        with pytest.raises(ToolMissingError) as info:
            c.call("clitest.echo", {"label": "a", "size": 1})
    assert "not running" in info.value.message and "fea serve" in info.value.hint and "--local" in info.value.hint


@pytest.mark.parametrize("cls", [InputError, UnitError, NotFoundError, NotSupportedError, GateFailure, JobCancelled, ToolMissingError, FeaError])
def test_error_from_dict_maps_every_code(cls):
    err = error_from_dict(cls("boom", hint="h").to_dict(), cls.http_status)
    assert type(err) is cls and err.message == "boom" and err.hint == "h" and err.exit_code == cls.exit_code


def test_error_from_dict_unknown_code_uses_status():
    err = error_from_dict({"code": "access_denied", "message": "no"}, 403)
    assert isinstance(err, InputError) and err.code == "access_denied" and err.exit_code == 2
    assert type(error_from_dict({"code": "weird", "message": "?"}, 500)) is FeaError


def _write_discovery(state: os.PathLike, url: str, token_file) -> None:
    proc = psutil.Process()
    record = {"url": url, "port": int(url.rsplit(":", 1)[1]), "pid": proc.pid, "process_create_time": proc.create_time(),
              "token_file": str(token_file)}
    (state / "engine.json").write_text(json.dumps(record), encoding="utf-8")


def test_discover_and_connect(served, tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("FEA_ENGINE_URL", raising=False)
    monkeypatch.delenv("FEA_ENGINE_TOKEN", raising=False)
    assert discovery_path() == tmp_path / "engine.json"
    assert discover() is None
    with pytest.raises(ToolMissingError) as info:
        connect()
    assert info.value.code == "engine_not_running"
    token_file = tmp_path / "engine-token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    _write_discovery(tmp_path, served[0], token_file)
    found = discover()
    assert found is not None and found.base_url == served[0]
    with found:
        assert found.call("clitest.echo", {"label": "d", "size": 1})["label"] == "d"
    with connect() as c:
        assert c.list_jobs(limit=1) is not None
    # the command line and the environment win over the discovery file
    monkeypatch.setenv("FEA_ENGINE_TOKEN", "wrong-token-" * 4)
    with connect(), pytest.raises(FeaError):
        connect().list_jobs()
    with connect(served[0], token_file) as c:
        assert c.list_jobs(limit=1) is not None


def test_discovery_of_a_dead_process_is_ignored(served, tmp_path, monkeypatch):
    pytest.importorskip("fea.interfaces.auth")
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path))
    (tmp_path / "engine.json").write_text(json.dumps({"url": served[0], "pid": 4_000_000, "process_create_time": 1.0}), encoding="utf-8")
    assert discover() is None


class _Recorder:
    """An engine that notes with which keywords a job was submitted."""

    def __init__(self, engine):
        self._engine, self.limits = engine, []

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def submit(self, command, args, *, idempotency_key=None, **limits):
        self.limits.append(limits)
        return self._engine.submit(command, args, idempotency_key=idempotency_key)


def test_job_limits_reach_the_engine_and_only_when_they_are_given(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"), max_workers=2)
    recorder = _Recorder(engine)
    try:
        with running(real_app(recorder)) as url, EngineClient(url, TOKEN) as c:
            args = {"seconds": 0.05, "steps": 1}
            jobs = [c.submit("clitest.sleep", args), c.submit("clitest.sleep", args, time_limit_s=90.5, memory_limit_gb=0)]
            assert recorder.limits == [{}, {"time_limit_s": 90.5, "memory_limit_gb": 0.0}]
            with pytest.raises(InputError):
                c.submit("clitest.sleep", args, time_limit_s=-1)
            with pytest.raises(InputError) as short:  # a short command is no job: refused, not passed over
                c.submit("clitest.echo", {"label": "a", "size": "2 mm"}, time_limit_s=5)
            assert short.value.code == "not_a_job" and "job_time_limit_s" in short.value.message
            assert len(recorder.limits) == 2
            for job in jobs:
                assert c.wait(job.id, timeout=20).state == "succeeded"
    finally:
        engine.close()


def test_an_engine_in_this_process_refuses_a_limit(tmp_path):
    with LocalEngine(Workspace(tmp_path / "ws"), max_workers=1) as engine:
        for limit in ({"time_limit_s": 5}, {"memory_limit_gb": 1}):
            with pytest.raises(NotSupportedError) as refused:
                engine.submit("clitest.sleep", {"seconds": 0.05, "steps": 1}, **limit)
            assert refused.value.code == "job_limits_need_engine" and refused.value.hint
        assert engine.list_jobs() == []
        job = engine.submit("clitest.sleep", {"seconds": 0.05, "steps": 1}, time_limit_s=0, memory_limit_gb=0)  # none asked for
        assert engine.wait(job.id, timeout=20).state == "succeeded"
