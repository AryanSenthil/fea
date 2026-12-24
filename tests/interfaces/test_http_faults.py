"""HTTP answers when something is wrong inside the engine, ``?wait=0``, keep-alives, and schema fingerprints."""

import asyncio
import os
import subprocess
import sys
import time
from typing import Literal

import pytest
import test_http_commands as shared
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from test_http_commands import AUTH, BASE_URL, TOKEN, Nothing, SleepIn

from fea.core.errors import InputError, NotFoundError
from fea.engine.api import JobEvent, JobRecord
from fea.engine.registry import REGISTRY, command
from fea.interfaces import http as ihttp
from fea.interfaces.http import canonical_schema, create_app, schema_fingerprint, schema_hash

# fixtures shared with the other interface test modules
client = shared.client
app = shared.app
engine = shared.engine
http_commands = shared.http_commands


class CountOut(BaseModel):
    count: int = Field(description="a whole number")


class Labelled(BaseModel):
    label: str = ""


class NullIn(BaseModel):
    nothing: Literal[None] = None
    maybe: Literal["a", None] = "a"


@pytest.fixture(scope="module")
def broken_client(engine):
    """An app that also has commands which are broken inside."""

    def bad_output(ctx, args):
        return CountOut(count="C:\\private\\path")

    def bad_step(ctx, args):
        SleepIn.model_validate({"seconds": 1e9})  # an input model used on the engine's own data

    command("testfault.output", summary="Build a wrong output", input=Nothing, output=CountOut)(bad_output)
    command("testfault.step", summary="Fail on a model inside", input=Nothing, output=CountOut)(bad_step)
    command("testfault.null", summary="Take nothing", input=NullIn, output=CountOut)(lambda ctx, args: CountOut(count=1))
    command("testfault.text", summary="Report a text", input=Labelled, output=Labelled, long_running=True)(
        lambda ctx, args: (ctx.progress(0.5, args.label), args)[1])
    try:
        with TestClient(create_app(engine, token=TOKEN), base_url=BASE_URL, raise_server_exceptions=False, headers=AUTH) as c:
            yield c
    finally:
        for name in ("testfault.output", "testfault.step", "testfault.null", "testfault.text"):
            REGISTRY.pop(name)


# --------------------------------------------------------------------------- whose fault


@pytest.mark.parametrize("name", ["testfault.output", "testfault.step"])
def test_a_validation_failure_inside_a_command_is_an_engine_fault(broken_client, name, caplog):
    r = broken_client.post(f"/api/commands/{name}", json={})
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error" and "incident" in r.json()["error"]["message"]
    assert "private" not in r.text and "1000000000" not in r.text and "details" not in r.json()["error"]
    assert any("ValidationError" in str(rec.exc_info[0]) for rec in caplog.records if rec.exc_info)


def test_wrong_arguments_are_still_the_callers_fault(client, engine, monkeypatch):
    r = client.post("/api/commands/testhttp.echo", json={"length": "2 bananas"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unit_error"

    def strict_call(name, args):
        raise InputError("the engine found one more problem")

    monkeypatch.setattr(engine, "call", strict_call)
    r = client.post("/api/commands/testhttp.echo", json={"length": "1 mm"})
    assert r.status_code == 422 and r.json()["error"]["message"] == "the engine found one more problem"


def test_text_that_utf8_cannot_hold_does_not_break_the_answers(broken_client):
    """Half a surrogate pair, as a Windows file name may hold: the job list must not fail from then on."""
    headers = {"Content-Type": "application/json"}
    r = broken_client.post("/api/commands/testfault.text", params={"wait": 10}, content=b'{"label": "\\ud800 caf\xc3\xa9"}', headers=headers)
    assert r.status_code == 200 and r.json()["result"] == {"label": "\ud800 café"}
    job_id = r.json()["id"]
    assert job_id in [j["id"] for j in broken_client.get("/api/jobs").raise_for_status().json()]
    events = broken_client.get(f"/api/jobs/{job_id}/stream")
    assert events.status_code == 200 and "\\ud800" in events.text


# --------------------------------------------------------------------------- wait=0


def test_wait_zero_only_looks(client):
    url, body, headers = "/api/commands/testhttp.sleep", {"seconds": 0, "steps": 1}, {"Idempotency-Key": "wait-zero"}
    first = client.post(url, params={"wait": 10}, json=body, headers=headers)
    replay = client.post(url, params={"wait": 0}, json=body, headers=headers)
    assert first.json()["id"] == replay.json()["id"] and replay.json()["state"] == "succeeded"
    assert replay.status_code == 200
    running = client.post(url, params={"wait": 0}, json={"seconds": 5, "steps": 50})
    assert running.status_code == 202
    client.post(f"/api/jobs/{running.json()['id']}/cancel")


# --------------------------------------------------------------------------- keep-alives


class _SlowEngine:
    """Every answer takes a while, as when all threads are busy; nothing ever happens in the job."""

    delay = 0.1

    def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        time.sleep(self.delay)
        return []

    def get_job(self, job_id: str) -> JobRecord:
        time.sleep(self.delay)
        return JobRecord(id=job_id, command="x", args={}, state="running")


def test_keep_alives_come_on_time_from_a_slow_engine(monkeypatch):
    monkeypatch.setattr(ihttp, "SSE_KEEPALIVE_SECONDS", 0.5)
    monkeypatch.setattr(ihttp, "SSE_POLL_SECONDS", 0.02)

    async def first_two():
        stream = ihttp._event_stream(_SlowEngine(), "job_x", 0)
        started = time.monotonic()
        times = []
        async for chunk in stream:
            assert chunk == b": keep-alive\n\n"
            times.append(time.monotonic() - started)
            if len(times) == 2:
                break
        await stream.aclose()
        return times

    first, second = asyncio.run(asyncio.wait_for(first_two(), 30))
    # counting only the pauses it would be 0.5 / 0.02 rounds of 0.22 s: 5.5 s
    assert 0.4 < first < 1.5 and 0.4 < second - first < 1.5


# --------------------------------------------------------------------------- fingerprints


def test_null_constants_and_colliding_constraints_change_the_fingerprint():
    assert canonical_schema({"const": None}) == {"type": "null"} != canonical_schema({})
    assert schema_hash({"const": None}, None) != schema_hash({}, None)
    assert canonical_schema({"type": "string", "default": None}) == {"type": "string"}

    def with_minimum(value):
        return {"$ref": "#/$defs/N", "minimum": 2, "description": "mine", "$defs": {"N": {"type": "integer", "minimum": value, "description": "its"}}}

    assert schema_hash(with_minimum(3), None) != schema_hash(with_minimum(4), None)  # both limits hold, so 3 and 4 differ
    assert canonical_schema(with_minimum(3))["description"] == "mine"
    assert canonical_schema(with_minimum(2)) == {"type": "integer", "minimum": 2, "description": "mine"}


def test_null_only_fields_hash_alike_in_openapi_and_the_registry(broken_client):
    assert schema_fingerprint(broken_client.app)["testfault.null"] == ihttp.registry_fingerprint(["testfault.null"])["testfault.null"]


# --------------------------------------------------------------------------- the opened file


@pytest.mark.skipif(sys.platform != "win32", reason="case-sensitive folders on Windows")
def test_a_folder_that_differs_only_in_case_is_not_the_workspace(tmp_path):
    parent = tmp_path / "cased"
    parent.mkdir()
    done = subprocess.run(["fsutil", "file", "setCaseSensitiveInfo", str(parent), "enable"], capture_output=True, text=True)
    if done.returncode != 0:
        pytest.skip(f"case-sensitive folders are not available here: {(done.stdout + done.stderr).strip()}")
    (parent / "ws").mkdir()
    (parent / "WS").mkdir()
    (parent / "WS" / "x.png").write_bytes(b"other")
    with pytest.raises((ihttp.AccessDenied, NotFoundError)):
        ihttp.open_workspace_file(parent / "ws", str(parent / "WS" / "x.png"))
    (parent / "ws" / "x.png").write_bytes(b"mine")
    file, _ = ihttp.open_workspace_file(parent / "ws", "x.png")
    with file:
        assert file.read() == b"mine"


def test_open_workspace_file_accepts_long_and_unusual_names(tmp_path):
    folder = tmp_path / ("a" * 100) / ("b" * 100)
    os.makedirs("\\\\?\\" + str(folder) if sys.platform == "win32" else folder)
    name = "päth 日本 & (1).png"
    try:
        (folder / name).write_bytes(b"ok")
    except OSError:
        pytest.skip("long paths are off on this machine")
    file, final = ihttp.open_workspace_file(tmp_path, f"{folder.parent.name}/{folder.name}/{name}")
    with file:
        assert file.read() == b"ok" and final.name == name
