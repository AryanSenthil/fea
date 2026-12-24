"""System commands through the registry, and system.sleep as a job on LocalEngine."""

from __future__ import annotations

import time

import pytest
from pydantic import BaseModel

import fea.commands.system as system
from fea.core.config import settings
from fea.engine.doctor import DoctorReport
from fea.engine.local import LocalEngine
from fea.engine.registry import LocalContext, call, get_command

SYSTEM_COMMANDS = ("system.ping", "system.version", "system.doctor", "system.doctor_deep", "system.commands",
                   "system.settings", "system.sleep")


def _round_trip(out: BaseModel) -> None:
    assert type(out).model_validate_json(out.model_dump_json()) == out


@pytest.fixture
def ctx(workspace):
    return LocalContext(workspace)


def test_registered_with_flags():
    for name in SYSTEM_COMMANDS:
        spec = get_command(name)
        assert spec.summary and spec.summary.endswith(".") and len(spec.summary) < 120
        assert spec.output_model is not None and spec.read_only
    assert get_command("system.sleep").long_running and get_command("system.doctor_deep").long_running
    assert not get_command("system.doctor").long_running and not get_command("system.ping").long_running
    assert get_command("system_ping").name == "system.ping"  # MCP tool names resolve


def test_ping(ctx):
    out = call("system.ping", {}, ctx)
    assert out.engine_version and out.time.endswith("+00:00") and out.pid > 0
    _round_trip(out)


def test_version(ctx):
    out = call("system.version", {}, ctx)
    assert out.python.startswith("3.14") and out.packages["numpy"] and out.packages["warp-lang"]
    _round_trip(out)


def test_settings(ctx):
    out = call("system.settings", {}, ctx)
    s = settings()
    assert out.gpu_device == s.gpu_device and out.ccx_multisolver == str(s.ccx_multisolver)
    assert set(system.SETTING_SOURCES) <= set(out.sources)
    _round_trip(out)


def test_commands_lists_the_surface(ctx):
    out = call("system.commands", {"prefix": "system.", "include_schemas": True}, ctx)
    names = [c.name for c in out.commands]
    assert set(SYSTEM_COMMANDS) <= set(names)
    sleep = next(c for c in out.commands if c.name == "system.sleep")
    assert sleep.long_running and sleep.tool_name == "system_sleep" and "seconds" in sleep.input_schema["properties"]
    _round_trip(out)
    everything = call("system.commands", {}, ctx)
    assert isinstance(everything.load_errors, dict)  # other modules may be mid-build; errors are listed, not raised


def test_doctor_command(ctx):
    out = call("system.doctor", {"areas": ["machine", "runtime"]}, ctx)
    assert isinstance(out, DoctorReport) and out.check("machine.cpu") is not None
    assert ctx.events and ctx.events[-1][0] == 1.0
    _round_trip(out)


def test_sleep_direct(ctx):
    out = call("system.sleep", {"seconds": 0.2, "steps": 4}, ctx)
    assert out.steps == 4 and out.slept >= 0.2
    assert [f for f, _ in ctx.events] == [0.0, 0.25, 0.5, 0.75, 1.0]
    _round_trip(out)


def test_sleep_rejects_bad_input(ctx):
    from fea.core.errors import InputError

    with pytest.raises(InputError):  # the registry turns pydantic's error into the project's own
        call("system.sleep", {"seconds": -1}, ctx)


@pytest.fixture
def engine(workspace):
    eng = LocalEngine(workspace)
    yield eng
    eng.close()


def test_sleep_job_reports_progress(engine):
    job = engine.submit("system.sleep", {"seconds": 0.5, "steps": 5})
    done = engine.wait(job.id, timeout=10)
    assert done.state == "succeeded", done
    assert system.SleepOutput.model_validate(done.result).steps == 5
    progress = [e.fraction for e in engine.events(job.id) if e.kind == "progress"]
    assert progress == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    states = [e.message for e in engine.events(job.id) if e.kind == "state"]
    assert states == ["queued", "running", "succeeded"]


def test_sleep_job_cancels(engine):
    job = engine.submit("system.sleep", {"seconds": 30, "steps": 3})
    deadline = time.monotonic() + 5
    while engine.get_job(job.id).state != "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    t0 = time.perf_counter()
    engine.cancel(job.id)
    done = engine.wait(job.id, timeout=5)
    assert done.state == "cancelled", done
    assert time.perf_counter() - t0 < 1.0  # sleeps in short slices, so cancel lands fast
