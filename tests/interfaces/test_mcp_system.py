"""The MCP interface over the engine's real commands (``fea.commands.system``), short ones and jobs."""

from __future__ import annotations

import asyncio
import time

import pytest
import test_mcp_support as support
from fastmcp import Client
from mcp import Client as McpClient
from test_mcp_support import run

from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, command_schemas, load_commands
from fea.interfaces import mcp as imcp

pytest.importorskip("fea.commands.system")
fastmcp_tasks = pytest.importorskip("fastmcp_tasks")

SHORT = ("system_commands", "system_doctor", "system_ping", "system_settings", "system_version")
JOBS = ("system_doctor_deep", "system_sleep")


@pytest.fixture
def engine(workspace):
    load_commands()
    eng = LocalEngine(workspace, max_workers=4)
    try:
        yield eng
    finally:
        eng.close()


@pytest.fixture
def server(engine):
    return imcp.create_mcp(engine)  # every command in the registry, as the engine serves it


def test_the_real_commands_are_tools_with_the_registry_schemas(server):
    http = pytest.importorskip("fea.interfaces.http")

    async def main():
        async with Client(server) as client:
            return {tool.name: tool for tool in await client.list_tools()}

    tools = run(main())
    assert set(SHORT) | set(JOBS) | set(support.JOB_TOOLS) <= set(tools)
    for name in (*SHORT, *JOBS):
        spec = REGISTRY[name.replace("_", ".", 1)]
        tool = tools[name]
        assert tool.input_schema == command_schemas(spec, titles=False)[0], name  # one schema per command
        assert tool.description.startswith(spec.summary)
        assert tool.annotations.read_only_hint is spec.read_only
        assert ("job_wait" in tool.description) is spec.long_running
    assert tools["system_ping"].output_schema == command_schemas(REGISTRY["system.ping"], titles=False)[1]
    assert "result" in tools["system_sleep"].output_schema["properties"]  # a job tool answers with the job record

    # one fingerprint per command, equal to the registry's (and so to the HTTP interface's)
    prints = imcp.tool_fingerprint(server)
    system = sorted(name for name in REGISTRY if name.startswith("system."))
    assert [name for name in prints if name.startswith("system.")] == system
    assert {name: prints[name] for name in system} == http.registry_fingerprint(system)
    assert prints == http.registry_fingerprint(prints)  # and whatever else is registered right now


def test_short_real_commands_answer_directly(server):
    async def main():
        async with McpClient(server._mcp_server) as client:  # this client checks each result against the output schema
            started = time.perf_counter()
            ping = await client.call_tool("system_ping", {})
            took = time.perf_counter() - started
            version = await client.call_tool("system_version", {})
            commands = await client.call_tool("system_commands", {})
            settings = await client.call_tool("system_settings", {})
            wrong = await client.call_tool("system_ping", {"loud": True})
            return took, ping, version, commands, settings, wrong

    took, ping, version, commands, settings, wrong = run(main())
    assert ping.is_error is False and ping.structured_content["pid"] > 0
    assert ping.content[0].text.startswith("system_ping: engine_version=")
    assert version.structured_content["packages"]
    listed = {row["name"]: row for row in commands.structured_content["commands"]}
    assert listed["system.sleep"]["long_running"] is True and listed["system.ping"]["long_running"] is False
    assert settings.is_error is False
    assert wrong.is_error is True and wrong.content[0].text.startswith("invalid_input: loud: Extra inputs are not permitted")
    print(f"\n[measured] in-process system_ping call {took * 1000:.0f} ms")


def test_system_sleep_runs_as_a_task_and_is_cancelled_quickly(server, engine):
    async def main():
        async with Client(server) as client:
            task = await fastmcp_tasks.call_tool_task(client, "system_sleep", {"seconds": 1.0, "steps": 5})
            messages = []
            while True:
                status = await task.status()
                messages.append(status.status_message)
                if status.status != "working":
                    break
                await asyncio.sleep(0.05)
            result = await task.result()

            stopped = await fastmcp_tasks.call_tool_task(client, "system_sleep", {"seconds": 600, "steps": 600})
            while engine.get_job(stopped.task_id).state != "running":
                await asyncio.sleep(0.02)
            started = time.perf_counter()
            await stopped.cancel()
            final = await stopped.wait(timeout=30)
            return task.task_id, messages, result, stopped.task_id, final, time.perf_counter() - started

    task_id, messages, result, stopped_id, final, cancel_took = run(main())
    assert any(message and "step " in message for message in messages)
    assert result.structured_content["id"] == task_id and result.structured_content["state"] == "succeeded"
    assert result.structured_content["result"]["steps"] == 5 and result.structured_content["result"]["slept"] >= 0.9
    assert final.status == "cancelled" and engine.get_job(stopped_id).state == "cancelled"
    assert cancel_took < 5.0, f"the cancel took {cancel_took:.2f} s"
    print(f"\n[measured] system_sleep task: cancel to 'cancelled' in {cancel_took:.2f} s")


def test_system_sleep_without_tasks_goes_through_the_job_tools(server):
    async def main():
        async with McpClient(server._mcp_server) as client:
            job = await client.call_tool("system_sleep", {"seconds": 0.4, "steps": 4})
            done = await client.call_tool("job_wait", {"job_id": job.structured_content["id"], "timeout": 20})
            return job, done

    job, done = run(main())
    assert job.structured_content["state"] in ("queued", "running") and job.structured_content["command"] == "system.sleep"
    assert done.structured_content["state"] == "succeeded" and done.structured_content["result"]["steps"] == 4


def test_system_doctor_deep_runs_as_a_task(server):
    """The real long job: end-to-end checks in child processes (about 6 s on an idle machine)."""

    async def main():
        async with Client(server) as client:
            started = time.perf_counter()
            task = await fastmcp_tasks.call_tool_task(client, "system_doctor_deep", {})
            created_in = time.perf_counter() - started
            final = await task.wait(timeout=400)
            return created_in, final, time.perf_counter() - started, await task.result()

    created_in, final, took, result = run(main())
    assert created_in < 2.0
    assert final.status == "completed", final
    assert result.is_error is False and result.structured_content["state"] == "succeeded"
    assert result.structured_content["result"]["checks"]
    print(f"\n[measured] system_doctor_deep as a task: created in {created_in * 1000:.0f} ms, finished in {took:.1f} s")
