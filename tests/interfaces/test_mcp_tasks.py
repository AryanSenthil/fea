"""MCP tasks as a view over engine jobs, driven by FastMCP's task client (tasks extension, SEP-2663)."""

from __future__ import annotations

import asyncio
import base64
import time

import mcp_types
import pytest
import test_mcp_support as support
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp import Client as McpClient
from mcp.shared.exceptions import MCPError
from test_mcp_support import run

from fea.engine.api import JobRecord
from fea.interfaces import mcp as imcp
from fea.interfaces import mcp_tasks

# Importing this package is what gives every ``fastmcp.Client`` in the process the tasks extension.
fastmcp_tasks = pytest.importorskip("fastmcp_tasks")
models = pytest.importorskip("fastmcp_tasks.client_models")


@pytest.fixture
def engine(workspace):
    with support.engine_for(workspace) as eng:
        yield eng


@pytest.fixture
def server(engine):
    return imcp.create_mcp(engine, commands=support.SPECS)


def get_request(task_id: str):
    return models.GetTaskRequest(params=models.GetTaskRequestParams(task_id=task_id))


async def tasks_get(client, task_id: str):
    return await client.session.send_request(get_request(task_id), models.ClientGetTaskResult)


def test_the_extension_is_advertised_and_only_once(server):
    async def main():
        async with Client(server) as client:
            return client.server_capabilities

    capabilities = run(main())
    assert capabilities.extensions[mcp_tasks.TASKS_EXTENSION_ID] == {}
    with pytest.raises(ValueError, match="already registered|duplicate|more than once"):
        server.add_extension(fastmcp_tasks.TasksExtension())  # FastMCP's own store cannot be added beside it


def test_a_long_running_call_becomes_a_task_that_is_the_job(server, engine):
    async def main():
        async with Client(server) as client:
            started = time.perf_counter()
            task = await fastmcp_tasks.call_tool_task(client, "mcptest_sleep", {"seconds": 1.2, "steps": 6})
            took = time.perf_counter() - started
            seen = []
            while True:
                status = await task.status()
                seen.append((status.status, status.status_message))
                if status.status != "working":
                    break
                await asyncio.sleep(0.05)
            return took, task.create_result, seen, status, await task.result()

    took, created, seen, final, result = run(main())
    assert took < 0.6, f"creating the task blocked for {took:.2f} s"  # the job takes 1.2 s
    # the task is the job: same id, and the engine holds exactly one job
    assert created.task_id.startswith("job_")
    assert [job.id for job in engine.list_jobs()] == [created.task_id]
    assert engine.get_job(created.task_id).command == "mcptest.sleep"
    assert created.status == "working" and created.result_type == "task"
    assert created.ttl_ms is None and created.poll_interval_ms == mcp_tasks.TASK_POLL_INTERVAL_MS

    # progress was visible through statusMessage while it ran, and only rose
    messages = [message for status, message in seen if status == "working"]
    percents = [int(m.split("%")[0]) for m in messages if "% - step " in m]
    assert len(set(percents)) >= 3 and percents == sorted(percents)
    assert final.status == "completed" and final.error is None
    assert final.result["structuredContent"]["state"] == "succeeded"
    assert final.created_at and final.last_updated_at >= final.created_at

    # the fetched result is the finished job record, checked by the client against the output schema
    assert result.is_error is False
    assert result.structured_content["id"] == created.task_id
    assert result.structured_content["result"] == {"slept": 1.2, "steps": 6}
    assert result.content[0].text.startswith(f"job {created.task_id} (mcptest.sleep) succeeded in ")


def test_cancelling_a_task_cancels_the_job(server, engine):
    async def main():
        async with Client(server) as client:
            task = await fastmcp_tasks.call_tool_task(client, "mcptest_sleep", {"seconds": 30, "steps": 300})
            while engine.get_job(task.task_id).state != "running":
                await asyncio.sleep(0.02)
            await task.cancel()
            final = await task.wait(timeout=20)
            await task.cancel()  # cancelling again is harmless
            with pytest.raises(ToolError, match="was cancelled"):
                await task.result()
            return task.task_id, final

    task_id, final = run(main())
    assert final.status == "cancelled" and final.status_message == "cancelled"
    assert final.result is None and final.error is None
    assert engine.get_job(task_id).state == "cancelled"


def test_a_failed_job_is_a_completed_task_with_an_error_result(server, engine):
    async def main():
        async with Client(server) as client:
            task = await fastmcp_tasks.call_tool_task(
                client, "mcptest_sleep", {"seconds": 0.05, "steps": 1, "fail": True}, raise_on_error=False,
            )
            return await task.wait(timeout=20), await task.result()

    final, result = run(main())
    assert final.status == "completed"  # "failed" is kept for requests that could not be carried out
    assert final.status_message == "failed: not_supported: this sleeper was told to fail"
    assert final.result["isError"] is True and "structuredContent" not in final.result
    assert result.is_error is True
    assert result.content[0].text.endswith("failed.\nnot_supported: this sleeper was told to fail\nhint: call it with fail=false")


def test_an_interrupted_job_is_a_failed_task(server, engine):
    job = engine.wait(engine.submit("mcptest.sleep", {"seconds": 0.01, "steps": 1}).id, 20)
    engine._jobs[job.id].state = "interrupted"  # what the real engine reports after a restart mid-job

    async def main():
        async with Client(server) as client:
            return await tasks_get(client, job.id)

    final = run(main())
    assert final.status == "failed" and final.result is None
    assert final.error["code"] == mcp_types.INTERNAL_ERROR
    assert final.error["message"].startswith("interrupted: the engine stopped while this job was running")


def test_wrong_arguments_give_an_error_result_and_no_task(server, engine):
    async def main():
        async with Client(server) as client:
            raw = await client.call_tool_mcp("mcptest_sleep", {"seconds": "soon"})
            with pytest.raises(ToolError, match="did not run as a task"):
                await fastmcp_tasks.call_tool_task(client, "mcptest_sleep", {"steps": 0})
            return raw

    raw = run(main())
    assert raw.is_error is True and raw.content[0].text.startswith("invalid_input: seconds: ")
    assert engine.list_jobs() == []


def test_short_tools_and_job_tools_never_become_tasks(server, engine):
    async def main():
        async with Client(server) as client:
            with pytest.raises(ToolError, match="did not run as a task"):
                await fastmcp_tasks.call_tool_task(client, "mcptest_echo", {"text": "hi"})
            with pytest.raises(ToolError, match="did not run as a task"):
                await fastmcp_tasks.call_tool_task(client, "job_list", {})
            return await client.call_tool_mcp("mcptest_echo", {"text": "hi"})

    assert run(main()).structured_content["text"] == "hi"
    assert engine.list_jobs() == []


def test_a_plain_call_from_a_task_client_ends_with_the_finished_result_and_its_picture(server):
    async def main():
        async with Client(server) as client:
            return await client.call_tool("mcptest_render", {})  # the client polls the task for us

    result = run(main())
    assert result.is_error is False and result.structured_content["state"] == "succeeded"
    assert result.structured_content["result"]["caption"] == "test view"
    assert [block.type for block in result.content] == ["text", "image", "text"]
    picture = result.content[1]
    assert picture.mime_type == "image/png" and support.png_size(base64.b64decode(picture.data)) == support.PNG_SIZE


def test_any_engine_job_can_be_read_as_a_task(server, engine):
    """A job queued by another interface (HTTP, the CLI) is the same job: there is no separate task store."""
    job = engine.submit("mcptest.sleep", {"seconds": 0.05, "steps": 1})

    async def main():
        async with Client(server) as client:
            first = await tasks_get(client, job.id)
            engine.wait(job.id, 20)
            done = await tasks_get(client, job.id)
            await client.session.send_request(
                models.UpdateTaskRequest(params=models.UpdateTaskRequestParams(task_id=job.id, input_responses={"x": 1})),
                mcp_types.Result,
            )
            return first, done

    first, done = run(main())
    assert first.task_id == done.task_id == job.id
    assert done.status == "completed" and done.result["structuredContent"]["result"] == {"slept": 0.05, "steps": 1}


def test_task_methods_reject_unknown_ids_and_clients_without_the_extension(server, engine):
    job = engine.submit("mcptest.sleep", {"seconds": 0.01, "steps": 1})

    async def main():
        errors = {}
        async with Client(server) as client:
            with pytest.raises(MCPError) as caught:
                await tasks_get(client, "job_nope")
            errors["unknown get"] = caught.value.error
            with pytest.raises(MCPError) as caught:
                await client.session.send_request(
                    models.CancelTaskRequest(params=models.CancelTaskRequestParams(task_id="job_nope")), mcp_types.Result,
                )
            errors["unknown cancel"] = caught.value.error
        async with McpClient(server._mcp_server) as client:  # the official client does not declare the extension
            with pytest.raises(MCPError) as caught:
                await client.session.send_request(get_request(job.id), models.ClientGetTaskResult)
            errors["no extension"] = caught.value.error
        async with Client(server, mode="legacy") as client:  # the methods do not exist on handshake-era revisions
            with pytest.raises(MCPError) as caught:
                await tasks_get(client, job.id)
            errors["legacy"] = caught.value.error
        return errors

    errors = run(main())
    assert errors["unknown get"].code == errors["unknown cancel"].code == mcp_types.INVALID_PARAMS
    assert errors["unknown get"].message == "Task job_nope not found"
    assert errors["no extension"].code == -32021
    assert errors["no extension"].data == {"requiredCapabilities": {"extensions": {mcp_tasks.TASKS_EXTENSION_ID: {}}}}
    assert errors["legacy"].code == mcp_types.METHOD_NOT_FOUND


def test_job_states_map_to_task_statuses():
    def job(state: str, **fields) -> JobRecord:
        return JobRecord(id="job_1", command="x.y", args={}, state=state, created="2026-01-01T00:00:00.000+00:00", **fields)

    def view(state: str, **fields) -> tuple[str, str]:
        out = mcp_tasks.task_fields(job(state, **fields))
        return out["status"], out["statusMessage"]

    assert view("queued") == ("working", "queued")
    assert view("running") == ("working", "running")
    assert view("running", progress=0.416, message="assembling") == ("working", "42% - assembling")
    assert view("running", progress=7.0) == ("working", "100%")
    assert view("succeeded") == ("completed", "succeeded")
    assert view("failed", error={"code": "solver_error", "message": "did not converge"}) == ("completed", "failed: solver_error: did not converge")
    assert view("cancelled") == ("cancelled", "cancelled")
    assert view("interrupted")[0] == "failed"
    assert set(mcp_tasks.TASK_STATUS) == {"queued", "running", "succeeded", "failed", "cancelled", "interrupted"}

    fields = mcp_tasks.task_fields(job("running", started="2026-01-01T00:00:01.000+00:00"))
    assert fields["taskId"] == "job_1" and fields["createdAt"] == "2026-01-01T00:00:00.000+00:00"
    assert fields["lastUpdatedAt"] == "2026-01-01T00:00:01.000+00:00"
    assert "ttlMs" in fields and fields["ttlMs"] is None  # required by the specification; null means no limit
    assert fields["pollIntervalMs"] == 1000
    assert mcp_tasks.task_fields(job("queued"), poll_interval_ms=250, ttl_ms=3_600_000)["ttlMs"] == 3_600_000
