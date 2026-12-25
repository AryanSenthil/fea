"""MCP tasks for long-running commands, as a view over engine jobs.

The tasks extension (``io.modelcontextprotocol/tasks``, SEP-2663) exists on protocol revision
2026-07-28. A client opts in per request; the server alone decides whether a ``tools/call``
becomes a task. Here it does when the tool is a long-running command and the client opted in:
the engine queues a job and the answer is a task whose **id is the job id**. Nothing else is
stored: ``tasks/get`` reads the job, ``tasks/cancel`` cancels the job. So a task survives an
engine restart exactly as far as the job does, and the plain job tools see the same job.

FastMCP's own tasks extension (``fastmcp_tasks``) is not used: it keeps tasks in a Docket queue in
memory with its own ids, which would be a second source of truth beside the durable jobs.

How a job state reads as a task status:

==============  ===========  ==========================================================
job state       task status  what ``tasks/get`` carries
==============  ===========  ==========================================================
queued          working      ``statusMessage`` "queued"
running         working      ``statusMessage`` such as "42% - assembling"
succeeded       completed    ``result``: the tool result (the finished job record)
failed          completed    ``result``: a tool result with ``isError`` true (code, hint)
cancelled       cancelled    ``statusMessage``
interrupted     failed       ``error``: a JSON-RPC error; the engine stopped mid-job
==============  ===========  ==========================================================

A failed job is ``completed`` with an error result, not ``failed``: the specification keeps
``failed`` for requests that could not be carried out at all, and says a tool result with
``isError`` true must end as ``completed``.

Progress is reported through ``statusMessage``. The specification forbids
``notifications/progress`` for a task.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import anyio
import mcp_types
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.extensions import MethodBinding, ServerExtension
from fastmcp.tools.base import ToolResult
from fastmcp.utilities.tasks import TASKS_EXTENSION_ID
from mcp.shared.exceptions import MCPError
from mcp.shared.inbound import MCP_NAME_HEADER, decode_header_value
from mcp_types.jsonrpc import HEADER_MISMATCH, MISSING_REQUIRED_CLIENT_CAPABILITY
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import ConfigDict, Field

from fea.core.errors import FeaError, NotFoundError
from fea.engine.api import Engine, JobRecord

if TYPE_CHECKING:
    from fastmcp.server.context import Context
    from mcp.server.context import ServerRequestContext

log = logging.getLogger(__name__)

__all__ = [
    "TASKS_EXTENSION_ID",
    "TASK_POLL_INTERVAL_MS",
    "TASK_STATUS",
    "TASK_TTL_MS",
    "EngineTasks",
    "TaskBackend",
    "progress_text",
    "task_fields",
]

#: How often a client should ask for a task's status, in milliseconds. A suggestion for the owner
#: to review. Claude Code clamps whatever is sent to 250..30,000 ms and uses 2,000 when none is sent.
TASK_POLL_INTERVAL_MS = 1000
#: How long a task stays readable after it was created, in milliseconds. None means "no limit":
#: a task is an engine job, and jobs are kept in the workspace catalog until ``job.remove`` deletes them. After that the task is not found.
TASK_TTL_MS: int | None = None

#: Job state -> task status (see the table in the module docstring).
TASK_STATUS: dict[str, str] = {
    "queued": "working",
    "running": "working",
    "succeeded": "completed",
    "failed": "completed",
    "cancelled": "cancelled",
    "interrupted": "failed",
}

#: The task methods exist only on the revisions that have the extension.
_TASK_METHOD_VERSIONS = frozenset(MODERN_PROTOCOL_VERSIONS)
_INTERRUPTED_MESSAGE = "interrupted: the engine stopped while this job was running; submit the command again"


class TaskParams(mcp_types.RequestParams):
    """Params of ``tasks/get`` and ``tasks/cancel``: the task id."""

    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(alias="taskId")


class UpdateTaskParams(TaskParams):
    """Params of ``tasks/update``: the task id and the client's answers to input requests."""

    input_responses: dict[str, Any] = Field(default_factory=dict, alias="inputResponses")


@dataclass(frozen=True)
class TaskBackend:
    """What the extension needs from the tool layer (``fea.interfaces.mcp`` supplies it).

    ``is_long_running(tool_name)`` says whether a tool is a long-running command.
    ``start(tool_name, arguments)`` validates and queues the job; it returns the job record, or a
    tool result with ``is_error`` when the arguments are wrong (sent back as a plain tool result).
    ``result_of(job)`` builds the wire ``CallToolResult`` (a dict) of a succeeded or failed job;
    it may read picture files, so it is called in a worker thread.
    """

    engine: Engine
    is_long_running: Callable[[str], bool]
    start: Callable[[str, dict[str, Any]], Awaitable[JobRecord | ToolResult]]
    result_of: Callable[[JobRecord], dict[str, Any]]


def progress_text(job: JobRecord) -> str:
    """One short line on where a job stands, e.g. "42% - assembling"."""
    if job.state == "queued":
        return job.message or "queued"
    if job.state == "running":
        if job.progress is None:
            return job.message or "running"
        percent = f"{max(0.0, min(1.0, job.progress)) * 100:.0f}%"
        return f"{percent} - {job.message}" if job.message else percent
    if job.state == "failed" and job.error:
        return f"failed: {job.error.get('code', 'error')}: {job.error.get('message', '')}".rstrip(": ")
    if job.state == "interrupted":
        return _INTERRUPTED_MESSAGE
    return job.state


def _iso(value: str | None) -> str:
    """An ISO 8601 time; the current time when the job record has none."""
    return value or datetime.now(UTC).isoformat(timespec="milliseconds")


def task_fields(job: JobRecord, *, poll_interval_ms: int = TASK_POLL_INTERVAL_MS, ttl_ms: int | None = TASK_TTL_MS) -> dict[str, Any]:
    """The flat task fields of a job, in wire form (``ttlMs`` is always present; null means no limit)."""
    return {
        "taskId": job.id,
        "status": TASK_STATUS[job.state],
        "statusMessage": progress_text(job),
        "createdAt": _iso(job.created),
        "lastUpdatedAt": _iso(job.finished or job.started or job.created),
        "ttlMs": ttl_ms,
        "pollIntervalMs": poll_interval_ms,
    }


def _task_not_found(task_id: str) -> MCPError:
    return MCPError(code=mcp_types.INVALID_PARAMS, message=f"Task {task_id} not found")


class EngineTasks(ServerExtension):
    """The tasks extension, served from engine jobs (task id = job id)."""

    identifier = TASKS_EXTENSION_ID

    def __init__(self, backend: TaskBackend, *, poll_interval_ms: int = TASK_POLL_INTERVAL_MS, ttl_ms: int | None = TASK_TTL_MS):
        self._backend = backend
        self._poll_interval_ms = poll_interval_ms
        self._ttl_ms = ttl_ms

    def clone(self) -> EngineTasks:
        """A fresh unbound extension over the same engine (the engine itself is never copied)."""
        return EngineTasks(self._backend, poll_interval_ms=self._poll_interval_ms, ttl_ms=self._ttl_ms)

    def methods(self) -> Sequence[MethodBinding]:
        """``tasks/get``, ``tasks/update`` and ``tasks/cancel`` (the extension has no list method)."""
        return [
            MethodBinding("tasks/get", TaskParams, self._handle_get, _TASK_METHOD_VERSIONS),
            MethodBinding("tasks/update", UpdateTaskParams, self._handle_update, _TASK_METHOD_VERSIONS),
            MethodBinding("tasks/cancel", TaskParams, self._handle_cancel, _TASK_METHOD_VERSIONS),
        ]

    # ------------------------------------------------------------------ tools/call

    async def intercept_tool_call(self, params: mcp_types.CallToolRequestParams, context: Context, call_next: Any) -> Any:
        """Answer a long-running tool call with a task when the client opted in; otherwise pass it on."""
        if not self._backend.is_long_running(params.name) or not self._opted_in(context):
            return await call_next()
        started = await self._backend.start(params.name, params.arguments or {})
        if not isinstance(started, JobRecord):
            return started  # the arguments were wrong: an ordinary error result, no task
        log.info("tool %s runs as task %s", params.name, started.id)
        return {"resultType": "task", **self._fields(started)}

    @staticmethod
    def _opted_in(context: Context) -> bool:
        rc = context.request_context
        if rc is None or rc.protocol_version not in MODERN_PROTOCOL_VERSIONS:
            return False  # extensions are not negotiated on handshake-era connections
        return context.client_extension_settings(TASKS_EXTENSION_ID) is not None

    # ------------------------------------------------------------------ tasks/*

    async def _handle_get(self, ctx: ServerRequestContext[Any, Any], params: TaskParams) -> dict[str, Any]:
        self._check_request(ctx, params.task_id)
        job = await self._job(params.task_id)
        out = self._fields(job)
        status = out["status"]
        if status == "completed":
            out["result"] = await anyio.to_thread.run_sync(self._backend.result_of, job)
        elif status == "failed":
            out["error"] = {"code": mcp_types.INTERNAL_ERROR, "message": out["statusMessage"]}
        return out

    async def _handle_update(self, ctx: ServerRequestContext[Any, Any], params: UpdateTaskParams) -> dict[str, Any]:
        self._check_request(ctx, params.task_id)
        await self._job(params.task_id)  # an unknown task is an error; no job asks for input, and the extension wants unknown answers ignored
        return {}

    async def _handle_cancel(self, ctx: ServerRequestContext[Any, Any], params: TaskParams) -> dict[str, Any]:
        self._check_request(ctx, params.task_id)
        job = await self._job(params.task_id)
        if not job.done:
            try:
                await anyio.to_thread.run_sync(self._backend.engine.cancel, job.id)
            except NotFoundError:
                raise _task_not_found(params.task_id) from None
            except FeaError as exc:
                raise MCPError(code=mcp_types.INTERNAL_ERROR, message=f"{exc.code}: {exc.message}") from exc
            log.info("task %s: cancel requested", job.id)
        return {}

    # ------------------------------------------------------------------ helpers

    def _fields(self, job: JobRecord) -> dict[str, Any]:
        return task_fields(job, poll_interval_ms=self._poll_interval_ms, ttl_ms=self._ttl_ms)

    async def _job(self, task_id: str) -> JobRecord:
        try:
            return await anyio.to_thread.run_sync(self._backend.engine.get_job, task_id)
        except NotFoundError:
            raise _task_not_found(task_id) from None
        except FeaError as exc:
            raise MCPError(code=mcp_types.INTERNAL_ERROR, message=f"{exc.code}: {exc.message}") from exc

    def _check_request(self, ctx: ServerRequestContext[Any, Any], task_id: str) -> None:
        """The two checks every task method shares: the client declared the extension, and over
        HTTP the ``Mcp-Name`` routing header (when sent) names the same task as the body."""
        if self.client_settings(ctx) is None:
            raise MCPError(
                code=MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"this request needs the tasks extension ({TASKS_EXTENSION_ID}); the client did not declare it",
                data={"requiredCapabilities": {"extensions": {TASKS_EXTENSION_ID: {}}}},
            )
        try:
            header = get_http_request().headers.get(MCP_NAME_HEADER)
        except RuntimeError:
            return  # not an HTTP request: no routing header to compare
        if header is not None and decode_header_value(header) != task_id:
            raise MCPError(code=HEADER_MISMATCH, message=f"the {MCP_NAME_HEADER} header does not match the 'taskId' in the body")
