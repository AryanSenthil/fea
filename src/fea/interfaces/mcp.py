"""The MCP interface: one tool per registered command, generated from the command registry.

An AI client such as Claude Code drives the engine through these tools, so the names, the
descriptions, the schemas, the errors and the pictures here are the product's front door.

What a client sees
------------------
- **One tool per command**, named ``spec.tool_name`` (``mesh.generate`` -> ``mesh_generate``). The
  description is the command's summary, then its longer description, then generated notes (runs as
  a job, changes the workspace, uses the GPU, returns a picture). The schemas are the command's
  pydantic models as ``fea.engine.registry.command_schemas(spec, titles=False)`` gives them:
  nothing added; the titles pydantic generates are left out (they repeat the field names), and what the
  input schema repeats is written once in its ``$defs``.
  Quantity fields keep their "a number in SI, or text with units" description. Annotations:
  ``readOnlyHint`` is ``spec.read_only``, ``destructiveHint`` is ``spec.is_destructive`` (true
  unless the command says it only adds) and ``idempotentHint`` is ``spec.idempotent``.
- **Results** carry the full output twice: as ``structuredContent`` (validated against the output
  schema) and as text (one short readable line, then the same JSON). Clients differ in which of
  the two they hand to the model, so neither may be incomplete.
- **Errors** are tool results with ``isError`` true whose text is ``<code>: <message>`` and a
  ``hint:`` line. A unit mistake reads ``unit_error: length: unknown unit in '2 bananas'`` and then
  ``hint: 'length' takes a number in m, or text with units: write it like '2 mm'``. The same
  dictionary is in ``_meta["fea/error"]`` for programs. A wrong argument names its field. An
  unknown tool is a protocol error (-32602), as the specification says. A fault inside the engine
  is answered with ``internal_error`` and an incident id; what went wrong is written to the engine
  log under that id and is not sent to the client.
- **Pictures**: an output that is or contains ``ImageOutput`` is sent as embedded image content
  (base64), which is the form Claude Code documents as shown inline (PNG, JPEG, GIF, WebP). The
  file path stays in the structured output. A picture that is too big, of another type, missing
  or outside the workspace is not embedded; the text says why and gives the path. The pictures of
  one answer stay under ``IMAGES_EMBED_TOTAL_BYTES`` together, so that the answer fits the 1 MB a
  default Python client takes in one event: the largest are named by path. The file is
  checked on its open handle and read from that handle, as the HTTP interface serves files.
- **Long-running commands** (``spec.long_running``) run as engine jobs. Their output schema is the
  job record with ``result`` typed as the command's output model (the same JSON the HTTP interface
  answers with). A client that supports MCP tasks gets a task (its id is the job id) and, when it
  finishes, the finished job record with pictures. Any other client gets the job record **at
  once**, in state ``queued``, and uses the job tools. The call never blocks on the job.
- **Job tools**, always present: ``job_get``, ``job_list``, ``job_cancel`` and ``job_wait`` (a
  bounded wait that forwards the job's progress as progress notifications when the client sent a
  progress token).

Why a long-running tool answers with a job record and not the bare output: MCP clients check a
successful result against the tool's output schema and reject one without structured content, so
"here is the job id" has to be a valid instance of that schema. With the job record as the
schema, the immediate answer and the finished answer are the same shape.

Connecting Claude Code: a project ``.mcp.json`` (``docs/mcp.json.example``), which never holds the token. On each
connection Claude Code runs ``headersHelper`` in the project folder, and ``fea mcp-headers`` prints the token's
header when the address is the running engine's own::

    {
      "mcpServers": {
        "fea": {
          "type": "http",
          "url": "http://127.0.0.1:${FEA_ENGINE_PORT:-47815}/mcp",
          "headersHelper": "\\".venv/Scripts/fea.exe\\" mcp-headers",
          "timeout": 600000
        }
      }
    }

Only for a ``claude`` started from a terminal where ``FEA_ENGINE_TOKEN`` is set, ``"headers": {"Authorization":
"Bearer ${FEA_ENGINE_TOKEN}"}`` works in place of the helper. The desktop app does not see a terminal's variables.

Protocol: written against MCP revision 2026-07-28 (stateless requests, ``resultType``, the tasks
extension) on FastMCP 4.2.10; clients on the older handshake revisions get the same tools without
tasks. See ``fea.interfaces.mcp_tasks`` for how a job reads as a task.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO

import anyio
import mcp_types
from fastmcp import FastMCP
from fastmcp.exceptions import NotFoundError as UnknownComponent
from fastmcp.server.dependencies import get_context
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult
from mcp.shared.exceptions import MCPError
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, create_model
from pydantic_core import to_jsonable_python

import fea
from fea.core.errors import FeaError, InputError, NotFoundError
from fea.engine.api import Engine, JobRecord, JobState
from fea.engine.registry import (
    REGISTRY,
    CommandSpec,
    ImageOutput,
    command_schemas,
    drop_generated_titles,
    field_path,
    input_error,
    validate_args,
)
from fea.interfaces.mcp_tasks import EngineTasks, TaskBackend, progress_text

log = logging.getLogger(__name__)

__all__ = [
    "create_mcp",
    "http_app",
    "run_stdio",
    "tool_fingerprint",
    "tool_fingerprint_async",
]

# Every value below is a suggestion for the owner to review.

#: The server's name. Claude Code shows tools as ``mcp__<name>__<tool>``.
SERVER_NAME = "fea"
#: Where the engine serves MCP. The route is exact: no trailing slash, no redirect.
MCP_PATH = "/mcp"
#: ``job_wait`` waits this long when no timeout is given, in seconds.
JOB_WAIT_DEFAULT_SECONDS = 30.0
#: The longest ``job_wait`` may wait, in seconds. Kept under 60 s, the default time Claude Code's
#: documentation gives an HTTP MCP server to start answering a request; for a longer job the
#: client calls ``job_wait`` again.
JOB_WAIT_MAX_SECONDS = 50.0
#: While waiting, the engine is asked for the job's state and new events this often, in seconds.
JOB_POLL_SECONDS = 0.25
#: ``job_list`` returns this many jobs when no limit is given, and at most ``MAX_JOBS_LISTED``.
JOB_LIST_DEFAULT = 20
MAX_JOBS_LISTED = 200
#: Largest picture file sent as embedded image content, in bytes (base64 adds a third; image
#: results count against the client's output limit). Bigger pictures are named by path only.
#: Measured: both Python clients take a 2.5 MB picture over HTTP.
IMAGE_EMBED_MAX_BYTES = 3 * 1024 * 1024
#: Most pictures embedded in one result; the rest are named by path only.
MAX_IMAGES_PER_RESULT = 6
#: Most picture bytes embedded in one result, all its pictures together. Above it the largest are named by path
#: only, until the rest fits. An answer that follows progress notifications (``job_wait`` on a running job) is one
#: event on a stream, and the default Python client refuses an event over 1,048,576 bytes ("Server-sent event
#: exceeded the 1048576 byte limit"). 700,000 bytes of pictures are 933,336 characters of base64, which leaves
#: about 115,000 for the text and the structured content of the answer.
IMAGES_EMBED_TOTAL_BYTES = 700_000
#: Picture types Claude Code documents as shown inline. Other types are named by path only.
INLINE_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
#: The JSON copy of the output in the text content is left out above this many characters (the
#: structured content always has all of it). Claude Code saves text results over 50,000 characters
#: to a file and caps a result at 25,000 tokens.
TEXT_JSON_MAX_CHARS = 20_000
#: Fields named in the one-line summary of an output, and the longest text value quoted in it.
SUMMARY_MAX_FIELDS = 8
SUMMARY_MAX_TEXT = 80
#: The ``details`` of an error are added to the error text up to this many characters.
ERROR_DETAILS_MAX_CHARS = 2000
#: Most argument problems listed in one error message.
MAX_PROBLEMS_LISTED = 5
#: Claude Code cuts a tool description at 4,096 characters when tools are loaded up front.
DESCRIPTION_MAX_CHARS = 4000
#: The Claude API allows 64 characters for a tool name, and Claude Code spends some on its prefix.
CLIENT_TOOL_NAME_MAX = 64
#: Two progress notifications of one request must differ and rise; a repeated or unknown fraction
#: is nudged up by this much so its message still gets through.
PROGRESS_EPSILON = 1e-6
#: Where an error result carries the error dictionary (code, message, hint, details) for programs.
ERROR_META_KEY = "fea/error"
#: Where a listed tool carries its command name and flags (``tool_fingerprint`` reads it).
TOOL_META_KEY = "fea"
#: Hex characters kept from the SHA-256 when the HTTP module's ``schema_hash`` is not importable.
FINGERPRINT_LENGTH = 16
#: Random bytes in an incident id (written as hex), the same length as the HTTP interface's.
INCIDENT_ID_BYTES = 4

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_INTERNAL_HINT = "this is a fault in the engine, not a mistake in the request; report the incident id"
_NOT_FINITE_HINT = (
    "the command computed NaN or infinity where its output promises a number (often a solve that "
    "did not converge); it should report that as an error or declare the field optional"
)
_IMAGE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
_LONG_RUNNING_NOTE = (
    "Runs as a background job in the engine and can take a while. The result is the job record: "
    "`result` holds the output once `state` is `succeeded`. If the record comes back in state "
    "`queued` or `running`, the job is still going: call `job_wait` with its `id` to wait for it "
    "(then `job_get` to look again, `job_cancel` to stop it)."
)


# --------------------------------------------------------------------------- job tool models


class JobIdInput(BaseModel):
    """Input of ``job_cancel``: which job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(description="The job's id, such as 'job_3f9a1c2b7d': the `id` in a long-running tool's result or in `job_list`.")


class JobGetInput(JobIdInput):
    """Input of ``job_get``."""

    with_events: bool = Field(default=False, description="Also return the job's history: state changes, progress steps and log lines.")


class JobWaitInput(JobIdInput):
    """Input of ``job_wait``."""

    timeout: float = Field(
        default=JOB_WAIT_DEFAULT_SECONDS, ge=0, le=JOB_WAIT_MAX_SECONDS,
        description=f"Seconds to wait before answering with the job as it stands (at most {JOB_WAIT_MAX_SECONDS:g}).",
    )


class JobListInput(BaseModel):
    """Input of ``job_list``."""

    model_config = ConfigDict(extra="forbid")

    state: JobState | None = Field(default=None, description="Only jobs in this state.")
    limit: int = Field(default=JOB_LIST_DEFAULT, ge=1, le=MAX_JOBS_LISTED, description="Most jobs to return, newest first.")


class JobSummary(BaseModel):
    """One line of ``job_list``: a job without its arguments, result and history."""

    id: str
    command: str
    state: JobState
    progress: float | None = None
    message: str = ""
    error: str | None = Field(default=None, description="'<code>: <message>' when the job failed.")
    created: str = ""
    started: str | None = None
    finished: str | None = None


class JobList(BaseModel):
    """Output of ``job_list``."""

    jobs: list[JobSummary]


# --------------------------------------------------------------------------- small helpers


def _text(text: str) -> mcp_types.TextContent:
    return mcp_types.TextContent(type="text", text=text)


def _finite(value: Any) -> Any:
    """JSON has no NaN or infinity; they become null, as in the HTTP interface."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _not_finite(value: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Where a dumped output holds NaN or infinity, as paths of keys and indices."""
    if isinstance(value, float):
        return [] if math.isfinite(value) else [path]
    if isinstance(value, Mapping):
        return [found for key, item in value.items() for found in _not_finite(item, (*path, key))]
    if isinstance(value, (list, tuple)):
        return [found for index, item in enumerate(value) for found in _not_finite(item, (*path, index))]
    return []


def _camel(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[._\-]", name) if part)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _brief(data: Any) -> str:
    """A one-line summary of an output: its first few fields, long values shortened."""
    if not isinstance(data, Mapping):
        return ""
    parts: list[str] = []
    for key, value in data.items():
        if value is None or value == "" or value == [] or value == {}:
            continue
        if len(parts) == SUMMARY_MAX_FIELDS:
            parts.append("...")
            break
        if isinstance(value, bool):
            parts.append(f"{key}={str(value).lower()}")
        elif isinstance(value, float):
            parts.append(f"{key}={value:.6g}")
        elif isinstance(value, int):
            parts.append(f"{key}={value}")
        elif isinstance(value, str):
            parts.append(f"{key}={_clip(value, SUMMARY_MAX_TEXT)!r}")
        elif isinstance(value, list):
            parts.append(f"{key}=[{len(value)} item{'s' if len(value) != 1 else ''}]")
        elif isinstance(value, Mapping):
            parts.append(f"{key}={{{', '.join(_clip(str(k), 20) for k in list(value)[:4])}{', ...' if len(value) > 4 else ''}}}")
    return ", ".join(parts)


def _json_block(structured: Any) -> list[mcp_types.TextContent]:
    """The JSON copy of a structured output, for clients that only read text content."""
    if structured is None:
        return []
    text = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
    if len(text) > TEXT_JSON_MAX_CHARS:
        return [_text(f"(The full output is {len(text):,} characters of JSON; it is in the structured content of this result.)")]
    return [_text(text)]


def _duration(job: JobRecord) -> str:
    try:
        seconds = (datetime.fromisoformat(job.finished) - datetime.fromisoformat(job.started)).total_seconds()  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    return f" in {seconds:.1f} s" if seconds < 120 else f" in {seconds / 60:.1f} min"


# --------------------------------------------------------------------------- errors


def error_text(error: Mapping[str, Any], *, with_details: bool = True) -> str:
    """The text of an error result: ``<code>: <message>``, then ``hint:`` and ``details:`` lines."""
    lines = [f"{error.get('code', 'fea_error')}: {error.get('message', '')}"]
    if error.get("hint"):
        lines.append(f"hint: {error['hint']}")
    if with_details and error.get("details"):
        lines.append("details: " + _clip(json.dumps(_finite(to_jsonable_python(error["details"])), ensure_ascii=False), ERROR_DETAILS_MAX_CHARS))
    return "\n".join(lines)


def _error_result(exc: FeaError, *, with_details: bool = True) -> ToolResult:
    """An ``isError`` tool result for an engine error: readable text plus the dictionary in ``_meta``."""
    error = _finite(to_jsonable_python(exc.to_dict()))
    return ToolResult(content=[_text(error_text(error, with_details=with_details))], meta={ERROR_META_KEY: error}, is_error=True)


def _incident(what: str, exc: BaseException | None = None, *, said: str = "internal error") -> FeaError:
    """Log a fault under a short incident id and return the error the client is given.

    The client is told ``said`` and the id. The exception's own text and its traceback go to the
    log only: they can quote file paths, values and code the client has no business seeing. The
    HTTP interface answers an unexpected failure the same way.
    """
    incident = os.urandom(INCIDENT_ID_BYTES).hex()
    log.error("internal error %s: %s", incident, what, exc_info=exc)
    return FeaError(f"{said} (incident {incident}); the engine log has the details", code="internal_error", hint=_INTERNAL_HINT)


# --------------------------------------------------------------------------- pictures


def _find_images(value: Any, found: list[ImageOutput]) -> None:
    """Collect every ``ImageOutput`` in an output, in order."""
    if isinstance(value, ImageOutput):
        found.append(value)
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            _find_images(getattr(value, name), found)
    elif isinstance(value, Mapping):
        fields = ImageOutput.model_fields
        if "path" in value and str(value.get("mime_type", "")).startswith("image/") and set(value) <= set(fields):
            found.append(ImageOutput.model_validate(dict(value)))  # an un-modelled output that is a picture
        else:
            for item in value.values():
                _find_images(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _find_images(item, found)


def _sniff_mime(data: bytes) -> str | None:
    """The picture type the first bytes say it is (a wrong label makes a client reject the picture)."""
    for signature, mime in _IMAGE_SIGNATURES:
        if data.startswith(signature):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _open_checked(root: Path, raw: str) -> BinaryIO:
    """Open the file ``raw`` names inside the workspace for reading, or refuse; the caller closes it.

    This is ``fea.interfaces.http.open_workspace_file``, on purpose the only implementation: the
    path is checked, the file is opened, and the checks are repeated on the open handle, so a
    folder swapped for a link between the check and the opening cannot lead outside. Imported
    here and not at the top because that module brings FastAPI with it.
    """
    from fea.interfaces.http import open_workspace_file

    file, _ = open_workspace_file(root, raw, suffixes=None)
    return file


def _read_at_most(file: BinaryIO, limit: int) -> bytes:
    """Up to ``limit`` bytes from an unbuffered file (one ``read`` may return fewer than asked)."""
    chunks: list[bytes] = []
    left = limit
    while left > 0:
        chunk = file.read(left)
        if not chunk:
            break
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def _picture(image: ImageOutput, root: Path, embed: bool) -> tuple[str, mcp_types.ImageContent | None]:
    """One line about a picture and, when it can be shown, the picture itself as image content."""
    label = f"picture: {image.caption} - {image.path}" if image.caption else f"picture: {image.path}"
    if image.width and image.height:
        label += f" ({image.width}x{image.height} px)"
    try:
        file = _open_checked(root, image.path)
    except NotFoundError:
        log.warning("picture %s named by a command does not exist", image.path)
        return f"{label} [not shown: no file at that path]", None
    except FeaError as exc:  # outside the workspace, or a kind of path the engine does not serve
        return f"{label} [not shown: {exc.message}]", None
    except Exception as exc:  # noqa: BLE001 - no way to check the path: do not read it, and keep the result
        log.error("picture %s cannot be checked, so it is not sent: %s: %s", image.path, type(exc).__name__, exc)
        return f"{label} [not shown: the path cannot be checked]", None
    with file:  # everything below reads the checked handle, never the path again
        size = os.fstat(file.fileno()).st_size
        if size > IMAGE_EMBED_MAX_BYTES:
            return f"{label} [not shown: {size:,} bytes is over the {IMAGE_EMBED_MAX_BYTES:,} byte limit; open the file]", None
        if not embed:
            return f"{label} [not shown: this result already carries {MAX_IMAGES_PER_RESULT} pictures; open the file]", None
        data = _read_at_most(file, IMAGE_EMBED_MAX_BYTES + 1)
    if len(data) > IMAGE_EMBED_MAX_BYTES:  # it grew while it was read
        return f"{label} [not shown: the file is over the {IMAGE_EMBED_MAX_BYTES:,} byte limit; open the file]", None
    mime = _sniff_mime(data) or image.mime_type
    if mime != image.mime_type:
        log.warning("picture %s is %s, not %s as the command said", image.path, mime, image.mime_type)
    if mime not in INLINE_IMAGE_MIME_TYPES:
        return f"{label} [not shown: {mime} is not a type the client displays; open the file]", None
    return label, mcp_types.ImageContent(type="image", data=base64.b64encode(data).decode("ascii"), mime_type=mime)


def _pictures(value: Any, root: Path) -> tuple[list[str], list[mcp_types.ImageContent]]:
    """A line about every picture in an output, and the pictures that are sent with the answer.

    Together they stay under ``IMAGES_EMBED_TOTAL_BYTES``: the largest give way first, and their lines say so.
    """
    found: list[ImageOutput] = []
    _find_images(value, found)
    lines: list[str] = []
    blocks: dict[int, mcp_types.ImageContent] = {}  # by the place of the picture's line
    for image in found:
        line, block = _picture(image, root, embed=len(blocks) < MAX_IMAGES_PER_RESULT)
        lines.append(line)
        if block is not None:
            blocks[len(lines) - 1] = block
    sizes = {place: len(block.data) // 4 * 3 - block.data[-2:].count("=") for place, block in blocks.items()}  # the bytes behind the base64
    while blocks and sum(sizes[place] for place in blocks) > IMAGES_EMBED_TOTAL_BYTES:
        largest = max(blocks, key=sizes.__getitem__)
        del blocks[largest]
        lines[largest] += (f" [not shown: {sizes[largest]:,} bytes; the pictures of one answer may be {IMAGES_EMBED_TOTAL_BYTES:,} bytes "
                           "together, and the largest are left out; open the file]")
    return lines, list(blocks.values())


def _returns_picture(model: type[BaseModel] | None) -> bool:
    if model is None:
        return False
    return issubclass(model, ImageOutput) or "ImageOutput" in (model.model_json_schema(mode="serialization").get("$defs") or {})


# --------------------------------------------------------------------------- the shared bridge


async def _in_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a blocking engine call off the event loop."""
    return await anyio.to_thread.run_sync(partial(fn, *args, **kwargs))


class _ProgressRelay:
    """Forwards a job's progress events as MCP progress notifications of the current request."""

    def __init__(self, engine: Engine, job_id: str):
        self._engine = engine
        self._job_id = job_id
        self._seq = 0
        self._last: float | None = None
        try:
            self._ctx = get_context()
            meta = getattr(self._ctx.request_context, "meta", None) or {}
            self._wanted = meta.get("progress_token") is not None or meta.get("progressToken") is not None
        except RuntimeError:
            self._ctx, self._wanted = None, False

    async def pump(self) -> None:
        """Send the newest progress event since the last call, if the client asked for progress."""
        if not self._wanted or self._ctx is None:
            return
        events = await _in_thread(self._engine.events, self._job_id, self._seq)
        if not events:
            return
        self._seq = max(event.seq for event in events)
        latest = next((event for event in reversed(events) if event.kind == "progress"), None)
        if latest is None:
            return
        value = 0.0 if latest.fraction is None else max(0.0, min(1.0, latest.fraction))
        if self._last is not None and value <= self._last:
            value = self._last + PROGRESS_EPSILON  # the value must rise; keep the message flowing
        if value > 1.0:
            return
        self._last = value
        await self._ctx.report_progress(value, 1.0, latest.message or None)


class _Bridge:
    """What every generated tool shares: the engine, the served commands, and how results are written."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.by_tool: dict[str, CommandSpec] = {}
        self.job_models: dict[str, type[BaseModel]] = {}

    @property
    def root(self) -> Path:
        return Path(self.engine.workspace.root)

    def spec_of(self, command: str) -> CommandSpec | None:
        return next((spec for spec in self.by_tool.values() if spec.name == command), None) or REGISTRY.get(command)

    # ----------------------------------------------------------- outputs

    def _output(self, spec: CommandSpec, output: Any) -> tuple[Any, dict[str, Any] | None]:
        """An output as (the value to search for pictures, the structured content)."""
        model = spec.output_model
        if model is not None:
            if not isinstance(output, model):
                raw = output.model_dump() if isinstance(output, BaseModel) else output
                try:
                    output = model.model_validate(raw, by_alias=True, by_name=True)
                except ValidationError as exc:
                    said = f"command '{spec.name}' returned output that does not match its output model"
                    raise _incident(f"{said} {model.__name__}", exc, said=said) from None
            data = _finite(output.model_dump(mode="json", by_alias=True))
            self._check_numbers(spec, model, output, data)
            return output, data
        if output is None:
            return None, None
        data = _finite(to_jsonable_python(output, by_alias=True))
        return output, data if isinstance(data, dict) else {"result": data}

    @staticmethod
    def _check_numbers(spec: CommandSpec, model: type[BaseModel], output: BaseModel, data: Any) -> None:
        """Refuse an output whose NaN or infinity sits where the output schema demands a number.

        JSON carries neither, so they are sent as null. Where the schema allows null that is the
        answer; where it does not, a client would reject the whole result as not matching the
        output schema, with a message that says nothing useful. Say it here instead.
        """
        missing = _not_finite(output.model_dump(by_alias=True))
        if not missing:
            return
        try:
            model.model_validate(data, by_alias=True, by_name=True)
            return
        except ValidationError as exc:
            refused = {tuple(error["loc"]) for error in exc.errors()}
        fields = sorted({field_path(path) for path in missing if any(loc[: len(path)] == path for loc in refused)})
        if not fields:
            return  # the failures are elsewhere: not this check's business
        log.error("command '%s' returned NaN or infinity in required number field(s): %s", spec.name, ", ".join(fields))
        shown = ", ".join(fields[:MAX_PROBLEMS_LISTED]) + (f" and {len(fields) - MAX_PROBLEMS_LISTED} more" if len(fields) > MAX_PROBLEMS_LISTED else "")
        raise FeaError(
            f"command '{spec.name}' returned a result with no finite number in: {shown}",
            code="internal_error", hint=_NOT_FINITE_HINT, details={"fields": fields[:MAX_PROBLEMS_LISTED]},
        )

    def output_result(self, spec: CommandSpec, output: Any) -> ToolResult:
        """The tool result of a short command: a summary line, any pictures, the JSON, the structured content."""
        value, structured = self._output(spec, output)
        lines, images = _pictures(value, self.root)
        headline = f"{spec.tool_name}: {_brief(structured) or 'done'}"
        return ToolResult(content=[_text("\n".join([headline, *lines])), *images, *_json_block(structured)], structured_content=structured)

    def job_result(self, job: JobRecord, spec: CommandSpec | None, *, own: bool) -> ToolResult:
        """The tool result that shows a job record.

        ``own`` is true when this is the result of the long-running tool itself (a failed job is
        then an error result, and ``result`` must fit the output model); false for the job tools,
        which report any job as it stands.
        """
        structured = _finite(job.model_dump(mode="json"))
        lines: list[str] = []
        images: list[mcp_types.ImageContent] = []
        who = f"job {job.id} ({job.command})"
        if job.state == "succeeded":
            value: Any = job.result
            if spec is not None:
                try:
                    value, structured["result"] = self._output(spec, job.result)
                except FeaError as exc:
                    if own:
                        return _error_result(exc)
            lines, images = _pictures(value, self.root)
            brief = _brief(structured.get("result"))
            headline = f"{who} succeeded{_duration(job)}" + (f": {brief}" if brief else ".")
        elif job.state == "failed":
            error = job.error or {"code": "internal_error", "message": "the job failed without an error record"}
            if own:
                text = f"{who} failed.\n{error_text(error)}"
                return ToolResult(content=[_text(text)], meta={ERROR_META_KEY: _finite(to_jsonable_python(error))}, is_error=True)
            headline = f"{who} failed.\n{error_text(error)}"
        elif job.state == "cancelled":
            headline = f"{who} was cancelled."
        elif job.state == "interrupted":
            headline = f"{who} was interrupted: the engine stopped while it was running. Submit the command again."
        else:
            headline = (
                f"{who} is {job.state} ({progress_text(job)}). It keeps running in the engine. "
                f"Call job_wait with job_id '{job.id}' to wait for it, job_get to look at it, job_cancel to stop it."
            )
        return ToolResult(content=[_text("\n".join([headline, *lines])), *images, *_json_block(structured)], structured_content=structured)

    def wire_result(self, job: JobRecord) -> dict[str, Any]:
        """The finished job's tool result as a wire ``CallToolResult`` (what ``tasks/get`` inlines)."""
        result = self.job_result(job, self.spec_of(job.command), own=True)
        wire = mcp_types.CallToolResult(content=result.content, structured_content=result.structured_content, is_error=result.is_error, _meta=result.meta)
        return wire.model_dump(by_alias=True, mode="json", exclude_none=True)

    # ----------------------------------------------------------- commands

    async def _guarded(self, what: str, action: Callable[[], Any]) -> Any:
        """Run ``action``; an engine error or an unexpected failure comes back as an error result."""
        try:
            return await action()
        except FeaError as exc:
            return _error_result(exc, with_details=not (isinstance(exc, InputError) and "errors" in exc.details))
        except ValidationError as exc:  # raised inside the engine, after the arguments passed here
            return _error_result(_incident(f"{what} failed on a validation error inside the engine", exc))
        except Exception as exc:  # noqa: BLE001 - a tool call must answer, never take the server down
            return _error_result(_incident(f"{what} failed unexpectedly", exc))

    def _validate(self, spec: CommandSpec, arguments: dict[str, Any]) -> None:
        """Refuse wrong arguments before the engine is asked, with the registry's check.

        Done here as well as in the engine so that nothing is queued for a call that cannot run,
        whichever engine is behind the interface.
        """
        validate_args(spec, arguments)

    async def _submit(self, spec: CommandSpec, arguments: dict[str, Any]) -> JobRecord:
        self._validate(spec, arguments)
        return await _in_thread(self.engine.submit, spec.name, arguments)

    async def run_command(self, spec: CommandSpec, arguments: dict[str, Any]) -> ToolResult:
        """A plain ``tools/call``: run a short command now, or queue a long one and answer at once."""

        async def action() -> ToolResult:
            if spec.long_running:
                return self.job_result(await self._submit(spec, arguments), spec, own=True)
            self._validate(spec, arguments)
            return self.output_result(spec, await _in_thread(self.engine.call, spec.name, arguments))

        return await self._guarded(f"tool {spec.tool_name}", action)

    async def start(self, tool_name: str, arguments: dict[str, Any]) -> JobRecord | ToolResult:
        """Queue a long-running command for the tasks extension: the job, or an error result."""
        spec = self.by_tool[tool_name]
        return await self._guarded(f"tool {tool_name}", lambda: self._submit(spec, arguments))

    # ----------------------------------------------------------- job tools

    async def run_job_tool(self, action: str, model: type[BaseModel], arguments: dict[str, Any]) -> ToolResult:
        async def run() -> ToolResult:
            try:
                args = model.model_validate(arguments)
            except ValidationError as exc:
                raise input_error(exc, model, command=action) from None
            try:
                return await getattr(self, f"_{action}")(args)
            except NotFoundError as exc:
                if exc.hint is None:
                    exc.hint = "job_list shows the jobs the engine knows"
                raise

        return await self._guarded(f"tool {action}", run)

    def _shown(self, job: JobRecord) -> ToolResult:
        return self.job_result(job, self.spec_of(job.command), own=False)

    async def _job_get(self, args: JobGetInput) -> ToolResult:
        return self._shown(await _in_thread(self.engine.get_job, args.job_id, with_events=args.with_events))

    async def _job_list(self, args: JobListInput) -> ToolResult:
        jobs = await _in_thread(self.engine.list_jobs, state=args.state, limit=args.limit)
        rows = [
            JobSummary(
                id=job.id, command=job.command, state=job.state, progress=job.progress, message=job.message,
                error=f"{job.error.get('code', 'error')}: {job.error.get('message', '')}" if job.error else None,
                created=job.created, started=job.started, finished=job.finished,
            )
            for job in jobs
        ]
        structured = _finite(JobList(jobs=rows).model_dump(mode="json"))
        what = f"{len(rows)} job{'s' if len(rows) != 1 else ''}" + (f" in state {args.state}" if args.state else "")
        lines = [f"job_list: {what}, newest first." if rows else f"job_list: no jobs{' in state ' + args.state if args.state else ''}."]
        lines += [f"- {row.id}  {row.command}  {progress_text(job)}" for row, job in zip(rows, jobs, strict=True)]
        return ToolResult(content=[_text("\n".join(lines)), *_json_block(structured)], structured_content=structured)

    async def _job_cancel(self, args: JobIdInput) -> ToolResult:
        before = await _in_thread(self.engine.get_job, args.job_id)
        if before.done:
            result = self._shown(before)
            note = f"Nothing to cancel: job {before.id} had already ended ({before.state})."
        else:
            result = self._shown(await _in_thread(self.engine.cancel, args.job_id))
            note = f"Cancel requested for job {before.id}. The engine stops it at its next check; call job_wait to see it end."
        return ToolResult(content=[_text(note), *result.content], structured_content=result.structured_content)

    async def _job_wait(self, args: JobWaitInput) -> ToolResult:
        job = await _in_thread(self.engine.get_job, args.job_id)
        relay = _ProgressRelay(self.engine, job.id)
        deadline = anyio.current_time() + args.timeout
        while not job.done:
            await relay.pump()
            remaining = deadline - anyio.current_time()
            if remaining <= 0:
                break
            job = await _in_thread(self.engine.wait, job.id, min(remaining, JOB_POLL_SECONDS))
        result = self._shown(job)
        if job.done:
            return result
        note = f"Still {job.state} after waiting {args.timeout:g} s. Call job_wait again to keep waiting."
        return ToolResult(content=[_text(note), *result.content], structured_content=result.structured_content)


# --------------------------------------------------------------------------- tools


class CommandTool(Tool):
    """An MCP tool that runs one registered command through the engine."""

    _bridge: _Bridge = PrivateAttr()
    _spec: CommandSpec = PrivateAttr()

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        """Run the command (or queue it, when it is long-running) and return its tool result."""
        return await self._bridge.run_command(self._spec, arguments)


class JobTool(Tool):
    """One of the always-present job tools (``job_get``, ``job_list``, ``job_cancel``, ``job_wait``)."""

    _bridge: _Bridge = PrivateAttr()
    _input: type[BaseModel] = PrivateAttr()

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        """Do what the job tool is named for and return the job record(s)."""
        return await self._bridge.run_job_tool(self.name, self._input, arguments)


class _UnknownToolIsProtocolError(Middleware):
    """The specification makes an unknown tool a protocol error (-32602); FastMCP answers with an error result."""

    async def on_call_tool(self, context: MiddlewareContext[mcp_types.CallToolRequestParams], call_next: Any) -> Any:
        name = context.message.name
        server = context.fastmcp_context.fastmcp if context.fastmcp_context is not None else None
        if server is not None:
            try:
                tool = await server.get_tool(name)
            except UnknownComponent:
                tool = None
            if tool is None:
                raise MCPError(code=mcp_types.INVALID_PARAMS, message=f"Unknown tool: {name}")
        return await call_next(context)


def _job_model(spec: CommandSpec) -> type[BaseModel]:
    """``JobRecord`` with ``result`` typed as the command's output model (the HTTP interface's shape)."""
    if spec.output_model is None:
        return JobRecord
    return create_model(
        f"{_camel(spec.name)}Job", __base__=JobRecord,
        __doc__=f"A job of '{spec.name}'; `result` holds its output once it succeeded.",
        result=(spec.output_model | None, None),
    )


def _description(spec: CommandSpec) -> str:
    """What a model reads to decide on this tool: summary first, then the detail, then generated notes."""
    parts = [spec.summary.strip()]
    detail = inspect.cleandoc(spec.description or "")
    if detail and detail != parts[0]:
        parts.append(detail)
    notes = [_LONG_RUNNING_NOTE] if spec.long_running else []
    if _returns_picture(spec.output_model):
        notes.append("Returns a picture the client can show; the picture's file path is in the structured output.")
    if not spec.read_only:
        notes.append("Changes the workspace.")
    if spec.gpu:
        notes.append("Runs on the GPU.")
    if notes:
        parts.append(" ".join(notes))
    text = "\n\n".join(part for part in parts if part)
    if len(text) > DESCRIPTION_MAX_CHARS:
        log.warning("the description of tool %s is %d characters; cut to %d", spec.tool_name, len(text), DESCRIPTION_MAX_CHARS)
        text = _clip(text, DESCRIPTION_MAX_CHARS)
    return text


def _command_tool(bridge: _Bridge, spec: CommandSpec) -> CommandTool:
    # As short as the registry can write them (``command_schemas``). The fingerprints of HTTP and the CLI leave titles
    # out and follow references too, so the hashes stay equal.
    input_schema, output_schema = command_schemas(spec, titles=False)
    if input_schema.get("type") != "object":
        raise ValueError("its input model is not a JSON object")
    if spec.long_running:
        bridge.job_models[spec.tool_name] = model = _job_model(spec)
        output_schema = drop_generated_titles(model.model_json_schema(mode="serialization"), model.__name__)
    tool = CommandTool(
        name=spec.tool_name,
        description=_description(spec),
        parameters=input_schema,
        output_schema=output_schema,
        annotations=mcp_types.ToolAnnotations(
            read_only_hint=spec.read_only, destructive_hint=spec.is_destructive, idempotent_hint=spec.idempotent,
            open_world_hint=False,
        ),
        tags=set(spec.tags),
        meta={TOOL_META_KEY: {
            "command": spec.name, "long_running": spec.long_running, "gpu": spec.gpu, "has_output": spec.output_model is not None,
        }},
    )
    tool._bridge, tool._spec = bridge, spec
    return tool


_JOB_TOOLS: tuple[tuple[str, type[BaseModel], type[BaseModel], bool, str], ...] = (
    ("job_get", JobGetInput, JobRecord, True,
     "Look up a job: its state, progress, result or error. Answers at once, without waiting.\n\n"
     "A job is a long-running command the engine runs in the background. `state` is queued, running, succeeded, "
     "failed, cancelled or interrupted. `result` holds the command's output once the job succeeded (its pictures "
     "are shown), `error` holds the code, message and hint when it failed. Use `job_wait` to wait for the end."),
    ("job_list", JobListInput, JobList, True,
     "List the engine's jobs, newest first, optionally only those in one state.\n\n"
     "Each entry has the job's id, command, state and progress, but not its arguments or result: call `job_get` "
     "with an id for those. Use this to find a job whose id you no longer have."),
    ("job_cancel", JobIdInput, JobRecord, False,
     "Ask a queued or running job to stop.\n\n"
     "The engine stops the job at its next cancellation check, and ends its worker if it does not stop by itself. "
     "Returns the job record as it stands; call `job_wait` to see it reach `cancelled`. A job that already ended "
     "is left as it is. What the job had written to the workspace so far is not removed."),
    ("job_wait", JobWaitInput, JobRecord, True,
     "Wait for a job to finish, for a bounded time, and return its record.\n\n"
     f"Blocks until the job ends or `timeout` seconds pass (default {JOB_WAIT_DEFAULT_SECONDS:g}, at most "
     f"{JOB_WAIT_MAX_SECONDS:g}), then answers either way. If `state` is still queued or running, call `job_wait` "
     "again. When the job succeeded, `result` holds the command's output and its pictures are shown. Progress is "
     "sent as progress notifications while waiting."),
)


def _job_tool(bridge: _Bridge, name: str, input_model: type[BaseModel], output_model: type[BaseModel], read_only: bool, description: str) -> JobTool:
    tool = JobTool(
        name=name,
        description=description,
        parameters=drop_generated_titles(input_model.model_json_schema(mode="validation"), input_model.__name__),
        output_schema=drop_generated_titles(output_model.model_json_schema(mode="serialization"), output_model.__name__),
        # The registry's rule for a command that does not say otherwise: destructive unless read-only.
        # That is right for job_cancel, the one job tool that changes anything: a stopped job cannot
        # be resumed. Asking any of the four twice changes nothing further, so all are idempotent.
        annotations=mcp_types.ToolAnnotations(
            read_only_hint=read_only, destructive_hint=not read_only, idempotent_hint=True, open_world_hint=False,
        ),
        tags={"jobs"},
    )
    tool._bridge, tool._input = bridge, input_model
    return tool


# --------------------------------------------------------------------------- public API


def create_mcp(engine: Engine, *, name: str = SERVER_NAME, commands: Iterable[CommandSpec] | None = None) -> FastMCP:
    """Build the MCP server over ``engine``: one tool per registered command, plus the job tools.

    ``commands`` defaults to every command in the registry at the time of the call (load the
    command modules first, with ``fea.engine.registry.load_commands()``). A command whose schema
    cannot be generated, or whose tool name is taken or not a valid tool name, is logged and left
    out; the other commands are still served. Tools are listed in name order, job tools last.
    """
    specs = sorted(REGISTRY.values() if commands is None else commands, key=lambda spec: spec.tool_name)
    bridge = _Bridge(engine)
    job_tool_names = {entry[0] for entry in _JOB_TOOLS}
    server = FastMCP(
        name,
        version=fea.__version__,
        instructions=(
            "Tools of the local FEA engine. Quantities take a number in SI units or text with units, such as "
            "'2 mm' or '200 GPa'. Long-running tools run as jobs: they return a job record, and job_wait, job_get, "
            "job_list and job_cancel follow a job by its id. A failed call starts with a stable error code and "
            "usually carries a hint on what to do next."
        ),
        middleware=[_UnknownToolIsProtocolError()],
        # Keep each schema exactly as pydantic wrote it ($ref and $defs included): FastMCP would
        # otherwise inline the references, and the listed schema would no longer match the registry.
        dereference_schemas=False,
    )
    for spec in specs:
        tool_name = spec.tool_name
        try:
            if not _TOOL_NAME.match(tool_name):
                raise ValueError(f"'{tool_name}' is not a valid MCP tool name (letters, digits, '_', '-', '.', at most 128)")
            if tool_name in bridge.by_tool or tool_name in job_tool_names:
                raise ValueError(f"the tool name '{tool_name}' is already taken")
            tool = _command_tool(bridge, spec)
        except Exception as exc:  # noqa: BLE001 - one broken command must not take the others down
            log.error("command '%s' is not served over MCP: %s", spec.name, exc)
            continue
        if len(f"mcp__{name}__{tool_name}") > CLIENT_TOOL_NAME_MAX:
            log.warning("tool %s: 'mcp__%s__%s' is over %d characters; Claude Code may refuse it", tool_name, name, tool_name, CLIENT_TOOL_NAME_MAX)
        bridge.by_tool[tool_name] = spec
        server.add_tool(tool)
    for entry in _JOB_TOOLS:
        server.add_tool(_job_tool(bridge, *entry))
    server.add_extension(EngineTasks(TaskBackend(
        engine=engine,
        is_long_running=lambda tool_name: tool_name in bridge.job_models,
        start=bridge.start,
        result_of=bridge.wire_result,
    )))
    log.info("MCP server '%s': %d command tools, %d job tools", name, len(bridge.by_tool), len(_JOB_TOOLS))
    return server


def http_app(
    engine: Engine,
    *,
    name: str = SERVER_NAME,
    path: str = MCP_PATH,
    commands: Iterable[CommandSpec] | None = None,
    host_origin_protection: bool | str = True,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
    stateless_http: bool | None = None,
    json_response: bool | None = None,
) -> Any:
    """The streamable-HTTP application of ``create_mcp(engine)``: a Starlette app with one route, ``path``.

    This is FastMCP's ``server.http_app(path=...)`` and nothing more. It returns FastMCP's
    ``StarletteWithLifespan``; the server itself is ``app.state.fastmcp_server``. The app has a
    **lifespan that must run** (it starts the session manager); without it every request fails
    with "Task group is not initialized".

    **This app checks no token.** Served alone, as below, it lets any program of any user that
    can reach the port run every command, change the workspace and read its pictures. Do that
    only for a test, only on 127.0.0.1, and never on a machine other people use. The engine
    never serves it this way: ``fea.interfaces.server`` mounts it behind the token check.

    Serving it alone (no token check)::

        uvicorn.run(http_app(engine), host="127.0.0.1", port=47815)   # MCP at /mcp; uvicorn runs the lifespan

    Mounting it inside the engine's FastAPI app at ``/mcp`` (what ``fea.interfaces.server`` does):
    add it as an exact route, so a POST to ``/mcp`` is answered without a redirect, and enter its
    lifespan inside the parent's lifespan::

        mcp_app = http_app(engine, host_origin_protection=False)       # the parent app guards every route
        app.router.routes.append(Route("/mcp", endpoint=mcp_app, methods=None, include_in_schema=False))

        @asynccontextmanager
        async def lifespan(app):
            async with mcp_app.lifespan(mcp_app):                       # same as mcp_app.router.lifespan_context
                yield

    ``app.mount("/mcp", http_app(engine, path="/"))`` also works but answers ``/mcp`` with a 307
    redirect to ``/mcp/``; give clients the URL with the trailing slash in that case.

    Trust: FastMCP's bearer authentication is not used, and nothing in this app asks for the
    engine token. When it is mounted, the engine's own middleware checks the token on the whole
    app, ``/mcp`` included. ``host_origin_protection`` is FastMCP's Host and
    Origin guard: True (the default here; FastMCP's own default for ``http_app`` is off) accepts
    only loopback ``Host`` names plus ``allowed_hosts``, and browser origins only from
    ``allowed_origins``; it keeps web pages out and is not a substitute for the token. Pass
    False when a parent app already guards every route.
    """
    server = create_mcp(engine, name=name, commands=commands)
    return server.http_app(
        path=path, host_origin_protection=host_origin_protection, allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins, stateless_http=stateless_http, json_response=json_response, auth=None,
    )


def run_stdio(engine: Engine, *, name: str = SERVER_NAME, commands: Iterable[CommandSpec] | None = None) -> int:
    """Start ``engine`` and serve ``create_mcp(engine)`` on standard input and output until the client closes them.

    ``engine`` is an engine of this process: a second one, not a bridge to the engine that ``fea serve`` runs. A
    workspace belongs to one engine at a time, so it needs a workspace of its own and sees none of the other's jobs.
    To reach the running engine a client connects to its ``/mcp`` address (see the module's text).

    For a client that starts the engine as a child process. Nothing but protocol messages may go
    to standard output: no banner is printed and logging stays on standard error. While serving,
    the MCP SDK points file descriptor 1 at standard error and keeps the real pipe for itself, so
    a ``print`` in a command, a C library's banner or a child process cannot corrupt the stream.
    Whatever the caller printed before this function was called is the caller's to keep clean.

    Returns the exit code for the process. An engine that cannot start (another one holds the workspace) is no
    traceback: standard error, which clients keep in their log, says why and what to do. Closing ``engine`` is the
    caller's.
    """
    try:
        start = getattr(engine, "start", None)
        if callable(start):
            start()  # an engine that runs already is left as it is
    except FeaError as exc:
        why = [f"the FEA engine for this MCP connection did not start: {exc.message}"]
        if exc.code == "engine_already_running":
            why.append("An MCP server on standard input and output is an engine of its own, and a workspace belongs to one engine at a time. "
                       "To use the engine that runs, connect to its /mcp address (docs/mcp.json.example).")
        why += [f"hint: {exc.hint}"] if exc.hint else []
        print("\n".join(why), file=sys.stderr, flush=True)
        return exc.exit_code
    with contextlib.redirect_stdout(sys.stderr):  # building the tools must not print either
        server = create_mcp(engine, name=name, commands=commands)
    server.run(transport="stdio", show_banner=False)
    return 0


def _plain_hash(input_schema: Any, output_schema: Any) -> str:
    """SHA-256 of the canonical JSON (sorted keys) of the schemas; used only without the HTTP module."""
    payload = {"input": input_schema, "output": output_schema}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]


async def tool_fingerprint_async(server: FastMCP) -> dict[str, str]:
    """``tool_fingerprint`` for callers that are already inside an event loop."""
    try:
        from fea.interfaces.http import schema_hash
    except ImportError:  # the HTTP interface is not installed: hashes are then not comparable with it
        log.warning("fea.interfaces.http is not importable; tool fingerprints are plain hashes of the listed schemas")
        schema_hash = _plain_hash
    out: dict[str, str] = {}
    for tool in await server.list_tools():
        listed = tool.to_mcp_tool(name=tool.name)
        info = (listed.meta or {}).get(TOOL_META_KEY)
        if not isinstance(info, dict) or "command" not in info:
            continue  # a job tool: not a registered command
        output = listed.output_schema
        if info.get("long_running") and output is not None:
            # The listed schema is the job record; the command's own output schema is its `result`
            # (the same extraction as fea.interfaces.http.output_from_job_schema).
            branches = [s for s in output["properties"]["result"].get("anyOf", []) if s != {"type": "null"}]
            wanted = info.get("has_output") and len(branches) == 1
            output = {**branches[0], "$defs": output.get("$defs") or {}} if wanted else None
        out[info["command"]] = schema_hash(listed.input_schema, output)
    return dict(sorted(out.items()))


def tool_fingerprint(server: FastMCP) -> dict[str, str]:
    """Per command, the hash of its input and output JSON schemas as this server's tool list reports them.

    Computed with ``fea.interfaces.http.schema_hash``, the function behind ``registry_fingerprint()``,
    so equal values mean the MCP tool and the registry (and the HTTP route) have the same schemas.
    Keys are command names (``mesh.generate``); the job tools are not commands and are left out.
    For a long-running command the listed output schema is the job record, and the hash is taken
    of the output model inside its ``result``, as the HTTP interface does for its 202 answer.
    From inside a running event loop use ``tool_fingerprint_async``; this function still works
    there by doing the listing on a helper thread.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(tool_fingerprint_async(server))
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, tool_fingerprint_async(server)).result()
