"""The local HTTP interface. Every command route is generated from the command registry.

Routes (all need ``Authorization: Bearer <token>`` except health):

- ``POST /api/commands/<dotted.name>``: the body is the command's input model. A short command
  runs now and answers 200 with its output model. A long-running command is queued as a job and
  answers 202 with the job record and a ``Location`` header (``Idempotency-Key`` is honoured).
  Without ``?wait=`` the answer is always 202, even if the job already finished. ``?wait=<s>``
  waits up to that long (0 only looks): 200 with the finished job (whatever its end state), else 202.
- ``GET /api/commands`` (names, summaries, flags, schema references and fingerprints),
  ``GET /api/commands/<name>`` (the full input and output JSON schemas).
- ``GET /api/jobs``, ``GET /api/jobs/<id>`` (``?events=true``, ``?wait=<s>``),
  ``POST /api/jobs/<id>/cancel``, ``GET /api/jobs/<id>/events?after=<seq>`` (JSON) and
  ``GET /api/jobs/<id>/stream?after=<seq>`` (server-sent events that end when the job ends).
- ``GET /api/files?path=<path>``: a file inside the engine's workspace, for rendered pictures.
- ``GET /api/health`` (no token, no secrets) and ``GET /openapi.json``.

Errors always have the body ``{"error": {"code", "message", "hint"?, "details"?}}``. A request body
over ``MAX_BODY_BYTES`` is refused with 413 (inside the token check, before anything parses it).

Schema fingerprints (for the cross-interface conformance test): ``registry_fingerprint()``
hashes each command's input and output JSON schemas straight from its pydantic models;
``schema_fingerprint(app)`` hashes them as they appear in ``/openapi.json``. The MCP and CLI
adapters prove they expose the same schemas by feeding their own schemas to ``schema_hash`` and
comparing with ``registry_fingerprint()``.
"""

# No ``from __future__ import annotations`` here: FastAPI reads the annotations of the generated
# endpoints at runtime, and they refer to models chosen per command.

import asyncio
import hashlib
import inspect
import json
import logging
import math
import mimetypes
import os
import re
import stat
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from typing import Annotated, Any, BinaryIO, Literal, Optional

import anyio
from fastapi import Body, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.sse import format_sse_event
from pydantic import BaseModel, Field, ValidationError, create_model
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.cors import CORSMiddleware

import fea
from fea.core.errors import FeaError, InputError, NotFoundError, UnitError
from fea.engine import problems
from fea.engine.api import Engine, JobEvent, JobRecord, JobState
from fea.engine.registry import REGISTRY, CommandSpec, input_schema, truly_required
from fea.interfaces.auth import (
    BearerAuth,
    HiddenToken,
    LocalGuard,
    check_origins,
    check_token_strength,
    loopback_hosts,
    send_error,
)
from fea.interfaces.problems import unit_hint as hint_for_unit

log = logging.getLogger(__name__)

API_VERSION = "1"
COMMAND_PREFIX = "/api/commands"
#: Longest ``?wait=`` a request may ask for, in seconds (Claude Code drops idle HTTP calls after 5 minutes).
MAX_WAIT_SECONDS = 300.0
#: The engine's blocking ``wait`` is called in slices this long, so a closed connection is noticed.
WAIT_SLICE_SECONDS = 1.0
#: How often the event stream asks the engine for new events, in seconds.
SSE_POLL_SECONDS = 0.2
#: A comment line is sent on an idle event stream this often, in seconds, to keep it open.
SSE_KEEPALIVE_SECONDS = 15.0
#: Largest request body the engine reads, in bytes. Commands take JSON and name files by path, so this is generous;
#: without a limit one request can fill the memory of the process that runs the jobs. A suggestion for the owner to review.
MAX_BODY_BYTES = 32 * 1024 * 1024
#: Most jobs ``GET /api/jobs`` returns.
MAX_JOBS_LISTED = 1000
#: File types ``GET /api/files`` serves: pictures, plain reports and result data. Not the SQLite
#: catalog, not solver decks. A suggestion for the owner to review.
SERVED_FILE_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg",
    ".json", ".csv", ".txt", ".log",
    ".vtkhdf", ".hdf", ".h5", ".parquet",
})
#: Security headers on every served file (an SVG must not run script at the engine's origin).
FILE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; sandbox",
    "Cache-Control": "no-store",
}
#: Hex characters kept from the SHA-256 of a command's schemas.
FINGERPRINT_LENGTH = 16
#: Schema keywords that do not change what a schema accepts; dropped before hashing (FastMCP strips titles).
COSMETIC_SCHEMA_KEYWORDS = frozenset({"title"})
#: Keywords that only describe. Next to a ``$ref`` they replace the referenced schema's own; any other keyword adds to it.
_ANNOTATION_KEYWORDS = frozenset({"title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly", "$comment"})

_SCHEMA_KEYWORDS = frozenset({
    "items", "additionalProperties", "not", "if", "then", "else", "contains", "propertyNames",
    "unevaluatedItems", "unevaluatedProperties", "contentSchema", "additionalItems",
})
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_MAP_KEYWORDS = frozenset({"properties", "patternProperties", "dependentSchemas"})


# --------------------------------------------------------------------------- response models


class ErrorInfo(BaseModel):
    code: str = Field(description="stable error code, e.g. 'unit_error', 'not_found'")
    message: str
    hint: str | None = None
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """The body of every error response."""

    error: ErrorInfo


class CommandInfo(BaseModel):
    name: str
    tool_name: str
    summary: str
    long_running: bool
    read_only: bool
    gpu: bool
    tags: list[str]
    path: str
    input_schema_ref: str | None = Field(description="the input model in /openapi.json components")
    output_schema_ref: str | None = Field(description="the output model in /openapi.json components")
    fingerprint: str = Field(description="hash of the input and output schemas; equal across HTTP, MCP and CLI")


class CommandDetail(CommandInfo):
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "fea-engine"
    version: str
    api: str
    pid: int
    uptime_s: float
    engine: str
    commands: int
    mcp: bool


class AccessDenied(InputError):
    """The request names something outside what this interface may serve (for example a file outside the workspace)."""

    code = "access_denied"
    http_status = 403


# --------------------------------------------------------------------------- JSON helpers


def _finite(value: Any) -> Any:
    """Replace NaN and infinities with None so the body is valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _json_bytes(content: Any) -> bytes:
    """JSON that never fails on NaN, half a surrogate pair (Windows file names may hold one) or a stray non-JSON value (``str``)."""
    try:
        return json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=str).encode("utf-8")
    except ValueError:  # a number JSON has no word for, or text that UTF-8 cannot hold: escaped, it can be sent
        return json.dumps(_finite(content), ensure_ascii=True, allow_nan=False, separators=(",", ":"), default=str).encode("ascii")


class EngineJSONResponse(JSONResponse):
    """A JSON answer rendered with ``_json_bytes``."""

    def render(self, content: Any) -> bytes:
        return _json_bytes(content)


def to_json(value: Any) -> Any:
    """A command output or engine record as JSON-safe data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [to_json(v) for v in value]
    return value


def error_body(exc: FeaError) -> dict[str, Any]:
    return {"error": exc.to_dict()}


def _error_response(exc: FeaError, headers: Mapping[str, str] | None = None) -> EngineJSONResponse:
    return EngineJSONResponse(error_body(exc), status_code=exc.http_status, headers=dict(headers or {}))


# --------------------------------------------------------------------------- validation errors


def _field_path(loc: Iterable[Any]) -> str:
    """``("loads", 2, "magnitude")`` -> ``loads[2].magnitude``; pydantic's union-member tags are left out."""
    out = ""
    for part in loc:
        if isinstance(part, str) and ("[" in part or "(" in part):
            continue
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += ("." if out else "") + str(part)
    return out


def validation_error(errors: list[dict[str, Any]], *, model: type[BaseModel] | None = None, strip_prefix: str | None = None) -> InputError:
    """Turn pydantic error dicts into one ``InputError`` (``UnitError`` when a quantity failed to parse)."""
    items: list[dict[str, Any]] = []
    unit_hint = None
    for err in errors:
        loc = list(err.get("loc", ()))
        field_loc = loc[1:] if strip_prefix and loc[:1] == [strip_prefix] else loc
        message = problems.explain(model, field_loc, str(err.get("type", "")), str(err.get("msg", "invalid value")).removeprefix("Value error, "))
        item: dict[str, Any] = {"field": _field_path(field_loc), "loc": loc, "message": message, "type": err.get("type", "")}
        if "input" in err and isinstance(err["input"], (str, int, float, bool, type(None))):
            item["input"] = err["input"]
        items.append(item)
        cause = (err.get("ctx") or {}).get("error")
        if unit_hint is None and isinstance(cause, UnitError):
            unit_hint = hint_for_unit(model, field_loc, message, f"'{item['field']}'" if item["field"] else "the value")
    first = items[0] if items else {"field": "", "message": "invalid input"}
    summary = f"{first['field']}: {first['message']}" if first["field"] else first["message"]
    if len(items) > 1:
        summary += f" (and {len(items) - 1} more)"
    details = {"errors": items}
    if unit_hint is not None:
        return UnitError(summary, hint=unit_hint, details=details)
    return InputError(summary, hint="check the field named in each error against GET /api/commands/<name>", details=details)


# --------------------------------------------------------------------------- schema fingerprints


def _ref_name(ref: str) -> str:
    return ref.rsplit("/", 1)[-1]


def _ref_title(ref: Any, defs: Mapping[str, Any]) -> Any:
    if not isinstance(ref, str):
        return ref
    target = defs.get(_ref_name(ref))
    return target.get("title", _ref_name(ref)) if isinstance(target, dict) else _ref_name(ref)


def _number(value: Any) -> Any:
    """JSON Schema compares numbers by value: 30.0 and 30 are the same (FastAPI writes bounds as floats)."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_number(v) for v in value]
    if isinstance(value, dict):
        return {k: _number(v) for k, v in value.items()}
    return value


def _canon(node: Any, defs: Mapping[str, Any], stack: tuple[str, ...]) -> Any:
    if isinstance(node, list):
        return [_canon(item, defs, stack) for item in node]
    if not isinstance(node, dict):
        return _number(node)
    ref = node.get("$ref")
    if isinstance(ref, str) and _ref_name(ref) in defs:
        name = _ref_name(ref)
        target = defs[name]
        if name in stack:
            return {"$recursiveRef": target.get("title", name) if isinstance(target, dict) else name}
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        both = {k for k, v in siblings.items() if k not in _ANNOTATION_KEYWORDS and k in target and target[k] != v}
        merged = _canon({**target, **{k: v for k, v in siblings.items() if k not in both}}, defs, (*stack, name))
        if both:  # the two constrain the same keyword differently: both hold
            merged["allOf"] = [*merged.get("allOf", []), _canon({k: siblings[k] for k in both}, defs, stack)]
        return merged
    out: dict[str, Any] = {}
    if "const" in node and node["const"] is None:  # "exactly null", which FastAPI's exclude_none would lose
        out["type"] = "null"
    for key, value in node.items():
        if key in ("$defs", "definitions") or key in COSMETIC_SCHEMA_KEYWORDS:
            continue
        if value is None:  # FastAPI writes OpenAPI with exclude_none, so "default": null never reaches it
            continue
        if key == "description" and isinstance(value, str):
            value = value.split("\f")[0]  # FastAPI cuts descriptions at a form feed
            out[key] = value
            continue
        if key == "discriminator" and isinstance(value, dict) and isinstance(value.get("mapping"), dict):
            # mapping values are references written per document style; compare the schemas' titles instead
            mapping = {tag: _ref_title(ref, defs) for tag, ref in value["mapping"].items()}
            out[key] = {**value, "mapping": mapping}
        elif key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            out[key] = {k: _canon(v, defs, stack) for k, v in value.items()}
        elif key in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
            out[key] = [_canon(v, defs, stack) for v in value]
        elif key in _SCHEMA_KEYWORDS and isinstance(value, dict):
            out[key] = _canon(value, defs, stack)
        else:
            out[key] = _number(value)  # a literal: default, enum, const, examples, required, bounds, ...
    return out


def canonical_schema(schema: Mapping[str, Any] | None, defs: Mapping[str, Any] | None = None) -> Any:
    """A JSON schema with every ``$ref`` inlined and titles dropped, so equal schemas compare equal.

    ``$ref`` of the forms ``#/$defs/X``, ``#/definitions/X`` and ``#/components/schemas/X`` are
    looked up by their last segment in ``defs`` plus the schema's own ``$defs``. A recursive
    reference becomes ``{"$recursiveRef": <title>}``. Two FastAPI habits are applied to every
    schema so all three interfaces compare alike: keywords whose value is null are dropped
    (``"default": null``; ``"const": null`` is written as the null type), and descriptions end at a form feed.
    """
    if schema is None:
        return None
    lookup = dict(defs or {})
    lookup.update(schema.get("$defs") or {})
    lookup.update(schema.get("definitions") or {})
    return _canon(dict(schema), lookup, ())


def schema_hash(input_schema: Mapping[str, Any] | None, output_schema: Mapping[str, Any] | None, defs: Mapping[str, Any] | None = None) -> str:
    """The fingerprint of one command: a short SHA-256 of its canonical input and output schemas.

    Pass the JSON schema of the input object itself (not wrapped in another object) and of the
    output object, or None when the command has no output model. ``defs`` resolves references
    that point outside the schema (for OpenAPI, ``components.schemas``).
    """
    payload = {"input": canonical_schema(input_schema, defs), "output": canonical_schema(output_schema, defs)}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]


def model_schemas(spec: CommandSpec) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The input schema (validation mode, ``required`` as the command uses it) and output schema (serialization mode)
    of a command."""
    out = spec.output_model.model_json_schema(mode="serialization") if spec.output_model is not None else None
    return input_schema(spec.input_model), out


def registry_fingerprint(names: Iterable[str] | None = None) -> dict[str, str]:
    """Fingerprint of every registered command (or of ``names``), computed from the pydantic models.

    For the MCP and CLI adapters: compute ``schema_hash(tool_input_schema, tool_output_schema)``
    for each exposed command and compare with this dictionary; equal hashes mean equal schemas.
    For a long-running command whose interface returns a job record, pass
    ``output_from_job_schema(job_schema)`` as the output schema (and None when it has no output model).
    """
    wanted = sorted(REGISTRY) if names is None else sorted(names)
    return {name: schema_hash(*model_schemas(REGISTRY[name])) for name in wanted}


def output_from_job_schema(job_schema: Mapping[str, Any], defs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The command's output schema inside a typed job-record schema (``result: <Output> | null``).

    Returns a self-contained schema (it carries the references it needs in ``$defs``).
    """
    lookup = {**(defs or {}), **(job_schema.get("$defs") or {})}
    job: Any = job_schema
    while isinstance(job, Mapping) and "$ref" in job and _ref_name(job["$ref"]) in lookup:
        job = lookup[_ref_name(job["$ref"])]
    result = job["properties"]["result"]
    branches = [s for s in result.get("anyOf", [result]) if s != {"type": "null"}]
    if len(branches) != 1:
        raise ValueError("the job schema's 'result' is not '<output> | null'")
    return {**branches[0], "$defs": lookup}


def _openapi_command_schemas(op: Mapping[str, Any], components: Mapping[str, Any]) -> tuple[Any, Any]:
    meta = op["x-fea-command"]
    input_schema = op["requestBody"]["content"]["application/json"]["schema"]
    if not meta["has_output"]:
        return input_schema, None
    if not meta["long_running"]:
        return input_schema, op["responses"]["200"]["content"]["application/json"]["schema"]
    return input_schema, output_from_job_schema(op["responses"]["202"]["content"]["application/json"]["schema"], components)


def _publish_true_required(app: FastAPI, specs: Mapping[str, CommandSpec]) -> None:
    """Make ``/openapi.json`` list under ``required`` only what a command cannot do without, as ``model_schemas`` does.

    FastAPI writes each input model as pydantic gives it, and a model may list a field it does not need
    (``fea.engine.registry.input_schema`` says why).
    """
    build = app.openapi

    def openapi() -> dict[str, Any]:
        fresh = app.openapi_schema is None
        doc = build()
        if fresh:
            components = doc.get("components", {}).get("schemas", {})
            for operations in doc.get("paths", {}).values():
                for op in operations.values():
                    if not isinstance(op, dict) or "x-fea-command" not in op:
                        continue
                    node = op["requestBody"]["content"]["application/json"]["schema"]
                    node = components.get(_ref_name(node.get("$ref", "")), node)
                    if "required" in node:
                        node["required"] = truly_required(specs[op["x-fea-command"]["name"]].input_model, node["required"])
                        if not node["required"]:
                            del node["required"]
        return doc

    app.openapi = openapi  # type: ignore[method-assign]


def schema_fingerprint(app: FastAPI) -> dict[str, str]:
    """Fingerprint of every command route, computed from the schemas in the app's OpenAPI document."""
    doc = app.openapi()
    components = doc.get("components", {}).get("schemas", {})
    out: dict[str, str] = {}
    for operations in doc.get("paths", {}).values():
        for op in operations.values():
            if isinstance(op, dict) and "x-fea-command" in op:
                out[op["x-fea-command"]["name"]] = schema_hash(*_openapi_command_schemas(op, components), defs=components)
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- files


def resolve_workspace_file(root: str | Path, raw: str, *, suffixes: Iterable[str] | None = SERVED_FILE_SUFFIXES) -> Path:
    """Resolve ``raw`` (relative to the workspace, or absolute) to a file inside the workspace, or refuse.

    Refused: ``..`` anywhere, drive-relative and device paths, alternate data streams, reserved
    device names, links that lead outside, and (by default) file types not in ``SERVED_FILE_SUFFIXES``.
    """
    if not raw or "\x00" in raw:
        raise InputError("a file path is required", hint="pass ?path=<path inside the workspace>")
    pure = PureWindowsPath(raw) if os.name == "nt" else Path(raw)
    if any(part == ".." for part in pure.parts):
        raise AccessDenied("paths with '..' are refused", hint="give the path inside the workspace without '..'")
    if os.name == "nt":
        if pure.drive and not pure.is_absolute():
            raise AccessDenied("drive-relative paths are refused", hint="give an absolute path or one relative to the workspace")
        if pure.drive.startswith(("\\\\", "//")) or raw.startswith(("\\\\", "//")):
            raise AccessDenied("network and device paths are refused")
        if any(":" in part for part in pure.parts[1 if pure.drive else 0:]):
            raise AccessDenied("alternate data streams are refused")
        if any(os.path.isreserved(part) for part in pure.parts[1 if pure.drive else 0:]):
            raise AccessDenied("reserved device names are refused")
    root_path = Path(root).resolve(strict=True)
    candidate = Path(raw) if pure.is_absolute() else root_path / Path(raw)
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        if not candidate.absolute().is_relative_to(root_path):
            raise AccessDenied("the path is outside the engine's workspace") from None
        raise NotFoundError(f"no file at '{raw}' in the workspace") from None
    except OSError as exc:
        raise AccessDenied(f"the path cannot be served ({exc.strerror or 'invalid path'})") from None
    if not resolved.is_relative_to(root_path):
        raise AccessDenied("the path is outside the engine's workspace", hint="only files inside the workspace are served")
    if not resolved.is_file():
        raise NotFoundError(f"'{raw}' is not a file")
    if suffixes is not None and resolved.suffix.lower() not in suffixes:
        raise AccessDenied(f"files of type '{resolved.suffix or '(none)'}' are not served", hint=f"served types: {', '.join(sorted(suffixes))}")
    return resolved


def _plain_path(text: str) -> Path:
    """A final path from Windows without its ``\\\\?\\`` prefix."""
    if text.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + text[8:])
    return Path(text.removeprefix("\\\\?\\"))


def _path_of_open_file(file: BinaryIO, opened_as: Path) -> Path:
    """Where an open file really is, asked of the system through its handle (not looked up by name again)."""
    if os.name == "nt":
        import msvcrt

        import win32file

        return _plain_path(win32file.GetFinalPathNameByHandle(msvcrt.get_osfhandle(file.fileno()), 0))
    link = f"/proc/self/fd/{file.fileno()}"
    return Path(os.readlink(link) if os.path.exists(link) else os.path.realpath(opened_as))


def open_workspace_file(root: str | Path, raw: str, *, suffixes: Iterable[str] | None = SERVED_FILE_SUFFIXES) -> tuple[BinaryIO, Path]:
    """Open the file ``raw`` names for reading, or refuse as ``resolve_workspace_file`` does; the caller closes it.

    The checks on the path are repeated on the open file: a folder replaced by a link between the check
    and the opening would otherwise lead outside. What is read later is this handle, whatever the path becomes.
    """
    resolved = resolve_workspace_file(root, raw, suffixes=suffixes)
    try:
        file = open(resolved, "rb", buffering=0)  # noqa: SIM115 - handed to the caller
    except FileNotFoundError:
        raise NotFoundError(f"no file at '{raw}' in the workspace") from None
    except OSError as exc:
        raise AccessDenied(f"the file cannot be opened ({exc.strerror or 'refused'})") from None
    try:
        inside = _plain_path(str(Path(root).resolve(strict=True))).parts
        final = _path_of_open_file(file, resolved)
        # Both come from the system with the case they have on disk, so compare them exactly.
        if final.parts[: len(inside)] != inside or (suffixes is not None and final.suffix.lower() not in suffixes):
            raise AccessDenied("the path is outside the engine's workspace", hint="only files inside the workspace are served")
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise NotFoundError(f"'{raw}' is not a file")
    except BaseException:
        file.close()
        raise
    return file, final


class WorkspaceFileResponse(FileResponse):
    """A ``FileResponse`` (ranges included) that sends an already checked open file instead of opening the path again."""

    def __init__(self, file: BinaryIO, path: Path, **kwargs: Any):
        super().__init__(path, **kwargs)
        self._file = file

    @asynccontextmanager
    async def _open_file(self):
        file = anyio.wrap_file(self._file)
        try:
            yield file, os.fstat(self._file.fileno())
        finally:
            with anyio.CancelScope(shield=True):  # close it even when the client hung up
                await file.aclose()


# --------------------------------------------------------------------------- app


def _camel(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[._\-]", name) if part)


def _job_model(spec: CommandSpec, taken: set[str]) -> type[BaseModel]:
    """``JobRecord`` with ``result`` typed as the command's output model (documentation only)."""
    if spec.output_model is None:
        return JobRecord
    name = f"{_camel(spec.name)}Job"
    while name in taken:
        name += "_"
    taken.add(name)
    return create_model(
        name, __base__=JobRecord, __doc__=f"A job of '{spec.name}'; `result` holds its output once it succeeded.",
        result=(Optional[spec.output_model], None),  # noqa: UP045 - create_model needs a runtime type
    )


#: The limits a job can be given when it is submitted: the keyword of ``Engine.submit`` -> the query parameter. The names
#: differ because a command may have a ``memory_limit_gb`` of its own (``mesh.generate``: that of the mesher).
JOB_LIMIT_QUERIES = {"time_limit_s": "job_time_limit_s", "memory_limit_gb": "job_memory_limit_gb"}


def _body_parameter(model: type[BaseModel]) -> inspect.Parameter:
    required = any(field.is_required() for field in model.model_fields.values())
    return inspect.Parameter(
        "body", inspect.Parameter.KEYWORD_ONLY, annotation=Annotated[model, Body()],
        default=inspect.Parameter.empty if required else None,
    )


async def _raw_args(request: Request) -> dict[str, Any]:
    """The JSON body as sent (FastAPI has already validated it); the engine validates it again."""
    raw = await request.body()
    if not raw.strip():
        return {}
    data = await request.json()
    if not isinstance(data, dict):
        raise InputError("the request body must be a JSON object")
    return data


async def _wait_for(engine: Engine, request: Request, job: JobRecord, seconds: float) -> JobRecord:
    deadline = time.monotonic() + min(max(seconds, 0.0), MAX_WAIT_SECONDS)
    while not job.done:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or await request.is_disconnected():
            break
        job = await run_in_threadpool(engine.wait, job.id, min(remaining, WAIT_SLICE_SECONDS))
    return job


def _job_response(job: JobRecord, *, waited: bool) -> EngineJSONResponse:
    """202, or 200 only when the caller asked to wait and the job finished; never dependent on a race."""
    status = 200 if waited and job.done else 202
    return EngineJSONResponse(to_json(job), status_code=status, headers={"Location": f"/api/jobs/{job.id}"})


def _error_responses(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: {"model": ErrorResponse} for code in codes}


def _add_command_route(app: FastAPI, engine: Engine, spec: CommandSpec, taken: set[str]) -> None:
    path = f"{COMMAND_PREFIX}/{spec.name}"
    meta = {"name": spec.name, "long_running": spec.long_running, "read_only": spec.read_only, "gpu": spec.gpu,
            "tags": list(spec.tags), "has_output": spec.output_model is not None}
    common = dict(
        methods=["POST"], summary=spec.summary, description=spec.description or spec.summary,
        operation_id=spec.tool_name, tags=[spec.name.split(".")[0]], openapi_extra={"x-fea-command": meta},
        response_class=EngineJSONResponse, dependencies=[Depends(_command_tagging(spec))],
    )
    name = spec.name

    if spec.long_running:
        job_model = _job_model(spec, taken)

        async def endpoint(request: Request, **params: Any) -> Any:
            args = await _raw_args(request)
            limits = {key: params[query] for key, query in JOB_LIMIT_QUERIES.items() if params.get(query) is not None}
            job = await run_in_threadpool(lambda: engine.submit(name, args, idempotency_key=params.get("idempotency_key"), **limits))
            waited = params.get("wait") is not None
            if waited:
                job = await _wait_for(engine, request, job, params["wait"])
            return _job_response(job, waited=waited)

        params = [
            inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Request),
            _body_parameter(spec.input_model),
            inspect.Parameter("wait", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Annotated[
                float | None, Query(ge=0, le=MAX_WAIT_SECONDS, description="seconds to wait for the job to finish (200 if it did)")]),
            inspect.Parameter("idempotency_key", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Annotated[
                str | None, Header(alias="Idempotency-Key", description="the same key returns the same job")]),
            inspect.Parameter("job_time_limit_s", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Annotated[
                float | None, Query(ge=0, description="stop the job when it has run this many seconds; 0: no limit, whatever the machine's setting")]),
            inspect.Parameter("job_memory_limit_gb", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Annotated[
                float | None, Query(ge=0, description="stop the job when all its processes together need more GB; 0: no limit, whatever the machine's setting")]),
        ]
        endpoint.__signature__ = inspect.Signature(params)
        app.add_api_route(
            path, endpoint, status_code=202, response_model=job_model,
            responses={200: {"model": job_model, "description": "the job finished within ?wait"},
                       **_error_responses(401, 404, 422, 500)},
            **common,
        )
    else:

        async def endpoint(request: Request, **params: Any) -> Any:
            if given := [query for query in JOB_LIMIT_QUERIES.values() if query in request.query_params]:
                raise InputError(f"'{name}' does not run as a job, so {' and '.join(given)} cannot limit it", code="not_a_job", hint="leave it out")
            args = await _raw_args(request)
            out = await run_in_threadpool(engine.call, name, args)
            return EngineJSONResponse(to_json(out))

        params = [
            inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Request),
            _body_parameter(spec.input_model),
        ]
        endpoint.__signature__ = inspect.Signature(params)
        app.add_api_route(
            path, endpoint, status_code=200, response_model=spec.output_model,
            responses=_error_responses(401, 404, 422, 500), **common,
        )


def _install_error_handlers(app: FastAPI) -> None:
    async def fea_error(request: Request, exc: FeaError):
        return _error_response(exc)

    async def request_validation(request: Request, exc: RequestValidationError):
        spec = getattr(request.state, "fea_command", None)
        model = spec.input_model if spec is not None else None
        return _error_response(validation_error(list(exc.errors()), model=model, strip_prefix="body"))

    async def pydantic_validation(request: Request, exc: ValidationError):
        """A fault inside the engine: the arguments themselves have passed ``request_validation`` before a command runs."""
        return await unexpected(request, exc)

    async def http_error(request: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        message = "no such route" if exc.status_code == 404 else str(exc.detail)
        err = FeaError(message, code=code, hint="GET /openapi.json lists the routes" if exc.status_code == 404 else None)
        err.http_status = exc.status_code
        return _error_response(err, headers=getattr(exc, "headers", None))

    async def unexpected(request: Request, exc: Exception):
        incident = os.urandom(4).hex()
        log.error("internal error %s on %s %s", incident, request.method, request.url.path, exc_info=exc)
        err = FeaError(f"internal error (incident {incident}); the engine log has the details", code="internal_error")
        return _error_response(err)

    app.add_exception_handler(FeaError, fea_error)
    app.add_exception_handler(RequestValidationError, request_validation)
    app.add_exception_handler(ValidationError, pydantic_validation)
    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(Exception, unexpected)
    app.state.unexpected_error_handler = unexpected


class _ErrorBoundary:
    """ASGI middleware inside the auth layers: an unexpected exception becomes a short 500, never a stack trace."""

    def __init__(self, app, handler: Callable):
        self.app = app
        self.handler = handler

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception as exc:
            if started:
                log.error("internal error after the response started on %s", scope.get("path"), exc_info=exc)
                raise
            response = await self.handler(Request(scope, receive), exc)
            await response(scope, receive, send)


class _BodyLimit:
    """ASGI middleware inside the token check: a request body over ``max_bytes`` is refused with 413 before it is held in memory."""

    def __init__(self, app, *, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def _refuse(self, send) -> None:
        await send_error(send, 413, "request_too_large", f"the request body is over the engine's limit of {self.max_bytes} bytes",
                         "name large files by their path instead of sending their content")

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = next((v for k, v in scope["headers"] if k == b"content-length"), b"0")
        if len(declared) > 18 or (declared.isdigit() and int(declared) > self.max_bytes):
            await self._refuse(send)
            return
        received, too_large, started = 0, False, False

        async def counted_receive():
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    too_large = True
                    raise StarletteHTTPException(413)  # ends the reading; the answer is written below
            return message

        async def held_send(message):
            nonlocal started
            if too_large and not started:
                return  # what the app makes of the interrupted body
            started = True
            await send(message)

        try:
            await self.app(scope, counted_receive, held_send)
        except Exception:
            if not too_large or started:
                raise
        if too_large and not started:
            await self._refuse(send)


def _command_tagging(spec: CommandSpec) -> Callable:
    """A dependency that records the command on the request so validation errors can name units."""

    def tag(request: Request) -> None:
        request.state.fea_command = spec

    return tag


def create_app(
    engine: Engine,
    *,
    token: str,
    allowed_hosts: Iterable[str] | None = None,
    allowed_origins: Iterable[str] | None = None,
) -> FastAPI:
    """Build the HTTP app over ``engine``: one route per registered command plus jobs, files and health.

    ``allowed_hosts`` lists ``Host`` header values ("name" or "name:port"); the default is the
    loopback names on any port (the server passes the exact port). ``allowed_origins`` lists the
    browser origins that may call the engine (default: none). The registry is read once, here.
    """
    check_token_strength(token)
    origins = check_origins(allowed_origins)
    hosts = tuple(allowed_hosts) if allowed_hosts is not None else loopback_hosts(None)
    started = time.monotonic()

    app = FastAPI(
        title="FEA engine", version=fea.__version__, docs_url=None, redoc_url=None, openapi_url="/openapi.json",
        default_response_class=EngineJSONResponse,
        description="Local engine API. Every command is generated from the engine's command registry.",
    )
    app.state.engine = engine
    app.state.mcp_mounted = False
    _install_error_handlers(app)

    # --- commands, generated from the registry
    taken: set[str] = set()
    specs: dict[str, CommandSpec] = {}
    skipped: dict[str, str] = {}
    for name in sorted(REGISTRY):
        spec = REGISTRY[name]
        try:
            spec.input_model.model_json_schema(mode="validation")
            if spec.output_model is not None:
                spec.output_model.model_json_schema(mode="serialization")
        except Exception as exc:  # noqa: BLE001 - one broken command must not take the others down
            log.error("command '%s' is not served over HTTP: its schema cannot be generated (%s)", name, exc)
            skipped[name] = f"{type(exc).__name__}: {exc}"
            continue
        _add_command_route(app, engine, spec, taken)
        specs[name] = spec
    app.state.commands = specs
    app.state.skipped_commands = skipped
    _publish_true_required(app, specs)

    async def unknown_command(name: str):
        raise NotFoundError(f"unknown command '{name}'", hint="GET /api/commands lists the commands")

    app.add_api_route(f"{COMMAND_PREFIX}/{{name:path}}", unknown_command, methods=["POST"], include_in_schema=False)

    _info_cache: dict[str, CommandInfo] = {}

    def command_info(name: str) -> CommandInfo:
        if not _info_cache:
            doc = app.openapi()
            fingerprints = schema_fingerprint(app)
            for operations in doc.get("paths", {}).values():
                op = operations.get("post", {})
                meta = op.get("x-fea-command")
                if not meta:
                    continue
                spec = specs[meta["name"]]
                in_ref = op["requestBody"]["content"]["application/json"]["schema"].get("$ref")
                out_schema = _openapi_command_schemas(op, doc.get("components", {}).get("schemas", {}))[1]
                _info_cache[spec.name] = CommandInfo(
                    name=spec.name, tool_name=spec.tool_name, summary=spec.summary, long_running=spec.long_running,
                    read_only=spec.read_only, gpu=spec.gpu, tags=list(spec.tags), path=f"{COMMAND_PREFIX}/{spec.name}",
                    input_schema_ref=in_ref, output_schema_ref=(out_schema or {}).get("$ref"),
                    fingerprint=fingerprints[spec.name],
                )
        if name not in _info_cache:
            raise NotFoundError(f"unknown command '{name}'", hint="GET /api/commands lists the commands")
        return _info_cache[name]

    @app.get("/api/commands", response_model=list[CommandInfo], tags=["engine"], summary="List the commands")
    async def list_commands():
        return [command_info(name).model_dump(mode="json") for name in specs]

    @app.get("/api/commands/{name}", response_model=CommandDetail, tags=["engine"], summary="One command with its full schemas",
             responses=_error_responses(404))
    async def get_command_detail(name: str):
        info = command_info(name)
        spec = specs[name]
        input_schema, output_schema = model_schemas(spec)
        return CommandDetail(**info.model_dump(), description=spec.description, input_schema=input_schema,
                             output_schema=output_schema).model_dump(mode="json")

    # --- jobs
    @app.get("/api/jobs", response_model=list[JobRecord], tags=["jobs"], summary="List jobs, newest first")
    async def list_jobs(state: JobState | None = None, limit: Annotated[int, Query(ge=1, le=MAX_JOBS_LISTED)] = 50):
        jobs = await run_in_threadpool(lambda: engine.list_jobs(state=state, limit=limit))
        return EngineJSONResponse(to_json(list(jobs)))

    @app.get("/api/jobs/{job_id}", response_model=JobRecord, tags=["jobs"], summary="One job",
             responses=_error_responses(404))
    async def get_job(request: Request, job_id: str, events: bool = False,
                      wait: Annotated[float | None, Query(ge=0, le=MAX_WAIT_SECONDS)] = None):
        job = await run_in_threadpool(lambda: engine.get_job(job_id, with_events=events))
        if wait:
            job = await _wait_for(engine, request, job, wait)
            if events:
                job = await run_in_threadpool(lambda: engine.get_job(job_id, with_events=True))
        return EngineJSONResponse(to_json(job))

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobRecord, tags=["jobs"], summary="Ask a job to stop",
              responses=_error_responses(404))
    async def cancel_job(job_id: str):
        return EngineJSONResponse(to_json(await run_in_threadpool(engine.cancel, job_id)))

    @app.get("/api/jobs/{job_id}/events", response_model=list[JobEvent], tags=["jobs"],
             summary="Events with seq > after", responses=_error_responses(404))
    async def job_events(job_id: str, after: Annotated[int, Query(ge=0)] = 0):
        return EngineJSONResponse(to_json(list(await run_in_threadpool(engine.events, job_id, after))))

    @app.get("/api/jobs/{job_id}/stream", tags=["jobs"], response_class=StreamingResponse,
             summary="Server-sent events of a job; the stream ends when the job ends",
             responses={200: {"content": {"text/event-stream": {}}}, **_error_responses(404)})
    async def job_stream(request: Request, job_id: str, after: Annotated[int, Query(ge=0)] = 0,
                         last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None):
        await run_in_threadpool(engine.get_job, job_id)  # 404 before the stream starts
        start = int(last_event_id) if last_event_id and re.fullmatch(r"[0-9]{1,18}", last_event_id) else after
        return StreamingResponse(_event_stream(engine, job_id, start), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # --- files
    @app.get("/api/files", tags=["files"], summary="A file inside the workspace (rendered pictures, reports)",
             response_class=FileResponse, responses=_error_responses(403, 404, 422))
    async def get_file(path: Annotated[str, Query(description="relative to the workspace, or absolute inside it")]):
        file, final = await run_in_threadpool(open_workspace_file, engine.workspace.root, path)
        media_type = mimetypes.guess_type(final.name)[0] or "application/octet-stream"
        return WorkspaceFileResponse(file, final, media_type=media_type, headers=FILE_HEADERS, filename=final.name,
                                     content_disposition_type="inline")

    # --- health
    @app.get("/api/health", response_model=Health, tags=["engine"], summary="Liveness, no token needed")
    async def health(request: Request):
        return Health(version=fea.__version__, api=API_VERSION, pid=os.getpid(), uptime_s=round(time.monotonic() - started, 3),
                      engine=type(engine).__name__, commands=len(specs), mcp=bool(request.app.state.mcp_mounted)).model_dump()

    # --- middleware: listed innermost first; the last added runs first
    app.add_middleware(_ErrorBoundary, handler=app.state.unexpected_error_handler)
    app.add_middleware(_BodyLimit, max_bytes=MAX_BODY_BYTES)
    app.add_middleware(BearerAuth, token=HiddenToken(token))
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=list(origins), allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["authorization", "content-type", "idempotency-key", "last-event-id", "mcp-session-id",
                           "mcp-protocol-version"],
            expose_headers=["location", "mcp-session-id"], allow_credentials=False, max_age=600,
        )
    app.add_middleware(LocalGuard, allowed_hosts=hosts, allowed_origins=origins)
    return app


async def _event_stream(engine: Engine, job_id: str, after: int):
    """Yield a job's events as server-sent events until the job reaches a terminal state."""
    seq = after
    last_sent = time.monotonic()  # by the clock: the engine's own answering time counts as silence too
    while True:
        events = await run_in_threadpool(engine.events, job_id, seq)
        for event in events:
            seq = max(seq, event.seq)
            yield format_sse_event(data_str=_json_bytes(event.model_dump(mode="json")).decode(), event=event.kind, id=str(event.seq))
        if events:
            last_sent = time.monotonic()
        job = await run_in_threadpool(engine.get_job, job_id)
        if job.done:
            for event in await run_in_threadpool(engine.events, job_id, seq):  # events written while finishing
                seq = max(seq, event.seq)
                yield format_sse_event(data_str=_json_bytes(event.model_dump(mode="json")).decode(), event=event.kind, id=str(event.seq))
            yield format_sse_event(data_str=_json_bytes(job.model_dump(mode="json")).decode(), event="end", id=str(seq))
            return
        await asyncio.sleep(SSE_POLL_SECONDS)
        if time.monotonic() - last_sent >= SSE_KEEPALIVE_SECONDS:
            last_sent = time.monotonic()
            yield b": keep-alive\n\n"
