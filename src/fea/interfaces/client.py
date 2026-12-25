"""The ``Engine`` seam over HTTP: a thin client for a running engine on the local port.

The CLI uses it by default (``fea ...`` without ``--local``). It speaks the routes of
``fea.interfaces.http``::

    POST /api/commands/<dotted.name>   body = the input model as JSON; 200 + output for a short command,
                                       202 + job record for a long-running one (200 only with ?wait=<s>
                                       when the job finished in that time)
    GET  /api/jobs                     ?state=&limit=
    GET  /api/jobs/{id}                ?events=true  ?wait=<s> (the server waits up to s seconds)
    POST /api/jobs/{id}/cancel
    GET  /api/jobs/{id}/events         ?after=<seq>
    POST /api/engine/shutdown          202, then the engine stops; GET /api/health names its process

with a bearer token, and turns ``{"error": {...}}`` responses back into the matching ``FeaError``.
``discover()`` finds the engine through the discovery file that ``fea serve`` writes
(``fea.interfaces.auth``: ``engine.json`` in the folder ``.fea`` of the user's profile, ``FEA_STATE_DIR`` overrides).

Who gets the token: an engine at another address than the one in the discovery file never gets the
token that file names, redirects are not followed, and a loopback engine is reached directly even
when Windows or ``HTTP_PROXY`` names a proxy. No error message quotes the token.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import ValidationError

from fea.core.errors import (
    FeaError,
    InputError,
    JobCancelled,
    NotFoundError,
    NotSupportedError,
    ToolMissingError,
)
from fea.core.workspace import Workspace
from fea.engine.api import TERMINAL_STATES, JobEvent, JobRecord, JobState
from fea.interfaces import auth
from fea.interfaces.auth import is_loopback

log = logging.getLogger(__name__)

#: Seconds to wait for the TCP connection to the local engine; it is on this machine, so this is short.
CONNECT_TIMEOUT_S = 3.0
#: Seconds to wait for a short command's answer (a short command may still do real work, e.g. a STEP import).
CALL_TIMEOUT_S = 600.0
#: Seconds to wait for job queries (get, list, cancel, events), which never do work themselves.
QUERY_TIMEOUT_S = 30.0
#: Past the caller's deadline (``EngineClient.deadline``), a job query gets this many more seconds to answer.
DEADLINE_GRACE_S = 2.0
#: While waiting for a job, each request asks the server to hold it at most this long (``?wait=``).
SERVER_WAIT_CHUNK_S = 10.0
#: When a request comes back early with the job unfinished, poll again after this interval (grows to the cap).
POLL_START_S = 0.05
POLL_GROWTH = 1.5
POLL_MAX_S = 0.5

#: How long ``shutdown`` waits for the engine's process to end: open connections get 5 s and running jobs 2 s, then the
#: catalog is closed; the rest is room for a busy machine.
STOP_TIMEOUT_S = 60.0

#: Environment variables the client reads (the command line overrides them).
ENV_URL = "FEA_ENGINE_URL"
ENV_TOKEN = "FEA_ENGINE_TOKEN"

NOT_RUNNING_HINT = "start it with `fea serve`, or run the command in this process with `--local`"
_AUTH_HINT = ("check the engine token: --token-file, the FEA_ENGINE_TOKEN variable, or the token file named in the discovery file "
              "(used only for the engine at the address in that file)")
_UNREACHABLE_HINT = "check the address (--url, FEA_ENGINE_URL); for an engine on this machine, see whether `fea serve` still responds"
_BAD_RESPONSE_HINT = "check that the address is an FEA engine's, and that it runs the same version as this command"

# Status codes the engine uses for errors that have no FeaError subclass of their own.
_STATUS_CLASS: dict[int, type[FeaError]] = {
    400: InputError, 403: InputError, 404: NotFoundError, 422: InputError, 499: JobCancelled, 501: NotSupportedError,
    503: ToolMissingError,
}


def _error_classes() -> dict[str, type[FeaError]]:
    """Every ``FeaError`` subclass by its stable ``code`` (the most general class wins a shared code)."""
    out: dict[str, type[FeaError]] = {}
    todo: list[type[FeaError]] = [FeaError]
    while todo:
        cls = todo.pop(0)
        out.setdefault(cls.code, cls)
        todo.extend(cls.__subclasses__())
    return out


def error_from_dict(error: dict[str, Any] | None, status: int | None = None) -> FeaError:
    """Rebuild the ``FeaError`` subclass that an ``{"error": {...}}`` payload or a failed job record describes."""
    error = dict(error or {})
    code = str(error.get("code") or "fea_error")
    message = str(error.get("message") or code)
    cls = _error_classes().get(code) or _STATUS_CLASS.get(status or 0, FeaError)
    hint = error.get("hint") or (_AUTH_HINT if status == 401 else None)
    return cls(message, code=code, hint=hint, details=error.get("details") or None)


def _bad_response(what: str) -> FeaError:
    return FeaError(f"the engine sent an answer this client does not understand: {what}", code="bad_response", hint=_BAD_RESPONSE_HINT)


def _model(cls: Any, data: Any) -> Any:
    """Validate ``data`` into ``cls``, ignoring fields this client does not know."""
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if k in cls.model_fields}
    try:
        return cls.model_validate(data)
    except ValidationError as exc:  # the engine's mistake, not the user's input
        first = exc.errors(include_url=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        raise _bad_response(f"not a {cls.__name__} ({where + ': ' if where else ''}{first['msg']})") from exc


def _items(data: Any, key: str) -> list[Any]:
    """A JSON list, or the list under ``key`` when a server wraps it in an object."""
    items = data.get(key) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise _bad_response(f"no list of {key}")
    return items


def _causes(exc: BaseException) -> list[BaseException]:
    """``exc`` and the exceptions behind it (httpx wraps the operating system's own error)."""
    chain: list[BaseException] = []
    link: BaseException | None = exc
    while link is not None and link not in chain:
        chain.append(link)
        link = link.__cause__ or link.__context__
    return chain


def _host_of(url: str) -> str:
    """The host in an engine address, or InputError when it is not one (httpx accepts more than can be connected to)."""
    try:
        parts = urlsplit(url)
        port = parts.port  # raises ValueError outside 0-65535
        if parts.scheme in ("http", "https") and parts.hostname and port != 0:
            httpx.URL(url)
            return parts.hostname
        problem = "it needs http:// or https://, a host and a port"
    except (ValueError, httpx.InvalidURL) as exc:
        problem = str(exc)
    raise InputError(f"'{url}' is not an engine address: {problem}", hint="write it like http://127.0.0.1:47815")


def _checked_token(token: str) -> str:
    """The token as it goes in the header. Checked here because the HTTP library quotes a header it refuses."""
    token = token.strip()  # `Get-Content -Raw` and `cat` keep the file's line end
    if not all("!" <= char <= "~" for char in token):
        raise InputError("the engine token holds characters a token cannot have (spaces, control or non-ASCII characters)", hint=_AUTH_HINT)
    return token


class EngineClient:
    """Implements the ``Engine`` protocol by calling a running engine over HTTP."""

    def __init__(self, base_url: str, token: str | None = None, *, timeout: float | None = CALL_TIMEOUT_S,
                 workspace: Workspace | str | Path | None = None):
        self.base_url = base_url.rstrip("/")
        self.workspace = Workspace(workspace) if workspace is not None and not isinstance(workspace, Workspace) else workspace
        self.call_timeout = timeout
        #: ``time.monotonic()`` value after which job queries stop waiting for an answer (None: each has its own limit only).
        self.deadline: float | None = None
        headers = {"Accept": "application/json", "User-Agent": "fea-cli"}
        if token:
            headers["Authorization"] = f"Bearer {_checked_token(token)}"
        # An engine on this machine is never behind a proxy, and a proxy would be sent the token.
        self._http = httpx.Client(base_url=self.base_url, headers=headers, trust_env=not is_loopback(_host_of(self.base_url)),
                                  follow_redirects=False, timeout=httpx.Timeout(QUERY_TIMEOUT_S, connect=CONNECT_TIMEOUT_S))
        self._inline: dict[str, JobRecord] = {}  # short commands answered at once by submit()

    def __repr__(self) -> str:
        return f"EngineClient({self.base_url!r})"

    # ------------------------------------------------------------- plumbing
    def _request(self, method: str, path: str, *, read_timeout: float | None = QUERY_TIMEOUT_S, **kwargs: Any) -> httpx.Response:
        kwargs["timeout"] = httpx.Timeout(read_timeout, connect=CONNECT_TIMEOUT_S)
        try:
            resp = self._http.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if any(isinstance(cause, ConnectionRefusedError) for cause in _causes(exc)):
                raise ToolMissingError(f"the engine is not running (nothing answers at {self.base_url})",
                                       code="engine_not_running", hint=NOT_RUNNING_HINT) from exc
            why = f"no connection within {CONNECT_TIMEOUT_S:g} s" if isinstance(exc, httpx.ConnectTimeout) else str(exc)
            raise ToolMissingError(f"cannot connect to the engine at {self.base_url}: {why}", code="engine_unreachable",
                                   hint=_UNREACHABLE_HINT) from exc
        except httpx.TimeoutException as exc:
            raise FeaError(f"the engine at {self.base_url} did not answer in time ({type(exc).__name__})", code="engine_timeout",
                           hint="the engine may be busy; long work should run as a job") from exc
        except httpx.HTTPError as exc:
            raise FeaError(f"talking to the engine at {self.base_url} failed: {exc}", code="engine_unreachable", hint=NOT_RUNNING_HINT) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        if not resp.is_success:  # a redirect: the engine sends none, and following it could take the token elsewhere
            raise _bad_response(f"HTTP {resp.status_code} from {self.base_url}, nothing was run")
        return resp

    def _query(self, method: str, path: str, *, read_timeout: float = QUERY_TIMEOUT_S, **kwargs: Any) -> httpx.Response:
        """A request about jobs, which must answer by ``deadline`` (plus ``DEADLINE_GRACE_S``) when one is set."""
        if self.deadline is not None:
            read_timeout = min(read_timeout, max(0.0, self.deadline - time.monotonic()) + DEADLINE_GRACE_S)
        return self._request(method, path, read_timeout=read_timeout, **kwargs)

    @staticmethod
    def _error(resp: httpx.Response) -> FeaError:
        try:
            payload = resp.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            return error_from_dict(payload["error"], resp.status_code)
        if isinstance(payload, dict) and "detail" in payload:  # a framework error that bypassed the engine's handler
            detail = payload["detail"]
            message = detail if isinstance(detail, str) else json.dumps(detail)
        else:
            message = (resp.text or resp.reason_phrase or "").strip()[:500]
        code = {401: "unauthorized", 403: "forbidden"}.get(resp.status_code, f"http_{resp.status_code}")
        return error_from_dict({"code": code, "message": message or f"HTTP {resp.status_code}"}, resp.status_code)

    @staticmethod
    def _json(resp: httpx.Response) -> Any:
        try:
            return resp.json()
        except ValueError as exc:
            raise FeaError(f"the engine sent an answer that is not JSON (HTTP {resp.status_code})", code="bad_response") from exc

    @staticmethod
    def _is_job(resp: httpx.Response) -> bool:
        """A command answer is a job record when it is 202 or names the job in ``Location``."""
        return resp.status_code == 202 or resp.headers.get("location", "").startswith("/api/jobs/")

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> EngineClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------ Engine API
    def _post_command(self, command: str, args: dict[str, Any], idempotency_key: str | None, params: dict[str, Any] | None = None) -> httpx.Response:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return self._request("POST", f"/api/commands/{quote(command, safe='')}", json=args, headers=headers, params=params or None,
                             read_timeout=self.call_timeout)

    def call(self, command: str, args: dict[str, Any]) -> Any:
        """Run a command and return its output (JSON). A long-running command is waited for."""
        resp = self._post_command(command, args, None)
        if not self._is_job(resp):
            return self._json(resp)
        job = self.wait(_model(JobRecord, self._json(resp)).id, timeout=self.call_timeout)
        if job.state == "succeeded":
            return job.result
        if not job.done:
            raise FeaError(f"job {job.id} did not finish within {self.call_timeout} s", code="engine_timeout",
                           hint=f"follow it with `fea job wait {job.id}`")
        raise error_from_dict(job.error or {"code": f"job_{job.state}", "message": f"job {job.id} ended {job.state}"})

    def submit(self, command: str, args: dict[str, Any], *, idempotency_key: str | None = None,
               time_limit_s: float | None = None, memory_limit_gb: float | None = None) -> JobRecord:
        """Queue a command as a job. A short command, which the engine answers at once, comes back as a finished record.

        ``time_limit_s`` and ``memory_limit_gb`` are this job's own limits: None leaves the machine's settings in force,
        0 means none. The engine refuses them for a short command.
        """
        limits = {"job_time_limit_s": time_limit_s, "job_memory_limit_gb": memory_limit_gb}
        resp = self._post_command(command, args, idempotency_key, {name: value for name, value in limits.items() if value is not None})
        if self._is_job(resp):
            return _model(JobRecord, self._json(resp))
        job = JobRecord(id=f"inline_{uuid.uuid4().hex[:10]}", command=command, args=args, state="succeeded", progress=1.0,
                        result=self._json(resp), lane="inline", idempotency_key=idempotency_key)
        self._inline[job.id] = job
        return job.model_copy()

    def _get_job(self, job_id: str, *, with_events: bool = False, wait: float | None = None) -> JobRecord:
        if job_id in self._inline:
            return self._inline[job_id].model_copy()
        params: dict[str, Any] = {}
        if with_events:
            params["events"] = "true"
        if wait:
            params["wait"] = f"{wait:.3f}"
        resp = self._query("GET", f"/api/jobs/{quote(job_id, safe='')}", params=params or None, read_timeout=QUERY_TIMEOUT_S + (wait or 0.0))
        return _model(JobRecord, self._json(resp))

    def get_job(self, job_id: str, *, with_events: bool = False) -> JobRecord:
        return self._get_job(job_id, with_events=with_events)

    def list_jobs(self, *, state: JobState | None = None, limit: int = 50) -> list[JobRecord]:
        params: dict[str, Any] = {"limit": limit}
        if state:
            params["state"] = state
        return [_model(JobRecord, j) for j in _items(self._json(self._query("GET", "/api/jobs", params=params)), "jobs")]

    def cancel(self, job_id: str) -> JobRecord:
        if job_id in self._inline:
            return self._inline[job_id].model_copy()
        return _model(JobRecord, self._json(self._query("POST", f"/api/jobs/{quote(job_id, safe='')}/cancel")))

    def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        """Block until the job is finished or ``timeout`` seconds pass; return its record either way.

        Each request asks the server to hold it (``?wait=``); if a server answers early, the client polls.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        interval = POLL_START_S
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            chunk = SERVER_WAIT_CHUNK_S if remaining is None else max(0.0, min(SERVER_WAIT_CHUNK_S, remaining))
            started = time.monotonic()
            job = self._get_job(job_id, wait=chunk)
            if job.state in TERMINAL_STATES or (deadline is not None and time.monotonic() >= deadline):
                return job
            early = interval - (time.monotonic() - started)
            if early > 0:
                time.sleep(early if deadline is None else max(0.0, min(early, deadline - time.monotonic())))
            interval = min(interval * POLL_GROWTH, POLL_MAX_S)

    def events(self, job_id: str, after: int = 0) -> list[JobEvent]:
        if job_id in self._inline:
            return []
        data = self._json(self._query("GET", f"/api/jobs/{quote(job_id, safe='')}/events", params={"after": after}))
        return [_model(JobEvent, e) for e in _items(data, "events")]

    # ------------------------------------------------------------- stopping
    def shutdown(self, timeout: float = STOP_TIMEOUT_S) -> bool:
        """Ask the engine to stop, then wait up to ``timeout`` seconds until it has; True when it has.

        It has stopped when its process is gone: the discovery file and the port go first, while running jobs are still
        being ended and the workspace is still locked. Running jobs end as ``interrupted``, queued ones stay queued.
        """
        process = self._engine_process()
        self._request("POST", "/api/engine/shutdown")
        deadline = time.monotonic() + timeout
        while self._still_there(process):
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            time.sleep(min(POLL_MAX_S, left))
        return True

    def _engine_process(self) -> Any | None:
        """The engine's process, or None when it cannot be watched: on another machine, or this very process."""
        import psutil

        health = self._json(self._request("GET", "/api/health"))
        pid = health.get("pid") if isinstance(health, dict) else None
        if type(pid) is not int or pid == os.getpid() or not is_loopback(_host_of(self.base_url)):
            return None
        try:
            return psutil.Process(pid)
        except (psutil.Error, ValueError):
            return None

    def _still_there(self, process: Any | None) -> bool:
        if process is not None:
            return process.is_running()  # it compares the start time too, so a reused process id does not count
        try:
            self._request("GET", "/api/health")
        except ToolMissingError:  # nothing answers any more
            return False
        except FeaError:
            return True
        return True


# ---------------------------------------------------------------- discovery
def discovery_path() -> Path:
    """Where ``fea serve`` writes the engine's address (``FEA_STATE_DIR`` moves the folder)."""
    return auth.discovery_path()


def read_token(token_file: str | Path) -> str:
    """Read a bearer token from a file (surrounding whitespace removed)."""
    try:
        return Path(token_file).read_text(encoding="utf-8-sig").strip()
    except OSError as exc:
        raise ToolMissingError(f"cannot read the engine token file {token_file}: {exc.strerror or exc}", hint=_AUTH_HINT) from exc
    except UnicodeDecodeError:
        raise ToolMissingError(f"the engine token file {token_file} is not text", hint=_AUTH_HINT) from None


def _discovery_record() -> dict[str, Any] | None:
    """The discovery file's content with a usable ``url``, or None (also when its process is gone). Its token file is not read."""
    record = auth.read_discovery()
    if record is None:
        return None
    url = record.get("url") or record.get("base_url")
    if not url and record.get("port"):
        url = f"http://{record.get('host') or '127.0.0.1'}:{record['port']}"
    return {**record, "url": str(url).rstrip("/")} if url else None


def _discovered_token(record: dict[str, Any]) -> str | None:
    """The token of the engine in a discovery record, read from the file the record names."""
    token = record.get("token")
    token_file = record.get("token_file") or record.get("token_path")
    if not token:
        default_file = auth.token_path()
        if token_file or default_file.is_file():
            token = read_token(token_file or default_file)
    return token


def read_discovery() -> dict[str, Any] | None:
    """The running engine's address as ``{"url", "token", "workspace", "path"}``, or None."""
    record = _discovery_record()
    if record is None:
        return None
    return {"url": record["url"], "token": _discovered_token(record), "workspace": record.get("workspace"), "path": str(discovery_path())}


def _same_engine(url: str, discovered: str) -> bool:
    """True when ``url`` is another spelling of the discovered engine's address ("localhost" is, for a loopback engine)."""
    try:
        a, b = urlsplit(url), urlsplit(discovered)
        ports = [part.port or {"http": 80, "https": 443}.get(part.scheme) for part in (a, b)]
    except ValueError:
        return False
    if (a.scheme, ports[0], a.path.rstrip("/"), a.username, a.query) != (b.scheme, ports[1], b.path.rstrip("/"), b.username, b.query):
        return False
    return a.hostname == b.hostname or (a.hostname == "localhost" and is_loopback(b.hostname or ""))


def discover() -> EngineClient | None:
    """A client for the engine named in the discovery file, or None when no engine has announced itself."""
    info = read_discovery()
    if info is None:
        return None
    return EngineClient(info["url"], info["token"], workspace=info["workspace"])


def connect(url: str | None = None, token_file: str | Path | None = None, *, timeout: float | None = CALL_TIMEOUT_S) -> EngineClient:
    """A client from, in order: the arguments, ``FEA_ENGINE_URL``/``FEA_ENGINE_TOKEN``, then the discovery file.

    The discovery file's token goes only to the engine at the discovery file's address.
    """
    url = url or os.environ.get(ENV_URL)
    token = read_token(token_file) if token_file else os.environ.get(ENV_TOKEN)
    record = None if url and token else _discovery_record()
    discovered = record is not None and (not url or _same_engine(url, record["url"]))
    if discovered:
        url = record["url"]  # "localhost" could resolve to another listener on the same port
    if not url:
        raise ToolMissingError(f"the engine is not running (no --url, no {ENV_URL}, and no live engine in {discovery_path()})",
                               code="engine_not_running", hint=NOT_RUNNING_HINT)
    if discovered and not token:
        token = _discovered_token(record)
    return EngineClient(url, token, timeout=timeout, workspace=record.get("workspace") if discovered else None)
