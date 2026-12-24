"""Test helpers for the client and CLI tests (no tests here).

``mini_app`` is a small Starlette app that speaks the engine's HTTP routes over a ``LocalEngine``.
It answers ``?wait=`` at once, so it exercises the client's polling fallback. ``running`` serves an
ASGI app with uvicorn on a free loopback port in a background thread.
"""

import contextlib
import secrets
import threading
import time
from collections.abc import Iterator

import uvicorn
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from fea.core.errors import FeaError
from fea.engine.local import LocalEngine, to_jsonable
from fea.engine.registry import get_command
from fea.interfaces.cli import input_error_from_validation

TOKEN = secrets.token_urlsafe(32)


def _error(exc: FeaError) -> JSONResponse:
    return JSONResponse({"error": exc.to_dict()}, status_code=exc.http_status)


def mini_app(engine: LocalEngine, token: str = TOKEN) -> Starlette:
    """The engine routes over ``engine``: commands, jobs, events; bearer token; errors as ``{"error": ...}``."""

    def authorized(request: Request) -> bool:
        return request.headers.get("authorization") == f"Bearer {token}"

    def guard(handler):
        async def endpoint(request: Request):
            if not authorized(request):
                return JSONResponse({"error": {"code": "unauthorized", "message": "a valid engine token is required"}}, status_code=401)
            try:
                return await handler(request)
            except ValidationError as exc:
                return _error(input_error_from_validation(exc))
            except FeaError as exc:
                return _error(exc)
            except Exception as exc:  # noqa: BLE001 - mirror the engine: never a stack trace
                return JSONResponse({"error": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}}, status_code=500)
        return endpoint

    def job_response(job, status: int = 200) -> JSONResponse:
        return JSONResponse(job.model_dump(mode="json"), status_code=status, headers={"Location": f"/api/jobs/{job.id}"})

    async def command(request: Request):
        name = request.path_params["name"]
        spec = get_command(name)
        body = await request.body()
        args = await request.json() if body.strip() else {}
        if spec.long_running:
            key = request.headers.get("idempotency-key")
            job = await run_in_threadpool(lambda: engine.submit(name, args, idempotency_key=key))
            return job_response(job, 202)
        out = await run_in_threadpool(engine.call, name, args)
        return JSONResponse(to_jsonable(out))

    async def list_jobs(request: Request):
        state = request.query_params.get("state")
        limit = int(request.query_params.get("limit", 50))
        return JSONResponse([j.model_dump(mode="json") for j in engine.list_jobs(state=state, limit=limit)])

    async def get_job(request: Request):
        events = request.query_params.get("events") == "true"
        return JSONResponse(engine.get_job(request.path_params["id"], with_events=events).model_dump(mode="json"))

    async def cancel(request: Request):
        return job_response(engine.cancel(request.path_params["id"]))

    async def events(request: Request):
        after = int(request.query_params.get("after", 0))
        return JSONResponse([e.model_dump(mode="json") for e in engine.events(request.path_params["id"], after)])

    return Starlette(routes=[
        Route("/api/commands/{name:path}", guard(command), methods=["POST"]),
        Route("/api/jobs", guard(list_jobs), methods=["GET"]),
        Route("/api/jobs/{id}", guard(get_job), methods=["GET"]),
        Route("/api/jobs/{id}/cancel", guard(cancel), methods=["POST"]),
        Route("/api/jobs/{id}/events", guard(events), methods=["GET"]),
    ])


@contextlib.contextmanager
def running(app) -> Iterator[str]:
    """Serve ``app`` on 127.0.0.1 (free port) in a thread; yields the base URL."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, name="test-engine-http", daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def real_app(engine: LocalEngine, token: str = TOKEN):
    """The real ``fea.interfaces.http`` app over ``engine`` (the caller skips when the module is missing)."""
    from fea.interfaces.http import create_app

    return create_app(engine, token=token)
