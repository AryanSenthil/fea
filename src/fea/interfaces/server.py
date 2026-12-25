"""The engine launcher: one process, one loopback port, serving Claude Code, the CLI and other clients on this machine.

``python -m fea.interfaces.server`` starts it. The HTTP API (``fea.interfaces.http``) is at
``/api``; the MCP server (``fea.interfaces.mcp.create_mcp``) is mounted at ``/mcp``. Both sit
behind the same token, Host and Origin checks. A command module or an MCP server that cannot be
loaded keeps the engine from starting: an engine that lacks commands would look like a whole one.

Default port 47815: below Windows' dynamic port range (49152-65535), so an outgoing connection
can never be holding it; and away from the ports dev tools favour (3000, 5000, 5173, 8000, 8080,
8765, 8888). Windows can reserve ports for itself, which differs between machines: where
``netsh int ipv4 show excludedportrange protocol=tcp`` lists the default, the engine cannot use it.
``--port`` or ``FEA_ENGINE_PORT`` changes it; port 0 picks a free one, which the discovery file
then reports.

How MCP is mounted (from the FastMCP 4.2.10 source, ``server/mixins/transport.py`` and
``server/http.py``): ``mcp.http_app(path="/mcp")`` returns a Starlette app whose lifespan starts
the streamable-HTTP session manager; requests fail with "task group is not initialized" unless
the parent app runs that lifespan. FastMCP's documented pattern is ``app.mount("/mcp", mcp_app)``
with ``mcp.http_app(path="/")``, but a Starlette ``Mount`` only matches ``/mcp/...``, so a client
posting to ``/mcp`` would get a redirect. Here the sub-app keeps its own ``/mcp`` route and is
added to the FastAPI router as a plain ``Route("/mcp", mcp_app)`` (an ASGI endpoint, all
methods), and its lifespan is entered inside the engine's lifespan. FastMCP's own Host/Origin
guard and auth are switched off for the sub-app because ``LocalGuard`` and ``BearerAuth`` wrap
the whole app, ``/mcp`` included (FastMCP's auth would not cover the ``/api`` routes anyway).
``mount_mcp`` and ``EngineServer`` refuse an app without those two, so nothing here can serve MCP
without the token check.
"""

from __future__ import annotations

import argparse
import importlib
import ipaddress
import logging
import os
import pkgutil
import signal
import socket
import sys
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
from starlette.routing import Route

import fea
from fea.core.errors import FeaError, InputError, ToolMissingError
from fea.engine.api import Engine
from fea.interfaces import auth
from fea.interfaces.auth import is_loopback
from fea.interfaces.http import API_VERSION, EngineJSONResponse, create_app

log = logging.getLogger(__name__)

DEFAULT_PORT = 47815
PORT_ENV = "FEA_ENGINE_PORT"
MCP_PATH = "/mcp"
#: Seconds open connections (event streams, MCP sessions) get to finish when the engine stops.
SHUTDOWN_GRACE_SECONDS = 5.0
#: Pending connections the listening socket queues while the engine starts.
LISTEN_BACKLOG = 128
_REPAIR_HINT = "a part of this build does not load: `uv sync --locked` in the project folder repairs its environment"


class EngineAlreadyRunning(FeaError):
    """Another engine is running for this user (its discovery file names a live process)."""

    code = "engine_already_running"  # the code the engine service uses when the workspace is locked
    http_status = 409


def default_port() -> int:
    """The port from ``FEA_ENGINE_PORT``, else ``DEFAULT_PORT``."""
    value = os.environ.get(PORT_ENV)
    if not value:
        return DEFAULT_PORT
    return _checked_port(value, f"{PORT_ENV} is '{value}', which is", f"set it to a whole number such as {DEFAULT_PORT}, or remove it")


def _checked_port(value: int | str, what: str, hint: str) -> int:
    """``value`` as a port number, or an ``InputError``: ``what`` begins its message."""
    try:
        port = int(value)
    except ValueError:
        port = -1
    if not 0 <= port <= 65535:
        raise InputError(f"{what} not a port number (0 to 65535)", hint=hint)
    return port


def _bind(host: str, port: int) -> socket.socket:
    """Bind and listen now, so the real port is known before the app is built (port 0 picks one)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: no other process may bind or steal this port
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        sock.listen(LISTEN_BACKLOG)
    except OSError:
        sock.close()
        raise
    return sock


def _require_guards(app: FastAPI) -> None:
    """Refuse an app that would answer without the token and Host checks."""
    present = {m.cls for m in app.user_middleware}
    if not {auth.BearerAuth, auth.LocalGuard} <= present:
        raise RuntimeError("the app has no token check: build it with fea.interfaces.http.create_app")


def mount_mcp(app: FastAPI, mcp_server: Any) -> Any:
    """Serve ``mcp_server`` (a FastMCP server) at ``/mcp`` inside ``app``; return its sub-app (for the lifespan)."""
    _require_guards(app)
    mcp_app = mcp_server.http_app(path=MCP_PATH, host_origin_protection=False, auth=None)
    app.router.routes.append(Route(MCP_PATH, endpoint=mcp_app, methods=None, include_in_schema=False))
    app.state.mcp_mounted = True
    return mcp_app


def _create_mcp(engine: Engine) -> Any:
    try:
        from fea.interfaces.mcp import create_mcp

        return create_mcp(engine)
    except Exception as exc:
        raise ToolMissingError(f"the MCP server cannot be built: {type(exc).__name__}: {exc}", code="mcp_unavailable",
                               hint=f"{_REPAIR_HINT}; --no-mcp starts the engine without it") from exc


class EngineServer:
    """A built engine server: the app, the bound socket and the uvicorn server. ``run()`` blocks until stopped."""

    def __init__(self, *, engine: Engine, app: FastAPI, sock: socket.socket, host: str, port: int,
                 token_file: Path | None, state_dir: Path, mcp_app: Any | None, log_level: str = "info",
                 lock: auth.StateLock | None = None):
        _require_guards(app)
        self.engine = engine
        self.app = app
        self.host = host
        self.port = port
        self.token_file = token_file
        self.state_dir = state_dir
        self.mcp_app = mcp_app
        self._socket = sock
        self._lock = lock
        self._announced = False
        self._engine_stopped = False
        self._install_lifespan()
        config = uvicorn.Config(
            app, lifespan="on", log_config=None, log_level=log_level, proxy_headers=False, server_header=False,
            timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS, ws="none", access_log=True,
        )
        self.uvicorn = uvicorn.Server(config)

    def __repr__(self) -> str:
        return f"EngineServer(url={self.url!r}, mcp={self.mcp_app is not None})"

    @property
    def url(self) -> str:
        return f"http://{auth.authority(self.host, self.port)}"

    @property
    def discovery_file(self) -> Path:
        return auth.discovery_path(self.state_dir)

    # ------------------------------------------------------------ lifecycle
    def _install_lifespan(self) -> None:
        original = self.app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app):
            async with original(app) as state:
                self.write_discovery()
                try:
                    if self.mcp_app is not None:
                        async with self.mcp_app.router.lifespan_context(self.mcp_app):
                            yield state
                    else:
                        yield state
                finally:
                    self.remove_discovery()
                    await run_in_threadpool(self.stop_engine)

        self.app.router.lifespan_context = lifespan

    def discovery_record(self) -> dict[str, Any]:
        import psutil

        return {
            "pid": os.getpid(),
            "process_create_time": psutil.Process().create_time(),
            "host": self.host,
            "port": self.port,
            "url": self.url,
            "mcp_url": f"{self.url}{MCP_PATH}" if self.mcp_app is not None else None,
            "token_file": str(self.token_file) if self.token_file is not None else None,
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine": type(self.engine).__name__,
            "workspace": str(self.engine.workspace.root),
            "version": fea.__version__,
            "api": API_VERSION,
        }

    def write_discovery(self) -> None:
        """Announce this engine (port, process id, token file, start time) to the CLI and other clients."""
        import json

        auth.ensure_state_dir(self.state_dir)
        auth.write_private_text(self.discovery_file, json.dumps(self.discovery_record(), indent=2) + "\n")
        self._announced = True
        log.info("engine listening on %s (pid %d); discovery file %s", self.url, os.getpid(), self.discovery_file)

    def remove_discovery(self) -> None:
        """Remove the discovery file if this server wrote it and it still names this process.

        A file that cannot be removed is left with a warning: it names a process that is about to end, so readers ignore it.
        """
        if not self._announced:
            return
        try:
            record = auth.read_discovery(self.state_dir, check_alive=False)
            if record is not None and record.get("pid") == os.getpid():
                auth.patiently(lambda: self.discovery_file.unlink(missing_ok=True))
            self._announced = False
        except OSError as exc:
            log.warning("the discovery file %s could not be removed: %s", self.discovery_file, exc.strerror or exc)

    def start_engine(self) -> None:
        """Start the engine if it has a ``start`` (the engine service takes its workspace lock here)."""
        start = getattr(self.engine, "start", None)
        if callable(start):
            start()

    def stop_engine(self) -> None:
        """Stop the engine once; the engine service kills running jobs' process trees after its own grace time."""
        if self._engine_stopped:
            return
        self._engine_stopped = True
        close = getattr(self.engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - shutting down; log and go on
                log.exception("the engine did not stop cleanly")

    def request_shutdown(self) -> None:
        """Ask the server to stop (same path as Ctrl+C)."""
        self.uvicorn.should_exit = True

    def run(self) -> None:
        """Start the engine and serve until Ctrl+C, Ctrl+Break, ``POST /api/engine/shutdown`` or ``request_shutdown()``.

        Raises the engine's own error if it cannot start (for example another process holds the workspace).
        """
        previous = None
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGBREAK"):
            # uvicorn re-raises the signal after its graceful stop; Python's default for SIGBREAK
            # would end the process at once, so turn it into KeyboardInterrupt instead.
            previous = signal.signal(signal.SIGBREAK, _interrupt)
        try:
            self.start_engine()
            self.uvicorn.run(sockets=[self._socket])
        except KeyboardInterrupt:
            log.info("engine stopped by the keyboard")
        finally:
            if previous is not None:
                signal.signal(signal.SIGBREAK, previous)
            self.close()

    def close(self) -> None:
        """Release the socket, remove the discovery file, stop the engine and free the state folder (safe to call twice)."""
        self._socket.close()
        try:
            self.remove_discovery()
        finally:
            self._announced = False  # after this the folder may be another server's
            try:
                self.stop_engine()
            finally:
                if self._lock is not None:
                    self._lock.release()


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def build_server(
    engine: Engine,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    token: str | None = None,
    state_dir: str | Path | None = None,
    allowed_origins: list[str] | None = None,
    allowed_hosts: list[str] | None = None,
    allow_non_loopback: bool = False,
    mcp: Any = "auto",
    log_level: str = "info",
) -> EngineServer:
    """Bind the engine's port (loopback only unless ``allow_non_loopback``) and build the app around ``engine``.

    The caller owns ``engine`` until this returns; then ``EngineServer.close()`` (or the end of ``run()``) closes it.
    ``token`` None loads the per-user token file, creating it on first start. ``mcp`` is "auto"
    (mount ``fea.interfaces.mcp.create_mcp(engine)``), None (no MCP) or a FastMCP
    server to mount. ``allowed_hosts`` adds ``Host`` values for a non-loopback bind.
    """
    host = "127.0.0.1" if host.lower() == "localhost" else host.strip("[]")
    try:
        host = str(ipaddress.ip_address(host))  # one spelling, the one clients put in the Host header
    except ValueError:
        pass  # a host name
    if not is_loopback(host) and not allow_non_loopback:
        raise InputError(f"refusing to listen on {host}: the engine listens on loopback only",
                         hint="pass allow_non_loopback=True (--allow-non-loopback) only on a network you trust")
    folder = auth.ensure_state_dir(state_dir)
    # The lock comes before the token and the discovery file: two first starts at once would otherwise each write
    # a token, and the engine that got the port could be left with one that no client can read.
    lock = auth.StateLock(folder)
    running = auth.read_discovery(folder)
    if (running is not None and running.get("pid") != os.getpid()) or not lock.acquire():
        where = f"at {running.get('url')} (pid {running.get('pid')})" if running is not None else f"with the state folder {folder}"
        stop = "`fea stop`" if folder == auth.default_state_dir().absolute() else f"`fea stop` with {auth.STATE_DIR_ENV} set to {folder}"
        raise EngineAlreadyRunning(f"an engine is already running {where}",
                                   hint=f"stop it first ({stop}, or Ctrl+C in its window), or use another state folder")
    sock: socket.socket | None = None
    try:
        token_file: Path | None = None
        if token is None:
            token, token_file = auth.load_or_create_token(folder)
        auth.check_token_strength(token)
        sock = _bind(host, default_port() if port is None else _checked_port(port, f"{port} is", f"for example --port {DEFAULT_PORT}; 0 picks a free one"))
        bound_port = sock.getsockname()[1]
        if not is_loopback(host):
            log.warning("the engine listens on %s, beyond this machine; the token is the only protection", host)
        hosts = [*auth.loopback_hosts(bound_port), auth.authority(host, bound_port), *(allowed_hosts or [])]
        app = create_app(engine, token=token, allowed_hosts=hosts, allowed_origins=allowed_origins)
        mcp_server = _create_mcp(engine) if mcp == "auto" else mcp
        mcp_app = mount_mcp(app, mcp_server) if mcp_server is not None else None
        server = EngineServer(engine=engine, app=app, sock=sock, host=host, port=bound_port, token_file=token_file,
                              state_dir=folder, mcp_app=mcp_app, log_level=log_level, lock=lock)
    except BaseException:
        if sock is not None:
            sock.close()
        lock.release()
        raise

    async def shutdown():
        server.request_shutdown()
        return EngineJSONResponse({"status": "stopping"}, status_code=202)

    app.add_api_route("/api/engine/shutdown", shutdown, methods=["POST"], tags=["engine"], status_code=202,
                      summary="Stop the engine (running jobs are cancelled by the engine's own shutdown)")
    app.openapi_schema = None
    return server


def serve(
    engine: Engine | None = None,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    token: str | None = None,
    workspace: str | Path | None = None,
    local: bool = False,
    state_dir: str | Path | None = None,
    allowed_origins: list[str] | None = None,
    allowed_hosts: list[str] | None = None,
    allow_non_loopback: bool = False,
    mcp: Any = "auto",
    log_level: str = "info",
) -> int:
    """Start the engine and serve until stopped; returns a process exit code.

    With ``engine`` None this prepares everything ``python -m fea.interfaces.server`` does: logging,
    the runtime environment, the command modules, and the engine (``make_engine(workspace, local=local)``).
    What keeps it from starting (a setting that is refused, a workspace or a port in use) is said in one line, with
    a hint, and gives the exit code.
    """
    own_engine = engine is None
    if own_engine and not logging.getLogger().handlers:
        logging.basicConfig(level=log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                            stream=sys.stderr)
    server: EngineServer | None = None
    try:
        if own_engine:
            from fea.core.config import apply_runtime_env

            apply_runtime_env()
            require_command_modules()
            engine = make_engine(workspace, local=local)
        server = build_server(
            engine, host=host, port=port, token=token, state_dir=state_dir, allowed_origins=allowed_origins,
            allowed_hosts=allowed_hosts, allow_non_loopback=allow_non_loopback, mcp=mcp, log_level=log_level,
        )
        server.run()
    except (FeaError, OSError, ValueError) as exc:
        log.error("the engine did not start: %s", getattr(exc, "message", exc))
        if getattr(exc, "hint", None):
            log.error("hint: %s", exc.hint)
        if server is None and own_engine and engine is not None:  # a server that was built has closed it already
            from fea.engine.api import close_engine

            close_engine(engine)
        return getattr(exc, "exit_code", 1)
    return 0


# --------------------------------------------------------------------------- command line


def load_command_modules() -> tuple[list[str], dict[str, str]]:
    """Import every module under ``fea.commands``; one that fails to import is logged and named in the second part of the answer."""
    import fea.commands as pkg

    loaded, failed = [], {}
    for mod in pkgutil.iter_modules(pkg.__path__):
        name = f"{pkg.__name__}.{mod.name}"
        try:
            importlib.import_module(name)
            loaded.append(name)
        except Exception as exc:  # noqa: BLE001 - one broken module must not stop the engine
            failed[name] = f"{type(exc).__name__}: {exc}"
            log.error("commands in %s are not available: %s", name, failed[name])
    return loaded, failed


def require_command_modules() -> None:
    """``load_command_modules`` for an engine that is about to serve: a module that does not import is an error."""
    _, failed = load_command_modules()
    if failed:
        raise ToolMissingError("commands of this build cannot be loaded: " + "; ".join(f"{name}: {why}" for name, why in failed.items()),
                               code="command_unavailable", hint=f"{_REPAIR_HINT}; `fea commands --debug` lists what fails")


def make_engine(workspace: str | Path | None = None, *, local: bool = False) -> Engine:
    """The engine service, or with ``local`` the in-process ``LocalEngine``."""
    from fea.core.config import settings
    from fea.core.workspace import Workspace
    from fea.engine.local import LocalEngine

    ws = Workspace(Path(workspace) if workspace is not None else settings().workspace)
    if not local:
        from fea.engine.service import EngineService

        return EngineService(ws)
    log.info("using the in-process LocalEngine (jobs run in threads and are not persisted)")
    return LocalEngine(ws)


def main(argv: list[str] | None = None) -> int:
    """Start the engine on the local port; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="python -m fea.interfaces.server", description="Start the FEA engine on a loopback port.")
    parser.add_argument("--host", default="127.0.0.1", help="loopback address to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help=f"port (default ${PORT_ENV} or {DEFAULT_PORT}; 0 picks a free one)")
    parser.add_argument("--workspace", default=None, help="workspace folder (default: settings().workspace)")
    parser.add_argument("--state-dir", default=None, help=f"folder for the token and discovery files (default ${auth.STATE_DIR_ENV} or {auth.STATE_DIR_NAME} in your user profile folder)")
    parser.add_argument("--local", action="store_true", help="use the in-process LocalEngine instead of the engine service")
    parser.add_argument("--no-mcp", action="store_true", help="do not mount the MCP server at /mcp")
    parser.add_argument("--allow-origin", action="append", default=[], help="a browser origin allowed to call the engine (repeatable)")
    parser.add_argument("--allow-non-loopback", action="store_true", help="allow listening beyond this machine (not recommended)")
    parser.add_argument("--allow-host", action="append", default=[], help="an extra Host header value, for --allow-non-loopback")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    return serve(
        host=args.host, port=args.port, workspace=args.workspace, local=args.local, state_dir=args.state_dir,
        allowed_origins=args.allow_origin, allowed_hosts=args.allow_host, allow_non_loopback=args.allow_non_loopback,
        mcp=None if args.no_mcp else "auto", log_level=args.log_level,
    )


if __name__ == "__main__":
    sys.exit(main())
