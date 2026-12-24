"""Local trust for the engine port: the bearer token, the Host and Origin guard, and the discovery file.

The engine listens on loopback only, but any local process and any web page open in a browser can
reach a loopback port. Three checks stand between them and the engine:

- a bearer token on every route except ``/api/health``, compared in constant time;
- the ``Host`` header must be a loopback name with the engine's port (defeats DNS rebinding, where
  a hostile domain re-resolves to 127.0.0.1);
- an ``Origin`` header, which browsers attach to cross-site requests, must be on an explicit list
  (no wildcard), so a web page cannot drive the engine even if it guesses the port.

Where the secrets live: the token is per user, not per workspace, so it sits in a per-user state
folder, ``.fea`` in the user's profile folder (``FEA_STATE_DIR`` overrides). Every program of this
user finds the same files there: Windows gives a packaged app, such as the Claude desktop app, and
all it starts a private copy of ``AppData``, but not of the profile folder. A workspace can be
copied or shared without carrying the secret. The token file and the discovery file get a
protected access list that names the current user only. A state folder that other users can write
to is refused, and a token they could have read is replaced: SYSTEM, Administrators and this
user's own sandboxed apps do not count as others, because no access list keeps the first two out
and the last run as this user. One engine at a time uses a state folder (``StateLock``).

This module imports only the standard library (and pywin32 lazily), so the CLI can use
``read_discovery`` and ``read_token`` without loading the web stack.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import secrets
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

STATE_DIR_ENV = "FEA_STATE_DIR"
#: The state folder's name in the user's profile folder.
STATE_DIR_NAME = ".fea"
TOKEN_FILENAME = "engine-token"
DISCOVERY_FILENAME = "engine.json"
LOCK_FILENAME = "engine.lock"
#: Bytes of randomness in a generated token (``secrets.token_urlsafe`` gives about 1.3 characters per byte).
TOKEN_BYTES = 32
#: Shortest token the engine accepts, from a file or passed in.
MIN_TOKEN_LENGTH = 32
#: Routes that need no token. Health says only that the engine is up; it carries no secrets.
PUBLIC_PATHS = frozenset({"/api/health"})
#: Host names that mean "this machine" in a ``Host`` header.
LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
#: Pauses between tries, in seconds, when Windows refuses a file because another process has it open.
SHARING_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.4)

# Windows accounts whose access to a file exposes nothing: SYSTEM and Administrators can read every file anyway,
# CREATOR OWNER and OWNER RIGHTS stand for the owner (checked on its own), S-1-15-* are this user's packaged apps.
_TRUSTED_SIDS = frozenset({"S-1-5-18", "S-1-5-32-544", "S-1-3-0", "S-1-3-4"})
_PACKAGE_SID_PREFIX = "S-1-15-"
_GENERIC_ALL, _GENERIC_READ, _GENERIC_WRITE = 0x10000000, 0x80000000, 0x40000000
_TAKE_CONTROL = 0x00040000 | 0x00080000  # WRITE_DAC, WRITE_OWNER: the holder can grant itself the rest
_READ_RIGHTS = 0x0001 | _GENERIC_ALL | _GENERIC_READ | _TAKE_CONTROL
#: Write data / add file, append / add folder, delete child, delete.
_WRITE_RIGHTS = 0x0002 | 0x0004 | 0x0040 | 0x00010000 | _GENERIC_ALL | _GENERIC_WRITE | _TAKE_CONTROL


# --------------------------------------------------------------------------- state folder


def default_state_dir() -> Path:
    """The per-user folder for the token and discovery file: ``FEA_STATE_DIR``, else ``.fea`` in the user's profile folder."""
    named = os.environ.get(STATE_DIR_ENV)
    return Path(named) if named else Path.home() / STATE_DIR_NAME


def ensure_state_dir(state_dir: str | Path | None = None) -> Path:
    """Create the state folder if needed, private to the current user, and return its full path; refuse one that other
    users can write to.

    Whoever can write there can swap the discovery file and send this user's token to a listener of their own.
    An existing folder is never changed: it may be shared on purpose.
    """
    path = (Path(state_dir) if state_dir is not None else default_state_dir()).absolute()  # clients read it from other folders
    if not path.is_dir():
        path.mkdir(parents=True, exist_ok=True)
        restrict_to_current_user(path)
    elif others_can_write(path):
        from fea.core.errors import InputError

        raise InputError(f"other users of this machine can write to the state folder {path}", code="unsafe_state_dir",
                         hint=f"name a folder that does not exist yet ({STATE_DIR_ENV} or --state-dir): the engine creates it private to you")
    return path


class StateLock:
    """One engine per state folder: an exclusive lock on a file in it, dropped by the system if the process dies.

    It also excludes a second engine in the same process, which the process id in the discovery file cannot tell apart.
    """

    def __init__(self, state_dir: str | Path):
        self.path = Path(state_dir) / LOCK_FILENAME
        self._file: Any = None

    @property
    def held(self) -> bool:
        return self._file is not None

    def acquire(self) -> bool:
        """Take the lock without waiting; False when another engine holds it."""
        file = open(self.path, "ab")  # noqa: SIM115 - held open for the life of the engine
        try:
            if sys.platform == "win32":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            file.close()
            return False
        self._file = file
        return True

    def release(self) -> None:
        """Give the lock back (safe to call twice). Closing the file drops it; the file itself stays."""
        file, self._file = self._file, None
        if file is not None:
            file.close()


# --------------------------------------------------------------------------- private files


def _current_user_sid():
    import win32api
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    try:
        return win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    finally:
        token.Close()


@contextmanager
def _security_errors_as_os_errors(path: str | Path):
    """pywin32's own error type is no ``OSError``; callers expect one (``FileNotFoundError`` for a file just removed)."""
    import pywintypes

    try:
        yield
    except pywintypes.error as exc:
        raise OSError(0, exc.strerror, str(path), exc.winerror) from exc


def restrict_to_current_user(path: str | Path) -> None:
    """Replace the access list of ``path`` with one entry: full control for the current user, nothing inherited."""
    path = Path(path)
    if sys.platform != "win32":
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
        return
    import ntsecuritycon
    import win32security

    flags = (win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE) if path.is_dir() else 0
    dacl = win32security.ACL()
    dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, flags, ntsecuritycon.FILE_ALL_ACCESS, _current_user_sid())
    with _security_errors_as_os_errors(path):
        win32security.SetNamedSecurityInfo(
            str(path), win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
            None, None, dacl, None,
        )


def is_private(path: str | Path) -> bool:
    """True when only the current user is granted access to ``path`` and nothing is inherited."""
    path = Path(path)
    if sys.platform != "win32":
        return (path.stat().st_mode & 0o077) == 0
    import win32security

    with _security_errors_as_os_errors(path):
        sd = win32security.GetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT, win32security.DACL_SECURITY_INFORMATION)
    dacl = sd.GetSecurityDescriptorDacl()
    if dacl is None:  # a NULL access list grants everyone everything
        return False
    control, _revision = sd.GetSecurityDescriptorControl()
    if not control & win32security.SE_DACL_PROTECTED:
        return False
    user = _current_user_sid()
    for index in range(dacl.GetAceCount()):
        (ace_type, _flags), _mask, sid = dacl.GetAce(index)
        if ace_type == win32security.ACCESS_ALLOWED_ACE_TYPE and sid != user:
            return False
    return True


def _others_have(path: Path, rights: int, posix_bits: int) -> bool:
    """True when an account other than this user (and the trusted ones) owns ``path`` or is granted any of ``rights``."""
    if sys.platform != "win32":
        info = path.stat()
        return info.st_uid not in (0, os.getuid()) or bool(info.st_mode & posix_bits)
    import win32security

    wanted = win32security.DACL_SECURITY_INFORMATION | win32security.OWNER_SECURITY_INFORMATION
    with _security_errors_as_os_errors(path):
        sd = win32security.GetNamedSecurityInfo(str(path), win32security.SE_FILE_OBJECT, wanted)
    user = win32security.ConvertSidToStringSid(_current_user_sid())

    def trusted(sid: Any) -> bool:
        text = win32security.ConvertSidToStringSid(sid)
        return text == user or text in _TRUSTED_SIDS or text.startswith(_PACKAGE_SID_PREFIX)

    dacl = sd.GetSecurityDescriptorDacl()
    if dacl is None or not trusted(sd.GetSecurityDescriptorOwner()):
        return True
    for index in range(dacl.GetAceCount()):
        (ace_type, flags), mask, *_, sid = dacl.GetAce(index)
        if ace_type != win32security.ACCESS_ALLOWED_ACE_TYPE or flags & win32security.INHERIT_ONLY_ACE:
            continue
        if mask & rights and not trusted(sid):
            return True
    return False


def others_can_read(path: str | Path) -> bool:
    """True when another user of this machine can read ``path``."""
    return _others_have(Path(path), _READ_RIGHTS, 0o044)


def others_can_write(path: str | Path) -> bool:
    """True when another user of this machine can change ``path`` or, for a folder, what is in it."""
    return _others_have(Path(path), _WRITE_RIGHTS, 0o022)


def patiently(action: Callable[[], Any]) -> Any:
    """Run a file operation, trying again for a moment while Windows says another process has the file open."""
    for delay in SHARING_RETRY_DELAYS:
        try:
            return action()
        except PermissionError:
            time.sleep(delay)
    return action()


def write_private_text(path: str | Path, text: str) -> None:
    """Write ``text`` atomically to a file that only the current user can read.

    The access list is set on an empty temporary file before any content is written, and the
    finished file replaces the target in one step, so the content is never readable by others.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        restrict_to_current_user(tmp)
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        patiently(lambda: os.replace(tmp, path))
    except BaseException:
        if fd >= 0:
            os.close(fd)
        tmp.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- token


def new_token() -> str:
    """A fresh random bearer token."""
    return secrets.token_urlsafe(TOKEN_BYTES)


def token_path(state_dir: str | Path | None = None) -> Path:
    return (Path(state_dir) if state_dir is not None else default_state_dir()) / TOKEN_FILENAME


def read_token(path: str | Path | None = None) -> str | None:
    """The token stored at ``path`` (default: the per-user token file), or None if there is none."""
    path = Path(path) if path is not None else token_path()
    try:
        token = path.read_text(encoding="utf-8-sig").strip()  # Windows editors and shells may write a byte order mark
    except FileNotFoundError:
        return None
    return token or None


def _token_problem(token: Any) -> str | None:
    """Why no client could present ``token`` in an Authorization header, or why it is too weak; None when it is fine."""
    if not isinstance(token, str) or len(token) < MIN_TOKEN_LENGTH:
        return f"must be a string of at least {MIN_TOKEN_LENGTH} characters"
    if not all("!" <= char <= "~" for char in token):
        return "may hold only printable ASCII characters without spaces"
    return None


def load_or_create_token(state_dir: str | Path | None = None) -> tuple[str, Path]:
    """Return the stored token and its file, generating and storing one on first start.

    The token persists across restarts, so a client that is connected or keeps a copy (``FEA_ENGINE_TOKEN``)
    goes on working; Claude Code asks for it on each connection (``fea mcp-headers``, see ``mcp_headers``).
    Delete the file and restart the engine to rotate it. A stored token that other users of this machine could
    read is replaced, because narrowing the access list does not take back a copy. The token is never logged.
    """
    folder = ensure_state_dir(state_dir)
    path = folder / TOKEN_FILENAME
    problem = None
    try:
        token = read_token(path)
    except UnicodeDecodeError:
        token, problem = None, "is not text"
    if token is not None:
        problem = _token_problem(token)
        if problem is None and others_can_read(path):
            problem = "was readable by other users of this machine"
        if problem is None:
            if not is_private(path):
                restrict_to_current_user(path)
                log.info("the engine token file now names this user only in its access list")
            return token, path
    if problem is not None:
        log.warning("a new engine token was generated: the stored one %s. Clients that keep a copy (FEA_ENGINE_TOKEN) need the new one from %s",
                    problem, path)
    token = new_token()
    write_private_text(path, token + "\n")
    log.info("generated a new engine token at %s", path)
    return token, path


def token_matches(presented: str, expected: str) -> bool:
    """Compare a presented token with the expected one in constant time."""
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def check_token_strength(token: str) -> None:
    """Raise ``ValueError`` for a token that is too short or that no client could present."""
    problem = _token_problem(token)
    if problem:
        raise ValueError(f"the engine token {problem}")


class HiddenToken(str):
    """A token whose ``repr`` does not show it: Starlette puts middleware arguments into its reprs."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<hidden token>"


# --------------------------------------------------------------------------- discovery


def discovery_path(state_dir: str | Path | None = None) -> Path:
    return (Path(state_dir) if state_dir is not None else default_state_dir()) / DISCOVERY_FILENAME


def _process_matches(pid: int, create_time: float) -> bool:
    import psutil

    try:
        return abs(psutil.Process(pid).create_time() - create_time) < 1.0
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def read_discovery(state_dir: str | Path | None = None, *, check_alive: bool = True) -> dict[str, Any] | None:
    """The running engine's discovery record (url, port, pid, token file, start time), or None.

    A record whose process is gone (or whose process id was reused) is treated as absent, and so is
    a malformed one, or one that another user of this machine could have written.
    """
    path = discovery_path(state_dir)
    try:
        record = json.loads(patiently(lambda: path.read_text(encoding="utf-8")))
        if others_can_write(path.parent) or others_can_write(path):
            log.warning("ignoring the discovery file %s: other users of this machine can write to it", path)
            return None
    except (FileNotFoundError, ValueError):
        return None
    except OSError as exc:
        log.warning("the discovery file %s cannot be read: %s", path, exc.strerror or exc)
        return None
    if not isinstance(record, dict):
        return None
    pid, created = record.get("pid"), record.get("process_create_time")
    if type(pid) is not int or pid <= 0 or type(created) not in (int, float) or not math.isfinite(created):
        return None
    if check_alive and not _process_matches(pid, created):
        return None
    return record


def mcp_headers(url: str | None, state_dir: str | Path | None = None) -> dict[str, str]:
    """The request headers for an MCP client that connects to ``url``: the token when that is exactly the running engine's
    own MCP address, else none. Another program at another address must never be handed the token."""
    record = read_discovery(state_dir)
    if not url or record is None or url != record.get("mcp_url") or not record.get("token_file"):
        return {}
    token = read_token(record["token_file"])
    return {} if token is None or _token_problem(token) else {"Authorization": f"Bearer {token}"}


# --------------------------------------------------------------------------- Host and Origin


def _port(text: str) -> int:
    """A port from its decimal digits, or -1. (``str.isdigit`` alone also accepts digits that ``int`` does not.)"""
    if text.isascii() and text.isdigit() and len(text) <= 5 and int(text) <= 65535:
        return int(text)
    return -1


def split_host(value: str) -> tuple[str, int | None]:
    """Split a ``Host`` header into a lower-case name and a port (None when absent, -1 when malformed)."""
    value = value.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return value, -1
        name, rest = value[: end + 1], value[end + 1:]
        if not rest:
            return name, None
        return name, _port(rest[1:]) if rest.startswith(":") else -1
    if value.count(":") == 1:
        name, port = value.split(":")
        return name, _port(port)
    if ":" in value:  # an unbracketed IPv6 literal is not a valid Host header
        return value, -1
    return value, None


def is_loopback(host: str) -> bool:
    """True for a host name or address (IPv6 with or without brackets) that means this machine."""
    if host.lower() == "localhost":
        return True
    import ipaddress

    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def authority(host: str, port: int) -> str:
    """``host:port`` as it stands in a URL and a ``Host`` header: an IPv6 address gets brackets."""
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def loopback_hosts(port: int | None) -> tuple[str, ...]:
    """Allowed ``Host`` values for a loopback engine: each loopback name with ``port`` (any port when None)."""
    return tuple(name if port is None else f"{name}:{port}" for name in LOOPBACK_NAMES)


def normalize_origin(origin: str) -> str:
    return origin.strip().lower().rstrip("/")


def check_origins(origins: Iterable[str] | None) -> tuple[str, ...]:
    """Normalize an allowed-origin list; a wildcard is refused."""
    out = []
    for origin in origins or ():
        if "*" in origin:
            raise ValueError("wildcard origins are not allowed; list each trusted origin exactly")
        out.append(normalize_origin(origin))
    return tuple(out)


async def send_error(send, status: int, code: str, message: str, hint: str | None = None, headers: dict[str, str] | None = None) -> None:
    """Send a JSON error in the engine's error shape from ASGI middleware."""
    error: dict[str, Any] = {"code": code, "message": message}
    if hint:
        error["hint"] = hint
    body = json.dumps({"error": error}).encode("utf-8")
    raw_headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    raw_headers += [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": raw_headers})
    await send({"type": "http.response.body", "body": body})


def _header_values(scope, name: bytes) -> list[str]:
    return [v.decode("latin-1") for k, v in scope.get("headers", ()) if k.lower() == name]


class LocalGuard:
    """ASGI middleware: refuse a ``Host`` that is not allowed (421) and an ``Origin`` that is not listed (403)."""

    def __init__(self, app, *, allowed_hosts: Iterable[str], allowed_origins: Iterable[str] = ()):
        self.app = app
        self._hosts = [split_host(h) for h in allowed_hosts]
        self._origins = frozenset(check_origins(allowed_origins))

    def host_allowed(self, value: str) -> bool:
        name, port = split_host(value)
        if port == -1:
            return False
        return any(name == a_name and (a_port is None or a_port == port) for a_name, a_port in self._hosts)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        hosts = _header_values(scope, b"host")
        origins = _header_values(scope, b"origin")
        refusal = None
        if len(hosts) != 1 or not self.host_allowed(hosts[0]):
            refusal = (421, "forbidden_host", "the Host header is not this engine's loopback address",
                       "connect to http://127.0.0.1:<port>; other host names are refused to block DNS rebinding")
        elif any(normalize_origin(o) not in self._origins for o in origins):
            refusal = (403, "forbidden_origin", "requests from this web origin are not allowed",
                       "only origins listed when the engine starts may call it from a browser")
        if refusal is None:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await send_error(send, *refusal)


class BearerAuth:
    """ASGI middleware: every route except ``PUBLIC_PATHS`` needs ``Authorization: Bearer <token>``."""

    def __init__(self, app, *, token: str, public_paths: Iterable[str] = PUBLIC_PATHS):
        check_token_strength(token)
        self.app = app
        self._token = token
        self._public = frozenset(public_paths)

    def __repr__(self) -> str:
        return "BearerAuth(token=<hidden>)"

    def authorized(self, header: str | None) -> bool:
        if not header:
            return False
        scheme, _, value = header.partition(" ")
        return scheme.lower() == "bearer" and token_matches(value.strip(), self._token)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket") or scope.get("path") in self._public:
            await self.app(scope, receive, send)
            return
        values = _header_values(scope, b"authorization")
        if len(values) == 1 and self.authorized(values[0]):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await send_error(
                send, 401, "unauthorized", "a valid engine token is required",
                "send 'Authorization: Bearer <token>'; the token is in the file named by the engine's discovery file",
                headers={"WWW-Authenticate": 'Bearer realm="fea-engine"'},
            )
