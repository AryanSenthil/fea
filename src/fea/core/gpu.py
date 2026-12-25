"""One place that loads the GPU libraries.

Every GPU engine calls :func:`warp` (and :func:`cupy` when it needs CuPy) instead of importing and configuring
the libraries itself, so the runtime environment is applied first, Warp's messages go to ``logging`` rather than
standard output (which may be an MCP stdio pipe), and the default device is resolved the same way everywhere.

Warp's messages go to the logger ``"warp"``: its start-up banner and kernel compile times at debug level, its
warnings and errors at their own level. ``wp.config.log_level`` is left as Warp or the user set it. The banner
is built only when that logger is enabled for debug: collecting it costs 0.2 to 0.3 s on a machine with two GPUs.

Importing this module loads neither library; the first call to :func:`warp` or :func:`cupy` does.

``FEA_GPU_DEVICE=none`` (or ``gpu_device = "none"`` in machine.toml) switches GPU use off for the process: every
function here that leads to a GPU raises ``ToolMissingError``, so a caller with a CPU path takes it.
:func:`gpu_allowed` answers the question without loading anything. Unlike ``CUDA_VISIBLE_DEVICES`` this leaves the
card numbers alone.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from contextlib import nullcontext
from functools import cache, wraps
from typing import Any

from fea.core.config import apply_runtime_env, settings
from fea.core.errors import InputError, ToolMissingError

log = logging.getLogger(__name__)

#: Three first uses in Warp are not thread-safe, so each happens under this lock (a fourth, the first launch of a
#: kernel, has its own locks: see :func:`_share_first_launch`). Two threads that start Warp
#: together each build a runtime, and devices of different runtimes do not compare equal; two that touch a card
#: first together can hang for good while Warp creates its streams; two that define a kernel together get two.
_START_LOCK = threading.RLock()
#: Cards whose Warp context and streams exist.
_OPEN_CARDS: set[int] = set()
#: One thread at a time looks a kernel up in a loaded module: Warp writes each into a native table that has no lock.
_LOOKUP_LOCK = threading.Lock()
#: One thread at a time is inside ``wp.ScopedStream``: see :func:`_keep_the_card_stream`.
_STREAM_LOCK = threading.RLock()

DEVICE_HINT = 'valid devices: None or "cuda" (the configured card), a card number such as 1, or "cuda:1"'


class _WarpLog:
    """Send Warp's own messages (init banner, kernel compile times) to ``logging`` instead of stdout."""

    _log = logging.getLogger("warp")

    def debug(self, message: str) -> None:
        self._log.debug(message)

    def info(self, message: str) -> None:
        self._log.debug(message)

    def warning(self, message: str, category=None, stacklevel: int = 1) -> None:
        self._log.warning(message)

    def error(self, message: str) -> None:
        self._log.error(message)


def _route_warp_messages(wp: Any) -> bool:
    """Replace Warp's built-in logger, which prints to stdout; False if this Warp has no pluggable logger.

    A logger the application installed is kept.
    """
    try:
        if type(wp.get_logger()).__module__.split(".")[0] == "warp":
            wp.set_logger(_WarpLog())
        return True
    except Exception as exc:  # noqa: BLE001 - this Warp has no pluggable logger: keep its banner off stdout by level
        log.warning("Warp's logger cannot be replaced (%s); raising its log level instead", exc)
        if getattr(wp.config, "log_level", None) is not None and hasattr(wp, "LOG_WARNING"):
            wp.config.log_level = max(wp.config.log_level, wp.LOG_WARNING)
        return False


def _start_level(wp: Any) -> Any:
    """Context for ``wp.init()``: skip the banner when no one would read it, then restore Warp's log level."""
    unread = isinstance(wp.get_logger(), _WarpLog) and not _WarpLog._log.isEnabledFor(logging.DEBUG)
    return wp.ScopedLogLevel(max(wp.config.log_level, wp.LOG_WARNING)) if unread else nullcontext()


def _keep_the_card_stream(wp: Any) -> None:
    """Let one thread at a time switch a card's current stream, so that the card keeps its own.

    ``array.numpy()`` makes the default stream current for the copy (``wp.ScopedStream``) and puts back the stream it
    found. Two threads that overlap put them back in the wrong order: the default stream stays current, and the card's
    own stream loses its last reference and is destroyed while other threads use it. A thread inside the switch at
    that moment died with an access violation (3 of 640 processes in which eight threads first used an engine
    together, beside other processes that started Warp). It happens once per process, at the first overlap; from
    then on every launch of the process ran on the default stream.
    """
    scope = wp.ScopedStream
    enter, leave = scope.__enter__, scope.__exit__

    @wraps(enter)
    def enter_alone(self: Any) -> Any:
        _STREAM_LOCK.acquire()
        try:
            return enter(self)
        except BaseException:
            _STREAM_LOCK.release()
            raise

    @wraps(leave)
    def leave_alone(self: Any, *args: Any) -> Any:
        try:
            return leave(self, *args)
        finally:
            _STREAM_LOCK.release()

    scope.__enter__, scope.__exit__ = enter_alone, leave_alone


def _share_first_launch(wp: Any) -> None:
    """Make threads that launch a kernel for the first time together share one loaded module.

    Warp loads a module on a card, and looks a kernel up in it, without a lock. Eight threads that first launch a
    kernel together each loaded their own copy; all but the last were unloaded from the card as soon as the launch
    call returned, while the kernel could still be queued, and every thread wrote the kernel into one native table
    (``g_kernel_names`` in Warp's ``warp.cu``, a map without a mutex). Now and then a process died inside that
    look-up with a corrupted heap or an access violation. With the load of one module and the look-up one thread at
    a time, the other threads find what the first one made.
    """
    try:
        from warp._src import context

        load, hooks = context.Module.load, context.ModuleExec.get_kernel_hooks
    except (ImportError, AttributeError) as exc:  # another Warp: nothing to wrap, and it may have its own lock
        log.warning("Warp's module loading could not be made safe for threads (%s)", exc)
        return

    @wraps(load)
    def load_once(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self.__dict__.setdefault("_fea_load_lock", threading.RLock()):
            return load(self, *args, **kwargs)

    @wraps(hooks)
    def hooks_once(self: Any, *args: Any, **kwargs: Any) -> Any:
        with _LOOKUP_LOCK:
            return hooks(self, *args, **kwargs)

    context.Module.load, context.ModuleExec.get_kernel_hooks = load_once, hooks_once


def gpu_allowed() -> bool:
    """False when GPU use is switched off for this process (``gpu_device`` is "none"). Loads nothing.

    True does not promise a working card: :func:`cuda_available` checks that, and loads Warp to do so.
    """
    return settings().gpu_device is not None


def _require_gpu_allowed() -> None:
    if not gpu_allowed():
        raise ToolMissingError(
            "GPU use is switched off for this process",
            hint='use the CPU path, or give FEA_GPU_DEVICE (gpu_device in machine.toml) a card number instead of "none"',
        )  # fmt: skip


def warp(*, cpu_only: bool = False) -> Any:
    """Import and initialise NVIDIA Warp once. Returns the ``warp`` module.

    ``cpu_only=True`` is for a caller that will use Warp's CPU device and nothing else: it works when GPU use is
    switched off.
    """
    if not cpu_only:
        _require_gpu_allowed()
    with _START_LOCK:
        return _start_warp()


@cache
def _start_warp() -> Any:
    apply_runtime_env()
    try:
        import warp as wp
    except Exception as exc:  # missing wheel or DLL
        raise ToolMissingError(
            f"NVIDIA Warp could not be loaded: {exc}", hint="check the warp-lang wheel and the NVIDIA driver"
        ) from exc
    routed = _route_warp_messages(wp)
    try:
        with _start_level(wp) if routed else nullcontext():
            wp.init()
    except Exception as exc:
        raise ToolMissingError(f"NVIDIA Warp failed to start: {exc}", hint="check the NVIDIA driver") from exc
    _keep_the_card_stream(wp)
    _share_first_launch(wp)
    if not gpu_allowed():
        wp.set_device("cpu")  # Warp's own default is cuda:0, which an array made without a device would use
    return wp


def cupy() -> Any:
    """Import CuPy once (after the runtime environment is set). Returns the ``cupy`` module."""
    _require_gpu_allowed()
    with _START_LOCK:
        return _load_cupy()


@cache
def _load_cupy() -> Any:
    apply_runtime_env()
    try:
        import cupy as cp
    except Exception as exc:
        raise ToolMissingError(
            f"CuPy could not be loaded: {exc}", hint="check the cupy-cuda13x wheel and the NVIDIA driver"
        ) from exc
    return cp


def build_once[**P, R](build: Callable[P, R]) -> Callable[P, R]:
    """``functools.cache`` for a function that defines Warp kernels: threads that call it together share one set."""
    cached = cache(build)

    @wraps(build)
    def locked(*args: P.args, **kwargs: P.kwargs) -> R:
        with _START_LOCK:
            return cached(*args, **kwargs)

    return locked


def cuda_available() -> bool:
    """True when this process may use a GPU and Warp sees at least one CUDA device. Never raises."""
    try:
        return bool(warp().is_cuda_available())
    except ToolMissingError:
        return False


def _card_number(device: int | str | None) -> int | None:
    """The card a device argument names; None for the configured one. ``InputError`` for anything else."""
    if device is None:
        return None
    if isinstance(device, str):
        text = device.strip().lower()
        if text == "cuda":
            return None
        if match := re.fullmatch(r"cuda:([0-9]+)", text):
            return int(match[1])
    else:
        try:
            return int(device)
        except (TypeError, ValueError):
            pass
    raise InputError(f"unknown GPU device {device!r}", hint=DEVICE_HINT)


def _open_card(wp: Any, ordinal: int) -> None:
    """Create Warp's context and streams on a card, once, with the other threads waiting."""
    if ordinal not in _OPEN_CARDS:
        with _START_LOCK:
            if ordinal not in _OPEN_CARDS:
                wp.get_device(f"cuda:{ordinal}").context  # noqa: B018 - reading the property creates both
                _OPEN_CARDS.add(ordinal)


def resolve_device(device: int | str | None = None) -> int:
    """CUDA ordinal (PCI bus order) from ``None`` or ``"cuda"`` (the configured card), an integer or ``"cuda:N"``.

    The configured card is ``settings().gpu_device``: the one that was given, else the one the settings chose from the
    cards of the machine. If CUDA does not have it, a warning is logged and card 0 is used (``fea doctor`` reports the
    same thing as a failed check); a card named in the call must exist.
    """
    ordinal = _card_number(device)
    wp = warp()
    if not wp.is_cuda_available():
        raise ToolMissingError("no CUDA device is visible", hint="this path needs an NVIDIA GPU; use the CPU path")
    count = wp.get_cuda_device_count()
    if ordinal is None:
        ordinal = settings().gpu_device
        if not 0 <= ordinal < count:  # for example a setting copied from a machine with two GPUs to one with one
            log.warning("configured gpu_device %d does not exist; using cuda:0", ordinal)
            ordinal = 0
    if not 0 <= ordinal < count:
        raise InputError(
            f"GPU device {ordinal} does not exist; this machine has {count}", hint=f"cards are numbered 0 to {count - 1}; {DEVICE_HINT}"
        )
    _open_card(wp, ordinal)
    return ordinal


def device_name(device: int | str | None = None) -> str:
    """Warp device string, for example ``"cuda:1"``."""
    return f"cuda:{resolve_device(device)}"
