"""The render helper process: ``python -m fea.viz.helper_main``, started and fed by ``fea.viz.helper``.

Reads one JSON request per line from standard input, calls the picture function it names, writes one JSON line to
standard output. Whatever a library prints goes to standard error, so it cannot get between the answers. The process
ends when its input ends, which is when the engine goes away.
"""

from __future__ import annotations

import contextlib
import faulthandler
import json
import logging
import os
import sys
import time
import traceback
from importlib import import_module
from typing import IO, Any

from fea.core.errors import FeaError
from fea.viz.helper import PICTURE_FUNCTIONS


def _own_pipes() -> tuple[IO[bytes], IO[bytes]]:
    """The request and reply pipes under new numbers; the standard ones then lead to nowhere and to standard error."""
    requests = os.fdopen(os.dup(0), "rb")
    replies = os.fdopen(os.dup(1), "wb")
    nowhere = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nowhere, 0)
    os.close(nowhere)
    os.dup2(2, 1)
    return requests, replies


def _no_dialogs() -> None:
    """A crash ends the process and VTK reports on standard error; neither may open a window that waits for a click."""
    faulthandler.enable()
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)  # no critical-error, crash or open-file dialogs


def _load_vtk() -> None:
    from fea.viz import render

    render._vtk()


def _error(exc: Exception) -> dict[str, Any]:
    out = {"type": type(exc).__name__, "message": str(exc), "trace": "".join(traceback.format_exception(exc))}
    if isinstance(exc, FeaError):
        out |= {"type": next(c.__name__ for c in type(exc).__mro__ if c.__module__ == "fea.core.errors"),
                "message": exc.message, "code": exc.code, "hint": exc.hint, "details": exc.details}
    return out


def _answer(request: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
    from fea.viz.wire import pack, take, unpack

    try:
        arrays = take(request["block"], request["arrays"])
        kept.update({token: unpack(data, arrays) for token, data in request["keep"].items()})
        for token in set(kept) - set(request["known"]):
            del kept[token]
        call = unpack({"args": request["args"], "kwargs": request["kwargs"]}, arrays, kept)
        name = request["function"]
        result = getattr(import_module(PICTURE_FUNCTIONS[name]), name)(*call["args"], **call["kwargs"])
        in_arrays: list[Any] = []
        packed = pack(result, in_arrays)
        if in_arrays:
            raise TypeError(f"the result of '{name}' holds arrays; it must be JSON")
        return {"result": packed}
    except Exception as exc:  # noqa: BLE001 - every failure is reported to the engine
        return {"error": _error(exc)}


def main() -> int:
    requests, replies = _own_pipes()
    _no_dialogs()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    def send(rid: int, content: dict[str, Any]) -> None:
        replies.write(json.dumps({"id": rid, **content}, default=str).encode("utf-8") + b"\n")
        replies.flush()

    began = time.perf_counter()
    try:
        _load_vtk()
    except Exception as exc:  # noqa: BLE001 - reported to the engine
        send(0, {"error": _error(exc)})
        return 1
    send(0, {"pid": os.getpid(), "seconds": round(time.perf_counter() - began, 3)})
    kept: dict[str, Any] = {}
    with contextlib.suppress(OSError):  # the engine went away
        for line in requests:
            request = json.loads(line)
            send(request["id"], {"taken": True})
            send(request["id"], {**_answer(request, kept), "kept": list(kept)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
