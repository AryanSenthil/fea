"""Recognise that the graphics card was lost under a job, and say so under one stable code: ``gpu_lost``.

Windows resets a card that drives a display when a kernel keeps it busy longer than its timeout (TDR, see
``fea.engine.gpus``). Every CUDA context on the card dies with that, and each layer reports it in its own way:

- CuPy raises ``CUDARuntimeError`` or ``CUDADriverError`` with the error number in ``status``;
- Warp raises ``RuntimeError`` with the text ``Warp CUDA error <number>: ...``, and often only at the next copy or
  synchronisation, because a launch does not wait for the kernel;
- cuDSS reports ``EXECUTION_FAILED`` or ``INTERNAL_ERROR`` whatever the cause, so the card itself is asked.

A dead context cannot be brought back inside its process: the card's state is made new by a new process. The
scheduler therefore runs such a job once more, in a new worker, and a second loss ends it (``fea.engine.scheduler``).

This module imports no GPU library.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Iterator

from fea.core.errors import InputError, JobCancelled, SolverError

log = logging.getLogger(__name__)

__all__ = ["GPU_LOST", "lost_gpu_error", "lost_number"]

#: The stable error code of a job whose card was lost.
GPU_LOST = "gpu_lost"
#: CUDA's number for a kernel that Windows stopped at the timeout.
LAUNCH_TIMEOUT = 702
#: CUDA error numbers (the same in the driver and the runtime) after which the context is gone, and what each means.
#: Not among them: 700 and 719, an invalid memory access or a failed kernel, which are faults of the kernel, and 2, out of memory.
LOST = {
    46: "the driver says that the card is not available",
    LAUNCH_TIMEOUT: "a kernel ran longer than the GPU timeout and was stopped",
    709: "the card's context was destroyed",
    999: "the driver reported an unknown error, which is how a reset of the card can show",
}
_NAMES = {
    "cudaErrorDevicesUnavailable": 46, "CUDA_ERROR_DEVICE_UNAVAILABLE": 46,
    "cudaErrorLaunchTimeout": 702, "CUDA_ERROR_LAUNCH_TIMEOUT": 702,
    "cudaErrorContextIsDestroyed": 709, "CUDA_ERROR_CONTEXT_IS_DESTROYED": 709,
    "cudaErrorUnknown": 999, "CUDA_ERROR_UNKNOWN": 999,
}
_NUMBER = re.compile(r"\bCUDA error (\d+)\b")  # Warp: "Warp CUDA error 702: ...", "CUDA error 702 detected on device ..."
_NAME = re.compile(r"\b(" + "|".join(_NAMES) + r")\b")
_CUPY_ERRORS = frozenset({"CUDARuntimeError", "CUDADriverError"})
_CUDSS_ERROR = "cuDSSError"
_CHAIN_MAX = 20


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """The exception and what led to it, as a traceback would show them."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < _CHAIN_MAX:
        seen.add(id(current))
        yield current
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)


def _number_of(exc: BaseException) -> int | None:
    """The CUDA error number one exception carries, if it comes from a CUDA layer."""
    if type(exc).__name__ in _CUPY_ERRORS:
        status = getattr(exc, "status", None)
        if isinstance(status, int):
            return status
    if type(exc).__name__ == _CUDSS_ERROR:
        return _ask_the_card()
    if isinstance(exc, RuntimeError):
        text = str(exc)
        if found := _NUMBER.search(text):
            return int(found[1])
        if found := _NAME.search(text):
            return _NAMES[found[1]]
    return None


def _ask_the_card() -> int | None:
    """What the current card answers when it is synchronised: None when it is well. Only where CuPy is loaded already."""
    cupy = sys.modules.get("cupy")
    if cupy is None:
        return None
    try:
        cupy.cuda.runtime.deviceSynchronize()
    except Exception as exc:  # noqa: BLE001 - the answer is the error
        return getattr(exc, "status", None)
    return None


def lost_number(exc: BaseException) -> int | None:
    """The CUDA error number that says the card was lost, from an exception or from what led to it; None for any other failure."""
    if isinstance(exc, (InputError, JobCancelled)):
        return None
    return next((n for e in _chain(exc) if (n := _number_of(e)) in LOST), None)


def lost_gpu_error(exc: BaseException, *, in_process: bool = False) -> SolverError | None:
    """The ``gpu_lost`` error for an exception that means the card was lost; None for any other failure.

    ``in_process``: the command ran in a long-lived process (``fea --local``, a short command of the engine), whose
    card state stays dead until that process is started again.
    """
    number = lost_number(exc)
    if number is None:
        return None
    log.error("the GPU was lost (CUDA error %d)", number, exc_info=exc)
    again = "start the engine again (its process cannot use the card any more), then " if in_process else ""
    return SolverError(
        f"the GPU stopped answering while the command ran: {LOST[number]} (CUDA error {number})", code=GPU_LOST,
        hint=f"{again}close programs that use the card and run it again, or compute on the CPU (device 'cpu' in the study's solver settings). "
             "Windows resets a card that drives a display when a kernel runs longer than its timeout (TdrDelay): system.doctor shows the "
             "value, and the owner of the machine can raise it",
        details={"cuda_error": number, "meaning": LOST[number]},
    )
