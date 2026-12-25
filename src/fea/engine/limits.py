"""The time limit and the memory limit of a job: where they come from, what is refused, and what a stopped job says.

Neither has a default. A solve that takes a night, or half of the machine's memory, can be a good one, and a cap that
every job had once stopped valid solves. A limit exists only where somebody set it:

- for every job of this machine: ``job_time_limit_s`` in machine.toml or ``FEA_JOB_TIME_LIMIT_S`` (seconds), and
  ``lane_memory_gb`` or ``FEA_LANE_MEMORY_GB`` (``fea.core.config``);
- for one job: ``EngineService.submit(..., time_limit_s=, memory_limit_gb=)`` (``fea ... --job-time-limit``, ``--job-memory-limit``;
  ``?job_time_limit_s=`` and ``?job_memory_limit_gb=`` over HTTP) or the command ``job.limit``. The job's own
  value goes before the machine's, in both directions; ``0`` means no limit for this job.

The time counts from the start of the job's worker; waiting in the queue does not count. The memory is what the job's
whole process tree has committed. A memory limit above the memory of the machine is refused: it could never hold.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any

from fea.core.errors import InputError

__all__ = ["TIME_LIMIT_ENV", "TIME_LIMIT_KEY", "check_memory_limit", "check_time_limit", "effective", "machine_time_limit",
           "memory_error", "refused_memory_error", "refused_memory_text", "time_error", "time_text",
           "with_refused_memory"]

#: The variable and the key in machine.toml that give every job of this machine a time limit, in seconds.
TIME_LIMIT_ENV = "FEA_JOB_TIME_LIMIT_S"
TIME_LIMIT_KEY = "job_time_limit_s"
GB = 2**30


@lru_cache(maxsize=1)
def machine_time_limit() -> tuple[float | None, str]:
    """The time limit of every job (s, None for none) and where it was given; read once per process, as the settings are."""
    from fea.core.config import project_root, read_toml

    value: Any = os.environ.get(TIME_LIMIT_ENV)
    source = f"environment {TIME_LIMIT_ENV}"
    if value in (None, ""):
        path = project_root() / "machine.toml"
        value, source = (read_toml(path).get(TIME_LIMIT_KEY) if path.is_file() else None), "machine.toml"
    if value in (None, ""):
        return None, "default"
    try:
        return check_time_limit(float(value)) or None, source
    except (TypeError, ValueError, InputError):
        where = f"the environment variable {TIME_LIMIT_ENV}" if source != "machine.toml" else f"{TIME_LIMIT_KEY} in machine.toml"
        raise InputError(f"{where} is {value!r}, which is not a number of seconds", code="bad_setting",
                         hint="set it to a number of seconds, or take it out for no time limit") from None


def check_time_limit(seconds: float | None) -> float | None:
    """A job's own time limit as it is stored: None (the machine's setting counts), 0 (none for this job) or seconds."""
    if seconds is None:
        return None
    seconds = float(seconds)
    if not (math.isfinite(seconds) and seconds >= 0):
        raise InputError(f"a time limit must be zero (no limit) or more, not {seconds!r}", code="bad_limit",
                         hint="give seconds, 0 for no limit, or leave it out")
    return seconds


def check_memory_limit(gigabytes: float | None) -> int | None:
    """A job's own memory limit in bytes as it is stored: None (the lane's cap counts), 0 (none for this job) or bytes.

    More than the machine has is refused: such a limit would never stop the job, and the job cannot have the memory.
    """
    if gigabytes is None:
        return None
    gigabytes = float(gigabytes)
    if not (math.isfinite(gigabytes) and gigabytes >= 0):
        raise InputError(f"a memory limit must be zero (no limit) or more, not {gigabytes!r}", code="bad_limit",
                         hint="give gigabytes, 0 for no limit, or leave it out")
    total = machine_memory_bytes()
    if gigabytes * GB > total:
        raise InputError(f"the job asks for {gigabytes:g} GB of memory, and this machine has {total / GB:.1f} GB", code="memory_limit_too_large",
                         hint=f"give at most {math.floor(total / GB)} GB, or 0 for no limit",
                         details={"asked_bytes": int(gigabytes * GB), "machine_bytes": total})
    return max(1, int(gigabytes * GB)) if gigabytes > 0 else 0


def machine_memory_bytes() -> int:
    """The physical memory of this machine."""
    import psutil

    return int(psutil.virtual_memory().total)


def effective[T: (int, float)](own: T | None, machine: T | None) -> T | None:
    """The limit that counts: the job's own when it has one (0: none), else the machine's; None for no limit."""
    return (machine if own is None else own) or None


def time_text(seconds: float) -> str:
    """A duration for a message: ``'45 s'``, ``'2.5 s'``, ``'1 h 30 min'``."""
    if seconds < 120:
        return f"{seconds:.3g} s"
    minutes = round(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    return " ".join(part for part in (f"{hours} h" if hours else "", f"{minutes} min" if minutes else "") if part)


def time_error(limit: float, used: float, **details: Any) -> dict[str, Any]:
    """The error of a job that ran longer than it may."""
    return {
        "code": "job_time_limit",
        "message": f"the job was stopped at its time limit of {time_text(limit)}, after {time_text(used)}",
        "hint": f"raise the limit for this job (job.limit with time_limit while it waits or runs, 0 for none) or for every job "
                f"({TIME_LIMIT_KEY} in machine.toml or {TIME_LIMIT_ENV}), or make the job smaller, then submit it again",
        "details": {"time_limit_s": limit, "time_used_s": round(used, 3), **details},
    }


def memory_error(limit: int | None, used: int | None, **details: Any) -> dict[str, Any]:
    """The error of a job that ran out of memory: at its limit when it had one, else at that of the machine."""
    took = f"; it had taken {used / GB:.2f} GB" if used else ""
    if limit:
        message = f"the job reached its memory limit of {limit / GB:.2f} GB and was stopped{took}"
        hint = ("use a coarser mesh or an iterative solver, or raise the limit: job.limit with memory_limit_gb while the job waits "
                "(0 for none), or lane_memory_gb in machine.toml (FEA_LANE_MEMORY_GB) for every job, then submit it again")
    else:
        message = f"the job ran out of memory{took}"
        hint = "it had no memory limit, so the machine's memory was used up: use a coarser mesh or an iterative solver, or run fewer jobs at once"
    return {"code": "out_of_memory", "message": message, "hint": hint,
            "details": {"memory_limit_bytes": limit, "memory_used_bytes": used, **details}}


def refused_memory_text(limit: int, used: int) -> str:
    """What happened when a process of a job asked for more than the job's memory limit leaves."""
    return f"the job reached its memory limit of {limit / GB:.2f} GB: a process of it asked for more and was refused (the job had taken {used / GB:.2f} GB)"


def with_refused_memory(limit: int, used: int, error: dict[str, Any]) -> dict[str, Any]:
    """The command's own error, unchanged but for a detail that says that a process of the job was refused memory.

    For an error that no lack of memory brings about: a wrong request stays one, whatever happened before."""
    refused = {"memory_limit_bytes": limit, "memory_used_bytes": used, "message": refused_memory_text(limit, used)}
    return {**error, "details": {**(error.get("details") or {}), "memory_refused": refused}}


def refused_memory_error(limit: int, used: int, error: dict[str, Any], **details: Any) -> dict[str, Any]:
    """The error of a job whose command failed after a process of it was refused memory; ``error`` is the command's own."""
    out = memory_error(limit, used, **details, command_error=error)
    out["message"] = f"{refused_memory_text(limit, used)}; the command then failed: {error.get('message', '')}"
    return out
