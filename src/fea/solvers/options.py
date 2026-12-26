"""The options of the linear solvers that a study can set: the settings of cuDSS and two memory limits.

``SOLVER_OPTIONS`` has the form of the other option tables: key -> (default, one sentence). ``fea.solvers.api.factorize``
and ``solve_linear`` take the keys in ``solver_options``; the study layer is to take the same ones in ``solver.extra``.

``problems`` checks them, ``cudss_arguments`` and ``cpu_arguments`` turn them into arguments of the solvers. A key that
is left out, or given at its default, adds no argument at all: the solvers are then made exactly as without options.

This module loads no solver, no NumPy and no GPU library, so the study contract can read the table.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from typing import Any

from fea.core.errors import FeaError, InputError, NotSupportedError

GIB = 2**30
REORDERINGS = ("default", "nd", "amd")
#: Every level tried in this range gave the right answer (2, 3, 5, 8, 12, 16, 18, 20). One level is refused by cuDSS itself, and 30 end the
#: process. From 20 on each level more doubles the work whatever the size of the system: 882 unknowns took 3 s at 20, 19 s at 26 and a minute at 28.
ND_LEVELS = (2, 20)
#: The largest memory limit in GiB, far above any machine. Without an end a number like 1e300 would not fit into a count of bytes.
LARGEST_GIB = 1e6
ROUTES = ("auto", "off")

#: Where the hints of the solvers say that a key is given. It becomes "solver.extra" with the study layer that reads the keys
#: there: until then a study that followed such a hint would set a key that nobody reads.
OPTIONS = "solver_options"

#: key -> (default, what it does). ``None``: the text says what happens when it is not given.
SOLVER_OPTIONS: dict[str, tuple[Any, str]] = {
    "cudss_deterministic": (False, "GPU solver cuDSS: true gives the same bits in every run; the factorisation then takes about four times the card memory "
                                   "and each solve several times as long."),
    "cudss_hybrid_memory": (False, "GPU solver cuDSS: true keeps part of the factor in host memory. It saves card memory only together with "
                                   "cudss_memory_limit_gib and can take 25 times as long."),
    "cudss_memory_limit_gib": (None, "GPU solver cuDSS: a factorisation that needs more card memory than this, in GiB, is not started. Not given: what is free. "
                                     "With hybrid memory the matrix and the vectors come on top."),
    "cudss_reordering": ("default", "GPU solver cuDSS: the ordering of the unknowns, 'nd' (nested dissection, also the default) or 'amd' (minimum degree)."),
    "cudss_nd_levels": (None, "GPU solver cuDSS: levels of the nested dissection, 2 to 20; fewer can save memory and cost time. Not given: cuDSS chooses."),
    "cudss_superpanels": (None, "GPU solver cuDSS: false factors without superpanels, which saves a little card memory. Not given: cuDSS chooses."),
    "cpu_solver_memory_limit_gib": (None, "CPU solvers MUMPS, CHOLMOD and pcg_amg: a system that needs more host memory than this, in GiB, is not started. "
                                          "Not given: nine tenths of what is free."),
    "low_memory_route": ("auto", "When no factorisation fits in memory: 'auto' solves with an iterative solver that needs little memory, 'off' stops with an error."),
}

#: Beginnings of the keys of this table: in a mapping shared with other engines, a key like this is meant for it.
PREFIXES = ("cudss_", "cpu_solver_", "low_memory_")

#: Settings of cuDSS that are not offered, and why.
NOT_OFFERED = {
    "cudss_pivot": "it changes which answers can be trusted, and does nothing for a positive definite matrix",
    "cudss_pivot_eps": "it changes which answers can be trusted, and does nothing for a positive definite matrix",
    "cudss_pivot_threshold": "it changes which answers can be trusted, and does nothing for a positive definite matrix",
    "cudss_emulation_bits": "below 53 bits the factor is no longer exact, which the eigenvalue solver relies on",
}

_SWITCHES = ("cudss_deterministic", "cudss_hybrid_memory", "cudss_superpanels")
_SIZES = ("cudss_memory_limit_gib", "cpu_solver_memory_limit_gib")
_WORDS = {"cudss_reordering": REORDERINGS, "low_memory_route": ROUTES}


def problem(name: str, value: Any) -> str:
    """Why ``value`` cannot be used for the key ``name`` of ``SOLVER_OPTIONS``; empty when it can. ``None`` is "not given"."""
    if value is None:
        return ""
    if name in _SWITCHES:
        return "" if isinstance(value, bool) else "it takes true or false"
    if name in _SIZES:
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        # compared before anything is converted: a whole number can be too large for a float
        return "" if number and 0 < value <= LARGEST_GIB else f"it takes a number above 0 and at most {LARGEST_GIB:,.0f}, in GiB"
    if name in _WORDS:
        return "" if isinstance(value, str) and value in _WORDS[name] else "it takes " + " or ".join(f"'{w}'" for w in _WORDS[name])
    if name == "cudss_nd_levels":
        lo, hi = ND_LEVELS
        whole = isinstance(value, int) and not isinstance(value, bool)
        return "" if whole and lo <= value <= hi else f"it takes a whole number from {lo} to {hi}"
    raise KeyError(name)


def problems(given: Mapping[str, Any] | None, *, shared: bool = False) -> list[FeaError]:
    """Everything that is wrong with these options, as errors to raise or to report; empty when they can be used.

    ``shared``: the mapping also holds keys of other engines (``solver.extra`` of a study). Then only the keys of this
    table and those that begin like one (``PREFIXES``) are looked at.
    """
    if given is not None and not isinstance(given, Mapping):
        return [InputError(f"solver_options must be a mapping of option names to values, got {type(given).__name__}", code="solver_options_not_a_mapping",
                           hint=f"for example {{'low_memory_route': 'off'}}; the options are {', '.join(SOLVER_OPTIONS)}")]
    found: list[FeaError] = []
    given = dict(given or {})
    for name, value in given.items():
        if name in SOLVER_OPTIONS:
            if why := problem(name, value):
                found.append(InputError(f"the solver option {name} is {value!r}: {why}", code="solver_option_value",
                                        hint=f"{name}: {SOLVER_OPTIONS[name][1]}", details={"option": name}))
        elif name in NOT_OFFERED:
            found.append(NotSupportedError(f"the cuDSS setting {name} is not offered: {NOT_OFFERED[name]}", code="cudss_option_not_offered",
                                           hint=f"leave it out; the options are {', '.join(SOLVER_OPTIONS)}", details={"option": name}))
        elif not shared or str(name).startswith(PREFIXES):
            near = difflib.get_close_matches(str(name), SOLVER_OPTIONS, len(SOLVER_OPTIONS), 0.0)
            found.append(InputError(f"unknown solver option {name!r}", code="solver_option_unknown",
                                    hint=f"the options are {', '.join(near)}", details={"option": str(name), "nearest": near[0]}))
    if found:
        return found
    if given.get("cudss_deterministic") and given.get("cudss_hybrid_memory"):
        found.append(InputError("cudss_deterministic and cudss_hybrid_memory cannot be used together: cuDSS has no such mode",
                                code="solver_options_conflict", hint="use one of the two"))
    if given.get("cudss_nd_levels") is not None and given.get("cudss_reordering") == "amd":
        found.append(InputError("cudss_nd_levels is a setting of nested dissection and does nothing with cudss_reordering 'amd'",
                                code="solver_options_conflict", hint="leave one of the two out"))
    return found


def check(given: Mapping[str, Any] | None) -> dict[str, Any]:
    """The options that differ from their defaults; raises the first of ``problems``."""
    for error in problems(given):
        raise error
    return {name: value for name, value in dict(given or {}).items() if value is not None and value != SOLVER_OPTIONS[name][0]}


def _bytes(gib: float) -> int:
    return max(1, int(gib * GIB))


def cudss_arguments(given: Mapping[str, Any] | None) -> dict[str, Any]:
    """Arguments of ``fea.solvers.gpu.CudssSolver`` for these options; empty when every one is at its default."""
    chosen = check(given)
    out: dict[str, Any] = {}
    for name, argument in (("cudss_deterministic", "deterministic"), ("cudss_hybrid_memory", "hybrid_memory"), ("cudss_reordering", "reordering"),
                           ("cudss_nd_levels", "nd_levels"), ("cudss_superpanels", "use_superpanels")):
        if name in chosen:
            out[argument] = chosen[name]
    if "cudss_memory_limit_gib" in chosen:
        out["memory_limit_bytes"] = _bytes(chosen["cudss_memory_limit_gib"])
        if "hybrid_memory" in out:  # cuDSS then fits its factor below the same number
            out["hybrid_device_memory_limit"] = out["memory_limit_bytes"]
    return out


def two_level_arguments(given: Mapping[str, Any] | None) -> dict[str, Any]:
    """Arguments of ``fea.solvers.gpu.two_level.TwoLevelSolver``: the memory limit and the deterministic mode of cuDSS.

    The other settings of cuDSS are for the large factorisation; the small one of this solver takes the defaults.
    """
    return {name: value for name, value in cudss_arguments(given).items() if name in ("deterministic", "memory_limit_bytes")}


def cpu_arguments(given: Mapping[str, Any] | None) -> dict[str, Any]:
    """Arguments of the MUMPS and CHOLMOD solvers for these options; empty when every one is at its default."""
    limit = check(given).get("cpu_solver_memory_limit_gib")
    return {} if limit is None else {"memory_limit_bytes": _bytes(limit)}
