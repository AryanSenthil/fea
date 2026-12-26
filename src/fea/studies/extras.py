"""Every key of ``study.solver.extra`` in one place: the engine that reads it, in which studies, its default and what it does.

The in-house nonlinear, explicit and cooling engines and CalculiX keep their own tables (``fea.nonlinear.extras``,
``fea.explicit.extras``, ``fea.cooling.extras``, ``fea.ccx.extras``). The table of the in-house linear solver is here, in the same
form; a test holds it against ``fea.studies.inhouse.EXTRA_DEFAULTS``, so a key or a default that changes there cannot be missed here.

The study contract describes ``solver.extra`` from these tables, and the check before a run names a key that nobody reads
(``known_keys``) or that the engine of this run does not read (``keys_read``). The tables are read only when one is asked for,
and none of them loads an engine.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the study contract describes itself from these tables
    from fea.core.study import StudySpec

Options = Mapping[str, tuple[Any, str]]

#: The engines by the names used here, and in words.
ENGINES = {
    "linear": "the in-house linear solver",
    "nonlinear": "the in-house nonlinear solver",
    "explicit": "the in-house explicit solver",
    "cooling": "the in-house cooling solver",
    "ccx": "CalculiX",
}

#: key -> (default, what it does), for ``fea.studies.inhouse``. ``None``: the text says what happens when it is not given.
LINEAR_OPTIONS: dict[str, tuple[Any, str]] = {
    "small_system_dofs": (6000, "Up to this many unknowns the linear solve runs on the CPU (SuperLU), also with device 'gpu'; 0 sends every solve on."),
    "gpu_solve_min_dofs": (50_000, "From this many unknowns the GPU solver is tried first when device is 'auto'."),
    "gpu_assembly_min_elements": (100_000, "From this many elements the matrices are assembled on the GPU."),
    "error_estimate": (True, "Estimate the stress error of a static or thermal stress study; false leaves out the error of every element in the result, "
                             "and the confidence card then gives no error band for stress and displacement."),
    "buckling_negative_modes": (0, "Buckling: also look for this many load factors of the reversed load."),
    "eigen_repeat_max_dofs": (50_000, "Modal and buckling: up to this many unknowns the modes are computed twice and the confidence card compares the two runs, "
                                      "which doubles the time of the eigen solve; 0 computes them once."),
}

_SIZES = ("small_system_dofs", "gpu_solve_min_dofs", "gpu_assembly_min_elements")
_LINEAR_ONLY = {"error_estimate": ("static", "thermal_stress"), "buckling_negative_modes": ("buckling",),
                "eigen_repeat_max_dofs": ("modal", "buckling")}


def option_tables() -> dict[str, Options]:
    """The table of every engine, by the names of ``ENGINES``."""
    from fea.ccx.extras import EXTRA_OPTIONS as ccx
    from fea.cooling.extras import EXTRA_OPTIONS as cooling
    from fea.explicit.extras import EXTRA_OPTIONS as explicit
    from fea.nonlinear.extras import EXTRA_OPTIONS as nonlinear

    return {"linear": LINEAR_OPTIONS, "nonlinear": nonlinear, "explicit": explicit, "cooling": cooling, "ccx": ccx}


def known_keys() -> frozenset[str]:
    """Every key that some engine reads."""
    return frozenset(key for table in option_tables().values() for key in table)


def engine_of(study_type: str, backend: str) -> str:
    """The engine (a name of ``ENGINES``) that runs a study of this type on this backend ("inhouse" or "ccx")."""
    if backend == "ccx":
        return "ccx"
    return {"nonlinear_static": "nonlinear", "quasi_static": "explicit", "dynamic": "explicit", "electronics_cooling": "cooling"}.get(study_type, "linear")


def keys_read(engine: str, study_type: str) -> frozenset[str]:
    """The keys an in-house engine reads in a study of this type. For CalculiX ask ``fea.ccx.extras.unused_settings``."""
    table = option_tables()[engine]
    if engine == "cooling":
        return frozenset((*table, *_SIZES))  # its conduction solve goes through the linear solver
    if engine == "linear":
        return frozenset(key for key in table if key not in _LINEAR_ONLY or study_type in _LINEAR_ONLY[key])
    return frozenset(table)


def engine_that_reads(key: str) -> str | None:
    """The engine whose table holds the key, or None when no engine reads it."""
    return next((engine for engine, table in option_tables().items() if key in table), None)


#: Keys of the explicit engine that put something into an event that moves or loads the parts, as a field of the study would, and those of
#: them that parts can touch. A test holds the first against the table of the engine.
ACTING_KEYS = ("explicit_initial_velocity", "explicit_rigid_walls", "explicit_general_contact", "explicit_body_acceleration")
TOUCHING_KEYS = ("explicit_rigid_walls", "explicit_general_contact")


def acts_from_extra(study: StudySpec) -> tuple[str, ...]:
    """The keys of ``solver.extra`` that load, move or stop the parts of an event (``ACTING_KEYS``); empty in every other study type."""
    if str(study.type) not in ("quasi_static", "dynamic"):
        return ()
    return tuple(key for key in ACTING_KEYS if study.solver.extra.get(key))


def can_touch(study: StudySpec) -> bool:
    """Whether an explicit run of the study has anything that can touch, by field or by key."""
    return bool(study.contacts or study.general_contact is not None or study.rigid_walls or any(study.solver.extra.get(key) for key in TOUCHING_KEYS))


_OLDER = re.compile(r"older name of ([a-z_]+(?:\.[a-z_]+)?)")


def newer_name(key: str) -> str | None:
    """The field of the study that says what this key said before the field existed, or None."""
    older = _OLDER.search(next((table[key][1] for table in option_tables().values() if key in table), ""))
    return older[1] if older else None


#: What ``solver.extra`` is, for its description in the study contract; the keys follow it one by one (``json_properties``).
ABOUT = ("Settings of a single engine that have no field of their own, by name, e.g. {'nl_growth_factor': 1.3}. nl_: in-house nonlinear static; explicit_: "
         "in-house explicit events; film_ and critical_reynolds: electronics cooling; ccx_: CalculiX; the others: in-house linear solves. A key acts in its "
         "own engine only: study.check names every key that this run would not use. In study.update the keys given are added to those the study has, and null "
         "takes one out. Default: none.")


def json_properties() -> dict[str, dict[str, Any]]:
    """Every key with its default and what it does, one line each, in the form of the ``properties`` of a JSON schema."""
    out: dict[str, dict[str, Any]] = {}
    for table in option_tables().values():
        for key, (default, meaning) in table.items():
            older = _OLDER.search(meaning)
            out[key] = {"description": f"Older name of {older[1]}." if older else meaning}
            if default is not None and not older:
                out[key]["default"] = list(default) if isinstance(default, tuple) else default
    return out
