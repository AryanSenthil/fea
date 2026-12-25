"""The keys an electronics cooling study reads from ``study.solver.extra``: name, default, meaning.

This table is the one place these defaults are written: ``fea.cooling.coupling`` and ``fea.cooling.study`` take them
from it, and the unknown-key check and the descriptions read it. It imports nothing, so reading it costs nothing. The
conduction solve of a cooling study also reads ``small_system_dofs``, ``gpu_solve_min_dofs`` and
``gpu_assembly_min_elements`` of ``fea.studies.inhouse``. A key that starts with ``film_`` and is not here is refused.
"""

from __future__ import annotations

from typing import Any

#: key -> (default, what it does). ``None``: the text says what happens when it is not given.
EXTRA_OPTIONS: dict[str, tuple[Any, str]] = {
    "film_tolerance": (0.05, "Film coefficients are settled when no face temperature moves by more than this between two updates, in K."),
    "film_max_iterations": (50, "Updates of the film coefficients allowed before the run gives up; in a run in time, in each time step."),
    "film_relaxation": (0.8, "Share of each temperature change that is passed on to the next film update (above 0, up to 1); lower it when the films do not settle."),
    "film_band": (True, "Solve twice more with every film at the low and at the high end of its uncertainty, and report the hottest temperature of both; false leaves that check out."),
    "film_holes": ("skip", "What the inside of a hole gets: 'skip' leaves it without cooling; 'external' cools it like the outside of a cylinder of its size, which is a ceiling and is reported with 100 % uncertainty."),
    "critical_reynolds": (None, "Reynolds number at which the flow along a flat face turns turbulent (older name of environment.critical_reynolds). Not given: the value there, 5e5."),
}


def default_of(name: str) -> Any:
    """The default of one key of the table."""
    return EXTRA_OPTIONS[name][0]
