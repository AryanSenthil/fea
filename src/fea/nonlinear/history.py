"""Load histories of the nonlinear driver: loads, temperatures and supports that change over an event, each in its own way.

Without a history every load of a run grows with one load factor. With one, the number the driver runs from 0 to 1 is the
**fraction of the event** (time over duration), and a ``LoadHistory`` says what acts at each fraction: one factor for every
follower load, the thermal strain, and the prescribed displacements. The dead load is the driver's ``f_ext``, given as a
function of the same fraction. The driver never sees seconds.

The rules:

* at fraction 0 the part is unloaded, whatever the histories say there. A share that is not zero at 0 is put on within the
  first increment, however small that one is;
* every corner of a history ends an increment. A peak that an increment steps over would never be applied, and the plastic
  strain would be wrong;
* a **turn** is a corner where a factor starts to go the other way, comes to rest or starts to move. Before the first
  increment after a turn the driver evaluates the tangent again. The tangent of the last iteration is that of plastic
  loading, and what follows is elastic unloading: near collapse the old tangent sends the predictor far off. This changes
  the number of iterations, never the converged answer.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from fea.core.errors import InputError

#: Two fractions of the event this close are the same one when a result or a turn is matched with a corner or with the end of
#: an increment: times are divided by the duration, and lists of times come rounded.
FRACTION_TOL = 1.0e-9
#: Two points of one history must be farther apart than this fraction of the event: the driver cannot end an increment on each.
CLOSEST_POINTS = 1.0e-12
#: Code of an ``InputError`` for a history that does not fit the event or the loads.
HISTORY_MISMATCH = "history_mismatch"
#: Code of an ``InputError`` for a load that is given both to the driver and in the history.
HISTORY_INPUT_TWICE = "history_input_twice"

__all__ = ["CLOSEST_POINTS", "FRACTION_TOL", "HISTORY_INPUT_TWICE", "HISTORY_MISMATCH", "LoadHistory", "PiecewiseLinear", "turning_points"]


def _fractions(values, what: str) -> np.ndarray:
    """``values`` as fractions of the event, each within 0..1."""
    try:
        out = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        out = None
    if out is None or out.ndim != 1 or not np.isfinite(out).all() or np.any(out < 0.0) or np.any(out > 1.0):
        raise InputError(f"{what} must be fractions of the event, finite and within 0 .. 1, got {values!r}", code=HISTORY_MISMATCH,
                         hint="divide the times by the duration of the event")
    return out


@dataclass(frozen=True, eq=False)
class PiecewiseLinear:
    """A value given at rising fractions of the event, linear in between and constant outside.

    At a point it returns the value given there, to the last bit.
    """

    at: np.ndarray  # (m,), rising, within 0..1
    values: np.ndarray  # (m,) factors, or (m, k) vectors

    def __post_init__(self):
        at = _fractions(self.at, "the points of a history")
        try:
            values = np.asarray(self.values, dtype=np.float64)
        except (TypeError, ValueError):
            values = np.full(1, np.nan)
        if at.size == 0 or values.ndim not in (1, 2) or len(values) != at.size or not np.isfinite(values).all():
            raise InputError("a history needs at least one point and one finite value (or one vector) for each point",
                             code=HISTORY_MISMATCH)
        if np.any(np.diff(at) <= CLOSEST_POINTS):
            raise InputError(f"the points of a history must rise, each by more than {CLOSEST_POINTS:g} of the event", code=HISTORY_MISMATCH,
                             hint="a jump is given as a short ramp between two points")
        object.__setattr__(self, "at", at.copy())
        object.__setattr__(self, "values", values.copy())
        self.at.setflags(write=False)
        self.values.setflags(write=False)

    def __call__(self, lam: float) -> float | np.ndarray:
        at, values = self.at, self.values
        k = int(np.searchsorted(at, lam, side="right")) - 1  # the last point at or before ``lam``
        if k < 0:
            out = values[0]
        elif k == at.size - 1 or lam == at[k]:
            out = values[k]
        else:
            share = (lam - at[k]) / (at[k + 1] - at[k])
            out = values[k] + share * (values[k + 1] - values[k])  # exact where nothing changes
        return float(out) if values.ndim == 1 else np.array(out)


@dataclass(frozen=True, eq=False)
class LoadHistory:
    """How the loads of one run change over the event. Everything is a function of the fraction 0..1.

    ``points`` should hold the corners of everything that has a history, the dead load among them: the driver knows only the
    corners of ``follower`` by itself. ``thermal`` and ``held`` must be linear between two of these corners. A result at 0 gives
    no step, since the part is unloaded there.
    """

    points: tuple[float, ...] = ()  # corners: increments end on each
    turns: tuple[float, ...] = ()  # corners at which a factor turns round (``turning_points``); a subset of points
    results: tuple[float, ...] | None = None  # increments end here and only these are kept; None: controls.output_every
    follower: tuple[PiecewiseLinear, ...] = ()  # one factor per follower load, in the order of ``follower``
    thermal: Callable[[float], np.ndarray] | None = None  # strain, in the shapes of ``thermal_strain``
    held: Callable[[float], np.ndarray] | None = None  # u0 of the supports alone, (n_dof,), global axes, m

    def __post_init__(self):
        for name in ("points", "turns", "results"):
            given = getattr(self, name)
            if name != "results" or given is not None:
                object.__setattr__(self, name, tuple(sorted(set(_fractions(given, f"the {name} of a load history").tolist()))))
        object.__setattr__(self, "follower", tuple(self.follower))
        if not all(isinstance(f, PiecewiseLinear) and f.values.ndim == 1 for f in self.follower):
            raise InputError("the history of a follower load must be a PiecewiseLinear with one factor per point", code=HISTORY_MISMATCH)
        for name in ("thermal", "held"):
            if getattr(self, name) is not None and not callable(getattr(self, name)):
                raise InputError(f"'{name}' of a load history must be a function of the fraction of the event", code=HISTORY_MISMATCH)
        astray = [t for t in self.turns if not is_near(t, self.corners)]
        if astray:
            raise InputError(f"the turns {astray} of a load history are not among its points", code=HISTORY_MISMATCH,
                             hint="the turns are those corners at which a factor turns round (turning_points)")

    @cached_property
    def corners(self) -> tuple[float, ...]:
        """Every fraction on which an increment must end because a load has a corner there: ``points`` and those of ``follower``."""
        return tuple(sorted(set(self.points).union(*(f.at.tolist() for f in self.follower))))

    def targets(self, extra: Sequence[float] = ()) -> list[float]:
        """The fractions above 0 on which increments end, rising, the last one 1.

        Corners come first: a result time or a fraction of ``extra`` within ``FRACTION_TOL`` of a corner or of 1 is that one,
        and gives no increment of its own.
        """
        kept = np.ones(1)
        for wanted, tolerance in ((self.corners, CLOSEST_POINTS), (self.results or (), FRACTION_TOL), (extra, FRACTION_TOL)):
            new = [0.0]  # what is this close to the start is the start
            for value in sorted(float(v) for v in wanted):
                if value - new[-1] > tolerance and not is_near(value, kept, tolerance):
                    new.append(value)
            kept = np.sort(np.concatenate([kept, new[1:]]))
        return kept.tolist()


def is_near(value: float, fractions: Sequence[float], tolerance: float = FRACTION_TOL) -> bool:
    """Whether ``value`` is one of the rising ``fractions``, to ``tolerance``."""
    k = bisect_left(fractions, value)
    return any(abs(value - f) <= tolerance for f in fractions[max(k - 1, 0) : k + 1])


def turning_points(factors: Sequence[PiecewiseLinear]) -> tuple[float, ...]:
    """The corners inside the event where the slope of any factor changes its sign, goes to zero or leaves zero.

    Before its first and after its last point a factor is constant, so it leaves or goes to zero slope there. A mere change
    of slope is no turn: loading goes on, and the tangent of the last iteration is the better predictor. A factor with
    vectors turns where any of its components does.
    """
    turns: set[float] = set()
    for factor in factors:
        way = np.sign(np.diff(factor.values.reshape(factor.at.size, -1), axis=0))
        still = np.zeros((1, way.shape[1]))
        before, after = np.vstack([still, way]), np.vstack([way, still])
        turns.update(factor.at[(before != after).any(axis=1)].tolist())
    return tuple(sorted(t for t in turns if CLOSEST_POINTS < t < 1.0 - CLOSEST_POINTS))
