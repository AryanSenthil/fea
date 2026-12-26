"""From the time axis of a study to the load history of the in-house nonlinear driver.

An **event** is a study whose loads follow time: every ``quasi_static`` study, and a ``nonlinear_static`` study in which a load
or a support names an amplitude (``is_event``). It runs from 0 to ``transient.duration`` seconds. The run is static: time only
orders the states, and nothing depends on how fast the loads change. The driver runs the fraction ``time / duration`` from 0 to 1
(``fea.nonlinear.history``) and never sees seconds; this module does the conversion both ways.

The rules, the same as those of the CalculiX path (``fea.ccx.steps_nonlinear``):

* the value of a load or a support at a time is its value in the study times its factor. For temperatures the factor scales
  ``T - reference_temperature`` or ``delta``, so it scales the strain;
* the factor of an item with an amplitude is linear between the points, and constant before the first and after the last one.
  An item without an amplitude grows in proportion to time, to its full value at the end of the event;
* at time zero the part is unloaded. A factor that is not zero there is put on within the first increment, at its value at the
  end of that increment: one that falls from time zero is never applied at its value there (``passed_over`` finds these). The loads together go straight from
  zero to where they are at that end, so the state they give at time zero is passed over unless they all grow from it in proportion
  (``start_left_out``);
* every corner of a used amplitude ends an increment. Results are kept at the times of ``output_times`` of the CalculiX path:
  multiples of ``transient.output_interval``, the corners of every amplitude and the end. A ``nonlinear_static`` event
  without an ``output_interval`` keeps every increment;
* two points at one time (a jump) are refused: a static run cannot take a jump in the middle of an event in smaller pieces.

``problems`` is the one list of what an event cannot have. ``supported`` and the run of ``fea.nonlinear.study`` both ask it.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, NotSupportedError
from fea.core.mesh import Mesh
from fea.core.study import Amplitude, NonlinearOptions, StudySpec, StudyType
from fea.nonlinear.history import (
    CLOSEST_POINTS,
    FRACTION_TOL,
    HISTORY_MISMATCH,
    LoadHistory,
    PiecewiseLinear,
    turning_points,
)

#: Codes of the refusals. Those of the CalculiX path keep the name they have there.
NO_DURATION = "nonlinear_study_not_supported"
NO_TRANSIENT = "no_transient"
BAD_TIME = "bad_time"
EMPTY_AMPLITUDE = "empty_amplitude"
AMPLITUDE_ORDER = "amplitude_order"
UNKNOWN_AMPLITUDE = "unknown_amplitude"
BAD_INCREMENTS = "bad_increments"
BAD_DAMPING = "bad_damping"
EXPLICIT_SCHEME = "explicit_scheme_not_supported"
OUTPUT_EVERY = "history_output_every"
CONFLICT = "conflicting_constraints"
#: Name given to the ramp of the items without an amplitude, in the working copy of the study only.
RAMP = "ramp over the event"
#: The maps of the supports at two times may differ by this in an entry of ``T`` (its columns have length 1).
SAME_MAP_TOL = 1.0e-12
_SLACK = 1.0 + 1.0e-12  # round-off of an increment divided by the duration

__all__ = ["RAMP", "EventLoads", "Timeline", "is_event", "problems", "with_ramps"]


# ------------------------------------------------------------------------------------------ what a study says
def _items(study: StudySpec) -> list[tuple[str, Any]]:
    """The supports and loads that can follow a history, with their paths in the study."""
    groups = (("supports", study.supports), ("loads", study.loads))
    return [(f"{group}[{k}]", item) for group, items in groups for k, item in enumerate(items) if "amplitude" in type(item).model_fields]


def _acts(item: Any, reference_temperature: float) -> bool:
    """Whether a load or a support that can follow a history has a value to scale. One of zero does nothing at any factor."""
    if hasattr(item, "gradient"):  # a temperature that varies in space strains by its difference to the stress-free one
        return item.temperature != reference_temperature or any(item.gradient)
    values = [getattr(item, name) for name in ("ux", "uy", "uz", "vector", "magnitude", "acceleration", "delta") if hasattr(item, name)]
    return not values or bool(np.any(np.concatenate([np.ravel(v) for v in values if v is not None] or [np.zeros(1)])))


def _named(items: Sequence[Any]) -> list[str]:
    """The amplitudes the items name, sorted."""
    return sorted({item.amplitude for item in items if getattr(item, "amplitude", None)})


def is_event(study: StudySpec) -> bool:
    """Whether the loads of a study follow time in this solver (see the module text)."""
    kind = StudyType(study.type)
    return kind is StudyType.QUASI_STATIC or (kind is StudyType.NONLINEAR_STATIC and bool(_named((*study.supports, *study.loads))))


def _is_time(value: Any) -> bool:
    return math.isfinite(float(value)) and float(value) > 0.0


def _increments(study: StudySpec) -> tuple[float, float, float]:
    """The smallest, the first and the largest increment as fractions of the event."""
    options, given = study.nonlinear, study.transient.initial_increment
    first = float(options.initial_increment) if given is None else float(given) / float(study.transient.duration)
    return float(options.min_increment), first, float(options.max_increment)


def _amplitude_problem(amplitude: Amplitude, duration: float | None) -> FeaError | None:
    if not amplitude.points:
        return InputError(f"amplitude '{amplitude.name}' has no points", code=EMPTY_AMPLITUDE, hint="give at least one [time, factor] point")
    points = [(float(t), float(factor)) for t, factor in amplitude.points]
    if not all(math.isfinite(v) for point in points for v in point):
        return InputError(f"amplitude '{amplitude.name}' has a time or a factor that is not finite", code=AMPLITUDE_ORDER,
                          hint="give every point as [time in s, factor]")
    times = [t for t, _ in points]
    closest = CLOSEST_POINTS * duration if duration is not None else 0.0
    if times[0] < 0.0:
        return InputError(f"amplitude '{amplitude.name}' starts before time zero", code=AMPLITUDE_ORDER, hint="the event starts at time zero: shift the points")
    if any(b - a <= closest for a, b in itertools.pairwise(times)):
        return InputError(f"the times of amplitude '{amplitude.name}' must increase", code=AMPLITUDE_ORDER, hint="model a jump as a short ramp")
    return None


def problems(study: StudySpec, *, arc_length: bool = False, output_every: int = 1) -> list[FeaError]:
    """Why the time axis of an event cannot be followed, one error each; empty when it can.

    ``arc_length`` and ``output_every`` are the controls of the run. Supports that contradict each other at some time need the
    mesh: ``Timeline.hold`` raises them.
    """
    if not is_event(study):
        return []
    from fea.nonlinear.arclength import history_refusal  # that module builds on the driver

    out: list[FeaError] = []
    kind, transient = StudyType(study.type), study.transient
    named = _named((*study.supports, *study.loads))
    if transient is None and kind is StudyType.QUASI_STATIC:
        out.append(InputError("a quasi_static study needs 'transient' time options", code=NO_TRANSIENT, hint="give transient.duration, the length of the event in s"))
    elif transient is None:
        out.append(NotSupportedError(
            f"the load history {', '.join(repr(n) for n in named)} is named by a load or support and the study does not say how long the event "
            "is: a nonlinear_static study without transient.duration grows every load together with one load factor", code=NO_DURATION,
            hint="give transient.duration, the length of the event in s"))
    duration = None
    if transient is not None:
        if _is_time(transient.duration):
            duration = float(transient.duration)
        else:
            out.append(InputError(f"the event duration must be positive, got {transient.duration}", code=BAD_TIME, hint="give a positive time in s"))
        if transient.output_interval is not None and not _is_time(transient.output_interval):
            out.append(InputError(f"output_interval must be positive, got {transient.output_interval}", code=BAD_TIME, hint="give a positive time in s"))
        if transient.scheme != "implicit":
            out.append(NotSupportedError(f"the in-house nonlinear solver follows an event with the implicit scheme, and this study asks for '{transient.scheme}'",
                                         code=EXPLICIT_SCHEME,
                                         hint="set transient.scheme to 'implicit', or run the quasi_static study with the explicit engine"))
        if not (float(transient.rayleigh_alpha) >= 0.0 and float(transient.rayleigh_beta) >= 0.0):
            out.append(InputError("Rayleigh damping coefficients must not be negative", code=BAD_DAMPING, hint="give zero or a positive value"))
    # all amplitudes, also those nothing names: their corners are result times (``output_times``)
    out += [problem for amplitude in study.amplitudes if (problem := _amplitude_problem(amplitude, duration)) is not None]
    unknown = sorted(set(named) - {amplitude.name for amplitude in study.amplitudes})
    if unknown:
        out.append(InputError(f"amplitude {', '.join(repr(n) for n in unknown)} is not defined in the study", code=UNKNOWN_AMPLITUDE,
                              hint=f"defined: {', '.join(a.name for a in study.amplitudes) or 'none'}"))
    if duration is not None:
        smallest, first, largest = _increments(study)
        if not (0.0 < smallest <= first * _SLACK and first <= largest * _SLACK and first <= _SLACK):  # the rule of the CalculiX path
            out.append(InputError(
                f"increments must satisfy 0 < smallest ({smallest:g}) <= first ({first:g}) <= largest ({largest:g}), and the first cannot be longer than "
                "the event (all as fractions of it)", code=BAD_INCREMENTS, hint="set initial_increment between the smallest and the largest increment"))
    if arc_length:
        out.append(history_refusal())
    if output_every != 1 and transient is not None and (kind is StudyType.QUASI_STATIC or transient.output_interval is not None):
        out.append(NotSupportedError("nl_output_every cannot be combined with the output times of an event: these say which states are kept",
                                     code=OUTPUT_EVERY, hint="use transient.output_interval"))
    return out


# --------------------------------------------------------------------------------------------- the event itself
def with_ramps(study: StudySpec) -> tuple[StudySpec, str]:
    """A copy in which every load and support without an amplitude names a ramp over the event, and the name of that ramp."""
    taken = {amplitude.name for amplitude in study.amplitudes}
    ramp = next(name for k in itertools.count() if (name := RAMP + "'" * k) not in taken)

    def named(items):
        return [item.model_copy(update={"amplitude": ramp}) if "amplitude" in type(item).model_fields and not item.amplitude else item
                for item in items]

    points = [(0.0, 0.0), (float(study.transient.duration), 1.0)]
    return study.model_copy(update={"supports": named(study.supports), "loads": named(study.loads),
                                    "amplitudes": [*study.amplitudes, Amplitude(name=ramp, points=points)]}), ramp


class Timeline:
    """The time axis of an event that ``problems`` has nothing against.

    ``study`` is a working copy in which every load and support names a history: an item without an amplitude names a ramp over the
    event, so the functions of ``fea.fem`` that take a ``time`` give it the right factor. It is never stored. ``factors``
    holds the histories in use, by name, over the fraction of the event.
    """

    def __init__(self, study: StudySpec):
        self.given = study
        self.type = StudyType(study.type).value
        self.duration = float(study.transient.duration)
        self.used = _named((*study.supports, *study.loads))
        self.study, _ = with_ramps(study)
        self.histories = {path: item.amplitude for path, item in _items(self.study)}
        self.acting = {path for path, item in _items(self.study) if _acts(item, float(study.reference_temperature))}
        points = {amplitude.name: [(float(t), float(v)) for t, v in amplitude.points] for amplitude in self.study.amplitudes}
        self.points = {name: points[name] for name in sorted(set(self.histories.values()))}
        self.factors = {name: self._factor(given) for name, given in self.points.items()}
        self.corners = tuple(sorted({float(t) for factor in self.factors.values() for t in factor.at}))
        self.turns = turning_points(list(self.factors.values()))
        self.results = self._results()
        self.held: Callable[[float], np.ndarray] | None = None  # set by ``hold``
        #: Seconds of the fractions a step can end on, so that a step at 0.3 s says 0.3 and not a product beside it.
        self._seconds = {1.0: self.duration}
        self._seconds.update({t / self.duration: t for given in self.points.values() for t, _ in given if t < self.duration})
        for t in self.output_times:
            self._seconds.setdefault(t / self.duration, t)
        self._known = np.array(sorted(self._seconds))
        self.notes: list[str] = []
        self.options = self._options()
        self._say()

    def _factor(self, points: list[tuple[float, float]]) -> PiecewiseLinear:
        """An amplitude over the fraction of the event. What it does after the end of the event is left out."""
        t, v = np.array(points).T
        at = t / self.duration
        inside = at < 1.0 - FRACTION_TOL  # a point this close to the end is the end
        if inside.all():
            return PiecewiseLinear(at, v)
        return PiecewiseLinear(np.append(at[inside], 1.0), np.append(v[inside], np.interp(self.duration, t, v)))

    def _results(self) -> tuple[float, ...] | None:
        """The fractions at which states are kept; None: every increment. The driver puts one beside a corner on it."""
        self.output_times: list[float] = []
        if self.type == StudyType.NONLINEAR_STATIC.value and self.given.transient.output_interval is None:
            return None
        # the rule both engines follow; the default controls, so that a key of CalculiX changes nothing here
        from fea.ccx.steps_nonlinear import NonlinearControls, output_times

        self.output_times = output_times(self.given, NonlinearControls())
        return tuple(min(t / self.duration, 1.0) for t in self.output_times)

    def _options(self) -> NonlinearOptions:
        """The increments for the driver, as fractions of the event."""
        options, (_, first, _) = self.given.nonlinear, _increments(self.given)
        change: dict[str, Any] = {"initial_increment": min(max(first, float(options.min_increment)), 1.0)}
        needed = 2 * len(self.output_times)
        if options.max_increments < needed:
            change["max_increments"] = needed
            self.notes.append(f"nonlinear.max_increments ({options.max_increments}) was raised to {needed}, twice the number of result times: a smaller "
                              "limit would end the event early")
        return options.model_copy(update=change)

    def _say(self) -> None:
        """Notes on what the time axis means and on what is not used of it."""
        plain = [path for path, name in self.histories.items() if name not in self.used]
        kept = "every converged increment" if self.results is None else f"the states at {len(self.output_times)} times"
        self.notes.insert(0, f"the event lasts {self.duration:.6g} s and is solved without inertia: time only orders the states. Increments end on "
                             f"{sum(t > 0.0 for t in self.corners)} corner(s) of the load histories, and the result holds {kept}")
        if plain:
            self.notes.append(f"{', '.join(plain)} name(s) no amplitude and grow(s) in proportion to time, to the full value at the end of the event")
        there = [path for path, name in self.histories.items() if self.factors[name](0.0) != 0.0]
        if there:
            self.notes.append(f"{', '.join(there)} do(es) not start at zero at time 0: the part is unloaded there, and that share is put on within the "
                              "first increment")
        late = [a.name for a in self.given.amplitudes if a.points[-1][0] > self.duration * (1.0 + FRACTION_TOL)]
        if late:
            self.notes.append(f"amplitude {', '.join(repr(n) for n in late)} has points after the end of the event ({self.duration:.6g} s): they are not used")
        transient = self.given.transient
        if transient.rayleigh_alpha or transient.rayleigh_beta:
            self.notes.append("Rayleigh damping was not used: a static run has no velocities to damp")

    # ------------------------------------------------------------------------------------------ time and factors
    def time(self, fraction: float) -> float:
        """Seconds at a fraction of the event."""
        k = int(np.abs(self._known - fraction).argmin())
        near = float(self._known[k])
        return self._seconds[near] if abs(near - fraction) <= FRACTION_TOL else float(fraction) * self.duration

    def load_factors(self, fraction: float) -> dict[str, float]:
        """The factor of every load and support that can follow a history, by its path in the study."""
        return {path: float(self.factors[name](fraction)) for path, name in self.histories.items()}

    def first_end(self) -> float:
        """The latest fraction at which the first increment of a run from time zero ends."""
        return min(t for t in (float(self.options.initial_increment), *self.corners, *(self.results or ()), 1.0) if t > 0.0)

    def passed_over(self, first: float) -> dict[str, tuple[float, float]]:
        """The items whose factor at time zero the run does not go through, by path: that factor and the one at ``first``, the
        fraction at which the first increment ends. In that increment the factor goes from zero to the second one."""
        out = {}
        for path, name in self.histories.items():
            start, end = float(self.factors[name](0.0)), float(self.factors[name](first))
            if abs(start) > _SLACK * max(math.copysign(1.0, start) * end, 0.0):
                out[path] = (start, end)
        return out

    def start_left_out(self, first: float, standing: Sequence[str] = ()) -> dict[str, tuple[float, float]]:
        """The items to name when the loads and moved supports together do not grow in proportion from time zero to ``first``, the fraction
        at which the first increment ends: their factors at both, by path. Empty when nothing acts at time zero, or when everything grows
        from there by one factor of at least 1: the run then goes through that state on its way. Judged together and not one by one, because
        a load that stays while another one starts to act against it leaves behind a larger state than the run ever sees.

        ``standing`` names what has no history and acts in full from time zero on, as the overlap that a contact starts with: its factors are 1 and 1.
        A constant load beside a ramp that adds to it in the same pattern is named too, although the run ends in the right state there: the factors
        do not say which way the loads act."""
        pairs = {path: (float(self.factors[name](0.0)), float(self.factors[name](first))) for path, name in self.histories.items() if path in self.acting}
        pairs.update({name: (1.0, 1.0) for name in standing})
        start, end = max(pairs.values(), key=lambda pair: abs(pair[0]), default=(0.0, 0.0))
        if start == 0.0:
            return {}
        growth = end / start
        if growth * _SLACK >= 1.0 and all(abs(b - growth * a) <= (_SLACK - 1.0) * max(abs(b), abs(growth * a)) for a, b in pairs.values()):
            return {}
        return {path: pair for path, pair in pairs.items() if pair != (0.0, 0.0)}

    def label(self, steps: Sequence[Any]) -> None:
        """Turn the driver's steps (kind ``increment``, value the fraction) into states at a time, as CalculiX's are."""
        for step in steps:
            fraction = float(step.value)
            seconds = self.time(fraction)
            step.kind, step.value, step.label = "time", seconds, f"time {seconds:.6g} s"
            step.meta.update({"time": seconds, "event_fraction": fraction, "load_factors": self.load_factors(fraction)})

    def marks(self) -> dict[str, dict[str, Any]]:
        """What the history adds to the marks of the loads and of the supports of a stopped run (``fea.nonlinear.restart``)."""
        return {group: {"duration": self.duration, "amplitudes": {name: self.points[name] for name in _named(items)}}
                for group, items in (("loads", self.given.loads), ("supports", self.given.supports))}

    # ------------------------------------------------------------------------------------------------- supports
    def hold(self, mesh: Mesh, build_tied: Callable[[float], Any] | None = None) -> Any:
        """The map of the supports, and ``held`` for the driver where they prescribe a displacement.

        The supports are built at every corner of their histories. In between the prescribed displacements are linear, so supports that
        agree at all corners agree at all times, and the interpolation is exact. ``build_tied(seconds)`` builds the map of a
        study with ties; which nodes follow does not depend on time, so that is done once.
        """
        from fea.fem.constraints import build_constraints

        names = {item.amplitude for item in self.study.supports
                 if any(getattr(item, axis, None) for axis in ("ux", "uy", "uz"))}  # a support that holds at zero does so at any time
        at = sorted({0.0, 1.0}.union(*(self.factors[name].at.tolist() for name in names))) if names else [1.0]
        largest, chosen, first, rows = -1.0, None, None, []
        for fraction in at:
            seconds = self.time(fraction)
            try:
                found = build_constraints(mesh, self.study, time=seconds, require_restraint=build_tied is None)
            except InputError as exc:
                if exc.code != CONFLICT:
                    raise
                raise InputError(f"at {seconds:.6g} s of the event {exc.message}", code=CONFLICT, hint="remove one of them, or give both the same history",
                                 details={**exc.details, "time": seconds}) from exc
            if first is None:
                first = found
            elif found.T.shape != first.T.shape or abs(found.T - first.T).max() > SAME_MAP_TOL:
                raise InputError(f"the supports hold other directions at {seconds:.6g} s than at the start of the event", code=HISTORY_MISMATCH,
                                 hint="a support cannot start or stop to hold within an event")
            u0 = np.asarray(found.u0, dtype=np.float64)
            rows.append((np.flatnonzero(u0), u0[u0 != 0.0]))
            size = float(np.abs(u0).max(initial=0.0))
            if size > largest:
                largest, chosen = size, (seconds, found)
        if largest > 0.0:
            self.held = _held(mesh.n_dof, at, rows)
        return chosen[1] if build_tied is None else build_tied(chosen[0])

    def history(self, loads: EventLoads) -> LoadHistory:
        """What the driver takes, once the supports (``hold``) and the loads are built."""
        return LoadHistory(points=self.corners, turns=self.turns, results=self.results, follower=loads.follower,
                           thermal=loads.thermal if loads.strains else None, held=self.held)


def _held(n_dof: int, at: list[float], rows: list[tuple[np.ndarray, np.ndarray]]) -> Callable[[float], np.ndarray]:
    """The prescribed displacements over the event. Only the degrees of freedom that move are stored for each corner."""
    moved = np.unique(np.concatenate([dofs for dofs, _ in rows]))
    table = np.zeros((len(at), moved.size))
    for k, (dofs, values) in enumerate(rows):
        table[k, np.searchsorted(moved, dofs)] = values
    between = PiecewiseLinear(at, table)

    def held(fraction: float) -> np.ndarray:
        out = np.zeros(n_dof)
        out[moved] = between(fraction)
        return out

    return held


# --------------------------------------------------------------------------------------------------------- loads
class EventLoads:
    """The loads of an event: those of each history at factor 1, and their factors.

    ``groups`` maps the name of a history to the loads that follow it, with ``dead`` (n_dof,), ``turning`` (loads that depend on
    the deformed shape) and ``thermal_strain`` (or None). A thermal strain is one number per element, or one per integration point.
    """

    def __init__(self, n_dof: int, factors: Mapping[str, PiecewiseLinear], groups: Mapping[str, Any]):
        self.n_dof = n_dof
        self._groups = [(factors[name], group) for name, group in groups.items()]
        self.turning = [load for _, group in self._groups for load in group.turning]
        self.follower = tuple(factor for factor, group in self._groups for _ in group.turning)
        strains = [(factor, group.thermal_strain) for factor, group in self._groups if group.thermal_strain is not None]
        by_point = any(strain.ndim == 2 for _, strain in strains)
        self.strains = [(factor, strain[:, None] if by_point and strain.ndim == 1 else strain) for factor, strain in strains]
        if by_point:  # one field of the full shape, so that a sum of constants never comes out narrower
            points = max(strain.shape[1] for _, strain in self.strains)
            self.strains = [(factor, np.broadcast_to(strain, (len(strain), points))) for factor, strain in self.strains]

    def at_start(self, held: Callable[[float], np.ndarray] | None) -> tuple[Callable[[float], np.ndarray], LoadHistory]:
        """The dead load and the history of a run that puts on what acts at time zero, ``held`` of the supports included, in proportion."""
        dead = self.dead(0.0)
        strain = self.thermal(0.0) if self.strains else None
        moved = held(0.0) if held is not None else None
        return (lambda share: share * dead), LoadHistory(
            follower=tuple(PiecewiseLinear([0.0, 1.0], [0.0, factor(0.0)]) for factor in self.follower),
            thermal=None if strain is None else lambda share: share * strain, held=None if moved is None else lambda share: share * moved)

    @property
    def thermal_strain(self) -> bool | None:
        """Not None when a load strains the part by its temperature, as ``_Loads.thermal_strain`` of a run without a history."""
        return True if self.strains else None

    def dead(self, fraction: float) -> np.ndarray:
        """The dead load (n_dof,) at a fraction of the event, N."""
        out = np.zeros(self.n_dof)
        for factor, group in self._groups:
            out += factor(fraction) * group.dead
        return out

    def thermal(self, fraction: float) -> np.ndarray:
        """The thermal strain at a fraction of the event."""
        return sum(factor(fraction) * strain for factor, strain in self.strains)

    def applied(self, u: np.ndarray, fractions: Sequence[float]) -> list[np.ndarray]:
        """Nodal forces (n_nodes, 3) of the mechanical loads on the configuration ``u``, with the factors of each fraction."""
        flat = np.asarray(u, dtype=np.float64).reshape(-1)
        full = [(factor, sum((load.evaluate(flat) for load in group.turning), start=group.dead)) for factor, group in self._groups]
        return [sum((factor(t) * force for factor, force in full), start=np.zeros(self.n_dof)).reshape(-1, 3) for t in fractions]
