"""Read one benchmark target out of a result, and judge it against its tolerance bands.

``evaluate`` turns a ``Target``'s extraction rule into a number from a ``ResultSet`` on its mesh; ``judge``
compares that number with the reference. Nothing here knows a reference value: both come from the case at
run time. A number that cannot be read is returned as ``None`` with the reason, never as a guess.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import FeaError
from fea.core.mesh import Mesh
from fea.core.results import FORCE_SERIES, BodyMean, HistoryValue, ResultSet, ResultStep, ValueAtPoint
from fea.verify.cases.base import Target

log = logging.getLogger(__name__)

#: Result step kinds that are eigen-shapes, not states of the body; "the last step" never means one of these.
SHAPE_STEP_KINDS = ("mode", "buckling_mode")
#: A step asked for by value (load factor, time) must lie this close to it, as a fraction of the largest
#: step value of the run. Wider than output rounding, far narrower than one load increment.
STEP_VALUE_TOLERANCE = 1e-6
#: A probe point that falls just outside a curved mesh is moved to the nearest node when that node is
#: within this fraction of the mesh's bounding-box diagonal.
POINT_SNAP_FRACTION = 1e-6
#: Stress components in the order of the ``(n, 6)`` stress and strain fields.
TENSOR_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx")
VECTOR_COMPONENTS = ("x", "y", "z")
#: Fields a component is read from, by number of columns.
SCALAR_FIELDS = ("temperature", "von_mises", "plastic_strain")


@dataclass(frozen=True)
class NoRule:
    """The extraction of a number no rule can read yet: the target is "not run" and says what it waits for."""

    needs: tuple[str, ...]
    kind: str = "waiting"


@dataclass(frozen=True)
class ReadTarget:
    """A waiting target of an impact case (``fea.verify.cases.waiting``) with a way to read it, or ``NoRule``."""

    waiting: Any
    extraction: Any

    def __getattr__(self, name: str) -> Any:  # name, quantity, value, unit, tolerances, status, basis, citation
        if name.startswith("__") or name == "waiting":
            raise AttributeError(name)
        return getattr(self.waiting, name)


def with_waiting_targets(case: Any) -> Any:
    """A benchmark case as it is; a ``WaitingCase`` as its benchmark case plus its waiting targets.

    A waiting target that carries a request on the result (``ValueAtPoint``, ``BodyMean``) is read by it; one that
    does not stays "not run" with the rules it needs.
    """
    waiting = getattr(case, "waiting_targets", None)
    if waiting is None:
        return case
    extra = [ReadTarget(t, getattr(t, "request", None) or NoRule(tuple(t.needs))) for t in waiting]
    return case.case.model_copy(update={"targets": [*case.case.targets, *extra]})


@dataclass
class Evaluated:
    """One extracted number, or the reason there is none."""

    value: float | None
    reason: str | None = None  # why there is no value
    detail: str | None = None  # how the value was read, when there was a choice


@dataclass
class Judged:
    """A value against its bands."""

    verdict: str  # "pass", "miss", "not_run" or "unconfirmed"
    warn: bool = False  # inside the fail band, outside a warn band
    error: float | None = None  # value - reference, in the target's unit
    relative_error: float | None = None  # signed, None when the reference is zero
    fail_band: float | None = None  # allowed absolute deviation, None when the target has no fail band
    warn_band: float | None = None


@dataclass
class ResultView:
    """A result on its mesh, with what the extraction rules need to read it."""

    mesh: Mesh
    result: ResultSet
    materials: Mapping[int, Any]
    face_ids: Callable[[Sequence[str]], list[int]]  # face names of the case -> CAD face ids
    body_ids: Callable[[Any], list[int]] | None = None  # body selector -> body ids; None: only "all" and ids are known
    fixed_temperature_faces: frozenset[int] = frozenset()
    complete: bool = True  # False when a nonlinear run stopped before its end
    reached: float | None = None  # last converged load factor of a run that stopped
    _locator: Any = field(default=None, repr=False)
    _claimed: set[int] = field(default_factory=set, repr=False)  # flexible mode indices taken by a target

    def locator(self) -> Any:
        if self._locator is None:
            from fea.results.query import PointLocator

            self._locator = PointLocator(self.mesh)
        return self._locator


# --------------------------------------------------------------------------------------- judging
def judge(value: float | None, target: Target) -> Judged:
    """Pass, miss or not run. A target misses when it is outside any of its fail bands. One whose reference is
    unconfirmed gets no such verdict, with or without a value: it is no pass criterion."""
    fail = [t.band(target.value) for t in target.tolerances if t.kind == "fail"]
    warn = [t.band(target.value) for t in target.tolerances if t.kind == "warn"]
    fail_band = min(fail) if fail else None
    warn_band = min(warn) if warn else None
    confirmed = target.status != "unconfirmed"
    if value is None:
        return Judged(verdict="not_run" if confirmed else "unconfirmed", fail_band=fail_band, warn_band=warn_band)
    if not math.isfinite(value):
        return Judged(verdict="miss" if confirmed else "unconfirmed", fail_band=fail_band, warn_band=warn_band)
    error = value - target.value
    relative = error / abs(target.value) if target.value != 0 else None
    if not confirmed:
        return Judged(verdict="unconfirmed", error=error, relative_error=relative, fail_band=fail_band, warn_band=warn_band)
    missed = fail_band is not None and abs(error) > fail_band
    warned = warn_band is not None and abs(error) > warn_band
    return Judged(verdict="miss" if missed else "pass", warn=warned and not missed, error=error, relative_error=relative,
                  fail_band=fail_band, warn_band=warn_band)


# ------------------------------------------------------------------------------------ step choice
def _state_steps(result: ResultSet) -> list[ResultStep]:
    return [s for s in result.steps if s.kind not in SHAPE_STEP_KINDS]


def pick_step(view: ResultView, at: Any, field_name: str) -> tuple[ResultStep | None, str | None]:
    """The step an extraction reads: the last state, or the state whose value is ``at``."""
    source = "stress" if field_name == "von_mises" else field_name
    steps = [s for s in _state_steps(view.result) if source in s.node_fields]
    where = f" at load factor {view.reached:.6g}" if view.reached is not None else ""
    if at == "last":
        if not view.complete:
            return None, f"the run stopped before its end{where}, so there is no final state to read"
        return (steps[-1], None) if steps else (None, f"the result has no '{source}' field")
    wanted = float(at)
    if not view.complete and view.reached is not None and wanted > view.reached:
        return None, f"the run stopped{where}, before step value {wanted:g}"
    if not steps:
        return None, f"the result has no '{source}' field"
    scale = max(abs(float(s.value)) for s in steps) or 1.0
    best = min(steps, key=lambda s: abs(float(s.value) - wanted))
    if abs(float(best.value) - wanted) > STEP_VALUE_TOLERANCE * scale:
        return None, (f"no result at step value {wanted:g}: the nearest is {float(best.value):.6g} "
                      f"(the run wrote {len(steps)} result(s))")
    return best, None


# ---------------------------------------------------------------------------------- field values
def _component(values: np.ndarray, component: str | None, field_name: str) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        if component not in (None, "magnitude"):
            raise FeaError(f"field '{field_name}' is a scalar and has no component '{component}'", code="bad_component")
        return v
    if component == "magnitude":
        return np.linalg.norm(v, axis=1)
    names = TENSOR_COMPONENTS if v.shape[1] == 6 else VECTOR_COMPONENTS
    if component not in names:
        raise FeaError(f"field '{field_name}' has components {', '.join(names)}, not '{component}'", code="bad_component")
    return v[:, names.index(component)]


def nodal_values(step: ResultStep, field_name: str, component: str | None) -> np.ndarray:
    """One number per node for a field component of a step."""
    if field_name == "von_mises":
        from fea.core.results import von_mises

        return np.asarray(von_mises(step.node_fields["stress"]), dtype=np.float64)
    return _component(step.node_fields[field_name], component, field_name)


def _probe(view: ResultView, values: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Interpolated values at points; a point a hair outside a curved boundary is read at the nearest node."""
    from fea.results.query import probe

    out = np.asarray(probe(view.mesh, values, points, locator=view.locator()), dtype=np.float64)
    note = None
    bad = np.flatnonzero(~np.isfinite(out))
    if bad.size:
        lo, hi = view.mesh.bbox()
        reach = POINT_SNAP_FRACTION * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
        for i in bad:
            d = np.linalg.norm(view.mesh.nodes - points[i], axis=1)
            k = int(np.argmin(d))
            if d[k] <= reach and math.isfinite(float(values[k])):
                out[i] = float(values[k])
                note = f"read at the nearest node ({d[k]:.2e} m away): the point lies just outside the curved mesh"
    return out, note


# -------------------------------------------------------------------------------- the extractions
def _point(view: ResultView, ex: Any) -> Evaluated:
    step, why = pick_step(view, ex.at, ex.field)
    if step is None:
        return Evaluated(None, why)
    values = nodal_values(step, ex.field, ex.component)
    out, note = _probe(view, values, np.asarray([ex.point], dtype=np.float64))
    if not math.isfinite(float(out[0])):
        return Evaluated(None, f"the point {tuple(ex.point)} is outside the mesh")
    return Evaluated(float(out[0]), detail=note)


def _line_average(view: ResultView, ex: Any) -> Evaluated:
    step, why = pick_step(view, ex.at, ex.field)
    if step is None:
        return Evaluated(None, why)
    values = nodal_values(step, ex.field, ex.component)
    t = np.linspace(0.0, 1.0, int(ex.samples))[:, None]
    points = np.asarray(ex.start)[None, :] * (1.0 - t) + np.asarray(ex.end)[None, :] * t
    out, note = _probe(view, values, points)
    if not np.isfinite(out).all():
        return Evaluated(None, f"{int((~np.isfinite(out)).sum())} of {out.size} sample points are outside the mesh")
    return Evaluated(float(out.mean()), detail=note)


def _field_extreme(view: ResultView, ex: Any) -> Evaluated:
    step, why = pick_step(view, ex.at, ex.field)
    if step is None:
        return Evaluated(None, why)
    values = nodal_values(step, ex.field, ex.component)
    if ex.faces:
        values = values[view.mesh.face_nodes(view.face_ids(ex.faces))]
    if values.size == 0:
        return Evaluated(None, "no nodes to take the extreme over")
    pick = {"max": np.max, "min": np.min, "max_abs": lambda a: np.max(np.abs(a))}[ex.statistic]
    return Evaluated(float(pick(values)))


def _vector_at(view: ResultView, field_name: str, time: float | None) -> tuple[np.ndarray | None, str | None]:
    """A stored nodal field at a time (linear between the stored steps around it), or the reason there is none."""
    if time is None:
        step, why = pick_step(view, "last", field_name)
        return (None, why) if step is None else (np.asarray(step.node_fields[field_name], dtype=np.float64), None)
    steps = sorted((s for s in _state_steps(view.result) if field_name in s.node_fields), key=lambda s: float(s.value))
    if not steps:
        return None, f"the result has no '{field_name}' field"
    times = np.asarray([float(s.value) for s in steps])
    slack = STEP_VALUE_TOLERANCE * (float(np.abs(times).max()) or 1.0)
    if time < times[0] - slack or time > times[-1] + slack:
        stopped = "" if view.complete else "; the run stopped before its end"
        return None, f"no result at time {time:g} s: the stored steps cover {times[0]:g} to {times[-1]:g} s{stopped}"
    near = int(np.argmin(np.abs(times - time)))
    if abs(times[near] - time) <= slack:
        return np.asarray(steps[near].node_fields[field_name], dtype=np.float64), None
    after = int(np.searchsorted(times, time))
    w = (time - times[after - 1]) / (times[after] - times[after - 1])
    a, b = (np.asarray(steps[i].node_fields[field_name], dtype=np.float64) for i in (after - 1, after))
    return (1.0 - w) * a + w * b, None


def read_selection(view: ResultView, selection: ValueAtPoint | BodyMean) -> Evaluated:
    """One number the way the contract asks for it: a field at a point, or its mass-weighted mean over bodies.

    ``magnitude`` is the length of the vector read, so for a mean it is the length of the mean vector.
    """
    values, why = _vector_at(view, selection.field, selection.time)
    if values is None:
        return Evaluated(None, why)
    note = None
    if selection.kind == "value_at_point":
        columns = values[:, None] if values.ndim == 1 else values
        point = np.asarray([selection.point], dtype=np.float64)
        read = []
        for k in range(columns.shape[1]):
            out, note = _probe(view, columns[:, k], point)
            read.append(float(out[0]))
        found = np.asarray(read)
        if not np.isfinite(found).all():
            return Evaluated(None, f"the point {tuple(selection.point)} is outside the mesh")
    else:
        from fea.fem.loads import body_mean

        found = np.atleast_1d(body_mean(view.mesh, view.materials, values, _bodies(view, selection.bodies)))
    if selection.component is None:
        return Evaluated(float(found[0]), detail=note)
    if selection.component == "magnitude":
        return Evaluated(float(np.linalg.norm(found)), detail=note)
    return Evaluated(float(found[VECTOR_COMPONENTS.index(selection.component)]), detail=note)


def _bodies(view: ResultView, selector: Any) -> list[int] | None:
    if selector.by == "all":
        return None
    if view.body_ids is not None:
        return list(view.body_ids(selector))
    if selector.by == "id":
        return list(selector.ids)
    raise FeaError("the bodies are named, and this view cannot look names up", code="names_not_resolved")


def mode_frequencies(result: ResultSet) -> list[float]:
    """Natural frequencies of the mode steps in Hz, ascending."""
    return sorted(float(s.value) for s in result.steps if s.kind == "mode")


def _mode_frequency(view: ResultView, ex: Any, target: Target) -> Evaluated:
    freqs = mode_frequencies(view.result)
    if not freqs:
        return Evaluated(None, "the result has no mode steps")
    flexible = freqs[ex.rigid_modes:]
    if ex.match == "index":
        i = ex.mode - 1
        if i >= len(flexible):
            return Evaluated(None, f"mode {ex.mode} was not computed: {len(flexible)} flexible mode(s) "
                                   f"after {ex.rigid_modes} rigid one(s)")
        view._claimed.add(i)
        return Evaluated(flexible[i], detail=f"mode {ex.rigid_modes + ex.mode} of the run")
    limit = min(len(flexible), ex.search_modes or len(flexible))
    free = [i for i in range(limit) if i not in view._claimed]
    if not free:
        return Evaluated(None, f"every one of the first {limit} flexible modes is already matched to a target")
    i = min(free, key=lambda k: abs(flexible[k] - target.value))
    view._claimed.add(i)
    return Evaluated(flexible[i], detail=f"nearest unclaimed mode: mode {ex.rigid_modes + i + 1} of the run")


def _rigid_mode_count(view: ResultView, ex: Any) -> Evaluated:
    freqs = mode_frequencies(view.result)
    if not freqs:
        return Evaluated(None, "the result has no mode steps")
    return Evaluated(float(sum(1 for f in freqs if f < ex.max_frequency)))


def _buckling_factor(view: ResultView, ex: Any) -> Evaluated:
    factors = sorted(float(s.value) for s in view.result.steps if s.kind == "buckling_mode" and float(s.value) > 0.0)
    if len(factors) < ex.mode:
        return Evaluated(None, f"buckling mode {ex.mode} was not computed: {len(factors)} positive factor(s)")
    return Evaluated(factors[ex.mode - 1])


def _reaction(view: ResultView, ex: Any) -> Evaluated:
    from fea.results.query import face_resultant

    step, why = pick_step(view, ex.at, "reaction_force")
    if step is None:
        return Evaluated(None, why)
    force = np.asarray(face_resultant(view.mesh, step.node_fields["reaction_force"], view.face_ids(ex.faces))["force"],
                       dtype=np.float64)
    if ex.component == "magnitude":
        return Evaluated(float(np.linalg.norm(force)))
    return Evaluated(float(force[VECTOR_COMPONENTS.index(ex.component)]))


def _heat_flow(view: ResultView, ex: Any) -> Evaluated:
    """Heat into the body through faces: the support's nodal heat on a fixed-temperature face, else the flux integral."""
    from fea.results.query import face_flux

    ids = view.face_ids(ex.faces)
    steps = [s for s in _state_steps(view.result) if "temperature" in s.node_fields]
    if not steps:
        return Evaluated(None, "the result has no temperature step")
    step = steps[-1]
    if set(ids) <= view.fixed_temperature_faces and "reaction_heat" in step.node_fields:
        heat = np.asarray(step.node_fields["reaction_heat"], dtype=np.float64)
        return Evaluated(float(heat[view.mesh.face_nodes(ids)].sum()),
                         detail="sum of the nodal heat the fixed temperature supplies on the face")
    if "heat_flux" not in step.node_fields:
        return Evaluated(None, "the result has no heat_flux field to integrate over the face")
    outward = face_flux(view.mesh, step.node_fields["heat_flux"], ids)
    return Evaluated(-float(outward), detail="minus the surface integral of the recovered nodal heat flux over the face")


def _total_mass(view: ResultView) -> Evaluated:
    summary = view.result.summary
    for key in ("total_mass", "mass"):
        value = summary.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return Evaluated(float(value), detail=f"the solver's own number (summary['{key}'])")
    from fea.results.query import mass_and_centroid

    mass = float(mass_and_centroid(view.mesh, view.materials)["mass"])
    return Evaluated(mass, detail="density times mesh volume, computed by the harness: this result carries no total mass")


def _limit_load(view: ResultView, ex: Any) -> Evaluated:
    if view.complete:
        return Evaluated(float(ex.reference), detail="the run carried the whole applied load without stopping: "
                                                      "this is a lower bound, no collapse was found")
    if view.reached is None:
        return Evaluated(None, "the run stopped but reports no last converged load factor")
    return Evaluated(float(view.reached) * float(ex.reference),
                     detail=f"last converged load factor {view.reached:.6g} times the applied load")


def evaluate(target: Target, view: ResultView) -> Evaluated:
    """The number ``target`` asks for, read from ``view``; ``value`` is None with a reason when it cannot be read."""
    ex = target.extraction
    try:
        if ex.kind == "point":
            return _point(view, ex)
        if ex.kind == "line_average":
            return _line_average(view, ex)
        if ex.kind == "field_extreme":
            return _field_extreme(view, ex)
        if ex.kind == "mode_frequency":
            return _mode_frequency(view, ex, target)
        if ex.kind == "rigid_mode_count":
            return _rigid_mode_count(view, ex)
        if ex.kind == "buckling_factor":
            return _buckling_factor(view, ex)
        if ex.kind == "reaction_resultant":
            return _reaction(view, ex)
        if ex.kind == "heat_flow":
            return _heat_flow(view, ex)
        if ex.kind == "total_mass":
            return _total_mass(view)
        if ex.kind == "limit_load":
            return _limit_load(view, ex)
        if ex.kind == "waiting":
            return Evaluated(None, f"waiting: no extraction rule yet for {', '.join(ex.needs)}")
        if ex.kind in ("value_at_point", "body_mean"):  # the contract's own two requests
            return read_selection(view, ex)
        if ex.kind == "history":
            return read_history(view, ex)
        if ex.kind == "combined":
            return read_combined(view, ex)
    except FeaError as exc:
        return Evaluated(None, f"could not be read: {exc.message}")
    except (KeyError, IndexError, ValueError) as exc:
        log.warning("target %s could not be read: %r", target.name, exc)
        return Evaluated(None, f"could not be read: {type(exc).__name__}: {exc}")
    return Evaluated(None, f"the harness has no rule for extraction kind '{ex.kind}'")


def evaluation_order(targets: Sequence[Target]) -> list[Target]:
    """Targets in the order they must be read: modes matched by number claim theirs before modes matched by value."""
    def key(t: Target) -> tuple[int, int]:
        ex = t.extraction
        late = ex.kind == "mode_frequency" and ex.match == "nearest"
        return (1 if late else 0, getattr(ex, "mode", 0) if late else 0)

    return sorted(targets, key=key)


# ------------------------------------------------------------------------------- recorded histories
@dataclass
class _Series:
    """One number per record of a dynamic run."""

    time: np.ndarray
    values: np.ndarray
    impulse: np.ndarray | None = None  # of a force: its time integral since the start, summed by the solver in every step
    carried: np.ndarray | None = None  # of a force: whether it was at work at the record or at any time since the one before


def _force_series(view: ResultView, ask: HistoryValue) -> _Series:
    """A contact force from ``summary["contact_history"]``: one wall or pair, or the sum of all."""
    kind = ask.series.removesuffix("_force")
    history = view.result.summary.get("contact_history")
    if not history:
        raise FeaError("the run recorded no contact (no summary['contact_history'])", code="no_history")
    rows = (view.result.summary.get("contact") or {}).get(f"{kind}s") or []
    if not rows:
        raise FeaError(f"the run has no contact {kind}", code="no_history")
    names = [row["name"] for row in rows]
    if ask.of is None:
        columns = list(range(len(rows)))
    elif isinstance(ask.of, int) and 0 <= ask.of < len(rows):
        columns = [ask.of]
    elif ask.of in names:
        columns = [names.index(ask.of)]
    else:
        raise FeaError(f"the run has no contact {kind} {ask.of!r}; it has {', '.join(names)}", code="no_history")
    silent = [rows[k]["why_no_force"] for k in columns if rows[k].get("why_no_force")]
    if silent:
        raise FeaError(f"no force was recorded: {silent[0]}", code="no_history")
    force = np.asarray(history[ask.series], dtype=np.float64)[:, columns]
    carried = force.any(axis=(1, 2))
    impulse = history.get(f"{kind}_impulse")
    if impulse is not None:
        impulse = np.asarray(impulse, dtype=np.float64)[:, columns]
        carried[1:] |= np.diff(impulse, axis=0).any(axis=(1, 2))
        impulse = impulse.sum(axis=1)
    force = force.sum(axis=1)
    if ask.component == "magnitude":
        return _Series(np.asarray(history["time"], dtype=np.float64), np.linalg.norm(force, axis=1), carried=carried)
    axis = VECTOR_COMPONENTS.index(ask.component)
    return _Series(np.asarray(history["time"], dtype=np.float64), force[:, axis], None if impulse is None else impulse[:, axis], carried)


def _energy_series(view: ResultView, ask: HistoryValue) -> _Series:
    """An energy of the whole model from ``summary["energy_history"]``, or of one body from ``summary["body_energy_history"]``.

    The second holds, per body id (as text), the lists ``kinetic`` and ``internal`` at the times of the first.
    """
    summary = view.result.summary
    history = summary.get("contact_history" if ask.series == "max_penetration" else "energy_history")
    if not history:
        raise FeaError(f"the run recorded no '{ask.series}'", code="no_history")
    time, held = np.asarray(history["time"], dtype=np.float64), history
    if ask.of is not None:
        from fea.core.geometry import BodiesById, BodiesByName

        stored = summary.get("body_energy_history")
        if not stored:
            raise FeaError("the run stores energies of the whole model only: summary['body_energy_history'] is missing", code="no_history")
        ids = _bodies(view, BodiesById(ids=[ask.of]) if isinstance(ask.of, int) else BodiesByName(names=[ask.of]))
        held = stored[str(ids[0])]
    keys = ("kinetic", "internal") if ask.series == "mechanical" else (ask.series,)
    missing = [key for key in keys if held.get(key) is None]
    if missing:
        raise FeaError(f"the run recorded no '{missing[0]}'", code="no_history")
    return _Series(time, np.sum([np.asarray(held[key], dtype=np.float64) for key in keys], axis=0))


def _selection_series(view: ResultView, selection: ValueAtPoint | BodyMean) -> _Series:
    """A value at a point or a body mean at every stored step that has its field."""
    times = sorted(float(s.value) for s in _state_steps(view.result) if selection.field in s.node_fields)
    if not times:
        raise FeaError(f"the result has no '{selection.field}' field", code="no_history")
    values = []
    for time in times:
        got = read_selection(view, selection.model_copy(update={"time": time}))
        if got.value is None:
            raise FeaError(got.reason or "a step could not be read", code="no_history")
        values.append(got.value)
    return _Series(np.asarray(times), np.asarray(values))


def _crossing(time: np.ndarray, size: np.ndarray, level: float, inner: int, outer: int) -> float:
    """When the size passes ``level`` between record ``inner`` (above it) and ``outer`` (not above it), on a straight line."""
    share = (size[inner] - level) / (size[inner] - size[outer])
    return float(time[inner] + share * (time[outer] - time[inner]))


def read_history(view: ResultView, ask: HistoryValue) -> Evaluated:
    """One number from a recorded history (see ``fea.core.results.HistoryValue``).

    The mean and the impulse of a force come from the impulse the solver summed in every step when the run stored it, so a
    chattering contact is not sampled; otherwise from the trapezoids of the records. The first and the last contact are
    records: each is late by up to one record interval. Other crossings of a level lie on the line between two records.
    """
    if not isinstance(ask.series, str):
        series = _selection_series(view, ask.series)
    elif ask.series in FORCE_SERIES:
        series = _force_series(view, ask)
    else:
        series = _energy_series(view, ask)
    time, values = series.time, series.values
    if ask.until is None and not view.complete:
        return Evaluated(None, "the run stopped before its end, so its history is not whole")
    start, end = float(time[0]) if ask.since is None else ask.since, float(time[-1]) if ask.until is None else ask.until
    slack = STEP_VALUE_TOLERANCE * (float(np.abs(time).max()) or 1.0)
    if start < time[0] - slack or end > time[-1] + slack:
        return Evaluated(None, f"the records cover {time[0]:g} to {time[-1]:g} s, not {start:g} to {end:g} s")
    inside = np.flatnonzero((time >= start - slack) & (time <= end + slack))
    if inside.size == 0:
        return Evaluated(None, f"no record lies between {start:g} and {end:g} s")
    spacing = f"{inside.size} records" + (f", {float(np.median(np.diff(time[inside]))):.3g} s apart" if inside.size > 1 else "")

    if ask.reduce == "last":
        return Evaluated(float(np.interp(end, time, values)), detail=f"at {end:.6g} s")
    if ask.reduce in ("max", "min", "time_of_max", "time_of_min"):
        k = inside[int((np.argmax if ask.reduce.endswith("max") else np.argmin)(values[inside]))]
        if ask.reduce.startswith("time"):
            return Evaluated(float(time[k]), detail=f"the value there is {values[k]:.6g}; {spacing}")
        return Evaluated(float(values[k]), detail=f"at {time[k]:.6g} s; {spacing}")
    if ask.reduce in ("mean", "impulse"):
        if series.impulse is not None:
            total = float(np.interp(end, time, series.impulse) - np.interp(start, time, series.impulse))
            how = "from the impulse the solver summed"
        else:
            at = np.unique(np.concatenate([[start], time[inside], [end]]))
            total, how = float(np.trapezoid(np.interp(at, time, values), at)), f"trapezoids over {spacing}"
        if ask.reduce == "impulse":
            return Evaluated(total, detail=how)
        return Evaluated(total / (end - start), detail=how) if end > start else Evaluated(None, "a mean needs a stretch of time")

    size = np.abs(values)
    touch = ask.level == 0.0 and series.carried is not None
    above = inside[series.carried[inside] if touch else size[inside] > ask.level]
    if above.size == 0:
        return Evaluated(None, "there was no contact in this time" if touch else f"the size never exceeds {ask.level:g} in this time")
    first, last = int(above[0]), int(above[-1])
    begins, ends = float(time[first]), float(time[last])
    if not touch and first > inside[0]:
        begins = _crossing(time, size, ask.level, first, first - 1)
    if not touch and last < inside[-1]:
        ends = _crossing(time, size, ask.level, last, last + 1)
    note = spacing if ask.reduce == "first_time" or last < inside[-1] else f"{spacing}; not over yet at the last of them"
    return Evaluated({"first_time": begins, "last_time": ends, "duration": ends - begins}[ask.reduce], detail=note)


def read_combined(view: ResultView, ask: Any) -> Evaluated:
    """``(of - minus) / over`` of single readings (see ``fea.verify.cases.base.Combined``)."""
    numbers = []
    for part, default in ((ask.of, 0.0), (ask.minus, 0.0), (ask.over, 1.0)):
        if part is None or isinstance(part, float):
            numbers.append(default if part is None else part)
            continue
        got = read_selection(view, part)
        if got.value is None:
            return got
        numbers.append(got.value)
    of, minus, over = numbers
    if over == 0.0:
        return Evaluated(None, "the number to divide by is zero")
    return Evaluated((of - minus) / over)
