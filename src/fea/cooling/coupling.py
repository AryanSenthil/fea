"""Couple film coefficients to a thermal solve: solve, re-evaluate the films at the new temperatures, repeat.

In time the same is done inside every time step (``march_film``), so the films are those of the end of the step.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from fea.cooling.correlations import STEFAN_BOLTZMANN
from fea.cooling.extras import default_of
from fea.cooling.gaps import find_gaps
from fea.cooling.model import CoolingConditions, Environment, conditions_for_faces
from fea.core.errors import ConvergenceError, InputError
from fea.core.geometry import GeometryModel
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Check
from fea.core.study import Convection, Radiation, StudySpec

# The three values below are written in ``fea.cooling.extras``, the table of the options a study can set.
#: Settled when no face's mean temperature differs from the one its film was evaluated at by more than this, K.
FILM_TOLERANCE_K = default_of("film_tolerance")
FILM_MAX_ITERATIONS = default_of("film_max_iterations")
#: Share of each temperature update that is applied. 0.8 is the optimum when h grows with dT^(1/4).
FILM_RELAXATION = default_of("film_relaxation")

SolveThermal = Callable[[list[Convection | Radiation]], Mapping[int, float]]
Reevaluate = Callable[[Mapping[int, float]], CoolingConditions]


@dataclass(frozen=True)
class FilmIteration:
    """The settled films and the mean face temperatures of the last solve."""

    cooling: CoolingConditions
    surface_temperatures: dict[int, float]  # K
    iterations: int  # number of thermal solves
    history: list[float] = field(default_factory=list)  # largest change per iteration, K
    check: Check | None = None


def film_reevaluator(model: GeometryModel, face_ids: Iterable[int], environment: Environment, **options: Any) -> Reevaluate:
    """A function from face temperatures to conditions, for ``iterate_film``. Options go to ``conditions_for_faces``."""
    ids = list(face_ids)
    if "gaps" not in options:  # once, not at every update; a caller with the mesh has found them on it
        options["gaps"] = find_gaps(model)
    return lambda temperatures: conditions_for_faces(model, ids, environment, surface_temperature_guess=temperatures, **options)


def iterate_film(
    solve_thermal: SolveThermal, initial_conditions: CoolingConditions, reevaluate: Reevaluate, *,
    tolerance: float = FILM_TOLERANCE_K, max_iterations: int = FILM_MAX_ITERATIONS, relaxation: float = FILM_RELAXATION,
    on_iteration: Callable[[int, float], None] | None = None,
) -> FilmIteration:
    """Alternate thermal solves and film updates until the surface temperatures settle.

    ``solve_thermal(conditions)`` returns the mean temperature [K] of every cooled face; ``reevaluate(temperatures)``
    returns new conditions (see ``film_reevaluator``). ``on_iteration(number, change)`` is called after each solve.
    Raises ``ConvergenceError`` with the history if it does not settle.
    """
    if not 0.0 < relaxation <= 1.0 or tolerance <= 0.0 or max_iterations < 1:
        raise InputError("relaxation must be in (0, 1], tolerance positive and max_iterations at least 1", code="bad_value")
    cooling = initial_conditions
    guess = dict(cooling.surface_temperatures)
    if not guess:
        raise InputError("initial_conditions carry no surface temperatures to start from", code="missing_value")
    history: list[float] = []
    for iteration in range(1, max_iterations + 1):
        solved = solve_thermal(cooling.conditions)
        lost = [i for i in guess if i not in solved]
        if lost:
            raise InputError(f"the thermal solve returned no temperature for face {lost[0]}", code="missing_value")
        temperatures = {i: float(solved[i]) for i in guess}
        change = max(abs(temperatures[i] - guess[i]) for i in guess)
        if not math.isfinite(change):
            raise ConvergenceError("the thermal solve returned a temperature that is not a number", details={"history": history})
        history.append(change)
        if on_iteration is not None:
            on_iteration(iteration, change)
        if change <= tolerance:
            check = Check(name="film_iteration", status="pass", value=change, limit=tolerance,
                          message=f"film coefficients settled after {iteration} thermal solves (last change {change:.2g} K)")
            return FilmIteration(cooling, temperatures, iteration, history, check)
        guess = {i: guess[i] + relaxation * (temperatures[i] - guess[i]) for i in guess}
        cooling = reevaluate(guess)
    raise ConvergenceError(
        f"film coefficients did not settle in {max_iterations} iterations (last change {history[-1]:.3g} K)",
        hint="lower the relaxation, start from a closer temperature, or loosen the tolerance", details={"history": history},
    )


class StudyThermalSolve:
    """``solve_thermal`` for ``iterate_film`` on a real mesh, using the platform's steady conduction solver.

    The study's own thermal conditions (heat sources, fixed temperatures) are assembled once and kept; each call
    only rebuilds the film and radiation terms of the cooled faces. ``exposed`` marks the triangles of
    ``mesh.tris`` that touch the fluid (default: all); the rest of a cooled face gets nothing. It may also give the
    share of each triangle that touches the fluid, between 0 and 1: a triangle that another part covers in part is
    cooled over its open share, spread evenly over the triangle. The study's contacts between meshes that share no
    nodes pass heat as ``fea.fem.thermal.assemble_thermal`` puts them in. ``solve(A, b)`` is
    the linear solver. After a call ``temperature`` holds the nodal field [K] and ``system`` the assembled system.
    ``tolerance`` [K] is how closely radiation is solved while the films still change (default: to round-off, always);
    then call ``finish`` once at the end. ``conductivity`` is the conductivity matrix of the mesh when the caller has
    it already (assembled on a GPU); without it the matrix is assembled here, on the CPU.
    """

    def __init__(self, mesh: Mesh, study: StudySpec, materials: dict[int, Material], face_ids: Iterable[int], *,
                 exposed: np.ndarray | None = None, solve: Callable[..., np.ndarray] | None = None, rule_points: int | None = None,
                 tolerance: float | None = None, conductivity: Any = None):
        from fea.fem import thermal
        from fea.fem.elemgeom import tri_geometry
        from fea.fem.shape import tri_rule_degree

        self._thermal, self._mesh, self._solve, self._tolerance = thermal, mesh, solve, tolerance
        self._ids = np.unique(np.asarray(list(face_ids), dtype=np.int64))
        chosen = np.isin(mesh.tri_face, self._ids)
        share = None if exposed is None else np.asarray(exposed, dtype=np.float64)
        if share is not None:
            chosen &= share > 0.0
        self._tris = mesh.tris[chosen]
        self._owner = np.searchsorted(self._ids, mesh.tri_face[chosen])
        self._shape, self._weight, _, _ = tri_geometry(mesh.nodes, self._tris, *tri_rule_degree(thermal.SURFACE_RULE_DEGREE))
        if share is not None and (share[chosen] < 1.0).any():
            self._weight = self._weight * share[chosen][:, None]
        self._area = self._per_face(self._weight)
        if not (self._area > 0.0).all():
            raise InputError(f"face {self._ids[np.argmin(self._area)]} has no surface that touches the fluid", code="empty_selection")
        self._own = thermal.assemble_thermal(mesh, study, materials, rule_points=rule_points or thermal.CONDUCTIVITY_RULE_POINTS,
                                             conductivity=conductivity)
        reached = (thermal.floating_bodies(mesh, np.unique(self._tris).astype(np.int64), self._own.contact_links())
                   if self._own.floating_bodies else [])
        self._floating = sorted(set(self._own.floating_bodies) & set(reached))
        self._film = self._film_source = np.zeros(self._ids.size)
        self._radiating: dict[float, np.ndarray] = {}
        self.temperature: np.ndarray | None = None
        self.system: Any = None

    def _per_face(self, at_points: np.ndarray) -> np.ndarray:
        """Sums of (triangle, point) values over each face."""
        return np.bincount(self._owner, weights=at_points.sum(axis=1), minlength=self._ids.size)

    @property
    def area(self) -> dict[int, float]:
        """Area in contact with the fluid per face, m^2."""
        return dict(zip(self._ids.tolist(), self._area.tolist(), strict=True))

    def __call__(self, conditions: list[Convection | Radiation]) -> dict[int, float]:
        start = self.apply(conditions)
        close = self._thermal.NEWTON_TOLERANCE if self._tolerance is None else self._tolerance / float(start.max())
        self.temperature = self._thermal.solve_steady(self.system, solve=self._solve, initial=start, tolerance=close)
        return self._means()

    def apply(self, conditions: list[Convection | Radiation]) -> np.ndarray:
        """Put these films and this radiation on the cooled faces: ``system`` then holds them, and nothing is solved.

        Returns the temperatures radiation is linearised at: the last field, or the warmest ambient before any.
        """
        thermal, n = self._thermal, self._mesh.n_nodes
        film, source = np.zeros(self._ids.size), np.zeros(self._ids.size)
        radiating: dict[float, np.ndarray] = {}
        for c in conditions:
            where = np.searchsorted(self._ids, c.faces.ids)
            if isinstance(c, Convection):
                film[where] += c.coefficient
                source[where] += c.coefficient * c.ambient_temperature
            else:
                radiating.setdefault(float(c.ambient_temperature), np.zeros(self._ids.size))[where] += c.effective_emissivity
        self._film, self._film_source, self._radiating = film, source, radiating

        def scaled(per_face: np.ndarray) -> np.ndarray:
            return per_face[self._owner][:, None] * self._weight

        H = thermal.surface_matrix(n, self._tris, self._shape, scaled(film))
        f = thermal.surface_vector(n, self._tris, self._shape, scaled(source))
        ids, index = tuple(self._ids.tolist()), len(self._own.terms)
        terms = [*self._own.terms, thermal.ThermalTerm("convection", index, ids, f=f, H=H)]
        for ambient, emissivity in radiating.items():  # the emissivity goes into the weights, so one surface holds them all
            surface = thermal.RadiationSurface(self._tris, self._shape, scaled(emissivity), 1.0, ambient)
            terms.append(thermal.ThermalTerm("radiation", index + 1, ids, radiation=surface))
        K, load = self._own.K_linear + H, self._own.f_linear + f
        start = self.temperature
        if start is None:
            start = np.full(n, max(c.ambient_temperature for c in conditions))
        self.system = replace(
            self._own, K=K, f=load, K_linear=K, f_linear=load, nonlinear=self._own.nonlinear or bool(radiating), terms=terms,
            floating_bodies=self._floating, temperature=start, notes=list(self._own.notes), stats={},
        )
        return start

    def finish(self) -> dict[int, float]:
        """Solve the last system to round-off, so that its heat balance closes."""
        if self.system.nonlinear and self._tolerance is not None:
            self.temperature = self._thermal.solve_steady(self.system, solve=self._solve, initial=self.temperature)
        return self._means()

    def _means(self) -> dict[int, float]:
        means = self._per_face(self._weight * self._at_points()) / self._area
        return dict(zip(self._ids.tolist(), means.tolist(), strict=True))

    def _at_points(self) -> np.ndarray:
        return self.temperature[self._tris] @ self._shape.T

    def heat_leaving(self) -> dict[int, tuple[float, float]]:
        """Heat each face gave off in the last solve, W: by convection and by radiation."""
        T = self._at_points()
        convection = self._per_face((self._film[self._owner][:, None] * T - self._film_source[self._owner][:, None]) * self._weight)
        radiation = np.zeros(self._ids.size)
        for ambient, emissivity in self._radiating.items():
            radiation += self._per_face(emissivity[self._owner][:, None] * STEFAN_BOLTZMANN * (T**4 - ambient**4) * self._weight)
        return {int(i): (float(c), float(r)) for i, c, r in zip(self._ids, convection, radiation, strict=True)}


# ------------------------------------------------------------------ in time
@dataclass(frozen=True)
class FilmMarch:
    """How the films were settled over the time steps of a run in time."""

    dt: float  # the time step, s
    n_steps: int
    solves: list[int]  # thermal solves of each time step
    changes: list[float]  # last change of the face temperatures in each time step, K
    check: Check


class StudyThermalStep:
    """``solve_thermal`` for ``iterate_film`` over one backward-Euler time step of the model of a ``StudyThermalSolve``.

    ``capacity`` is the heat capacity matrix [J/K] and ``initial`` the temperatures at ``time`` [K], one number or one
    per node. Fixed temperatures hold from the start, as in ``fea.fem.thermal.solve_transient``, which takes every
    step here. ``open(dt)`` begins a step from the temperatures reached so far. Each call then solves that one step
    with the conditions it is given, always from the same start, so the films can be settled inside the step. After
    a call ``temperature`` is the field at the end of the step, ``previous`` the one it started from, ``time`` its
    end and ``system`` its equations, with every power that follows a load history at its value at the end.
    One march at a time can use a ``StudyThermalSolve``: the temperatures reached are kept in it.
    """

    def __init__(self, steady: StudyThermalSolve, capacity: Any, initial: np.ndarray | float, *, time: float = 0.0):
        own = steady._own
        if capacity.shape != (own.n, own.n):
            raise InputError(f"capacity matrix must be ({own.n}, {own.n}), got {capacity.shape}", code="bad_shape")
        start = np.broadcast_to(np.asarray(initial, dtype=np.float64), (own.n,)).copy()
        if not (np.isfinite(start).all() and (start > 0.0).all()):
            raise InputError("the temperatures a run in time starts from must be positive kelvin", code="bad_value")
        start[own.fixed] = own.fixed_values
        self.steady, self.capacity = steady, capacity
        steady.temperature = self.previous = start
        self.time, self.dt, self._from = float(time), 0.0, float(time)
        self.system: Any = None
        #: Largest relative residual of a step's equations so far, and the radiation iterations of all solves.
        self.stats: dict[str, Any] = {"max_residual": 0.0, "newton_iterations": 0}

    @property
    def temperature(self) -> np.ndarray:
        """The nodal temperatures reached, K: of the last solve, or of the start before any."""
        return self.steady.temperature

    def face_temperatures(self) -> dict[int, float]:
        """Mean temperature of every cooled face in ``temperature``, K."""
        return self.steady._means()

    def open(self, dt: float, *, end: float | None = None) -> None:
        """Begin a step of ``dt`` seconds from the temperatures reached so far. ``end`` is the time it ends at, for a
        caller that counts the steps itself and wants no rounding to add up; default: the time reached plus ``dt``."""
        if not (math.isfinite(dt) and dt > 0.0):
            raise InputError(f"time step must be positive, got {dt}", code="invalid_input")
        self.previous, self._from, self.dt = self.steady.temperature, self.time, float(dt)
        self.time = self._from + self.dt if end is None else float(end)

    def __call__(self, conditions: list[Convection | Radiation]) -> dict[int, float]:
        steady = self.steady
        steady.temperature, self.system = self._end(conditions, self.previous)
        return steady._means()

    def _end(self, conditions: list[Convection | Radiation], start: np.ndarray) -> tuple[np.ndarray, Any]:
        """The temperatures at the end of the open step from ``start`` with these conditions, and the equations they solve."""
        from fea.fem import thermal

        if not self.dt > 0.0:
            raise InputError("open a time step before solving it", code="missing_value")
        steady = self.steady
        steady.apply(conditions)
        now = steady.system.at_time(self.time)
        if now.time_dependent:  # the powers are now those of the end of the step, where backward Euler wants them
            now = replace(now, terms=[replace(t, history=None) for t in now.terms])
        result = thermal.solve_transient(now, self.capacity, initial=start, duration=self.dt, dt=self.dt,
                                         solve=steady._solve, start_time=self._from)
        steady.system = now
        self.stats["max_residual"] = max(self.stats["max_residual"], float(result.stats["max_residual"]))
        self.stats["newton_iterations"] += int(result.stats.get("newton_iterations", 0))
        return result.temperatures[-1].copy(), now

    def beside(self, conditions: list[Convection | Radiation], start: np.ndarray) -> np.ndarray:
        """Where the open step ends from other temperatures ``start`` with other ``conditions``.

        This follows a second history beside the one of the march, for example the same part with every film at one
        end of its uncertainty. The march is left as it is: its temperatures, its equations and the heat its faces give off.
        """
        steady = self.steady
        kept = steady._film, steady._film_source, steady._radiating, steady.system
        try:
            return self._end(conditions, start)[0]
        finally:
            steady._film, steady._film_source, steady._radiating, steady.system = kept

    def histories(self) -> list[Any]:
        """The study's own heat sources that follow a load history, with the history (``fea.fem.thermal.ThermalTerm``).
        ``system`` holds them at their value at the end of the step, without it."""
        return [t for t in self.steady._own.terms if t.history is not None]

    def rate(self) -> np.ndarray:
        """Rate of change of the temperatures over the step, K/s, as backward Euler takes it."""
        return (self.steady.temperature - self.previous) / self.dt

    def heat_balance(self) -> Any:
        """The heat balance of the step just solved, stored heat included (``fea.fem.thermal.HeatBalance``)."""
        from fea.fem import thermal

        return thermal.heat_balance(self.system, self.steady.temperature, capacity=self.capacity, rate=self.rate())

    def reaction_heat(self) -> np.ndarray:
        """Heat (W) the fixed temperatures put in at each node over the step just solved; zero elsewhere."""
        from fea.fem import thermal

        return thermal.reaction_heat(self.system, self.steady.temperature, capacity=self.capacity, rate=self.rate())

    def heat_leaving(self, conditions: list[Convection | Radiation] | None = None) -> dict[int, tuple[float, float]]:
        """Heat each face gives off at ``temperature``, W: by convection and by radiation.

        Without ``conditions`` it is that of the step just solved. With them nothing is solved: they are put on the
        faces and the heat they carry at the temperatures reached so far is returned, as at the start of a run.
        """
        if conditions is not None:
            self.steady.apply(conditions)
        return self.steady.heat_leaving()


def march_film(
    step: StudyThermalStep, reevaluate: Reevaluate, *, duration: float, dt: float | None = None,
    tolerance: float = FILM_TOLERANCE_K, max_iterations: int = FILM_MAX_ITERATIONS, relaxation: float = FILM_RELAXATION,
    on_step: Callable[[int, FilmIteration], None] | None = None,
) -> FilmMarch:
    """Take equal backward-Euler steps over ``duration`` with films that follow the surface temperatures.

    The films are settled inside every step with ``iterate_film``: the step is solved, every film is evaluated again
    at the mean temperature its face has at the end of the step, and the step is solved again from the same start
    until no face moved by more than ``tolerance`` [K]. So conduction and films are both taken at the end of the
    step, which is backward Euler for the two together: first order in the time step, and stable for any step. Films
    left at the temperatures of the step before would be first order too, with no way to tell a step that is too
    long; here the count of solves per step shows it. The first guess of a step continues the face temperatures of
    the last two steps in a straight line, so a smooth history takes one solve per step.

    The steps follow ``fea.fem.thermal.transient_steps``. ``on_step(number, settled)`` is called after each step,
    with ``step`` still holding its temperatures. Raises ``ConvergenceError`` when the films of a step do not settle.
    """
    from fea.fem.thermal import transient_steps

    size, n_steps = transient_steps(duration, dt)
    start = step.time
    before = now = step.face_temperatures()
    solves: list[int] = []
    changes: list[float] = []
    for k in range(1, n_steps + 1):
        ahead = {i: 2.0 * now[i] - before[i] for i in now}
        guess = {i: ahead[i] if ahead[i] > 0.0 else now[i] for i in now}  # never below absolute zero
        step.open(size, end=start + k * size)
        try:
            settled = iterate_film(step, reevaluate(guess), reevaluate, tolerance=tolerance, max_iterations=max_iterations,
                                   relaxation=relaxation)
        except ConvergenceError as exc:
            raise ConvergenceError(
                f"{exc.message} in time step {k} of {n_steps} (t = {step.time:.6g} s)",
                hint="shorten the time step, lower the relaxation, or loosen the tolerance",
                details={**exc.details, "step": k, "time": step.time},
            ) from exc
        before, now = now, settled.surface_temperatures
        solves.append(settled.iterations)
        changes.append(settled.history[-1])
        if on_step is not None:
            on_step(k, settled)
    check = Check(name="film_iteration", status="pass", value=max(changes), limit=tolerance,
                  message=f"film coefficients settled in each of the {n_steps} time steps: {sum(solves)} thermal solves in all, at most "
                          f"{max(solves)} in a step (largest last change {max(changes):.2g} K)",
                  details={"time_steps": n_steps, "thermal_solves": sum(solves), "most_in_a_step": max(solves)})
    return FilmMarch(size, n_steps, solves, changes, check)
