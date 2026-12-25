"""Couple film coefficients to a thermal solve: solve, re-evaluate the films at the new temperatures, repeat."""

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
    options.setdefault("gaps", find_gaps(model))  # once, not at every update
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
    ``mesh.tris`` that touch the fluid (default: all); the rest of a cooled face gets nothing. ``solve(A, b)`` is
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
        if exposed is not None:
            chosen &= exposed
        self._tris = mesh.tris[chosen]
        self._owner = np.searchsorted(self._ids, mesh.tri_face[chosen])
        self._shape, self._weight, _, _ = tri_geometry(mesh.nodes, self._tris, *tri_rule_degree(thermal.SURFACE_RULE_DEGREE))
        self._area = self._per_face(self._weight)
        if not (self._area > 0.0).all():
            raise InputError(f"face {self._ids[np.argmin(self._area)]} has no surface that touches the fluid", code="empty_selection")
        self._own = thermal.assemble_thermal(mesh, study, materials, rule_points=rule_points or thermal.CONDUCTIVITY_RULE_POINTS,
                                             conductivity=conductivity)
        reached = thermal.floating_bodies(mesh, np.unique(self._tris).astype(np.int64)) if self._own.floating_bodies else []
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
        close = thermal.NEWTON_TOLERANCE if self._tolerance is None else self._tolerance / float(start.max())
        self.temperature = thermal.solve_steady(self.system, solve=self._solve, initial=start, tolerance=close)
        return self._means()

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
