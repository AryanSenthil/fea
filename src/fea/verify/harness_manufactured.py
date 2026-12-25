"""Solve problems with a chosen exact solution (``fea.verify.mms``) through the in-house engine and judge the error.

A benchmark case compares a few numbers with a reference. A manufactured solution checks the whole field: the error of
the solution on a series of meshes must fall at the design rate of the element (3 in the L2 norm, 2 in the energy
norm for TET10), and a field the element holds exactly must come back to round-off. A wrong term in an element matrix
leaves an error that does not fall, which a single coarse benchmark can hide inside its band.

What runs, on boxes with straight-sided elements, always solved anew:

* linear elasticity and steady heat conduction with a trigonometric field, on ``DIVISIONS`` elements per edge; one
  face is held at the exact values, the exact body load and the exact traction (or heat flux) act on the rest;
* the same two with a quadratic field, which TET10 holds exactly;
* a body between six rollers under a linear temperature, through ``run_study``: once with the temperature stated in the
  study (``LinearTemperature``) and once taken from a thermal result of the same mesh (``TemperatureFromResult``).

The first two go through the engine's element matrices, supports and linear solver; the load vectors are those of
``fea.verify.mms``, because a study has no input for a body load that varies in space.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import FeaError, JobCancelled
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.testing import BOX_FACES, box_mesh
from fea.verify.harness_model import ManufacturedRecord, num

log = logging.getLogger(__name__)

#: Elements along each edge of the cube, coarse to fine: the finest has 15,625 nodes, a few seconds in all.
DIVISIONS = (3, 6, 12)
#: Elements along each edge for a field the elements hold exactly.
EXACT_DIVISIONS = 2
#: Wavelength of the trigonometric fields over the edge of the cube.
WAVELENGTH = 2.0
#: The face held at the exact values; the exact traction or flux acts on the others.
HELD = "x0"
MATERIAL = Material(name="manufactured", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, conductivity=45.0,
                    specific_heat=460.0, thermal_expansion=12e-6, reference_temperature=293.15)
MATERIALS = {1: MATERIAL}
#: Edges of the box between rollers in m, its temperature at x = 0 in K and the temperature gradient along x in K/m.
ROLLER_BOX = (0.2, 0.1, 0.1)
ROLLER_START, ROLLER_GRADIENT = 303.15, 200.0


@dataclass(frozen=True)
class _Solver:
    threads: int | None
    device: str

    def __call__(self, matrix: Any, load: np.ndarray) -> np.ndarray:
        from fea.solvers.api import solve_linear

        return solve_linear(matrix, load, device=self.device, threads=self.threads).x


@dataclass
class _Problem:
    """One problem: the names of its records with what each measures, and the function that solves it."""

    solve: Callable[[_Solver], tuple[list[float], dict[str, list[float]]]]  # -> element sizes, relative errors by record
    records: dict[str, tuple[str, float | None]] = field(default_factory=dict)  # name -> (text, design order or None)


# ------------------------------------------------------------------------------------- solving
def _solve_elastic(mesh: Mesh, exact: Any, solver: _Solver) -> np.ndarray:
    from fea.core.geometry import FacesById
    from fea.core.study import Fixed, MaterialAssignment, StudySpec
    from fea.fem.assembly import assemble_stiffness
    from fea.fem.constraints import build_constraints
    from fea.verify import mms

    free = [i for name, i in BOX_FACES.items() if name != HELD]
    study = StudySpec(name="manufactured", type="static", materials=[MaterialAssignment(material=MATERIAL)],
                      supports=[Fixed(faces=FacesById(ids=[BOX_FACES[HELD]]))])
    constraints = build_constraints(mesh, study)
    load = mms.body_force_vector(mesh, exact) + mms.traction_vector(mesh, free, exact)
    matrix, rhs = constraints.reduce(assemble_stiffness(mesh, MATERIALS, threads=solver.threads), load)
    return constraints.expand(solver(matrix, rhs))


def _solve_thermal(mesh: Mesh, exact: Any, solver: _Solver) -> np.ndarray:
    from fea.fem.thermal import ThermalSystem, assemble_conductivity, solve_steady
    from fea.verify import mms

    free = [i for name, i in BOX_FACES.items() if name != HELD]
    matrix = assemble_conductivity(mesh, MATERIALS)
    load = mms.heat_source_vector(mesh, exact) + mms.heat_flux_vector(mesh, free, exact)
    held = mesh.face_nodes([BOX_FACES[HELD]]).astype(np.int64)
    system = ThermalSystem(n=mesh.n_nodes, K=matrix, f=load, fixed=held, fixed_values=exact.temperature(mesh.nodes[held]),
                           nonlinear=False, K_linear=matrix, f_linear=load)
    return solve_steady(system, solve=solver)


def _errors(kind: str, exact: Any, divisions: tuple[int, ...], solver: _Solver) -> tuple[list[float], list[float], list[float]]:
    """Element sizes and the relative L2 and energy errors on cubes with ``divisions`` elements per edge."""
    from fea.verify import mms
    from fea.verify.convergence import characteristic_size

    solve = _solve_elastic if kind == "elastic" else _solve_thermal
    sizes, l2, energy = [], [], []
    for n in divisions:
        mesh = box_mesh((1.0, 1.0, 1.0), (n, n, n))
        found = solve(mesh, exact, solver)
        sizes.append(characteristic_size(mesh))
        l2.append(mms.l2_error(mesh, found, exact, relative=True))
        energy.append(mms.energy_error(mesh, found, exact, relative=True))
    return sizes, l2, energy


def _smooth(kind: str) -> Any:
    from fea.verify import mms

    if kind == "elastic":
        return mms.elastic_field(mms.vanishing_on_faces(mms.trigonometric_displacement(wavelength=WAVELENGTH), [HELD]), MATERIAL)
    return mms.thermal_field(mms.trigonometric_temperature(wavelength=WAVELENGTH, offset=0.0), MATERIAL)


def _quadratic(kind: str) -> Any:
    from fea.verify import mms

    if kind == "elastic":  # a linear field times x: quadratic, and zero on the held face
        return mms.elastic_field(mms.vanishing_on_faces(mms.polynomial_displacement(1, seed=3), [HELD]), MATERIAL)
    return mms.thermal_field(mms.polynomial_temperature(2), MATERIAL)


def _rate(kind: str) -> Callable[[_Solver], tuple[list[float], dict[str, list[float]]]]:
    def run(solver: _Solver) -> tuple[list[float], dict[str, list[float]]]:
        sizes, l2, energy = _errors(kind, _smooth(kind), DIVISIONS, solver)
        return sizes, {f"{kind}_l2": l2, f"{kind}_energy": energy}

    return run


def _exact(kind: str) -> Callable[[_Solver], tuple[list[float], dict[str, list[float]]]]:
    def run(solver: _Solver) -> tuple[list[float], dict[str, list[float]]]:
        sizes, l2, energy = _errors(kind, _quadratic(kind), (EXACT_DIVISIONS,), solver)
        return sizes, {f"{kind}_quadratic": [float(np.max([*l2, *energy]))]}

    return run


def _rollers(solver: _Solver) -> tuple[list[float], dict[str, list[float]]]:
    """A box that can only slide along its six faces, warmer towards x = L. With dT = T - T_ref and its mean m,
    eps_xx = alpha (1 + nu) / (1 - nu) (dT - m), so u_x is quadratic and zero at both ends, and sigma_xx = -E alpha m / (1 - 2 nu)."""
    from fea.core.geometry import BodiesById, FacesById
    from fea.core.study import (
        FixedTemperature,
        Frictionless,
        LinearTemperature,
        MaterialAssignment,
        SolverOptions,
        StudySpec,
        TemperatureFromResult,
    )
    from fea.studies.run import run_study
    from fea.verify import mms
    from fea.verify.convergence import characteristic_size

    length, start, slope = ROLLER_BOX[0], ROLLER_START, ROLLER_GRADIENT
    nu, alpha = MATERIAL.poisson_ratio, MATERIAL.thermal_expansion
    bend = alpha * (1.0 + nu) / (1.0 - nu) * slope / 2.0
    exact = mms.thermoelastic_field((f"{bend!r}*x*(x - {length!r})", 0, 0), f"{start!r} + {slope!r}*x", MATERIAL)
    mesh = box_mesh(ROLLER_BOX, (2 * EXACT_DIVISIONS, EXACT_DIVISIONS, EXACT_DIVISIONS))
    box = BodiesById(ids=[1])
    common = {"materials": [MaterialAssignment(material=MATERIAL, bodies=box)], "reference_temperature": MATERIAL.reference_temperature,
              "solver": SolverOptions(backend="inhouse", device=solver.device, threads=solver.threads)}
    rollers = [Frictionless(faces=FacesById(ids=[i])) for i in BOX_FACES.values()]

    def error(load: Any, **given: Any) -> list[float]:
        study = StudySpec(name="rollers", type="static", supports=rollers, loads=[load], **common)
        step = run_study(mesh, study, MATERIALS, backend="inhouse", confidence=False, **given).steps[-1]
        pairs = ((step.node_fields["displacement"], exact.displacement(mesh.nodes)),
                 (step.node_fields["stress"], exact.stress(mesh.nodes)))
        return [float(np.max([np.abs(np.asarray(a) - b).max() / np.abs(b).max() for a, b in pairs]))]

    heat = StudySpec(name="rollers_heat", type="thermal", thermal=[
        FixedTemperature(faces=FacesById(ids=[BOX_FACES["x0"]]), temperature=start),
        FixedTemperature(faces=FacesById(ids=[BOX_FACES["x1"]]), temperature=start + slope * length)], **common)
    warm = run_study(mesh, heat, MATERIALS, backend="inhouse", confidence=False)
    return [characteristic_size(mesh)], {
        "linear_temperature": error(LinearTemperature(bodies=box, temperature=start, gradient=(slope, 0.0, 0.0))),
        "temperature_from_result": error(TemperatureFromResult(bodies=box, result_id="heat"), temperatures={"heat": warm})}


def _problems() -> list[_Problem]:
    from fea.verify.convergence import TET10_EXPECTED_ORDER

    l2, energy = TET10_EXPECTED_ORDER["l2"], TET10_EXPECTED_ORDER["energy"]
    return [
        _Problem(_rate("elastic"), {
            "elastic_l2": ("rate at which the displacement error falls (L2 norm), trigonometric field", l2),
            "elastic_energy": ("rate at which the strain error falls (energy norm), trigonometric field", energy)}),
        _Problem(_rate("thermal"), {
            "thermal_l2": ("rate at which the temperature error falls (L2 norm), trigonometric field", l2),
            "thermal_energy": ("rate at which the gradient error falls (energy norm), trigonometric field", energy)}),
        _Problem(_exact("elastic"), {"elastic_quadratic": ("relative error of a quadratic displacement", None)}),
        _Problem(_exact("thermal"), {"thermal_quadratic": ("relative error of a quadratic temperature", None)}),
        _Problem(_rollers, {
            "linear_temperature": ("relative error of displacement and stress under a linear temperature load", None),
            "temperature_from_result": ("the same with the temperatures of a stored thermal result", None)}),
    ]


# ------------------------------------------------------------------------------------- judging
def judge_errors(name: str, quantity: str, sizes: list[float], errors: list[float], order: float | None) -> ManufacturedRecord:
    """A record from relative errors, coarse to fine: the observed order against the design ``order``, or with no order the
    error itself against ``TOL_EXACT_FIELD``. An error that is not a finite number is a miss."""
    from fea.verify.cases.base import TOL_EXACT_FIELD
    from fea.verify.convergence import ORDER_TOLERANCE, observed_order

    limit = TOL_EXACT_FIELD if order is None else ORDER_TOLERANCE
    record = ManufacturedRecord(name=name, quantity=quantity, sizes=sizes, errors=[num(e) for e in errors],
                                expected=order or 0.0, limit=limit, verdict="miss")
    if not all(math.isfinite(e) for e in errors):
        record.reason = "the error is not a finite number"
        return record
    record.value = max(errors) if order is None else num(observed_order(errors, sizes, expected=order).order)
    if record.value is not None and abs(record.value - record.expected) <= limit:
        record.verdict = "pass"
    return record


def run_manufactured(*, threads: int | None = None, device: str | None = None,
                     check: Callable[[], None] = lambda: None) -> list[ManufacturedRecord]:
    """Solve every problem and return one record per number judged. ``check`` is called before each problem and raises
    ``JobCancelled`` to end the run. A problem that raises an error leaves "not run" records with the reason."""
    solver = _Solver(threads=threads, device=device or "auto")
    out: list[ManufacturedRecord] = []
    for problem in _problems():
        check()
        started = time.perf_counter()
        try:
            sizes, errors = problem.solve(solver)
            found = [judge_errors(name, text, sizes, errors[name], order) for name, (text, order) in problem.records.items()]
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001  one problem that breaks must not stop the others or the cases
            log.exception("manufactured solution %s: %s", ", ".join(problem.records), type(exc).__name__)
            said = f"{exc.code}: {exc.message}" if isinstance(exc, FeaError) else f"{type(exc).__name__}: {exc}"
            found = [ManufacturedRecord(name=name, quantity=text, expected=order or 0.0, verdict="not_run",
                                        reason=" ".join(said.split())[:400]) for name, (text, order) in problem.records.items()]
        seconds = time.perf_counter() - started
        out += [r.model_copy(update={"seconds": seconds}) for r in found]
    return out
