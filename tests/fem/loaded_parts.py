"""Models and closed forms of the loaded parts the pre-stress tests share. This file holds no tests.

The chain is the one a modal study with pre-stress makes: static solve, stress at the integration points, what the
stress and the pressures add to the stiffness, stability check, modes. The formulas share no code with it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import Displacement, Fixed, ForceLoad, MaterialAssignment, ModalOptions, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.assembly import assemble_mass, assemble_stiffness
from fea.fem.constraints import build_constraints
from fea.fem.loads import assemble_loads
from fea.fem.prestress import prestress_stiffness
from fea.fem.recovery import strain_stress_ip
from fea.solvers import eigen
from fea.solvers.base import close_solver, get_solver
from fea.solvers.prestress import prestressed_modal

E, RHO = 210e9, 7850.0
#: No lateral contraction, so the stress of a pulled bar is N / A at every point, supports included.
PLAIN = Material(name="plain", youngs_modulus=E, poisson_ratio=0.0, density=RHO)
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=0.3, density=RHO)
#: The beam of the closed forms: length, width (y) and thickness (z) in m. It bends in z first.
LENGTH, WIDTH, THICKNESS = 1.0, 0.03, 0.02
AREA, INERTIA = WIDTH * THICKNESS, WIDTH * THICKNESS**3 / 12
#: Euler load of the beam on pinned ends, and its first frequency without load.
EULER = math.pi**2 * E * INERTIA / LENGTH**2
F_PINNED = math.pi / (2 * LENGTH**2) * math.sqrt(E * INERTIA / (RHO * AREA))
TOL = 1e-10


class LoadedModal(ModalOptions):
    """The modal options with the switch of this feature, until ``fea.core.study`` has it."""

    prestress: bool = False


def faces(*names: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[name] for name in names])


def loaded_study(supports, loads=(), *, material=PLAIN, bodies=(1,), prestress: bool = True, modal=None, **fields) -> StudySpec:
    """A modal study that asks for the frequencies under its loads."""
    study = StudySpec(name="loaded", type="modal", supports=list(supports), loads=list(loads),
                      materials=[MaterialAssignment(material=material, bodies=BodiesById(ids=list(bodies)))], **fields)
    return study.model_copy(update={"modal": LoadedModal(prestress=prestress, **(modal or {}))})


class Loaded:
    """The static state of a study under its loads and the matrices of its modes."""

    def __init__(self, mesh: Mesh, study: StudySpec, *, pressure: str = "follower", constraints=None):
        self.mesh, self.study = mesh, study
        materials = {int(body): item.material for item in study.materials for body in item.bodies.ids}
        self.constraints = build_constraints(mesh, study, require_restraint=True) if constraints is None else constraints
        self.K, load = self.constraints.reduce(assemble_stiffness(mesh, materials), assemble_loads(mesh, study, materials))
        self.M = self.constraints.reduce_matrix(assemble_mass(mesh, materials))
        solver = get_solver("mumps")
        try:
            factor = solver.factorize(self.K, symmetric=True, positive_definite=True)
            self.u = self.constraints.expand(factor.solve(load))
        finally:
            close_solver(solver)
        self.stress = strain_stress_ip(mesh, materials, self.u, rule_points=4)[1]
        self.added = prestress_stiffness(mesh, study, materials, self.constraints, self.stress, rule_points=4, pressure=pressure)

    def modes(self, n: int = 4, factor: float = 1.0, *, solver="mumps", **options) -> eigen.EigenResult:
        """Modes under ``factor`` times the loads of the study."""
        return prestressed_modal(self.K, factor * self.added.matrix, self.M, n, solver=solver, tol=TOL, **options)

    def unloaded(self, n: int = 4, **options) -> eigen.EigenResult:
        return eigen.modal(self.K, self.M, n, solver="mumps", tol=TOL, directions=None, **options)

    def buckling_factor(self, sign: float = 1.0) -> float:
        """Lowest positive load factor of ``sign`` times the loads."""
        return float(eigen.buckling(self.K, sign * self.added.matrix, 1, solver="mumps", tol=TOL).eigenvalues[0])


def pinned_beam(load: float = EULER, elements: int = 25, across=(2, 2), modal=None) -> tuple[Mesh, StudySpec]:
    """Half of the beam on pinned ends under the axial force ``load`` (N, positive pulls).

    ``ux = 0`` on the middle plane and ``uy = uz = 0`` on the end face, which leaves the end free to turn. The half
    holds the modes with 1, 3, 5... half waves.
    """
    mesh = box_mesh((LENGTH / 2, WIDTH, THICKNESS), (elements, *across))
    supports = [Displacement(faces=faces("x0"), ux=0.0), Displacement(faces=faces("x1"), uy=0.0, uz=0.0)]
    return mesh, loaded_study(supports, [ForceLoad(faces=faces("x1"), vector=(load, 0.0, 0.0))], modal=modal)


def pulled_beam(delta: float, elements: int = 30, modal=None) -> tuple[Mesh, StudySpec]:
    """The whole beam clamped at both ends, with one end moved by ``delta`` (m) along the axis."""
    mesh = box_mesh((LENGTH, WIDTH, THICKNESS), (elements, 2, 2))
    return mesh, loaded_study([Fixed(faces=faces("x0")), Displacement(faces=faces("x1"), ux=delta, uy=0.0, uz=0.0)], modal=modal)


def pinned_frequency(load: float, n: int = 1) -> float:
    """``f_n = f_n(0) sqrt(1 + N / (n^2 Ncr))``, from ``E I w'''' - N w'' + rho A w_tt = 0`` with ``w = sin(n pi x / L)``."""
    return n**2 * F_PINNED * math.sqrt(1.0 + load / (n**2 * EULER))


def clamped_frequency(delta: float) -> float:
    """First frequency of the beam clamped at both ends and stretched by ``delta``: the lowest root of

        2 a b (1 - cosh(aL) cos(bL)) + (a^2 - b^2) sinh(aL) sin(bL) = 0,   k = N / (2 E I),
        q = sqrt(k^2 + rho A w^2 / (E I)),   a = sqrt(q + k),   b = sqrt(q - k),   N = E A delta / L.
    """
    k = E * AREA * delta / LENGTH / (2 * E * INERTIA)

    def equation(f: float) -> float:
        q = math.sqrt(k**2 + RHO * AREA * (2 * math.pi * f) ** 2 / (E * INERTIA))
        a, b = math.sqrt(q + k), math.sqrt(q - k)
        return (2 * a * b * (1 - math.cosh(a * LENGTH) * math.cos(b * LENGTH))
                + (a**2 - b**2) * math.sinh(a * LENGTH) * math.sin(b * LENGTH))

    grid = np.linspace(20.0, 200.0, 721)
    values = np.array([equation(f) for f in grid])
    first = int(np.flatnonzero(values[:-1] * values[1:] < 0.0)[0])
    return float(brentq(equation, grid[first], grid[first + 1], xtol=1e-12))
