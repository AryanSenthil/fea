"""Test matrices for the CPU solver tests, built with scikit-fem (no other engine needed).

This module holds no tests; the solver tests and the benchmark scripts in ``scratch/solvers_cpu``
import the builders from it. Every system is clamped (Dirichlet dofs removed), so the matrices are SPD.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from skfem import Basis, BilinearForm, ElementTetP2, ElementVector, LinearForm, MeshTet, asm, condense
from skfem.helpers import dot
from skfem.models.elasticity import lame_parameters, linear_elasticity
from skfem.models.poisson import laplace

STEEL_E = 200e9  # Pa
STEEL_NU = 0.3
STEEL_RHO = 7850.0  # kg/m^3
GRAVITY = 9.81  # m/s^2


@dataclass
class Problem:
    """A condensed linear system K x = b plus what the solvers may want to know about it."""

    name: str
    A: sp.csr_array  # SPD, float64, both triangles stored
    b: np.ndarray
    near_nullspace: np.ndarray | None = None  # (n, 6) rigid-body modes on the free dofs, or None
    M: sp.csr_array | None = None  # condensed mass matrix (elasticity only)
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.A.shape[0]


def _rigid_body_modes_at(doflocs: np.ndarray) -> np.ndarray:
    """Rigid-body modes for interleaved vector dofs (x, y, z per point) located at ``doflocs`` (3, n)."""
    n = doflocs.shape[1]
    comp = np.arange(n) % 3
    xyz = doflocs - doflocs.mean(axis=1, keepdims=True)
    B = np.zeros((n, 6))
    B[np.arange(n), comp] = 1.0
    x, y, z = xyz
    # rotations about x, y, z: u = w cross r
    B[comp == 1, 3], B[comp == 2, 3] = -z[comp == 1], y[comp == 2]
    B[comp == 0, 4], B[comp == 2, 4] = z[comp == 0], -x[comp == 2]
    B[comp == 0, 5], B[comp == 1, 5] = -y[comp == 0], x[comp == 1]
    return B


def _grid(size: tuple[float, float, float], cells: tuple[int, int, int]) -> MeshTet:
    return MeshTet.init_tensor(*(np.linspace(0.0, s, c + 1) for s, c in zip(size, cells, strict=True)))


def elasticity(
    cells: tuple[int, int, int] = (8, 3, 3),
    size: tuple[float, float, float] = (1.0, 0.3, 0.3),
    E: float = STEEL_E,
    nu: float = STEEL_NU,
    with_mass: bool = False,
    name: str | None = None,
) -> Problem:
    """P2 tetrahedral linear elasticity on a box, clamped at x = 0, loaded by its own weight in -z."""
    mesh = _grid(size, cells)
    basis = Basis(mesh, ElementVector(ElementTetP2()))
    # gradients of P2 are P1, so a degree-2 rule integrates the stiffness exactly (and 2.5x faster)
    K = asm(linear_elasticity(*lame_parameters(E, nu)), Basis(mesh, ElementVector(ElementTetP2()), intorder=2))

    @LinearForm
    def weight(v, w):
        return -STEEL_RHO * GRAVITY * v[2]

    f = asm(weight, basis)
    clamped = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).all()
    free = np.setdiff1d(np.arange(basis.N), clamped)
    A, b, _, _ = condense(K, f, D=clamped)
    B = _rigid_body_modes_at(basis.doflocs)[free]
    M = None
    if with_mass:

        @BilinearForm
        def mass(u, v, w):
            return STEEL_RHO * dot(u, v)

        M = sp.csr_array(asm(mass, basis)[free][:, free])
    A = sp.csr_array(A)
    A.sort_indices()
    info = {"cells": cells, "size": size, "E": E, "nu": nu, "n_full": basis.N, "K_full": sp.csr_array(K),
            "B_full": _rigid_body_modes_at(basis.doflocs), "free": free}
    return Problem(name or f"elasticity{cells}", A, np.asarray(b, dtype=np.float64), B, M, info)


def thin_plate(cells: tuple[int, int, int] = (20, 10, 2), size: tuple[float, float, float] = (0.1, 0.05, 0.002)) -> Problem:
    """A 2 mm steel plate, 100 mm x 50 mm, clamped on one short edge, under its own weight.

    Bending-dominated and badly conditioned (cond(K) about 1e8); the relative residual cannot go below
    about 1e-8 in float64 for this load, whatever the solver (see ``fea.solvers.api``).
    """
    return elasticity(cells, size, name=f"thin_plate{cells}")


def laplace_box(cells: tuple[int, int, int] = (10, 10, 10), size: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Problem:
    """P2 Laplace on a box with u = 0 at x = 0 and a unit source."""
    mesh = _grid(size, cells)
    basis = Basis(mesh, ElementTetP2())
    K = asm(laplace, basis)

    @LinearForm
    def unit(v, w):
        return 1.0 * v

    f = asm(unit, basis)
    fixed = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).all()
    A, b, _, _ = condense(K, f, D=fixed)
    A = sp.csr_array(A)
    A.sort_indices()
    return Problem(f"laplace{cells}", A, np.asarray(b, dtype=np.float64), None, None, {"cells": cells})


def elasticity_cells_for(ndofs: float, aspect: tuple[float, float, float] = (3.0, 1.0, 1.0)) -> tuple[int, int, int]:
    """Cell counts of an ``elasticity`` grid with about ``ndofs`` dofs (P2 vector: about 24 dofs per cell)."""
    scale = (ndofs / 24.0 / np.prod(aspect)) ** (1.0 / 3.0)
    return tuple(max(1, round(a * scale)) for a in aspect)  # type: ignore[return-value]
