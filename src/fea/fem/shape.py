"""Shape functions and quadrature for TET10 and TRI6, in the node orders of ``fea.core.mesh``.

Reference tetrahedron: corners (0,0,0), (1,0,0), (0,1,0), (0,0,1), volume 1/6.
Reference triangle: corners (0,0), (1,0), (0,1), area 1/2. Quadrature weights sum to those measures.
Degrees of freedom: structural dof = 3 * node + component; thermal dof = node.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from fea.core.errors import InputError
from fea.core.mesh import TET_EDGES


class RuleError(InputError, ValueError):
    """An integration rule that does not exist was asked for. Also a ``ValueError``, which older callers catch."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="bad_rule", hint="tetrahedron rules have 1, 4, 14, 15 or 24 points (degree up to 6); "
                         "triangle rules go up to degree 8")

_TRI_EDGES = np.array([(0, 1), (1, 2), (2, 0)], dtype=np.int64)


def tet10_shape(xi: np.ndarray) -> np.ndarray:
    """Shape functions N at reference points ``xi`` (nq, 3). Returns (nq, 10)."""
    xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
    L = np.column_stack([1.0 - xi.sum(axis=1), xi[:, 0], xi[:, 1], xi[:, 2]])
    N = np.empty((len(xi), 10))
    N[:, :4] = L * (2.0 * L - 1.0)
    N[:, 4:] = 4.0 * L[:, TET_EDGES[:, 0]] * L[:, TET_EDGES[:, 1]]
    return N


def tet10_grad(xi: np.ndarray) -> np.ndarray:
    """Derivatives dN/d(xi, eta, zeta) at reference points. Returns (nq, 10, 3)."""
    xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
    L = np.column_stack([1.0 - xi.sum(axis=1), xi[:, 0], xi[:, 1], xi[:, 2]])
    dL = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])  # (4, 3)
    dN = np.empty((len(xi), 10, 3))
    dN[:, :4] = (4.0 * L - 1.0)[:, :, None] * dL[None]
    a, b = TET_EDGES[:, 0], TET_EDGES[:, 1]
    dN[:, 4:] = 4.0 * (L[:, a, None] * dL[b][None] + L[:, b, None] * dL[a][None])
    return dN


def tri6_shape(rs: np.ndarray) -> np.ndarray:
    """Shape functions at reference points ``rs`` (nq, 2). Returns (nq, 6)."""
    rs = np.atleast_2d(np.asarray(rs, dtype=np.float64))
    L = np.column_stack([1.0 - rs.sum(axis=1), rs[:, 0], rs[:, 1]])
    N = np.empty((len(rs), 6))
    N[:, :3] = L * (2.0 * L - 1.0)
    N[:, 3:] = 4.0 * L[:, _TRI_EDGES[:, 0]] * L[:, _TRI_EDGES[:, 1]]
    return N


def tri6_grad(rs: np.ndarray) -> np.ndarray:
    """Derivatives dN/d(r, s). Returns (nq, 6, 2)."""
    rs = np.atleast_2d(np.asarray(rs, dtype=np.float64))
    L = np.column_stack([1.0 - rs.sum(axis=1), rs[:, 0], rs[:, 1]])
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    dN = np.empty((len(rs), 6, 2))
    dN[:, :3] = (4.0 * L - 1.0)[:, :, None] * dL[None]
    a, b = _TRI_EDGES[:, 0], _TRI_EDGES[:, 1]
    dN[:, 3:] = 4.0 * (L[:, a, None] * dL[b][None] + L[:, b, None] * dL[a][None])
    return dN


#: Reference coordinates of the ten TET10 nodes and the six TRI6 nodes.
TET10_NODES = np.array(
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0, 0.5), (0, 0.5, 0.5)],
    dtype=np.float64,
)
TRI6_NODES = np.array([(0, 0), (1, 0), (0, 1), (0.5, 0), (0.5, 0.5), (0, 0.5)], dtype=np.float64)
TET10_NODES.flags.writeable = False  # shared by every importer
TRI6_NODES.flags.writeable = False

_A, _B = 0.5854101966249685, 0.1381966011250105


# scikit-fem rule order that is exact to a given polynomial degree with positive weights.
# Measured 2026-12-21: scikit-fem's tetrahedron rules of order 5..8 are exact only to order - 1.
_TET_ORDER_FOR_DEGREE = {3: 5, 4: 5, 5: 6, 6: 7}  # 14, 14, 15, 24 points
_TRI_ORDER_FOR_DEGREE = {1: 2, 2: 2, 3: 4, 4: 4, 5: 5, 6: 6, 7: 8, 8: 8}  # 3, 3, 6, 6, 7, 12, 16, 16 points
_TET_ORDER_FOR_POINTS = {1: 1, 14: 5, 15: 6, 24: 7}

#: Default number of integration points per operator, shared by the CPU and GPU assemblies so they agree by
#: construction. Four points is also what CalculiX uses for C3D10 stiffness and mass; pass ``rule_points=4`` to a
#: mass assembly for same-mesh frequency parity with CalculiX.
STIFFNESS_RULE_POINTS = 4
CONDUCTIVITY_RULE_POINTS = 4
GEOMETRIC_RULE_POINTS = 4
MASS_RULE_POINTS = 15

#: Element integration presets, picked by ``SolverOptions.integration``. Suggestions the owner can change.
#: ``standard``: CalculiX's 4-point stiffness rule (exact on straight-sided elements; on curved elements the
#: patch test is met to about the square of the mid-node offset, 1.9e-5 at a 4 % offset) and an accurate mass.
#: ``full``: 15 points everywhere, closer on curved elements but not exact (error 5e-6 at a 5 % mid-node offset,
#: 1e-4 at 10 %, against 6.5e-4 and 3.8e-3 with 4 points), about 3.5 times the element cost.
#: ``calculix``: what CalculiX uses for C3D10 (4 points for stiffness, mass and body loads), for same-mesh
#: parity runs. Its capacity rule is read from the source, not confirmed by a run.
#: A load vector that must balance the stiffness (thermal strain) uses the stiffness rule.
INTEGRATION_RULES: dict[str, dict[str, int]] = {
    "standard": {"stiffness": 4, "geometric": 4, "mass": 15, "conductivity": 4, "capacity": 15},
    "full": {"stiffness": 15, "geometric": 15, "mass": 15, "conductivity": 15, "capacity": 15},
    "calculix": {"stiffness": 4, "geometric": 4, "mass": 4, "conductivity": 4, "capacity": 4},
}


def integration_rule(preset: str = "standard") -> dict[str, int]:
    """Points per element for each matrix under an integration preset."""
    if preset not in INTEGRATION_RULES:
        raise InputError(f"unknown integration preset '{preset}'", hint=f"choices: {', '.join(INTEGRATION_RULES)}")
    return dict(INTEGRATION_RULES[preset])



def _shared(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mark a rule read-only before it is cached: every caller gets these same two arrays.

    Without this, one caller scaling the weights in place would change every later integral.
    """
    points.flags.writeable = False
    weights.flags.writeable = False
    return points, weights


def _skfem_rule(kind: str, order: int) -> tuple[np.ndarray, np.ndarray]:
    from skfem.quadrature import get_quadrature
    from skfem.refdom import RefTet, RefTri

    X, W = get_quadrature(RefTet if kind == "tet" else RefTri, order)
    return _shared(np.array(X.T, dtype=np.float64, order="C"), np.array(W, dtype=np.float64))


@cache
def tet_rule(n_points: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature on the reference tetrahedron by size: ``(points (nq, 3), weights (nq,))``.

    ``4`` (degree 2) is the rule CalculiX uses for C3D10 stiffness. Also: 1 (degree 1),
    14 (degree 4), 15 (degree 5), 24 (degree 6). All weights are positive.
    The arrays are cached and shared, so they are read-only: copy them before changing them.
    """
    if n_points == 4:
        pts = np.array([(_B, _B, _B), (_A, _B, _B), (_B, _A, _B), (_B, _B, _A)])
        return _shared(pts, np.full(4, 1.0 / 24.0))
    if n_points not in _TET_ORDER_FOR_POINTS:
        raise RuleError(f"no tetrahedron rule with {n_points} points; choices: 1, 4, 14, 15, 24")
    return _skfem_rule("tet", _TET_ORDER_FOR_POINTS[n_points])


@cache
def tet_rule_degree(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """A positive-weight tetrahedron rule exact for polynomials up to ``degree`` (at most 6)."""
    if degree <= 2:
        return tet_rule(4)
    if degree not in _TET_ORDER_FOR_DEGREE:
        raise RuleError("tetrahedron rules are available up to degree 6")
    return _skfem_rule("tet", _TET_ORDER_FOR_DEGREE[degree])


@cache
def tri_rule_degree(degree: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """A positive-weight triangle rule exact for polynomials up to ``degree`` (at most 8)."""
    degree = max(degree, 1)
    if degree not in _TRI_ORDER_FOR_DEGREE:
        raise RuleError("triangle rules are available up to degree 8")
    return _skfem_rule("tri", _TRI_ORDER_FOR_DEGREE[degree])
