"""Shared quadrature rules and reference nodes: read-only, and checked against SymPy and monomial integrals."""

from math import factorial

import numpy as np
import pytest

from fea.core.materials import get_material
from fea.core.mesh import TET_EDGES
from fea.core.testing import box_mesh
from fea.fem import shape
from fea.fem.assembly import assemble_mass
from fea.fem.shape import tet_rule, tet_rule_degree, tri_rule_degree

RULES = [
    lambda: tet_rule(),
    *(lambda n=n: tet_rule(n) for n in (1, 4, 14, 15, 24)),
    *(lambda d=d: tet_rule_degree(d) for d in range(1, 7)),
    *(lambda d=d: tri_rule_degree(d) for d in range(1, 9)),
]


def test_a_caller_cannot_change_a_cached_rule():
    """Every caller gets the same arrays, so 'w *= 6' in one place used to scale every later integral."""
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    steel = {1: get_material("steel")}
    before = assemble_mass(mesh, steel, rule_points=4).sum()
    pts, w = tet_rule(4)
    with pytest.raises(ValueError, match="read-only"):
        w *= 6.0  # a caller normalising the weights to sum to one
    with pytest.raises(ValueError, match="read-only"):
        pts[0, 0] = 0.0
    assert tet_rule(4)[1].sum() == pytest.approx(1.0 / 6.0, rel=1e-15)
    assert assemble_mass(mesh, steel, rule_points=4).sum() == before
    assert before == pytest.approx(3 * 7850.0, rel=1e-13)


@pytest.mark.parametrize("rule", RULES)
def test_every_cached_rule_is_read_only(rule):
    pts, w = rule()
    assert not pts.flags.writeable and not w.flags.writeable
    assert pts.flags.c_contiguous and pts.dtype == np.float64 and w.dtype == np.float64
    again = rule()
    assert again[0] is pts and again[1] is w  # still the cached arrays, not copies
    scaled = 2.0 * w  # ordinary arithmetic makes a new array and is unaffected
    assert scaled.flags.writeable


def test_reference_nodes_are_read_only():
    for const in (shape.TET10_NODES, shape.TRI6_NODES):
        assert not const.flags.writeable
        with pytest.raises(ValueError):
            const[0, 0] = 1.0


def test_presets_are_copies():
    rule = shape.integration_rule("standard")
    rule["stiffness"] = 99
    assert shape.integration_rule("standard")["stiffness"] == 4 == shape.STIFFNESS_RULE_POINTS


# ----------------------------------------------------------------- independent references
def _tet_monomial(a, b, c):
    return factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3)


def _tet_rule_error(x, w, degree):
    """Largest error of the rule over all monomials of exactly this total degree."""
    worst = 0.0
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            c = degree - a - b
            worst = max(worst, abs((w * x[:, 0] ** a * x[:, 1] ** b * x[:, 2] ** c).sum() - _tet_monomial(a, b, c)))
    return worst


@pytest.mark.parametrize(("n_points", "degree"), [(1, 1), (4, 2), (14, 4), (15, 5), (24, 6)])
def test_tet_rule_by_size_has_exactly_the_stated_degree(n_points, degree):
    """Exact up to the degree the docstring states, and not one degree further."""
    x, w = tet_rule(n_points)
    assert len(w) == n_points and w.min() > 0.0
    # no point lies outside the element; the 14- and 15-point rules have points on its edges and faces
    assert x.min() >= 0.0 and x.sum(axis=1).max() <= 1.0
    assert ((x.min(axis=1) > 0.0) & (x.sum(axis=1) < 1.0)).all() == (n_points in (1, 4, 24))
    for d in range(degree + 1):
        assert _tet_rule_error(x, w, d) < 1e-15
    assert _tet_rule_error(x, w, degree + 1) > 1e-6


def test_four_point_rule_is_the_calculix_c3d10_rule():
    """Points (a, b, b) and permutations with a = (5 + 3 sqrt 5)/20, b = (5 - sqrt 5)/20, weights 1/24."""
    a, b = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0, (5.0 - np.sqrt(5.0)) / 20.0
    x, w = tet_rule(4)
    assert np.allclose(w, 1.0 / 24.0, rtol=1e-15, atol=0.0)
    assert np.allclose(x, [(b, b, b), (a, b, b), (b, a, b), (b, b, a)], rtol=1e-15, atol=0.0)
    assert tet_rule_degree(2)[0] is x


def test_shape_functions_against_sympy():
    """N_i = L_i (2 L_i - 1) at corners and 4 L_a L_b on the edges of ``TET_EDGES``, derived symbolically."""
    sp = pytest.importorskip("sympy")
    xi, eta, zeta = sp.symbols("xi eta zeta")
    L = [1 - xi - eta - zeta, xi, eta, zeta]
    N = [Li * (2 * Li - 1) for Li in L] + [4 * L[a] * L[b] for a, b in TET_EDGES.tolist()]
    # the ten functions are the Lagrange basis of the ten nodes: 1 at their own node, 0 at the others
    nodes = shape.TET10_NODES
    for i, Ni in enumerate(N):
        for j, node in enumerate(nodes):
            assert Ni.subs({xi: sp.Rational(node[0]), eta: sp.Rational(node[1]), zeta: sp.Rational(node[2])}) == (1 if i == j else 0)
    # mid-edge node k sits half way between the corners of TET_EDGES[k - 4]
    assert np.array_equal(nodes[4:], 0.5 * (nodes[TET_EDGES[:, 0]] + nodes[TET_EDGES[:, 1]]))
    pts = np.random.default_rng(3).dirichlet(np.ones(4), size=7)[:, 1:]
    f = sp.lambdify((xi, eta, zeta), N, "numpy")
    g = sp.lambdify((xi, eta, zeta), [[sp.diff(Ni, v) for v in (xi, eta, zeta)] for Ni in N], "numpy")
    for p in pts:
        assert np.abs(shape.tet10_shape(p)[0] - np.array(f(*p), dtype=float)).max() < 1e-15
        assert np.abs(shape.tet10_grad(p)[0] - np.array(g(*p), dtype=float)).max() < 1e-14
    # the exact consistent mass of the reference element: integral of N_a N_b, against the 15-point rule
    exact = np.array([[float(sp.integrate(Na * Nb, (zeta, 0, 1 - xi - eta), (eta, 0, 1 - xi), (xi, 0, 1))) for Nb in N] for Na in N[:2]])
    x, w = tet_rule(15)
    Nq = shape.tet10_shape(x)
    assert np.abs(np.einsum("q,qa,qb->ab", w, Nq[:, :2], Nq) - exact).max() < 1e-16
