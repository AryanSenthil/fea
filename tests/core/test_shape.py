import numpy as np
import pytest

from fea.fem.shape import (
    TET10_NODES,
    TRI6_NODES,
    tet10_grad,
    tet10_shape,
    tet_rule,
    tet_rule_degree,
    tri6_grad,
    tri6_shape,
    tri_rule_degree,
)


def test_kronecker_and_partition():
    assert np.allclose(tet10_shape(TET10_NODES), np.eye(10))
    assert np.allclose(tri6_shape(TRI6_NODES), np.eye(6))
    p = np.random.default_rng(0).random((5, 3)) * 0.25
    assert np.allclose(tet10_shape(p).sum(axis=1), 1.0) and np.allclose(tet10_grad(p).sum(axis=1), 0.0)
    h = 1e-6
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        assert np.allclose((tet10_shape(p + d) - tet10_shape(p - d)) / (2 * h), tet10_grad(p)[:, :, k], atol=1e-8)
    q = np.random.default_rng(1).random((5, 2)) * 0.4
    for k in range(2):
        d = np.zeros(2)
        d[k] = h
        assert np.allclose((tri6_shape(q + d) - tri6_shape(q - d)) / (2 * h), tri6_grad(q)[:, :, k], atol=1e-8)


def _tet_monomial(a, b, c):
    from math import factorial

    return factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3)


def _tri_monomial(a, b):
    from math import factorial

    return factorial(a) * factorial(b) / factorial(a + b + 2)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_tet_rules_exact_and_positive(degree):
    x, w = tet_rule_degree(degree)
    assert w.min() > 0 and w.sum() == pytest.approx(1 / 6)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            for c in range(degree + 1 - a - b):
                assert (w * x[:, 0] ** a * x[:, 1] ** b * x[:, 2] ** c).sum() == pytest.approx(_tet_monomial(a, b, c), abs=1e-14)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 7, 8])
def test_tri_rules_exact_and_positive(degree):
    x, w = tri_rule_degree(degree)
    assert w.min() > 0 and w.sum() == pytest.approx(0.5)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            assert (w * x[:, 0] ** a * x[:, 1] ** b).sum() == pytest.approx(_tri_monomial(a, b), abs=1e-14)


def test_rule_by_size():
    for n in (1, 4, 14, 15, 24):
        x, w = tet_rule(n)
        assert len(w) == n and w.sum() == pytest.approx(1 / 6)
