"""``relative_residual`` and ``backward_error`` of the solver contract, against exact arithmetic.

The references are computed with ``fractions.Fraction`` (every float64 is an exact fraction) and a 60-digit
square root, so they share nothing with the functions under test. Review findings 15 and 16: a right-hand
side around 1e-200 was read as zero, and entries around 1e308 overflowed the denominator into a ratio of 0.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

from fea.solvers import api
from fea.solvers.base import (
    NORM_SAFE_HIGH,
    NORM_SAFE_LOW,
    backward_error,
    column_norms,
    normwise_ratio,
    relative_residual,
    vector_norm,
)

getcontext().prec = 60


def exact_columns(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> list[tuple[list[Fraction], list[Fraction], list[Fraction]]]:
    """Per column: the exact residual, x and b as fractions."""
    n = A.shape[0]
    X, B = x.reshape(n, -1), b.reshape(n, -1)
    out = []
    for k in range(X.shape[1]):
        xk = [Fraction(float(v)) for v in X[:, k]]
        bk = [Fraction(float(v)) for v in B[:, k]]
        r = [bk[i] - sum(Fraction(float(A[i, j])) * xk[j] for j in range(n)) for i in range(n)]
        out.append((r, xk, bk))
    return out


def norm2(v: list[Fraction]) -> Decimal:
    total = sum(f * f for f in v)
    return (Decimal(total.numerator) / Decimal(total.denominator)).sqrt()


def exact_relative_residual(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    worst = Decimal(0)
    for r, _, bk in exact_columns(A, x, b):
        den = norm2(bk)
        worst = max(worst, norm2(r) / den if den > 0 else norm2(r))
    return float(worst)


def exact_backward_error(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    n = A.shape[0]
    norm_a = max(sum(abs(Fraction(float(A[i, j]))) for j in range(n)) for i in range(n))
    worst = Fraction(0)
    for r, xk, bk in exact_columns(A, x, b):
        den = norm_a * max(abs(v) for v in xk) + max(abs(v) for v in bk)
        top = max(abs(v) for v in r)
        worst = max(worst, top / den if den > 0 else top)
    return float(worst)


def old_relative_residual(A, x, b) -> float:
    """The formula as it was before the fix (right inside the safe range)."""
    r = b - A @ x
    num = np.linalg.norm(r.reshape(len(r), -1), axis=0)
    den = np.linalg.norm(b.reshape(len(b), -1), axis=0)
    return float(np.max(num / np.where(den > 0, den, 1.0)))


def old_backward_error(A, x, b) -> float:
    r = np.abs(b - A @ x).reshape(len(b), -1).max(axis=0)
    a_norm = float(abs(A).sum(axis=1).max()) if A.nnz else 0.0
    den = a_norm * np.abs(x).reshape(len(x), -1).max(axis=0) + np.abs(b).reshape(len(b), -1).max(axis=0)
    return float(np.max(r / np.where(den > 0, den, 1.0)))


# ------------------------------------------------------------------------------- the two review examples


def test_finding_15_a_tiny_right_hand_side_is_not_read_as_zero():
    A, x, b = sp.csr_array(np.array([[1.0]])), np.array([0.0]), np.array([1e-200])
    assert old_relative_residual(A, x, b) == 0.0  # the defect: a wrong answer with a residual of zero
    assert relative_residual(A, x, b) == 1.0 == exact_relative_residual(A.toarray(), x, b)
    # and a right answer still scores zero
    assert relative_residual(A, np.array([1e-200]), b) == 0.0


def test_finding_16_entries_near_the_top_of_the_range_do_not_overflow_to_zero():
    A, x, b = sp.csr_array(np.array([[1e308]])), np.array([1.0]), np.array([9e307])
    with np.errstate(over="ignore"):
        assert old_backward_error(A, x, b) == 0.0  # the defect: 1.9e308 overflowed to inf
    want = exact_backward_error(A.toarray(), x, b)
    assert want == pytest.approx(1.0 / 19.0, rel=1e-15)
    assert backward_error(A, x, b) == pytest.approx(want, rel=1e-14)


# -------------------------------------------------------------------------------------------- blocks


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(7)
    A = rng.standard_normal((6, 6)) + 6.0 * np.eye(6)
    x = rng.standard_normal((6, 4))
    return A, x


@pytest.mark.parametrize("scales", [(1.0, 1.0, 1.0, 1.0), (1e-200, 1.0, 1e150, 1e-150), (1e-300, 1e-170, 1e160, 1.0)])
def test_blocks_are_measured_column_by_column_at_any_magnitude(system, scales):
    A, x = system
    X = x * np.array(scales)  # each column of the answer at its own magnitude
    B = A @ X
    B[2, :] *= 1.0 + 1e-6  # every column is wrong by the same relative amount
    S = sp.csr_array(A)
    want_res, want_be = exact_relative_residual(A, X, B), exact_backward_error(A, X, B)
    assert 1e-8 < want_res < 1e-5 and 1e-9 < want_be < 1e-5
    assert relative_residual(S, X, B) == pytest.approx(want_res, rel=1e-9)
    assert backward_error(S, X, B) == pytest.approx(want_be, rel=1e-9)
    for k in range(X.shape[1]):  # the block value is the worst column, and one column is a vector
        assert relative_residual(S, X[:, k], B[:, k]) <= relative_residual(S, X, B)
        assert relative_residual(S, X[:, k], B[:, k]) == pytest.approx(exact_relative_residual(A, X[:, k], B[:, k]), rel=1e-9)
        assert backward_error(S, X[:, k], B[:, k]) == pytest.approx(exact_backward_error(A, X[:, k], B[:, k]), rel=1e-9)


def test_a_wrong_column_cannot_hide_behind_tiny_or_huge_neighbours(system):
    A, x = system
    X = x * np.array([1e-200, 1.0, 1e150, 1.0])
    B = A @ X
    wrong = X.copy()
    wrong[:, 0] = 0.0  # the tiny column is answered with zero: its residual is 100 percent
    assert relative_residual(sp.csr_array(A), wrong, B) == pytest.approx(1.0, rel=1e-12)
    assert old_relative_residual(sp.csr_array(A), wrong, B) < 1e-12  # before: accepted
    assert backward_error(sp.csr_array(A), wrong, B) == pytest.approx(exact_backward_error(A, wrong, B), rel=1e-9)


def test_inside_the_safe_range_the_values_are_the_old_ones_bit_for_bit(system):
    A, x = system
    S = sp.csr_array(A)
    B = A @ x + 1e-9
    assert relative_residual(S, x, B) == old_relative_residual(S, x, B)
    assert backward_error(S, x, B) == old_backward_error(S, x, B)
    assert relative_residual(S, x[:, 0], B[:, 0]) == old_relative_residual(S, x[:, 0], B[:, 0])
    assert backward_error(S, x[:, 0], B[:, 0]) == old_backward_error(S, x[:, 0], B[:, 0])
    zero_b = np.zeros(6)  # a zero right-hand side: the absolute residual, as before
    assert relative_residual(S, x[:, 0], zero_b) == old_relative_residual(S, x[:, 0], zero_b) > 0.0


def test_a_given_residual_and_norm_are_used_instead_of_a_second_product(system):
    A, x = system
    S = sp.csr_array(A)
    B = A @ x + 1e-9

    class NoProduct:
        nnz = S.nnz

        def __matmul__(self, other):
            raise AssertionError("the matrix was multiplied again")

        def __abs__(self):
            raise AssertionError("the norm of the matrix was taken again")

    R = B - S @ x
    norm_a = float(abs(S).sum(axis=1).max())
    assert relative_residual(NoProduct(), x, B, residual=R) == relative_residual(S, x, B)
    assert backward_error(NoProduct(), x, B, residual=R, norm_A=norm_a) == backward_error(S, x, B)


def test_empty_blocks_and_values_that_cannot_be_evaluated(system):
    A, x = system
    S = sp.csr_array(A)
    assert relative_residual(S, x[:, :0], x[:, :0]) == 0.0 and backward_error(S, x[:, :0], x[:, :0]) == 0.0
    bad = x[:, 0].copy()
    bad[1] = np.nan
    assert relative_residual(S, bad, A @ x[:, 0]) == math.inf  # never a small number, and above every limit
    assert backward_error(S, bad, A @ x[:, 0]) == math.inf
    huge = sp.csr_array(np.array([[1e308, 1e308], [0.0, 1.0]]))  # the residual itself overflows
    with np.errstate(over="ignore", invalid="ignore"):
        assert backward_error(huge, np.array([1.0, 1.0]), np.array([1.0, 1.0])) == math.inf


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_a_good_column_does_not_hide_one_that_cannot_be_evaluated(order):
    """``max(1e-16, nan)`` is 1e-16 in Python: the block was reported, and accepted, with the good column's residual."""
    A = sp.csr_array(np.array([[1e308, 1e308], [0.0, 1.0]]))
    X = np.array([[1e-308, 1e10], [0.0, -1e10]])[:, order]  # the row product of the second one is inf - inf
    B = np.array([[1.0, 1.0], [0.0, 1.0]])[:, order]
    with np.errstate(over="ignore", invalid="ignore"):
        assert relative_residual(A, X, B) == math.inf and backward_error(A, X, B) == math.inf
        assert api._Matrix(A).measure(X, B)[:3] == (math.inf, math.inf, math.inf)


# ------------------------------------------------------------------------------------------- helpers


@pytest.mark.parametrize("scale", [1e-300, 1e-200, NORM_SAFE_LOW / 10, 1.0, NORM_SAFE_HIGH * 10, 1e200, 1e300])
def test_vector_norm_at_every_magnitude(scale):
    v = np.array([3.0, -4.0, 12.0]) * scale
    assert vector_norm(v) == pytest.approx(13.0 * scale, rel=1e-15)
    block = np.column_stack([v, np.array([3.0, 4.0, 0.0]), np.zeros(3)])
    assert column_norms(block) == pytest.approx([13.0 * scale, 5.0, 0.0], rel=1e-15)


def test_vector_norm_is_numpys_inside_the_safe_range():
    v = np.random.default_rng(3).standard_normal(1000)
    assert vector_norm(v) == float(np.linalg.norm(v))
    assert vector_norm(np.zeros(4)) == 0.0 and vector_norm(np.zeros(0)) == 0.0
    assert vector_norm(np.array([1.0, np.inf])) == math.inf and math.isnan(vector_norm(np.array([1.0, np.nan])))


def test_normwise_ratio():
    assert normwise_ratio(1e-10, 2.0, 3.0, 4.0) == 1e-10 / 10.0
    assert normwise_ratio(5.0, 0.0, 0.0, 0.0) == 5.0  # a zero denominator: the residual itself
    assert normwise_ratio(1e307, 1e308, 1.0, 9e307) == pytest.approx(1.0 / 19.0, rel=1e-14)
    assert normwise_ratio(1e300, 1e200, 1e200, 0.0) == pytest.approx(1e-100, rel=1e-14)
    assert normwise_ratio(math.inf, 1.0, 1.0, 1.0) == math.inf and normwise_ratio(1.0, math.nan, 1.0, 1.0) == math.inf


# ------------------------------------------------------------------- one implementation for the dispatcher


def test_the_dispatcher_reports_the_values_of_the_contract_functions():
    rng = np.random.default_rng(11)
    A = sp.csr_array(rng.standard_normal((40, 40)) * (rng.random((40, 40)) < 0.2) + 8.0 * np.eye(40))
    for B in (rng.standard_normal(40), rng.standard_normal((40, 3)), rng.standard_normal((40, 2)) * np.array([1e-200, 1e150])):
        res = api.solve_linear(A, B, backend="superlu", symmetric=False, fallback=False)
        assert res.converged
        assert res.residual == relative_residual(A, res.x, B)
        assert res.backward_error == backward_error(A, res.x, B)
    assert not hasattr(api, "_normwise") and not hasattr(api, "_column_norms")  # no second copy in the dispatcher
