"""Two runs of the same solve: equal to round-off by default, bit-identical with ``deterministic=True``."""

import numpy as np
import pytest

from fea.solvers.base import get_solver, relative_residual
from fea.solvers.gpu import solve_mixed

pytestmark = pytest.mark.gpu

#: Default (fast) mode: reruns agree to this relative difference on a well-conditioned system (measured 1e-14).
RERUN_AGREEMENT = 1e-11
#: The same on thin-walled systems, where round-off is amplified by the condition number (measured 3e-9).
RERUN_AGREEMENT_THIN_WALLED = 1e-6
BLOCK_SHIFT = (2 * np.pi * 20000.0) ** 2


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_default_mode_reruns_agree_to_round_off(block, plate_small):
    for precision in ("double", "mixed"):
        runs = [get_solver("cudss", precision=precision, threads=8).solve(block.K, block.b).x for _ in range(2)]
        assert rel_diff(runs[0], runs[1]) <= RERUN_AGREEMENT
    thin = [solve_mixed(plate_small.K, plate_small.b, threads=8).x for _ in range(2)]
    assert rel_diff(thin[0], thin[1]) <= RERUN_AGREEMENT_THIN_WALLED


@pytest.mark.parametrize("precision", ["double", "mixed", "emulated"])
def test_deterministic_mode_is_bit_identical_across_fresh_factorisations(block, precision):
    solver = get_solver("cudss", precision=precision, threads=8, deterministic=True)
    answers, raw = [], []
    for _ in range(2):
        with solver.factorize(block.K) as fac:
            assert fac.stats["deterministic"] is True
            raw.append(fac.solve(block.b))
            answers.append(fac.solve_refined(block.b).x)
    assert np.array_equal(raw[0], raw[1])
    assert np.array_equal(answers[0], answers[1])
    assert relative_residual(block.K, answers[0], block.b) <= 1e-10


def test_deterministic_mode_survives_refactorisation_and_several_right_hand_sides(block):
    B = np.column_stack([block.b, block.b[::-1].copy()])
    with get_solver("cudss", precision="mixed", threads=8, deterministic=True).factorize(block.K) as fac:
        first = fac.solve_refined(B).x
        fac.refactorize(block.K)
        second = fac.solve_refined(B).x
        single = fac.solve_refined(B[:, 1]).x
        raw_many, raw_one = fac.solve(B), fac.solve(B[:, 1])
    assert np.array_equal(first, second)
    assert np.array_equal(first[:, 1], single)  # columns are solved one at a time in this mode
    assert np.array_equal(raw_many[:, 1], raw_one)


def test_deterministic_mode_on_a_thin_walled_and_an_indefinite_system(plate_small, block):
    thin = [solve_mixed(plate_small.K, plate_small.b, threads=8, deterministic=True) for _ in range(2)]
    assert np.array_equal(thin[0].x, thin[1].x) and thin[0].iterations == thin[1].iterations
    assert thin[0].stats["history"] == thin[1].stats["history"]
    shifted = (block.K - BLOCK_SHIFT * block.M).tocsr()
    runs = [solve_mixed(shifted, block.b, positive_definite=False, threads=8, deterministic=True) for _ in range(2)]
    assert np.array_equal(runs[0].x, runs[1].x)
