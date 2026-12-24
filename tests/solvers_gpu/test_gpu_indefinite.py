"""Symmetric indefinite (K - sigma M, the shift-invert matrix of an eigenvalue solve) and general systems."""

import gpu_cases
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea.core.errors import ConvergenceError
from fea.solvers.base import get_solver, relative_residual
from fea.solvers.gpu import solve_mixed

pytestmark = pytest.mark.gpu

RESIDUAL_TOL = 1e-10
#: Mixed against double on the well-conditioned shifted block (measured 1e-13).
AGREEMENT = 1e-8
#: Shift of the solid block: 20 kHz, between its 7th (17.5 kHz) and 8th (20.7 kHz) natural frequency.
BLOCK_SHIFT = (2 * np.pi * 20000.0) ** 2
#: Shift of the plate: 1 kHz, between its 5th (767 Hz) and 6th (1351 Hz) natural frequency.
PLATE_SHIFT = (2 * np.pi * 1000.0) ** 2
#: Shift of the thin-walled tube: 2 kHz, with 31 natural frequencies below it.
TUBE_SHIFT = (2 * np.pi * 2000.0) ** 2
#: GMRES iterations allowed with a float32 LDL^T factor; measured 3 (block) and 11 (plate).
MAX_ITERATIONS_BLOCK = 8
#: Backward error (infinity norms) of a solve at the float64 floor; direct solves give 1e-16 to 7e-16.
BACKWARD_ERROR_FLOOR = 2e-15
MAX_ITERATIONS_PLATE = 25


@pytest.fixture(scope="module")
def shifted_block(block):
    return (block.K - BLOCK_SHIFT * block.M).tocsr()


@pytest.fixture(scope="module")
def plate_with_mass():
    return gpu_cases.plate(20, 1, with_mass=True)


def test_double_ldlt_solves_and_counts_the_eigenvalues_below_the_shift(block, shifted_block):
    with get_solver("cudss", precision="double", threads=8).factorize(shifted_block, positive_definite=False) as fac:
        assert fac.exact and fac.stats["matrix_type"] == "symmetric"
        x = fac.solve(block.b)
        refined = fac.solve_refined(block.b)
        positive, negative, zero = fac.stats["inertia"]  # the contract's (positive, negative, zero)
        assert positive + negative == block.n and zero == 0 and fac.stats["precision"] == "fp64"
        assert fac.stats["perturbed_pivots"] == 0 and fac.stats["inertia_reliable"]  # exact factor, no pivot touched
        assert fac.stats["negative_pivots"] == negative  # the contract's key, read by the eigenvalue engine
    assert relative_residual(shifted_block, x, block.b) <= RESIDUAL_TOL  # measured 4e-13
    assert refined.precision == "fp64-factor+fp64-gmres" and refined.iterations <= 1 and refined.residual <= RESIDUAL_TOL
    # Sylvester's law of inertia: negative pivots = eigenvalues of (K, M) below the shift
    lowest = spla.eigsh(block.K, k=10, M=block.M, sigma=0, which="LM", return_eigenvectors=False)
    assert negative == int((lowest < BLOCK_SHIFT).sum()) == 7
    assert positive + negative == block.n


def test_mixed_gmres_on_the_shifted_block(block, shifted_block):
    result = solve_mixed(shifted_block, block.b, positive_definite=False, threads=8)
    assert result.converged and result.precision == "fp32-factor+fp64-gmres"
    assert result.residual <= RESIDUAL_TOL and relative_residual(shifted_block, result.x, block.b) <= RESIDUAL_TOL
    assert 1 <= result.iterations <= MAX_ITERATIONS_BLOCK, result.iterations
    with get_solver("cudss", precision="double", threads=8).factorize(shifted_block, positive_definite=False) as fac:
        x_double = fac.solve(block.b)
    assert np.linalg.norm(result.x - x_double) <= AGREEMENT * np.linalg.norm(x_double)


def test_thin_plate_shift_invert_in_double_and_mixed(plate_with_mass):
    """Thin-walled and indefinite at once: both paths must end at the float64 floor, with the right inertia."""
    case = plate_with_mass
    lowest = spla.eigsh(case.K, k=8, M=case.M, sigma=0, which="LM", return_eigenvectors=False)
    first = float(np.sqrt(lowest.min()) / (2 * np.pi))
    assert 84.0 < first < 89.0  # square cantilever plate, Leissa: 86.0 Hz
    shifted = (case.K - PLATE_SHIFT * case.M).tocsr()
    with get_solver("cudss", precision="double", threads=8).factorize(shifted, positive_definite=False) as fac:
        double = fac.solve_refined(case.b)
        assert fac.stats["inertia"][1] == int((lowest < PLATE_SHIFT).sum()) == 5
    mixed = solve_mixed(shifted, case.b, positive_definite=False, threads=8)
    for result in (double, mixed):
        assert result.converged and result.backward_error <= BACKWARD_ERROR_FLOOR
        assert result.stats["componentwise_backward_error"] <= 1e-13
    assert double.iterations <= 2
    assert mixed.precision == "fp32-factor+fp64-gmres" and mixed.iterations <= MAX_ITERATIONS_PLATE, mixed.iterations
    assert np.linalg.norm(mixed.x - double.x) <= 5e-7 * np.linalg.norm(double.x)


def test_float32_inertia_is_flagged_as_unreliable(plate_with_mass):
    """A shift 0.15 % above the first eigenvalue: float64 counts one eigenvalue below it, float32 may not."""
    case = plate_with_mass
    lowest = float(spla.eigsh(case.K, k=2, M=case.M, sigma=0, which="LM", return_eigenvectors=False).min())
    shifted = (case.K - 1.0015 * lowest * case.M).tocsr()
    with get_solver("cudss", precision="double", threads=8).factorize(shifted, positive_definite=False) as fac:
        assert fac.stats["inertia"][1] == 1 and fac.stats["inertia_reliable"]
    with get_solver("cudss", precision="mixed", threads=8).factorize(shifted, positive_definite=False) as fac:
        # measured: the float32 factor reports 0 negative pivots here, so its count is kept out of the standard keys
        assert fac.stats["inertia_reliable"] is False and fac.stats["inertia"] is None and fac.stats["negative_pivots"] is None
        assert len(fac.stats["inertia_unverified"]) == 3 and fac.stats["precision"] == "fp32"
        result = fac.solve_refined(case.b)  # the solve itself still reaches the float64 floor (measured 17 iterations)
    assert result.converged and result.backward_error <= BACKWARD_ERROR_FLOOR and result.iterations <= 35


@pytest.mark.slow
def test_thin_walled_shift_invert_needs_a_float64_factor():
    """Measured limit: on the thin-walled tube the float32 LDL^T factor does not precondition K - sigma M."""
    case = gpu_cases.tube(10, 20, with_mass=True)
    shifted = (case.K - TUBE_SHIFT * case.M).tocsr()
    with pytest.raises(ConvergenceError) as err:
        solve_mixed(shifted, case.b, positive_definite=False, threads=8, escalate=False)
    assert err.value.details["reason"] in ("stagnation", "maxiter", "breakdown") and err.value.details["history"]
    for precision in ("emulated", "double"):
        with get_solver("cudss", precision=precision, threads=8).factorize(shifted, positive_definite=False) as fac:
            result = fac.solve_refined(case.b)
            assert fac.stats["inertia"][1] == 31 and fac.stats["perturbed_pivots"] == 0
        assert result.converged and result.iterations <= 3 and result.backward_error <= BACKWARD_ERROR_FLOOR
    escalated = solve_mixed(shifted, case.b, positive_definite=False, threads=8)  # default: float64 factor on the GPU
    # the backend is still cuDSS, so fallback_from stays empty: precision and notes carry the swap
    assert escalated.converged and escalated.fallback_from is None and escalated.precision.startswith("fp64emu53-factor")
    assert any("float32 factor replaced" in n for n in escalated.notes)
    assert escalated.stats["factorization"]["precision"] == "fp64" and escalated.stats["factorization"]["escalated_from"] == "fp32"
    assert escalated.stats["fp32_attempt"]["reason"] in ("stagnation", "maxiter", "breakdown")
    assert escalated.stats["factorization"]["inertia"][1] == 31  # the float64 factor counts the modes below the shift


def test_forcing_pcg_on_an_indefinite_system_fails_cleanly(block, shifted_block):
    solver = get_solver("cudss", precision="mixed", threads=8, escalate=False)
    with solver.factorize(shifted_block, positive_definite=False) as fac:
        with pytest.raises(ConvergenceError) as err:
            fac.solve_refined(block.b, method="pcg")
        assert err.value.details["reason"] == "breakdown"
        assert fac.solve_refined(block.b).converged  # the automatic choice (GMRES) works on the same factor


def test_general_unsymmetric_matrix(block, shifted_block):
    n = block.n
    G = (shifted_block + sp.diags(np.linspace(0.0, 1e6, n - 1), 1, format="csr")).tocsr()
    assert abs(G - G.T).max() > 0
    with get_solver("cudss", precision="double", threads=8).factorize(G, symmetric=False, positive_definite=False) as fac:
        assert fac.stats["matrix_type"] == "general" and fac.stats["equilibrated"] is False
        x = fac.solve(block.b)
    assert relative_residual(G, x, block.b) <= RESIDUAL_TOL  # measured 1e-13
    result = solve_mixed(G, block.b, symmetric=False, positive_definite=False, threads=8)
    assert result.converged and result.precision == "fp32-factor+fp64-gmres"
    assert result.residual <= RESIDUAL_TOL and result.iterations <= MAX_ITERATIONS_BLOCK
    assert np.linalg.norm(result.x - x) <= AGREEMENT * np.linalg.norm(x)
