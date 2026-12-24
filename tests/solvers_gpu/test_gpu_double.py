"""Float64 cuDSS factorisation: the exact option. Checked against SciPy SuperLU and beam theory."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea.core.errors import InputError, SolverError
from fea.solvers.base import (
    Factorization,
    LinearSolver,
    backward_error,
    close_solver,
    get_solver,
    relative_residual,
)

pytestmark = pytest.mark.gpu

#: Required relative residual ||b - A x|| / ||b|| on well-conditioned systems.
RESIDUAL_TOL = 1e-10
#: Agreement with SciPy SuperLU on a well-conditioned system.
SUPERLU_AGREEMENT = 1e-9
#: A solve is "as good as float64 allows" when its backward error (``fea.solvers.base.backward_error``,
#: infinity norms) is below this; float64 direct solves of the test systems give 1e-16 to 7e-16.
BACKWARD_ERROR_FLOOR = 2e-15


@pytest.fixture(scope="module")
def solver():
    return get_solver("cudss", precision="double", threads=8)


def test_contract(solver, block):
    assert isinstance(solver, LinearSolver) and solver.name == "cudss"
    fac = solver.factorize(block.K)
    try:
        assert isinstance(fac, Factorization)
        assert fac.exact is True and fac.n == block.n
        s = fac.stats
        assert s["nnz_factor"] > block.K.nnz // 2 and s["memory_bytes"] > 0 and s["peak_memory_bytes"] >= s["memory_bytes"]
        assert {"analysis", "factor", "solve", "upload"} <= set(s["timings"])
        assert s["matrix_type"] == "spd" and s["factor_dtype"] == "float64" and s["device"] == fac.device
    finally:
        fac.free()
        fac.free()  # safe to call twice
    with pytest.raises(SolverError):
        fac.solve(block.b)


def test_direct_solve_matches_superlu(solver, block):
    with solver.factorize(block.K) as fac:
        x = fac.solve(block.b)
    assert x.dtype == np.float64 and x.shape == block.b.shape
    res = relative_residual(block.K, x, block.b)
    assert res <= RESIDUAL_TOL, res  # measured 7e-13
    x_ref = spla.splu(block.K.tocsc()).solve(block.b)
    assert np.linalg.norm(x - x_ref) <= SUPERLU_AGREEMENT * np.linalg.norm(x_ref)


def test_several_right_hand_sides(solver, block):
    rng = np.random.default_rng(1)
    B = np.column_stack([block.b, rng.standard_normal(block.n), rng.standard_normal(block.n), np.zeros(block.n)])
    with solver.factorize(block.K) as fac:
        X = fac.solve(B)
        cols = [fac.solve(B[:, j]) for j in range(B.shape[1])]
        refined = fac.solve_refined(B[:, :3])
    assert X.shape == B.shape
    assert relative_residual(block.K, X[:, :3], B[:, :3]) <= RESIDUAL_TOL
    assert np.all(X[:, 3] == 0.0)
    for j in range(3):
        assert np.linalg.norm(X[:, j] - cols[j]) <= 1e-12 * np.linalg.norm(cols[j])
    assert refined.x.shape == (block.n, 3) and refined.residual <= RESIDUAL_TOL and len(refined.stats["iterations_per_rhs"]) == 3


@pytest.mark.parametrize("name", ["plate_small", "tube"])
def test_thin_walled_reaches_the_float64_floor(solver, name, request):
    """On thin walls 1e-10 relative to ||b|| is out of reach for any float64 solver; the backward error is not."""
    case = request.getfixturevalue(name)
    result = solver.solve(case.K, case.b)
    assert result.converged and result.precision.startswith("fp64-factor")
    assert result.backward_error <= BACKWARD_ERROR_FLOOR, result.backward_error
    # the number in the result is the contract's backward error, measured on the device
    assert result.backward_error == pytest.approx(backward_error(case.K, result.x, case.b), rel=0.5)
    assert result.iterations <= 3
    assert result.residual == pytest.approx(relative_residual(case.K, result.x, case.b), rel=0.5)
    if name == "plate_small":  # SuperLU hits the same floor, so the floor is a property of the matrix
        x_ref = spla.splu(case.K.tocsc()).solve(case.b)
        res_ref = relative_residual(case.K, x_ref, case.b)
        assert res_ref > RESIDUAL_TOL  # measured 1e-7: SuperLU cannot reach 1e-10 either
        assert result.residual <= 10 * res_ref
        assert np.linalg.norm(result.x - x_ref) <= 1e-6 * np.linalg.norm(x_ref)


def test_plate_deflection_matches_plate_theory(solver, plate):
    """Physical sanity: cantilever plate under its own weight, tip deflection q L^4 / (8 D)."""
    import gpu_cases as gc

    with solver.factorize(plate.K) as fac:
        x = fac.solve(plate.b)
    q = gc.RHO_ALU * 9.81 * 1e-3  # N/m^2
    beam = q * 0.1**4 / (8 * gc.E_ALU * 1e-3**3 / 12)  # narrow-beam limit
    stiff = beam * (1 - gc.NU_ALU**2)  # wide-plate limit
    tip = np.abs(x[2::3]).max()
    assert 0.97 * stiff <= tip <= 1.03 * beam, (tip, stiff, beam)


def test_out_of_memory_is_a_solver_error_with_an_estimate(block):
    with pytest.raises(SolverError) as err:
        get_solver("cudss", precision="double", threads=8, memory_limit_bytes=10_000_000).factorize(block.K)
    assert err.value.code == "gpu_out_of_memory"
    d = err.value.details
    assert d["needed_bytes"] > d["available_bytes"] == 10_000_000 and d["n"] == block.n
    assert d["peak_device_bytes"] >= d["permanent_device_bytes"] > 0


def test_hybrid_memory_mode_solves(block):
    with get_solver("cudss", precision="double", threads=8, hybrid_memory=True).factorize(block.K) as fac:
        x = fac.solve(block.b)
        assert fac.stats["cudss_estimates"]["hybrid_min_device_bytes"] > 0
    assert relative_residual(block.K, x, block.b) <= RESIDUAL_TOL


def test_not_positive_definite_is_reported(solver, block):
    shifted = (block.K - 1e13 * block.M).tocsr()
    with pytest.raises(SolverError) as err:
        solver.factorize(shifted)  # default flags promise SPD
    assert err.value.code in ("factorization_breakdown", "not_positive_definite")


def test_bad_inputs(solver, block):
    with pytest.raises(InputError):
        solver.factorize(sp.random(5, 4, density=0.5, format="csr"))
    with pytest.raises(InputError):
        get_solver("cudss", precision="quad")
    with solver.factorize(block.K) as fac, pytest.raises(InputError):
        fac.solve(np.ones(block.n + 1))


def test_emulated_float64_factor_is_direct_quality(block, tube):
    """cuDSS's emulated float64 kernels work on this card (sm_86) and give a direct-solve-quality factor."""
    with get_solver("cudss", precision="emulated", threads=8).factorize(block.K) as fac:
        assert fac.exact and fac.stats["emulation_bits"] == 53
        x = fac.solve(block.b)
    assert relative_residual(block.K, x, block.b) <= RESIDUAL_TOL  # measured 7e-13
    result = get_solver("cudss", precision="emulated", threads=8).solve(tube.K, tube.b)
    assert result.converged and result.iterations <= 3 and result.backward_error <= BACKWARD_ERROR_FLOOR
    low = get_solver("cudss", precision="emulated", threads=8, emulation_bits=32).factorize(block.K)
    try:
        assert low.exact is False
        assert low.solve_refined(block.b).residual <= RESIDUAL_TOL
    finally:
        low.free()


def test_close_frees_what_the_solver_still_holds(block):
    solver = get_solver("cudss", precision="double", threads=8)
    kept = solver.factorize(block.K)
    done = solver.factorize(block.K)
    done.free()
    close_solver(solver)  # the contract's way to release a solver
    with pytest.raises(SolverError):
        kept.solve(block.b)
    close_solver(solver)  # safe to call twice
    with get_solver("cudss", precision="double", threads=8) as again:
        fac = again.factorize(block.K)
        assert relative_residual(block.K, fac.solve(block.b), block.b) <= RESIDUAL_TOL
    with pytest.raises(SolverError):
        fac.solve(block.b)  # leaving the block closed the solver


def test_standard_stats_keys_of_the_contract(block):
    with get_solver("cudss", precision="double", threads=8).factorize(block.K) as fac:
        s = fac.stats
        assert s["negative_pivots"] == 0 and s["inertia"] == (block.n, 0, 0)  # Cholesky succeeded: no negative pivot
        assert s["ordering"] == "nested_dissection" and s["nnz_factor"] > 0 and s["memory_bytes"] > 0
        assert s["precision"] == "fp64" and s["perturbed_pivots"] == 0 and isinstance(s["timings"], dict)
        assert s["escalated_from"] is None and s["notes"] == []
