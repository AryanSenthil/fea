"""Mixed precision: a float32 cuDSS factor preconditions a float64 Krylov loop on the GPU."""

import json

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import ConvergenceError, InputError
from fea.solvers.base import SolveResult, backward_error, get_solver, relative_residual

cp = pytest.importorskip("cupy")
csp = pytest.importorskip("cupyx.scipy.sparse")

from fea.solvers.gpu import CudssSolver, solve_mixed  # noqa: E402

pytestmark = pytest.mark.gpu

#: Required relative residual where float64 can reach it (well-conditioned systems).
RESIDUAL_TOL = 1e-10
#: Mixed and double answers on a well-conditioned system (measured 2e-14).
AGREEMENT_WELL_CONDITIONED = 1e-8
#: On thin walls (condition 1e9 to 1e10) two float64 direct solvers, cuDSS and MUMPS, differ from each
#: other by 2e-8 to 1.1e-7; the mixed answer is held to the same band (measured 2e-9 to 2.4e-8).
AGREEMENT_THIN_WALLED = 5e-7
#: Normwise (``fea.solvers.base.backward_error``) and componentwise backward errors of a solve that stopped
#: at the float64 floor; float64 direct solves of the same systems give 1e-16 to 7e-16 and 5e-16 to 4e-15.
NORMWISE_FLOOR = 2e-15
COMPONENTWISE_FLOOR = 1e-14
#: Iterations allowed per case; measured 3 to 4, 13 to 15, 20 to 21 and 30 to 45 (the tube sometimes needs a
#: restart at the float64 floor; runs are not bit-identical).
#: Mass shift of the neighbouring design, about a third of the lowest eigenvalue of the block (rad^2/s^2).
NEIGHBOUR_SHIFT = 3.0e8
MAX_ITERATIONS = {"block": 6, "plate_small": 22, "plate": 30, "tube": 50}


def direct_double(case) -> np.ndarray:
    with get_solver("cudss", precision="double", threads=8).factorize(case.K) as fac:
        return fac.solve(case.b)


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_well_conditioned_reaches_the_tolerance(block):
    result = solve_mixed(block.K, block.b, threads=8)
    assert isinstance(result, SolveResult)
    assert result.backend == "cudss" and result.precision == "fp32-factor+fp64-pcg" and result.fallback_from is None
    assert result.converged and result.stats["reason"] == "tolerance"
    assert result.residual <= RESIDUAL_TOL and relative_residual(block.K, result.x, block.b) <= RESIDUAL_TOL
    assert 1 <= result.iterations <= MAX_ITERATIONS["block"]
    assert {"analyse", "factor", "solve", "total"} <= set(result.timings)
    assert len(result.stats["history"]) == result.iterations
    assert rel_diff(result.x, direct_double(block)) <= AGREEMENT_WELL_CONDITIONED


@pytest.mark.parametrize("name", ["plate_small", "plate", "tube"])
def test_thin_walled_stops_at_the_float64_floor(name, request):
    """1e-10 relative to ||b|| is out of reach in float64 here; the loop must deliver direct-solve quality."""
    case = request.getfixturevalue(name)
    result = solve_mixed(case.K, case.b, threads=8)
    x_double = direct_double(case)
    floor = relative_residual(case.K, x_double, case.b)
    assert floor > RESIDUAL_TOL  # the float64 direct solve cannot reach 1e-10 either (measured 3e-8 to 1e-6)
    assert result.converged and result.precision == "fp32-factor+fp64-pcg"
    assert result.stats["reason"] == "float64_floor" and any("float64" in note for note in result.notes)
    assert result.residual <= 3 * floor
    assert result.backward_error <= NORMWISE_FLOOR and result.fallback_from is None
    assert result.backward_error == pytest.approx(backward_error(case.K, result.x, case.b), rel=0.5)
    assert result.componentwise_backward_error <= COMPONENTWISE_FLOOR, result.componentwise_backward_error
    assert result.iterations <= MAX_ITERATIONS[name], result.iterations
    assert rel_diff(result.x, x_double) <= AGREEMENT_THIN_WALLED


def test_the_floor_phase_delivers_direct_solve_quality_on_every_run(tube):
    """cuDSS runs are not bit-identical, and the plateau of the floor phase moves with them (3e-15 to 2e-14).

    Measured before the restart at the plateau was added: 2 of 12 runs ended above 1e-14, which the
    dispatcher would have rejected. With it: 30 of 30 runs at or below 5e-15, in 30 to 45 iterations.
    """
    with CudssSolver(precision="mixed", threads=8) as solver:
        for _ in range(6):
            result = solver.solve(tube.K, tube.b)
            assert result.converged and result.precision == "fp32-factor+fp64-pcg"
            assert result.componentwise_backward_error <= COMPONENTWISE_FLOOR, result.componentwise_backward_error
            assert result.backward_error <= NORMWISE_FLOOR and result.iterations <= MAX_ITERATIONS["tube"]


def test_running_out_of_iterations_raises_with_the_history(plate):
    with pytest.raises(ConvergenceError) as err:
        solve_mixed(plate.K, plate.b, maxiter=5, threads=8, escalate=False)
    e = err.value
    assert e.code == "not_converged" and e.hint
    d = e.details
    assert d["reason"] == "maxiter" and d["iterations"] == 5 and len(d["history"]) == 5
    assert d["residual"] > RESIDUAL_TOL and d["precision"].startswith("fp32-factor")
    json.dumps(d)  # the details must survive the trip to a client
    # by default the same stall is answered on the GPU with a float64 factor, and the result says so
    result = solve_mixed(plate.K, plate.b, maxiter=5, threads=8)
    assert result.converged and result.fallback_from is None and result.precision.startswith("fp64emu53-factor")
    assert result.stats["fp32_attempt"]["reason"] == "maxiter" and any("float32 factor replaced" in n for n in result.notes)
    assert result.stats["factorization"]["escalated_from"] == "fp32" and result.stats["factorization"]["precision"] == "fp64"
    assert result.backward_error <= NORMWISE_FLOOR


def hard_for_float32(block) -> tuple[sp.csr_matrix, np.ndarray]:
    """SPD in float64 but singular once rounded to float32: two dofs coupled by 1 - 1e-9."""
    k = float(block.K.diagonal().mean())
    pair = k * np.array([[1.0, 1.0 - 1e-9], [1.0 - 1e-9, 1.0]])
    A = sp.block_diag([block.K, pair], format="csr")
    x = np.ones(A.shape[0])
    return A, A @ x


def test_float32_breakdown_falls_back_to_a_float64_factor_or_raises(block):
    A, b = hard_for_float32(block)
    result = solve_mixed(A, b, threads=8)  # default: detect the breakdown, take a float64 factor, say so
    assert result.converged and result.fallback_from is None  # same backend: the swap is in precision and notes
    assert result.precision.startswith("fp64emu53-factor") and any("float32 factor replaced" in n for n in result.notes)
    assert result.stats["factorization"]["escalated_from"] == "fp32" and result.stats["factorization"]["exact"] is True
    assert result.stats["factorization"]["precision"] == "fp64" and result.stats["factorization"]["arithmetic"] == "fp64emu53"
    assert np.abs(result.x - 1.0).max() <= 1e-6
    with pytest.raises(ConvergenceError) as err:
        solve_mixed(A, b, threads=8, escalate=False)  # the pure mode, for a dispatcher that prefers a CPU solver
    assert err.value.details["reason"] == "fp32_factor_breakdown" and err.value.details["iterations"] == 0
    with CudssSolver(precision="mixed", threads=8).factorize(A) as fac:  # the solver-table route does the same
        assert fac.exact and fac.stats["precision"] == "fp64" and fac.stats["arithmetic"] == "fp64emu53"
        assert fac.stats["escalated_from"] == "fp32" and fac.stats["inertia"] == (A.shape[0], 0, 0)
        assert fac.stats["timings"]["discarded"] > 0 and len(fac.stats["notes"]) == 1
        assert np.abs(fac.solve(b) - 1.0).max() <= 1e-6


def test_thin_steel_plate_from_the_project_assembly(request):
    """200 x 40 mm steel cantilever plates from fea.core.testing.box_mesh and fea.fem.assembly, three thicknesses.

    Measured: at 2 mm (condition 4e9) the float32 factor works; at 1 mm (6e10) the scaled float32 Cholesky
    breaks down and the unscaled one works; at 0.5 mm (1e12) float32 breaks down either way and the solver
    must move to a float64 factor. The relative residual is useless as a pass test here (8e-5 at 0.5 mm for
    every float64 solver); the backward error is 4e-16.
    """
    pytest.importorskip("fea.fem.assembly")
    import gpu_cases

    thick = gpu_cases.fea_plate((0.2, 0.04, 0.002))
    result = solve_mixed(thick.K, thick.b, threads=8)
    assert result.converged and result.fallback_from is None and result.precision == "fp32-factor+fp64-pcg"
    assert result.iterations <= 15 and result.backward_error <= NORMWISE_FLOOR  # measured 9 iterations

    middle = gpu_cases.fea_plate((0.2, 0.04, 0.001))
    result = solve_mixed(middle.K, middle.b, threads=8)
    assert result.converged and result.backward_error <= NORMWISE_FLOOR
    assert result.fallback_from is None and result.notes  # float32 unscaled (20 iterations) or a float64 factor
    assert result.precision.split("-")[0] in ("fp32", "fp64emu53")

    thin = gpu_cases.fea_plate((0.2, 0.04, 0.0005))  # 12,240 dofs, condition 1e12
    assert thin.n == 12240
    result = solve_mixed(thin.K, thin.b, threads=8)
    assert result.converged and result.fallback_from is None and result.precision.startswith("fp64emu53-factor")
    assert any("float32 factor replaced" in n and "broke down" in n for n in result.notes)
    assert result.componentwise_backward_error == result.stats["componentwise_backward_error"]
    assert result.backward_error <= NORMWISE_FLOOR and result.stats["componentwise_backward_error"] <= COMPONENTWISE_FLOOR
    assert backward_error(thin.K, result.x, thin.b) <= NORMWISE_FLOOR
    assert result.residual > 1e-6  # measured 8e-5: the relative residual cannot be the pass test
    x_double = direct_double(thin)
    assert relative_residual(thin.K, x_double, thin.b) > 1e-6  # the float64 direct solve is no better
    assert rel_diff(result.x, x_double) <= 1e-4  # condition 1e12 times 1e-16
    with pytest.raises(ConvergenceError) as err:
        solve_mixed(thin.K, thin.b, threads=8, escalate=False)
    assert err.value.details["reason"] == "fp32_factor_breakdown"


def test_existing_factor_preconditions_a_neighbouring_design(block):
    """The factor of K solves K + alpha M (an implicit dynamics matrix): more iterations, same accuracy, factor kept."""
    K2 = (block.K + NEIGHBOUR_SHIFT * block.M).tocsr()
    fac = CudssSolver(precision="mixed", threads=8).factorize(block.K)
    try:
        own = fac.solve_refined(block.b)
        result = solve_mixed(K2, block.b, factorization=fac)
        assert result.converged and relative_residual(K2, result.x, block.b) <= RESIDUAL_TOL
        assert own.iterations < result.iterations <= 40
        assert any("reused" in note for note in result.notes)
        assert fac.solve_refined(block.b).residual <= RESIDUAL_TOL  # the factor is still alive
    finally:
        fac.free()


def test_matrix_free_operator_for_the_residual(block):
    """The float64 residual can come from any operator on CuPy arrays; the matrix only builds the factor."""
    with cp.cuda.Device(settings().gpu_device):
        Kg = csp.csr_matrix(block.K)

        class Operator:
            calls = 0

            def matvec(self, v):
                Operator.calls += 1
                return Kg @ v

        result = solve_mixed(block.K, block.b, operator=Operator(), threads=8)
        assert result.converged and relative_residual(block.K, result.x, block.b) <= RESIDUAL_TOL
        assert Operator.calls >= result.iterations
        assert result.stats["componentwise_backward_error"] is None  # needs |A|, which the operator did not offer
        plain = solve_mixed(block.K, block.b, operator=lambda v: Kg @ v, threads=8)
        assert plain.converged and plain.iterations == result.iterations
    with pytest.raises(InputError):
        with CudssSolver(precision="mixed", threads=8).factorize(block.K) as fac:
            fac.solve_refined(block.b, matrix=block.K, operator=lambda v: v)


def test_cupy_matrix_and_vector_in_without_a_host_round_trip(block):
    with cp.cuda.Device(settings().gpu_device):
        Kg = csp.csr_matrix(block.K)
        bg = cp.asarray(block.b)
        with CudssSolver(precision="mixed", threads=8).factorize(Kg) as fac:
            assert fac.matrix.data is Kg.data and fac.matrix.indices is Kg.indices  # shared, not copied
            result = fac.solve_refined(bg)
        assert isinstance(result.x, np.ndarray) and relative_residual(block.K, result.x, block.b) <= RESIDUAL_TOL
        assert float(cp.abs(Kg.data).max()) > 0  # freeing the factor left the caller's matrix alone
        again = solve_mixed(Kg, bg, threads=8)
        assert again.converged and rel_diff(again.x, result.x) <= 1e-10


def test_several_right_hand_sides_and_warm_start(block):
    rng = np.random.default_rng(7)
    B = np.column_stack([block.b, rng.standard_normal(block.n), rng.standard_normal(block.n)])
    result = solve_mixed(block.K, B, threads=8)
    assert result.x.shape == B.shape and result.converged
    assert relative_residual(block.K, result.x, B) <= RESIDUAL_TOL
    assert len(result.stats["iterations_per_rhs"]) == 3 and result.iterations == max(result.stats["iterations_per_rhs"])
    warm = solve_mixed(block.K, B, x0=result.x, threads=8)
    assert warm.converged and warm.iterations == 0  # the start vectors already meet the tolerance


def test_solver_convenience_call_and_bad_method(block):
    solver = CudssSolver(precision="mixed", threads=8, tol=1e-8, maxiter=20)
    result = solver.solve(block.K, block.b)
    assert result.converged and result.residual <= 1e-8 and "total" in result.timings
    with solver.factorize(block.K) as fac:
        assert fac.exact is False and fac.stats["precision"] == "fp32" and fac.stats["mode"] == "mixed"
        assert relative_residual(block.K, fac.solve(block.b), block.b) > RESIDUAL_TOL  # the raw factor is float32
        assert fac.solve_refined(block.b, method="gmres").precision == "fp32-factor+fp64-gmres"
        with pytest.raises(InputError):
            fac.solve_refined(block.b, method="jacobi")
