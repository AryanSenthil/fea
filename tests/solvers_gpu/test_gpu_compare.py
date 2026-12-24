"""The GPU answers against independent CPU solvers: SciPy SuperLU, MUMPS (oracle environment), and the dispatcher."""

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from fea.core.errors import ToolMissingError
from fea.solvers.base import backward_error, close_solver, get_solver, relative_residual
from fea.solvers.gpu import solve_mixed

pytestmark = pytest.mark.gpu

#: Agreement with a CPU double-precision solver on a well-conditioned system (measured 4e-14).
AGREEMENT_WELL_CONDITIONED = 1e-9
#: On thin walls two float64 direct solvers differ by 2e-8 to 1.1e-7 from each other (condition 1e9 to 1e10).
AGREEMENT_THIN_WALLED = 5e-7
#: Backward error (infinity norms) of an accepted solve; float64 direct solves give 1e-16 to 7e-16.
BACKWARD_ERROR_FLOOR = 2e-15


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def gpu_answers(case) -> dict[str, np.ndarray]:
    with get_solver("cudss", precision="double", threads=8).factorize(case.K) as fac:
        double = fac.solve(case.b)
    return {"double": double, "mixed": solve_mixed(case.K, case.b, threads=8).x}


def check(case, x_ref: np.ndarray, tol: float) -> None:
    for name, x in gpu_answers(case).items():
        assert rel_diff(x, x_ref) <= tol, (case.name, name, rel_diff(x, x_ref))
        assert backward_error(case.K, x, case.b) <= BACKWARD_ERROR_FLOOR, (case.name, name)
        # the GPU residual is as small as the CPU one (both sit on the float64 floor on thin walls)
        assert relative_residual(case.K, x, case.b) <= 3 * max(relative_residual(case.K, x_ref, case.b), 1e-12)


def test_against_superlu(block, plate_small):
    for case, tol in ((block, AGREEMENT_WELL_CONDITIONED), (plate_small, AGREEMENT_THIN_WALLED)):
        check(case, spla.splu(case.K.tocsc()).solve(case.b), tol)


def test_against_mumps(block, plate_small, tube):
    oracle = pytest.importorskip("fea.solvers.oracle")
    reference = {}
    try:
        mumps = oracle.MumpsSolver(threads=8)
    except ToolMissingError as exc:
        pytest.skip(f"the oracle environment is not available: {exc}")
    try:
        for case in (block, plate_small, tube):
            fac = mumps.factorize(case.K)
            reference[case.name] = fac.solve(case.b)
            fac.free()
    except ToolMissingError as exc:
        pytest.skip(f"the oracle environment is not available: {exc}")
    finally:
        close_solver(mumps)
    check(block, reference[block.name], AGREEMENT_WELL_CONDITIONED)
    check(plate_small, reference[plate_small.name], AGREEMENT_THIN_WALLED)
    check(tube, reference[tube.name], AGREEMENT_THIN_WALLED)


def test_through_the_dispatcher(block, plate_small):
    api = pytest.importorskip("fea.solvers.api")
    mixed = api.solve_linear(block.K, block.b, backend="cudss", precision="mixed", threads=8)
    assert mixed.converged and mixed.backend == "cudss" and mixed.fallback_from is None
    assert mixed.precision == "fp32-factor+fp64-pcg" and mixed.residual <= 1e-10
    double = api.solve_linear(block.K, block.b, backend="cudss", precision="double", threads=8)
    assert double.converged and double.backend == "cudss" and double.precision.startswith("fp64") and double.residual <= 1e-10
    assert rel_diff(mixed.x, double.x) <= 1e-8
    # thin-walled: the answer must come back converged from the GPU path, not from a CPU fallback
    thin = api.solve_linear(plate_small.K, plate_small.b, backend="cudss", precision="mixed", threads=8)
    assert thin.converged and thin.backend == "cudss", (thin.backend, thin.notes)
    assert backward_error(plate_small.K, thin.x, plate_small.b) <= BACKWARD_ERROR_FLOOR
