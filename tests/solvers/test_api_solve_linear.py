"""fea.solvers.api: backend chain, fallbacks, non-convergence reporting, mixed precision, several RHS.

Fake backends are registered in the solver name table for the duration of a test, so these tests pass
whether or not the oracle (MUMPS, CHOLMOD) and GPU (cuDSS) modules exist yet.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from test_cpu_problems import elasticity, thin_plate

from fea.core.config import settings
from fea.core.errors import ConvergenceError, InputError, SolverError, ToolMissingError
from fea.solvers import api, base
from fea.solvers.base import SOLVER_FACTORIES, SolveResult, relative_residual
from fea.solvers.cpu import SuperLUSolver

TOL = 1e-10


# ------------------------------------------------------------------------------------- fake backends


class FailingSolver:
    name = "fake_fail"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        raise SolverError("boom: fake factorization failure")


class MissingSolver:
    name = "fake_missing"

    def __init__(self):
        raise ToolMissingError("fake tool is not installed", hint="nothing to do")


class MixedSolver:
    """An FP32 factor (exact=False): the dispatcher must run its FP64 Krylov loop around it."""

    name = "fake_mixed"

    def __init__(self, precision: str = "mixed", threads: int | None = None):
        self.precision = precision

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return SuperLUSolver(dtype="float32").factorize(A)


class _Jacobi:
    exact = False

    def __init__(self, A):
        self.n = A.shape[0]
        self._d = 1.0 / A.diagonal()
        self.stats = {"precision": "fp64-diagonal"}

    def solve(self, b):
        return self._d * b if b.ndim == 1 else self._d[:, None] * b

    def free(self):
        pass


class NoConvSolver:
    """A preconditioner far too weak to converge within a few iterations."""

    name = "fake_noconv"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _Jacobi(A)


class _Sloppy:
    """Claims to be exact but solves only to float32 accuracy: the dispatcher must polish it."""

    exact = True

    def __init__(self, A):
        self._f = SuperLUSolver(dtype="float32").factorize(A)
        self.n = A.shape[0]
        self.stats = {"precision": "fp64"}

    def solve(self, b):
        return self._f.solve(b)

    def free(self):
        self._f.free()


class SloppySolver:
    name = "fake_sloppy"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _Sloppy(A)


FAKES = {"fake_fail": "FailingSolver", "fake_missing": "MissingSolver", "fake_mixed": "MixedSolver",
         "fake_noconv": "NoConvSolver", "fake_sloppy": "SloppySolver"}


@pytest.fixture
def fakes(monkeypatch):
    for name, cls in FAKES.items():
        monkeypatch.setitem(SOLVER_FACTORIES, name, f"{__name__}:{cls}")
    monkeypatch.setattr(api, "CPU_FALLBACK_ORDER", ("superlu",))
    return monkeypatch


@pytest.fixture(scope="module")
def block():
    return elasticity((8, 3, 3))


# --------------------------------------------------------------------------------------------- chain


def test_backend_chain_order(monkeypatch):
    monkeypatch.setattr(api, "_gpu_allowed", lambda: True)  # this test is about the order, not the off switch
    monkeypatch.setattr(api, "gpu_present", lambda: True)
    assert api.backend_chain() == ["cudss", "cholmod", "mumps", "superlu"]
    assert api.backend_chain(device="cpu") == ["cholmod", "mumps", "superlu"]
    assert api.backend_chain(positive_definite=False) == ["cudss", "mumps", "superlu"]  # never CHOLMOD by routing
    assert api.backend_chain(symmetric=False) == ["cudss", "mumps", "superlu"]
    assert api.backend_chain("superlu", positive_definite=False) == ["superlu", "mumps"]
    assert api.backend_chain("pcg_amg", positive_definite=False) == ["pcg_amg", "mumps", "superlu"]
    assert api.backend_chain("cholmod", positive_definite=False) == ["cholmod", "mumps", "superlu"]  # by name only
    assert api.backend_chain(device="cpu", positive_definite=False) == ["mumps", "superlu"]
    monkeypatch.setattr(api, "gpu_present", lambda: False)
    assert api.backend_chain() == ["cholmod", "mumps", "superlu"]
    assert api.backend_chain(device="gpu")[0] == "cudss"  # asked for: tried, and noted if it fails
    assert api.backend_chain(device=1)[0] == "cudss"
    assert api.backend_chain("pcg_amg") == ["pcg_amg", "cholmod", "mumps", "superlu"]
    assert api.backend_chain("superlu") == ["superlu", "cholmod", "mumps"]
    assert api.backend_chain(SuperLUSolver()) == ["superlu", "cholmod", "mumps"]
    assert api.backend_chain("pcg_amg", fallback=False) == ["pcg_amg"]


def test_unknown_backend_and_bad_options(block):
    with pytest.raises(InputError) as err:
        api.solve_linear(block.A, block.b, backend="pardiso")
    assert err.value.code == "invalid_input" and "superlu" in err.value.hint
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, backend="cudss", device="cpu")
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, backend="cholmod", symmetric=False)
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, backend=object())
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, precision="half")
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, device="tpu")
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, tol=2.0)
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b[:-1])


# ---------------------------------------------------------------------------------------- real paths


def test_auto_on_cpu_solves_and_names_the_fallback(block):
    res = api.solve_linear(block.A, block.b, device="cpu")
    assert res.converged
    assert res.residual <= TOL
    assert res.residual == pytest.approx(relative_residual(block.A, res.x, block.b))
    assert res.backend in ("mumps", "cholmod", "superlu")
    if res.backend == "cholmod":
        assert res.fallback_from is None
    else:  # the oracle environment is not usable here; the note says why
        assert res.fallback_from == "cholmod"
        assert any(n.startswith("cholmod:") for n in res.notes)
    assert res.stats["accepted_by"] == "relative_residual"
    assert {"factor", "solve", "total"} <= set(res.timings)


def test_superlu_backend_multiple_rhs(block):
    B = np.column_stack([block.b, 2.0 * block.b, np.linspace(-1.0, 1.0, block.n)])
    res = api.solve_linear(block.A, B, backend="superlu")
    assert res.x.shape == B.shape
    assert res.converged and res.backend == "superlu" and res.fallback_from is None
    assert res.residual <= TOL
    assert res.residual == pytest.approx(relative_residual(block.A, res.x, B))
    assert res.precision == "fp64" and res.iterations == 0


def test_pcg_amg_backend_with_near_nullspace(block):
    res = api.solve_linear(block.A, block.b, backend="pcg_amg", near_nullspace=block.near_nullspace)
    assert res.converged and res.backend == "pcg_amg"
    assert res.precision == "fp64-amg-pcg"
    assert 0 < res.iterations <= 100
    assert res.residual <= TOL
    assert res.stats["factor"]["near_nullspace_columns"] == 6


def test_factorize_for_repeated_solves(block):
    with api.factorize(block.A, backend="superlu") as system:
        assert system.backend == "superlu" and system.factor_seconds > 0
        r1 = system.solve(block.b)
        r2 = system.solve(-3.0 * block.b)
        assert r1.converged and r2.converged
        assert r1.timings["factor"] == 0.0 and r2.timings["factor"] == 0.0  # factored once, up front
        np.testing.assert_allclose(r2.x, -3.0 * r1.x, rtol=0, atol=1e-13 * np.abs(r2.x).max())
    with pytest.raises(InputError):
        system.solve(np.ones(3))


def test_symmetric_indefinite_through_superlu():
    q = elasticity((8, 3, 3), with_mass=True)
    lam = np.sort(sla.eigsh(q.A, k=4, M=q.M, sigma=0, which="LM", return_eigenvectors=False))
    S = sp.csr_array(q.A - 0.5 * (lam[2] + lam[3]) * q.M)
    res = api.solve_linear(S, q.b, backend="superlu", positive_definite=False)
    assert res.converged and res.residual <= TOL


def test_thin_wall_accepted_on_backward_error():
    p = thin_plate()
    res = api.solve_linear(p.A, p.b, backend="superlu")
    assert res.converged
    assert res.residual > TOL  # float64 cannot evaluate it lower for this bending load (measured 6e-8)
    assert res.stats["accepted_by"] == "backward_error"
    assert res.stats["componentwise_backward_error"] <= api.DEFAULT_BACKWARD_TOL
    assert res.stats["residual_floor_estimate"] > TOL
    assert any("rounding floor" in n for n in res.notes)
    strict = api.solve_linear(p.A, p.b, backend="superlu", backward_tol=None, fallback=False)
    assert not strict.converged
    assert any("NOT CONVERGED" in n for n in strict.notes)


def test_backward_error_is_the_contract_one_and_always_filled(block):
    for p, kw in ((block, {}), (thin_plate(), {}), (block, {"tol": 1e-6, "backend": "pcg_amg"})):
        res = api.solve_linear(p.A, np.column_stack([p.b, 3.0 * p.b]), **{"backend": "superlu", **kw})
        assert res.backward_error == pytest.approx(base.backward_error(p.A, res.x, np.column_stack([p.b, 3.0 * p.b])))


# ---------------------------------------------------------------------------------- fake-backend paths


def test_failing_backend_falls_back(fakes, block):
    res = api.solve_linear(block.A, block.b, backend="fake_fail")
    assert res.converged and res.backend == "superlu"
    assert res.fallback_from == "fake_fail"
    assert res.stats["attempts"][0]["outcome"] == "factor_failed"
    assert any("boom" in n for n in res.notes)


def test_unavailable_backend_is_skipped(fakes, block):
    res = api.solve_linear(block.A, block.b, backend="fake_missing")
    assert res.converged and res.backend == "superlu" and res.fallback_from == "fake_missing"
    assert res.stats["attempts"][0]["outcome"] == "unavailable"
    assert "tool_missing" in res.notes[0]


def test_auto_order_falls_through_in_order(fakes, block):
    fakes.setattr(api, "AUTO_ORDER", ("fake_missing", "fake_fail", "fake_noconv", "superlu"))
    res = api.solve_linear(block.A, block.b, device="cpu", max_refinement_iterations=5)
    assert res.converged and res.backend == "superlu" and res.fallback_from == "fake_missing"
    assert [a["backend"] for a in res.stats["attempts"]] == ["fake_missing", "fake_fail", "fake_noconv", "fake_noconv", "superlu"]
    assert [a["outcome"] for a in res.stats["attempts"]] == ["unavailable", "factor_failed", "factored", "not_converged", "factored"]


def test_mixed_precision_loop(fakes, block):
    res = api.solve_linear(block.A, block.b, backend="fake_mixed", fallback=False)
    assert res.converged and res.backend == "fake_mixed" and res.fallback_from is None
    assert res.precision == "fp32-factor+fp64-pcg"
    assert 1 <= res.iterations <= 10  # measured 3
    assert res.residual <= TOL
    assert len(res.stats["residual_history"]) == res.iterations + 1


def test_mixed_precision_switches_to_gmres_on_negative_pivots(fakes):
    p = elasticity((20, 10, 1), (0.1, 0.05, 0.001))  # 1 mm wall, cond about 4e9
    negative = SuperLUSolver(dtype="float32").factorize(p.A).stats["nonpositive_pivots"]
    res = api.solve_linear(p.A, p.b, backend="fake_mixed", fallback=False)
    print(f"1 mm wall: fp32 factor with {negative} non-positive pivots, {res.precision}, {res.iterations} iterations")
    assert res.converged and res.iterations <= api.DEFAULT_MAX_REFINEMENT_ITERATIONS
    if negative:
        assert res.precision == "fp32-factor+fp64-gmres"
        assert any("switched to GMRES" in n for n in res.notes)


def test_non_convergence_falls_back(fakes, block):
    res = api.solve_linear(block.A, block.b, backend="fake_noconv", max_refinement_iterations=5)
    assert res.converged and res.backend == "superlu" and res.fallback_from == "fake_noconv"
    assert any("fake_noconv: not converged" in n for n in res.notes)


def test_non_convergence_is_reported_not_hidden(fakes, block):
    res = api.solve_linear(block.A, block.b, backend="fake_noconv", fallback=False, max_refinement_iterations=5)
    assert not res.converged
    assert res.backend == "fake_noconv" and res.iterations == 5
    assert res.residual > TOL
    assert res.residual == pytest.approx(relative_residual(block.A, res.x, block.b))
    assert any("NOT CONVERGED" in n for n in res.notes)
    assert res.stats["krylov"]["reason"] == "max_iterations"


def test_exact_backend_that_misses_is_polished(fakes, block):
    res = api.solve_linear(block.A, block.b, backend="fake_sloppy", fallback=False)
    assert res.converged and res.backend == "fake_sloppy"
    assert 1 <= res.iterations <= api.POLISH_MAX_ITERATIONS
    assert any("polished" in n for n in res.notes)


def test_everything_fails_raises(fakes, block):
    with pytest.raises(SolverError) as err:
        api.solve_linear(block.A, block.b, backend="fake_fail", fallback=False)
    assert err.value.details["attempts"][0]["outcome"] == "factor_failed"


def test_mixed_precision_several_rhs(fakes, block):
    B = np.column_stack([block.b, -block.b])
    res = api.solve_linear(block.A, B, backend="fake_mixed", fallback=False)
    assert res.converged and res.x.shape == B.shape and res.residual <= TOL
    assert res.stats["krylov"]["n_rhs"] == 2


# ------------------------------------------------------------------------------------- availability


def test_available_backends():
    status = api.available_backends()
    assert set(status) == set(base.SOLVER_FACTORIES) - set(FAKES)
    assert status["superlu"] == "ok"
    assert status["pcg_amg"] == "ok"
    for name, value in status.items():
        assert value == "ok" or value.startswith("unavailable: "), (name, value)


@pytest.mark.gpu
def test_gpu_request_always_ends_with_an_answer(block):
    res = api.solve_linear(block.A, block.b, device="gpu")
    assert res.converged and res.residual <= TOL
    assert res.backend == "cudss" or res.fallback_from == "cudss"


def test_repeated_solves_keep_their_own_notes(fakes, block):
    with api.factorize(block.A, backend="fake_sloppy", fallback=False) as system:
        r1 = system.solve(block.b)
        r2 = system.solve(2.0 * block.b)
    assert sum("polished" in n for n in r1.notes) == 1
    assert sum("polished" in n for n in r2.notes) == 1


# ------------------------------------------------------------------------------------- threads


def test_thread_count_comes_from_argument_then_environment(block, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert api.solve_linear(block.A, block.b, backend="superlu").stats["threads"] == 3
    assert api.solve_linear(block.A, block.b, backend="superlu", threads=2).stats["threads"] == 2
    monkeypatch.setenv("OMP_NUM_THREADS", "not a number")
    assert api._thread_count(None) == settings().cpu_threads
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert api._thread_count(None) == settings().cpu_threads
    with pytest.raises(InputError):
        api.solve_linear(block.A, block.b, backend="superlu", threads=0)


# --------------------------------------------------------------- factors with their own refined solve


class _Refined:
    """A factor with ``solve_refined``; it fails for tolerances below ``reachable``."""

    exact = False
    reachable = 0.0
    calls: list[float] = []

    def __init__(self, A):
        self._f = SuperLUSolver().factorize(A)
        self.n = A.shape[0]
        self.stats = {"precision": "fp32"}

    def solve(self, b):
        return self._f.solve(b)

    def solve_refined(self, b, *, tol, maxiter):
        type(self).calls.append(tol)
        if tol < self.reachable:
            raise ConvergenceError("fake stall", details={"residual": self.reachable, "iterations": maxiter, "reason": "stagnation"})
        return SolveResult(x=self._f.solve(b), residual=0.0, backend="fake_refined", precision="fp32-factor+fp64-pcg",
                           iterations=4, converged=True, stats={"reason": "tolerance", "history": [1.0, 1e-12]})

    def free(self):
        self._f.free()


class RefinedSolver:
    name = "fake_refined"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _Refined(A)


@pytest.mark.parametrize("reachable, expected_calls", [(0.0, 1), (5e-11, 2)])
def test_own_refined_solve_is_used_with_a_margin(monkeypatch, block, reachable, expected_calls):
    monkeypatch.setitem(SOLVER_FACTORIES, "fake_refined", f"{__name__}:RefinedSolver")
    monkeypatch.setattr(_Refined, "reachable", reachable)
    monkeypatch.setattr(_Refined, "calls", [])
    res = api.solve_linear(block.A, block.b, backend="fake_refined", fallback=False)
    assert res.converged and res.iterations == 4 and res.stats["residual_history"] == [1.0, 1e-12]
    assert res.residual == pytest.approx(relative_residual(block.A, res.x, block.b))  # measured, not the solver's claim
    assert len(_Refined.calls) == expected_calls
    assert _Refined.calls[0] == pytest.approx(api.REFINED_TOL_MARGIN * TOL)


class _RefinedWithNotes(_Refined):
    """The same, and its refined solve reports a note of its own, as the GPU factor does at the round-off floor."""

    floor = "stopped at the float64 round-off floor: ||b-Ax||/||b|| = 4.7e-11 is above the solver's own target of 1e-11"

    def solve_refined(self, b, *, tol, maxiter):
        result = super().solve_refined(b, tol=tol, maxiter=maxiter)
        result.notes.append(self.floor)
        return result


class NotedSolver:
    name = "fake_noted"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _RefinedWithNotes(A)


def test_the_notes_of_a_refined_solve_name_its_own_target_and_the_tolerance_asked_for(monkeypatch, block):
    """Was: "cudss: its own loop aims at 0.1 times tol" beside "... is above tol = 1e-11", in a study whose tolerance is 1e-10."""
    monkeypatch.setitem(SOLVER_FACTORIES, "fake_noted", f"{__name__}:NotedSolver")
    monkeypatch.setattr(_Refined, "calls", [])
    res = api.solve_linear(block.A, block.b, backend="fake_noted", fallback=False, tol=1e-10)
    assert res.converged and _Refined.calls == [pytest.approx(1e-11)]
    assert res.notes[-2:] == [_RefinedWithNotes.floor,
                              "fake_noted: its own loop aims at 0.1 times the tolerance asked for, which is 1e-10 (the solver.tolerance of a study)"]
    assert not any("tol = " in note or note.endswith("times tol") for note in res.notes)
    assert api._refined_aim_note("cudss", 1e-8).endswith("0.1 times the tolerance asked for, which is 1e-08 (the solver.tolerance of a study)")
    # a refined solve without notes of its own gets none added
    monkeypatch.setitem(SOLVER_FACTORIES, "fake_refined", f"{__name__}:RefinedSolver")
    assert not any("its own loop" in note for note in api.solve_linear(block.A, block.b, backend="fake_refined", fallback=False).notes)


def test_the_note_of_the_round_off_floor_calls_the_target_the_solver_s_own():
    """The words of the GPU factor's note (no device is touched): its target is not called "tol", which a study's tolerance is."""
    pytest.importorskip("cupy")
    from fea.solvers.gpu.factorization import floor_note

    said = floor_note(4.7e-11, 1e-11, 1.1e-16)
    assert said == ("stopped at the float64 round-off floor: ||b-Ax||/||b|| = 4.7e-11 is above the solver's own target of 1e-11; "
                    "backward error 1.1e-16 normwise, which is what a float64 direct solve gives")
    assert "tol" not in said
    assert "backward error 1.1e-16 normwise, 2.0e-16 componentwise, which is" in floor_note(4.7e-11, 1e-11, 1.1e-16, 2e-16)


# ------------------------------------------------------------------------------------- real GPU


def _need_cudss():
    if api.available_backends()["cudss"] != "ok":
        pytest.skip("cuDSS is not available")


@pytest.mark.gpu
@pytest.mark.parametrize("make", [lambda: elasticity((8, 3, 3)), thin_plate], ids=["block", "thin_plate"])
def test_cudss_mixed_agrees_with_superlu(make):
    _need_cudss()
    p = make()
    res = api.solve_linear(p.A, p.b, backend="cudss", fallback=False)
    ref = api.solve_linear(p.A, p.b, backend="superlu")
    assert res.converged and res.backend == "cudss" and res.precision.startswith("fp32-factor")
    assert res.iterations <= 15 and res.stats["componentwise_backward_error"] <= api.DEFAULT_BACKWARD_TOL
    assert np.linalg.norm(res.x - ref.x) <= 1e-7 * np.linalg.norm(ref.x)


@pytest.mark.gpu
def test_cupy_matrix_goes_to_the_gpu_solver_without_a_host_copy(block, monkeypatch):
    _need_cudss()
    import cupy as cp
    import cupyx.scipy.sparse as csp

    from fea.core.gpu import resolve_device

    with cp.cuda.Device(resolve_device()):
        G = csp.csr_matrix(sp.csr_matrix(block.A))

        def no_download(self, *a, **k):
            raise AssertionError("the matrix was copied to the host")

        with monkeypatch.context() as m:
            m.setattr(csp.csr_matrix, "get", no_download)
            res = api.solve_linear(G, block.b, backend="cudss", fallback=False)
        cpu = api.solve_linear(G, block.b, backend="superlu")  # a CPU backend may download it
    assert res.converged and res.residual <= TOL and isinstance(res.x, np.ndarray)
    assert res.residual == pytest.approx(relative_residual(block.A, res.x, block.b), rel=0.5)
    assert np.linalg.norm(res.x - cpu.x) <= 1e-8 * np.linalg.norm(cpu.x)


# ------------------------------------------------------------------------- acceptance and ownership


class _Scaled:
    """Claims to be exact but returns the direct answer times 0.9."""

    exact = True

    def __init__(self, A):
        self._f = SuperLUSolver().factorize(A)
        self.n = A.shape[0]
        self.stats = {}

    def solve(self, b):
        return 0.9 * self._f.solve(b)

    def free(self):
        self._f.free()


class ClosableSolver:
    """Counts what is opened and closed, like an oracle solver with its worker process."""

    name = "fake_closable"
    opened = closed = 0

    def __init__(self, broken: bool = False):
        self.broken = broken
        type(self).opened += 1

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        if self.broken:
            raise SolverError("boom")
        return SuperLUSolver().factorize(A)

    def close(self):
        type(self).closed += 1


class ScaledSolver:
    name = "fake_scaled"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _Scaled(A)


def test_ten_percent_wrong_answer_on_a_very_thin_plate_is_not_accepted(monkeypatch):
    """Its normwise backward error is below 1e-12, so that measure cannot be the one that decides."""
    p = elasticity((40, 8, 1), (0.2, 0.04, 0.0005))
    monkeypatch.setattr(api, "POLISH_MAX_ITERATIONS", 1)
    monkeypatch.setattr(api.FactoredSystem, "_krylov", lambda self, b, x0, maxiter: (x0, api.KrylovInfo("pcg", False, 1, 1.0, "stagnated"), []))
    bad = api.solve_linear(p.A, p.b, backend=ScaledSolver(), fallback=False)
    assert bad.backward_error < 1e-12
    assert not bad.converged and any("NOT CONVERGED" in n for n in bad.notes)
    good = api.solve_linear(p.A, p.b, backend="superlu")
    assert good.converged and good.residual > 1e-6 and good.stats["componentwise_backward_error"] <= api.DEFAULT_BACKWARD_TOL


def test_solvers_created_here_are_closed_and_given_ones_are_not(monkeypatch, block):
    monkeypatch.setitem(SOLVER_FACTORIES, "fake_closable", f"{__name__}:ClosableSolver")
    monkeypatch.setattr(ClosableSolver, "opened", 0)
    monkeypatch.setattr(ClosableSolver, "closed", 0)
    assert api.solve_linear(block.A, block.b, backend="fake_closable").converged
    assert (ClosableSolver.opened, ClosableSolver.closed) == (1, 1)
    mine = ClosableSolver()
    for _ in range(3):
        res = api.solve_linear(block.A, block.b, backend=mine)
        assert res.converged and res.backend == "fake_closable" and res.fallback_from is None
    assert (ClosableSolver.opened, ClosableSolver.closed) == (2, 1)
    res = api.solve_linear(block.A, block.b, backend=ClosableSolver(broken=True))
    assert res.converged and res.fallback_from == "fake_closable"
    assert ClosableSolver.closed == 1


def test_failed_factorization_closes_the_solver(monkeypatch, block):
    monkeypatch.setitem(SOLVER_FACTORIES, "fake_closable", f"{__name__}:ClosableSolver")
    monkeypatch.setattr(ClosableSolver, "closed", 0)
    monkeypatch.setattr(ClosableSolver, "factorize", FailingSolver.factorize)
    with pytest.raises(SolverError):
        api.solve_linear(block.A, block.b, backend="fake_closable", fallback=False)
    assert ClosableSolver.closed == 1


# ------------------------------------------------------------------ precision request, in-backend escalation


class _EscalatedFactor:
    """A factor that reports a change of precision made inside the backend, as cuDSS does."""

    exact = True

    def __init__(self, A, precision):
        self._f = SuperLUSolver().factorize(A)
        self.n = A.shape[0]
        self.stats = {"precision": "fp64", "arithmetic": "fp64emu53"}
        if precision == "mixed":
            self.stats["escalated_from"] = "fp32"

    def solve(self, b):
        return self._f.solve(b)

    def free(self):
        self._f.free()


class FakeGpuSolver:
    """Stands in for a GPU backend: records what the dispatcher asks its constructor for."""

    name = "fake_gpu"
    asked: list[dict] = []

    def __init__(self, precision: str = "mixed", device: int = 0, threads: int | None = None):
        self.precision = precision
        type(self).asked.append({"precision": precision, "device": device})

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        return _EscalatedFactor(A, self.precision)


@pytest.fixture
def fake_gpu(monkeypatch):
    monkeypatch.setitem(SOLVER_FACTORIES, "fake_gpu", f"{__name__}:FakeGpuSolver")
    monkeypatch.setattr(api, "_GPU_BACKENDS", frozenset({"cudss", "fake_gpu"}))
    monkeypatch.setattr(api, "_gpu_allowed", lambda: True)
    monkeypatch.setattr(api.FactoredSystem, "_gpu_index", lambda self: 0)
    monkeypatch.setattr(FakeGpuSolver, "asked", [])
    return monkeypatch


def test_precisions_are_mixed_emulated_and_double():
    assert api.PRECISIONS == ("mixed", "emulated", "double")
    assert inspect.signature(api.solve_linear).parameters["precision"].default == "mixed"  # the default is unchanged
    assert inspect.signature(api.factorize).parameters["precision"].default == "mixed"


@pytest.mark.parametrize("precision", ["mixed", "emulated", "double"])
def test_the_precision_request_reaches_a_gpu_backend(precision, fake_gpu, block):
    res = api.solve_linear(block.A, block.b, backend="fake_gpu", precision=precision, fallback=False)
    assert res.converged and res.backend == "fake_gpu"
    assert FakeGpuSolver.asked == [{"precision": precision, "device": 0}]
    assert res.stats["precision_requested"] == precision


def test_a_change_of_precision_inside_the_backend_is_reported_without_a_fallback(fake_gpu, block):
    swapped = api.solve_linear(block.A, block.b, backend="fake_gpu", precision="mixed", fallback=False)
    assert swapped.converged and swapped.fallback_from is None  # the backend did not change
    assert swapped.stats["escalated_from"] == "fp32" and swapped.stats["arithmetic"] == "fp64emu53"
    assert swapped.stats["factor"]["escalated_from"] == "fp32"
    steady = api.solve_linear(block.A, block.b, backend="fake_gpu", precision="emulated", fallback=False)
    assert steady.stats["arithmetic"] == "fp64emu53" and "escalated_from" not in steady.stats
    plain = api.solve_linear(block.A, block.b, backend="superlu", fallback=False)
    assert "arithmetic" not in plain.stats and "escalated_from" not in plain.stats


def test_cpu_backends_take_any_precision_request_and_factor_in_float64(block):
    for precision in api.PRECISIONS:
        res = api.solve_linear(block.A, block.b, backend="superlu", precision=precision, fallback=False)
        assert res.converged and res.precision == "fp64" and res.stats["precision_requested"] == precision
    with pytest.raises(InputError) as err:
        api.solve_linear(block.A, block.b, backend="superlu", precision="quad")
    assert "'emulated'" in err.value.hint


def test_a_symmetric_indefinite_system_is_never_routed_to_cholmod(monkeypatch, block):
    """Whatever fails before it: the chain for a matrix not promised positive definite has no CHOLMOD."""
    monkeypatch.setattr(api, "_gpu_allowed", lambda: True)
    for present in (True, False):
        monkeypatch.setattr(api, "gpu_present", lambda present=present: present)
        for device in ("auto", "cpu", "gpu", 0):
            assert "cholmod" not in api.backend_chain(device=device, positive_definite=False)
        for name in ("mumps", "superlu", "pcg_amg", "cudss"):
            assert "cholmod" not in api.backend_chain(name, positive_definite=False)
    monkeypatch.setitem(SOLVER_FACTORIES, "mumps", f"{__name__}:FailingSolver")  # MUMPS down: SuperLU, not CHOLMOD
    shifted = sp.csr_array(block.A - 0.5 * float(block.A.diagonal().min()) * sp.eye_array(block.n))
    res = api.solve_linear(shifted, block.b, device="cpu", positive_definite=False, keep_workers=False)
    assert res.converged and res.backend == "superlu" and res.fallback_from == "mumps"
    assert [a["backend"] for a in res.stats["attempts"]] == ["mumps", "superlu"]


@pytest.mark.gpu
def test_emulated_float64_through_the_dispatcher(block):
    if api.available_backends()["cudss"] != "ok":
        pytest.skip("cuDSS is not available")
    res = api.solve_linear(block.A, block.b, backend="cudss", precision="emulated", fallback=False)
    assert res.converged and res.backend == "cudss" and res.fallback_from is None
    assert res.stats["arithmetic"] == "fp64emu53" and res.stats["factor"]["precision"] == "fp64"
    assert res.stats["factor"]["inertia"] == (block.n, 0, 0)
