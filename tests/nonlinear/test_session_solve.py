"""The default linear solve of a nonlinear run: one solver kept open, cuDSS in float64 on an allowed GPU, else the CPU chain."""

import types

import numpy as np
import pytest
import scipy.sparse as sp
from nonlinear_helpers import assigned, faces, traction_vector, uniaxial_supports

from fea.core.errors import InputError, SolverError
from fea.core.materials import Material
from fea.core.study import ForceLoad, Frictionless, NonlinearOptions, SolverOptions, StudySpec
from fea.core.testing import box_mesh
from fea.nonlinear import linsolve, solve_nonlinear
from fea.nonlinear.linsolve import SessionSolve, gpu_usable
from fea.nonlinear.study import run_nonlinear_study

#: Relative residual a direct float64 solve of these well-conditioned systems must reach.
RESIDUAL_TOL = 1.0e-10

E, SY = 200e9, 250e6
HARDENING = Material(name="hardening", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, plastic_curve=[(SY, 0.0), (SY + 10e9, 1.0)])


def _grid_matrix(n: int = 12, shift: float = 0.0, skew: float = 0.0) -> sp.csr_matrix:
    """A 3D grid Laplacian (n^3 unknowns), shifted to make it indefinite, with an optional unsymmetric part."""
    one = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    eye = sp.identity(n)
    a = sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye) + sp.kron(sp.kron(eye, eye), one)
    a = a - shift * sp.identity(n**3)
    if skew:
        upper = sp.triu(a, k=1)
        a = a + skew * (upper - upper.T)
    return sp.csr_matrix(a)


def _rhs(n: int) -> np.ndarray:
    return np.random.default_rng(5).standard_normal(n)


def _residual(a, x, b) -> float:
    return float(np.linalg.norm(b - a @ x) / np.linalg.norm(b))


def test_small_systems_stay_in_this_process():
    a = _grid_matrix(8)
    b = _rhs(a.shape[0])
    with SessionSolve() as solver:
        x = solver(a, b)
        assert _residual(a, x, b) < RESIDUAL_TOL
        assert solver.info["backend"] == "superlu" and solver.info["residual"] < RESIDUAL_TOL
        assert solver.info["negative_pivots"] == 0 and solver.info["seconds"] > 0.0
        solver(a, 2.0 * b)
        assert solver.stats["solves"] == 2 and solver.stats["by_backend"] == {"superlu": 2}
        assert solver.backends_used == ["superlu"] and solver.stats["worst_residual"] < RESIDUAL_TOL
    with pytest.raises(SolverError) as info:
        solver(a, b)
    assert info.value.code == "solver_closed"
    solver.close()  # safe to call twice


def test_options_are_checked():
    with pytest.raises(InputError, match="cannot use the linear solver 'pcg_amg'"):
        SessionSolve(backend="pcg_amg")
    # CHOLMOD is for positive definite matrices; a Newton tangent can be indefinite, so it is refused by name
    with pytest.raises(InputError, match="cannot use the linear solver 'cholmod': a Cholesky factorisation"):
        SessionSolve(backend="cholmod")
    with pytest.raises(InputError, match="unknown GPU factor precision"):
        SessionSolve(gpu_precision="mixed")
    with pytest.raises(InputError, match="unknown device"):
        SessionSolve(device="tpu")
    with pytest.raises(InputError, match="runs on the GPU"):
        SessionSolve(backend="cudss", device="cpu")
    named = SessionSolve(backend="superlu", small_system_dof=0)
    a = _grid_matrix(6)
    named(a, _rhs(a.shape[0]))
    assert named.info["backend"] == "superlu"  # a named in-process solver is used whatever the size
    named.close()


@pytest.mark.parametrize("shift, skew", [(0.0, 0.0), (1.0, 0.0), (0.0, 0.3)])
def test_cpu_chain_solves_indefinite_and_unsymmetric_systems_with_one_pooled_worker(shift, skew):
    """Above the small-system size on the CPU: the dispatcher's chain for an indefinite matrix, MUMPS first."""
    api = pytest.importorskip("fea.solvers.api")
    chain = api.backend_chain("auto", "cpu", symmetric=skew == 0.0, positive_definite=False)
    assert "cholmod" not in chain  # a tangent that can be indefinite never goes to a Cholesky solver
    a = _grid_matrix(12, shift=shift, skew=skew)
    b = _rhs(a.shape[0])
    solver = SessionSolve(device="cpu", small_system_dof=0, threads=4)
    solver.symmetric = skew == 0.0
    try:
        x1 = solver(a, b)
        assert _residual(a, x1, b) < RESIDUAL_TOL
        if "mumps" not in solver.stats["by_backend"]:
            assert solver.stats["notes"] or chain[0] != "mumps", "another backend answered without a note saying why"
            pytest.skip(f"MUMPS is not available here: {solver.stats['by_backend']}, {solver.stats['notes']}")
        # the pivot signs MUMPS counts reach the driver (it reads them for limit and buckling points)
        negative = solver.info["negative_pivots"]
        if skew:
            assert negative is None
        else:
            assert negative == 0 if shift == 0.0 else negative > 0
        first = getattr(getattr(solver._cpu, "_solver", None), "worker_pid", None)
        shifted = sp.csr_matrix(a + sp.identity(a.shape[0]))
        x2 = solver(shifted, b)
        assert _residual(shifted, x2, b) < RESIDUAL_TOL  # the answer is for the new matrix, not the kept factor
        second = getattr(getattr(solver._cpu, "_solver", None), "worker_pid", None)
        assert first == second  # one worker process of the dispatcher's pool for the run (None: not exposed)
        assert solver.stats["by_backend"] == {"mumps": 2} and solver.stats["gpu_device"] is None
        assert solver.stats["refactorizations"] == 1  # the second matrix reused the analysis of the first
    finally:
        solver.close()
    assert solver._cpu is None


def test_cpu_chain_failure_goes_to_superlu_here_and_a_size_refusal_reaches_the_caller(monkeypatch):
    api = pytest.importorskip("fea.solvers.api")
    a = _grid_matrix(10, shift=1.0)
    b = _rhs(a.shape[0])

    def broken(*args, **options):
        raise SolverError("no backend could factor the matrix")

    monkeypatch.setattr(api, "factorize", broken)
    with SessionSolve(device="cpu", small_system_dof=0) as solver:
        x = solver(a, b)
        assert _residual(a, x, b) < RESIDUAL_TOL and solver.stats["by_backend"] == {"superlu": 1}
        assert any("the CPU solver chain failed" in note for note in solver.stats["notes"])

    def refused(*args, **options):
        raise SolverError("every faster backend failed, and SuperLU, the last resort, is not run above 100,000 unknowns",
                          code="superlu_refused", hint="what is missing: mumps (unavailable: no worker)")

    monkeypatch.setattr(api, "factorize", refused)
    with SessionSolve(device="cpu", small_system_dof=0) as solver:
        with pytest.raises(SolverError) as info:  # not swallowed: SuperLU here would run for hours on such a system
            solver(a, b)
        assert info.value.code == "superlu_refused" and "what is missing" in info.value.hint
        assert any("could not solve a system" in note for note in solver.stats["notes"])

    # the same limit holds for SuperLU in this process as the last resort, unless the owner names it
    monkeypatch.setattr(api, "factorize", broken)
    monkeypatch.setattr(api, "SUPERLU_FALLBACK_MAX_DOFS", 500)
    with SessionSolve(device="cpu", small_system_dof=0) as solver:
        with pytest.raises(SolverError) as info:
            solver(a, b)
        assert info.value.code == "superlu_refused" and "this system has 1,000" in info.value.message
    with SessionSolve(backend="superlu") as solver:
        assert _residual(a, solver(a, b), b) < RESIDUAL_TOL


def _with_mumps(solver: SessionSolve, a, b) -> np.ndarray:
    x = solver(a, b)
    if "mumps" not in solver.stats["by_backend"]:
        pytest.skip(f"MUMPS is not available here: {solver.stats['by_backend']}, {solver.stats['notes']}")
    return x


def test_mumps_keeps_its_analysis_between_the_tangents_of_a_run():
    """The real ``FactoredSystem.refactorize``: new values, one analysis, the pivot signs of the new matrix."""
    pytest.importorskip("fea.solvers.api")
    definite, b = _grid_matrix(10), _rhs(1000)
    # the shift moves a known number of eigenvalues below zero: the grid Laplacian's are sums of 2 - 2 cos(k pi / 11)
    one = 2.0 - 2.0 * np.cos(np.arange(1, 11) * np.pi / 11.0)
    values = (one[:, None, None] + one[None, :, None] + one[None, None, :]).ravel()
    solver = SessionSolve(device="cpu", small_system_dof=0, threads=4)
    try:
        assert _residual(definite, _with_mumps(solver, definite, b), b) < RESIDUAL_TOL
        assert solver.info["negative_pivots"] == 0
        kept = solver._cpu
        for count, shift in enumerate((1.0, 2.5), start=1):
            a = _grid_matrix(10, shift=shift)
            x = solver(a, b)
            assert _residual(a, x, b) < RESIDUAL_TOL and _residual(definite, x, b) > 1e-3  # for the new matrix, not the old one
            assert solver._cpu is kept and kept.last_refactorize["mode"] == linsolve.ANALYSIS_REUSED
            assert solver.stats["refactorizations"] == count
            assert solver.info["negative_pivots"] == int((values < shift).sum()) > 0
        # another pattern cannot reuse it: factored from the start, and not counted as reused
        other = _grid_matrix(9)
        assert _residual(other, solver(other, b[:729]), b[:729]) < RESIDUAL_TOL
        assert solver._cpu is not kept and kept._fact is None and solver.stats["refactorizations"] == 2
        last = solver._cpu
    finally:
        solver.close()
    assert solver._cpu is None and last._fact is None  # the factor and its worker are given back


def test_negative_pivots_are_read_from_a_count_or_from_the_inertia():
    class Result:
        stats = {"factor": {"inertia": (5, 2, 0)}}  # positive, negative, zero

    assert linsolve._negative_pivots(Result) == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_a_nearly_singular_tangent_is_accepted_on_its_backward_error(device):
    """At a limit load the relative residual cannot be small, the backward error can; a wrong answer passes neither."""
    if device == "gpu" and not gpu_usable()[0]:
        pytest.skip(gpu_usable()[1])
    a = _grid_matrix(10)
    lowest = 3.0 * (2.0 - 2.0 * np.cos(np.pi / 11.0))
    a = sp.csr_matrix(a - lowest * (1.0 - 1e-15) * sp.identity(1000))
    b = _rhs(1000)
    with SessionSolve(device=device, small_system_dof=0, threads=4) as solver:
        x = solver(a, b)
        assert np.abs(x).max() > 1e10 * np.abs(b).max()  # the solution along the mode that has lost its stiffness
        assert linsolve._backward_error(a, x, b) < linsolve.ACCEPT_BACKWARD
        assert set(solver.stats["by_backend"]) <= ({"cudss"} if device == "gpu" else {"mumps", "superlu"})
        res = linsolve._residual(a, x, b)
        assert solver._good_enough(a, x, b, res)
        wrong = x * (1.0 + 1e-6 * np.random.default_rng(1).standard_normal(1000))
        assert not solver._good_enough(a, wrong, b, linsolve._residual(a, wrong, b))
        assert not solver._good_enough(a, np.full(1000, np.nan), b, 0.0)


def test_a_wrong_answer_in_a_very_soft_part_is_not_good_enough():
    """One number for the whole system hides it: the soft part's residual is rounding next to the stiff part's."""
    stiff, soft = _grid_matrix(6), 1e-14 * _grid_matrix(6)
    a = sp.csr_matrix(sp.block_diag([stiff, soft]))
    exact = np.concatenate([_rhs(216), 1e3 * _rhs(216)])
    b = np.concatenate([stiff @ exact[:216], soft @ exact[216:]])
    wrong = exact.copy()
    wrong[216:] *= 1.5  # half too much deflection in the soft part
    r = b - a @ wrong
    normwise = np.abs(r).max() / (abs(a).sum(axis=1).max() * np.abs(wrong).max() + np.abs(b).max())
    assert normwise < 1e-13  # what the first version of this rule measured, and accepted
    with SessionSolve(device="cpu", accept_residual=1e-30) as solver:
        assert solver._good_enough(a, exact, b, linsolve._residual(a, exact, b))
        assert not solver._good_enough(a, wrong, b, linsolve._residual(a, wrong, b))


def test_gpu_switched_off_for_the_process_means_the_cpu_chain(monkeypatch):
    """``fea.core.gpu.gpu_allowed()`` false (``gpu_device`` none): no GPU is touched, and an explicit ask is noted."""
    gpu = pytest.importorskip("fea.core.gpu")
    if not hasattr(gpu, "gpu_allowed"):
        pytest.skip("this core has no GPU off switch")
    monkeypatch.setattr(gpu, "gpu_allowed", lambda: False)
    ok, why = gpu_usable()
    assert ok is False and "switched off" in why
    a = _grid_matrix(8)
    b = _rhs(a.shape[0])
    for options in ({}, {"device": "gpu"}, {"backend": "cudss"}, {"device": 0}):
        solver = SessionSolve(small_system_dof=0, **options)
        assert solver._gpu_off and "switched off" in solver.stats["gpu_unused"]
        x = solver(a, b)
        assert _residual(a, x, b) < RESIDUAL_TOL and solver._gpu is None
        assert "cudss" not in solver.stats["by_backend"]
        asked = bool(options)
        assert any("asked for and cannot be used" in note for note in solver.stats["notes"]) is asked
        solver.close()


def test_a_study_that_asks_for_the_gpu_without_one_runs_on_the_cpu_and_says_so(monkeypatch):
    monkeypatch.setattr(linsolve, "gpu_usable", lambda: (False, "no CUDA device was found"))
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    study = StudySpec(
        name="bar", type="nonlinear_static", materials=[assigned(HARDENING)],
        supports=[Frictionless(faces=faces(k)) for k in (1, 3, 5)],
        loads=[ForceLoad(faces=faces(2), vector=(1.2 * SY, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=False, initial_increment=0.5, max_increment=0.5),
        solver=SolverOptions(device="gpu"),
    )
    result = run_nonlinear_study(mesh, study, {1: HARDENING})
    assert result.provenance.backend == "inhouse-cpu" and result.provenance.device == "cpu"
    assert any("asked for and cannot be used (no CUDA device was found)" in note for note in result.provenance.notes)


@pytest.fixture
def one_card(monkeypatch):
    """A machine whose only GPU is card 0 while card 1 is configured (the default), without the hardware.

    ``fea.core.gpu.resolve_device`` answers as it does there: card 0 for the configured card, an error for a card that
    is named and absent. The GPU solver factorises on the CPU. ``opened`` lists the cards it was opened on, ``asked``
    what the card was asked for.
    """
    import fea.solvers.base
    from fea.core import gpu
    from fea.core.config import settings

    seen = types.SimpleNamespace(opened=[], asked=[])

    def resolve_device(device=None):
        seen.asked.append(device)
        if device not in (None, 0):
            raise InputError(f"GPU device {device} does not exist; this machine has 1", hint="cards are numbered 0 to 0")
        return 0

    class Card:
        def factorize(self, a, *, symmetric=True, positive_definite=False):
            matrix, lu = sp.csc_matrix(a), linsolve.SparseLU()
            return types.SimpleNamespace(n=a.shape[0], stats={"negative_pivots": 0}, solve=lambda b: lu(matrix, b), free=lambda: None)

        def close(self):
            pass

    def get_solver(name, *, device, precision, threads=None):
        seen.opened.append(device)
        return Card()

    monkeypatch.setenv("FEA_GPU_DEVICE", "1")  # it wins over machine.toml
    settings.cache_clear()
    monkeypatch.setattr(gpu, "resolve_device", resolve_device)
    monkeypatch.setattr(linsolve, "gpu_usable", lambda: (True, ""))
    monkeypatch.setattr(fea.solvers.base, "get_solver", get_solver)
    yield seen
    monkeypatch.undo()
    settings.cache_clear()


def test_the_gpu_solver_opens_the_card_the_process_computes_on_when_the_configured_one_is_absent(one_card):
    """Card 0 is opened, where the GPU element kernel puts the tangent, and the run's record names that card."""
    from fea.core.config import settings

    assert settings().gpu_device == 1
    a = _grid_matrix(8)
    b = _rhs(a.shape[0])
    with SessionSolve(device="gpu") as solver:
        assert solver.takes_matrix_on(0, a.shape[0]) and not solver.takes_matrix_on(1, a.shape[0])
        for _ in range(2):
            assert _residual(a, solver(a, b), b) < RESIDUAL_TOL and solver.info["backend"] == "cudss"
        assert one_card.opened == [0] and solver.stats["gpu_device"] == 0 and not solver.stats["notes"]
    assert one_card.asked == [None]  # once for the run


def test_a_named_card_that_is_absent_is_reported_as_that_and_the_cpu_solves(one_card):
    """It used to be noted as a factor precision that the solver lacks, and tried again for the next system."""
    a = _grid_matrix(8)
    b = _rhs(a.shape[0])
    with SessionSolve(device=1) as solver:
        assert not solver.takes_matrix_on(1, a.shape[0])
        assert _residual(a, solver(a, b), b) < RESIDUAL_TOL and solver.info["backend"] == "superlu"
        notes = " ".join(solver.stats["notes"])
        assert "GPU device 1 does not exist; this machine has 1" in notes and "factor precision" not in notes
        assert "dropped for this run: the card it was asked to use does not exist" in notes
        asked = len(one_card.asked)
        solver(a, b)
        assert len(one_card.asked) == asked and solver.stats["by_backend"] == {"superlu": 2}  # not tried again
    assert one_card.opened == [] and solver.stats["gpu_device"] is None


def test_the_driver_closes_its_own_solver_and_leaves_a_given_one_open():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    f_ext = traction_vector(mesh, 2, (1.2 * SY, 0.0, 0.0))
    options = NonlinearOptions(initial_increment=0.5, max_increment=0.5)
    own = solve_nonlinear(mesh, {1: HARDENING}, f_ext=f_ext, fixed_dofs=uniaxial_supports(mesh), model="j2_small", options=options)
    totals = own.summary["linear_solves"]
    assert totals["solves"] == own.summary["iterations"] and totals["by_backend"] == {"superlu": totals["solves"]}
    mine = SessionSolve()
    given = solve_nonlinear(mesh, {1: HARDENING}, f_ext=f_ext, fixed_dofs=uniaxial_supports(mesh), model="j2_small",
                            options=options, linear_solve=mine)
    assert not mine._closed and mine.stats["solves"] == given.summary["iterations"]
    assert np.array_equal(given.u, own.u)
    mine.close()


# --------------------------------------------------------------------------- GPU
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["positive definite", "indefinite", "unsymmetric"])
def test_gpu_solver_reuses_the_symbolic_analysis(kind):
    """cuDSS in float64: the first tangent is analysed and factorised, every later one refactorised on the same pattern."""
    from fea.core.gpu import resolve_device

    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    a = _grid_matrix(14, shift=1.0 if kind == "indefinite" else 0.0, skew=0.3 if kind == "unsymmetric" else 0.0)
    b = _rhs(a.shape[0])
    solver = SessionSolve(device="gpu", threads=4)
    solver.symmetric = kind != "unsymmetric"
    try:
        for k in range(3):
            system = sp.csr_matrix(a + 0.1 * k * sp.identity(a.shape[0]))  # new values, the same pattern
            x = solver(system, b)
            assert _residual(system, x, b) < RESIDUAL_TOL
            assert solver.info["backend"] == "cudss"
        assert solver.stats["by_backend"] == {"cudss": 3} and solver.stats["refactorizations"] == 2
        # the card the process computes on: the configured one, or card 0 when this machine does not have that one
        assert solver.stats["gpu_device"] == resolve_device(None) and not solver.stats["notes"]
        assert solver.stats["gpu_precision"] == "emulated"  # cuDSS's emulated float64 factor is the first choice
        if kind == "unsymmetric":
            assert solver.info["negative_pivots"] is None
        else:  # the pivot signs of the symmetric factor: none for the Laplacian, some below the shift
            negative = solver.info["negative_pivots"]
            assert negative == 0 if kind == "positive definite" else negative > 0
        other = _grid_matrix(10)  # another pattern: a new analysis, no error
        y = solver(other, _rhs(other.shape[0]))
        assert _residual(other, y, _rhs(other.shape[0])) < RESIDUAL_TOL
        assert solver.stats["by_backend"] == {"cudss": 4} and solver.stats["refactorizations"] == 2
    finally:
        solver.close()
    assert solver._gpu is None and solver._gpu_fact is None


@pytest.mark.gpu
def test_auto_sends_systems_above_the_measured_size_to_the_gpu():
    """Left on "auto" with a usable GPU: SuperLU below ``GPU_MIN_DOF`` unknowns, cuDSS above (not only above 15,000)."""
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    small, larger = _grid_matrix(8), _grid_matrix(17)
    assert small.shape[0] < linsolve.GPU_MIN_DOF < larger.shape[0] < linsolve.SMALL_SYSTEM_DOF
    with SessionSolve() as solver:
        solver(small, _rhs(small.shape[0]))
        assert solver.info["backend"] == "superlu"
        x = solver(larger, _rhs(larger.shape[0]))
        assert solver.info["backend"] == "cudss" and _residual(larger, x, _rhs(larger.shape[0])) < RESIDUAL_TOL
    with SessionSolve(device="cpu") as solver:  # the owner keeps the run off the GPU: in process at this size
        solver(larger, _rhs(larger.shape[0]))
        assert solver.info["backend"] == "superlu"


@pytest.mark.gpu
def test_a_study_on_the_gpu_gives_the_cpu_answer():
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    mesh = box_mesh((2.0, 1.0, 1.0), (6, 3, 3))

    def study(device):
        return StudySpec(
            name="bar", type="nonlinear_static", materials=[assigned(HARDENING)],
            supports=[Frictionless(faces=faces(k)) for k in (1, 3, 5)],
            loads=[ForceLoad(faces=faces(2), vector=(1.3 * SY, 0.2 * SY, 0.0))],
            nonlinear=NonlinearOptions(large_deformation=False, initial_increment=0.25, max_increment=0.25),
            solver=SolverOptions(device=device),
        )

    on_gpu = run_nonlinear_study(mesh, study("gpu"), {1: HARDENING})
    on_cpu = run_nonlinear_study(mesh, study("cpu"), {1: HARDENING})
    assert on_gpu.provenance.backend == "inhouse-gpu" and on_gpu.provenance.linear_solver == "cudss"
    assert on_gpu.provenance.device.startswith("cuda:")
    assert on_gpu.provenance.precision == "fp64emu53" and on_cpu.provenance.precision == "fp64"  # what the solver says it computed in
    assert on_cpu.provenance.backend == "inhouse-cpu" and on_cpu.provenance.device == "cpu"
    totals = on_gpu.summary["linear_solves"]
    assert totals["by_backend"] == {"cudss": on_gpu.summary["iterations"]}
    assert totals["refactorizations"] == on_gpu.summary["iterations"] - 1  # one analysis for the whole run
    u_gpu, u_cpu = on_gpu.steps[-1].node_fields["displacement"], on_cpu.steps[-1].node_fields["displacement"]
    assert np.abs(u_gpu - u_cpu).max() < 1e-9 * np.abs(u_cpu).max()
    assert on_gpu.summary["iterations"] == on_cpu.summary["iterations"]
    print(f"{mesh.n_tets} elements, {on_gpu.summary['iterations']} iterations: GPU {on_gpu.provenance.timings['total']:.2f} s "
          f"(solve {on_gpu.provenance.timings['solve']:.2f} s), CPU {on_cpu.provenance.timings['total']:.2f} s "
          f"(solve {on_cpu.provenance.timings['solve']:.2f} s)")
