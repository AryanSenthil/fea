"""MUMPS and CHOLMOD through the oracle worker: accuracy, inertia, robustness and cleanup.

Test matrices are P2 tetrahedral linear elasticity from scikit-fem on ``MeshTet.init_tensor`` grids,
clamped on the x = 0 face. Tolerances are named constants below; the owner reviews them.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
import threading
import time
from multiprocessing import shared_memory

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea.core.config import settings
from fea.core.errors import InputError, NotSupportedError, SolverError, ToolMissingError
from fea.solvers import oracle
from fea.solvers.base import Factorization, LinearSolver, relative_residual
from fea.solvers.oracle import CholmodSolver, MumpsSolver

pytestmark = pytest.mark.skipif(
    not settings().oracle_python.is_file(), reason="oracle environment not installed"
)

THREADS = 8
#: Relative residual ||b - A x|| / ||b|| for a manufactured solution (b = A x_true), double precision.
RESIDUAL_TOL = 1e-12
#: ||x - x_splu|| / ||x_splu|| against SciPy SuperLU on the same matrix and right-hand side.
AGREE_TOL = 1e-9
#: Normwise backward error ||b - A x|| / (||A||_inf ||x|| + ||b||) for physical loads, where the plain
#: relative residual is limited by cancellation (about eps * cond for a bending-dominated load).
BACKWARD_TOL = 1e-14
#: On a badly conditioned matrix two backward-stable solvers can only agree to about cond * eps;
#: the thin-plate agreement check allows this multiple of that bound.
AGREE_COND_FACTOR = 10.0
EPS64 = float(np.finfo(np.float64).eps)
#: Single-precision factor: residual window (float32 eps is 6e-8) and the PCG budget it must meet.
SINGLE_RESIDUAL_MAX = 1e-3
PCG_TOL = 1e-10
PCG_MAX_ITERATIONS = 10
#: Closing a solver must end its worker within this many seconds.
CLOSE_LIMIT_S = 1.0

E_STEEL, NU_STEEL, RHO_STEEL = 200e9, 0.3, 7800.0


# --------------------------------------------------------------------------------------------------
# Test matrices


def elasticity(divisions, size, *, mass: bool = False):
    """P2 tetrahedral elasticity (K, and M if asked) on a box grid, clamped at x = 0. SI units."""
    from skfem import Basis, BilinearForm, ElementTetP2, ElementVector, MeshTet, asm
    from skfem.helpers import dot
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = MeshTet.init_tensor(
        *(np.linspace(0.0, length, k + 1) for length, k in zip(size, divisions, strict=True))
    )
    element = ElementVector(ElementTetP2())
    basis = Basis(mesh, element, intorder=2)  # exact for the P2 stiffness on affine tetrahedra
    K = asm(linear_elasticity(*lame_parameters(E_STEEL, NU_STEEL)), basis)
    free = basis.complement_dofs(basis.get_dofs(lambda x: x[0] < 1e-9 * size[0]))
    K = K.tocsr()[free][:, free].tocsr()
    K.sort_indices()
    if not mass:
        return K
    mbasis = Basis(mesh, element, intorder=4)
    M = asm(BilinearForm(lambda u, v, w: RHO_STEEL * dot(u, v)), mbasis).tocsr()[free][:, free].tocsr()
    M.sort_indices()
    return K, M


def tip_load(n: int) -> np.ndarray:
    """A physical load: equal z-forces on every dof (bending of the cantilever)."""
    b = np.zeros(n)
    b[2::3] = -1.0e3
    return b


def manufactured(A, k: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((A.shape[0], k))
    return x, A @ x


def backward_error(A, x, b) -> float:
    r = b - A @ x
    norm_a = spla.norm(A, np.inf)
    return float(np.linalg.norm(r) / (norm_a * np.linalg.norm(x) + np.linalg.norm(b)))


@pytest.fixture(scope="module")
def beam():
    return elasticity((12, 3, 3), (0.4, 0.1, 0.1))  # 3528 dofs


@pytest.fixture(scope="module")
def thin_plate():
    """200 x 40 x 0.5 mm cantilever plate, one element through the thickness (5 x 5 x 0.5 mm): cond about 1e12."""
    K = elasticity((40, 8, 1), (0.2, 0.04, 0.0005))
    lam_max = spla.eigsh(K, k=1, which="LA", return_eigenvectors=False)[0]
    lam_min = spla.eigsh(K, k=1, sigma=0.0, which="LM", return_eigenvectors=False)[0]
    return K, float(lam_max / lam_min)


@pytest.fixture(scope="module")
def shifted():
    """K - sigma M with sigma between the 6th and 7th eigenvalue, so exactly 6 eigenvalues lie below it."""
    K, M = elasticity((8, 2, 2), (0.4, 0.1, 0.1), mass=True)
    lam = np.sort(spla.eigsh(K, k=10, M=M, sigma=0.0, which="LM", return_eigenvectors=False))
    sigma = 0.5 * (lam[5] + lam[6])
    return (K - sigma * M).tocsr(), lam, sigma


@pytest.fixture(scope="module")
def mumps():
    with MumpsSolver(threads=THREADS) as solver:
        yield solver


@pytest.fixture(scope="module")
def cholmod():
    with CholmodSolver(threads=THREADS) as solver:
        yield solver


@pytest.fixture(autouse=True)
def no_shared_memory_leaks():
    """Every block created during a test must be gone (looked up by name) when it ends."""
    before = len(oracle._created_shm_names)
    yield
    names = list(oracle._created_shm_names)[before:]
    leaked = []
    for name in names:
        try:
            block = shared_memory.SharedMemory(name=name, create=False, track=False)
        except FileNotFoundError:
            continue
        block.close()
        leaked.append(name)
    assert not leaked, f"shared-memory blocks still exist: {leaked}"


# --------------------------------------------------------------------------------------------------
# Contract and environment


def test_solvers_follow_the_contract(mumps, beam):
    assert isinstance(mumps, LinearSolver)
    f = mumps.factorize(beam)
    assert isinstance(f, Factorization)
    assert f.n == beam.shape[0] and f.exact is True
    for key in ("nnz_factor", "memory_bytes", "ordering", "timings", "negative_pivots"):
        assert key in f.stats
    for key in ("analyse", "factor", "transfer", "total"):
        assert f.stats["timings"][key] >= 0.0
    f.free()


def test_worker_reports_versions_and_threads(mumps):
    info = mumps.info()
    assert info["threads"] == THREADS
    assert info["thread_env"]["OMP_NUM_THREADS"] == str(THREADS)
    assert info["thread_env"]["MKL_NUM_THREADS"] == str(THREADS)
    # MKL honours the thread setting on this AMD processor (it reports the requested count).
    if "mkl_max_threads" in info:
        assert info["mkl_max_threads"] == THREADS
    assert info["python"].startswith("3.")


def test_missing_environment_is_tool_missing(monkeypatch, tmp_path):
    fake = dataclasses.replace(settings(), oracle_env=tmp_path / "no-such-env")
    monkeypatch.setattr(oracle, "settings", lambda: fake)
    solver = MumpsSolver(threads=1)
    with pytest.raises(ToolMissingError):
        solver.factorize(sp.eye_array(3, format="csr"))
    solver.close()


def test_bad_inputs_are_input_errors(mumps):
    with pytest.raises(InputError):
        MumpsSolver(threads=1, ordering="nonsense")
    with pytest.raises(InputError):
        MumpsSolver(threads=1, precision="half")
    with pytest.raises(InputError):
        mumps.factorize(np.eye(3))
    f = mumps.factorize(sp.eye_array(4, format="csr") * 2.0)
    with pytest.raises(InputError):
        f.solve(np.ones(5))
    np.testing.assert_allclose(f.solve(np.ones(4)), 0.5, rtol=1e-15)
    f.free()


# --------------------------------------------------------------------------------------------------
# Accuracy


@pytest.mark.parametrize(
    ("backend", "ordering"),
    [
        ("mumps", "metis"),
        ("mumps", "auto"),
        ("mumps", "nesdis"),
        ("cholmod", "default"),
        ("cholmod", "metis"),
    ],
)
def test_spd_beam_residual_and_agreement_with_superlu(backend, ordering, beam):
    solver = (
        MumpsSolver(threads=THREADS, ordering=ordering)
        if backend == "mumps"
        else CholmodSolver(THREADS, ordering)
    )
    with solver:
        f = solver.factorize(beam)
        x_true, b = manufactured(beam, k=4)
        x = f.solve(b)
        assert x.shape == b.shape and x.dtype == np.float64
        assert relative_residual(beam, x, b) <= RESIDUAL_TOL
        assert np.max(np.abs(x - x_true)) / np.max(np.abs(x_true)) <= AGREE_TOL

        load = tip_load(beam.shape[0])
        x1 = f.solve(load)
        assert x1.shape == load.shape
        ref = spla.splu(beam.tocsc()).solve(load)
        assert np.linalg.norm(x1 - ref) / np.linalg.norm(ref) <= AGREE_TOL
        assert backward_error(beam, x1, load) <= BACKWARD_TOL
        assert f.stats["negative_pivots"] == 0
        f.free()


@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
def test_thin_walled_plate(backend, thin_plate, mumps, cholmod):
    K, cond = thin_plate
    assert cond > 1e10  # really badly conditioned (measured 1.0e12)
    solver = mumps if backend == "mumps" else cholmod
    f = solver.factorize(K)
    x_true, b = manufactured(K, k=2, seed=1)
    x = f.solve(b)
    assert relative_residual(K, x, b) <= RESIDUAL_TOL
    load = tip_load(K.shape[0])
    x1 = f.solve(load)
    ref = spla.splu(K.tocsc()).solve(load)
    assert backward_error(K, x1, load) <= BACKWARD_TOL
    # Plain ||b - A x|| / ||b|| is about 1e-4 here for every solver, SuperLU included; agreement is cond-limited.
    assert np.linalg.norm(x1 - ref) / np.linalg.norm(ref) <= AGREE_COND_FACTOR * cond * EPS64
    f.free()


def test_many_right_hand_sides(mumps, cholmod, beam):
    x_true, b = manufactured(beam, k=24, seed=3)
    for solver in (mumps, cholmod):
        f = solver.factorize(beam)
        x = f.solve(b)
        assert relative_residual(beam, x, b) <= RESIDUAL_TOL
        assert f.stats["last_nrhs"] == 24
        assert f.solve(np.zeros((beam.shape[0], 0))).shape == (beam.shape[0], 0)
        f.free()


def test_mumps_indefinite_inertia_counts_eigenvalues_below_shift(mumps, shifted):
    A, lam, sigma = shifted
    f = mumps.factorize(A, positive_definite=False)
    x_true, b = manufactured(A, k=2, seed=4)
    x = f.solve(b)
    assert relative_residual(A, x, b) <= RESIDUAL_TOL
    assert np.max(np.abs(x - x_true)) / np.max(np.abs(x_true)) <= AGREE_TOL
    expected = int(np.sum(lam < sigma))
    assert expected == 6
    assert f.stats["negative_pivots"] == expected
    n = A.shape[0]
    assert f.stats["inertia"] == (n - expected, expected, 0)  # the contract shape: (positive, negative, zero)
    assert f.stats["perturbed_pivots"] == 0 and f.stats["precision"] == "fp64"
    f.free()


def test_cholmod_ldl_inertia_agrees(cholmod, shifted):
    A, lam, sigma = shifted
    f = cholmod.factorize(A, positive_definite=False)
    x_true, b = manufactured(A, seed=5)
    x = f.solve(b)
    assert relative_residual(A, x, b) <= RESIDUAL_TOL
    negative = int(np.sum(lam < sigma))
    assert f.stats["negative_pivots"] == negative
    assert f.stats["inertia"] == (A.shape[0] - negative, negative, 0)
    assert f.stats["factorization"] == "LDL^T simplicial" and f.stats["notes"]  # the LL^T attempt is recorded
    f.free()


def test_indefinite_matrix_declared_spd_is_refused(mumps, cholmod, shifted):
    A = shifted[0]
    for solver in (mumps, cholmod):
        with pytest.raises(SolverError) as err:
            solver.factorize(A)
        assert err.value.code == "not_positive_definite"
    f = mumps.factorize(sp.eye_array(5, format="csr"))  # the worker is still usable after the error
    np.testing.assert_allclose(f.solve(np.arange(5.0)), np.arange(5.0))
    f.free()


def test_unsymmetric_lu(mumps, cholmod, beam):
    rng = np.random.default_rng(7)
    S = sp.random_array(beam.shape, density=2e-4, rng=rng, format="csr") * 1e7
    A = (beam + S - S.T * 0.5).tocsr()
    x_true, b = manufactured(A, k=3, seed=8)
    f = mumps.factorize(A, symmetric=False)
    x = f.solve(b)
    assert relative_residual(A, x, b) <= RESIDUAL_TOL
    ref = spla.splu(A.tocsc()).solve(b)
    assert np.linalg.norm(x - ref) / np.linalg.norm(ref) <= AGREE_TOL
    assert f.stats["kind"] == "general"
    f.free()
    f_csc = mumps.factorize(A.tocsc(), symmetric=False)  # CSC input takes the other orientation path
    assert relative_residual(A, f_csc.solve(b), b) <= RESIDUAL_TOL
    f_csc.free()
    with pytest.raises(NotSupportedError):
        cholmod.factorize(A, symmetric=False)


def test_singular_matrix_is_a_solver_error(mumps):
    A = sp.diags_array([1.0, 2.0, 0.0, 4.0], format="csr")
    with pytest.raises(SolverError) as err:
        mumps.factorize(A, positive_definite=False)
    assert err.value.code == "matrix_singular"


def test_memory_guard_refuses_before_factorizing(beam):
    for solver in (
        MumpsSolver(THREADS, memory_limit_bytes=1e5),
        CholmodSolver(THREADS, memory_limit_bytes=1e5),
    ):
        with solver, pytest.raises(SolverError) as err:
            solver.factorize(beam)
        assert err.value.code == "out_of_memory"


def test_64_bit_indices(mumps, cholmod, beam):
    A = sp.csr_array(beam)
    A.indptr, A.indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    _, b = manufactured(beam)
    for solver in (mumps, cholmod):
        f = solver.factorize(A)
        assert relative_residual(beam, f.solve(b), b) <= RESIDUAL_TOL
        f.free()


def test_single_precision_factor_is_a_preconditioner(beam):
    with MumpsSolver(threads=THREADS, precision="single") as solver:
        f = solver.factorize(beam)
        assert f.exact is False and f.stats["precision"] == "fp32"
        x_true, b = manufactured(beam, seed=9)
        b = b[:, 0]
        x = f.solve(b)
        assert x.dtype == np.float64
        res = relative_residual(beam, x, b)
        assert 1e-9 < res <= SINGLE_RESIDUAL_MAX
        iterations = []
        op = spla.LinearOperator(beam.shape, matvec=f.solve, dtype=np.float64)
        x_pcg, info = spla.cg(
            beam, b, rtol=PCG_TOL, M=op, maxiter=PCG_MAX_ITERATIONS, callback=lambda _: iterations.append(1)
        )
        assert info == 0
        assert relative_residual(beam, x_pcg, b) <= PCG_TOL
        assert len(iterations) <= PCG_MAX_ITERATIONS
        f.free()


def test_ctypes_binding_matches_python_mumps(mumps, beam, tmp_path):
    """The ctypes struct mirror gives the same analysis as python-mumps' own binding (AMD ordering)."""
    path = tmp_path / "beam.npz"
    sp.save_npz(path, beam.tocsr())
    script = textwrap.dedent(
        """
        import sys, scipy.sparse as sp, mumps
        A = sp.load_npz(sys.argv[1])
        ctx = mumps.Context()
        ctx.set_matrix(A, symmetric=True)
        ctx.analyze(ordering="amd")
        print(ctx.analysis_stats.est_nonzeros, ctx.mumps_instance.infog[7])
        """
    )
    out = subprocess.run(
        [str(settings().oracle_python), "-I", "-c", script, str(path)],
        env=settings().oracle_process_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    est_nonzeros, ordering_code = map(int, out.stdout.split()[-2:])
    assert ordering_code == 0  # AMD
    with MumpsSolver(threads=THREADS, ordering="amd") as amd:
        f = amd.factorize(beam, positive_definite=False)  # python-mumps uses SYM=2 for symmetric matrices
        assert f.stats["nnz_factor_estimate"] == est_nonzeros
        assert f.stats["ordering"] == "amd"
        f.free()


# --------------------------------------------------------------------------------------------------
# Process robustness and cleanup


def _pid_alive(pid: int) -> bool:
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _laplacian3d(m: int):
    t = sp.diags_array([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], offsets=[-1, 0, 1])
    i = sp.eye_array(m)
    return (sp.kron(sp.kron(t, i), i) + sp.kron(sp.kron(i, t), i) + sp.kron(sp.kron(i, i), t)).tocsr()


def test_killed_worker_gives_clean_error_and_recovers(beam):
    with MumpsSolver(threads=THREADS) as solver:
        f = solver.factorize(beam)
        pid = solver.worker_pid
        os.kill(pid, 9)
        with pytest.raises(SolverError) as err:
            f.solve(np.ones(beam.shape[0]))
        assert err.value.code == "oracle_worker_lost"
        f.free()  # safe after the worker died
        f.free()
        g = solver.factorize(beam)  # the next call starts a new worker
        assert solver.worker_pid != pid
        x_true, b = manufactured(beam)
        assert relative_residual(beam, g.solve(b), b) <= RESIDUAL_TOL
        with pytest.raises(SolverError):
            f.solve(np.ones(beam.shape[0]))  # the old factor stays invalid in the new worker
        g.free()


def test_kill_during_factorization(mumps):
    A = _laplacian3d(40)  # 64k unknowns: a factorization that takes more than a second
    with MumpsSolver(threads=1, ordering="qamd") as solver:
        solver.info()  # start the worker first so the kill lands inside the factorization
        pid = solver.worker_pid
        timer = threading.Timer(0.5, os.kill, args=(pid, 9))
        timer.start()
        t0 = time.perf_counter()
        with pytest.raises(SolverError) as err:
            solver.factorize(A)
        timer.join()
        assert err.value.code == "oracle_worker_lost"
        assert time.perf_counter() - t0 < 10.0
        f = solver.factorize(sp.eye_array(3, format="csr"))
        assert solver.worker_pid != pid
        f.free()


def test_kill_during_a_request_from_another_thread():
    with MumpsSolver(threads=1) as solver:
        solver.info()
        pid = solver.worker_pid
        errors = []

        def sleeper():
            try:
                solver._worker.request("sleep", seconds=30)
            except SolverError as exc:
                errors.append(exc)

        thread = threading.Thread(target=sleeper)
        thread.start()
        time.sleep(0.5)
        os.kill(pid, 9)
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert errors and errors[0].code == "oracle_worker_lost"


def test_close_ends_the_worker_quickly_and_is_idempotent(beam):
    solver = MumpsSolver(threads=THREADS)
    f = solver.factorize(beam)
    pid = solver.worker_pid
    t0 = time.perf_counter()
    solver.close()
    elapsed = time.perf_counter() - t0
    assert elapsed < CLOSE_LIMIT_S
    deadline = time.monotonic() + CLOSE_LIMIT_S
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _pid_alive(pid)
    solver.close()
    f.free()
    f.free()
    with pytest.raises(SolverError):
        solver.factorize(beam)


def test_close_while_busy_kills_the_worker():
    solver = MumpsSolver(threads=1)
    solver.info()
    pid = solver.worker_pid
    thread = threading.Thread(
        target=lambda: pytest.raises(SolverError, solver._worker.request, "sleep", seconds=30)
    )
    thread.start()
    time.sleep(0.3)
    t0 = time.perf_counter()
    solver.close()
    assert time.perf_counter() - t0 < CLOSE_LIMIT_S
    thread.join(timeout=10)
    assert not _pid_alive(pid)


def test_worker_exits_when_its_pipe_closes():
    s = settings()
    proc = subprocess.Popen(
        [str(s.oracle_python), "-I", str(oracle.WORKER_SCRIPT), "--threads", "1"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=s.oracle_process_env(),
    )
    try:
        header = proc.stdout.read(4)  # wait for the hello frame
        assert len(header) == 4
        proc.stdin.close()
        proc.wait(timeout=CLOSE_LIMIT_S + 1.0)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()


def test_no_orphan_when_the_parent_is_killed():
    """A parent that dies hard (TerminateProcess) takes its worker with it."""
    code = textwrap.dedent(
        """
        import sys, time
        sys.path.insert(0, sys.argv[1])
        from fea.core.config import apply_runtime_env
        apply_runtime_env()
        from fea.solvers.oracle import MumpsSolver
        s = MumpsSolver(threads=1)
        s.info()
        print(s.worker_pid, flush=True)
        time.sleep(60)
        """
    )
    src = str(settings().root / "src")
    parent = subprocess.Popen([sys.executable, "-c", code, src], stdout=subprocess.PIPE, text=True)
    try:
        worker_pid = int(parent.stdout.readline())
        assert _pid_alive(worker_pid)
        parent.kill()
        parent.wait(timeout=10)
        deadline = time.monotonic() + 2.0
        while _pid_alive(worker_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(worker_pid)
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.stdout.close()


@pytest.mark.skipif(os.name != "nt", reason="job objects are a Windows feature")
def test_worker_runs_in_a_given_job_and_lane(beam):
    winjob = pytest.importorskip("fea.engine.winjob")
    affinity = pytest.importorskip("fea.engine.affinity")
    lane = affinity.plan_lanes(1, 4)[0]
    x_true, b = manufactured(beam)
    with winjob.JobObject() as job:
        with CholmodSolver(job=job, lane=lane) as solver:
            f = solver.factorize(beam)
            assert relative_residual(beam, f.solve(b), b) <= RESIDUAL_TOL
            pid = solver.worker_pid
            assert job.contains(pid)
            assert solver.threads == lane.threads == 4 and f.stats["threads"] == 4
            assert solver.info()["affinity_cpus"] == lane.group_cpus
            job.terminate()  # the engine cancels the job: a clean error, as for any lost worker
            with pytest.raises(SolverError) as err:
                f.solve(b)
            assert err.value.code == "oracle_worker_lost"
        assert not _pid_alive(pid)
    with MumpsSolver(lane=lane) as solver:  # a lane without a job
        f = solver.factorize(beam)
        assert relative_residual(beam, f.solve(b), b) <= RESIDUAL_TOL
        assert solver.info()["affinity_cpus"] == lane.group_cpus


def test_dropped_solver_stops_its_worker():
    import gc

    solver = MumpsSolver(threads=1)
    solver.info()
    pid = solver.worker_pid
    del solver
    gc.collect()
    deadline = time.monotonic() + 2.0
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(pid)


def test_garbage_collected_factor_is_freed(mumps, beam):
    f = mumps.factorize(beam)
    fid = f._id
    del f
    import gc

    gc.collect()
    info = mumps.info()  # deferred frees go out before the next request
    assert fid not in info["live_factors"]


# --------------------------------------------------------------------------------------------------
# Larger problems (slow)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
def test_100k_dof_beam(backend):
    K = elasticity((40, 10, 10), (0.4, 0.1, 0.1))  # 105,840 dofs
    solver = MumpsSolver(threads=16) if backend == "mumps" else CholmodSolver(threads=16)
    with solver:
        f = solver.factorize(K)
        x_true, b = manufactured(K, k=2)
        x = f.solve(b)
        assert relative_residual(K, x, b) <= RESIDUAL_TOL
        assert np.max(np.abs(x - x_true)) / np.max(np.abs(x_true)) <= AGREE_TOL
        f.free()
