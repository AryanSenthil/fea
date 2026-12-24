"""Tests of the eigenvalue engine (modal and buckling) on scikit-fem P2 tetrahedral models.

No other engine is needed: matrices come from scikit-fem, and the linear solver is a small SuperLU
class written to the solver contract (float64 = exact, float32 = inexact). Stated tolerances are the
ones in the assignment; each test says what it measures.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTetP2, ElementVector, MeshTet, asm
from skfem.helpers import dot, grad
from skfem.models.elasticity import lame_parameters, linear_elasticity

from fea.core.errors import InputError, SolverError
from fea.solvers import eigen
from fea.solvers.base import Factorization, LinearSolver

E, NU, RHO = 210e9, 0.3, 7850.0  # steel, SI

EIGENVALUE_RTOL = 1e-9  # against dense scipy.linalg.eigh
RESIDUAL_LIMIT = 1e-8  # float64 relative residual of every mode
INEXACT_RTOL = 1e-8  # float32 factor against the float64 factor
BEAM_RTOL = 0.02  # Euler-Bernoulli bending frequencies
EULER_RTOL = 0.03  # Euler column load
MAC_ATOL = 1e-10  # MAC of a rerun against the first run


# ----------------------------------------------------------------------------------------------------
# Models and a contract solver
# ----------------------------------------------------------------------------------------------------


class _Model:
    """K and M of a P2 tetrahedral box, both symmetric CSR, plus the basis for picking dofs."""

    def __init__(self, size, cells):
        lx, ly, lz = size
        nx, ny, nz = cells
        mesh = MeshTet.init_tensor(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1), np.linspace(0, lz, nz + 1))
        self.basis = Basis(mesh, ElementVector(ElementTetP2()), intorder=4)
        lam, mu = lame_parameters(E, NU)

        @BilinearForm
        def mass(u, v, w):
            return RHO * dot(u, v)

        self.K = _sym(asm(linear_elasticity(lam, mu), self.basis))
        self.M = _sym(asm(mass, self.basis))
        self.n = self.basis.N
        self.directions = np.zeros((self.n, 3))  # scikit-fem interleaves components: dof % 3 is the direction
        for d in range(3):
            self.directions[d::3, d] = 1.0

    def free(self, where, component: str | None = None) -> np.ndarray:
        """Dofs left after fixing the nodes where ``where(x)`` holds (one component, or all three)."""
        dofs = self.basis.get_dofs(where)
        fixed = dofs.all() if component is None else dofs.all(component)
        return np.setdiff1d(np.arange(self.n), fixed)

    def geometric(self, stress_zz) -> sp.csr_matrix:
        """Hand-built K_g of a prestress whose only component is s_zz(x): sum_k s_zz du_k/dz dv_k/dz."""

        @BilinearForm
        def form(u, v, w):
            gu, gv = grad(u), grad(v)
            return stress_zz(w.x) * (gu[0][2] * gv[0][2] + gu[1][2] * gv[1][2] + gu[2][2] * gv[2][2])

        return _sym(asm(form, self.basis))


def _sym(A) -> sp.csr_matrix:
    return sp.csr_matrix((A + A.T) * 0.5)


def _cut(A: sp.csr_matrix, free: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(A[free][:, free])


class _Factor:
    """SuperLU in symmetric mode. Float64 reports inertia when no row was swapped (then LU = L D L')."""

    def __init__(self, A, dtype):
        self.n = A.shape[0]
        self.dtype = dtype
        self.exact = dtype == np.float64
        self.lu = splu(sp.csc_matrix(A, dtype=dtype), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                       options={"SymmetricMode": True})
        self.stats = {"nnz_factor": int(self.lu.L.nnz + self.lu.U.nnz)}
        if self.exact and np.array_equal(self.lu.perm_r, self.lu.perm_c):
            d = self.lu.U.diagonal()
            self.stats["inertia"] = (int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()))

    def solve(self, b):
        return self.lu.solve(np.asarray(b, dtype=self.dtype)).astype(np.float64)

    def free(self):
        self.lu = None


class _SuperLU:
    def __init__(self, dtype=np.float64, inertia: bool = True):
        self.dtype = dtype
        self.inertia = inertia
        self.name = "superlu-test" if dtype == np.float64 else "superlu-test-fp32"
        self.calls = 0

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        self.calls += 1
        fact = _Factor(A, self.dtype)
        if not self.inertia:
            fact.stats.pop("inertia", None)
        return fact


def _dense_lowest(K: sp.csr_matrix, M: sp.csr_matrix, k: int):
    """Lowest eigenpairs of a positive definite pencil from the inverse pencil (M, K), which is the
    well-conditioned direction: the largest 1/lambda carry full relative accuracy."""
    mu, vec = sla.eigh(M.toarray(), K.toarray())
    return 1.0 / mu[::-1][:k], vec[:, ::-1][:, :k]


@pytest.fixture(scope="module")
def stub():
    """Square cantilever stub, 0.05 x 0.05 x 0.4 m, 900 free dofs: small enough for dense eigh."""
    model = _Model((0.05, 0.05, 0.4), (2, 2, 6))
    free = model.free(lambda x: np.isclose(x[2], 0.0))
    return _cut(model.K, free), _cut(model.M, free), model.directions[free]


@pytest.fixture(scope="module")
def block():
    """Free block, 0.2 x 0.1 x 0.05 m, nothing held."""
    return _Model((0.2, 0.1, 0.05), (4, 2, 2))


@pytest.fixture(scope="module")
def column():
    """Slender square column, 0.05 x 0.05 x 1.0 m (L/h = 20), clamped at z = 0."""
    model = _Model((0.05, 0.05, 1.0), (2, 2, 24))
    free = model.free(lambda x: np.isclose(x[2], 0.0))
    return model, free


# ----------------------------------------------------------------------------------------------------
# Modal
# ----------------------------------------------------------------------------------------------------


def test_contract_solver_is_a_contract_solver():
    solver = _SuperLU()
    fact = solver.factorize(sp.identity(4, format="csr"))
    assert isinstance(solver, LinearSolver) and isinstance(fact, Factorization)


def test_modal_matches_dense(stub):
    """Eigenvalues to 1e-9 relative against dense eigh, residuals below 1e-8, M-orthonormal vectors."""
    K, M, D = stub
    ref, _ = _dense_lowest(K, M, 10)
    r = eigen.modal(K, M, 10, solver=_SuperLU(), directions=D)
    assert r.converged and r.kind == "modal" and r.n_rigid == 0 and not r.rigid.any()
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=EIGENVALUE_RTOL)
    np.testing.assert_allclose(r.frequencies, np.sqrt(ref) / (2 * math.pi), rtol=EIGENVALUE_RTOL)
    assert r.residuals.max() < RESIDUAL_LIMIT
    gram = r.vectors.T @ (M @ r.vectors)
    assert np.abs(gram - np.eye(10)).max() < 1e-10
    # sign convention: the entry of largest magnitude is positive; on a tie (a mode along the section
    # diagonal has u_x = -u_y at the tip) the tied entry with the lowest dof index is
    mag = np.abs(r.vectors)
    first_tied = (mag >= (1 - eigen.SIGN_TIE_RTOL) * mag.max(axis=0)).argmax(axis=0)
    assert (r.vectors[first_tied, np.arange(10)] > 0).all()
    # counts: exact factor, one solve per Lanczos step
    assert r.iterations == r.factor_solves > 10 and r.inner_iterations == 0 and r.precision == "fp64"
    # effective mass: fractions are in [0, 1] and never add up to more than the moving mass
    assert r.effective_mass_fraction.min() >= 0 and (r.effective_mass_fraction.sum(axis=0) <= 1 + 1e-12).all()
    np.testing.assert_allclose(r.participation, r.vectors.T @ (M @ D), rtol=1e-12, atol=1e-12)
    # per-mode scalars for ResultStep.meta: JSON-safe, with the keys the confidence card reads
    meta = r.mode_meta(0)
    assert json.loads(json.dumps(meta)) == meta
    assert meta["residual"] == r.residuals[0] and meta["generalized_mass"] == 1.0 and not meta["rigid"]
    assert meta["effective_mass"] == list(r.effective_mass[0]) and len(meta["participation"]) == 3
    with pytest.raises(InputError):
        r.mode_meta(10)


def test_cantilever_bending_against_euler_bernoulli(column):
    """First two bending frequencies of an L/h = 20 cantilever within 2 % of Euler-Bernoulli."""
    model, free = column
    K, M = _cut(model.K, free), _cut(model.M, free)
    r = eigen.modal(K, M, 6, solver=_SuperLU(), directions=model.directions[free])
    assert r.converged
    a, L = 0.05, 1.0
    beam = math.sqrt(E * (a**4 / 12) / (RHO * a * a)) / (2 * math.pi * L**2)
    f1, f2 = 1.8751040687**2 * beam, 4.6940911330**2 * beam
    # square section: each bending frequency appears twice (split only by the mesh)
    measured = r.frequencies
    print(f"\ncantilever: Euler-Bernoulli {f1:.3f}, {f2:.3f} Hz; measured {measured[:4]} Hz; n_dof {K.shape[0]}")
    np.testing.assert_allclose(measured[:2], f1, rtol=BEAM_RTOL)
    np.testing.assert_allclose(measured[2:4], f2, rtol=BEAM_RTOL)
    # beam theory: a first bending mode carries 61.3 % of the mass in its direction, a second 18.8 %
    lateral = r.effective_mass_fraction[:, :2].sum(axis=1)
    np.testing.assert_allclose(lateral[:2], 0.613, atol=0.01)
    np.testing.assert_allclose(lateral[2:4], 0.188, atol=0.01)


def test_free_free_block_has_six_rigid_modes(block):
    """Nothing held: exactly six zero-frequency modes, flagged, then the first flexible mode."""
    K, M = block.K, block.M
    r = eigen.modal(K, M, 10, solver=_SuperLU())
    dense = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    assert r.converged and r.n_rigid == 6
    assert r.rigid.tolist() == [True] * 6 + [False] * 4
    assert (r.frequencies[:6] == 0.0).all() and r.frequencies[6] > 1000.0
    assert np.abs(r.eigenvalues[:6]).max() < 1e-9 * r.eigenvalues[6]
    np.testing.assert_allclose(r.eigenvalues[6:], dense[6:10], rtol=EIGENVALUE_RTOL)
    assert r.residuals.max() < RESIDUAL_LIMIT
    # the rigid modes span the three translations: their effective mass adds up to the whole mass
    mass = RHO * 0.2 * 0.1 * 0.05
    np.testing.assert_allclose(r.total_mass, mass, rtol=1e-12)
    np.testing.assert_allclose(r.effective_mass[:6].sum(axis=0), mass, rtol=1e-10)
    assert r.effective_mass_fraction[6:].max() < 1e-12  # flexible modes of a free body carry no net momentum
    assert r.sigma < 0 and r.stats["deflation_passes"] == 1
    print(f"\nfree block: rigid eigenvalues {r.eigenvalues[:6]}, first flexible {r.frequencies[6]:.2f} Hz, "
          f"energy ratios rigid {r.stats['energy_ratio'][:6].max():.1e} flexible {r.stats['energy_ratio'][6:].min():.1e}")


def test_fewer_modes_than_rigid_modes_still_counts_all_six(block):
    r = eigen.modal(block.K, block.M, 3, solver=_SuperLU())
    assert r.n_modes == 3 and r.rigid.all() and r.n_rigid == 6 and r.converged


def test_partly_constrained_model(block):
    """A frictionless support on z = 0 leaves two translations and one rotation free."""
    free = block.free(lambda x: np.isclose(x[2], 0.0), "u^3")
    K, M = _cut(block.K, free), _cut(block.M, free)
    r = eigen.modal(K, M, 8, solver=_SuperLU(), directions=block.directions[free])
    dense = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    assert r.converged and r.n_rigid == 3 and r.rigid.sum() == 3
    np.testing.assert_allclose(r.eigenvalues[3:], dense[3:8], rtol=EIGENVALUE_RTOL)
    # the two in-plane translations are rigid, the vertical one is not
    np.testing.assert_allclose(r.effective_mass_fraction[:3, :2].sum(axis=0), 1.0, rtol=1e-10)
    assert r.effective_mass_fraction[:3, 2].max() < 1e-12


def test_repeated_eigenvalues_are_both_found(stub):
    """Two identical uncoupled bodies: every eigenvalue is exactly double, the hard case for Lanczos."""
    K, M, _ = stub
    K2, M2 = sp.block_diag([K, K], format="csr"), sp.block_diag([M, M], format="csr")
    ref, ref_vec = _dense_lowest(K, M, 6)
    r = eigen.modal(K2, M2, 12, solver=_SuperLU(), directions=None)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, np.repeat(ref, 2), rtol=EIGENVALUE_RTOL)
    # subspace comparison against the dense vectors placed in either body
    zero = np.zeros_like(ref_vec)
    dense_vec = np.empty((2 * K.shape[0], 12))
    dense_vec[:, 0::2] = np.vstack([ref_vec, zero])
    dense_vec[:, 1::2] = np.vstack([zero, ref_vec])
    match = eigen.match_modes(np.repeat(ref, 2), dense_vec, r.eigenvalues, r.vectors, M2)
    assert len(match.pairs) == 12 and not match.unmatched_a and not match.unmatched_b
    assert match.mac.min() > 1 - 1e-8 and np.abs(match.value_error).max() < EIGENVALUE_RTOL
    # the plain MAC of single vectors cannot see this: the pairs are arbitrarily rotated
    assert np.diag(eigen.mac(dense_vec, r.vectors, M2)).min() < 0.999


def test_square_section_pair_and_determinism(stub):
    """The bending pair of a square section is found, and a rerun is identical."""
    K, M, D = stub
    first = eigen.modal(K, M, 8, solver=_SuperLU(), directions=D)
    second = eigen.modal(K, M, 8, solver=_SuperLU(), directions=D)
    assert abs(first.frequencies[1] / first.frequencies[0] - 1) < 5e-3  # the pair, split by the mesh only
    assert np.array_equal(first.frequencies, second.frequencies)
    assert np.array_equal(first.vectors, second.vectors)
    assert np.abs(np.diag(eigen.mac(first.vectors, second.vectors, M)) - 1).max() < MAC_ATOL
    assert first.iterations == second.iterations


_RERUN = """
import hashlib, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import test_eigen as t
from fea.solvers import eigen
model = t._Model((0.2, 0.1, 0.05), (4, 2, 2))
r = eigen.modal(model.K, model.M, 10, solver=t._SuperLU())
b = eigen.buckling(model.K + 1e3 * model.M, model.geometric(lambda x: -1.0 + 0 * x[0]), 4, solver=t._SuperLU())
h = hashlib.sha256()
for a in (r.eigenvalues, r.frequencies, r.vectors, b.eigenvalues, b.vectors):
    h.update(a.tobytes())
print(h.hexdigest())
"""


def test_two_processes_give_identical_bytes():
    """Determinism across interpreter starts: free-free modal and buckling results hash the same.

    Both children run with the same BLAS thread count (inherited). A different thread count changes
    the rounding of the dense products and with it the last bits, so that is not compared here.
    """
    here = Path(__file__).resolve()
    args = [sys.executable, "-c", _RERUN, str(here.parents[2] / "src"), str(here.parent)]
    hashes = [subprocess.run(args, capture_output=True, text=True, check=True, timeout=300).stdout.strip() for _ in range(2)]
    assert len(hashes[0]) == 64 and hashes[0] == hashes[1]


def test_inexact_factor_clamped(stub):
    """A float32 factor (exact=False) behind the float64 inner iteration: eigenvalues to 1e-8."""
    K, M, _ = stub
    exact = eigen.modal(K, M, 10, solver=_SuperLU(), directions=None)
    inexact = eigen.modal(K, M, 10, solver=_SuperLU(np.float32), directions=None)
    assert inexact.converged and inexact.precision == "inexact-factor+fp64-fgmres"
    np.testing.assert_allclose(inexact.eigenvalues, exact.eigenvalues, rtol=INEXACT_RTOL)
    assert inexact.residuals.max() < RESIDUAL_LIMIT
    assert inexact.inner_iterations > 0 and inexact.factor_solves > inexact.iterations == exact.iterations
    assert not inexact.stats["preconditioner_rebuilt"]
    assert inexact.stats["inner_worst_residual"] < 1e-9
    assert np.abs(np.diag(eigen.mac(inexact.vectors, exact.vectors, M)) - 1).max() < 1e-10
    print(f"\ninexact clamped: {inexact.factor_solves} float32 solves for {inexact.iterations} Lanczos steps, "
          f"max relative eigenvalue difference {np.abs(inexact.eigenvalues / exact.eigenvalues - 1).max():.1e}")


def test_inexact_factor_free_free(block):
    """Float32 cannot resolve the small shift on a singular K: the factor is rebuilt, the answer holds."""
    exact = eigen.modal(block.K, block.M, 10, solver=_SuperLU())
    solver = _SuperLU(np.float32)
    inexact = eigen.modal(block.K, block.M, 10, solver=solver)
    assert inexact.converged and inexact.n_rigid == 6 and inexact.stats["preconditioner_rebuilt"] and solver.calls == 2
    np.testing.assert_allclose(inexact.eigenvalues[6:], exact.eigenvalues[6:], rtol=INEXACT_RTOL)
    assert inexact.residuals.max() < RESIDUAL_LIMIT
    # the rigid block has a canonical basis, so even those vectors agree between the two precisions
    assert np.abs(np.diag(eigen.mac(inexact.vectors, exact.vectors, block.M)) - 1).max() < 1e-8
    print(f"\ninexact free-free: {inexact.factor_solves} float32 solves for {inexact.iterations} Lanczos steps")


def test_frequency_band(stub):
    """min_frequency gives the lowest modes above it; max_frequency cuts and says if the band is complete."""
    K, M, _ = stub
    ref, _ = _dense_lowest(K, M, 12)
    f = np.sqrt(ref) / (2 * math.pi)
    lower = 0.5 * (f[3] + f[4])
    r = eigen.modal(K, M, 5, solver=_SuperLU(), directions=None, min_frequency=lower)
    assert r.converged and r.sigma > 0
    np.testing.assert_allclose(r.frequencies, f[4:9], rtol=EIGENVALUE_RTOL)
    upper = 0.5 * (f[5] + f[6])
    cut = eigen.modal(K, M, 10, solver=_SuperLU(), directions=None, max_frequency=upper)
    assert cut.n_modes == 6 and cut.band_complete is True
    short = eigen.modal(K, M, 4, solver=_SuperLU(), directions=None, max_frequency=upper)
    assert short.n_modes == 4 and short.band_complete is False
    # explicit shift: the modes nearest to it on both sides
    sigma = float(0.5 * (ref[4] + ref[5]))
    near = eigen.modal(K, M, 4, solver=_SuperLU(), directions=None, sigma=sigma)
    nearest = np.sort(ref[np.argsort(np.abs(ref - sigma))[:4]])
    assert near.converged and nearest[0] < sigma < nearest[-1]
    np.testing.assert_allclose(near.eigenvalues, nearest, rtol=EIGENVALUE_RTOL)


def test_ready_factorization_is_reused_and_not_freed(stub):
    K, M, _ = stub
    fact = _SuperLU().factorize(K)
    r = eigen.modal(K, M, 6, sigma=0.0, factorization=fact, directions=None)
    ref, _ = _dense_lowest(K, M, 6)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=EIGENVALUE_RTOL)
    assert fact.lu is not None  # still usable by the caller
    with pytest.raises(InputError):
        eigen.modal(K, M, 6, factorization=fact)


def test_sturm_check(stub):
    """The inertia count agrees with the modes found, and it catches a mode that is left out."""
    K, M, _ = stub
    ref, _ = _dense_lowest(K, M, 10)
    r = eigen.modal(K, M, 10, solver=_SuperLU(), directions=None, sturm_check=True)
    assert r.sturm["passed"] is True and r.sturm["counted"] == r.sturm["expected"] >= 8
    shift = 0.5 * (ref[4] + ref[5])
    assert eigen.count_below(K, M, shift, _SuperLU()) == 5
    missing = np.delete(r.eigenvalues, 2)
    caught = eigen._sturm_check(K, M, missing, _SuperLU())
    assert caught["passed"] is False and caught["counted"] == caught["expected"] + 1
    silent = eigen.modal(K, M, 10, solver=_SuperLU(inertia=False), directions=None, sturm_check=True)
    assert silent.sturm["passed"] is None and "inertia" in silent.sturm["note"] and silent.converged


# ----------------------------------------------------------------------------------------------------
# Buckling
# ----------------------------------------------------------------------------------------------------


def _dense_buckling(K: sp.csr_matrix, K_g: sp.csr_matrix) -> np.ndarray:
    """All 1 / lambda of (K + lambda K_g) phi = 0, ascending."""
    return sla.eigh(-K_g.toarray(), K.toarray(), eigvals_only=True)


def test_buckling_column_against_euler(column):
    """Fixed-free column under a 1 N end load: first load factor within 3 % of pi^2 E I / (4 L^2)."""
    model, free = column
    a, L = 0.05, 1.0
    K = _cut(model.K, free)
    K_g = _cut(model.geometric(lambda x: -1.0 / (a * a) + 0 * x[0]), free)  # uniform s_zz = -P / A, P = 1 N
    euler = math.pi**2 * E * (a**4 / 12) / (4 * L**2)
    solver = _SuperLU()
    r = eigen.buckling(K, K_g, 4, solver=solver)
    assert r.converged and r.kind == "buckling" and r.frequencies is None and solver.calls == 1
    # ARPACK alone leaves the first mode at 1.4e-8; the correction pass brings it under the limit
    assert r.residuals.max() < RESIDUAL_LIMIT and r.stats["polished"]
    print(f"\ncolumn: Euler {euler:.1f} N, load factors {r.load_factors}, n_dof {K.shape[0]}")
    np.testing.assert_allclose(r.load_factors[:2], euler, rtol=EULER_RTOL)  # square section: a pair
    np.testing.assert_allclose(r.load_factors[2:4], 9 * euler, rtol=0.06)  # second fixed-free mode
    assert np.all(np.diff(r.load_factors) >= 0)
    np.testing.assert_allclose(np.abs(r.vectors).max(axis=0), 1.0, rtol=1e-12)  # stated normalisation
    assert (r.vectors.max(axis=0) > 1 - 1e-6).all()  # and the peak (or the entry tied with it) is positive
    # ARPACK's buckling mode with a shift below the first factor gives the same factors
    shifted = eigen.buckling(K, K_g, 4, solver=_SuperLU(), sigma=0.5 * euler)
    assert shifted.converged and shifted.sigma == 0.5 * euler
    np.testing.assert_allclose(shifted.load_factors, r.load_factors, rtol=1e-8)
    assert eigen.match_modes(r.load_factors, r.vectors, shifted.load_factors, shifted.vectors, K).mac.min() > 1 - 1e-8
    # a shift above the first pair skips it; the inertia of the factorization says so
    high = eigen.buckling(K, K_g, 2, solver=_SuperLU(), sigma=3.0 * euler)
    assert not high.converged and "below sigma" in " ".join(high.notes)
    np.testing.assert_allclose(high.load_factors, r.load_factors[2:4], rtol=1e-8)
    # the static factorization of K is enough
    fact = _SuperLU().factorize(K)
    reuse = eigen.buckling(K, K_g, 4, factorization=fact)
    np.testing.assert_array_equal(reuse.load_factors, r.load_factors)
    assert fact.lu is not None


def test_buckling_matches_dense_and_returns_negative_factors(stub):
    """A bending prestress (tension on one side, compression on the other) has factors of both signs."""
    K, _, _ = stub
    model = _Model((0.05, 0.05, 0.4), (2, 2, 6))
    free = model.free(lambda x: np.isclose(x[2], 0.0))
    K_g = _cut(model.geometric(lambda x: 1e4 * (x[0] - 0.025)), free)
    mu = _dense_buckling(K, K_g)
    positive, negative = 1.0 / mu[::-1][:5], 1.0 / mu[:3]
    assert positive.min() > 0 > negative.max()
    r = eigen.buckling(K, K_g, 5, solver=_SuperLU(), n_negative=3, sturm_check=True)
    assert r.converged and r.negative is not None and r.negative.converged
    np.testing.assert_allclose(r.load_factors, positive, rtol=EIGENVALUE_RTOL)
    np.testing.assert_allclose(r.negative.load_factors, negative, rtol=EIGENVALUE_RTOL)
    assert r.residuals.max() < RESIDUAL_LIMIT and r.negative.residuals.max() < RESIDUAL_LIMIT
    assert r.sturm["passed"] is True
    # float32 factor of K behind the inner iteration
    inexact = eigen.buckling(K, K_g, 5, solver=_SuperLU(np.float32))
    assert inexact.converged and inexact.inner_iterations > 0
    np.testing.assert_allclose(inexact.load_factors, positive, rtol=INEXACT_RTOL)


def test_buckling_pure_tension_has_no_positive_factor(stub):
    K, _, _ = stub
    model = _Model((0.05, 0.05, 0.4), (2, 2, 6))
    K_g = _cut(model.geometric(lambda x: 400.0 + 0 * x[0]), model.free(lambda x: np.isclose(x[2], 0.0)))
    solver = _SuperLU()
    r = eigen.buckling(K, K_g, 3, solver=solver, n_negative=2)
    assert r.n_modes == 0 and not r.converged and "no compressive direction" in " ".join(r.notes)
    assert r.vectors.shape == (K.shape[0], 0)
    assert r.iterations < 500  # the search was cut short instead of running every restart
    assert r.negative.converged and r.negative.n_modes == 2 and (r.negative.load_factors < 0).all()
    mu = _dense_buckling(K, K_g)
    np.testing.assert_allclose(r.negative.load_factors, 1.0 / mu[:2], rtol=EIGENVALUE_RTOL)


def test_buckling_of_an_unsupported_model_is_refused(block):
    """K with rigid-body modes is singular: buckling raises with a hint instead of returning numbers."""
    K_g = block.geometric(lambda x: -1.0 + 0 * x[0])
    with pytest.raises(SolverError) as caught:
        eigen.buckling(block.K, K_g, 2, solver=_SuperLU())
    assert "supported model" in caught.value.hint


def test_engine_matrices_free_free_modal_and_column_buckling():
    """The engine's own TET10 matrices (fea.fem.assembly, .geometric, .rigid) on a core box mesh."""
    assembly = pytest.importorskip("fea.fem.assembly")
    geometric = pytest.importorskip("fea.fem.geometric")
    rigid = pytest.importorskip("fea.fem.rigid")
    from fea.core.materials import get_material
    from fea.core.testing import box_mesh

    a, L = 0.05, 1.0
    mesh = box_mesh((a, a, L), (2, 2, 24))
    steel = get_material("steel")
    materials = {1: steel}
    K = assembly.assemble_stiffness(mesh, materials)
    M = assembly.assemble_mass(mesh, materials)
    stiffness = steel.youngs_modulus * a**4 / 12

    # free-free: six rigid modes that span exactly the analytic rigid-body modes, then the bending pair
    r = eigen.modal(K, M, 8, solver=_SuperLU())  # default directions: dof = 3 * node + component
    assert r.converged and r.n_rigid == 6
    np.testing.assert_allclose(r.total_mass, steel.density * a * a * L, rtol=1e-10)
    np.testing.assert_allclose(r.effective_mass[:6].sum(axis=0), r.total_mass, rtol=1e-9)
    analytic = rigid.rigid_body_modes(mesh, mass=M)
    cosines = sla.svd(analytic.T @ (M @ r.vectors[:, :6]), compute_uv=False)
    assert abs(cosines - 1).max() < 1e-8
    beam = 4.7300407449**2 * math.sqrt(stiffness / (steel.density * a * a)) / (2 * math.pi * L**2)
    print(f"\nengine free-free beam: Euler-Bernoulli {beam:.2f} Hz, measured {r.frequencies[6:8]} Hz")
    np.testing.assert_allclose(r.frequencies[6:8], beam, rtol=BEAM_RTOL)

    # buckling: clamp z = 0, uniform compressive prestress of a 1 N end load
    stress = np.zeros((len(mesh.tets), 1, 6))
    stress[:, :, 2] = -1.0 / (a * a)
    K_g = geometric.assemble_geometric_stiffness(mesh, stress)
    free = np.flatnonzero(np.repeat(mesh.nodes[:, 2] > 1e-12, 3))
    b = eigen.buckling(_cut(K, free), _cut(K_g, free), 2, solver=_SuperLU())
    euler = math.pi**2 * stiffness / (4 * L**2)
    print(f"engine column: Euler {euler:.1f} N, load factors {b.load_factors}")
    assert b.converged
    np.testing.assert_allclose(b.load_factors, euler, rtol=EULER_RTOL)


# ----------------------------------------------------------------------------------------------------
# MAC, matching, inputs, default solver
# ----------------------------------------------------------------------------------------------------


def test_hand_typed_references_match_the_reference_library(block):
    """The closed forms typed into this file equal fea.verify.analytic (skipped while that module is absent)."""
    reference = pytest.importorskip("fea.verify.analytic")
    a, L = 0.05, 1.0
    second, area = a**4 / 12, a * a
    beam = math.sqrt(E * second / (RHO * area)) / (2 * math.pi * L**2)
    cantilever = reference.beam_frequencies(L, E, second, area, RHO, ends="cantilever", n_modes=2)
    typed = [1.8751040687**2 * beam, 4.6940911330**2 * beam]
    np.testing.assert_allclose([cantilever["f1"], cantilever["f2"]], typed, rtol=1e-9)
    free_free = reference.beam_frequencies(L, E, second, area, RHO, ends="free-free", n_modes=1)
    np.testing.assert_allclose(free_free["f1"], 4.7300407449**2 * beam, rtol=1e-9)
    column = reference.euler_column(L, E, second, ends="fixed-free")
    np.testing.assert_allclose(column["critical_load"], math.pi**2 * E * second / (4 * L**2), rtol=1e-12)
    # the rigid-body count the engine reports for an unconstrained solid is the library's count
    r = eigen.modal(block.K, block.M, 7, solver=_SuperLU(), directions=None)
    assert r.n_rigid == int(reference.rigid_body_mode_count()["n_rigid"]) == 6
    assert reference.count_zero_modes(r.frequencies, r.frequencies[6]) == 6


def test_mac_and_match_modes():
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.standard_normal((40, 5)))
    values = np.array([1.0, 2.0, 2.0, 5.0, 9.0])
    np.testing.assert_allclose(eigen.mac(Q, Q), np.eye(5), atol=1e-14)
    np.testing.assert_allclose(eigen.mac(Q, -3.0 * Q), np.eye(5), atol=1e-14)  # scale and sign free
    assert eigen.mac(Q[:, 0], Q[:, 1]).shape == (1, 1)
    # rotate inside the repeated pair, shuffle the order, perturb the values
    c, s = math.cos(0.7), math.sin(0.7)
    B = Q.copy()
    B[:, 1], B[:, 2] = c * Q[:, 1] + s * Q[:, 2], -s * Q[:, 1] + c * Q[:, 2]
    order = [3, 2, 0, 4, 1]
    match = eigen.match_modes(values, Q, values[order] * (1 + 1e-6), B[:, order])
    assert sorted(match.pairs) == [(0, 2), (1, 1), (2, 4), (3, 0), (4, 3)] or sorted(match.pairs) == [(0, 2), (1, 4), (2, 1), (3, 0), (4, 3)]
    assert match.clusters == [[0], [1, 2], [3], [4]]
    np.testing.assert_allclose(match.mac, 1.0, atol=1e-12)
    np.testing.assert_allclose(match.value_error, 1e-6, rtol=1e-6)
    assert np.diag(eigen.mac(Q, B))[1] < 0.7  # what a vector-by-vector MAC would have reported
    # a mode that is not there scores low and the extra one is listed
    wrong = eigen.match_modes(values[:4], Q[:, :4], values[[0, 1, 2, 4]], Q[:, [0, 1, 2, 4]])
    assert wrong.mac[-1] < 1e-20 and wrong.unmatched_b == []
    with pytest.raises(InputError):
        eigen.mac(Q, Q[:10])


def test_input_errors(stub):
    K, M, _ = stub
    with pytest.raises(InputError):
        eigen.modal(K, M, 0, solver=_SuperLU())
    with pytest.raises(InputError):
        eigen.modal(K, M, K.shape[0], solver=_SuperLU())
    with pytest.raises(InputError):
        eigen.modal(K, M[:-1][:, :-1], 3, solver=_SuperLU())
    with pytest.raises(InputError):
        eigen.modal(K.toarray(), M, 3, solver=_SuperLU())
    with pytest.raises(InputError):
        eigen.modal(K, M, 3, solver="no-such-solver")
    with pytest.raises(InputError):
        eigen.buckling(K, M, 3, solver=_SuperLU(), sigma=-1.0)
    with pytest.raises(InputError):
        eigen.modal(K, M, 3, solver=_SuperLU(), directions=np.ones((5, 3)))
    with pytest.raises(InputError):
        eigen.modal(K, M, 3, solver=_SuperLU(), min_frequency=100.0, max_frequency=50.0)


def test_default_solver_chain(stub):
    """With no solver named: MUMPS, then SuperLU, through fea.solvers.base.get_solver."""
    pytest.importorskip("fea.solvers.cpu")
    K, M, _ = stub
    ref, _ = _dense_lowest(K, M, 4)
    r = eigen.modal(K, M, 4, directions=None)
    assert r.converged and r.backend
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=EIGENVALUE_RTOL)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_gpu_direct_solver_in_both_precisions(stub, precision):
    """cuDSS through the contract: a float64 factor and a float32 factor both give eigenvalues to 1e-8."""
    pytest.importorskip("fea.solvers.gpu")
    from fea.core.config import apply_runtime_env
    from fea.core.errors import ToolMissingError
    from fea.solvers.base import get_solver

    apply_runtime_env()
    K, M, _ = stub
    ref, _ = _dense_lowest(K, M, 6)
    try:
        r = eigen.modal(K, M, 6, solver=get_solver("cudss", precision=precision), directions=None)
    except (ImportError, ToolMissingError) as exc:
        pytest.skip(f"cuDSS is not usable here: {exc}")
    assert r.converged and r.backend
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=INEXACT_RTOL)
    assert (r.precision == "fp64") == (precision == "double")
    assert (r.inner_iterations == 0) == (precision == "double")


@pytest.mark.slow
def test_cantilever_medium_size_exact_and_inexact():
    """About 23k dofs: both factor precisions agree to 1e-8 and meet the residual gate."""
    model = _Model((0.05, 0.05, 1.0), (4, 4, 48))
    free = model.free(lambda x: np.isclose(x[2], 0.0))
    K, M = _cut(model.K, free), _cut(model.M, free)
    exact = eigen.modal(K, M, 10, solver=_SuperLU(), directions=None)
    inexact = eigen.modal(K, M, 10, solver=_SuperLU(np.float32), directions=None)
    assert exact.converged and inexact.converged
    np.testing.assert_allclose(inexact.eigenvalues, exact.eigenvalues, rtol=INEXACT_RTOL)
    print(f"\n{K.shape[0]} dofs: exact {exact.iterations} steps, residual {exact.residuals.max():.1e} "
          f"(floor {exact.residual_floor.max():.1e}); float32 {inexact.factor_solves} solves, "
          f"residual {inexact.residuals.max():.1e}, rebuilt {inexact.stats['preconditioner_rebuilt']}")
