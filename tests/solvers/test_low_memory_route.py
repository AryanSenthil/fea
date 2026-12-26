"""The way on when no factorisation fits in memory: when it opens, who answers, what the result and the errors say.

No memory is filled here. A shortage is made with the memory limits that a study can set, or with a stand-in for the
answer to "how much is free"; the code that runs from there on is that of a real shortage.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import low_memory_cases as lc
import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import ConvergenceError, FeaError, InputError, SolverError, ToolMissingError
from fea.core.materials import Material
from fea.fem.coarse import coarse_space
from fea.fem.thermal import assemble_conductivity, convection_terms
from fea.solvers import api, low_memory
from fea.solvers.base import SOLVER_FACTORIES
from fea.solvers.low_memory import LowMemory, rigid_energy
from fea.solvers.options import OPTIONS

pytestmark = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")
gpu = pytest.mark.gpu

GIB = 2**30
#: Limits below the need of every factorisation of the small models here, and above that of the iterative solvers.
CARD, HOST = "cudss_memory_limit_gib", "cpu_solver_memory_limit_gib"


@pytest.fixture(autouse=True)
def quiet():
    logging.getLogger("fea.solvers").setLevel(logging.ERROR)
    yield
    logging.getLogger("fea.solvers").setLevel(logging.NOTSET)


@pytest.fixture
def small(monkeypatch):
    """SuperLU is held back from 1,000 unknowns on, so that a small model reaches the end of the chain."""
    monkeypatch.setattr(api, "SUPERLU_FALLBACK_MAX_DOFS", 1000)


@pytest.fixture(scope="module")
def big():
    """104,544 unknowns: above the size where SuperLU is held back, with the answer of CHOLMOD without limits."""
    model = lc.block()
    return model, api.solve_linear(model.K, model.f, backend="cholmod", fallback=False, threads=8).x


@pytest.fixture(scope="module")
def cube():
    """12,675 unknowns, and the answer of CHOLMOD."""
    model = lc.held(lc.box_mesh((0.1, 0.1, 0.1), (8, 8, 8)))
    return model, api.solve_linear(model.K, model.f, backend="cholmod", fallback=False, threads=8).x


def limits(model, matrices: float, card: float | None = None) -> dict:
    """Both limits as a number of sizes of the matrix (``card``: another number for the card)."""
    one = (12 * model.K.nnz + 4 * (model.n + 1)) / GIB
    return {CARD: (matrices if card is None else card) * one, HOST: matrices * one}


def solve(model, options, **kw):
    kw = {"threads": 8, **kw}
    kw.setdefault("low_memory", getattr(model, "low_memory", None))
    return api.solve_linear(model.K, model.f, solver_options=options, **kw)


def refused(model, options, kind=SolverError, **kw) -> FeaError:
    with pytest.raises(kind) as err:
        solve(model, options, **kw)
    return err.value


def error(x, want) -> float:
    return abs(x - want).max() / abs(want).max()


@pytest.fixture
def no_iterative_solver(monkeypatch):
    """Fails the test when an iterative solver is made."""
    made = []

    def spy(name, **options):
        made.append(name)
        return get(name, **options)

    get = api.get_solver
    monkeypatch.setattr(api, "get_solver", spy)
    yield
    assert not set(made) & set(low_memory.STEPS)


# --------------------------------------------------------------------------------------- who answers, and the record


@gpu
def test_the_card_solver_answers_when_no_factorisation_fits(big):
    model, want = big
    r = solve(model, {CARD: 0.5, HOST: 0.5})
    assert r.backend == "pcg_two_level" and r.fallback_from == "cudss" and r.converged
    assert error(r.x, want) <= 1e-8
    told = r.stats["low_memory"]
    assert told["taken"] is True and told["solver"] == "pcg_two_level" and told["unknowns"] == model.n
    assert [(b["backend"], b["code"]) for b in told["because"]] == [
        ("cudss", "gpu_out_of_memory"), ("cholmod", "out_of_memory"), ("mumps", "out_of_memory")]
    for b in told["because"]:
        assert b["needed_bytes"] > b["available_bytes"] == GIB // 2
    assert told["iterations"] == r.iterations > 0 and told["reason"] == "converged" and told["accepted_by"] == "residual"
    assert told["relative_residual"] == r.residual <= told["tolerance"] == 1e-10
    assert told["backward_tolerance"] == 1e-14 and told["iteration_limit"] == 5000
    assert told["claimed_residual"] <= 1e-10 and told["componentwise_backward_error"] == r.componentwise_backward_error
    assert told["rounding_floor"] > 0 and told["coarse_unknowns"] == model.coarse().shape[1] and told["coarse_precision"] == "fp32"
    assert told["coarse_escalated_from"] is None and 0 < told["memory_bytes"] < GIB // 2
    assert told["rigid_energy"] == pytest.approx(1.4e-3, rel=0.1)
    assert any("no factorisation fitted in memory" in n and "pcg_two_level in" in n for n in r.notes)
    assert r.stats["chain"] == ["cudss", "cholmod", "mumps", "superlu"]  # still the direct chain


@gpu
def test_the_host_solver_follows_when_the_card_has_no_room(cube, small):
    model, want = cube
    r = solve(model, limits(model, 4.5, card=1.0))
    assert r.backend == "pcg_amg" and r.fallback_from == "cudss" and error(r.x, want) <= 1e-8
    card = next(a for a in r.stats["attempts"] if a["backend"] == "pcg_two_level")
    assert card["code"] == "gpu_out_of_memory" and card["needed_bytes"] == pytest.approx(2 * card["available_bytes"], rel=1e-6)
    assert r.stats["low_memory"]["iteration_limit"] == 1000 and any("one thread" in n for n in r.notes)


def test_without_a_card_the_host_solver_answers(cube, small):
    model, want = cube
    r = solve(model, limits(model, 4.5), device="cpu")
    assert r.backend == "pcg_amg" and r.fallback_from == "cholmod" and error(r.x, want) <= 1e-8
    assert [b["backend"] for b in r.stats["low_memory"]["because"]] == ["cholmod", "mumps"]


def test_the_rigid_body_modes_reach_the_host_solver(cube, small, monkeypatch):
    """Without them thin parts have no usable answer; they are made when the route opens and not before."""
    model, _ = cube
    calls, seen = [], {}
    make = api._construct
    monkeypatch.setattr(api, "_construct", lambda name, wanted: seen.update({name: wanted}) or make(name, wanted))
    lazy = LowMemory(near_nullspace=lambda: calls.append("modes") or model.modes, coarse_space=lambda: calls.append("coarse") or model.coarse())
    api.solve_linear(model.K, model.f, device="cpu", threads=8, low_memory=lazy)
    assert not calls and "pcg_amg" not in seen
    solve(model, limits(model, 4.5), device="cpu", low_memory=lazy)
    assert calls == ["modes"]
    assert np.array_equal(seen["pcg_amg"]["near_nullspace"], model.modes) and seen["pcg_amg"]["maxiter"] == 1000


@gpu
def test_a_loose_tolerance_does_not_loosen_the_route(cube, small):
    model, want = cube
    r = solve(model, limits(model, 4.5), tol=1e-5)
    assert r.stats["low_memory"]["tolerance"] == 1e-10 and r.residual <= 1e-10 and error(r.x, want) <= 1e-8
    named = api.solve_linear(model.K, model.f, backend="pcg_two_level", low_memory=model.low_memory, tol=1e-5)
    assert named.converged and 1e-10 < named.residual <= 1e-5  # a solver named by the user keeps the user's number


@gpu
def test_steady_heat_in_a_rod_with_a_film(small):
    """One end held at 400 K, a film at the other: T falls linearly, by q / k per metre with q = (400 - 300) / (L / k + 1 / h)."""
    length, k, h = 1.0, 50.0, 25.0
    mesh = lc.box_mesh((length, 0.1, 0.1), (40, 4, 4))
    rod = Material(name="rod", youngs_modulus=1e9, poisson_ratio=0.3, density=1.0, conductivity=k, specific_heat=1.0)
    film, heat = convection_terms(mesh, [lc.X1], h, 300.0)
    A = sp.csr_array(assemble_conductivity(mesh, {1: rod}) + film)
    held = mesh.face_nodes(lc.X0)
    free = np.setdiff1d(np.arange(mesh.n_nodes), held)
    b = heat[free] - A[free][:, held] @ np.full(held.size, 400.0)
    model = SimpleNamespace(K=sp.csr_array(A[free][:, free]), f=b, n=free.size)
    F = sp.identity(mesh.n_nodes, format="csc")[:, free]
    low = LowMemory(near_nullspace=lambda: np.ones(free.size), coarse_space=lambda: coarse_space(mesh, F, components=1))
    want = 400.0 - (400.0 - 300.0) / (length / k + 1.0 / h) / k * mesh.nodes[free, 0]
    r = solve(model, limits(model, 3.0, card=4.5), low_memory=low)  # few entries a row: the vectors and the coarse factor count for more
    assert r.backend == "pcg_two_level" and error(r.x, want) <= 1e-8
    r = solve(model, limits(model, 4.2, card=1.0), low_memory=low)
    assert r.backend == "pcg_amg" and error(r.x, want) <= 1e-8


# -------------------------------------------------------------------------------------------- the endings


@gpu
def test_nothing_fits_and_every_number_is_in_the_error(big):
    model, _ = big
    e = refused(model, {CARD: 0.1, HOST: 0.1, "cudss_deterministic": True}, precision="double")
    assert e.code == "no_solver_fits" and f"{model.n:,} unknowns" in e.message
    attempts = {a["backend"]: a for a in e.details["attempts"]}
    assert set(attempts) == {"cudss", "cholmod", "mumps", "superlu", "pcg_two_level", "pcg_amg"}
    for name, memory in (("cudss", "card"), ("cholmod", "host"), ("mumps", "host"), ("pcg_two_level", "card"), ("pcg_amg", "host")):
        need, room = attempts[name]["needed_bytes"], attempts[name]["available_bytes"]
        assert need > room == int(0.1 * GIB)
        assert f"{name} needs {low_memory.gib(need)} GiB of {memory} memory and 0.1 GiB may be used" in e.message
    assert "superlu was not run as a fallback above 100,000 unknowns" in e.message
    for way in ("a coarser mesh", "solver.precision 'mixed'", "cudss_deterministic false", f"a higher {OPTIONS} {CARD}", f"a higher {OPTIONS} {HOST}"):
        assert way in e.hint
    assert "solver.extra" not in e.hint  # no study reads the keys there yet
    assert "cudss_hybrid_memory" not in e.hint  # not beside the deterministic mode
    assert e.details["low_memory"]["taken"] is False and len(e.details["low_memory"]["because"]) == 3


@gpu
def test_the_hint_names_only_what_applies(cube, small):
    model, _ = cube
    e = refused(model, limits(model, 0.5))
    assert "'mixed'" not in e.hint and "deterministic" not in e.hint and "hybrid" not in e.hint  # its minimum does not fit either
    e = refused(model, limits(model, 0.5), low_memory="off")
    assert "low_memory_route 'auto'" in e.hint


def test_numbers_are_optional():
    """A shortage met while allocating comes without numbers: it still reads as "did not fit"."""
    exc = SolverError("the GPU ran out of memory while preparing the matrix", code="gpu_out_of_memory")
    record = {"backend": "cudss", "outcome": "factor_failed", "reason": "x", "seconds": 0.0, **low_memory.attempt_facts(exc)}
    assert record["code"] == "gpu_out_of_memory" and "needed_bytes" not in record
    assert low_memory.sentence(record) == "cudss did not fit in card memory"
    assert low_memory.attempt_facts(ValueError("x")) == {}
    exc = SolverError("m", code="gpu_out_of_memory", details={"escalated_from": "fp32", "escalation_reason": "broke down"})
    assert low_memory.attempt_facts(exc)["escalation_reason"] == "broke down"


def test_a_missed_tolerance_is_an_error(cube, small, monkeypatch):
    model, _ = cube
    monkeypatch.setattr(low_memory, "AMG_MAXITER", 3)
    e = refused(model, limits(model, 4.5), ConvergenceError, device="cpu")
    assert e.code == "low_memory_not_converged" and "thin or nearly incompressible" in e.hint and "coarser mesh" in e.hint
    assert e.details["low_memory"]["taken"] is True
    last = e.details["attempts"][-1]
    assert last["backend"] == "pcg_amg" and last["outcome"] == "not_converged" and "max_iterations" in last["reason"]


@gpu
def test_after_the_iteration_limit_of_the_card_solver_the_host_solver_answers(cube, small, monkeypatch):
    from fea.solvers.gpu import two_level

    model, want = cube
    wanted = api.FactoredSystem._wanted_for
    monkeypatch.setattr(api.FactoredSystem, "_wanted_for",
                        lambda self, name: {**wanted(self, name), **({"maxiter": 3} if name == "pcg_two_level" else {})})
    r = solve(model, limits(model, 4.5))
    assert r.backend == "pcg_amg" and error(r.x, want) <= 1e-8
    assert any(a["backend"] == "pcg_two_level" and a["outcome"] == "not_converged" for a in r.stats["attempts"])
    assert two_level.DEFAULT_MAXITER == 5000


@gpu
def test_a_breakdown_of_the_small_factor_ends_the_route(cube, small, monkeypatch):
    """What the only factorisation says about the matrix is not passed over: pcg_amg gets no turn."""
    from fea.solvers.gpu.two_level import TwoLevelSolver

    def broken(self, A, **flags):
        raise SolverError("Cholesky factorisation broke down at pivot 7", code="factorization_breakdown")

    monkeypatch.setattr(TwoLevelSolver, "factorize", broken)
    e = refused(cube[0], limits(cube[0], 4.5), ConvergenceError)
    assert e.code == "low_memory_not_converged" and "factorization_breakdown" in e.details["low_memory"]["reason"]
    assert "check the supports" in e.hint and "mesh" not in e.hint  # the hint follows the reason
    assert "pcg_amg" not in [a["backend"] for a in e.details["attempts"]]


@pytest.mark.parametrize("reason", ["indefinite", "not_finite"])
def test_an_iteration_that_shows_an_indefinite_matrix_ends_the_route(cube, small, monkeypatch, reason):
    from fea.solvers.cpu import AmgFactorization
    from fea.solvers.krylov import KrylovInfo

    def stopped(self, b, x0=None):
        self.last_info = KrylovInfo("pcg", False, 4, 0.5, reason, [1.0, 0.5])
        return np.zeros_like(b)

    monkeypatch.setattr(AmgFactorization, "solve", stopped)
    e = refused(cube[0], limits(cube[0], 4.5), ConvergenceError, device="cpu")
    assert e.code == "low_memory_not_converged" and reason in e.details["low_memory"]["reason"]
    assert ("check the supports" in e.hint) is (reason == "indefinite")


# ------------------------------------------------------------------------------------ is the model held?


@pytest.mark.parametrize("make", [lc.sliding, lc.loose_body])
def test_a_model_that_is_not_held_is_not_answered(small, make, no_iterative_solver):
    """Every direct solver is refused for memory before it looks at a number, so nobody else would notice."""
    model = make()
    for device in ("cpu", "auto"):
        e = refused(model, limits(model, 0.5), device=device)
        assert e.code == "low_memory_not_held" and "supports" in e.hint
        assert abs(e.details["low_memory"]["rigid_energy"]) < 1e-15 and e.details["low_memory"]["taken"] is False


def test_rigid_energy():
    """At rounding level for a free motion of any part, far above it for held models, thin ones included."""
    assert abs(rigid_energy(lc.sliding().K, lc.sliding().modes)) < 1e-15
    loose = lc.loose_body()
    assert abs(rigid_energy(loose.K, loose.modes)) < 1e-15
    for model in (lc.block(6), lc.rollers(), lc.oblique(), lc.tied((4, 4, 2), (6, 6, 3))):
        assert rigid_energy(model.K, model.modes) > 1e-4
    thin = lc.plate(16, 1000.0)
    assert rigid_energy(thin.K, thin.modes) > 1e4 * low_memory.HELD_LIMIT
    # the smallest one of two parts, by hand: springs of 1 and 1e-3 on unit diagonals, one constant vector
    A = sp.csr_array(np.array([[1.0, -0.5, 0, 0], [-0.5, 1.0, 0, 0], [0, 0, 1.0, -0.999], [0, 0, -0.999, 1.0]]))
    assert rigid_energy(A, np.ones(4)) == pytest.approx(1e-3, rel=1e-12)
    assert rigid_energy(sp.csr_array(np.diag([1.0, -1.0])), np.ones(2)) == -1.0
    with pytest.raises(InputError):
        rigid_energy(A, np.ones(5))


def test_a_far_away_part_that_is_loose_is_seen():
    """The turns about the centre of the whole model are nearly shifts for a small part far from it."""
    held, loose = lc.block(3), lc.box_mesh((0.01, 0.01, 0.01), (2, 2, 2), origin=(50.0, 0.0, 0.0))
    from fea.fem.assembly import assemble_stiffness
    from fea.solvers.cpu import rigid_body_modes

    K = sp.block_diag([held.constraints.reduce_matrix(assemble_stiffness(held.mesh, {1: lc.steel()})),
                       assemble_stiffness(loose, {1: lc.steel()})], format="csr")
    modes = rigid_body_modes(np.vstack([held.mesh.nodes, loose.nodes]))
    rows = np.concatenate([held.constraints.free_dofs, 3 * held.mesh.n_nodes + np.arange(3 * loose.n_nodes)])
    assert rigid_energy(sp.csr_array(K), modes[rows]) < low_memory.HELD_LIMIT


# ------------------------------------------------------------------------------------------ when it stays closed


@pytest.mark.parametrize("why", [*low_memory.REASONS, "this caller has its own way"])
def test_a_caller_can_say_that_it_is_not_for_him(cube, small, why, no_iterative_solver):
    e = refused(cube[0], limits(cube[0], 0.5), device="cpu", low_memory=why)
    assert e.code == "no_solver_fits" and e.details["low_memory"] == {"taken": False, "reason": low_memory.REASONS.get(why, why)}
    assert low_memory.REASONS.get(why, why) in e.message


def test_the_option_off_closes_it(cube, small, no_iterative_solver):
    e = refused(cube[0], {**limits(cube[0], 4.5), "low_memory_route": "off"}, device="cpu")
    assert e.code == "no_solver_fits" and "low_memory_route" in e.message


@pytest.mark.parametrize("flags", [{"positive_definite": False}, {"symmetric": False}, {"symmetric": False, "positive_definite": False}])
def test_only_for_matrices_that_were_said_to_be_positive_definite(cube, small, flags, no_iterative_solver):
    e = refused(cube[0], limits(cube[0], 0.5), **flags)
    assert e.code == "no_solver_fits" and "positive definite" in e.details["low_memory"]["reason"]


def test_without_low_memory_the_end_is_that_of_today(cube, small, no_iterative_solver):
    e = refused(cube[0], limits(cube[0], 0.5), low_memory=None, device="cpu")
    assert e.code == "superlu_refused" and "low_memory" not in e.details
    assert all(a["needed_bytes"] > a["available_bytes"] for a in e.details["attempts"][:2])  # the numbers are there all the same


def test_a_model_that_a_solver_called_singular_stays_an_error(small, monkeypatch, no_iterative_solver):
    """CHOLMOD does not fit, another solver does and finds the free motion: no iterative solver may cover that up."""
    model = lc.sliding()
    monkeypatch.setattr(api, "AUTO_ORDER", ("cholmod", "failing", "superlu"))
    monkeypatch.setitem(SOLVER_FACTORIES, "failing", f"{__name__}:SaysSingular")
    e = refused(model, limits(model, 0.5), device="cpu")
    assert e.code == "no_solver_fits" and "failing failed for another reason than memory" in e.message and "singular" in e.message


class SaysSingular:
    name = "failing"
    code = "matrix_singular"

    def factorize(self, A, **flags):
        raise SolverError("the matrix is singular", code=self.code)


class NotInstalled:
    name = "missing"

    def __init__(self):
        raise ToolMissingError("not installed")


def test_the_hint_names_the_supports_when_a_solver_found_the_model_free(small, monkeypatch):
    """More memory does not help a model that is not held: that advice comes after the one about the supports."""
    model = lc.sliding()
    monkeypatch.setattr(api, "AUTO_ORDER", ("cholmod", "failing", "superlu"))
    monkeypatch.setitem(SOLVER_FACTORIES, "failing", f"{__name__}:SaysSingular")
    for code in ("matrix_singular", "not_positive_definite", "factorization_breakdown"):
        monkeypatch.setattr(SaysSingular, "code", code)
        e = refused(model, limits(model, 0.5), device="cpu")
        assert e.code == "no_solver_fits" and e.hint.startswith("check the supports of every body, and the contacts between them;") and "mesh" in e.hint
    monkeypatch.setattr(SaysSingular, "code", "worker_crashed")
    assert refused(model, limits(model, 0.5), device="cpu").hint.startswith("use a coarser mesh")


def test_a_named_solver_without_fallback_is_the_only_one(cube, small, no_iterative_solver):
    """fallback=False means that no other solver answers, an iterative one no less than a direct one."""
    model, _ = cube
    e = refused(model, limits(model, 4.5), backend="cholmod", fallback=False)
    assert e.code == "no_solver_fits" and "fallback=False" in e.message and "fallback=True" in e.hint
    assert [a["backend"] for a in e.details["attempts"]] == ["cholmod"] and e.details["low_memory"]["taken"] is False


def test_with_fallback_a_named_solver_opens_it(cube, small):
    model, want = cube
    r = solve(model, limits(model, 4.5), backend="cholmod", fallback=True, device="cpu")
    assert r.backend == "pcg_amg" and r.fallback_from == "cholmod" and error(r.x, want) <= 1e-8


def test_no_host_memory_for_the_check_ends_by_name(cube, small, monkeypatch, no_iterative_solver):
    """The host is short already when the route opens: the attempts are not lost behind a bare MemoryError."""
    model, _ = cube

    def nothing_left(*a):
        raise MemoryError("Unable to allocate 7.25 GiB")

    broken = LowMemory(near_nullspace=nothing_left, coarse_space=model.coarse)
    for low in (broken, model.low_memory):
        if low is not broken:
            monkeypatch.setattr(low_memory, "rigid_energy", nothing_left)
        e = refused(model, limits(model, 4.5), device="cpu", low_memory=low)
        assert e.code == "no_solver_fits" and e.details["low_memory"] == {"taken": False, "reason": "no host memory for the check that the model is held"}
        assert [a["backend"] for a in e.details["attempts"]] == ["cholmod", "mumps", "superlu"]


@gpu
def test_no_host_memory_for_the_small_matrix_hands_over(cube, small, monkeypatch):
    """The product that makes it runs in host memory. pcg_amg makes its own check, so it still gets its turn."""
    from fea.solvers.gpu import two_level

    model, want = cube

    def nothing_left(A, P):
        raise MemoryError

    monkeypatch.setattr(two_level, "coarse_matrix", nothing_left)
    r = solve(model, limits(model, 4.5))
    assert r.backend == "pcg_amg" and error(r.x, want) <= 1e-8
    assert next(a for a in r.stats["attempts"] if a["backend"] == "pcg_two_level")["code"] == "out_of_memory"


@gpu
def test_a_small_factor_that_does_not_fit_is_told_with_the_need_of_everything(cube, small):
    """The number beside the limit of the study is what the whole solver needs, not what its small factorisation needs."""
    model, _ = cube
    asked = {**limits(model, 0.5, card=2.1), "cudss_deterministic": True}  # room for the matrix twice, and not for a deterministic small factor
    e = refused(model, asked)
    card = next(a for a in e.details["attempts"] if a["backend"] == "pcg_two_level")
    one = 12 * model.K.nnz + 4 * (model.n + 1)
    assert card["code"] == "gpu_out_of_memory" and card["available_bytes"] == pytest.approx(2.1 * one, rel=1e-6)
    assert card["needed_bytes"] > card["available_bytes"] and "small factorisation" in card["reason"] and "hybrid" not in card["reason"]


def test_a_solver_that_is_not_there_does_not_close_it(cube, small, monkeypatch):
    monkeypatch.setitem(SOLVER_FACTORIES, "missing", f"{__name__}:NotInstalled")
    monkeypatch.setattr(api, "AUTO_ORDER", ("cholmod", "missing", "superlu"))
    assert solve(cube[0], limits(cube[0], 4.5), device="cpu").backend == "pcg_amg"
    monkeypatch.setattr(api, "AUTO_ORDER", ("missing", "superlu"))  # nothing was short of memory: as today
    assert refused(cube[0], limits(cube[0], 4.5), device="cpu").code == "superlu_refused"


def test_without_rigid_body_modes_it_is_not_possible(cube, small, no_iterative_solver):
    model, _ = cube
    e = refused(model, limits(model, 4.5), low_memory=LowMemory(coarse_space=model.coarse))
    assert e.code == "no_solver_fits" and "no rigid-body modes" in e.message
    broken = LowMemory(near_nullspace=lambda: np.ones((3, 6)), coarse_space=model.coarse)
    e = refused(model, limits(model, 4.5), low_memory=broken)
    assert e.code == "no_solver_fits" and "check that the model is held failed" in e.message
    with pytest.raises(ZeroDivisionError):  # an error of the caller's own code is not turned into one about memory
        solve(model, limits(model, 4.5), low_memory=LowMemory(near_nullspace=lambda: 1 / 0, coarse_space=model.coarse))


@gpu
def test_without_a_coarse_space_the_host_solver_answers(cube, small):
    model, want = cube
    for coarse in (None, lambda: 1 / 0):
        r = solve(model, limits(model, 4.5), low_memory=LowMemory(near_nullspace=lambda: model.modes, coarse_space=coarse))
        assert r.backend == "pcg_amg" and error(r.x, want) <= 1e-8
        assert next(a for a in r.stats["attempts"] if a["backend"] == "pcg_two_level")["outcome"] == "unavailable"


def test_a_wrong_argument_is_refused(cube):
    with pytest.raises(InputError):
        api.factorize(cube[0].K, low_memory=42)


# ----------------------------------------------------------------------- the stand-ins: the record is the same


def record(r) -> list[tuple]:
    return [(a["backend"], a["outcome"], a.get("code")) for a in r.stats["attempts"]]


@gpu
def test_little_free_memory_reads_as_a_limit_does(cube, small, monkeypatch):
    """The answers to "how much is free" replaced by small numbers."""
    import cupy as cp

    model, want = cube
    one = 12 * model.K.nnz + 4 * (model.n + 1)
    by_limit = solve(model, limits(model, 4.5))

    class SmallCard(cp.cuda.Device):
        @property
        def mem_info(self):
            return int(4.5 * one / 0.95), 48 * GIB

    monkeypatch.setattr(cp.cuda, "Device", SmallCard)
    host = {HOST: limits(model, 4.5)[HOST]}
    r = solve(model, host)
    assert r.backend == "pcg_two_level" and error(r.x, want) <= 1e-8 and record(r) == record(by_limit)
    assert r.stats["low_memory"]["because"][0]["available_bytes"] == pytest.approx(4.5 * one, rel=1e-3)

    monkeypatch.setattr(low_memory.psutil, "virtual_memory", lambda: SimpleNamespace(available=2 * one))
    e = refused(model, host, device="cpu")
    last = e.details["attempts"][-1]
    assert e.code == "no_solver_fits" and last["backend"] == "pcg_amg" and last["available_bytes"] == int(0.9 * 2 * one)


@gpu
def test_cupy_cannot_allocate(cube, small):
    """An allocator that raises CuPy's own error: both card solvers did not fit, without numbers, and the host answers."""
    import cupy as cp

    model, want = cube

    def nothing_left(size):
        raise cp.cuda.memory.OutOfMemoryError(size, 0)

    with cp.cuda.using_allocator(nothing_left):
        r = solve(model, {HOST: limits(model, 4.5)[HOST]})
    assert r.backend == "pcg_amg" and error(r.x, want) <= 1e-8
    assert {a["backend"]: a["code"] for a in r.stats["attempts"] if a["backend"] in ("cudss", "pcg_two_level")} == {
        "cudss": "gpu_out_of_memory", "pcg_two_level": "gpu_out_of_memory"}
    assert "cudss did not fit in card memory" in r.notes[-1]


@gpu
def test_cudss_reports_that_an_allocation_failed(cube, small, monkeypatch):
    from fea.solvers.gpu._cudss import CudssHandle, _raise_cudss

    model, want = cube
    real = CudssHandle.factorize

    def fails_when_large(self):
        if self.n == model.n:
            _raise_cudss(RuntimeError("ALLOC_FAILED (5)"), "factorization", {"n": self.n})
        return real(self)

    monkeypatch.setattr(CudssHandle, "factorize", fails_when_large)
    r = solve(model, {HOST: limits(model, 4.5)[HOST]})
    assert r.backend == "pcg_two_level" and error(r.x, want) <= 1e-8
    assert r.stats["low_memory"]["because"][0] == {"backend": "cudss", "code": "gpu_out_of_memory"}


@gpu
def test_a_shortage_while_solving_opens_the_route_too(cube, small, monkeypatch):
    """The float32 factor stalls in the solve and its float64 replacement does not fit: cuDSS then holds no factor."""
    from fea.solvers.gpu import GpuFactorization

    def stalls(self, b, **kw):
        raise SolverError("the factorisation needs about 9.0 GiB", code="gpu_out_of_memory", details={
            "needed_bytes": 9 * GIB, "available_bytes": GIB, "escalated_from": "fp32", "escalation_reason": "pcg stalled"})

    monkeypatch.setattr(GpuFactorization, "solve_refined", stalls)
    model, want = cube
    r = solve(model, {HOST: limits(model, 4.5)[HOST]})
    assert r.backend == "pcg_two_level" and error(r.x, want) <= 1e-8
    assert r.stats["low_memory"]["because"][0] == {"backend": "cudss", "code": "gpu_out_of_memory", "needed_bytes": 9 * GIB,
                                                   "available_bytes": GIB, "escalated_from": "fp32", "escalation_reason": "pcg stalled"}


@gpu
def test_a_matrix_on_the_card(cube, small):
    import cupyx.scipy.sparse as csp

    model, want = cube
    A = csp.csr_matrix(sp.csr_matrix(model.K))
    r = api.solve_linear(A, model.f, threads=8, low_memory=model.low_memory, solver_options=limits(model, 4.5))
    assert r.backend == "pcg_two_level" and error(r.x, want) <= 1e-8 and r.stats["measured_on"].startswith("cuda")


@gpu
def test_a_shortage_after_a_breakdown_in_single_precision_says_both(small, monkeypatch):
    """A plate so thin that the float32 factor breaks down, and a limit that the float64 one does not meet."""
    from fea.solvers.gpu import CudssSolver

    model = lc.plate(60, 2000.0)
    with CudssSolver(threads=8, memory_limit_bytes=1) as s, pytest.raises(SolverError) as err:
        s.factorize(model.K)
    limit = 1.02 * err.value.details["needed_bytes"]  # room for the float32 factor and not for the float64 one
    # The route opens, since the plate is held. It is too thin for 50 iterations (and for 5,000), which is said by name.
    wanted = api.FactoredSystem._wanted_for
    monkeypatch.setattr(api.FactoredSystem, "_wanted_for",
                        lambda self, name: {**wanted(self, name), **({"maxiter": 50} if name == "pcg_two_level" else {})})
    e = refused(model, {CARD: limit / GIB, HOST: 1e-3}, ConvergenceError)
    short = e.details["low_memory"]["because"][0]
    assert e.code == "low_memory_not_converged" and short["backend"] == "cudss" and short["code"] == "gpu_out_of_memory"
    assert short["escalated_from"] == "fp32" and "broke down" in short["escalation_reason"]
    assert e.details["low_memory"]["rigid_energy"] >= low_memory.HELD_LIMIT
    e = refused(model, {CARD: limit / GIB, HOST: 1e-3}, low_memory="off")
    assert "after the float32 one had failed" in e.message and "'mixed'" not in e.hint


# --------------------------------------------------------------------- the front door without it, and refactorize


@gpu
def test_the_arguments_of_the_solvers_are_those_of_before(cube, monkeypatch):
    """Recorded before the route and the options existed: what the constructors get and the keys of the worker pool."""
    model, _ = cube
    seen = {}
    get = api.get_solver
    monkeypatch.setattr(api, "get_solver", lambda name, **o: seen.update({name: o}) or get(name, **o))
    for kw in ({}, {"low_memory": model.low_memory}, {"solver_options": {}}, {"solver_options": {"cudss_deterministic": False, CARD: None}}):
        seen.clear()
        api.solve_linear(model.K, model.f, threads=4, **kw)
        assert seen == {"cudss": {"device": seen["cudss"]["device"], "precision": "mixed", "threads": 4, "tol": 1e-10}}
        seen.clear()
        api.close_pooled_solvers()
        api.solve_linear(model.K, model.f, device="cpu", threads=4, **kw)
        assert seen == {"cholmod": {"threads": 4}}
        assert api.WORKER_POOL._idle["cholmod"][0][1] == (("threads", 4),)
        seen.clear()
        api.solve_linear(model.K, model.f, backend="pcg_amg", near_nullspace=model.modes, threads=4, **kw)
        assert np.array_equal(seen["pcg_amg"].pop("near_nullspace"), model.modes)
        assert seen == {"pcg_amg": {"backward_tol": 1e-14, "strict": False, "threads": 4, "tol": 1e-10}}


@gpu
def test_new_values_go_to_the_same_iterative_solver(cube, small, monkeypatch):
    model, want = cube
    asked = []
    with api.factorize(model.K, threads=8, low_memory=model.low_memory, solver_options=limits(model, 4.5)) as system:
        assert error(system.solve(model.f).x, want) <= 1e-8
        make = api._construct
        monkeypatch.setattr(api, "_construct", lambda name, wanted: asked.append(name) or make(name, wanted))
        system.refactorize(sp.csr_array((2.0 * model.K.data, model.K.indices, model.K.indptr), shape=model.K.shape))
        assert asked == ["pcg_two_level"] and system.last_refactorize["backend"] == "pcg_two_level"
        r = system.solve(model.f)
        assert error(2.0 * r.x, want) <= 1e-8 and r.stats["low_memory"]["taken"] and r.stats["refactorize"]["count"] == 1
        assert len(r.stats["low_memory"]["because"]) == 3
        # values of a matrix that holds nothing: ended by name, and no direct solver is asked again
        graph = model.K.copy()
        graph.data[:] = -1.0
        graph.setdiag(0.0)
        graph.setdiag(-graph.sum(axis=1) + 0.0)
        loose = sp.csr_array((graph.data, model.K.indices, model.K.indptr), shape=model.K.shape)
        asked.clear()
        system._route.modes = np.ones((model.n, 1))  # the motion that this graph leaves free
        with pytest.raises(SolverError) as err:
            system.refactorize(loose)
        assert err.value.code == "low_memory_not_held" and not asked
        with pytest.raises(SolverError):
            system.solve(model.f)


@gpu
def test_the_solver_appears_in_the_availability_table():
    assert api.available_backends()["pcg_two_level"] == "ok"
