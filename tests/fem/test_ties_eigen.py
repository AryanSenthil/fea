"""Modal and buckling analysis across a tie: rigid-body modes, reduced mass and geometric stiffness, closed forms.

Every solve goes through ``tie_eigen_cases``, which makes the calls of the product's modal and buckling runners. What the
answers are compared with: the same part as one mesh, a dense solve on a null space of the tie rows, beam theory.

Measured (2026-12-25), next to the limits below:
- energy share of the rigid-body modes of a free tied pair: at most 6e-17 (limit of the eigen solver: 1e-13);
- matching meshes tied against one mesh: 2e-14 on elastic eigenvalues of blocks, 1.8e-10 on load factors of a column;
- tied column against beam theory, L/h = 20: see ``COLUMNS``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
import tie_cases as tc
import tie_eigen_cases as ec
import tie_oracle as oracle
from scipy.optimize import brentq

import fea.fem.constraints
from fea.core.errors import NotSupportedError
from fea.core.geometry import EdgesBetween
from fea.core.study import EdgeDisplacement, Fixed, Frictionless
from fea.fem import ties
from fea.fem.constraints import Constraints, build_constraints
from fea.fem.mpc import TiedConstraints, compose
from fea.solvers.eigen import RESIDUAL_LIMIT, RIGID_ENERGY_TOL
from fea.studies import inhouse_structural

E, RHO = tc.STEEL.youngs_modulus, tc.STEEL.density
#: Tolerance of the eigen solves that are compared with another solve to 1e-8 or better.
TIGHT = 1e-12
N_MODES = 12  # six rigid-body modes and six elastic ones
RIGID_MARGIN = 0.01 * RIGID_ENERGY_TOL  # a rigid-body mode has to stay this far from the limit of the eigen solver
#: Uneven gap of the wedge, m: 1.4 % of the element edge of the finer side of ``tc.two_blocks``.
FAR = 1e-4
CONES = [tc.bonded((tc.CONE_A,), (tc.CONE_B,))]
MESHES = {"2:3": ((2, 2, 1), (3, 3, 1)), "3:5": ((3, 3, 1), (5, 5, 1))}
TURN = tc.rotation((1.0, 2.0, 3.0), 0.7)

# The column of tests 5 and 6: length 1 m, square section 0.05 m, so L/h = 20.
THICKNESS, HALF = 0.05, 0.5
LENGTH, AREA, INERTIA = 2.0 * HALF, THICKNESS**2, THICKNESS**4 / 12.0
#: Divisions (x, y, z) of the clamped half and of the free half.
COLUMNS = {
    # the two halves of the plan. Measured: frequency +0.71 %, load +0.82 %
    "3:2": ((3, 3, 6), (2, 2, 4)),
    # elements half as long. Measured: +0.48 % and +0.48 %
    "2:3 fine": ((2, 2, 8), (3, 3, 12)),
    # Measured: +0.27 % and +0.28 %
    "3:2 fine": ((3, 3, 12), (2, 2, 8)),
}
#: The halves of the plan with the coarse one clamped: +1.18 % and +1.22 %, above 1 % because of the coarse half itself
#: (one mesh of its divisions gives +1.21 % and +1.34 %).
COARSE_CLAMPED = ((2, 2, 4), (3, 3, 6))
BEAM_RTOL = 0.01


def gapped_blocks(ratio: str, dependent: str, share: float):
    """``tc.two_blocks`` with a uniform gap of ``share`` of the element edge of the dependent side."""
    lower, upper = MESHES[ratio]
    plan = tc.build_tie(tc.two_blocks(lower=lower, upper=upper), tie_dependent=dependent)[0]
    return tc.two_blocks(lower=lower, upper=upper, gap=share * plan.edge)


def assert_rigid(solved, count: int) -> None:
    """The eigen solver flags ``count`` rigid-body modes, the constraints count as many, and neither is a close call."""
    assert solved.found == int(solved.constraints.rigid_body_modes) == count
    assert solved.gate == {"eigen_residual": "pass", "rigid_body_modes": "pass"} and solved.result.converged
    assert np.all(solved.result.frequencies[:count] == 0.0) and np.all(solved.result.frequencies[count:] > 0.0)
    assert np.all(solved.energy[:count] <= RIGID_MARGIN)
    assert np.all(solved.energy[count:] >= RIGID_ENERGY_TOL / 0.01)


def elastic(solved, count: int = 6) -> np.ndarray:
    return solved.result.eigenvalues[solved.found :][:count]


# -------------------------------------------------------------------------- 1. rigid-body modes of a free pair
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("share", [0.0, 0.025])
@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("ratio", list(MESHES))
def test_a_free_tied_pair_has_six_rigid_body_modes(ratio, dependent, share, turned):
    mesh = gapped_blocks(ratio, dependent, share)
    if turned:
        mesh = tc.moved(mesh, TURN, (1.0, 0.3, -0.2))
    solved = ec.solve_modal(mesh, ec.modal_study(N_MODES, extra={"tie_dependent": dependent}))
    assert type(solved.constraints) is TiedConstraints and solved.constraints.reports[0].method == "mortar"
    assert solved.constraints.reports[0].max_shift == pytest.approx(share * solved.constraints.reports[0].edge, abs=1e-12)
    assert_rigid(solved, 6)
    # the same count as one mesh of the part
    merged = tc.welded(tc.two_blocks(upper=(2, 2, 1)))
    one = ec.solve_modal(merged, ec.modal_study(N_MODES, contacts=[]))
    assert type(one.constraints) is Constraints
    assert_rigid(one, 6)


@pytest.mark.parametrize("name, mesh, contacts, extra", [
    ("collocation, one side sticks out", lambda: tc.two_blocks(shift=(0.01, 0.0)), None, {"tie_method": "collocation"}),
    ("part of the face", tc.small_on_big, None, None),
    ("a gap that hardly varies", lambda: tc.wedge(0.9e-6 * 0.00716), None, None),
    ("100 m from the origin", lambda: tc.moved(tc.two_blocks(), TURN, (100.0, 100.0, 100.0)), None, None),
    ("curved rims", lambda: tc.round_pads(8, 12, curved=True), CONES, None),
    ("curved boss", lambda: tc.round_boss(12, curved=True), CONES, None),
    ("slender", lambda: ec.tied_column(0.01, 0.1, (2, 2, 8), (3, 3, 12)), None, None),
])
def test_the_two_counts_agree_on_joints_that_are_harder(name, mesh, contacts, extra):
    assert_rigid(ec.solve_modal(mesh(), ec.modal_study(N_MODES, contacts=contacts, extra=extra)), 6)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("name, count", [("slides on its base", 3), ("hinged on an edge", 1), ("held by its upper block", 0)])
def test_the_two_counts_agree_when_supports_take_some_motions(name, count, turned):
    hinge = EdgeDisplacement(edges=EdgesBetween(faces_a=tc.faces(5), faces_b=tc.faces(1)), ux=0.0, uy=0.0, uz=0.0)
    support = {3: Frictionless(faces=tc.faces(5)), 1: hinge, 0: Fixed(faces=tc.faces(12))}[count]
    mesh = tc.two_blocks(gap=FAR)
    if turned:
        mesh = tc.moved(mesh, TURN)
    assert_rigid(ec.solve_modal(mesh, ec.modal_study(N_MODES, supports=[support])), count)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_the_counts_agree_with_a_factorization_on_the_card(precision):
    """``mixed`` is what a study gets by default: its eigen solves then use the card's emulated float64.

    With that factor the residual of the rigid-body modes comes out at about 1e-8, the limit of the eigen solver's
    ``converged``, on one mesh as well as on a tied pair (4e-10 to 1.3e-8 and 5e-9 to 4.4e-8 measured), so the flag is
    asserted with native float64 only. The elastic modes and the energies have to be right with both.
    """
    study = ec.modal_study(N_MODES)
    study.solver.linear_solver, study.solver.precision = "cudss", precision
    solved = ec.solve_modal(tc.two_blocks(lower=(8, 8, 4), upper=(12, 12, 6), gap=4e-5), study)
    assert solved.result.backend == "cudss"
    assert solved.found == solved.constraints.rigid_body_modes == 6 and solved.gate["rigid_body_modes"] == "pass"
    assert np.all(solved.energy[:6] <= RIGID_MARGIN) and np.all(solved.result.residuals[6:] <= RESIDUAL_LIMIT)
    if precision == "double":
        assert_rigid(solved, 6)


def test_a_uniform_gap_changes_no_frequency():
    """The gap moves the upper block as a whole: the same elements, the same weights, the same modes."""
    closed, gapped = (ec.solve_modal(gapped_blocks("2:3", "b", share), ec.modal_study(N_MODES), tol=TIGHT) for share in (0.0, 0.025))
    assert np.abs(elastic(gapped) / elastic(closed) - 1.0).max() <= 1e-10


# --------------------------------------------------------------------------------------------- 2. an uneven gap
def test_an_uneven_gap_is_refused_on_a_free_pair_and_noted_on_a_held_one():
    mesh = tc.wedge(FAR)
    with pytest.raises(NotSupportedError) as caught:
        ec.solve_modal(mesh, ec.modal_study(N_MODES))
    assert caught.value.code == "tie_shift_free_body" and caught.value.hint
    assert len(caught.value.details["free_motions"]) == 6

    held = ec.solve_modal(mesh, ec.modal_study(N_MODES, supports=[Fixed(faces=tc.faces(ec.BASE))]))
    assert any("varies" in note for note in held.constraints.summary()["tie_notes"])
    assert_rigid(held, 0)


def test_what_the_refusal_of_an_uneven_gap_prevents():
    """Tied all the same, the free wedge pair keeps four motions and two of its rotations get a frequency: 1e-6 of the
    first elastic eigenvalue, far above round-off. The count of the constraints sees the same four."""
    mesh, study = tc.wedge(FAR), ec.modal_study(N_MODES)
    tied = compose(build_constraints(mesh, study), tc.build_tie(mesh)[1], mesh=mesh)
    base = ec.solve_modal(mesh, ec.modal_study(N_MODES, supports=[Fixed(faces=tc.faces(ec.BASE))]))  # for its matrices
    result = ec.eigen.modal(tied.reduce_matrix(base.K), tied.reduce_matrix(base.M), N_MODES, solver="superlu", directions=None)
    assert np.count_nonzero(result.rigid) == tied.rigid_body_modes == 4
    assert np.all((result.eigenvalues[4:6] > 1e-7 * result.eigenvalues[6]) & (result.eigenvalues[4:6] < 1e-5 * result.eigenvalues[6]))


# --------------------------------------------------------------------------------------------- 3. reduced mass
@pytest.mark.parametrize("share", [0.0, 0.025])
@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("ratio", list(MESHES))
def test_the_reduced_mass_is_positive_definite_and_complete(ratio, dependent, share):
    mesh = gapped_blocks(ratio, dependent, share)
    solved = ec.solve_modal(mesh, ec.modal_study(N_MODES, extra={"tie_dependent": dependent}))
    np.linalg.cholesky(solved.M_ff.toarray())  # raises when it is not positive definite
    unit = np.zeros((mesh.n_dof, 3))
    for axis in range(3):
        unit[axis::3, axis] = 1.0
    seen = solved.constraints.near_nullspace(unit)
    assert np.abs(solved.constraints.expand(seen, homogeneous=True) - unit).max() <= 1e-13  # the map makes the translation
    mass = seen.T @ (solved.M_ff @ seen)
    assert np.abs(mass - RHO * ec.volume(mesh) * np.eye(3)).max() <= 1e-12 * RHO * ec.volume(mesh)


# ------------------------------------------------------------------------ 4. against one mesh, and a dense solve
@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("divisions", [(2, 2, 1), (3, 3, 2)])
def test_matching_meshes_tied_vibrate_as_one_mesh(divisions, held):
    mesh = tc.two_blocks(lower=divisions, upper=divisions)
    supports = [Fixed(faces=tc.faces(ec.BASE))] if held else []
    tied = ec.solve_modal(mesh, ec.modal_study(N_MODES + 2, supports=supports), tol=TIGHT)
    one = ec.solve_modal(tc.welded(mesh), ec.modal_study(N_MODES + 2, supports=supports, contacts=[]), tol=TIGHT)
    assert type(tied.constraints) is TiedConstraints and type(one.constraints) is Constraints
    for solved in (tied, one):
        assert_rigid(solved, 0 if held else 6)
    assert np.abs(elastic(tied) / elastic(one) - 1.0).max() <= 1e-8


@pytest.mark.parametrize("dependent", ["a", "b"])
def test_modes_of_meshes_that_do_not_match_against_a_dense_solve(dependent):
    """The oracle takes the tie rows ``u_dep - W u = 0`` with mortar weights of its own (``tie_oracle``) and nothing of the
    composed map: an orthonormal null space of the rows, and every eigenvalue of the full matrices on it. Weights by
    collocation move the elastic eigenvalues by more than 1e-4, so this test also says which weights were used."""
    mesh = gapped_blocks("2:3", dependent, 0.025)
    solved = ec.solve_modal(mesh, ec.modal_study(N_MODES + 2, extra={"tie_dependent": dependent}), tol=TIGHT)
    sides = [tc.side_tris(mesh, [face]) for face in (tc.LOWER_TOP, tc.UPPER_BOTTOM)]
    dep, ind = sides if dependent == "a" else sides[::-1]
    nodes, weights, _, _ = oracle.mortar_weights(mesh.nodes, dep, ind)

    def reduced_eigenvalues(nodes, weights):
        rows = np.kron(np.eye(mesh.n_nodes)[nodes] - weights, np.eye(3))
        basis = sla.null_space(rows)
        return rows, basis, sla.eigh(basis.T @ (solved.K @ basis), basis.T @ (solved.M @ basis), eigvals_only=True)

    rows, basis, values = reduced_eigenvalues(nodes, weights)
    assert basis.shape[1] == solved.constraints.n_free
    assert np.abs(values[:6]).max() <= 1e-10 * values[6]
    assert np.abs(elastic(solved, 8) / values[6:14] - 1.0).max() <= 1e-10
    other = tc.build_tie(mesh, tie_dependent=dependent, tie_method="collocation")[1]
    assert np.abs(reduced_eigenvalues(other.dependent, other.weights.toarray())[2][6:14] / values[6:14] - 1.0).max() > 1e-4
    # the mode shapes meet the tie, and they are orthonormal in the mass of the whole pair
    shapes = solved.shapes
    assert np.abs(rows @ shapes).max() <= 1e-12 * np.abs(shapes).max()
    assert np.abs(shapes.T @ (solved.M @ shapes) - np.eye(shapes.shape[1])).max() <= 1e-9


# ------------------------------------------------------------------------------------------ 5. the tied cantilever
def euler_bernoulli_frequency() -> float:
    """First bending frequency of a clamped-free beam, Hz: ``f = x^2 / (2 pi) sqrt(E I / (rho A L^4))`` with ``x = 1.8751``
    the first root of ``cos x cosh x = -1`` (Timoshenko, Vibration Problems in Engineering, lateral vibration of bars)."""
    root = brentq(lambda x: np.cos(x) * np.cosh(x) + 1.0, 1.5, 2.5, xtol=1e-14)
    return root**2 / (2.0 * np.pi) * np.sqrt(E * INERTIA / (RHO * AREA * LENGTH**4))


@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("name", list(COLUMNS))
def test_first_bending_frequency_of_a_tied_cantilever(name, dependent, record_property):
    mesh = ec.tied_column(THICKNESS, HALF, *COLUMNS[name])
    solved = ec.solve_modal(mesh, ec.column_study("modal", n_modes=4, extra={"tie_dependent": dependent}))
    assert_rigid(solved, 0)
    error = solved.result.frequencies[:2] / euler_bernoulli_frequency() - 1.0
    record_property("error_vs_euler_bernoulli", error.tolist())
    assert np.abs(error).max() <= BEAM_RTOL  # a square section bends alike in both planes
    for k in range(2):  # bending: the free end moves sideways
        tip = solved.shapes[:, k].reshape(-1, 3)[mesh.face_nodes(ec.TOP)].mean(axis=0)
        assert abs(tip[2]) <= 0.01 * np.linalg.norm(tip)


def test_a_coarse_clamped_half_costs_what_it_costs_in_one_mesh():
    """With the coarse half clamped the beam value is missed by a little more than 1 %. That is the mesh and not the tie:
    the tied pair lies between one mesh of the coarse divisions and one of the fine ones."""
    coarse, fine = COARSE_CLAMPED
    contacts = {"tied": None, "coarse": [], "fine": []}
    meshes = {"tied": ec.tied_column(THICKNESS, HALF, coarse, fine), "coarse": tc.welded(ec.tied_column(THICKNESS, HALF, coarse, coarse)),
              "fine": tc.welded(ec.tied_column(THICKNESS, HALF, fine, fine))}
    first = {k: ec.solve_modal(m, ec.column_study("modal", contacts=contacts[k])).result.eigenvalues[0] for k, m in meshes.items()}
    assert first["fine"] < first["tied"] < first["coarse"]
    load = {k: ec.solve_buckling(m, ec.column_study("buckling", contacts=contacts[k])).result.eigenvalues[0] for k, m in meshes.items()}
    assert load["fine"] < load["tied"] < load["coarse"]


# --------------------------------------------------------------------------------- 6. and 7. the tied Euler column
def euler_load() -> float:
    """Buckling load of a column fixed at the base and free at the top, N: ``pi^2 E I / (4 L^2)`` (Timoshenko and Gere,
    Theory of Elastic Stability, the fundamental case of a prismatic bar)."""
    return np.pi**2 * E * INERTIA / (4.0 * LENGTH**2)


def assert_one_factorization(solved) -> None:
    """The record of the study's solver holds the static factorization and no other, and the eigen solve used it."""
    assert len(solved.records) == 1 and not solved.records[0].get("refactorizations")
    assert solved.static_solves == 1 and solved.result.factor_solves > 1
    assert solved.records[0]["n_solves"] == solved.static_solves + solved.result.factor_solves


@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("name", list(COLUMNS))
def test_buckling_load_of_a_tied_column(name, dependent, record_property):
    pressure = 1e6
    mesh = ec.tied_column(THICKNESS, HALF, *COLUMNS[name])
    study = ec.column_study("buckling", pressure=pressure, extra={"tie_dependent": dependent})
    solved = ec.solve_buckling(mesh, study)
    error = solved.result.eigenvalues[:2] * pressure * AREA / euler_load() - 1.0
    record_property("error_vs_euler", error.tolist())
    assert np.abs(error).max() <= BEAM_RTOL
    assert solved.gate == {"eigen_residual": "pass"} and solved.result.converged
    assert_one_factorization(solved)

    # 7. the geometric stiffness: the product T^T K_g T itself, before reduce_matrix takes its symmetric part
    raw = solved.constraints.reduce_matrix(solved.K_g, symmetric=False)
    assert abs(raw - raw.T).max() <= 1e-14 * abs(raw).max()
    assert abs(solved.Kg_ff - solved.Kg_ff.T).max() == 0.0
    assert abs(solved.Kg_ff - raw).max() <= 1e-14 * abs(raw).max()
    # and what it stands for: the work of the pre-stress in a motion that the tie lets through
    q = np.random.default_rng(4).standard_normal(solved.constraints.n_free)
    u = solved.constraints.expand(q, homogeneous=True)
    assert q @ (solved.Kg_ff @ q) == pytest.approx(u @ (solved.K_g @ u), rel=1e-12)


@pytest.mark.parametrize("divisions", [(2, 2, 4), (3, 3, 6)])
def test_a_tied_column_of_matching_halves_buckles_as_one_mesh(divisions):
    mesh = ec.tied_column(THICKNESS, HALF, divisions, divisions)
    tied = ec.solve_buckling(mesh, ec.column_study("buckling"), tol=TIGHT)
    one = ec.solve_buckling(tc.welded(mesh), ec.column_study("buckling", contacts=[]), tol=TIGHT)
    assert type(tied.constraints) is TiedConstraints and type(one.constraints) is Constraints
    assert np.abs(tied.result.eigenvalues / one.result.eigenvalues - 1.0).max() <= 1e-8
    for solved in (tied, one):
        assert_one_factorization(solved)


# ------------------------------------------------------------------------------------- the product's own runners
def test_the_modal_and_buckling_runners_pass_their_checks_on_a_tied_map(monkeypatch):
    """``run_modal`` and ``run_buckling`` as they are, given the tied constraints where they ask for constraints.

    This leans on the runners importing ``build_constraints`` inside the function that uses it. If that import moves, the
    patch below no longer takes effect. It goes away once the runners call ``build_tied_constraints`` themselves.
    """
    monkeypatch.setattr(fea.fem.constraints, "build_constraints", ties.build_tied_constraints)
    mesh, study = gapped_blocks("2:3", "b", 0.025), ec.modal_study(N_MODES)
    out = inhouse_structural.run_modal(ec.make_run(mesh, study))
    assert {c.name: c.status for c in out.checks} == {
        "rigid_body_restraint": "info", "solver_residual": "pass", "eigen_residual": "pass", "rigid_body_modes": "pass"}
    assert out.summary["n_rigid_modes"] == out.summary["rigid_body_motions_free"] == 6
    assert out.summary["total_mass"] == pytest.approx(RHO * ec.volume(mesh), rel=1e-12)
    assert np.array(out.summary["frequencies"]) == pytest.approx(ec.solve_modal(mesh, study).result.frequencies, rel=1e-12)

    mesh, study = ec.tied_column(THICKNESS, HALF, *COLUMNS["3:2"]), ec.column_study("buckling")
    out = inhouse_structural.run_buckling(ec.make_run(mesh, study))
    assert {c.name: c.status for c in out.checks} == {
        "rigid_body_restraint": "pass", "solver_residual": "pass", "equilibrium": "pass", "eigen_residual": "pass"}
    assert len(out.solver.records) == 1 and out.solver.records[0]["n_solves"] > 1
    assert out.summary["load_factors"] == pytest.approx(ec.solve_buckling(mesh, study).result.eigenvalues, rel=1e-12)
