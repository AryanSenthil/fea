"""The nonlinear solver across a tie between separate meshes: the reduction to the kept unknowns and the driver on it.

The oracles share no code with ``fea.nonlinear.reduction``: the composed map of ``fea.fem.mpc`` with SciPy products and
dense eigenvalues, the linear tied solve of the linear path (``tie_nl_cases.linear_tied_solve``), closed forms (uniform
stress, rigid motion, prescribed motion of the master face) and the same body meshed as one piece.
"""

from __future__ import annotations

import copy
import gc

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tie_nl_cases as tc
from nonlinear_helpers import assigned, face_dofs, rotation_matrix, traction_vector

from fea.core.errors import InputError, NotSupportedError
from fea.core.study import Displacement, Fixed, ForceLoad, Frictionless, NonlinearOptions, StudySpec
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_stiffness
from fea.fem.loads import assemble_loads
from fea.fem.mpc import TiedConstraints, compose
from fea.fem.ties import build_tied_constraints
from fea.nonlinear import NewtonControls, SessionSolve, solve_nonlinear, tangent_and_force
from fea.nonlinear import gpu_element as ge
from fea.nonlinear import reduction as reduction_module
from fea.nonlinear.arclength import ArcLength
from fea.nonlinear.driver import _Solver
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.frame import supports_from_constraints
from fea.nonlinear.kernels import ElementKernel, Evaluation
from fea.nonlinear.linsolve import gpu_usable
from fea.nonlinear.moment import FaceMoment
from fea.nonlinear.reduction import Reduction, TieReduction, make_reduction

faces = tc.faces

#: The reduced tangent against SciPy's ``T.T @ K @ T``, relative to the largest entry of K (the plan's gate; measured 6e-16).
REDUCTION_TOL = 1.0e-12
#: A nonlinear run with a linear material against the linear tied solve, displacement and reactions (measured 2e-14).
LINEAR_TOL = 1.0e-8
#: Sum of the reactions against the load, relative to the load (measured 1e-15).
BALANCE_TOL = 1.0e-8
#: Stress at every integration point of a uniaxial state against its mean, relative to the applied traction (measured 3e-14),
#: and the equivalent plastic strain against its mean (measured 2e-16).
PATCH_TOL = 1.0e-8
#: Cauchy stress after a rigid rotation, relative to Young's modulus (measured 8e-14), and the distance of the upper
#: block from the rigid motion, relative to the side of the blocks (measured 2e-13).
RIGID_STRESS_TOL, RIGID_MOTION_TOL = 1.0e-8, 1.0e-9
#: Nodes that follow a master face with a prescribed motion against that motion, relative to it (measured 5e-16).
MOVED_TOL = 1.0e-12
#: Elements on the card against elements on the CPU, and a tie of matching meshes against one mesh, relative (measured 6e-15).
SAME_RUN_TOL = 1.0e-9
#: A rotation with no axis in common with the mesh: every support plane is oblique.
TURN = rotation_matrix((1.0, 2.0, 3.0), 0.7)
#: Arc length on a linear material against load control and against the linear tied solve, relative (the plan's gate;
#: measured 2e-16 and 1e-14).
ARC_LINEAR_TOL = 1.0e-8
#: The buckling load that an arc-length run finds for a column of two tied halves against Euler's closed form, relative
#: (the gate of the plan's third amendment; measured +0.15 % on the straight path and -0.19 % on the buckled one).
EULER_TOL = 0.01


# ------------------------------------------------------------------------------------------------ helpers
def _run(mesh, study, tied=None, *, model, controls=None, linear_solve=None, follower=None, thermal_strain=None):
    """A run of the driver on the tied constraints of a study: ``(result, tied constraints, load vector)``."""
    materials = tc.materials_of(study)
    tied = tc.tied_constraints(mesh, study) if tied is None else tied
    load = assemble_loads(mesh, study, materials)
    result = solve_nonlinear(mesh, materials, f_ext=load, constraints=tied, model=model, options=study.nonlinear,
                             controls=controls, linear_solve=linear_solve, follower=follower, thermal_strain=thermal_strain)
    return result, tied, load


def _solver(mesh, study, tied, model, *, linear_solve=None, follower=None, load=None, controls=None) -> _Solver:
    """The driver's solver object, for its single steps. The caller closes it."""
    return _Solver(mesh, tc.materials_of(study), np.zeros(mesh.n_dof) if load is None else load, None, None, model, study.nonlinear,
                   linear_solve, NewtonControls() if controls is None else controls, None, constraints=tied, follower=follower)


def _local(solver: _Solver, u: np.ndarray) -> np.ndarray:
    """A displacement in the axes the driver works in."""
    return u if solver.frame is None else solver.frame.to_local(u)


def _triple(tied, k) -> sp.csr_matrix:
    """``T.T @ K @ T`` with the composed map of ``fea.fem.mpc``, by SciPy."""
    t = sp.csr_array(tied.T)
    return sp.csr_matrix(t.T @ k @ t)


def _negative_eigenvalues(mesh, study, tied, u, model: str) -> int:
    """Negative eigenvalues of the dense reduced tangent at the displacement ``u``."""
    k, _ = tangent_and_force(mesh, tc.materials_of(study), np.asarray(u).reshape(-1), model=model)
    dense = _triple(tied, k).toarray()
    return int((np.linalg.eigvalsh(0.5 * (dense + dense.T)) < 0.0).sum())


def _sliding(turn=None, **options):
    """``two_blocks`` on three sliding planes, two of which cut the joint; turned in space when ``turn`` is given."""
    mesh = tc.two_blocks() if turn is None else tc.moved(tc.two_blocks(), turn)
    supports = [Frictionless(faces=faces(1, 7)), Frictionless(faces=faces(3, 9)), Frictionless(faces=faces(5))]
    return mesh, supports, options


def _column():
    """A column of two tied halves (1 cm square, 20 cm long) that can be pressed into a uniform state: the base and two
    sides of the lower half slide on planes, the upper half stands free on the joint. Returns the mesh, the supports and
    the Euler load of the upper half as a cantilever."""
    width, half = 0.01, 0.1
    mesh = tc.two_blocks(side=width, height=half, lower=(1, 1, 5), upper=(2, 2, 6))
    supports = [Frictionless(faces=faces(5)), Frictionless(faces=faces(1)), Frictionless(faces=faces(3))]
    return mesh, supports, np.pi**2 * tc.E * (width**4 / 12.0) / (4.0 * half**2)


# -------------------------------------------------------------------------------- the reduction by itself
def test_without_a_tie_the_reduction_hands_back_what_it_is_given():
    v = np.arange(5.0)
    plain = Reduction()
    assert plain.restrict(v) is v and plain.expand(v) is v
    assert plain.tied is False and plain.moved_masters is False and plain.held_shift(v, 0.5) is None and plain.summary() == {}

    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)])
    load = traction_vector(mesh, 2, (1e6, 0.0, 2e5))
    solver = _Solver(mesh, {1: tc.STEEL}, load, fixed, None, "linear_elastic", NonlinearOptions(), None, NewtonControls(), None)
    try:
        own = solver.reduction
        assert type(own) is Reduction and own.n_unknowns == solver.free.size == mesh.n_dof - fixed.size
        w, full = np.ones(solver.free.size), np.arange(float(mesh.n_dof))
        assert own.restrict(w) is w and own.expand(w) is w and own.held_shift(full, 1.0) is None
        assert np.array_equal(own.support_force(full), full[solver.fixed])
    finally:
        solver.close()
    result = solve_nonlinear(mesh, {1: tc.STEEL}, f_ext=load, fixed_dofs=fixed, model="linear_elastic")
    assert "tie" not in result.summary and result.summary["n_free"] == mesh.n_dof - fixed.size
    # a study without a contact: the tie builder hands back the plain map of the supports, and the run has no tie either
    study = StudySpec(name="block", type="nonlinear_static", materials=[assigned(tc.STEEL)],
                      supports=[Frictionless(faces=faces(1)), Fixed(faces=faces(5))],
                      loads=[ForceLoad(faces=faces(2), vector=(1e3, 0.0, 2e2))])
    constraints = build_tied_constraints(mesh, study)
    assert not isinstance(constraints, TiedConstraints)
    with_map = solve_nonlinear(mesh, {1: tc.STEEL}, f_ext=assemble_loads(mesh, study, {1: tc.STEEL}), model="linear_elastic",
                               constraints=constraints)
    assert "tie" not in with_map.summary and with_map.summary["n_free"] == constraints.n_free


@pytest.mark.parametrize("turned", [False, True], ids=["axis", "oblique"])
def test_the_tie_reduction_is_the_composed_map_in_the_axes_of_the_driver(turned):
    """``u = lam u0 + T q`` of ``fea.fem.mpc`` against ``u_free = Tc q + e`` with the held values, for supports that cut the
    joint and a master face that is moved."""
    mesh, supports, _ = _sliding(TURN if turned else None)
    study = tc.tie_study([*supports[:2], Fixed(faces=faces(5)), Displacement(faces=faces(tc.LOWER_TOP), uz=-1e-5)])
    tied = tc.tied_constraints(mesh, study)
    held = supports_from_constraints(tied, mesh.n_dof)
    assert (held.frame is not None) is turned
    free = np.setdiff1d(np.arange(mesh.n_dof), held.fixed)
    reduction = make_reduction(free, held.fixed, held)
    assert isinstance(reduction, TieReduction) and reduction.tied and reduction.moved_masters
    assert reduction.n_unknowns == tied.n_free and reduction.n_unknowns + reduction.n_dependent == free.size
    assert reduction.held_weights.nnz > 0  # dependent nodes follow held ones: the case the reaction rule is for

    rng = np.random.default_rng(3)
    q, lam = 1e-4 * rng.standard_normal(reduction.n_unknowns), 0.7
    u = np.zeros(mesh.n_dof)
    u[reduction.kept_dofs] = q
    u[held.fixed] = lam * held.values
    u[free] += reduction.held_shift(u, lam)
    in_space = u if held.frame is None else held.frame.to_global(u)
    want = lam * np.asarray(tied.u0) + tied.T @ q
    assert np.abs(in_space - want).max() < 1e-12 * np.abs(want).max()
    assert np.abs(reduction.held_shift(u, lam)).max() < 1e-18  # the state meets the tie now

    # expand is Tc, restrict is its transpose, for one vector and for several side by side
    tc_matrix = reduction.matrix
    several = rng.standard_normal((reduction.n_unknowns, 3))
    forces = rng.standard_normal((free.size, 2))
    assert np.abs(reduction.expand(q) - tc_matrix @ q).max() < 1e-12 * np.abs(q).max()
    assert np.array_equal(reduction.expand(several)[reduction.kept], several)
    assert np.abs(reduction.restrict(forces) - tc_matrix.T @ forces).max() < 1e-12 * np.abs(forces).max()
    assert reduction.restrict(forces[:, 0]) @ q == pytest.approx(forces[:, 0] @ reduction.expand(q), rel=1e-12)

    # the share of the supports in any force: TiedConstraints.reactions with K = I and no load gives it for the vector itself
    r = rng.standard_normal(mesh.n_dof)
    local = r if held.frame is None else held.frame.to_local(r)
    mine = np.zeros(mesh.n_dof)
    mine[held.fixed] = reduction.support_force(local)
    mine = mine if held.frame is None else held.frame.to_global(mine)
    want = np.asarray(tied.reactions(sp.identity(mesh.n_dof, format="csr"), r, np.zeros(mesh.n_dof))).reshape(-1)
    assert np.abs(mine - want).max() < 1e-12 * np.abs(want).max()

    with pytest.raises(InputError) as err:  # before the pattern is known there is no tangent
        reduction.tangent(np.zeros((9, 1)))
    assert err.value.code == "bad_reduction"
    with pytest.raises(InputError) as err:
        reduction.restrict(np.zeros(3))
    assert err.value.code == "bad_vector"
    with pytest.raises(InputError) as err:  # kept and dependent must share the free degrees of freedom out
        TieReduction(free, held.fixed, reduction.kept, reduction.dependent[:-1], reduction.weights[:-1], reduction.shift[:-1],
                     reduction.held_weights[:-1])
    assert err.value.code == "bad_reduction"
    with pytest.raises(InputError) as err:  # the supports the tie was built on must be those of the driver
        make_reduction(free[:-1], np.append(held.fixed, free[-1]), held)
    assert err.value.code == "bad_reduction"


@pytest.mark.parametrize("turned", [False, True], ids=["axis", "oblique"])
def test_the_reduced_tangent_is_the_triple_product_in_one_fixed_pattern(turned):
    mesh, supports, _ = _sliding(TURN if turned else None)
    study = tc.tie_study([*supports[:2], Fixed(faces=faces(5))], large=True)
    materials = tc.materials_of(study)
    tied = tc.tied_constraints(mesh, study)
    solver = _solver(mesh, study, tied, "neo_hookean")
    try:
        reduction = solver.reduction
        assert (solver.frame is not None) is turned and reduction.n_unknowns == tied.n_free
        rng = np.random.default_rng(0)
        tangents = []
        for u in (np.zeros(mesh.n_dof), 2e-4 * rng.standard_normal(mesh.n_dof)):  # the second one does not even meet the tie
            k, _ = tangent_and_force(mesh, materials, u, model="neo_hookean")
            ev = solver.evaluate(_local(solver, u), 0.0, tangent=True, clock=solver.timings)
            reduced = solver.free_tangent(ev.blocks)
            want = _triple(tied, k)
            assert reduced.shape == want.shape == (tied.n_free, tied.n_free)
            assert abs(reduced - want).max() < REDUCTION_TOL * abs(k).max()
            tangents.append(reduced)
        first, second = tangents
        assert abs(first - second).max() > 1e-6 * abs(first).max()  # two different states
        assert np.array_equal(first.indices, second.indices) and np.array_equal(first.indptr, second.indptr)
        assert np.shares_memory(first.indices, second.indices) and np.shares_memory(first.indptr, second.indptr)
        entries = reduction.summary()["tie"]["tangent_entries"]
        assert first.nnz == second.nnz == entries and first.has_sorted_indices
        assert np.array_equal(first.data[reduction.diagonal], first.diagonal())
        # stored zeros are kept: a tangent of zeros still has every place
        empty = reduction.tangent(solver.pattern.new_blocks())
        assert empty.nnz == entries and not empty.data.any() and np.array_equal(empty.indices, first.indices)
        if not turned:
            # a tangent that fills a part of the pattern only (SciPy then leaves entries out of its products)
            partial = np.array(ev.blocks)
            partial[:, rng.random(partial.shape[1]) < 0.7] = 0.0
            some = reduction.tangent(partial)
            want = _triple(tied, solver.pattern.to_csr(partial))
            assert abs(some - want).max() < REDUCTION_TOL * abs(k).max() and some.nnz == entries
            assert np.array_equal(some.indices, first.indices) and np.count_nonzero(some.data) < np.count_nonzero(first.data)
        # the force of a move of the dependent degrees of freedom alone, against the free-free tangent
        e = np.zeros(solver.free.size)
        e[reduction.dependent] = rng.standard_normal(reduction.n_dependent)
        want = solver.k_ff.matrix(ev.blocks) @ e
        assert np.abs(reduction.shift_force(ev.blocks, e) - want).max() < 1e-13 * np.abs(want).max()
    finally:
        solver.close()


def test_the_tangents_of_a_tied_run_share_one_analysis():
    """The pattern of the reduced tangent never changes, so every factorisation after the first is a refactorisation."""
    pytest.importorskip("fea.solvers.api")
    mesh = tc.two_blocks()
    area = tc.SIDE**2
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(2e9 * area, 0.0, 10e9 * area))], large=True)
    solver = SessionSolve(device="cpu", small_system_dof=0, threads=2)  # the CPU chain at any size: MUMPS first
    try:
        result, _, _ = _run(mesh, study, model="neo_hookean", linear_solve=solver)
        if "mumps" not in solver.stats["by_backend"]:
            pytest.skip(f"MUMPS is not available here: {solver.stats['by_backend']}, {solver.stats['notes']}")
        solves = result.summary["iterations"]
        assert solves >= 4 and solver.stats["by_backend"] == {"mumps": solves}
        assert solver.stats["refactorizations"] == solves - 1
        assert result.summary["tie"]["tangent_builds"] >= solves
    finally:
        solver.close()


def test_a_tangent_too_large_for_32_bit_indices_is_refused_by_name(monkeypatch):
    mesh = tc.two_blocks()
    study = tc.tie_study([Fixed(faces=faces(5))])
    tied = tc.tied_constraints(mesh, study)
    monkeypatch.setattr(reduction_module, "MAX_PATTERN_ENTRIES", 1000)  # the limit is 2^31 - 1; no test can fill that
    closed, close = [], ElementKernel.close
    monkeypatch.setattr(ElementKernel, "close", lambda kernel: (closed.append(kernel), close(kernel))[1])
    with pytest.raises(NotSupportedError) as err:
        _solver(mesh, study, tied, "linear_elastic")
    assert len(closed) == 1  # the kernel that was made before the refusal is not left running
    assert err.value.code == "tie_pattern_too_large" and err.value.hint
    assert err.value.details["limit"] == 1000 and err.value.details["entries"] > 1000
    monkeypatch.undo()
    assert reduction_module.MAX_PATTERN_ENTRIES == 2**31 - 1
    # the sub-matrices on the card: row pointers that do not fit 32 bits are refused instead of wrapping around
    fits = ge.int32_pointers(np.array([0, 5, 2**31 - 1], dtype=np.int64))
    assert fits.dtype == np.int32 and fits.tolist() == [0, 5, 2**31 - 1]
    with pytest.raises(NotSupportedError) as err:
        ge.int32_pointers(np.array([0, 2**31], dtype=np.int64))
    assert err.value.code == "tangent_pattern_too_large" and err.value.hint and err.value.details["entries"] == 2**31


# --------------------------------------------------------------------------------- which maps are taken
def test_the_frame_takes_the_map_of_the_tie_builder_and_no_other():
    mesh = tc.two_blocks()
    study = tc.tie_study([Frictionless(faces=faces(1, 7)), Fixed(faces=faces(5))])
    tied = tc.tied_constraints(mesh, study)
    taken, plain = supports_from_constraints(tied, mesh.n_dof), supports_from_constraints(tied.supports, mesh.n_dof)
    assert taken.tied is tied and plain.tied is None
    assert np.array_equal(taken.fixed, plain.fixed) and np.array_equal(taken.values, plain.values) and taken.n_free == plain.n_free
    assert np.array_equal(np.sort(taken.unknowns), np.setdiff1d(np.arange(mesh.n_dof), taken.fixed))

    def refused(constraints) -> None:
        for call in (lambda: supports_from_constraints(constraints, mesh.n_dof),
                     lambda: solve_nonlinear(mesh, tc.materials_of(study), f_ext=np.zeros(mesh.n_dof), constraints=constraints)):
            with pytest.raises(NotSupportedError) as err:
                call()
            assert err.value.code == "multi_point_constraints" and "build_tied_constraints" in err.value.hint

    refused(compose(tied.supports, tied.ties, mesh=mesh))  # the same ties, put together by hand: nobody judged them
    refused(compose(tied.supports, tied.ties, mesh=mesh, reports=[{"method": "mortar"}]))  # a report that is not the tie builder's
    changed = copy.copy(tied)  # the built map, changed afterwards
    changed.T = sp.csr_array(tied.T, copy=True)
    changed.T.data[0] += 0.5
    refused(changed)
    # the supports with their values changed and the map composed again from the builder's ties and reports is taken
    again = tc.with_node_values(tied, mesh, mesh.face_nodes(5), np.full((mesh.face_nodes(5).size, 3), 1e-6))
    assert supports_from_constraints(again, mesh.n_dof).tied is again


# ----------------------------------------------------------------------------------------- whole runs
@pytest.mark.parametrize("turned", [False, True], ids=["axis", "oblique"])
@pytest.mark.parametrize("cut", [False, True], ids=["base fixed", "sliding planes cut the joint"])
def test_a_linear_material_gives_the_linear_tied_solve_in_one_iteration_per_increment(cut, turned):
    turn = TURN if turned else np.eye(3)
    mesh, sliding, _ = _sliding(turn)
    load = turn @ np.array([30.0, 10.0, 100.0])
    study = tc.tie_study(sliding if cut else [Fixed(faces=faces(5))],
                         [ForceLoad(faces=faces(12), vector=tuple(float(v) for v in load))], increment=0.25)
    tied = tc.tied_constraints(mesh, study)
    u_linear, reaction_linear, _ = tc.linear_tied_solve(mesh, study, tied)
    result, _, _ = _run(mesh, study, tied, model="linear_elastic")
    assert [r.iterations for r in result.reports] == [1, 1, 1, 1] and all(r.converged for r in result.reports)
    for step in result.steps:  # every increment, not only the last
        u, reaction = step.node_fields["displacement"].reshape(-1), step.node_fields["reaction_force"].reshape(-1)
        assert np.abs(u - step.value * u_linear).max() < LINEAR_TOL * np.abs(u_linear).max()
        assert np.abs(reaction - step.value * reaction_linear).max() < LINEAR_TOL * np.abs(reaction_linear).max()
    total = result.steps[-1].node_fields["reaction_force"].sum(axis=0)
    assert np.abs(total + load).max() < BALANCE_TOL * np.linalg.norm(load)
    summary = result.summary
    assert summary["n_free"] == tied.n_free < tied.supports.n_free  # fewer unknowns than the supports leave free
    assert (summary["oblique_nodes"] > 0) is (cut and turned)
    tie = summary["tie"]
    assert tie["tangent"] == "host" and "on the host" in tie["note"] and tie["moved_masters"] is False
    assert tie["n_unknowns"] == tied.n_free and tie["n_dependent_dofs"] == tied.n_tied_dofs
    assert tie["tangent_builds"] == 4 and tie["tangent_seconds"] > 0.0 and tie["tangent_entries"] > 0


@pytest.mark.parametrize("model", ["linear_elastic", "neo_hookean"])
def test_supports_that_cut_the_joint_carry_the_tie_forces_of_the_nodes_that_follow_theirs(model):
    """Both blocks clamped on the faces x = 0, which cut the joint; the top face pulled and sheared."""
    mesh = tc.two_blocks()
    linear = model == "linear_elastic"
    load = np.array([200.0, 0.0, 400.0]) * (1.0 if linear else 1.0e4)  # 5 % strain for the nonlinear material
    study = tc.tie_study([Fixed(faces=faces(1, 7))], [ForceLoad(faces=faces(12), vector=tuple(float(v) for v in load))], large=not linear)
    tied = tc.tied_constraints(mesh, study)
    result, _, f = _run(mesh, study, tied, model=model, controls=NewtonControls(residual_tolerance=1e-12))
    reaction = result.steps[-1].node_fields["reaction_force"]
    assert np.abs(reaction.sum(axis=0) + load).max() < BALANCE_TOL * np.linalg.norm(load)
    clamped = np.union1d(mesh.face_nodes(1), mesh.face_nodes(7))
    assert not reaction[np.setdiff1d(np.arange(mesh.n_nodes), clamped)].any()  # reactions at the supports only
    if not linear:
        assert max(r.iterations for r in result.reports) >= 3
        return
    u_linear, reaction_linear, _ = tc.linear_tied_solve(mesh, study, tied)
    assert np.abs(reaction.reshape(-1) - reaction_linear).max() < LINEAR_TOL * np.abs(reaction_linear).max()
    # this is a case where the rule matters: the residual at the held degrees of freedom alone does not balance the load
    residual = (assemble_stiffness(mesh, tc.materials_of(study)) @ u_linear - f).reshape(-1, 3)
    assert np.abs(residual[clamped].sum(axis=0) + load).max() > 1e-2 * np.linalg.norm(load)


@pytest.mark.parametrize("model, material, pull", [("neo_hookean", tc.STEEL, 20e9), ("j2_small", tc.HARDENING, 1.3 * tc.SY),
                                                   ("j2_log", tc.HARDENING, 1.3 * tc.SY)], ids=["neo_hookean", "j2_small", "j2_log"])
def test_a_uniaxial_state_is_uniform_across_the_tie(model, material, pull):
    """Patch test in the nonlinear range: both blocks pulled along the joint's normal, sliding planes through the origin."""
    mesh, supports, _ = _sliding()
    plastic = model != "neo_hookean"
    study = tc.tie_study(supports, [ForceLoad(faces=faces(12), vector=(0.0, 0.0, pull * tc.SIDE**2))], material=material,
                         large=model != "j2_small", plasticity=plastic, increment=0.25)
    result, tied, _ = _run(mesh, study, model=model, controls=NewtonControls(residual_tolerance=1e-12))
    assert tied.reports[0].method == "mortar" and tied.ties[0].n_dependent == 49  # the finer side follows, 2:3
    stress = result.steps[-1].elem_fields["stress_ip"]
    mean = stress.reshape(-1, 6).mean(axis=0)
    assert np.abs(stress - mean).max() < PATCH_TOL * pull  # every integration point of both blocks
    assert np.abs(np.delete(mean, 2)).max() < PATCH_TOL * pull and mean[2] >= pull * (1.0 - 1e-9)
    peeq = result.state.peeq
    assert np.ptp(peeq) < PATCH_TOL
    if model == "j2_small":  # closed form: the stress is the traction and the hardening is linear
        assert abs(mean[2] - pull) < PATCH_TOL * pull
        assert np.abs(peeq - (pull - tc.SY) / 10e9).max() < PATCH_TOL
    elif plastic:
        assert peeq.min() > 7e-3
    else:
        assert not peeq.any() and mean[2] > 1.05 * pull  # Cauchy stress on the shrunken section
        assert max(r.iterations for r in result.reports) >= 3


@pytest.mark.parametrize("model", ["neo_hookean", "svk"])
@pytest.mark.parametrize("with_gap", [False, True], ids=["zero gap", "gap of 2.5 % of the edge"])
def test_a_rigid_rotation_of_the_base_leaves_tied_blocks_free_of_stress(with_gap, model):
    """The base is driven to a rotation of 30 degrees in five increments. On the way it is strained (its nodes move on
    straight lines); at the end the motion is rigid and no stress may be left. The gap vector of a tie does not turn
    with the bodies, so over a gap the upper block ends the rigid motion moved by ``gap - R gap``, which is rigid too."""
    turn = rotation_matrix((1.0, 2.0, 3.0), np.radians(30.0))
    study = tc.tie_study([Fixed(faces=faces(5))], large=True, increment=0.2)
    edge = tc.tied_constraints(tc.two_blocks(), study).reports[0].edge  # of the dependent side
    gap = 0.025 * edge if with_gap else 0.0
    mesh = tc.two_blocks(gap=gap)
    base = mesh.face_nodes(5)
    tied = tc.with_node_values(tc.tied_constraints(mesh, study), mesh, base, mesh.nodes[base] @ turn.T - mesh.nodes[base])
    result, _, _ = _run(mesh, study, tied, model=model, controls=NewtonControls(residual_tolerance=1e-10))
    assert [round(step.value, 12) for step in result.steps] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert np.abs(result.steps[1].elem_fields["stress_ip"]).max() > 1e-3 * tc.E  # strained on the way
    last = result.steps[-1]
    assert np.abs(last.elem_fields["stress_ip"]).max() <= RIGID_STRESS_TOL * tc.E
    u, rigid = last.node_fields["displacement"], mesh.nodes @ turn.T - mesh.nodes
    lower, upper = tc.body_nodes(mesh, 1), tc.body_nodes(mesh, 2)
    lift = np.array([0.0, 0.0, gap])
    assert np.abs(u[lower] - rigid[lower]).max() < RIGID_MOTION_TOL * tc.SIDE
    assert np.abs(u[upper] - (rigid[upper] + lift - turn @ lift)).max() < RIGID_MOTION_TOL * tc.SIDE
    if with_gap:
        assert np.abs(u[upper] - rigid[upper]).max() > 1e-3 * tc.SIDE  # the gap does show
    assert np.abs(last.node_fields["reaction_force"]).max() < 1e-7 * tc.E * tc.SIDE**2


@pytest.mark.parametrize("model, size", [("linear_elastic", 1e-5), ("neo_hookean", 3e-4)])
def test_nodes_that_follow_a_moved_master_face_move_with_the_load_factor(model, size):
    """The master face of the joint is prescribed to move by ``d``; the nodes of the other block follow at once."""
    move = size * np.array([0.3, -0.2, 1.0])
    mesh = tc.two_blocks()
    linear = model == "linear_elastic"
    study = tc.tie_study([Fixed(faces=faces(5)), Displacement(faces=faces(tc.LOWER_TOP), ux=move[0], uy=move[1], uz=move[2])],
                         large=not linear, increment=0.25)
    result, tied, _ = _run(mesh, study, model=model)
    assert tied.reports[0].dependent == "b" and result.summary["tie"]["moved_masters"] is True
    following = np.asarray(tied.ties[0].dependent)
    assert np.array_equal(np.sort(following), mesh.face_nodes(tc.UPPER_BOTTOM)) and len(result.steps) == 4
    for step in result.steps:
        u = step.node_fields["displacement"]
        assert np.abs(u[following] - step.value * move).max() < MOVED_TOL * np.abs(move).max()
    upper = tc.body_nodes(mesh, 2)  # nothing else holds the upper block: it goes along as a whole, without stress
    assert np.abs(result.steps[-1].node_fields["displacement"][upper] - move).max() < 1e-9 * np.abs(move).max()
    assert np.abs(result.steps[-1].elem_fields["stress_ip"][mesh.tet_body == 2]).max() < 1e-9 * tc.E
    if linear:
        assert [r.iterations for r in result.reports] == [1, 1, 1, 1]
    else:
        assert min(r.iterations for r in result.reports) >= 2


def test_the_negative_pivots_reported_are_the_negative_eigenvalues_of_the_reduced_tangent():
    """A column of two tied halves under a dead load of up to 3.2 times the Euler load of its free half. The uniform
    state is an exact answer of the discrete problem (the tie passes the patch test), so Newton stays on the straight
    path past the buckling load, where the tangent has two negative eigenvalues: one for each direction of bending."""
    mesh, supports, euler = _column()
    study = tc.tie_study(supports, [ForceLoad(faces=faces(12), vector=(0.0, 0.0, -3.2 * euler))], large=True, increment=0.25)
    result, tied, _ = _run(mesh, study, model="svk")
    states = [np.zeros((mesh.n_nodes, 3)), *(step.node_fields["displacement"] for step in result.steps)]
    counts = [_negative_eigenvalues(mesh, study, tied, u, "svk") for u in states]
    assert counts == [0, 0, 2, 2, 2]  # at 0, 0.8, 1.6, 2.4 and 3.2 times the Euler load
    top = mesh.face_nodes(12)
    assert np.ptp(states[-1][top, 2]) < 1e-9 * np.abs(states[-1][top, 2]).max()  # the column is still straight
    compared = 0
    for report, before, after in zip(result.reports, counts[:-1], counts[1:], strict=True):
        assert report.converged and report.negative_pivots is not None
        if before == after:  # the tangents of this increment lie between two states with the same count
            assert report.negative_pivots == after
            compared += 1
    assert compared == 3 and result.reports[0].negative_pivots == 0 and result.reports[-1].negative_pivots == 2
    # and for one tangent that is known exactly: the one of the last state
    solver = _solver(mesh, study, tied, "svk")
    try:
        for state, count in ((states[1], 0), (states[-1], 2)):
            ev = solver.evaluate(state.reshape(-1), 1.0, tangent=True, clock=solver.timings)
            solver.solve(ev, np.ones(solver.free.size), solver.timings)
            assert solver.solve_info()["negative_pivots"] == count
    finally:
        solver.close()


def test_a_stable_tied_run_reports_no_negative_pivot():
    mesh = tc.two_blocks()
    area = tc.SIDE**2
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(2e9 * area, 0.0, 10e9 * area))], large=True)
    result, tied, _ = _run(mesh, study, model="neo_hookean")
    assert [r.negative_pivots for r in result.reports] == [0, 0] and [r.stiffness_sign for r in result.reports] == [1, 1]
    for step in result.steps:
        assert _negative_eigenvalues(mesh, study, tied, step.node_fields["displacement"], "neo_hookean") == 0


def test_the_load_stiffness_outside_the_matrix_and_the_diagonal_shift_act_on_the_unknowns():
    """A moment that keeps its direction has its stiffness outside the matrix (a low-rank term). One solve of the driver
    against the equations it stands for, written out with the free-free tangent: ``Tc^T (K + U V^T) Tc dq = Tc^T rhs``."""
    mesh = tc.two_blocks(height=0.05, lower=(1, 1, 3), upper=(2, 2, 4))
    study = tc.tie_study([Fixed(faces=faces(5))], large=True, increment=0.25)
    tied = tc.tied_constraints(mesh, study)
    moment = FaceMoment(mesh, [12], (0.0, 0.2 * tc.E * (tc.SIDE**4 / 12.0) / 0.1, 0.0))
    solver = _solver(mesh, study, tied, "svk", follower=moment)
    try:
        reduction = solver.reduction
        rng = np.random.default_rng(1)
        u = np.zeros(mesh.n_dof)
        u[solver.free] = reduction.expand(1e-4 * rng.standard_normal(reduction.n_unknowns))
        ev = solver.evaluate(u, 1.0, tangent=True, clock=solver.timings)
        assert ev.low_rank is not None
        k_ff = solver.k_ff.matrix(ev.blocks)
        left, right = (part[solver.free] for part in ev.low_rank)
        tc_matrix = sp.csr_array(tied.T)[solver.free]  # axis-aligned supports: the composed map on the free rows
        assert abs(tc_matrix - reduction.matrix).max() < 1e-14
        largest = np.abs((tc_matrix.T @ k_ff @ tc_matrix).diagonal()).max()
        for shift in (0.0, 1e-3):
            for again in (False, True):
                rhs = rng.standard_normal(solver.free.size)
                du = solver.solve_again(ev, rhs, solver.timings) if again else solver.solve(ev, rhs, solver.timings, shift=shift)
                dq = du[reduction.kept]
                assert np.abs(du - tc_matrix @ dq).max() < 1e-13 * np.abs(du).max()  # a move that the tie allows
                got = tc_matrix.T @ (k_ff @ du + left @ (right.T @ du)) + shift * largest * dq
                want = tc_matrix.T @ rhs
                assert np.abs(got - want).max() < 1e-9 * np.abs(want).max()
        assert solver.solve_info()["negative_pivots"] is None  # a part of the tangent is outside the matrix
        # the force of a move of the dependent degrees of freedom alone, with the low-rank part
        e = np.zeros(solver.free.size)
        e[reduction.dependent] = rng.standard_normal(reduction.n_dependent)
        want = k_ff @ e + left @ (right.T @ e)
        assert np.abs(solver.shift_coupling(ev, e) - want).max() < 1e-12 * np.abs(want).max()
    finally:
        solver.close()
    result, _, _ = _run(mesh, study, tied, model="svk", follower=moment)
    assert all(r.converged and r.iterations <= 6 for r in result.reports) and len(result.reports) == 4
    assert result.summary["load_stiffness_outside_the_matrix"] == 1


@pytest.mark.parametrize("model, material, load, increments", [("svk", tc.STEEL, 4.0, (0.25, 1.0)),
                                                              ("j2_log", tc.HARDENING, 0.25, (0.25, 0.25))], ids=["svk", "j2_log"])
def test_a_tie_between_matching_meshes_gives_the_run_of_the_single_mesh(model, material, load, increments):
    """A cantilever of two halves whose meshes match at the joint, bent far (the line search works, and with plasticity an
    increment is cut): every node of one side follows one node of the other, so the run must be that of the two halves
    meshed as one, increment by increment."""
    side, half = 0.05, 0.5
    mesh = tc.two_blocks(side=side, height=half, lower=(1, 1, 5), upper=(1, 1, 5))
    single, number = tc.welded(mesh)
    force = load * tc.E * (side**4 / 12.0) / (2.0 * half) ** 2
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(force, 0.0, 0.0))], material=material,
                         large=True, plasticity=model != "svk", increment=increments[0], max_increment=increments[1])
    tied_run, tied, _ = _run(mesh, study, model=model)
    assert single.n_nodes == mesh.n_nodes - tied.ties[0].n_dependent
    fixed = np.concatenate([face_dofs(single, 5, k) for k in range(3)])
    single_run = solve_nonlinear(single, tc.materials_of(study), f_ext=traction_vector(single, 12, (force / side**2, 0.0, 0.0)),
                                 fixed_dofs=fixed, model=model, options=study.nonlinear)
    assert [r.iterations for r in tied_run.reports] == [r.iterations for r in single_run.reports]
    assert [r.converged for r in tied_run.reports] == [r.converged for r in single_run.reports]
    assert [r.line_search_steps for r in tied_run.reports] == [r.line_search_steps for r in single_run.reports]
    assert sum(r.line_search_steps for r in tied_run.reports) >= 2
    if model == "j2_log":
        assert not all(r.converged for r in tied_run.reports) and tied_run.summary["max_peeq"] > 1e-2
    assert tied_run.summary["n_free"] == single_run.summary["n_free"]
    assert len(tied_run.steps) == len(single_run.steps)
    for a, b in zip(tied_run.steps, single_run.steps, strict=True):
        ua, ub = a.node_fields["displacement"], b.node_fields["displacement"][number]
        assert a.value == b.value and np.abs(ua - ub).max() < SAME_RUN_TOL * np.abs(ub).max()
    assert np.abs(tied_run.steps[-1].node_fields["displacement"]).max() > 0.4 * 2.0 * half  # bent far
    # the reactions of the two runs are those of the same nodes: the base is not at the joint
    ra, rb = tied_run.steps[-1].node_fields["reaction_force"], single_run.steps[-1].node_fields["reaction_force"][number]
    assert np.abs(ra - rb).max() < SAME_RUN_TOL * np.abs(rb).max()


def test_the_measures_of_a_tied_run_are_those_of_its_unknowns():
    """Loads on nodes that follow, supports on nodes that others follow: the out-of-balance force, the force scale and the
    correction ratio against the composed map of ``fea.fem.mpc`` with SciPy."""
    mesh = tc.two_blocks()
    study = tc.tie_study([Fixed(faces=faces(1, 7))], [ForceLoad(faces=faces(2, 8), vector=(1.0e6, 0.0, 2.0e6))], large=True)
    tied = tc.tied_constraints(mesh, study)
    solver = _solver(mesh, study, tied, "neo_hookean")
    try:
        rng = np.random.default_rng(5)
        force, inner, none = rng.standard_normal(mesh.n_dof), rng.standard_normal(mesh.n_dof), np.zeros(mesh.n_dof)
        felt = float(np.linalg.norm(tied.T.T @ force))  # axis-aligned supports: the axes of the driver are the global ones
        assert abs(np.linalg.norm(force[solver.free]) - felt) > 1e-2 * felt  # the two measures are not the same here
        assert solver.unbalanced(force[solver.free]) == pytest.approx(felt, rel=1e-12)
        assert solver.force_scale(force, Evaluation(ok=True, f_int=none), 1.0) == pytest.approx(felt, rel=1e-12)
        followed = solver.force_scale(none, Evaluation(ok=True, f_int=none, f_follower=force), 0.5)
        assert followed == pytest.approx(0.5 * felt, rel=1e-12)
        held = float(np.linalg.norm(tied.reactions(sp.identity(mesh.n_dof, format="csr"), inner, none)))
        assert abs(np.linalg.norm(inner[solver.fixed]) - held) > 1e-3 * held
        assert solver.force_scale(none, Evaluation(ok=True, f_int=inner), 1.0) == pytest.approx(held, rel=1e-12)
    finally:
        solver.close()

    # the correction ratio: the move of all free degrees of freedom over the change of the whole displacement
    moves: list[np.ndarray] = []

    def recorded(a, b):
        x = spla.spsolve(sp.csc_matrix(a), b)
        moves.append(np.asarray(tied.T @ x))
        return x

    result, _, _ = _run(mesh, study, tied, model="neo_hookean", linear_solve=recorded)
    before, last = np.zeros(mesh.n_dof), -1
    for report, step in zip(result.reports, result.steps, strict=True):
        assert report.converged and report.line_search_steps == 0 and report.iterations >= 3
        last += report.iterations
        u = step.node_fields["displacement"].reshape(-1)
        assert report.corrections[-1] == pytest.approx(np.linalg.norm(moves[last]) / np.linalg.norm(u - before), rel=1e-9)
        before = u


def test_the_stiffness_parameter_of_arc_length_measures_the_load_on_the_unknowns():
    """A pressure that turns with side faces whose nodes follow: the load of a unit load factor changes along the path, and
    its size is that of ``Tc^T q``. Against the definition, with SciPy's triple product and solve."""
    mesh = tc.two_blocks()
    study = tc.tie_study([Fixed(faces=faces(5))], large=True)
    tied = tc.tied_constraints(mesh, study)
    pressure = FollowerPressure(mesh, [((2, 8), 0.05 * tc.E)], stiffness="symmetric")
    solver = _solver(mesh, study, tied, "neo_hookean", follower=pressure, controls=NewtonControls(arc_length=True),
                     load=assemble_loads(mesh, tc.tie_study([], [ForceLoad(faces=faces(2, 8), vector=(0.0, 0.0, 1e6))]), {}))
    try:
        arc = ArcLength(solver)
        solver.start()
        kept = rotation_matrix((0.0, 1.0, 0.0), 0.02) * 1.01  # a small turn about y with a stretch, for the kept nodes
        bent = np.asarray(tied.T @ (tied.F_k.T @ (mesh.nodes @ kept.T - mesh.nodes).reshape(-1)))  # the others follow
        whole, found = [], []  # the compliance with the load as the unknowns feel it and with the load as it stands
        for lam, u in ((0.0, np.zeros(mesh.n_dof)), (0.4, bent)):
            solver.u = u
            solver.reference = ev = solver.evaluate(solver.u, lam, tangent=True, clock=solver.timings)
            assert ev.ok
            q = (arc.load + ev.f_follower)[solver.free]
            t = sp.csr_array(tied.T)[solver.free]
            felt = t.T @ q
            work = float(felt @ spla.spsolve(sp.csc_matrix(t.T @ solver.k_ff.matrix(ev.blocks) @ t), felt))
            whole.append((work / float(felt @ felt), work / float(q @ q)))
            found.append(arc.predict(lam, None).stiffness)
        assert found[0] == 1.0 and found[1] == pytest.approx(whole[0][0] / whole[1][0], rel=1e-9)
        assert abs(whole[0][1] / whole[1][1] / found[1] - 1.0) > 1e-5  # the load as it stands gives another number
    finally:
        solver.close()


#: Every outside face of ``two_blocks`` but the base.
OUTSIDE = (1, 2, 3, 4, 7, 8, 9, 10, 12)


@pytest.mark.parametrize("arc", [False, True], ids=["load control", "arc length"])
@pytest.mark.parametrize("case", ["force on nodes that follow", "pressure on top and side", "pressure all around", "temperature"])
def test_loads_on_and_across_a_tie_give_the_run_of_the_single_mesh(case, arc):
    """Matching meshes tied at the joint against the same mesh in one piece. The loaded side faces reach the joint, so nodes
    that follow carry load; a pressure turns with its faces and has a stiffness; a temperature strains both blocks."""
    mesh = tc.two_blocks(lower=(2, 2, 2), upper=(2, 2, 2))
    single, number = tc.welded(mesh)
    supports, loads, pressed, thermal = [Fixed(faces=faces(5))], [], None, None
    if case == "force on nodes that follow":
        loads = [ForceLoad(faces=faces(2, 8), vector=(2.0e6, 0.0, 1.0e6))]
    elif case == "temperature":
        supports, thermal = [Fixed(faces=faces(5, 12))], np.full(mesh.n_tets, 300.0 * 12e-6)
    else:
        pressed = (2, 8, 12) if case == "pressure on top and side" else OUTSIDE
    study = tc.tie_study(supports, loads, large=True, increment=0.25)
    controls = NewtonControls(arc_length=arc)

    def turning(body):
        return None if pressed is None else FollowerPressure(body, [(pressed, 0.02 * tc.E)], stiffness="auto")

    tied_run, tied, load = _run(mesh, study, model="neo_hookean", controls=controls, follower=turning(mesh), thermal_strain=thermal)
    following = np.asarray(tied.ties[0].dependent)
    if loads:
        assert np.abs(load.reshape(-1, 3)[following]).max() > 0.05 * np.abs(load).max()
    on_single = np.zeros((single.n_nodes, 3))
    np.add.at(on_single, number, load.reshape(-1, 3))
    held = np.concatenate([face_dofs(single, face, k) for face in supports[0].faces.ids for k in range(3)])
    single_run = solve_nonlinear(single, tc.materials_of(study), f_ext=on_single.reshape(-1), fixed_dofs=held, model="neo_hookean",
                                 options=study.nonlinear, controls=controls, follower=turning(single), thermal_strain=thermal)
    for run in (tied_run, single_run):
        assert run.converged and run.steps[-1].value == 1.0 and all(report.converged for report in run.reports)
    assert tied_run.summary["load_stiffness"] == single_run.summary["load_stiffness"]
    if pressed is not None:  # what "auto" took, from the unsymmetric part on the unknowns: only edges that are free count
        assert tied_run.summary["load_stiffness"] == ["symmetric" if pressed == OUTSIDE else "full"]
        (a,), (b,) = tied_run.summary["load_stiffness_asymmetry"], single_run.summary["load_stiffness_asymmetry"]
        assert abs(a - b) < 1e-12
    ends = [run.steps[-1].node_fields for run in (tied_run, single_run)]
    apart = {}
    for name in ("displacement", "reaction_force"):
        mine, theirs = ends[0][name], ends[1][name][number]
        apart[name] = np.abs(mine - theirs).max() / np.abs(theirs).max()
    counts = [[report.iterations for report in run.reports] for run in (tied_run, single_run)]
    print(f"{case}, {'arc length' if arc else 'load control'}: {apart}, iterations {counts}")
    assert max(apart.values()) < SAME_RUN_TOL and np.abs(ends[1]["displacement"]).max() > 1e-3 * tc.SIDE
    assert counts[0] == counts[1]
    if not arc:  # the arc is a length over all nodes, and the tied model has the nodes of the joint twice: its steps differ
        assert max(counts[0]) >= 3
        for a, b in zip(tied_run.reports, single_run.reports, strict=True):
            assert a.force_scale == pytest.approx(b.force_scale, rel=SAME_RUN_TOL)
            assert a.residuals[0] == pytest.approx(b.residuals[0], rel=1e-6)


# ------------------------------------------------------------------------------- elements on the card
@pytest.fixture
def card():
    """Skips without a GPU, and checks that the test gave back what it took."""
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    import cupy as cp

    from fea.core.gpu import resolve_device

    with cp.cuda.Device(resolve_device(None)):
        before = cp.get_default_memory_pool().used_bytes()
        yield cp
        gc.collect()  # what a caught error still holds
        assert cp.get_default_memory_pool().used_bytes() <= before


@pytest.mark.gpu
def test_a_sub_matrix_too_large_for_the_card_stops_the_run_by_name(card, monkeypatch):
    mesh = tc.two_blocks()
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.0, 0.0, 100.0))])
    monkeypatch.setattr(ge, "MAX_DEVICE_ENTRIES", 1000)
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, study, model="linear_elastic", controls=NewtonControls(element_device="gpu"))
    assert err.value.code == "tangent_pattern_too_large" and err.value.hint
    assert err.value.details["limit"] == 1000 and err.value.details["entries"] > 1000


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["yielding blocks", "column past its buckling load"])
def test_elements_on_the_card_give_the_cpu_run_across_a_tie(card, case):
    """The reduced tangent is put together on the host from gathers of the blocks, wherever these are."""
    if case == "yielding blocks":
        mesh = tc.two_blocks(lower=(6, 6, 3), upper=(9, 9, 3))
        pull = 1.3 * tc.SY * tc.SIDE**2
        study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.3 * pull, 0.0, pull))],
                             material=tc.HARDENING, large=True, plasticity=True, increment=0.25)
        model, pivots = "j2_log", None  # none negative, whatever the number of increments
    else:
        width, half = 0.01, 0.1
        mesh = tc.two_blocks(side=width, height=half, lower=(2, 2, 12), upper=(3, 3, 16))
        euler = np.pi**2 * tc.E * (width**4 / 12.0) / (4.0 * half**2)
        study = tc.tie_study(_column()[1], [ForceLoad(faces=faces(12), vector=(0.0, 0.0, -3.2 * euler))], large=True, increment=0.25)
        model, pivots = "svk", [0, 2, 2, 2]
    tied = tc.tied_constraints(mesh, study)
    runs = []
    for device in ("cpu", "gpu"):
        with SessionSolve(backend="cudss") as solver:
            runs.append(_run(mesh, study, tied, model=model, linear_solve=solver,
                             controls=NewtonControls(element_device=device, threads=2))[0])
    cpu, gpu = runs
    assert cpu.summary["element_device"] == "cpu" and gpu.summary["element_device"].startswith("cuda:")
    for run in runs:
        assert run.summary["tie"]["tangent"] == "host" and run.summary["linear_solver"] == "cudss"
        assert [r.negative_pivots for r in run.reports] == (pivots if pivots is not None else [0] * len(run.reports))
        totals = run.summary["linear_solves"]
        assert totals["by_backend"] == {"cudss": run.summary["iterations"]}
        assert totals["refactorizations"] == run.summary["iterations"] - 1  # one analysis for the whole run
    assert [r.iterations for r in cpu.reports] == [r.iterations for r in gpu.reports]
    for a, b in zip(cpu.steps, gpu.steps, strict=True):
        ua, ub = a.node_fields["displacement"], b.node_fields["displacement"]
        assert np.abs(ua - ub).max() < SAME_RUN_TOL * np.abs(ua).max()
    ra, rb = cpu.steps[-1].node_fields["reaction_force"], gpu.steps[-1].node_fields["reaction_force"]
    assert np.abs(ra - rb).max() < SAME_RUN_TOL * np.abs(ra).max()
    if case == "yielding blocks":
        assert cpu.summary["max_peeq"] > 1e-3 and np.abs(cpu.state.peeq - gpu.state.peeq).max() < SAME_RUN_TOL
    tie = gpu.summary["tie"]
    print(f"{case}: {mesh.n_tets} elements, {tie['n_unknowns']} unknowns, {tie['n_dependent_dofs']} dependent dofs, "
          f"{tie['tangent_entries']:,} entries: {tie['tangent_builds']} reduced tangents in {tie['tangent_seconds']:.2f} s "
          f"with the elements on the card, {cpu.summary['tie']['tangent_seconds']:.2f} s with them on the CPU")


# --------------------------------------------------------------------------- arc length across a tie
def _euler_column(factor: float = 1.5, **sizes):
    """The column of ``tie_nl_cases.tied_column`` on a fixed base, pressed with ``factor`` times its Euler load in five
    equal steps of the load factor: ``(mesh, study, Euler load)``. Its material does not widen, so the straight state is an
    exact answer of the discrete problem and the path has a true bifurcation point."""
    mesh, euler = tc.tied_column(**sizes)
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.0, 0.0, -factor * euler))],
                         material=tc.STEEL_NO_LATERAL, large=True, increment=0.2)
    return mesh, study, euler


def _on_the_tie(tied, u: np.ndarray) -> float:
    """How far a displacement (no prescribed values) is from what the composed map of ``fea.fem.mpc`` can make, relative."""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    return float(np.abs(tied.T @ (tied.F_k.T @ u) - u).max() / np.abs(u).max())


@pytest.mark.parametrize("driven_by", ["a force", "a prescribed displacement of a face that no node follows"])
def test_arc_length_on_a_linear_material_gives_the_load_controlled_answer_across_a_tie(driven_by):
    mesh = tc.two_blocks()
    supports, loads = [Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(30.0, 10.0, 100.0))]
    if driven_by != "a force":
        supports, loads = [*supports, Displacement(faces=faces(12), ux=2e-6, uz=1e-5)], []
    study = tc.tie_study(supports, loads, increment=0.25)
    tied = tc.tied_constraints(mesh, study)
    u_linear, reaction_linear, _ = tc.linear_tied_solve(mesh, study, tied)
    stepped, _, _ = _run(mesh, study, tied, model="linear_elastic")
    arc, _, _ = _run(mesh, study, tied, model="linear_elastic", controls=NewtonControls(arc_length=True))
    summary = arc.summary
    assert summary["arc_method"] == "crisfield_cylindrical" and summary["path_end"] == "full_load"
    assert summary["tie"]["moved_masters"] is False and summary["n_free"] == tied.n_free
    assert summary["critical_points"] == [] and summary["bifurcations_not_checked"] == []
    assert [entry["negative_pivots"] for entry in summary["load_factor_history"]] == [0] * (len(arc.steps) + 1)
    assert len(arc.steps) >= 3 and arc.steps[-1].value == 1.0
    worst = 0.0
    for step in arc.steps:  # the path of a linear model is a straight line: every increment lies on it
        u, reaction = step.node_fields["displacement"].reshape(-1), step.node_fields["reaction_force"].reshape(-1)
        worst = max(worst, np.abs(u - step.value * u_linear).max() / np.abs(u_linear).max(),
                    np.abs(reaction - step.value * reaction_linear).max() / np.abs(reaction_linear).max())
    last, by_load = arc.steps[-1].node_fields, stepped.steps[-1].node_fields
    apart = np.abs(last["displacement"] - by_load["displacement"]).max() / np.abs(by_load["displacement"]).max()
    print(f"driven by {driven_by}: arc length against the linear tied solve {worst:.1e}, against load control {apart:.1e} (relative)")
    assert worst < ARC_LINEAR_TOL and apart < ARC_LINEAR_TOL
    assert np.abs(last["reaction_force"] - by_load["reaction_force"]).max() < ARC_LINEAR_TOL * np.abs(by_load["reaction_force"]).max()
    assert _on_the_tie(tied, last["displacement"].reshape(-1) - np.asarray(tied.u0)) < 1e-12


def test_arc_length_refuses_nodes_that_follow_a_moved_face_and_a_start_that_is_off_the_tie():
    from fea.nonlinear import arclength

    mesh = tc.two_blocks()
    moved = tc.tie_study([Fixed(faces=faces(5)), Displacement(faces=faces(tc.LOWER_TOP), uz=-1e-5)], increment=0.25)
    with pytest.raises(NotSupportedError) as err:
        _run(mesh, moved, model="linear_elastic", controls=NewtonControls(arc_length=True))
    assert err.value.code == arclength.TIE_MOVED_MASTER == "tie_arc_length_moved_master"
    assert "load control" in err.value.hint and "prescribed displacement" in err.value.message

    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.0, 0.0, 100.0))])
    done, tied, load = _run(mesh, study, model="linear_elastic")
    following = int(np.asarray(tied.ties[0].dependent)[0])
    off = copy.deepcopy(done.state)
    off.u = np.array(off.u, dtype=np.float64)
    off.u[3 * following] += 1e-3 * np.abs(off.u).max()
    for state, refused in ((off, True), (done.state, False)):
        solver = _Solver(mesh, tc.materials_of(study), load, None, None, "linear_elastic", study.nonlinear, None,
                         NewtonControls(arc_length=True), state, constraints=tied)
        try:
            if not refused:
                arclength.ArcLength(solver)  # the state of a run with this tie is a start
                continue
            with pytest.raises(InputError) as err:
                arclength.ArcLength(solver)
            assert err.value.code == arclength.TIE_STATE_OFF == "tie_arc_length_state_off_tie" and "same tie" in err.value.hint
        finally:
            solver.close()


def test_arc_length_finds_the_euler_load_of_a_column_of_two_tied_halves():
    """The straight column is followed past its buckling load. The tangent on the unknowns of the tie gets its first
    negative pivot there, and the load at which the buckling mode loses its stiffness is Euler's."""
    factor = 1.5
    mesh, study, euler = _euler_column(factor)
    result, tied, _ = _run(mesh, study, model="svk", controls=NewtonControls(arc_length=True))
    summary = result.summary
    assert summary["path_end"] == "full_load" and summary["bifurcations_not_checked"] == [] and summary["path_notes"] == []
    (point,) = summary["critical_points"]
    assert point["kind"] == "bifurcation" and point["negative_pivots"] == [0, 1] and point["switched"] is False
    found = factor * point["estimate"]  # in Euler loads
    below, above = (factor * value for value in point["between"])
    print(f"bifurcation at {found:.5f} Euler loads ({100.0 * (found - 1.0):+.3f} %), between {below:.4f} and {above:.4f}")
    assert abs(found - 1.0) < EULER_TOL and below < 1.0 < above
    assert summary["bifurcation_load_factor"] == point["estimate"] and summary["limit_load_factor"] is None
    # the count of every state of the path against the eigenvalues of the dense reduced tangent there
    history = summary["load_factor_history"]
    states = [np.zeros((mesh.n_nodes, 3)), *(step.node_fields["displacement"] for step in result.steps)]
    assert len(states) == len(history)
    counts = [entry["negative_pivots"] for entry in history]
    assert counts == [0 if factor * entry["load_factor"] < 1.0 else 1 for entry in history] and 0 in counts and 1 in counts
    assert [_negative_eigenvalues(mesh, study, tied, u, "svk") for u in states] == counts
    # the column is still straight, and every state is one that the tie allows
    top = mesh.face_nodes(12)
    last = states[-1]
    assert np.abs(last[:, :2]).max() < 1e-9 * np.abs(last[:, 2]).max() and np.ptp(last[top, 2]) < 1e-9 * np.abs(last[top, 2]).max()
    assert _on_the_tie(tied, last) < 1e-12
    assert summary["tie"]["n_unknowns"] == tied.n_free and summary["tie"]["moved_masters"] is False


def test_arc_length_leaves_the_straight_column_along_its_buckling_mode_across_the_tie():
    """With ``arc_branch = "switch"`` the run takes the buckled branch. Close to the bifurcation point that branch carries
    the buckling load itself (Koiter: the load of an elastica rises with the square of its slope), so the load there is
    Euler's a second time, found without the estimate of the test above."""
    factor = 1.5
    mesh, study, _ = _euler_column(factor)
    result, tied, _ = _run(mesh, study, model="svk", controls=NewtonControls(arc_length=True, arc_branch="switch", arc_increments=12))
    summary = result.summary
    assert summary["path_end"] == "increments" and len(result.steps) == 12
    fork = next(point for point in summary["critical_points"] if point["kind"] == "bifurcation")
    assert fork["switched"] is True and fork["negative_pivots"] == [0, 1]
    top = mesh.face_nodes(12)
    last = result.steps[-1]
    u = last.node_fields["displacement"]
    sideways, across = np.abs(u[top, 0]).mean(), np.abs(u[top, 1]).max()
    slope = abs(np.polyfit((mesh.nodes[top] + u[top])[:, 0], (mesh.nodes[top] + u[top])[:, 2], 1)[0])  # of the top face
    carried = factor * last.value  # in Euler loads
    print(f"buckled branch: top moved {sideways:.3e} m sideways, slope {slope:.4f}, load {carried:.5f} Euler loads "
          f"({100.0 * (carried - 1.0):+.3f} %)")
    # it bends about the weak axis, by more than a tenth of its width (measured: 4e-5 of that across, from the mesh, which
    # has no mirror plane)
    assert sideways > 1e-3 and across < 1e-3 * sideways
    assert 0.005 < slope < 0.05  # far enough to be off the straight path, near enough for the load to be Euler's (slope^2 / 8)
    assert abs(carried - 1.0) < EULER_TOL
    assert _on_the_tie(tied, u) < 1e-12
    assert summary["load_factor_history"][-1]["negative_pivots"] == 0  # the buckled branch is stable


def test_the_tangents_of_an_arc_length_run_across_a_tie_share_one_analysis():
    """Two right-hand sides per tangent, the inverse iteration for the buckling mode and the look at the last state: all
    on one sparsity pattern, so the linear solver analyses it once."""
    factor = 1.5
    mesh, study, _ = _euler_column(factor)
    solver = SessionSolve(device="cpu", small_system_dof=0, threads=2)  # the CPU chain at any size: MUMPS first
    try:
        result, _, _ = _run(mesh, study, model="svk", controls=NewtonControls(arc_length=True), linear_solve=solver)
        stats = solver.stats
        if "mumps" not in stats["by_backend"]:
            pytest.skip(f"MUMPS is not available here: {stats['by_backend']}, {stats['notes']}")
        print(f"MUMPS: {stats['solves']} factorisations, {stats['refactorizations']} of them on the analysis of the first, "
              f"{stats['further_right_hand_sides']} further right-hand sides, {result.summary['iterations']} iterations")
        assert stats["by_backend"] == {"mumps": stats["solves"]} and stats["solves"] >= 10
        assert stats["refactorizations"] == stats["solves"] - 1
        assert stats["further_right_hand_sides"] >= result.summary["iterations"] - 1  # the second direction of every corrector
        (point,) = result.summary["critical_points"]
        assert point["negative_pivots"] == [0, 1] and abs(factor * point["estimate"] - 1.0) < EULER_TOL
    finally:
        solver.close()


@pytest.mark.gpu
def test_arc_length_counts_the_same_negative_pivots_on_the_card_and_on_the_cpu(card):
    """The column on a finer mesh, three times: factorised on the CPU, and by cuDSS with the elements on the CPU and on
    the card. The counts of negative pivots along the path must be the same, and so the bifurcation found."""
    factor = 1.5
    mesh, study, _ = _euler_column(factor, lower=(2, 3, 12), upper=(3, 4, 16))
    tied = tc.tied_constraints(mesh, study)
    runs = []
    for backend, device in (("auto", "cpu"), ("cudss", "cpu"), ("cudss", "gpu")):
        with SessionSolve(backend=backend, device="cpu" if backend == "auto" else "auto") as solver:
            runs.append(_run(mesh, study, tied, model="svk", linear_solve=solver,
                             controls=NewtonControls(arc_length=True, element_device=device, threads=2))[0])
            if backend == "cudss":
                assert solver.stats["by_backend"] == {"cudss": solver.stats["solves"]}
                assert solver.stats["refactorizations"] == solver.stats["solves"] - 1  # one analysis for the whole run
            else:
                assert "cudss" not in solver.stats["by_backend"]
    on_cpu, on_card, all_on_card = runs
    assert on_card.summary["element_device"] == "cpu" and all_on_card.summary["element_device"].startswith("cuda:")
    counts = [[entry["negative_pivots"] for entry in run.summary["load_factor_history"]] for run in runs]
    assert counts[0] == counts[1] == counts[2] and set(counts[0]) == {0, 1} and counts[0] == sorted(counts[0])
    estimates = []
    for run in runs:
        (point,) = run.summary["critical_points"]
        assert point["kind"] == "bifurcation" and point["negative_pivots"] == [0, 1]
        estimates.append(factor * point["estimate"])
        assert run.summary["tie"]["tangent"] == "host" and run.summary["bifurcations_not_checked"] == []
    print(f"{mesh.n_tets} elements, {on_cpu.summary['tie']['n_unknowns']} unknowns: negative pivots {counts[0]}; bifurcation at "
          f"{estimates[0]:.6f} (CPU), {estimates[1]:.6f} (cuDSS), {estimates[2]:.6f} (cuDSS, elements on the card) Euler loads")
    assert max(abs(value - 1.0) for value in estimates) < EULER_TOL
    assert max(estimates) - min(estimates) < SAME_RUN_TOL
    for run in runs[1:]:
        ua, ub = on_cpu.steps[-1].node_fields["displacement"], run.steps[-1].node_fields["displacement"]
        assert len(run.steps) == len(on_cpu.steps) and np.abs(ua - ub).max() < SAME_RUN_TOL * np.abs(ua).max()
