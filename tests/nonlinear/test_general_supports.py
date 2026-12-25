"""Supports along oblique directions: sliding planes, prescribed displacements, reactions, through the linear path's map."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from nonlinear_helpers import assigned, faces, rotated_mesh, rotation_matrix

from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import Displacement, ForceLoad, Frictionless, NonlinearOptions, SolverOptions, StudySpec
from fea.core.testing import box_mesh
from fea.fem.constraints import build_constraints, plane_normal
from fea.fem.loads import assemble_loads
from fea.fem.mpc import NodeRelation, compose
from fea.nonlinear import NewtonControls, solve_nonlinear, tangent_and_force
from fea.nonlinear.driver import _Solver
from fea.nonlinear.frame import NodalFrame, supports_from_constraints
from fea.nonlinear.study import run_nonlinear_study

#: A turned copy of a problem against the original, relative to the largest displacement or reaction.
ROTATED_TOL = 1.0e-9
#: The driver's reduced tangent against ``Constraints.reduce_matrix``, relative to the largest entry.
REDUCTION_TOL = 1.0e-12

E, NU, SY = 200e9, 0.3, 250e6
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + 10e9, 1.0)])
#: A rotation with no axis in common with the mesh: every support plane is oblique.
TURN = rotation_matrix((1.0, 2.0, 3.0), 0.7)


def _block():
    return box_mesh((2.0, 1.0, 1.0), (3, 2, 2))


def _study(force, *, large: bool, model: str | None = None) -> StudySpec:
    return StudySpec(
        name="block", type="nonlinear_static", materials=[assigned(STEEL)],
        supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))],
        loads=[ForceLoad(faces=faces(2), vector=tuple(float(v) for v in force))],
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=True, initial_increment=0.25, max_increment=0.25),
        solver=SolverOptions(extra={} if model is None else {"nl_model": model}),
    )


@pytest.mark.parametrize("model, large, load", [("j2_small", False, 1.3 * SY), ("svk", True, 20.0 * SY),
                                                ("j2_log", True, 1.3 * SY)])
def test_oblique_sliding_supports_match_the_rotated_axis_aligned_case(model, large, load):
    """A block on three sliding planes, pulled, then the whole problem turned: the answer must turn with it."""
    mesh = _block()
    turned = rotated_mesh(mesh, TURN)
    # an uneven pull (a shear part on the loaded face) so that the state is not homogeneous
    force = np.array([load, 0.15 * load, 0.0])
    straight = run_nonlinear_study(mesh, _study(force, large=large, model=model), {1: STEEL})
    oblique = run_nonlinear_study(turned, _study(TURN @ force, large=large, model=model), {1: STEEL})
    assert straight.provenance.constraints["n_oblique_nodes"] == 0
    assert oblique.provenance.constraints["n_oblique_nodes"] == len(np.unique(mesh.tris[np.isin(mesh.tri_face, (1, 3, 5))]))
    assert oblique.summary["n_free"] == straight.summary["n_free"]
    assert [s.value for s in oblique.steps] == [s.value for s in straight.steps]
    assert oblique.summary["iterations"] == straight.summary["iterations"]
    for a, b in zip(straight.steps, oblique.steps, strict=True):
        ua, ub = a.node_fields["displacement"], b.node_fields["displacement"]
        assert np.abs(ub - ua @ TURN.T).max() < ROTATED_TOL * np.abs(ua).max()
        ra, rb = a.node_fields["reaction_force"], b.node_fields["reaction_force"]
        assert np.abs(rb - ra @ TURN.T).max() < ROTATED_TOL * np.abs(ra).max()
        assert np.abs(b.elem_fields["plastic_strain_ip"] - a.elem_fields["plastic_strain_ip"]).max() < ROTATED_TOL
    if model != "svk":
        assert straight.summary["max_plastic_strain"] > 1e-3  # the comparison is made in the plastic range
    last = oblique.steps[-1]
    u, reaction = last.node_fields["displacement"], last.node_fields["reaction_force"]
    for face in (1, 3, 5):
        normal = plane_normal(turned, face)
        nodes = turned.face_nodes(face)
        assert np.abs(u[nodes] @ normal).max() < 1e-12 * np.abs(u).max()  # the nodes stay on their plane
        only = np.setdiff1d(nodes, np.concatenate([turned.face_nodes(f) for f in (1, 3, 5) if f != face]))
        tangential = reaction[only] - np.outer(reaction[only] @ normal, normal)
        assert np.abs(tangential).max() < 1e-9 * np.abs(reaction).max()  # a sliding plane pushes along its normal only
    off = np.setdiff1d(np.arange(turned.n_nodes), np.concatenate([turned.face_nodes(f) for f in (1, 3, 5)]))
    assert np.abs(reaction[off]).max() == 0.0
    assert oblique.summary["reaction_force"] == pytest.approx((-TURN @ force).tolist(), abs=1e-9 * load)
    per_support = np.array(oblique.summary["support_reactions"])
    assert per_support.sum(axis=0) == pytest.approx(oblique.summary["reaction_force"], abs=1e-9 * load)
    for k, face in enumerate((1, 3, 5)):  # each plane's share is along its own normal
        normal = plane_normal(turned, face)
        assert np.abs(per_support[k] - (per_support[k] @ normal) * normal).max() < 1e-9 * load
    assert {c.name: c.status for c in oblique.checks}["equilibrium"] == "pass"


def test_local_axes_reproduce_the_reduction_of_the_linear_path():
    """``K_local[free, free] = T^T K T``, ``f_local[free] = T^T f`` and ``u = u0 + T u_f``, in the order of ``T``."""
    mesh = rotated_mesh(_block(), TURN)
    constraints = build_constraints(mesh, _study((1.0, 0.0, 0.0), large=True))
    assert constraints.free_dofs is None and constraints.general_nodes.size > 0
    rng = np.random.default_rng(0)
    u = 1e-3 * rng.standard_normal(mesh.n_dof)
    k, f_int = tangent_and_force(mesh, {1: STEEL}, u, model="neo_hookean")
    solver = _Solver(mesh, {1: STEEL}, np.zeros(mesh.n_dof), None, None, "neo_hookean", NonlinearOptions(), None,
                     NewtonControls(), None, constraints=constraints)
    try:
        frame = solver.frame
        ev = solver.evaluate(frame.to_local(u), 0.0, tangent=True, clock=solver.timings)
        reduced = solver.k_ff.matrix(ev.blocks)
        reference = constraints.reduce_matrix(k)
        assert reduced.shape == reference.shape == (constraints.n_free, constraints.n_free)
        assert abs(reduced - reference).max() < REDUCTION_TOL * abs(reference).max()
        assert np.abs(ev.f_int[solver.free] - constraints.reduce_vector(f_int)).max() < REDUCTION_TOL * np.abs(f_int).max()
        u_f = rng.standard_normal(constraints.n_free)
        local = np.zeros(mesh.n_dof)
        local[solver.free] = u_f
        assert np.abs(frame.to_global(local) - constraints.expand(u_f, homogeneous=True)).max() < 1e-14
        assert np.abs(frame.to_local(frame.to_global(u)) - u).max() < 1e-15
    finally:
        solver.close()


def test_prescribed_displacement_beside_an_oblique_plane_grows_with_the_load_factor():
    """Mixed rows at one node (a prescribed global component and a sliding plane), against the linear path's solve."""
    mesh = rotated_mesh(_block(), TURN)
    pull = 2.0e-4
    study = StudySpec(
        name="pulled", type="nonlinear_static", materials=[assigned(STEEL)],
        supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5)),
                  Displacement(faces=faces(2), ux=pull)],
        loads=[ForceLoad(faces=faces(4), vector=(0.0, 0.0, 2.0e7))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=False, initial_increment=0.5, max_increment=0.5),
        solver=SolverOptions(extra={"nl_model": "linear_elastic"}),
    )
    constraints = build_constraints(mesh, study)
    assert np.abs(constraints.u0).max() > 0.0 and constraints.general_nodes.size > 0
    # the linear path: reduce, solve, expand, reactions
    k, _ = tangent_and_force(mesh, {1: STEEL}, np.zeros(mesh.n_dof), model="linear_elastic")
    f = assemble_loads(mesh, study, {1: STEEL})
    k_ff, f_f = constraints.reduce(k, f)
    u_ref = constraints.expand(spla.spsolve(k_ff.tocsc(), f_f)).reshape(-1, 3)
    r_ref = np.asarray(constraints.reactions(k, u_ref.reshape(-1), f)).reshape(-1, 3)

    result = run_nonlinear_study(mesh, study, {1: STEEL})
    assert [s.value for s in result.steps] == [0.5, 1.0] and result.summary["iterations"] == 2
    half, full = result.steps[0].node_fields, result.steps[1].node_fields
    assert np.abs(full["displacement"] - u_ref).max() < ROTATED_TOL * np.abs(u_ref).max()
    assert np.abs(full["reaction_force"] - r_ref).max() < ROTATED_TOL * np.abs(r_ref).max()
    assert np.abs(half["displacement"] - 0.5 * u_ref).max() < ROTATED_TOL * np.abs(u_ref).max()  # u0 times the load factor
    assert np.abs(full["displacement"][mesh.face_nodes(2), 0] - pull).max() < 1e-12 * pull
    assert np.abs(half["displacement"][mesh.face_nodes(2), 0] - 0.5 * pull).max() < 1e-12 * pull
    assert {c.name: c.status for c in result.checks}["equilibrium"] == "pass"


def test_the_driver_takes_constraints_or_fixed_dofs_but_not_both():
    mesh = _block()
    constraints = build_constraints(mesh, _study((1.0, 0.0, 0.0), large=False))
    f_ext = np.zeros(mesh.n_dof)
    with pytest.raises(InputError, match="either constraints or fixed_dofs"):
        solve_nonlinear(mesh, {1: STEEL}, f_ext=f_ext, fixed_dofs=np.arange(3), constraints=constraints, model="j2_small")
    # axis-aligned supports through the map give the same degrees of freedom as the plain lists
    supports = supports_from_constraints(constraints, mesh.n_dof)
    assert supports.frame is None and np.array_equal(supports.fixed, constraints.fixed_dofs)
    assert supports.n_free == constraints.n_free
    with pytest.raises(InputError, match="degrees of freedom"):
        supports_from_constraints(constraints, mesh.n_dof + 3)


def test_constraints_that_couple_nodes_are_refused():
    """The driver's local axes hold one node at a time; a map that ties two nodes together is not approximated."""
    mesh = rotated_mesh(_block(), TURN)
    constraints = build_constraints(mesh, _study((1.0, 0.0, 0.0), large=False))
    t = constraints.T.tolil()
    column = 0
    other = int(np.setdiff1d(np.arange(mesh.n_dof), t[:, column].nonzero()[0])[-1])
    t[other, column] = 0.5  # the first unknown now also moves a far node
    constraints.T = t.tocsr()
    with pytest.raises(NotSupportedError) as info:
        supports_from_constraints(constraints, mesh.n_dof)
    assert info.value.code == "multi_point_constraints"


def test_local_axes_must_be_orthonormal():
    with pytest.raises(InputError, match="not orthonormal"):
        NodalFrame(np.array([0]), np.array([[[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]), 4)


def _refused_as_coupled(constraints, n_dof: int) -> None:
    with pytest.raises(NotSupportedError) as info:
        supports_from_constraints(constraints, n_dof)
    assert info.value.code == "multi_point_constraints" and "one node at a time" in info.value.hint


def test_axis_aligned_constraints_that_couple_nodes_are_refused_too():
    """Without an oblique support the driver read only the lists of held dofs and never looked at ``T``: a map
    that tied two nodes went through as if it held single dofs."""
    mesh = _block()
    study = _study((1.0, 0.0, 0.0), large=False)
    constraints = build_constraints(mesh, study)
    assert constraints.general_nodes.size == 0 and constraints.free_dofs is not None
    assert supports_from_constraints(constraints, mesh.n_dof).frame is None  # the map as it was built is taken
    plain = constraints.T
    column = 0
    own = int(plain.tocsc()[:, [column]].nonzero()[0][0])
    far = int(np.setdiff1d(constraints.free_dofs, np.arange(3 * (own // 3), 3 * (own // 3) + 3))[-1])
    for row in (far, int(constraints.fixed_dofs[0])):  # the first unknown now also moves a free dof, or a held one
        t = plain.tolil()
        t[row, column] = 0.5
        constraints.T = t.tocsr()
        _refused_as_coupled(constraints, mesh.n_dof)
        listed = constraints.free_dofs
        constraints.free_dofs = None  # with the map's own list of unknowns or without it
        _refused_as_coupled(constraints, mesh.n_dof)
        constraints.free_dofs = listed
    # a column that is not a plain 1 is not a selection either
    constraints.T = sp.csr_array(plain * 2.0)
    _refused_as_coupled(constraints, mesh.n_dof)
    # unknowns that are single dofs, but not the ones the supports leave free, are a wrong map and not a coupling
    rows = constraints.free_dofs.copy()
    rows[0] = constraints.fixed_dofs[0]
    constraints.T = sp.csr_array((np.ones(rows.size), (rows, np.arange(rows.size))), shape=plain.shape)
    with pytest.raises(InputError, match="not the degrees of freedom"):
        supports_from_constraints(constraints, mesh.n_dof)
    # the same unknowns in another order are the same supports
    order = np.random.default_rng(0).permutation(plain.shape[1])
    constraints.T = sp.csr_array(plain.tocsc()[:, order])
    taken = supports_from_constraints(constraints, mesh.n_dof)
    assert taken.frame is None and np.array_equal(taken.fixed, constraints.fixed_dofs)


@pytest.mark.parametrize("oblique", [False, True], ids=["axis", "oblique"])
def test_constraints_with_a_tie_are_refused_until_the_driver_reduces_them(oblique):
    """A map composed with a relation between nodes (``fea.fem.mpc``) is not single-dof supports on either branch."""
    mesh = rotated_mesh(_block(), TURN) if oblique else _block()
    supports = build_constraints(mesh, _study((1.0, 0.0, 0.0), large=False))
    assert (supports.general_nodes.size > 0) == oblique
    loose = np.setdiff1d(np.arange(mesh.n_nodes), supports.constrained_nodes)
    follows, leads = int(loose[-1]), int(loose[0])
    weights = sp.csr_array(([1.0], ([0], [leads])), shape=(1, mesh.n_nodes))
    relation = NodeRelation(mesh.n_nodes, [follows], weights, [1.0], [mesh.nodes[follows] - mesh.nodes[leads]])
    tied = compose(supports, relation, mesh=mesh)
    assert tied.n_free == supports.n_free - 3 and tied.free_dofs is None
    _refused_as_coupled(tied, mesh.n_dof)
    with pytest.raises(NotSupportedError) as info:  # and so the driver refuses it
        solve_nonlinear(mesh, {1: STEEL}, f_ext=np.zeros(mesh.n_dof), constraints=tied, model="j2_small")
    assert info.value.code == "multi_point_constraints"
    # a composed map is refused as such, also when its relation is empty and T is the map of the supports
    nothing = NodeRelation(mesh.n_nodes, np.zeros(0, dtype=np.int64), sp.csr_array((0, mesh.n_nodes)), np.zeros(0), np.zeros((0, 3)))
    empty = compose(supports, nothing)
    assert abs(empty.T - supports.T).max() == 0.0
    _refused_as_coupled(empty, mesh.n_dof)
