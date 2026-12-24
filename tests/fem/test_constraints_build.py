"""Building constraints from supports: which dofs go, conflicts, duplicates, rigid-body motions, algebra."""

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.errors import InputError, NotSupportedError
from fea.core.mesh import Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import constraints as cons

SIZE = (2.0, 1.0, 0.5)


def ids(*face_ids):
    return {"by": "id", "ids": list(face_ids)}


def study(supports, type="static", **extra) -> StudySpec:
    return StudySpec(name="supports", type=type, materials=[{"material": "steel"}], supports=supports, **extra)


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def moved(mesh: Mesh, Q: np.ndarray, shift=(0.0, 0.0, 0.0)) -> Mesh:
    out = Mesh(mesh.nodes @ Q.T + np.asarray(shift), mesh.tets, mesh.tet_body, mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)
    out.validate()
    return out


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    return box_mesh(SIZE, (3, 2, 2))


@pytest.fixture(scope="module")
def tilted(mesh) -> tuple[Mesh, np.ndarray]:
    Q = rotation((1.0, 2.0, 3.0), 0.7)
    return moved(mesh, Q, (0.3, -0.2, 0.1)), Q


def random_symmetric(n: int, seed: int = 0) -> sp.csr_array:
    A = sp.random_array((n, n), density=0.02, rng=np.random.default_rng(seed), format="csr")
    K = (A + A.T + sp.eye_array(n) * n).tocsr()
    K.sort_indices()
    return K


# ------------------------------------------------------------------ which dofs
def test_fixed_removes_all_three_dofs(mesh):
    c = cons.build_constraints(mesh, study([{"kind": "fixed", "faces": ids(1)}]))
    nodes = mesh.face_nodes(1)
    want = np.sort(np.concatenate([3 * nodes, 3 * nodes + 1, 3 * nodes + 2]))
    assert np.array_equal(c.fixed_dofs, want) and not c.fixed_values.any()
    assert c.n_free == mesh.n_dof - 3 * nodes.size and c.n_constrained == 3 * nodes.size
    assert np.array_equal(c.free_dofs, np.setdiff1d(np.arange(mesh.n_dof), want))
    assert np.array_equal(c.constrained_nodes, nodes) and c.general_nodes.size == 0
    assert c.rigid_body_modes == 0 and c.n_duplicates == 0
    # T is a plain selection of the free dofs, in order
    assert c.T.nnz == c.n_free and np.array_equal(c.T.tocoo().row, c.free_dofs) and np.all(c.T.data == 1.0)


def test_displacement_sets_only_the_given_components(mesh):
    spec = study([{"kind": "fixed", "faces": ids(1)}, {"kind": "displacement", "faces": ids(2), "ux": "1 mm", "uz": -2.0e-4}])
    c = cons.build_constraints(mesh, spec)
    nodes = mesh.face_nodes(2)
    assert np.allclose(c.u0[3 * nodes], 1.0e-3, rtol=1e-15) and np.allclose(c.u0[3 * nodes + 2], -2.0e-4, rtol=1e-15)
    assert not c.u0[3 * nodes + 1].any()
    assert np.isin(3 * nodes + 1, c.free_dofs).all() and not np.isin(3 * nodes, c.free_dofs).any()
    u = c.expand(np.zeros(c.n_free))
    assert np.array_equal(u, c.u0)
    assert not c.expand(np.zeros(c.n_free), homogeneous=True).any()


def test_displacement_follows_its_amplitude(mesh):
    spec = study(
        [{"kind": "fixed", "faces": ids(1)}, {"kind": "displacement", "faces": ids(2), "ux": 2.0e-3, "amplitude": "ramp"}],
        amplitudes=[{"name": "ramp", "points": [(0.0, 0.0), (2.0, 1.0)]}],
    )
    dof = 3 * mesh.face_nodes(2)
    for time, factor in ((None, 1.0), (0.0, 0.0), (0.5, 0.25), (2.0, 1.0), (7.0, 1.0)):
        assert np.allclose(cons.build_constraints(mesh, spec, time=time).u0[dof], factor * 2.0e-3, rtol=1e-15, atol=0.0)


def test_frictionless_on_axis_planes_is_single_dof(mesh):
    c = cons.build_constraints(mesh, study([{"kind": "frictionless", "faces": ids(1, 3, 5)}]))
    want = np.unique(np.concatenate([3 * mesh.face_nodes(1), 3 * mesh.face_nodes(3) + 1, 3 * mesh.face_nodes(5) + 2]))
    assert np.array_equal(c.fixed_dofs, want)
    assert c.general_nodes.size == 0 and c.free_dofs is not None and c.rigid_body_modes == 0


def test_frictionless_on_a_tilted_plane_is_a_linear_constraint(tilted, mesh):
    tilt, Q = tilted
    spec = study([{"kind": "frictionless", "faces": ids(1, 3, 5)}])
    c = cons.build_constraints(tilt, spec)
    flat = cons.build_constraints(mesh, spec)
    assert c.free_dofs is None and c.fixed_dofs.size == 0
    assert np.array_equal(c.general_nodes, flat.constrained_nodes)
    assert c.n_free == flat.n_free and c.rigid_body_modes == 0  # the same number of constraints, only rotated
    gram = (c.T.T @ c.T).toarray()
    assert np.abs(gram - np.eye(c.n_free)).max() <= 1e-14  # orthonormal columns
    # any choice of the free unknowns keeps every face node on its plane
    u = c.expand(np.random.default_rng(3).standard_normal(c.n_free)).reshape(-1, 3)
    for face, axis in ((1, 0), (3, 1), (5, 2)):
        normal = -Q[:, axis]
        assert np.allclose(cons.plane_normal(tilt, face), normal, rtol=0.0, atol=1e-14)
        assert np.abs(u[tilt.face_nodes(face)] @ normal).max() <= 1e-14 * np.abs(u).max()
    # a node on all three planes is fully held, one on two planes slides along their common edge
    corner = np.intersect1d(np.intersect1d(tilt.face_nodes(1), tilt.face_nodes(3)), tilt.face_nodes(5))
    assert corner.size == 1 and c.T[3 * corner[0] : 3 * corner[0] + 3].nnz == 0
    edge = np.setdiff1d(np.intersect1d(tilt.face_nodes(1), tilt.face_nodes(3)), corner)
    block = c.T[3 * edge[0] : 3 * edge[0] + 3].toarray()
    direction = block[:, np.abs(block).sum(axis=0) > 0]
    assert direction.shape == (3, 1) and abs(abs(direction[:, 0] @ Q[:, 2]) - 1.0) <= 1e-14


def test_tilt_about_one_axis_mixes_both_kinds(mesh):
    tilt = moved(mesh, rotation((0.0, 0.0, 1.0), 0.4))
    c = cons.build_constraints(tilt, study([{"kind": "frictionless", "faces": ids(1, 3, 5)}]))
    oblique = np.union1d(tilt.face_nodes(1), tilt.face_nodes(3))
    assert np.array_equal(c.general_nodes, oblique)
    only_z = np.setdiff1d(tilt.face_nodes(5), oblique)
    assert np.array_equal(c.fixed_dofs, 3 * only_z + 2)  # the z = 0 face is still a single-dof constraint
    assert c.rigid_body_modes == 0


def test_frictionless_needs_a_planar_face():
    box = box_mesh((1.0, 1.0, 0.5), (1, 3, 1))
    radius, theta = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    curved = Mesh(np.column_stack([radius * np.cos(theta), radius * np.sin(theta), box.nodes[:, 2]]), box.tets, box.tet_body,
                  box.tris, box.tri_face, box.tri_tet, box.tri_local)
    with pytest.raises(NotSupportedError) as err:
        cons.build_constraints(curved, study([{"kind": "frictionless", "faces": ids(2)}]))
    assert err.value.code == "frictionless_not_planar" and err.value.details == {"face": 2}
    # the flat ends of the same body are fine: y0 is the plane y = 0, y1 the plane x = 0
    c = cons.build_constraints(curved, study([{"kind": "frictionless", "faces": ids(3, 4, 5)}]))
    assert c.general_nodes.size == 0 and c.rigid_body_modes == 0


# ------------------------------------------------------- conflicts, duplicates
def test_conflicting_supports_raise(mesh):
    spec = study([{"kind": "fixed", "faces": ids(1)}, {"kind": "displacement", "faces": ids(3), "ux": 1.0e-3}])
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, spec)
    shared = np.intersect1d(mesh.face_nodes(1), mesh.face_nodes(3))
    assert err.value.code == "conflicting_constraints" and err.value.hint
    assert err.value.details["supports"] == [0, 1] and err.value.details["n_nodes"] == shared.size
    assert set(err.value.details["nodes"]) == set(shared.tolist())


def test_conflict_on_a_tilted_plane(tilted):
    tilt, Q = tilted
    normal = -Q[:, 0]  # outward normal of face 1
    along = Q[:, 1] * 1.0e-3  # in the plane of face 1: compatible with sliding on it
    ok = study([{"kind": "frictionless", "faces": ids(1, 5)}, {"kind": "displacement", "faces": ids(3), **dict(zip(("ux", "uy", "uz"), along, strict=True))}])
    c = cons.build_constraints(tilt, ok)
    shared = np.intersect1d(tilt.face_nodes(1), tilt.face_nodes(3))
    assert c.n_duplicates >= shared.size  # the frictionless row repeats part of the prescribed displacement
    assert np.allclose(c.u0.reshape(-1, 3)[tilt.face_nodes(3)], along, rtol=0.0, atol=1e-17)
    off = normal * 1.0e-3  # pushes the shared edge through the frictionless plane
    bad = study([{"kind": "frictionless", "faces": ids(1, 5)}, {"kind": "displacement", "faces": ids(3), **dict(zip(("ux", "uy", "uz"), off, strict=True))}])
    with pytest.raises(InputError) as err:
        cons.build_constraints(tilt, bad)
    assert err.value.code == "conflicting_constraints" and err.value.details["n_nodes"] == shared.size


def test_repeated_supports_are_merged_and_counted(mesh):
    once = cons.build_constraints(mesh, study([{"kind": "fixed", "faces": ids(1, 3)}]))
    again = cons.build_constraints(mesh, study([{"kind": "fixed", "faces": ids(1)}, {"kind": "fixed", "faces": ids(1, 3)}]))
    shared = np.intersect1d(mesh.face_nodes(1), mesh.face_nodes(3))
    assert once.n_duplicates == 0  # one support: its faces' shared edge is not a repeat
    assert again.n_duplicates == 3 * mesh.face_nodes(1).size
    assert np.array_equal(once.fixed_dofs, again.fixed_dofs) and (once.T != again.T).nnz == 0
    # agreeing values on a shared edge are fine
    agree = cons.build_constraints(mesh, study([{"kind": "fixed", "faces": ids(1)}, {"kind": "displacement", "faces": ids(3), "ux": 0.0}]))
    assert agree.n_duplicates == shared.size


def test_build_is_deterministic(tilted):
    tilt, Q = tilted
    lift = dict(zip(("ux", "uy", "uz"), 1e-4 * Q[:, 2], strict=True))  # along the edge the two planes share
    spec = study([{"kind": "frictionless", "faces": ids(1, 3)}, {"kind": "displacement", "faces": ids(6), **lift}])
    a, b = cons.build_constraints(tilt, spec), cons.build_constraints(tilt, spec)
    assert np.array_equal(a.T.data, b.T.data) and np.array_equal(a.T.indices, b.T.indices) and np.array_equal(a.u0, b.u0)


# ----------------------------------------------------------- rigid-body modes
@pytest.mark.parametrize(
    ("supports", "free"),
    [
        ([], ["translation along x", "translation along y", "translation along z", "rotation about x", "rotation about y", "rotation about z"]),
        ([{"kind": "frictionless", "faces": ids(1)}], ["translation along y", "translation along z", "rotation about x"]),
        ([{"kind": "frictionless", "faces": ids(1, 3)}], ["translation along z"]),
        ([{"kind": "frictionless", "faces": ids(1, 2)}], ["translation along y", "translation along z", "rotation about x"]),
        # uy = 0 on the plane x = 0 still lets the part turn about a vertical axis lying in that plane
        ([{"kind": "displacement", "faces": ids(5), "uz": 0.0}, {"kind": "displacement", "faces": ids(1), "uy": 0.0}],
         ["translation along x", "rotation about z"]),
    ],
)
def test_free_rigid_body_motions_are_named(mesh, supports, free):
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, study(supports))
    assert err.value.code == "unconstrained" and err.value.hint
    assert err.value.details == {"rigid_body_modes": len(free), "free_motions": free}
    # a modal study may float: the same supports build, and report what is free
    c = cons.build_constraints(mesh, study(supports, type="modal"))
    assert c.rigid_body_modes == len(free) and c.free_motions == free and c.summary()["rigid_body_modes"] == len(free)
    assert cons.build_constraints(mesh, study(supports), require_restraint=False).rigid_body_modes == len(free)
    with pytest.raises(InputError):
        cons.build_constraints(mesh, study(supports, type="modal"), require_restraint=True)


@pytest.mark.parametrize(
    "supports",
    [
        [{"kind": "fixed", "faces": ids(4)}],
        [{"kind": "frictionless", "faces": ids(1, 3, 5)}],
        [{"kind": "frictionless", "faces": ids(2, 4, 6)}],
        [{"kind": "displacement", "faces": ids(5), "uz": 1e-3}, {"kind": "frictionless", "faces": ids(1, 3)}],
    ],
)
def test_held_models_pass(mesh, supports):
    assert cons.build_constraints(mesh, study(supports)).rigid_body_modes == 0


def test_free_motions_on_a_tilted_support(tilted):
    tilt, Q = tilted
    c = cons.build_constraints(tilt, study([{"kind": "frictionless", "faces": ids(1)}], type="modal"))
    assert c.rigid_body_modes == 3
    axis = Q[:, 0] if Q[np.abs(Q[:, 0]).argmax(), 0] > 0 else -Q[:, 0]
    assert c.free_motions[2] == f"rotation about ({axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f})"
    assert all(text.startswith("translation along (") for text in c.free_motions[:2])


def test_every_part_must_be_held():
    a = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    b = box_mesh((1.0, 1.0, 1.0), (1, 1, 1), origin=(1.0, 0.0, 0.0), body=2)
    two = Mesh(
        np.vstack([a.nodes, b.nodes]), np.vstack([a.tets, b.tets + a.n_nodes]), np.concatenate([a.tet_body, b.tet_body]),
        np.vstack([a.tris, b.tris + a.n_nodes]), np.concatenate([a.tri_face, b.tri_face + 6]),
        np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]), np.concatenate([a.tri_local, b.tri_local]),
    )
    two.validate()
    held_one = [{"kind": "fixed", "faces": ids(1)}]
    with pytest.raises(InputError) as err:
        cons.build_constraints(two, study(held_one))
    assert err.value.details["rigid_body_modes"] == 6 and err.value.details["free_motions"][0] == "body 2: translation along x"
    # a contact pair between the parts counts as holding the second one
    glued = study(held_one, contacts=[{"kind": "bonded", "faces_a": ids(2), "faces_b": ids(7)}])
    assert cons.build_constraints(two, glued).rigid_body_modes == 0
    both = [{"kind": "fixed", "faces": ids(1)}, {"kind": "frictionless", "faces": ids(8)}]
    with pytest.raises(InputError) as err:
        cons.build_constraints(two, study(both))
    assert err.value.details["free_motions"] == ["body 2: translation along y", "body 2: translation along z", "body 2: rotation about x"]


# -------------------------------------------------------------------- algebra
@pytest.mark.parametrize("kind", ["axis", "tilted"])
def test_reduce_matches_the_dense_definition(mesh, tilted, kind):
    m, Q = (mesh, np.eye(3)) if kind == "axis" else tilted
    push = dict(zip(("ux", "uy", "uz"), -1e-3 * Q[:, 2], strict=True))  # along the edge the two planes share
    spec = study([{"kind": "frictionless", "faces": ids(1, 3)}, {"kind": "displacement", "faces": ids(6), **push}])
    c = cons.build_constraints(m, spec)
    assert (c.free_dofs is not None) == (kind == "axis") and c.u0.any()
    K = random_symmetric(m.n_dof)
    f = np.random.default_rng(1).standard_normal(m.n_dof)
    K_ff, f_f = c.reduce(K, f)
    T = c.T.toarray()
    want_K, want_f = T.T @ K.toarray() @ T, T.T @ (f - K @ c.u0)
    assert K_ff.shape == (c.n_free, c.n_free) and K_ff.format == "csr" and K_ff.has_sorted_indices
    assert np.abs(K_ff.toarray() - want_K).max() <= 1e-13 * np.abs(want_K).max()
    assert np.abs(f_f - want_f).max() <= 1e-13 * np.abs(want_f).max()
    assert abs(K_ff - K_ff.T).max() == 0.0  # exactly symmetric
    assert np.array_equal(c.reduce_vector(f), T.T @ f) or np.allclose(c.reduce_vector(f), T.T @ f, rtol=1e-14, atol=1e-14)
    # the potential energy of u = u0 + T q is the reduced one plus a constant: the reduced solve is the constrained minimum
    q = np.linalg.solve(K_ff.toarray(), f_f)
    u = c.expand(q)
    assert np.abs(T.T @ (K @ u - f)).max() <= 1e-10 * np.abs(f).max()
    # the selection path and the general path agree
    general = dataclasses.replace(c, free_dofs=None)
    K_gen, f_gen = general.reduce(K, f)
    assert np.abs((K_gen - K_ff).toarray()).max() <= 1e-13 * np.abs(want_K).max() and np.allclose(f_gen, f_f, rtol=1e-13, atol=1e-13)


def test_reduce_keeps_the_matrix_class_and_checks_shapes(mesh, tilted):
    spec = study([{"kind": "frictionless", "faces": ids(1, 3, 5)}])
    f = np.ones(mesh.n_dof)
    for m in (mesh, tilted[0]):
        c = cons.build_constraints(m, spec)
        K = random_symmetric(m.n_dof)
        for make in (sp.csr_array, sp.csr_matrix, sp.csc_array, sp.coo_matrix):
            K_ff, _ = c.reduce(make(K), f)
            assert K_ff.format == "csr" and K_ff.has_sorted_indices
            assert isinstance(K_ff, sp.spmatrix) == isinstance(make(K), sp.spmatrix)
        M_ff = c.reduce_matrix(K, symmetric=False)
        assert np.abs((M_ff - c.reduce_matrix(K)).toarray()).max() <= 1e-12 * abs(K).max()
        with pytest.raises(InputError):
            c.reduce(K[:-3, :-3], f[:-3])
        with pytest.raises(InputError):
            c.reduce(K, f[:-1])
        with pytest.raises(InputError):
            c.reduce(K.toarray(), f)
        with pytest.raises(InputError):
            c.expand(np.zeros(c.n_free + 1))


def test_expand_handles_blocks_of_vectors(tilted):
    tilt, _ = tilted
    c = cons.build_constraints(tilt, study([{"kind": "fixed", "faces": ids(1)}, {"kind": "displacement", "faces": ids(2), "ux": 1e-3}]))
    block = np.random.default_rng(5).standard_normal((c.n_free, 4))
    full = c.expand(block)
    assert full.shape == (tilt.n_dof, 4)
    for j in range(4):
        assert np.array_equal(full[:, j], c.expand(block[:, j]))
    assert np.array_equal(c.expand(block, homogeneous=True), full - c.u0[:, None])


# ------------------------------------------------------------------ reactions
@pytest.mark.parametrize("kind", ["axis", "tilted"])
def test_reactions_keep_only_constrained_directions(mesh, tilted, kind):
    m = mesh if kind == "axis" else tilted[0]
    spec = study([{"kind": "frictionless", "faces": ids(1)}, {"kind": "frictionless", "faces": ids(3)}, {"kind": "fixed", "faces": ids(6)}])
    c = cons.build_constraints(m, spec)
    K = random_symmetric(m.n_dof)
    rng = np.random.default_rng(2)
    u, f = rng.standard_normal(m.n_dof), rng.standard_normal(m.n_dof)
    raw = cons.reactions(K, u, f)
    assert raw.shape == (m.n_nodes, 3) and np.array_equal(raw.ravel(), K @ u - f)
    r = c.reactions(K, u, f)
    assert np.array_equal(r, cons.reactions(K, u, f, c))
    away = np.setdiff1d(np.arange(m.n_nodes), c.constrained_nodes)
    assert not r[away].any()  # exactly zero away from the supports
    assert np.abs(c.T.T @ r.ravel()).max() <= 1e-12 * np.abs(raw).max()  # nothing left along free directions
    T = c.T.toarray()
    assert np.allclose(r.ravel(), (np.eye(m.n_dof) - T @ T.T) @ raw.ravel(), rtol=1e-12, atol=1e-12 * np.abs(raw).max())
    # per support: adds up to the total, and a frictionless support only pushes along its normal
    per = c.support_reactions(r)
    assert per.shape == (3, 3) and np.abs(per.sum(axis=0) - r.sum(axis=0)).max() <= 1e-12 * np.abs(r).max() * m.n_nodes
    for k, face in ((0, 1), (1, 3)):
        normal = cons.plane_normal(m, face)
        assert np.abs(per[k] - (per[k] @ normal) * normal).max() <= 1e-12 * np.abs(per).max()
    # per face: plain sums over the face's nodes; shared edges count in each face
    by_face = cons.face_reactions(m, r, [1, 3, 6])
    assert set(by_face) == {1, 3, 6} and np.array_equal(by_face[6], r[m.face_nodes(6)].sum(axis=0))
    union = cons.reaction_total(m, r, [1, 3, 6])
    assert np.abs(union - r.sum(axis=0)).max() <= 1e-12 * np.abs(r).max() * m.n_nodes
    assert np.array_equal(cons.reaction_total(m, r), r.sum(axis=0))


# --------------------------------------------------------------------- errors
def test_bad_supports(mesh):
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, study([{"kind": "fixed", "faces": {"by": "extreme", "direction": (0, 0, -1)}}]))
    assert err.value.code == "unresolved_selector"
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, study([{"kind": "fixed", "faces": ids()}]))
    assert err.value.code == "no_faces"
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, study([{"kind": "displacement", "faces": ids(1)}]))
    assert err.value.code == "empty_support"
