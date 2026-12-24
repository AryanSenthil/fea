"""Supports and reactions: cases from the independent review of 2026-12-22 (findings 5 to 10).

The reference for the rigid-body count is the reduced stiffness itself: the number of its zero eigenvalues
(dense, on small meshes) is the number of motions the supports leave free.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import StudySpec
from fea.core.testing import box_mesh, tet4_to_tet10
from fea.fem import constraints as cons
from fea.fem.assembly import assemble_stiffness

STEEL = {1: get_material("steel"), 2: get_material("steel")}
#: An eigenvalue of the reduced stiffness below this fraction of the largest one is a free motion.
ZERO_EIGENVALUE = 1e-9


def ids(*face_ids):
    return {"by": "id", "ids": list(face_ids)}


def study(supports, type="static", **extra) -> StudySpec:
    return StudySpec(name="supports", type=type, materials=[{"material": "steel"}], supports=supports, **extra)


def solid(points, tet4, face_of=None, tet_body=None) -> Mesh:
    """A TET10 mesh from corner points and 4-node tetrahedra (made right-handed); ``face_of(corner points of
    the boundary triangles (n, 3, 3))`` gives their face ids (default: all 1)."""
    points, tet4 = np.asarray(points, dtype=np.float64), np.array(tet4, dtype=np.int64)
    x = points[tet4]
    flip = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) < 0
    tet4[flip] = tet4[flip][:, [0, 2, 1, 3]]
    nodes, tets = tet4_to_tet10(points, tet4)
    tris, tri_tet, tri_local = boundary_tris(tets)
    tri_face = np.ones(len(tris), dtype=np.int32) if face_of is None else np.asarray(face_of(nodes[tris[:, :3]]), dtype=np.int32)
    body = np.ones(len(tets), dtype=np.int32) if tet_body is None else np.asarray(tet_body, dtype=np.int32)
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=body, tris=tris, tri_face=tri_face, tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def zero_eigenvalues(mesh: Mesh, c: cons.Constraints) -> int:
    """Free motions seen by the reduced stiffness itself."""
    w = np.linalg.eigvalsh(c.reduce_matrix(assemble_stiffness(mesh, STEEL)).toarray())
    return int((w < ZERO_EIGENVALUE * w.max()).sum())


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def moved(mesh: Mesh, Q: np.ndarray) -> Mesh:
    out = Mesh(mesh.nodes @ Q.T, mesh.tets, mesh.tet_body, mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)
    out.validate()
    return out


# --------------------------------------------------------------------------- the count against the stiffness
@pytest.mark.parametrize(
    "supports",
    [
        [],
        [{"kind": "frictionless", "faces": ids(1)}],
        [{"kind": "frictionless", "faces": ids(1, 3)}],
        [{"kind": "frictionless", "faces": ids(1, 3, 5)}],
        [{"kind": "fixed", "faces": ids(4)}],
        [{"kind": "displacement", "faces": ids(5), "uz": 0.0}, {"kind": "displacement", "faces": ids(1), "uy": 0.0}],
    ],
)
@pytest.mark.parametrize("tilt", [None, ((1.0, 2.0, 3.0), 0.7)], ids=["axis", "tilted"])
def test_free_motion_count_is_the_null_space_of_the_reduced_stiffness(supports, tilt):
    mesh = box_mesh((2.0, 1.0, 0.5), (2, 1, 1))
    if tilt is not None:
        mesh = moved(mesh, rotation(*tilt))
    c = cons.build_constraints(mesh, study(supports), require_restraint=False)
    assert c.rigid_body_modes == zero_eigenvalues(mesh, c) == len(c.free_motions)


# --------------------------------------------------------------------------- finding 5
def test_rigid_body_check_counts_only_directions_the_map_removes():
    """Finding 5. A face on the plane x + 1e-6 y = 0 with ux = uz = 0 and a frictionless support: the support
    row is 1e-6 away from the ux row, the elimination merges the two (``RANK_TOL``), so y is free in the map.
    The check used to count the merged row as a hold on y and let a singular stiffness through."""
    eps = 1e-6
    points = [(0.0, 0.0, 0.0), (-eps, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]
    mesh = solid(points, [[0, 1, 2, 3]], lambda x: np.where(np.abs(x[..., 0] + eps * x[..., 1]).max(axis=1) < 1e-12, 1, 2))
    spec = study([{"kind": "displacement", "faces": ids(1), "ux": 0.0, "uz": 0.0}, {"kind": "frictionless", "faces": ids(1)}])
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, spec)
    assert err.value.code == "unconstrained" and err.value.details["free_motions"] == ["translation along y"]
    assert err.value.details["n_near_parallel_nodes"] == 6 and "nearly parallel" in err.value.hint
    c = cons.build_constraints(mesh, spec, require_restraint=False)
    assert c.rigid_body_modes == 1 == zero_eigenvalues(mesh, c)
    assert c.n_free == 30 - 2 * 6 and c.n_duplicates == 6  # two directions held at each of the six face nodes
    # the merged rows are told apart from a plain repeat of the same support
    np.testing.assert_array_equal(c.near_parallel_nodes, mesh.face_nodes(1))
    assert c.summary()["n_near_parallel_nodes"] == 6
    twice = study([{"kind": "frictionless", "faces": ids(1)}, {"kind": "frictionless", "faces": ids(1)}], type="modal")
    repeat = cons.build_constraints(mesh, twice)
    assert repeat.n_duplicates == 6 and repeat.near_parallel_nodes.size == 0
    # a plane that is clearly tilted holds y through the same pair of supports
    eps = 1e-3
    points[1] = (-eps, 1.0, 0.0)
    clear = solid(points, [[0, 1, 2, 3]], lambda x: np.where(np.abs(x[..., 0] + eps * x[..., 1]).max(axis=1) < 1e-12, 1, 2))
    c = cons.build_constraints(clear, spec)
    assert c.rigid_body_modes == 0 == zero_eigenvalues(clear, c) and c.n_free == 30 - 3 * 6
    assert c.near_parallel_nodes.size == 0 and c.n_duplicates == 0


# --------------------------------------------------------------------------- finding 6
def far_face(x: np.ndarray) -> np.ndarray:
    """Face 1 is the face x + y + z = 1 of the first tetrahedron; everything else is face 2."""
    return np.where(np.abs(x.sum(axis=2) - 1.0).max(axis=1) < 1e-12, 1, 2)


VERTEX = ([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)], [[0, 1, 2, 3], [0, 4, 5, 6]])
EDGE = ([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0)], [[0, 1, 2, 3], [0, 3, 4, 5]])  # share 0-3 along z


@pytest.mark.parametrize(("shape", "free"), [(VERTEX, 3), (EDGE, 1)], ids=["vertex", "edge"])
def test_a_part_that_hangs_on_a_point_or_an_edge_is_free_to_turn(shape, free):
    """Finding 6: two tetrahedra that share one vertex (or one edge); the far face of the first is fixed.
    Shared nodes used to make them one rigid group, and the singular stiffness went through."""
    mesh = solid(*shape, far_face, tet_body=[1, 2])
    held = [{"kind": "fixed", "faces": ids(1)}]
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, study(held))
    assert err.value.code == "unconstrained" and err.value.details["rigid_body_modes"] == free
    motions = err.value.details["free_motions"]
    words = "body 2, a part of 1 element(s) joined to the rest only at a point or along an edge: rotation about "
    assert all(m.startswith(words) for m in motions)
    if free == 1:
        assert motions[0].endswith("rotation about z")  # the shared edge
    c = cons.build_constraints(mesh, study(held), require_restraint=False)
    assert c.rigid_body_modes == free == zero_eigenvalues(mesh, c) == len(c.free_motions)
    # nothing held at all: six motions of the whole, plus the turning of the second part
    loose = cons.build_constraints(mesh, study([], type="modal"))
    assert loose.rigid_body_modes == 6 + free == zero_eigenvalues(mesh, loose) == len(loose.free_motions)
    # a contact pair between the two parts counts as joining them (the optimistic rule for contacts)
    glued = study(held, contacts=[{"kind": "bonded", "faces_a": ids(1), "faces_b": ids(2)}])
    assert cons.build_constraints(mesh, glued).rigid_body_modes == 0


def chain(n: int) -> Mesh:
    """``n`` tetrahedra in a row along z, each joined to the next at one corner only."""
    points = [(0.0, 0.0, float(k)) for k in range(n + 1)]
    points += [(1.0, 0.0, float(k)) for k in range(n)] + [(0.0, 1.0, float(k)) for k in range(n)]
    return solid(points, [[k, n + 1 + k, 2 * n + 1 + k, k + 1] for k in range(n)], tet_body=np.arange(1, n + 1))


def test_a_chain_of_parts_joined_at_corners_turns_at_every_joint(monkeypatch):
    mesh = chain(5)
    steel = {b: get_material("steel") for b in range(1, 6)}
    loose = cons.build_constraints(mesh, study([], type="modal"))
    w = np.linalg.eigvalsh(loose.reduce_matrix(assemble_stiffness(mesh, steel)).toarray())
    assert loose.rigid_body_modes == 6 + 3 * 4 == int((w < ZERO_EIGENVALUE * w.max()).sum()) == len(loose.free_motions)
    # the dense test has a limit; past it the mesh is refused, not passed
    monkeypatch.setattr(cons, "MAX_JOINED_PARTS", 4)
    with pytest.raises(InputError) as err:
        cons.build_constraints(mesh, study([], type="modal"))
    assert err.value.code == "loose_parts" and err.value.details["n_parts"] == 5


def test_a_curved_shared_edge_holds_as_the_stiffness_says():
    """Three nodes of a curved edge are not in line, so the two parts cannot turn against each other: the
    stiffness has no zero eigenvalue there, and the count follows it."""
    straight = solid(*EDGE, far_face, tet_body=[1, 2])
    shared = np.intersect1d(straight.tets[0], straight.tets[1])
    middle = shared[np.argmin(np.abs(straight.nodes[shared, 2] - 0.5))]
    assert shared.size == 3 and np.allclose(straight.nodes[middle], (0.0, 0.0, 0.5))
    nodes = straight.nodes.copy()
    nodes[middle] += (0.1, -0.1, 0.0)
    curved = Mesh(nodes, straight.tets, straight.tet_body, straight.tris, straight.tri_face, straight.tri_tet, straight.tri_local)
    curved.validate()
    held = study([{"kind": "fixed", "faces": ids(1)}])
    assert cons.build_constraints(straight, held, require_restraint=False).rigid_body_modes == 1
    c = cons.build_constraints(curved, held)
    assert c.rigid_body_modes == 0 == zero_eigenvalues(curved, c)


def random_assembly(rng) -> Mesh:
    """Two to five tetrahedra on random points: joined through faces, edges, corners or not at all (they may
    overlap, which the stiffness does not mind). Every boundary triangle is its own face."""
    while True:
        points = rng.random((int(rng.integers(5, 10)), 3))
        subsets = list(itertools.combinations(range(len(points)), 4))
        tet4 = np.array([subsets[i] for i in rng.permutation(len(subsets))[: int(rng.integers(2, 6))]], dtype=np.int64)
        x = points[tet4]
        volume = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0
        faces = np.sort(tet4[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]], axis=2).reshape(-1, 3)
        if np.abs(volume).min() < 0.01 or np.unique(faces, axis=0, return_counts=True)[1].max() > 2:
            continue
        used = np.unique(tet4)
        return solid(points[used], np.searchsorted(used, tet4), lambda x: np.arange(1, len(x) + 1), tet_body=np.arange(1, len(tet4) + 1))


@pytest.mark.parametrize("seed", range(4))
def test_free_motion_count_of_random_assemblies_is_the_null_space_of_the_stiffness(seed):
    """Findings 5 and 6 together: 15 random assemblies per seed with random supports on random triangles."""
    rng = np.random.default_rng(seed)
    steel = {b: get_material("steel") for b in range(1, 6)}
    several = 0
    for _ in range(15):
        mesh = random_assembly(rng)
        supports = []
        for face in rng.permutation(len(mesh.tris))[: int(rng.integers(0, 4))] + 1:
            kind = str(rng.choice(["fixed", "frictionless", "displacement", "displacement"]))
            item = {"kind": kind, "faces": ids(int(face))}
            if kind == "displacement":
                item.update({str(name): 0.0 for name in rng.permutation(["ux", "uy", "uz"])[: int(rng.integers(1, 4))]})
            supports.append(item)
        c = cons.build_constraints(mesh, study(supports, type="modal"))
        w = np.linalg.eigvalsh(c.reduce_matrix(assemble_stiffness(mesh, steel)).toarray())
        assert c.rigid_body_modes == int((w < ZERO_EIGENVALUE * w.max()).sum()) == len(c.free_motions)
        several += c.rigid_body_modes not in (0, 6)
    assert several >= 3  # the draw is not all "held" or "one loose body"


def test_parts_joined_through_a_face_are_one_rigid_piece():
    """Two tetrahedra that share a face, and two bodies that share a whole interface, need one support."""
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)]
    pair = solid(points, [[0, 1, 2, 3], [0, 1, 2, 4]], lambda x: np.where((x[..., 2] > -1e-12).all(axis=1) & (np.abs(x.sum(axis=2) - 1.0).max(axis=1) < 1e-12), 1, 2),
                 tet_body=[1, 2])
    c = cons.build_constraints(pair, study([{"kind": "fixed", "faces": ids(1)}]))
    assert c.rigid_body_modes == 0 == zero_eigenvalues(pair, c)
    box = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    box.tet_body[:] = np.where(box.nodes[box.tets[:, :4], 0].mean(axis=1) < 1.0, 1, 2)
    c = cons.build_constraints(box, study([{"kind": "fixed", "faces": ids(1)}]))
    assert c.rigid_body_modes == 0 == zero_eigenvalues(box, c)


# --------------------------------------------------------------------------- finding 7
@pytest.mark.parametrize("support", ["fixed", "oblique"])
def test_nodes_in_no_element_are_held_not_left_as_unknowns(support, caplog):
    """Finding 7: an extra node that no element uses kept three unknowns with no stiffness (three empty rows)."""
    box = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    if support == "oblique":
        box = moved(box, rotation((1.0, 2.0, 3.0), 0.7))
        supports = [{"kind": "frictionless", "faces": ids(1, 3, 5)}]
    else:
        supports = [{"kind": "fixed", "faces": ids(1)}]
    mesh = Mesh(np.vstack([box.nodes, [[5.0, 5.0, 5.0]]]), box.tets, box.tet_body, box.tris, box.tri_face, box.tri_tet, box.tri_local)
    mesh.validate()
    extra = mesh.n_nodes - 1
    with caplog.at_level(logging.WARNING, logger="fea.fem.constraints"):
        c = cons.build_constraints(mesh, study(supports))
    assert "belong to no element" in caplog.text
    reference = cons.build_constraints(box, study(supports))
    np.testing.assert_array_equal(c.unused_nodes, [extra])
    assert c.summary()["n_unused_nodes"] == 1 and reference.summary()["n_unused_nodes"] == 0
    assert c.n_free == reference.n_free and c.n_constrained == reference.n_constrained + 3
    assert c.rigid_body_modes == 0

    K = assemble_stiffness(mesh, STEEL)
    K_ff, f_f = c.reduce(K, np.zeros(mesh.n_dof))
    assert (np.diff(K_ff.indptr) > 0).all() and np.linalg.eigvalsh(K_ff.toarray()).min() > 0.0
    # the same answer as the mesh without the extra node, and nothing at the extra node
    rng = np.random.default_rng(1)
    f = rng.standard_normal(box.n_dof)
    f_padded = np.r_[f, np.zeros(3)]
    A, b = c.reduce(K, f_padded)
    u = c.expand(np.linalg.solve(A.toarray(), b))
    A0, b0 = reference.reduce(assemble_stiffness(box, STEEL), f)
    u0 = reference.expand(np.linalg.solve(A0.toarray(), b0))
    np.testing.assert_allclose(u[: box.n_dof], u0, rtol=1e-12, atol=1e-12 * np.abs(u0).max())
    assert not u[3 * extra :].any()
    reaction = c.reactions(K, u, f_padded)
    assert reaction.shape == (mesh.n_nodes, 3) and not reaction[extra].any()
    np.testing.assert_allclose(reaction.sum(axis=0), -f.reshape(-1, 3).sum(axis=0), atol=1e-9 * np.abs(f).sum())


# --------------------------------------------------------------------------- finding 8
def test_two_values_for_one_dof_conflict_at_an_oblique_node_as_they_do_elsewhere():
    """Finding 8: uz = 0 and uz = 1e-11 on a face that also has ux = 0.01. Without an oblique row this was
    refused; with one (a tilted frictionless support on the same face) the 0.01 set the tolerance and it passed."""
    box = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    two_values = [{"kind": "displacement", "faces": ids(6), "ux": 0.01}, {"kind": "displacement", "faces": ids(6), "uz": 0.0},
                  {"kind": "displacement", "faces": ids(6), "uz": 1e-11}]
    with pytest.raises(InputError) as plain:
        cons.build_constraints(box, study(two_values), require_restraint=False)
    tilted = moved(box, rotation((1.0, 0.0, 0.0), 0.3))  # the z1 face now has the normal (0, -sin 0.3, cos 0.3)
    with pytest.raises(InputError) as oblique:
        cons.build_constraints(tilted, study([*two_values, {"kind": "frictionless", "faces": ids(6)}]), require_restraint=False)
    for err in (plain, oblique):
        assert err.value.code == "conflicting_constraints"
        assert err.value.details["supports"] == [1, 2] and err.value.details["n_nodes"] == len(box.face_nodes(6))
    # the same rule for a value against the plane: uy = 0 and uz = 1e-11 do not lie in the plane of the support,
    # and whether ux = 0.01 is also prescribed there must make no difference
    off_plane = [{"kind": "frictionless", "faces": ids(6)}, {"kind": "displacement", "faces": ids(6), "uy": 0.0, "uz": 1e-11}]
    for more in ([], [{"kind": "displacement", "faces": ids(6), "ux": 0.01}]):
        with pytest.raises(InputError) as err:
            cons.build_constraints(tilted, study([*off_plane, *more]), require_restraint=False)
        assert err.value.code == "conflicting_constraints"
    # values that lie in the plane fit, however different their sizes
    slide = 1e-11
    in_plane = [{"kind": "frictionless", "faces": ids(6)}, {"kind": "displacement", "faces": ids(6), "ux": 0.01},
                {"kind": "displacement", "faces": ids(6), "uy": slide * np.cos(0.3), "uz": slide * np.sin(0.3)}]
    c = cons.build_constraints(tilted, study(in_plane), require_restraint=False)
    np.testing.assert_allclose(c.u0.reshape(-1, 3)[tilted.face_nodes(6)], [[0.01, slide * np.cos(0.3), slide * np.sin(0.3)]] * 9,
                               rtol=1e-12, atol=1e-24)
    # values that agree are merged, at an oblique node too
    same = [{"kind": "displacement", "faces": ids(6), "ux": 0.01}, {"kind": "displacement", "faces": ids(6), "uz": 0.0},
            {"kind": "displacement", "faces": ids(6), "uz": 0.0}, {"kind": "frictionless", "faces": ids(6)}]
    c = cons.build_constraints(tilted, study(same), require_restraint=False)
    nodes = tilted.face_nodes(6)
    assert c.n_duplicates == len(nodes)
    u0 = c.u0.reshape(-1, 3)[nodes]
    normal = np.array([0.0, -np.sin(0.3), np.cos(0.3)])
    np.testing.assert_allclose(u0[:, 0], 0.01, rtol=1e-12)
    np.testing.assert_allclose(u0[:, 2], 0.0, atol=1e-17)
    np.testing.assert_allclose(u0 @ normal, 0.0, atol=1e-17)


@pytest.mark.parametrize("seed", range(3))
def test_supports_that_fit_each_other_are_never_refused(seed):
    """The row-by-row tolerance of finding 8 must not turn round-off into a conflict. A box turned by a random
    angle (1e-8.5 to 1 rad) with frictionless supports on one or two faces and displacement supports (random
    faces, components, repeats) that all prescribe parts of one displacement u* lying in the frictionless
    planes: u = u* meets every row. Sets in which two directions are close to parallel are left out (there the
    module merges the directions by design and then asks the values to agree)."""
    rng = np.random.default_rng(seed)
    box = box_mesh((1.0, 0.7, 0.4), (1, 1, 1))
    tried = 0
    while tried < 40:
        axis = rng.standard_normal(3)
        mesh = moved(box, rotation(axis, 10.0 ** rng.uniform(-8.5, 0.0)))
        planes = [[1], [3], [5], [1, 3], [3, 5], [1, 5], [2, 4], [1, 6]][int(rng.integers(0, 8))]
        normals = []
        for face in planes:  # the direction build_constraints uses for the face
            n = cons.plane_normal(mesh, face)
            ax = int(np.argmax(np.abs(n)))
            normals.append(np.eye(3)[ax] if np.all(np.abs(np.delete(n, ax)) <= cons.AXIS_ALIGNED_TOL) else n)
        v = np.cross(normals[0], normals[1]) if len(planes) == 2 else rng.standard_normal(3)
        u_star = 10.0 ** rng.uniform(-12.0, 0.0) * v / np.linalg.norm(v)
        for n in normals:
            u_star = u_star - (u_star @ n) * n
        faces = [int(rng.integers(1, 7)) for _ in range(int(rng.integers(1, 5)))]
        picks = [rng.permutation(3)[: int(rng.integers(1, 4))] for _ in faces]

        def supports(u, faces=faces, picks=picks, planes=planes):
            out = [{"kind": "frictionless", "faces": ids(*planes)}]
            out += [{"kind": "displacement", "faces": ids(f), **{("ux", "uy", "uz")[c]: float(u[c]) for c in pick}}
                    for f, pick in zip(faces, picks, strict=True)]
            return out

        if cons.build_constraints(mesh, study(supports(np.zeros(3)), type="modal")).near_parallel_nodes.size:
            continue
        tried += 1
        c = cons.build_constraints(mesh, study(supports(u_star), type="modal"))  # must not raise
        held = np.flatnonzero(np.diff(c.T.tocsr().indptr).reshape(-1, 3).sum(axis=1) == 0)  # nodes with no free direction
        np.testing.assert_allclose(c.u0.reshape(-1, 3)[held], np.broadcast_to(u_star, (held.size, 3)), rtol=0.0,
                                   atol=1e-9 * np.linalg.norm(u_star))


# --------------------------------------------------------------------------- finding 9
def test_reactions_take_one_vector_and_do_not_broadcast():
    """Finding 9: a column u (30, 1) with a flat f (30,) used to broadcast to 30 x 30 and return (300, 3)."""
    K = sp.identity(30, format="csr")
    f = np.zeros(30)
    f[0] = 1.0
    want = np.zeros((10, 3))
    want[0, 0] = -1.0
    for u, load in ((np.zeros(30), f), (np.zeros((30, 1)), f), (np.zeros(30), f[:, None]), (np.zeros((30, 1)), f[:, None])):
        np.testing.assert_array_equal(cons.reactions(K, u, load), want)
    for u, load in ((np.zeros((30, 2)), f), (np.zeros(29), f), (np.zeros(30), f[:29]), (np.zeros((10, 3)), f), (np.zeros(30), np.zeros((30, 2)))):
        with pytest.raises(InputError) as err:
            cons.reactions(K, u, load)
        assert err.value.code == "bad_vector"
    # the column that ``expand`` returns for a block of one vector goes straight in
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    c = cons.build_constraints(mesh, study([{"kind": "fixed", "faces": ids(1)}]))
    stiffness = assemble_stiffness(mesh, STEEL)
    load = np.random.default_rng(2).standard_normal(mesh.n_dof)
    A, b = c.reduce(stiffness, load)
    column = c.expand(np.linalg.solve(A.toarray(), b)[:, None])
    assert column.shape == (mesh.n_dof, 1)
    reaction = c.reactions(stiffness, column, load)
    np.testing.assert_array_equal(reaction, c.reactions(stiffness, column[:, 0], load))
    # the sums over faces and supports take that array (or the same numbers flat) and nothing of another size:
    # the (300, 3) array that used to come back summed to -30 N without a word
    total = cons.reaction_total(mesh, reaction)
    np.testing.assert_array_equal(cons.reaction_total(mesh, reaction.ravel()), total)
    np.testing.assert_allclose(c.support_reactions(reaction.ravel()).sum(axis=0), total, atol=1e-9 * np.abs(reaction).max())
    wrong = np.ones((10 * mesh.n_nodes, 3))
    for call in (lambda: cons.reaction_total(mesh, wrong), lambda: cons.reaction_total(mesh, wrong, [1]),
                 lambda: cons.face_reactions(mesh, wrong, [1]), lambda: c.support_reactions(wrong),
                 lambda: cons.reaction_total(mesh, reaction[:-1])):
        with pytest.raises(InputError) as err:
            call()
        assert err.value.code == "bad_vector"


# --------------------------------------------------------------------------- finding 10
def test_reduce_keeps_a_matrix_that_is_not_symmetric_when_told_so():
    """Finding 10: with an oblique support ``reduce`` always made the reduced matrix symmetric. Dense reference:
    solve T^T A T x = T^T f."""
    box = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    mesh = moved(box, rotation((0.0, 0.0, 1.0), np.pi / 4))  # the x0 face normal becomes (-1, -1, 0) / sqrt(2)
    c = cons.build_constraints(mesh, study([{"kind": "frictionless", "faces": ids(1)}]), require_restraint=False)
    assert c.general_nodes.size == len(mesh.face_nodes(1))
    n = mesh.n_dof
    rng = np.random.default_rng(0)
    A = sp.csr_array(4.0 * np.eye(n) + 0.5 * rng.standard_normal((n, n)))
    f = rng.standard_normal(n)
    T = c.T.toarray()
    want = np.linalg.solve(T.T @ A.toarray() @ T, T.T @ f)

    A_ff, f_f = c.reduce(A, f, symmetric=False)
    np.testing.assert_allclose(np.linalg.solve(A_ff.toarray(), f_f), want, rtol=1e-11)
    # the default treats the matrix as symmetric, which this one is not: the answer is another one
    S_ff, _ = c.reduce(A, f)
    assert np.abs(np.linalg.solve(S_ff.toarray(), f_f) - want).max() > 0.1 * np.abs(want).max()
    # for a symmetric matrix the two agree, and the default is exactly symmetric
    K = assemble_stiffness(mesh, STEEL)
    K_sym, _ = c.reduce(K, f)
    K_raw, _ = c.reduce(K, f, symmetric=False)
    assert abs(K_sym - K_sym.T).max() == 0.0
    assert abs(K_sym - K_raw).max() < 1e-12 * abs(K_sym).max()
