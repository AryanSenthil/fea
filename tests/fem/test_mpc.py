"""Relations between several dofs, and the map that ``fea.fem.mpc.compose`` builds from them and the supports.

The reference for a solve through the composed map is a saddle-point (multiplier) solve that is put together
here from the stiffness, the support rows and the relation rows. It shares no code with ``compose``: the
rows of a relation are written out one by one, and where a support holds a dependent node the relation rows
are turned into the directions the support leaves free with a null space taken here. The multipliers of that
solve are the reference for the reactions and for the forces in the ties.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tie_cases as tc

from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import StudySpec
from fea.core.testing import box_mesh, tet4_to_tet10
from fea.fem import constraints as cons
from fea.fem import ties
from fea.fem.assembly import assemble_mass, assemble_stiffness
from fea.fem.mpc import (
    DofRelation,
    NodeRelation,
    ScalarReduction,
    TiedConstraints,
    compose,
    joint_conductance,
)
from fea.fem.rigid import rigid_body_modes
from fea.fem.shape import tri6_shape
from fea.fem.thermal import assemble_conductivity
from fea.solvers.eigen import RIGID_ENERGY_TOL

STEEL = {1: get_material("steel"), 2: get_material("steel")}
#: The reduced solve against the saddle-point solve, relative to the largest displacement (plan, test 1).
ORACLE_TOL = 1e-10
#: The same gate on a mesh, for displacements, reactions and tie forces.
MESH_ORACLE_TOL = 1e-10
#: An eigenvalue of the reduced stiffness below this fraction of the largest one is a free motion.
ZERO_EIGENVALUE = 1e-9
#: A rotation with no axis in common with the mesh: every sliding plane is oblique.
TURN = (1.0, 2.0, 3.0), 0.7


# --------------------------------------------------------------------------- helpers
def ids(*face_ids):
    return {"by": "id", "ids": list(face_ids)}


def study(supports, type="static") -> StudySpec:
    return StudySpec(name="tied", type=type, materials=[{"material": "steel"}], supports=supports)


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def moved(mesh: Mesh, Q: np.ndarray) -> Mesh:
    out = Mesh(mesh.nodes @ Q.T, mesh.tets, mesh.tet_body, mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)
    out.validate()
    return out


def two_blocks(lower=(2, 2, 1), upper=(3, 3, 1), gap: float = 0.0, wedge: float = 0.0) -> Mesh:
    """Two boxes of 1 x 1 x 0.5, one on the other, with separate nodes and meshes that do not match.

    Body 1 below has faces 1 to 6 (x0, x1, y0, y1, z0, z1), body 2 above has faces 7 to 12 in the same
    order: face 6 lies under face 11. ``gap`` lifts the upper box, ``wedge`` lifts it by ``wedge * x`` more.
    """
    a = box_mesh((1.0, 1.0, 0.5), lower)
    b = box_mesh((1.0, 1.0, 0.5), upper, origin=(0.0, 0.0, 0.5 + gap), body=2)
    upper_nodes = b.nodes.copy()
    upper_nodes[:, 2] += wedge * upper_nodes[:, 0]
    mesh = Mesh(
        nodes=np.vstack([a.nodes, upper_nodes]), tets=np.vstack([a.tets, b.tets + a.n_nodes]),
        tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + a.n_nodes]),
        tri_face=np.concatenate([a.tri_face, b.tri_face + 6]), tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
        tri_local=np.concatenate([a.tri_local, b.tri_local]),
    )
    mesh.validate()
    return mesh


def face_relation(mesh: Mesh, dependent_face: int, master_face: int) -> NodeRelation:
    """Each node of one face follows the six nodes of the triangle of the other face that it lies over.

    The weights are the TRI6 shape functions at the foot of the node on that triangle: they add up to 1 and
    hand a linear field over exactly. The shift is what is left between the node and its foot.
    """
    dependent = mesh.face_nodes(dependent_face)
    tris = mesh.tris[mesh.face_tris(master_face)]
    a = mesh.nodes[tris[:, 0]]
    e1, e2 = mesh.nodes[tris[:, 1]] - a, mesh.nodes[tris[:, 2]] - a
    g11, g12, g22 = (e1 * e1).sum(axis=1), (e1 * e2).sum(axis=1), (e2 * e2).sum(axis=1)
    det = g11 * g22 - g12**2
    W = np.zeros((dependent.size, mesh.n_nodes))
    for i, node in enumerate(dependent):
        d = mesh.nodes[node] - a
        b1, b2 = (d * e1).sum(axis=1), (d * e2).sum(axis=1)
        r, s = (g22 * b1 - g12 * b2) / det, (g11 * b2 - g12 * b1) / det
        t = int(np.argmax(np.minimum(np.minimum(r, s), 1.0 - r - s)))  # the triangle the foot lies deepest in
        W[i, tris[t]] = tri6_shape([[r[t], s[t]]])[0]
    area = np.full(dependent.size, 1.0 / dependent.size)  # the tied face is 1 x 1
    return NodeRelation(mesh.n_nodes, dependent, sp.csr_array(W), area, mesh.nodes[dependent] - W @ mesh.nodes)


def no_relation(mesh: Mesh) -> NodeRelation:
    empty = np.zeros(0, dtype=np.int64)
    return NodeRelation(mesh.n_nodes, empty, sp.csr_array((0, mesh.n_nodes)), np.zeros(0), np.zeros((0, 3)))


def plain_supports(n: int, fixed, values) -> cons.Constraints:
    """Single dofs held at given values, as ``build_constraints`` writes them (made by hand: no mesh here)."""
    fixed = np.asarray(fixed, dtype=np.int64)
    order = np.argsort(fixed)
    fixed, values = fixed[order], np.asarray(values, dtype=np.float64)[order]
    free = np.setdiff1d(np.arange(n), fixed)
    u0 = np.zeros(n)
    u0[fixed] = values
    return cons.Constraints(
        n_dof=n, T=sp.csr_array((np.ones(free.size), (free, np.arange(free.size))), shape=(n, free.size)), u0=u0,
        free_dofs=free, fixed_dofs=fixed, fixed_values=values, general_nodes=np.zeros(0, dtype=np.int64),
        constrained_nodes=np.unique(fixed // 3), n_supports=1,
    )


def saddle(K: np.ndarray, f: np.ndarray, rows: np.ndarray, values: np.ndarray):
    """Minimise ``u'Ku/2 - f'u`` with ``rows @ u = values`` by multipliers; the rows are scaled to the size of ``K``.

    Returns ``u``, the multipliers as forces (``K u - f = rows.T @ force``) and the saddle matrix.
    """
    n, m = K.shape[0], len(rows)
    scale = float(np.mean(np.diag(K)))
    S = np.block([[K, scale * rows.T], [scale * rows, np.zeros((m, m))]])
    solution = np.linalg.solve(S, np.concatenate([f, scale * values]))
    return solution[:n], -scale * solution[n:], S


def reduced_solve(tied: cons.Constraints, K, f: np.ndarray) -> np.ndarray:
    A, b = tied.reduce(K, f)
    return tied.expand(np.linalg.solve(A.toarray(), b))


def zero_eigenvalues(mesh: Mesh, c: cons.Constraints) -> int:
    """Free motions seen by the reduced stiffness itself."""
    w = np.linalg.eigvalsh(c.reduce_matrix(assemble_stiffness(mesh, STEEL)).toarray())
    return int((w < ZERO_EIGENVALUE * w.max()).sum())


# --------------------------------------------------------------------------- the relation types
def test_a_node_relation_checks_what_it_is_given():
    weights = sp.csr_array(np.array([[0.5, 0.5, 0.0, 0.0]]))
    rel = NodeRelation(4, [2], weights, [0.25], [[0.0, 0.0, 1e-3]])
    assert rel.n_dependent == 1 and rel.masters.tolist() == [0, 1]
    assert rel.dependent.dtype == np.int64 and rel.weights.format == "csr" and rel.shift.shape == (1, 3)
    bad = [
        lambda: NodeRelation(4, [2, 2], sp.vstack([weights, weights]), [0.1, 0.1], np.zeros((2, 3))),  # listed twice
        lambda: NodeRelation(4, [4], weights, [0.25], np.zeros((1, 3))),  # outside the mesh
        lambda: NodeRelation(4, [2], weights.toarray(), [0.25], np.zeros((1, 3))),  # not sparse
        lambda: NodeRelation(5, [2], weights, [0.25], np.zeros((1, 3))),  # wrong width
        lambda: NodeRelation(4, [2], sp.csr_array(np.array([[0.5, 0.4, 0.0, 0.0]])), [0.25], np.zeros((1, 3))),  # sum 0.9
        lambda: NodeRelation(4, [0], weights, [0.25], np.zeros((1, 3))),  # follows itself
        lambda: NodeRelation(4, [2], weights, [0.25, 0.25], np.zeros((1, 3))),  # one area too many
        lambda: NodeRelation(4, [2], weights, [0.25], np.zeros(3)),  # shift of the wrong shape
        lambda: NodeRelation(4, [2.0], weights, [0.25], np.zeros((1, 3))),  # not a node id
    ]
    for make in bad:
        with pytest.raises(InputError) as err:
            make()
        assert err.value.code == "bad_relation" and err.value.hint


def test_a_node_relation_spreads_over_the_components_of_a_field():
    # node 3 follows nodes 0 and 1; node 2 follows nodes 1 and 3
    rel = NodeRelation(4, [3, 2], sp.csr_array(np.array([[0.25, 0.75, 0.0, 0.0], [0.0, 0.5, 0.0, 0.5]])), [1.0, 1.0],
                       np.zeros((2, 3)))
    vector = DofRelation.from_nodes(rel)
    assert vector.n_dof == 12 and vector.dependent.tolist() == [9, 10, 11, 6, 7, 8] and not vector.offset.any()
    np.testing.assert_array_equal(vector.weights.toarray(), np.kron(rel.weights.toarray(), np.eye(3)))
    scalar = DofRelation.from_nodes(rel, 1)
    assert scalar.n_dof == 4 and scalar.dependent.tolist() == [3, 2]
    np.testing.assert_array_equal(scalar.weights.toarray(), rel.weights.toarray())
    both = DofRelation.from_nodes([rel, NodeRelation(4, [0], sp.csr_array(np.array([[0.0, 1.0, 0.0, 0.0]])), [1.0],
                                                      np.zeros((1, 3)))], 1)
    assert both.dependent.tolist() == [3, 2, 0] and both.weights.shape == (3, 4)
    u = np.arange(12.0)
    for rows in (slice(0, 3), slice(3, 6)):  # node 3 first: node 2 follows it
        u[vector.dependent[rows]] = vector.weights[rows] @ u
    assert np.abs(vector.residual(u)).max() == 0.0


# --------------------------------------------------------------------------- test 3: resolve
def test_resolve_follows_chains_merges_repeats_and_refuses_the_rest():
    n = 8
    a, b, c, x, y, z = 0, 1, 2, 3, 4, 5

    def relation(rows, n_extra=0) -> DofRelation:
        W = np.zeros((len(rows), n + n_extra))
        for i, (_, weights, _) in enumerate(rows):
            for dof, value in weights.items():
                W[i, dof] = value
        return DofRelation(n, [row[0] for row in rows], sp.csr_array(W), [row[2] for row in rows], n_extra)

    # a follows b, b follows c, c follows z: by hand a = 0.5 (0.25 (3 z + 3) + 0.75 y + 2) + 0.5 x + 1
    chain = relation([(a, {b: 0.5, x: 0.5}, 1.0), (b, {c: 0.25, y: 0.75}, 2.0), (c, {z: 3.0}, 3.0)])
    flat = chain.resolve()
    assert flat.dependent.tolist() == [a, b, c] and flat.resolve() is flat
    want = np.zeros((3, n))
    want[0, [x, y, z]] = 0.5, 0.5 * 0.75, 0.5 * 0.25 * 3.0
    want[1, [y, z]] = 0.75, 0.25 * 3.0
    want[2, z] = 3.0
    assert np.abs(flat.weights.toarray() - want).max() <= 1e-15
    assert np.abs(flat.offset - np.array([1.0 + 0.5 * (2.0 + 0.25 * 3.0), 2.0 + 0.25 * 3.0, 3.0])).max() <= 1e-15
    assert not flat.weights.toarray()[:, [a, b, c]].any()  # no dependent dof is named any more
    B, offset = flat.square()
    assert B.shape == (n, n) and not B.toarray()[3:].any() and offset[:3].tolist() == flat.offset.tolist()
    rng = np.random.default_rng(0)
    u = rng.standard_normal(n)
    u[c] = 3.0 * u[z] + 3.0  # the rows as they were given, one after the other
    u[b] = 0.25 * u[c] + 0.75 * u[y] + 2.0
    u[a] = 0.5 * u[b] + 0.5 * u[x] + 1.0
    assert np.abs(chain.residual(u)).max() <= 1e-15 and np.abs(flat.residual(u)).max() <= 1e-15

    # the same row twice is one row; given in another order the answer is the same
    twice = relation([(b, {y: 0.75, c: 0.25}, 2.0), (a, {b: 0.5, x: 0.5}, 1.0), (c, {z: 3.0}, 3.0), (a, {x: 0.5, b: 0.5}, 1.0)])
    merged = twice.resolve()
    assert merged.dependent.tolist() == [a, b, c]
    np.testing.assert_array_equal(merged.weights.toarray(), flat.weights.toarray())
    np.testing.assert_array_equal(merged.offset, flat.offset)

    refused = {
        "mpc_conflict": [
            relation([(a, {x: 0.5, y: 0.5}, 0.0), (a, {x: 0.5, y: 0.25}, 0.0)]),  # other weights
            relation([(a, {x: 1.0}, 0.0), (a, {x: 1.0}, 1e-6)]),  # another offset
        ],
        "mpc_cycle": [
            relation([(a, {b: 1.0}, 0.0), (b, {a: 1.0}, 0.0)]),
            relation([(a, {b: 0.5, x: 0.5}, 0.0), (b, {c: 1.0}, 0.0), (c, {a: 1.0}, 0.0)]),
            relation([(a, {a: 0.5, x: 0.5}, 0.0)]),  # through itself
        ],
        "mpc_extra_unknowns": [relation([(a, {x: 0.5, n: 0.5}, 0.0)], n_extra=1)],
    }
    for code, cases in refused.items():
        for case in cases:
            with pytest.raises(NotSupportedError) as err:
                case.resolve()
            assert err.value.code == code and err.value.hint
            with pytest.raises(NotSupportedError) as err:  # compose refuses the same relation by the same name
                compose(plain_supports(n, [7], [0.0]), case)
            assert err.value.code == code


# --------------------------------------------------------------------------- tests 1 and 2: the saddle-point oracle
def random_problem(seed: int):
    """A random positive definite stiffness of 60 dofs and eight relation rows, each on three kept dofs."""
    rng = np.random.default_rng(seed)
    n = 60
    a = rng.standard_normal((n, n))
    K = a @ a.T + n * np.eye(n)
    order = rng.permutation(n)
    dependent, others = order[:8], order[8:]
    W = np.zeros((8, n))
    for i in range(8):
        W[i, rng.choice(others, 3, replace=False)] = rng.standard_normal(3)
    return rng, K, rng.standard_normal(n), dependent, others, W, rng.standard_normal(8)


def relation_rows(n: int, dependent, W, offset, held) -> tuple[np.ndarray, np.ndarray]:
    """The rows ``u_d - W u = offset``, one by one, without those of a dof that a support holds."""
    rows, values = [], []
    for i, dof in enumerate(dependent):
        if dof in held:
            continue
        row = -W[i].copy()
        row[dof] += 1.0
        rows.append(row)
        values.append(offset[i])
    return np.array(rows).reshape(-1, n), np.array(values)


@pytest.mark.parametrize("layout", ["apart", "on_dependent", "on_master", "on_both", "all_zero", "chain"])
@pytest.mark.parametrize("seed", [1, 2])
def test_the_reduced_solve_is_the_saddle_point_solve(layout, seed):
    """Plan test 1 and 2. Supports beside the relation, on dependent dofs, on the dofs these follow, on both,
    with prescribed values that are not zero; and a chain whose middle dof a support holds."""
    rng, K, f, dependent, others, W, offset = random_problem(seed)
    n = K.shape[0]
    masters = np.unique(np.nonzero(W)[1])
    unused = np.setdiff1d(others, masters)
    fixed = {"apart": unused[:5], "on_dependent": np.r_[dependent[[0, 5]], unused[:3]],
             "on_master": np.r_[masters[[0, 4, 9]], unused[:2]], "on_both": np.r_[dependent[[1, 6]], masters[[2, 3, 7]], unused[:1]],
             "all_zero": np.r_[dependent[[2]], masters[[1]], unused[:3]],
             "chain": np.r_[dependent[[1]], masters[[5]], unused[:2]]}[layout]
    values = np.zeros(fixed.size) if layout == "all_zero" else rng.standard_normal(fixed.size)
    if layout == "all_zero":
        offset = np.zeros(8)
    if layout == "chain":  # dependent 0 follows dependent 1, which a support holds, and dependent 3 follows 4 follows 5
        W[0, dependent[1]], W[1, dependent[2]] = 0.7, -0.4
        W[3, dependent[4]], W[4, dependent[5]] = 0.3, 1.2
    supports = plain_supports(n, fixed, values)
    tied = compose(supports, DofRelation(n, dependent, sp.csr_array(W), offset))
    assert isinstance(tied, TiedConstraints) and tied.free_dofs is None and tied.supports is supports
    held_dependent = np.intersect1d(dependent, fixed).size
    assert tied.n_free == n - fixed.size - (8 - held_dependent) and tied.n_tied_dofs == 8 - held_dependent

    Ks = sp.csr_array(K)
    u = reduced_solve(tied, Ks, f)
    support_rows = np.eye(n)[np.sort(fixed)]
    tie_rows, tie_values = relation_rows(n, dependent, W, offset, set(fixed.tolist()))
    rows = np.vstack([support_rows, tie_rows])
    want, force, S = saddle(K, f, rows, np.concatenate([supports.fixed_values, tie_values]))
    assert np.abs(u - want).max() <= ORACLE_TOL * np.abs(want).max()
    eigenvalues = np.linalg.eigvalsh(S)
    assert (eigenvalues < 0.0).sum() == len(rows) and (eigenvalues > 0.0).sum() == n  # one negative per constraint row

    # test 2: the reduced matrix is symmetric as it comes out of the product, and positive definite
    raw = tied.reduce_matrix(Ks, symmetric=False).toarray()
    assert np.abs(raw - raw.T).max() <= 1e-14 * np.abs(raw).max()
    A = tied.reduce_matrix(Ks).toarray()
    assert np.abs(A - A.T).max() == 0.0
    np.linalg.cholesky(A)

    # the constraints are met to round-off and held dofs have exactly their value
    assert np.array_equal(u[supports.fixed_dofs], supports.fixed_values)
    assert np.abs(tie_rows @ u - tie_values).max() <= 1e-12 * np.abs(u).max()
    # reactions and tie forces are the multipliers of the oracle
    n_s = len(support_rows)
    reaction, tie = tied.reactions(Ks, u, f).ravel(), tied.tie_forces(Ks, u, f).ravel()
    want_reaction, want_tie = support_rows.T @ force[:n_s], tie_rows.T @ force[n_s:]
    assert np.abs(reaction - want_reaction).max() <= ORACLE_TOL * np.abs(want_reaction).max()
    assert np.abs(tie - want_tie).max() <= ORACLE_TOL * np.abs(want_tie).max()
    assert not reaction[np.setdiff1d(np.arange(n), fixed)].any()


def test_a_chain_is_followed_as_resolve_does_unless_a_support_holds_a_link():
    rng, K, f, dependent, others, W, offset = random_problem(7)
    n = K.shape[0]
    W[0, dependent[1]], W[1, dependent[2]] = 0.7, -0.4
    relation = DofRelation(n, dependent, sp.csr_array(W), offset)
    Ks = sp.csr_array(K)
    apart = plain_supports(n, np.setdiff1d(others, np.nonzero(W)[1])[:4], [0.3, -0.2, 0.0, 1.0])
    direct, resolved = compose(apart, relation), compose(apart, relation.resolve())
    assert np.abs(direct.T - resolved.T).max() <= 1e-15 and np.abs(direct.u0 - resolved.u0).max() <= 1e-15
    # with the middle dof held at 2.0, the dof that follows it gets 0.7 * 2.0 from it, not what the middle dof followed
    on_link = plain_supports(n, [dependent[1]], [2.0])
    u = reduced_solve(compose(on_link, relation), Ks, f)
    assert u[dependent[1]] == 2.0
    assert u[dependent[0]] == pytest.approx(W[0] @ u + offset[0], rel=1e-13)
    bypass = reduced_solve(compose(on_link, relation.resolve()), Ks, f)
    assert abs(bypass[dependent[0]] - (W[0] @ bypass + offset[0])) > 1e-3  # resolving first would step over the support


@pytest.mark.parametrize("seed", [3, 4])
def test_two_ties_in_a_chain_each_get_their_own_force(seed):
    """Nodes of the second tie follow dependent nodes of the first, and a support holds one dof of such a node. The
    force of each tie is the sum of the multipliers of its own rows in the saddle-point solve."""
    rng = np.random.default_rng(seed)
    n_nodes = 20
    n = 3 * n_nodes
    a = rng.standard_normal((n, n))
    K, f = a @ a.T + n * np.eye(n), rng.standard_normal(n)
    order = rng.permutation(n_nodes)
    first, second, others = order[:3], order[3:6], order[6:]

    def tie(dependent, follow_from) -> tuple[NodeRelation, np.ndarray]:
        W = np.zeros((len(dependent), n_nodes))
        for i in range(len(dependent)):
            weights = rng.random(2) + 0.2
            W[i, [follow_from[i], rng.choice(np.setdiff1d(others, [follow_from[i]]))]] = weights / weights.sum()
        return NodeRelation(n_nodes, dependent, sp.csr_array(W), np.ones(len(dependent)), np.zeros((len(dependent), 3))), W

    one, W1 = tie(first, rng.choice(others, 3, replace=False))
    two, W2 = tie(second, first)  # every node of the second tie follows a dependent node of the first
    fixed = np.r_[3 * others[0] + np.arange(3), 3 * first[1] + 1, 3 * second[2]]
    supports = plain_supports(n, fixed, rng.standard_normal(fixed.size))
    tied = compose(supports, [one, two])
    assert len(tied.ties) == 2 and tied.n_tied_dofs == 18 - 2

    Ks = sp.csr_array(K)
    u = reduced_solve(tied, Ks, f)
    held = set(fixed.tolist())
    support_rows = np.eye(n)[np.sort(fixed)]
    blocks, parts = [support_rows], []
    for relation, W in ((one, W1), (two, W2)):
        dofs = (3 * relation.dependent[:, None] + np.arange(3)[None, :]).ravel()
        rows, _ = relation_rows(n, dofs, np.kron(W, np.eye(3)), np.zeros(dofs.size), held)
        blocks.append(rows)
        parts.append([dof % 3 for dof in dofs.tolist() if dof not in held])  # the component each row acts along
    want, force, _ = saddle(K, f, np.vstack(blocks), np.concatenate([supports.fixed_values, np.zeros(16)]))
    assert np.abs(u - want).max() <= ORACLE_TOL * np.abs(want).max()
    n_s, n_1 = len(support_rows), len(blocks[1])
    by_tie = [force[n_s : n_s + n_1], force[n_s + n_1 :]]
    want_resultants = np.array([np.bincount(parts[k], weights=by_tie[k], minlength=3) for k in range(2)])
    resultants = tied.tie_resultants(Ks, u, f)
    assert np.abs(resultants - want_resultants).max() <= ORACLE_TOL * np.abs(want_resultants).max()
    want_tie = np.vstack(blocks[1:]).T @ force[n_s:]
    assert np.abs(tied.tie_forces(Ks, u, f).ravel() - want_tie).max() <= ORACLE_TOL * np.abs(want_tie).max()
    want_reaction = support_rows.T @ force[:n_s]
    assert np.abs(tied.reactions(Ks, u, f).ravel() - want_reaction).max() <= ORACLE_TOL * np.abs(want_reaction).max()
    # the forces at the first tie's nodes alone are not its force: the second tie pulls at them too
    at_nodes = tied.tie_forces(Ks, u, f)[first].sum(axis=0)
    assert np.abs(at_nodes - want_resultants[0]).max() > 1e-3 * np.abs(want_resultants).max()


@pytest.mark.parametrize("seed", [5, 6])
def test_the_force_of_a_tie_that_is_given_as_a_relation_between_dofs(seed):
    """A tie may be rows between single dofs, with offsets, beside a tie between nodes. Its force is the sum of the
    multipliers of its own rows in the saddle-point solve, each counted for the direction its dof has at its node. One
    of its dofs follows a dependent dof of the other tie, and a support holds one dependent dof of each."""
    rng = np.random.default_rng(seed)
    n_nodes = 20
    n = 3 * n_nodes
    a = rng.standard_normal((n, n))
    K, f = a @ a.T + n * np.eye(n), rng.standard_normal(n)
    order = rng.permutation(n_nodes)
    first, second, others = order[:3], order[3:6], order[6:]
    W1 = np.zeros((3, n_nodes))
    for i in range(3):
        weights = rng.random(2) + 0.2
        W1[i, rng.choice(others, 2, replace=False)] = weights / weights.sum()
    one = NodeRelation(n_nodes, first, sp.csr_array(W1), np.ones(3), np.zeros((3, 3)))
    # five dofs of three nodes: x and z of the first, y of the second, x and y of the third
    dofs = np.array([3 * second[0], 3 * second[0] + 2, 3 * second[1] + 1, 3 * second[2], 3 * second[2] + 1])
    kept = (3 * others[:, None] + np.arange(3)[None, :]).ravel()
    W2 = np.zeros((5, n))
    for i in range(5):
        W2[i, rng.choice(kept, 3, replace=False)] = rng.standard_normal(3)  # any direction of any other node
    W2[1, 3 * first[0] + 1] = 0.6
    offset = rng.standard_normal(5)
    two = DofRelation(n, dofs, sp.csr_array(W2), offset)
    fixed = np.r_[3 * others[0] + np.arange(3), 3 * first[1] + 1, dofs[3]]
    supports = plain_supports(n, fixed, rng.standard_normal(fixed.size))
    tied = compose(supports, [one, two])
    assert len(tied.ties) == 2 and tied.ties[1] is two and tied.n_tied_dofs == (9 - 1) + (5 - 1)

    Ks = sp.csr_array(K)
    u = reduced_solve(tied, Ks, f)
    held = set(fixed.tolist())
    support_rows = np.eye(n)[np.sort(fixed)]
    dofs_one = (3 * first[:, None] + np.arange(3)[None, :]).ravel()
    rows_one, values_one = relation_rows(n, dofs_one, np.kron(W1, np.eye(3)), np.zeros(9), held)
    rows_two, values_two = relation_rows(n, dofs, W2, offset, held)
    assert (len(rows_one), len(rows_two)) == (8, 4) and np.abs(values_two).min() > 0.0
    want, force, _ = saddle(K, f, np.vstack([support_rows, rows_one, rows_two]),
                            np.concatenate([supports.fixed_values, values_one, values_two]))
    assert np.abs(u - want).max() <= ORACLE_TOL * np.abs(want).max()
    assert np.abs(two.residual(u)[[0, 1, 2, 4]]).max() <= 1e-12 * np.abs(u).max()  # the offsets are met
    n_s = len(support_rows)
    along = [[dof % 3 for dof in block.tolist() if dof not in held] for block in (dofs_one, dofs)]
    want_resultants = np.array([np.bincount(along[0], weights=force[n_s : n_s + 8], minlength=3),
                                np.bincount(along[1], weights=force[n_s + 8 :], minlength=3)])
    resultants = tied.tie_resultants(Ks, u, f)
    assert resultants.shape == (2, 3)
    assert np.abs(resultants - want_resultants).max() <= ORACLE_TOL * np.abs(want_resultants).max()
    # its entry in the summary counts dofs, that of the tie between nodes counts nodes
    told = tied.summary()["ties"]
    assert told[1] == {"n_dependent_dofs": 5} and told[0]["n_dependent_nodes"] == 3 and "n_dependent_dofs" not in told[0]
    # the first tie written out between dofs is the same tie: the same map, the same force
    again = compose(supports, [DofRelation.from_nodes(one), two])
    assert abs(again.T - tied.T).max() == 0.0 and np.array_equal(again.u0, tied.u0)
    assert np.abs(again.tie_resultants(Ks, u, f) - resultants).max() <= 1e-12 * np.abs(resultants).max()
    assert again.summary()["ties"][0] == {"n_dependent_dofs": 9}
    # and alone it has the force of its own rows
    alone = compose(supports, two)
    u_alone = reduced_solve(alone, Ks, f)
    _, force, _ = saddle(K, f, np.vstack([support_rows, rows_two]), np.concatenate([supports.fixed_values, values_two]))
    want_alone = np.bincount(along[1], weights=force[n_s:], minlength=3)
    assert np.abs(alone.tie_resultants(Ks, u_alone, f) - want_alone[None, :]).max() <= ORACLE_TOL * np.abs(want_alone).max()


def test_compose_refuses_what_it_cannot_take():
    n = 12
    supports = plain_supports(n, [0, 1, 2], [0.0, 0.0, 0.0])
    relation = DofRelation(n, [9], sp.csr_array(([1.0], ([0], [3])), shape=(1, n)), [0.0])
    tied = compose(supports, relation)
    with pytest.raises(InputError) as err:  # a relation goes on the supports, not on another composed map
        compose(tied, relation)
    assert err.value.code == "bad_constraints"
    with pytest.raises(InputError) as err:
        compose(supports, DofRelation(n + 3, [9], sp.csr_array((1, n + 3)), [0.0]))
    assert err.value.code == "bad_relation"
    with pytest.raises(InputError) as err:
        compose(supports, relation, reports=[{"method": "mortar"}, {"method": "mortar"}])
    assert err.value.code == "bad_relation"
    skewed = plain_supports(n, [0, 1, 2], [0.0, 0.0, 0.0])
    skewed.T = sp.csr_array(skewed.T * 2.0)
    with pytest.raises(InputError) as err:
        compose(skewed, relation)
    assert err.value.code == "bad_constraints"


# --------------------------------------------------------------------------- tests 4 and 5: two blocks, supports on the tie
#: Prescribed displacement of the lower block's far face and the load on top of the upper block.
PULL, LOAD = 1.0e-5, np.array([0.3e6, 0.2e6, -1.0e6])
#: face, kind, value in the frame of the blocks. Face 2 holds nodes that dependent nodes follow and moves them;
#: faces 7 and 8 hold dependent nodes, face 7 at a value that is not zero; faces 4 and 9 are sliding planes.
SUPPORTS = [
    (1, "fixed", None), (2, "displacement", (PULL, 0.0, -0.1 * PULL)), (4, "frictionless", (0.0, 1.0, 0.0)),
    (7, "displacement", (0.5 * PULL, 0.0, 0.2 * PULL)), (8, "fixed", None), (9, "frictionless", (0.0, 1.0, 0.0)),
]


class Blocks:
    """The two tied blocks under ``SUPPORTS`` and ``LOAD``, as they are or turned as a whole by ``Q``."""

    def __init__(self, Q: np.ndarray | None = None):
        self.Q = np.eye(3) if Q is None else Q
        self.mesh = two_blocks() if Q is None else moved(two_blocks(), Q)
        mesh = self.mesh
        specs = []
        self.held: dict[int, list[tuple[np.ndarray, float]]] = {}  # node -> the rows (direction, value) of its supports
        for face, kind, value in SUPPORTS:
            if kind == "fixed":
                specs.append({"kind": "fixed", "faces": ids(face)})
                rows = [(e, 0.0) for e in np.eye(3)]
            elif kind == "displacement":
                v = self.Q @ np.array(value)
                specs.append({"kind": "displacement", "faces": ids(face), "ux": v[0], "uy": v[1], "uz": v[2]})
                rows = [(e, float(c)) for e, c in zip(np.eye(3), v, strict=True)]
            else:
                specs.append({"kind": "frictionless", "faces": ids(face)})
                rows = [(self.Q @ np.array(value), 0.0)]
            for node in mesh.face_nodes(face):
                self.held.setdefault(int(node), []).extend(rows)
        loaded = mesh.face_nodes(12)
        self.f = np.zeros((mesh.n_nodes, 3))
        self.f[loaded] = self.Q @ LOAD / loaded.size
        self.f = self.f.ravel()
        self.K = assemble_stiffness(mesh, STEEL)
        self.relation = face_relation(mesh, 11, 6)
        self.supports = cons.build_constraints(mesh, study(specs))
        self.tied = compose(self.supports, self.relation, mesh=mesh)
        self.u = reduced_solve(self.tied, self.K, self.f)

    def oracle(self):
        """Displacement, reactions (n_nodes, 3) and tie forces (n_nodes, 3) of the saddle-point solve."""
        n = self.mesh.n_dof
        rows, values, kept = [], [], {}
        for node, items in self.held.items():  # independent rows of each held node (edges are named by two supports)
            U, S, Vh = np.linalg.svd(np.array([d for d, _ in items]), full_matrices=False)
            rank = int((S > 1e-9 * S[0]).sum())
            kept[node] = Vh[:rank]
            for direction, value in zip(Vh[:rank], (U.T @ np.array([v for _, v in items]))[:rank] / S[:rank], strict=True):
                row = np.zeros(n)
                row[3 * node : 3 * node + 3] = direction
                rows.append(row)
                values.append(value)
        n_s = len(rows)
        W = self.relation.weights.toarray()
        for i, node in enumerate(self.relation.dependent.tolist()):
            free = la.null_space(kept[node]).T if node in kept else np.eye(3)  # directions no support holds at the node
            for t in free:
                row = -np.outer(W[i], t)
                row[node] += t
                rows.append(row.ravel())
                values.append(0.0)
        C = np.array(rows)
        u, force, _ = saddle(self.K.toarray(), self.f, C, np.array(values))
        return u, (C[:n_s].T @ force[:n_s]).reshape(-1, 3), (C[n_s:].T @ force[n_s:]).reshape(-1, 3)


@pytest.fixture(scope="module")
def straight() -> Blocks:
    return Blocks()


@pytest.fixture(scope="module")
def turned() -> Blocks:
    return Blocks(rotation(*TURN))


@pytest.mark.parametrize("which", ["straight", "turned"])
def test_tied_blocks_match_the_saddle_point_solve(which, request):
    case: Blocks = request.getfixturevalue(which)
    assert (case.supports.general_nodes.size > 0) == (which == "turned")  # the sliding planes are oblique when turned
    assert np.abs(case.relation.shift).max() <= 1e-14 and abs(case.relation.weights.sum(axis=1) - 1.0).max() <= 1e-14
    u, reaction, tie = case.oracle()
    assert np.abs(case.u - u).max() <= MESH_ORACLE_TOL * np.abs(u).max()
    got_reaction = case.tied.reactions(case.K, case.u, case.f)
    got_tie = case.tied.tie_forces(case.K, case.u, case.f)
    assert np.abs(got_reaction - reaction).max() <= MESH_ORACLE_TOL * np.abs(reaction).max()
    assert np.abs(got_tie - tie).max() <= MESH_ORACLE_TOL * np.abs(tie).max()
    A = case.tied.reduce_matrix(case.K, symmetric=False).toarray()
    assert np.abs(A - A.T).max() <= 1e-14 * np.abs(A).max()
    np.linalg.cholesky(case.tied.reduce_matrix(case.K).toarray())
    assert case.tied.rigid_body_modes == 0 and case.tied.free_motions == []


@pytest.mark.parametrize("which", ["straight", "turned"])
def test_a_support_on_a_dependent_node_wins(which, request):
    """Plan test 4: a held dependent node has the support's value; on a sliding plane it stays on the plane and
    follows the tie along it."""
    case: Blocks = request.getfixturevalue(which)
    mesh, u, Q = case.mesh, case.u.reshape(-1, 3), case.Q
    dependent, weights = case.relation.dependent, case.relation.weights
    largest = np.abs(u).max()
    tie_value = weights @ u  # where the nodes they follow would put the dependent nodes
    on = lambda face: np.isin(dependent, mesh.face_nodes(face))  # noqa: E731
    # fully held: exactly the value of the support, although the nodes below were moved by another amount
    fixed = on(8)
    assert fixed.sum() >= 3 and np.all(u[dependent[fixed]] == 0.0)
    assert np.abs(tie_value[fixed]).max() > 0.5 * PULL
    moved_ = on(7) & ~on(9)
    want = Q @ np.array(SUPPORTS[3][2])
    assert moved_.sum() >= 3 and np.all(u[dependent[moved_]] == want)
    assert np.abs(tie_value[moved_]).max() <= 1e-12 * largest  # the nodes under them are fixed
    # sliding plane: no motion along the normal, and along the plane the tie holds
    normal = Q @ np.array([0.0, 1.0, 0.0])
    sliding = on(9) & ~on(7) & ~on(8)
    assert sliding.sum() >= 3
    assert np.abs(u[dependent[sliding]] @ normal).max() <= 1e-12 * largest
    gap = u[dependent[sliding]] - tie_value[sliding]
    assert np.abs(gap - np.outer(gap @ normal, normal)).max() <= 1e-12 * largest
    assert np.abs(tie_value[sliding] @ normal).max() > 1e-3 * largest  # the tie alone would have moved them off the plane
    # everywhere else the dependent nodes follow exactly
    loose = ~(on(7) | on(8) | on(9))
    assert loose.sum() > 20 and np.abs(u[dependent[loose]] - tie_value[loose]).max() <= 1e-12 * largest
    # nodes that dependent nodes follow and a support holds keep the support's value
    pulled = np.setdiff1d(mesh.face_nodes(2), mesh.face_nodes(4))
    assert np.intersect1d(pulled, case.relation.masters).size >= 3
    assert np.all(u[pulled] == Q @ np.array(SUPPORTS[1][2]))


def test_turning_the_whole_problem_turns_the_answer(straight, turned):
    Q = turned.Q
    assert turned.tied.n_free == straight.tied.n_free and turned.tied.n_tied_dofs == straight.tied.n_tied_dofs
    want = straight.u.reshape(-1, 3) @ Q.T
    assert np.abs(turned.u.reshape(-1, 3) - want).max() <= 1e-10 * np.abs(want).max()
    reaction = straight.tied.reactions(straight.K, straight.u, straight.f) @ Q.T
    assert np.abs(turned.tied.reactions(turned.K, turned.u, turned.f) - reaction).max() <= 1e-10 * np.abs(reaction).max()


@pytest.mark.parametrize("which", ["straight", "turned"])
def test_reactions_and_tie_forces_balance(which, request):
    """Plan test 5."""
    case: Blocks = request.getfixturevalue(which)
    mesh, tied, K, u, f = case.mesh, case.tied, case.K, case.u, case.f
    size = float(np.linalg.norm(f))
    largest_load = np.abs(f).max()
    reaction, tie = tied.reactions(K, u, f), tied.tie_forces(K, u, f)
    supported = np.zeros(mesh.n_nodes, dtype=bool)
    supported[list(case.held)] = True
    np.testing.assert_array_equal(np.flatnonzero(supported), tied.constrained_nodes)
    # no reaction where no support is: exactly by construction, and to round-off before the last projection
    assert not reaction[~supported].any()
    balance = (K @ u - f).reshape(-1, 3) - tie
    assert np.abs(balance[~supported]).max() <= 1e-10 * largest_load
    assert np.abs(balance[supported] - reaction[supported]).max() <= 1e-10 * largest_load
    # a sliding plane pushes along its normal only
    normal = case.Q @ np.array([0.0, 1.0, 0.0])
    only_sliding = np.setdiff1d(mesh.face_nodes([4, 9]), mesh.face_nodes([1, 2, 7, 8]))
    along = reaction[only_sliding] - np.outer(reaction[only_sliding] @ normal, normal)
    assert np.abs(along).max() <= 1e-10 * np.abs(reaction).max()
    # the whole model is in balance, and the ties add no force of their own
    assert np.abs(reaction.sum(axis=0) + f.reshape(-1, 3).sum(axis=0)).max() <= 1e-10 * size
    assert np.abs(tie.sum(axis=0)).max() <= 1e-12 * size
    assert np.abs(tie).max() > 0.01 * largest_load
    # what the tie puts on the upper block is what that block needs for its own balance
    upper = np.unique(mesh.tets[mesh.tet_body == 2])
    resultant = tied.tie_resultants(K, u, f)
    assert resultant.shape == (1, 3)
    assert np.abs(resultant[0] + (f.reshape(-1, 3)[upper] + reaction[upper]).sum(axis=0)).max() <= 1e-10 * size
    np.testing.assert_allclose(tie[case.relation.dependent].sum(axis=0), resultant[0], atol=1e-10 * size)
    # the split of the reactions between the supports still adds up
    per_support = tied.support_reactions(reaction)
    assert per_support.shape == (len(SUPPORTS), 3)
    assert np.abs(per_support.sum(axis=0) - reaction.sum(axis=0)).max() <= 1e-9 * np.abs(reaction).max()
    with pytest.raises(InputError) as err:
        tied.reactions(K, np.zeros((mesh.n_dof, 2)), f)
    assert err.value.code == "bad_vector"
    # the module function gives a tied map its own rule, not the projector of an orthonormal map
    np.testing.assert_array_equal(cons.reactions(K, u, f, tied), reaction)
    projector = (K @ u - f) - tied.T @ (tied.T.T @ (K @ u - f))
    assert np.abs(projector.reshape(-1, 3) - reaction).max() > 0.01 * np.abs(reaction).max()


def test_a_relation_on_one_dof_of_an_obliquely_held_node_is_refused():
    mesh = moved(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), rotation(*TURN))
    supports = cons.build_constraints(mesh, study([{"kind": "frictionless", "faces": ids(1)}], type="modal"))
    on_plane, off_plane = mesh.face_nodes(1), np.setdiff1d(np.arange(mesh.n_nodes), mesh.face_nodes(1))
    assert supports.general_nodes.tolist() == on_plane.tolist()
    n = mesh.n_dof
    one_dof = DofRelation(n, [3 * on_plane[0]], sp.csr_array(([1.0], ([0], [3 * off_plane[0]])), shape=(1, n)), [0.0])
    with pytest.raises(NotSupportedError) as err:
        compose(supports, one_dof)
    assert err.value.code == "mpc_on_oblique_node" and err.value.hint
    assert err.value.details["nodes"] == [int(on_plane[0])]
    # the whole node (as a tie relates it) is taken, and so is one dof of a node held along an axis or not at all
    W = np.zeros((1, mesh.n_nodes))
    W[0, off_plane[0]] = 1.0
    whole = NodeRelation(mesh.n_nodes, [on_plane[0]], sp.csr_array(W), [1.0], [mesh.nodes[on_plane[0]] - mesh.nodes[off_plane[0]]])
    assert compose(supports, whole).n_tied_dofs == 2
    free_dof = DofRelation(n, [3 * off_plane[1]], sp.csr_array(([1.0], ([0], [3 * off_plane[0]])), shape=(1, n)), [0.0])
    assert compose(supports, free_dof).n_tied_dofs == 1


def test_a_circle_through_the_oblique_directions_of_two_nodes_is_refused():
    """No single dof follows itself, but the directions a sliding plane leaves free mix the dofs of a node: through
    them node a follows node b and node b follows node a."""
    mesh = moved(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), rotation(*TURN))
    supports = cons.build_constraints(mesh, study([{"kind": "frictionless", "faces": ids(1)}], type="modal"))
    a, b = (int(node) for node in mesh.face_nodes(1)[:2])
    c = int(np.setdiff1d(np.arange(mesh.n_nodes), mesh.face_nodes(1))[0])
    n = mesh.n_dof
    follows = {3 * a: 3 * b + 1, 3 * b + 2: 3 * a + 1,  # a's x follows b's y, b's z follows a's y
               3 * a + 1: 3 * c, 3 * a + 2: 3 * c + 1, 3 * b: 3 * c + 2, 3 * b + 1: 3 * c}
    dependent = np.array(list(follows))
    weights = sp.csr_array((np.ones(len(follows)), (np.arange(len(follows)), list(follows.values()))), shape=(len(follows), n))
    relation = DofRelation(n, dependent, weights, np.zeros(len(follows)))
    assert relation.resolve().n_dependent == 6  # as single dofs these are two chains of two links
    with pytest.raises(NotSupportedError) as err:
        compose(supports, relation)
    assert err.value.code == "mpc_cycle" and err.value.hint and err.value.details["nodes"] == sorted([a, b])
    # along the axes the same relation is taken: there every direction is one dof
    straight_mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    straight_supports = cons.build_constraints(straight_mesh, study([{"kind": "frictionless", "faces": ids(1)}], type="modal"))
    assert straight_supports.general_nodes.size == 0
    assert compose(straight_supports, relation).n_tied_dofs == 4  # two dofs each, the support holds the third


# --------------------------------------------------------------------------- rigid-body motions, summary, near null space
@pytest.mark.parametrize("gap", [0.0, 0.0125])
def test_two_free_blocks_tied_have_six_free_motions(gap):
    """A tie over a gap of one size everywhere still leaves the pair its six rigid-body motions."""
    mesh = two_blocks(gap=gap)
    supports = cons.build_constraints(mesh, study([], type="modal"))
    assert supports.rigid_body_modes == 12
    relation = face_relation(mesh, 11, 6)
    assert np.abs(relation.shift - [0.0, 0.0, gap]).max() <= 1e-14
    tied = compose(supports, relation, mesh=mesh)
    assert tied.rigid_body_modes == 6 == zero_eigenvalues(mesh, tied) == len(tied.free_motions)
    one_box = cons.build_constraints(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), study([], type="modal"))
    assert sorted(tied.free_motions) == sorted(one_box.free_motions)
    # without the tie nothing joins the two: twelve, named body by body
    apart = compose(supports, no_relation(mesh), mesh=mesh)
    assert apart.rigid_body_modes == 12 == zero_eigenvalues(mesh, apart)
    assert apart.free_motions == supports.free_motions and apart.n_tied_dofs == 0
    assert abs(apart.T - supports.T).max() == 0.0


def test_a_gap_that_varies_takes_rigid_motions_away():
    """A wedge between the faces: translations and the turn about the wedge's own direction fit the map, the
    other two turns do not. The reduced stiffness says the same."""
    mesh = two_blocks(wedge=0.02)
    relation = face_relation(mesh, 11, 6)
    assert np.ptp(relation.shift[:, 2]) == pytest.approx(0.02, rel=1e-12)
    tied = compose(cons.build_constraints(mesh, study([], type="modal")), relation, mesh=mesh)
    assert tied.rigid_body_modes == 4 == zero_eigenvalues(mesh, tied)
    assert sorted(tied.free_motions) == ["rotation about z", "translation along x", "translation along y", "translation along z"]


def rigid_by_energy(mesh: Mesh, c: cons.Constraints) -> int:
    """Modes that the eigen solver's own rule calls rigid: ``|phi' K phi| <= RIGID_ENERGY_TOL |phi|' |K| |phi|``."""
    K = c.reduce_matrix(assemble_stiffness(mesh, STEEL)).toarray()
    M = c.reduce_matrix(assemble_mass(mesh, STEEL)).toarray()
    _, X = la.eigh(K, M, subset_by_index=[0, 11])
    energy = np.abs(np.einsum("ij,ij->j", X, K @ X))
    return int((energy <= RIGID_ENERGY_TOL * np.einsum("ij,ij->j", np.abs(X), np.abs(K) @ np.abs(X))).sum())


@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("lower, upper", [((2, 2, 1), (3, 3, 1)), ((3, 3, 1), (5, 5, 1))], ids=["2:3", "3:5"])
def test_the_count_and_the_eigen_solver_agree_on_a_gap_that_hardly_varies(lower, upper, dependent):
    """The modal gate compares the two. The tie builder takes a gap that varies by up to 1e-6 of the dependent edge on a
    free body: such a gap must not change the count, and from there on the count must follow the stiffness. Left out is
    the range from 3e-5 to 1e-4 of the edge, where the energy share itself passes the limit of the eigen solver."""
    base = tc.two_blocks(lower=lower, upper=upper)
    edge = tc.build_tie(base, tie_dependent=dependent)[2].edge
    above, hinge = np.unique(base.tets[base.tet_body == 2]), np.array([0.0, 0.0, 0.01])
    counts = {}
    for spread in (0.0, 1e-9, 1e-7, 3e-7, 1e-6, 1e-5, 3e-4, 1e-3):
        turn = tc.rotation((0.0, 1.0, 0.0), -np.arctan(spread * edge / 0.02))
        mesh = tc.moved(base, turn, hinge - turn @ hinge, nodes=above)
        _, relation, report = tc.build_tie(mesh, tie_dependent=dependent)
        assert report.shift_spread == pytest.approx(spread * edge, rel=1e-3, abs=1e-12 * edge)
        tied = compose(cons.build_constraints(mesh, study([], type="modal")), relation, mesh=mesh)
        counts[spread] = tied.rigid_body_modes
        assert tied.rigid_body_modes == rigid_by_energy(mesh, tied) == len(tied.free_motions), spread
    assert all(counts[spread] == 6 for spread in counts if spread <= ties.SHIFT_SPREAD_TOL)
    assert counts[1e-3] == 4  # and a gap that the stiffness feels does take motions away


@pytest.mark.parametrize("supports, free", [
    ([{"kind": "frictionless", "faces": ids(5)}], 3),  # the lower block slides on its base: x, y and the turn about z
    ([{"kind": "frictionless", "faces": ids(5)}, {"kind": "frictionless", "faces": ids(7)}], 1),  # and the upper one on x0
    ([{"kind": "fixed", "faces": ids(12)}], 0),  # held through the tie from above
    ([{"kind": "displacement", "faces": ids(10), "uy": 0.0}, {"kind": "displacement", "faces": ids(1), "ux": 0.0}], 1),
])
@pytest.mark.parametrize("tilt", [False, True], ids=["axis", "tilted"])
def test_free_motions_of_tied_blocks_are_the_null_space_of_the_reduced_stiffness(supports, free, tilt):
    mesh = two_blocks()
    if tilt:
        mesh = moved(mesh, rotation(*TURN))
    tied = compose(cons.build_constraints(mesh, study(supports, type="modal")), face_relation(mesh, 11, 6), mesh=mesh)
    assert tied.rigid_body_modes == free == zero_eigenvalues(mesh, tied) == len(tied.free_motions)
    if free == 3 and not tilt:
        assert sorted(tied.free_motions) == ["rotation about z", "translation along x", "translation along y"]


@pytest.mark.parametrize("supports", [
    [], [{"kind": "frictionless", "faces": ids(1)}], [{"kind": "frictionless", "faces": ids(1, 3)}],
    [{"kind": "fixed", "faces": ids(4)}], [{"kind": "displacement", "faces": ids(5), "uz": 0.0}],
])
@pytest.mark.parametrize("tilt", [False, True], ids=["axis", "tilted"])
def test_without_a_relation_the_count_is_that_of_the_supports(supports, tilt):
    mesh = box_mesh((2.0, 1.0, 0.5), (2, 1, 1))
    if tilt:
        mesh = moved(mesh, rotation(*TURN))
    plain = cons.build_constraints(mesh, study(supports, type="modal"))
    tied = compose(plain, no_relation(mesh), mesh=mesh)
    assert tied.rigid_body_modes == plain.rigid_body_modes == len(tied.free_motions)
    if not tilt:  # along the axes the words do not depend on the basis the null space came in
        assert tied.free_motions == plain.free_motions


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
        tet4 = np.searchsorted(used, tet4)
        tet4[volume < 0] = tet4[volume < 0][:, [0, 2, 1, 3]]
        nodes, tets = tet4_to_tet10(points[used], tet4)
        tris, tri_tet, tri_local = boundary_tris(tets)
        mesh = Mesh(nodes=nodes, tets=tets, tet_body=np.arange(1, len(tets) + 1, dtype=np.int32), tris=tris,
                    tri_face=np.arange(1, len(tris) + 1, dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)
        mesh.validate()
        return mesh


@pytest.mark.parametrize("seed", range(4))
def test_free_motion_count_of_random_tied_assemblies_is_the_null_space_of_the_stiffness(seed):
    """Random tetrahedra joined through faces, edges, corners or not at all, random supports on random triangles
    and random relations between random nodes: the count is the number of zero eigenvalues of ``T^T K T``."""
    rng = np.random.default_rng(seed)
    steel = {b: get_material("steel") for b in range(1, 6)}
    seen, tied_count = set(), 0
    for _ in range(15):
        mesh = random_assembly(rng)
        supports = []
        for face in rng.permutation(len(mesh.tris))[: int(rng.integers(0, 3))] + 1:
            kind = str(rng.choice(["fixed", "frictionless", "displacement", "displacement"]))
            item = {"kind": kind, "faces": ids(int(face))}
            if kind == "displacement":
                item.update({str(name): 0.0 for name in rng.permutation(["ux", "uy", "uz"])[: int(rng.integers(1, 4))]})
            supports.append(item)
        plain = cons.build_constraints(mesh, study(supports, type="modal"))
        # one to four nodes follow one to three others each, with weights that add up to 1
        order = rng.permutation(mesh.n_nodes)
        n_dep = int(rng.integers(1, 5))
        dependent, others = order[:n_dep], order[n_dep:]
        W = np.zeros((n_dep, mesh.n_nodes))
        for i in range(n_dep):
            weights = rng.random(int(rng.integers(1, 4))) + 0.2
            W[i, rng.choice(others, weights.size, replace=False)] = weights / weights.sum()
        relation = NodeRelation(mesh.n_nodes, dependent, sp.csr_array(W), np.ones(n_dep), mesh.nodes[dependent] - W @ mesh.nodes)
        tied = compose(plain, relation, mesh=mesh)
        w = np.linalg.eigvalsh(tied.reduce_matrix(assemble_stiffness(mesh, steel)).toarray())
        assert tied.rigid_body_modes == int((w < ZERO_EIGENVALUE * w.max()).sum()) == len(tied.free_motions)
        seen.add(tied.rigid_body_modes)
        tied_count += tied.rigid_body_modes < compose(plain, no_relation(mesh), mesh=mesh).rigid_body_modes
    assert len(seen) >= 3 and tied_count >= 5  # not all alike, and the relations do take motions away


def test_the_count_of_free_motions_needs_the_mesh():
    mesh = two_blocks()
    supports = cons.build_constraints(mesh, study([], type="modal"))
    tied = compose(supports, face_relation(mesh, 11, 6))
    for read in (lambda: tied.rigid_body_modes, lambda: tied.free_motions):
        with pytest.raises(InputError) as err:  # not a silent "nothing is free"
            read()
        assert err.value.code == "rigid_modes_not_counted" and "mesh" in err.value.hint
    assert tied.summary()["rigid_body_modes"] is None and "n_tied_dofs" in repr(tied)
    assert tied.count_free_motions(mesh) == (6, tied.free_motions) and tied.rigid_body_modes == 6
    with pytest.raises(InputError):
        tied.count_free_motions(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)))


def test_summary_keeps_the_meaning_of_the_support_counts_and_adds_the_ties(straight):
    tied, supports, relation = straight.tied, straight.supports, straight.relation
    plain, summary = supports.summary(), tied.summary()
    for key in ("n_dof", "n_constrained", "n_constrained_nodes", "n_oblique_nodes", "n_duplicates", "n_unused_nodes",
                "n_near_parallel_nodes"):
        assert summary[key] == plain[key]  # what the supports hold is counted as before
    assert tied.n_constrained == supports.n_constrained and tied.n_supports == supports.n_supports
    assert summary["n_free"] == tied.n_free == tied.T.shape[1]
    assert summary["n_free"] + summary["n_constrained"] + summary["n_tied_dofs"] == summary["n_dof"]
    # three dofs per dependent node, less the directions that supports hold there
    left_free = [la.null_space(np.array([d for d, _ in straight.held[node]])).shape[1] if node in straight.held else 3
                 for node in relation.dependent.tolist()]
    assert summary["n_tied_dofs"] == sum(left_free) < 3 * relation.n_dependent
    assert summary["rigid_body_modes"] == 0 and summary["free_motions"] == []
    assert summary["ties"] == [{"n_dependent_nodes": relation.n_dependent, "n_master_nodes": int(relation.masters.size),
                                "area": pytest.approx(1.0), "max_shift": pytest.approx(0.0, abs=1e-14)}]
    assert summary["tie_notes"] == []
    json.dumps(summary)
    # the report of the tie builder is carried along, and what it warns of and notes is listed for the run
    as_mapping = {"method": "mortar", "swapped": False, "least_cover": np.float64(1.0), "notes": ["the faces are 1 mm apart"]}
    for report, notes in ((as_mapping, ["the faces are 1 mm apart"]),
                          (_Report("collocation", 0.07, ("a pressure is not handed over exactly",), ("side b follows",)),
                           ["a pressure is not handed over exactly", "side b follows"]),
                          (_Plain("mortar", 0.0, (), ("one note",)), ["one note"])):
        told = compose(supports, relation, reports=[report]).summary()
        assert told["ties"][0]["method"] in ("mortar", "collocation")
        assert told["ties"][0]["n_dependent_nodes"] == relation.n_dependent
        assert told["tie_notes"] == notes
        json.dumps(told)
    assert compose(supports, relation, reports=[as_mapping]).summary()["ties"][0]["least_cover"] == 1.0
    with pytest.raises(InputError) as err:
        compose(supports, relation, reports=["mortar"]).summary()
    assert err.value.code == "bad_relation"


@dataclass(frozen=True)
class _Plain:
    """A report that is a dataclass and nothing more."""

    method: str
    transfer_defect: float
    warnings: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class _Report(_Plain):
    """A report with ``to_dict``, as the tie builder writes it."""

    def to_dict(self) -> dict:
        return {"method": self.method, "transfer_defect": np.float64(self.transfer_defect), "warnings": list(self.warnings),
                "notes": list(self.notes)}


def test_near_nullspace_gives_the_unknowns_of_a_rigid_motion():
    mesh = two_blocks()
    modes = rigid_body_modes(mesh, orthonormal=False)
    supports = cons.build_constraints(mesh, study([{"kind": "frictionless", "faces": ids(5)}], type="modal"))
    np.testing.assert_array_equal(supports.near_nullspace(modes), np.asarray(supports.T.T @ modes))  # as the solver has it today
    assert supports.near_nullspace(modes[:, 0]).shape == (supports.n_free,)
    tied = compose(supports, face_relation(mesh, 11, 6), mesh=mesh)
    near = tied.near_nullspace(modes)
    assert near.shape == (tied.n_free, 6)
    # x, y and the turn about z fit the supports and the tie: the map gives them back, and they cost no energy
    fit = [0, 1, 5]
    assert np.abs(tied.T @ near[:, fit] - modes[:, fit]).max() <= 1e-12 * np.abs(modes).max()
    K = tied.reduce_matrix(assemble_stiffness(mesh, STEEL))
    assert np.abs(K @ near[:, fit]).max() <= 1e-10 * abs(K).max()
    # T^T modes is not that vector once the map is not orthonormal
    assert np.abs(tied.T @ (tied.T.T @ modes[:, fit]) - modes[:, fit]).max() > 0.1
    for c in (supports, tied):
        with pytest.raises(InputError) as err:
            c.near_nullspace(modes[:-1])
        assert err.value.code == "bad_vector"


# --------------------------------------------------------------------------- test 6: one number per node
def chain_matrix(k) -> sp.csr_array:
    """Conductance matrix of nodes in a row, ``k[i]`` between node i and node i + 1."""
    n = len(k) + 1
    A = np.zeros((n, n))
    for i, value in enumerate(k):
        A[np.ix_([i, i + 1], [i, i + 1])] += value * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return sp.csr_array(A)


def test_scalar_reduction_solves_a_chain_with_a_tied_node_in_closed_form():
    """Plan test 6. Five conductances in a row, node 2 held to the mean of nodes 1 and 3, the ends at given
    temperatures. With T2 the mean, the two conductances beside node 2 see half the difference T3 - T1 each,
    so they act as one conductance (k1 + k2) / 4 between nodes 1 and 3, in series with the rest."""
    k = np.array([2.0, 3.0, 5.0, 7.0, 11.0])
    hot, cold = 400.0, 300.0
    A = chain_matrix(k)
    relation = NodeRelation(6, [2], sp.csr_array(np.array([[0.0, 0.5, 0.0, 0.5, 0.0, 0.0]])), [1.0], np.zeros((1, 3)))
    red = ScalarReduction(relation, [0, 5], [hot, cold])
    assert red.free.tolist() == [1, 3, 4] and red.fixed.tolist() == [0, 5] and red.dependent.tolist() == [2]
    A_ff = red.reduce_matrix(A)
    assert A_ff.shape == (3, 3) and abs(A_ff - A_ff.T).max() == 0.0
    rhs = red.rhs(A, np.zeros(6))
    x = np.linalg.solve(A_ff.toarray(), rhs)
    T = red.expand(x)
    flow = (hot - cold) / (1.0 / k[0] + 4.0 / (k[1] + k[2]) + 1.0 / k[3] + 1.0 / k[4])
    T1 = hot - flow / k[0]
    T3 = T1 - 4.0 * flow / (k[1] + k[2])
    want = np.array([hot, T1, 0.5 * (T1 + T3), T3, T3 - flow / k[3], cold])
    assert np.abs(T - want).max() <= 1e-13 * hot
    assert red.residual(A_ff, x, rhs) <= 1e-14
    # held values that change in time go in at the call, as in the thermal solver's own reduction
    later = red.expand(np.linalg.solve(A_ff.toarray(), red.rhs(A, np.zeros(6), [hot + 50.0, cold])), [hot + 50.0, cold])
    assert np.abs(later - (want + 50.0 * (want - cold) / (hot - cold))).max() <= 1e-13 * hot
    # a heat source at the tied node is shared between the nodes it follows
    b = np.zeros(6)
    b[2] = 9.0
    assert np.abs(red.rhs(A, b) - rhs - np.array([4.5, 4.5, 0.0])).max() <= 1e-13 * hot


def test_scalar_reduction_lets_a_held_value_win_and_follows_held_nodes():
    k = np.array([2.0, 3.0, 5.0, 7.0, 11.0])
    A = chain_matrix(k)
    mean = NodeRelation(6, [2], sp.csr_array(np.array([[0.0, 0.5, 0.0, 0.5, 0.0, 0.0]])), [1.0], np.zeros((1, 3)))
    # the tied node itself is held: the relation is dropped there, and the chain is the plain one
    red = ScalarReduction(mean, [0, 2, 5], [400.0, 380.0, 300.0])
    assert red.free.tolist() == [1, 3, 4] and red.dependent.size == 0
    T = red.expand(np.linalg.solve(red.reduce_matrix(A).toarray(), red.rhs(A, np.zeros(6))))
    plain = np.linalg.solve(A.toarray()[np.ix_([1, 3, 4], [1, 3, 4])], -A.toarray()[np.ix_([1, 3, 4], [0, 2, 5])] @ [400.0, 380.0, 300.0])
    assert T[[0, 2, 5]].tolist() == [400.0, 380.0, 300.0] and np.abs(T[[1, 3, 4]] - plain).max() <= 1e-13 * 400.0
    # a node that the tied node follows is held: the tied node follows the held value
    red = ScalarReduction(mean, [0, 1, 5], [400.0, 350.0, 300.0])
    T = red.expand(np.linalg.solve(red.reduce_matrix(A).toarray(), red.rhs(A, np.zeros(6))))
    assert T[1] == 350.0 and T[2] == pytest.approx(0.5 * (350.0 + T[3]), rel=1e-14)
    # against multipliers: rows for the held values and for the relation
    rows = np.zeros((4, 6))
    rows[[0, 1, 2], [0, 1, 5]] = 1.0
    rows[3, [1, 2, 3]] = -0.5, 1.0, -0.5
    want, _, _ = saddle(A.toarray(), np.zeros(6), rows, np.array([400.0, 350.0, 300.0, 0.0]))
    assert np.abs(T - want).max() <= 1e-12 * 400.0
    assert ScalarReduction(mean, [0, 5], 350.0).values.tolist() == [350.0, 350.0]  # one value for every held node
    for bad in (lambda: ScalarReduction(mean, [0, 0], [1.0, 1.0]), lambda: ScalarReduction(mean, [6], [1.0]),
                lambda: ScalarReduction(mean, [0, 5], [1.0, 2.0, 3.0]), lambda: red.expand(np.zeros(5)),
                lambda: red.rhs(A, np.zeros(5))):
        with pytest.raises(InputError) as err:
            bad()
        assert err.value.code == "bad_vector"


def test_scalar_reduction_carries_the_offsets_of_a_relation_in_closed_form():
    """The chain of plan test 6, with node 2 held to the mean of nodes 1 and 3 plus ``c`` kelvin. The conductances beside
    node 2 then see half the difference T1 - T3 less ``c`` and plus ``c``; with q the flow through the chain,
    T1 - T3 = (4 q - 2 (k2 - k1) c) / (k1 + k2), and the drops along the chain add up to the difference of the ends."""
    k = np.array([2.0, 3.0, 5.0, 7.0, 11.0])
    hot, cold, c = 400.0, 300.0, 6.0
    A = chain_matrix(k)
    mean = sp.csr_array(np.array([[0.0, 0.5, 0.0, 0.5, 0.0, 0.0]]))
    red = ScalarReduction(DofRelation(6, [2], mean, [c]), [0, 5], [hot, cold])
    assert red.free.tolist() == [1, 3, 4] and red.fixed.tolist() == [0, 5] and red.dependent.tolist() == [2]
    assert red.start().tolist() == [hot, 0.0, c, 0.0, 0.0, cold]  # every unknown at zero: the held values and the offset
    A_ff = red.reduce_matrix(A)
    rhs = red.rhs(A, np.zeros(6))
    T = red.expand(np.linalg.solve(A_ff.toarray(), rhs))
    flow = (hot - cold + 2.0 * (k[2] - k[1]) * c / (k[1] + k[2])) / (1.0 / k[0] + 4.0 / (k[1] + k[2]) + 1.0 / k[3] + 1.0 / k[4])
    T1 = hot - flow / k[0]
    T3 = T1 - (4.0 * flow - 2.0 * (k[2] - k[1]) * c) / (k[1] + k[2])
    want = np.array([hot, T1, 0.5 * (T1 + T3) + c, T3, T3 - flow / k[3], cold])
    assert np.abs(T - want).max() <= 1e-13 * hot
    assert abs(k[3] * (T[3] - T[4]) - flow) <= 1e-12 * flow and abs(k[4] * (T[4] - T[5]) - flow) <= 1e-12 * flow
    # the offset changes the start and the right-hand side, not the matrix
    plain = ScalarReduction(DofRelation(6, [2], mean, [0.0]), [0, 5], [hot, cold])
    assert abs(A_ff - plain.reduce_matrix(A)).max() == 0.0
    assert np.abs(rhs - plain.rhs(A, np.zeros(6)) - np.array([0.5 * (k[1] - k[2]) * c, 0.5 * (k[2] - k[1]) * c, 0.0])).max() <= 1e-12 * hot
    assert np.abs(T - plain.expand(np.linalg.solve(A_ff.toarray(), plain.rhs(A, np.zeros(6))))).max() > 1.0  # and it matters
    # held values that change in time: the offset stays
    later = [hot + 50.0, cold]
    assert red.start(later).tolist() == [hot + 50.0, 0.0, c, 0.0, 0.0, cold]
    rows = np.zeros((3, 6))
    rows[[0, 1], [0, 5]] = 1.0
    rows[2, [1, 2, 3]] = -0.5, 1.0, -0.5
    want, _, _ = saddle(A.toarray(), np.zeros(6), rows, np.array([hot + 50.0, cold, c]))
    assert np.abs(red.expand(np.linalg.solve(A_ff.toarray(), red.rhs(A, np.zeros(6), later)), later) - want).max() <= 1e-12 * hot


def test_scalar_reduction_with_offsets_along_a_chain_and_beside_held_nodes():
    """Against multipliers: rows for the held values and for the relation, each with its value."""
    k = np.array([2.0, 3.0, 5.0, 7.0, 11.0])
    A = chain_matrix(k)
    b = np.array([0.0, 3.0, -2.0, 0.0, 5.0, 0.0])  # heat sources, one of them at a node that follows
    c, e = 6.0, -4.0
    weights = np.zeros((2, 6))
    weights[0, [1, 3]] = 0.5  # node 2 follows nodes 1 and 3
    weights[1, 2] = 1.0  # and node 4 follows node 2
    both = DofRelation(6, [2, 4], sp.csr_array(weights), [c, e])

    def solved(red: ScalarReduction) -> np.ndarray:
        return red.expand(np.linalg.solve(red.reduce_matrix(A).toarray(), red.rhs(A, b)))

    def by_multipliers(held: dict, relations: dict) -> np.ndarray:
        rows, values = [], []
        for node, value in held.items():
            rows.append(np.eye(6)[node])
            values.append(value)
        for node, (row, value) in relations.items():
            rows.append(np.eye(6)[node] - row)
            values.append(value)
        return saddle(A.toarray(), b, np.array(rows), np.array(values))[0]

    # a chain: node 4 is c + e above the mean of nodes 1 and 3
    red = ScalarReduction(both, [0, 5], [400.0, 300.0])
    assert red.free.tolist() == [1, 3] and red.dependent.tolist() == [2, 4]
    assert red.start().tolist() == [400.0, 0.0, c, 0.0, c + e, 300.0]
    T = solved(red)
    assert abs(T[2] - 0.5 * (T[1] + T[3]) - c) <= 1e-12 * 400.0 and abs(T[4] - T[2] - e) <= 1e-12 * 400.0
    want = by_multipliers({0: 400.0, 5: 300.0}, {2: (weights[0], c), 4: (weights[1], e)})
    assert np.abs(T - want).max() <= 1e-12 * 400.0
    # a node that the tied node follows is held: the tied node follows the held value, with the offset
    red = ScalarReduction(both, [0, 1, 5], [400.0, 350.0, 300.0])
    assert red.start().tolist() == [400.0, 350.0, 175.0 + c, 0.0, 175.0 + c + e, 300.0]
    T = solved(red)
    assert T[1] == 350.0 and T[2] == pytest.approx(0.5 * (350.0 + T[3]) + c, rel=1e-14)
    want = by_multipliers({0: 400.0, 1: 350.0, 5: 300.0}, {2: (weights[0], c), 4: (weights[1], e)})
    assert np.abs(T - want).max() <= 1e-12 * 400.0
    # the tied node itself is held: its row and its offset are dropped, the node that follows it keeps its own
    red = ScalarReduction(both, [0, 2, 5], [400.0, 380.0, 300.0])
    assert red.dependent.tolist() == [4] and red.start().tolist() == [400.0, 0.0, 380.0, 0.0, 380.0 + e, 300.0]
    T = solved(red)
    want = by_multipliers({0: 400.0, 2: 380.0, 5: 300.0}, {4: (weights[1], e)})
    assert np.abs(T - want).max() <= 1e-12 * 400.0 and T[4] == pytest.approx(380.0 + e, rel=1e-14)
    # a relation between nodes and one between dofs, in a list: the first has no offset, the second keeps its own
    mean = NodeRelation(6, [2], sp.csr_array(weights[:1]), [1.0], np.zeros((1, 3)))
    red = ScalarReduction([mean, DofRelation(6, [4], sp.csr_array(weights[1:]), [e])], [0, 5], [400.0, 300.0])
    assert red.dependent.tolist() == [2, 4] and red.start().tolist() == [400.0, 0.0, 0.0, 0.0, e, 300.0]
    want = by_multipliers({0: 400.0, 5: 300.0}, {2: (weights[0], 0.0), 4: (weights[1], e)})
    assert np.abs(solved(red) - want).max() <= 1e-12 * 400.0


def test_joint_conductance_is_a_conductance_in_series():
    """Two bars joined by a film: node 1 on one side, node 2 on the other, area a, conductance h per area."""
    k0, k1, h, a = 4.0, 6.0, 20.0, 0.05
    relation = NodeRelation(4, [2], sp.csr_array(np.array([[0.0, 1.0, 0.0, 0.0]])), [a], np.zeros((1, 3)))
    joint = joint_conductance(relation, h, lumped=True)  # single nodes: each area belongs to its node
    assert joint.shape == (4, 4) and abs(joint - joint.T).max() == 0.0
    want = np.zeros((4, 4))
    want[np.ix_([1, 2], [1, 2])] = h * a * np.array([[1.0, -1.0], [-1.0, 1.0]])
    np.testing.assert_allclose(joint.toarray(), want, rtol=0.0, atol=1e-15)
    A = np.zeros((4, 4))
    A[np.ix_([0, 1], [0, 1])] += k0 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    A[np.ix_([2, 3], [2, 3])] += k1 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    A = sp.csr_array(A) + joint
    none = NodeRelation(4, np.zeros(0, dtype=np.int64), sp.csr_array((0, 4)), np.zeros(0), np.zeros((0, 3)))
    red = ScalarReduction(none, [0, 3], [400.0, 300.0])
    T = red.expand(np.linalg.solve(red.reduce_matrix(A).toarray(), red.rhs(A, np.zeros(4))))
    flow = 100.0 / (1.0 / k0 + 1.0 / (h * a) + 1.0 / k1)
    assert np.abs(T - np.array([400.0, 400.0 - flow / k0, 300.0 + flow / k1, 300.0])).max() <= 1e-13 * 400.0
    # one conductance per dependent node, weights that spread the jump over two nodes
    spread = NodeRelation(4, [2, 3], sp.csr_array(np.array([[0.25, 0.75, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])), [a, 2.0 * a],
                          np.zeros((2, 3)))
    J = np.array([[-0.25, -0.75, 1.0, 0.0], [-1.0, 0.0, 0.0, 1.0]])
    np.testing.assert_allclose(joint_conductance(spread, [h, 3.0 * h], lumped=True).toarray(),
                               J.T @ np.diag([h * a, 6.0 * h * a]) @ J, rtol=0.0, atol=1e-14)
    with pytest.raises(NotSupportedError) as err:  # nothing says what the areas are integrals of
        joint_conductance(relation, h)
    assert err.value.code == "joint_basis_missing" and "lumped" in err.value.hint
    with pytest.raises(InputError) as err:
        joint_conductance(relation, -1.0)
    assert err.value.code == "bad_vector"
    backwards = NodeRelation(4, [2], sp.csr_array(np.array([[0.0, 1.0, 0.0, 0.0]])), [-a], np.zeros((1, 3)))
    with pytest.raises(InputError) as err:
        joint_conductance(backwards, h)
    assert err.value.code == "bad_relation"


def with_area_basis(mesh: Mesh, relation: NodeRelation, face: int) -> NodeRelation:
    """The relation with its change of basis, written out facet by facet: the areas of a mortar tie are integrals of
    ``TRI6_MODIFY @ N``, so nodal values are ``TRI6_MODIFY.T`` times the coefficients."""
    G = np.zeros((relation.n_dependent, relation.n_dependent))
    for tri in np.searchsorted(relation.dependent, tc.side_tris(mesh, [face])):
        G[tri] = 0.0  # a node of several facets has the same row in each
        G[np.ix_(tri, tri)] = ties.TRI6_MODIFY.T
    return dataclasses.replace(relation, nodal_from_area_basis=sp.csr_array(G))


@pytest.mark.parametrize("h", [2e3, 2e4, 2e6])
@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("lower, upper", [((2, 2, 1), (3, 3, 1)), ((3, 3, 1), (5, 5, 1)), ((2, 2, 2), (3, 3, 2))],
                         ids=["2:3", "3:5", "2:3 two layers"])
def test_a_joint_between_two_blocks_conducts_as_the_closed_form(lower, upper, dependent, h):
    """Two blocks whose meshes do not match, joined by a film alone: the flux is that of three resistances in a row
    and the temperature is linear in each block."""
    k, height, side, hot, cold = 45.0, 0.01, 0.02, 400.0, 300.0
    mesh = tc.two_blocks(side, height, lower=lower, upper=upper)
    _, relation, _ = tc.build_tie(mesh, tie_dependent=dependent)
    relation = with_area_basis(mesh, relation, tc.LOWER_TOP if dependent == "a" else tc.UPPER_BOTTOM)
    material = Material(name="block", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, conductivity=k)
    K = sp.csr_array(assemble_conductivity(mesh, {1: material, 2: material}))
    bottom, top = mesh.face_nodes(5), mesh.face_nodes(12)
    held = np.r_[bottom, top]
    loose = np.setdiff1d(np.arange(mesh.n_nodes), held)
    flux = (hot - cold) / (height / k + 1.0 / h + height / k)
    z, above = mesh.nodes[:, 2], np.isin(np.arange(mesh.n_nodes), mesh.tets[mesh.tet_body == 2])
    want = np.where(above, cold + flux * (2.0 * height - z) / k, hot - flux * z / k)

    def solved(joint) -> tuple[float, float]:
        """Relative error of the flux and largest error of a temperature over the difference."""
        A = K + joint
        T = np.zeros(mesh.n_nodes)
        T[bottom], T[top] = hot, cold
        T[loose] = spla.spsolve(sp.csc_array(A[loose][:, loose]), -(A[loose][:, held] @ T[held]))
        return abs((A @ T)[bottom].sum() / (flux * side**2) - 1.0), np.abs(T - want).max() / (hot - cold)

    joint = joint_conductance(relation, h)
    assert abs(joint - joint.T).max() <= 1e-15 * abs(joint).max()
    assert max(solved(joint)) <= 1e-10
    assert max(solved(joint_conductance(relation, h, lumped=True))) > 5e-4  # node by node it is not exact on these facets


def test_the_change_of_basis_of_a_relation_is_checked():
    weights = sp.csr_array(np.array([[1.0, 0.0, 0.0, 0.0, 0.0]] * 3))
    make = lambda basis: NodeRelation(5, [2, 3, 4], weights, np.ones(3), np.zeros((3, 3)), basis)  # noqa: E731
    good = np.array([[1.0, 0.0, 0.0], [0.2, 0.6, 0.2], [0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(make(sp.csr_array(good)).nodal_from_area_basis.toarray(), good)
    J = np.linalg.solve(good, np.hstack([-weights.toarray()[:, :2], np.eye(3)]))
    np.testing.assert_allclose(joint_conductance(make(sp.csr_array(good)), 7.0).toarray(), 7.0 * J.T @ J, rtol=0.0, atol=1e-13)
    chained = np.array([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.0, 0.2, 0.8]])  # names a node whose own row is mixed
    lacking = np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 1.0]])  # leaves out its own node
    for basis in (good, sp.csr_array(good[:2]), sp.csr_array(2.0 * good), sp.csr_array(chained), sp.csr_array(lacking),
                  sp.csr_array(good * np.nan)):
        with pytest.raises(InputError) as err:
            make(basis)
        assert err.value.code == "bad_relation"
