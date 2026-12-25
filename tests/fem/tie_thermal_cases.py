"""Blocks, conductivity matrix and small solves shared by the thermal tests of a tie. This file holds no tests.

The conductivity matrix is built here from the gradients of the shape functions, so the tests of the scalar reduction do
not lean on ``fea.fem.thermal``. One test compares the two.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tie_cases as tc

from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_stiffness
from fea.fem.loads import assemble_loads
from fea.fem.mpc import NodeRelation, ScalarReduction
from fea.fem.recovery import strain_stress_ip
from fea.fem.shape import tet10_grad
from fea.fem.thermoelastic import THERMAL_DEGREE_FOR_POINTS
from fea.fem.ties import build_tied_constraints

SIDE = 0.02  # m: side length of the joint
#: Faces of ``stack``: the block with number k (from 0) has the faces 6 k + 1 to 6 k + 6 on x low, x high, y low, y high,
#: z low, z high.
X_LOW, X_HIGH, Y_LOW, Y_HIGH, Z_LOW, Z_HIGH = 1, 2, 3, 4, 5, 6
#: The rule with four points, exact for polynomials of degree 2.
_A, _B = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0, (5.0 - np.sqrt(5.0)) / 20.0
FOUR_POINTS = np.array([[_B, _B, _B], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A]])


# ------------------------------------------------------------------------------------------------ meshes
def stack(divisions, heights, gap: float = 0.0) -> Mesh:
    """Blocks of ``SIDE`` by ``SIDE`` on top of each other with separate nodes, body 1 at the bottom: ``divisions`` holds
    the (nx, ny, nz) of each and ``heights`` its height. ``gap`` is left open at every joint."""
    parts, z = [], 0.0
    for k, (cells, height) in enumerate(zip(divisions, heights, strict=True)):
        parts.append(tc.shift_faces(box_mesh((SIDE, SIDE, height), cells, origin=(0.0, 0.0, z), body=k + 1), 6 * k))
        z += height + gap
    return tc.merge_meshes(parts)


def body_nodes(mesh: Mesh, body: int) -> np.ndarray:
    return np.unique(mesh.tets[mesh.tet_body == body])


def with_points(mesh: Mesh, points: dict[int, tuple[float, float, float]]) -> Mesh:
    """The mesh with faces of one node each, as face id -> place of the node, so that a support can hold a single node
    (a triangle collapsed onto it, as in ``test_thermoelastic.py``)."""
    nodes = []
    for x in points.values():
        away = np.linalg.norm(mesh.nodes - np.asarray(x), axis=1)
        nodes.append(int(away.argmin()))
        assert away.min() < 1e-9
    zeros = np.zeros(len(nodes), dtype=np.int64)
    return Mesh(mesh.nodes, mesh.tets, mesh.tet_body, np.vstack([mesh.tris, np.repeat(np.array(nodes)[:, None], 6, axis=1)]),
                np.concatenate([mesh.tri_face, list(points)]), np.concatenate([mesh.tri_tet, zeros]),
                np.concatenate([mesh.tri_local, zeros]))


# ---------------------------------------------------------------------------------------- thermal stress
def solid(youngs: float, alpha: float, poisson: float = 0.3) -> Material:
    return Material(name=f"E {youngs:g}", youngs_modulus=youngs, poisson_ratio=poisson, density=7800.0, thermal_expansion=alpha)


def thermal_stress(mesh: Mesh, study, materials: dict[int, Material], delta_t: np.ndarray, points: int = 4) -> SimpleNamespace:
    """The response to a given change of temperature per node, by the calls a product solve makes with the tied map in
    the place of the supports: displacement (n, 3), stress at the integration points, reactions and force of each tie."""
    K = assemble_stiffness(mesh, materials, rule_points=points)
    f = assemble_loads(mesh, study, materials, delta_t_nodal=delta_t, thermal_degree=THERMAL_DEGREE_FOR_POINTS[points])
    constraints = build_tied_constraints(mesh, study)
    A, b = constraints.reduce(K, f)
    u = constraints.expand(spla.spsolve(sp.csc_array(A), b))
    stress = strain_stress_ip(mesh, materials, u, delta_t_nodal=delta_t, rule_points=points)[1]
    return SimpleNamespace(displacement=u.reshape(-1, 3), stress=stress, constraints=constraints,
                           reactions=constraints.reactions(K, u, f), tie_forces=constraints.tie_resultants(K, u, f))


# -------------------------------------------------------------------------------------------- conduction
def _gradients(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Gradients (ne, 4, 10, 3) of the shape functions at the four points, and the volume (ne, 4) of each point."""
    x = mesh.nodes[mesh.tets]
    local = tet10_grad(FOUR_POINTS)  # (4, 10, 3)
    jacobian = np.einsum("qai,eaj->eqij", local, x)  # dx_j / dxi_i
    gradient = np.einsum("eqji,qai->eqaj", np.linalg.inv(jacobian), local)
    return gradient, np.linalg.det(jacobian) / 24.0


def conductivity_matrix(mesh: Mesh, k: dict[int, float]) -> sp.csr_array:
    """``int k grad N_a . grad N_b dV`` in W/K, with one conductivity ``k`` per body id; exact on straight elements."""
    gradient, volume = _gradients(mesh)
    each = np.array([k[int(body)] for body in mesh.tet_body])
    blocks = np.einsum("e,eq,eqai,eqbi->eab", each, volume, gradient, gradient)
    shape = blocks.shape
    rows, columns = np.broadcast_to(mesh.tets[:, :, None], shape), np.broadcast_to(mesh.tets[:, None, :], shape)
    return sp.csr_array((blocks.ravel(), (rows.ravel(), columns.ravel())), shape=(mesh.n_nodes, mesh.n_nodes))


def flux(mesh: Mesh, k: dict[int, float], temperature: np.ndarray) -> np.ndarray:
    """``-k grad T`` in W/m^2 at the four points of every element, (ne, 4, 3)."""
    each = np.array([k[int(body)] for body in mesh.tet_body])
    return -each[:, None, None] * np.einsum("eqai,ea->eqi", _gradients(mesh)[0], temperature[mesh.tets])


def no_relation(mesh: Mesh) -> NodeRelation:
    """The relation in which no node follows another: what ``ScalarReduction`` takes when joints only conduct."""
    return NodeRelation(mesh.n_nodes, np.zeros(0, dtype=np.int64), sp.csr_array((0, mesh.n_nodes)), np.zeros(0), np.zeros((0, 3)))


def solve_reduced(reduction: ScalarReduction, A, b: np.ndarray) -> np.ndarray:
    """The field at every node, by the calls of ``ScalarReduction`` in their order."""
    A_ff, rhs = reduction.reduce_matrix(A), reduction.rhs(A, b)
    x = spla.spsolve(sp.csc_array(A_ff), rhs)
    assert reduction.residual(A_ff, x, rhs) <= 1e-12
    return reduction.expand(x)


def held_heat(relation: NodeRelation, reduction: ScalarReduction, A, b: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Heat (W) that each held node puts in, in the order of ``reduction.fixed``.

    What the equations leave over at a held node is only a part of it: a node of the tie that follows held nodes hands
    its own rest on to them, by its weights. Holds for ties that are not chained."""
    rest = A @ temperature - b
    follows = np.isin(relation.dependent, reduction.dependent)
    handed = relation.weights[follows].T @ rest[relation.dependent[follows]]
    return (rest + handed)[reduction.fixed]


def multiplier_solve(relation: NodeRelation, fixed: np.ndarray, values: np.ndarray, A, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same problem as one dense system with a multiplier for every held node and for every tied node that is not
    held: the field, and the multipliers of the held nodes (the heat in W they put in)."""
    n = relation.n_nodes
    rows = np.zeros((relation.n_dependent, n))
    rows[np.arange(relation.n_dependent), relation.dependent] = 1.0
    rows = (rows - relation.weights.toarray())[~np.isin(relation.dependent, fixed)]
    C = np.vstack([np.eye(n)[fixed], rows])
    size = np.abs(A).max()  # the multipliers in the unit of the matrix, for a well scaled system
    whole = np.block([[A.toarray(), -size * C.T], [-size * C, np.zeros((len(C), len(C)))]])
    x = np.linalg.solve(whole, np.concatenate([b, -size * values, np.zeros(len(rows))]))
    return x[:n], size * x[n : n + fixed.size]
