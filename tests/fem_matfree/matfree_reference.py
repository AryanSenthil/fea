"""Reference matrices from scikit-fem, mapped explicitly into the engine's dof order, and test meshes."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from fea.core.mesh import Mesh
from fea.core.testing import box_mesh


def curved_box(divisions=(3, 3, 2), amplitude: float = 0.06, two_bodies: bool = True) -> Mesh:
    """A box mesh pushed through a smooth map, so element edges are curved (mid-edge nodes off the chords)."""
    base = box_mesh((1.0, 0.8, 0.6), divisions)
    x, y, z = base.nodes.T
    a = amplitude
    nodes = np.column_stack([
        x + a * np.sin(np.pi * y / 0.8) * np.sin(np.pi * z / 0.6),
        y + a * np.sin(np.pi * z / 0.6) * np.sin(np.pi * x),
        z + a * np.sin(np.pi * x) * np.sin(np.pi * y / 0.8) + 0.5 * a * x * y,
    ])
    body = base.tet_body.copy()
    if two_bodies:
        body[base.nodes[base.tets[:, :4]].mean(axis=1)[:, 0] > 0.5] = 2
    mesh = Mesh(nodes=nodes, tets=base.tets, tet_body=body, tris=base.tris, tri_face=base.tri_face,
                tri_tet=base.tri_tet, tri_local=base.tri_local, meta={"curved": True})
    mesh.validate()
    return mesh


def straight_box(divisions=(3, 2, 2), two_bodies: bool = True) -> Mesh:
    base = box_mesh((1.0, 0.8, 0.6), divisions)
    if two_bodies:
        base.tet_body[base.nodes[base.tets[:, :4]].mean(axis=1)[:, 0] > 0.5] = 2
    return base


def _skfem_mesh(mesh: Mesh):
    from skfem import MeshTet2

    m = MeshTet2(doflocs=mesh.nodes.T.copy(), t=mesh.tets.T.copy())
    # scalar P2 dof s of scikit-fem sits at m.doflocs[:, s]; find the engine node with those coordinates
    dist, our_node = cKDTree(mesh.nodes).query(m.doflocs.T)
    assert dist.max() < 1e-12 * max(1.0, np.abs(mesh.nodes).max()), "scikit-fem dof locations do not match the nodes"
    return m, our_node


def _assemble(mesh: Mesh, elem, form_for_body, points, weights):
    from skfem import Basis, asm

    m, _ = _skfem_mesh(mesh)
    K = None
    for body in np.unique(mesh.tet_body):
        basis = Basis(m, elem, elements=np.flatnonzero(mesh.tet_body == body), quadrature=(points.T.copy(), weights))
        kb = asm(form_for_body(int(body)), basis)
        K = kb if K is None else K + kb
    return m, basis, K


def skfem_elastic(mesh: Mesh, materials: dict, points: np.ndarray, weights: np.ndarray) -> sp.csr_matrix:
    """Elastic stiffness from scikit-fem (ElementVector(ElementTetP2)), rows/cols in engine dof order 3*node+c."""
    from skfem import ElementTetP2, ElementVector
    from skfem.models.elasticity import linear_elasticity

    def form(body):
        mat = materials[body]
        return linear_elasticity(mat.lame_lambda, mat.shear_modulus)

    m, basis, K = _assemble(mesh, ElementVector(ElementTetP2()), form, points, weights)
    _, our_node = _skfem_mesh(mesh)
    nv = m.nvertices
    sk2our = np.empty(3 * mesh.n_nodes, dtype=np.int64)
    for c in range(3):
        sk2our[basis.nodal_dofs[c]] = 3 * our_node[:nv] + c
        sk2our[basis.edge_dofs[c]] = 3 * our_node[nv:] + c
    return _permute(K, sk2our)


def skfem_conduction(mesh: Mesh, materials: dict, points: np.ndarray, weights: np.ndarray) -> sp.csr_matrix:
    """Conduction matrix k grad(u).grad(v) from scikit-fem (ElementTetP2), rows/cols in engine node order."""
    from skfem import BilinearForm, ElementTetP2
    from skfem.helpers import dot, grad

    def form(body):
        k = materials[body].conductivity

        @BilinearForm
        def a(u, v, w):
            return k * dot(grad(u), grad(v))

        return a

    m, basis, K = _assemble(mesh, ElementTetP2(), form, points, weights)
    _, our_node = _skfem_mesh(mesh)
    nv = m.nvertices
    sk2our = np.empty(mesh.n_nodes, dtype=np.int64)
    sk2our[basis.nodal_dofs[0]] = our_node[:nv]
    sk2our[basis.edge_dofs[0]] = our_node[nv:]
    return _permute(K, sk2our)


def _permute(K, sk2our) -> sp.csr_matrix:
    coo = K.tocoo()
    out = sp.coo_matrix((coo.data, (sk2our[coo.row], sk2our[coo.col])), shape=K.shape).tocsr()
    out.sum_duplicates()
    out.sort_indices()
    return out


def constrain(K: sp.csr_matrix, fixed: np.ndarray) -> sp.csr_matrix:
    """Zero the rows and columns of ``fixed`` and put ones on their diagonal."""
    keep = np.ones(K.shape[0])
    keep[fixed] = 0.0
    D = sp.diags(keep)
    E = sp.diags(1.0 - keep)
    return (D @ K @ D + E).tocsr()
