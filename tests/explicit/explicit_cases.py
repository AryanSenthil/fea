"""Reference matrices and small helpers shared by the explicit-dynamics tests."""

import numpy as np

from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris
from fea.core.testing import tet4_to_tet10
from fea.fem.elemgeom import tri_geometry
from fea.fem.shape import tri_rule_degree


def material(name="test", E=200e9, nu=0.3, rho=7800.0, **extra) -> Material:
    return Material(name=name, youngs_modulus=E, poisson_ratio=nu, density=rho, **extra)


def wave_speeds(mat: Material) -> tuple[float, float]:
    """Dilatational speed sqrt((lambda + 2 mu) / rho) and bar speed sqrt(E / rho)."""
    return float(np.sqrt((mat.lame_lambda + 2 * mat.shear_modulus) / mat.density)), float(np.sqrt(mat.youngs_modulus / mat.density))


def skfem_matrices(mesh: Mesh, mat: Material):
    """Stiffness and consistent mass from scikit-fem in this project's dof order. Straight-sided meshes only."""
    from skfem import Basis, BilinearForm, ElementTetP2, ElementVector, MeshTet
    from skfem.helpers import dot
    from skfem.models.elasticity import linear_elasticity

    corners = np.unique(mesh.tets[:, :4])
    assert corners[-1] == len(corners) - 1, "corner nodes must be numbered first"
    mt = MeshTet(np.ascontiguousarray(mesh.nodes[corners].T), np.ascontiguousarray(mesh.tets[:, :4].T.astype(np.int64)))
    basis = Basis(mt, ElementVector(ElementTetP2()))
    stiff = linear_elasticity(mat.lame_lambda, mat.shear_modulus).assemble(basis)

    @BilinearForm
    def mass_form(u, v, w):
        return mat.density * dot(u, v)

    mass = mass_form.assemble(basis)
    pairs = np.sort(mesh.tets[:, TET_EDGES], axis=2).reshape(-1, 2)
    lookup = dict(zip(map(tuple, pairs.tolist()), mesh.tets[:, 4:].reshape(-1).tolist(), strict=True))
    edge_nodes = np.array([lookup[tuple(sorted(e))] for e in mt.edges.T.tolist()])
    perm = np.empty(mesh.n_dof, dtype=np.int64)  # perm[our dof] = scikit-fem dof
    for c in range(3):
        perm[3 * corners + c] = basis.nodal_dofs[c]
        perm[3 * edge_nodes + c] = basis.edge_dofs[c]
    return stiff.tocsr()[perm][:, perm].tocsr(), mass.tocsr()[perm][:, perm].tocsr()


def face_traction(mesh: Mesh, face_id: int, traction) -> np.ndarray:
    """Consistent nodal forces (n_nodes, 3) of a uniform traction [Pa] on one tagged face."""
    tris = mesh.tris[mesh.face_tris(face_id)]
    points, weights = tri_rule_degree(4)
    shape, wda, _, _ = tri_geometry(mesh.nodes, tris, points, weights)
    per_node = wda @ shape  # (nt, 6) integral of N_a over each triangle
    out = np.zeros((mesh.n_nodes, 3))
    np.add.at(out, tris.reshape(-1), per_node.reshape(-1)[:, None] * np.asarray(traction, dtype=float)[None, :])
    return out


def dofs(nodes, comps=(0, 1, 2)) -> np.ndarray:
    """Dof numbers of the given components of the given nodes."""
    return (3 * np.asarray(nodes)[:, None] + np.asarray(comps)[None, :]).reshape(-1)


def regular_tet_mesh(edge: float = 1.0) -> Mesh:
    """One regular tetrahedron as a TET10 mesh."""
    pts = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], dtype=float) * edge / (2 * np.sqrt(2))
    tet4 = np.array([[0, 1, 2, 3]])
    x = pts[tet4[0]]
    if np.dot(np.cross(x[1] - x[0], x[2] - x[0]), x[3] - x[0]) < 0:
        tet4 = tet4[:, [0, 2, 1, 3]]
    nodes, tets = tet4_to_tet10(pts, tet4)
    tris, tri_tet, tri_local = boundary_tris(tets)
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=np.ones(1, np.int32), tris=tris, tri_face=np.ones(len(tris), np.int32),
                tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def rotation(axis, angle: float) -> np.ndarray:
    """Rotation matrix about ``axis`` by ``angle`` radians (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def quarter_cylinder(radius: float, length: float, n_radial: int, n_axial: int) -> Mesh:
    """A quarter of a cylinder along z (x >= 0, y >= 0) with curved TET10 elements, from a box mesh.

    The square cross-section is mapped to the quarter disc by the concentric map (radius = larger
    coordinate, angle proportional to the ratio of the two); the kink of that map lies on the plane
    x = y, which is a plane of element faces in the Kuhn split, so every element stays smooth.
    Face tags are those of the box: x0 and y0 are the symmetry planes, x1 and y1 the cylinder wall.
    """
    from fea.core.testing import box_mesh

    box = box_mesh((radius, radius, length), (n_radial, n_radial, n_axial))
    x, y = box.nodes[:, 0], box.nodes[:, 1]
    r = np.maximum(x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.where(x >= y, 0.25 * np.pi * y / x, 0.5 * np.pi - 0.25 * np.pi * x / y)
    phi = np.where(r > 0.0, phi, 0.0)
    nodes = np.column_stack([r * np.cos(phi), r * np.sin(phi), box.nodes[:, 2]])
    nodes[np.abs(nodes) < 1e-15 * radius] = 0.0  # keep the symmetry planes exactly flat
    mesh = Mesh(nodes=nodes, tets=box.tets, tet_body=box.tet_body, tris=box.tris, tri_face=box.tri_face,
                tri_tet=box.tri_tet, tri_local=box.tri_local)
    mesh.validate()
    return mesh
