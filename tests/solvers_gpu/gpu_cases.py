"""Test matrices for the GPU solver: P2 tetrahedral linear elasticity from scikit-fem.

Every case is a tensor grid from ``MeshTet.init_tensor`` clamped on one face. Three families:

* ``block``: a stubby solid, well conditioned, worst case for fill-in.
* ``plate``: a 100 x 100 x 1 mm cantilever plate (thin wall, bending dominated).
* ``tube``: a 100 x 100 mm square tube with a 1 mm wall and two elements through the wall.

Units are SI. The stiffness ``K`` and the consistent mass ``M`` are condensed to the free dofs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

E_ALU = 70e9  # Pa
NU_ALU = 0.33
RHO_ALU = 2700.0  # kg/m^3


@dataclass
class Case:
    name: str
    K: sp.csr_matrix  # float64, SPD, both triangles, sorted indices
    M: sp.csr_matrix | None  # consistent mass on the same dofs (None when not requested)
    b: np.ndarray  # transverse body-force load
    info: dict

    @property
    def n(self) -> int:
        return self.K.shape[0]


#: Elements per einsum batch; bounds the transient memory of the vectorised assembly.
_CHUNK = 20000


def _assemble(mesh, *, clamp, load_dir: int, with_mass: bool, name: str, info: dict) -> Case:
    """Vectorised P2 elasticity assembly on scikit-fem's mesh, basis functions, quadrature and dof numbering.

    ``skfem.models.elasticity.linear_elasticity`` loops over all 900 pairs of vector basis functions in
    Python (about 2 ms per element here), so the same integrals are evaluated with one einsum per batch:
    K[(a,i),(b,j)] = int lam d_i(phi_a) d_j(phi_b) + mu d_j(phi_a) d_i(phi_b) + mu delta_ij grad(phi_a).grad(phi_b).
    ``test_gpu_cases.py`` checks this against scikit-fem's own form. Dofs are 3 * node + component.
    """
    from skfem import Basis, BilinearForm, ElementTetP2, LinearForm
    from skfem.models.elasticity import lame_parameters

    lam, mu = lame_parameters(E_ALU, NU_ALU)
    basis = Basis(mesh, ElementTetP2(), intorder=2)  # exact: the tets are affine, so gradients are linear
    nel = mesh.t.shape[1]
    nn = basis.N
    edofs = basis.element_dofs  # (10, nel) scalar dof numbers
    vdofs = (3 * edofs.T[:, :, None] + np.arange(3)[None, None, :]).reshape(nel, 30)  # (nel, 30)
    grad = np.stack([basis.basis[a][0].grad for a in range(10)], axis=0)  # (10, 3, nel, nq)
    eye = np.eye(3)
    rows = np.repeat(vdofs, 30, axis=1).ravel().astype(np.int64)
    cols = np.tile(vdofs, (1, 30)).ravel().astype(np.int64)
    vals = np.empty(nel * 900)
    for s in range(0, nel, _CHUNK):
        e = slice(s, min(s + _CHUNK, nel))
        g = grad[:, :, e, :]
        G = np.einsum("aieq,bjeq,eq->eabij", g, g, basis.dx[e], optimize=True)  # int d_i(phi_a) d_j(phi_b)
        tr = np.einsum("eabii->eab", G)
        Ke = lam * G + mu * G.transpose(0, 1, 2, 4, 3) + mu * tr[:, :, :, None, None] * eye
        vals[s * 900 : e.stop * 900] = Ke.transpose(0, 1, 3, 2, 4).reshape(-1)
    ndof = 3 * nn
    K = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()  # explicit zeros are kept

    @LinearForm
    def body(v, w):
        return RHO_ALU * 9.81 * v

    f = np.zeros(ndof)
    f[load_dir::3] = body.assemble(basis)
    fixed_nodes = basis.get_dofs(clamp).all()
    free_nodes = np.setdiff1d(np.arange(nn), fixed_nodes)
    free = (3 * free_nodes[:, None] + np.arange(3)[None, :]).ravel()
    Kff = K[free][:, free].tocsr()
    Kff = ((Kff + Kff.T) * 0.5).tocsr()  # remove assembly round-off asymmetry
    Kff.sort_indices()
    M = None
    if with_mass:
        mbasis = Basis(mesh, ElementTetP2(), intorder=4)

        @BilinearForm
        def mass(u, v, w):
            return RHO_ALU * u * v

        Ms = mass.assemble(mbasis).tocsr()
        Mf = sp.kron(Ms, sp.identity(3), format="csr")[free][:, free].tocsr()
        Mf = ((Mf + Mf.T) * 0.5).tocsr()
        Mf.sort_indices()
        Kff, M = _on_union_pattern(Kff, Mf)
    info = dict(info, nodes=int(nn), tets=int(nel), dofs=int(Kff.shape[0]), nnz=int(Kff.nnz))
    return Case(name=name, K=Kff, M=M, b=np.asarray(f[free], dtype=np.float64), info=info)


def _on_union_pattern(A: sp.csr_matrix, B: sp.csr_matrix) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Return A and B stored on the union of their sparsity patterns (explicit zeros where needed)."""
    P = (abs(A) + abs(B)).tocsr()
    P.sort_indices()
    n = P.shape[0]

    def keys(X):
        return np.repeat(np.arange(n, dtype=np.int64), np.diff(X.indptr)) * n + X.indices

    kp = keys(P)
    out = []
    for X in (A, B):
        data = np.zeros(P.nnz)
        data[np.searchsorted(kp, keys(X))] = X.data
        out.append(sp.csr_matrix((data, P.indices.copy(), P.indptr.copy()), shape=P.shape))
    return out[0], out[1]


def reference_stiffness(mesh) -> tuple[sp.csr_matrix, object]:
    """scikit-fem's own (slow) vector-P2 elasticity form and its basis, for checking ``_assemble`` on small meshes."""
    from skfem import Basis, ElementTetP2, ElementVector
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    basis = Basis(mesh, ElementVector(ElementTetP2()), intorder=4)
    lam, mu = lame_parameters(E_ALU, NU_ALU)
    return linear_elasticity(lam, mu).assemble(basis).tocsr(), basis


def block(n: int = 8, *, with_mass: bool = False) -> Case:
    """A 100 x 100 x 100 mm solid cube with n elements per edge, clamped at x = 0."""
    from skfem import MeshTet

    g = np.linspace(0.0, 0.1, n + 1)
    mesh = MeshTet.init_tensor(g, g, g)
    return _assemble(
        mesh, clamp=lambda x: x[0] < 1e-9, load_dir=2, with_mass=with_mass, name=f"block{n}", info={"family": "block", "aspect": 1.0}
    )


def plate(nx: int = 20, nz: int = 1, *, thickness: float = 1e-3, with_mass: bool = False) -> Case:
    """A 100 x 100 x 1 mm plate, nx x nx x nz elements, clamped on the face x = 0, loaded across."""
    from skfem import MeshTet

    g = np.linspace(0.0, 0.1, nx + 1)
    z = np.linspace(0.0, thickness, nz + 1)
    mesh = MeshTet.init_tensor(g, g, z)
    aspect = (0.1 / nx) / (thickness / nz)
    return _assemble(
        mesh,
        clamp=lambda x: x[0] < 1e-9,
        load_dir=2,
        with_mass=with_mass,
        name=f"plate{nx}x{nz}",
        info={"family": "plate", "aspect": aspect, "thickness": thickness},
    )


def tube(
    nc: int = 10,
    nl: int = 20,
    *,
    width: float = 0.1,
    length: float = 0.2,
    wall: float = 1e-3,
    wall_divs: int = 2,
    with_mass: bool = False,
) -> Case:
    """A square tube (width x width, 1 mm wall, wall_divs elements through the wall), clamped at z = 0.

    ``nc`` is the number of elements across the inner width, ``nl`` along the length.
    """
    from skfem import MeshTet

    w = np.linspace(0.0, wall, wall_divs + 1)
    inner = np.linspace(wall, width - wall, nc + 1)
    g = np.unique(np.concatenate([w, inner, width - w]))
    z = np.linspace(0.0, length, nl + 1)
    mesh = MeshTet.init_tensor(g, g, z)
    c = mesh.p[:, mesh.t].mean(axis=1)  # element centroids
    inside = (c[0] > wall) & (c[0] < width - wall) & (c[1] > wall) & (c[1] < width - wall)
    mesh = mesh.remove_elements(np.nonzero(inside)[0])
    aspect = max((width - 2 * wall) / nc, length / nl) / (wall / wall_divs)
    return _assemble(
        mesh,
        clamp=lambda x: x[2] < 1e-9,
        load_dir=0,
        with_mass=with_mass,
        name=f"tube{nc}x{nl}",
        info={"family": "tube", "aspect": aspect, "wall": wall, "wall_divs": wall_divs},
    )


FAMILIES = {"block": block, "plate": plate, "tube": tube}


def cached(family: str, *args, cache_dir: Path, with_mass: bool = False, **kwargs) -> Case:
    """Build a case or load it from ``cache_dir`` (benchmarks reuse the big matrices)."""
    tag = "_".join([family, *map(str, args), *(f"{k}{v}" for k, v in sorted(kwargs.items())), "m" if with_mass else "k"])
    path = Path(cache_dir) / f"{tag}.npz"
    if path.is_file():
        d = np.load(path, allow_pickle=True)
        K = sp.csr_matrix((d["K_data"], d["K_indices"], d["K_indptr"]), shape=tuple(d["shape"]))
        M = sp.csr_matrix((d["M_data"], d["K_indices"], d["K_indptr"]), shape=tuple(d["shape"])) if "M_data" in d else None
        return Case(name=str(d["name"]), K=K, M=M, b=d["b"], info=d["info"].item())
    case = FAMILIES[family](*args, with_mass=with_mass, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"M_data": case.M.data} if case.M is not None else {}
    np.savez(
        path,
        K_data=case.K.data,
        K_indices=case.K.indices,
        K_indptr=case.K.indptr,
        shape=np.array(case.K.shape),
        b=case.b,
        name=case.name,
        info=np.array(case.info, dtype=object),
        **extra,
    )
    return case


E_STEEL = 210e9
NU_STEEL = 0.3
RHO_STEEL = 7850.0


def fea_plate(
    size: tuple[float, float, float] = (0.2, 0.04, 0.0005), divisions: tuple[int, int, int] = (40, 8, 1)
) -> Case:
    """Steel cantilever plate from the project's own mesh and assembly (TET10, face x = 0 fixed), z-force on every node.

    The default, 200 x 40 x 0.5 mm with one element through the thickness, has 12,240 dofs and a condition
    number of about 1e12: the case on which a single-precision MUMPS factor loses positive definiteness.
    """
    from fea.core.materials import Material
    from fea.core.testing import box_mesh
    from fea.fem.assembly import assemble_stiffness

    mesh = box_mesh(size, divisions)
    steel = Material(name="steel", youngs_modulus=E_STEEL, poisson_ratio=NU_STEEL, density=RHO_STEEL)
    K = assemble_stiffness(mesh, {1: steel}).tocsr()
    fixed_nodes = np.flatnonzero(mesh.nodes[:, 0] < 1e-9 * size[0])
    fixed = (3 * fixed_nodes[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    Kff = K[free][:, free].tocsr()
    Kff.sort_indices()
    b = np.where(free % 3 == 2, -1.0e3, 0.0)
    name = f"fea_plate{'x'.join(str(d) for d in divisions)}_t{size[2] * 1e3:g}mm"
    info = {"family": "fea_plate", "aspect": size[0] / size[2], "nodes": int(len(mesh.nodes)), "tets": int(len(mesh.tets)),
            "dofs": int(Kff.shape[0]), "nnz": int(Kff.nnz)}  # fmt: skip
    return Case(name=name, K=Kff, M=None, b=b, info=info)
