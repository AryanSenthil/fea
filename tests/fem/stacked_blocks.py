"""Blocks meshed apart and put against each other, for the tests of heat across a contact.

Every block is its own mesh: where two of them touch, each has its own nodes and its own triangles, and the two sets
of triangles do not match. Body ``i`` (from 1) is block ``i``; its six faces are ``6 (i - 1) + 1 .. 6 i`` in the order
x0, x1, y0, y1, z0, z1 (``fea.core.testing.BOX_FACES``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh

FACES_PER_BLOCK = 6
#: Position of a face among the six of its block.
X0, X1, Y0, Y1, Z0, Z1 = 1, 2, 3, 4, 5, 6


def face(block: int, side: int) -> int:
    """The face id of ``side`` (X0 .. Z1) of block ``block`` (from 1)."""
    return FACES_PER_BLOCK * (block - 1) + side


def join(meshes: Sequence[Mesh]) -> Mesh:
    """One mesh of several that share no nodes: body ``i`` (from 1) is mesh ``i``, and its faces follow those before."""
    nodes, tets, body, tris, tri_face, tri_tet, tri_local = [], [], [], [], [], [], []
    n_nodes = n_tets = 0
    for index, m in enumerate(meshes):
        nodes.append(m.nodes)
        tets.append(m.tets + n_nodes)
        body.append(np.full(m.n_tets, index + 1, dtype=np.int32))
        tris.append(m.tris + n_nodes)
        tri_face.append(m.tri_face + FACES_PER_BLOCK * index)
        tri_tet.append(m.tri_tet + n_tets)
        tri_local.append(m.tri_local)
        n_nodes, n_tets = n_nodes + m.n_nodes, n_tets + m.n_tets
    mesh = Mesh(nodes=np.vstack(nodes), tets=np.vstack(tets).astype(np.int32), tet_body=np.concatenate(body),
                tris=np.vstack(tris).astype(np.int32), tri_face=np.concatenate(tri_face).astype(np.int32),
                tri_tet=np.concatenate(tri_tet).astype(np.int32), tri_local=np.concatenate(tri_local))
    mesh.validate()
    return mesh


def stack(width: float, heights: Sequence[float], divisions: Sequence[tuple[int, int, int]]) -> Mesh:
    """Blocks of one width (a square footprint) stacked along z, each with its own divisions: block 1 at the bottom.

    The top of block ``i`` (``face(i, Z1)``) lies against the bottom of block ``i + 1`` (``face(i + 1, Z0)``).
    """
    blocks, z = [], 0.0
    for height, division in zip(heights, divisions, strict=True):
        blocks.append(box_mesh((width, width, height), division, origin=(0.0, 0.0, z)))
        z += height
    return join(blocks)


def nodes_of(mesh: Mesh, block: int) -> np.ndarray:
    """The node numbers of block ``block`` (from 1)."""
    return np.unique(mesh.tets[mesh.tet_body == block])


def reshaped(mesh: Mesh, move: Callable[[np.ndarray], np.ndarray]) -> Mesh:
    """The same mesh with every node moved by ``move`` (n, 3) -> (n, 3): mid-side nodes land on the curved shape."""
    out = Mesh(nodes=move(mesh.nodes), tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out


def material(k: float, rho: float = 2000.0, c: float = 900.0) -> Material:
    """A material of conductivity ``k`` W/(m K); the density and the specific heat matter only in time."""
    return Material(name=f"k{k:g}", youngs_modulus=1e9, poisson_ratio=0.3, density=rho, conductivity=k, specific_heat=c)


def faces(*ids: int) -> dict:
    return {"by": "id", "ids": list(ids)}


def contact(a: int, b: int, **more) -> dict:
    """A bonded contact between face ``a`` and face ``b``; ``more`` adds or replaces fields (conductance, kind)."""
    return {"kind": "bonded", "faces_a": faces(a), "faces_b": faces(b), **more}


def study(thermal: list, contacts: list, **more) -> StudySpec:
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal, contacts=contacts, **more)


def with_bodies(mesh: Mesh, body_of_tet: np.ndarray) -> Mesh:
    """The same mesh with other body numbers for its tetrahedra: several bodies that share their nodes."""
    out = Mesh(nodes=mesh.nodes, tets=mesh.tets, tet_body=np.asarray(body_of_tet, dtype=np.int32), tris=mesh.tris,
               tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out
