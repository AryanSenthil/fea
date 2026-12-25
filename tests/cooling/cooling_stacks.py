"""Parts that are meshed apart and put against each other, for the cooling tests of heat across a contact.

Each part is a box with its own mesh and its own divisions: where two of them touch, each has its own nodes there and
the triangles of the two do not match. Part ``i`` (from 1) is body ``i``, and its six faces are ``6 (i - 1) + 1 .. 6 i``
in the order x0, x1, y0, y1, z0, z1, as in ``fea.core.testing.box_mesh``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from cooling_models import model_of
from cooling_parts import block_part

from fea.core.geometry import BodyInfo, GeometryModel
from fea.core.mesh import Mesh

FACES_PER_BOX = 6
#: Position of a face among the six of its box.
X0, X1, Y0, Y1, Z0, Z1 = 1, 2, 3, 4, 5, 6


def face(part: int, side: int) -> int:
    """The face id of ``side`` (X0 .. Z1) of part ``part`` (from 1)."""
    return FACES_PER_BOX * (part - 1) + side


def box_part(size: Sequence[float], divisions: Sequence[int], origin: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[Mesh, GeometryModel]:
    """Mesh and CAD model of one box with its low corner at ``origin``."""
    grid = [o + np.linspace(0.0, s, n + 1) for o, s, n in zip(origin, size, divisions, strict=True)]
    return block_part(*grid, np.ones(tuple(divisions), dtype=int))


def apart(parts: Sequence[tuple[Mesh, GeometryModel]]) -> tuple[Mesh, GeometryModel]:
    """Several one-body parts as one mesh and one CAD model in which they share no nodes: bodies and faces are numbered on."""
    nodes, tets, body, tris, tri_face, tri_tet, tri_local, faces, bodies = [], [], [], [], [], [], [], [], []
    n_nodes = n_tets = n_faces = 0
    for index, (mesh, model) in enumerate(parts):
        nodes.append(mesh.nodes)
        tets.append(mesh.tets + n_nodes)
        body.append(np.full(mesh.n_tets, index + 1, dtype=np.int32))
        tris.append(mesh.tris + n_nodes)
        tri_face.append(mesh.tri_face + n_faces)
        tri_tet.append(mesh.tri_tet + n_tets)
        tri_local.append(mesh.tri_local)
        own = [f.model_copy(update={"id": f.id + n_faces, "body": index + 1}) for f in model.faces]
        faces += own
        bodies.append(BodyInfo(id=index + 1, volume=model.bodies[0].volume, centroid=(0, 0, 0), bbox=model.bodies[0].bbox,
                               face_ids=[f.id for f in own]))
        n_nodes, n_tets, n_faces = n_nodes + mesh.n_nodes, n_tets + mesh.n_tets, n_faces + len(model.faces)
    joined = Mesh(nodes=np.vstack(nodes), tets=np.vstack(tets).astype(np.int32), tet_body=np.concatenate(body),
                  tris=np.vstack(tris).astype(np.int32), tri_face=np.concatenate(tri_face).astype(np.int32),
                  tri_tet=np.concatenate(tri_tet).astype(np.int32), tri_local=np.concatenate(tri_local),
                  meta={"mesher": "block_part", "curved": False})
    joined.validate()
    return joined, model_of(faces).model_copy(update={"bodies": bodies})


def stack(width: float, heights: Sequence[float], divisions: Sequence[Sequence[int]]) -> tuple[Mesh, GeometryModel]:
    """Boxes of one square footprint stacked along z, each with its own divisions: part 1 at the bottom.

    The top of part ``i`` (``face(i, Z1)``) lies against the bottom of part ``i + 1`` (``face(i + 1, Z0)``).
    """
    parts, z = [], 0.0
    for height, division in zip(heights, divisions, strict=True):
        parts.append(box_part((width, width, height), division, (0.0, 0.0, z)))
        z += height
    return apart(parts)
