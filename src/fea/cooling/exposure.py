"""Which surface triangles of a mesh touch the surrounding fluid.

``mesh.tris`` is not only the outer skin: where touching bodies share nodes, their interface is in it too, and a
face that is only partly covered by another body keeps all its triangles. Judging triangle by triangle keeps film
coefficients off the covered part. Closed cavities are told apart from the outside.

Bodies that are meshed apart share no nodes where they touch, and their triangles there do not match. Those are found
by where they lie (``fea.fem.thermal_contact.touching_shares``): each triangle gets the share of its area that lies
against another part, and only the rest of it touches the fluid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from fea.core.mesh import TET_FACES, Mesh


@dataclass(eq=False)
class Exposure:
    """The surface of a mesh as the surrounding fluid sees it."""

    covered: np.ndarray  # (n_tris,) bool: lies between two bodies that share its nodes
    enclosed: np.ndarray  # (n_tris,) bool: not covered, but inside a closed cavity
    area: np.ndarray  # (n_tris,) m^2, flat triangles
    separate_groups: list[list[int]] = field(default_factory=list)  # body ids per part of the mesh that shares no node with the rest
    #: (n_tris,) share of each triangle's area that lies against a part of the mesh that shares no node with it; None: none does.
    against: np.ndarray | None = None
    #: Area (m^2) over which two faces of parts that share no nodes lie against each other, by (face id, face id), lower first.
    touching: dict[tuple[int, int], float] = field(default_factory=dict)
    #: For the same pairs, the largest distance found between the two faces where they count as lying against each
    #: other (``fea.fem.thermal_contact.Gap``): what was found, to be read against the rule that decides it.
    gaps: dict[tuple[int, int], Any] = field(default_factory=dict)

    def hidden(self) -> np.ndarray:
        """Share (n_tris,) of each triangle that another body covers, with shared nodes or without."""
        whole = self.covered.astype(np.float64)
        return whole if self.against is None else np.maximum(whole, self.against)

    def open_share(self, *, cavities_closed: bool = True) -> np.ndarray:
        """Share (n_tris,) of each triangle that touches the fluid. ``cavities_closed`` false: the inside of a closed
        cavity counts as open too."""
        share = 1.0 - self.hidden()
        return np.where(self.enclosed, 0.0, share) if cavities_closed else share

    def shares(self, mesh: Mesh) -> dict[int, tuple[float, float]]:
        """Per face id: the share of its area that is covered, and the share inside a closed cavity."""
        n = int(mesh.tri_face.max(initial=0)) + 1
        total = np.bincount(mesh.tri_face, weights=self.area, minlength=n)
        hidden = np.bincount(mesh.tri_face, weights=self.area * self.hidden(), minlength=n)
        inside = np.bincount(mesh.tri_face, weights=self.area * self.enclosed * (1.0 - self.hidden()), minlength=n)
        return {int(f): (float(hidden[f] / total[f]), float(inside[f] / total[f])) for f in mesh.face_ids() if total[f] > 0.0}


def _groups(n_nodes: int, corners: np.ndarray) -> np.ndarray:
    """A label per node; cells that share a node carry the same one."""
    k = corners.shape[1] - 1
    rows, cols = np.repeat(corners[:, 0], k), corners[:, 1:].ravel()
    graph = sp.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n_nodes, n_nodes))
    return csgraph.connected_components(graph, directed=False)[1]


def _covered(mesh: Mesh) -> np.ndarray:
    """Triangles whose three corners are a face of two tetrahedra."""
    out = np.zeros(mesh.n_tris, dtype=bool)
    bodies = mesh.body_ids()
    if bodies.size < 2:
        return out
    used = np.zeros(mesh.n_nodes, dtype=np.int64)
    for b in bodies:
        used[np.unique(mesh.tets[mesh.tet_body == b, :4])] += 1
    shared = np.flatnonzero(used > 1)
    if shared.size == 0:
        return out
    number = np.full(mesh.n_nodes, -1, dtype=np.int64)
    number[shared] = np.arange(shared.size)

    def keys(corners: np.ndarray) -> np.ndarray:
        """One number per triangle of shared nodes; -1 when a corner is not shared."""
        c = np.sort(number[corners], axis=-1)
        return np.where(c[..., 0] < 0, -1, (c[..., 0] * shared.size + c[..., 1]) * shared.size + c[..., 2])

    near = mesh.tets[(number[mesh.tets[:, :4]] >= 0).sum(axis=1) >= 3]
    found, count = np.unique(keys(near[:, TET_FACES[:, :3]]).ravel(), return_counts=True)
    return np.isin(keys(mesh.tris[:, :3]), found[(count == 2) & (found >= 0)])


def classify_surface(mesh: Mesh) -> Exposure:
    """Sort the surface triangles into outside, covered by another body, and inside a closed cavity.

    A cavity is a closed piece of surface whose outward normals enclose a negative volume. A separate body whose
    box lies inside a cavity's box is taken to be in that cavity. Parts that share no nodes are looked at for where
    they lie against each other (``Exposure.against``); a cavity that such parts close between them is not found.
    """
    covered = _covered(mesh)
    area, normal = mesh.tri_areas_normals()
    enclosed = np.zeros(mesh.n_tris, dtype=bool)
    free = np.flatnonzero(~covered)
    if free.size:
        corners = mesh.tris[free, :3]
        _, piece = np.unique(_groups(mesh.n_nodes, corners)[corners[:, 0]], return_inverse=True)
        x = mesh.nodes[corners]
        middle = x.mean(axis=1) - mesh.nodes.mean(axis=0)
        volume = np.bincount(piece, weights=np.einsum("ij,ij->i", middle, normal[free]) * area[free] / 3.0)
        n = volume.size
        low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(low, piece, x.min(axis=1))
        np.maximum.at(high, piece, x.max(axis=1))
        cavity = volume < 0.0
        inside = cavity.copy()
        for c in np.flatnonzero(cavity):
            inside |= (low >= low[c]).all(axis=1) & (high <= high[c]).all(axis=1)
        enclosed[free] = inside[piece]
    label = _groups(mesh.n_nodes, mesh.tets[:, :4].astype(np.int64))[mesh.tets[:, 0]]
    groups = [sorted({int(b) for b in mesh.tet_body[label == k]}) for k in np.unique(label)]
    against, touching, gaps = None, {}, {}
    if len(groups) > 1:
        from fea.fem.thermal_contact import touching_shares

        against, touching, gaps = touching_shares(mesh, label[mesh.tri_tet], candidates=~covered)
        if not touching:
            against = None
    return Exposure(covered, enclosed, area, groups, against, touching, gaps)
