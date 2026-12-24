"""Integration-point values to nodes: a linear fit per element, then an average over the elements at a node.

For the 4-point rule the fit is the exact linear extrapolation to the corners; a mid-edge node takes
the mean of its two corners. This is the rule CalculiX uses for C3D10 output, and the definition of
the nodal ``stress`` field in ``fea.core.results``.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from fea.core.mesh import TET_EDGES, Mesh
from fea.fem.shape import tet_rule


@cache
def nodal_matrix(n_ip: int) -> np.ndarray:
    """The (10, n_ip) matrix that takes integration-point values of one element to its ten nodes."""
    points, _ = tet_rule(n_ip)
    basis = np.column_stack([np.ones(len(points)), points])  # 1, xi, eta, zeta at the points
    corners = np.array([[1.0, 0, 0, 0], [1.0, 1, 0, 0], [1.0, 0, 1, 0], [1.0, 0, 0, 1]])
    to_corners = corners @ np.linalg.pinv(basis)  # (4, n_ip)
    return np.vstack([to_corners, 0.5 * (to_corners[TET_EDGES[:, 0]] + to_corners[TET_EDGES[:, 1]])])


def to_nodes(mesh: Mesh, ip_field: np.ndarray) -> np.ndarray:
    """Nodal average of a field given at integration points: (n_tets, n_ip[, k]) -> (n_nodes[, k]).

    Averaged over the elements of each body; a node shared by two bodies holds the mean of its per-body values.
    """
    values = np.asarray(ip_field, dtype=np.float64)
    scalar = values.ndim == 2
    if scalar:
        values = values[..., None]
    at_nodes = np.einsum("ap,epk->eak", nodal_matrix(values.shape[1]), values)  # (n_tets, 10, k)
    out = np.zeros((mesh.n_nodes, values.shape[2]))
    bodies = np.zeros(mesh.n_nodes)
    for body in np.unique(mesh.tet_body):
        elems = np.flatnonzero(mesh.tet_body == body)
        idx = mesh.tets[elems].reshape(-1)
        count = np.bincount(idx, minlength=mesh.n_nodes)
        touched = count > 0
        for k in range(values.shape[2]):
            total = np.bincount(idx, weights=at_nodes[elems, :, k].reshape(-1), minlength=mesh.n_nodes)
            out[touched, k] += total[touched] / count[touched]
        bodies += touched
    out /= np.maximum(bodies, 1.0)[:, None]
    return out[:, 0] if scalar else out
