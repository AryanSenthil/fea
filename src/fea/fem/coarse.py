"""The coarse space of the two-level solver: the fields of a TET10 mesh that are linear between the corner nodes.

Such a field is a quadratic one too, whose value at a mid-side node is the mean of the two corners of that side. So
the linear (TET4) functions of the same mesh lie inside the quadratic ones, and a small system over the corner nodes
catches the slow, far-reaching part of the error of a large one.

The unknowns are not the dofs: supports take directions away, and ties let one side follow the other. With ``F`` the
map from the unknowns to the dofs (orthonormal columns, each at one node), ``M`` the corner means and ``C`` the
unknowns that sit on corner nodes,

    P = F^T M F[corner rows, C].

The rows of P at C are the identity, so P has full column rank and ``P^T A P`` is symmetric positive definite whenever
A is; no small number has to be added to its diagonal.

Ties. The corner nodes of the following side are no unknowns, so P as above sees them as held. When the map of the tie
is known (``T`` of ``TiedConstraints``), they are given the values the tie hands over: ``P <- F^T M (T P)[corner rows]``.
The rows at C stay the identity, because T gives an unknown its own value back.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.mesh import TET_EDGES, Mesh

__all__ = ["coarse_space"]


def _maps(unknown_map: Any, n_dof: int) -> tuple[sp.csr_array, sp.csr_array | None]:
    """``F``, and ``T`` when a relation makes some dofs follow others."""
    if sp.issparse(unknown_map):
        F, T = unknown_map, None
    else:  # Constraints, or TiedConstraints with its two maps
        T = getattr(unknown_map, "T", None)
        kept = getattr(unknown_map, "F_k", None)
        F, T = (T, None) if kept is None else (kept, T)
    if not sp.issparse(F) or F.shape[0] != n_dof:
        raise InputError(f"the map of the unknowns must be a sparse matrix with {n_dof} rows, one for each dof", code="bad_matrix",
                         hint="pass the constraints of the study, or the map from the unknowns to all dofs")
    return sp.csr_array(F), None if T is None else sp.csr_array(T)


def _corner_means(mesh: Mesh, components: int) -> tuple[sp.csr_array, np.ndarray]:
    """The matrix that gives every dof its value in a field that is linear between corners, and which dofs are at corners.

    Its columns are all dofs; only those at corner nodes are used.
    """
    n = mesh.n_nodes
    corner = np.zeros(n, dtype=bool)
    corner[mesh.tets[:, :4]] = True
    mid, first = np.unique(mesh.tets[:, 4:].ravel(), return_index=True)  # a side is shared by several elements: take it once
    ends = mesh.tets[:, TET_EDGES].reshape(-1, 2)[first]
    corners = np.flatnonzero(corner)
    rows = np.concatenate([corners, mid, mid])
    cols = np.concatenate([corners, ends[:, 0], ends[:, 1]])
    values = np.concatenate([np.ones(corners.size), np.full(2 * mid.size, 0.5)])
    means = sp.csr_array((values, (rows, cols)), shape=(n, n))
    if components > 1:
        means = sp.csr_array(sp.kron(means, sp.eye_array(components), format="csr"))
    return means, np.repeat(corner, components)


def coarse_space(mesh: Mesh, unknown_map: Any, components: int = 3) -> sp.csr_matrix:
    """The coarse space P, (n_unknowns, n_coarse), of the two-level solver for this mesh.

    ``unknown_map`` is the ``Constraints`` or ``TiedConstraints`` of the study, or the map itself as a sparse matrix of
    (all dofs, unknowns) with orthonormal columns: ``Constraints.T``, ``TiedConstraints.F_k``, or the columns of the
    identity at the free nodes for heat. Dof = ``components`` * node + component, with 3 components for displacements
    and 1 for temperatures.
    """
    if components not in (1, 3):
        raise InputError(f"components must be 3 (displacements) or 1 (temperatures), got {components!r}")
    F, T = _maps(unknown_map, components * mesh.n_nodes)
    coo = sp.coo_array(F)
    node_of = np.full(F.shape[1], -1, dtype=np.int64)
    node_of[coo.col] = coo.row // components
    if node_of.size and (node_of.min() < 0 or np.any(coo.row // components != node_of[coo.col])):
        raise InputError("each unknown must belong to one node", code="bad_matrix",
                         hint="with ties pass the constraints themselves or their F_k; the columns of T reach over several nodes")
    means, at_corner = _corner_means(mesh, components)
    is_coarse = at_corner[components * node_of] if node_of.size else np.zeros(0, dtype=bool)
    chosen = np.flatnonzero(is_coarse)
    if not chosen.size:
        raise InputError("no unknown sits on a corner node of the mesh, so there is no coarse space", code="coarse_space_empty",
                         hint="use a direct solver; a model this small needs nothing else")
    keep_corners = sp.dia_array((at_corner.astype(np.float64)[None, :], [0]), shape=(at_corner.size, at_corner.size))
    P = sp.csr_array(F.T @ (means @ (keep_corners @ F[:, chosen])))
    if T is not None:
        P = sp.csr_array(F.T @ (means @ (keep_corners @ (T @ P))))
    P.sum_duplicates()
    P.eliminate_zeros()
    P.sort_indices()
    return sp.csr_matrix(P)
