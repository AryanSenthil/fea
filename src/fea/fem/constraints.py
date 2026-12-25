"""Supports as constraints on the structural dofs: build, reduce, expand, reactions.

Every support acts on one node at a time as rows ``a . u_node = g`` with a unit direction ``a``.
Rows along x, y or z remove single dofs. A node with an oblique row (a frictionless support on a tilted
plane) gets a local orthonormal basis: its constrained directions are removed and its free directions
become unknowns. The full vector is ``u = u0 + T @ u_f``, and the columns of ``T`` are orthonormal.
Structural dof = 3 * node + component.

Nodes that belong to no element are not unknowns either: they stay at zero. The count of rigid-body
motions left free is the dimension of the null space of ``T^T K T``: it is made from the directions the map
removes, and parts of the mesh that touch only at a point or along a straight edge can turn there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from fea.core.errors import InputError, MeshError, NotSupportedError, SelectionError
from fea.core.mesh import TET_FACES, Mesh
from fea.core.study import Displacement, EdgeDisplacement, Fixed, Frictionless, StudySpec, StudyType
from fea.fem.elemgeom import tri_geometry
from fea.fem.loads import amplitude_factor, selector_ids
from fea.fem.shape import tri_rule_degree

log = logging.getLogger(__name__)

#: A face is planar when no node is farther from its mean plane than this fraction of the face's size.
PLANAR_REL_TOL = 1e-6
#: A plane is axis-aligned when the two smaller components of its unit normal are below this.
AXIS_ALIGNED_TOL = 1e-9
#: Constraint directions at one node are independent when their singular values exceed this fraction of the largest.
RANK_TOL = 1e-6
#: A dropped direction this far below the largest is the round-off of an exact repeat; above it (and up to
#: ``RANK_TOL``) two directions were close to parallel without being the same.
REPEAT_TOL = 1e-12
#: Two prescribed values at the same place agree when they differ by less than RTOL * magnitude + ATOL (m).
VALUE_RTOL = 1e-9
VALUE_ATOL = 1e-15
#: Round-off allowed when the rows of one node are checked against each other: this fraction of the largest
#: value at the node, times the ratio of the largest to the smallest direction kept there.
RESIDUAL_ROUND_OFF = 1e-13
#: A rigid-body motion counts as free when the supports resist it by less than this fraction of the stiffest one.
RIGID_MODE_TOL = 1e-8
#: A part takes part in a free motion when its share of the (unit) motion is above this.
MOTION_SHARE_TOL = 1e-6
#: Most parts, hanging together only through points and edges, that the rigid-body check takes on (it is dense).
MAX_JOINED_PARTS = 200
#: Study types whose solve breaks down when a rigid-body motion is left free.
NEEDS_FULL_RESTRAINT = frozenset(
    {StudyType.STATIC, StudyType.BUCKLING, StudyType.THERMAL_STRESS, StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC}
)

_AXES = "xyz"

#: Two runs of edge count as equally near to ``EdgesBetween.near`` when their distances differ by less than this
#: fraction of the size of all the edges found.
NEAR_TIE_RTOL = 1e-6
#: Meshers whose surface follows the CAD faces only within a distance, so that face borders are not lines of the mesh.
APPROXIMATE_BORDERS = frozenset({"ftetwild"})

__all__ = ["Constraints", "build_constraints", "edge_nodes", "face_reactions", "plane_normal", "reaction_total", "reactions"]


@dataclass(eq=False)
class Constraints:
    """The map between all structural dofs and the free unknowns: ``u = u0 + T @ u_f``."""

    n_dof: int
    T: sp.csr_array  # (n_dof, n_free), orthonormal columns
    u0: np.ndarray  # (n_dof,) m: meets every constraint when u_f = 0
    #: Original dof of each unknown when every constraint is a single-dof one; None when a node is oblique.
    free_dofs: np.ndarray | None
    fixed_dofs: np.ndarray  # dofs removed one by one (sorted); dofs of oblique nodes are not listed here
    fixed_values: np.ndarray  # their prescribed displacements in m
    general_nodes: np.ndarray  # nodes held along an oblique direction (sorted)
    constrained_nodes: np.ndarray  # every node with at least one constraint (sorted)
    rigid_body_modes: int = 0  # rigid-body motions the supports leave free
    free_motions: list[str] = field(default_factory=list)  # those motions in plain words
    n_duplicates: int = 0  # constraint rows that repeat another one (shared edges, repeated faces)
    n_supports: int = 0
    rows: _Rows | None = field(default=None, repr=False)  # every constraint row, for per-support reactions
    #: Nodes that belong to no element (sorted). They have no stiffness, so their dofs are not unknowns: they stay at zero.
    unused_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: Nodes (sorted) where two support directions were closer than ``RANK_TOL`` to parallel without being
    #: the same, and were merged into one: the direction between them is not held.
    near_parallel_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def n_free(self) -> int:
        return int(self.T.shape[1])

    @property
    def n_constrained(self) -> int:
        """Dofs that are not unknowns: those the supports hold, and those of nodes in no element."""
        return self.n_dof - self.n_free

    def summary(self) -> dict:
        """Counts for logs and the confidence card (JSON-safe)."""
        return {
            "n_dof": self.n_dof,
            "n_free": self.n_free,
            "n_constrained": self.n_constrained,
            "n_constrained_nodes": int(self.constrained_nodes.size),
            "n_oblique_nodes": int(self.general_nodes.size),
            "n_duplicates": self.n_duplicates,
            "n_unused_nodes": int(self.unused_nodes.size),
            "n_near_parallel_nodes": int(self.near_parallel_nodes.size),
            "rigid_body_modes": self.rigid_body_modes,
            "free_motions": list(self.free_motions),
        }

    # ------------------------------------------------------------------ reduce
    def reduce_matrix(self, A, *, symmetric: bool = True):
        """``T^T A T`` as CSR with sorted indices (stiffness, mass, geometric stiffness).

        With ``symmetric`` the result is made exactly symmetric where oblique nodes mix rows; pass False
        for a matrix that is not symmetric.
        """
        A = _csr(A, self.n_dof)
        if self.free_dofs is not None:
            out = A[self.free_dofs][:, self.free_dofs]
        else:
            out = (self.T.T @ A @ self.T).tocsr()
            if symmetric:
                out = ((out + out.T) * 0.5).tocsr()
        if type(out) is not type(A):
            out = type(A)(out)
        out.sort_indices()
        return out

    def reduce_vector(self, f: np.ndarray) -> np.ndarray:
        """``T^T f``: a full load vector seen by the free unknowns."""
        f = np.asarray(f, dtype=np.float64)
        if f.shape[0] != self.n_dof:
            raise InputError(f"the vector must have {self.n_dof} entries", code="bad_vector")
        return f[self.free_dofs] if self.free_dofs is not None else self.T.T @ f

    def reduce(self, K, f: np.ndarray, *, symmetric: bool = True):
        """Reduced system ``(K_ff, f_f)``; prescribed displacements move to the right-hand side.

        Pass ``symmetric=False`` for a matrix that is not symmetric (see ``reduce_matrix``); otherwise an
        oblique support would replace it by its symmetric part.
        """
        K = _csr(K, self.n_dof)
        f = np.asarray(f, dtype=np.float64)
        if f.shape != (self.n_dof,):
            raise InputError(f"the load vector must have {self.n_dof} entries", code="bad_vector")
        rhs = f - K @ self.u0 if self.u0.any() else f
        return self.reduce_matrix(K, symmetric=symmetric), self.reduce_vector(rhs)

    def expand(self, u_f: np.ndarray, *, homogeneous: bool = False) -> np.ndarray:
        """Full displacement vector(s) from free unknowns, (n_free,) or (n_free, k).

        ``homogeneous`` leaves the prescribed displacements out (mode shapes, increments).
        """
        u_f = np.asarray(u_f, dtype=np.float64)
        if u_f.shape[0] != self.n_free:
            raise InputError(f"expected {self.n_free} free unknowns, got {u_f.shape[0]}", code="bad_vector")
        u = self.T @ u_f
        if not homogeneous:
            u = u + (self.u0 if u.ndim == 1 else self.u0[:, None])
        return u

    def near_nullspace(self, modes: np.ndarray) -> np.ndarray:
        """Vectors over all dofs, (n_dof,) or (n_dof, k), as the free unknowns see them: ``T^T modes``.

        With rigid-body modes this is the near-null-space a multigrid solver takes for the reduced matrix.
        """
        modes = np.asarray(modes, dtype=np.float64)
        if modes.shape[0] != self.n_dof:
            raise InputError(f"the vectors must have {self.n_dof} rows", code="bad_vector")
        return np.asarray(self.T.T @ modes)

    def reactions(self, K, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Reaction forces (n_nodes, 3) in N, exactly zero away from constrained nodes."""
        return reactions(K, u, f, self)

    def support_reactions(self, reaction: np.ndarray) -> np.ndarray:
        """Reaction force (n_supports, 3) of each support in study order; together they give the total.

        Where several supports hold one node, its reaction is split between their constraint directions
        (evenly between rows that repeat each other), so a shared edge is not counted twice.
        """
        r = _nodal_rows(reaction, self.n_dof // 3)
        out = np.zeros((self.n_supports, 3))
        rows = self.rows
        if rows is None or rows.node.size == 0:
            return out
        for nodes, take in _by_node(rows, np.arange(rows.node.size)):
            A = rows.direction[take]  # (ng, m, 3)
            U, S, Vh = np.linalg.svd(A, full_matrices=True)
            k = S.shape[1]
            keep = S > RANK_TOL * S[:, :1]
            along = np.einsum("nki,ni->nk", Vh[:, :k, :], r[nodes]) * np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
            multiplier = np.einsum("nmk,nk->nm", U[:, :, :k], along)  # one per row: sum(multiplier * row) = reaction
            np.add.at(out, rows.support[take].ravel(), (multiplier[..., None] * A).reshape(-1, 3))
        return out


def _csr(A, n: int):
    if not sp.issparse(A):
        raise InputError("expected a SciPy sparse matrix", code="bad_matrix")
    if A.shape != (n, n):
        raise InputError(f"the matrix must be {n} x {n}, got {A.shape[0]} x {A.shape[1]}", code="bad_matrix")
    return A if A.format == "csr" else A.tocsr()


def _one_vector(v, n: int, what: str) -> np.ndarray:
    """A flat vector of ``n`` entries from (n,) or (n, 1) input; anything else would broadcast silently."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 2 and v.shape[1] == 1:
        v = v[:, 0]
    if v.shape != (n,):
        raise InputError(
            f"{what} must have {n} entries, got shape {v.shape}", code="bad_vector",
            hint="reactions are worked out for one displacement vector and one load vector at a time",
        )
    return v


def _nodal_rows(reaction, n_nodes: int) -> np.ndarray:
    """A reaction field as (n_nodes, 3), from (n_nodes, 3) or flat (3 n_nodes,) input; any other shape is refused."""
    r = np.asarray(reaction, dtype=np.float64)
    if r.shape not in ((n_nodes, 3), (3 * n_nodes,)):
        raise InputError(
            f"the reaction must have shape ({n_nodes}, 3) or {3 * n_nodes} entries, got shape {r.shape}", code="bad_vector",
            hint="pass the array that reactions() returned for this mesh",
        )
    return r.reshape(-1, 3)


# ------------------------------------------------------------------- reactions
def reactions(K, u: np.ndarray, f: np.ndarray, constraints: Constraints | None = None) -> np.ndarray:
    """Forces the supports put on the body, ``K u - f``, as (n_nodes, 3) in N.

    With ``constraints`` only the constrained directions are kept, so the result is exactly zero away
    from constrained nodes; without it the solver's residual at free dofs is left in. ``u`` and ``f`` are
    one vector each, (n_dof,) or a single column (n_dof, 1).

    A map with its own rule (one that couples nodes, whose columns are not orthonormal) answers by that
    rule, so this function and the method agree for every kind of map.
    """
    if constraints is not None and type(constraints).reactions is not Constraints.reactions:
        return constraints.reactions(K, u, f)
    n = int(K.shape[0])
    r = K @ _one_vector(u, n, "the displacement vector") - _one_vector(f, n, "the load vector")
    if constraints is not None:
        r = r - constraints.T @ (constraints.T.T @ r)
    return r.reshape(-1, 3)


def face_reactions(mesh: Mesh, reaction: np.ndarray, face_ids) -> dict[int, np.ndarray]:
    """Reaction force (3,) summed over the nodes of each face. A node on a shared edge counts in each face."""
    r = _nodal_rows(reaction, mesh.n_nodes)
    return {int(fid): r[mesh.face_nodes(fid)].sum(axis=0) for fid in np.atleast_1d(face_ids)}


def reaction_total(mesh: Mesh, reaction: np.ndarray, face_ids=None) -> np.ndarray:
    """Total reaction force (3,) over the union of the given faces (each node once), or the whole model."""
    r = _nodal_rows(reaction, mesh.n_nodes)
    return r.sum(axis=0) if face_ids is None else r[mesh.face_nodes(face_ids)].sum(axis=0)


# ------------------------------------------------------------ constraint rows
@dataclass
class _Rows:
    node: np.ndarray  # (m,)
    axis: np.ndarray  # (m,) 0..2 for a row along x, y, z; -1 for an oblique row
    direction: np.ndarray  # (m, 3) unit vectors
    value: np.ndarray  # (m,) m
    support: np.ndarray  # (m,) index into study.supports


def _by_node(rows: _Rows, idx: np.ndarray):
    """Yield ``(nodes, take)`` for nodes with the same number of rows; ``take`` (n, m) indexes their rows."""
    idx = idx[np.argsort(rows.node[idx], kind="stable")]
    nodes, start, count = np.unique(rows.node[idx], return_index=True, return_counts=True)
    for m in np.unique(count):
        sel = np.flatnonzero(count == m)
        yield nodes[sel], idx[start[sel][:, None] + np.arange(m)[None, :]]


def plane_normal(mesh: Mesh, face_id: int) -> np.ndarray:
    """Unit outward normal of a planar CAD face; ``NotSupportedError`` when the face is not planar."""
    tris = mesh.tris[mesh.face_tris(face_id)]
    _, wdA, normal, _ = tri_geometry(mesh.nodes, tris, *tri_rule_degree(4))
    n = np.einsum("tq,tqi->i", wdA, normal)
    length = float(np.linalg.norm(n))
    x = mesh.nodes[np.unique(tris)]
    size = float(np.linalg.norm(x.max(axis=0) - x.min(axis=0)))
    if length > 0.0:
        n = n / length
        off_plane = float(np.abs((x - x.mean(axis=0)) @ n).max())
    if length == 0.0 or off_plane > PLANAR_REL_TOL * size:
        raise NotSupportedError(
            f"face {int(face_id)} is not planar, and a frictionless support needs a planar face",
            code="frictionless_not_planar",
            hint="use a frictionless support only on flat faces; hold a curved face with a fixed or displacement support",
            details={"face": int(face_id)},
        )
    return n


def _triangle_sides(mesh: Mesh, face_ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sides of the triangles on faces: corner pairs (m, 2) sorted, mid nodes (m,) and CAD face ids (m,)."""
    idx = mesh.face_tris(np.unique(np.atleast_1d(face_ids)).tolist())
    tris = mesh.tris[idx]
    pairs = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    return pairs, np.concatenate([tris[:, 3], tris[:, 4], tris[:, 5]]), np.tile(mesh.tri_face[idx], 3)


def edge_nodes(mesh: Mesh, faces_a, faces_b, *, near=None) -> np.ndarray:
    """Nodes (sorted, mid nodes included) of the edges where a face of ``faces_a`` borders another face of ``faces_b``.

    An edge is a triangle side that both faces have; two faces that only share a point have none. ``near`` (m) keeps
    the connected run of edge nearest to that point and refuses two that are equally near.
    """
    if mesh.meta.get("mesher") in APPROXIMATE_BORDERS:
        raise NotSupportedError(
            f"this mesh was made by {mesh.meta['mesher']}, which follows face borders only approximately, so an edge cannot be found in it",
            code="edges_not_exact", hint="mesh the part with gmsh, or hold a face instead")
    a_pairs, a_mid, a_face = _triangle_sides(mesh, faces_a)
    b_pairs, b_mid, b_face = _triangle_sides(mesh, faces_b)
    n = mesh.n_nodes
    a_key, b_key = a_pairs[:, 0] * n + a_pairs[:, 1], b_pairs[:, 0] * n + b_pairs[:, 1]
    order = np.argsort(b_key, kind="stable")
    first, last = np.searchsorted(b_key[order], a_key, "left"), np.searchsorted(b_key[order], a_key, "right")
    left = np.repeat(np.arange(a_key.size), last - first)
    right = order[np.concatenate([np.arange(i, j) for i, j in zip(first, last, strict=True) if j > i] or [np.zeros(0, dtype=np.int64)])]
    differ = a_face[left] != b_face[right]
    left, right = left[differ], right[differ]
    names = f"face(s) {sorted({int(i) for i in np.atleast_1d(faces_a)})} and {sorted({int(i) for i in np.atleast_1d(faces_b)})}"
    if not left.size:
        raise SelectionError(f"{names} do not share an edge", code="no_shared_edge",
                             hint="choose two faces that border each other; bodies meshed apart share no edge")
    if np.any(a_mid[left] != b_mid[right]):
        raise MeshError(f"{names} have different mid nodes on a shared edge", code="bad_mesh", hint="check the mesh quality report")
    keys, take = np.unique(a_key[left], return_index=True)
    ends, mid = np.column_stack([keys // n, keys % n]), a_mid[left][take]
    if near is not None:
        point = np.asarray(near, dtype=np.float64)
        corners, local = np.unique(ends, return_inverse=True)
        local = local.reshape(-1, 2)
        graph = sp.coo_matrix((np.ones(len(ends)), (local[:, 0], local[:, 1])), shape=(corners.size, corners.size))
        n_runs, label = connected_components(graph, directed=False)
        run = label[local[:, 0]]
        x0, xm, x1 = mesh.nodes[ends[:, 0]], mesh.nodes[mid], mesh.nodes[ends[:, 1]]
        away = np.minimum(_segment_distance(point, x0, xm), _segment_distance(point, xm, x1))
        nearest = np.full(n_runs, np.inf)
        np.minimum.at(nearest, run, away)
        best = int(np.argmin(nearest))
        x = mesh.nodes[corners]
        tie = nearest <= nearest[best] + NEAR_TIE_RTOL * float(np.linalg.norm(x.max(axis=0) - x.min(axis=0)))
        if tie.sum() > 1:
            raise SelectionError(f"{names} meet in {n_runs} separate edges and {int(tie.sum())} of them are equally near to {point.tolist()}",
                                 code="ambiguous_edge", hint="move the point 'near' closer to the edge you mean")
        ends, mid = ends[run == best], mid[run == best]
    return np.unique(np.concatenate([ends.ravel(), mid]))


def _segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from a point to each straight segment a-b, (m,)."""
    d = b - a
    s = np.clip(np.einsum("ij,ij->i", point - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), np.finfo(float).tiny), 0.0, 1.0)
    return np.linalg.norm(a + s[:, None] * d - point, axis=1)


def support_edge_nodes(mesh: Mesh, support: EdgeDisplacement, what: str) -> np.ndarray:
    """Nodes held by an edge support whose selectors are resolved to face ids."""
    edges = support.edges
    return edge_nodes(mesh, selector_ids(edges.faces_a, what), selector_ids(edges.faces_b, what), near=edges.near)


def _collect_rows(mesh: Mesh, study: StudySpec, time: float | None) -> _Rows:
    node, axis, direction, value, support = [], [], [], [], []

    def add(nodes: np.ndarray, vec: np.ndarray, ax: int, val: float, k: int) -> None:
        node.append(nodes)
        axis.append(np.full(nodes.size, ax, dtype=np.int8))
        direction.append(np.broadcast_to(vec, (nodes.size, 3)))
        value.append(np.full(nodes.size, val))
        support.append(np.full(nodes.size, k, dtype=np.int32))

    eye = np.eye(3)
    for k, item in enumerate(study.supports):
        if isinstance(item, EdgeDisplacement):
            nodes, factor = support_edge_nodes(mesh, item, f"support {k} ({item.kind})"), amplitude_factor(study, item.amplitude, time)
            for ax, c in enumerate((item.ux, item.uy, item.uz)):
                if c is not None:
                    add(nodes, eye[ax], ax, factor * c, k)
            continue
        if not hasattr(item, "faces"):
            raise NotSupportedError(f"support {k} of kind '{getattr(item, 'kind', type(item).__name__)}' is not supported")
        ids = sorted(set(selector_ids(item.faces, f"support {k} ({item.kind})")))
        if not ids:
            raise InputError(f"support {k} ({item.kind}) selects no faces", code="no_faces")
        if isinstance(item, Fixed):
            nodes = mesh.face_nodes(ids)
            for ax in range(3):
                add(nodes, eye[ax], ax, 0.0, k)
        elif isinstance(item, Displacement):
            components = (item.ux, item.uy, item.uz)
            if all(c is None for c in components):
                raise InputError(
                    f"support {k} (displacement) prescribes no component", code="empty_support",
                    hint="give at least one of ux, uy, uz",
                )
            factor = amplitude_factor(study, item.amplitude, time)
            nodes = mesh.face_nodes(ids)
            for ax, c in enumerate(components):
                if c is not None:
                    add(nodes, eye[ax], ax, factor * c, k)
        elif isinstance(item, Frictionless):
            for fid in ids:
                n = plane_normal(mesh, fid)
                ax = int(np.argmax(np.abs(n)))
                nodes = mesh.face_nodes(fid)
                if np.all(np.abs(np.delete(n, ax)) <= AXIS_ALIGNED_TOL):
                    add(nodes, eye[ax], ax, 0.0, k)
                else:
                    add(nodes, n, -1, 0.0, k)
        else:
            raise NotSupportedError(f"support {k} of kind '{getattr(item, 'kind', type(item).__name__)}' is not supported")
    if not node:
        return _Rows(np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int32))
    return _Rows(
        np.concatenate(node).astype(np.int64), np.concatenate(axis), np.concatenate(direction).astype(np.float64),
        np.concatenate(value), np.concatenate(support),
    )


def _conflict(rows: _Rows, bad_rows: np.ndarray) -> InputError:
    nodes = np.unique(rows.node[bad_rows])
    supports = np.unique(rows.support[bad_rows]).tolist()
    return InputError(
        f"supports {supports} ask for different displacements at {nodes.size} shared node(s)",
        code="conflicting_constraints",
        hint="two supports meet on an edge or face but prescribe different values there; "
        "make the values agree or take the shared face out of one of them",
        details={"supports": supports, "n_nodes": int(nodes.size), "nodes": nodes[:20].tolist()},
    )


def _value_tol(values: np.ndarray) -> np.ndarray:
    return VALUE_RTOL * np.abs(values) + VALUE_ATOL


def _axis_rows(rows: _Rows, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For rows ``idx`` along x, y or z: the dofs they hold (sorted), the value of each, and the rows in conflict.

    Rows on the same dof must agree within ``_value_tol`` of the value itself, whatever else is prescribed nearby.
    """
    dof = 3 * rows.node[idx] + rows.axis[idx]
    dofs, first, inverse = np.unique(dof, return_index=True, return_inverse=True)
    values = rows.value[idx][first]
    bad = np.abs(rows.value[idx] - values[inverse]) > _value_tol(values[inverse])
    return dofs, values, idx[np.isin(dof, dof[bad])]


def _positive(v: np.ndarray) -> np.ndarray:
    """Flip unit vectors (n, 3) so that the largest component of each is positive."""
    lead = np.take_along_axis(v, np.abs(v).argmax(axis=1)[:, None], axis=1)
    return v * np.where(lead < 0.0, -1.0, 1.0)


def _tangents(normal: np.ndarray) -> np.ndarray:
    """Two unit vectors (n, 2, 3) that span the plane perpendicular to each unit normal (n, 3)."""
    k = np.abs(normal).argmin(axis=1)
    t1 = np.eye(3)[k] - np.take_along_axis(normal, k[:, None], axis=1) * normal
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return np.stack([t1, np.cross(normal, t1)], axis=1)


# ---------------------------------------------------------------------- build
def build_constraints(
    mesh: Mesh, study: StudySpec, *, time: float | None = None, require_restraint: bool | None = None
) -> Constraints:
    """Turn the supports of a resolved study into a ``Constraints`` map.

    Conflicting supports raise ``InputError`` (``conflicting_constraints``): two values for the same dof must
    agree within ``VALUE_RTOL`` of the value itself, and the rows of a node must fit each other row by row,
    whatever else is prescribed at that node. Repeated rows are merged and counted. Rigid-body motions left
    free are counted; when the study type needs a fully held model (``NEEDS_FULL_RESTRAINT``, or
    ``require_restraint=True``) and one is free, ``InputError`` (``unconstrained``). The count is made from the
    directions that are really removed, so it agrees with the map: a direction held only through two nearly
    parallel rows (within ``RANK_TOL``) is merged away and counts as free; such nodes are listed in
    ``near_parallel_nodes``. Nodes that belong to no element are held at zero and listed in ``unused_nodes``.
    """
    n_nodes, n_dof = mesh.n_nodes, mesh.n_dof
    rows = _collect_rows(mesh, study, time)
    u0 = np.zeros(n_dof)
    duplicates = 0

    is_general = np.zeros(n_nodes, dtype=bool)
    is_general[rows.node[rows.axis < 0]] = True

    # --- single-dof constraints on nodes without an oblique row
    simple = np.flatnonzero(~is_general[rows.node])
    fixed_dofs, fixed_values, in_conflict = _axis_rows(rows, simple)
    # two values for the same dof must agree by their own size at a node with an oblique row too
    repeats = np.concatenate([in_conflict, _axis_rows(rows, np.flatnonzero(is_general[rows.node] & (rows.axis >= 0)))[2]])
    if repeats.size:  # named on their own, before the rows of a node are mixed: one error for every such node
        raise _conflict(rows, repeats)
    conflicts = []  # rows of the nodes whose rows do not fit each other
    duplicates += int(simple.size - fixed_dofs.size)
    u0[fixed_dofs] = fixed_values
    n_fixed = np.bincount(fixed_dofs // 3, minlength=n_nodes)
    # directions that are really removed, node by node: what the rigid-body check must be made from
    held_node, held_direction = [fixed_dofs // 3], [np.eye(3)[fixed_dofs % 3]]

    # --- nodes with an oblique row: local basis from the SVD of their rows
    general_nodes = np.flatnonzero(is_general)
    rank = np.zeros(n_nodes, dtype=np.int64)
    basis: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # rank -> (nodes, (n, 3 - rank, 3) free directions)
    near_parallel = []
    if general_nodes.size:
        parts: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for nodes_m, take in _by_node(rows, np.flatnonzero(is_general[rows.node])):
            m = take.shape[1]
            A, g = rows.direction[take], rows.value[take]
            U, S, Vh = np.linalg.svd(A, full_matrices=True)
            k = S.shape[1]
            r = (S > RANK_TOL * S[:, :1]).sum(axis=1)
            keep = np.arange(k)[None, :] < r[:, None]
            coef = np.einsum("nmk,nm->nk", U[:, :, :k], g) * np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
            u_p = np.einsum("nk,nki->ni", coef, Vh[:, :k, :])  # minimum-norm displacement meeting the rows
            residual = np.abs(np.einsum("nmi,ni->nm", A, u_p) - g)
            # each row by its own value; the other values at the node only set the round-off
            smallest = np.take_along_axis(S, (r - 1)[:, None], axis=1)[:, 0]
            round_off = RESIDUAL_ROUND_OFF * np.abs(g).max(axis=1) * S[:, 0] / smallest
            bad = residual > _value_tol(g) + round_off[:, None]
            conflicts.append(take[bad.any(axis=1)].ravel())
            rank[nodes_m] = r
            duplicates += int((m - r).sum())
            near_parallel.append(nodes_m[(~keep & (S > REPEAT_TOL * S[:, :1])).any(axis=1)])
            u0.reshape(-1, 3)[nodes_m] = u_p
            for j in range(k):
                kept = r > j
                held_node.append(nodes_m[kept])
                held_direction.append(Vh[kept, j, :])
            # free directions as a function of the constrained space only, so a rerun gives the same basis
            one, two = r == 1, r == 2
            if one.any():
                parts.setdefault(1, []).append((nodes_m[one], _tangents(_positive(Vh[one, 0, :]))))
            if two.any():
                parts.setdefault(2, []).append((nodes_m[two], _positive(Vh[two, 2, :])[:, None, :]))
        for rr, found in parts.items():
            nodes_r = np.concatenate([p[0] for p in found])
            order = np.argsort(nodes_r)
            basis[rr] = (nodes_r[order], np.concatenate([p[1] for p in found])[order])

    conflict_rows = np.concatenate(conflicts) if conflicts else np.zeros(0, dtype=np.int64)
    if conflict_rows.size:
        raise _conflict(rows, conflict_rows)
    near_parallel_nodes = np.sort(np.concatenate(near_parallel)) if near_parallel else np.zeros(0, dtype=np.int64)
    if near_parallel_nodes.size:
        log.info("at %d node(s) two support directions are nearly parallel and act as one", near_parallel_nodes.size)

    # --- nodes in no element have no stiffness: left as unknowns they would make every reduced matrix singular
    idle = np.ones(n_nodes, dtype=bool)
    idle[mesh.tets] = False
    idle[rows.node] = False
    unused_nodes = np.flatnonzero(idle)
    if unused_nodes.size:
        log.warning("%d node(s) belong to no element; their displacements are held at zero", unused_nodes.size)

    # --- the map u = u0 + T u_f
    n_free_node = 3 - n_fixed
    n_free_node[general_nodes] = 3 - rank[general_nodes]
    n_free_node[unused_nodes] = 0
    col_start = np.cumsum(n_free_node) - n_free_node
    n_free = int(n_free_node.sum())
    free_mask = np.ones(n_dof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_mask.reshape(-1, 3)[general_nodes] = False
    free_mask.reshape(-1, 3)[unused_nodes] = False
    position = np.cumsum(free_mask.reshape(-1, 3), axis=1).ravel() - 1
    simple_free = np.flatnonzero(free_mask)
    t_rows = [simple_free]
    t_cols = [col_start[simple_free // 3] + position[simple_free]]
    t_vals = [np.ones(simple_free.size)]
    for rr, (nodes_r, vecs) in basis.items():
        nf = 3 - rr
        t_rows.append((3 * nodes_r[:, None, None] + np.arange(3)[None, None, :] + np.zeros((1, nf, 1), dtype=np.int64)).ravel())
        t_cols.append((col_start[nodes_r][:, None, None] + np.arange(nf)[None, :, None] + np.zeros((1, 1, 3), dtype=np.int64)).ravel())
        t_vals.append(vecs.ravel())
    T = sp.csr_array(
        (np.concatenate(t_vals), (np.concatenate(t_rows), np.concatenate(t_cols))), shape=(n_dof, n_free), dtype=np.float64
    )
    T.sort_indices()

    n_modes, motions = _free_rigid_modes(mesh, study, np.concatenate(held_node), np.concatenate(held_direction))
    constraints = Constraints(
        n_dof=n_dof,
        T=T,
        u0=u0,
        free_dofs=simple_free if general_nodes.size == 0 else None,
        fixed_dofs=fixed_dofs,
        fixed_values=fixed_values,
        general_nodes=general_nodes,
        constrained_nodes=np.unique(rows.node),
        rigid_body_modes=n_modes,
        free_motions=motions,
        n_duplicates=duplicates,
        n_supports=len(study.supports),
        rows=rows,
        unused_nodes=unused_nodes,
        near_parallel_nodes=near_parallel_nodes,
    )
    log.debug("constraints: %s", constraints.summary())
    needs = study.type in NEEDS_FULL_RESTRAINT if require_restraint is None else require_restraint
    if needs and n_modes:
        hint = ("add supports until every body is held in all six rigid-body motions: a fixed face does it alone, "
                "and frictionless supports on three mutually perpendicular faces hold a symmetric model")
        details = {"rigid_body_modes": n_modes, "free_motions": motions}
        if near_parallel_nodes.size:
            hint += (f"; at {near_parallel_nodes.size} node(s) two support directions are nearly parallel and act as "
                     "one, so nothing is held between them")
            details["n_near_parallel_nodes"] = int(near_parallel_nodes.size)
        raise InputError(
            f"the model is not held: {n_modes} rigid-body motion(s) are still free ({'; '.join(motions)})",
            code="unconstrained", hint=hint, details=details,
        )
    return constraints


# ----------------------------------------------------------- rigid-body check
def _restraint_groups(mesh: Mesh, study: StudySpec) -> np.ndarray:
    """Group label per node (-1 for a node in no element): parts joined by shared nodes or by a contact pair."""
    n = mesh.n_nodes
    t = mesh.tets.astype(np.int64)
    graph = sp.coo_array((np.ones(9 * len(t), dtype=np.int8), (np.repeat(t[:, 0], 9), t[:, 1:].ravel())), shape=(n, n))
    _, label = connected_components(graph.tocsr(), directed=False)
    used = np.zeros(n, dtype=bool)
    used[t.ravel()] = True
    parent = {int(i): int(i) for i in np.unique(label[used])}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k, contact in enumerate(study.contacts):
        nodes = np.concatenate([
            mesh.face_nodes(selector_ids(contact.faces_a, f"contact {k}")),
            mesh.face_nodes(selector_ids(contact.faces_b, f"contact {k}")),
        ])
        roots = sorted({find(int(i)) for i in np.unique(label[nodes])})
        for other in roots[1:]:
            parent[other] = roots[0]
    roots = sorted({find(i) for i in parent})
    compact = {root: g for g, root in enumerate(roots)}
    lookup = np.full(int(label.max()) + 1 if n else 0, -1, dtype=np.int64)
    for i in parent:
        lookup[i] = compact[find(i)]
    out = lookup[label]
    out[~used] = -1
    return out


def _rigid_pieces(mesh: Mesh, study: StudySpec) -> np.ndarray:
    """Label per tetrahedron of the piece it moves with as one rigid body.

    Tetrahedra that share a face (three corner nodes) cannot move against each other; neither, in this
    optimistic check, can parts joined by a contact pair. Parts that touch only at a point or along an edge
    stay separate pieces: they can still turn about that point or edge.
    """
    corners = mesh.tets[:, :4].astype(np.int64)
    faces = np.sort(corners[:, TET_FACES[:, :3]], axis=2).reshape(-1, 3)  # row 4 e + k is face k of element e
    order = np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))
    ordered = faces[order]
    twin = np.flatnonzero((ordered[1:] == ordered[:-1]).all(axis=1))
    a, b = [order[twin] // 4], [order[twin + 1] // 4]
    for k, contact in enumerate(study.contacts):
        tris = np.concatenate([
            mesh.face_tris(selector_ids(contact.faces_a, f"contact {k}")),
            mesh.face_tris(selector_ids(contact.faces_b, f"contact {k}")),
        ])
        tets = np.unique(mesh.tri_tet[tris]).astype(np.int64)
        a.append(np.full(max(tets.size - 1, 0), tets[0] if tets.size else 0))
        b.append(tets[1:])
    a, b = np.concatenate(a), np.concatenate(b)
    graph = sp.coo_array((np.ones(a.size, dtype=np.int8), (a, b)), shape=(len(corners), len(corners)))
    return connected_components(graph.tocsr(), directed=False)[1]


def _reduced(M: np.ndarray) -> np.ndarray:
    """Rows with the same row space as ``M`` (m, n), at most n of them."""
    return np.linalg.qr(M, mode="r") if len(M) > M.shape[1] else M


def _null_space(M: np.ndarray, n: int) -> np.ndarray:
    """Orthonormal rows spanning the motions (n unknowns) that the rows of ``M`` resist by less than ``RIGID_MODE_TOL``."""
    if len(M) == 0:
        return np.eye(n)
    _, s, vh = np.linalg.svd(_reduced(M), full_matrices=True)
    return vh[int((s > RIGID_MODE_TOL * s[0]).sum()):]


def _joined_rows(
    mesh: Mesh, tets: np.ndarray, tet_piece: np.ndarray, n_pieces: int, row_node: np.ndarray, M: np.ndarray,
    centre: np.ndarray, size: float,
) -> np.ndarray:
    """Rows of the rigid-body test of pieces that share nodes; six columns (t, w) per piece.

    First the held directions ``M`` (m, 6), on every piece that contains their node. Then, for each node
    that two pieces share, three rows saying that both move it alike.
    """
    nodes = mesh.tets[tets].astype(np.int64)
    key = np.unique(nodes.ravel() * n_pieces + np.repeat(tet_piece, nodes.shape[1]))  # sorted by node, then piece
    inc_node, inc_piece = key // n_pieces, key % n_pieces
    out = []

    lo, hi = np.searchsorted(inc_node, row_node, side="left"), np.searchsorted(inc_node, row_node, side="right")
    count = hi - lo
    row = np.repeat(np.arange(len(row_node)), count)
    on_piece = inc_piece[np.repeat(lo, count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)]
    for i in np.unique(on_piece):
        rows_i = _reduced(M[row[on_piece == i]])
        block = np.zeros((len(rows_i), 6 * n_pieces))
        block[:, 6 * i : 6 * i + 6] = rows_i
        out.append(block)

    first = np.r_[True, inc_node[1:] != inc_node[:-1]]
    owner = inc_piece[np.flatnonzero(first)][np.cumsum(first) - 1]  # the first piece of each entry's node
    link = np.flatnonzero(~first)
    arm = (mesh.nodes[inc_node[link]] - centre) / size
    # the motion of a point: u = t + w x arm, component i is e_i . t + (arm x e_i) . w
    moves = np.concatenate([np.broadcast_to(np.eye(3), (len(link), 3, 3)), np.cross(arm[:, None, :], np.eye(3)[None])], axis=2)
    pair = owner[link] * n_pieces + inc_piece[link]
    order = np.argsort(pair, kind="stable")
    bounds = np.flatnonzero(np.r_[True, pair[order][1:] != pair[order][:-1], True])
    for b0, b1 in zip(bounds[:-1], bounds[1:], strict=True):
        i, j = divmod(int(pair[order[b0]]), n_pieces)
        rows_ij = _reduced(moves[order[b0:b1]].reshape(-1, 6))
        block = np.zeros((len(rows_ij), 6 * n_pieces))
        block[:, 6 * i : 6 * i + 6] = rows_ij
        block[:, 6 * j : 6 * j + 6] = -rows_ij
        out.append(block)
    return np.vstack(out) if out else np.zeros((0, 6 * n_pieces))


def _free_rigid_modes(mesh: Mesh, study: StudySpec, node: np.ndarray, direction: np.ndarray) -> tuple[int, list[str]]:
    """Count the rigid-body motions that the held directions do not resist, per connected group of parts.

    ``direction[i]`` (a unit vector) is held at node ``node[i]``; these are the directions the map really
    removes, not the rows as the supports gave them. A direction ``a`` at point ``x`` resists the motion
    (translation t, rotation w about the group's centroid c) by ``a . t + ((x - c) x a) . w``.

    A group whose tetrahedra are all joined through faces is tested as one rigid body. Parts that share
    only single nodes (they touch at a point or along an edge) are tested together: each has its own motion
    and the motions must agree at the shared nodes, so a part that hangs on a point or on a straight edge
    shows up as free to turn, as it is in the stiffness matrix. Parts joined by a contact pair count as one,
    which is optimistic for sliding contact. More than ``MAX_JOINED_PARTS`` such parts in one group raise
    ``InputError`` (``loose_parts``).
    """
    group = _restraint_groups(mesh, study)
    n_groups = int(group.max()) + 1 if group.size else 0
    if n_groups == 0:
        return 0, []
    node_order = np.argsort(group, kind="stable")
    node_bounds = np.searchsorted(group[node_order], np.arange(n_groups + 1))
    row_group = group[node]
    row_order = np.argsort(row_group, kind="stable")
    row_bounds = np.searchsorted(row_group[row_order], np.arange(n_groups + 1))
    tet_group = group[mesh.tets[:, 0]]
    piece = _rigid_pieces(mesh, study)
    n_labels = int(piece.max()) + 1
    pairs = np.unique(tet_group * n_labels + piece)  # the pieces of each group, group by group
    pair_bounds = np.searchsorted(pairs // n_labels, np.arange(n_groups + 1))

    def bodies_of(tets) -> str:
        bodies = np.unique(mesh.tet_body[tets]).tolist()
        return f"bodies {bodies}" if len(bodies) > 1 else f"body {bodies[0]}"

    total, motions = 0, []
    for g in range(n_groups):
        x = mesh.nodes[node_order[node_bounds[g] : node_bounds[g + 1]]]
        centre = x.mean(axis=0)
        size = max(0.5 * float(np.linalg.norm(x.max(axis=0) - x.min(axis=0))), np.finfo(float).tiny)
        sel = row_order[row_bounds[g] : row_bounds[g + 1]]
        a = direction[sel]
        arm = (mesh.nodes[node[sel]] - centre) / size
        M = np.hstack([a, np.cross(arm, a)])  # (m, 6)
        pieces = pairs[pair_bounds[g] : pair_bounds[g + 1]] % n_labels
        if len(pieces) == 1:
            null = _null_space(M, 6)
            if len(null) == 0:
                continue
            total += len(null)
            where = f"{bodies_of(tet_group == g)}: " if n_groups > 1 else ""
            motions += [where + text for text in _describe_motions(null)]
            continue
        if len(pieces) > MAX_JOINED_PARTS:
            raise InputError(
                f"the mesh falls into {len(pieces)} parts that touch each other only at points or along edges",
                code="loose_parts",
                hint="the elements of a body must be joined through whole faces; look for elements that share only "
                "a corner or an edge with the rest of the mesh",
                details={"n_parts": int(len(pieces)), "bodies": np.unique(mesh.tet_body[tet_group == g]).tolist()},
            )
        in_group = np.flatnonzero(tet_group == g)
        tet_piece = np.searchsorted(pieces, piece[in_group])
        null = _null_space(_joined_rows(mesh, in_group, tet_piece, len(pieces), node[sel], M, centre, size), 6 * len(pieces))
        total += len(null)
        for i in range(len(pieces)):  # the motions of each part in turn, with the parts before it held still
            if len(null) == 0:
                break
            u, s, vh = np.linalg.svd(null[:, 6 * i : 6 * i + 6], full_matrices=True)
            share = int((s > MOTION_SHARE_TOL).sum())
            if share:
                mine = in_group[tet_piece == i]
                where = f"{bodies_of(mine)}, a part of {mine.size} element(s) joined to the rest only at a point or along an edge: "
                motions += [where + text for text in _describe_motions(vh[:share])]
            null = (u.T @ null)[share:]
    return total, motions


def _describe_motions(null: np.ndarray) -> list[str]:
    """Plain words for a space of free rigid-body motions, rows (tx, ty, tz, rx, ry, rz)."""
    u, s, vh = np.linalg.svd(null[:, 3:], full_matrices=True)
    n_rot = int((s > 1e-6).sum())
    spaces = (("translation along", u.T[n_rot:] @ null[:, :3]), ("rotation about", vh[:n_rot]))
    out = []
    for words, vectors in spaces:
        if len(vectors) == 0:
            continue
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        on_axis = [i for i in range(3) if float((vectors[:, i] ** 2).sum()) > 1.0 - 1e-6]
        if len(on_axis) == len(vectors):
            out += [f"{words} {_AXES[i]}" for i in on_axis]
        else:
            out += [f"{words} ({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})" for v in _positive(vectors)]
    return out
