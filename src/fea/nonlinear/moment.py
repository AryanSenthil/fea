"""A moment on faces that keeps its size and direction while the faces turn (``fea.core.study.MomentLoad``, large deformation).

The linear path spreads a moment ``M`` as the traction ``t = w x (x - c)`` over the undeformed faces, ``c`` their area
centroid and ``w`` from ``J w = M`` with ``J = int (|r|^2 I - r r^T) dA`` (``fea.fem.loads.moment_vector``). Here the same
formula is taken on the deformed positions ``x = X + u``, with the undeformed area as the weight. So at every rotation

* the net force is zero and the moment about any point is ``M``, both to round-off;
* the traction turns with the faces: on the end of a bent beam it stays the linear bending stress;
* for no displacement it is the load of the linear path.

It is the load of a distributing coupling: ``f . du = M . dtheta`` with ``dtheta = J^-1 int r x du dA`` the mean rotation
of the faces. The faces stay free to warp and stretch. ``M`` is fixed in space: it does not turn with the faces, which
matters when they turn about an axis other than ``M``.

With ``m_ab = int N_a N_b dA`` and ``s_a = int N_a dA``, all of it is linear algebra on the face nodes:

    y = (m - s s^T / A) x,    Q = x^T y,    J = tr(Q) I - Q,    f_a = w x y_a.

The load stiffness ``-df/du`` couples every node of the faces with every other one, so it is not put into the tangent
matrix. It is given as a product ``U V^T`` with six columns, which the driver adds through the Woodbury formula at the
price of six more right-hand sides per factorisation. The product is exact for every motion that translates and turns the
faces, and for the change of ``w`` with any motion. It leaves out how warping and stretching of the faces change ``y`` in
``w x y``: that is ``-m_ab [w]x``, an antisymmetric matrix, which would make every factorisation an unsymmetric one, and
which is smaller than the elastic stiffness by about the strain at the faces. This costs iterations, never accuracy
(measured on a strip bent to a full circle, surface strain 3 %: the last iterations gain a factor of 1e3 each).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, MeshError
from fea.core.mesh import Mesh
from fea.fem.elemgeom import tri_geometry
from fea.fem.loads import MAX_INERTIA_RATIO, SURFACE_QUAD_DEGREE
from fea.fem.shape import tri_rule_degree


def _skew(v: np.ndarray) -> np.ndarray:
    """Matrices (..., 3, 3) with ``_skew(v) @ a = v x a``."""
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return out


class FaceMoment:
    """The moment ``vector`` (N m, global axes) at load factor 1 on the faces ``face_ids`` taken together.

    It has the interface of the follower loads the driver takes (``evaluate``), plus ``low_rank``.
    """

    #: Nothing of this load is in the matrix itself, so it neither spoils its symmetry nor has a mode to choose.
    symmetric = True
    stiffness = None

    def __init__(self, mesh: Mesh, face_ids: Sequence[int], vector: Sequence[float]):
        self.vector = np.asarray(vector, dtype=np.float64).reshape(-1)
        if self.vector.shape != (3,) or not np.isfinite(self.vector).all():
            raise InputError("a moment must have three finite components in N m")
        idx = mesh.face_tris(np.unique(np.atleast_1d(np.asarray(face_ids, dtype=np.int64))))
        if idx.size == 0:
            raise InputError("a moment selects no faces", code="no_faces")
        tris = mesh.tris[idx]
        points, weights = tri_rule_degree(SURFACE_QUAD_DEGREE)
        shape, wda, _, _ = tri_geometry(mesh.nodes, tris, points, weights)
        self.n_dof = mesh.n_dof
        self.nodes, local = np.unique(tris, return_inverse=True)
        local = local.reshape(tris.shape)
        n = self.nodes.size
        me = np.einsum("tq,qa,qb->tab", wda, shape, shape)
        rows, cols = np.broadcast_to(local[:, :, None], me.shape), np.broadcast_to(local[:, None, :], me.shape)
        self._m = sp.csr_matrix((me.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))
        self._s = np.bincount(local.ravel(), weights=(wda @ shape).ravel(), minlength=n)
        self.area = float(self._s.sum())
        #: Degrees of freedom of the face nodes, in the order of the rows of ``low_rank``.
        self.dofs = (3 * self.nodes[:, None].astype(np.int64) + np.arange(3)).reshape(-1)
        self._x0 = mesh.nodes[self.nodes].astype(np.float64)
        size = np.linalg.eigvalsh(self._parts(np.zeros(self.n_dof))[1])
        if not size[0] * MAX_INERTIA_RATIO > size[-1]:
            raise MeshError("the selected faces have no width, so they cannot carry a moment about their own line", code="zero_width")

    def _parts(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``y`` (n, 3), ``J`` and ``w`` on the configuration ``X + u``."""
        x = self._x0 + np.asarray(u, dtype=np.float64).reshape(-1, 3)[self.nodes]
        x = x - self._s @ x / self.area  # from the centroid: no digits are lost to the distance from the origin
        y = self._m @ x
        y -= np.outer(self._s, y.sum(axis=0) / self.area)
        q = x.T @ y
        j = np.trace(q) * np.eye(3) - 0.5 * (q + q.T)
        return y, j, np.linalg.solve(j, self.vector)

    def evaluate(self, u: np.ndarray, *, blocks: Any = None, scale: float = 1.0) -> np.ndarray:
        """Force (n_dof,) at load factor 1 on the configuration ``X + u``. ``blocks`` is left alone (see ``low_rank``)."""
        y, _, w = self._parts(u)
        force = np.zeros((self.n_dof // 3, 3))
        force[self.nodes] = np.cross(w, y)
        return force.reshape(-1)

    def low_rank(self, u: np.ndarray, *, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """``U, V`` (3 n, 6), rows as ``dofs``: ``scale`` times the load stiffness ``-df/du`` is ``U V^T``."""
        y, j, w = self._parts(u)
        inverse = np.linalg.inv(j)
        turned = _skew(y) @ inverse  # (n, 3, 3)
        # dJ w = sum_b H_b du_b, H_b = 2 w y_b^T - (y_b . w) I - y_b w^T, and dw = -J^-1 dJ w
        h = 2.0 * np.einsum("i,bj->bij", w, y) - np.einsum("bk,k,ij->bij", y, w, np.eye(3)) - np.einsum("bi,j->bij", y, w)
        u_cols = np.concatenate([-turned, _skew(w) @ turned], axis=2)
        v_cols = np.concatenate([np.swapaxes(h, 1, 2), np.swapaxes(_skew(y), 1, 2)], axis=2)
        return scale * u_cols.reshape(-1, 6), v_cols.reshape(-1, 6)
