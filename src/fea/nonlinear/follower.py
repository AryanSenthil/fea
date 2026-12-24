"""Follower pressure: a pressure that stays normal to the deformed faces, with its load stiffness.

On a TRI6 face with current node positions ``x_b = X_b + u_b`` and ``g1 = dx/dr``, ``g2 = dx/ds``,
the force of a pressure ``p`` (positive pushes into the body) on node ``a`` is

    f_a = -p  sum_q w_q N_a (g1 x g2),

because ``(g1 x g2) dr ds`` is the outward normal times the deformed area. Its derivative with respect
to the node positions gives the load stiffness, the part of the Newton tangent that belongs to the load:

    K_L[a i, b j] = -d f_a_i / d u_b_j = p  sum_q w_q N_a  eps_ijk (dN_b/dr g2_k - dN_b/ds g1_k).

The pressure may vary over the surface as a function of the undeformed position, ``p(X)``; it then stays
with the material point, and the two formulas hold with ``p`` inside the sum. A pressure that varies linearly
across a face and has no resultant is a moment that turns with the face.

``K_L`` is not symmetric in general. For a uniform pressure it is symmetric on the unknowns of the
problem when the loaded surface is closed or its boundary is held or slides in a plane that contains it
(a symmetry plane); a free edge, or a pressure that varies over the surface, makes it unsymmetric.
``stiffness="full"`` adds all of it (the exact tangent; the linear solver must take a general matrix).
``"symmetric"`` adds its symmetric part and keeps the symmetric solvers: exact in the cases above, and a
poor tangent otherwise (measured: a strip under a uniform follower pressure needs 55 iterations against
33 with the full stiffness, and a follower moment on a free end does not converge at all). ``"none"``
adds nothing (the force alone still follows the surface, so a converged answer is the same).
``"auto"``, the default, lets the driver measure the asymmetry on the unknowns once, on the starting
configuration, and settle on ``"symmetric"`` when there is none and on ``"full"`` otherwise.
With a uniform pressure the integrand is a polynomial of degree 4 in (r, s), so the degree-4 rule is exact
on deformed TRI6 too; a pressure that varies linearly in space adds up to two degrees (degree-6 rule).

A moment made this way is not a moment on a rigid coupling: the resultant force is zero only while the face
stays plane. Measured on a strip bent to a half circle, a warp of the loaded face of half a micrometre over
10 mm leaves a net force of 4e-4 of the couple's forces, enough to move the tip by half a percent of the length.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from fea.core.errors import InputError, MeshError
from fea.core.mesh import Mesh
from fea.fem.shape import tri6_grad, tri6_shape, tri_rule_degree
from fea.nonlinear.assembly import TangentPattern

#: Triangle rule degree for a uniform follower pressure (6 points): exact for quadratic geometry.
FOLLOWER_QUAD_DEGREE = 4
#: Triangle rule degree when a pressure is a function of position: exact for a linear variation on quadratic geometry.
FOLLOWER_QUAD_DEGREE_VARYING = 6
#: What the load stiffness adds to the tangent by default: decided per run from its measured asymmetry.
LOAD_STIFFNESS = "auto"
LOAD_STIFFNESS_MODES = ("auto", "symmetric", "full", "none")
#: Largest unsymmetric part of the load stiffness on the unknowns, relative to its largest entry, that "auto"
#: still treats as symmetric (round-off of the assembly is about 1e-16).
SYMMETRY_TOL = 1.0e-9

_EPS = np.zeros((3, 3, 3))
_EPS[0, 1, 2] = _EPS[1, 2, 0] = _EPS[2, 0, 1] = 1.0
_EPS[0, 2, 1] = _EPS[2, 1, 0] = _EPS[1, 0, 2] = -1.0


class FollowerPressure:
    """Pressure loads that follow the deformed surface of a TET10 mesh.

    ``loads`` is a sequence of ``(face_ids, pressure)`` with the pressure in Pa at load factor 1: a number,
    or a function of undeformed positions ``p(X)`` taking (n, 3) and returning (n,).
    ``evaluate`` returns the force at load factor 1 and adds ``scale`` times the load stiffness to a
    tangent block array of ``pattern``. Without ``pattern`` the load is bound later with ``bind`` (the
    driver does that with its own pattern); the force alone needs no pattern. ``degree`` is the degree of the
    triangle rule; left out, it is 4 for uniform pressures and 6 when a pressure is a function.
    """

    def __init__(self, mesh: Mesh, loads: Iterable[tuple[Sequence[int], float | Callable[[np.ndarray], np.ndarray]]],
                 pattern: TangentPattern | None = None, *,
                 stiffness: str = LOAD_STIFFNESS, degree: int | None = None):
        if stiffness not in LOAD_STIFFNESS_MODES:
            raise InputError(f"unknown load stiffness '{stiffness}'", hint=f"choices: {', '.join(LOAD_STIFFNESS_MODES)}")
        #: The mode asked for, and the one in use: "auto" assembles the full stiffness until ``settle`` is called.
        self.asked = stiffness
        self.stiffness = "full" if stiffness == "auto" else stiffness
        #: Asymmetry measured by the driver when it settled an "auto" load; ``None`` when not measured.
        self.asymmetry: float | None = None
        self.n_dof = mesh.n_dof
        self.nodes = np.asarray(mesh.nodes, dtype=np.float64)
        loads = list(loads)
        if degree is None:
            degree = FOLLOWER_QUAD_DEGREE_VARYING if any(callable(p) for _, p in loads) else FOLLOWER_QUAD_DEGREE
        self.degree = int(degree)
        points, weights = tri_rule_degree(self.degree)
        self.shape, self.grad, self.weights = tri6_shape(points), tri6_grad(points), weights
        tri_idx, pressure = [], []
        for faces, p in loads:
            idx = mesh.face_tris(np.unique(np.atleast_1d(np.asarray(faces, dtype=np.int64))))
            if idx.size == 0:
                raise InputError("a follower pressure selects no faces", code="no_faces")
            if callable(p):  # p(X) at the quadrature points of the undeformed triangles
                xq = np.einsum("qa,tai->tqi", self.shape, self.nodes[mesh.tris[idx]])
                values = np.asarray(p(xq.reshape(-1, 3)), dtype=np.float64).reshape(idx.size, len(weights))
            else:
                values = np.full((idx.size, len(weights)), float(p))
            if not np.isfinite(values).all():
                raise InputError("a follower pressure must be finite")
            tri_idx.append(idx)
            pressure.append(values)
        if not tri_idx:
            raise InputError("no follower pressure was given")
        idx = np.concatenate(tri_idx)
        self.pressure = np.concatenate(pressure)  # (nt, nq) Pa; a triangle under two loads appears twice
        self.tris = mesh.tris[idx].astype(np.int64)  # (nt, 6)
        self.dofs = (3 * self.tris[:, :, None] + np.arange(3)).reshape(len(self.tris), 18)

        # every node of a loaded triangle belongs to the triangle's element: its local number there
        self._tet = np.asarray(mesh.tri_tet, dtype=np.int64)[idx]
        match = mesh.tets[self._tet][:, None, :] == self.tris[:, :, None]  # (nt, 6, 10)
        if not match.any(axis=2).all():
            raise MeshError("a surface triangle does not belong to the element it is tagged with", code="bad_tri_tet")
        self._local = match.argmax(axis=2)
        self.slot: np.ndarray | None = None
        if pattern is not None:
            self.bind(pattern)

    def bind(self, pattern: TangentPattern) -> FollowerPressure:
        """Find the tangent block of every node pair of every loaded triangle in ``pattern``."""
        local = self._local
        self.slot = pattern.slot[self._tet[:, None, None], local[:, :, None], local[:, None, :]]  # (nt, 6, 6)
        return self

    @property
    def symmetric(self) -> bool:
        """Whether the stiffness this load adds to the tangent is symmetric (everything but "full")."""
        return self.stiffness != "full"

    @property
    def undecided(self) -> bool:
        """An "auto" load whose mode has not been settled yet."""
        return self.asked == "auto" and self.asymmetry is None

    def settle(self, asymmetry: float, tolerance: float = SYMMETRY_TOL) -> str:
        """Fix the mode of an "auto" load from the measured relative asymmetry of its stiffness on the unknowns."""
        self.asymmetry = float(asymmetry)
        if self.asked == "auto":
            self.stiffness = "symmetric" if self.asymmetry <= tolerance else "full"
        return self.stiffness

    @property
    def n_tris(self) -> int:
        return int(len(self.tris))

    def evaluate(self, u: np.ndarray, *, blocks: Any = None, scale: float = 1.0) -> np.ndarray:
        """Force (n_dof,) of the loads at load factor 1 on the configuration ``X + u``.

        With ``blocks`` (a host array or a tangent on the card) the load stiffness times ``scale`` (the current load
        factor) is added to it.
        """
        x = (self.nodes + np.asarray(u, dtype=np.float64).reshape(-1, 3))[self.tris]  # (nt, 6, 3)
        g1 = np.einsum("qa,tai->tqi", self.grad[:, :, 0], x)
        g2 = np.einsum("qa,tai->tqi", self.grad[:, :, 1], x)
        normal = np.cross(g1, g2)  # outward normal times the area per unit reference area
        wp = self.weights * self.pressure  # (nt, nq)
        fe = -np.einsum("tq,qa,tqi->tai", wp, self.shape, normal)
        force = np.bincount(self.dofs.reshape(-1), weights=fe.reshape(-1), minlength=self.n_dof)
        if blocks is not None and self.stiffness != "none" and scale != 0.0:
            if self.slot is None:
                raise InputError("FollowerPressure.bind(pattern) must be called before the load stiffness is assembled")
            v = self.grad[None, :, :, 0, None] * g2[:, :, None, :] - self.grad[None, :, :, 1, None] * g1[:, :, None, :]
            m = np.einsum("tq,qa,tqbk->tabk", scale * wp, self.shape, v)  # (nt, 6, 6, 3)
            ke = np.einsum("ijk,tabk->taibj", _EPS, m)
            if self.stiffness == "symmetric":
                ke = 0.5 * (ke + ke.transpose(0, 3, 4, 1, 2))
            if not isinstance(blocks, np.ndarray):  # fea.nonlinear.gpu_element.DeviceBlocks
                blocks.add(self.slot, ke.transpose(0, 1, 3, 2, 4))
                return force
            slot = self.slot.reshape(-1)
            for i in range(3):
                for j in range(3):
                    if i != j:  # eps_iik = 0
                        np.add.at(blocks[3 * i + j], slot, ke[:, :, i, :, j].reshape(-1))
        return force

    def stiffness_matrix(self, u: np.ndarray, pattern: TangentPattern, *, scale: float = 1.0):
        """The load stiffness alone as CSR (n_dof, n_dof), for tests and inspection."""
        blocks = pattern.new_blocks()
        self.evaluate(u, blocks=blocks, scale=scale)
        return pattern.to_csr(blocks)
