"""Voigt notation used by the nonlinear kernels.

Six components in the order of ``fea.core.results.STRESS_COMPONENTS``: xx, yy, zz, xy, yz, zx.
Stress and stored strain vectors hold tensor components (shear is e_ij, not gamma_ij).
A tangent matrix ``D`` (6, 6) maps an *engineering* strain increment (shear doubled) to a stress
increment, so ``D[I, J]`` is the plain tensor component ``D_ijkl`` with ``I = (ij)``, ``J = (kl)``.
"""

from __future__ import annotations

import numpy as np

#: Tensor index pair of each Voigt component.
VOIGT_I = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
VOIGT_J = np.array([0, 1, 2, 1, 2, 0], dtype=np.int64)
#: Voigt component of each tensor entry.
TENSOR_TO_VOIGT = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]], dtype=np.int64)
#: The identity tensor, and the weights that turn tensor components into engineering strain.
UNIT = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
ENGINEERING = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
#: Symmetric fourth-order identity acting on engineering strain.
I_SYM = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
#: Deviatoric projector acting on engineering strain.
I_DEV = I_SYM - np.outer(UNIT, UNIT) / 3.0


def to_voigt(t: np.ndarray) -> np.ndarray:
    """Six components (..., 6) of symmetric tensors (..., 3, 3)."""
    return t[..., VOIGT_I, VOIGT_J]


def to_tensor(v: np.ndarray) -> np.ndarray:
    """Symmetric tensors (..., 3, 3) from six tensor components (..., 6)."""
    return v[..., TENSOR_TO_VOIGT]


def tensor4_to_voigt(c: np.ndarray) -> np.ndarray:
    """A (..., 6, 6) matrix from a fourth-order tensor (..., 3, 3, 3, 3) with both minor symmetries."""
    return c[..., VOIGT_I[:, None], VOIGT_J[:, None], VOIGT_I[None, :], VOIGT_J[None, :]]


def elastic_matrix(bulk: float, shear: float) -> np.ndarray:
    """Isotropic elastic tangent (6, 6) from the bulk and shear moduli."""
    return bulk * np.outer(UNIT, UNIT) + 2.0 * shear * I_DEV


def rotation_voigt(q: np.ndarray) -> np.ndarray:
    """The (..., 6, 6) matrix R with ``voigt(Q S Q^T) = R voigt(S)`` for rotations ``q`` (..., 3, 3).

    A tangent then transforms as ``D_rotated = R D R^T``; the inverse of ``R(Q)`` is ``R(Q^T)``.
    """
    i, j = VOIGT_I, VOIGT_J
    qa = q[..., i[:, None], i[None, :]]  # Q[i(I), a(J)]
    qb = q[..., j[:, None], j[None, :]]  # Q[j(I), b(J)]
    qc = q[..., i[:, None], j[None, :]]  # Q[i(I), b(J)]
    qd = q[..., j[:, None], i[None, :]]  # Q[j(I), a(J)]
    r = qa * qb
    r[..., :, 3:] += qc[..., :, 3:] * qd[..., :, 3:]
    return r
