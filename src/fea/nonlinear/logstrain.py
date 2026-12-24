"""Logarithmic (Hencky) strain in total Lagrangian form.

Any small-strain law ``T(eps)`` becomes a finite-strain law when it is fed the Lagrangian
logarithmic strain ``H = ln(C) / 2`` and its stress ``T`` is taken as the stress work-conjugate to
``H`` (Miehe, Apel and Lambrecht, Comput. Methods Appl. Mech. Engrg. 191 (2002) 5383-5425). Then

    S = T : P,                    P = dH/dE          (fourth order)
    dS/dE = P^T : dT/dH : P + T : L,   L = d2H/dE dE  (sixth order)

``P`` and ``T : L`` are the first and second derivative of a matrix function, and in the principal
axes of ``C`` they are divided differences of ``f(c) = ln(c) / 2`` (Daleckii-Krein):

    dH_ab = 2 f[c_a, c_b] dE_ab
    d2H_ab = 4 sum_c f[c_a, c_c, c_b] (dE1_ac dE2_cb + dE2_ac dE1_cb)

The divided differences are evaluated without cancellation for equal or nearly equal stretches,
which is the usual state (small strains), so no perturbation of eigenvalues is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fea.nonlinear.voigt import rotation_voigt, tensor4_to_voigt, to_voigt

#: Below this relative spread of the three eigenvalues of C the second divided difference uses a Taylor series.
SERIES_SPREAD = 1.0e-3
#: Below this value of |ln stretch difference| the function x / sinh(x) uses a Taylor series.
SERIES_SINH = 1.0e-2


def _x_over_sinh(x: np.ndarray) -> np.ndarray:
    """``x / sinh(x)``, smooth through zero."""
    x2 = x * x
    small = np.abs(x) < SERIES_SINH
    series = 1.0 - x2 / 6.0 + 7.0 * x2 * x2 / 360.0 - 31.0 * x2 * x2 * x2 / 15120.0
    safe = np.where(small, 1.0, x)
    return np.where(small, series, safe / np.sinh(safe))


def _dd1(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    """First divided difference of ``ln(c)/2`` at ``c = exp(2 h)``, from the log stretches."""
    return 0.5 * _x_over_sinh(ha - hb) * np.exp(-(ha + hb))


def _dd2(h: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Second divided differences f[c_a, c_b, c_c] for every index triple: (..., 3, 3, 3).

    ``h`` (..., 3) are the principal log strains and ``e`` (..., 3) the principal Green-Lagrange
    strains (``c = 1 + 2 e``), in ascending order.
    """
    idx = np.array([(a, b, c) for a in range(3) for b in range(3) for c in range(3)])
    srt = np.sort(idx, axis=1)  # eigenvalues ascend with the index, so sorting indices sorts values
    lo, mid, hi = srt[:, 0], srt[:, 1], srt[:, 2]
    spread = 2.0 * (e[..., hi] - e[..., lo])  # c_hi - c_lo, exact difference
    mean = 1.0 + (2.0 / 3.0) * (e[..., lo] + e[..., mid] + e[..., hi])
    close = spread < SERIES_SPREAD * mean
    safe = np.where(close, 1.0, spread)
    direct = (_dd1(h[..., hi], h[..., mid]) - _dd1(h[..., mid], h[..., lo])) / safe
    # Taylor series about the mean: f[x0,x1,x2] = f''/2 + f''''/24 h2 + f'''''/120 h3, with sum(d) = 0
    d0 = 1.0 + 2.0 * e[..., lo] - mean
    d1 = 1.0 + 2.0 * e[..., mid] - mean
    d2 = 1.0 + 2.0 * e[..., hi] - mean
    m2 = mean * mean
    series = -0.25 / m2 * (1.0 + 0.25 * (d0 * d0 + d1 * d1 + d2 * d2) / m2 - 0.4 * d0 * d1 * d2 / (m2 * mean))
    out = np.where(close, series, direct)
    return out.reshape(*e.shape[:-1], 3, 3, 3)


@dataclass
class LogStrain:
    """Spectral data of the log strain at a set of points, kept for the stress and tangent pull-back."""

    strain: np.ndarray  # (..., 6) log strain H, tensor components, global axes
    axes: np.ndarray  # (..., 3, 3) principal directions of C in columns
    e: np.ndarray  # (..., 3) principal Green-Lagrange strains, ascending
    h: np.ndarray  # (..., 3) principal log strains


def log_strain(green: np.ndarray) -> LogStrain:
    """Logarithmic strain from Green-Lagrange strain tensors (..., 3, 3)."""
    e, axes = np.linalg.eigh(green)
    h = 0.5 * np.log1p(2.0 * e)
    strain = np.matmul(axes * h[..., None, :], np.swapaxes(axes, -1, -2))
    return LogStrain(strain=to_voigt(strain), axes=axes, e=e, h=h)


def pull_back(ls: LogStrain, t: np.ndarray, dt: np.ndarray | None):
    """Second Piola-Kirchhoff stress (..., 6) and tangent dS/dE (..., 6, 6) from the log-space stress.

    ``t`` (..., 6) is the stress conjugate to the log strain and ``dt`` (..., 6, 6) its tangent
    with respect to engineering log strain (``None`` skips the tangent).
    """
    r_back = rotation_voigt(np.swapaxes(ls.axes, -1, -2))  # global -> principal axes
    r_fwd = rotation_voigt(ls.axes)
    t_p = np.matmul(r_back, t[..., None])[..., 0]  # T in principal axes, Voigt
    h = ls.h
    g = 2.0 * _dd1(h[..., :, None], h[..., None, :])  # (..., 3, 3): dH_ab = g_ab dE_ab
    p = to_voigt(g)  # the diagonal of P in principal-axes Voigt form
    s = np.matmul(r_fwd, (p * t_p)[..., None])[..., 0]
    if dt is None:
        return s, None

    d_p = np.matmul(np.matmul(r_back, dt), np.swapaxes(r_back, -1, -2))
    d_p = d_p * p[..., :, None] * p[..., None, :]
    # T : L in principal axes
    tt = t_p[..., [[0, 3, 5], [3, 1, 4], [5, 4, 2]]]  # (..., 3, 3)
    f2 = 4.0 * _dd2(h, ls.e)  # (..., 3, 3, 3)
    q = np.zeros((*tt.shape[:-2], 3, 3, 3, 3))
    for m in range(3):
        w = tt * f2[..., :, m, :]  # [i, l] = T_il f[i, m, l]
        q[..., :, m, m, :] += w  # Q_ijkl = T_il f[i,j,l] delta_jk
        q[..., m, :, :, m] += np.swapaxes(w, -1, -2)  # Q_ijkl = T_kj f[k,i,j] delta_il
    q = 0.25 * (q + np.swapaxes(q, -4, -3) + np.swapaxes(q, -2, -1) + np.swapaxes(np.swapaxes(q, -4, -3), -2, -1))
    d_p = d_p + tensor4_to_voigt(q)
    d = np.matmul(np.matmul(r_fwd, d_p), np.swapaxes(r_fwd, -1, -2))
    return s, d
