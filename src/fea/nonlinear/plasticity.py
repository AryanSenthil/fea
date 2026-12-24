"""Small-strain J2 (von Mises) plasticity with isotropic hardening: radial return and its tangent.

The yield stress is a piecewise-linear function of the equivalent plastic strain, taken from
``Material.plastic_curve``, and stays constant after the last point (the CalculiX and Abaqus rule).
A material with only ``yield_strength`` is perfectly plastic. The return mapping is solved exactly
(no local iteration), and the tangent is the consistent (algorithmic) one, so Newton converges
quadratically. Reference: Simo and Hughes, Computational Inelasticity (1998), box 3.2;
de Souza Neto, Peric and Owen, Computational Methods for Plasticity (2008), section 7.4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.nonlinear.voigt import I_DEV, UNIT

#: A point yields when its trial stress exceeds the yield stress by more than this fraction of it.
#: Round-off leaves a converged plastic point this close to the surface; without the margin a rigid
#: rotation or an elastic reload would count such points as yielding.
YIELD_TOLERANCE = 1.0e-10


@dataclass(frozen=True)
class Hardening:
    """Yield stress against equivalent plastic strain, piecewise linear, flat after the last point."""

    alpha: np.ndarray  # (k,) equivalent plastic strain breakpoints, alpha[0] == 0
    sigma: np.ndarray  # (k,) yield stress at the breakpoints, Pa

    @classmethod
    def from_material(cls, material: Material) -> Hardening | None:
        """The hardening law of a material, or ``None`` when it has no yield data."""
        if material.plastic_curve:
            sigma = np.array([p[0] for p in material.plastic_curve], dtype=np.float64)
            alpha = np.array([p[1] for p in material.plastic_curve], dtype=np.float64)
        elif material.yield_strength is not None:
            sigma = np.array([material.yield_strength], dtype=np.float64)
            alpha = np.zeros(1)
        else:
            return None
        if sigma.min() <= 0.0:
            raise InputError(f"material '{material.name}': yield stresses must be positive")
        slopes = np.diff(sigma) / np.diff(alpha)
        if slopes.size and slopes.min() <= -3.0 * material.shear_modulus:
            raise InputError(
                f"material '{material.name}': the plastic curve softens faster than -3G, so the return mapping has no unique solution",
                hint="softening steeper than three times the shear modulus is not supported",
            )
        return cls(alpha=alpha, sigma=sigma)

    def yield_stress(self, alpha: np.ndarray) -> np.ndarray:
        """Yield stress at equivalent plastic strain ``alpha``."""
        return np.interp(alpha, self.alpha, self.sigma)

    def slope(self, alpha: np.ndarray) -> np.ndarray:
        """Hardening modulus d(sigma_y)/d(alpha); the right-hand slope at a breakpoint, zero after the last."""
        slopes = np.append(np.diff(self.sigma) / np.diff(self.alpha), 0.0) if self.alpha.size > 1 else np.zeros(1)
        k = np.clip(np.searchsorted(self.alpha, alpha, side="right") - 1, 0, slopes.size - 1)
        return slopes[k]

    def solve_alpha(self, q_trial: np.ndarray, alpha_n: np.ndarray, shear: float) -> np.ndarray:
        """New equivalent plastic strain from ``q_trial - 3G dgamma = sigma_y(alpha_n + dgamma)``, exactly.

        ``psi(alpha) = sigma_y(alpha) + 3G alpha`` is increasing and piecewise linear, and the equation is
        ``psi(alpha_new) = q_trial + 3G alpha_n``; it is inverted by interpolation.
        """
        g3 = 3.0 * shear
        psi = self.sigma + g3 * self.alpha
        y = q_trial + g3 * alpha_n
        out = np.interp(y, psi, self.alpha)
        beyond = y > psi[-1]
        if np.any(beyond):
            out = np.where(beyond, self.alpha[-1] + (y - psi[-1]) / g3, out)
        return out


@dataclass
class J2Update:
    """Result of the stress update at a set of integration points."""

    stress: np.ndarray  # (..., 6)
    tangent: np.ndarray | None  # (..., 6, 6) d(stress)/d(engineering strain), or None
    plastic_strain: np.ndarray  # (..., 6) tensor components
    peeq: np.ndarray  # (...,) equivalent plastic strain
    yielding: np.ndarray  # (...,) bool: plastic flow in this update


def j2_update(
    strain: np.ndarray,
    plastic_strain: np.ndarray,
    peeq: np.ndarray,
    bulk: float,
    shear: float,
    hardening: Hardening | None,
    *,
    tangent: bool = True,
) -> J2Update:
    """Radial return from the total strain and the converged state of the last increment.

    ``strain`` and ``plastic_strain`` are (..., 6) tensor components; ``peeq`` is (...,).
    With ``hardening`` set to ``None`` the response is linear elastic.
    """
    ee = strain - plastic_strain
    tr = ee[..., 0] + ee[..., 1] + ee[..., 2]
    s_trial = 2.0 * shear * ee
    s_trial[..., :3] -= (2.0 * shear / 3.0) * tr[..., None]
    pressure_part = bulk * tr
    norm2 = (s_trial[..., :3] ** 2).sum(axis=-1) + 2.0 * (s_trial[..., 3:] ** 2).sum(axis=-1)
    q_trial = np.sqrt(1.5 * norm2)

    if hardening is None:
        yielding = np.zeros(q_trial.shape, dtype=bool)
    else:
        yielding = q_trial > hardening.yield_stress(peeq) * (1.0 + YIELD_TOLERANCE)

    if not yielding.any():
        stress = s_trial
        stress[..., :3] += pressure_part[..., None]
        d = None
        if tangent:
            d = np.broadcast_to(bulk * np.outer(UNIT, UNIT) + 2.0 * shear * I_DEV, (*q_trial.shape, 6, 6))
        return J2Update(stress, d, plastic_strain, peeq, yielding)

    q_safe = np.where(yielding, q_trial, 1.0)
    alpha_new = np.where(yielding, hardening.solve_alpha(q_trial, peeq, shear), peeq)
    dgamma = np.where(yielding, alpha_new - peeq, 0.0)
    ratio = dgamma / q_safe
    beta = 1.0 - 3.0 * shear * ratio  # scale of the trial deviator
    stress = s_trial * beta[..., None]
    stress[..., :3] += pressure_part[..., None]
    ep_new = plastic_strain + (1.5 * ratio)[..., None] * s_trial

    d = None
    if tangent:
        h = hardening.slope(alpha_new)
        c = np.where(yielding, 6.0 * shear * shear * (ratio - 1.0 / (3.0 * shear + h)), 0.0) * 1.5 / (q_safe * q_safe)
        d = (2.0 * shear * beta)[..., None, None] * I_DEV + bulk * np.outer(UNIT, UNIT)
        d = d + c[..., None, None] * (s_trial[..., :, None] * s_trial[..., None, :])
    return J2Update(stress, d, ep_new, alpha_new, yielding)
