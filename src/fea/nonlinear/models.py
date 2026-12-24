"""The constitutive models the nonlinear solver knows, and the per-body material data they use."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.nonlinear.plasticity import Hardening

#: Small strains, linear elastic.
LINEAR_ELASTIC = "linear_elastic"
#: Small strains, J2 plasticity with isotropic hardening (elastic for a material without yield data).
J2_SMALL = "j2_small"
#: Total Lagrangian, St. Venant-Kirchhoff (what CalculiX does for *ELASTIC with NLGEOM).
SVK = "svk"
#: Total Lagrangian, compressible neo-Hookean.
NEO_HOOKEAN = "neo_hookean"
#: Total Lagrangian, Hencky: linear elasticity between log strain and its conjugate stress.
HENCKY = "hencky"
#: Total Lagrangian, J2 plasticity in logarithmic strain space (finite rotations and finite strains).
J2_LOG = "j2_log"
#: Pick from ``NonlinearOptions`` and the materials.
AUTO = "auto"

MODELS = (LINEAR_ELASTIC, J2_SMALL, SVK, NEO_HOOKEAN, HENCKY, J2_LOG)
FINITE_MODELS = frozenset({SVK, NEO_HOOKEAN, HENCKY, J2_LOG})
PLASTIC_MODELS = frozenset({J2_SMALL, J2_LOG})
LOG_MODELS = frozenset({HENCKY, J2_LOG})

#: Combinations asked for by name that this build does not have.
_UNSUPPORTED = {
    "svk_j2": "St. Venant-Kirchhoff with plasticity",
    "neo_hookean_j2": "neo-Hookean with plasticity",
    "corotational_j2": "corotational small-strain plasticity",
    "multiplicative_j2": "multiplicative (F = Fe Fp) plasticity",
}


@dataclass(frozen=True)
class BodyMaterial:
    """Elastic constants and the hardening law of one body."""

    name: str
    bulk: float
    shear: float
    hardening: Hardening | None


def has_yield_data(material: Material) -> bool:
    """True when the material carries a plastic curve or a yield strength."""
    return bool(material.plastic_curve) or material.yield_strength is not None


def resolve_model(model: str, options: NonlinearOptions, materials: Mapping[int, Material]) -> str:
    """Turn ``"auto"`` into a model name; pass a known name through.

    ``options.large_deformation`` and ``options.plasticity`` are read only for ``"auto"``:
    a model named explicitly is used as named.
    """
    if model in _UNSUPPORTED:
        raise NotSupportedError(
            f"{_UNSUPPORTED[model]} is not implemented",
            hint=f"finite deformation with plasticity is available as '{J2_LOG}' (logarithmic strain space)",
        )
    if model in MODELS:
        return model
    if model != AUTO:
        raise InputError(f"unknown nonlinear model '{model}'", hint=f"choices: {', '.join((AUTO, *MODELS))}")
    plastic = options.plasticity and any(has_yield_data(m) for m in materials.values())
    if options.large_deformation:
        return J2_LOG if plastic else SVK
    return J2_SMALL if plastic else LINEAR_ELASTIC


def body_material(material: Material, model: str) -> BodyMaterial:
    """The constants one body needs under ``model``."""
    e, nu = material.youngs_modulus, material.poisson_ratio
    hardening = Hardening.from_material(material) if model in PLASTIC_MODELS else None
    return BodyMaterial(name=material.name, bulk=e / (3.0 * (1.0 - 2.0 * nu)), shear=material.shear_modulus, hardening=hardening)
