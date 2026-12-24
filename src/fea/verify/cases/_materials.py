"""Materials as each benchmark defines them (not the library's handbook values, which may change)."""

from __future__ import annotations

from fea.core.materials import Material


def elastic(name: str, youngs_modulus: float, poisson_ratio: float, density: float, source: str, **extra) -> Material:
    """An isotropic material with the benchmark's own values, SI."""
    return Material(name=name, youngs_modulus=youngs_modulus, poisson_ratio=poisson_ratio, density=density,
                    source=source, **extra)


#: Steel as most closed-form cases here use it (E, nu, rho, alpha, k, c are the cases' own choices).
STEEL = elastic("benchmark_steel", 210e9, 0.3, 7850.0, "benchmark definition (closed-form case)",
                thermal_expansion=12e-6, conductivity=50.0, specific_heat=460.0)
