"""Fluid properties for the cooling correlations: dry air (ideal gas) and liquid water.

Everything is SI. A property outside its source range is still returned, with a flag on the state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fea.core.errors import InputError

STANDARD_PRESSURE = 101_325.0  # Pa
#: Specific gas constant of dry air, J/(kg K): 8.314462618 / 0.0289647.
AIR_GAS_CONSTANT = 287.055
AIR_MOLAR_MASS = 28.9647  # kg/kmol

#: Sutherland constants (White, Viscous Fluid Flow, Tables 1-2 and 1-3; about +/-2 % over the range).
AIR_VISCOSITY_SUTHERLAND = (1.716e-5, 273.0, 111.0)  # mu0 [Pa s], T0 [K], S [K]
AIR_CONDUCTIVITY_SUTHERLAND = (0.0241, 273.0, 194.0)  # k0 [W/(m K)], T0 [K], S [K]
#: Molar heat capacity polynomial of air, kJ/(kmol K) (Cengel & Boles, Thermodynamics, Table A-2c; within 0.72 %).
AIR_CP_POLYNOMIAL = (28.11, 0.1967e-2, 0.4802e-5, -1.966e-9)
AIR_RANGE_K = (250.0, 1000.0)
#: The ideal-gas law and the pressure-free viscosity are good to well under 1 % in this range near room temperature.
AIR_PRESSURE_RANGE = (1.0e3, 1.0e6)

#: Density of water, Kell (1975), J. Chem. Eng. Data 20:97: numerator powers of t [degC], then the denominator slope.
WATER_DENSITY = (999.83952, 16.945176, -7.9870401e-3, -46.170461e-6, 105.56302e-9, -280.54253e-12)
WATER_DENSITY_DENOMINATOR = 16.879850e-3
#: sum(a (T/300)^b): viscosity in uPa s and conductivity in W/(m K), IAPWS SR6-08(2011), liquid at 0.1 MPa.
WATER_VISCOSITY = ((280.68, -1.9), (511.45, -7.7), (61.131, -19.6), (0.45903, -40.0))
WATER_CONDUCTIVITY = ((0.80201, -0.32), (-0.25992, -5.7), (0.10024, -12.0), (-0.032005, -15.0))
WATER_SPECIFIC_HEAT = 4182.0  # J/(kg K), taken constant; within 0.6 % from 278 to 363 K
WATER_RANGE_K = (274.0, 373.0)


@dataclass(frozen=True)
class FluidState:
    """Properties of a fluid at one temperature and pressure."""

    name: str
    temperature: float  # K
    pressure: float  # Pa
    density: float  # kg/m^3
    viscosity: float  # Pa s
    conductivity: float  # W/(m K)
    specific_heat: float  # J/(kg K)
    expansion: float  # 1/K, volumetric
    source: str = ""
    flags: tuple[str, ...] = ()

    @property
    def nu(self) -> float:
        """Kinematic viscosity, m^2/s."""
        return self.viscosity / self.density

    @property
    def alpha(self) -> float:
        """Thermal diffusivity, m^2/s."""
        return self.conductivity / (self.density * self.specific_heat)

    @property
    def prandtl(self) -> float:
        return self.viscosity * self.specific_heat / self.conductivity


def _sutherland(T: float, constants: tuple[float, float, float]) -> float:
    ref, T0, S = constants
    return ref * (T / T0) ** 1.5 * (T0 + S) / (T + S)


def _check_state(T: float, p: float) -> None:
    if not (math.isfinite(T) and T > 0.0):
        raise InputError(f"temperature must be a positive number of kelvin, got {T}", code="bad_value")
    if not (math.isfinite(p) and p > 0.0):
        raise InputError(f"pressure must be a positive number of pascal, got {p}", code="bad_value")


def air(temperature: float, pressure: float = STANDARD_PRESSURE) -> FluidState:
    """Dry air at ``temperature`` [K] and ``pressure`` [Pa], as an ideal gas."""
    T, p = float(temperature), float(pressure)
    _check_state(T, p)
    a, b, c, d = AIR_CP_POLYNOMIAL
    flags = []
    if not AIR_RANGE_K[0] <= T <= AIR_RANGE_K[1]:
        flags.append(f"air properties at {T:.0f} K are outside {AIR_RANGE_K[0]:.0f}-{AIR_RANGE_K[1]:.0f} K")
    if not AIR_PRESSURE_RANGE[0] <= p <= AIR_PRESSURE_RANGE[1]:
        flags.append(f"air pressure {p:.3g} Pa is outside the ideal-gas range used here")
    return FluidState(
        name="air", temperature=T, pressure=p,
        density=p / (AIR_GAS_CONSTANT * T),
        viscosity=_sutherland(T, AIR_VISCOSITY_SUTHERLAND),
        conductivity=_sutherland(T, AIR_CONDUCTIVITY_SUTHERLAND),
        specific_heat=1000.0 * (a + b * T + c * T**2 + d * T**3) / AIR_MOLAR_MASS,
        expansion=1.0 / T,
        source="ideal gas; Sutherland viscosity and conductivity (White, Viscous Fluid Flow); cp from Cengel & Boles Table A-2c",
        flags=tuple(flags),
    )


def _water_density(t: float) -> tuple[float, float]:
    """Density [kg/m^3] and its temperature slope at ``t`` [degC]."""
    num = sum(c * t**i for i, c in enumerate(WATER_DENSITY))
    dnum = sum(i * c * t ** (i - 1) for i, c in enumerate(WATER_DENSITY) if i)
    den = 1.0 + WATER_DENSITY_DENOMINATOR * t
    return num / den, (dnum - num / den * WATER_DENSITY_DENOMINATOR) / den


def water(temperature: float, pressure: float = STANDARD_PRESSURE) -> FluidState:
    """Liquid water at ``temperature`` [K] near atmospheric pressure (pressure effects are ignored)."""
    T, p = float(temperature), float(pressure)
    _check_state(T, p)
    rho, drho = _water_density(T - 273.15)
    r = T / 300.0
    flags = []
    if not WATER_RANGE_K[0] <= T <= WATER_RANGE_K[1]:
        flags.append(f"water properties at {T:.0f} K are outside {WATER_RANGE_K[0]:.0f}-{WATER_RANGE_K[1]:.0f} K")
    return FluidState(
        name="water", temperature=T, pressure=p, density=rho,
        viscosity=1e-6 * sum(a * r**b for a, b in WATER_VISCOSITY),
        conductivity=sum(a * r**b for a, b in WATER_CONDUCTIVITY),
        specific_heat=WATER_SPECIFIC_HEAT, expansion=-drho / rho,
        source="Kell (1975) density; IAPWS SR6-08(2011) viscosity and conductivity; constant specific heat",
        flags=tuple(flags),
    )


FLUIDS = {"air": air, "water": water}


def fluid_state(name: str, temperature: float, pressure: float = STANDARD_PRESSURE) -> FluidState:
    """Properties of a named fluid ("air" or "water")."""
    if name not in FLUIDS:
        raise InputError(f"unknown fluid '{name}'", hint=f"available: {', '.join(sorted(FLUIDS))}")
    return FLUIDS[name](temperature, pressure)
