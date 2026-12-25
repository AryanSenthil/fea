"""Reference values for the electronics cooling cases: a plate in still air and a face in an air stream.

Both take the air properties from a textbook table, not from ``fea.cooling.fluids``, so that a case built on them
checks the engine's property formulas as well as its correlations.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from fea.core.errors import InputError
from fea.verify.analytic import Reference

from .base import Citation

#: Dry air at one atmosphere, Incropera Table A.4: temperature [K], kinematic viscosity [m^2/s], thermal diffusivity
#: [m^2/s], conductivity [W/(m K)], Prandtl number. Between two rows the values are interpolated linearly.
AIR_TABLE = (
    (250.0, 11.44e-6, 15.9e-6, 22.3e-3, 0.720),
    (300.0, 15.89e-6, 22.5e-6, 26.3e-3, 0.707),
    (350.0, 20.92e-6, 29.9e-6, 30.0e-3, 0.700),
    (400.0, 26.41e-6, 38.3e-6, 33.8e-3, 0.690),
    (450.0, 32.39e-6, 47.2e-6, 37.3e-3, 0.686),
)
#: Above this Reynolds number the layer along a smooth flat plate is no longer laminar over its whole length.
LAMINAR_PLATE_MAX_REYNOLDS = 5.0e5
STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2 K^4)
STANDARD_GRAVITY = 9.80665  # m/s^2
BISECTIONS = 200
#: What a property model returns at a temperature [K]: nu [m^2/s], alpha [m^2/s], k [W/(m K)], Pr.
Properties = Callable[[float], tuple[float, float, float, float]]
INCROPERA = "Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, 6th ed. (Wiley, 2007)"


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise InputError(f"{name} must be a positive number, got {value}", code="bad_value")
    return value


def table_air(temperature: float) -> tuple[float, float, float, float]:
    """nu, alpha, k and Pr of air at one atmosphere, between the rows of ``AIR_TABLE``."""
    rows = np.array(AIR_TABLE)
    if not rows[0, 0] <= temperature <= rows[-1, 0]:
        raise InputError(f"the air table covers {rows[0, 0]:g} to {rows[-1, 0]:g} K, not a film temperature of {temperature:.4g} K",
                         code="bad_value")
    nu, alpha, k, pr = (float(np.interp(temperature, rows[:, 0], rows[:, j])) for j in range(1, 5))
    return nu, alpha, k, pr


def _root(excess: Callable[[float], float], low: float, high: float, what: str) -> float:
    """The temperature between ``low`` and ``high`` where ``excess`` (rising) is zero, by bisection."""
    if excess(low) > 0.0 or excess(high) < 0.0:
        raise InputError(f"{what}: no surface temperature between {low:.4g} and {high:.4g} K carries the heat given", code="bad_value")
    for _ in range(BISECTIONS):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if excess(middle) < 0.0 else (low, middle)
    return 0.5 * (low + high)


def plate_in_still_air(
    height: float,
    width: float,
    power: float,
    air_temperature: float,
    *,
    emissivity: float = 0.0,
    surroundings_temperature: float | None = None,
    gravity: float = STANDARD_GRAVITY,
    properties: Properties = table_air,
) -> Reference:
    """Thin upright plate that gives off ``power`` from its two faces to still air at one atmosphere.

    P = 2 W H [h (T - T_air) + eps sigma (T^4 - T_sur^4)], with h = Nu k / H and Churchill and Chu's formula for
    every Rayleigh number: Nu = {0.825 + 0.387 Ra^(1/6) / [1 + (0.492/Pr)^(9/16)]^(8/27)}^2,
    Ra = g (T - T_air) H^3 / (T_f nu alpha). The air properties are those of ``AIR_TABLE`` at the film temperature
    T_f = (T + T_air)/2, or those of ``properties`` when another model is to be tried. Values ``surface_temperature`` and ``film_temperature`` (K), ``film_coefficient``
    (W/(m^2 K)), ``rayleigh``, ``nusselt``, ``heat_by_convection`` and ``heat_by_radiation`` (W, both faces).

    Source: Incropera et al., eq. 9.26 (Churchill and Chu 1975), Table A.4 (air), worked example 9.2.
    Valid: the plate has one temperature (thin and conducting) and its edges give off nothing; positive power; film
    temperature inside the table; the surroundings are large and seen by the whole of both faces.
    """
    H, W, P = _positive("height", height), _positive("width", width), _positive("power", power)
    t_air = _positive("air_temperature", air_temperature)
    eps = float(emissivity)
    if not 0.0 <= eps <= 1.0:
        raise InputError(f"emissivity must lie between 0 and 1, got {eps}", code="bad_value")
    t_sur = t_air if surroundings_temperature is None else _positive("surroundings_temperature", surroundings_temperature)
    g = _positive("gravity", gravity)
    area = 2.0 * W * H

    def film(T: float) -> tuple[float, float, float]:
        t_film = 0.5 * (T + t_air)
        nu, alpha, k, pr = properties(t_film)
        ra = g * (T - t_air) * H**3 / (t_film * nu * alpha)
        nusselt = (0.825 + 0.387 * ra ** (1.0 / 6.0) / (1.0 + (0.492 / pr) ** (9.0 / 16.0)) ** (8.0 / 27.0)) ** 2
        return nusselt * k / H, ra, nusselt

    def radiated(T: float) -> float:
        return area * eps * STEFAN_BOLTZMANN * (T**4 - t_sur**4)

    def excess(T: float) -> float:
        return area * film(T)[0] * (T - t_air) + radiated(T) - P

    T = _root(excess, t_air, 2.0 * AIR_TABLE[-1][0] - t_air, "plate_in_still_air")
    h, ra, nusselt = film(T)
    values = {"surface_temperature": T, "film_temperature": 0.5 * (T + t_air), "film_coefficient": h, "rayleigh": ra,
              "nusselt": nusselt, "heat_by_convection": area * h * (T - t_air), "heat_by_radiation": radiated(T)}
    cite = f"{INCROPERA}, eq. 9.26 (Churchill and Chu), Table A.4 (air at one atmosphere), example 9.2"
    valid = ("one temperature over the plate, nothing leaves through its edges; air at one atmosphere with a film temperature "
             f"of {AIR_TABLE[0][0]:g} to {AIR_TABLE[-1][0]:g} K; large surroundings")
    return Reference(
        name="plate_in_still_air", values=values, fields={}, citation=cite, validity=valid,
        inputs={"height": H, "width": W, "power": P, "air_temperature": t_air, "emissivity": eps,
                "surroundings_temperature": t_sur, "gravity": g},
    )


def plate_in_air_stream(length: float, velocity: float, heat_flux: float, air_temperature: float, *,
                        properties: Properties = table_air) -> Reference:
    """Flat face that gives off ``heat_flux`` to air at one atmosphere blowing along it, with a laminar layer.

    T = T_air + q / h with the average film coefficient of a plate at one temperature, h = 0.664 Re_L^(1/2)
    Pr^(1/3) k / L and Re_L = U L / nu. The air properties are those of ``AIR_TABLE`` at the film temperature
    (T + T_air)/2, or those of ``properties``. Values ``surface_temperature`` and ``film_temperature`` (K), ``film_coefficient`` (W/(m^2 K)),
    ``reynolds`` and ``nusselt``.

    Source: Incropera et al., eq. 7.30 and Table A.4.
    Valid: Re_L below LAMINAR_PLATE_MAX_REYNOLDS (noted when not); Pr at least 0.6; buoyancy plays no part; the
    average film coefficient is applied to the whole face, which is what a film estimate per face does. A face with a
    uniform flux is not at one temperature in a real flow: this is the reference for that estimate, not for the flow.
    """
    L, U, q = _positive("length", length), _positive("velocity", velocity), _positive("heat_flux", heat_flux)
    t_air = _positive("air_temperature", air_temperature)

    def film(T: float) -> tuple[float, float, float]:
        nu, _, k, pr = properties(0.5 * (T + t_air))
        re = U * L / nu
        nusselt = 0.664 * math.sqrt(re) * pr ** (1.0 / 3.0)
        return nusselt * k / L, re, nusselt

    T = _root(lambda T: film(T)[0] * (T - t_air) - q, t_air, 2.0 * AIR_TABLE[-1][0] - t_air, "plate_in_air_stream")
    h, re, nusselt = film(T)
    notes = ((f"Re_L = {re:.3g} is above {LAMINAR_PLATE_MAX_REYNOLDS:.0e}: the layer is not laminar over the whole face",)
             if re > LAMINAR_PLATE_MAX_REYNOLDS else ())
    cite = f"{INCROPERA}, eq. 7.30 (laminar flow along a plate at one temperature, average), Table A.4 (air)"
    valid = (f"Re_L below {LAMINAR_PLATE_MAX_REYNOLDS:.0e}; air at one atmosphere with a film temperature of {AIR_TABLE[0][0]:g} to "
             f"{AIR_TABLE[-1][0]:g} K; no buoyancy; the average film coefficient applied to the whole face")
    return Reference(
        name="plate_in_air_stream", fields={}, citation=cite, validity=valid, notes=notes,
        values={"surface_temperature": T, "film_temperature": 0.5 * (T + t_air), "film_coefficient": h, "reynolds": re,
                "nusselt": nusselt},
        inputs={"length": L, "velocity": U, "heat_flux": q, "air_temperature": t_air},
    )


def cited(ref: Reference) -> Citation:
    """The citation of one of these references, for a target."""
    return Citation(document=ref.citation, access="paid", note=f"evaluated by fea.verify.cases._cooled_plates: {ref.name}")
