"""Closed-form reference solutions for verification, in SI units.

Every public function takes plain SI floats and returns a :class:`Reference`: headline numbers in
``values``, fields as functions of position in ``fields``, and the source and range of validity in
``citation`` and ``validity`` (also in the docstring). A solver test compares its result against these.

Sections: section properties and shear correction; bars and beams; stress concentration (Kirsch);
thick-walled cylinders and spheres (Lame, elastic-perfectly-plastic cylinder); thermal; vibration;
buckling; contact (Hertz); dynamics (wave speeds, explicit time step); impact and rigid-body motion (bar on a
rigid wall, two bars end on, Hertz impact of a sphere, bouncing ball, sliding block with friction, Taylor bar).

Sign conventions: tension is positive; stress components are named as in ``fea.core.results``
(xx, yy, zz, xy, yz, zx); beams lie along x with transverse loads and deflection in +y, bending moment
M = E I psi' (psi the rotation of the cross-section; psi = v' and M = E I v'' only without shear deformation)
and bending stress sigma_xx = -M y / I (y measured from the neutral axis).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from fea.core.errors import InputError

__all__ = [
    "BAR_IMPACT_MAX_EVENTS",
    "EXPLICIT_SAFETY",
    "FINITE_WIDTH_MAX_RATIO",
    "FIN_BIOT_LIMIT",
    "HERTZ_CONTACT_RATIO_LIMIT",
    "HERTZ_IMPACT_MIN_TRANSITS",
    "INFINITE_FIN_MIN_ML",
    "LUMPED_BIOT_LIMIT",
    "QUADRATIC_STEP_FACTOR",
    "STANDARD_GRAVITY",
    "TET10_HRZ_MASS",
    "TIMOSHENKO_SCAN_POINTS_PER_MODE",
    "WILKINS_GUINAN_REAR_FRACTION",
    "YIELD_SHEAR_FACTOR",
    "ZERO_MODE_RELATIVE_TOL",
    "Reference",
    "axial_bar",
    "bar_axial_frequencies",
    "bar_bar_impact",
    "bar_wall_impact",
    "beam_frequencies",
    "bimetal_strip",
    "bouncing_ball",
    "cantilever_beam",
    "circle_section",
    "count_zero_modes",
    "cylinder_conduction",
    "cylinder_thermal_stress",
    "elastic_plastic_cylinder",
    "euler_column",
    "explicit_time_step",
    "finite_width_hole_kt",
    "fixed_fixed_beam",
    "hertz_cylinders",
    "hertz_impact",
    "hertz_sphere",
    "kirsch_plate",
    "lame_cylinder",
    "lame_sphere",
    "lumped_cooling",
    "plate_buckling_k",
    "plate_buckling_ss",
    "plate_frequencies_ss",
    "rectangle_section",
    "restrained_thermal_stress",
    "rigid_body_mode_count",
    "shear_correction_factor",
    "simply_supported_beam",
    "slab_conduction",
    "sliding_block",
    "straight_fin",
    "taylor_bar",
    "wave_speeds",
]


# =============================================================================== the result type
@dataclass(frozen=True)
class Reference:
    """A closed-form reference: headline values (SI), fields as functions of position, source, validity."""

    name: str
    values: dict[str, float]
    fields: dict[str, Callable[..., Any]]
    citation: str
    validity: str
    inputs: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        clash = set(self.values) & set(self.fields)
        if clash:
            raise ValueError(f"{self.name}: names used as both value and field: {sorted(clash)}")

    def __getitem__(self, key: str) -> Any:
        if key in self.values:
            return self.values[key]
        if key in self.fields:
            return self.fields[key]
        raise KeyError(
            f"{self.name} has no value or field '{key}'; values: {sorted(self.values)}; fields: {sorted(self.fields)}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Strict-JSON summary: values, field names, inputs, citation and validity.

        JSON has no nan or infinity. A value that is not finite (an undefined quantity such as the approach of
        a cylinder to a flat) becomes None; an input that is not finite becomes the text "inf", "-inf" or "nan".
        """
        def value(v: Any) -> float | None:
            v = float(v)
            return v if math.isfinite(v) else None

        def given(v: Any) -> Any:
            if isinstance(v, (int, float)):
                return float(v) if math.isfinite(v) else str(float(v))
            return str(v)

        return {
            "name": self.name,
            "values": {k: value(v) for k, v in self.values.items()},
            "fields": sorted(self.fields),
            "inputs": {k: given(v) for k, v in self.inputs.items()},
            "citation": self.citation,
            "validity": self.validity,
            "notes": list(self.notes),
        }


# =============================================================================== input helpers
def _pos(name: str, value: float) -> float:
    """A finite, strictly positive float, or InputError."""
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise InputError(f"{name} must be a positive number (SI), got {value}", code="bad_value")
    return v


def _fin(name: str, value: float) -> float:
    """A finite float, or InputError."""
    v = float(value)
    if not math.isfinite(v):
        raise InputError(f"{name} must be a finite number (SI), got {value}", code="bad_value")
    return v


def _nu(value: float) -> float:
    v = float(value)
    if not (-1.0 < v < 0.5):
        raise InputError(f"Poisson's ratio must be in (-1, 0.5), got {value}", code="bad_value")
    return v


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _choice(name: str, value: str, options: tuple[str, ...]) -> str:
    if value not in options:
        raise InputError(f"{name} must be one of {', '.join(options)}; got '{value}'", code="bad_option")
    return value


# =============================================================================== sections
def rectangle_section(width: float, height: float) -> dict[str, float]:
    """Area and second moments of a solid rectangle; bending about z uses ``height`` along y.

    Returns ``area``, ``I_z`` = w h^3/12 (bending in the x-y plane), ``I_y`` = h w^3/12, ``c_y`` = h/2
    (extreme fibre distance) and ``c_z`` = w/2. Source: any mechanics-of-materials text (Gere & Goodno).
    """
    w, h = _pos("width", width), _pos("height", height)
    return {"area": w * h, "I_z": w * h**3 / 12.0, "I_y": h * w**3 / 12.0, "c_y": h / 2.0, "c_z": w / 2.0}


def circle_section(diameter: float, inner_diameter: float = 0.0) -> dict[str, float]:
    """Area, second moment, polar moment and extreme fibre of a solid or hollow circle."""
    d = _pos("diameter", diameter)
    di = float(inner_diameter)
    if not (0.0 <= di < d):
        raise InputError("inner_diameter must be in [0, diameter)", code="bad_value")
    area = math.pi * (d**2 - di**2) / 4.0
    second = math.pi * (d**4 - di**4) / 64.0
    return {"area": area, "I_z": second, "I_y": second, "J": 2.0 * second, "c_y": d / 2.0, "c_z": d / 2.0}


def shear_correction_factor(shape: Literal["rectangle", "circle", "thin_tube"], poisson_ratio: float) -> float:
    """Timoshenko shear coefficient kappa (shear stiffness = kappa G A) after Cowper (1966).

    Cowper, G. R. (1966) "The shear coefficient in Timoshenko's beam theory", J. Appl. Mech. 33:335-340,
    Table 1: rectangle 10(1+nu)/(12+11nu); solid circle 6(1+nu)/(7+6nu); thin-walled round tube
    2(1+nu)/(4+3nu). At nu = 0.3 the rectangle gives 0.850 (the familiar 5/6 = 0.833 is the nu = 0
    energy value). Valid for static and low-frequency use; the 3D solid has no single exact kappa.
    """
    nu = _nu(poisson_ratio)
    _choice("shape", shape, ("rectangle", "circle", "thin_tube"))
    if shape == "rectangle":
        return 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu)
    if shape == "circle":
        return 6.0 * (1.0 + nu) / (7.0 + 6.0 * nu)
    return 2.0 * (1.0 + nu) / (4.0 + 3.0 * nu)


# =============================================================================== bars and beams
# (structural section: bars and beams, Kirsch, Lame, thick sphere, elastic-plastic cylinder)
#: Yield stress in shear k as a fraction of the tensile yield strength (Hill 1950, ch. II): von Mises, Tresca.
YIELD_SHEAR_FACTOR = {"mises": 1.0 / math.sqrt(3.0), "tresca": 0.5}
#: The finite-width hole fits are accepted for hole diameter / strip width up to this ratio.
FINITE_WIDTH_MAX_RATIO = 0.9


def _st_shear_compliance(shear_stiffness: float | None) -> float:
    """1 / (kappa G A), or 0 for an Euler-Bernoulli beam."""
    return 0.0 if shear_stiffness is None else 1.0 / _pos("shear_stiffness", shear_stiffness)


def _st_signed_max(fn: Callable[[np.ndarray], np.ndarray], points) -> float:
    """The value of ``fn`` with the largest magnitude among the candidate points."""
    vals = np.asarray(fn(_arr(points)), dtype=np.float64).ravel()
    return float(vals[int(np.argmax(np.abs(vals)))])


def _st_stack(*parts) -> np.ndarray:
    return np.stack(np.broadcast_arrays(*(_arr(p) for p in parts)), axis=-1)


def _st_unit_radial(*coords) -> tuple[np.ndarray, list[np.ndarray]]:
    """Distance from the origin (or the z axis) and the unit radial vector components; safe at r = 0."""
    coords = np.broadcast_arrays(*(_arr(c) for c in coords))
    r = np.sqrt(sum(c**2 for c in coords))
    rs = np.where(r > 0, r, 1.0)
    return r, [np.where(r > 0, c / rs, 1.0 if i == 0 else 0.0) for i, c in enumerate(coords)]


_ST_BAR_SOURCE = (
    "Gere & Goodno, Mechanics of Materials (2013), ch. 2 (bars with distributed axial load); "
    "solution of E A u'' = -q, u(0) = 0, E A u'(L) = F"
)
_ST_BAR_VALIDITY = "linear elastic, small strain, prismatic bar in uniaxial stress (lateral contraction free)"


def axial_bar(
    length: float, area: float, youngs_modulus: float, *, end_force: float = 0.0, distributed: float = 0.0
) -> Reference:
    """Prismatic bar fixed at x = 0 with an axial force at the free end and a uniform axial load per length.

    u(x) = [F x + q (L x - x^2/2)] / (E A); N(x) = F + q (L - x); elongation F L/(EA) + q L^2/(2EA).
    end_force F in N along +x at x = L; distributed q in N/m along +x.
    Source: Gere & Goodno, Mechanics of Materials (2013), ch. 2; solution of E A u'' = -q, u(0) = 0, E A u'(L) = F.
    Valid: linear elastic, small strain, prismatic bar in uniaxial stress (lateral contraction free).
    """
    L, A, E = _pos("length", length), _pos("area", area), _pos("youngs_modulus", youngs_modulus)
    F, q = _fin("end_force", end_force), _fin("distributed", distributed)
    EA = E * A

    def axial_force(x):
        return F + q * (L - _arr(x))

    def displacement(x):
        x = _arr(x)
        return (F * x + q * (L * x - 0.5 * x**2)) / EA

    def stress(x):
        return axial_force(x) / A

    def strain(x):
        return axial_force(x) / EA

    return Reference(
        name="axial_bar",
        values={
            "elongation": F * L / EA + q * L**2 / (2.0 * EA),
            "stiffness": EA / L,
            "root_axial_force": F + q * L,
            "max_stress": _st_signed_max(stress, [0.0, L]),
        },
        fields={"displacement": displacement, "axial_force": axial_force, "stress": stress, "strain": strain},
        citation=_ST_BAR_SOURCE, validity=_ST_BAR_VALIDITY,
        inputs={"length": L, "area": A, "youngs_modulus": E, "end_force": F, "distributed": q},
    )


_ST_BEAM_SOURCE = (
    "Euler-Bernoulli: Roark's Formulas for Stress and Strain, 7th ed. (2002), Table 8.1; Gere & Goodno, "
    "Mechanics of Materials (2013), appendix tables of beam deflections and slopes. Shear deflection: Timoshenko, "
    "Strength of Materials Part I, 3rd ed. (1955), 'effect of shearing force on the deflection of beams'; "
    "shear coefficient kappa after Cowper (1966), J. Appl. Mech. 33:335 (see shear_correction_factor)"
)
_ST_BEAM_VALIDITY = (
    "linear elastic, small deflection, prismatic beam bent in the x-y plane. shear_stiffness = kappa G A adds the "
    "Timoshenko shear deflection; None means Euler-Bernoulli. A 3D solid differs near supports: a clamped face "
    "also restrains warping and Poisson contraction, so stubby solid beams fall between the Euler-Bernoulli and "
    "Timoshenko values. For the fixed-fixed beam the shear part is exact only for loads symmetric about mid-span"
)


def _st_beam(name: str, values: dict, fields: dict, inputs: dict, extreme_fibre: float | None, I: float) -> Reference:
    if extreme_fibre is not None:
        values["max_bending_stress"] = abs(values["max_moment"]) * _pos("extreme_fibre", extreme_fibre) / I
    return Reference(name=name, values=values, fields=fields, citation=_ST_BEAM_SOURCE,
                     validity=_ST_BEAM_VALIDITY, inputs=inputs)


def cantilever_beam(
    length: float,
    youngs_modulus: float,
    second_moment: float,
    *,
    end_force: float = 0.0,
    end_moment: float = 0.0,
    distributed: float = 0.0,
    shear_stiffness: float | None = None,
    extreme_fibre: float | None = None,
) -> Reference:
    """Cantilever clamped at x = 0 with an end force, an end moment and a uniform load (superposed).

    Euler-Bernoulli v = P x^2 (3L - x)/(6EI) + M0 x^2/(2EI) + w x^2 (6L^2 - 4Lx + x^2)/(24EI); tips PL^3/(3EI),
    M0 L^2/(2EI), wL^4/(8EI). Timoshenko adds v_s = [P x + w (L x - x^2/2)] / (kappa G A); a moment adds none.
    Fields: deflection(x), rotation(x) = psi (cross-section rotation, the slope v' for Euler-Bernoulli), moment(x)
    = E I psi' (equal to E I v'' only without shear deformation: with it, E I v'' = M - w E I / (kappa G A)),
    shear_force(x) (transverse, +y), bending_stress(x, y) = -M y / I. Loads act along +y; M0 makes psi' > 0.
    Source: Roark, 7th ed. (2002), Table 8.1; Timoshenko, Strength of Materials I (1955); kappa: Cowper (1966).
    Valid: linear elastic, small deflection, prismatic; a 3D clamped root also restrains warping.
    """
    L, E, I = _pos("length", length), _pos("youngs_modulus", youngs_modulus), _pos("second_moment", second_moment)
    P, M0, w = _fin("end_force", end_force), _fin("end_moment", end_moment), _fin("distributed", distributed)
    EI, cs = E * I, _st_shear_compliance(shear_stiffness)

    def deflection(x):
        x = _arr(x)
        bend = (P * x**2 * (3 * L - x) / 6 + M0 * x**2 / 2 + w * x**2 * (6 * L**2 - 4 * L * x + x**2) / 24) / EI
        return bend + cs * (P * x + w * (L * x - 0.5 * x**2))

    def rotation(x):
        x = _arr(x)
        return (P * x * (2 * L - x) / 2 + M0 * x + w * x * (3 * L**2 - 3 * L * x + x**2) / 6) / EI

    def moment(x):
        x = _arr(x)
        return P * (L - x) + M0 + 0.5 * w * (L - x) ** 2

    def shear_force(x):
        return P + w * (L - _arr(x))

    def bending_stress(x, y):
        return -moment(x) * _arr(y) / I

    candidates = [0.0, L] + ([L + P / w] if w != 0 and 0 < L + P / w < L else [])
    values = {
        "tip_deflection": float(deflection(L)),
        "tip_rotation": float(rotation(L)),
        "tip_shear_deflection": cs * (P * L + 0.5 * w * L**2),
        "root_moment": float(moment(0.0)),
        "root_shear_force": P + w * L,
        "max_moment": _st_signed_max(moment, candidates),
    }
    fields = {"deflection": deflection, "rotation": rotation, "moment": moment, "shear_force": shear_force,
              "bending_stress": bending_stress}
    inputs = {"length": L, "youngs_modulus": E, "second_moment": I, "end_force": P, "end_moment": M0,
              "distributed": w, "shear_stiffness": shear_stiffness}
    return _st_beam("cantilever_beam", values, fields, inputs, extreme_fibre, I)


def simply_supported_beam(
    length: float,
    youngs_modulus: float,
    second_moment: float,
    *,
    distributed: float = 0.0,
    center_force: float = 0.0,
    shear_stiffness: float | None = None,
    extreme_fibre: float | None = None,
) -> Reference:
    """Beam pinned at x = 0 and x = L under a uniform load and a mid-span point load (superposed).

    Euler-Bernoulli v = w x (L^3 - 2 L x^2 + x^3)/(24EI) + P s (3L^2 - 4 s^2)/(48EI), s = min(x, L - x);
    mid-span 5wL^4/(384EI) + PL^3/(48EI); end slope wL^3/(24EI) + PL^2/(16EI); M = -w x (L - x)/2 - P s/2.
    Timoshenko adds v_s = [w x (L - x)/2 + P s/2] / (kappa G A). Same fields as cantilever_beam.
    Source: Roark, 7th ed. (2002), Table 8.1; Timoshenko, Strength of Materials I (1955); kappa: Cowper (1966).
    Valid: linear elastic, small deflection, prismatic; point supports on the neutral axis.
    """
    L, E, I = _pos("length", length), _pos("youngs_modulus", youngs_modulus), _pos("second_moment", second_moment)
    w, P = _fin("distributed", distributed), _fin("center_force", center_force)
    EI, cs = E * I, _st_shear_compliance(shear_stiffness)

    def deflection(x):
        x = _arr(x)
        s = np.minimum(x, L - x)
        bend = w * x * (L**3 - 2 * L * x**2 + x**3) / (24 * EI) + P * s * (3 * L**2 - 4 * s**2) / (48 * EI)
        return bend + cs * (0.5 * w * x * (L - x) + 0.5 * P * s)

    def rotation(x):
        x = _arr(x)
        s, sgn = np.minimum(x, L - x), np.where(x <= 0.5 * L, 1.0, -1.0)
        return w * (L**3 - 6 * L * x**2 + 4 * x**3) / (24 * EI) + sgn * P * (3 * L**2 - 12 * s**2) / (48 * EI)

    def moment(x):
        x = _arr(x)
        return -0.5 * w * x * (L - x) - 0.5 * P * np.minimum(x, L - x)

    def shear_force(x):
        x = _arr(x)
        return w * (0.5 * L - x) + 0.5 * P * np.sign(0.5 * L - x)

    def bending_stress(x, y):
        return -moment(x) * _arr(y) / I

    candidates = [0.0, 0.5 * L, L]
    if w != 0:
        xv = 0.5 * (L + P / w)  # vertex of the left-half parabola
        if 0 < xv < 0.5 * L:
            candidates += [xv, L - xv]
    values = {
        "mid_deflection": float(deflection(0.5 * L)),
        "mid_shear_deflection": cs * (w * L**2 / 8 + P * L / 4),
        "end_rotation": float(rotation(0.0)),
        "support_reaction": -0.5 * (w * L + P),
        "max_moment": _st_signed_max(moment, candidates),
    }
    fields = {"deflection": deflection, "rotation": rotation, "moment": moment, "shear_force": shear_force,
              "bending_stress": bending_stress}
    inputs = {"length": L, "youngs_modulus": E, "second_moment": I, "distributed": w, "center_force": P,
              "shear_stiffness": shear_stiffness}
    return _st_beam("simply_supported_beam", values, fields, inputs, extreme_fibre, I)


def fixed_fixed_beam(
    length: float,
    youngs_modulus: float,
    second_moment: float,
    *,
    distributed: float = 0.0,
    center_force: float = 0.0,
    shear_stiffness: float | None = None,
    extreme_fibre: float | None = None,
) -> Reference:
    """Beam clamped at both ends under a uniform load and a mid-span point load (superposed).

    Euler-Bernoulli v = w x^2 (L - x)^2/(24EI) + P s^2 (3L - 4s)/(48EI), s = min(x, L - x); mid-span
    wL^4/(384EI) + PL^3/(192EI); end moment wL^2/12 + PL/8; mid moment -(wL^2/24 + PL/8) (M = E I psi', psi the
    section rotation; the Euler-Bernoulli M = E I v'').
    Timoshenko adds the same shear deflection as the simply supported beam (exact for these symmetric loads).
    Source: Roark, 7th ed. (2002), Table 8.1; Timoshenko, Strength of Materials I (1955); kappa: Cowper (1966).
    Valid: linear elastic, small deflection, prismatic; ends fully clamped (no axial restraint effects).
    """
    L, E, I = _pos("length", length), _pos("youngs_modulus", youngs_modulus), _pos("second_moment", second_moment)
    w, P = _fin("distributed", distributed), _fin("center_force", center_force)
    EI, cs = E * I, _st_shear_compliance(shear_stiffness)

    def deflection(x):
        x = _arr(x)
        s = np.minimum(x, L - x)
        bend = w * x**2 * (L - x) ** 2 / (24 * EI) + P * s**2 * (3 * L - 4 * s) / (48 * EI)
        return bend + cs * (0.5 * w * x * (L - x) + 0.5 * P * s)

    def rotation(x):
        x = _arr(x)
        s, sgn = np.minimum(x, L - x), np.where(x <= 0.5 * L, 1.0, -1.0)
        return w * x * (L - x) * (L - 2 * x) / (12 * EI) + sgn * P * s * (L - 2 * s) / (8 * EI)

    def moment(x):
        x = _arr(x)
        return w * (L**2 - 6 * L * x + 6 * x**2) / 12 + P * (L - 4 * np.minimum(x, L - x)) / 8

    def shear_force(x):
        x = _arr(x)
        return w * (0.5 * L - x) + 0.5 * P * np.sign(0.5 * L - x)

    def bending_stress(x, y):
        return -moment(x) * _arr(y) / I

    candidates = [0.0, 0.5 * L, L]
    if w != 0:
        xv = 0.5 * L + P / (2 * w)  # vertex of the left-half parabola
        if 0 < xv < 0.5 * L:
            candidates += [xv, L - xv]
    values = {
        "mid_deflection": float(deflection(0.5 * L)),
        "mid_shear_deflection": cs * (w * L**2 / 8 + P * L / 4),
        "end_moment": float(moment(0.0)),
        "mid_moment": float(moment(0.5 * L)),
        "support_reaction": -0.5 * (w * L + P),
        "max_moment": _st_signed_max(moment, candidates),
    }
    fields = {"deflection": deflection, "rotation": rotation, "moment": moment, "shear_force": shear_force,
              "bending_stress": bending_stress}
    inputs = {"length": L, "youngs_modulus": E, "second_moment": I, "distributed": w, "center_force": P,
              "shear_stiffness": shear_stiffness}
    return _st_beam("fixed_fixed_beam", values, fields, inputs, extreme_fibre, I)


# --------------------------------------------------------------------------------- stress concentration
_ST_KIRSCH_SOURCE = (
    "Kirsch, G. (1898) Z. Ver. Dtsch. Ing. 42:797-807; stresses as in Timoshenko & Goodier, Theory of Elasticity, "
    "3rd ed. (1970), art. 35; displacements from the plane-elasticity compliance with the Kolosov constant "
    "(Barber, Elasticity, 3rd ed. (2010), ch. 8), checked by SymPy integration in the tests"
)
_ST_KIRSCH_VALIDITY = (
    "infinite plate, linear elastic, small strain, traction-free circular hole, uniform remote stresses along x "
    "and y. A finite plate of width W approaches it when W >~ 10 hole diameters (see finite_width_hole_kt). "
    "plane='stress' is the thin-plate approximation: sigma_zz = 0 and u_z is not modelled (returned as 0)"
)


def _st_kirsch_uniaxial(S: float, a: float, r, c2, s2):
    """Kirsch polar stresses for remote S along the direction where cos(2 theta) = c2."""
    q = (a / r) ** 2
    srr = 0.5 * S * (1 - q) + 0.5 * S * (1 - 4 * q + 3 * q**2) * c2
    stt = 0.5 * S * (1 + q) - 0.5 * S * (1 + 3 * q**2) * c2
    srt = -0.5 * S * (1 + 2 * q - 3 * q**2) * s2
    return srr, stt, srt


def _st_kirsch_disp(S: float, a: float, mu: float, kappa: float, r, c2, s2):
    """Kirsch polar displacements (u_r, u_theta) for remote S, plane elasticity with Kolosov constant kappa."""
    ur = S / (8 * mu * r) * ((kappa - 1) * r**2 + 2 * a**2 + 2 * (r**2 + (kappa + 1) * a**2 - a**4 / r**2) * c2)
    ut = -S / (8 * mu * r) * 2 * (r**2 + (kappa - 1) * a**2 + a**4 / r**2) * s2
    return ur, ut


def kirsch_plate(
    remote_stress_x: float,
    hole_radius: float,
    *,
    remote_stress_y: float = 0.0,
    youngs_modulus: float | None = None,
    poisson_ratio: float | None = None,
    plane: Literal["strain", "stress"] = "strain",
) -> Reference:
    """Infinite plate with a circular hole under remote stresses along x and y (Kirsch), centred at the origin.

    Uniaxial S along x: sigma_rr = S/2 (1 - a^2/r^2) + S/2 (1 - 4a^2/r^2 + 3a^4/r^4) cos 2t,
    sigma_tt = S/2 (1 + a^2/r^2) - S/2 (1 + 3a^4/r^4) cos 2t, sigma_rt = -S/2 (1 + 2a^2/r^2 - 3a^4/r^4) sin 2t;
    the y load is the same rotated by 90 degrees. Hoop stress at the hole: S_x (1 - 2 cos 2t) + S_y (1 + 2 cos 2t).
    Fields: stress_polar(r, t) (n, 3) [rr, tt, rt]; stress_plane(x, y) (n, 3) [xx, yy, xy]; stress(x, y) (n, 6)
    when sigma_zz is known (plane stress, or plane strain with poisson_ratio); displacement(x, y) (n, 3) when
    youngs_modulus and poisson_ratio are given (rigid-body motion removed by symmetry).
    Source: Kirsch (1898); Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), art. 35; Barber,
    Elasticity, 3rd ed. (2010), ch. 8.
    Valid: infinite plate, linear elastic, small strain, traction-free hole; plane stress is the thin-plate model.
    """
    S1, S2 = _fin("remote_stress_x", remote_stress_x), _fin("remote_stress_y", remote_stress_y)
    a = _pos("hole_radius", hole_radius)
    _choice("plane", plane, ("strain", "stress"))
    nu = None if poisson_ratio is None else _nu(poisson_ratio)
    E = None if youngs_modulus is None else _pos("youngs_modulus", youngs_modulus)

    def stress_polar(r, theta):
        r, th = np.broadcast_arrays(_arr(r), _arr(theta))
        c2, s2 = np.cos(2 * th), np.sin(2 * th)
        x_part = _st_kirsch_uniaxial(S1, a, r, c2, s2)
        y_part = _st_kirsch_uniaxial(S2, a, r, -c2, -s2)
        return _st_stack(*(p + q for p, q in zip(x_part, y_part, strict=True)))

    def stress_plane(x, y):
        x, y = np.broadcast_arrays(_arr(x), _arr(y))
        th = np.arctan2(y, x)
        pol = stress_polar(np.hypot(x, y), th)
        rr, tt, rt = pol[..., 0], pol[..., 1], pol[..., 2]
        c, s = np.cos(th), np.sin(th)
        sxx = rr * c**2 + tt * s**2 - 2 * rt * s * c
        syy = rr * s**2 + tt * c**2 + 2 * rt * s * c
        sxy = (rr - tt) * s * c + rt * (c**2 - s**2)
        return _st_stack(sxx, syy, sxy)

    fields: dict[str, Callable] = {"stress_polar": stress_polar, "stress_plane": stress_plane}
    if plane == "stress" or nu is not None:
        zz_factor = 0.0 if plane == "stress" else nu

        def stress(x, y):
            p = stress_plane(x, y)
            zero = np.zeros_like(p[..., 0])
            return _st_stack(p[..., 0], p[..., 1], zz_factor * (p[..., 0] + p[..., 1]), p[..., 2], zero, zero)

        fields["stress"] = stress
    if E is not None and nu is not None:
        mu = E / (2 * (1 + nu))
        kappa = 3 - 4 * nu if plane == "strain" else (3 - nu) / (1 + nu)

        def displacement(x, y):
            x, y = np.broadcast_arrays(_arr(x), _arr(y))
            r, th = np.hypot(x, y), np.arctan2(y, x)
            c2, s2 = np.cos(2 * th), np.sin(2 * th)
            ur1, ut1 = _st_kirsch_disp(S1, a, mu, kappa, r, c2, s2)
            ur2, ut2 = _st_kirsch_disp(S2, a, mu, kappa, r, -c2, -s2)
            ur, ut = ur1 + ur2, ut1 + ut2
            c, s = np.cos(th), np.sin(th)
            return _st_stack(ur * c - ut * s, ur * s + ut * c, np.zeros_like(r))

        fields["displacement"] = displacement
    hoop_max = S1 + S2 + 2 * abs(S2 - S1)
    hoop_min = S1 + S2 - 2 * abs(S2 - S1)
    remote = max(abs(S1), abs(S2))
    values = {
        "hoop_at_90deg": 3 * S1 - S2,
        "hoop_at_0deg": 3 * S2 - S1,
        "max_hoop": hoop_max,
        "min_hoop": hoop_min,
        "kt": max(abs(hoop_max), abs(hoop_min)) / remote if remote > 0 else math.nan,
    }
    return Reference(
        name="kirsch_plate", values=values, fields=fields, citation=_ST_KIRSCH_SOURCE, validity=_ST_KIRSCH_VALIDITY,
        inputs={"remote_stress_x": S1, "remote_stress_y": S2, "hole_radius": a, "youngs_modulus": E,
                "poisson_ratio": nu, "plane": plane},
    )


_ST_FW_SOURCE = (
    "Pilkey, W. D. (2005) Formulas for Stress, Strain, and Structural Matrices, 2nd ed., Wiley (Howland-type fit, "
    "0 <= d/W <= 1): K_tn = 3.000 - 3.140 (d/W) + 3.667 (d/W)^2 - 1.527 (d/W)^3; Heywood, R. B. (1952) Designing by "
    "Photoelasticity, Chapman & Hall: K_tn = 2 + (1 - d/W)^3; cross-check (coefficients not confirmed against a "
    "second source): Pilkey & Pilkey, Peterson's Stress Concentration Factors, 3rd ed. (2008), chart 4.1, "
    "K_tg = 0.284 + 2/(1 - d/W) - 0.600 (1 - d/W) + 1.32 (1 - d/W)^2"
)
_ST_FW_VALIDITY = (
    "central circular hole in a strip of width W under uniaxial tension along the strip, linear elastic, plate long "
    "enough that the ends are far from the hole. K_tn uses the net-section stress P / ((W - d) t), K_tg the gross "
    "stress P / (W t); K_tg = K_tn / (1 - d/W). The three fits agree within about 2 % for d/W <= 0.5"
)


def finite_width_hole_kt(hole_diameter: float, plate_width: float) -> Reference:
    """Stress concentration factor of a central circular hole in a finite-width strip in tension.

    Values ``kt_net_*`` (net-section stress) and ``kt_gross_*`` (gross stress) for the polynomial (Pilkey 2005),
    Heywood and Peterson forms; ``kt_net`` and ``kt_gross`` are the polynomial values. Fields ``net_polynomial``,
    ``net_heywood`` and ``net_peterson`` give each K_tn as a function of d/W.
    Source: Pilkey, Formulas for Stress, Strain, and Structural Matrices, 2nd ed. (2005); Heywood (1952);
    Peterson's Stress Concentration Factors, 3rd ed. (2008), chart 4.1 (coefficients unconfirmed).
    Valid: uniaxial tension, linear elastic, long strip; d/W up to FINITE_WIDTH_MAX_RATIO.
    """
    d, W = _pos("hole_diameter", hole_diameter), _pos("plate_width", plate_width)
    rho = d / W
    if rho > FINITE_WIDTH_MAX_RATIO:
        raise InputError(
            f"hole diameter / plate width = {rho:.3g} is above {FINITE_WIDTH_MAX_RATIO}", code="bad_value",
            hint="the finite-width fits are not meant for a hole that nearly cuts the strip",
        )

    def heywood(ratio):
        ratio = _arr(ratio)
        return 2.0 + (1.0 - ratio) ** 3

    def peterson(ratio):
        g = 1.0 - _arr(ratio)
        return (0.284 + 2.0 / g - 0.600 * g + 1.32 * g**2) * g

    def polynomial(ratio):
        ratio = _arr(ratio)
        return 3.000 - 3.140 * ratio + 3.667 * ratio**2 - 1.527 * ratio**3

    values = {}
    for name, fn in (("polynomial", polynomial), ("heywood", heywood), ("peterson", peterson)):
        values[f"kt_net_{name}"] = float(fn(rho))
        values[f"kt_gross_{name}"] = float(fn(rho)) / (1.0 - rho)
    values["kt_net"] = values["kt_net_polynomial"]
    values["kt_gross"] = values["kt_gross_polynomial"]
    values["diameter_to_width"] = rho
    return Reference(
        name="finite_width_hole_kt", values=values,
        fields={"net_polynomial": polynomial, "net_heywood": heywood, "net_peterson": peterson},
        citation=_ST_FW_SOURCE, validity=_ST_FW_VALIDITY, inputs={"hole_diameter": d, "plate_width": W},
    )


# ------------------------------------------------------------------------------- thick cylinder and sphere
_ST_LAME_SOURCE = (
    "Lame (1852); Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), art. 28 (thick cylinder); "
    "Ugural & Fenster, Advanced Mechanics of Materials and Applied Elasticity, 5th ed. (2011), sec. 8.2-8.3 "
    "(end conditions, radial displacement)"
)
_ST_LAME_VALIDITY = (
    "linear elastic, small strain, long cylinder away from its ends. ends='plane_strain': eps_z = 0, "
    "sigma_z = 2 nu A; 'plane_stress': sigma_z = 0 (identical to open ends with free axial strain); 'closed': "
    "end caps carry the pressure, sigma_z = A uniform (Saint-Venant: exact away from the caps)"
)


def lame_cylinder(
    inner_radius: float,
    outer_radius: float,
    *,
    inner_pressure: float = 0.0,
    outer_pressure: float = 0.0,
    youngs_modulus: float | None = None,
    poisson_ratio: float | None = None,
    ends: Literal["plane_strain", "plane_stress", "closed"] = "plane_strain",
) -> Reference:
    """Thick-walled cylinder (Lame) under internal and external pressure; axis along z.

    sigma_r = A - B/r^2, sigma_t = A + B/r^2, A = (p_i a^2 - p_o b^2)/(b^2 - a^2), B = (p_i - p_o) a^2 b^2/(b^2 - a^2);
    sigma_z = 2 nu A (plane strain), 0 (plane stress, open ends), A (closed ends).
    u(r) = [(1 - nu) A r + (1 + nu) B/r]/E (plane stress); (1 + nu)[(1 - 2 nu) A r + B/r]/E (plane strain);
    [(1 - 2 nu) A r + (1 + nu) B/r]/E (closed). Fields: radial_stress(r), hoop_stress(r), axial_stress(r),
    stress(x, y, z) (n, 6), and with E and nu radial_displacement(r) and displacement(x, y, z) (n, 3).
    The uniform sigma_z is also the value ``axial_uniform`` (axial stress needs poisson_ratio for plane strain).
    ``max_shear_in_plane`` = |B|/a^2 is the largest (sigma_t - sigma_r)/2 (at the bore); ``max_shear`` is the
    largest principal shear with sigma_z counted, (max(A + |B|/a^2, sigma_z) - min(A - |B|/a^2, sigma_z))/2, and
    is given only when sigma_z is known. The two differ when sigma_z is not the middle principal stress (for
    example equal inner and outer pressure with open ends).
    Source: Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), art. 28; Ugural & Fenster (2011), sec. 8.2.
    Valid: linear elastic, small strain, long cylinder; closed-end sigma_z holds away from the caps.
    """
    a, b = _pos("inner_radius", inner_radius), _pos("outer_radius", outer_radius)
    if not a < b:
        raise InputError("inner_radius must be smaller than outer_radius", code="bad_value")
    pi_, po = _fin("inner_pressure", inner_pressure), _fin("outer_pressure", outer_pressure)
    _choice("ends", ends, ("plane_strain", "plane_stress", "closed"))
    nu = None if poisson_ratio is None else _nu(poisson_ratio)
    E = None if youngs_modulus is None else _pos("youngs_modulus", youngs_modulus)
    A = (pi_ * a**2 - po * b**2) / (b**2 - a**2)
    B = (pi_ - po) * a**2 * b**2 / (b**2 - a**2)

    def radial_stress(r):
        return A - B / _arr(r) ** 2

    def hoop_stress(r):
        return A + B / _arr(r) ** 2

    fields: dict[str, Callable] = {"radial_stress": radial_stress, "hoop_stress": hoop_stress}
    in_plane = abs(B) / a**2  # (sigma_t - sigma_r)/2 is largest at the bore
    values = {"hoop_inner": A + B / a**2, "hoop_outer": A + B / b**2, "radial_inner": 0.0 - pi_,
              "radial_outer": 0.0 - po, "max_shear_in_plane": in_plane}
    sz = {"plane_stress": 0.0, "closed": A}.get(ends, None if nu is None else 2 * nu * A)
    if sz is not None:
        values["axial_uniform"] = sz
        # principal stresses A - D, A + D and sigma_z with D = |B|/r^2: the spread is largest at the bore
        values["max_shear"] = 0.5 * (max(A + in_plane, sz) - min(A - in_plane, sz))

        def axial_stress(r):
            return np.full_like(_arr(r), sz)

        def stress(x, y, z=0.0):
            x, y, _ = np.broadcast_arrays(_arr(x), _arr(y), _arr(z))
            r, (nx, ny) = _st_unit_radial(x, y)
            sr, st = radial_stress(r), hoop_stress(r)
            d, zero = sr - st, np.zeros_like(r)
            return _st_stack(st + d * nx**2, st + d * ny**2, sz + zero, d * nx * ny, zero, zero)

        fields |= {"axial_stress": axial_stress, "stress": stress}
    if E is not None and nu is not None:
        if ends == "plane_stress":
            ca, cb, ez = (1 - nu) * A / E, (1 + nu) * B / E, -2 * nu * A / E
        elif ends == "plane_strain":
            ca, cb, ez = (1 + nu) * (1 - 2 * nu) * A / E, (1 + nu) * B / E, 0.0
        else:
            ca, cb, ez = (1 - 2 * nu) * A / E, (1 + nu) * B / E, (1 - 2 * nu) * A / E

        def radial_displacement(r):
            r = _arr(r)
            return ca * r + cb / r

        def displacement(x, y, z=0.0):
            x, y, z = np.broadcast_arrays(_arr(x), _arr(y), _arr(z))
            r, (nx, ny) = _st_unit_radial(x, y)
            ur = radial_displacement(np.where(r > 0, r, np.nan))
            return _st_stack(ur * nx, ur * ny, ez * z)

        fields |= {"radial_displacement": radial_displacement, "displacement": displacement}
        values |= {"radial_displacement_inner": ca * a + cb / a, "radial_displacement_outer": ca * b + cb / b,
                   "axial_strain": ez}
    return Reference(
        name="lame_cylinder", values=values, fields=fields, citation=_ST_LAME_SOURCE, validity=_ST_LAME_VALIDITY,
        inputs={"inner_radius": a, "outer_radius": b, "inner_pressure": pi_, "outer_pressure": po,
                "youngs_modulus": E, "poisson_ratio": nu, "ends": ends},
    )


_ST_SPHERE_SOURCE = (
    "Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), art. 137 (hollow sphere); "
    "Ugural & Fenster, Advanced Mechanics of Materials and Applied Elasticity, 5th ed. (2011), sec. 8.4"
)
_ST_SPHERE_VALIDITY = "linear elastic, small strain, complete hollow sphere, uniform pressures"


def lame_sphere(
    inner_radius: float,
    outer_radius: float,
    *,
    inner_pressure: float = 0.0,
    outer_pressure: float = 0.0,
    youngs_modulus: float | None = None,
    poisson_ratio: float | None = None,
) -> Reference:
    """Thick-walled hollow sphere under internal and external pressure, centred at the origin.

    sigma_r = A - B/r^3, sigma_t = A + B/(2 r^3), A = (p_i a^3 - p_o b^3)/(b^3 - a^3),
    B = (p_i - p_o) a^3 b^3/(b^3 - a^3); u(r) = [(1 - 2 nu) A r + (1 + nu) B/(2 r^2)]/E.
    Fields: radial_stress(r), hoop_stress(r), stress(x, y, z) (n, 6); with E and nu radial_displacement(r) and
    displacement(x, y, z).
    Source: Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), art. 137; Ugural & Fenster (2011), sec. 8.4.
    Valid: linear elastic, small strain, complete sphere.
    """
    a, b = _pos("inner_radius", inner_radius), _pos("outer_radius", outer_radius)
    if not a < b:
        raise InputError("inner_radius must be smaller than outer_radius", code="bad_value")
    pi_, po = _fin("inner_pressure", inner_pressure), _fin("outer_pressure", outer_pressure)
    nu = None if poisson_ratio is None else _nu(poisson_ratio)
    E = None if youngs_modulus is None else _pos("youngs_modulus", youngs_modulus)
    A = (pi_ * a**3 - po * b**3) / (b**3 - a**3)
    B = (pi_ - po) * a**3 * b**3 / (b**3 - a**3)

    def radial_stress(r):
        return A - B / _arr(r) ** 3

    def hoop_stress(r):
        return A + 0.5 * B / _arr(r) ** 3

    def stress(x, y, z):
        r, n = _st_unit_radial(x, y, z)
        sr, st = radial_stress(r), hoop_stress(r)
        d = sr - st
        return _st_stack(st + d * n[0] ** 2, st + d * n[1] ** 2, st + d * n[2] ** 2,
                         d * n[0] * n[1], d * n[1] * n[2], d * n[2] * n[0])

    fields: dict[str, Callable] = {"radial_stress": radial_stress, "hoop_stress": hoop_stress, "stress": stress}
    values = {"hoop_inner": A + 0.5 * B / a**3, "hoop_outer": A + 0.5 * B / b**3, "radial_inner": 0.0 - pi_,
              "radial_outer": 0.0 - po}
    if E is not None and nu is not None:

        def radial_displacement(r):
            r = _arr(r)
            return ((1 - 2 * nu) * A * r + (1 + nu) * B / (2 * r**2)) / E

        def displacement(x, y, z):
            r, n = _st_unit_radial(x, y, z)
            ur = radial_displacement(np.where(r > 0, r, np.nan))
            return _st_stack(ur * n[0], ur * n[1], ur * n[2])

        fields |= {"radial_displacement": radial_displacement, "displacement": displacement}
        values |= {"radial_displacement_inner": float(radial_displacement(a)),
                   "radial_displacement_outer": float(radial_displacement(b))}
    return Reference(
        name="lame_sphere", values=values, fields=fields, citation=_ST_SPHERE_SOURCE, validity=_ST_SPHERE_VALIDITY,
        inputs={"inner_radius": a, "outer_radius": b, "inner_pressure": pi_, "outer_pressure": po,
                "youngs_modulus": E, "poisson_ratio": nu},
    )


_ST_EPP_SOURCE = (
    "Hill, R. (1950) The Mathematical Theory of Plasticity, Oxford, ch. V (expansion of a cylindrical tube); "
    "Chakrabarty, J. (2006) Theory of Plasticity, 3rd ed. (thick-walled tube; plane stress with the von Mises "
    "criterion after Nadai, A. (1931) Plasticity, McGraw-Hill); Koiter, W. T. (1953) 'On partially plastic "
    "thick-walled tubes', Biezeno Anniversary Volume on Applied Mechanics, Haarlem, pp. 232-251 (range of the "
    "Tresca solution; the bounds used here are re-derived from the principal-stress ordering); residual stresses "
    "by elastic unloading (Lame)"
)
_ST_EPP_VALIDITY = (
    "elastic-perfectly-plastic, small strain, internal pressure only, raised monotonically. (1) Tresca "
    "(k = sigma_y/2): sigma_t - sigma_r = 2k with sigma_z the intermediate principal stress, so there is no "
    "plastic axial strain: stresses, pressure-plastic-radius relation and outer displacement are exact while "
    "p <= sigma_y (1 - nu)/(1 - 2 nu) for 'plane_strain', p <= sigma_y (1 - nu)/(1 - 2 nu) (1 - a^2/b^2) for "
    "'closed' (b/a up to 5.75 and 5.43 at nu = 0.3; Koiter 1953) and p <= sigma_y for 'plane_stress'; a state "
    "beyond the bound is refused (for plane strain and closed ends only when poisson_ratio is given, so check it "
    "yourself otherwise). The limit pressure sigma_y ln(b/a) is exact for plane strain and closed ends; with "
    "sigma_z = 0 it is min(sigma_y ln(b/a), sigma_y). (2) von Mises with 'plane_stress': Nadai's solution, "
    "sigma_r^2 - sigma_r sigma_t + sigma_t^2 = sigma_y^2 with radial equilibrium, exact; the bore pressure cannot "
    "exceed 2 sigma_y/sqrt(3), so a ring with b/a > 2.9615 cannot become fully plastic. (3) von Mises with "
    "'plane_strain' or 'closed' (k = sigma_y/sqrt(3)): sigma_t - sigma_r = 2k, which needs sigma_z = (sigma_r + "
    "sigma_t)/2: exact for nu = 1/2, a close approximation otherwise; the limit pressure (2/sqrt(3)) sigma_y "
    "ln(b/a) is exact (rigid-plastic collapse); the closed-end outer displacement assumes sigma_z = (sigma_r + "
    "sigma_t)/2 in the plastic zone (exact for nu = 1/2). 'plane_stress' means sigma_z = 0 at every point (a thin "
    "ring): below first yield that equals a long open-ended tube, above it does not. Residual stresses assume "
    "elastic unloading (valid while reverse_yield = 0)"
)
#: Angle of Nadai's plane-stress solution at which the bore pressure reaches its ceiling 2 sigma_y / sqrt(3).
_ST_NADAI_PHI_END = 5.0 * math.pi / 6.0


def _st_epp_pressure(a: float, b: float, k: float, c) -> np.ndarray:
    c = _arr(c)
    return 2 * k * np.log(c / a) + k * (1 - c**2 / b**2)


def _st_nadai_h(phi):
    """sin(phi) exp(sqrt(3) phi); r^2 times this is constant through Nadai's plastic zone. Rises on [pi/3, 5pi/6]."""
    return np.sin(phi) * np.exp(math.sqrt(3.0) * phi)


def _st_nadai_phi(target) -> np.ndarray:
    """The angle in [pi/3, 5 pi/6] with sin(phi) exp(sqrt(3) phi) = target, by bisection (clamped outside)."""
    target = _arr(target)
    lo = np.full(target.shape, math.pi / 3.0)
    hi = np.full(target.shape, _ST_NADAI_PHI_END)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = _st_nadai_h(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _st_nadai_ring(b: float, sy: float, c: float) -> tuple[float, float]:
    """(A, F) of a plane-stress von Mises ring with plastic radius c (Nadai).

    Elastic zone: sigma_r = A (1 - b^2/r^2), sigma_t = A (1 + b^2/r^2), just yielding at r = c, which gives
    A = sigma_y c^2 / sqrt(c^4 + 3 b^4). Plastic zone: sigma_r, sigma_t = (2 sigma_y/sqrt(3)) cos(phi +- pi/6),
    which satisfies the yield equation, with r^2 sin(phi) exp(sqrt(3) phi) = F from radial equilibrium.
    """
    phi_c = math.atan2(math.sqrt(3.0) * b**2, c**2)
    return sy * c**2 / math.sqrt(c**4 + 3.0 * b**4), c**2 * float(_st_nadai_h(phi_c))


def _st_nadai_pressure(a: float, b: float, sy: float, c: float) -> float:
    """Bore pressure of the plane-stress von Mises ring with plastic radius c."""
    target = min(_st_nadai_ring(b, sy, c)[1] / a**2, float(_st_nadai_h(_ST_NADAI_PHI_END)))
    return -2.0 * sy / math.sqrt(3.0) * math.cos(float(_st_nadai_phi(target)) + math.pi / 6.0)


def elastic_plastic_cylinder(
    inner_radius: float,
    outer_radius: float,
    yield_strength: float,
    *,
    pressure: float | None = None,
    plastic_radius: float | None = None,
    criterion: Literal["mises", "tresca"] = "mises",
    youngs_modulus: float | None = None,
    poisson_ratio: float | None = None,
    ends: Literal["plane_strain", "plane_stress", "closed"] = "closed",
) -> Reference:
    """Elastic-perfectly-plastic thick cylinder under internal pressure: yield onset, plastic zone, limit.

    k = sigma_y/sqrt(3) (Mises) or sigma_y/2 (Tresca). Onset p_e = k (1 - a^2/b^2); plastic zone a <= r <= c:
    sigma_r = -p + 2k ln(r/a), sigma_t = sigma_r + 2k; elastic zone: sigma_r = k c^2/b^2 (1 - b^2/r^2),
    sigma_t = k c^2/b^2 (1 + b^2/r^2); p(c) = 2k ln(c/a) + k (1 - c^2/b^2); limit p_L = 2k ln(b/a).
    von Mises with ``ends="plane_stress"`` (sigma_z = 0) does not follow that form: there the plastic zone lies
    on sigma_r^2 - sigma_r sigma_t + sigma_t^2 = sigma_y^2 (Nadai), the onset is the Lame one,
    sigma_y (b^2 - a^2)/sqrt(a^4 + 3 b^4), and the limit is lower than 2k ln(b/a). Tresca with sigma_z = 0 is
    limited to p <= sigma_y.
    Give exactly one of ``pressure`` or ``plastic_radius``. Fields: radial_stress(r), hoop_stress(r),
    residual_radial(r), residual_hoop(r) (after elastic unloading). Values include ``max_plastic_radius`` (below
    the outer radius when the solution ends before full plasticity), ``yield_onset_pressure_exact``: the elastic
    onset from the full Lame state at the bore for this criterion and end condition (needs poisson_ratio for
    plane strain), and with E and nu ``outer_displacement`` (Tresca, closed ends: u(b) = b [2 A_el - nu (2 nu A_el
    + (1 - 2 nu) p a^2/(b^2 - a^2))]/E, A_el = k c^2/b^2, from the axial force balance).
    Source: Hill (1950) The Mathematical Theory of Plasticity, ch. V; Chakrabarty (2006) Theory of Plasticity;
    Nadai (1931); Koiter (1953).
    Valid: see _ST_EPP_VALIDITY (exact for Tresca while sigma_z is intermediate, for Mises in plane stress, and
    for Mises with incompressible plane strain or closed ends; a state outside the exact range is refused).
    """
    from scipy.optimize import brentq

    a, b = _pos("inner_radius", inner_radius), _pos("outer_radius", outer_radius)
    if not a < b:
        raise InputError("inner_radius must be smaller than outer_radius", code="bad_value")
    sy = _pos("yield_strength", yield_strength)
    _choice("criterion", criterion, ("mises", "tresca"))
    _choice("ends", ends, ("plane_strain", "plane_stress", "closed"))
    nu = None if poisson_ratio is None else _nu(poisson_ratio)
    E = None if youngs_modulus is None else _pos("youngs_modulus", youngs_modulus)
    if (pressure is None) == (plastic_radius is None):
        raise InputError("give exactly one of pressure or plastic_radius", code="bad_value")
    k = YIELD_SHEAR_FACTOR[criterion] * sy
    nadai = criterion == "mises" and ends == "plane_stress"
    notes: list[str] = []
    c_max, why = b, ""
    if nadai:
        def p_of_c(cc: float) -> float:
            return _st_nadai_pressure(a, b, sy, cc)

        p_e = sy * (b**2 - a**2) / math.sqrt(a**4 + 3.0 * b**4)
        ceiling = a**2 * float(_st_nadai_h(_ST_NADAI_PHI_END))
        if _st_nadai_ring(b, sy, b)[1] > ceiling:
            c_max = float(brentq(lambda cc: _st_nadai_ring(b, sy, cc)[1] - ceiling, a, b, xtol=1e-15 * b, rtol=1e-15))
            why = "with sigma_z = 0 the bore pressure cannot exceed 2 sigma_y/sqrt(3) (the wall thickens at the bore)"
        p_l = p_valid = 2.0 * sy / math.sqrt(3.0) if c_max < b else p_of_c(b)
    else:
        def p_of_c(cc: float) -> float:
            return float(_st_epp_pressure(a, b, k, cc))

        p_e = k * (1 - a**2 / b**2)
        p_l = p_valid = 2 * k * math.log(b / a)
        if criterion == "tresca" and (ends == "plane_stress" or nu is not None):
            # sigma_r <= sigma_z <= sigma_t must hold at the bore, where it fails first
            if ends == "plane_stress":
                bound, why = sy, "with sigma_z = 0 the bore pressure cannot exceed sigma_y (the wall thickens at the bore)"
            else:
                bound = sy * (1 - nu) / (1 - 2 * nu) * (1.0 if ends == "plane_strain" else 1 - a**2 / b**2)
                why = "above it sigma_z is no longer the intermediate principal stress at the bore"
            if bound < p_l:
                p_valid = bound
                c_max = float(brentq(lambda cc: p_of_c(cc) - bound, a, b, xtol=1e-15 * b, rtol=1e-15))
                if ends == "plane_stress":
                    p_l = bound
    if c_max < b:
        notes.append(f"this solution ends at plastic radius {c_max:.6g} m, pressure {p_valid:.6g} Pa: {why}")
    if plastic_radius is not None:
        c = _pos("plastic_radius", plastic_radius)
        if not a <= c <= b:
            raise InputError("plastic_radius must lie between the inner and outer radius", code="bad_value")
        if c > c_max * (1 + 1e-12):
            raise InputError(
                f"plastic_radius {c:.6g} m is beyond {c_max:.6g} m, the largest this solution reaches",
                code="bad_value", hint=why,
            )
        c = min(c, c_max)
        p = p_of_c(c)
    else:
        p = _fin("pressure", pressure)
        if p < 0 or p > p_l * (1 + 1e-12):
            raise InputError(
                f"pressure {p:.6g} Pa is outside [0, limit pressure {p_l:.6g} Pa]", code="bad_value",
                hint="above the limit pressure the tube collapses; there is no static solution",
            )
        if p > p_valid * (1 + 1e-12):
            raise InputError(
                f"pressure {p:.6g} Pa is above {p_valid:.6g} Pa, the largest this solution describes",
                code="bad_value", hint=why,
            )
        if p <= p_e:
            c = a
        elif p >= p_of_c(c_max):
            c = c_max
        else:
            c = float(brentq(lambda cc: p_of_c(cc) - p, a, c_max, xtol=1e-15 * b, rtol=1e-15))
    elastic = c <= a  # no plastic zone
    nadai_f = 0.0
    if elastic:
        A_el, B_el = p * a**2 / (b**2 - a**2), p * a**2 * b**2 / (b**2 - a**2)
    elif nadai:
        A_el, nadai_f = _st_nadai_ring(b, sy, c)
        B_el = A_el * b**2
    else:
        A_el, B_el = k * c**2 / b**2, k * c**2

    def plastic_zone(r):
        """(sigma_r, sigma_t) of the plastic zone at radii a <= r <= c."""
        if nadai:
            phi = _st_nadai_phi(nadai_f / r**2)
            scale = 2.0 * sy / math.sqrt(3.0)
            return scale * np.cos(phi + math.pi / 6.0), scale * np.cos(phi - math.pi / 6.0)
        sr = -p + 2 * k * np.log(r / a)
        return sr, sr + 2 * k

    def radial_stress(r):
        r = _arr(r)
        if elastic:
            return A_el - B_el / r**2
        return np.where(r < c, plastic_zone(np.minimum(r, c))[0], A_el - B_el / r**2)

    def hoop_stress(r):
        r = _arr(r)
        if elastic:
            return A_el + B_el / r**2
        return np.where(r < c, plastic_zone(np.minimum(r, c))[1], A_el + B_el / r**2)

    A_u, B_u = p * a**2 / (b**2 - a**2), p * a**2 * b**2 / (b**2 - a**2)  # elastic unloading by -p (Lame)

    def residual_radial(r):
        r = _arr(r)
        return radial_stress(r) - (A_u - B_u / r**2)

    def residual_hoop(r):
        r = _arr(r)
        return hoop_stress(r) - (A_u + B_u / r**2)

    residual_bore = float(residual_hoop(a))
    # reverse yielding at the bore on unloading: residual state (0, residual_hoop, .) reaches the yield surface
    reverse = abs(residual_bore) > sy if nadai else p > 2 * p_e
    values: dict[str, float] = {
        "yield_shear_stress": k,
        "yield_onset_pressure": p_e,
        "limit_pressure": p_l,
        "pressure": p,
        "plastic_radius": c,
        "max_plastic_radius": c_max,
        "reverse_yield": float(reverse),
        "residual_hoop_inner": residual_bore,
    }
    # exact elastic onset from the full Lame state at the bore, per unit pressure
    A1, B1 = a**2 / (b**2 - a**2), a**2 * b**2 / (b**2 - a**2)
    sz1 = {"closed": A1, "plane_stress": 0.0}.get(ends, None if nu is None else 2 * nu * A1)
    if sz1 is not None:
        s = np.array([-1.0, A1 + B1 / a**2, sz1])
        if criterion == "mises":
            eq = math.sqrt(0.5 * ((s[0] - s[1]) ** 2 + (s[1] - s[2]) ** 2 + (s[2] - s[0]) ** 2))
        else:
            eq = float(s.max() - s.min())
        values["yield_onset_pressure_exact"] = sy / eq
    if E is not None and nu is not None:
        if criterion == "tresca" and ends == "closed":
            # uniform axial strain, no plastic axial strain, axial force p pi a^2: E eps_z = (1 - 2 nu) A_u, so
            # sigma_z(b) = 2 nu A_el + (1 - 2 nu) A_u; u(b) = b eps_t(b) with sigma_t(b) = 2 A_el, sigma_r(b) = 0
            values["outer_displacement"] = b * (2 * A_el - nu * (2 * nu * A_el + (1 - 2 * nu) * A_u)) / E
        else:
            # u(b) = factor * B_el / (E b) from the elastic zone, B_el = A_el b^2
            factor = {"plane_stress": 2.0, "plane_strain": 2 * (1 + nu) * (1 - nu), "closed": 2 - nu}[ends]
            values["outer_displacement"] = factor * B_el / (E * b)
    return Reference(
        name="elastic_plastic_cylinder", values=values,
        fields={"radial_stress": radial_stress, "hoop_stress": hoop_stress, "residual_radial": residual_radial,
                "residual_hoop": residual_hoop},
        citation=_ST_EPP_SOURCE, validity=_ST_EPP_VALIDITY, notes=tuple(notes),
        inputs={"inner_radius": a, "outer_radius": b, "yield_strength": sy, "pressure": pressure,
                "plastic_radius": plastic_radius, "criterion": criterion, "youngs_modulus": E,
                "poisson_ratio": nu, "ends": ends},
    )
# ---- STRUCTURAL SECTION END ----


# =============================================================================== thermal
# (conduction, fin, lumped capacity, thermal stress)

#: Transverse Biot number h (A/P) / k above which one-dimensional fin theory is flagged (suggested).
FIN_BIOT_LIMIT = 0.1
#: Biot number h (V/A) / k below which the lumped-capacity model holds (Incropera ch. 5: Bi < 0.1).
LUMPED_BIOT_LIMIT = 0.1
#: m L above which the infinite-fin heat rate is within 1 % of the adiabatic-tip one (tanh(m L) >= 0.99;
#: Incropera sec. 3.6.2, example 3.9). Shorter fins are flagged.
INFINITE_FIN_MIN_ML = 2.65

_TH_INCROPERA = (
    "Incropera, DeWitt, Bergman & Lavine, Fundamentals of Heat and Mass Transfer, 6th ed. (Wiley, 2007)"
)
_TH_SIDES = ("temperature", "flux", "film")


def _th_side(name: str, spec) -> tuple[str, float, float]:
    """Parse ("temperature", T) | ("flux", q_in) | ("film", h, T_inf) into (kind, a, b)."""
    if not isinstance(spec, (tuple, list)) or len(spec) == 0 or spec[0] not in _TH_SIDES:
        raise InputError(
            f"{name} must be ('temperature', T), ('flux', q_in) or ('film', h, T_inf); got {spec!r}",
            code="bad_boundary",
        )
    kind = spec[0]
    if kind == "film":
        if len(spec) != 3:
            raise InputError(f"{name}: a film condition is ('film', h, T_inf)", code="bad_boundary")
        return kind, _pos(f"{name} film coefficient", spec[1]), _fin(f"{name} ambient temperature", spec[2])
    if len(spec) != 2:
        raise InputError(f"{name}: a {kind} condition is ('{kind}', value)", code="bad_boundary")
    return kind, _fin(f"{name} {kind}", spec[1]), 0.0


def _th_row(side: tuple[str, float, float], s: float, k: float, phi: float, dphi: float, p: float, dp: float):
    """One equation in (C1, C2) for T = C1 + C2 phi + p at a face with outward sign s (heat in = s k T')."""
    kind, a, b = side
    if kind == "temperature":
        return [1.0, phi], a - p
    if kind == "flux":
        return [0.0, s * k * dphi], a - s * k * dp
    h, t_inf = a, b
    return [h, s * k * dphi + h * phi], h * (t_inf - p) - s * k * dp


def _th_solve(rows, rhs, what: str, kinds: tuple[str, str]) -> tuple[float, float]:
    """Solve the two boundary equations for (C1, C2).

    The system is singular for a flux on both sides and for nothing else (every other pair of temperature,
    flux and film rows has a determinant of one sign), so the ill-posed case is recognised by the kinds of
    the two conditions and not by the size of a determinant, which depends on the units and the scale of
    the problem. Rows are scaled to unit size before the solve.
    """
    if kinds == ("flux", "flux"):
        raise InputError(
            f"{what}: heat flux on both sides leaves the temperature undetermined (and has no steady solution "
            "unless the fluxes balance the generation)",
            code="ill_posed",
            hint="prescribe a temperature or a film condition on at least one side",
        )
    mat = np.array(rows, dtype=np.float64)
    vec = np.array(rhs, dtype=np.float64)
    scale = np.abs(mat).max(axis=1)
    c1, c2 = np.linalg.solve(mat / scale[:, None], vec / scale)
    return float(c1), float(c2)


def slab_conduction(
    thickness: float,
    conductivity: float,
    *,
    left: tuple,
    right: tuple,
    heat_generation: float = 0.0,
) -> Reference:
    """Steady one-dimensional conduction through a plane wall 0 <= x <= L, with optional uniform heat generation.

    Each side is ``("temperature", T)``, ``("flux", q_in)`` (W/m^2 flowing into the wall) or
    ``("film", h, T_inf)``. Temperatures in K. T(x) = C1 + C2 x - g x^2 / (2k). Fields ``temperature(x)``
    and ``heat_flux(x)`` (q_x = -k dT/dx, W/m^2, positive along +x).

    Source: Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2007), sec. 3.1 (plane wall)
    and sec. 3.5 (plane wall with generation, eq. 3.39).
    Valid: steady state, constant conductivity, uniform generation, one-dimensional (faces large compared
    with the thickness); a flux on both sides is ill-posed and raises InputError.
    """
    L = _pos("thickness", thickness)
    k = _pos("conductivity", conductivity)
    g = _fin("heat_generation", heat_generation)
    sl, sr = _th_side("left", left), _th_side("right", right)
    rows, rhs = [], []
    for side, s, x0 in ((sl, -1.0, 0.0), (sr, 1.0, L)):
        row, val = _th_row(side, s, k, x0, 1.0, -g * x0**2 / (2.0 * k), -g * x0 / k)
        rows.append(row)
        rhs.append(val)
    c1, c2 = _th_solve(rows, rhs, "slab_conduction", (sl[0], sr[0]))

    def temperature(x):
        x = _arr(x)
        return c1 + c2 * x - g * x**2 / (2.0 * k)

    def heat_flux(x):
        x = _arr(x)
        return -k * c2 + g * x

    candidates = [0.0, L]
    if g != 0.0 and 0.0 < k * c2 / g < L:
        candidates.append(k * c2 / g)
    temps = [float(temperature(x)) for x in candidates]
    i_max = int(np.argmax(temps))
    values = {
        "temperature_left": float(temperature(0.0)),
        "temperature_right": float(temperature(L)),
        "heat_in_left": float(heat_flux(0.0)),
        "heat_in_right": float(-heat_flux(L)),
        "heat_generated": g * L,
        "max_temperature": temps[i_max],
        "x_max_temperature": candidates[i_max],
    }
    cite = f"{_TH_INCROPERA}, sec. 3.1 (plane wall) and sec. 3.5 (plane wall with generation, eq. 3.39)"
    valid = (
        "steady state, constant conductivity, uniform generation, one-dimensional (faces large compared with "
        "the thickness); a flux on both sides is ill-posed"
    )
    return Reference(
        name="slab_conduction", values=values, fields={"temperature": temperature, "heat_flux": heat_flux},
        citation=cite, validity=valid,
        inputs={"thickness": L, "conductivity": k, "heat_generation": g, "left": str(left), "right": str(right)},
    )


def cylinder_conduction(
    inner_radius: float,
    outer_radius: float,
    conductivity: float,
    *,
    inner: tuple,
    outer: tuple,
    heat_generation: float = 0.0,
) -> Reference:
    """Steady radial conduction through a hollow cylinder a <= r <= b, with optional uniform heat generation.

    Each surface is ``("temperature", T)``, ``("flux", q_in)`` (W/m^2 flowing into the solid) or
    ``("film", h, T_inf)``. T(r) = C1 + C2 ln(r/a) - g r^2 / (4k). Fields ``temperature(r)`` and
    ``heat_flux(r)`` (radial q_r = -k dT/dr, W/m^2). Heat rates are per unit length (W/m), positive into
    the solid.

    Source: Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2007), sec. 3.3.1 (cylinder,
    resistance ln(b/a) / (2 pi k), eq. 3.28) and sec. 3.5.2 (radial systems with generation).
    Valid: steady, axisymmetric, long cylinder (no axial conduction), constant conductivity, uniform
    generation; a flux on both surfaces is ill-posed and raises InputError.
    """
    a = _pos("inner_radius", inner_radius)
    b = _pos("outer_radius", outer_radius)
    if b <= a:
        raise InputError("outer_radius must exceed inner_radius", code="bad_value")
    k = _pos("conductivity", conductivity)
    g = _fin("heat_generation", heat_generation)
    si, so = _th_side("inner", inner), _th_side("outer", outer)
    rows, rhs = [], []
    for side, s, r0 in ((si, -1.0, a), (so, 1.0, b)):
        row, val = _th_row(side, s, k, math.log(r0 / a), 1.0 / r0, -g * r0**2 / (4.0 * k), -g * r0 / (2.0 * k))
        rows.append(row)
        rhs.append(val)
    c1, c2 = _th_solve(rows, rhs, "cylinder_conduction", (si[0], so[0]))

    def temperature(r):
        r = _arr(r)
        return c1 + c2 * np.log(r / a) - g * r**2 / (4.0 * k)

    def heat_flux(r):
        r = _arr(r)
        return -k * c2 / r + g * r / 2.0

    candidates = [a, b]
    if g != 0.0 and 2.0 * k * c2 / g > 0.0:
        r_star = math.sqrt(2.0 * k * c2 / g)
        if a < r_star < b:
            candidates.append(r_star)
    temps = [float(temperature(r)) for r in candidates]
    i_max = int(np.argmax(temps))
    q_in_inner = float(heat_flux(a))
    q_in_outer = float(-heat_flux(b))
    values = {
        "temperature_inner": float(temperature(a)),
        "temperature_outer": float(temperature(b)),
        "heat_in_inner": q_in_inner,
        "heat_in_outer": q_in_outer,
        "heat_rate_inner": 2.0 * math.pi * a * q_in_inner,
        "heat_rate_outer": 2.0 * math.pi * b * q_in_outer,
        "heat_generated": g * math.pi * (b**2 - a**2),
        "max_temperature": temps[i_max],
        "r_max_temperature": candidates[i_max],
    }
    if g == 0.0:
        values["thermal_resistance"] = math.log(b / a) / (2.0 * math.pi * k)
    cite = (
        f"{_TH_INCROPERA}, sec. 3.3.1 (cylinder, resistance ln(b/a)/(2 pi k), eq. 3.28) and sec. 3.5.2 "
        "(radial systems with generation)"
    )
    valid = "steady, axisymmetric, long cylinder (no axial conduction), constant conductivity, uniform generation"
    return Reference(
        name="cylinder_conduction", values=values, fields={"temperature": temperature, "heat_flux": heat_flux},
        citation=cite, validity=valid,
        inputs={"inner_radius": a, "outer_radius": b, "conductivity": k, "heat_generation": g,
                "inner": str(inner), "outer": str(outer)},
    )


def straight_fin(
    length: float,
    conductivity: float,
    perimeter: float,
    area: float,
    film_coefficient: float,
    base_temperature: float,
    ambient_temperature: float,
    *,
    tip: Literal["convective", "adiabatic", "temperature", "infinite"] = "convective",
    tip_temperature: float | None = None,
    tip_film: float | None = None,
) -> Reference:
    """Temperature and heat rate of a straight fin of uniform cross-section (base at x = 0, tip at x = L).

    m = sqrt(h P / (k A)), theta = T - T_inf, M = sqrt(h P k A) theta_b. Tip conditions: ``convective``
    (film ``tip_film``, default the side film), ``adiabatic``, ``temperature`` (``tip_temperature`` in K)
    and ``infinite``. Field ``temperature(x)`` in K. Values: ``heat_rate`` (W, entering the fin at its
    base), ``tip_temperature`` (the field at x = L, also for the infinite fin), ``m``, ``mL``, ``biot``, and,
    when theta_b is not zero, ``effectiveness`` q / (h A theta_b) and ``efficiency`` q / q_max, where
    q_max = (h P L + h_tip A) theta_b is the heat rate of the same fin held at the base temperature all
    over (h_tip = ``tip_film``, the side film by default, zero for the adiabatic tip).

    Source: Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2007), sec. 3.6.2, Table 3.4
    (cases A-D), fin efficiency (sec. 3.6.4, eq. 3.86: q_f / q_max) and effectiveness (sec. 3.6.3); evaluated
    in overflow-free exponential form.
    Valid: steady, constant k and h, one-dimensional conduction along the fin (transverse Biot number
    h (A/P) / k small; flagged above FIN_BIOT_LIMIT), uniform cross-section, no radiation. The infinite
    fin is the limit m L -> infinity: its heat rate is within 1 % of the adiabatic-tip one only for
    m L >= INFINITE_FIN_MIN_ML (flagged below).
    """
    L = _pos("length", length)
    k = _pos("conductivity", conductivity)
    P = _pos("perimeter", perimeter)
    A = _pos("area", area)
    h = _pos("film_coefficient", film_coefficient)
    t_b = _fin("base_temperature", base_temperature)
    t_inf = _fin("ambient_temperature", ambient_temperature)
    _choice("tip", tip, ("convective", "adiabatic", "temperature", "infinite"))
    m = math.sqrt(h * P / (k * A))
    sqrt_hpka = math.sqrt(h * P * k * A)
    th_b = t_b - t_inf
    e2 = math.exp(-2.0 * m * L)
    notes: list[str] = []

    if tip in ("convective", "adiabatic"):
        h_t = 0.0 if tip == "adiabatic" else (h if tip_film is None else float(tip_film))
        if h_t < 0.0 or not math.isfinite(h_t):
            raise InputError("tip_film must be a non-negative number", code="bad_value")
        beta = h_t / (m * k)
        den = (1.0 + beta) + (1.0 - beta) * e2

        def theta(x):
            x = _arr(x)
            return th_b * ((1.0 + beta) * np.exp(-m * x) + (1.0 - beta) * np.exp(-m * (2.0 * L - x))) / den

        q = sqrt_hpka * th_b * ((1.0 + beta) - (1.0 - beta) * e2) / den
        q_max_per_kelvin = h * P * L + h_t * A  # the whole surface at the base temperature, each film its own
    elif tip == "temperature":
        if tip_temperature is None:
            raise InputError("tip='temperature' needs tip_temperature", code="missing_value")
        th_l = _fin("tip_temperature", tip_temperature) - t_inf
        one_m_e2 = -math.expm1(-2.0 * m * L)

        def theta(x):
            x = _arr(x)
            s_x = (np.exp(m * (x - L)) - np.exp(-m * (x + L))) / one_m_e2  # sinh(mx) / sinh(mL)
            s_lx = (np.exp(-m * x) - np.exp(-m * (2.0 * L - x))) / one_m_e2  # sinh(m(L-x)) / sinh(mL)
            return th_l * s_x + th_b * s_lx

        q = sqrt_hpka * (th_b * (1.0 + e2) - 2.0 * th_l * math.exp(-m * L)) / one_m_e2
    else:

        def theta(x):
            return th_b * np.exp(-m * _arr(x))

        q = sqrt_hpka * th_b
        if m * L < INFINITE_FIN_MIN_ML:
            notes.append(
                f"m L = {m * L:.3g} is below {INFINITE_FIN_MIN_ML}: the infinite-fin model overstates the heat rate "
                f"of a fin this short by {100.0 * (1.0 / math.tanh(m * L) - 1.0):.3g} % against an adiabatic tip"
            )

    def temperature(x):
        return t_inf + theta(x)

    biot = h * (A / P) / k
    if biot > FIN_BIOT_LIMIT:
        notes.append(f"transverse Biot number {biot:.3g} exceeds {FIN_BIOT_LIMIT}: one-dimensional fin theory is doubtful")
    values = {
        "heat_rate": float(q),
        "tip_temperature": float(temperature(L)),
        "m": m,
        "mL": m * L,
        "biot": biot,
    }
    if th_b != 0.0:
        values["effectiveness"] = float(q / (h * A * th_b))
        if tip in ("convective", "adiabatic"):
            values["efficiency"] = float(q / (q_max_per_kelvin * th_b))
    cite = (
        f"{_TH_INCROPERA}, sec. 3.6.2, Table 3.4 (cases A-D), fin efficiency sec. 3.6.4, effectiveness sec. 3.6.3"
    )
    valid = (
        "steady, constant k and h, one-dimensional conduction along the fin (transverse Biot number h (A/P)/k "
        f"small; flagged above {FIN_BIOT_LIMIT}), uniform cross-section, no radiation"
    )
    if tip == "infinite":
        valid += f"; m L >= {INFINITE_FIN_MIN_ML} (heat rate within 1 % of the adiabatic tip; flagged below)"
    return Reference(
        name=f"straight_fin_{tip}", values=values, fields={"temperature": temperature},
        citation=cite, validity=valid, notes=tuple(notes),
        inputs={"length": L, "conductivity": k, "perimeter": P, "area": A, "film_coefficient": h,
                "base_temperature": t_b, "ambient_temperature": t_inf, "tip": tip,
                "tip_temperature": "none" if tip_temperature is None else float(tip_temperature),
                "tip_film": "default" if tip_film is None else float(tip_film)},
    )


def lumped_cooling(
    volume: float,
    surface_area: float,
    density: float,
    specific_heat: float,
    film_coefficient: float,
    initial_temperature: float,
    ambient_temperature: float,
    *,
    conductivity: float | None = None,
) -> Reference:
    """Lumped-capacity heating or cooling of a body in a fluid: T(t) = T_inf + (T_i - T_inf) exp(-t / tau).

    tau = rho V c / (h A). Fields ``temperature(t)`` in K and ``heat_released(t)`` in J (positive when the
    body cools). Values ``time_constant`` (s), ``total_heat`` (J, as t -> infinity),
    ``characteristic_length`` V/A and, when ``conductivity`` is given, ``biot`` = h (V/A) / k.

    Source: Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2007), sec. 5.1-5.2
    (eqs. 5.6-5.8 and the criterion Bi < 0.1, eq. 5.10).
    Valid: Biot number h (V/A) / k below LUMPED_BIOT_LIMIT (flagged when not), constant properties, h and T_inf.
    """
    V = _pos("volume", volume)
    As = _pos("surface_area", surface_area)
    rho = _pos("density", density)
    c = _pos("specific_heat", specific_heat)
    h = _pos("film_coefficient", film_coefficient)
    t_i = _fin("initial_temperature", initial_temperature)
    t_inf = _fin("ambient_temperature", ambient_temperature)
    tau = rho * V * c / (h * As)
    capacity = rho * V * c

    def temperature(t):
        return t_inf + (t_i - t_inf) * np.exp(-_arr(t) / tau)

    def heat_released(t):
        return capacity * (t_i - t_inf) * -np.expm1(-_arr(t) / tau)

    values = {"time_constant": tau, "total_heat": capacity * (t_i - t_inf), "characteristic_length": V / As}
    notes: list[str] = []
    if conductivity is not None:
        biot = h * (V / As) / _pos("conductivity", conductivity)
        values["biot"] = biot
        if biot >= LUMPED_BIOT_LIMIT:
            notes.append(f"Biot number {biot:.3g} is not below {LUMPED_BIOT_LIMIT}: the lumped model is doubtful")
    cite = f"{_TH_INCROPERA}, sec. 5.1-5.2 (eqs. 5.6-5.8; criterion Bi < 0.1, eq. 5.10)"
    valid = f"Biot number h (V/A)/k below {LUMPED_BIOT_LIMIT}; constant properties, film coefficient and ambient"
    return Reference(
        name="lumped_cooling", values=values, fields={"temperature": temperature, "heat_released": heat_released},
        citation=cite, validity=valid, notes=tuple(notes),
        inputs={"volume": V, "surface_area": As, "density": rho, "specific_heat": c, "film_coefficient": h,
                "initial_temperature": t_i, "ambient_temperature": t_inf,
                "conductivity": "none" if conductivity is None else float(conductivity)},
    )


_TH_TG = "Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (McGraw-Hill, 1970), ch. 13 (thermal stress)"


def restrained_thermal_stress(
    youngs_modulus: float,
    poisson_ratio: float,
    expansion: float,
    delta_t: float,
    *,
    restraint: Literal["free", "axial", "biaxial", "triaxial"] = "axial",
) -> Reference:
    """Uniform stress and strain of a body heated by ``delta_t`` (K) with its expansion blocked.

    ``axial``: x blocked, y and z free: sigma_xx = -E a dT. ``biaxial``: x and y blocked, z free:
    sigma_xx = sigma_yy = -E a dT / (1 - nu). ``triaxial``: all blocked: -E a dT / (1 - 2 nu) in every
    direction. ``free``: no stress, strain a dT. Values ``blocked_stress`` (the blocked normal stress), the
    components ``stress_xx``..., total strains ``strain_xx``... and ``von_mises``; field ``stress(x)`` gives
    (n, 6) for points (n, 3) in the order xx, yy, zz, xy, yz, zx.

    Source: isotropic Hooke's law with thermal strain, eps = ((1+nu) sigma - nu tr(sigma) I) / E + a dT I;
    Timoshenko & Goodier (1970) ch. 13 (the simplest cases of thermal stress); Boley & Weiner, Theory of
    Thermal Stresses (1960) ch. 1.
    Valid: linear elastic, uniform temperature change, temperature-independent properties, perfect restraint.
    """
    E = _pos("youngs_modulus", youngs_modulus)
    nu = _nu(poisson_ratio)
    alpha = _fin("expansion", expansion)
    dT = _fin("delta_t", delta_t)
    _choice("restraint", restraint, ("free", "axial", "biaxial", "triaxial"))
    free = alpha * dT
    if restraint == "free":
        sig, eps = (0.0, 0.0, 0.0), (free, free, free)
    elif restraint == "axial":
        s = -E * free
        sig, eps = (s, 0.0, 0.0), (0.0, (1.0 + nu) * free, (1.0 + nu) * free)
    elif restraint == "biaxial":
        s = -E * free / (1.0 - nu)
        sig, eps = (s, s, 0.0), (0.0, 0.0, free * (1.0 + nu) / (1.0 - nu))
    else:
        s = -E * free / (1.0 - 2.0 * nu)
        sig, eps = (s, s, s), (0.0, 0.0, 0.0)
    tensor = np.array([*sig, 0.0, 0.0, 0.0])

    def stress(x):
        n = _arr(x).reshape(-1, 3).shape[0]
        return np.broadcast_to(tensor, (n, 6)).copy()

    values = {
        "blocked_stress": sig[0],
        "stress_xx": sig[0], "stress_yy": sig[1], "stress_zz": sig[2],
        "strain_xx": eps[0], "strain_yy": eps[1], "strain_zz": eps[2],
        "free_strain": free,
        "von_mises": abs(sig[0] - sig[2]),  # (s,0,0) and (s,s,0) give |s|; (s,s,s) gives 0
    }
    cite = (
        f"isotropic Hooke's law with thermal strain; {_TH_TG} (the simplest cases of thermal stress); "
        "Boley & Weiner, Theory of Thermal Stresses (1960) ch. 1"
    )
    valid = "linear elastic, uniform temperature change, temperature-independent properties, perfect restraint"
    return Reference(
        name=f"restrained_thermal_stress_{restraint}", values=values, fields={"stress": stress},
        citation=cite, validity=valid,
        inputs={"youngs_modulus": E, "poisson_ratio": nu, "expansion": alpha, "delta_t": dT, "restraint": restraint},
    )


def bimetal_strip(
    thickness_1: float,
    thickness_2: float,
    modulus_1: float,
    modulus_2: float,
    expansion_1: float,
    expansion_2: float,
    delta_t: float,
    *,
    length: float | None = None,
    width_factor: Literal["beam", "plate"] = "beam",
    poisson_1: float | None = None,
    poisson_2: float | None = None,
) -> Reference:
    """Curvature and through-thickness stress of a free bimetal strip heated uniformly by ``delta_t`` (K).

    Layer 1 occupies 0 <= y < t1, layer 2 t1 <= y <= t1 + t2. Curvature kappa = d(strain)/dy (1/m) is
    positive when layer 2 expands more (it ends on the convex side). Timoshenko's closed form:
    kappa = 6 (a2 - a1) dT (1 + m)^2 / (h [3 (1 + m)^2 + (1 + m n)(m^2 + 1/(m n))]), m = t1/t2, n = E1/E2,
    h = t1 + t2. The stresses come from force and moment balance with a linear strain through the
    thickness (the same curvature, as a check). ``beam`` uses E (narrow strip); ``plate`` uses the biaxial
    modulus E / (1 - nu) for a wide, free plate bending equally in both directions (needs ``poisson_1`` and
    ``poisson_2``). Fields ``strain(y)`` and ``stress(y)`` (axial, Pa). With ``length``, ``tip_deflection``
    = -kappa L^2 / 2 is the small-deflection displacement along +y of the free end of a strip clamped at x = 0.

    Source: Timoshenko, S. (1925) "Analysis of bi-metal thermostats", J. Opt. Soc. Am. 11:233-255, eq. (4).
    Valid: linear elastic layers bonded perfectly, uniform temperature change, small deflection (kappa L << 1),
    stresses away from the free ends (the interface shear and peel stresses at the ends are not modelled).
    """
    t1, t2 = _pos("thickness_1", thickness_1), _pos("thickness_2", thickness_2)
    e1, e2 = _pos("modulus_1", modulus_1), _pos("modulus_2", modulus_2)
    a1, a2 = _fin("expansion_1", expansion_1), _fin("expansion_2", expansion_2)
    dT = _fin("delta_t", delta_t)
    _choice("width_factor", width_factor, ("beam", "plate"))
    if width_factor == "plate":
        if poisson_1 is None or poisson_2 is None:
            raise InputError("width_factor='plate' needs poisson_1 and poisson_2", code="missing_value")
        e1, e2 = e1 / (1.0 - _nu(poisson_1)), e2 / (1.0 - _nu(poisson_2))
    h = t1 + t2
    m, n = t1 / t2, e1 / e2
    kappa_closed = 6.0 * (a2 - a1) * dT * (1.0 + m) ** 2 / (
        h * (3.0 * (1.0 + m) ** 2 + (1.0 + m * n) * (m**2 + 1.0 / (m * n)))
    )
    # Balance: strain(y) = eps_i + kappa (y - t1); stress_j = E_j (strain - a_j dT); zero force and moment.
    mat = np.zeros((2, 2))
    rhs = np.zeros(2)
    for e, a, y0, y1 in ((e1, a1, 0.0, t1), (e2, a2, t1, h)):
        i0 = y1 - y0  # integral of 1
        i1 = (y1**2 - y0**2) / 2.0 - t1 * i0  # integral of (y - t1)
        iy = (y1**2 - y0**2) / 2.0  # integral of y
        i2 = (y1**3 - y0**3) / 3.0 - t1 * iy  # integral of y (y - t1)
        mat[0] += e * np.array([i0, i1])
        rhs[0] += e * a * dT * i0
        mat[1] += e * np.array([iy, i2])
        rhs[1] += e * a * dT * iy
    eps_i, kappa = (float(v) for v in np.linalg.solve(mat, rhs))

    def strain(y):
        return eps_i + kappa * (_arr(y) - t1)

    def stress(y):
        y = _arr(y)
        return np.where(y < t1, e1, e2) * (strain(y) - np.where(y < t1, a1, a2) * dT)

    s_bottom = float(e1 * (strain(0.0) - a1 * dT))
    s_int_1 = float(e1 * (eps_i - a1 * dT))
    s_int_2 = float(e2 * (eps_i - a2 * dT))
    s_top = float(e2 * (strain(h) - a2 * dT))
    values = {
        "curvature": kappa,
        "curvature_timoshenko": kappa_closed,
        "interface_strain": eps_i,
        "stress_bottom": s_bottom,
        "stress_interface_1": s_int_1,
        "stress_interface_2": s_int_2,
        "stress_top": s_top,
        "max_abs_stress": max(abs(s_bottom), abs(s_int_1), abs(s_int_2), abs(s_top)),
    }
    if kappa != 0.0:
        values["radius_of_curvature"] = 1.0 / kappa
    if length is not None:
        values["tip_deflection"] = -kappa * _pos("length", length) ** 2 / 2.0
    cite = 'Timoshenko, S. (1925) "Analysis of bi-metal thermostats", J. Opt. Soc. Am. 11:233-255, eq. (4)'
    valid = (
        "linear elastic layers bonded perfectly, uniform temperature change, small deflection (kappa L << 1), "
        "stresses away from the free ends (end shear and peel stresses not modelled)"
    )
    return Reference(
        name=f"bimetal_strip_{width_factor}", values=values, fields={"strain": strain, "stress": stress},
        citation=cite, validity=valid,
        inputs={"thickness_1": t1, "thickness_2": t2, "modulus_1": float(modulus_1), "modulus_2": float(modulus_2),
                "expansion_1": a1, "expansion_2": a2, "delta_t": dT, "width_factor": width_factor,
                "length": "none" if length is None else float(length)},
    )


#: Below this u = (r - a) / a the logarithmic moment G(u) is summed as a series (no cancellation).
_TH_LOG_MOMENT_SERIES_BELOW = 0.25
_TH_LOG_MOMENT_TERMS = 30


def _th_log_moment(u):
    """G(u) = [(1 + u)^2 ln(1 + u) - u - u^2 / 2] / (u (2 + u)), with G(0) = 0 and G = u/2 - u^2/12 + ...

    2 / (r^2 - a^2) times the integral from a to r of ln(rho / a) rho d(rho), for r = a (1 + u). The
    numerator is u^2 [1 + 2 sum_{k>=2} (-1)^k u^(k-1) / ((k - 1) k (k + 1))]; the closed form loses digits
    like 1/u for small u, so the series is used below ``_TH_LOG_MOMENT_SERIES_BELOW``.
    """
    u = np.asarray(u, dtype=np.float64)
    small = np.abs(u) < _TH_LOG_MOMENT_SERIES_BELOW
    us = np.where(small, u, 0.0)
    series = np.zeros_like(us)
    for k in range(_TH_LOG_MOMENT_TERMS + 1, 1, -1):  # Horner, highest power first
        series = us * (series + (2.0 if k % 2 == 0 else -2.0) / ((k - 1.0) * k * (k + 1.0)))
    out_small = us * (1.0 + series) / (2.0 + us)
    ub = np.where(small, 1.0, u)
    out_big = ((1.0 + ub) ** 2 * np.log1p(ub) - ub - 0.5 * ub * ub) / (ub * (2.0 + ub))
    return np.where(small, out_small, out_big)


def cylinder_thermal_stress(
    inner_radius: float,
    outer_radius: float,
    youngs_modulus: float,
    poisson_ratio: float,
    expansion: float,
    inner_temperature: float,
    outer_temperature: float,
    *,
    ends: Literal["plane_strain", "plane_stress", "free_ends"] = "free_ends",
    reference_temperature: float = 0.0,
) -> Reference:
    """Thermal stress in a hollow cylinder with steady radial conduction between two surface temperatures.

    T(r) = T_a + (T_b - T_a) ln(r/a) / ln(b/a) (K); the stress-free state is ``reference_temperature``.
    With I(r) = integral from a to r of (T - T_ref) rho d(rho) (closed form) and E' = E / (1 - nu)
    (plane strain, free ends) or E (plane stress):
    sigma_r = alpha E' / r^2 [ (r^2 - a^2) / (b^2 - a^2) I(b) - I(r) ],
    sigma_t = alpha E' / r^2 [ (r^2 + a^2) / (b^2 - a^2) I(b) + I(r) - (T - T_ref) r^2 ];
    sigma_z = nu (sigma_r + sigma_t) - E alpha (T - T_ref) (plane strain),
    alpha E' [2 I(b) / (b^2 - a^2) - (T - T_ref)] (free ends: zero axial force, uniform axial strain),
    0 (plane stress, thin disk). The uniform part of the temperature rise drops out of sigma_r, sigma_t and
    the free-end sigma_z, and the rest is evaluated with u = (r - a) / a, l = log1p(u) and
    G(u) = [(1 + u)^2 l - u - u^2 / 2] / (u (2 + u)) (a series for small u), so thin walls keep their digits:
    sigma_r = alpha E' c1 (r^2 - a^2) / (2 r^2) [G(u_b) - G(u)],
    sigma_t = alpha E' c1 / (2 r^2) [(r^2 + a^2) (G(u_b) - l) + (r^2 - a^2) (G(u) - l)],
    c1 = (T_b - T_a) / ln(b/a).
    Values include ``uniform_axial_strain`` (plane strain, free ends) and, for free ends,
    ``end_effect_decay_length`` (below). Fields
    ``temperature(r)``, ``radial_stress(r)``, ``hoop_stress(r)``,
    ``axial_stress(r)``, ``axial_strain(r)``, ``radial_displacement(r)`` (u = r eps_t from Hooke's law with
    thermal strain) and ``stress(x, y, z)`` (..., 6) Cartesian for the axis along z.

    Source: Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), ch. 13: thin circular disk and long
    circular cylinder (the general integral solution and its steady logarithmic case); Boley & Weiner,
    Theory of Thermal Stresses (1960) sec. 9.10. End-effect decay length: Timoshenko & Woinowsky-Krieger,
    Theory of Plates and Shells, 2nd ed. (1959), art. 114-115 (edge disturbance exp(-beta x),
    beta^4 = 3 (1 - nu^2) / (R t)^2).
    Valid: linear elastic, temperature-independent properties, axisymmetric steady conduction; plane stress
    is a thin disk. The free-end solution holds several end-effect decay lengths
    sqrt(R t) / (3 (1 - nu^2))^(1/4) from the ends (R the mean radius, t the wall thickness): that is about
    25 wall thicknesses for R/t = 1000 and of the order of the wall thickness only for a thick cylinder.
    """
    a = _pos("inner_radius", inner_radius)
    b = _pos("outer_radius", outer_radius)
    if b <= a:
        raise InputError("outer_radius must exceed inner_radius", code="bad_value")
    E = _pos("youngs_modulus", youngs_modulus)
    nu = _nu(poisson_ratio)
    alpha = _fin("expansion", expansion)
    t_a = _fin("inner_temperature", inner_temperature)
    t_b = _fin("outer_temperature", outer_temperature)
    t_ref = _fin("reference_temperature", reference_temperature)
    _choice("ends", ends, ("plane_strain", "plane_stress", "free_ends"))
    c0 = t_a - t_ref
    u_b = (b - a) / a
    c1 = (t_b - t_a) / math.log1p(u_b)
    e_eff = E if ends == "plane_stress" else E / (1.0 - nu)
    g_b = float(_th_log_moment(np.float64(u_b)))  # 2 I(b) / (b^2 - a^2) = c0 + c1 G(u_b)

    def _u(r):
        return (r - a) / a

    def temperature(r):
        return t_a + c1 * np.log1p(_u(_arr(r)))

    def _dt(r):
        return c0 + c1 * np.log1p(_u(r))

    def radial_stress(r):
        r = _arr(r)
        u = _u(r)
        return alpha * e_eff * c1 * (a * a * u * (2.0 + u)) / (2.0 * r * r) * (g_b - _th_log_moment(u))

    def hoop_stress(r):
        r = _arr(r)
        u = _u(r)
        log_r = np.log1p(u)
        return alpha * e_eff * c1 / (2.0 * r * r) * (
            (r * r + a * a) * (g_b - log_r) + (a * a * u * (2.0 + u)) * (_th_log_moment(u) - log_r)
        )

    def axial_stress(r):
        r = _arr(r)
        if ends == "plane_strain":
            return nu * (radial_stress(r) + hoop_stress(r)) - E * alpha * _dt(r)
        if ends == "free_ends":
            return alpha * e_eff * c1 * (g_b - np.log1p(_u(r)))
        return np.zeros_like(r)

    def axial_strain(r):
        r = _arr(r)
        if ends == "plane_strain":
            return np.zeros_like(r)
        return (axial_stress(r) - nu * (radial_stress(r) + hoop_stress(r))) / E + alpha * _dt(r)

    def radial_displacement(r):
        r = _arr(r)
        eps_t = (hoop_stress(r) - nu * (radial_stress(r) + axial_stress(r))) / E + alpha * _dt(r)
        return r * eps_t

    def stress(x, y, z=0.0):
        x, y, z = np.broadcast_arrays(_arr(x), _arr(y), _arr(z))
        r = np.hypot(x, y)
        c, s = x / r, y / r
        sr, st, sz = radial_stress(r), hoop_stress(r), axial_stress(r)
        out = np.zeros((*r.shape, 6))
        out[..., 0] = sr * c * c + st * s * s
        out[..., 1] = sr * s * s + st * c * c
        out[..., 2] = sz
        out[..., 3] = (sr - st) * s * c
        return out

    values = {
        "temperature_inner": t_a,
        "temperature_outer": t_b,
        "hoop_stress_inner": float(hoop_stress(a)),
        "hoop_stress_outer": float(hoop_stress(b)),
        "axial_stress_inner": float(axial_stress(a)),
        "axial_stress_outer": float(axial_stress(b)),
        "radial_displacement_inner": float(radial_displacement(a)),
        "radial_displacement_outer": float(radial_displacement(b)),
    }
    if ends != "plane_stress":  # a thin disk's axial strain varies with r: use the field
        values["uniform_axial_strain"] = float(axial_strain(a))
    cite = (
        f"{_TH_TG}: thin circular disk and long circular cylinder (general integral solution and the steady "
        "logarithmic case); Boley & Weiner, Theory of Thermal Stresses (1960) sec. 9.10"
    )
    valid = "linear elastic, temperature-independent properties, axisymmetric steady conduction"
    if ends == "free_ends":
        values["end_effect_decay_length"] = math.sqrt(0.5 * (a + b) * (b - a)) / (3.0 * (1.0 - nu * nu)) ** 0.25
        cite += (
            "; end-effect decay length: Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, 2nd ed. "
            "(1959), art. 114-115"
        )
        valid += (
            "; holds several end-effect decay lengths sqrt(R t) / (3 (1 - nu^2))^(1/4) from the free ends (R the "
            "mean radius, t the wall thickness; value end_effect_decay_length)"
        )
    elif ends == "plane_stress":
        valid += "; plane stress is a thin disk"
    else:
        valid += "; plane strain is a cylinder held at zero axial strain"
    return Reference(
        name=f"cylinder_thermal_stress_{ends}", values=values,
        fields={"temperature": temperature, "radial_stress": radial_stress, "hoop_stress": hoop_stress,
                "axial_stress": axial_stress, "axial_strain": axial_strain,
                "radial_displacement": radial_displacement, "stress": stress},
        citation=cite, validity=valid,
        inputs={"inner_radius": a, "outer_radius": b, "youngs_modulus": E, "poisson_ratio": nu, "expansion": alpha,
                "inner_temperature": t_a, "outer_temperature": t_b, "ends": ends, "reference_temperature": t_ref},
    )


# ---- THERMAL SECTION END ----


# =============================================================================== vibration, buckling, contact, dynamics
#: Frequencies below this fraction of a reference frequency count as rigid-body (zero) modes (suggested).
ZERO_MODE_RELATIVE_TOL = 1e-4
#: Kept for callers that import it. The Timoshenko frequency search no longer scans a grid: it counts the
#: frequencies below a trial value (Wittrick-Williams) and bisects on the count.
TIMOSHENKO_SCAN_POINTS_PER_MODE = 200
#: Safety factor on the explicit critical time step (suggested; the owner reviews it). It must be below 1:
#: the critical step itself is not stable (the highest mode grows linearly).
EXPLICIT_SAFETY = 0.9
#: Contact size over the smallest body radius above which Hertz theory is flagged (suggested; the owner
#: reviews it). Hertz treats each body as a half-space, which needs the contact small against each radius.
HERTZ_CONTACT_RATIO_LIMIT = 0.1
#: Critical step of a 3-node bar with row-sum lumped mass (1/6, 2/3, 1/6) in units of L/c: 2/omega_max,
#: omega_max^2 = 24 c^2 / L^2 (derived with SymPy; checked in tests/verify/test_analytic_dynamics.py).
QUADRATIC_STEP_FACTOR = 1.0 / math.sqrt(6.0)
#: HRZ lumped mass of a straight TET10 as fractions of the element mass: corner nodes, mid-edge nodes
#: (diagonal of the consistent mass, 1/70 and 8/105, scaled to sum to one; Hinton, Rock & Zienkiewicz 1976).
TET10_HRZ_MASS = (1.0 / 36.0, 4.0 / 27.0)

_DY_BAR_ENDS = ("fixed-free", "fixed-fixed", "free-free")
_DY_BEAM_ENDS = ("cantilever", "simply-supported", "free-free", "fixed-fixed", "fixed-pinned")
_DY_COLUMN_ENDS = ("pinned-pinned", "fixed-free", "fixed-pinned", "fixed-fixed")
#: Boundary conditions at (x = 0, x = L) of each beam case.
_DY_BEAM_BC = {
    "cantilever": ("clamped", "free"),
    "simply-supported": ("pinned", "pinned"),
    "free-free": ("free", "free"),
    "fixed-fixed": ("clamped", "clamped"),
    "fixed-pinned": ("clamped", "pinned"),
}
#: Basis of the states Y = (w/L, psi, M L/EI, V L^2/EI) that satisfy each end condition (columns).
_DY_BC_BASIS = {
    "clamped": np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),  # w = 0, psi = 0
    "pinned": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),  # w = 0, M = 0
    "free": np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),  # M = 0, V = 0
}

_DY_CITE_BAR = (
    "Rao, S. S., Mechanical Vibrations, 6th ed. (2017), ch. 8 (longitudinal vibration of a bar); "
    "Blevins, R. D., Formulas for Natural Frequency and Mode Shape (1979), ch. 8"
)
_DY_CITE_BEAM = (
    "Euler-Bernoulli: Blevins, R. D., Formulas for Natural Frequency and Mode Shape (1979), Table 8-1 "
    "(lambda_i = beta_i L and mode shapes); Timoshenko: Timoshenko, S. P. (1921) Phil. Mag. 41:744-746, and "
    "Han, S. M., Benaroya, H., Wei, T. (1999) 'Dynamics of transversely vibrating beams using four "
    "engineering theories', J. Sound Vib. 225:935-988 (frequency equations for each end condition)"
)
_DY_CITE_PLATE = (
    "Kirchhoff: Leissa, A. W., Vibration of Plates, NASA SP-160 (1969), sec. 4.1 (SSSS rectangle); "
    "Mindlin: Mindlin, R. D., Schacknow, A., Deresiewicz, H. (1956) 'Flexural vibrations of rectangular "
    "plates', J. Appl. Mech. 23:430-436 (hard simple support, closed-form frequency equation)"
)
_DY_CITE_EULER = (
    "Timoshenko, S. P., Gere, J. M., Theory of Elastic Stability, 2nd ed. (1961), arts. 2.1-2.4 "
    "(end conditions) and art. 2.17 (effect of shear, Engesser)"
)
_DY_CITE_PLATE_BUCKLING = "Timoshenko, S. P., Gere, J. M., Theory of Elastic Stability, 2nd ed. (1961), art. 9.2"
_DY_CITE_HERTZ = (
    "Johnson, K. L., Contact Mechanics (1985), sec. 4.2-4.3 (Hertz: a, p0, delta for spheres; b, p0 for "
    "cylinders), eq. 3.45 (stresses on the axis under Hertz pressure), eq. 3.41 (surface stresses)"
)
_DY_CITE_WAVES = (
    "Graff, K. F., Wave Motion in Elastic Solids (1975), ch. 2 (bar), ch. 5 (dilatational, shear, Rayleigh); "
    "Achenbach, J. D., Wave Propagation in Elastic Solids (1973), ch. 5"
)
_DY_CITE_EXPLICIT = (
    "Belytschko, T., Liu, W. K., Moran, B., Nonlinear Finite Elements for Continua and Structures (2000), "
    "sec. 6.3 (central-difference stability dt <= 2/omega_max; the largest element eigenvalue bounds "
    "omega_max, Irons & Treharne); 3-node bar factor derived here; HRZ lumping: Hinton, Rock & "
    "Zienkiewicz (1976) Earthquake Eng. Struct. Dyn. 4:245-249"
)


def _dy_count(name: str, value: int) -> int:
    n = int(value)
    if n != value or n < 1:
        raise InputError(f"{name} must be a positive integer, got {value}", code="bad_value")
    return n


def _dy_sech(x: float) -> float:
    """1/cosh(x) without overflow."""
    e = math.exp(-abs(x))
    return 2.0 * e / (1.0 + e * e)


def _dy_freq_values(omegas, prefix: str = "f", suffix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, w in enumerate(omegas, start=1):
        out[f"{prefix}{k}{suffix}"] = float(w) / (2.0 * math.pi)
        out[f"omega{k}{suffix}"] = float(w)
    return out


def bar_axial_frequencies(
    length: float,
    youngs_modulus: float,
    density: float,
    *,
    ends: Literal["fixed-free", "fixed-fixed", "free-free"] = "fixed-free",
    n_modes: int = 5,
) -> Reference:
    """Natural frequencies and mode shapes of a uniform bar in axial (longitudinal) vibration.

    Source: Rao, Mechanical Vibrations, 6th ed. (2017), ch. 8; Blevins (1979), ch. 8. c = sqrt(E/rho);
    fixed-free f_n = (2n-1) c / 4L; fixed-fixed and free-free f_n = n c / 2L (free-free also has one rigid
    mode at 0 Hz, counted in ``n_rigid`` and not in f1..).
    Valid: 1D bar theory, wavelength much longer than the cross-section (lateral inertia neglected).
    """
    L = _pos("length", length)
    E = _pos("youngs_modulus", youngs_modulus)
    rho = _pos("density", density)
    _choice("ends", ends, _DY_BAR_ENDS)
    n = _dy_count("n_modes", n_modes)
    c = math.sqrt(E / rho)

    def wavenumber(k):
        k = _arr(k)
        return (2.0 * k - 1.0) * math.pi / (2.0 * L) if ends == "fixed-free" else k * math.pi / L

    def frequency(k):
        """Frequency in Hz of mode k (k = 1, 2, ...)."""
        return c * wavenumber(k) / (2.0 * math.pi)

    def mode_shape(x, k=1):
        """Axial displacement shape of mode k (unnormalized, unit amplitude)."""
        arg = wavenumber(k) * _arr(x)
        return np.cos(arg) if ends == "free-free" else np.sin(arg)

    omegas = 2.0 * math.pi * frequency(np.arange(1, n + 1))
    values = {"wave_speed": c, "n_rigid": 1.0 if ends == "free-free" else 0.0, **_dy_freq_values(omegas)}
    validity = "1D bar theory: wavelength much longer than the cross-section; lateral (Poisson) inertia neglected"
    return Reference(
        name=f"bar_axial_frequencies({ends})", values=values,
        fields={"frequency": frequency, "mode_shape": mode_shape},
        citation=_DY_CITE_BAR, validity=validity,
        inputs={"length": L, "youngs_modulus": E, "density": rho, "ends": ends, "n_modes": n},
    )


def _dy_eb_roots(ends: str, n: int) -> np.ndarray:
    """beta_k L of the first n flexible Euler-Bernoulli modes, from the exact characteristic equations."""
    from scipy.optimize import brentq

    if ends == "simply-supported":
        return np.arange(1, n + 1) * math.pi
    roots = []
    for k in range(1, n + 1):
        if ends == "cantilever":  # cos x cosh x = -1
            g, lo, hi = (lambda x: math.cos(x) + _dy_sech(x)), (k - 1) * math.pi, k * math.pi
        elif ends in ("free-free", "fixed-fixed"):  # cos x cosh x = 1
            g, lo, hi = (lambda x: math.cos(x) - _dy_sech(x)), k * math.pi, (k + 1) * math.pi
        else:  # fixed-pinned: tan x = tanh x
            g, lo, hi = (lambda x: math.sin(x) - math.cos(x) * math.tanh(x)), k * math.pi, (k + 0.5) * math.pi
        roots.append(brentq(g, lo, hi, xtol=1e-15, rtol=8.9e-16, maxiter=200))
    return np.array(roots)


def _dy_eb_shape(ends: str, bl: float, xi: np.ndarray) -> np.ndarray:
    """Unnormalized Euler-Bernoulli mode shape at xi = x/L (0 <= xi <= 1), free of overflow and cancellation.

    The classical cosh(b) -+ cos(b) - sigma (sinh(b) -+ sin(b)), b = beta x, with sinh(beta L) and
    cosh(beta L) divided through by exp(beta L): the growing part is exp(beta (x - L)) times a bounded
    factor, so high modes (beta L above about 710, where cosh overflows) stay finite.
    """
    b = bl * xi
    if ends == "simply-supported":
        return np.sin(b)
    s, c, e = math.sin(bl), math.cos(bl), math.exp(-bl)
    sign = 1.0 if ends == "cantilever" else -1.0
    den = 1.0 - e * e + sign * 2.0 * e * s  # 2 exp(-beta L) (sinh(beta L) +- sin(beta L))
    sigma = (1.0 + e * e + sign * 2.0 * e * c) / den
    grow = sign * (s - c) - e  # (1 - sigma) den / (2 exp(-beta L))
    with np.errstate(under="ignore"):
        hyper = np.exp(b - bl) * grow / den + 0.5 * np.exp(-b) * (1.0 + sigma)
    if ends == "free-free":
        return hyper + np.cos(b) - sigma * np.sin(b)
    return hyper - np.cos(b) + sigma * np.sin(b)


def _dy_timoshenko_system(omega: float, L: float, EI: float, kGA: float, rhoA: float, rhoI: float) -> np.ndarray:
    """Matrix A of Y' = A Y in xi = x/L for the state Y = (w/L, psi, M L/EI, V L^2/EI) at frequency omega."""
    a = rhoA * omega**2 * L**4 / EI
    b = rhoI * omega**2 * L**2 / EI
    g = EI / (kGA * L**2)
    return np.array([[0.0, 1.0, 0.0, g], [0.0, 0.0, 1.0, 0.0], [0.0, -b, 0.0, -1.0], [-a, 0.0, 0.0, 0.0]])


def _dy_timoshenko_det(omega: float, L: float, EI: float, kGA: float, rhoA: float, rhoI: float, bc: tuple[str, str]) -> float:
    """Boundary determinant of the Timoshenko beam at omega; zero at a natural frequency.

    State Y = (w/L, psi, M L/EI, V L^2/EI) in xi = x/L with M = EI psi', V = kGA (w' - psi):
    w' = psi + V/kGA, M' = -V - rho I omega^2 psi, V' = -rho A omega^2 w. This form stays well conditioned
    as kGA grows (it tends to the Euler-Bernoulli system). The solution from each end is carried to
    mid-span by the matrix exponential and the 4x4 matching determinant is returned with unit-norm
    columns, so its sign changes mark the roots. The exponential is taken of the balanced system matrix
    (a diagonal similarity by powers of two, which rescales the state variables: the end conditions pick
    single state variables, so the sign and the zeros of the determinant are those of the unscaled one);
    without it a shear stiffness far below E I / L^2 costs the roots their digits.
    """
    from scipy.linalg import expm, matrix_balance

    balanced, _ = matrix_balance(_dy_timoshenko_system(omega, L, EI, kGA, rhoA, rhoI), permute=False)
    left = expm(0.5 * balanced) @ _DY_BC_BASIS[bc[0]]
    right = expm(-0.5 * balanced) @ _DY_BC_BASIS[bc[1]]
    m = np.hstack([left, right])
    m = m / np.linalg.norm(m, axis=0)
    return float(np.linalg.det(m))


def _dy_timoshenko_floor(L: float, EI: float, kGA: float, rhoA: float, rhoI: float) -> float:
    """A frequency (rad/s) below every flexible Timoshenko mode of the five end conditions.

    Dunkerley's bound for the cantilever and the simply supported beam: 1/omega_1^2 is at most the sum of
    the values for the translational mass on the bending flexibility (rho A L^4 / (1.8751^4 E I), the
    cantilever, the larger of the two), the translational mass on the shear flexibility
    (4 rho A L^2 / (pi^2 kGA)), and the rotary inertia on bending (4 rho I L^2 / (pi^2 E I)) and on shear
    (rho I / kGA, the thickness-shear mode). Clamping an end of the simply supported beam only raises its
    frequencies (Rayleigh), and the first flexible free-free mode is not below the first simply supported
    one (two supports removed, interlacing). Half of the bound is returned.
    """
    s = (
        rhoA * L**4 / (12.36 * EI)
        + 4.0 * rhoA * L**2 / (math.pi**2 * kGA)
        + 4.0 * rhoI * L**2 / (math.pi**2 * EI)
        + rhoI / kGA
    )
    return 0.5 / math.sqrt(s)


def _dy_timoshenko_count(omega: float, L: float, EI: float, kGA: float, rhoA: float, rhoI: float, bc: tuple[str, str]) -> int:
    """Number of natural frequencies of the Timoshenko beam below omega (Wittrick-Williams count).

    The beam is cut into equal pieces short enough that no piece clamped at both ends has a frequency
    below 2 omega (for w = psi = 0 at both ends of a piece of length l, Rayleigh's quotient with the
    Poincare inequality gives omega_cc^2 >= min(pi^2 kGA / (2 rho A l^2),
    pi^2 E I / (l^2 (2 rho A l^2 / pi^2 + rho I)))). The count is then the number of negative eigenvalues of
    the assembled exact dynamic stiffness matrix (Wittrick & Williams 1971), which is built from the
    transfer matrix of one piece in the state (w/L, psi, M L/EI, V L^2/EI). The matrix is scaled to a unit
    diagonal before its eigenvalues are taken (a congruence, which keeps the signs).
    """
    from scipy.linalg import expm, matrix_balance

    piece = min(
        math.pi * math.sqrt(kGA / (8.0 * rhoA)) / omega,
        math.pi * (EI / (16.0 * rhoA * omega**2)) ** 0.25,
        math.pi * math.sqrt(EI / (8.0 * rhoI)) / omega if rhoI > 0.0 else math.inf,
    )
    n_el = max(2, math.ceil(L / piece))
    balanced, scale = matrix_balance(_dy_timoshenko_system(omega, L, EI, kGA, rhoA, rhoI), permute=False)
    d = np.diag(scale)
    T = d[:, None] * expm(balanced / n_el) / d[None, :]
    t_dd, t_df, t_fd, t_ff = T[:2, :2], T[:2, 2:], T[2:, :2], T[2:, 2:]
    inv = np.linalg.inv(t_df)
    f0 = np.hstack([-inv @ t_dd, inv])  # (M, V) at the left end from (d0, d1), d = (w/L, psi)
    f1 = np.hstack([t_fd, np.zeros((2, 2))]) + t_ff @ f0
    ke = np.vstack([-f0[::-1], f1[::-1]])  # end loads (V, M) conjugate to (w/L, psi): -f at the left, +f at the right
    ke = 0.5 * (ke + ke.T)
    size = 2 * (n_el + 1)
    kg = np.zeros((size, size))
    for e in range(n_el):
        kg[2 * e:2 * e + 4, 2 * e:2 * e + 4] += ke
    drop = {"clamped": (0, 1), "pinned": (0,), "free": ()}
    fixed = [d for d in drop[bc[0]]] + [size - 2 + d for d in drop[bc[1]]]
    keep = np.setdiff1d(np.arange(size), fixed)
    kg = kg[np.ix_(keep, keep)]
    unit = np.sqrt(np.abs(np.diag(kg)))
    unit[unit == 0.0] = 1.0
    return int(np.count_nonzero(np.linalg.eigvalsh(kg / unit[:, None] / unit[None, :]) < 0.0))


def _dy_timoshenko_roots(ends: str, n: int, L: float, EI: float, kGA: float, rhoA: float, rhoI: float, upper: float) -> np.ndarray:
    """First n flexible Timoshenko natural frequencies (rad/s), with the mode count certified.

    The search starts at ``_dy_timoshenko_floor`` (below every flexible mode whatever the shear stiffness;
    ``upper``, an Euler-Bernoulli frequency, can be far above the modes of a shear-soft beam and is not
    used to place it). The number of frequencies below a trial value is counted by
    ``_dy_timoshenko_count``; the range is doubled until it holds n flexible modes, each mode is isolated
    by bisection on the count, and the root is polished on the boundary determinant. Coincident
    frequencies are returned as equal values, one per mode.
    """
    from scipy.optimize import brentq

    bc = _DY_BEAM_BC[ends]
    n_rigid = 2 if ends == "free-free" else 0

    def det(w):
        return _dy_timoshenko_det(w, L, EI, kGA, rhoA, rhoI, bc)

    counts: dict[float, int] = {}

    def below(w: float) -> int:
        if w not in counts:
            counts[w] = _dy_timoshenko_count(w, L, EI, kGA, rhoA, rhoI, bc) - n_rigid
        return counts[w]

    lo = _dy_timoshenko_floor(L, EI, kGA, rhoA, rhoI)
    top = lo
    for _ in range(200):
        if below(top) >= n:
            break
        top *= 2.0
    if below(lo) != 0 or below(top) < n:
        raise InputError(
            f"found only {below(top)} of {n} Timoshenko frequencies below {top:.6g} rad/s "
            f"({below(lo)} below the search floor {lo:.6g} rad/s)", code="root_search_failed",
            hint="ask for fewer modes, or check the shear stiffness and rotary inertia",
        )
    roots: list[float] = []
    for k in range(1, n + 1):
        w_lo = max([w for w, c in counts.items() if c < k])
        w_hi = min([w for w, c in counts.items() if c >= k])
        # isolate mode k: fewer than k modes below w_lo, exactly k below w_hi, or the bracket is down to rounding
        while (below(w_hi) > k or w_hi > 1.01 * w_lo) and w_hi - w_lo > 4e-16 * w_hi:
            mid = 0.5 * (w_lo + w_hi)
            if below(mid) >= k:
                w_hi = mid
            else:
                w_lo = mid
        root = 0.5 * (w_lo + w_hi)
        if below(w_lo) == k - 1 and below(w_hi) == k:
            d_lo, d_hi = det(w_lo), det(w_hi)
            if d_lo * d_hi < 0.0:
                root = brentq(det, w_lo, w_hi, xtol=1e-14 * w_hi, rtol=1e-14, maxiter=200)
            else:  # no clean sign change (a root at rounding distance from another): finish on the count
                while w_hi - w_lo > 4e-16 * w_hi:
                    mid = 0.5 * (w_lo + w_hi)
                    if below(mid) >= k:
                        w_hi = mid
                    else:
                        w_lo = mid
                root = 0.5 * (w_lo + w_hi)
        roots.append(float(root))
    return np.array(roots)


def beam_frequencies(
    length: float,
    youngs_modulus: float,
    second_moment: float,
    area: float,
    density: float,
    *,
    ends: Literal["cantilever", "simply-supported", "free-free", "fixed-fixed", "fixed-pinned"] = "cantilever",
    n_modes: int = 5,
    shear_stiffness: float | None = None,
    rotary_inertia: float | None = None,
) -> Reference:
    """Bending natural frequencies of a uniform beam: Euler-Bernoulli, or Timoshenko when kappa G A is given.

    Source: Blevins (1979) Table 8-1 for beta_n L (roots of cos x cosh x = -1 cantilever; sin x = 0 simply
    supported; cos x cosh x = 1 free-free and fixed-fixed; tan x = tanh x fixed-pinned) with
    omega_n = (beta_n L)^2 sqrt(E I / (rho A L^4)); Timoshenko (1921) and Han, Benaroya & Wei (1999) for the
    shear-deformable beam, solved here for every end condition from kGA (w'' - psi') + rho A omega^2 w = 0
    and E I psi'' + kGA (w' - psi) + rho I omega^2 psi = 0 (``shear_stiffness`` = kappa G A in N,
    ``rotary_inertia`` = rho I in kg m, default density * second_moment). f1.. are all the natural
    frequencies of those equations in ascending order, found by a certified count (Wittrick & Williams
    1971, Q. J. Mech. Appl. Math. 24:263-284): above ``cutoff_omega`` = sqrt(kGA / rho I) they include the
    thickness-shear mode and the second spectrum (flagged in the notes).
    Valid: slender (E-B) or moderately thick (Timoshenko) prismatic beam, small amplitude, bending in one
    plane; free-free has 2 rigid modes (``n_rigid``) not counted in f1..; the clamped end is the beam-theory
    one (no cross-section warping restraint), so 3D solids differ slightly at the support.
    """
    L = _pos("length", length)
    E = _pos("youngs_modulus", youngs_modulus)
    second = _pos("second_moment", second_moment)
    A = _pos("area", area)
    rho = _pos("density", density)
    _choice("ends", ends, _DY_BEAM_ENDS)
    n = _dy_count("n_modes", n_modes)
    EI, rhoA = E * second, rho * A
    bl = _dy_eb_roots(ends, n)
    omega_eb = bl**2 * math.sqrt(EI / (rhoA * L**4))

    def mode_shape(x, k=1):
        """Euler-Bernoulli mode shape of mode k (k <= n_modes), unnormalized classical form."""
        k = int(k)
        if not 1 <= k <= n:
            raise InputError(f"mode {k} is outside 1..{n}", code="bad_value")
        return _dy_eb_shape(ends, float(bl[k - 1]), _arr(x) / L)

    values: dict[str, float] = {"n_rigid": 2.0 if ends == "free-free" else 0.0}
    for k, root in enumerate(bl, start=1):
        values[f"beta_L{k}"] = float(root)
    notes: tuple[str, ...] = ()
    if shear_stiffness is None:
        if rotary_inertia is not None:
            raise InputError("rotary_inertia needs shear_stiffness (a Timoshenko beam)", code="bad_option")
        values.update(_dy_freq_values(omega_eb))
        theory = "euler-bernoulli"
    else:
        kGA = _pos("shear_stiffness", shear_stiffness)
        rhoI = rho * second if rotary_inertia is None else float(rotary_inertia)
        if not math.isfinite(rhoI) or rhoI < 0:
            raise InputError("rotary_inertia must be zero or positive", code="bad_value")
        omega_t = _dy_timoshenko_roots(ends, n, L, EI, kGA, rhoA, rhoI, upper=1.02 * float(omega_eb[-1]))
        values.update(_dy_freq_values(omega_t))
        values.update(_dy_freq_values(omega_eb, suffix="_eb"))
        values["cutoff_omega"] = math.sqrt(kGA / rhoI) if rhoI > 0 else math.inf
        theory = "timoshenko"
        notes = ("mode shapes are the Euler-Bernoulli ones; f{k} are Timoshenko, f{k}_eb Euler-Bernoulli",)
        at_cutoff = int(np.count_nonzero(omega_t >= values["cutoff_omega"] * (1.0 - 1e-9)))
        if at_cutoff:
            notes += (
                f"{at_cutoff} of the {n} frequencies are at or above cutoff_omega = sqrt(kGA / rho I): those are "
                "thickness-shear and second-spectrum modes of the Timoshenko equations (every root is listed in "
                "ascending order), where beam theory is not a reliable model of a solid",
            )
    validity = (
        "prismatic beam, small amplitude, bending in one plane; Euler-Bernoulli needs L/depth >~ 10 "
        "(error grows with (depth/wavelength)^2), Timoshenko holds for moderately thick beams below the "
        "second-spectrum cutoff; beam-theory clamping (no warping restraint)"
    )
    return Reference(
        name=f"beam_frequencies({ends}, {theory})", values=values, fields={"mode_shape": mode_shape},
        citation=_DY_CITE_BEAM, validity=validity,
        inputs={"length": L, "youngs_modulus": E, "second_moment": second, "area": A, "density": rho,
                "ends": ends, "n_modes": n, "shear_stiffness": shear_stiffness, "rotary_inertia": rotary_inertia},
        notes=notes,
    )


def _dy_mindlin_omega(k2: np.ndarray, D: float, kGh: float, rho: float, h: float) -> np.ndarray:
    """Lower root of (D k^2 + kGh - J w^2)(kGh k^2 - rho h w^2) - (kGh)^2 k^2 = 0, J = rho h^3/12."""
    J = rho * h**3 / 12.0
    qa = rho * h * J
    qb = kGh * k2 * J + rho * h * D * k2 + rho * h * kGh
    qc = kGh * D * k2**2
    w2 = 2.0 * qc / (qb + np.sqrt(qb**2 - 4.0 * qa * qc))  # stable form of the smaller root
    return np.sqrt(w2)


def plate_frequencies_ss(
    length_a: float,
    length_b: float,
    thickness: float,
    youngs_modulus: float,
    poisson_ratio: float,
    density: float,
    *,
    n_modes: int = 6,
    shear_coefficient: float | None = None,
) -> Reference:
    """Natural frequencies of a simply supported rectangular plate: Kirchhoff, and Mindlin when kappa is given.

    Source: Leissa, NASA SP-160 (1969) sec. 4.1: omega_mn = pi^2 ((m/a)^2 + (n/b)^2) sqrt(D / (rho h)),
    D = E h^3 / (12 (1 - nu^2)); Mindlin, Schacknow & Deresiewicz (1956): for hard simple support the
    flexural modes satisfy (D k^2 + kappa G h - rho h^3/12 w^2)(kappa G h k^2 - rho h w^2) = (kappa G h k)^2,
    k^2 = (m pi/a)^2 + (n pi/b)^2 (Mindlin's own kappa is pi^2/12; 5/6 is also common).
    Valid: Kirchhoff for thin plates; it over-predicts thick plates, by about 3.6% for the square
    fundamental at h/a = 0.1, nu = 0.3 (Mindlin 19.06 vs 2 pi^2 = 19.74 in omega a^2 sqrt(rho h / D)), and
    the error grows with (h / half-wavelength)^2. Small amplitude; in-plane modes are not included.
    Fields ``frequency(m, n)`` (Hz, the theory of f1, f2, ...: Mindlin when ``shear_coefficient`` is given),
    ``frequency_kirchhoff(m, n)`` (Hz, thin-plate value, the theory of f1_kirchhoff, ...) and
    ``mode_shape(x, y, m, n)``.
    """
    a = _pos("length_a", length_a)
    b = _pos("length_b", length_b)
    h = _pos("thickness", thickness)
    E = _pos("youngs_modulus", youngs_modulus)
    nu = _nu(poisson_ratio)
    rho = _pos("density", density)
    n = _dy_count("n_modes", n_modes)
    D = E * h**3 / (12.0 * (1.0 - nu**2))
    pairs = [(m, q) for m in range(1, n + 1) for q in range(1, n + 1)]
    k2_all = np.array([(m * math.pi / a) ** 2 + (q * math.pi / b) ** 2 for m, q in pairs])
    order = np.lexsort((np.array([q for _, q in pairs]), np.array([m for m, _ in pairs]), k2_all))[:n]
    k2 = k2_all[order]
    omega_k = k2 * math.sqrt(D / (rho * h))
    values: dict[str, float] = {"flexural_rigidity": D}
    for i, idx in enumerate(order, start=1):
        values[f"m{i}"], values[f"n{i}"] = float(pairs[idx][0]), float(pairs[idx][1])

    def _k2(m, q):
        return (_arr(m) * math.pi / a) ** 2 + (_arr(q) * math.pi / b) ** 2

    def frequency_kirchhoff(m, q):
        """Kirchhoff (thin-plate) frequency in Hz of mode (m, n)."""
        return _k2(m, q) * math.sqrt(D / (rho * h)) / (2.0 * math.pi)

    def frequency(m, q):
        """Frequency in Hz of mode (m, n) in the theory of f1, f2, ...: Mindlin when kappa is given, else Kirchhoff."""
        if shear_coefficient is None:
            return frequency_kirchhoff(m, q)
        return _dy_mindlin_omega(_k2(m, q), D, kGh, rho, h) / (2.0 * math.pi)

    def mode_shape(x, y, m=1, q=1):
        """Mode (m, n) deflection shape sin(m pi x / a) sin(n pi y / b)."""
        return np.sin(m * math.pi * _arr(x) / a) * np.sin(q * math.pi * _arr(y) / b)

    if shear_coefficient is None:
        values.update(_dy_freq_values(omega_k))
        theory = "kirchhoff"
    else:
        kappa = _pos("shear_coefficient", shear_coefficient)
        kGh = kappa * E / (2.0 * (1.0 + nu)) * h
        omega_m = _dy_mindlin_omega(k2, D, kGh, rho, h)
        values.update(_dy_freq_values(omega_m))
        values.update(_dy_freq_values(omega_k, suffix="_kirchhoff"))
        values["kirchhoff_over_mindlin"] = float(omega_k[0] / omega_m[0])
        theory = "mindlin"
    validity = (
        "simply supported on all four edges (hard support for Mindlin), small amplitude, flexural modes only; "
        "Kirchhoff needs h much smaller than the half-wavelength (about 3.6% high for a square plate at "
        "h/a = 0.1); Mindlin is close to 3D elasticity to h/a ~ 0.2"
    )
    return Reference(
        name=f"plate_frequencies_ss({theory})", values=values,
        fields={"frequency": frequency, "frequency_kirchhoff": frequency_kirchhoff, "mode_shape": mode_shape},
        citation=_DY_CITE_PLATE, validity=validity,
        inputs={"length_a": a, "length_b": b, "thickness": h, "youngs_modulus": E, "poisson_ratio": nu,
                "density": rho, "n_modes": n, "shear_coefficient": shear_coefficient},
    )


def rigid_body_mode_count(n_bodies: int = 1, dimension: int = 3) -> Reference:
    """Number of zero-frequency (rigid-body) modes of unsupported bodies: 6 per 3D body, 3 per 2D body.

    Source: rigid-body kinematics (3 translations + 3 rotations in 3D; 2 + 1 in the plane); every
    unconstrained, unconnected body adds its own set.
    Valid: bodies with no supports and no connections between them; a mechanism adds more zero modes.
    """
    nb = _dy_count("n_bodies", n_bodies)
    if dimension not in (2, 3):
        raise InputError("dimension must be 2 or 3", code="bad_value")
    trans, rot = (3, 3) if dimension == 3 else (2, 1)
    return Reference(
        name=f"rigid_body_mode_count({dimension}D)",
        values={"n_rigid": float(nb * (trans + rot)), "translations": float(nb * trans), "rotations": float(nb * rot)},
        fields={}, citation="rigid-body kinematics (6 degrees of freedom of a free rigid body in 3D)",
        validity="unsupported, unconnected bodies; mechanisms add further zero modes",
        inputs={"n_bodies": nb, "dimension": dimension},
    )


def count_zero_modes(frequencies, reference_frequency: float, *, relative_tolerance: float = ZERO_MODE_RELATIVE_TOL) -> int:
    """Count frequencies whose magnitude is below ``relative_tolerance`` times ``reference_frequency``."""
    ref = _pos("reference_frequency", reference_frequency)
    tol = _pos("relative_tolerance", relative_tolerance)
    f = np.abs(np.asarray(frequencies)).ravel()  # magnitude first: complex eigenvalues keep their imaginary part
    return int(np.count_nonzero(f < tol * ref))


def _dy_fixed_pinned_root(shear_flexibility: float = 0.0) -> float:
    """Root t in (pi, 3 pi/2) of tan t = t / (1 + gamma t^2), gamma = E I / (kappa G A L^2).

    gamma = 0 is the fixed-pinned Euler column, tan x = x (about 4.4934). With shear (Engesser's column:
    M = E I psi', V = kappa G A (w' - psi), axial load on the deflected axis) the general solution is
    w = A + B x + C cos(k x) + D sin(k x) with k^2 = P / (E I (1 - P / kGA)), and w(0) = psi(0) = 0,
    w(L) = M(L) = 0 give tan(k L) = (1 - P / kGA) k L; t = k L and P = (E I t^2 / L^2) / (1 + gamma t^2).
    The left side rises faster than the right on the interval, so the root is the only one there.
    """
    from scipy.optimize import brentq

    gamma = float(shear_flexibility)
    return float(brentq(lambda x: math.sin(x) * (1.0 + gamma * x * x) - x * math.cos(x), math.pi, 1.5 * math.pi,
                        xtol=1e-15, rtol=8.9e-16))


def euler_column(
    length: float,
    youngs_modulus: float,
    second_moment: float,
    *,
    ends: Literal["pinned-pinned", "fixed-free", "fixed-pinned", "fixed-fixed"] = "pinned-pinned",
    area: float | None = None,
    yield_strength: float | None = None,
    shear_stiffness: float | None = None,
    poisson_ratio: float | None = None,
    section: Literal["rectangle", "circle", "thin_tube"] | None = None,
) -> Reference:
    """Euler critical load of a straight column, P = pi^2 E I / (K L)^2, for four end conditions.

    Source: Timoshenko & Gere, Theory of Elastic Stability, 2nd ed. (1961), arts. 2.1-2.4: K = 1
    (pinned-pinned), 2 (fixed-free), 0.6992 (fixed-pinned, from tan(kL) = kL, kL = 4.4934), 0.5
    (fixed-fixed); art. 2.17 (Engesser) for shear: P_s = P / (1 + P / (kappa G A)), reported as
    ``critical_load_shear_corrected`` when ``shear_stiffness`` (kappa G A, N) is given, or computed from
    ``area``, ``poisson_ratio`` and ``section`` with Cowper's kappa (``shear_correction_factor``).
    That formula is exact for pinned-pinned, fixed-free and fixed-fixed, whose buckled shape is a single
    sinusoid. The fixed-pinned column carries an end shear force, and its Engesser load is the root of
    its own equation tan(k L) = (1 - P / kGA) k L, k^2 = P / (E I (1 - P / kGA)) (same theory, derived
    from the boundary conditions and checked against a Ritz solution); P / (1 + P / kGA) with the Euler
    load would be 4.8 % high at kGA = P_Euler and 0.1 % high at kGA = 100 P_Euler.
    Valid: initially straight, centrally loaded, linear elastic column; the elastic critical stress P/A must
    stay below the yield (proportional) limit (flag ``elastic`` when area and yield_strength are given).
    A 3D solid column buckles below raw Euler: the buckling builder measured about 0.8% below for a
    pinned-pinned solid (about 0.62% from shear, about 0.21% from the continuum sigma_xx (du_x/dx)^2 term
    that beam theory drops); compare a 3D model with the shear-corrected value and expect the rest.
    """
    L = _pos("length", length)
    E = _pos("youngs_modulus", youngs_modulus)
    second = _pos("second_moment", second_moment)
    _choice("ends", ends, _DY_COLUMN_ENDS)
    x_fp = _dy_fixed_pinned_root()
    K = {"pinned-pinned": 1.0, "fixed-free": 2.0, "fixed-pinned": math.pi / x_fp, "fixed-fixed": 0.5}[ends]
    P = math.pi**2 * E * second / (K * L) ** 2
    values: dict[str, float] = {"critical_load": P, "effective_length_factor": K, "effective_length": K * L}
    if area is not None:
        Ar = _pos("area", area)
        values["critical_stress"] = P / Ar
        values["slenderness"] = K * L / math.sqrt(second / Ar)
        if yield_strength is not None:
            values["elastic"] = 1.0 if P / Ar < _pos("yield_strength", yield_strength) else 0.0
    kGA = None
    if shear_stiffness is not None:
        kGA = _pos("shear_stiffness", shear_stiffness)
    elif area is not None and poisson_ratio is not None and section is not None:
        nu = _nu(poisson_ratio)
        kGA = shear_correction_factor(section, nu) * E / (2.0 * (1.0 + nu)) * _pos("area", area)
    if kGA is not None:
        values["shear_stiffness"] = kGA
        if ends == "fixed-pinned":
            gamma = E * second / (kGA * L**2)
            t = _dy_fixed_pinned_root(gamma)
            values["critical_load_shear_corrected"] = (E * second * t**2 / L**2) / (1.0 + gamma * t**2)
        else:
            values["critical_load_shear_corrected"] = P / (1.0 + P / kGA)

    def mode_shape(x):
        """Buckled shape, unit-order amplitude; x from the first-named (fixed or pinned) end."""
        xi = _arr(x) / L
        if ends == "pinned-pinned":
            return np.sin(math.pi * xi)
        if ends == "fixed-free":
            return 1.0 - np.cos(0.5 * math.pi * xi)
        if ends == "fixed-fixed":
            return 0.5 * (1.0 - np.cos(2.0 * math.pi * xi))
        return (x_fp * (1.0 - np.cos(x_fp * xi)) - x_fp * xi + np.sin(x_fp * xi)) / x_fp

    validity = (
        "straight, centrally loaded, linear elastic column, small deflection; critical stress below the "
        "proportional limit; Engesser's shear correction for short or built-up columns (P / (1 + P / kGA), "
        "exact for three of the end conditions; the fixed-pinned column solves tan(kL) = (1 - P/kGA) kL); "
        "a 3D solid column "
        "lands below raw Euler (measured about 0.8% for a pinned-pinned solid: about 0.62% shear, about "
        "0.21% from the continuum sigma_xx (du_x/dx)^2 term)"
    )
    return Reference(
        name=f"euler_column({ends})", values=values, fields={"mode_shape": mode_shape},
        citation=_DY_CITE_EULER, validity=validity,
        inputs={"length": L, "youngs_modulus": E, "second_moment": second, "ends": ends, "area": area,
                "yield_strength": yield_strength, "shear_stiffness": shear_stiffness,
                "poisson_ratio": poisson_ratio, "section": section},
        notes=(
            "critical_load is raw Euler; critical_load_shear_corrected applies Engesser's shear correction",
            "3D solid columns measured about 0.8% below raw Euler (pinned-pinned): about 0.62% shear, "
            "about 0.21% from the continuum sigma_xx (du_x/dx)^2 geometric-stiffness term",
        ),
    )


def plate_buckling_k(aspect_ratio: float, m: int | None = None) -> float:
    """Buckling coefficient k = (m b/a + a/(m b))^2 of a simply supported plate; least over m if m is None."""
    r = _pos("aspect_ratio", aspect_ratio)
    if m is not None:
        mm = _dy_count("m", m)
        return (mm / r + r / mm) ** 2
    return _dy_plate_k_min(r)[0]


def _dy_plate_k_min(r: float) -> tuple[float, int]:
    """(k, m) minimizing k over the number of half-waves m along the loaded length; ties go to the smaller m."""
    base = max(1, math.floor(r))
    best = min(((m / r + r / m) ** 2, m) for m in range(max(1, base - 1), base + 3))
    return float(best[0]), int(best[1])


def plate_buckling_ss(
    length_a: float, width_b: float, thickness: float, youngs_modulus: float, poisson_ratio: float
) -> Reference:
    """Critical uniaxial compression of a simply supported rectangular plate loaded on its b edges.

    Source: Timoshenko & Gere, Theory of Elastic Stability, 2nd ed. (1961), art. 9.2:
    N_cr = k pi^2 D / b^2, k = (m b/a + a/(m b))^2 least over the integer number m of half-waves along a,
    D = E h^3 / (12 (1 - nu^2)); k = 4 when a/b is an integer and m changes at a/b = sqrt(m (m+1)).
    Valid: thin (Kirchhoff) plate, all four edges simply supported, uniform compression N_x along the length
    a, elastic; sigma_cr below the proportional limit.
    """
    a = _pos("length_a", length_a)
    b = _pos("width_b", width_b)
    h = _pos("thickness", thickness)
    E = _pos("youngs_modulus", youngs_modulus)
    nu = _nu(poisson_ratio)
    D = E * h**3 / (12.0 * (1.0 - nu**2))
    k, m = _dy_plate_k_min(a / b)
    N = k * math.pi**2 * D / b**2

    def k_of(aspect):
        """Least buckling coefficient at aspect ratio a/b (array-friendly)."""
        return np.vectorize(lambda r: _dy_plate_k_min(float(r))[0])(_arr(aspect))

    def mode_shape(x, y):
        """Buckled shape sin(m pi x / a) sin(pi y / b)."""
        return np.sin(m * math.pi * _arr(x) / a) * np.sin(math.pi * _arr(y) / b)

    return Reference(
        name="plate_buckling_ss",
        values={"k": k, "m": float(m), "flexural_rigidity": D, "critical_load_per_length": N, "critical_stress": N / h},
        fields={"k_of_aspect": k_of, "mode_shape": mode_shape}, citation=_DY_CITE_PLATE_BUCKLING,
        validity="thin plate, simply supported on all edges, uniform uniaxial compression along a, elastic",
        inputs={"length_a": a, "width_b": b, "thickness": h, "youngs_modulus": E, "poisson_ratio": nu},
    )


def _dy_effective_modulus(E1: float, nu1: float, E2: float | None, nu2: float | None) -> float:
    """Contact modulus E* from 1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2; E2 = inf is rigid, None = body 1."""
    E1 = _pos("modulus_1", E1)
    nu1 = _nu(nu1)
    if E2 is None:
        E2 = E1
    if math.isinf(float(E2)) and float(E2) > 0:
        return E1 / (1.0 - nu1**2)
    E2 = _pos("modulus_2", E2)
    nu2 = _nu(nu1 if nu2 is None else nu2)
    return 1.0 / ((1.0 - nu1**2) / E1 + (1.0 - nu2**2) / E2)


def _dy_effective_radius(R1: float, R2: float) -> float:
    R1 = _pos("radius_1", R1)
    R2 = float(R2)
    if math.isinf(R2):
        return R1
    if R2 == 0 or not math.isfinite(R2):
        raise InputError("radius_2 must be nonzero (negative for a concave seat, inf for a flat)", code="bad_value")
    inv = 1.0 / R1 + 1.0 / R2
    if inv <= 0:
        raise InputError("the curvatures do not make a convex contact (1/R1 + 1/R2 must be positive)", code="bad_value")
    return 1.0 / inv


def _dy_contact_ratio(size: float, radius_1: float, radius_2: float, what: str) -> tuple[float, list[str]]:
    """Contact size over the smallest finite body radius, and a note when Hertz's half-space model is in doubt."""
    radii = [float(radius_1)] + ([abs(float(radius_2))] if math.isfinite(float(radius_2)) else [])
    ratio = size / min(radii)
    notes = []
    if ratio > HERTZ_CONTACT_RATIO_LIMIT:
        notes.append(
            f"the {what} is {ratio:.3g} of the smallest body radius (limit {HERTZ_CONTACT_RATIO_LIMIT}): the bodies "
            "are not half-space-like at this load (large load, or a nearly conforming seat whose effective "
            "radius is much larger than the bodies), so Hertz theory is in doubt"
        )
    return ratio, notes


def _dy_peak(fn: Callable[[np.ndarray], np.ndarray], upper: float) -> tuple[float, float]:
    """Location and value of the largest fn on [0, upper]: a 3001-point scan, then a bounded refinement.

    The scan picks the right hump of a function with several (the largest principal shear switches
    between stress pairs); the end point 0 is kept when nothing inside beats it.
    """
    from scipy.optimize import minimize_scalar

    grid = np.linspace(0.0, upper, 3001)
    vals = np.asarray(fn(grid), dtype=np.float64)
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    opt = minimize_scalar(lambda z: -float(fn(np.float64(z))), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-10 * upper})
    best = (float(opt.x), float(fn(np.float64(opt.x))))
    for z in (lo, hi, grid[i]):
        if float(fn(np.float64(z))) > best[1]:
            best = (float(z), float(fn(np.float64(z))))
    return best


def hertz_sphere(
    force: float,
    radius_1: float,
    modulus_1: float,
    poisson_1: float,
    *,
    radius_2: float = math.inf,
    modulus_2: float | None = None,
    poisson_2: float | None = None,
) -> Reference:
    """Hertz contact of a sphere on a flat or on another sphere: contact radius, peak pressure, approach.

    Source: Johnson, Contact Mechanics (1985), sec. 4.2-4.3: a = (3 F R / 4 E*)^(1/3),
    p0 = 3 F / (2 pi a^2) = 1.5 p_mean, delta = a^2 / R, p(r) = p0 sqrt(1 - r^2/a^2); eq. 3.45 for the
    stresses on the axis (sigma_z = -p0 / (1 + z^2/a^2), sigma_r = p0 [-(1+nu)(1 - (z/a) atan(a/z))
    + 1 / (2 (1 + z^2/a^2))]); eq. 3.41 for the surface stresses. 1/E* = (1-nu1^2)/E1 + (1-nu2^2)/E2,
    1/R = 1/R1 + 1/R2 (radius_2 = inf: flat; negative: concave seat). modulus_2 = None means the same
    material as body 1; modulus_2 = inf means a rigid body 2. Stress fields are in body 1.
    ``max_shear`` is the largest principal shear stress in body 1: the larger of the subsurface maximum
    on the axis (``max_shear_axis`` at depth ``max_shear_axis_depth``; 0.31 p0 at 0.48 a for nu = 0.3) and
    the pure shear (1 - 2 nu) p0 / 3 on the surface at the contact edge r = a, which governs for
    nu below about -0.13 (auxetic materials). ``max_shear_depth`` and ``max_shear_radius`` locate it
    (checked against Huber's full stress field, Johnson eq. 3.43, for nu from -0.95 to 0.49).
    ``contact_to_radius`` is a over the smallest body radius.
    Valid: frictionless, linear elastic, bodies modeled as half-spaces: the contact radius must be small
    against each body's own radius (flagged above HERTZ_CONTACT_RATIO_LIMIT), not only against the
    effective radius R, which is large for a ball in a nearly conforming seat.
    """
    F = _pos("force", force)
    Es = _dy_effective_modulus(modulus_1, poisson_1, modulus_2, poisson_2)
    R = _dy_effective_radius(radius_1, radius_2)
    nu = _nu(poisson_1)
    a = (3.0 * F * R / (4.0 * Es)) ** (1.0 / 3.0)
    p0 = 3.0 * F / (2.0 * math.pi * a**2)

    def pressure(r):
        r = np.abs(_arr(r))
        return p0 * np.sqrt(np.clip(1.0 - (r / a) ** 2, 0.0, None))

    def axis_stress_z(z):
        return -p0 / (1.0 + (_arr(z) / a) ** 2)

    def axis_stress_r(z):
        z = np.abs(_arr(z))
        return p0 * (-(1.0 + nu) * (1.0 - (z / a) * np.arctan2(a, z)) + 0.5 / (1.0 + (z / a) ** 2))

    def axis_shear(z):
        """Maximum shear stress (sigma_r - sigma_z)/2 on the axis."""
        return 0.5 * np.abs(axis_stress_r(z) - axis_stress_z(z))

    def _surface_terms(r):
        rr = np.abs(_arr(r)) / a
        safe = np.where(rr < 1e-4, 1.0, rr)
        s = np.clip(1.0 - safe**2, 0.0, None)
        t = np.where(rr < 1e-4, 1.5 - 0.375 * rr**2, (1.0 - s**1.5) / safe**2)  # (a/r)^2 (1 - (1 - r^2/a^2)^1.5)
        return t, np.sqrt(np.clip(1.0 - rr**2, 0.0, None))

    def surface_radial_stress(r):
        t, root = _surface_terms(r)
        return p0 * ((1.0 - 2.0 * nu) / 3.0 * t - root)

    def surface_hoop_stress(r):
        t, root = _surface_terms(r)
        return p0 * (-(1.0 - 2.0 * nu) / 3.0 * t - 2.0 * nu * root)

    z_axis, tau_axis = _dy_peak(axis_shear, 3.0 * a)
    tau_edge = (1.0 - 2.0 * nu) * p0 / 3.0  # surface at r = a: sigma_r = -sigma_t, sigma_z = 0 (pure shear)
    on_axis = tau_axis >= tau_edge
    ratio, notes = _dy_contact_ratio(a, radius_1, radius_2, "contact radius")
    values = {
        "contact_radius": a, "peak_pressure": p0, "mean_pressure": F / (math.pi * a**2), "approach": a**2 / R,
        "effective_modulus": Es, "effective_radius": R,
        "max_shear": tau_axis if on_axis else tau_edge,
        "max_shear_depth": z_axis if on_axis else 0.0,
        "max_shear_radius": 0.0 if on_axis else a,
        "max_shear_axis": tau_axis, "max_shear_axis_depth": z_axis,
        "max_tensile_surface_stress": (1.0 - 2.0 * nu) * p0 / 3.0,
        "contact_to_radius": ratio,
    }
    return Reference(
        name="hertz_sphere", values=values,
        fields={"pressure": pressure, "axis_stress_z": axis_stress_z, "axis_stress_r": axis_stress_r,
                "axis_shear": axis_shear, "surface_radial_stress": surface_radial_stress,
                "surface_hoop_stress": surface_hoop_stress},
        citation=_DY_CITE_HERTZ,
        validity=(
            "frictionless, linear elastic, small strain, smooth non-conforming surfaces as half-spaces: contact "
            f"radius small against each body's own radius (flagged above {HERTZ_CONTACT_RATIO_LIMIT})"
        ),
        inputs={"force": F, "radius_1": radius_1, "modulus_1": modulus_1, "poisson_1": poisson_1,
                "radius_2": radius_2, "modulus_2": modulus_2, "poisson_2": poisson_2},
        notes=tuple(notes),
    )


def hertz_cylinders(
    force_per_length: float,
    radius_1: float,
    modulus_1: float,
    poisson_1: float,
    *,
    radius_2: float = math.inf,
    modulus_2: float | None = None,
    poisson_2: float | None = None,
) -> Reference:
    """Hertz line contact of parallel cylinders (or a cylinder on a flat): half-width, peak pressure, approach.

    Source: Johnson, Contact Mechanics (1985), sec. 4.3: b = sqrt(4 F' R / (pi E*)), p0 = 2 F' / (pi b)
    = sqrt(F' E* / (pi R)) = (4/pi) p_mean, p(x) = p0 sqrt(1 - x^2/b^2); stresses on the symmetry axis
    (plane strain) sigma_z = -p0 / sqrt(1 + z^2/b^2), sigma_x = -p0 [(1 + 2 z^2/b^2) / sqrt(1 + z^2/b^2)
    - 2 z/b] (evaluated as -p0 / (s (s + z/b)^2), s = sqrt(1 + z^2/b^2), which keeps its digits at depth),
    sigma_y = nu (sigma_x + sigma_z) along the cylinders; approach of the cylinder axes
    delta = sum_i F' (1 - nu_i^2) / (pi E_i) (2 ln(4 R_i / b) - 1) (Johnson sec. 5.6).
    ``max_shear_in_plane`` is the largest (sigma_x - sigma_z)/2 on the axis, 0.30 p0 at z = 0.786 b for
    every nu (Johnson's value; field ``axis_shear``). ``max_shear`` is the largest principal shear stress
    on the axis with sigma_y counted, half the spread of (sigma_x, sigma_y, sigma_z) (field
    ``axis_max_shear``): the same for nu above about 0.243, larger and nearer the surface below it
    (0.33 p0 at 0.32 b for nu = 0.2; 0.5 p0 at the surface for nu = 0), where yield by Tresca starts.
    ``contact_to_radius`` is b over the smallest body radius.
    Valid: frictionless, linear elastic, long cylinders in plane strain, bodies modeled as half-spaces:
    b must be small against each cylinder's own radius (flagged above HERTZ_CONTACT_RATIO_LIMIT), not only
    against the effective radius. The approach is defined only relative to the cylinder axes: 2D elastic
    displacements grow logarithmically, so it is nan for a flat (radius_2 = inf) or a concave seat;
    ``compression_1`` is cylinder 1's share.
    """
    Fp = _pos("force_per_length", force_per_length)
    Es = _dy_effective_modulus(modulus_1, poisson_1, modulus_2, poisson_2)
    R = _dy_effective_radius(radius_1, radius_2)
    nu = _nu(poisson_1)
    b = math.sqrt(4.0 * Fp * R / (math.pi * Es))
    p0 = 2.0 * Fp / (math.pi * b)

    def pressure(x):
        x = np.abs(_arr(x))
        return p0 * np.sqrt(np.clip(1.0 - (x / b) ** 2, 0.0, None))

    def axis_stress_z(z):
        return -p0 / np.sqrt(1.0 + (_arr(z) / b) ** 2)

    def axis_stress_x(z):
        zb = np.abs(_arr(z)) / b
        s = np.sqrt(1.0 + zb**2)
        return -p0 / (s * (s + zb) ** 2)  # (1 + 2 t^2)/s - 2 t = (s - t)^2 / s, and s - t = 1 / (s + t)

    def axis_stress_y(z):
        """Out-of-plane stress nu (sigma_x + sigma_z) in plane strain."""
        return nu * (axis_stress_x(z) + axis_stress_z(z))

    def axis_shear(z):
        """In-plane maximum shear (sigma_x - sigma_z)/2 on the axis."""
        return 0.5 * np.abs(axis_stress_x(z) - axis_stress_z(z))

    def axis_max_shear(z):
        """Largest principal shear on the axis: half the spread of sigma_x, sigma_y (out of plane) and sigma_z."""
        s = np.stack([axis_stress_x(z), axis_stress_y(z), axis_stress_z(z)])
        return 0.5 * (s.max(axis=0) - s.min(axis=0))

    z_in, tau_in = _dy_peak(axis_shear, 3.0 * b)
    z_all, tau_all = _dy_peak(axis_max_shear, 3.0 * b)
    ratio, ratio_notes = _dy_contact_ratio(b, radius_1, radius_2, "contact half-width")

    def share(Ri, Ei, nui):
        return Fp * (1.0 - nui**2) / (math.pi * Ei) * (2.0 * math.log(4.0 * Ri / b) - 1.0)

    E1, nu1 = _pos("modulus_1", modulus_1), _nu(poisson_1)
    E2 = E1 if modulus_2 is None else float(modulus_2)
    nu2 = nu1 if poisson_2 is None else _nu(poisson_2)
    c1 = share(_pos("radius_1", radius_1), E1, nu1)
    if math.isinf(float(radius_2)) or float(radius_2) < 0:
        c2 = math.nan
    elif math.isinf(E2):
        c2 = 0.0
    else:
        c2 = share(float(radius_2), _pos("modulus_2", E2), nu2)
    values = {
        "half_width": b, "peak_pressure": p0, "mean_pressure": Fp / (2.0 * b), "effective_modulus": Es,
        "effective_radius": R, "max_shear": tau_all, "max_shear_depth": z_all,
        "max_shear_in_plane": tau_in, "max_shear_in_plane_depth": z_in,
        "compression_1": c1, "compression_2": c2, "approach": c1 + c2, "contact_to_radius": ratio,
    }
    return Reference(
        name="hertz_cylinders", values=values,
        fields={"pressure": pressure, "axis_stress_z": axis_stress_z, "axis_stress_x": axis_stress_x,
                "axis_stress_y": axis_stress_y, "axis_shear": axis_shear, "axis_max_shear": axis_max_shear},
        citation=_DY_CITE_HERTZ,
        validity=(
            "frictionless, linear elastic, long parallel cylinders in plane strain as half-spaces: half-width "
            f"small against each cylinder's own radius (flagged above {HERTZ_CONTACT_RATIO_LIMIT}); the approach is "
            "measured between cylinder axes and is undefined against a flat (2D displacements are logarithmic)"
        ),
        inputs={"force_per_length": Fp, "radius_1": radius_1, "modulus_1": modulus_1, "poisson_1": poisson_1,
                "radius_2": radius_2, "modulus_2": modulus_2, "poisson_2": poisson_2},
        notes=(
            "approach formula after Johnson (1985) sec. 5.6, not confirmed by a second source: for ANSYS VM191 "
            "(R1 = 10 mm, R2 = 13 mm) it gives 0.3995 mm against the published target 0.4181 mm (4.4% apart; "
            "the half-width agrees). The gap is one constant: with 2/3 - 2 ln 2 in place of -1 beside the logarithms the "
            "same formula gives 0.4174 mm, 0.2% from the target. Which constant is right is not settled here; do not use "
            "the approach as a pass criterion",
            *ratio_notes,
        ),
    )


def _dy_rayleigh_ratio(nu: float) -> float:
    """c_R / c_s from the exact Rayleigh equation (2 - x^2)^2 = 4 sqrt(1 - x^2) sqrt(1 - k^2 x^2), k = c_s/c_d."""
    from scipy.optimize import brentq

    k2 = (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu))

    def g(x):
        return (2.0 - x * x) ** 2 - 4.0 * math.sqrt(1.0 - x * x) * math.sqrt(1.0 - k2 * x * x)

    return float(brentq(g, 1e-3, 1.0, xtol=1e-15, rtol=8.9e-16))


def wave_speeds(youngs_modulus: float, poisson_ratio: float, density: float) -> Reference:
    """Elastic wave speeds: thin bar, dilatational (P), shear (S) and Rayleigh surface wave.

    Source: Graff, Wave Motion in Elastic Solids (1975) ch. 2 and 5; Achenbach (1973) ch. 5:
    c_bar = sqrt(E/rho), c_d = sqrt((lambda + 2 mu)/rho), c_s = sqrt(mu/rho), c_R from
    (2 - x^2)^2 = 4 sqrt(1 - x^2) sqrt(1 - x^2 c_s^2/c_d^2), x = c_R/c_s.
    Valid: homogeneous, isotropic, linear elastic; c_bar only for wavelengths much longer than the bar's
    cross-section.
    """
    E = _pos("youngs_modulus", youngs_modulus)
    nu = _nu(poisson_ratio)
    rho = _pos("density", density)
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    cs = math.sqrt(mu / rho)
    values = {
        "bar": math.sqrt(E / rho), "dilatational": math.sqrt((lam + 2.0 * mu) / rho), "shear": cs,
        "rayleigh": cs * _dy_rayleigh_ratio(nu),
    }
    return Reference(
        name="wave_speeds", values=values, fields={}, citation=_DY_CITE_WAVES,
        validity="homogeneous isotropic linear elastic solid; bar speed for long wavelengths only",
        inputs={"youngs_modulus": E, "poisson_ratio": nu, "density": rho},
    )


def explicit_time_step(
    element_size: float,
    youngs_modulus: float,
    poisson_ratio: float,
    density: float,
    *,
    element: Literal["tet10", "tet4", "bar2", "bar3"] = "tet10",
    safety: float = EXPLICIT_SAFETY,
) -> Reference:
    """Stable central-difference time step (s) of an element of the given size with lumped mass.

    Source: Belytschko, Liu & Moran (2000) sec. 6.3: dt_crit = 2/omega_max, and the largest element
    eigenvalue bounds the mesh's omega_max (Irons & Treharne), so the element step is a safe mesh step.
    ``bar2``: 2-node bar, dt = L/c with c = sqrt(E/rho). ``bar3``: 3-node bar with row-sum lumped mass
    (1/6, 2/3, 1/6), omega_max^2 = 24 c^2/L^2, dt = L/(sqrt(6) c) (derived with SymPy). ``tet4`` and
    ``tet10``: the element eigenproblem of a regular tetrahedron with edge ``element_size``, lumped mass
    rho V/4 per node (tet4) or HRZ (tet10: corners 1/36, mid-edge nodes 4/27 of the mass; Hinton, Rock &
    Zienkiewicz 1976), straight edges, 4-point stiffness rule; ``factor`` = dt c_d / h. At nu = 0.3 this
    gives 0.519 (tet4) and 0.261 (tet10): the 1D rules of thumb h/c_d and h/(sqrt(6) c_d) over-predict the
    tetrahedron step by 1.9x and 1.6x.
    Valid: the tetrahedron values are exact for a regular element; a distorted element (short edge, flat
    sliver) needs its own element eigenvalue; pass its shortest edge as a first guess only.
    ``time_step`` = ``safety`` x ``critical_time_step`` with 0 < safety < 1: at the critical step itself
    the undamped highest mode has a double amplification root -1 and grows linearly (0, 1, -2, 3, ...),
    so safety = 1 is refused.
    """
    h = _pos("element_size", element_size)
    E = _pos("youngs_modulus", youngs_modulus)
    nu = _nu(poisson_ratio)
    rho = _pos("density", density)
    _choice("element", element, ("tet10", "tet4", "bar2", "bar3"))
    s = _pos("safety", safety)
    if s >= 1.0:
        raise InputError(
            "the safety factor on the time step must be below 1: the critical step itself is not stable "
            "(the highest mode grows linearly)", code="bad_value",
        )
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    if element in ("bar2", "bar3"):
        c = math.sqrt(E / rho)
        dt = h / c if element == "bar2" else QUADRATIC_STEP_FACTOR * h / c
    else:
        c = math.sqrt((lam + 2.0 * mu) / rho)
        dt = 2.0 / _dy_regular_tet_omega_max(element, h, lam, mu, rho)
    return Reference(
        name=f"explicit_time_step({element})",
        values={"critical_time_step": dt, "time_step": s * dt, "wave_speed": c, "factor": dt * c / h, "safety": s},
        fields={}, citation=_DY_CITE_EXPLICIT,
        validity=(
            "exact for the 1D bars and for a regular tetrahedron with lumped mass (rho V/4 per node for tet4, "
            "HRZ for tet10); distorted elements need their own element eigenvalue; the operating step needs "
            "safety below 1"
        ),
        inputs={"element_size": h, "youngs_modulus": E, "poisson_ratio": nu, "density": rho, "element": element,
                "safety": s},
    )


def _dy_regular_tet_omega_max(element: str, h: float, lam: float, mu: float, rho: float) -> float:
    """Largest natural frequency (rad/s) of one regular tetrahedron of edge h with lumped mass."""
    from fea.fem.elemgeom import tet_geometry
    from fea.fem.shape import TET10_NODES, tet_rule

    corners = h * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0],
                            [0.5, math.sqrt(3.0) / 6.0, math.sqrt(2.0 / 3.0)]])
    # straight-sided element: every node is the affine image of its reference position
    ref = TET10_NODES if element == "tet10" else TET10_NODES[:4]
    nodes = corners[0] + ref @ (corners[1:] - corners[0])
    C = np.full((6, 6), 0.0)
    C[:3, :3] = lam
    C[np.arange(6), np.arange(6)] += np.array([2.0 * mu] * 3 + [mu] * 3)
    if element == "tet10":
        pts, w = tet_rule(4)
        dN, wdet, _ = tet_geometry(nodes, np.arange(10)[None], pts, w)
        grads, weights = dN[0], wdet[0]
        mass = np.r_[np.full(4, TET10_HRZ_MASS[0]), np.full(6, TET10_HRZ_MASS[1])] * float(weights.sum()) * rho
    else:
        dL = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        J = (nodes[1:] - nodes[0]).T
        vol = abs(np.linalg.det(J)) / 6.0
        grads, weights = (dL @ np.linalg.inv(J))[None], np.array([vol])
        mass = np.full(4, vol * rho / 4.0)
    n = grads.shape[1]
    K = np.zeros((3 * n, 3 * n))
    for g, wq in zip(grads, weights, strict=True):
        B = np.zeros((6, 3 * n))
        B[0, 0::3], B[1, 1::3], B[2, 2::3] = g[:, 0], g[:, 1], g[:, 2]
        B[3, 0::3], B[3, 1::3] = g[:, 1], g[:, 0]
        B[4, 1::3], B[4, 2::3] = g[:, 2], g[:, 1]
        B[5, 0::3], B[5, 2::3] = g[:, 2], g[:, 0]
        K += wq * B.T @ C @ B
    m_half = 1.0 / np.sqrt(np.repeat(mass, 3))
    return float(math.sqrt(np.linalg.eigvalsh(m_half[:, None] * K * m_half[None, :]).max()))


# ---- DYNAMICS SECTION END ----


# =============================================================================== impact and rigid-body motion
#: Standard acceleration of gravity, m/s^2 (the default wherever a reference needs gravity).
STANDARD_GRAVITY = 9.80665
#: Hertz impact: contact time over the time a bar wave needs to cross the sphere's diameter. Below this the
#: quasi-static theory is flagged (suggested; the owner reviews it).
HERTZ_IMPACT_MIN_TRANSITS = 5.0
#: Wilkins & Guinan (1973): length of the undeformed rear part of a Taylor rod over its first length (a fit to tests).
WILKINS_GUINAN_REAR_FRACTION = 0.12
#: Wave events followed in a two-bar impact before the search gives up.
BAR_IMPACT_MAX_EVENTS = 100_000

_IM_CITE_BAR = (
    "Saint-Venant, B. de (1867) 'Memoire sur le choc longitudinal de deux barres elastiques', J. Math. Pures Appl. "
    "(2) 12; Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (1970), ch. 14 (longitudinal impact of bars); "
    "Goldsmith, W., Impact (Arnold, 1960), ch. 3; Graff, K. F., Wave Motion in Elastic Solids (1975), ch. 2"
)
_IM_VALID_BAR = (
    "one-dimensional elastic bar (uniaxial stress, plane sections): exact for Poisson's ratio 0, close when the "
    "pulse is long against the bar's width (otherwise lateral inertia disperses the step: Pochhammer-Chree); flat "
    "ends that meet over the whole face at once, no friction, no damping, stress below yield"
)
_IM_CITE_HERTZ = (
    "Hertz, H. (1881) J. reine angew. Math. 92:156-171; Johnson, K. L., Contact Mechanics (CUP, 1985), sec. 11.4 "
    "(quasi-static impact, first yield); Goldsmith, W., Impact (1960), ch. 4; energy radiated into the half-space "
    "after Hunter, S. C. (1957) J. Mech. Phys. Solids 5:162-171 with the point-load response of Miller, G. F., "
    "Pursey, H. (1954) Proc. R. Soc. A 223:521-541 and (1955) 233:55-69"
)
_IM_CITE_TAYLOR = (
    "Taylor, G. I. (1948) 'The use of flat-ended projectiles for determining dynamic yield stress I', Proc. R. Soc. "
    "Lond. A 194:289-299; Whiffin, A. C. (1948) part II, same volume 300-322; Wilkins, M. L., Guinan, M. W. (1973) "
    "'Impact of cylinders on a rigid boundary', J. Appl. Phys. 44:1200-1206"
)


def bar_wall_impact(
    length: float,
    youngs_modulus: float,
    density: float,
    speed: float,
    *,
    area: float = 1.0,
    yield_strength: float | None = None,
) -> Reference:
    """Elastic bar that strikes a rigid wall end on with ``speed``: stress wave, wall force, rebound.

    x is the distance from the struck end (the wall is the plane x = 0, the bar lies in 0 <= x <= L and arrives
    with velocity -speed); t counts from first touch. A compression front of stress -rho c v runs up the bar at
    c = sqrt(E/rho), leaves the material behind it at rest, reflects at the free end at t = L/c and unloads the
    bar on its way back. At t = 2 L/c the whole bar is free of stress and moves away at +speed, so:
    ``contact_time`` = 2 L/c, ``wall_force`` = rho c v A (constant while in contact), ``rebound_speed`` = v
    (``restitution`` 1, no vibration left), ``impulse`` = 2 m v, ``max_shortening`` = v L/c at t = L/c, when the
    whole kinetic energy is strain energy. With ``yield_strength``, ``yield_speed`` = sigma_y / (rho c).
    Fields: ``stress(x, t)`` (tension positive; -rho c v for x/c <= t < (2 L - x)/c, else 0: the history at a
    point lasts 2 (L - x)/c), ``velocity(x, t)``, ``displacement(x, t)`` (from the position at t = 0) and
    ``force(t)`` (the wall force); ``area`` (default 1 m^2) scales the forces only.

    Source: Saint-Venant (1867); Timoshenko & Goodier (1970) ch. 14; Goldsmith, Impact (1960) ch. 3; Graff (1975)
    ch. 2. Derived again here by characteristics and checked against a fine one-dimensional solve.
    Valid: one-dimensional bar theory (exact for Poisson's ratio 0; with lateral inertia the step front rings),
    rigid frictionless wall met by the whole end face at once, linear elastic (speed below ``yield_speed``).
    """
    L = _pos("length", length)
    E = _pos("youngs_modulus", youngs_modulus)
    rho = _pos("density", density)
    v = _pos("speed", speed)
    A = _pos("area", area)
    c = math.sqrt(E / rho)
    T = L / c
    sigma = rho * c * v
    mass = rho * A * L

    def velocity(x, t):
        x, t = np.broadcast_arrays(_arr(x), _arr(t))
        return np.where(t < x / c, -v, np.where(t < (2.0 * L - x) / c, 0.0, v))

    def stress(x, t):
        x, t = np.broadcast_arrays(_arr(x), _arr(t))
        return np.where((t >= x / c) & (t < (2.0 * L - x) / c), -sigma, 0.0)

    def displacement(x, t):
        x, t = np.broadcast_arrays(_arr(x), _arr(t))
        return -v * np.minimum(t, x / c) + v * np.maximum(t - (2.0 * L - x) / c, 0.0)

    def force(t):
        t = _arr(t)
        return np.where((t >= 0.0) & (t < 2.0 * T), sigma * A, 0.0)

    values = {
        "wave_speed": c, "transit_time": T, "contact_time": 2.0 * T, "contact_stress": -sigma,
        "wall_force": sigma * A, "impulse": 2.0 * mass * v, "rebound_speed": v, "restitution": 1.0, "mass": mass,
        "peak_strain": v / c, "max_shortening": v * T, "kinetic_energy": 0.5 * mass * v * v,
        "peak_strain_energy": 0.5 * mass * v * v,
    }
    notes: list[str] = []
    if yield_strength is not None:
        sy = _pos("yield_strength", yield_strength)
        values["yield_speed"] = sy / (rho * c)
        if sigma >= sy:
            notes.append(f"the contact stress {sigma:.4g} Pa reaches the yield strength {sy:.4g} Pa: the bar is not elastic")
    return Reference(
        name="bar_wall_impact", values=values,
        fields={"stress": stress, "velocity": velocity, "displacement": displacement, "force": force},
        citation=_IM_CITE_BAR, validity=_IM_VALID_BAR + "; rigid wall", notes=tuple(notes),
        inputs={"length": L, "youngs_modulus": E, "density": rho, "speed": v, "area": A, "yield_strength": yield_strength},
    )


def _im_window(t: list[float], w: list[float], now: float, period: float) -> tuple[float, float]:
    """Mean of a piecewise-constant end speed over the last ``period`` and the swing of its integral about that mean."""
    from bisect import bisect_right

    k = max(bisect_right(t, now - period) - 1, 0)
    ts = np.array(t[k:])  # the last entry is ``now``
    ts[0] = now - period
    ws = np.array(w[k:-1])
    steps = np.diff(ts)
    mean = float(np.sum(ws * steps) / period)
    path = np.concatenate([[0.0], np.cumsum((ws - mean) * steps)])
    return mean, float(path.max() - path.min())


def _im_bar_events(Z1: float, T1: float, v1: float, Z2: float, T2: float, v2: float) -> dict[str, Any]:
    """Exact histories at the touching ends of two free elastic bars that meet at t = 0 (bar 1 behind bar 2, v1 > v2).

    Z = rho c A is the impedance and T = L/c the transit time of each bar. With F the contact force
    (compression positive) and w the end speed, F + Z1 w1 is carried to the contact end of bar 1 by the wave that
    left it 2 T1 earlier and came back from the free end with F - Z1 w1 reversed, and likewise for bar 2:
        F(t) + Z1 w1(t) = R1(t) = Z1 w1(t - 2 T1) - F(t - 2 T1)   (Z1 v1 before t = 2 T1)
        F(t) - Z2 w2(t) = R2(t) = -Z2 w2(t - 2 T2) - F(t - 2 T2)  (-Z2 v2 before t = 2 T2)
    In contact w1 = w2 and F = (Z2 R1 + Z1 R2)/(Z1 + Z2) > 0; otherwise F = 0, w1 = R1/Z1, w2 = -R2/Z2 and the
    gap changes at w2 - w1. Every history is piecewise constant, so the solution is followed event by event
    (a returning wave, or a gap that closes) with no discretisation. It stops when both bars have been free for
    a full period, their mean speeds separate and the gap is beyond the swing of both vibrating ends.
    """
    scale = Z1 * Z2 * (v1 - v2) / (Z1 + Z2)
    ftol, ttol = 1e-12 * scale, 1e-12 * (T1 + T2)
    period = 2.0 * max(T1, T2)
    t: list[float] = []
    F: list[float] = []
    w1: list[float] = []
    w2: list[float] = []
    p1 = p2 = -1  # the history interval that feeds R1 and R2 (-1: the bar as it arrived)
    now, gap, closed = 0.0, 0.0, True
    force_end = opened = 0.0
    while True:
        R1 = Z1 * v1 if p1 < 0 else Z1 * w1[p1] - F[p1]
        R2 = -Z2 * v2 if p2 < 0 else -Z2 * w2[p2] - F[p2]
        trial = (Z2 * R1 + Z1 * R2) / (Z1 + Z2)
        if closed and trial > ftol:
            f = trial
            a = b = (R1 - R2) / (Z1 + Z2)
        else:
            f, a, b = 0.0, R1 / Z1, -R2 / Z2
            if closed and trial < -ftol:
                closed, opened = False, now
        t.append(now)
        F.append(f)
        w1.append(a)
        w2.append(b)
        if f == 0.0 and not closed and now - force_end >= period - ttol:
            mean_1, swing_1 = _im_window(t, w1, now, 2.0 * T1)
            mean_2, swing_2 = _im_window(t, w2, now, 2.0 * T2)
            if mean_2 > mean_1 and gap > swing_1 + swing_2:
                break
        if len(t) >= BAR_IMPACT_MAX_EVENTS:
            raise InputError(
                f"the two-bar impact was not resolved after {BAR_IMPACT_MAX_EVENTS} wave events (the bars keep "
                "meeting again); the transit times or impedances are too far apart for this search",
                code="not_resolved",
            )
        next_1 = (t[p1 + 1] if p1 + 1 < len(t) else math.inf) + 2.0 * T1
        next_2 = (t[p2 + 1] if p2 + 1 < len(t) else math.inf) + 2.0 * T2
        rate = b - a
        closing = now + gap / -rate if (not closed and rate < 0.0) else math.inf
        nxt = min(next_1, next_2, closing)
        if f > 0.0:
            force_end = nxt
        if closing <= nxt + ttol:
            gap, closed = 0.0, True
        elif not closed:
            gap += rate * (nxt - now)
        if next_1 <= nxt + ttol:
            p1 += 1
        if next_2 <= nxt + ttol:
            p2 += 1
        now = nxt
    return {"t": np.array(t), "F": np.array(F), "w1": np.array(w1), "w2": np.array(w2), "force_end": force_end,
            "opened": opened}


def bar_bar_impact(
    length_1: float,
    length_2: float,
    youngs_modulus: float,
    density: float,
    speed_1: float,
    *,
    speed_2: float = 0.0,
    area: float = 1.0,
    modulus_2: float | None = None,
    density_2: float | None = None,
    area_2: float | None = None,
) -> Reference:
    """Two elastic bars that meet end on (Saint-Venant): final speeds, contact time, energy left as vibration.

    Bar 1 lies behind bar 2 on the x axis; velocities are along +x and ``speed_1`` > ``speed_2``. Bar 2 has the
    modulus, density and area of bar 1 unless given. With impedance Z = rho c A, transit time T = L/c and mass
    m = Z T, the ends first move together at ``interface_speed`` = (Z1 v1 + Z2 v2)/(Z1 + Z2) under
    ``contact_force`` = Z1 Z2 (v1 - v2)/(Z1 + Z2). What follows is found exactly by following the waves (see
    ``_im_bar_events``). Known closed forms it reproduces: equal bars exchange their speeds in 2 L/c and are left
    without vibration; with equal sections the shorter bar leaves at the other's first speed after 2 L_short/c,
    the restitution is L_short/L_long and (1/2) m_short (v1 - v2)^2 (1 - L_short/L_long) stays in the longer bar
    as vibration; with equal transit times the bars part as rigid bodies of masses Z1 T, Z2 T would (restitution
    1); when the bar with the shorter transit time has the larger impedance the force falls in steps by the
    factor (Z1 - Z2)/(Z1 + Z2) every 2 T_short until the other bar's wave returns.
    Values: ``final_speed_1`` and ``final_speed_2`` (mean speeds after the last contact: momentum over mass),
    ``restitution``, ``impulse``, ``contact_time`` (when the force ends for good), ``contact_duration`` (time
    with force), ``contacts`` (how many separate contacts), ``separation_time`` (when the gap opens for good:
    equal impedances leave the ends touching without force until the longer bar's wave returns),
    ``vibration_energy_1`` and ``_2`` (energy not in the mean motion), ``kinetic_energy``.
    Fields: ``force(t)`` (the contact force), ``end_speed_1(t)``, ``end_speed_2(t)``, ``gap(t)``, and inside each bar
    ``stress_1(s, t)``, ``velocity_1(s, t)``, ``displacement_1(s, t)`` and the same with ``_2``, with s the
    distance from the touching end into the bar (stress tension positive, displacement along +x since t = 0).
    After the last contact they continue periodically.

    Source: Saint-Venant (1867); Timoshenko & Goodier (1970) ch. 14; Goldsmith, Impact (1960) ch. 3. Derived
    again here by characteristics and checked against a fine one-dimensional finite element solve.
    Valid: one-dimensional bar theory (exact for Poisson's ratio 0), flat ends that meet over the whole face at
    once, frictionless, linear elastic, no damping, no other forces.
    """
    L1, L2 = _pos("length_1", length_1), _pos("length_2", length_2)
    E1 = _pos("youngs_modulus", youngs_modulus)
    rho1 = _pos("density", density)
    A1 = _pos("area", area)
    E2 = E1 if modulus_2 is None else _pos("modulus_2", modulus_2)
    rho2 = rho1 if density_2 is None else _pos("density_2", density_2)
    A2 = A1 if area_2 is None else _pos("area_2", area_2)
    v1, v2 = _fin("speed_1", speed_1), _fin("speed_2", speed_2)
    if not v1 > v2:
        raise InputError("speed_1 must be larger than speed_2 (bar 1 is behind bar 2 and catches it)", code="bad_value")
    c1, c2 = math.sqrt(E1 / rho1), math.sqrt(E2 / rho2)
    T1, T2 = L1 / c1, L2 / c2
    Z1, Z2 = rho1 * c1 * A1, rho2 * c2 * A2
    m1, m2 = Z1 * T1, Z2 * T2
    ev = _im_bar_events(Z1, T1, v1, Z2, T2, v2)
    tb, Fh, w1h, w2h = ev["t"], ev["F"], ev["w1"], ev["w2"]
    t_end = float(tb[-1])
    steps = np.diff(tb)
    impulse = float(np.sum(Fh[:-1] * steps))
    V1, V2 = v1 - impulse / m1, v2 + impulse / m2
    work_1 = float(np.sum(Fh[:-1] * w1h[:-1] * steps))  # work of bar 1 on the contact
    work_2 = float(np.sum(Fh[:-1] * w2h[:-1] * steps))  # work of the contact on bar 2
    ke = 0.5 * m1 * v1 * v1 + 0.5 * m2 * v2 * v2
    relative = 0.5 * m1 * m2 / (m1 + m2) * (v1 - v2) ** 2  # the energy of the relative motion: the scale for round-off
    vib_1 = 0.5 * m1 * v1 * v1 - work_1 - 0.5 * m1 * V1 * V1
    vib_2 = 0.5 * m2 * v2 * v2 + work_2 - 0.5 * m2 * V2 * V2
    vib_1 = 0.0 if abs(vib_1) < 1e-12 * relative else vib_1
    vib_2 = 0.0 if abs(vib_2) < 1e-12 * relative else vib_2
    loaded = Fh[:-1] > 0.0
    d1h = np.concatenate([[0.0], np.cumsum(w1h[:-1] * steps)])  # end displacements at the breakpoints
    d2h = np.concatenate([[0.0], np.cumsum(w2h[:-1] * steps)])
    handed = np.concatenate([[0.0], np.cumsum(Fh[:-1] * steps)])  # impulse handed over up to each breakpoint

    def _index(t):
        return np.clip(np.searchsorted(tb, t, side="right") - 1, 0, tb.size - 1)

    def _folded(t, period):
        """Times past the last event mapped back by whole periods (each free bar repeats with its own 2 T)."""
        whole = np.maximum(np.ceil((t - t_end) / period), 0.0)
        return t - whole * period, whole

    def _speed(t, hist, first, period):
        t = _arr(t)
        back, _ = _folded(t, period)
        return np.where(t < 0.0, first, hist[_index(np.maximum(back, 0.0))])

    def _force(t):
        t = _arr(t)
        return np.where((t < 0.0) | (t > t_end), 0.0, Fh[_index(np.clip(t, 0.0, t_end))])

    def _travel(t, hist, dist, first, period):
        t = _arr(t)
        back, whole = _folded(t, period)
        base = np.maximum(back, 0.0)
        k = _index(base)
        inside = dist[k] + hist[k] * (base - tb[k])
        k0 = _index(np.float64(t_end - period))
        per_period = dist[-1] - (dist[k0] + hist[k0] * (t_end - period - tb[k0]))
        return np.where(t < 0.0, first * t, inside + whole * per_period)

    def _impulse(t):
        t = np.clip(_arr(t), 0.0, t_end)
        k = _index(t)
        return handed[k] + Fh[k] * (t - tb[k])

    def end_speed_1(t):
        return _speed(t, w1h, v1, 2.0 * T1)

    def end_speed_2(t):
        return _speed(t, w2h, v2, 2.0 * T2)

    def _travel_1(t):
        return _travel(t, w1h, d1h, v1, 2.0 * T1)

    def _travel_2(t):
        return _travel(t, w2h, d2h, v2, 2.0 * T2)

    def gap(t):
        return _travel_2(t) - _travel_1(t)

    def _state(s, t, Z, T, c, sign, speed):
        """(compressive force, velocity) at distance s from the touching end; sign +1 for bar 1, -1 for bar 2."""
        s, t = np.broadcast_arrays(_arr(s), _arr(t))
        out_t, back_t = t - s / c, t + s / c - 2.0 * T
        a = _force(out_t) - sign * Z * speed(out_t)  # carried from the touching end
        b = sign * Z * speed(back_t) - _force(back_t)  # carried back from the free end
        return 0.5 * (a + b), sign * (b - a) / (2.0 * Z)

    def _moved(s, t, Z, T, c, sign, travel):
        """Displacement since t = 0 at distance s from the touching end: the time integral of the velocity above."""
        s, t = np.broadcast_arrays(_arr(s), _arr(t))
        out_0, back_0 = -s / c, s / c - 2.0 * T
        a = (_impulse(t + out_0) - _impulse(out_0)) - sign * Z * (travel(t + out_0) - travel(out_0))
        b = sign * Z * (travel(t + back_0) - travel(back_0)) - (_impulse(t + back_0) - _impulse(back_0))
        return sign * (b - a) / (2.0 * Z)

    def displacement_1(s, t):
        return _moved(s, t, Z1, T1, c1, 1.0, _travel_1)

    def displacement_2(s, t):
        return _moved(s, t, Z2, T2, c2, -1.0, _travel_2)

    def stress_1(s, t):
        return -_state(s, t, Z1, T1, c1, 1.0, end_speed_1)[0] / A1

    def velocity_1(s, t):
        return _state(s, t, Z1, T1, c1, 1.0, end_speed_1)[1]

    def stress_2(s, t):
        return -_state(s, t, Z2, T2, c2, -1.0, end_speed_2)[0] / A2

    def velocity_2(s, t):
        return _state(s, t, Z2, T2, c2, -1.0, end_speed_2)[1]

    force_0 = Z1 * Z2 * (v1 - v2) / (Z1 + Z2)
    values = {
        "wave_speed_1": c1, "wave_speed_2": c2, "transit_time_1": T1, "transit_time_2": T2,
        "impedance_1": Z1, "impedance_2": Z2, "mass_1": m1, "mass_2": m2,
        "interface_speed": (Z1 * v1 + Z2 * v2) / (Z1 + Z2), "contact_force": force_0,
        "contact_stress_1": -force_0 / A1, "contact_stress_2": -force_0 / A2,
        "contact_time": float(ev["force_end"]), "contact_duration": float(np.sum(steps[loaded])),
        "contacts": float(np.count_nonzero(np.diff(np.concatenate([[0.0], (Fh > 0.0).astype(float)])) > 0)),
        "separation_time": float(ev["opened"]),
        "final_speed_1": V1, "final_speed_2": V2, "restitution": (V2 - V1) / (v1 - v2), "impulse": impulse,
        "vibration_energy_1": vib_1, "vibration_energy_2": vib_2, "kinetic_energy": ke,
        "kinetic_energy_final": 0.5 * m1 * V1 * V1 + 0.5 * m2 * V2 * V2,
    }
    return Reference(
        name="bar_bar_impact", values=values,
        fields={"force": _force, "end_speed_1": end_speed_1, "end_speed_2": end_speed_2, "gap": gap,
                "stress_1": stress_1, "velocity_1": velocity_1, "displacement_1": displacement_1,
                "stress_2": stress_2, "velocity_2": velocity_2, "displacement_2": displacement_2},
        citation=_IM_CITE_BAR, validity=_IM_VALID_BAR + "; no other forces on the bars",
        inputs={"length_1": L1, "length_2": L2, "youngs_modulus": E1, "density": rho1, "speed_1": v1, "speed_2": v2,
                "area": A1, "modulus_2": E2, "density_2": rho2, "area_2": A2},
    )


def _im_lamb_radiation(nu: float) -> float:
    """J(nu) of a half-space: the radiating part of Lamb's surface response to a normal point load.

    A load P cos(omega t) on the surface radiates the mean power omega^2 P^2 J / (4 pi rho c_s^3), and a pulse
    P(t) the energy J / (2 pi mu c_s) times the integral of (dP/dt)^2. With s = wavenumber / k_s, k = c_s/c_d and
    F(s) = (2 s^2 - 1)^2 - 4 s^2 sqrt(s^2 - k^2) sqrt(s^2 - 1), J is the imaginary part of the integral of
    s sqrt(s^2 - k^2) / F(s): the range 0..k, the range k..1 and pi times the residue at the Rayleigh root.
    Checked: the Rayleigh share is 67.4 % at nu = 0.25 and the total is Miller & Pursey's 4.836 in their units.
    """
    from scipy.integrate import quad

    k2 = (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu))
    k = math.sqrt(k2)

    def low(s):
        root = math.sqrt(max(k2 - s * s, 0.0))
        return s * root / ((2.0 * s * s - 1.0) ** 2 + 4.0 * s * s * root * math.sqrt(1.0 - s * s))

    def mid(s):
        a2, b = s * s - k2, math.sqrt(max(1.0 - s * s, 0.0))
        return 4.0 * s**3 * a2 * b / ((2.0 * s * s - 1.0) ** 4 + 16.0 * s**4 * a2 * (1.0 - s * s))

    j1 = quad(low, 0.0, k, epsabs=1e-13, epsrel=1e-12)[0]
    j2 = quad(mid, k, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
    sr = 1.0 / _dy_rayleigh_ratio(nu)
    a, b = math.sqrt(sr * sr - k2), math.sqrt(sr * sr - 1.0)
    slope = 8.0 * sr * (2.0 * sr * sr - 1.0) - 8.0 * sr * a * b - 4.0 * sr**3 * (b / a + a / b)
    return j1 + j2 + math.pi * sr * a / abs(slope)


def _im_hertz_first_yield(nu: float) -> tuple[float, float]:
    """Peak Hertz pressure over the yield strength at first yield of a sphere contact: (Tresca, von Mises).

    The largest equivalent stress is either on the axis below the surface, where sigma_r = sigma_t and both
    criteria read |sigma_r - sigma_z|, or on the surface at the contact edge, a pure shear (1 - 2 nu) p0 / 3
    (checked against Huber's full field for nu from -0.95 to 0.49). 1.613 for both at nu = 0.3.
    """
    def axis(z):
        z = np.abs(_arr(z))
        return np.abs(-(1.0 + nu) * (1.0 - z * np.arctan2(1.0, z)) + 1.5 / (1.0 + z * z))

    peak = _dy_peak(axis, 3.0)[1]
    edge = (1.0 - 2.0 * nu) / 3.0
    return 1.0 / max(peak, 2.0 * edge), 1.0 / max(peak, math.sqrt(3.0) * edge)


def hertz_impact(
    speed: float,
    radius_1: float,
    modulus_1: float,
    poisson_1: float,
    density_1: float,
    *,
    radius_2: float = math.inf,
    modulus_2: float | None = None,
    poisson_2: float | None = None,
    density_2: float | None = None,
    yield_strength: float | None = None,
) -> Reference:
    """Normal impact of an elastic sphere on a half-space or on another sphere by Hertz's quasi-static theory.

    Body 1 is a sphere of ``radius_1`` and ``density_1`` arriving at ``speed`` (the closing speed). Body 2 is a
    flat (``radius_2`` = inf: a half-space of unlimited mass) or a second sphere (positive ``radius_2``, with
    ``density_2``, default that of body 1); ``modulus_2`` = None means the material of body 1 and inf a rigid
    body. With F = K d^(3/2), K = (4/3) E* sqrt(R), and m the mass of the sphere (m1 m2/(m1 + m2) for two):
        peak approach  d_m = (5 m v^2 / (4 K))^(2/5) = (15 m v^2 / (16 E* sqrt(R)))^(2/5)
        peak force     F_m = K d_m^(3/2),  peak contact radius a_m = sqrt(R d_m),  peak pressure 3 F_m / (2 pi a_m^2)
        contact time   t_c = (4/5) B(2/5, 1/2) d_m / v = 2.9433 d_m / v = 2.8683 (m^2 / (R E*^2 v))^(1/5)
    The force law is conservative, so the bodies part at the closing speed: ``restitution`` = 1 and ``impulse``
    = 2 m v. ``wave_transits`` = t_c c0 / (2 radius_1), c0 = sqrt(E1/rho1), says how quasi-static the impact is
    (flagged below HERTZ_IMPACT_MIN_TRANSITS). With ``yield_strength`` (of body 1): ``first_yield_pressure_ratio``
    (peak pressure over yield strength at first yield, von Mises; ``_tresca`` for Tresca; 1.613 at nu = 0.3,
    the usual 1.60) and ``yield_speed`` from (1/2) m v_Y^2 = (pi^5/60) R^3 p_Y^5 / E*^4 (the usual
    "53 R^3 Y^5 / E*^4" at 1.60 Y). For an elastic half-space, ``wave_loss_fraction`` is the share of the
    kinetic energy radiated as elastic waves, J(nu2) / (2 pi mu2 c_s2) times the integral of (dF/dt)^2 over the
    Hertz pulse, and ``restitution_with_wave_loss`` = sqrt(1 - that): for one material the loss is
    C (v/c0)^(3/5) with C = 1.063, 1.111, 1.132, 1.200 at nu = 0, 0.25, 0.3, 0.4 (texts quote 1.04 from Hunter;
    that figure is recalled from memory and is not reproduced by this derivation).
    Fields: ``force(t)``, ``approach(t)``, ``closing_speed(t)`` with t from first touch (exact inverse of the
    incomplete beta integral; zero force outside 0..t_c).

    Source: Hertz (1881); Johnson, Contact Mechanics (1985) sec. 11.4; Goldsmith, Impact (1960) ch. 4; Hunter
    (1957) with Miller & Pursey (1954, 1955) for the radiated energy. Constants derived again here.
    Valid: normal impact, frictionless, no adhesion, linear elastic (speed below ``yield_speed``), contact small
    against both bodies, contact time long against the wave transit of the sphere, weight small against the peak
    force; the radiated energy is a first-order estimate for a small loss and a contact small against the wavelength.
    """
    v = _pos("speed", speed)
    R1 = _pos("radius_1", radius_1)
    rho1 = _pos("density_1", density_1)
    nu1 = _nu(poisson_1)
    Es = _dy_effective_modulus(modulus_1, poisson_1, modulus_2, poisson_2)
    R = _dy_effective_radius(radius_1, radius_2)
    m1 = 4.0 / 3.0 * math.pi * rho1 * R1**3
    flat = math.isinf(float(radius_2))
    if not flat and float(radius_2) > 0.0:
        rho2 = rho1 if density_2 is None else _pos("density_2", density_2)
        m2 = 4.0 / 3.0 * math.pi * rho2 * float(radius_2) ** 3
        m = m1 * m2 / (m1 + m2)
    else:
        m = m1  # a flat or a seat in a body of unlimited mass
    K = 4.0 / 3.0 * Es * math.sqrt(R)
    dm = (5.0 * m * v * v / (4.0 * K)) ** 0.4
    f_max = K * dm**1.5
    half = 0.4 * math.gamma(0.4) * math.gamma(0.5) / math.gamma(0.9)  # integral of dx / sqrt(1 - x^2.5) over 0..1
    tc = 2.0 * half * dm / v
    a_max = math.sqrt(R * dm)
    p_max = 3.0 * f_max / (2.0 * math.pi * a_max**2)
    c0 = math.sqrt(_pos("modulus_1", modulus_1) / rho1)

    def _fraction(t):
        """Approach over its peak at time t (0 outside the contact)."""
        from scipy.special import betaincinv

        t = _arr(t)
        inside = (t > 0.0) & (t < tc)
        tau = np.where(inside, np.minimum(t, tc - t) * v / dm, 0.0)
        return np.where(inside, betaincinv(0.4, 0.5, np.clip(tau / half, 0.0, 1.0)) ** 0.4, 0.0)

    def approach(t):
        return dm * _fraction(t)

    def force(t):
        return f_max * _fraction(t) ** 1.5

    def closing_speed(t):
        t = _arr(t)
        size = v * np.sqrt(np.clip(1.0 - _fraction(t) ** 2.5, 0.0, None))
        return np.where(t < 0.5 * tc, size, -size)

    ratio, notes = _dy_contact_ratio(a_max, radius_1, radius_2, "peak contact radius")
    transits = tc * c0 / (2.0 * R1)
    if transits < HERTZ_IMPACT_MIN_TRANSITS:
        notes.append(
            f"the contact lasts only {transits:.3g} wave transits of the sphere's diameter (limit "
            f"{HERTZ_IMPACT_MIN_TRANSITS}): the impact is not quasi-static and Hertz's theory is in doubt"
        )
    values = {
        "effective_mass": m, "effective_modulus": Es, "effective_radius": R, "stiffness": K,
        "peak_approach": dm, "peak_force": f_max, "contact_time": tc, "time_of_peak": 0.5 * tc,
        "peak_contact_radius": a_max, "peak_pressure": p_max, "impulse": 2.0 * m * v, "rebound_speed": v,
        "restitution": 1.0, "kinetic_energy": 0.5 * m * v * v, "wave_transits": transits, "contact_to_radius": ratio,
    }
    if yield_strength is not None:
        sy = _pos("yield_strength", yield_strength)
        tresca, mises = _im_hertz_first_yield(nu1)

        def speed_at(pressure):
            return math.sqrt(math.pi**5 * R**3 * pressure**5 / (30.0 * m * Es**4))

        values |= {"first_yield_pressure_ratio": mises, "first_yield_pressure_ratio_tresca": tresca,
                   "yield_speed": speed_at(mises * sy), "yield_speed_tresca": speed_at(tresca * sy)}
        if p_max >= mises * sy:
            notes.append(
                f"the peak pressure {p_max:.4g} Pa is above {mises:.3f} times the yield strength: body 1 yields "
                f"(first yield at {values['yield_speed']:.4g} m/s) and the impact is not elastic"
            )
    elastic_flat = flat and not (modulus_2 is not None and math.isinf(float(modulus_2)))
    if elastic_flat:
        E2 = _pos("modulus_1", modulus_1) if modulus_2 is None else _pos("modulus_2", modulus_2)
        nu2 = nu1 if poisson_2 is None else _nu(poisson_2)
        rho2 = rho1 if density_2 is None else _pos("density_2", density_2)
        mu2 = E2 / (2.0 * (1.0 + nu2))
        pulse = 4.5 * (0.4 * math.gamma(0.8) * math.gamma(1.5) / math.gamma(2.3)) * f_max**2 * v / dm
        radiated = _im_lamb_radiation(nu2) / (2.0 * math.pi * mu2 * math.sqrt(mu2 / rho2)) * pulse
        loss = radiated / (0.5 * m * v * v)
        values |= {"wave_loss_fraction": loss, "restitution_with_wave_loss": math.sqrt(max(1.0 - loss, 0.0))}
        if loss > 0.1:
            notes.append(f"the radiated share {loss:.3g} of the kinetic energy is not small: the estimate is first order")
    return Reference(
        name="hertz_impact", values=values,
        fields={"force": force, "approach": approach, "closing_speed": closing_speed},
        citation=_IM_CITE_HERTZ,
        validity=(
            "quasi-static Hertz impact: normal, frictionless, no adhesion, linear elastic, contact small against "
            f"both bodies (flagged above {HERTZ_CONTACT_RATIO_LIMIT}), contact time long against the wave transit "
            f"of the sphere (flagged below {HERTZ_IMPACT_MIN_TRANSITS} transits), weight small against the peak force"
        ),
        inputs={"speed": v, "radius_1": R1, "modulus_1": modulus_1, "poisson_1": nu1, "density_1": rho1,
                "radius_2": radius_2, "modulus_2": modulus_2, "poisson_2": poisson_2, "density_2": density_2,
                "yield_strength": yield_strength},
        notes=tuple(notes),
    )


def bouncing_ball(
    drop_height: float,
    restitution: float,
    *,
    gravity: float = STANDARD_GRAVITY,
    bounces: int = 5,
) -> Reference:
    """A body dropped from rest onto a fixed plane, rebounding with a constant coefficient of restitution e.

    ``drop_height`` h0 is the clearance under the body at release. With t0 = sqrt(2 h0/g) and v0 = sqrt(2 g h0):
    impact k (k = 1, 2, ...) happens at t_k = t0 (1 + 2 e (1 - e^(k-1))/(1 - e)) (t0 (2 k - 1) for e = 1) with
    speed e^(k-1) v0; the body leaves at e^k v0 and rises to h_k = e^(2k) h0 at t_k + e^k t0; each bounce keeps
    e^2 of the energy. For e < 1 the bounces end at ``rest_time`` = t0 (1 + e)/(1 - e) after a travelled
    ``total_distance`` = h0 (1 + e^2)/(1 - e^2). Values ``impact_time_k``, ``impact_speed_k``, ``apex_height_k``,
    ``apex_time_k`` for k = 1..``bounces``; fields ``height(t)``, ``velocity(t)`` (upward positive),
    ``impact_time(k)`` and ``apex_height(k)``. An elastic Hertz impact gives e = 1 (see ``hertz_impact``; the
    loss to waves in an elastic half-space is its ``wave_loss_fraction``).

    Source: Newton's law of restitution with uniform gravity (any dynamics text, e.g. Meriam & Kraige,
    Engineering Mechanics: Dynamics, the article on impact; Goldsmith, Impact (1960), ch. 2).
    Valid: impacts taken as instantaneous (a real contact lasts ``hertz_impact`` contact_time, which must be
    short against the flight time 2 e^k t0 and adds to each period), constant restitution, no air drag, no spin.
    """
    h0 = _pos("drop_height", drop_height)
    e = float(restitution)
    if not (math.isfinite(e) and 0.0 <= e <= 1.0):
        raise InputError(f"restitution must be in [0, 1], got {restitution}", code="bad_value")
    g = _pos("gravity", gravity)
    n = _dy_count("bounces", bounces)
    t0, v0 = math.sqrt(2.0 * h0 / g), math.sqrt(2.0 * g * h0)

    def _series(k):
        """Sum of e^j for j = 1..k-1 (the flights before impact k, in units of 2 t0)."""
        k = _arr(k)
        return k - 1.0 if e == 1.0 else e * (1.0 - e ** (k - 1.0)) / (1.0 - e)

    def impact_time(k):
        return t0 * (1.0 + 2.0 * _series(k))

    def apex_height(k):
        return h0 * e ** (2.0 * _arr(k))

    def _flight(t):
        """(number of impacts so far, time since the last one), and whether the body has come to rest."""
        t = _arr(t)
        x = np.maximum(t / t0 - 1.0, 0.0) / 2.0  # flights completed, as a sum of e^j
        if e == 1.0:
            k = np.floor(x) + 1.0
            still = np.zeros(t.shape, dtype=bool)
        elif e == 0.0:
            k, still = np.ones(t.shape), t >= t0
        else:
            arg = 1.0 - x * (1.0 - e) / e
            still = arg <= 0.0
            k = np.floor(np.log(np.where(still, 1.0, arg)) / math.log(e) + 1e-12) + 1.0
        k = np.where(t < t0, 0.0, k)
        return k, t - np.where(k > 0.0, impact_time(np.maximum(k, 1.0)), 0.0), still

    def height(t):
        t = _arr(t)
        k, tau, still = _flight(t)
        up = np.where(k > 0.0, e**k * v0, 0.0)
        z = np.where(k > 0.0, up * tau - 0.5 * g * tau**2, h0 - 0.5 * g * np.maximum(t, 0.0) ** 2)
        return np.where(still, 0.0, np.maximum(z, 0.0))

    def velocity(t):
        t = _arr(t)
        k, tau, still = _flight(t)
        w = np.where(k > 0.0, e**k * v0 - g * tau, -g * np.maximum(t, 0.0))
        return np.where(still, 0.0, w)

    values = {"first_impact_time": t0, "first_impact_speed": v0, "energy_kept_per_bounce": e * e,
              "rest_time": t0 * (1.0 + e) / (1.0 - e) if e < 1.0 else math.inf,
              "total_distance": h0 * (1.0 + e * e) / (1.0 - e * e) if e < 1.0 else math.inf}
    for k in range(1, n + 1):
        values |= {f"impact_time_{k}": float(impact_time(k)), f"impact_speed_{k}": e ** (k - 1) * v0,
                   f"apex_height_{k}": h0 * e ** (2 * k), f"apex_time_{k}": float(impact_time(k)) + e**k * t0}
    return Reference(
        name="bouncing_ball", values=values,
        fields={"height": height, "velocity": velocity, "impact_time": impact_time, "apex_height": apex_height},
        citation=(
            "Newton's law of restitution with uniform gravity (e.g. Meriam & Kraige, Engineering Mechanics: Dynamics, "
            "the article on impact; Goldsmith, W., Impact (1960), ch. 2)"
        ),
        validity="instantaneous impacts, constant coefficient of restitution, uniform gravity, no air drag, no spin",
        inputs={"drop_height": h0, "restitution": e, "gravity": g, "bounces": n},
    )


def sliding_block(
    speed: float,
    friction: float,
    *,
    slope_angle: float = 0.0,
    direction: Literal["down", "up"] = "down",
    gravity: float = STANDARD_GRAVITY,
    mass: float = 1.0,
    static_friction: float | None = None,
) -> Reference:
    """A block sliding on a plane with Coulomb friction, level or inclined at ``slope_angle`` (radians).

    The block starts with ``speed`` (0: released from rest) down or up the slope. With N = m g cos(theta) and
    the kinetic coefficient mu, the acceleration along the motion is g (sin(theta) - mu cos(theta)) going down
    and -g (sin(theta) + mu cos(theta)) going up. On a level plane it stops after ``stopping_distance`` =
    v^2 / (2 mu g) and ``stopping_time`` = v / (mu g). Going down a slope it stops after
    v^2 / (2 g (mu cos(theta) - sin(theta))) below the friction angle atan(mu), keeps its speed at the friction
    angle and speeds up above it. Going up it stops after v^2 / (2 g (sin(theta) + mu cos(theta))) and then
    holds if tan(theta) <= the static coefficient (default: the kinetic one), else slides back and passes its
    start at ``return_speed`` = v sqrt((sin - mu cos)/(sin + mu cos)). Released from rest it holds up to
    ``critical_angle`` = atan(static coefficient) and above it slides with g (sin(theta) - mu cos(theta)).
    Values: ``friction_angle``, ``critical_angle``, ``normal_force``, ``friction_force`` (while sliding),
    ``acceleration`` (along the first direction of motion; down the slope when released), ``stopping_distance``
    and ``stopping_time`` (inf when it never stops), ``holds`` (1 if it stays at rest once stopped or when
    released, else 0), ``friction_work`` up to the stop. Fields ``position(t)`` and ``velocity(t)`` along the
    slope, positive in the first direction of motion (down the slope when released from rest).

    Source: Coulomb's law of friction for a particle on an inclined plane (any mechanics text, e.g. Meriam &
    Kraige, Engineering Mechanics: Statics, the chapter on friction, and Dynamics, particle kinetics).
    Valid: rigid block that does not tip (the resultant stays inside the base), constant coefficients, rigid fixed
    plane, no air drag. A penalty or regularised friction law approaches the stop instead of reaching it.
    """
    v = _fin("speed", speed)
    if v < 0.0:
        raise InputError("speed must be zero or positive (use direction for the sense)", code="bad_value")
    mu = _fin("friction", friction)
    mu_s = mu if static_friction is None else _fin("static_friction", static_friction)
    if mu < 0.0 or mu_s < mu:
        raise InputError("friction must be zero or positive and static_friction not below it", code="bad_value")
    theta = _fin("slope_angle", slope_angle)
    if not (0.0 <= theta < 0.5 * math.pi):
        raise InputError("slope_angle must be in [0, pi/2) radians", code="bad_value")
    _choice("direction", direction, ("down", "up"))
    g = _pos("gravity", gravity)
    m = _pos("mass", mass)
    sin, cos = math.sin(theta), math.cos(theta)
    down = g * (sin - mu * cos)  # acceleration of a block sliding down, positive down the slope
    holds = math.tan(theta) <= mu_s
    moving = v > 0.0
    if not moving:
        first = 0.0 if holds else down
    else:
        first = down if direction == "down" else -g * (sin + mu * cos)
    stops = moving and first < 0.0
    t_stop = v / -first if stops else (0.0 if not moving and holds else math.inf)
    d_stop = v * v / (2.0 * -first) if stops else (0.0 if not moving and holds else math.inf)
    back = down if (stops and direction == "up" and not holds) else 0.0  # after the stop, towards the start

    def position(t):
        t = np.maximum(_arr(t), 0.0)
        if not stops:
            return v * t + 0.5 * first * t**2
        after = np.maximum(t - t_stop, 0.0)
        return np.where(t < t_stop, v * t + 0.5 * first * t**2, d_stop - 0.5 * back * after**2)

    def velocity(t):
        t = np.maximum(_arr(t), 0.0)
        if not stops:
            return v + first * t
        return np.where(t < t_stop, v + first * t, -back * np.maximum(t - t_stop, 0.0))

    normal = m * g * cos
    values = {
        "friction_angle": math.atan(mu), "critical_angle": math.atan(mu_s), "normal_force": normal,
        "friction_force": mu * normal, "acceleration": first, "stopping_distance": d_stop, "stopping_time": t_stop,
        "holds": 1.0 if holds else 0.0,
        "friction_work": 0.0 if mu == 0.0 else (mu * normal * d_stop if math.isfinite(d_stop) else math.inf),
    }
    if stops and direction == "up" and not holds:
        values["return_speed"] = v * math.sqrt((sin - mu * cos) / (sin + mu * cos))
    return Reference(
        name="sliding_block", values=values, fields={"position": position, "velocity": velocity},
        citation=(
            "Coulomb's law of friction for a particle on an inclined plane (e.g. Meriam & Kraige, Engineering "
            "Mechanics: Statics, the chapter on friction, and Dynamics, particle kinetics)"
        ),
        validity="rigid block that does not tip, constant friction coefficients, rigid fixed plane, no air drag",
        inputs={"speed": v, "friction": mu, "static_friction": mu_s, "slope_angle": theta, "direction": direction,
                "gravity": g, "mass": m},
    )


def _im_taylor_strain(q):
    """Compressive strain e = 1 - A0/A behind the plastic front from rho u^2 / Y = e^2 / (1 - e)."""
    q = _arr(q)
    return 2.0 * q / (q + np.sqrt(q * q + 4.0 * q) + (q == 0.0))


def _im_taylor_lengths(q0: float) -> tuple[float, float, float]:
    """(final length, undeformed length, duration sqrt(Y/rho)) over the first length, for q0 = rho U^2 / Y."""
    from scipy.integrate import quad

    e0 = float(_im_taylor_strain(q0))

    def rigid(e):
        return math.sqrt((1.0 - e0) / (1.0 - e)) * math.exp(0.5 * (1.0 / (1.0 - e) - 1.0 / (1.0 - e0)))

    plastic = quad(lambda e: rigid(e) * (2.0 - e) / (2.0 * (1.0 - e)), 0.0, e0, epsabs=1e-14, epsrel=1e-13)[0]
    time = quad(lambda e: rigid(e) * (2.0 - e) / (2.0 * (1.0 - e) ** 1.5), 0.0, e0, epsabs=1e-14, epsrel=1e-13)[0]
    return rigid(0.0) + plastic, rigid(0.0), time


def taylor_bar(length: float, density: float, yield_strength: float, speed: float) -> Reference:
    """Taylor's one-dimensional estimate of a flat-ended rod that hits a rigid wall and deforms plastically.

    Rigid-perfectly-plastic rod of first length L0, density rho, yield strength Y and speed U. A plastic front
    leaves the wall; behind it the material is at rest with area A = A0/(1 - e), ahead of it the rod is rigid
    and slowed by the yield stress. Mass and momentum across the front give rho u^2 / Y = e^2/(1 - e), and with
    rho x du/dt = -Y for the rigid part of length x: d ln x = (2 - e) de / (2 (1 - e)^2). Hence
        undeformed length  X / L0 = sqrt(1 - e0) exp(-e0 / (2 (1 - e0))),  e0^2/(1 - e0) = rho U^2 / Y
        final length       L1 = X + integral of x(e) (2 - e) / (2 (1 - e)) de over 0..e0
    Values: ``final_length``, ``final_length_ratio``, ``undeformed_length``, ``plastic_length``,
    ``initial_strain`` e0, ``dynamic_parameter`` rho U^2/Y, ``duration``, ``foot_area_ratio`` 1/(1 - e0) and
    ``foot_radius_ratio`` (poor: see below), ``taylor_formula_yield``: the yield strength Taylor's simple
    formula Y = rho U^2 (L0 - X) / (2 (L0 - L1) ln(L0/X)) (uniform deceleration) returns from these lengths,
    with its ratio to the true Y (0.96 at rho U^2/Y = 0.05, 0.86 at 1.15, 0.82 at 4), and
    ``final_length_wilkins_guinan`` = L0 (0.88 exp(-rho U^2 / (2 Y)) + 0.12), an empirical fit.
    Fields: ``length_ratio(dynamic_parameter)`` (L1/L0 for any rho U^2/Y) and ``area_ratio(distance)`` (A/A0
    along the final rod from the wall).

    Source: Taylor (1948) Proc. R. Soc. A 194:289-299 (theory); Whiffin (1948) same volume (tests); Wilkins &
    Guinan (1973) J. Appl. Phys. 44:1200-1206. Closed form derived again with SymPy and checked against a time
    integration of the rod.
    Valid: an estimate, not an exact solution: no elastic strain (so no rebound), no radial inertia, no
    hardening, no rate effect, flat rigid frictionless wall. Accuracy measured against this project's explicit
    engine for a copper rod at rho U^2/Y = 1.15: the final length is 0.7 to 0.8 % short of the perfectly plastic
    run and 3.5 % short of the run with the benchmark's hardening (100 MPa); the foot radius is 25 to 36 % too
    small and must not be used as a target.
    """
    L0 = _pos("length", length)
    rho = _pos("density", density)
    Y = _pos("yield_strength", yield_strength)
    U = _pos("speed", speed)
    q0 = rho * U * U / Y
    e0 = float(_im_taylor_strain(q0))
    total, rigid_part, time = _im_taylor_lengths(q0)
    simple = q0 * (1.0 - rigid_part) / (2.0 * (1.0 - total) * math.log(1.0 / rigid_part))

    def length_ratio(dynamic_parameter):
        return np.vectorize(lambda q: _im_taylor_lengths(float(q))[0] if q > 0 else 1.0)(_arr(dynamic_parameter))

    # the plastic zone from the wall outwards: strain e0 at the wall, falling to 0 where the rigid part begins
    grid = np.linspace(0.0, e0, 2001)
    x_of = np.sqrt((1.0 - e0) / (1.0 - grid)) * np.exp(0.5 * (1.0 / (1.0 - grid) - 1.0 / (1.0 - e0)))
    growth = x_of * (2.0 - grid) / (2.0 * (1.0 - grid))
    laid = np.concatenate([[0.0], np.cumsum(0.5 * (growth[1:] + growth[:-1]) * np.diff(grid))])
    from_wall = (laid[-1] - laid) * L0  # distance from the wall at which the strain is grid[i]

    def area_ratio(distance):
        d = _arr(distance)
        strain = np.interp(d, from_wall[::-1], grid[::-1], left=e0, right=0.0)
        return np.where((d < 0.0) | (d > total * L0), np.nan, 1.0 / (1.0 - strain))

    fraction = WILKINS_GUINAN_REAR_FRACTION
    values = {
        "dynamic_parameter": q0, "initial_strain": e0, "final_length": total * L0, "final_length_ratio": total,
        "undeformed_length": rigid_part * L0, "plastic_length": (total - rigid_part) * L0,
        "duration": time * L0 / math.sqrt(Y / rho), "foot_area_ratio": 1.0 / (1.0 - e0),
        "foot_radius_ratio": 1.0 / math.sqrt(1.0 - e0), "taylor_formula_yield": simple * Y,
        "taylor_formula_ratio": simple,
        "final_length_wilkins_guinan": L0 * ((1.0 - fraction) * math.exp(-0.5 * q0) + fraction),
    }
    return Reference(
        name="taylor_bar", values=values, fields={"length_ratio": length_ratio, "area_ratio": area_ratio},
        citation=_IM_CITE_TAYLOR,
        validity=(
            "an estimate: one-dimensional rigid-perfectly-plastic rod, no elastic strain, no radial inertia, no "
            "hardening, no rate effect, rigid frictionless wall; measured against this project's explicit engine "
            "(copper rod, rho U^2/Y = 1.15) the final length is 0.7 to 0.8 % short without hardening and 3.5 % "
            "short with 100 MPa linear hardening; the foot radius is 25 to 36 % too small and is not a target"
        ),
        inputs={"length": L0, "density": rho, "yield_strength": Y, "speed": U},
        notes=("an estimate with the stated accuracy, not a pass criterion to round-off",),
    )


# ---- IMPACT SECTION END ----
