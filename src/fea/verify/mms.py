"""Manufactured solutions for code verification of elasticity, heat conduction and thermoelasticity.

A manufactured solution is a chosen smooth field. SymPy derives everything that makes it an exact
solution of the governing equations (strain, stress, the body force or heat source, the traction or
heat flux on any plane); NumPy functions evaluate those at points. The mesh functions below turn a
field into the consistent nodal loads of a TET10 mesh and measure the error of a discrete solution, so a
solver builder can run a convergence study without help (Roache 2002, J. Fluids Eng. 124:4-10;
Salari & Knupp 2000, SAND2000-1444).

Equations (isotropic, small strain, SI):

* elasticity: div(sigma) + b = 0, sigma = lambda tr(eps) I + 2 mu eps - (3 lambda + 2 mu) alpha (T - T_ref) I,
  eps = (grad u + grad u^T) / 2; traction t = sigma n.
* heat: rho c dT/dt + div(q) = Q, q = -k grad T; the heat entering through a face with outward normal n
  is -q.n = k dT/dn.

Arrays follow ``fea.core.mesh`` and ``fea.core.results``: points (..., 3); strain and stress (..., 6) in
xx, yy, zz, xy, yz, zx order with tensor shear strain; structural dof = 3 * node + component; thermal
dof = node. Quadrature degrees are named constants below.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import cached_property
from typing import Any

import numpy as np
import sympy as sp

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.testing import BOX_FACES
from fea.fem.elemgeom import tet_geometry, tet_jacobian_det, tri_geometry
from fea.fem.shape import tet10_shape, tet_rule_degree, tri_rule_degree

__all__ = [
    "BODY_QUAD_DEGREE",
    "ERROR_QUAD_DEGREE",
    "SURFACE_QUAD_DEGREE",
    "X",
    "Y",
    "Z",
    "TIME",
    "ElasticField",
    "ThermalField",
    "body_force_vector",
    "composite_tet_rule",
    "elastic_field",
    "energy_error",
    "exponential_displacement",
    "exponential_temperature",
    "film_load_vector",
    "heat_flux_vector",
    "heat_source_vector",
    "l2_error",
    "max_error",
    "nodal_values",
    "polynomial_displacement",
    "polynomial_temperature",
    "thermal_field",
    "thermoelastic_field",
    "traction_vector",
    "trigonometric_displacement",
    "trigonometric_temperature",
    "vanishing_on_faces",
]

#: Coordinates and time used in every manufactured expression.
X, Y, Z = sp.symbols("x y z", real=True)
TIME = sp.Symbol("t", real=True)

#: Tetrahedron rule degree for body forces and heat sources (24 points, the highest available). The
#: integrand N_a * b is degree 2 + deg(b) on a straight TET10, so the load is exact when the derived body
#: force or heat source b is a polynomial of degree <= 4. With constant material coefficients that covers
#: a displacement or a steady temperature of degree <= 6 (the source is two degrees lower), the temperature
#: of a thermoelastic field up to degree 5 and a transient temperature up to degree 4. A coefficient that
#: varies in space raises the degree of the source (T = x^4 with k = 1 + x^4 has a source of degree 6), so
#: judge by the source expression, not by the field; a curved element adds its Jacobian on top.
BODY_QUAD_DEGREE = 6
#: Triangle rule degree for tractions and fluxes (16 points). Exact for N_a * t up to degree 6 in t.
SURFACE_QUAD_DEGREE = 8
#: Tetrahedron rule degree for error norms (24 points). The leading part of a TET10 interpolation or
#: solution error is cubic, so its square is degree 6 and this rule integrates it exactly; what remains is
#: O(h) relative to the norm (measured 0.28% at 4 elements per wavelength, 0.07% at 8). A degree-5 rule is
#: NOT enough: it misses the leading term (measured 7% low). ``refine=k`` repeats the rule on 8**k
#: sub-tetrahedra for a reference value.
ERROR_QUAD_DEGREE = 6
#: Elements mapped at a time, to bound memory (about 30 MB per chunk at 24 points).
CHUNK_ELEMENTS = 4096

_XYZ = (X, Y, Z)
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))


# =============================================================================== small helpers
def _q(value: float) -> sp.Expr:
    """An exact rational for a float parameter, so symbolic identities hold exactly (1e-3 -> 1/1000)."""
    return sp.nsimplify(float(value), rational=True)


def _scale(value: float, what: str) -> sp.Expr:
    """An exact rational for a length scale, which must be a positive finite number (it is divided by)."""
    v = float(value)
    if not (np.isfinite(v) and v > 0.0):
        raise InputError(f"{what} must be a positive finite number, got {v}", code="bad_value")
    return _q(v)


def _sym(value: Any) -> sp.Expr:
    """A SymPy expression from an expression, a number or text in x, y, z, t."""
    if isinstance(value, sp.Basic):
        return value
    if isinstance(value, str):
        return sp.sympify(value, locals={"x": X, "y": Y, "z": Z, "t": TIME})
    return sp.sympify(value)


def _vec(value: Any, what: str) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    items = tuple(_sym(v) for v in value)
    if len(items) != 3:
        raise InputError(f"{what} needs three components (x, y, z)", code="bad_field")
    return items  # type: ignore[return-value]


def _check_free(exprs: Sequence[sp.Expr], what: str, allowed: set[sp.Symbol]) -> None:
    for e in exprs:
        extra = {s for s in e.free_symbols if s not in allowed}
        if extra:
            raise InputError(
                f"{what} has symbols other than x, y, z, t: {sorted(map(str, extra))}",
                code="symbolic_field", hint="give numbers for the material constants to evaluate the field",
            )


def _lambdify(exprs: Sequence[sp.Expr], args: Sequence[sp.Symbol]) -> Callable[..., np.ndarray]:
    """NumPy function of ``args`` arrays returning (..., len(exprs)); constants are broadcast."""
    f = sp.lambdify(tuple(args), list(exprs), modules="numpy", cse=True)

    def g(*arrays: np.ndarray) -> np.ndarray:
        shape = np.broadcast(*arrays).shape
        out = f(*arrays)
        return np.stack([np.broadcast_to(np.asarray(o, dtype=np.float64), shape) for o in out], axis=-1)

    return g


def _points(x: Any) -> np.ndarray:
    p = np.asarray(x, dtype=np.float64)
    if p.shape[-1] != 3:
        raise InputError("points must have shape (..., 3)", code="bad_points")
    return p


def _normals(normal: Any, shape: tuple[int, ...]) -> np.ndarray:
    n = np.broadcast_to(np.asarray(normal, dtype=np.float64), shape + (3,))
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    if np.any(length == 0):
        raise InputError("a normal has zero length", code="bad_normal")
    return n / length


def _to_voigt(m: np.ndarray) -> np.ndarray:
    """(..., 3, 3) symmetric tensors -> (..., 6) in xx, yy, zz, xy, yz, zx order."""
    return np.stack([m[..., i, j] for i, j in _VOIGT], axis=-1)


def _from_voigt(v: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, yz, zx = (v[..., i] for i in range(6))
    return np.stack([np.stack([xx, xy, zx], -1), np.stack([xy, yy, yz], -1), np.stack([zx, yz, zz], -1)], -2)


# =============================================================================== field types
@dataclass(eq=False, frozen=True)
class ElasticField:
    """A manufactured displacement field with its exact strain, stress, body force and traction.

    Frozen: the strain, stress and body force are derived once from the displacement and the constants,
    so none of them can be reassigned afterwards (the derived matrices are immutable too). Build a new
    field for another displacement.
    """

    name: str
    displacement_expr: tuple[sp.Expr, sp.Expr, sp.Expr]
    youngs_modulus: Any
    poisson_ratio: Any
    expansion: Any = 0
    temperature_expr: sp.Expr | None = None
    reference_temperature: Any = 0
    gradient_expr: sp.Matrix = dc_field(init=False)  # du_i / dx_j
    strain_expr: sp.Matrix = dc_field(init=False)
    stress_expr: sp.Matrix = dc_field(init=False)
    body_force_expr: sp.Matrix = dc_field(init=False)

    def __post_init__(self) -> None:
        E, nu = _sym(self.youngs_modulus), _sym(self.poisson_ratio)
        u = sp.Matrix(self.displacement_expr)
        grad = u.jacobian(sp.Matrix(_XYZ))
        eps = (grad + grad.T) / 2
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        sigma = lam * eps.trace() * sp.eye(3) + 2 * mu * eps
        if self.temperature_expr is not None:
            sigma -= (3 * lam + 2 * mu) * _sym(self.expansion) * (self.temperature_expr - _sym(self.reference_temperature)) * sp.eye(3)
        body = -sp.Matrix([sum(sp.diff(sigma[i, j], _XYZ[j]) for j in range(3)) for i in range(3)])
        derived = {"displacement_expr": tuple(self.displacement_expr), "gradient_expr": grad, "strain_expr": eps,
                   "stress_expr": sigma, "body_force_expr": body}
        for key, value in derived.items():  # the class is frozen: set the derived fields once, as immutable matrices
            object.__setattr__(self, key, value if isinstance(value, tuple) else sp.ImmutableMatrix(value))

    # ------------------------------------------------------------- symbolic
    @property
    def lame(self) -> tuple[sp.Expr, sp.Expr]:
        """(lambda, mu) as SymPy expressions."""
        E, nu = _sym(self.youngs_modulus), _sym(self.poisson_ratio)
        return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))

    def traction_expr(self, normal: Sequence[Any]) -> sp.Matrix:
        """Traction sigma n on a plane with the given (not necessarily unit) normal, as SymPy."""
        n = sp.Matrix([_sym(c) for c in normal])
        return self.stress_expr * n / sp.sqrt((n.T * n)[0])

    def equilibrium_residual(self) -> sp.Matrix:
        """div(sigma) + b, simplified; zero for a correct derivation."""
        div = sp.Matrix([sum(sp.diff(self.stress_expr[i, j], _XYZ[j]) for j in range(3)) for i in range(3)])
        return sp.simplify(div + self.body_force_expr)

    # -------------------------------------------------------------- numeric
    @cached_property
    def _numeric(self) -> dict[str, Callable[..., np.ndarray]]:
        exprs = {
            "u": list(self.displacement_expr),
            "grad": list(self.gradient_expr),
            "eps": [self.strain_expr[i, j] for i, j in _VOIGT],
            "sig": [self.stress_expr[i, j] for i, j in _VOIGT],
            "b": list(self.body_force_expr),
        }
        if self.temperature_expr is not None:
            exprs["T"] = [self.temperature_expr]
        for key, e in exprs.items():
            _check_free(e, f"the {self.name or 'elastic'} field ({key})", set(_XYZ))
        return {k: _lambdify(e, _XYZ) for k, e in exprs.items()}

    def _eval(self, key: str, x: Any) -> np.ndarray:
        p = _points(x)
        return self._numeric[key](p[..., 0], p[..., 1], p[..., 2])

    def displacement(self, x: Any) -> np.ndarray:
        """Displacement (..., 3) in m at points (..., 3)."""
        return self._eval("u", x)

    def gradient(self, x: Any) -> np.ndarray:
        """Displacement gradient du_i/dx_j, (..., 3, 3)."""
        g = self._eval("grad", x)
        return g.reshape(g.shape[:-1] + (3, 3))

    def strain(self, x: Any) -> np.ndarray:
        """Total strain (..., 6), tensor shear components."""
        return self._eval("eps", x)

    def stress(self, x: Any) -> np.ndarray:
        """Stress (..., 6) in Pa."""
        return self._eval("sig", x)

    def body_force(self, x: Any) -> np.ndarray:
        """Body force per unit volume (..., 3) in N/m^3 that makes the field an exact solution."""
        return self._eval("b", x)

    def traction(self, x: Any, normal: Any) -> np.ndarray:
        """Traction sigma n (..., 3) in Pa on planes with the given normals (normalised here)."""
        s = _from_voigt(self.stress(x))
        n = _normals(normal, s.shape[:-2])
        return np.einsum("...ij,...j->...i", s, n)

    def temperature(self, x: Any) -> np.ndarray:
        """Temperature (...) in K of a thermoelastic field."""
        if self.temperature_expr is None:
            raise InputError("this elastic field has no temperature", code="no_temperature")
        return self._eval("T", x)[..., 0]

    def values(self, x: Any) -> np.ndarray:
        """The primary unknown at points: the displacement."""
        return self.displacement(x)

    def lame_numbers(self) -> tuple[float, float]:
        lam, mu = self.lame
        _check_free([lam, mu], "the material constants", set())
        return float(lam), float(mu)


@dataclass(eq=False, frozen=True)
class ThermalField:
    """A manufactured temperature field with its exact gradient, heat flux and heat source.

    Frozen: the gradient, flux and source are derived once from the temperature and the constants, so
    none of them can be reassigned afterwards. Build a new field for another temperature.
    """

    name: str
    temperature_expr: sp.Expr
    conductivity: Any
    heat_capacity: Any = 0  # rho * c in J/(m^3 K); used only when the field depends on time t
    gradient_expr: sp.Matrix = dc_field(init=False)
    flux_expr: sp.Matrix = dc_field(init=False)
    source_expr: sp.Expr = dc_field(init=False)

    def __post_init__(self) -> None:
        k = _sym(self.conductivity)
        temp = _sym(self.temperature_expr)
        gradient = sp.ImmutableMatrix([sp.diff(temp, s) for s in _XYZ])
        flux = sp.ImmutableMatrix(-k * gradient)
        source = sum(sp.diff(flux[i], _XYZ[i]) for i in range(3))
        if temp.has(TIME):
            source += _sym(self.heat_capacity) * sp.diff(temp, TIME)
        derived = {"temperature_expr": temp, "gradient_expr": gradient, "flux_expr": flux, "source_expr": source}
        for key, value in derived.items():  # the class is frozen: set the derived fields once
            object.__setattr__(self, key, value)

    @property
    def transient(self) -> bool:
        return bool(self.temperature_expr.has(TIME))

    def balance_residual(self) -> sp.Expr:
        """rho c dT/dt + div(q) - Q, simplified; zero for a correct derivation."""
        div = sum(sp.diff(self.flux_expr[i], _XYZ[i]) for i in range(3))
        rate = _sym(self.heat_capacity) * sp.diff(self.temperature_expr, TIME)
        return sp.simplify(rate + div - self.source_expr)

    @cached_property
    def _numeric(self) -> dict[str, Callable[..., np.ndarray]]:
        exprs = {
            "T": [self.temperature_expr],
            "grad": list(self.gradient_expr),
            "q": list(self.flux_expr),
            "Q": [self.source_expr],
            "k": [_sym(self.conductivity)],
        }
        args = (*_XYZ, TIME)
        for key, e in exprs.items():
            _check_free(e, f"the {self.name or 'thermal'} field ({key})", set(args))
        return {k: _lambdify(e, args) for k, e in exprs.items()}

    def _eval(self, key: str, x: Any, t: float) -> np.ndarray:
        p = _points(x)
        return self._numeric[key](p[..., 0], p[..., 1], p[..., 2], np.float64(t))

    def temperature(self, x: Any, t: float = 0.0) -> np.ndarray:
        """Temperature (...) in K."""
        return self._eval("T", x, t)[..., 0]

    def gradient(self, x: Any, t: float = 0.0) -> np.ndarray:
        """Temperature gradient (..., 3) in K/m."""
        return self._eval("grad", x, t)

    def heat_flux(self, x: Any, t: float = 0.0) -> np.ndarray:
        """Heat flux q = -k grad T (..., 3) in W/m^2."""
        return self._eval("q", x, t)

    def heat_source(self, x: Any, t: float = 0.0) -> np.ndarray:
        """Volumetric heat source Q (...) in W/m^3 that makes the field an exact solution."""
        return self._eval("Q", x, t)[..., 0]

    def conductivity_at(self, x: Any, t: float = 0.0) -> np.ndarray:
        return self._eval("k", x, t)[..., 0]

    def flux_in(self, x: Any, normal: Any, t: float = 0.0) -> np.ndarray:
        """Heat flux entering through planes with outward normal n: -q.n = k dT/dn, in W/m^2."""
        q = self.heat_flux(x, t)
        n = _normals(normal, q.shape[:-1])
        return -np.einsum("...i,...i->...", q, n)

    def film_ambient(self, x: Any, normal: Any, film_coefficient: float, t: float = 0.0) -> np.ndarray:
        """Ambient temperature that makes a film condition -k dT/dn = h (T - T_amb) exact, in K."""
        h = float(film_coefficient)
        if not h > 0:
            raise InputError("the film coefficient must be positive", code="bad_value")
        return self.temperature(x, t) + self.flux_in(x, normal, t) / h

    def values(self, x: Any, t: float = 0.0) -> np.ndarray:
        """The primary unknown at points: the temperature."""
        return self.temperature(x, t)


# =============================================================================== builders
def _material_constants(material: Material | None, **given: Any) -> dict[str, Any]:
    names = {
        "youngs_modulus": "youngs_modulus", "poisson_ratio": "poisson_ratio", "expansion": "thermal_expansion",
        "conductivity": "conductivity", "heat_capacity": None,
    }
    out: dict[str, Any] = {}
    for key, value in given.items():
        if value is None and material is not None:
            if key == "heat_capacity":
                value = (material.density * material.specific_heat) if material.specific_heat else None
            else:
                value = getattr(material, names[key])
        out[key] = value
    return out


def elastic_field(
    displacement: Sequence[Any],
    material: Material | None = None,
    *,
    youngs_modulus: Any = None,
    poisson_ratio: Any = None,
    name: str = "",
) -> ElasticField:
    """An isothermal manufactured elastic field from three displacement expressions in x, y, z.

    Constants come from ``material`` unless given; they may be SymPy symbols for symbolic checks.
    """
    c = _material_constants(material, youngs_modulus=youngs_modulus, poisson_ratio=poisson_ratio)
    if c["youngs_modulus"] is None or c["poisson_ratio"] is None:
        raise InputError("give a material or youngs_modulus and poisson_ratio", code="missing_material")
    u = _vec(displacement, "the displacement")
    return ElasticField(name=name or "elastic", displacement_expr=u, youngs_modulus=c["youngs_modulus"],
                        poisson_ratio=c["poisson_ratio"])


def thermoelastic_field(
    displacement: Sequence[Any],
    temperature: Any,
    material: Material | None = None,
    *,
    youngs_modulus: Any = None,
    poisson_ratio: Any = None,
    expansion: Any = None,
    reference_temperature: Any = None,
    conductivity: Any = None,
    name: str = "",
) -> ElasticField:
    """A manufactured elastic field loaded by a given temperature field (one-way thermal stress).

    The stress includes -(3 lambda + 2 mu) alpha (T - T_ref) I, so the body force and tractions make the
    pair exact for a solver that applies the thermal strain itself. ``reference_temperature`` defaults to
    the material's. The matching heat-conduction field is ``thermal_field(temperature, material)``.
    """
    c = _material_constants(material, youngs_modulus=youngs_modulus, poisson_ratio=poisson_ratio,
                            expansion=expansion, conductivity=conductivity)
    if None in (c["youngs_modulus"], c["poisson_ratio"], c["expansion"]):
        raise InputError("give a material with thermal expansion, or youngs_modulus, poisson_ratio and expansion",
                         code="missing_material")
    t_ref = reference_temperature
    if t_ref is None:
        t_ref = material.reference_temperature if material is not None else 0.0
    u = _vec(displacement, "the displacement")
    temp = _sym(temperature)
    return ElasticField(
        name=name or "thermoelastic", displacement_expr=u, youngs_modulus=c["youngs_modulus"],
        poisson_ratio=c["poisson_ratio"], expansion=c["expansion"], temperature_expr=temp,
        reference_temperature=t_ref,
    )


def thermal_field(
    temperature: Any,
    material: Material | None = None,
    *,
    conductivity: Any = None,
    heat_capacity: Any = None,
    name: str = "",
) -> ThermalField:
    """A manufactured heat-conduction field from a temperature expression in x, y, z (and t if transient).

    ``conductivity`` may be an expression in x, y, z for a spatially varying k. ``heat_capacity`` is
    rho * c, needed only when the temperature depends on time.
    """
    c = _material_constants(material, conductivity=conductivity, heat_capacity=heat_capacity)
    if c["conductivity"] is None:
        raise InputError("give a material with conductivity, or conductivity", code="missing_material")
    temp = _sym(temperature)
    if temp.has(TIME) and c["heat_capacity"] is None:
        raise InputError("a time-dependent field needs heat_capacity (rho * c)", code="missing_material")
    return ThermalField(name=name or "thermal", temperature_expr=temp, conductivity=c["conductivity"],
                        heat_capacity=c["heat_capacity"] if c["heat_capacity"] is not None else 0)


# =============================================================================== field library
def _coefficients(n: int, seed: int) -> np.ndarray:
    """Deterministic integer coefficients in [-1000, 1000]: thousandths, exact as rationals."""
    return np.round(np.random.default_rng(seed).uniform(-1.0, 1.0, n) * 1000).astype(int)  # thousandths


def _monomials(degree: int, length: float) -> list[sp.Expr]:
    scale = _scale(length, "length")
    s = [X / scale, Y / scale, Z / scale]
    return [s[0] ** i * s[1] ** j * s[2] ** k
            for i in range(degree + 1) for j in range(degree + 1 - i) for k in range(degree + 1 - i - j)]


def polynomial_displacement(degree: int = 2, *, amplitude: float = 1e-3, length: float = 1.0,
                            seed: int = 0) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """A complete polynomial displacement of the given degree with fixed pseudo-random coefficients.

    Degree 1 is the linear patch-test field (zero body force); degree 2 is represented exactly by TET10
    elements with straight sides, so a correct solver reproduces it to round-off there (a quadratic patch
    test with a constant body force). A curved element maps a quadratic in x, y, z to a higher degree in
    its own coordinates and does not contain it.
    """
    if degree < 0:
        raise InputError("degree must be non-negative", code="bad_value")
    mono = _monomials(int(degree), float(length))
    coef = _coefficients(3 * len(mono), seed).reshape(3, len(mono))
    return tuple(_q(amplitude) * sum(sp.Rational(int(c), 1000) * m for c, m in zip(row, mono, strict=True))
                 for row in coef)  # type: ignore[return-value]


def trigonometric_displacement(*, amplitude: float = 1e-3, wavelength: float = 1.0,
                               decay_length: float = 1.0) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """A smooth trigonometric-exponential displacement no finite element space contains (review-07 s3.3).

    u = A [sin(kx + 0.3) cos(ky) e^(z/L), cos(kx) sin(ky + 0.7) e^(-z/L), sin(kx + 0.2) sin(ky) cos(kz)],
    k = 2 pi / wavelength. Choose the wavelength so the coarsest mesh has 2-3 elements per wavelength.
    """
    k = 2 * sp.pi / _scale(wavelength, "wavelength")
    L = _scale(decay_length, "decay_length")
    A = _q(amplitude)
    return (
        A * sp.sin(k * X + _q(0.3)) * sp.cos(k * Y) * sp.exp(Z / L),
        A * sp.cos(k * X) * sp.sin(k * Y + _q(0.7)) * sp.exp(-Z / L),
        A * sp.sin(k * X + _q(0.2)) * sp.sin(k * Y) * sp.cos(k * Z),
    )


def exponential_displacement(*, amplitude: float = 1e-3, length: float = 1.0) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """A smooth exponential displacement with every component coupled to every coordinate."""
    A, L = _q(amplitude), _scale(length, "length")
    return (
        A * sp.exp((X + _q(0.5) * Y - _q(0.2) * Z) / L),
        A * sp.exp((_q(-0.4) * X + Y + _q(0.3) * Z) / L),
        A * sp.exp((_q(0.25) * X - _q(0.6) * Y - Z) / L),
    )


def polynomial_temperature(degree: int = 2, *, amplitude: float = 10.0, length: float = 1.0, offset: float = 293.15,
                           seed: int = 1) -> sp.Expr:
    """A complete polynomial temperature in K; degree <= 2 is represented exactly by TET10 elements with
    straight sides (not by curved ones, whose mapping raises the degree)."""
    if degree < 0:
        raise InputError("degree must be non-negative", code="bad_value")
    mono = _monomials(int(degree), float(length))
    coef = _coefficients(len(mono), seed)
    return _q(offset) + _q(amplitude) * sum(sp.Rational(int(c), 1000) * m for c, m in zip(coef, mono, strict=True))


def trigonometric_temperature(*, amplitude: float = 10.0, wavelength: float = 1.0, offset: float = 293.15) -> sp.Expr:
    """A smooth temperature T = T0 + A sin(kx + 0.3) cos(ky - 0.4) sin(kz + 0.5) in K, k = 2 pi / wavelength."""
    k = 2 * sp.pi / _scale(wavelength, "wavelength")
    return _q(offset) + _q(amplitude) * (
        sp.sin(k * X + _q(0.3)) * sp.cos(k * Y - _q(0.4)) * sp.sin(k * Z + _q(0.5))
    )


def exponential_temperature(*, amplitude: float = 10.0, length: float = 1.0, offset: float = 293.15) -> sp.Expr:
    """A smooth temperature T = T0 + A exp((x - 0.5 y + 0.3 z) / L) in K."""
    return _q(offset) + _q(amplitude) * sp.exp((X - _q(0.5) * Y + _q(0.3) * Z) / _scale(length, "length"))


def vanishing_on_faces(expr: Any, faces: Sequence[str], *, size: Sequence[float] = (1.0, 1.0, 1.0),
                       origin: Sequence[float] = (0.0, 0.0, 0.0)) -> Any:
    """Multiply a field (scalar or 3-tuple) by factors that vanish on chosen planes of a box.

    ``faces`` uses the names of ``fea.core.testing.BOX_FACES`` ("x0", "x1", "y0", "y1", "z0", "z1"), so
    the field is zero there and a solver can clamp those faces of ``box_mesh(size, origin=origin)``.
    """
    factor = sp.Integer(1)
    for face in faces:
        if face not in BOX_FACES:
            raise InputError(f"unknown face '{face}'", code="bad_face", hint=f"use one of {', '.join(BOX_FACES)}")
        axis = "xyz".index(face[0])
        lo, length = float(origin[axis]), float(size[axis])
        s = (_XYZ[axis] - _q(lo)) / _scale(length, f"the box size along {face[0]}")
        factor *= s if face[1] == "0" else (1 - s)
    if isinstance(expr, (tuple, list)):
        return tuple(_sym(e) * factor for e in expr)
    return _sym(expr) * factor


# =============================================================================== mesh evaluation
Field = ElasticField | ThermalField | Callable[[np.ndarray], np.ndarray]


def _field_values(field: Field, x: np.ndarray, t: float) -> np.ndarray:
    if isinstance(field, ThermalField):
        return field.temperature(x, t)
    if isinstance(field, ElasticField):
        return field.displacement(x)
    if callable(field):
        return np.asarray(field(x), dtype=np.float64)
    raise InputError("the field must be an ElasticField, a ThermalField or a function of points", code="bad_field")


def nodal_values(mesh: Mesh, field: Field, t: float = 0.0) -> np.ndarray:
    """Exact field values at every node: (n_nodes, 3) displacement or (n_nodes,) temperature.

    These are the Dirichlet values (corner and mid-edge nodes alike) and the TET10 interpolant.
    """
    return _field_values(field, mesh.nodes, t)


def _tet_chunks(mesh: Mesh) -> Any:
    for start in range(0, mesh.n_tets, CHUNK_ELEMENTS):
        yield np.arange(start, min(start + CHUNK_ELEMENTS, mesh.n_tets))


def _scatter(n: int, index: np.ndarray, contrib: np.ndarray) -> np.ndarray:
    return np.bincount(index.ravel(), weights=contrib.ravel(), minlength=n)


def body_force_vector(mesh: Mesh, field: ElasticField | ThermalField, *, degree: int = BODY_QUAD_DEGREE,
                      t: float = 0.0) -> np.ndarray:
    """Consistent nodal load of the manufactured body force (N, (3 n_nodes,)) or heat source (W, (n_nodes,)).

    f_a = integral of N_a b dV over every tetrahedron, by a tetrahedron rule exact to ``degree``.
    """
    points, weights = tet_rule_degree(degree)
    N = tet10_shape(points)
    thermal = isinstance(field, ThermalField)
    if not thermal and not isinstance(field, ElasticField):
        raise InputError("body_force_vector needs an ElasticField or a ThermalField", code="bad_field")
    out = np.zeros(mesh.n_nodes if thermal else mesh.n_dof)
    for idx in _tet_chunks(mesh):
        tets = mesh.tets[idx]
        wdet, xq = tet_jacobian_det(mesh.nodes, tets, points, weights)
        if thermal:
            q = field.heat_source(xq, t)  # (ne, nq)
            out += _scatter(mesh.n_nodes, tets, np.einsum("eq,qa,eq->ea", wdet, N, q))
        else:
            b = field.body_force(xq)  # (ne, nq, 3)
            dof = 3 * tets[:, :, None].astype(np.int64) + np.arange(3)
            out += _scatter(mesh.n_dof, dof, np.einsum("eq,qa,eqi->eai", wdet, N, b))
    return out


def heat_source_vector(mesh: Mesh, field: ThermalField, *, degree: int = BODY_QUAD_DEGREE, t: float = 0.0) -> np.ndarray:
    """Consistent nodal heat load of the manufactured source, (n_nodes,) in W."""
    if not isinstance(field, ThermalField):
        raise InputError("heat_source_vector needs a ThermalField", code="bad_field")
    return body_force_vector(mesh, field, degree=degree, t=t)


def _surface(mesh: Mesh, face_ids: Any, degree: int):
    tri_idx = mesh.face_tris(face_ids)
    points, weights = tri_rule_degree(degree)
    for start in range(0, len(tri_idx), CHUNK_ELEMENTS):
        tris = mesh.tris[tri_idx[start:start + CHUNK_ELEMENTS]]
        N, wdA, normal, xq = tri_geometry(mesh.nodes, tris, points, weights)
        yield tris, N, wdA, normal, xq


def traction_vector(mesh: Mesh, face_ids: Any, field: ElasticField | ThermalField, *,
                    degree: int = SURFACE_QUAD_DEGREE, t: float = 0.0) -> np.ndarray:
    """Consistent nodal load of the exact traction sigma n on CAD faces, (3 n_nodes,) in N.

    The normal is the outward normal of each boundary triangle at each quadrature point, so curved
    faces are handled. For a ThermalField this returns the entering heat flux load (see heat_flux_vector).
    """
    if isinstance(field, ThermalField):
        return heat_flux_vector(mesh, face_ids, field, degree=degree, t=t)
    if not isinstance(field, ElasticField):
        raise InputError("traction_vector needs an ElasticField", code="bad_field")
    out = np.zeros(mesh.n_dof)
    for tris, N, wdA, normal, xq in _surface(mesh, face_ids, degree):
        tr = field.traction(xq, normal)  # (nt, nq, 3)
        dof = 3 * tris[:, :, None].astype(np.int64) + np.arange(3)
        out += _scatter(mesh.n_dof, dof, np.einsum("tq,qa,tqi->tai", wdA, N, tr))
    return out


def heat_flux_vector(mesh: Mesh, face_ids: Any, field: ThermalField, *, degree: int = SURFACE_QUAD_DEGREE,
                     t: float = 0.0) -> np.ndarray:
    """Consistent nodal load of the exact entering heat flux k dT/dn on CAD faces, (n_nodes,) in W."""
    if not isinstance(field, ThermalField):
        raise InputError("heat_flux_vector needs a ThermalField", code="bad_field")
    out = np.zeros(mesh.n_nodes)
    for tris, N, wdA, normal, xq in _surface(mesh, face_ids, degree):
        g = field.flux_in(xq, normal, t)  # (nt, nq)
        out += _scatter(mesh.n_nodes, tris, np.einsum("tq,qa,tq->ta", wdA, N, g))
    return out


def film_load_vector(mesh: Mesh, face_ids: Any, field: ThermalField, film_coefficient: float, *,
                     degree: int = SURFACE_QUAD_DEGREE, t: float = 0.0) -> np.ndarray:
    """Nodal load h * T_amb of a film condition whose ambient makes the field exact, (n_nodes,) in W.

    The solver adds its own film matrix (integral of h N_a N_b dA); with this load the pair is exact.
    """
    if not isinstance(field, ThermalField):
        raise InputError("film_load_vector needs a ThermalField", code="bad_field")
    out = np.zeros(mesh.n_nodes)
    h = float(film_coefficient)
    for tris, N, wdA, normal, xq in _surface(mesh, face_ids, degree):
        amb = field.film_ambient(xq, normal, h, t)
        out += _scatter(mesh.n_nodes, tris, np.einsum("tq,qa,tq->ta", wdA, N, h * amb))
    return out


# =============================================================================== error norms
def _discrete(mesh: Mesh, u_h: Any, field: Field) -> np.ndarray:
    u = np.asarray(u_h, dtype=np.float64)
    if isinstance(field, ThermalField):
        if u.shape != (mesh.n_nodes,):
            raise InputError(f"the temperature must have shape ({mesh.n_nodes},)", code="bad_solution")
        return u[:, None]
    if isinstance(field, ElasticField):
        # node-major only: a (3, n_nodes) array has the right number of entries and the wrong order
        if u.shape not in ((mesh.n_dof,), (mesh.n_nodes, 3)):
            raise InputError(
                f"the displacement must have shape ({mesh.n_dof},) (dof = 3 * node + component) or "
                f"({mesh.n_nodes}, 3), got {u.shape}", code="bad_solution",
            )
        return u.reshape(mesh.n_nodes, 3)
    if u.ndim == 1 and u.size and u.size % mesh.n_nodes == 0:
        return u.reshape(mesh.n_nodes, -1)
    if u.ndim == 2 and u.shape[0] == mesh.n_nodes:
        return u
    raise InputError(
        f"the nodal values must have shape ({mesh.n_nodes},), ({mesh.n_nodes}, k) or, flat, ({mesh.n_nodes} * k,) "
        f"with the node index first, got {u.shape}", code="bad_solution",
    )


def _exact(field: Field, xq: np.ndarray, t: float, components: int | None = None) -> np.ndarray:
    """Exact values (..., k) at points (..., 3); with ``components`` the count k must equal it.

    Without that check a one-component nodal array and a three-component field would broadcast against
    each other and give a number that means nothing.
    """
    v = _field_values(field, xq, t)
    v = v[..., None] if v.ndim == xq.ndim - 1 else v
    if v.shape[:-1] != xq.shape[:-1] or (components is not None and v.shape[-1] != components):
        raise InputError(
            f"the field returns values of shape {v.shape} at points of shape {xq.shape}; the nodal values have "
            f"{components} component(s) per node", code="bad_field",
        )
    return v


# Corners of the eight children of the midpoint subdivision of the reference tetrahedron.
_REF = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float64)
_MID = {(a, b): 0.5 * (_REF[a] + _REF[b]) for a in range(4) for b in range(a + 1, 4)}
_CHILDREN = [
    (_REF[0], _MID[0, 1], _MID[0, 2], _MID[0, 3]), (_MID[0, 1], _REF[1], _MID[1, 2], _MID[1, 3]),
    (_MID[0, 2], _MID[1, 2], _REF[2], _MID[2, 3]), (_MID[0, 3], _MID[1, 3], _MID[2, 3], _REF[3]),
    (_MID[0, 1], _MID[0, 2], _MID[0, 3], _MID[1, 3]), (_MID[0, 1], _MID[0, 2], _MID[1, 2], _MID[1, 3]),
    (_MID[0, 2], _MID[0, 3], _MID[1, 3], _MID[2, 3]), (_MID[0, 2], _MID[1, 2], _MID[1, 3], _MID[2, 3]),
]


def composite_tet_rule(degree: int, refine: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The degree-``degree`` rule repeated on 8**refine sub-tetrahedra of the reference element."""
    points, weights = tet_rule_degree(degree)
    for _ in range(int(refine)):
        pts, wts = [], []
        for c in _CHILDREN:
            a = np.column_stack([c[1] - c[0], c[2] - c[0], c[3] - c[0]])
            pts.append(c[0] + points @ a.T)
            wts.append(weights * abs(np.linalg.det(a)))
        points, weights = np.vstack(pts), np.concatenate(wts)
    return points, weights


def _quadrature(mesh: Mesh, degree: int, gradients: bool = True, refine: int = 0):
    points, weights = composite_tet_rule(degree, refine)
    N = tet10_shape(points)
    for idx in _tet_chunks(mesh):
        tets = mesh.tets[idx]
        if gradients:
            dN_dx, wdet, xq = tet_geometry(mesh.nodes, tets, points, weights)
        else:
            dN_dx = None
            wdet, xq = tet_jacobian_det(mesh.nodes, tets, points, weights)
        yield idx, tets, N, dN_dx, wdet, xq


def l2_error(mesh: Mesh, u_h: Any, field: Field, *, degree: int = ERROR_QUAD_DEGREE, refine: int = 0,
             relative: bool = False, t: float = 0.0) -> float:
    """L2 norm of u_h - u over the mesh, sqrt(integral |u_h - u|^2 dV); u_h is the TET10 interpolant of nodal values.

    Units: m^(5/2) for displacement, K m^(3/2) for temperature; ``relative`` divides by the L2 norm of u
    (InputError when that is zero).
    """
    uh = _discrete(mesh, u_h, field)
    err2 = norm2 = 0.0
    for _, tets, N, _, wdet, xq in _quadrature(mesh, degree, gradients=False, refine=refine):
        uq = np.einsum("qa,eai->eqi", N, uh[tets])
        ex = _exact(field, xq, t, uh.shape[1])
        err2 += float(np.einsum("eq,eqi->", wdet, (uq - ex) ** 2))
        norm2 += float(np.einsum("eq,eqi->", wdet, ex**2))
    return _relative(np.sqrt(err2), np.sqrt(norm2), "L2 norm") if relative else float(np.sqrt(err2))


def _relative(error: float, reference: float, what: str) -> float:
    """error / reference, refusing a zero reference (a relative error of a zero field is undefined)."""
    if reference == 0.0:
        raise InputError(
            f"the {what} of the exact field is zero, so a relative error is undefined", code="zero_reference",
            hint="use relative=False, or a field that is not identically zero (for the energy norm: not a "
                 "uniform temperature or a rigid motion)",
        )
    return float(error / reference)


def _materials_by_tet(mesh: Mesh, material: Material | Mapping[int, Material] | None) -> dict[int, Material] | None:
    if material is None:
        return None
    if isinstance(material, Material):
        return {int(b): material for b in mesh.body_ids()}
    missing = [int(b) for b in mesh.body_ids() if int(b) not in material]
    if missing:
        raise InputError(f"no material for body(ies) {missing}", code="missing_material")
    return {int(b): material[int(b)] for b in mesh.body_ids()}


def energy_error(mesh: Mesh, u_h: Any, field: ElasticField | ThermalField,
                 material: Material | Mapping[int, Material] | None = None, *, degree: int = ERROR_QUAD_DEGREE,
                 refine: int = 0, relative: bool = False, t: float = 0.0) -> float:
    """Energy norm of the error: sqrt(integral (eps_h - eps) : C : (eps_h - eps) dV), or sqrt(integral k |grad e|^2).

    ``material`` (one, or a dict by body id) gives C or k; without it the field's own constants are used.
    Thermal strain cancels in the difference, so a thermoelastic field uses the same norm. ``relative``
    divides by the energy norm of the exact field (InputError when that is zero: a uniform temperature or
    a rigid motion). Units: sqrt(J) for elasticity, sqrt(W K) for heat.
    """
    thermal = isinstance(field, ThermalField)
    if not thermal and not isinstance(field, ElasticField):
        raise InputError("energy_error needs an ElasticField or a ThermalField", code="bad_field")
    uh = _discrete(mesh, u_h, field)
    mats = _materials_by_tet(mesh, material)
    err2 = norm2 = 0.0
    for idx, tets, _, dN_dx, wdet, xq in _quadrature(mesh, degree, refine=refine):
        grad_h = np.einsum("eqaj,eai->eqij", dN_dx, uh[tets])
        if thermal:
            g = field.gradient(xq, t)[..., None, :]  # (ne, nq, 1, 3)
            if mats is None:
                k = field.conductivity_at(xq, t)
            else:
                k = np.broadcast_to(np.array([_conductivity(mats[int(b)]) for b in mesh.tet_body[idx]])[:, None], wdet.shape)
            err2 += float(np.einsum("eq,eq,eqij->", wdet, k, (grad_h - g) ** 2))
            norm2 += float(np.einsum("eq,eq,eqij->", wdet, k, g**2))
            continue
        g = field.gradient(xq)
        if mats is None:
            lam_v, mu_v = field.lame_numbers()
            lam, mu = np.full(len(idx), lam_v), np.full(len(idx), mu_v)
        else:
            lam = np.array([mats[int(b)].lame_lambda for b in mesh.tet_body[idx]])
            mu = np.array([mats[int(b)].shear_modulus for b in mesh.tet_body[idx]])
        for grad, acc in ((grad_h - g, "err"), (g, "norm")):
            eps = 0.5 * (grad + np.swapaxes(grad, -1, -2))
            tr = np.einsum("eqii->eq", eps)
            density = lam[:, None] * tr**2 + 2.0 * mu[:, None] * np.einsum("eqij,eqij->eq", eps, eps)
            val = float(np.einsum("eq,eq->", wdet, density))
            if acc == "err":
                err2 += val
            else:
                norm2 += val
    return _relative(np.sqrt(err2), np.sqrt(norm2), "energy norm") if relative else float(np.sqrt(err2))


def _conductivity(material: Material) -> float:
    if material.conductivity is None:
        raise InputError(f"material '{material.name}' has no conductivity", code="missing_material")
    return float(material.conductivity)


def max_error(mesh: Mesh, u_h: Any, field: Field, *, degree: int = ERROR_QUAD_DEGREE, refine: int = 0,
              relative: bool = False, t: float = 0.0) -> float:
    """Largest pointwise error |u_h - u| (Euclidean for vectors) over all nodes and quadrature points.

    ``relative`` divides by the largest |u| over the same points (InputError when that is zero). A value
    that is not a number anywhere, in the exact field or in u_h, makes the result nan: it is never dropped.
    """
    uh = _discrete(mesh, u_h, field)
    exact_nodes = _exact(field, mesh.nodes, t, uh.shape[1])
    err = float(np.max(np.linalg.norm(uh - exact_nodes, axis=-1)))
    scale = float(np.max(np.linalg.norm(exact_nodes, axis=-1)))
    for _, tets, N, _, _, xq in _quadrature(mesh, degree, gradients=False, refine=refine):
        uq = np.einsum("qa,eai->eqi", N, uh[tets])
        ex = _exact(field, xq, t, uh.shape[1])
        # np.maximum keeps a nan from either side; the builtin max would keep the first, finite, argument
        err = float(np.maximum(err, np.max(np.linalg.norm(uq - ex, axis=-1))))
        scale = float(np.maximum(scale, np.max(np.linalg.norm(ex, axis=-1))))
    return _relative(err, scale, "largest value") if relative else err
