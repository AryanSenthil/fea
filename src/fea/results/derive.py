"""Derived fields: von Mises, principals, safety factor and the field naming scheme.

Everything here is vectorised NumPy in float64. Tensors arrive as ``(..., 6)`` arrays in the
``STRESS_COMPONENTS`` order of ``fea.core.results`` (xx, yy, zz, xy, yz, zx). Strain stores tensor
shear (e_ij, not the engineering gamma_ij = 2 e_ij).

Field names are ``<field>`` or ``<field>.<part>``, for example ``stress.von_mises``, ``stress.p1``,
``displacement.z``, ``displacement.magnitude``, ``safety_factor``. Interfaces and the renderer use
these names; ``field_info`` gives each one a unit and a plain-language label.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import FIELD_UNITS, STRESS_COMPONENTS, ResultStep
from fea.core.results import von_mises as _core_von_mises

#: Safety factors are capped here, so unloaded regions give a finite number (the owner may change it).
SAFETY_FACTOR_CAP = 1.0e3
#: Triaxiality is undefined where von Mises is below this fraction of the local stress size.
TRIAXIALITY_VM_FLOOR = 1.0e-9

Criterion = Literal["von_mises", "tresca", "max_principal"]
CRITERIA: tuple[str, ...] = ("von_mises", "tresca", "max_principal")

# Voigt index of each (i, j) entry of the 3x3 tensor, for the order xx, yy, zz, xy, yz, zx.
_VOIGT = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])


# --------------------------------------------------------------- tensor helpers
def _check6(t: np.ndarray, what: str) -> np.ndarray:
    a = np.asarray(t, dtype=np.float64)
    if a.shape[-1:] != (6,):
        raise InputError(f"{what} must have 6 components in the last axis (xx, yy, zz, xy, yz, zx); got shape {a.shape}")
    return a


def to_matrix(t: np.ndarray) -> np.ndarray:
    """Symmetric (..., 3, 3) matrices from (..., 6) tensor components."""
    a = _check6(t, "tensor")
    return a[..., _VOIGT]


def _sorted_eig(t: np.ndarray, *, vectors: bool):
    """Eigenvalues (descending) and optionally eigenvectors of symmetric tensors, deviator-shifted.

    A tensor with a component that is not finite gives NaN. LAPACK must not see it: it fails for the whole array, or
    returns finite numbers that are wrong.
    """
    a = _check6(t, "tensor")
    bad = ~np.isfinite(a).all(axis=-1)
    if bad.any():
        w, v = _sorted_eig(np.where(bad[..., None], 0.0, a), vectors=vectors)
        w[bad] = np.nan
        if v is not None:
            v[bad] = np.nan
        return w, v
    mean = a[..., :3].mean(axis=-1)
    dev = a.copy()
    dev[..., :3] -= mean[..., None]
    m = dev[..., _VOIGT]
    if not vectors:
        w = np.linalg.eigvalsh(m)[..., ::-1]
        return w + mean[..., None], None
    w, v = np.linalg.eigh(m)
    w = w[..., ::-1] + mean[..., None]
    v = v[..., :, ::-1]
    # Deterministic sign: the largest component of the first two vectors is positive; third = e1 x e2.
    for k in (0, 1):
        col = v[..., :, k]
        idx = np.argmax(np.abs(col), axis=-1)
        sign = np.where(np.take_along_axis(col, idx[..., None], axis=-1)[..., 0] < 0.0, -1.0, 1.0)
        v[..., :, k] = col * sign[..., None]
    v[..., :, 2] = np.cross(v[..., :, 0], v[..., :, 1])
    return w, v


# -------------------------------------------------------------------- stress
def von_mises(stress: np.ndarray) -> np.ndarray:
    """Von Mises equivalent stress from (..., 6) components, in float64 (the formula is ``fea.core.results``')."""
    return _core_von_mises(_check6(stress, "stress"))


def principal_stresses(stress: np.ndarray, *, directions: bool = True):
    """Principal stresses sorted descending (..., 3) and unit directions (..., 3, 3), column k for value k.

    Uses LAPACK's symmetric eigen-solver on the deviator, so repeated eigenvalues are safe and the
    directions are orthonormal and right-handed. With ``directions=False`` the second item is ``None``.
    """
    return _sorted_eig(stress, vectors=directions)


def principal_values(tensor: np.ndarray) -> np.ndarray:
    """Principal values only, sorted descending (..., 3)."""
    return _sorted_eig(tensor, vectors=False)[0]


def max_shear(stress: np.ndarray) -> np.ndarray:
    """Maximum shear stress (s1 - s3) / 2."""
    p = principal_values(stress)
    return 0.5 * (p[..., 0] - p[..., 2])


def tresca(stress: np.ndarray) -> np.ndarray:
    """Tresca equivalent stress s1 - s3 (twice the maximum shear)."""
    p = principal_values(stress)
    return p[..., 0] - p[..., 2]


def hydrostatic(stress: np.ndarray) -> np.ndarray:
    """Mean normal stress (xx + yy + zz) / 3; positive in tension. Pressure is its negative."""
    s = _check6(stress, "stress")
    return s[..., :3].mean(axis=-1)


def stress_triaxiality(stress: np.ndarray) -> np.ndarray:
    """Hydrostatic over von Mises stress; NaN where von Mises is (numerically) zero."""
    s = _check6(stress, "stress")
    vm = von_mises(s)
    size = np.abs(s).max(axis=-1) if s.size else np.zeros(s.shape[:-1])
    ok = vm > TRIAXIALITY_VM_FLOOR * size
    out = np.full(vm.shape, np.nan)
    np.divide(hydrostatic(s), vm, out=out, where=ok)
    return out


# -------------------------------------------------------------------- strain
def principal_strains(strain: np.ndarray, *, directions: bool = True):
    """Principal (tensor) strains sorted descending and their directions, as ``principal_stresses``."""
    return _sorted_eig(strain, vectors=directions)


def equivalent_strain(strain: np.ndarray, *, effective_poisson: float = 0.5) -> np.ndarray:
    """Equivalent strain ``sqrt(0.5 sum (e_i - e_j)^2) / (1 + nu')`` from tensor components.

    ``nu' = 0.5`` (default) is the von Mises equivalent strain sqrt(2/3 e':e'), right for plastic or total
    strain. With ``nu'`` equal to the material's Poisson ratio, an elastic uniaxial state gives
    sigma_vm / E (the convention of several commercial codes for elastic strain).
    """
    e = _check6(strain, "strain")
    xx, yy, zz, xy, yz, zx = (e[..., i] for i in range(6))
    s = (xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2 + 6.0 * (xy**2 + yz**2 + zx**2)
    return np.sqrt(0.5 * s) / (1.0 + effective_poisson)


def max_shear_strain(strain: np.ndarray) -> np.ndarray:
    """Maximum engineering shear strain gamma_max = e1 - e3."""
    p = principal_values(strain)
    return p[..., 0] - p[..., 2]


def volumetric_strain(strain: np.ndarray) -> np.ndarray:
    """Volumetric strain exx + eyy + ezz (small-strain)."""
    e = _check6(strain, "strain")
    return e[..., :3].sum(axis=-1)


def strain_energy_density(stress: np.ndarray, strain: np.ndarray) -> np.ndarray:
    """Strain energy density 0.5 sigma:eps in J/m^3 (strain with tensor shear)."""
    s = _check6(stress, "stress")
    e = _check6(strain, "strain")
    return 0.5 * ((s[..., :3] * e[..., :3]).sum(axis=-1) + 2.0 * (s[..., 3:] * e[..., 3:]).sum(axis=-1))


# ------------------------------------------------------------- vectors, misc
def displacement_magnitude(u: np.ndarray) -> np.ndarray:
    """Length of each displacement vector (..., 3)."""
    a = np.asarray(u, dtype=np.float64)
    if a.shape[-1:] != (3,):
        raise InputError(f"a vector field must have 3 components in the last axis; got shape {a.shape}")
    return np.sqrt((a * a).sum(axis=-1))


def safety_factor_text(value: float) -> str | None:
    """``'above 1000'`` for a safety factor at the cap, which is a limit and not a value; None below it."""
    return f"above {SAFETY_FACTOR_CAP:g}" if value >= SAFETY_FACTOR_CAP else None


@dataclass(frozen=True)
class SafetyFactor:
    """Per-node safety factor with its minimum and where it occurs."""

    values: np.ndarray  # (n,), capped at SAFETY_FACTOR_CAP, NaN where the strength is unknown
    minimum: float  # NaN if no node has a strength
    node: int  # index of the minimum, -1 if none
    criterion: str

    def to_dict(self) -> dict[str, Any]:
        return {"minimum": None if not np.isfinite(self.minimum) else float(self.minimum), "node": int(self.node),
                "criterion": self.criterion, "cap": SAFETY_FACTOR_CAP, "unit": "1"}


def safety_factor(
    stress: np.ndarray,
    yield_strength: float | np.ndarray,
    *,
    criterion: Criterion = "von_mises",
    compressive_strength: float | np.ndarray | None = None,
    principal: np.ndarray | None = None,
) -> SafetyFactor:
    """Safety factor per node: strength over equivalent stress, capped at ``SAFETY_FACTOR_CAP``.

    ``von_mises`` and ``tresca`` compare with the yield strength (ductile). ``max_principal`` (Rankine,
    for brittle materials) compares the largest tensile principal with ``yield_strength`` (pass the
    ultimate tensile strength) and, if ``compressive_strength`` is given, the largest compressive
    principal with it. ``yield_strength`` may be a scalar or one value per node (NaN = unknown).
    ``principal`` may pass already computed principal values (descending) to skip the eigen-solve.
    """
    s = _check6(stress, "stress")
    sy = np.broadcast_to(np.asarray(yield_strength, dtype=np.float64), s.shape[:-1])
    if np.any(sy[np.isfinite(sy)] <= 0.0):
        raise InputError("strength must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        if criterion == "von_mises":
            sf = sy / von_mises(s)
        elif criterion == "tresca":
            p = principal_values(s) if principal is None else principal
            sf = sy / (p[..., 0] - p[..., 2])
        elif criterion == "max_principal":
            p = principal_values(s) if principal is None else principal
            sf = np.where(p[..., 0] > 0.0, sy / p[..., 0], np.inf)
            if compressive_strength is not None:
                sc = np.broadcast_to(np.asarray(compressive_strength, dtype=np.float64), s.shape[:-1])
                sf = np.minimum(sf, np.where(p[..., 2] < 0.0, sc / -p[..., 2], np.inf))
        else:
            raise InputError(f"unknown criterion '{criterion}'", hint=f"choices: {', '.join(CRITERIA)}")
    sf = np.where(np.isnan(sy), np.nan, np.minimum(np.nan_to_num(sf, nan=np.inf), SAFETY_FACTOR_CAP))
    if sf.ndim == 0 or not np.isfinite(sf).any():
        m = float(sf) if sf.ndim == 0 else float("nan")
        return SafetyFactor(values=sf, minimum=m, node=0 if sf.ndim == 0 and np.isfinite(m) else -1, criterion=criterion)
    flat = sf.reshape(-1)
    node = int(np.nanargmin(flat))
    return SafetyFactor(values=sf, minimum=float(flat[node]), node=node, criterion=criterion)


def node_property(mesh: Mesh, materials: Mapping[int, Material], attr: str, *, reduce: str = "min") -> np.ndarray:
    """A material property per node; nodes shared by bodies take the ``min`` (or ``max``) over them.

    NaN where the node belongs to no element or the material lacks the property.
    """
    bodies = mesh.body_ids()
    per_body = np.full(int(bodies.max()) + 1 if bodies.size else 1, np.nan)
    for b in bodies:
        mat = materials.get(int(b))
        if mat is None:
            raise InputError(f"no material for body {int(b)}", hint="pass materials as {body_id: Material}")
        val = getattr(mat, attr)
        per_body[int(b)] = np.nan if val is None else float(val)
    elem = per_body[mesh.tet_body]  # (ne,)
    out = np.full(mesh.n_nodes, np.inf if reduce == "min" else -np.inf)
    vals = np.repeat(elem, 10)
    idx = mesh.tets.reshape(-1)
    finite = np.isfinite(vals)
    if reduce == "min":
        np.minimum.at(out, idx[finite], vals[finite])
    elif reduce == "max":
        np.maximum.at(out, idx[finite], vals[finite])
    else:
        raise InputError("reduce must be 'min' or 'max'")
    out[~np.isfinite(out)] = np.nan
    return out


# ------------------------------------------------------------- naming scheme
# Stored fields take their unit from the contract's FIELD_UNITS; derived fields state their own.
_VECTORS = {"displacement": "Displacement", "velocity": "Velocity", "acceleration": "Acceleration",
            "reaction_force": "Reaction force", "heat_flux": "Heat flux"}
_TENSORS = {"stress": "Stress", "strain": "Strain"}
_COMP_LABEL = {"xx": "XX", "yy": "YY", "zz": "ZZ", "xy": "XY", "yz": "YZ", "zx": "ZX"}


@dataclass(frozen=True)
class _Field:
    name: str
    label: str
    unit: str
    #: scalar, vector or tensor; or, at every integration point of the element, ip_tensor (stress_ip, strain_ip)
    #: or ip_scalar (plastic_strain_ip)
    shape: str
    location: str  # node or element
    requires: tuple[str, ...]
    description: str


def _registry() -> dict[str, _Field]:
    reg: dict[str, _Field] = {}

    def add(name, label, unit, requires, description, shape="scalar", location="node"):
        reg[name] = _Field(name, label, unit, shape, location, tuple(requires), description)

    def stored(name, label, description, **kw):
        add(name, label, FIELD_UNITS[name], [name], description, **kw)

    for base, label in _VECTORS.items():
        unit = FIELD_UNITS[base]
        stored(base, label, f"{label} vector (x, y, z).", shape="vector")
        for c in "xyz":
            add(f"{base}.{c}", f"{label} {c.upper()}", unit, [base], f"{label}, {c} component.")
        add(f"{base}.magnitude", f"{label} magnitude", unit, [base], f"Length of the {label.lower()} vector.")
    stored("temperature", "Temperature", "Nodal temperature.")
    stored("reaction_heat", "Reaction heat", "Heat the fixed temperatures put in at each node; zero elsewhere.")
    for base, label in _TENSORS.items():
        unit = FIELD_UNITS[base]
        stored(base, label, f"{label} tensor, components xx, yy, zz, xy, yz, zx.", shape="tensor")
        for c in STRESS_COMPONENTS:
            kind = "normal" if c[0] == c[1] else "shear (tensor component)"
            add(f"{base}.{c}", f"{label} {_COMP_LABEL[c]}", unit, [base], f"{label} {kind}, {c} component.")
        for k, which in ((1, "largest"), (2, "middle"), (3, "smallest")):
            add(f"{base}.p{k}", f"{label} principal {k}", unit, [base], f"The {which} principal {label.lower()}.")
    add("stress.von_mises", "Von Mises stress", "Pa", ["stress"], "Von Mises equivalent stress; compare with yield for ductile metals.")
    add("stress.tresca", "Tresca stress", "Pa", ["stress"], "Tresca equivalent stress s1 - s3 (stress intensity).")
    add("stress.max_shear", "Maximum shear stress", "Pa", ["stress"], "Largest shear stress, (s1 - s3) / 2.")
    add("stress.hydrostatic", "Hydrostatic stress", "Pa", ["stress"], "Mean normal stress; positive in tension (pressure is its negative).")
    add("stress.triaxiality", "Stress triaxiality", "1", ["stress"], "Hydrostatic over von Mises stress; high values favour ductile fracture.")
    add("strain.equivalent", "Equivalent strain", "1", ["strain"], "Von Mises equivalent strain sqrt(2/3 e':e').")
    add("strain.max_shear", "Maximum shear strain", "1", ["strain"], "Largest engineering shear strain, e1 - e3.")
    add("strain.volumetric", "Volumetric strain", "1", ["strain"], "Relative volume change exx + eyy + ezz.")
    add("strain_energy_density", "Strain energy density", "J/m^3", ["stress", "strain"], "Elastic energy stored per volume, 0.5 sigma:eps.")
    stored("plastic_strain", "Equivalent plastic strain", "Accumulated equivalent plastic strain.")
    add("safety_factor", "Safety factor (von Mises)", "1", ["stress", "materials"],
        f"Yield strength over von Mises stress; capped at {SAFETY_FACTOR_CAP:g}. Below 1 means predicted yield.")
    add("safety_factor.tresca", "Safety factor (Tresca)", "1", ["stress", "materials"],
        f"Yield strength over Tresca stress; capped at {SAFETY_FACTOR_CAP:g}. Slightly more conservative than von Mises.")
    add("safety_factor.max_principal", "Safety factor (max principal)", "1", ["stress", "materials"],
        f"Ultimate tensile strength over the largest tensile principal stress (brittle materials); capped at {SAFETY_FACTOR_CAP:g}.")
    stored("stress_error", "Stress error estimate", "Relative energy-norm error estimate per element.", location="element")
    stored("stress_ip", "Integration-point stress", "Stress tensor at each integration point of each element, components "
           "xx, yy, zz, xy, yz, zx.", shape="ip_tensor", location="element")
    stored("strain_ip", "Integration-point strain", "Total strain tensor at each integration point of each element, "
           "components xx, yy, zz, xy, yz, zx.", shape="ip_tensor", location="element")
    stored("plastic_strain_ip", "Integration-point plastic strain", "Equivalent plastic strain, one number at each "
           "integration point of each element.", shape="ip_scalar", location="element")
    return reg


FIELDS: dict[str, _Field] = _registry()
_ELEMENT_INPUTS = {name for name, f in FIELDS.items() if f.location == "element"}
_MODE_KINDS = ("mode", "buckling_mode")


def field_info(name: str, *, step_kind: str | None = None) -> dict[str, Any]:
    """Unit, plain-language label, shape and location of a field name. JSON-safe."""
    f = FIELDS.get(name)
    if f is None:
        raise InputError(f"unknown field '{name}'", hint="see fea.results.derive.FIELDS for the names")
    out = {"name": f.name, "label": f.label, "unit": f.unit, "shape": f.shape, "location": f.location,
           "requires": list(f.requires), "description": f.description}
    if step_kind in _MODE_KINDS and f.name not in ("temperature", "stress_error"):
        out["scale"] = "relative"
        out["unit"] = "kg^-1/2 (mass-normalised)" if step_kind == "mode" and f.unit == "m" else "relative"
        out["description"] += " Mode shapes have no physical amplitude; only the pattern and ratios mean something."
    return out


def available_fields(step: ResultStep, *, materials: Mapping[int, Material] | None = None) -> list[str]:
    """Field names that ``field`` can compute for this step (safety factors need ``materials`` with strengths)."""
    have = set(step.node_fields) | {k for k in step.elem_fields if k in _ELEMENT_INPUTS}
    if materials and step.kind not in _MODE_KINDS:
        if any(m.yield_strength is not None for m in materials.values()):
            have.add("materials")
    out = []
    for name, f in FIELDS.items():
        if all(r in have for r in f.requires):
            if name == "safety_factor.max_principal" and materials and not any(
                    m.ultimate_strength is not None for m in materials.values()):
                continue
            out.append(name)
    return out


def _need(step: ResultStep, key: str, name: str) -> np.ndarray:
    src = step.elem_fields if key in _ELEMENT_INPUTS else step.node_fields
    if key not in src:
        raise InputError(f"field '{name}' needs '{key}', which step {step.index} ({step.kind}) does not have",
                         hint=f"available: {', '.join(available_fields(step))}")
    return np.asarray(src[key], dtype=np.float64)


def field(step: ResultStep, name: str, *, mesh: Mesh | None = None,
          materials: Mapping[int, Material] | None = None) -> np.ndarray:
    """Values of a named field on this step: (n_nodes,) scalars, (n, 3) vectors, (n, 6) tensors, or per element.

    ``field_info(name)["shape"]`` says which. Integration-point fields are (n_tets, n_ip, 6) (``ip_tensor``) or
    (n_tets, n_ip) (``ip_scalar``).
    """
    return _field(step, name, mesh, materials, {})


def compute_fields(step: ResultStep, names: list[str], *, mesh: Mesh | None = None,
                   materials: Mapping[int, Material] | None = None) -> dict[str, np.ndarray]:
    """Several named fields at once, sharing work (one eigen-solve per tensor); same values as ``field``."""
    memo: dict[Any, np.ndarray] = {}
    return {n: _field(step, n, mesh, materials, memo) for n in names}


def _field(step: ResultStep, name: str, mesh, materials, memo: dict) -> np.ndarray:
    f = FIELDS.get(name)
    if f is None:
        raise InputError(f"unknown field '{name}'", hint=f"available here: {', '.join(available_fields(step, materials=materials))}")
    base, _, part = name.partition(".")
    if base in _VECTORS:
        v = _need(step, base, name)
        if not part:
            return v
        if part == "magnitude":
            return displacement_magnitude(v)
        return v[:, "xyz".index(part)]
    if base in _TENSORS:
        t = _need(step, base, name)
        if not part:
            return t
        if part in STRESS_COMPONENTS:
            return t[:, STRESS_COMPONENTS.index(part)]
        if part in ("p1", "p2", "p3", "tresca", "max_shear"):
            if ("principal", base) not in memo:
                memo[("principal", base)] = principal_values(t)
            p = memo[("principal", base)]
            if part == "tresca" or (part == "max_shear" and base == "strain"):
                return p[:, 0] - p[:, 2]
            if part == "max_shear":
                return 0.5 * (p[:, 0] - p[:, 2])
            return p[:, int(part[1]) - 1]
        fn = {"von_mises": von_mises, "hydrostatic": hydrostatic, "triaxiality": stress_triaxiality,
              "equivalent": equivalent_strain, "volumetric": volumetric_strain}[part]
        return fn(t)
    if name == "strain_energy_density":
        return strain_energy_density(_need(step, "stress", name), _need(step, "strain", name))
    if base == "safety_factor":
        criterion = part or "von_mises"
        if criterion != "von_mises" and ("principal", "stress") not in memo:
            memo[("principal", "stress")] = principal_values(_need(step, "stress", name))
        return safety_factor_field(step, mesh, materials, criterion=criterion,  # type: ignore[arg-type]
                                   principal=memo.get(("principal", "stress")), _memo=memo).values
    return _need(step, name, name)


def safety_factor_field(step: ResultStep, mesh: Mesh | None, materials: Mapping[int, Material] | None, *,
                        criterion: Criterion = "von_mises", principal: np.ndarray | None = None,
                        _memo: dict | None = None) -> SafetyFactor:
    """Safety factor of a step from each body's material (yield, or ultimate for ``max_principal``)."""
    if step.kind in _MODE_KINDS:
        raise InputError("a mode shape has no physical amplitude, so it has no safety factor")
    if mesh is None or not materials:
        raise InputError("a safety factor needs the mesh and the materials", hint="pass mesh= and materials={body_id: Material}")
    stress = _need(step, "stress", "safety_factor")
    attr = "ultimate_strength" if criterion == "max_principal" else "yield_strength"
    memo = {} if _memo is None else _memo
    if ("strength", attr) not in memo:
        memo[("strength", attr)] = node_property(mesh, materials, attr)
    strength = memo[("strength", attr)]
    if not np.isfinite(strength).any():
        raise InputError(f"no material has a {attr.replace('_', ' ')}", hint="add it to the material")
    return safety_factor(stress, strength, criterion=criterion, principal=principal)
