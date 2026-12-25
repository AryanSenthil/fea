"""The data model of a benchmark case: geometry recipe, study, targets with citations, extraction rules.

A ``BenchmarkCase`` is plain data. A harness (not this package) builds the geometry, imports the STEP
file through the real import path, meshes it at one of the suggested sizes, solves the ``StudySpec``
and compares each ``Target`` with the number its ``Extraction`` rule pulls out of the result.

Units: geometry recipes take millimetres (the STEP file unit); everything else here is SI
(points in metres, stresses in Pa, frequencies in Hz, temperatures in K).

Tolerances and thresholds below are suggestions from the build plan (section 7) for the owner to
review; each lives in a named constant.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fea.core.geometry import FacesByName
from fea.core.results import BodyMean, FieldSelection, HistoryValue, ValueAtPoint
from fea.core.study import LocalSize, MeshRecipe, PointSize, StudySpec, StudyType
from fea.core.units import Direction

# ------------------------------------------------------------ suggested tolerances
#: Displacement targets, relative (build plan s7: displacement 1 %).
TOL_DISPLACEMENT = 0.01
#: Natural frequencies, relative (build plan s7: frequency 2 %).
TOL_FREQUENCY = 0.02
#: Buckling load factors, relative (build plan s7: buckling 3 %).
TOL_BUCKLING = 0.03
#: Stresses, relative: warn above 5 %, fail above 10 % (build plan s7).
TOL_STRESS_WARN = 0.05
TOL_STRESS_FAIL = 0.10
#: Patch test: a linear field must be reproduced to round-off (build plan s7: 1e-10).
TOL_PATCH = 1e-10
#: Fields TET10 represents exactly (linear or quadratic) but that pass through a thermal or
#: thermal-stress chain: round-off plus the linear-solver tolerance.
TOL_EXACT_FIELD = 1e-8
#: The same exact fields read back from a solver's printed text output (CalculiX writes about six digits).
TOL_EXACT_PRINTED = 1e-4
#: Temperatures: absolute tolerance as this fraction of the case's temperature span.
TOL_TEMPERATURE_SPAN = 0.01
#: Heat flows through a face, relative.
TOL_HEAT_FLOW = 0.02
#: Reaction resultants that equal an applied load (equilibrium, build plan s7: 0.1 %).
TOL_EQUILIBRIUM = 1e-3
#: Total mass from the mesh against rho * V of a flat-faced part.
TOL_MASS = 1e-6
#: A mode below this frequency counts as a rigid-body mode.
RIGID_MODE_MAX_HZ = 1.0
#: CAD volumes against closed forms (assignment: 1e-9; LE10's published 3.269e9 mm^3 has 4 digits).
TOL_VOLUME = 1e-9
#: CAD face areas against closed forms.
TOL_AREA = 1e-9

Tier = Literal["T0", "T1", "T2"]
TIERS: tuple[Tier, ...] = ("T0", "T1", "T2")
ToleranceKind = Literal["warn", "fail"]
TargetStatus = Literal["confirmed", "unconfirmed"]
Basis = Literal["published", "closed_form"]
Access = Literal["free", "paid"]
MeshLevel = Literal["coarse", "medium", "fine"]
Vec3 = tuple[float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def mm(point: tuple[float, float, float]) -> Vec3:
    """A point given in millimetres, in metres."""
    return (point[0] * 1e-3, point[1] * 1e-3, point[2] * 1e-3)


# ---------------------------------------------------------------------- citations
class Citation(_Model):
    """Where a number or a problem definition comes from."""

    document: str
    section: str | None = None  # section, page, table or figure
    access: Access
    url: str | None = None
    note: str | None = None

    def text(self) -> str:
        """One line for tables and the targets file."""
        where = f", {self.section}" if self.section else ""
        return f"{self.document}{where} ({self.access})"


class Tolerance(_Model):
    """One pass band. A target misses it when |computed - value| > max(relative * |value|, absolute)."""

    kind: ToleranceKind
    relative: float | None = Field(default=None, ge=0.0)
    absolute: float | None = Field(default=None, ge=0.0)  # in the target's unit

    @model_validator(mode="after")
    def _check(self) -> Tolerance:
        if self.relative is None and self.absolute is None:
            raise ValueError("a tolerance needs a relative or an absolute band")
        return self

    def band(self, value: float) -> float:
        """The allowed absolute deviation from ``value``."""
        return max((self.relative or 0.0) * abs(value), self.absolute or 0.0)


def fail_within(relative: float | None = None, absolute: float | None = None) -> list[Tolerance]:
    """A single fail band."""
    return [Tolerance(kind="fail", relative=relative, absolute=absolute)]


def stress_bands() -> list[Tolerance]:
    """The plan's stress bands: warn at 5 %, fail at 10 %."""
    return [Tolerance(kind="warn", relative=TOL_STRESS_WARN), Tolerance(kind="fail", relative=TOL_STRESS_FAIL)]


def exact_bands(scale: float) -> list[Tolerance]:
    """Bands for a value TET10 reproduces exactly: ``scale`` is the size of the field (temperature span, stress...).

    Warn above round-off plus solver tolerance, fail above what printed text output can carry.
    """
    return [Tolerance(kind="warn", absolute=TOL_EXACT_FIELD * abs(scale)),
            Tolerance(kind="fail", absolute=TOL_EXACT_PRINTED * abs(scale))]


# --------------------------------------------------------------------- extraction
FieldName = Literal["displacement", "stress", "strain", "temperature", "heat_flux", "von_mises", "plastic_strain"]
Component = Literal["x", "y", "z", "magnitude", "xx", "yy", "zz", "xy", "yz", "zx"]
#: Which result step to read: the last one, or the step whose value (load factor, time) is nearest this number.
StepRef = Literal["last"] | float


class PointValue(_Model):
    """A field component at a point of the undeformed body (metres), interpolated in the element holding it."""

    kind: Literal["point"] = "point"
    field: FieldName
    component: Component | None = None  # None for scalar fields
    point: Vec3
    at: StepRef = "last"


class LineAverage(_Model):
    """Mean of a field component over equally spaced points on a segment (e.g. through a thickness)."""

    kind: Literal["line_average"] = "line_average"
    field: FieldName
    component: Component | None = None
    start: Vec3
    end: Vec3
    samples: int = Field(default=11, ge=2)
    at: StepRef = "last"


class FieldExtreme(_Model):
    """Max, min or max-abs of a field component over all nodes, or over the nodes of named faces."""

    kind: Literal["field_extreme"] = "field_extreme"
    field: FieldName
    component: Component | None = None
    statistic: Literal["max", "min", "max_abs"]
    faces: list[str] | None = None
    at: StepRef = "last"


class ModeFrequency(_Model):
    """One natural frequency in Hz, after the ``rigid_modes`` lowest modes are set aside.

    ``mode`` counts flexible modes from 1 in the source's order. ``match="index"`` takes the mode with
    that number; ``match="nearest"`` takes the computed flexible frequency nearest the target among
    the first ``search_modes`` that no other target of the case has claimed (for sources whose list
    skips modes, or repeated roots whose order is arbitrary).
    """

    kind: Literal["mode_frequency"] = "mode_frequency"
    mode: int = Field(ge=1)
    rigid_modes: int = Field(default=0, ge=0)
    match: Literal["index", "nearest"] = "index"
    search_modes: int | None = Field(default=None, ge=1)


class RigidModeCount(_Model):
    """How many computed modes lie below ``max_frequency`` Hz."""

    kind: Literal["rigid_mode_count"] = "rigid_mode_count"
    max_frequency: float = RIGID_MODE_MAX_HZ


class BucklingFactor(_Model):
    """The n-th lowest positive buckling load factor (1 = lowest)."""

    kind: Literal["buckling_factor"] = "buckling_factor"
    mode: int = Field(default=1, ge=1)


class ReactionResultant(_Model):
    """Sum of the nodal reaction forces (force the support applies to the body) on named faces, N."""

    kind: Literal["reaction_resultant"] = "reaction_resultant"
    faces: list[str]
    component: Literal["x", "y", "z", "magnitude"]
    at: StepRef = "last"


class HeatFlow(_Model):
    """Total heat flow into the body through named faces, W (positive into the body)."""

    kind: Literal["heat_flow"] = "heat_flow"
    faces: list[str]


class TotalMass(_Model):
    """Total mass of the model, kg: the sum of the consistent mass matrix, or rho times mesh volume."""

    kind: Literal["total_mass"] = "total_mass"


class LimitLoad(_Model):
    """Collapse load of a load-controlled nonlinear run: the largest converged load factor times ``reference``.

    ``reference`` is the magnitude of the applied load in the study (SI), so the result is in the same unit.
    """

    kind: Literal["limit_load"] = "limit_load"
    reference: float


class Combined(_Model):
    """``(of - minus) / over`` of single readings of one result: a restitution, a change of length."""

    kind: Literal["combined"] = "combined"
    of: FieldSelection
    minus: FieldSelection | None = None
    over: FieldSelection | float | None = None


#: The last four read a dynamic run; the first three of them are the contract's own requests (``fea.core.results``).
Extraction = Annotated[
    PointValue | LineAverage | FieldExtreme | ModeFrequency | RigidModeCount | BucklingFactor
    | ReactionResultant | HeatFlow | TotalMass | LimitLoad | ValueAtPoint | BodyMean | HistoryValue | Combined,
    Field(discriminator="kind"),
]


# ------------------------------------------------------------------------- targets
class Target(_Model):
    """One number to compare, with where it comes from and how sure we are of it."""

    name: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    quantity: str  # plain words: what is compared, in which axes, where
    extraction: Extraction
    value: float  # SI
    unit: str
    tolerances: list[Tolerance] = Field(min_length=1)
    status: TargetStatus
    basis: Basis
    citation: Citation
    formula: str | None = None  # closed form, when there is one
    confirmation: str  # how the value was checked, or why it is unconfirmed
    correction: str | None = None  # an earlier wrong value this replaces, and who corrected it


# ----------------------------------------------------------------------- geometry
class FaceFact(_Model):
    """What a named face set must look like, from closed forms (millimetres)."""

    name: str
    count: int = Field(ge=1)  # B-rep faces carrying the name
    area: float  # mm^2, all faces of the name together
    surface: Literal["plane", "cylinder", "cone", "sphere", "torus", "other"]
    normal: Vec3 | None = None  # outward unit normal, planar faces only


class GeometryFacts(_Model):
    """Closed-form facts about a built part, for checks that need no mesher (millimetres)."""

    volume: float  # mm^3, all bodies
    volume_rel_tol: float = TOL_VOLUME
    bodies: dict[str, float]  # body name -> volume, mm^3
    faces: list[FaceFact]
    area_rel_tol: float = TOL_AREA
    #: Points (mm) that must lie on or in the body: every extraction point of the case.
    points: dict[str, Vec3] = Field(default_factory=dict)
    formula: str = ""  # how the volume was derived

    def face(self, name: str) -> FaceFact:
        for f in self.faces:
            if f.name == name:
                return f
        raise KeyError(name)


def _resolve(ref: str) -> Callable[..., Any]:
    module, _, attr = ref.partition(":")
    return getattr(importlib.import_module(module), attr)


class GeometryRecipe(_Model):
    """A script that builds the part: ``builder(out_dir, **params) -> Path`` writes a STEP file in mm."""

    builder: str  # "module:function"
    facts: str  # "module:function", ``facts(**params) -> GeometryFacts``
    params: dict[str, float] = Field(default_factory=dict)  # defaults, mm
    description: str
    unit: Literal["mm"] = "mm"

    def build(self, out_dir: str | Path, **overrides: float) -> Path:
        """Write the STEP file into ``out_dir`` and return its path."""
        return _resolve(self.builder)(Path(out_dir), **{**self.params, **overrides})

    def expected(self, **overrides: float) -> GeometryFacts:
        """The closed-form facts for these parameters."""
        return _resolve(self.facts)(**{**self.params, **overrides})


# --------------------------------------------------------------------------- mesh
class LocalSizeHint(_Model):
    """A finer size on named faces or near a point, per mesh level (metres)."""

    faces: list[str] | None = None
    near_point: Vec3 | None = None  # m; smaller elements around this point
    radius: float | None = None  # m, for ``near_point``
    sizes: tuple[float, float, float]  # coarse, medium, fine

    @model_validator(mode="after")
    def _check(self) -> LocalSizeHint:
        if (self.faces is None) == (self.near_point is None):
            raise ValueError("give either faces or near_point")
        if self.near_point is not None and self.radius is None:
            raise ValueError("near_point needs a radius")
        return self


class MeshGuidance(_Model):
    """Suggested element sizes (metres) for a three-level convergence run."""

    sizes: tuple[float, float, float]  # coarse, medium, fine global sizes
    local: list[LocalSizeHint] = Field(default_factory=list)
    curved: bool = True
    conformal_interfaces: bool = True  # False where bodies only touch (contact)
    min_layers: int | None = None  # TET10 layers through the thinnest wall
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> MeshGuidance:
        if not self.sizes[0] >= self.sizes[1] >= self.sizes[2] > 0:
            raise ValueError("sizes must be coarse >= medium >= fine > 0")
        return self

    def recipe(self, level: MeshLevel) -> MeshRecipe:
        """A ``MeshRecipe`` for one level."""
        i = ("coarse", "medium", "fine").index(level)
        refinements = [
            LocalSize(faces=FacesByName(names=h.faces), size=h.sizes[i]) for h in self.local if h.faces is not None
        ]
        points = [PointSize(point=h.near_point, size=h.sizes[i], radius=h.radius) for h in self.local if h.near_point is not None]
        extra: dict[str, Any] = {"benchmark_level": level}
        if self.min_layers:
            extra["min_layers"] = self.min_layers
        return MeshRecipe(fidelity="custom", size=self.sizes[i], refinements=refinements, point_sizes=points, curved=self.curved,
                          conformal_interfaces=self.conformal_interfaces, deterministic=True, extra=extra)


# ------------------------------------------------------ symmetry and contract gaps
class SymmetryPlane(_Model):
    """A symmetry plane of the full part and the named faces whose frictionless support enforces it."""

    normal: Direction
    offset: float = 0.0  # m along the normal
    faces: list[str]


class EdgeSupport(_Model):
    """Displacements prescribed on the edge shared by two named faces, applied by the harness.

    The harness finds the mesh nodes common to both faces and fixes the given components there. A new case uses
    ``fea.core.study.EdgeDisplacement`` in its study, as ``nafems_fv52`` and ``nafems_le10`` do; no case needs this today.
    """

    kind: Literal["edge_support"] = "edge_support"
    between: tuple[str, str]
    ux: float | None = None
    uy: float | None = None
    uz: float | None = None


class TemperatureField(_Model):
    """A prescribed temperature field that is no linear function of the coordinates.

    ``fea.core.study.LinearTemperature`` states a linear one in the study itself; NAFEMS LE11 needs ``r + z``.

    ``expression`` is NumPy-style text in the undeformed coordinates ``x``, ``y``, ``z`` in metres and
    gives the temperature in ``unit``. The harness evaluates it at the mesh nodes and passes the result
    to the thermal-stress solve in place of a thermal run (``StudySpec.temperature_from``).
    """

    kind: Literal["temperature_field"] = "temperature_field"
    expression: str
    unit: Literal["degC", "K"]

    def kelvin(self, x: Any, y: Any, z: Any) -> Any:
        """Evaluate the field in K at coordinates in metres (NumPy arrays or floats)."""
        import numpy as np

        names = {"x": x, "y": y, "z": z, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "exp": np.exp, "pi": np.pi}
        value = eval(self.expression, {"__builtins__": {}}, names)  # the case's own constant text
        return value + 273.15 if self.unit == "degC" else value


class MomentLoad(_Model):
    """A moment on named faces through a rigid coupling to their centroid. No case uses it: ``fea.core.study.MomentLoad``
    states a moment in the study itself, on faces that stay free to warp."""

    kind: Literal["moment"] = "moment"
    faces: list[str]
    vector: Vec3  # N*m, about the global axes through the faces' centroid
    coupling: Literal["rigid", "distributing"] = "rigid"


Extension = Annotated[EdgeSupport | TemperatureField | MomentLoad, Field(discriminator="kind")]


# --------------------------------------------------------------------------- case
class BenchmarkCase(_Model):
    """A complete, reproducible verification study."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    study_type: StudyType
    tier: Tier
    summary: str  # the problem in our own words
    source: Citation
    geometry: GeometryRecipe
    study: StudySpec
    targets: list[Target] = Field(min_length=1)
    mesh: MeshGuidance
    model_fraction: float = Field(default=1.0, gt=0.0, le=1.0)  # share of the full part that is modelled
    symmetry: list[SymmetryPlane] = Field(default_factory=list)
    extensions: list[Extension] = Field(default_factory=list)
    needs_ccx: bool = False  # True: only CalculiX can run it today (nonlinear)
    traps: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> BenchmarkCase:
        if self.study.type != self.study_type:
            raise ValueError(f"study type {self.study.type} does not match case type {self.study_type}")
        names = [t.name for t in self.targets]
        if len(set(names)) != len(names):
            raise ValueError("target names must be unique within a case")
        return self

    def build_geometry(self, out_dir: str | Path, **params: float) -> Path:
        """Write this case's STEP file (millimetres) into ``out_dir``."""
        return self.geometry.build(out_dir, **params)

    def expected_geometry(self, **params: float) -> GeometryFacts:
        """Closed-form facts of the part for these parameters."""
        return self.geometry.expected(**params)

    def study_for(self, level: MeshLevel) -> StudySpec:
        """The study with the mesh recipe of one convergence level filled in."""
        return self.study.model_copy(update={"mesh": self.mesh.recipe(level)})

    def face_names_used(self) -> set[str]:
        """Every face name the study, the extensions, the mesh hints and the extractions refer to."""
        used: set[str] = set()
        spec = self.study
        edges = [s.edges for s in spec.supports if hasattr(s, "edges")]
        for item in [*spec.supports, *edges, *spec.loads, *spec.thermal, *spec.contacts, *spec.mesh.refinements]:
            for attr in ("faces", "faces_a", "faces_b"):
                sel = getattr(item, attr, None)
                if isinstance(sel, FacesByName):
                    used.update(sel.names)
        for ext in self.extensions:
            if isinstance(ext, EdgeSupport):
                used.update(ext.between)
            elif isinstance(ext, MomentLoad):
                used.update(ext.faces)
        for hint in self.mesh.local:
            used.update(hint.faces or [])
        for plane in self.symmetry:
            used.update(plane.faces)
        for t in self.targets:
            used.update(getattr(t.extraction, "faces", None) or [])
        return used

    def target(self, name: str) -> Target:
        for t in self.targets:
            if t.name == name:
                return t
        raise KeyError(name)
