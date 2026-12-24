"""Results every solver path returns, in memory. The results engine writes them to disk.

Field conventions (SI):

* ``displacement`` (n_nodes, 3) m. For modes: the mode shape, mass-normalised.
* ``temperature`` (n_nodes,) K.
* ``stress`` (n_nodes, 6) Pa, nodal average of values extrapolated from integration points,
  component order ``STRESS_COMPONENTS`` = xx, yy, zz, xy, yz, zx (the CalculiX and VTK order).
  A node shared by two bodies holds the mean of its per-body values.
* ``strain`` (n_nodes, 6), the total strain (thermal part included), tensor components in the same order
  (shear is e_ij, not gamma_ij).
* ``reaction_force`` (n_nodes, 3) N, zero away from supports: the force the supports put on the body.
  (CalculiX's own RF also contains the loads applied at support nodes; the CalculiX path removes them.)
* ``reaction_heat`` (n_nodes,) W, zero away from fixed temperatures: the heat the fixed temperatures put in.
* ``heat_flux`` (n_nodes, 3) W/m^2.
* ``plastic_strain`` (n_nodes,) equivalent plastic strain.
* Element fields: ``stress_ip`` (n_tets, n_ip, 6) Pa at the integration points of
  ``fea.fem.shape.tet_rule(n_ip)``, in that order; ``stress_error`` (n_tets,) relative energy-norm error
  estimate: the square root of the element's error-energy density over the square root of the model's mean
  energy density, so its volume-weighted RMS is the global relative error.

``ResultStep.value`` is the load factor on the study's loads for ``static`` and ``increment`` steps, the
frequency in Hz for ``mode``, the buckling load factor for ``buckling_mode`` and the time in s for ``time``.
Per-step scalars that are not fields (participation factors, effective mass, converged flag, increment counts)
go in ``ResultStep.meta``, which must stay JSON-safe.

Fields are float64 when a solver returns them. Fields loaded back from disk may be float32; code that needs
float64 casts.

Derived fields (von Mises, principals, safety factor) are computed by ``fea.results``, not stored here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fea.core.geometry import BodiesAll, BodySelector
from fea.core.units import Point, Time

STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx")

#: SI unit of each stored field ("1" = dimensionless).
FIELD_UNITS = {
    "displacement": "m",
    "velocity": "m/s",  # (n_nodes, 3), dynamic steps
    "acceleration": "m/s^2",  # (n_nodes, 3), dynamic steps
    "temperature": "K",
    "stress": "Pa",
    "strain": "1",
    "reaction_force": "N",
    "reaction_heat": "W",
    "heat_flux": "W/m^2",
    "plastic_strain": "1",
    "stress_ip": "Pa",
    "strain_ip": "1",  # (n_tets, n_ip, 6), same points and order as ``stress_ip``
    "plastic_strain_ip": "1",  # (n_tets, n_ip), equivalent plastic strain
    "stress_error": "1",
}

#: Nodal fields a value or a mean can be read from, and how many components each has.
SELECTABLE_FIELDS = {"displacement": 3, "velocity": 3, "acceleration": 3, "temperature": 1}

StepKind = Literal["static", "mode", "buckling_mode", "increment", "time", "thermal"]
Status = Literal["pass", "warn", "fail", "info"]


class Check(BaseModel):
    """One verification gate on a result, e.g. residual, force balance, mesh quality."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: Status
    message: str
    value: float | None = None
    limit: float | None = None
    details: dict[str, Any] | None = None  # JSON-safe data behind the message, e.g. element ids and centroids
    kind: Literal["gate", "error_band", "note"] = "gate"
    unit: str | None = None  # unit of ``value`` and ``limit`` when they have one


class Assumption(BaseModel):
    """Something taken as true for this run. ``source`` says who decided it."""

    model_config = ConfigDict(extra="forbid")

    text: str
    source: Literal["owner", "default", "engine"] = "default"
    topic: str = "general"  # geometry, material, load, support, mesh, solver, physics, scope


class Provenance(BaseModel):
    """How a result was produced."""

    model_config = ConfigDict(extra="allow")

    backend: str  # "inhouse-gpu", "inhouse-cpu", "ccx-multisolver", "ccx-conda"
    linear_solver: str | None = None
    precision: str | None = None  # "fp64", "fp32-factor+fp64-pcg", ...
    device: str | None = None
    iterations: int | None = None
    residual: float | None = None  # final relative residual
    n_nodes: int = 0
    n_elements: int = 0
    n_dof: int = 0
    timings: dict[str, float] = Field(default_factory=dict)  # seconds per stage
    versions: dict[str, str] = Field(default_factory=dict)
    started: str | None = None  # ISO 8601
    finished: str | None = None
    notes: list[str] = Field(default_factory=list)


class ConfidenceCard(BaseModel):
    """The evidence that travels with a result."""

    model_config = ConfigDict(extra="forbid")

    status: Status
    fidelity: str  # the dial setting the run used
    #: quantity -> relative band, e.g. {"stress": 0.1}. None = unknown: the engine never invents a band.
    error_band: dict[str, float | None] = Field(default_factory=dict)
    error_band_method: dict[str, str] = Field(default_factory=dict)  # quantity -> how its band was obtained
    checks: list[Check] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    scope: list[str] = Field(default_factory=list)  # what the bands do and do not cover
    #: quantity -> error sources its band leaves out, so a client never shows a band as the whole error. Each entry
    #: is JSON-safe: {"source": str, "text": str} plus, when the source was measured, "low", "high" and "unit"
    #: (the range the quantity moves over), e.g. the film coefficients of an electronics cooling result.
    other_errors: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class _Selection(BaseModel):
    """What the two ways of reading one number from a nodal field have in common."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    field: Literal["displacement", "velocity", "acceleration", "temperature"]
    #: x, y, z or the length of the vector; None for temperature, which has one component.
    component: Literal["x", "y", "z", "magnitude"] | None = None
    #: Time in s, linear between the stored steps around it and never outside them; None = the last step.
    time: Time | None = None

    @model_validator(mode="after")
    def _component_fits(self):
        vector = SELECTABLE_FIELDS[self.field] == 3
        if vector and self.component is None:
            raise ValueError(f"{self.field} is a vector: say which component (x, y, z or magnitude)")
        if not vector and self.component is not None:
            raise ValueError(f"{self.field} has no components: leave 'component' out")
        return self


class ValueAtPoint(_Selection):
    """A field at a point of the undeformed part, interpolated in the element that holds the point."""

    kind: Literal["value_at_point"] = "value_at_point"
    point: Point


class BodyMean(_Selection):
    """The mass-weighted mean of a field over bodies. For displacement and velocity it is the motion of their
    centre of mass; ``magnitude`` is the length of the mean vector, not the mean of the lengths."""

    kind: Literal["body_mean"] = "body_mean"
    bodies: BodySelector = Field(default_factory=BodiesAll)


FieldSelection = Annotated[ValueAtPoint | BodyMean, Field(discriminator="kind")]

#: What a dynamic run records all through the event, much finer than its stored steps. Forces are vectors in N:
#: ``wall_force`` is the force of a rigid wall on the parts, ``pair_force`` the force of side b of a contact pair on
#: side a. ``max_penetration`` is in m, the rest are energies in J, ``mechanical`` being kinetic + internal.
HistorySeries = Literal["wall_force", "pair_force", "max_penetration", "kinetic", "internal", "mechanical", "strain", "plastic",
                        "viscous", "damping", "external", "contact_work", "contact_penalty", "contact_friction", "contact_wall_work"]
FORCE_SERIES = ("wall_force", "pair_force")
BODY_SERIES = ("kinetic", "internal", "mechanical")  # those that can be asked for one body


class HistoryValue(BaseModel):
    """One number from a history: a recorded series, or a value or body mean followed over the stored steps.

    ``of`` picks one wall (its name or its place in ``rigid_walls``), one contact pair (its place in ``contacts``) or, for
    an energy, one body (its name); None takes all of them together. ``reduce`` works on the part from ``since`` to ``until``:

    * ``max``, ``min``, ``last``, ``mean``, and ``impulse`` (the time integral of a force, N s);
    * ``time_of_max``, ``time_of_min``;
    * ``first_time``, ``last_time``: when the size of the series first and last is above ``level``. For a force and the level
      0 that is the first and the last contact. ``duration`` is the time between the two.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["history"] = "history"
    series: HistorySeries | FieldSelection
    of: str | int | None = None
    component: Literal["x", "y", "z", "magnitude"] | None = None  # of a force; a field selection names its own
    reduce: Literal["max", "min", "last", "mean", "impulse", "time_of_max", "time_of_min", "first_time", "last_time", "duration"]
    level: float = Field(default=0.0, ge=0.0)  # in the unit of the series
    since: Time | None = None  # None = from the start
    until: Time | None = None  # None = to the end

    @model_validator(mode="after")
    def _fits(self):
        force = self.series in FORCE_SERIES if isinstance(self.series, str) else False
        if force and self.component is None:
            raise ValueError(f"{self.series} is a vector: say which component (x, y, z or magnitude)")
        if not force and self.component is not None:
            raise ValueError("only a force takes 'component' here: a field selection names its own, an energy has none")
        if self.reduce == "impulse" and not force:
            raise ValueError("an impulse is the time integral of a force")
        if force and self.reduce in ("mean", "impulse") and self.component == "magnitude":
            raise ValueError(f"the {self.reduce} of a force has a direction: ask for x, y or z")
        if self.level and self.reduce not in ("first_time", "last_time", "duration"):
            raise ValueError("'level' belongs to first_time, last_time and duration")
        if self.of is not None and not force and self.series not in BODY_SERIES:
            raise ValueError("'of' picks a wall, a contact pair, or a body for its kinetic, internal or mechanical energy")
        if not isinstance(self.series, str) and self.series.time is not None:
            raise ValueError("a selection followed over the steps has no time of its own: use 'since' and 'until'")
        if self.since is not None and self.until is not None and not self.since < self.until:
            raise ValueError("'since' must be before 'until'")
        return self


@dataclass(eq=False)
class ResultStep:
    """One load case, mode, increment or time point."""

    index: int
    kind: StepKind
    value: float  # load factor, frequency [Hz], buckling load factor, or time [s]
    label: str = ""
    node_fields: dict[str, np.ndarray] = field(default_factory=dict)
    elem_fields: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)  # JSON-safe per-step scalars


@dataclass(eq=False)
class ResultSet:
    """Everything a study run returns."""

    study: dict[str, Any]  # the resolved StudySpec, as a dict
    steps: list[ResultStep]
    provenance: Provenance
    #: Headline numbers, JSON-safe. A dynamic run keeps its energy record here as ``energy_history``: a dict of
    #: equally long lists, one entry per record, with ``time`` (s) and the energies (J).
    summary: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    assumptions: list[Assumption] = field(default_factory=list)
    confidence: ConfidenceCard | None = None

    def step(self, index: int = -1) -> ResultStep:
        return self.steps[index]


def von_mises(stress: np.ndarray) -> np.ndarray:
    """Von Mises equivalent stress from (..., 6) components in ``STRESS_COMPONENTS`` order."""
    s = np.asarray(stress)
    xx, yy, zz, xy, yz, zx = (s[..., i] for i in range(6))
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy**2 + yz**2 + zx**2))
