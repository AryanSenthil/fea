"""Study preflight: catch a study that cannot work, or does not mean what its author thinks, before any solve.

``check_study`` reads the study, and the mesh and geometry model when given, and returns one
``PreflightCheck`` per finding. ``fail`` blocks the run; ``warn`` does not; ``info`` records a fact; ``pass``
records a check that found nothing. Each message says what is wrong and why it matters; ``hint`` says what to
do. Items are named by their JSON path in the study (``loads[0]`` is the first load), so a client can edit
exactly that item. Every numeric limit lives in ``PreflightLimits`` for the owner to review.

Nothing here runs a solver. Rough estimates (nominal stress, deflection, Euler load) use textbook beam
formulas on the part's dimensions; each message shows the formula and the numbers it used.
"""

from __future__ import annotations

import difflib
import importlib
import logging
import math
import os
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from types import ModuleType
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.optimize import brentq

from fea.core.errors import FeaError
from fea.core.geometry import GeometryModel
from fea.core.materials import Material
from fea.core.mesh import TET_FACES, Mesh
from fea.core.results import Check
from fea.core.study import (
    SCHEMA_VERSION,
    STRUCTURAL_TYPES,
    TEMPERATURE_FIELD_LOADS,
    THERMAL_TYPES,
    BucklingOptions,
    Convection,
    CoolingEnvironment,
    Displacement,
    EdgeDisplacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    LinearTemperature,
    MomentLoad,
    PressureLoad,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
    ThermalOptions,
    added_inputs,
)
from fea.studies.describe import (
    StudyFacts,
    axis_label,
    cooled_face_ids,
    edges_text,
    faces_text,
    format_direction,
    format_point,
    format_quantity,
    format_vector,
    material_display_name,
    moving_air,
)
from fea.studies.extras import (
    ENGINES,
    LINEAR_OPTIONS,
    engine_of,
    engine_that_reads,
    keys_read,
    known_keys,
    newer_name,
)

__all__ = [
    "PreflightCheck", "PreflightLimits", "RigidModes", "blocking", "check_study", "describe_motions",
    "rigid_body_modes", "study_flags", "sudden_items", "untimed_items",
]

log = logging.getLogger(__name__)


def _sharp_edge_angle() -> float:
    from fea.fem.error import SHARP_EDGE_ANGLE_DEG

    return SHARP_EDGE_ANGLE_DEG


class PreflightLimits(BaseModel):
    """Every number preflight compares against. Defaults are suggestions for the owner to review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # rigid-body freedom
    rigid_free_tol: float = Field(1e-6, description="a rigid motion is free when the supports resist it by less than this fraction of the stiffest one")
    # plausible material values for an engineering solid (SI)
    youngs_modulus_range: tuple[float, float] = (1e5, 1.2e12)  # Pa: soft foam to diamond
    density_range: tuple[float, float] = (5.0, 23000.0)  # kg/m^3: aerogel to osmium
    poisson_range: tuple[float, float] = (0.0, 0.495)  # above: nearly incompressible, TET10 can lock
    expansion_range: tuple[float, float] = (1e-7, 3e-4)  # 1/K: fused silica to elastomers
    conductivity_range: tuple[float, float] = (0.01, 2500.0)  # W/(m K): aerogel to diamond
    specific_heat_range: tuple[float, float] = (100.0, 5000.0)  # J/(kg K): lead to water
    yield_strength_range: tuple[float, float] = (1e5, 6e9)  # Pa
    yield_to_modulus_range: tuple[float, float] = (5e-5, 0.1)  # yield / E of real solids
    wave_speed_range: tuple[float, float] = Field((10.0, 2e4), description="m/s; sqrt(E/density) of real solids, from soft foam and rubber (tens) to diamond (18000). It catches a density in g/cm3, which lies inside density_range")
    # loads and conditions (SI)
    temperature_range: tuple[float, float] = (100.0, 2000.0)  # K; below 100 K usually means degrees C typed as K
    cold_temperature: float = Field(173.15, description=(
        "K (-100 degC). The coldest air ever measured on Earth is 184 K and the stratosphere is 217 K, so a temperature below "
        "this is cryogenic work or a bare Celsius number read as kelvin. Every such temperature is reported; it blocks the "
        "run when it enters the solve, is a round number of kelvin (what a missing unit looks like) and no material in "
        "use states data for that range (see _check_temperatures for the cases that stay warnings)"))
    cool_temperature_range: tuple[float, float] = Field((173.15, 253.15), description=(
        "K (-100 to -20 degC). A bare number in here is a real winter or freezer temperature, and also what '200' gives when degrees "
        "Celsius were meant: it is named in a warning and never blocks"))
    pressure_range: tuple[float, float] = (100.0, 1e10)  # Pa
    gravity_range: tuple[float, float] = (0.1, 200.0)  # m/s^2; 9810 is mm/s^2 typed as m/s^2
    film_coefficient_range: tuple[float, float] = (0.5, 1e5)  # W/(m^2 K): still air to boiling
    contact_conductance_range: tuple[float, float] = (1.0, 1e7)  # W/(m^2 K): an air gap of 25 mm to a soldered joint
    # electronics cooling: the first three are the ranges of the property formulas in fea.cooling.fluids
    air_temperature_range: tuple[float, float] = (250.0, 1000.0)  # K
    water_temperature_range: tuple[float, float] = (274.0, 373.0)  # K, liquid
    air_pressure_range: tuple[float, float] = (1e3, 1e6)  # Pa
    fluid_speed_max: float = Field(50.0, description="m/s; above this a cooling flow is probably a unit slip")
    nominal_rise_air: float = Field(30.0, description="K above the air, used to judge the flow regime when no estimate can be made")
    nominal_rise_water: float = Field(3.0, description="the same for a part in water, which carries heat away far better")
    hot_part_temperature: float = Field(423.15, description="K; an estimated part temperature above this (150 degC) suggests a slip in power or size")
    part_size_range: tuple[float, float] = (1e-3, 10.0)  # m, largest dimension
    cancel_tol: float = Field(1e-6, description="loads cancel when |net force| is below this fraction of the sum of |force|")
    closed_surface_tol: float = Field(1e-3, description="a pressure's net force is zero when |sum of area*normal| is below this fraction of its area")
    # magnitude sanity (rough estimates)
    far_stress_ratio: float = Field(10.0, description="nominal stress / yield above which a unit slip is suspected")
    tiny_stress_ratio: float = Field(1e-6, description="nominal stress / yield below which a unit slip is suspected")
    far_strain: float = Field(0.05, description="nominal stress / E above which the load is far beyond an engineering solid (no yield given)")
    far_deflection_ratio: float = Field(1.0, description="estimated deflection / part size above which a unit slip is suspected")
    # study-type fit
    yield_ratio_nonlinear: float = Field(1.0, description="nominal stress / yield above which a linear study is suspect")
    large_deflection_ratio: float = Field(0.5, description="estimated deflection / section depth above which small-displacement theory is suspect")
    buckling_load_ratio: float = Field(0.1, description="compressive load / Euler estimate above which a buckling check is suggested")
    buckling_slenderness: float = Field(20.0, description="effective length / radius of gyration below which buckling is not flagged (the part yields first)")
    # mesh
    min_face_triangles: int = Field(6, description="fewest triangles on a loaded or supported face")
    min_elements_through_thickness: float = Field(2.0, description="fewest elements through a wall, compared with the measured count rounded to whole layers")
    thin_area_fraction: float = Field(0.01, description="share of a body's surface that must be too coarse through its wall before it is reported; smaller patches are usually edges, not walls")
    sharp_corner_angle: float = Field(default_factory=_sharp_edge_angle, description="degrees between the faces of an inside corner above which it counts as sharp: the confidence card's own number (fea.fem.error.SHARP_EDGE_ANGLE_DEG)")
    explicit_max_increments: float = Field(1e6, description="explicit time increments above which a dynamic study is impractical")
    explicit_step_factor: float = Field(0.177, description="explicit time step over (smallest element height / wave speed) for 10-node elements, as measured on CalculiX 2.24")
    mesh_elements_max: float = Field(2e7, description="estimated element count (part volume over the volume of one element of the asked size) above which the element size is probably a unit slip")
    # options
    solver_tolerance_max: float = Field(1e-6, description="solver.tolerance (relative residual of an iterative solve) above which the answer may be visibly unconverged; at 0.5 a test bar's loads and reactions were 0.4 percent out of balance")
    threads_max: int = Field(1024, description="thread count above which the run is blocked: no machine has that many cores, and CalculiX 2.24 crashed when asked for 20000")
    buckling_accuracy_max: float = Field(1e-3, description="buckling.accuracy (relative accuracy of the load factors) above which the factors are loose; at 0.01 CalculiX's third factor of a test bar was 0.9 percent off")
    increment_growth: float = Field(1.5, description="largest growth of a load increment from one to the next, used to tell whether nonlinear.max_increments can reach the full load; the in-house solver and CalculiX both use 1.5")
    time_steps_max: float = Field(1e6, description="duration / first time increment above which an implicit or thermal transient is impractical")
    output_states_max: float = Field(1e4, description="duration / output interval above which the saved history is impractically large")
    amplitude_factor_max: float = Field(100.0, description="largest |factor| of an amplitude before a unit slip is suspected (a factor multiplies the item's value; it is not the value)")
    friction_max: float = Field(1.5, description="friction coefficient above which a slip is suspected (dry metals 0.1 to 0.8, rubber up to about 1.5)")
    damping_ratio_max: float = Field(10.0, description="damping of the part's lowest lengthwise vibration over critical damping, above which the Rayleigh coefficients are probably a slip (a damping ratio typed as a coefficient)")
    event_crossings_min: float = Field(1.0, description="duration of a dynamic event over the time a stress wave needs to cross the part, below which the far end has not felt the load yet")
    plastic_strain_max: float = Field(2.0, description="largest plastic strain of a plastic curve before a percentage is suspected (metals break below a true strain of about 1.5)")
    elements_per_circle_max: int = Field(360, description="mesh.elements_per_circle above which a slip is suspected")
    elements_through_thickness_max: int = Field(50, description="mesh.elements_through_thickness above which a slip is suspected")
    residual_tolerance_max: float = Field(0.05, description="nonlinear.residual_tolerance (force out of balance over the applied force) above which an increment counts as converged far from equilibrium; CalculiX's own default is 0.005, the in-house solver's 1e-8")
    correction_tolerance_max: float = Field(0.1, description="nonlinear.correction_tolerance above which the same holds; CalculiX's own default is 0.01, the in-house solver's 1e-6")
    iterations_min: int = Field(3, description="nonlinear.max_iterations below which hardly any nonlinear increment can converge (even a linear one takes 2: solve, then confirm)")
    start_speed_ratio_max: float = Field(0.3, description="start speed (or wall speed) over the wave speed sqrt(E/density), which is about the strain of the first impact, above which a unit slip is suspected")
    wall_gap_ratio_max: float = Field(10.0, description="distance from the part to a rigid wall over the part size above which the wall's position is probably in the wrong unit")
    critical_reynolds_range: tuple[float, float] = Field((2e4, 4e6), description="environment.critical_reynolds: from a layer disturbed at once by a rough flow to a very calm flow over a smooth plate")
    contact_penalty_range: tuple[float, float] = Field((0.005, 1.0), description="explicit_contact_penalty: impacts were measured with 0.01, 0.05 (the default) and 0.2; far above, a run diverges, far below, the surfaces sink into each other")
    envelope_ratio_max: float = Field(0.02, description="mesh.envelope over the part size above which the meshed shape is no longer the part (the mesher's own choice is about 0.001)")
    prescribed_displacement_ratio: float = Field(0.2, description="prescribed displacement / part size above which a unit slip is suspected (a bare number is metres)")
    mode_share_max: float = Field(0.1, description="modes asked for over the unknowns of the mesh above which the count is named: the solver is made for a few modes of a large model, and in a test bar the mode at this share lay 11 percent above its value on a mesh with four times the unknowns")
    mode_count_max: int = Field(200, description="modes asked for above which the count is named, whatever the mesh: ten times the top of the usual 6 to 20")
    mode_seconds: tuple[float, float] = Field((1.9e-6, 3.6e-9), description="seconds per unknown to find n vibration modes: the first times n, the second times n squared. Timed with the in-house solver on 4 processor threads: 20 to 1,600 modes of 8,019 unknowns and 20 to 800 of 32,955")
    buckling_mode_time_factor: float = Field(1.5, description="time of n buckling modes over that of n vibration modes, as timed (200 to 800 modes of 8,019 unknowns)")
    ccx_contact_step_factor: float = Field(0.32, description="CalculiX's explicit time step with a contact over its step without one, as it chose in the one measured case (4.0e-9 s against 1.243e-8 s: steel, 2 mm elements, a frictional contact, CalculiX 2.24)")
    ccx_explicit_seconds: float = Field(1.4e-4, description="seconds per element and time increment of an explicit CalculiX run with a contact, as measured (353 increments of 14,063 elements in 690 s on 8 threads)")
    ccx_explicit_time_max: float = Field(1800.0, description="s; estimated time of an explicit CalculiX run with a contact above which it is named before the run")


class PreflightCheck(Check):
    """A ``Check`` with what to do about it and where. ``to_check`` folds the hint into the message."""

    hint: str = ""
    subject: str | None = None  # JSON path of the offending item, e.g. "loads[0]"
    faces: list[int] = Field(default_factory=list)
    #: A failing check that the solver makes too: running past it cannot work, so it is not offered. Not in a dump.
    final: bool = Field(default=False, exclude=True)

    def to_check(self) -> Check:
        """A plain contract ``Check``: the hint is appended to the message and kept, with the item, in ``details``."""
        message = f"{self.message} What to do: {self.hint}" if self.hint else self.message
        details = dict(self.details or {})
        details.update({k: v for k, v in (("hint", self.hint), ("subject", self.subject), ("faces", self.faces)) if v})
        return Check(name=self.name, status=self.status, message=message, value=self.value, limit=self.limit,
                     details=details or None, kind=self.kind, unit=self.unit)


def blocking(checks: list[Check]) -> list[Check]:
    """The checks that block the run (status ``fail``)."""
    return [c for c in checks if c.status == "fail"]


# ------------------------------------------------------------------------------------------ type tables
_S = StudyType
#: Study types whose solve breaks down when a rigid-body motion is left free.
NEEDS_FULL_RESTRAINT = frozenset({_S.STATIC, _S.BUCKLING, _S.THERMAL_STRESS, _S.NONLINEAR_STATIC, _S.QUASI_STATIC})
#: Study types where an unrestrained body is legitimate (free-free modes, free flight).
FREE_BODY_OK = frozenset({_S.MODAL, _S.DYNAMIC})
#: Study types that need a mechanical load (or a prescribed displacement) to have a non-zero answer.
NEEDS_LOAD = frozenset({_S.STATIC, _S.NONLINEAR_STATIC, _S.QUASI_STATIC, _S.DYNAMIC})
#: Study types solved with small displacements and a linear material.
LINEAR_TYPES = frozenset({_S.STATIC, _S.THERMAL_STRESS, _S.BUCKLING})
NONLINEAR_TYPES = frozenset({_S.NONLINEAR_STATIC, _S.QUASI_STATIC, _S.DYNAMIC})
#: Study types in which no engine has contact: bodies are joined by shared nodes, or not at all. The one exception is the
#: heat across a contact, which the in-house thermal solver works out between separate meshes (``_heat_contact``).
NO_CONTACT_TYPES = frozenset({_S.STATIC, _S.MODAL, _S.BUCKLING, _S.THERMAL, _S.THERMAL_STRESS})
#: Study types with no time axis: amplitudes have no effect (the full load is applied).
NO_TIME_TYPES = frozenset({_S.STATIC, _S.MODAL, _S.BUCKLING})
PURE_THERMAL = frozenset({_S.THERMAL, _S.ELECTRONICS_COOLING})
#: Study types whose stress is read (frequencies and buckling factors converge despite a sharp corner).
STRESS_TYPES = frozenset({_S.STATIC, _S.THERMAL_STRESS, _S.NONLINEAR_STATIC, _S.QUASI_STATIC, _S.DYNAMIC})

#: Material properties a study needs: (property, study flag that needs it, what it is for).
PROPERTY_NEEDS: tuple[tuple[str, str, str], ...] = (
    ("density", "inertia", "the mass of a modal or dynamic study"),
    ("density", "gravity", "the weight under the gravity load"),
    ("thermal_expansion", "temperature_to_strain", "turning a temperature change into strain"),
    ("conductivity", "heat_conduction", "conducting heat through the part"),
    ("specific_heat", "heat_storage", "storing heat in a transient thermal study"),
)
_PROPERTY_LABEL = {"density": "density", "thermal_expansion": "thermal expansion coefficient",
                   "conductivity": "thermal conductivity", "specific_heat": "specific heat"}
#: Failing checks that every engine makes too, so a run past them cannot work and is not offered. Each failing check of this file
#: was tried past the check on every engine (tests/studies/test_preflight_overrides.py); where it depends on the engine or on
#: the study, the check says ``final`` itself.
_EVERY_ENGINE_REFUSES = frozenset({
    "edge_not_found", "support_empty", "support_conflict", "start_velocity_conflict", "rigid_wall_side", "material_property_missing",
    "temperature_field_range", "thermal_source_present", "thermal_level_fixed", "thermal_body_level", "time_options_present",
    "cooling_environment_present", "cooling_backend", "cooling_contacts", "cooled_faces_present",
    "emissivity_range", "backend_support",
})
_HEAT_INPUTS = (HeatFlow, HeatFluxLoad, InternalHeat)
_HEAT_LEVEL = (FixedTemperature, Convection, Radiation)
_SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant, W/(m^2 K^4)
_NOMINAL_SIZE = 0.1  # m, for judging the flow regime when no model is given
_ESTIMATE_UPDATES = 12  # most film updates in the one-temperature estimate


def _transient_thermal(study: StudySpec) -> bool:
    return StudyType(study.type) in THERMAL_TYPES and study.thermal_options.transient


def _solves_thermal(study: StudySpec) -> bool:
    t = StudyType(study.type)
    return t in PURE_THERMAL or (t == _S.THERMAL_STRESS and study.temperature_from is None and bool(study.thermal))


def study_flags(study: StudySpec) -> dict[str, bool]:
    """Which physics the study switches on; ``PROPERTY_NEEDS`` keys on these."""
    t = StudyType(study.type)
    loads = study.loads
    return {
        "inertia": t in (_S.MODAL, _S.DYNAMIC),
        "gravity": t in STRUCTURAL_TYPES and any(isinstance(x, Gravity) for x in loads),
        "temperature_to_strain": t == _S.THERMAL_STRESS
        or (t in STRUCTURAL_TYPES and any(isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for x in loads)),
        "heat_conduction": _solves_thermal(study),
        "heat_storage": _solves_thermal(study) and study.thermal_options.transient,
    }


def counts_strain_from_reference(study: StudySpec) -> bool:
    """Whether the study counts thermal strain from ``reference_temperature``: a temperature field load in a study that reads
    loads, or a thermal stress study that solves or reads temperatures. A temperature change load is a difference and does not."""
    t = StudyType(study.type)
    fields = t in STRUCTURAL_TYPES and t != _S.MODAL and any(isinstance(x, TEMPERATURE_FIELD_LOADS) for x in study.loads)
    return fields or (t == _S.THERMAL_STRESS and bool(study.thermal or study.temperature_from))


def untimed_items(study: StudySpec) -> list[str]:
    """Paths of the loads and non-zero prescribed displacements that follow no amplitude."""
    moving = [f"supports[{i}]" for i, s in enumerate(study.supports)
              if isinstance(s, (Displacement, EdgeDisplacement)) and not s.amplitude and any((s.ux, s.uy, s.uz))]
    return moving + [f"loads[{i}]" for i, ld in enumerate(study.loads) if not ld.amplitude]


def sudden_items(study: StudySpec) -> list[str]:
    """Of :func:`untimed_items`, those that start like a sudden step.

    Gravity on a part that falls is none: with no support, or with a velocity at time zero, the part is already
    moving under it, and there is no rest position it could overshoot.
    """
    falls = not study.supports or any(
        np.any(v.velocity) or (v.angular_velocity is not None and np.any(v.angular_velocity)) for v in study.initial_velocity)
    gravity = {f"loads[{i}]" for i, ld in enumerate(study.loads) if isinstance(ld, Gravity)} if falls else set()
    return [path for path in untimed_items(study) if path not in gravity]


# --------------------------------------------------------------------------------------- the runner
@dataclass(eq=False)
class _Run:
    study: StudySpec
    facts: StudyFacts
    limits: PreflightLimits
    out: list[PreflightCheck] = field(default_factory=list)
    mesh_checks: Any = None  # the mesh engine's quality gate for this mesh, when the caller has it (see check_study)
    n_nodes: int | None = None  # of the mesh of the run, also when only its record was read

    @property
    def type(self) -> StudyType:
        return StudyType(self.study.type)

    def add(self, name: str, status: str, message: str, hint: str = "", *, subject: str | None = None,
            faces=(), value: float | None = None, limit: float | None = None, final: bool | None = None) -> None:
        if final is None:
            final = status == "fail" and name in _EVERY_ENGINE_REFUSES
        self.out.append(PreflightCheck(name=name, status=status, message=message, hint=hint, subject=subject,
                                       faces=[int(f) for f in faces], value=value, limit=limit, final=final,
                                       kind="note" if status == "info" else "gate"))

    @property
    def scheme(self) -> str:
        return self.study.transient.scheme if self.study.transient is not None else "implicit"

    @cached_property
    def engine(self) -> str | None:
        """The engine this study would run on, by its name in ``fea.studies.extras.ENGINES``; None when none can run it as
        it stands (other checks say why) or nobody can tell."""
        asked = self.study.solver.backend
        if asked == "auto":
            if self.backends is None:
                return None
            cells, order = self.backends
            asked = next((name for name in order if cells[name].status == "yes"), "")
        return engine_of(self.type.value, asked) if asked else None

    @cached_property
    def backends(self) -> tuple[Mapping[str, Any], list[str]] | None:
        return _backend_cells(self)

    @cached_property
    def one_step(self) -> bool:
        """Whether CalculiX solves this nonlinear static or quasi-static study in one linear step, without increments."""
        steps, mesh = _optional("fea.ccx.steps_nonlinear"), self.facts.mesh
        if self.engine != "ccx" or self.type not in (_S.NONLINEAR_STATIC, _S.QUASI_STATIC) or mesh is None or steps is None:
            return False
        try:
            return steps.is_linear_model(self.study, mesh, {b: m for b, m in self.facts.material_by_body.items() if m is not None})
        except FeaError as exc:
            log.debug("preflight does not know whether CalculiX solves this model in one step: %s", exc)
            return False

    @property
    def in_time(self) -> bool:
        """Whether the study follows a time: an event, or a transient thermal study."""
        return self.type in _EVENTS or _transient_thermal(self.study)

    @property
    def reads_loads(self) -> bool:
        return self.type in STRUCTURAL_TYPES and self.type != _S.MODAL

    def refuses(self, where: str) -> bool:
        """Whether the engine stops at a wrong selection of the item at this path. The mesh sizes and the materials are settled before a
        run, and the in-house engines pass over an item that this type of study does not read; CalculiX looks at every one."""
        kind = re.split(r"[\[.]", where, maxsplit=1)[0]
        if kind in ("mesh", "materials"):
            return False
        read = {"loads": self.reads_loads, "supports": self.type in STRUCTURAL_TYPES, "thermal": _solves_thermal(self.study)}.get(kind, True)
        return read or self.engine == "ccx"

    def ids(self, selector) -> list[int]:
        """Known face ids of a selector (unknown and unresolved ones dropped; those are reported elsewhere)."""
        ids = self.facts.face_ids(selector)
        if ids is None:
            return []
        return [f for f in ids if self.facts.face(f).known is not False]

    @cached_property
    def groups(self) -> tuple[list[list[int]], str]:
        """``body_groups`` of this study, worked out once: three check families ask for it."""
        return body_groups(self)

    @cached_property
    def heat_contacts(self) -> list[tuple[tuple[str, str, str] | None, Any]]:
        """For every contact, what the solver that passes heat across contacts says of it, worked out once: its refusal
        (``fea.fem.thermal_contact.contact_refusal``, with the mesh when there is one) and the interface it found, or
        None. Empty without that solver."""
        heat, out = _optional("fea.fem.thermal_contact"), []
        if heat is None:
            return out
        for c in self.study.contacts:
            a, b = self.ids(c.faces_a), self.ids(c.faces_b)
            found: list[Any] = []
            problem = heat.contact_refusal(c, self.facts.mesh if a and b else None, a, b, touching=True, found=found)
            out.append((problem, found[0] if found else None))
        return out

    @cached_property
    def thermal_parts(self) -> tuple[list[list[int]], dict[tuple[int, int], float], dict[tuple[int, int], Any]] | None:
        """Of a thermal study with its mesh: the parts that share no nodes, the area over which faces of different parts
        lie against each other, and the largest distance found there (``fea.fem.thermal_contact.touching_shares``).
        None without the mesh, for another study, and for a mesh in one part."""
        mesh, heat = self.facts.mesh, _optional("fea.fem.thermal_contact")
        if self.type is not _S.THERMAL or mesh is None or heat is None:
            return None
        groups, part = heat.separate_groups(mesh)
        if len(groups) <= 1:
            return None
        _, touching, gaps = heat.touching_shares(mesh, part[mesh.tri_tet])
        return groups, touching, gaps

    @cached_property
    def edges(self) -> dict[int, np.ndarray]:
        """Mesh nodes of every edge support, by its place in ``supports``. An edge the mesh does not have is reported here, once."""
        mesh, out = self.facts.mesh, {}
        constraints = _optional("fea.fem.constraints") if mesh is not None and any(
            isinstance(s, EdgeDisplacement) for s in self.study.supports) else None
        for i, s in enumerate(self.study.supports):
            if constraints is None or not isinstance(s, EdgeDisplacement):
                continue
            a, b = self.ids(s.edges.faces_a), self.ids(s.edges.faces_b)
            if not a or not b:
                continue  # reported with the selections
            try:
                out[i] = constraints.edge_nodes(mesh, a, b, near=s.edges.near)
            except FeaError as exc:
                self.add("edge_not_found", "fail", f"supports[{i}] (edge_displacement) is on {edges_text(s.edges, self.facts)}, but {exc.message}.",
                         _sentence(exc.hint or "choose two faces that border each other"), subject=f"supports[{i}].edges",
                         faces=sorted({*a, *b}))
        return out


def check_study(
    study: StudySpec,
    *,
    mesh: Mesh | None = None,
    geometry: GeometryModel | None = None,
    materials: dict[int, Material] | None = None,
    limits: PreflightLimits | None = None,
    mesh_checks: Mapping[str, Any] | BaseModel | Sequence[Check] | None = None,
    mesh_nodes: int | None = None,
) -> list[PreflightCheck]:
    """Every preflight finding for the study, in a fixed order. Any ``fail`` means: do not run it.

    ``mesh_checks`` is what the caller already has of the mesh engine's quality gate for this same mesh: the stored
    quality report (``mesh.json["quality"]`` as it is on disk, or a ``MeshQuality``), or the list that
    ``fea.mesh.quality.quality_checks`` returned. Without it the gate is worked out here, which is the largest
    single cost on a big mesh (about 1.7 s at a million elements). A report is used only when it is of this mesh and
    was judged with the default limits (see ``_stored_gate``); otherwise the gate is worked out all the same, so
    passing a report never drops a check.

    ``mesh_nodes`` is the number of nodes of the mesh the run will use, for a caller that knows it and has not loaded the
    mesh: it tells whether the equations are few enough to be solved on the CPU, and so which settings do nothing.
    """
    run = _Run(study, StudyFacts(study, mesh=mesh, geometry=geometry, materials=materials), limits or PreflightLimits(),
               mesh_checks=mesh_checks, n_nodes=mesh.n_nodes if mesh is not None else mesh_nodes)
    # temperatures come first: a bare 25 read as 25 K changes every thermal number, and lists of findings get cut short
    for family in (_check_temperatures, _check_selections, _check_completeness, _check_cooling, _check_ignored, _check_options,
                   _check_unused_settings, _check_materials, _check_rigid_body, _check_conflicts, _check_events, _check_repeats, _check_loads, _check_heat_balance, _check_units,
                   _check_mesh, _check_backend):
        family(run)
    return run.out


def _face_items(study: StudySpec) -> Iterator[tuple[str, object, object]]:
    """(path, item, selector) for every face selector in the study."""
    for key, items in (("supports", study.supports), ("loads", study.loads), ("thermal", study.thermal)):
        for i, item in enumerate(items):
            if hasattr(item, "faces"):
                yield f"{key}[{i}]", item, item.faces
            elif hasattr(item, "edges"):
                yield f"{key}[{i}].edges.faces_a", item, item.edges.faces_a
                yield f"{key}[{i}].edges.faces_b", item, item.edges.faces_b
    for i, c in enumerate(study.contacts):
        yield f"contacts[{i}].faces_a", c, c.faces_a
        yield f"contacts[{i}].faces_b", c, c.faces_b
    for i, r in enumerate(study.mesh.refinements):
        yield f"mesh.refinements[{i}]", r, r.faces
    env = _cooling_env(study)
    if env is not None and env.faces is not None:
        yield "environment.faces", env, env.faces


def _item_word(item) -> str:
    """What the item is, for messages: its kind, or its role when it has none."""
    return getattr(item, "kind", None) or ("cooling environment" if isinstance(item, CoolingEnvironment) else "local mesh size")


def _body_items(study: StudySpec) -> Iterator[tuple[str, object]]:
    for i, a in enumerate(study.materials):
        yield f"materials[{i}]", a.bodies
    for key, items in (("loads", study.loads), ("thermal", study.thermal)):
        for i, item in enumerate(items):
            if hasattr(item, "bodies"):
                yield f"{key}[{i}]", item.bodies
    for i, item in enumerate(study.initial_velocity):
        yield f"initial_velocity[{i}]", item.bodies
    if study.general_contact is not None:
        yield "general_contact", study.general_contact.bodies


def _sentence(text: str) -> str:
    """An engine's hint as a sentence."""
    return f"{text[:1].upper()}{text[1:].rstrip('.')}."


def _support_faces(run: _Run, sup) -> list[int]:
    """Known faces a support holds (none for a support on an edge)."""
    return run.ids(sup.faces) if hasattr(sup, "faces") else []


def _support_where(run: _Run, sup) -> str:
    return edges_text(sup.edges, run.facts) if isinstance(sup, EdgeDisplacement) else faces_text(_support_faces(run, sup), run.facts)


def _support_centres(run: _Run) -> Iterator[tuple[object, int | None, np.ndarray]]:
    """(support, body, centre in m) of every supported face and edge whose place is known."""
    for i, s in enumerate(run.study.supports):
        for fid in _support_faces(run, s):
            ff = run.facts.face(fid)
            if ff.centroid is not None:
                yield s, ff.body, ff.centroid
        if i in run.edges:
            yield s, run.facts.face(run.ids(s.edges.faces_a)[0]).body, run.facts.mesh.nodes[run.edges[i]].mean(axis=0)


def _vec(v, kind: str = "force") -> str:
    v = np.asarray(v, dtype=np.float64)
    big = float(np.abs(v).max(initial=0.0))
    return format_vector(np.where(np.abs(v) < 1e-12 * big, 0.0, v), kind, 3)


# ---------------------------------------------------------------------------------------- temperatures
def _written_with_unit(kelvin: float) -> bool:
    """True when the value is a round number of degrees Celsius or Fahrenheit, as '-150 degC' or '-320 degF' give.

    A number written without a unit is read as kelvin and is not: 25 K is -248.15 degC and -414.67 degF.
    """
    celsius, fahrenheit = kelvin - 273.15, kelvin * 1.8 - 459.67
    return abs(celsius - round(celsius * 2.0) / 2.0) < 1e-6 or abs(fahrenheit - round(fahrenheit)) < 1e-6


def _iterates_from_start(run: _Run) -> bool:
    """Whether CalculiX iterates on the radiation of a steady study from ``thermal_options.initial_temperature``: a start far off fails."""
    options, usual = run.study.thermal_options, ThermalOptions().initial_temperature
    return (run.type == _S.THERMAL and not options.transient and options.initial_temperature != usual
            and any(isinstance(c, Radiation) for c in run.study.thermal) and run.engine == "ccx")


#: Nobody can tell from the study whether a unit was written, so no message may say that there was none.
_UNIT_LESS = "if it was written without a unit, it was read as kelvin"


def _check_temperatures(run: _Run) -> None:
    """Every absolute temperature of the study as it was read. A bare number is SI, so 25 is 25 K, not 25 degC.

    A temperature below ``cold_temperature`` or outside ``temperature_range`` is reported as
    ``temperature_plausible``, with the value in kelvin and in degrees Celsius and how to write the other one.
    Below ``cold_temperature`` the finding blocks the run when all of these hold; otherwise it is a warning:

    * the temperature enters the solve: a fixed or ambient temperature of a study that solves heat, the start
      of a transient, a temperature field given as a load, or the stress-free temperature of a study that counts
      strain from it;
    * it is not a round number of degrees Celsius or Fahrenheit (``'-150 degC'`` reads as 123.15 K, a forgotten
      unit as 25 K), so nothing shows that a unit was written;
    * no material in use states data for the cold range (``reference_temperature`` below ``cold_temperature``):
      with room-temperature properties the result is wrong whichever way the number was meant;
    * it is not a radiation sink of a study with no fluid around the part (deep space at 3 K is real).

    Inside ``cool_temperature_range`` a value that was not written with a unit is a warning: 200 can be 200 K in a freezer or
    200 degC without its unit, and only the owner knows. '-50 degC' is 223.15 K and is taken as written.
    """
    study, t, facts, lim = run.study, run.type, run.facts, run.limits
    solves, env = _solves_thermal(study), _cooling_env(study)
    fluid = env is not None or any(isinstance(c, Convection) for c in study.thermal)
    fields = t in STRUCTURAL_TYPES and t != _S.MODAL and any(isinstance(x, TEMPERATURE_FIELD_LOADS) for x in study.loads)
    strain = counts_strain_from_reference(study)
    not_solved = "this study does not solve heat from its thermal conditions"
    #: (path, kelvin, what it is, enters the solve, a radiation sink with no fluid around, why it changes nothing)
    found: list[tuple[str, float, str, bool, bool, str]] = [
        ("reference_temperature", study.reference_temperature, "the stress-free temperature", strain, False,
         "only a thermal stress study that solves or reads temperatures, or a study with a temperature field load, counts strain from it"),
        ("thermal_options.initial_temperature", study.thermal_options.initial_temperature, "the temperature the part starts at",
         solves and study.thermal_options.transient, False, "only a transient thermal study starts from it" if not _iterates_from_start(run) else
         "the steady answer does not depend on it, CalculiX only starts its iteration on the radiation from it"),
    ]
    if env is not None:
        found.append(("environment.air_temperature", env.air_temperature, f"the {env.fluid} temperature", True, False, ""))
        if env.surroundings_temperature is not None:
            found.append(("environment.surroundings_temperature", env.surroundings_temperature,
                          "the temperature of the surroundings the part radiates to", env.emissivity is not None, False,
                          "nothing radiates without an emissivity"))
    for i, c in enumerate(study.thermal):
        if isinstance(c, FixedTemperature):
            found.append((f"thermal[{i}].temperature", c.temperature, "a fixed temperature", solves, False, not_solved))
        elif isinstance(c, Convection):
            found.append((f"thermal[{i}].ambient_temperature", c.ambient_temperature, "the ambient temperature of a convection "
                          "condition", solves, False, not_solved))
        elif isinstance(c, Radiation):
            found.append((f"thermal[{i}].ambient_temperature", c.ambient_temperature, "the temperature a face radiates to",
                          solves, not fluid, not_solved))
    for i, ld in enumerate(study.loads):
        if isinstance(ld, LinearTemperature):
            found.append((f"loads[{i}].temperature", ld.temperature, "the temperature of a temperature field", fields, False,
                          f"a {t.value} study does not use loads"))
    listed: set[str] = set()
    for e in facts.material_entries:
        if e.material is not None and facts.material_key(e.material) not in listed:
            listed.add(facts.material_key(e.material))
            own = e.index is not None and not e.from_library
            found.append((f"materials[{e.index}].material.reference_temperature" if own else "materials",
                          e.material.reference_temperature,
                          f"the temperature the properties of {_material_where(run, e.material)} are given for", False, False,
                          "the properties are taken as constant, so it changes no number"))
    cold, (lo, hi) = lim.cold_temperature, lim.temperature_range
    mats = facts.materials_in_use()
    cryogenic = [m for m in mats if m.reference_temperature < cold]
    data = ("for " + " and ".join(sorted({format_quantity(m.reference_temperature, "temperature") for m in mats}))) if mats else (
        "not known")
    q = format_quantity
    for path, T, what, enters, sink, idle in found:
        if T > hi:
            run.add("temperature_plausible", "warn",
                    f"{path} ({what}) was read as {T:g} K, which is {q(T, 'temperature')}: above {hi:g} K. "
                    f"{_sentence(_UNIT_LESS)}", "Check the value and write it with its unit, e.g. '650 degC'.", subject=path, value=float(T),
                    limit=float(hi))
            continue
        if T >= max(cold, lo) and lim.cool_temperature_range[0] <= T <= lim.cool_temperature_range[1] and not _written_with_unit(T):
            run.add("temperature_plausible", "warn",
                    f"{path} ({what}) was read as {T:g} K, that is {q(T, 'temperature')}: {_UNIT_LESS}." + ("" if enters else f" It changes nothing here: {idle}."),
                    f"Write '{T:g} degC' if you meant Celsius; if {T:g} K is right, nothing has to change.", subject=path, value=float(T),
                    limit=float(lim.cool_temperature_range[1]))
        if T >= max(cold, lo):
            continue
        floor = f"{max(cold, lo):g} K ({q(max(cold, lo), 'temperature')})"
        if _written_with_unit(T):  # a round number of degrees: a unit was written, so this is a cold study, not a slip
            run.add("temperature_plausible", "warn",
                    f"{path} ({what}) is {q(T, 'temperature')}, which is {T:g} K: below {floor}. The material data are {data}"
                    ", and stiffness, expansion, conductivity and specific heat all change this far down."
                    + ("" if enters else f" It changes nothing here: {idle}."),
                    "Check that the material properties hold at this temperature; give properties for the cold range and set "
                    "the material's reference_temperature to the temperature they hold at.", subject=path, value=float(T),
                    limit=float(max(cold, lo)))
            continue
        said = (f"{path} ({what}) was read as {T:g} K, which is {q(T, 'temperature')}: {_UNIT_LESS}. If {T:g} °C "
                f"was meant, write '{T:g} degC' ({T + 273.15:g} K).")
        hint = f"Write the temperature with its unit, e.g. '{T:g} degC'."
        if not enters:
            status, why = "warn", f" It does not block the run: {idle}."
        elif sink:
            status, why = "warn", (" It does not block the run: no fluid surrounds the part in this study, and a radiation "
                                   "sink this cold is real in space or in a cryostat.")
        elif cryogenic:
            status, why = "warn", (f" It does not block the run: {_material_where(run, cryogenic[0])} states data for "
                                   f"{cryogenic[0].reference_temperature:g} K, so cryogenic work is taken as meant.")
        else:
            status = "fail"
            why = (f" It blocks the run: {T:g} K is below {floor} and the material data are {data}, so the result would be "
                   "wrong whichever was meant.")
            hint += (f" If {T:g} K is meant, give the material properties for that range and set the material's "
                     "reference_temperature to the temperature they hold at; the check then only warns.")
        run.add("temperature_plausible", status, said + why, hint, subject=path, value=float(T), limit=float(max(cold, lo)))


# ------------------------------------------------------------------------------------------ selections
def _check_selections(run: _Run) -> None:
    facts, study = run.facts, run.study
    unresolved = []
    for where, item, sel in _face_items(study):
        ids = facts.face_ids(sel)
        if ids is None:
            unresolved.append(where)
            continue
        if not ids:
            run.add("empty_selection", "fail", f"{where} ({_item_word(item)}) selects no faces, so it does nothing.",
                    "Select at least one face (by id, by name, or by a geometric rule that matches).", subject=where, final=run.refuses(where))
            continue
        missing = [f for f in ids if facts.face(f).known is False]
        if missing:
            source = "the mesh has no triangles on" if facts.face(missing[0]).in_mesh is False else "the geometry has no"
            run.add("unknown_face", "fail",
                    f"{where} ({_item_word(item)}) refers to {faces_text(missing)}, but {source} "
                    f"{'that face' if len(missing) == 1 else 'those faces'}. The item would act on nothing or stop the "
                    "solver.", "Pick face ids that exist (see the geometry or mesh face table), or re-resolve the selector "
                    "against the current geometry if the model changed.", subject=where, faces=missing, final=run.refuses(where))
    known = facts.all_body_ids
    for where, sel in _body_items(study):
        ids = facts.body_ids(sel)
        if sel.by != "all" and ids is None:
            unresolved.append(where)
            continue
        if ids is not None and known is not None:
            if not ids:
                run.add("empty_selection", "fail", f"{where} selects no bodies, so it does nothing.",
                        "Select at least one body, or use 'all'.", subject=where, final=run.refuses(where))
            missing = [b for b in ids if b not in known]
            if missing:
                run.add("unknown_body", "fail",
                        f"{where} refers to body {', '.join(map(str, missing))}, which the model does not have "
                        f"(bodies: {', '.join(map(str, known))}).", "Use body ids from the model's body table.",
                        subject=where, final=run.refuses(where))
    if unresolved:
        run.add("unresolved_selector", "warn",
                f"{len(unresolved)} selector(s) are not resolved to ids ({', '.join(unresolved[:6])}"
                f"{' ...' if len(unresolved) > 6 else ''}); preflight cannot see which faces they pick, so checks on "
                "those items were skipped.",
                "Resolve the study against the geometry first (fea.core.study.resolve_study), then run preflight again; or give "
                "the face or body ids directly.")
    if not facts.has_model:
        run.add("model_not_given", "info",
                "No mesh or geometry was given, so face-level checks (rigid-body freedom, areas, conflicts on shared "
                "nodes, load estimates) were skipped.", "Run preflight again with the mesh or the geometry model.")


# ---------------------------------------------------------------------------------------- completeness
def _mechanical_loads(study: StudySpec) -> list:
    return [x for x in study.loads if isinstance(x, (ForceLoad, PressureLoad, MomentLoad, Gravity, TemperatureChange, *TEMPERATURE_FIELD_LOADS))]


def _moving_supports(study: StudySpec) -> list:
    return [s for s in study.supports if isinstance(s, (Displacement, EdgeDisplacement)) and any(v for v in (s.ux, s.uy, s.uz))]


def _start_motions(study: StudySpec) -> list:
    """What sets an event going besides loads and supports: a start velocity, or a rigid wall that moves."""
    return [v for v in study.initial_velocity if any(v.velocity) or any(v.angular_velocity or ())] + [w for w in study.rigid_walls if any(w.velocity)]


def _check_completeness(run: _Run) -> None:
    study, t = run.study, run.type
    if t in STRUCTURAL_TYPES:
        if not study.supports:
            if t in FREE_BODY_OK:
                run.add("supports_present", "info",
                        f"The {t.value} study has no supports: the part is free in space"
                        + (", so the first six modes are rigid-body modes at about 0 Hz." if t == _S.MODAL else "."),
                        "That is right for a free-free test; add supports if the part is mounted.")
            else:
                run.add("supports_present", "fail",
                        f"The {t.value} study has no supports. Nothing holds the part, so a static solve has no unique "
                        "answer (the stiffness matrix is singular).",
                        "Add a fixed support, a displacement support or frictionless supports where the part is mounted.", final=run.scheme != "explicit")
        else:
            run.add("supports_present", "pass", f"{len(study.supports)} support(s) defined.")
    if t in NEEDS_LOAD:
        if _mechanical_loads(study) or _moving_supports(study) or _start_motions(study):
            run.add("loads_present", "pass", "The study has loads or prescribed displacements." if not _start_motions(study) else
                    "The study has loads, prescribed displacements or a start motion.")
        else:
            run.add("loads_present", "fail",
                    f"The {t.value} study has no loads and no prescribed non-zero displacement, so every result would be "
                    "zero.", "Add a force, moment, pressure, gravity or temperature change, or a non-zero displacement"
                    + (", or a start velocity." if t == _S.DYNAMIC else "."))
    if t == _S.BUCKLING:
        if _mechanical_loads(study):
            run.add("reference_load_present", "pass",
                    f"Buckling factors will multiply {len(_mechanical_loads(study))} reference load(s).")
        else:
            run.add("reference_load_present", "fail",
                    "A buckling study reports factors that multiply a reference load, and there is none.",
                    "Add the load the part carries in service (a force, pressure or gravity); the result is the factor "
                    "on it at which the part buckles.", final=not _moving_supports(study))
    if t == _S.THERMAL_STRESS and not (study.thermal or study.temperature_from):
        run.add("thermal_source_present", "fail",
                "The thermal stress study has no source of temperatures: no thermal conditions and no 'temperature_from' result. It solves or reads "
                "them, and every solver stops without them, also when a temperature change is given as a load.",
                "Add thermal conditions (solved first), or set temperature_from to a finished thermal result. For a known uniform temperature "
                "change, use a static study with that load.")
    if study.temperature_from is not None and not study.temperature_from.strip():
        run.add("temperature_from_empty", "fail",
                "temperature_from is an empty text. The solvers read it as the id of a stored result and stop, because no result "
                "has an empty id.", "Give the id of a finished thermal result, or remove temperature_from so the temperatures are "
                "solved from the thermal conditions.", subject="temperature_from", final=t == _S.THERMAL_STRESS)
    for i, ld in enumerate(study.loads):
        if isinstance(ld, TemperatureFromResult) and not ld.result_id.strip():
            run.add("temperature_from_empty", "fail", f"loads[{i}].result_id is blank, so no stored result can match it and the run stops.",
                    "Give the id of a finished thermal result on the same mesh.", subject=f"loads[{i}].result_id", final=run.reads_loads)
        if isinstance(ld, TemperatureFromResult) and ld.time is not None and ld.time < 0:
            run.add("temperature_result_time", "fail",
                    f"loads[{i}].time is {ld.time:g} s. A result starts at time zero, so it holds no temperatures before that.",
                    "Give a time within the thermal result, or leave it out for its last step.", subject=f"loads[{i}].time",
                    value=float(ld.time), limit=0.0, final=run.reads_loads)
    if t == _S.THERMAL and not study.thermal:
        run.add("thermal_conditions_present", "fail",
                "The thermal study has no thermal conditions, so nothing sets or drives the temperature.",
                "Add a fixed temperature, convection or radiation, and the heat inputs.", final=not study.thermal_options.transient)
    env = _cooling_env(study)
    if _solves_thermal(study) and not study.thermal_options.transient and (env if t == _S.ELECTRONICS_COOLING else study.thermal):
        dead = [f"thermal[{i}]" for i, c in enumerate(study.thermal) if isinstance(c, Convection) and c.coefficient == 0]
        level = [env] * (env is not None) + [c for c in study.thermal if isinstance(c, _HEAT_LEVEL)
                                             and not (isinstance(c, Convection) and c.coefficient == 0)]
        inputs = [c for c in study.thermal if isinstance(c, _HEAT_INPUTS) and (c.flux if isinstance(c, HeatFluxLoad) else c.power)]
        if not level:
            run.add("thermal_level_fixed", "fail",
                    "Nothing fixes the temperature level: there is no fixed temperature, convection or radiation"
                    + (f" ({', '.join(dead)} has a film coefficient of zero, so it carries no heat). " if dead else ". ")
                    + "With heat going in and no way out, a steady state does not exist (the temperature rises forever).",
                    "Add convection to ambient, a fixed temperature at a heat sink, or radiation; or make the study "
                    "transient (thermal_options.transient with time options).", subject=dead[0] if dead else None)
        else:
            run.add("thermal_level_fixed", "pass", f"{len(level)} condition(s) set the temperature level.")
            temps = _level_temperatures(study, env)
            change = next(iter(temps)) - study.reference_temperature
            if not inputs and len(temps) == 1 and t == _S.THERMAL_STRESS and abs(change) > 1e-6:
                run.add("thermal_trivial", "info",
                        f"Every fixed or ambient temperature is {format_quantity(next(iter(temps)), 'temperature')} and there is "
                        f"no heat input, so the whole part sits at that temperature: a uniform change of {change:+.4g} K from "
                        "the stress-free state.")
            elif not inputs and len(temps) == 1 and t != _S.ELECTRONICS_COOLING:  # there, heat_source_present says it
                run.add("thermal_trivial", "warn",
                        f"There is no heat input and every fixed or ambient temperature is "
                        f"{format_quantity(next(iter(temps)), 'temperature')}, so the steady answer is that uniform "
                        "temperature everywhere.",
                        "Add the heat input (heat flow, heat flux or internal heat), or the second temperature that "
                        "drives the heat flow.")
    if t in (_S.QUASI_STATIC, _S.DYNAMIC) or _transient_thermal(study):
        if study.transient is None:
            run.add("time_options_present", "fail",
                    f"The {'transient thermal' if t in THERMAL_TYPES else t.value} study has no time options, so its "
                    "duration is unknown.", "Set 'transient' with at least a duration, e.g. {'duration': '10 s'}.")
        else:
            run.add("time_options_present", "pass", f"Duration {format_quantity(study.transient.duration, 'time')}.")


# ------------------------------------------------------------------------------- electronics cooling
def _cooling_env(study: StudySpec) -> CoolingEnvironment | None:
    """The cooling environment, when the study type uses it."""
    return study.environment if StudyType(study.type) == _S.ELECTRONICS_COOLING else None


def _check_cooling(run: _Run) -> None:
    """What the correlation-based cooling model (``fea.cooling``) needs from an electronics cooling study."""
    if run.type != _S.ELECTRONICS_COOLING:
        return
    study = run.study
    env = study.environment
    if env is None:
        run.add("cooling_environment_present", "fail",
                "The electronics cooling study has no cooling environment. Nothing says how warm the air is, whether it "
                "moves or which way is down, so no film coefficient can be worked out.",
                "Add 'environment' with the air temperature, the air velocity if there is a fan, and the emissivity of the "
                "surfaces. To give film coefficients yourself, use a thermal study with convection conditions.",
                subject="environment")
    else:
        run.add("cooling_environment_present", "pass", "The study states its cooling environment.")
    _heat_source(run, env)
    if study.solver.backend == "ccx":
        run.add("cooling_backend", "fail",
                "CalculiX is chosen as the solver, but it has no film correlations, so an electronics cooling study cannot run "
                "on it.", "Set solver.backend to 'auto' or 'inhouse'.", subject="solver.backend")
    _cooling_contacts(run)
    if env is None:
        return
    _cooling_values(run, env)
    faces = _cooled_faces(run, env)
    rise = _cooling_estimate(run, env, faces)
    _flow_regime(run, env, rise)


def _cooling_contacts(run: _Run) -> None:
    """Heat crosses between bodies that share nodes, and through a contact between bodies that are meshed apart."""
    study, mesh = run.study, run.facts.mesh
    heat = _optional("fea.fem.thermal_contact")
    for i, c in enumerate(study.contacts):
        if heat is not None:
            _heat_contact(run, heat, i, c, run.ids(c.faces_a), run.ids(c.faces_b), "cooling_contacts")
    if heat is not None:
        _contacts_on_the_same_faces(run)
    groups = run.facts.exposure.separate_groups if mesh is not None else []
    if len(groups) <= 1:
        return
    touching, gaps = run.facts.exposure.touching, run.facts.exposure.gaps
    if not study.contacts:
        text = "; ".join(f"bod{'y' if len(g) == 1 else 'ies'} {', '.join(map(str, g))}" for g in groups[:6])
        where = (f" They lie against each other in {len(touching)} place{'s' if len(touching) > 1 else ''} "
                 f"({format_quantity(sum(touching.values()), 'area', 3)} in all{_apart_text(heat, touching, gaps)}): no heat crosses "
                 "there, and the faces are not cooled there."
                 if touching else " They do not lie against each other anywhere.")
        run.add("cooling_separate_parts", "warn",
                f"The mesh is in {len(groups)} parts that share no nodes ({text}), and the study has no contact between them. No heat "
                f"passes from one part to another.{where}{_touching_rule(heat, touching, gaps)}",
                "If heat passes where the parts touch, give the study a contact between those faces: bonded for perfect thermal "
                "contact, or with a conductance. Or mesh with mesh.conformal_interfaces on. If the parts do not touch, ignore this.")
    elif loose := _touching_with_no_contact(run, touching):
        # one contact of the study said nothing about the other places where parts lie against each other
        run.add("cooling_separate_parts", "warn",
                f"The mesh is in {len(groups)} parts that share no nodes, and no contact of the study joins these faces, which lie "
                f"against each other: {_pairs_text(loose, gaps)}. No heat crosses there, and the faces are not cooled there."
                f"{_touching_rule(heat, loose, gaps)}",
                "If heat passes there, give the study a contact between those faces: bonded for perfect thermal contact, or with a "
                "conductance. If it does not, ignore this.", faces=sorted({f for pair in loose for f in pair}))
    elif heat is not None:
        # every place where parts touch has a contact, and parts are still left that exchange no heat with the others: the
        # run warns of it (its check ``separate_parts``), so this says it before, in the run's words
        joints = [(run.ids(c.faces_a), run.ids(c.faces_b)) for c in study.contacts]
        found = heat.parts_before_a_run(mesh, joints, groups=groups, touching=touching, gaps=gaps, cooled=True)
        if found is not None and found.status == "warn":
            run.add("cooling_separate_parts", "warn", found.message,
                    "If heat passes between those parts, they must lie against each other and have a contact there. If each is cooled "
                    "on its own, ignore this.")
    cavity = heat.cavity_check(touching) if heat is not None else None
    if cavity is not None:  # the run warns of it under ``cavity_between_parts``: said before the run as well
        run.add("cooling_cavity_between_parts", "warn", cavity.message,
                "If the parts close a cavity between them, mesh them with mesh.conformal_interfaces on: on shared nodes a closed "
                "cavity is found and its walls are not cooled. If they close none, ignore this.",
                faces=sorted({f for pair in touching for f in pair}))


#: Most pairs of faces a message names.
_PAIRS_IN_TEXT = 6


def _touching_with_no_contact(run: _Run, touching: Mapping[tuple[int, int], float]) -> dict[tuple[int, int], float]:
    """Of the pairs of faces that lie against each other (with the area), those that no contact of the study names."""
    joined = {frozenset((fa, fb)) for c in run.study.contacts for fa in run.ids(c.faces_a) for fb in run.ids(c.faces_b)}
    return {pair: area for pair, area in sorted(touching.items()) if frozenset(pair) not in joined}


def _is_apart(gap: Any, beyond_the_curved_shape: bool = False) -> bool:
    """Whether a distance was found between two faces that count as lying against each other: more than round-off, as
    the run's check on the parts counts it, or also more than the curved shape of their triangles explains."""
    heat = _optional("fea.fem.thermal_contact")
    return heat is not None and gap is not None and (gap.open_share if beyond_the_curved_shape else gap.share) > heat.GAP_ROUND_OFF


def _pairs_text(pairs: Mapping[tuple[int, int], float], gaps: Mapping[tuple[int, int], Any] | None = None) -> str:
    """Pairs of faces with their area and, where one was found (``gaps``), the largest distance between them."""
    def one(pair: tuple[int, int], area: float) -> str:
        gap = (gaps or {}).get(pair)
        apart = f", up to {format_quantity(gap.largest, 'length', 3)} apart" if _is_apart(gap) else ""
        return f"face {pair[0]} and face {pair[1]} ({format_quantity(area, 'area', 3)}{apart})"

    shown = "; ".join(one(pair, area) for pair, area in list(pairs.items())[:_PAIRS_IN_TEXT])
    return shown + (f" and {len(pairs) - _PAIRS_IN_TEXT} more pairs" if len(pairs) > _PAIRS_IN_TEXT else "")


def _apart_text(heat: ModuleType | None, pairs: Mapping[tuple[int, int], float], gaps: Mapping[tuple[int, int], Any]) -> str:
    """The largest distance found between faces that count as lying against each other, for a place in brackets."""
    found = [gaps[pair].largest for pair in pairs if _is_apart(gaps.get(pair))]
    return f", up to {format_quantity(max(found), 'length', 3)} apart" if heat is not None and found else ""


def _touching_rule(heat: ModuleType | None, pairs: Mapping[tuple[int, int], float], gaps: Mapping[tuple[int, int], Any]) -> str:
    """The rule for what counts as lying against each other, as the run states it, to end a message with; and, where
    the faces named are apart in the mesh, that the answer then depends on the element size."""
    if heat is None:
        return ""
    depends = (" Where a distance is given the faces are apart in the mesh by more than round-off: if that is a gap in the model, "
               "whether they count as lying against each other depends on the element size."
               ) if any(_is_apart(gaps.get(pair), True) for pair in pairs) else ""
    return f"{depends} {heat.touching_rule()}."


def _contacts_on_the_same_faces(run: _Run) -> None:
    """Two contacts of a study whose solver passes heat across them, on the same pair of faces: their conductances add up
    where those faces lie against each other.

    A bonded contact with no conductance is perfect contact, and beside it nothing is left of a conductance that the
    other one gives: the two contradict each other, which fails. Two conductances are two paths side by side, right
    in arithmetic and seldom meant: a warning. The solver adds both in either case, and its own check warns as well.
    A contact that can part and gives no conductance is left to its own finding.
    """
    contacts = run.study.contacts
    sides = [(set(run.ids(c.faces_a)), set(run.ids(c.faces_b))) for c in contacts]
    for j, (a2, b2) in enumerate(sides):
        for i, (a1, b1) in enumerate(sides[:j]):
            first, second = contacts[i], contacts[j]
            if any(c.kind != "bonded" and c.conductance is None for c in (first, second)):
                continue
            same = (a1 & a2, b1 & b2) if a1 & a2 and b1 & b2 else (a1 & b2, b1 & a2)
            if not same[0] or not same[1]:
                continue
            both = f"contacts[{i}] and contacts[{j}] both join face {min(same[0])} and face {min(same[1])}"
            faces = sorted(same[0] | same[1])
            given = [(k, c.conductance) for k, c in ((i, first), (j, second)) if c.conductance is not None]
            if len(given) == 1:
                (k, value), perfect = given[0], j if given[0][0] == i else i
                run.add("contact_on_same_faces", "fail",
                        f"{both}. contacts[{perfect}] is bonded and gives no conductance, which is perfect thermal contact: beside it "
                        f"nothing is left of the {value:g} W/(m^2 K) that contacts[{k}] gives, because the conductances of two contacts "
                        "on the same faces add up.",
                        f"Keep one of the two: contacts[{k}] if the joint has a resistance, contacts[{perfect}] if it has none.",
                        subject=f"contacts[{j}]", faces=faces)
            elif given:
                run.add("contact_on_same_faces", "warn",
                        f"{both}. Their conductances add up where those faces lie against each other: {given[0][1]:g} + {given[1][1]:g} "
                        f"= {given[0][1] + given[1][1]:g} W/(m^2 K).",
                        "If that is one joint, give it once, with its own conductance. Two contacts on the same faces are two paths "
                        "for the heat side by side.", subject=f"contacts[{j}]", faces=faces, value=float(given[0][1] + given[1][1]))
            else:
                run.add("contact_on_same_faces", "warn",
                        f"{both}. Both are bonded and give no conductance: that is one perfect thermal contact, and the second only "
                        "doubles the large conductance that stands for it.",
                        "Remove one of the two.", subject=f"contacts[{j}]", faces=faces)


def _thermal_separate_parts(run: _Run) -> None:
    """A thermal study on a mesh in several parts that share no nodes: where two of them lie against each other and no
    contact of the study joins those faces, no heat crosses. The run says so afterwards (its check ``separate_parts``);
    this says it before, from the same search (``fea.fem.thermal_contact.touching_shares``), with the rule for what
    lies against each other and the distance found. Parts that touch nothing are no warning, here and in the run."""
    heat = _optional("fea.fem.thermal_contact")
    if run.thermal_parts is None:
        return
    groups, touching, gaps = run.thermal_parts
    loose = _touching_with_no_contact(run, touching)
    if loose:
        run.add("thermal_separate_parts", "warn",
                f"The mesh is in {len(groups)} parts that share no nodes, and no contact of the study joins these faces, which lie "
                f"against each other: {_pairs_text(loose, gaps)}. No heat crosses there: each part has its temperatures from its own "
                f"conditions alone.{_touching_rule(heat, loose, gaps)}",
                "If heat passes there, give the study a contact between those faces: bonded for perfect thermal contact, or with a "
                "conductance (the in-house solver passes heat across it). Or mesh with mesh.conformal_interfaces on. If the parts "
                "exchange no heat, ignore this.", faces=sorted({f for pair in loose for f in pair}))


#: The words of the finding that is made from the recipe of the mesh alone, before a mesh is there (``_heat_contact``).
RECIPE_SHARES_NODES = "mesh.conformal_interfaces is true"


def from_the_recipe_alone(check: PreflightCheck) -> bool:
    """Whether a finding says what the recipe of the mesh will do to a contact (shared nodes where faces touch). It is
    made when no mesh is handed in. A caller that knows the mesh is made leaves it out: the nodes of that mesh say
    whether the faces share them, and the run reads them and refuses by name if they do."""
    return check.status == "fail" and check.name in ("backend_support", "cooling_contacts") and RECIPE_SHARES_NODES in check.message


def _heat_contact(run: _Run, heat: ModuleType, i: int, c: Any, a: list[int], b: list[int], name: str) -> None:
    """A contact in a study whose solver passes heat across it (in-house thermal, cooling): what that solver refuses, in its
    own words (``fea.fem.thermal_contact.contact_refusal``). With the mesh, it is also asked whether the faces touch at all.

    Without a mesh the recipe is read: with ``mesh.conformal_interfaces`` true, faces that touch will share their nodes,
    and there the solver refuses a conductance and a contact that can part. That is said before the mesh is made."""
    problem, found = run.heat_contacts[i]
    same_body = any(x.name == "contact_same_body" and x.subject == f"contacts[{i}]" for x in run.out)
    if problem is not None and not (problem[0] == "contact_same_body" and same_body):  # that cause has its finding: one cause once
        _, what, hint = problem
        why = f"contacts[{i}] {what}."
        # With the runner's own sentence about this contact in the message, the study command says the cause once.
        cells, order = run.backends or ({}, [])
        cell = cells.get(order[0]) if order else None
        if cell is not None and cell.status != "yes" and f"contact {i} " in cell.reason:
            why += f" The solver says: {cell.reason}."
        run.add(name, "fail", why, _sentence(hint), subject=f"contacts[{i}]", faces=sorted({*a, *b}))
    if problem is None and found is not None:
        # what the run's check on the contacts will warn of, said before the run in its words
        idle = heat.idle_faces(run.facts.mesh, a, b, [found])
        remarks = heat.faces_remarks([(f"contacts[{i}]", found)], [(f"contacts[{i}]", idle)])
        if remarks:
            run.add("contact_faces", "warn", f"{' '.join(remarks)} {heat.touching_rule()}.",
                    "Check the faces named and the mesh where they lie against each other. The run goes on and says the same.",
                    subject=f"contacts[{i}]", faces=sorted({*a, *b}))
    if run.facts.mesh is None and run.study.mesh.conformal_interfaces and (c.conductance is not None or c.kind != "bonded"):
        what = (f"gives a conductance of {c.conductance:g} W/(m^2 K)" if c.conductance is not None else f"is {c.kind}, a contact that can part")
        run.add(name, "fail",
                f"contacts[{i}] {what}, and {RECIPE_SHARES_NODES}: the mesh this recipe makes shares the nodes of faces "
                "that touch. They are one mesh there, the temperature cannot differ across it, and the solver refuses the contact. "
                "(Faces that do not touch get no shared nodes: the solver takes the contact there, and heat crosses where they are "
                "closer than a tenth of an element size.)",
                "Set mesh.conformal_interfaces to false, so that each side has its own nodes. Or leave the conductance out and make the "
                "contact bonded: bodies that share their nodes conduct as one piece.",
                subject=f"contacts[{i}]", faces=sorted({*a, *b}))


def _heat_source(run: _Run, env: CoolingEnvironment | None) -> None:
    study = run.study
    powers = [(f"thermal[{i}]", c.flux if isinstance(c, HeatFluxLoad) else c.power)
              for i, c in enumerate(study.thermal) if isinstance(c, _HEAT_INPUTS)]
    powers = [(path, p) for path, p in powers if p]
    if powers and all(p < 0 for _, p in powers):
        run.add("heat_source_present", "warn",
                f"Every heat input is negative ({', '.join(path for path, _ in powers[:6])}). Positive power enters the "
                "part, so this study takes heat out and the part ends up colder than the air.",
                "Give the dissipated power as a positive number, e.g. '15 W'.", subject=powers[0][0])
    elif powers:
        run.add("heat_source_present", "pass", f"{len(powers)} heat input(s) defined.")
    else:
        temps = _level_temperatures(study, env)
        start = study.thermal_options.initial_temperature
        if len(temps) > 1:
            run.add("heat_source_present", "info",
                    "No heat source is given; heat flows only because fixed or ambient temperatures differ "
                    f"({', '.join(format_quantity(T, 'temperature') for T in sorted(temps))}).",
                    "Add the dissipated power if you want the temperature it causes.")
        elif study.thermal_options.transient and temps and abs(start - next(iter(temps))) > 1e-6:  # a cool-down, or a warm-up by the air
            run.add("heat_source_present", "info",
                    f"No heat source is given; the part starts at {format_quantity(start, 'temperature')} and the run in time follows it "
                    f"towards {format_quantity(next(iter(temps)), 'temperature')}.",
                    "Add the dissipated power if the part stays switched on.")
        else:
            run.add("heat_source_present", "fail",
                    "The electronics cooling study has no heat source, so every temperature would equal the air "
                    "temperature.", "Add the dissipated power: an internal heat on the chip's body, or a heat flow on the "
                    "face the chip sits on.")


def _cooling_values(run: _Run, env: CoolingEnvironment) -> None:
    """Settings of the environment that are impossible, out of range, or have no effect."""
    lim = run.limits
    moving, eps = moving_air(env), env.emissivity
    if eps is not None and not 0.0 < eps <= 1.0:
        run.add("emissivity_range", "fail",
                f"The emissivity is {eps:g}. It is the fraction of ideal black-body radiation a surface gives off, so it "
                "must be above 0 and at most 1; outside that the radiated heat is meaningless.",
                (f"If {eps:g} % was meant, write {eps / 100:g}." if 1.0 < eps <= 100.0 else
                 "Use about 0.9 for paint, plastic, circuit board and anodised aluminum, and about 0.05 to 0.1 for bare "
                 "polished metal. Leave it out to leave radiation out."), subject="environment.emissivity", value=eps, limit=1.0)
    elif eps is None and not moving and env.fluid == "air":
        run.add("radiation_left_out", "warn",
                "The air is still and no emissivity is given, so radiation is left out. In still air radiation often carries "
                "as much heat as convection, so the part will come out too hot.",
                "Set the emissivity: about 0.9 for paint, plastic, circuit board and anodised aluminum, about 0.05 to 0.1 for "
                "bare polished metal. Keep it out only if you want a deliberately hot estimate.",
                subject="environment.emissivity")
    if eps is None and env.surroundings_temperature is not None:
        run.add("environment_setting_ignored", "warn",
                f"A surroundings temperature of {format_quantity(env.surroundings_temperature, 'temperature')} is given, but "
                "without an emissivity nothing radiates, so it has no effect.",
                "Set the emissivity, or remove the surroundings temperature.", subject="environment.surroundings_temperature")
    if eps is not None and env.fluid == "water":
        run.add("radiation_in_water", "warn",
                "An emissivity is given for a part in water. Water absorbs thermal radiation within a fraction of a "
                "millimetre, so the part cannot radiate to its surroundings and the model would cool it too much.",
                "Remove the emissivity for a part cooled by water.", subject="environment.emissivity")
    T = env.air_temperature
    lo, hi = lim.water_temperature_range if env.fluid == "water" else lim.air_temperature_range
    plausible = lim.temperature_range[0] <= T <= lim.temperature_range[1]  # else temperature_plausible reports it
    if not lo <= T <= hi and (env.fluid == "water" or plausible):
        run.add("fluid_temperature_range", "fail" if env.fluid == "water" else "warn",
                f"The {env.fluid} is at {format_quantity(T, 'temperature')}, outside the {format_quantity(lo, 'temperature')} to "
                f"{format_quantity(hi, 'temperature')} its property formulas cover"
                + (", where water is liquid at normal pressure." if env.fluid == "water" else
                   ", so the film coefficients are extrapolated."),
                "Check the temperature and its unit, e.g. '40 degC'.", subject="environment.air_temperature", value=T,
                limit=hi if T > hi else lo)
    p = env.pressure
    lo, hi = lim.air_pressure_range
    if env.fluid == "air" and not lo <= p <= hi:
        run.add("air_pressure_range", "warn",
                f"The air pressure is {format_quantity(p, 'pressure')}, outside {format_quantity(lo, 'pressure')} to "
                f"{format_quantity(hi, 'pressure')}; sea level is 101.3 kPa. Air density follows pressure, and convection "
                "follows density." + (f" Bare numbers are Pa: as kPa it would be {format_quantity(p * 1e3, 'pressure')}."
                                      if p < lo else ""),
                "Write the pressure with its unit, e.g. '101.3 kPa'.", subject="environment.pressure", value=p,
                limit=hi if p > hi else lo)
    speed = float(np.linalg.norm(env.velocity)) if moving else 0.0
    if speed > lim.fluid_speed_max:
        run.add("fluid_speed", "warn",
                f"The {env.fluid} moves at {format_quantity(speed, 'velocity')} ({3.6 * speed:.3g} km/h), above "
                f"{lim.fluid_speed_max:g} m/s. A cooling fan gives about 1 to 10 m/s, so a unit slip is likely, and it would "
                "make the part look far cooler than it is.",
                "Write the speed with its unit, e.g. '2 m/s'.", subject="environment.velocity", value=speed,
                limit=lim.fluid_speed_max)
    turn, usual = env.critical_reynolds, CoolingEnvironment.model_fields["critical_reynolds"].default
    lo, hi = lim.critical_reynolds_range
    if not moving and turn != usual:
        run.add("environment_setting_ignored", "warn",
                f"environment.critical_reynolds is {turn:g}, but the {env.fluid} is still. It says where a fan or wind along a flat face turns "
                "turbulent, so it has no effect here.", "Give the fan's velocity, or remove critical_reynolds.",
                subject="environment.critical_reynolds")
    elif moving and not lo <= turn <= hi:
        run.add("critical_reynolds_range", "warn",
                f"environment.critical_reynolds is {turn:g}, outside {lo:g} to {hi:g}. Flow along a flat face turns turbulent at about "
                f"{usual:g}, earlier in a fan's rough flow. " + ("A value this low makes every face turbulent, which cools the part too well."
                                                              if turn < lo else "A value this high keeps every face laminar."),
                "Leave it out unless a measured value is known; about 1e5 suits a rough flow.", subject="environment.critical_reynolds",
                value=float(turn), limit=float(lo if turn < lo else hi))
    if not moving and not any(env.gravity):
        run.add("no_convection_drive", "warn",
                f"The {env.fluid} is still and gravity is zero, so nothing makes it move: warm {env.fluid} does not rise, and "
                f"heat leaves only by conduction into the {env.fluid}" + (" and by radiation." if eps else "."),
                "Give gravity for a part on the ground (it sets which way is down), or an air velocity if there is a fan. "
                "Keep zero only for free fall or orbit.", subject="environment.gravity")


def _cooled_faces(run: _Run, env: CoolingEnvironment) -> list[int] | None:
    """The faces the environment cools (None when unknown), with the checks on which faces those are."""
    study, facts = run.study, run.facts
    faces = cooled_face_ids(study, facts)
    if env.faces is not None:
        faces = run.ids(env.faces) if faces is not None else None
        twice: dict[str, list[int]] = {}
        radiating: dict[str, list[int]] = {}
        for i, c in enumerate(study.thermal):
            hit = sorted(set(faces or []) & set(run.ids(c.faces))) if isinstance(c, (Convection, Radiation)) else []
            if hit and isinstance(c, Convection):
                twice[f"thermal[{i}] ({c.kind})"] = hit
            elif hit and env.emissivity is not None:
                radiating[f"thermal[{i}]"] = hit
        if radiating:
            listed, s = sorted(set().union(*radiating.values())), "s" if len(radiating) > 1 else ""
            run.add("backend_support", "fail",
                    f"{_and(list(radiating))} make{'' if s else 's'} {faces_text(listed, facts)} radiate, and environment.emissivity ({env.emissivity:g}) "
                    f"does so too, because environment.faces lists {'it' if len(listed) == 1 else 'them'}. The cooling solver does not count radiation twice and "
                    "refuses the study.",
                    "Give radiation once: leave out environment.emissivity and keep the radiation conditions, or take the radiation "
                    f"condition{s} out and keep environment.emissivity (for a view factor or another emissivity on some faces, use radiation "
                    "conditions for all of them).", subject=next(iter(radiating)), faces=listed)
        covered, cavity = ([f for f in hidden if f in (faces or [])] for hidden in facts.hidden_face_ids)
        if covered:
            run.add("covered_faces", "warn",
                    f"environment.faces lists {faces_text(covered, facts)}, which another body covers completely, so "
                    f"{'it gets' if len(covered) == 1 else 'they get'} no cooling.",
                    "Take it out of environment.faces, or check that the bodies are where you want them.",
                    subject="environment.faces", faces=covered)
        if cavity:
            run.add("cavity_faces", "warn",
                    f"environment.faces lists {faces_text(cavity, facts)}, inside a closed cavity. The model would cool "
                    f"{'it' if len(cavity) == 1 else 'them'} with fresh {env.fluid} at "
                    f"{format_quantity(env.air_temperature, 'temperature')}, but trapped {env.fluid} heats up, so the part would "
                    "look colder than it is.",
                    f"Take {'it' if len(cavity) == 1 else 'them'} out of environment.faces.", subject="environment.faces",
                    faces=cavity)
        for what, hit in twice.items():
            run.add("cooled_twice", "warn",
                    f"{what} acts on {faces_text(hit, facts)}, which the cooling environment also cools. Both take heat away, "
                    "so the face is cooled twice and comes out too cold.",
                    "Take those faces out of environment.faces, or remove the condition.", subject=what.split(" ")[0], faces=hit)
        if covered and faces == covered:
            _nothing_to_cool(run, "every face listed is covered by another body")
        return None if faces is None else [f for f in faces if f not in covered]
    if faces is None:
        return None
    _radiating_not_cooled(run, env)
    if not faces:
        _nothing_to_cool(run, "every outer face already has a thermal condition of its own")
    cavity = facts.hidden_face_ids[1]
    if cavity:
        run.add("cavity_faces", "info",
                f"{faces_text(cavity, facts).capitalize()} line{'s' if len(cavity) == 1 else ''} a closed cavity and "
                f"{'is' if len(cavity) == 1 else 'are'} not cooled. Heat that the trapped {env.fluid} or radiation carries across "
                "the cavity is left out, so parts inside come out too hot.",
                "To include it, give those faces a convection condition with your own estimate of the inside temperature.",
                subject="environment.faces", faces=cavity)
    heated = sorted({f for c in study.thermal if isinstance(c, (HeatFlow, HeatFluxLoad)) for f in run.ids(c.faces)}
                    & set(facts.outer_face_ids or []))
    if heated and faces:
        run.add("heated_faces_not_cooled", "info",
                f"Heat enters through {faces_text(heated, facts)}, so the {env.fluid} does not cool "
                f"{'it' if len(heated) == 1 else 'them'}: with no faces listed, only outer faces without a condition of their "
                "own are cooled. That is right when a chip covers the face.",
                f"If {env.fluid} reaches that face too, list every cooled face in environment.faces.", subject="environment.faces",
                faces=heated)
    return faces


def _radiating_not_cooled(run: _Run, env: CoolingEnvironment) -> None:
    """Outer faces that lost the air to a radiation condition of their own: with no faces listed, the environment leaves them out."""
    study, facts, fluid = run.study, run.facts, env.fluid
    own_film = {f for c in study.thermal if isinstance(c, (Convection, FixedTemperature)) for f in run.ids(c.faces)}
    open_faces = set(facts.outer_face_ids or []) - own_film
    found = {f"thermal[{i}]": hit for i, c in enumerate(study.thermal) if isinstance(c, Radiation) and (hit := open_faces & set(run.ids(c.faces)))}
    if not found:
        return
    faces, paths = sorted(set().union(*found.values())), _and(list(found))
    one = len(faces) == 1
    listed = f"list every cooled face in environment.faces, {'this one' if one else 'these'} too"
    both = (f"remove {paths}, because environment.emissivity ({env.emissivity:g}) lets every face the {fluid} cools radiate; or {listed}, and leave "
            "environment.emissivity out, so that only the faces with a radiation condition radiate" if env.emissivity is not None else
            f"{listed}; or remove {paths} and give environment.emissivity, which lets every face the {fluid} cools radiate")
    heated = sorted({f for c in study.thermal if isinstance(c, (HeatFlow, HeatFluxLoad)) for f in run.ids(c.faces)} & set(faces))
    if heated:  # a heat input is a condition of the face's own too: without the radiation condition it would still not be cooled
        both = listed + (f", and give radiation once: remove {paths}, because environment.emissivity ({env.emissivity:g}) lets every listed "
                         "face radiate, or leave environment.emissivity out, so that only the faces with a radiation condition radiate"
                         if env.emissivity is not None else "")
        both += (f". Removing {paths} alone does not help: heat enters through {faces_text(heated, facts)}, which is a condition of "
                 f"{'its' if len(heated) == 1 else 'their'} own as well")
    run.add("radiating_faces_not_cooled", "warn",
            f"The {fluid} does not cool {faces_text(faces, facts)}: {'it has' if one else 'they have'} a radiation condition ({paths}), and with no faces "
            f"listed, only outer faces without a thermal condition of their own are cooled. A part warmer than the {fluid} comes out hotter than with both.",
            f"To have both, {both}. If no {fluid} reaches {'that face' if one else 'those faces'}, nothing has to change.", subject=next(iter(found)), faces=faces)


def _nothing_to_cool(run: _Run, why: str) -> None:
    run.add("cooled_faces_present", "fail", f"The cooling environment has no face to act on: {why}.",
            "List the faces the environment cools in environment.faces, or remove conditions from the faces it should cool.",
            subject="environment.faces")


def _cooling_estimate(run: _Run, env: CoolingEnvironment, faces: list[int] | None) -> float | None:
    """One-temperature heat balance over the cooled faces. Returns the rise above the air in K, when it can be made."""
    study, facts, lim = run.study, run.facts, run.limits
    if facts.geometry is None:
        if facts.mesh is not None:
            run.add("cooling_needs_geometry", "info",
                    "No geometry model was given, so the temperature could not be estimated beforehand. The cooling run itself "
                    "needs it too: it takes the size and direction of each face from the CAD geometry.",
                    "Run preflight again with the geometry model.")
        return None
    cooling = _optional("fea.cooling")
    if cooling is None or not faces or (env.emissivity is not None and not 0.0 < env.emissivity <= 1.0):
        return None
    area_of = {f.id: f.area for f in facts.geometry.faces}
    faces = [f for f in faces if f in area_of]
    start = env.air_temperature + _nominal_rise(run, env)
    try:
        films = cooling.film_reevaluator(facts.geometry, faces, cooling.Environment.from_contract(env))
        first = films(dict.fromkeys(faces, start))
    except FeaError as exc:
        log.warning("preflight skips the cooling estimate: %s", exc)
        return None
    inside = sorted(first.skipped)
    if inside:
        listed = env.faces is not None
        run.add("hole_faces_not_cooled", "warn" if listed else "info",
                f"{faces_text(inside, facts).capitalize()} {'is' if len(inside) == 1 else 'are'} the inside of "
                f"{'a hole' if len(inside) == 1 else 'holes'}. The cooling model has no formula for the inside of a hole, so "
                f"{'it gets' if len(inside) == 1 else 'they get'} no cooling" + (" even though you listed it." if listed else "."),
                f"If {env.fluid} is driven through the hole, give those faces a convection condition with a coefficient you trust.",
                subject="environment.faces", faces=inside)
    if not first.films:
        _nothing_to_cool(run, "all its faces are insides of holes")
        return None
    if facts.mesh is not None and len(facts.exposure.separate_groups) > 1:
        return None  # parts that exchange no heat do not share one temperature
    others = [(c, facts.faces_area(run.ids(c.faces))) for c in study.thermal if isinstance(c, (Convection, Radiation))]
    if any(isinstance(c, FixedTemperature) for c in study.thermal):
        return None
    areas = [facts.faces_area(run.ids(c.faces)) if hasattr(c, "faces") else 0.0 for c in study.thermal]
    if any(a is None for a in areas):
        return None
    power = sum(c.flux * a if isinstance(c, HeatFluxLoad) else c.power
                for c, a in zip(study.thermal, areas, strict=True) if isinstance(c, _HEAT_INPUTS))
    if power <= 0.0:
        return None

    def leaving(T: float, conditions) -> tuple[float, float]:
        """Heat leaving at part temperature ``T`` with the films held, W: (by convection, by radiation)."""
        heat = [0.0, 0.0]
        for c, a in [*((c, area_of[c.faces.ids[0]]) for c in conditions), *others]:
            if isinstance(c, Convection):
                heat[0] += a * c.coefficient * (T - c.ambient_temperature)
            else:
                heat[1] += a * (c.effective_emissivity if isinstance(c, Radiation) else c.emissivity) * _SIGMA * (T**4 - c.ambient_temperature**4)
        return heat[0], heat[1]

    water = env.fluid == "water"
    limit = lim.water_temperature_range[1] if water else lim.hot_part_temperature
    low, high = min(_level_temperatures(study, env)), limit if water else lim.temperature_range[1]
    if low >= high:
        return None  # the fluid temperature itself is reported by fluid_temperature_range or temperature_plausible
    T, held = start, first.conditions
    try:
        for _ in range(_ESTIMATE_UPDATES):  # films change slowly with temperature, so this settles in a few updates
            before = T
            too_much = sum(leaving(high, held)) < power
            T = high if too_much else float(brentq(lambda t, c: sum(leaving(t, c)) - power, low, high, args=(held,), xtol=0.01))
            if abs(T - before) < 0.1:
                break
            held = films(dict.fromkeys(faces, T)).conditions
    except FeaError as exc:
        log.warning("preflight skips the cooling estimate: %s", exc)
        return None
    radiated = leaving(T, held)[1]
    area = sum(area_of[f] for f in first.films)
    size = f"{format_quantity(power, 'power', 3)} leaving {format_quantity(area, 'area', 3)} of cooled faces"
    if too_much:
        run.add("cooling_temperature_estimate", "warn",
                f"With {size}, the part would pass {format_quantity(high, 'temperature', 3)} before the heat could leave. "
                + ("Water boils there, and these formulas stop applying." if water else
                   "The power, or the size of the part, is almost certainly wrong."),
                "Check the power and its unit, and the geometry's length unit.", value=high, limit=limit)
        return None
    hot = T > limit
    share = f", about {100 * radiated / power:.0f} % of it by radiation" if radiated else ""
    run.add("cooling_temperature_estimate", "warn" if hot else "info",
            f"With {size}{share}, a part at one even temperature would settle near {format_quantity(T, 'temperature', 3)} "
            f"({T - env.air_temperature:.0f} K above the {env.fluid}). Hot spots at the chip will be hotter."
            + (f" That is above {format_quantity(limit, 'temperature', 3)}, where electronics rarely survive." if hot else ""),
            "Check the power and its unit. If they are right, the part needs more surface, a fan or a heat sink." if hot else
            "Compare this with the solved temperature; a large gap points to a setup slip.", value=T, limit=limit)
    return T - env.air_temperature


def _nominal_rise(run: _Run, env: CoolingEnvironment) -> float:
    return run.limits.nominal_rise_water if env.fluid == "water" else run.limits.nominal_rise_air


def _flow_regime(run: _Run, env: CoolingEnvironment, rise: float | None) -> None:
    """With a fan or wind: does the air speed or the rising warm air set the cooling, and does gravity matter?"""
    cooling = _optional("fea.cooling") if moving_air(env) and any(env.gravity) else None
    if cooling is None:
        return
    size, dT = run.facts.size or _NOMINAL_SIZE, rise or _nominal_rise(run, env)
    down, flow = np.asarray(env.gravity, dtype=np.float64), np.asarray(env.velocity, dtype=np.float64)
    normal = np.cross(down, flow)  # a wall along both the flow and gravity, so both act on it fully
    if np.linalg.norm(normal) <= 1e-9 * np.linalg.norm(down) * np.linalg.norm(flow):
        normal = np.cross(down, np.eye(3)[int(np.argmin(np.abs(down)))])
    wall = cooling.Surface(kind="plate", normal=tuple(float(x) for x in normal / np.linalg.norm(normal)), area=size**2,
                           height=size, flow_length=size)
    try:
        film = cooling.film_coefficient(wall, cooling.Environment.from_contract(env), surface_temperature=env.air_temperature + dT)
    except FeaError as exc:
        # The correlations refuse a fluid far outside the range of its property formulas (water at 500 degC gave a negative
        # Rayleigh number). The checks of the temperature have named that; without properties there is no regime to state.
        log.info("preflight leaves out the flow regime: %s", exc)
        return
    basis = (f"Gr/Re² ≈ {film.richardson:.3g} on a {format_quantity(size, 'length', 2)} wall that is {dT:.0f} K warmer than "
             f"the {env.fluid}")
    speed = format_quantity(float(np.linalg.norm(flow)), "velocity", 3)
    default_down = tuple(env.gravity) == tuple(CoolingEnvironment.model_fields["gravity"].default)
    against = film.direction == "opposing"
    if film.regime == "forced":
        run.add("flow_regime", "info",
                f"The {env.fluid} speed of {speed} sets the cooling (forced convection, {basis}). Gravity and the part's "
                "orientation hardly matter here.", "", subject="environment.velocity", value=film.richardson)
    elif film.regime == "mixed":
        run.add("flow_regime", "warn" if default_down or against else "info",
                f"At {speed} the {env.fluid} flow and the rising warm {env.fluid} are about equally strong (mixed convection, "
                f"{basis}), so the direction of gravity changes the answer."
                + (" Gravity is the default, -Z of the CAD file's axes." if default_down else "")
                + (f" The flow runs against the rising warm {env.fluid}, so cooling can be weaker than either alone." if against
                   else ""),
                "Check that environment.gravity points down for the way the part is mounted. This is the least certain range "
                "of the correlations; a clearly higher air speed avoids it.", subject="environment.velocity",
                value=film.richardson)
    else:
        run.add("flow_regime", "warn",
                f"A speed of {speed} is too low to matter: rising warm {env.fluid} sets the cooling (natural convection, "
                f"{basis}). A study meant to show the effect of a fan would not show it.",
                "Check the speed and its unit, e.g. '2 m/s'. If the flow really is that slow, leave the velocity out and "
                "check that environment.gravity points down.", subject="environment.velocity", value=film.richardson)


def _level_temperatures(study: StudySpec, env: CoolingEnvironment | None) -> set[float]:
    """Every temperature that the study fixes, or that heat flows to, in K."""
    temps = {round(c.temperature if isinstance(c, FixedTemperature) else c.ambient_temperature, 9)
             for c in study.thermal if isinstance(c, _HEAT_LEVEL)}
    if env is not None:
        temps.add(round(env.air_temperature, 9))
        if env.emissivity is not None and env.surroundings_temperature is not None:
            temps.add(round(env.surroundings_temperature, 9))
    return temps


# ---------------------------------------------------------------------------- items the type ignores
def _check_ignored(run: _Run) -> None:
    study, t = run.study, run.type

    def ignored(what: str, paths: list[str], why: str, hint: str) -> None:
        run.add("ignored_by_study_type", "warn",
                f"{what} ({', '.join(paths[:6])}{' ...' if len(paths) > 6 else ''}) {'have' if what.endswith('s') else 'has'} no effect in a {t.value} "
                f"study: {why}", hint, subject=paths[0])

    if t in PURE_THERMAL:
        if study.supports:
            ignored("Supports", [f"supports[{i}]" for i in range(len(study.supports))],
                    "a thermal study solves temperatures only.", "Use a thermal_stress study to get stresses from temperatures.")
        if study.loads:
            ignored("Structural loads", [f"loads[{i}]" for i in range(len(study.loads))],
                    "a thermal study solves temperatures only.", "Remove them, or use a thermal_stress study.")
    elif t != _S.THERMAL_STRESS and study.thermal:
        ignored("Thermal conditions", [f"thermal[{i}]" for i in range(len(study.thermal))],
                "only thermal and thermal_stress studies solve temperatures.",
                "Use a thermal_stress study, or a uniform temperature change load for a known temperature.")
    if study.environment is not None and t != _S.ELECTRONICS_COOLING:
        ignored("The cooling environment's settings", ["environment"],
                "only electronics_cooling studies read them, so no heat leaves through them.",
                "Set the study type to electronics_cooling, or give the cooling as convection and radiation conditions."
                if t in THERMAL_TYPES else "Remove them, or use an electronics_cooling study for the temperatures.")
    if t == _S.MODAL and study.loads:
        ignored("Loads", [f"loads[{i}]" for i in range(len(study.loads))],
                "a modal study finds free vibration; loads (and load stiffening) are not included.",
                "Remove the loads, or run a static study for their effect.")
    if study.temperature_from and t != _S.THERMAL_STRESS:
        ignored("temperature_from", ["temperature_from"], "only a thermal_stress study reads a thermal result.",
                "Change the study type to thermal_stress, or remove temperature_from.")
    if study.temperature_from and t == _S.THERMAL_STRESS and study.thermal:
        ignored("Thermal conditions", [f"thermal[{i}]" for i in range(len(study.thermal))],
                f"the temperatures are taken from the result '{study.temperature_from}' (temperature_from), so no heat "
                "problem is solved from them.",
                "Remove temperature_from to solve the temperatures from these conditions, or remove the conditions.")
    if study.reference_temperature != type(study).model_fields["reference_temperature"].default and not counts_strain_from_reference(study):
        ignored("The stress-free temperature", ["reference_temperature"],
                "strain is counted from it only by a thermal_stress study that solves or reads temperatures and by a temperature field "
                "load (temperature_linear, temperature_result) in a study that reads loads"
                + ("; a temperature change load is a difference and does not read it." if any(isinstance(x, TemperatureChange) for x in study.loads) else "."),
                "Remove it (study.update remove=['reference_temperature']), or add the temperatures it belongs to.")
    if study.transient is not None and not (t in (_S.QUASI_STATIC, _S.DYNAMIC) or _transient_thermal(study)):
        ignored("Time options", ["transient"], "the study has no time axis.",
                "Remove 'transient', or choose a quasi_static, dynamic or transient thermal study.")
    if study.thermal_options.transient and t not in THERMAL_TYPES:
        ignored("thermal_options.transient", ["thermal_options.transient"], "only thermal studies use it.",
                "Remove it, or choose a thermal study.")
    for group, types in _GROUPS_ONLY_IN.items():
        if t not in types and (changed := _changed_fields(getattr(study, group))):
            ignored("The settings" if len(changed) > 1 else "The setting", [f"{group}.{n}" for n in changed], f"only {' and '.join(x.value for x in types)} studies read them.",
                    f"Remove them (study.update remove=['{group}']), or change the study type.")
    if study.thermal_options.initial_temperature != ThermalOptions().initial_temperature and not _transient_thermal(study) and not _iterates_from_start(run):
        ignored("The start temperature", ["thermal_options.initial_temperature"], "only a transient thermal study starts from it.",
                "Set thermal_options.transient on for a history in time, or leave it out.")
    if t in NO_TIME_TYPES or (t in THERMAL_TYPES and not study.thermal_options.transient):
        amps = [f"{k}[{i}]" for k, items in (("supports", study.supports), ("loads", study.loads), ("thermal", study.thermal))
                for i, x in enumerate(items) if getattr(x, "amplitude", None)]
        if amps:
            run.add("amplitude_ignored", "warn",
                    f"{', '.join(amps)} follow an amplitude, but a {t.value} study has no time axis: the full load is "
                    "applied and the amplitude has no effect.",
                    "Remove the amplitude, or use a study with a time axis: quasi_static or dynamic for a load history, "
                    "or a thermal study with thermal_options.transient on.", subject=amps[0])
    if t == _S.NONLINEAR_STATIC:
        amps = [f"{k}[{i}]" for k, items in (("supports", study.supports), ("loads", study.loads)) for i, x in enumerate(items) if getattr(x, "amplitude", None)]
        if amps:
            run.add("backend_support", "fail",
                    f"{_and(amps)} follow{'s' if len(amps) == 1 else ''} an amplitude. A nonlinear static study has no time: it ramps every load over its one "
                    "step and takes no amplitudes, so every solver refuses it.",
                    "Use a quasi_static study with 'transient.duration' for a load history, or remove the amplitude.", subject=f"{amps[0]}.amplitude")


#: Option groups that single study types read, and what a run does with them otherwise: nothing.
_GROUPS_ONLY_IN = {"modal": (_S.MODAL,), "buckling": (_S.BUCKLING,), "nonlinear": (_S.NONLINEAR_STATIC, _S.QUASI_STATIC, _S.DYNAMIC)}


def _changed_fields(group: BaseModel) -> list[str]:
    """The settings of an option group that are not at their default."""
    return [name for name, info in type(group).model_fields.items() if getattr(group, name) != info.get_default(call_default_factory=True)]


# ------------------------------------------------------------------------------------------- options
def _check_options(run: _Run) -> None:
    study, t = run.study, run.type
    _study_header(run)
    if t == _S.MODAL:
        lo, hi = study.modal.min_frequency, study.modal.max_frequency
        if lo is not None and lo < 0:
            run.add("modal_range", "fail",
                    f"The lowest frequency of the modal range is {format_quantity(lo, 'frequency')}. A frequency cannot be "
                    "negative.", "Set modal.min_frequency to 0 or more, or leave it unset.", subject="modal.min_frequency",
                    value=float(lo), limit=0.0)
        if hi is not None and hi <= 0:
            run.add("modal_range", "fail",
                    f"The highest frequency of the modal range is {format_quantity(hi, 'frequency')}, so no mode can lie "
                    "inside it: the in-house solver returns an empty result and CalculiX returns none of the modes asked for, "
                    "or a cut-off output.", "Set modal.max_frequency above zero, or leave it unset.",
                    subject="modal.max_frequency", value=float(hi), limit=0.0, final=True)
        elif lo is not None and hi is not None and lo >= hi:
            run.add("modal_range", "fail",
                    f"The modal frequency range is empty: lowest {format_quantity(lo, 'frequency')} is not below highest "
                    f"{format_quantity(hi, 'frequency')}.", "Set min_frequency below max_frequency, or leave one unset.",
                    subject="modal", final=True)
    if t in (_S.MODAL, _S.BUCKLING):
        _mode_count(run, "modal" if t == _S.MODAL else "buckling")
    if t == _S.BUCKLING:
        accuracy, loose = study.buckling.accuracy, run.limits.buckling_accuracy_max
        if accuracy >= 1.0:
            run.add("buckling_accuracy", "fail",
                    f"buckling.accuracy is {accuracy:g}. It is the relative accuracy asked of the load factors, so 1 or more "
                    "accepts a factor that is wrong by its own size.", "Set it well below 1; the default is 1e-6.",
                    subject="buckling.accuracy", value=float(accuracy), limit=1.0)
        elif accuracy > loose:
            run.add("buckling_accuracy", "warn",
                    f"buckling.accuracy is {accuracy:g}, looser than {loose:g}: the load factors, the higher ones most, can be "
                    "off by about that fraction.", "Use the default 1e-6 unless the run is too slow.",
                    subject="buckling.accuracy", value=float(accuracy), limit=float(loose))
    if t in NONLINEAR_TYPES:
        _increment_options(run)
        _solver_controls(run)
    tr = study.transient
    if tr is not None:
        _transient_options(run, tr)
    _solver_options(run)
    _mesh_recipe(run)
    _amplitudes(run)
    sudden = sudden_items(study) if t == _S.DYNAMIC else []
    if sudden:
        run.add("sudden_load", "warn",
                f"{', '.join(sudden)} {'have' if len(sudden) > 1 else 'has'} no amplitude, so in a dynamic study "
                f"{'they act' if len(sudden) > 1 else 'it acts'} at full size from time zero, like a sudden step. The part "
                "then overshoots: deflection and stress can reach about twice the static values.",
                "Give an amplitude with the real load history (for a slow load, a ramp much longer than the lowest vibration "
                "period). If a sudden load is meant, say so with a constant amplitude: (0 s, 1), (duration, 1).",
                subject=sudden[0])


def _study_header(run: _Run) -> None:
    """The study's contract version and its name."""
    study = run.study
    version = study.schema_version
    if version > SCHEMA_VERSION or version < 1:
        run.add("schema_version", "fail",
                f"The study says it is written for version {version} of the study contract; this program reads version "
                f"{SCHEMA_VERSION}" + (". A later version may give a field another meaning, so the study could be read wrongly."
                                       if version > SCHEMA_VERSION else ", and no version below 1 exists."),
                f"Write the study for version {SCHEMA_VERSION} (schema_version: {SCHEMA_VERSION}), or update the program.",
                subject="schema_version", value=float(version), limit=float(SCHEMA_VERSION))
    elif version < SCHEMA_VERSION:
        run.add("schema_version", "warn",
                f"The study is written for version {version} of the study contract; this program reads version "
                f"{SCHEMA_VERSION}. Fields added since then take their defaults.",
                f"Read the study back (its restatement), then save it as version {SCHEMA_VERSION}.", subject="schema_version",
                value=float(version), limit=float(SCHEMA_VERSION))
    given = run.facts.geometry
    if study.geometry_id and given is not None and given.id != study.geometry_id:
        run.add("geometry_mismatch", "fail",
                f"The study is about geometry '{study.geometry_id}', but it was checked against geometry '{given.id}'. Face and body "
                "ids count within one geometry, so on another one they pick other faces.",
                "Give the geometry the study names, or set geometry_id to the part that is meant and pick the faces again.",
                subject="geometry_id")
    if not study.name.strip():
        run.add("study_name", "warn", "The study has no name. Results, reports and lists show a study by its name.",
                "Give it a short name that says what it checks.", subject="name")


def _mode_count(run: _Run, group: str) -> None:
    """More modes than the mesh has degrees of freedom do not exist, and a large share of them takes long and is of the mesh.

    From the number of nodes alone, so that the check before a run makes it too when it has read only the record of the mesh."""
    nodes, lim = run.n_nodes, run.limits
    if not nodes:
        return
    n = int(getattr(run.study, group).n_modes)
    dofs = 3 * int(nodes)
    if n > dofs - 2:
        run.add("mode_count", "fail",
                f"{group}.n_modes asks for {n} modes, but the mesh has {dofs} degrees of freedom ({nodes} nodes × 3, "
                "fewer once the supports are taken out), so that many do not exist. The in-house solver refuses the count; "
                f"{'CalculiX returns as many as it finds' if group == 'modal' else 'CalculiX stops with an error'}.",
                "Ask for the modes you need (the first 6 to 20 is usual), or refine the mesh.", subject=f"{group}.n_modes",
                value=float(n), limit=float(dofs - 2), final=group == "buckling" or run.engine != "ccx")
        return
    share = n / dofs
    if share <= lim.mode_share_max and n <= lim.mode_count_max:
        return
    linear, square = lim.mode_seconds
    seconds = (lim.buckling_mode_time_factor if group == "buckling" else 1.0) * dofs * (linear * n + square * n * n)
    large = share > lim.mode_share_max
    run.add("mode_count", "warn",
            f"{group}.n_modes asks for {n:,} modes, "
            + (f"{100 * share:.0f} % of the {dofs:,} degrees of freedom of the mesh ({nodes:,} nodes × 3)" if large else "far above the usual 6 to 20")
            + f". Finding them may take {_how_long(seconds)}: the time grows with the square of the count (timed with the in-house "
            "solver on 4 processor threads, up to 1,600 modes and 33,000 degrees of freedom)."
            + (f" And a mesh carries only its lowest modes: in a test bar the mode at {100 * lim.mode_share_max:g} % of the degrees of "
               "freedom lay 11 % above its value on a finer mesh, and higher ones are further off." if large else ""),
            "Ask for the modes you need (the first 6 to 20 is usual)" + ("; for more of them, refine the mesh." if large else "."),
            subject=f"{group}.n_modes", value=float(share if large else n), limit=float(lim.mode_share_max if large else lim.mode_count_max))


def _how_long(seconds: float) -> str:
    """An estimated run time as a person would say it, to two digits at most."""
    if seconds < 1.0:
        return "less than a second"
    if seconds < 90.0:
        return f"about {seconds:.0f} s"
    if seconds < 5400.0:
        return f"about {seconds / 60.0:.0f} minutes"
    if seconds < 172800.0:
        return f"about {seconds / 3600.0:.2g} hours"
    return f"about {seconds / 86400.0:.2g} days"


def _load_reach(first: float, largest: float, count: int, growth: float) -> float:
    """Load fraction after ``count`` increments that all converge at once and grow as fast as allowed (at most 1)."""
    if growth <= 1.0 or first >= largest:
        return min(1.0, count * first)
    grow = min(count, math.ceil(math.log(largest / first) / math.log(growth)))  # increments still below the largest
    return min(1.0, first * (growth**grow - 1.0) / (growth - 1.0) + (count - grow) * largest)


def _increment_options(run: _Run) -> None:
    n, lim = run.study.nonlinear, run.limits
    ordered = 0 < n.min_increment <= n.initial_increment <= n.max_increment <= 1.0
    if not ordered:
        run.add("increment_options", "fail",
                f"Nonlinear increments must satisfy 0 < min ({n.min_increment:g}) <= initial ({n.initial_increment:g}) "
                f"<= max ({n.max_increment:g}) <= 1 (fractions of the step); they do not.",
                "Fix the increment fractions, e.g. initial 0.1, min 1e-6, max 1.", subject="nonlinear", final=_increments_refused(run))
    if n.max_increments < 1 and not run.one_step:
        static = run.type == _S.NONLINEAR_STATIC
        run.add("increment_options", "fail",
                f"nonlinear.max_increments is {n.max_increments}. " + ("With no increment allowed no load is applied: the solver "
                "stops at once with an error that reads like a convergence failure." if static else
                "An event takes the increments its duration needs whatever is given here, so this number cannot be meant."),
                "Set a positive whole number; the default is 500.", subject="nonlinear.max_increments",
                value=float(n.max_increments), limit=1.0, final=static)
    elif ordered and run.type == _S.NONLINEAR_STATIC:  # an event in time raises the count to cover its duration
        growth = lim.increment_growth
        own = run.study.solver.extra.get("nl_growth_factor")
        if isinstance(own, (int, float)) and not isinstance(own, bool) and math.isfinite(own):
            growth = max(growth, float(own))
        reach = _load_reach(n.initial_increment, n.max_increment, n.max_increments, growth)
        if reach < 1.0 - 1e-9 and not run.one_step:
            run.add("increment_options", "fail",
                    f"nonlinear.max_increments = {n.max_increments} cannot reach the full load. Starting at "
                    f"{n.initial_increment:g} of the load and growing by at most {growth:g} times from one increment to the "
                    f"next (never above max_increment = {n.max_increment:g}), the run ends at {reach:.3g} of the load even "
                    "when every increment converges at once. The in-house solver then stops with an error; CalculiX "
                    "returns the last converged state, which is not the answer to the full load.",
                    "Raise max_increments (the default is 500), or start with a larger initial_increment.",
                    subject="nonlinear.max_increments", value=float(reach), limit=1.0, final=run.engine == "nonlinear")


def _increments_refused(run: _Run) -> bool:
    """Whether the engine of this run refuses increment fractions that are out of order. A dynamic or explicit event does not read them."""
    n, time = run.study.nonlinear, run.study.transient
    if run.engine == "nonlinear":
        return not (0 < n.min_increment <= n.initial_increment and n.max_increment > 0)
    if run.engine != "ccx" or run.type == _S.DYNAMIC or (run.type == _S.QUASI_STATIC and run.one_step):
        return False
    first = n.initial_increment
    if run.type == _S.QUASI_STATIC and time is not None and time.initial_increment is not None and time.duration > 0:
        first = time.initial_increment / time.duration
    return not 0 < n.min_increment <= first <= min(n.max_increment, 1.0)


def _solver_controls(run: _Run) -> None:
    """Tolerances and iteration limit of the nonlinear solve, where the study gives its own."""
    n, lim = run.study.nonlinear, run.limits
    for name, most, what in (("residual_tolerance", lim.residual_tolerance_max, "the forces may be out of balance by that share of the load"),
                             ("correction_tolerance", lim.correction_tolerance_max, "the displacement may still be changing by that share")):
        value = getattr(n, name)
        if value is not None and value > most:
            run.add("nonlinear_tolerance", "warn",
                    f"nonlinear.{name} is {value:g}, looser than {most:g}: an increment is accepted while {what}, so the answer can be "
                    "visibly unconverged with every check green.", "Leave it out for the solver's own value, or stay at 0.005 or below.",
                    subject=f"nonlinear.{name}", value=float(value), limit=float(most))
    if n.max_iterations is not None and n.max_iterations < lim.iterations_min:
        run.add("nonlinear_tolerance", "warn",
                f"nonlinear.max_iterations is {n.max_iterations}. Even a linear increment takes 2 iterations (solve, then confirm), so nearly "
                "every nonlinear increment fails and is cut back until the run stops.",
                "Leave it out, or use about 10 to 30.", subject="nonlinear.max_iterations", value=float(n.max_iterations),
                limit=float(lim.iterations_min))


def _transient_options(run: _Run, tr) -> None:
    study, t, lim = run.study, run.type, run.limits
    q = format_quantity
    thermal, event, explicit = _transient_thermal(study), t in _EVENTS, tr.scheme == "explicit"
    duration, first, interval = tr.duration, tr.initial_increment, tr.output_interval
    if duration <= 0:
        run.add("transient_options", "fail", f"The duration is {q(duration, 'time')}; it must be positive.",
                "Set a positive duration.", subject="transient.duration", value=float(duration), limit=0.0, final=run.in_time)
    if first is not None:
        if first <= 0:
            run.add("transient_options", "fail",
                    f"The first time increment (transient.initial_increment) is {first:g} s; a time step must be positive. "
                    "The implicit solvers refuse it; an explicit run does not read it.",
                    "Set a positive first increment, or leave it unset so the solver chooses.",
                    subject="transient.initial_increment", value=float(first), limit=0.0, final=run.in_time and not explicit and not run.one_step)
        elif duration > 0 and first > duration:
            run.add("transient_options", "fail",
                    f"The first time increment ({q(first, 'time')}) is longer than the duration "
                    f"({q(duration, 'time')}).", "Make the first increment a small fraction of the duration.",
                    subject="transient.initial_increment", value=float(first), limit=float(duration), final=event and not explicit and not run.one_step)
        elif duration > 0 and tr.scheme == "implicit" and duration / first > lim.time_steps_max:
            run.add("transient_options", "warn",
                    f"The first time increment ({q(first, 'time')}) is {duration / first:.2g} times smaller than the duration "
                    f"({q(duration, 'time')}): that many time steps is impractical. A time in the wrong unit (ms for s) looks "
                    "like this.", "Check the units of the duration and the first increment.",
                    subject="transient.initial_increment", value=float(duration / first), limit=lim.time_steps_max)
    if interval is not None:
        if interval <= 0:
            run.add("transient_options", "fail",
                    f"The output interval (transient.output_interval) is {interval:g} s; it must be positive. A transient "
                    "thermal run would save every time step all the same; an event is refused.",
                    "Set a positive output interval, or leave it unset to save every step.",
                    subject="transient.output_interval", value=float(interval), limit=0.0, final=event)
        elif duration > 0 and interval > duration:
            run.add("transient_options", "warn",
                    f"The output interval ({q(interval, 'time')}) is longer than the duration "
                    f"({q(duration, 'time')}), so only the end state will be saved.",
                    "Shorten the output interval to see the history.", subject="transient.output_interval",
                    value=float(interval), limit=float(duration))
        elif duration > 0 and duration / interval > lim.output_states_max:
            run.add("transient_options", "warn",
                    f"The output interval ({q(interval, 'time')}) asks for about {duration / interval:.2g} saved states over the "
                    f"duration ({q(duration, 'time')}); the result would be very large.",
                    "Lengthen the output interval, or check the time units.", subject="transient.output_interval",
                    value=float(duration / interval), limit=lim.output_states_max)
    for name, kind in (("rayleigh_alpha", "Mass-proportional"), ("rayleigh_beta", "Stiffness-proportional")):
        value = getattr(tr, name)
        if value < 0:
            run.add("transient_options", "fail",
                    f"{kind} damping (transient.{name} = {value:g}) is negative: it would feed energy into the motion "
                    "instead of taking it out. The dynamic solvers refuse it; CalculiX's quasi-static step drops it without "
                    "a word.", f"Set {name} to 0 or a positive value.", subject=f"transient.{name}", value=float(value), limit=0.0,
                    final=t == _S.DYNAMIC or (event and explicit))
        elif value > 0 and ((t == _S.QUASI_STATIC and not explicit) or thermal):  # an explicit run has inertia, and damps it
            run.add("transient_options", "warn",
                    f"transient.{name} = {value:g} has no effect: a {'transient thermal' if thermal else t.value} study has "
                    "no inertia, so there is no motion to damp.", f"Remove {name}, or use a dynamic study.",
                    subject=f"transient.{name}")
    if event and explicit and tr.rayleigh_beta > 0.0:
        run.add("transient_options", "fail",
                f"Stiffness-proportional damping (transient.rayleigh_beta = {tr.rayleigh_beta:g}) cannot be used with the "
                "explicit scheme; the solver rejects it.",
                "Set rayleigh_beta to 0 (rayleigh_alpha is allowed), or use the implicit scheme.", subject="transient.rayleigh_beta", final=True)
    if t == _S.DYNAMIC:
        _event_scale(run, tr)
    if t == _S.QUASI_STATIC and tr.scheme == "explicit":
        needs = _and([name for name, given in (("a rigid wall (rigid_walls)", run.study.rigid_walls),
                                               ("general contact (general_contact)", run.study.general_contact is not None)) if given] or [""])
        if needs:
            # The implicit scheme is CalculiX's, which takes neither: to advise it here sends the owner in a circle.
            run.add("transient_options", "info",
                    f"This quasi-static event has {needs}, which only the in-house explicit engine takes, so the explicit scheme is the "
                    "intended way to run it. The engine raises the mass until the event takes solver.extra['explicit_quasi_static_steps'] "
                    "time steps (mass scaling), and the result says how much kinetic energy that left.",
                    "Nothing to change. If the forces of the result swing from step to step, give the event more steps "
                    "(solver.extra['explicit_quasi_static_steps']) or a mass damping (transient.rayleigh_alpha).", subject="transient.scheme")
        else:
            run.add("transient_options", "warn",
                    "A quasi-static event ignores inertia, but the explicit scheme is a dynamic method.",
                    "Use scheme 'implicit' for quasi-static, or a dynamic study for an explicit run.", subject="transient.scheme")
    if thermal and tr.scheme == "explicit":
        run.add("transient_options", "fail",
                "The transient thermal study asks for the explicit scheme. Heat conduction is stepped implicitly (backward "
                "Euler) only, so both solvers refuse it.", "Set transient.scheme to 'implicit'.", subject="transient.scheme", final=True)


def _event_scale(run: _Run, tr) -> None:
    """Duration and damping of a dynamic event against the part's own times: a wave crossing, the lengthwise vibration."""
    size, lim, q = run.facts.size, run.limits, format_quantity
    speeds = [math.sqrt(m.youngs_modulus / m.density) for m in run.facts.materials_in_use()]
    if not size or not speeds:
        return
    crossing = size / max(speeds)  # s
    if 0 < tr.duration < lim.event_crossings_min * crossing:
        run.add("event_duration", "warn",
                f"The event lasts {q(tr.duration, 'time')}, but a stress wave needs {q(crossing, 'time', 2)} to cross the part "
                f"({q(size, 'length', 3)} at sqrt(E/density) = {max(speeds):.0f} m/s). The far end has not felt the load when the run "
                "ends, so the displacements and stresses are those of the first instant only.",
                "Check the time unit of the duration (a bare number is seconds), or make the event several crossings long.",
                subject="transient.duration", value=float(tr.duration / crossing), limit=lim.event_crossings_min)
    if tr.rayleigh_alpha < 0 or tr.rayleigh_beta < 0:
        return
    omega = 0.5 * math.pi / crossing  # rad/s, a bar of that length held at one end: f = c / (4 L)
    mass, stiffness = 0.5 * tr.rayleigh_alpha / omega, 0.5 * tr.rayleigh_beta * omega
    if mass + stiffness > lim.damping_ratio_max:
        name = "rayleigh_alpha" if mass >= stiffness else "rayleigh_beta"
        run.add("damping_magnitude", "warn",
                f"transient.{name} = {getattr(tr, name):g} damps the part's lowest lengthwise vibration (about "
                f"{q(omega / (2 * math.pi), 'frequency', 2)}, from f = c/(4·L)) at {mass + stiffness:.3g} times critical damping. Nothing can "
                "vibrate then: the part creeps and the displacements come out far too small. A damping ratio typed as the "
                "coefficient looks like this.",
                "For a damping ratio z at the frequency f, rayleigh_beta = z/(π·f), or rayleigh_alpha = 4·π·f·z.",
                subject=f"transient.{name}", value=float(mass + stiffness), limit=lim.damping_ratio_max)


def _thread_count(run: _Run, name: str, path: str, threads: int | None) -> None:
    if threads is None:
        return
    cores, most = os.cpu_count() or 1, run.limits.threads_max
    if threads < 1:
        run.add(name, "fail", f"{path} is {threads}; a run needs at least one thread.",
                "Give a positive whole number, or leave it out for the default.", subject=path, value=float(threads), limit=1.0,
                final=name == "solver_options" and run.engine in ("linear", "cooling", "ccx"))
    elif threads > most:
        run.add(name, "fail",
                f"{path} is {threads}, far more threads than any machine has cores (this one has {cores}; the limit here is "
                f"{most}). CalculiX crashes on such a count.",
                f"Give at most the number of cores ({cores}), or leave it out for the default.", subject=path,
                value=float(threads), limit=float(most))
    elif threads > cores:
        run.add(name, "warn",
                f"{path} is {threads}, more than the {cores} logical cores of this machine. The threads then take turns, "
                "which is slower than one thread per core.", f"Give at most {cores}, or leave it out for the default.",
                subject=path, value=float(threads), limit=float(cores))


def _solver_options(run: _Run) -> None:
    solver, loose = run.study.solver, run.limits.solver_tolerance_max
    tol = solver.tolerance
    if not 0.0 < tol < 1.0:
        run.add("solver_options", "fail",
                f"solver.tolerance is {tol:g}. It is the relative residual at which a solve is accepted, so it must lie "
                "between 0 and 1. The in-house linear solvers refuse it; CalculiX, the nonlinear and the explicit solver do not read it.",
                "Use the default 1e-10, or leave it out.", subject="solver.tolerance", value=float(tol),
                limit=0.0 if tol <= 0 else 1.0, final=run.engine in ("linear", "cooling"))
    elif tol > loose and _reads_tolerance(run):  # otherwise setting_not_used says that it changes nothing
        run.add("solver_options", "warn",
                f"solver.tolerance is {tol:g}, looser than {loose:g}. An iterative solve (pcg_amg, or the refinement of a "
                "single-precision GPU factor) stops at that relative residual, so the answer can be visibly unconverged; a "
                "direct solve does not read it.", "Use the default 1e-10 unless there is a reason.",
                subject="solver.tolerance", value=float(tol), limit=float(loose))
    _thread_count(run, "solver_options", "solver.threads", solver.threads)
    if solver.extra:
        known = known_solver_extra()
        unknown = [k for k in sorted(solver.extra) if k not in known]
        # The engine the keys are meant for: with 'auto' the in-house one where there is one, which is passed over because of them.
        implicit_event = run.type in _EVENTS and run.scheme != "explicit"
        own = engine_of(run.type.value, solver.backend if solver.backend != "auto" else "ccx" if implicit_event else "inhouse")
        if refused := [k for k in unknown if k.startswith(_REFUSES_UNKNOWN.get(own, ()))]:
            elsewhere = run.engine not in (None, own)
            run.add("solver_options", "fail",
                    f"solver.extra has {'a key' if len(refused) == 1 else 'keys'} that {ENGINES[own]} does not know: {', '.join(chr(39) + k + chr(39) + _near(k, known) for k in refused[:6])}. "
                    + (f"It refuses to run with it, so with solver.backend 'auto' the run would go to {ENGINES[run.engine]}, which does not read it either."
                       if elsewhere else "It refuses to run with it."),
                    "Correct the spelling, or remove the key: study.update solver={'extra': {'" + refused[0] + "': null}}.", subject=f"solver.extra.{refused[0]}", final=not elsewhere)
        _unknown_keys(run, "solver_options", "solver.extra", {k: v for k, v in solver.extra.items() if k not in refused}, known)
        _contact_penalty(run)
    name = solver.linear_solver
    if name in _GPU_SOLVERS and solver.device == "cpu" and solver.backend != "ccx" and run.type not in _EVENTS:
        run.add("solver_options", "fail",
                f"solver.linear_solver is '{name}', which runs on the GPU, and solver.device is 'cpu'. The in-house solvers refuse the pair.",
                "Set solver.device to 'gpu' or 'auto', or name a solver of the CPU: mumps, cholmod or superlu.", subject="solver.linear_solver",
                final=run.engine != "ccx")
    if name is not None and name != "auto":
        base = _optional("fea.solvers.base")
        known = sorted(base.SOLVER_FACTORIES) if base is not None else []
        if known and name not in known:
            run.add("solver_options", "fail",
                    f"solver.linear_solver is '{name}', which is not a linear solver of this program (choices: "
                    f"{', '.join(known)}). The in-house equation solvers refuse it; CalculiX and an explicit run do not read the field.",
                    "Pick one of the choices, or leave it out so the program chooses.", subject="solver.linear_solver",
                    final=run.engine in ("linear", "nonlinear", "cooling"))


_EVENTS = (_S.QUASI_STATIC, _S.DYNAMIC)
_GPU_SOLVERS = ("cudss",)
#: Linear solvers that factor the matrix on the CPU. Their answer is the same to the last bit whatever ``solver.tolerance`` and
#: ``solver.precision`` say (measured on a 6,027-unknown bar with superlu, mumps and cholmod, tolerance 1e-4 to 1e-15).
_DIRECT_ON_CPU = ("superlu", "mumps", "cholmod")
#: Every linear solver that runs on the CPU whatever ``solver.device`` says; pcg_amg is the one of them that reads ``solver.tolerance``.
_ON_CPU = (*_DIRECT_ON_CPU, "pcg_amg")
#: Prefix of the keys an engine refuses to run with when it does not know them; any other unknown key is dropped.
_REFUSES_UNKNOWN = {"nonlinear": "nl_", "explicit": "explicit_", "cooling": "film_", "ccx": "ccx_"}


def known_solver_extra() -> set[str]:
    """Every key of ``solver.extra`` that some engine reads (``fea.studies.extras``)."""
    return set(known_keys())


def _near(key: str, known: Collection[str]) -> str:
    match = difflib.get_close_matches(key, known, 1, 0.75)
    return f" (did you mean '{match[0]}'?)" if match else ""


def _can_touch(study: StudySpec) -> bool:
    """Whether an explicit run of the study has anything that can touch."""
    extra = study.solver.extra
    return bool(study.contacts or study.general_contact is not None or study.rigid_walls or extra.get("explicit_rigid_walls") or extra.get("explicit_general_contact"))


def _contact_penalty(run: _Run) -> None:
    """A contact stiffness far outside what was measured: the run then fails in words about the time step, or the contact is soft."""
    if run.engine != "explicit" or not _can_touch(run.study):
        return
    extra, (lo, hi) = run.study.solver.extra, run.limits.contact_penalty_range
    given = [("solver.extra.explicit_contact_penalty", extra.get("explicit_contact_penalty"))]
    walls = extra.get("explicit_rigid_walls")
    given += [(f"solver.extra.explicit_rigid_walls[{i}].penalty", w.get("penalty")) for i, w in enumerate(walls if isinstance(walls, (list, tuple)) else ())
              if isinstance(w, Mapping)]
    for path, value in given:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0 or lo <= value <= hi:
            continue  # the engine refuses what is no positive number
        what = ("Contact this stiff needs far smaller time steps than the elements do; the run gets slow and can diverge, and the error then speaks of a time step "
                "that was too large or of an inverted element, not of the contact." if value > hi else
                "Contact this soft lets the parts sink far into each other: they act as if a soft layer lay between them, and the peak force comes out too low.")
        run.add("contact_penalty_range", "warn",
                f"{path} is {value:g}, far {'above' if value > hi else 'below'} the range that was measured (0.01 to 0.2; the default is 0.05). {what}",
                "Leave it out, or change it by a factor of 2 to 4 at a time from 0.05 and compare the results.", subject=path, value=float(value),
                limit=float(hi if value > hi else lo))


#: A finding about settings that do nothing: (settings with their values, why, what to do, status).
_Unused = tuple[list[str], str, str, str]
_LOAD_STEPS = ("initial_increment", "min_increment", "max_increment", "max_increments")


def _check_unused_settings(run: _Run) -> None:
    """Every solver setting of the study that the engine of this run does not read, and every one that would change nothing.

    A setting at its default is never named, and the engine is worked out only when there is something to say about it. What
    CalculiX leaves out is asked of its own list (``fea.ccx.extras.unused_settings``), which its runs name too."""
    study, solver = run.study, run.study.solver
    keys = sorted(solver.extra.keys() & known_solver_extra()) if solver.extra else []
    time = run.type in _EVENTS and study.transient is not None and study.transient.initial_increment is not None
    if not (keys or time or set(_changed_fields(solver)) - {"backend", "extra"} or _changed_fields(study.nonlinear) or _changed_fields(study.buckling)):
        return
    engine = run.engine
    if engine is None:
        return
    runs_on = f"this {run.type.value} study runs on {ENGINES[engine]}{' (solver.backend is auto)' if solver.backend == 'auto' else ''}"
    found = _foreign_keys(run, engine, runs_on, keys)
    found += _unused_by_ccx(run, runs_on) if engine == "ccx" else _unused_in_house(run, engine, runs_on, keys)
    for paths, why, hint, status in found:
        run.add("setting_not_used", status, f"{_and(paths)} {'is' if len(paths) == 1 else 'are'} not used: {why}.", hint, subject=paths[0].partition(" = ")[0])


def _and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _key(run: _Run, key: str) -> str:
    return f"solver.extra.{key} = {run.study.solver.extra[key]!r}"


def _take_out(keys: list[str]) -> str:
    return f"To take {'it' if len(keys) == 1 else 'them'} out: study.update solver={{'extra': {{{', '.join(f'{k!r}: null' for k in keys)}}}}}."


def _foreign_keys(run: _Run, engine: str, runs_on: str, keys: list[str]) -> list[_Unused]:
    """Keys of ``solver.extra`` that belong to another engine, or to another kind of study of this one."""
    read = keys_read(engine, run.type.value)
    study_auto = run.study.solver.backend == "auto" and run.backends is not None
    by_owner: dict[str, list[str]] = {}
    for key in keys:
        owner = engine_that_reads(key)
        if key not in read and not (engine == "ccx" and key == "error_estimate" and run.type in (_S.STATIC, _S.THERMAL_STRESS)):  # the card reads it, whoever solved
            by_owner.setdefault(owner or "", []).append(key)
    out: list[_Unused] = []
    for owner, names in by_owner.items():
        one = len(names) == 1
        why = (f"{ENGINES[engine]} reads {'it' if one else 'them'} in another kind of study only" if owner == engine else
               f"{runs_on}, and {'the key belongs' if one else 'the keys belong'} to {ENGINES[owner]}")
        cell = run.backends[0].get("inhouse") if study_auto and engine == "ccx" and "inhouse" in run.backends[1] else None
        if cell is not None and cell.status == "no" and owner == engine_of(run.type.value, "inhouse"):  # the key may be why: the owner has to see it
            why += f", which was passed over: {cell.reason.rstrip('.')}"
        newer = [f"Write {field_name} in place of {key}: every engine that has this setting reads that field." for key in names if (field_name := newer_name(key)) and _takes(run, engine, field_name)]
        out.append(([_key(run, k) for k in names], why, " ".join([*newer, _take_out(names)]), "warn"))
    return out


#: Study types that take a field which older keys of ``solver.extra`` stand for, by the first part of its path; the rest are for events.
_FIELD_TYPES = {"nonlinear": NONLINEAR_TYPES, "buckling": (_S.BUCKLING,), "environment": (_S.ELECTRONICS_COOLING,),
                "initial_velocity": (_S.DYNAMIC,)}
#: What each kind of event leaves out of them: an explicit run has no iterations, CalculiX no walls and no general contact.
_NOT_TAKEN = {"explicit": ("nonlinear.residual_tolerance", "nonlinear.correction_tolerance", "nonlinear.max_iterations", "nonlinear.arc_length", "nonlinear.load_stiffness"),
              "ccx": ("rigid_walls", "general_contact", "nonlinear.arc_length", "nonlinear.load_stiffness")}


def _takes(run: _Run, engine: str, field_name: str) -> bool:
    """Whether this study may give a field, and the engine of its run reads it."""
    return run.type in _FIELD_TYPES.get(field_name.partition(".")[0], (_S.DYNAMIC, _S.QUASI_STATIC)) and field_name not in _NOT_TAKEN.get(engine, ())


def _unused_by_ccx(run: _Run, runs_on: str) -> list[_Unused]:
    extras, study = _optional("fea.ccx.extras"), run.study
    if extras is None:
        return []
    by_reason: dict[str, list[str]] = {}
    for setting, why in extras.unused_settings(study, linear_model=run.one_step, event_limits=True).items():
        key = re.match(r"solver\.extra\['([^']+)'\]", setting)
        if not (key and not key[1].startswith("ccx_")) and setting != "solver.linear_solver = 'auto'":  # keys of other engines: _foreign_keys
            by_reason.setdefault(why, []).append(re.sub(r"\['([^']+)'\]", r".\1", setting, count=1))
    return [(paths, f"{runs_on}, and {why}" if "CalculiX" in why else why,
             "Leave it out. The in-house solvers read it (solver.backend 'inhouse'), where they take the study." if all(p.startswith("solver.") and ".extra." not in p for p in paths) else
             _take_out(keys) if (keys := [p.split(".extra.")[1].split(" ")[0] for p in paths if ".extra." in p]) else
             "Leave it out, or change what stands in its way.", "warn") for why, paths in by_reason.items()]


def _unused_in_house(run: _Run, engine: str, runs_on: str, keys: list[str]) -> list[_Unused]:
    study, solver = run.study, run.study.solver
    changed, steps = set(_changed_fields(solver)), [n for n in _LOAD_STEPS if n in _changed_fields(study.nonlinear)]
    on_cpu, name, out = _solves_on_cpu(run, engine), solver.linear_solver, []

    def unused(names: Sequence[str], why: str, hint: str, status: str = "warn") -> None:
        if names := [n for n in names if n in changed]:
            out.append(([f"solver.{n} = {getattr(solver, n)!r}" for n in names], why, hint, status))

    def same_as_default(solves: str) -> None:
        if solver.precision == "emulated":
            run.add("setting_is_default", "info", f"solver.precision = 'emulated' is what {solves} uses on the GPU by default, so it changes nothing.", subject="solver.precision")

    unused(["ccx_build"], runs_on, "Set solver.backend to 'ccx' to run on CalculiX, or leave it out.")
    if engine == "explicit":
        unused(["linear_solver", "tolerance", "threads"], "an explicit run solves no equation system", "Leave it out.")
        if solver.precision == "emulated":
            unused(["precision"], "an explicit run computes in single precision with it, the same as with 'mixed'", "Set 'double' for double precision, or leave it out.")
        paths = [f"nonlinear.{n} = {getattr(study.nonlinear, n)!r}" for n in steps]
        if study.transient is not None and study.transient.initial_increment is not None:
            paths.append(f"transient.initial_increment = {study.transient.initial_increment!r}")
        if paths:
            out.append((paths, "the time step of an explicit run follows from the smallest element", "Leave it out; solver.extra.explicit_dt_safety makes the steps smaller.", "warn"))
    elif engine == "nonlinear":
        unused(["tolerance"], "the in-house nonlinear solver solves its equations as exactly as it can and judges an increment by two tolerances of its own",
               "Set nonlinear.residual_tolerance or nonlinear.correction_tolerance instead.")
        if on_cpu and solver.precision != "double":  # 'double' on the CPU is what runs: nothing to say
            unused(["precision"], "the equations of this study are solved on the CPU, always in double precision", "Leave it out; it acts on the GPU.")
            if solver.device == "gpu":
                _gpu_not_used(run, f"the linear solver '{name}' runs on the CPU", *_elements_on_gpu(run))
        else:
            same_as_default("the in-house nonlinear solver")
    else:
        how = f"the linear solver '{name}'" if name not in (None, "auto") else "the linear solver this study gets"
        if on_cpu:
            if solver.precision != "double":  # 'double' on the CPU is what runs: nothing to say
                unused(["precision"], f"{how} runs on the CPU, always in double precision", "Leave it out; it acts on the GPU.")
            if name != "pcg_amg":
                unused(["tolerance"], f"{how} factors the matrix, so its answer is the same whatever is asked", "Leave it out; it acts on the iterative solver (pcg_amg) and on the GPU.")
            if solver.device == "gpu":
                small = f": {_unknowns(run):,} unknowns are few, and solved faster there" if name in (None, "auto") else ""
                _gpu_not_used(run, f"{how} runs on the CPU{small}", "the matrices are assembled", False,  # heat matrices too
                              "Leave it out. To solve on the GPU all the same, set solver.extra.small_system_dofs to 0." if small else "")
        elif run.type in (_S.MODAL, _S.BUCKLING):
            same_as_default("an eigenvalue solve")
        accuracy = study.buckling.accuracy
        if run.type == _S.BUCKLING and accuracy > 1e-10 and accuracy != BucklingOptions().accuracy:  # fea.studies.inhouse_structural.EIGEN_TOLERANCE
            out.append(([f"buckling.accuracy = {accuracy:g}"], "the in-house solver works to 1e-10 unless a smaller number is given", "Leave it out: the factors are more accurate than asked.", "warn"))
    contact = [k for k in keys if k.startswith("explicit_contact_")] if engine == "explicit" else []
    if contact and not _can_touch(study):
        out.append(([_key(run, k) for k in contact], "nothing can touch in this study", "Add a contact, a rigid wall or general contact, or leave it out.", "warn"))
    return out


def _gpu_not_used(run: _Run, why: str, still: str | None, nothing: bool, hint: str = "") -> None:
    """``solver.device`` 'gpu' of an equation solve that runs on the CPU. ``still``: what the GPU does all the same; ``nothing``: it surely
    does nothing. With neither, only the solve is spoken of."""
    run.add("setting_not_used", "warn",
            f"solver.device = 'gpu' is not used{'' if nothing else ' for the solve'}: {why}." + (f" Only {still} on the GPU." if still else ""),
            hint or "Leave solver.linear_solver out, or set it to 'cudss'.", subject="solver.device")


def _elements_on_gpu(run: _Run) -> tuple[str | None, bool]:
    """What the GPU does in a nonlinear study whose equations are solved on the CPU, for ``_gpu_not_used``: the rule of
    ``fea.nonlinear.gpu_element.choose_kernel``."""
    asked, mesh, kernel = run.study.solver.extra.get("nl_element_device", "auto"), run.facts.mesh, _optional("fea.nonlinear.gpu_element")
    if asked == "gpu" or (asked == "auto" and mesh is not None and kernel is not None and mesh.n_tets >= kernel.GPU_MIN_ELEMENTS):
        return "the elements are worked out", False
    return None, asked == "cpu" or (mesh is not None and kernel is not None)


def _reads_tolerance(run: _Run) -> bool:
    """Whether ``solver.tolerance`` acts in this run, as far as can be told."""
    if run.engine in ("ccx", "nonlinear", "explicit"):
        return False
    return run.engine is None or run.study.solver.linear_solver == "pcg_amg" or not _solves_on_cpu(run, run.engine)


def _unknowns(run: _Run) -> int:
    """Unknowns of the equation system, about; 0 when no mesh is known."""
    return (run.n_nodes or 0) * (1 if run.type in PURE_THERMAL else 3)


def _solves_on_cpu(run: _Run, engine: str) -> bool:
    """Whether the in-house equation solves of this study surely run on the CPU: by its device, its solver, or the size of its mesh."""
    solver = run.study.solver
    if solver.device == "cpu" or solver.linear_solver in _ON_CPU:
        return True
    unknowns = _unknowns(run)  # before the supports take some out: the real system is never larger
    if solver.linear_solver is not None or not unknowns:
        return False
    if engine == "nonlinear":  # with 'gpu' it goes there whatever the size
        chain = _optional("fea.nonlinear.linsolve")
        return chain is not None and solver.device == "auto" and unknowns <= chain.GPU_MIN_DOF
    small, gpu_from = (solver.extra.get(key, LINEAR_OPTIONS[key][0]) for key in ("small_system_dofs", "gpu_solve_min_dofs"))
    return isinstance(small, int) and unknowns <= small or solver.device == "auto" and isinstance(gpu_from, int) and unknowns < gpu_from


def _unknown_keys(run: _Run, name: str, path: str, given: dict[str, Any], known: set[str] | None, prefixes: tuple[str, ...] = ()) -> None:
    """Free-form options nobody reads: a misspelt key does nothing and the default is used."""
    unknown = sorted(k for k in given if k not in known and not k.startswith(prefixes)) if known is not None else []
    if unknown:
        near = [f"'{k}'{_near(k, known)}" for k in unknown[:6]]
        run.add(name, "warn",
                f"{path} has {'a key' if len(unknown) == 1 else 'keys'} that no part of the program reads: {', '.join(near)}"
                f"{' ...' if len(unknown) > 6 else ''}. {'It is' if len(unknown) == 1 else 'They are'} not used, and the default applies.",
                "Correct the spelling, or remove the key.", subject=f"{path}.{unknown[0]}")


def _mesh_recipe(run: _Run) -> None:
    """Mesh recipe values the mesher refuses, or that cannot be meant. No solver reads the recipe, so nothing else says them."""
    recipe, lim, facts = run.study.mesh, run.limits, run.facts
    q = format_quantity

    def refused(path: str, message: str, hint: str, value: float | None = None, limit: float | None = None) -> None:
        run.add("mesh_recipe", "fail", message + " The mesher refuses it.", hint, subject=path, value=value, limit=limit)

    size, smallest = recipe.size, recipe.min_size
    if size is not None and size <= 0:
        refused("mesh.size", f"The element size (mesh.size) is {q(size, 'length')}; it must be positive.",
                "Give a positive size, e.g. '2 mm', or leave it out so it is chosen from the geometry.", float(size), 0.0)
    if smallest is not None and smallest <= 0:
        refused("mesh.min_size", f"The smallest element size (mesh.min_size) is {q(smallest, 'length')}; it must be positive.",
                "Give a positive size, or leave it out.", float(smallest), 0.0)
    elif smallest is not None and size is not None and size > 0 and smallest > size:
        refused("mesh.min_size", f"The smallest element size ({q(smallest, 'length')}) is larger than the element size "
                f"({q(size, 'length')}).", "Set min_size below size, or leave it out.", float(smallest), float(size))
    around = recipe.elements_per_circle
    if around is not None and around != 0 and around < 3:
        refused("mesh.elements_per_circle", f"mesh.elements_per_circle is {around}. A circle needs at least 3 elements "
                "around it; 0 switches the refinement at curved faces off.",
                "Use 0, a number from about 6 to 24, or leave it out.", float(around), 3.0)
    if recipe.fidelity == "custom" and size is None:
        refused("mesh.size", "mesh.fidelity is 'custom', which takes the element size from mesh.size, and none is given.",
                "Give mesh.size, or use fidelity 'quick' or 'accurate'.")
    for i, local in enumerate(recipe.refinements):
        if local.size <= 0:
            refused(f"mesh.refinements[{i}].size", f"The local element size of mesh.refinements[{i}] is "
                    f"{q(local.size, 'length')}; it must be positive.", "Give a positive size, e.g. '0.5 mm'.",
                    float(local.size), 0.0)
    _thread_count(run, "mesh_recipe", "mesh.threads", recipe.threads)
    for field_name, most in (("elements_per_circle", lim.elements_per_circle_max), ("elements_through_thickness", lim.elements_through_thickness_max)):
        n = getattr(recipe, field_name)
        if n is not None and n > most:
            run.add("mesh_recipe", "warn",
                    f"mesh.{field_name} is {n}, above {most}: elements that small everywhere it applies give a mesh too large to solve. "
                    "It is a number of elements, not a size.", "Use about 6 to 24 around a circle and 2 to 4 through a wall.",
                    subject=f"mesh.{field_name}", value=float(n), limit=float(most))
    if recipe.extra:
        recipes = _optional("fea.mesh.recipes")
        _unknown_keys(run, "mesh_recipe", "mesh.extra", recipe.extra, set(recipes.KNOWN_EXTRA) if recipes is not None else None, ("tetwild_",))
    part = facts.size
    for i, local in enumerate(recipe.refinements):
        if not part or local.size <= 0:
            continue
        path, area = f"mesh.refinements[{i}].size", facts.faces_area(run.ids(local.faces))
        if local.size > part or (size is not None and 0 < size < local.size):
            other = f"the part ({q(part, 'length', 3)} across)" if local.size > part else f"the element size everywhere else ({q(size, 'length')})"
            run.add("mesh_recipe", "warn",
                    f"The local element size of mesh.refinements[{i}] ({q(local.size, 'length')}) is larger than {other}, so it "
                    f"refines nothing. A bare number is metres: if {local.size:g} mm was meant, write '{local.size:g} mm'.",
                    "Give a local size below the general one, with its unit.", subject=path, value=float(local.size),
                    limit=float(part if local.size > part else size))
        elif area and area / (0.433 * local.size**2) > lim.mesh_elements_max:  # equilateral triangles of that edge
            run.add("mesh_recipe", "warn",
                    f"A local element size of {q(local.size, 'length')} on {q(area, 'area', 3)} of surface gives about "
                    f"{area / (0.433 * local.size**2):.2g} triangles there alone, above {lim.mesh_elements_max:.2g}: the mesh would not fit in memory.",
                    "Check the size and its unit.", subject=path, value=float(area / (0.433 * local.size**2)), limit=lim.mesh_elements_max)
    for i, near in enumerate(recipe.point_sizes):
        path, reach = f"mesh.point_sizes[{i}]", near.radius or near.size
        lo, hi = facts.bbox if facts.bbox is not None else (None, None)
        if lo is not None:
            point = np.asarray(near.point, dtype=np.float64)
            away = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - point, point - hi))))
            if away > reach:
                run.add("mesh_recipe", "warn",
                        f"The point of {path}, {format_point(near.point)}, is {q(away, 'length', 3)} outside the part's bounding box, and its "
                        f"size holds within {q(reach, 'length', 3)} only, so it refines nothing. A bare number is metres.",
                        "Give the point in the model's coordinates with its unit, e.g. '12 mm'.", subject=f"{path}.point", value=away,
                        limit=float(reach))
                continue
        if part and (near.size > part or (size is not None and 0 < size < near.size)):
            other = f"the part ({q(part, 'length', 3)} across)" if near.size > part else f"the element size everywhere else ({q(size, 'length')})"
            run.add("mesh_recipe", "warn",
                    f"The element size of {path} ({q(near.size, 'length')}) is larger than {other}, so it refines nothing. A bare number is "
                    f"metres: if {near.size:g} mm was meant, write '{near.size:g} mm'.", "Give a size below the general one, with its unit.",
                    subject=f"{path}.size", value=float(near.size), limit=float(part if near.size > part else size))
        elif part:
            count = min(facts.volume or part**3, 4.0 / 3.0 * math.pi * reach**3) / (near.size**3 / (6.0 * math.sqrt(2.0)))
            if count > lim.mesh_elements_max:
                run.add("mesh_recipe", "warn",
                        f"An element size of {q(near.size, 'length')} within {q(reach, 'length')} of a point ({path}) gives about {count:.2g} elements "
                        f"there alone, above {lim.mesh_elements_max:.2g}: the mesh would not fit in memory.",
                        "Check the size and the radius, and their units.", subject=f"{path}.radius" if near.radius else f"{path}.size",
                        value=float(count), limit=lim.mesh_elements_max)
    if part and recipe.envelope is not None and recipe.envelope > lim.envelope_ratio_max * part:
        run.add("mesh_recipe", "warn",
                f"mesh.envelope is {q(recipe.envelope, 'length')}, {recipe.envelope / part:.2g} times the size of the part ({q(part, 'length', 3)}). The "
                "surface of an fTetWild mesh may lie that far from the model, so holes and edges of that size vanish and the part meshed is "
                "not the part drawn.", "Leave it out (about a thousandth of the part), or give it with its unit.", subject="mesh.envelope",
                value=float(recipe.envelope / part), limit=lim.envelope_ratio_max)
    if part and size is not None and size > 0:
        volume = facts.volume or part**3
        count = volume / (size**3 / (6.0 * math.sqrt(2.0)))  # a regular tetrahedron of edge ``size``
        if size > part:
            run.add("mesh_recipe", "warn",
                    f"The element size ({q(size, 'length')}) is larger than the part ({q(part, 'length', 3)} across). A bare "
                    f"number is metres: if {size:g} mm was meant, write '{size:g} mm'.",
                    "Write the size with its unit, or leave it out so it is chosen from the geometry.", subject="mesh.size",
                    value=float(size), limit=float(part))
        elif count > lim.mesh_elements_max:
            run.add("mesh_recipe", "warn",
                    f"An element size of {q(size, 'length')} on a part {q(part, 'length', 3)} across gives about {count:.2g} "
                    f"elements, above {lim.mesh_elements_max:.2g}: the mesh would not fit in memory.",
                    "Check the size and its unit, or refine only where it matters (mesh.refinements).", subject="mesh.size",
                    value=float(count), limit=lim.mesh_elements_max)


def _amplitudes(run: _Run) -> None:
    study, lim = run.study, run.limits
    tr = study.transient
    names = [a.name for a in study.amplitudes]
    users: dict[str, list[str]] = {}
    for key, items in (("supports", study.supports), ("loads", study.loads), ("thermal", study.thermal)):
        for i, item in enumerate(items):
            ref = getattr(item, "amplitude", None)
            if ref is None:
                continue
            path = f"{key}[{i}]"
            if not ref.strip():
                run.add("amplitude_reference", "fail",
                        f"{path} ({item.kind}) names an amplitude with an empty name. The solvers read an empty name as no "
                        "amplitude, so the item would act at full size from time zero instead of following a history.",
                        "Give the name of an amplitude in 'amplitudes', or remove 'amplitude' from the item.",
                        subject=f"{path}.amplitude")
            elif ref not in names:
                run.add("amplitude_reference", "fail",
                        f"{path} ({item.kind}) follows amplitude '{ref}', which the study does not define.",
                        "Add it to 'amplitudes', or correct the name.", subject=f"{path}.amplitude", final=run.in_time)
            else:
                users.setdefault(ref, []).append(path)
    has_time = run.in_time
    seen: set[str] = set()
    for i, a in enumerate(study.amplitudes):
        path = f"amplitudes[{i}]"
        if not a.name.strip():
            run.add("amplitude_name", "fail",
                    f"{path} has an empty name, so no item can follow it: an item that names '' is read as having no "
                    "amplitude and acts at full size.", "Give it a name, e.g. 'ramp', and use that name on the items.",
                    subject=f"{path}.name")
        elif a.name in seen:
            run.add("amplitude_name", "fail",
                    f"{path} is the second amplitude named '{a.name}'. Which one an item follows is then undefined.",
                    "Give every amplitude its own name.", subject=f"{path}.name")
        times = [float(p[0]) for p in a.points]
        wrong = ("has no points" if not times else "starts before time zero" if times[0] < 0 else
                 "has times that do not increase" if any(q <= p for p, q in zip(times, times[1:], strict=False)) else "")
        if wrong:
            run.add("amplitude_points", "fail", f"Amplitude '{a.name}' {wrong}, so the load history is not defined.",
                    "Give (time, factor) points with times that start at 0 or later and always increase; model a jump as a "
                    "short ramp.", subject=path, final=has_time and (run.engine == "ccx" or (not times and a.name in users)))
        elif has_time and tr is not None and tr.duration > 0 and times[-1] > tr.duration * (1.0 + 1e-9):
            run.add("amplitude_points", "warn",
                    f"Amplitude '{a.name}' runs to {format_quantity(times[-1], 'time')}, but the study ends at "
                    f"{format_quantity(tr.duration, 'time')}: the rest of the load history is never applied.",
                    "Make transient.duration cover the whole amplitude, or check the time unit of the points.",
                    subject=path, value=times[-1], limit=float(tr.duration))
        used = users.get(a.name, []) if a.name not in seen else []
        if has_time and used and not wrong and times[0] > 0 and float(a.points[0][1]) != 0.0:
            run.add("amplitude_points", "warn",
                    f"Amplitude '{a.name}' starts at {format_quantity(times[0], 'time')} with a factor of {float(a.points[0][1]):g}. Before its "
                    f"first point that factor holds, so {', '.join(used[:6])} {'acts' if len(used) == 1 else 'act'} from time zero, not from "
                    f"{format_quantity(times[0], 'time')}.",
                    "Add a point at time 0 with the factor that applies there (0 if nothing acts yet), and a short ramp up to the first value.",
                    subject=path, value=times[0], limit=0.0)
        largest = max((abs(float(p[1])) for p in a.points), default=0.0)
        if a.points and largest == 0.0:
            run.add("amplitude_points", "warn",
                    f"Every factor of amplitude '{a.name}' is zero, so "
                    + (f"{', '.join(used[:6])} {'is' if len(used) == 1 else 'are'} never applied." if used else
                       "an item that follows it is never applied."),
                    "Give the factors of the load history: 1 is the item's full value.", subject=path, value=0.0)
        elif largest > lim.amplitude_factor_max:
            run.add("amplitude_points", "warn",
                    f"Amplitude '{a.name}' has a factor of {largest:g}. A factor multiplies the value of the item that follows "
                    f"it (1 is the full value), so this applies {largest:g} times the stated load. A load value typed where "
                    "the factor belongs looks like this.",
                    "Put the load's size in the item and keep the factors near 0 to 1.", subject=path, value=largest,
                    limit=lim.amplitude_factor_max)
        if a.name.strip() and a.name not in seen and not used:
            run.add("amplitude_unused", "warn",
                    f"Amplitude '{a.name}' is defined, but no support, load or thermal condition follows it, so it has no "
                    "effect.", f"Set amplitude: '{a.name}' on the items that should follow it, or remove it.", subject=path)
        seen.add(a.name)


# ------------------------------------------------------------------------------------------ materials
def material_yield(m: Material) -> float | None:
    """Yield strength, or the first stress of the plastic curve, or None."""
    if m.yield_strength is not None:
        return m.yield_strength
    if m.plastic_curve:
        return float(m.plastic_curve[0][0])
    return None


#: (property, plain name, quantity kind, range field, ((scale, the unit the slip came from), ...), a value of its kind with its unit)
_PLAUSIBLE = (
    ("youngs_modulus", "Young's modulus", "pressure", "youngs_modulus_range", ((1e9, "GPa"), (1e6, "MPa")), "68.9 GPa"),
    ("density", "density", "density", "density_range", ((1e3, "g/cm³"), (1e12, "t/mm³")), "2700 kg/m^3"),
    ("thermal_expansion", "thermal expansion", "expansion", "expansion_range", ((1e-6, "µm/(m·K)"),), "23.6e-6 1/K"),
    ("conductivity", "conductivity", "conductivity", "conductivity_range", ((1e3, "W/(mm·K)"),), "167 W/(m*K)"),
    ("specific_heat", "specific heat", "specific_heat", "specific_heat_range", ((1e3, "J/(g·K)"),), "896 J/(kg*K)"),
    ("yield_strength", "yield strength", "pressure", "yield_strength_range", ((1e6, "MPa"),), "276 MPa"),
    ("ultimate_strength", "ultimate strength", "pressure", "yield_strength_range", ((1e6, "MPa"),), "310 MPa"),
)


def _material_where(run: _Run, mat: Material) -> str:
    name = f"'{material_display_name(mat)}'"
    bodies = run.facts.material_bodies(mat)  # by value: an equal copy of the material is the same material
    if not bodies or len(run.facts.all_body_ids or []) <= 1:
        return name
    return f"{name} (body {', '.join(map(str, bodies))})"


def _check_materials(run: _Run) -> None:
    facts, study = run.facts, run.study
    if not study.materials and facts.materials_arg is None:
        run.add("material_missing", "fail", "The study assigns no material, so the part has no stiffness.",
                "Add a material assignment, e.g. {'bodies': {'by': 'all'}, 'material': 'aluminum_6061_t6'}.",
                subject="materials")
        return
    for e in facts.material_entries:
        if e.material is None:
            run.add("material_unknown", "fail", f"materials[{e.index}] names '{e.ref}', which is not in the material library.",
                    "Use a library name (steel, stainless_304, aluminum_6061_t6, aluminum_7075_t6, titanium_6al4v, copper, "
                    "abs, nylon_pa12) or give the full properties.", subject=f"materials[{e.index}]")
    known = facts.all_body_ids
    if known is not None and facts.materials_arg is None:
        cover: dict[int, list[int]] = {b: [] for b in known}
        for e in facts.material_entries:
            for b in (e.bodies if e.bodies is not None else known):
                if b in cover:
                    cover[b].append(e.index)
        missing = [b for b, idx in cover.items() if not idx]
        overlap = {b: idx for b, idx in cover.items() if len(idx) > 1}
        if missing:
            run.add("material_missing", "fail",
                    f"Body {', '.join(map(str, missing))} has no material, so it has no stiffness.",
                    "Assign a material to every body (by id, by name or 'all').", subject="materials")
        if overlap:
            b, idx = next(iter(overlap.items()))
            run.add("material_overlap", "fail",
                    f"{len(overlap)} bod{'y has' if len(overlap) == 1 else 'ies have'} more than one material, e.g. body {b} "
                    f"from {', '.join(f'materials[{i}]' for i in idx)}. Which one applies is ambiguous.",
                    "Assign each body exactly once: list the bodies by id for each material instead of combining 'all' "
                    "with an exception.", subject=f"materials[{idx[-1]}]")
        if not missing and not overlap:
            run.add("material_assigned", "pass", f"Every body ({len(known)}) has exactly one material.")
    elif known is not None and facts.materials_arg is not None:
        missing = [b for b in known if b not in facts.materials_arg]
        if missing:
            run.add("material_missing", "fail", f"Body {', '.join(map(str, missing))} has no material.",
                    "Pass materials for every body of the mesh.", subject="materials")
    mats = facts.materials_in_use()
    flags = study_flags(study)
    for prop, flag, why in PROPERTY_NEEDS:
        if not flags[flag]:
            continue
        for m in mats:
            if getattr(m, prop) is None:
                run.add("material_property_missing", "fail",
                        f"Material {_material_where(run, m)} has no {_PROPERTY_LABEL[prop]}, which this {run.type.value} "
                        f"study needs for {why}. Every solver refuses the study without it.",
                        f"Give the material a {_PROPERTY_LABEL[prop]} (full properties), or use a library material that "
                        "has it.", subject="materials")
    if run.type in NONLINEAR_TYPES and study.nonlinear.plasticity:
        lacking = [m for m in mats if material_yield(m) is None]
        if lacking:
            # Not a refusal: the explicit, the nonlinear and the CalculiX path all take an elastic model for such a material, and
            # give the same displacements to the last digit as with plasticity off (scratch/fix_preflight/probe_no_yield.txt).
            run.add("material_plastic_data", "warn",
                    f"Plasticity is on (the default), but {', '.join(_material_where(run, m) for m in lacking)} "
                    f"{'has' if len(lacking) == 1 else 'have'} no yield strength or plastic curve, so "
                    + ("no part of the model can yield: the run is elastic at any stress, as with plasticity off." if len(lacking) == len(mats) else
                       "that material stays elastic at any stress."),
                    "If an elastic run is meant, set nonlinear.plasticity to false. Otherwise add a yield strength or a plastic curve (true "
                    "stress against plastic strain).", subject="nonlinear.plasticity")
    if run.type in LINEAR_TYPES:
        for m in mats:
            if material_yield(m) is None:
                run.add("material_yield_missing", "info",
                        f"Material {_material_where(run, m)} has no yield strength, so stresses cannot be compared with "
                        "yield and no safety factor can be given.", "Add the yield strength from the data sheet.")
    for m in mats:
        _plausibility(run, m)
        if "generic" in m.source.lower():
            run.add("material_generic", "info",
                    f"Material {_material_where(run, m)} uses generic handbook values (E "
                    f"{format_quantity(m.youngs_modulus, 'pressure', 3)}, yield "
                    f"{format_quantity(m.yield_strength, 'pressure', 3) if m.yield_strength else 'not given'}); real "
                    "batches and suppliers differ.", "Confirm the values against the supplier's data sheet.")


def _plausibility(run: _Run, m: Material) -> None:
    lim, where = run.limits, _material_where(run, m)
    for prop, label, kind, range_name, slips, example in _PLAUSIBLE:
        v = getattr(m, prop)
        if v is None:
            continue
        lo, hi = getattr(lim, range_name)
        if lo <= v <= hi:
            continue
        guess = ""
        for scale, unit in slips:
            if lo <= v * scale <= hi:
                guess = f" It looks like a value in {unit} written without its unit: as {unit} it is {format_quantity(v * scale, kind, 3)}."
                break
        run.add("material_plausible", "warn",
                f"Material {where} has {label} {format_quantity(v, kind, 4)}, outside the range for an engineering solid "
                f"({format_quantity(lo, kind, 2)} to {format_quantity(hi, kind, 2)}). Bare numbers are read as SI.{guess}",
                f"Check the value and write it with its unit, e.g. '{example}'.", subject="materials", value=v,
                limit=hi if v > hi else lo)
    speed, (lo, hi) = math.sqrt(m.youngs_modulus / m.density), lim.wave_speed_range
    inside = all(getattr(lim, r)[0] <= getattr(m, a) <= getattr(lim, r)[1] for a, r in (("youngs_modulus", "youngs_modulus_range"), ("density", "density_range")))
    if inside and not lo <= speed <= hi:  # else the range check above names the value that is wrong
        guess = math.sqrt(m.youngs_modulus / (1e3 * m.density))
        run.add("material_plausible", "warn",
                f"Material {where} has a density of {format_quantity(m.density, 'density')} and Young's modulus {format_quantity(m.youngs_modulus, 'pressure', 3)}. "
                f"Sound would travel through it at sqrt(E/density) = {speed:.3g} m/s; real solids lie between {lo:g} and {hi:g} m/s, so the two do "
                "not belong together." + (f" As {m.density:g} g/cm³ the density is {1e3 * m.density:g} kg/m³, which gives {guess:.0f} m/s." if speed > hi and lo <= guess <= hi else "")
                + " Frequencies, self-weight and impact forces all follow the density.",
                "Write the density with its unit, e.g. '7.85 g/cm^3', and check Young's modulus.", subject="materials", value=speed,
                limit=float(hi if speed > hi else lo))
    nu = m.poisson_ratio
    lo, hi = lim.poisson_range
    if not lo <= nu <= hi:
        why = ("it is nearly incompressible: standard TET10 elements can lock and come out too stiff" if nu > hi
               else "a negative Poisson's ratio (auxetic) is rare for an engineering solid")
        run.add("material_plausible", "warn", f"Material {where} has Poisson's ratio {nu:g}; {why}.",
                "Check the value; rubber-like materials need a hyperelastic, mixed formulation.",
                subject="materials", value=nu, limit=hi if nu > hi else lo)
    y = material_yield(m)
    if y is not None:
        ratio = y / m.youngs_modulus
        rlo, rhi = lim.yield_to_modulus_range
        if not rlo <= ratio <= rhi:
            run.add("material_plausible", "warn",
                    f"Material {where} has yield / E = {ratio:.2g}; real solids lie between {rlo:g} and {rhi:g}, so one of "
                    "the two values probably has the wrong unit.", "Check the yield strength and Young's modulus units.",
                    subject="materials", value=ratio, limit=rhi if ratio > rhi else rlo)
    if m.yield_strength is not None and m.ultimate_strength is not None and m.ultimate_strength < m.yield_strength:
        run.add("material_plausible", "warn",
                f"Material {where} has an ultimate strength ({format_quantity(m.ultimate_strength, 'pressure', 3)}) below its "
                f"yield strength ({format_quantity(m.yield_strength, 'pressure', 3)}).", "Check both values.",
                subject="materials")
    if m.plastic_curve:
        stresses = [float(point[0]) for point in m.plastic_curve]
        drop = next((k for k in range(1, len(stresses)) if stresses[k] < stresses[k - 1]), None)
        if drop is not None:
            run.add("material_plausible", "warn",
                    f"Material {where}: the plastic curve falls from {format_quantity(stresses[drop - 1], 'pressure', 3)} to "
                    f"{format_quantity(stresses[drop], 'pressure', 3)} at a plastic strain of {float(m.plastic_curve[drop][1]):g}. "
                    "A material that softens has no unique answer: the strain gathers in one row of elements, the result "
                    "depends on the mesh and the solve may not converge.",
                    "Give true stress against plastic strain, which keeps rising up to failure; engineering stress falls "
                    "after necking and must be converted first.", subject="materials")
        end = float(m.plastic_curve[-1][1])
        if end > lim.plastic_strain_max:
            run.add("material_plausible", "warn",
                    f"Material {where}: the plastic curve runs to a plastic strain of {end:g}, which is {100 * end:g} %. Metals break "
                    f"below about 150 %, so a strain given in percent is likely; as percent it is {end / 100:g}. The hardening would then be 100 "
                    "times too weak, and past yield the part would stretch many times too far.",
                    "Write the plastic strain as a fraction: 0.2 for 20 %.", subject="materials", value=end, limit=lim.plastic_strain_max)
    if m.plastic_curve and m.yield_strength is not None:
        first = float(m.plastic_curve[0][0])
        if abs(first - m.yield_strength) > 0.01 * m.yield_strength:
            run.add("material_plausible", "warn",
                    f"Material {where}: the plastic curve starts at {format_quantity(first, 'pressure', 3)} but the yield "
                    f"strength is {format_quantity(m.yield_strength, 'pressure', 3)}.",
                    "Make the first point of the plastic curve (stress at zero plastic strain) equal the yield strength.",
                    subject="materials")


# ----------------------------------------------------------------------------------- rigid-body modes
@dataclass(eq=False)
class RigidModes:
    """The rigid-body motions a set of constraint rows leaves free.

    Mode vectors are ``[t; w]`` in scaled coordinates: displacement ``u(x) = t + w x (x - center) / scale``.
    """

    free: np.ndarray  # (6, n_free) orthonormal basis of the free motions
    singular: np.ndarray  # relative singular values of the constraint rows, ascending
    center: np.ndarray
    scale: float

    @property
    def n_free(self) -> int:
        return int(self.free.shape[1])

    def describe(self) -> str:
        """The free motions in words, e.g. ``"slide along Y and Z and spin about X"``."""
        return describe_motions(self.free, self.center, self.scale)


def rigid_body_modes(groups, *, center=None, scale=None, free_tol: float = 1e-6) -> RigidModes:
    """Count the rigid-body motions left free by constraint rows ``a . u(x) = 0``.

    ``groups`` is a list of ``(points (k, 3), directions (k, 3) or (3,))``; every group (one support's rows
    along one direction) gets the same total weight, so a support's say does not grow with its node count.
    A rigid motion ``u = t + w x x`` is free when the stacked rows barely resist it: its singular value is
    below ``free_tol`` times the largest. Coordinates are centred on the constraint points and scaled by
    their extent, so the singular values compare lever arms with the size of the supported region.
    """
    groups = [(np.atleast_2d(np.asarray(p, dtype=np.float64)), np.asarray(d, dtype=np.float64)) for p, d in groups]
    groups = [(p, d) for p, d in groups if len(p)]
    if not groups:
        c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
        return RigidModes(np.eye(6), np.zeros(6), c, 1.0 if scale is None else float(scale))
    allp = np.vstack([p for p, _ in groups])
    c = allp.mean(axis=0) if center is None else np.asarray(center, dtype=np.float64)
    L = float(np.linalg.norm(np.ptp(allp, axis=0))) if scale is None else float(scale)
    L = L if L > 0 else 1.0
    M = np.zeros((6, 6))
    for p, d in groups:
        d = np.broadcast_to(d, p.shape)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        rows = np.hstack([d, np.cross((p - c) / L, d)]) / math.sqrt(len(p))
        M += rows.T @ rows
    lam, vec = np.linalg.eigh(M)
    s = np.sqrt(np.clip(lam, 0.0, None))
    smax = float(s.max())
    rel = s / smax if smax > 0 else np.zeros(6)
    return RigidModes(vec[:, rel < free_tol], rel, c, L)


def _subspace_axes(basis: np.ndarray, tol: float = 1e-6) -> list[np.ndarray]:
    """An orthonormal basis of span(basis), using global axes where the span contains them."""
    if basis.size == 0:
        return []
    u, s, _ = np.linalg.svd(basis, full_matrices=False)
    q = u[:, s > tol * max(1.0, float(s.max()))]
    proj = q @ q.T
    axes = [np.eye(3)[k] for k in range(3) if np.linalg.norm(proj @ np.eye(3)[k]) > 1 - tol]
    if len(axes) >= q.shape[1]:
        return axes[: q.shape[1]]
    out = list(axes)
    for i in range(q.shape[1]):
        v = q[:, i] - sum(a * (a @ q[:, i]) for a in out) if out else q[:, i]
        if np.linalg.norm(v) > tol:
            out.append(v / np.linalg.norm(v))
        if len(out) == q.shape[1]:
            break
    return out


def _axis_word(d: np.ndarray) -> str:
    """An axis whose sign does not matter: "X", or a direction with its first non-zero component positive."""
    label = axis_label(d, tol=1e-6)
    if label:
        return label[1:]
    d = np.asarray(d, dtype=np.float64)
    first = d[np.flatnonzero(np.abs(d) > 1e-9)[0]]
    return format_direction(d if first > 0 else -d)


def describe_motions(free: np.ndarray, center: np.ndarray, scale: float) -> str:
    """Rigid motions (columns ``[t; w]`` in scaled coordinates, see ``RigidModes``) in words."""
    k = free.shape[1]
    if k == 0:
        return "not move at all"
    if k >= 6:
        return "move in any direction and rotate about any axis (nothing holds it)"
    T, W = free[:3], free[3:]
    _, sw, vtw = np.linalg.svd(W)
    rank_w = int((sw > 1e-8).sum())
    null_w = vtw[rank_w:].T  # combinations with no rotation: pure translations
    trans = _subspace_axes(T @ null_w) if null_w.size else []
    tq = np.column_stack(trans) if trans else np.zeros((3, 0))
    phrases = []
    if len(trans) == 3:
        phrases.append("move in any direction")
    elif len(trans) == 2:
        if all(axis_label(t, 1e-6) for t in trans):
            phrases.append(f"slide along {_axis_word(trans[0])} and {_axis_word(trans[1])}")
        else:
            phrases.append(f"slide in the plane normal to {_axis_word(np.cross(trans[0], trans[1]))}")
    elif len(trans) == 1:
        phrases.append(f"slide along {_axis_word(trans[0])}")

    def spin(e: np.ndarray) -> np.ndarray:
        """Translation part of the free motion whose rotation is ``e``, less any free translation."""
        y = np.linalg.lstsq(W, e, rcond=None)[0]
        t = T @ y
        return t - tq @ (tq.T @ t)

    rot_axes = _subspace_axes(W)
    if len(rot_axes) == 3:
        if len(trans) == 3:
            phrases.append("rotate about any axis")
        else:
            # every free rotation is about one point p: t_k = e_k x (c - p) / L
            A = np.vstack([np.cross(np.eye(3)[k], np.eye(3)) * -1.0 for k in range(3)])
            rhs = np.concatenate([scale * spin(np.eye(3)[k]) for k in range(3)])
            d = np.linalg.lstsq(A.reshape(9, 3), rhs, rcond=None)[0]
            phrases.append(f"rotate about any axis through {format_point(center - d, 3)}")
    elif rot_axes:
        spins = []
        for e in rot_axes:
            free_perp = sum(float(np.linalg.norm(a - e * (e @ a))) > 0.5 for a in trans)
            where = "" if free_perp >= 2 else f" (axis through {format_point(center + scale * np.cross(e, spin(e)), 3)})"
            spins.append(f"{_axis_word(e)}{where}")
        phrases.append("spin about " + " and about ".join(spins))
    return " and ".join(phrases)


def _support_rows(run: _Run, index: int) -> tuple[list[tuple[np.ndarray, np.ndarray, int | None]], bool]:
    """Constraint rows of one support as (points, directions, body), and whether its faces were known enough."""
    out, ok, sup = [], True, run.study.supports[index]
    if isinstance(sup, EdgeDisplacement):
        if index not in run.edges:
            return [], run.facts.mesh is not None  # without a mesh nobody knows where the edge runs
        points, body = run.facts.mesh.nodes[run.edges[index]], run.facts.face(run.ids(sup.edges.faces_a)[0]).body
        return [(points, np.eye(3)[k], body) for k, v in enumerate((sup.ux, sup.uy, sup.uz)) if v is not None], True
    for fid in run.ids(sup.faces):
        ff = run.facts.face(fid)
        if ff.points is None:
            ok = False
            continue
        if isinstance(sup, Fixed):
            out += [(ff.points, np.eye(3)[k], ff.body) for k in range(3)]
        elif isinstance(sup, Displacement):
            out += [(ff.points, np.eye(3)[k], ff.body) for k, v in enumerate((sup.ux, sup.uy, sup.uz)) if v is not None]
        elif ff.point_normals is None:
            ok = False
        else:
            out.append((ff.points, ff.point_normals, ff.body))
    return out, ok


def body_groups(run: _Run) -> tuple[list[list[int]], str]:
    """Bodies that move together: shared mesh nodes, touching boxes (geometry only) and bonded contacts."""
    facts = run.facts
    ids = facts.all_body_ids or []
    parent = {b: b for b in ids}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    def union(a, b):
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    how = ""
    if facts.mesh is not None and len(ids) > 1:
        # Each node remembers one of the bodies that use it; an element whose body is another one links the two. That
        # finds every link without a sort (sorting the ten million node-body pairs of a million elements took 9 s).
        m = facts.mesh
        owner = np.zeros(m.n_nodes, dtype=m.tet_body.dtype)
        for k in range(m.tets.shape[1]):
            owner[m.tets[:, k]] = m.tet_body
        for k in range(m.tets.shape[1]):
            other = owner[m.tets[:, k]]
            differ = np.flatnonzero(other != m.tet_body)
            if len(differ):
                for a, b in np.unique(np.column_stack([m.tet_body[differ], other[differ]]), axis=0).tolist():
                    union(a, b)
        how = "shared mesh nodes"
    elif facts.geometry is not None and len(ids) > 1 and run.study.mesh.conformal_interfaces:
        tol = 1e-6 * (facts.size or 1.0)
        bodies = facts.bodies
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                A, B = bodies[a], bodies[b]
                if np.all(A.lo <= B.hi + tol) and np.all(B.lo <= A.hi + tol):
                    union(a, b)
        how = "touching bounding boxes (assumed to share nodes)"
    for c in run.study.contacts:
        if c.kind == "bonded":
            ba = {facts.face(f).body for f in run.ids(c.faces_a)} - {None}
            bb = {facts.face(f).body for f in run.ids(c.faces_b)} - {None}
            for a in ba:
                for b in bb:
                    union(a, b)
    groups: dict[int, list[int]] = {}
    for b in ids:
        groups.setdefault(find(b), []).append(b)
    return sorted(groups.values()), how


def _who(group: list[int], n_bodies: int) -> str:
    if n_bodies <= 1:
        return "the part"
    return f"body {group[0]}" if len(group) == 1 else "bodies " + ", ".join(map(str, group))


def _join_hint(run: _Run, group: list[int], status: str) -> str:
    """For a free body that touches another: the ways to let that body hold it, each one run on the engines.

    In a linear study bodies are joined by shared nodes alone; a contact, bonded or sliding, runs in a nonlinear study, on CalculiX.
    """
    facts, t = run.facts, run.type
    bodies, tol = facts.bodies, 1e-6 * (facts.size or 1.0)
    if status == "warn" or t == _S.DYNAMIC:
        return ""  # held through a sliding contact already; or an event, where bodies may fly free
    boxed = [b for b in facts.all_body_ids if b in bodies and bodies[b].lo is not None]
    near = [b for b in boxed if b not in group and any(
        np.all(bodies[a].lo <= bodies[b].hi + tol) and np.all(bodies[b].lo <= bodies[a].hi + tol) for a in group if a in boxed)]
    if not near:
        return ""
    who, other = _who(group, len(facts.all_body_ids)), _who(near, len(facts.all_body_ids))
    start = f" {who[0].upper()}{who[1:]} touch{'es' if len(group) == 1 else ''} {other}: if {'that body holds it' if len(group) == 1 else 'they hold each other'}, "
    conformal = "mesh them with mesh.conformal_interfaces true, so that they share their nodes and are one piece"
    if t in NONLINEAR_TYPES:
        return (f"{start}join them with a bonded contact or {conformal}; or, for bodies that slide on each other, give a frictionless "
                "or frictional contact. A contact runs on CalculiX.")
    static = (", or use a nonlinear_static study with a contact between them (bonded to join them, frictionless or frictional if "
              "they slide; it runs on CalculiX)") if t == _S.STATIC else ""
    return f"{start}{conformal}{static}. A contact does not join them in a {t.value} study."


def _held_loosely(rows: list[tuple[np.ndarray, np.ndarray]]) -> bool:
    """Whether the supports resist every motion a little. The solvers count a motion as free below 1e-8 of the stiffest one, this
    check already below ``rigid_free_tol``; in between a run past the check works. Every other free motion they refuse themselves."""
    return rigid_body_modes(rows, free_tol=1e-9).n_free == 0


def _check_rigid_body(run: _Run) -> None:
    study, t, facts, lim = run.study, run.type, run.facts, run.limits
    if t not in STRUCTURAL_TYPES:
        return
    for i, s in enumerate(study.supports):
        if isinstance(s, Displacement) and s.ux is None and s.uy is None and s.uz is None:
            run.add("support_empty", "fail",
                    f"supports[{i}] (displacement) prescribes no component, so it holds nothing; both solvers refuse a "
                    "support that does nothing.",
                    "Give ux, uy or uz (0 holds that direction), or remove the support.", subject=f"supports[{i}]")
        if isinstance(s, Frictionless):
            curved = [f for f in run.ids(s.faces) if facts.face(f).planar is False]
            if curved:
                run.add("frictionless_not_planar", "fail",
                        f"supports[{i}] (frictionless) is on {faces_text(curved, facts)}, which is not planar. A frictionless "
                        "support needs one normal direction; the in-house solver rejects a curved face.",
                        "Use it on planar faces only; for a pin in a hole, use a displacement support or split the face.",
                        subject=f"supports[{i}]", faces=curved, final=run.engine in ("linear", "nonlinear", "explicit"))
    if not facts.has_model or not facts.all_body_ids:
        return
    groups, how = run.groups
    n_bodies = len(facts.all_body_ids)
    rows: dict[int, list] = {b: [] for b in facts.all_body_ids}
    uncertain = False
    for i in range(len(study.supports)):
        r, ok = _support_rows(run, i)
        uncertain |= not ok
        for p, d, body in r:
            if body in rows:
                rows[body].append((p, d))
    if uncertain:
        run.add("rigid_body_uncertain", "warn",
                "Some supports are on edges or curved faces whose shape is not known without a mesh, so the rigid-body count may "
                "be wrong.", "Run preflight with the mesh.")
    sliding = {facts.face(f).body for c in study.contacts if c.kind != "bonded"
               for sel in (c.faces_a, c.faces_b) for f in run.ids(sel)}
    n_ok = 0
    for group in groups:
        modes = rigid_body_modes([r for b in group for r in rows[b]], free_tol=lim.rigid_free_tol)
        who = _who(group, n_bodies)
        if modes.n_free:
            if t in FREE_BODY_OK:
                status, why = "info", (" A free body's first modes are rigid-body modes at about 0 Hz." if t == _S.MODAL
                                       else " It can move freely during the event.")
            elif t in NONLINEAR_TYPES and set(group) & sliding:
                status, why = "warn", (" It is held only through sliding contact, which carries no load until the "
                                       "surfaces touch; the first increments may not converge.")
            else:
                status, why = "fail", (" A static solve needs every rigid-body motion stopped; otherwise the stiffness "
                                       "matrix is singular and the solve fails or returns meaningless displacements.")
            run.add("rigid_body_free", status,
                    f"Supports leave {modes.n_free} of 6 rigid-body motions free: {who} can still {modes.describe()}.{why}"
                    + (f" Bodies were grouped by {how}." if how and n_bodies > 1 else ""),
                    "Add supports that stop these motions: fix a face, or add frictionless supports on faces facing the "
                    "free directions. A part with self-balanced loads needs only three frictionless faces at right angles "
                    "(or symmetry planes)." + _join_hint(run, group, status), value=float(modes.n_free), limit=0.0,
                    final=status == "fail" and not uncertain and run.scheme != "explicit" and not _held_loosely([r for b in group for r in rows[b]]),
                    faces=sorted({f for s in study.supports for f in _support_faces(run, s) if facts.face(f).body in group}))
        else:
            n_ok += 1
    if groups and n_ok == len(groups):
        run.add("rigid_body_free", "pass",
                f"Supports stop all six rigid-body motions{' of every body group' if len(groups) > 1 else ''}.",
                value=0.0, limit=0.0)


# ------------------------------------------------------------------------------------------- conflicts
def _face_constraint_dirs(run: _Run) -> dict[int, list[tuple[int, np.ndarray]]]:
    """For each supported face: (support index, constrained unit direction) pairs."""
    out: dict[int, list] = {}
    for i, s in enumerate(run.study.supports):
        for fid in _support_faces(run, s):
            if isinstance(s, Fixed):
                dirs = list(np.eye(3))
            elif isinstance(s, Displacement):
                dirs = [np.eye(3)[k] for k, v in enumerate((s.ux, s.uy, s.uz)) if v is not None]
            else:
                n = run.facts.face(fid).normal
                dirs = [n] if n is not None else []
            out.setdefault(fid, []).extend((i, d) for d in dirs)
    return out


def _absorbed_fraction(dirs: list[np.ndarray], vec: np.ndarray) -> float:
    """Fraction of ``vec`` along the span of ``dirs`` (0 = all of it loads the part, 1 = all into the support)."""
    if not dirs:
        return 0.0
    q, _ = np.linalg.qr(np.column_stack(dirs))
    n = float(np.linalg.norm(vec))
    return min(1.0, float(np.linalg.norm(q.T @ vec) / n)) if n > 0 else 0.0


def _check_conflicts(run: _Run) -> None:
    study, facts = run.study, run.facts
    cons = _face_constraint_dirs(run)
    fully_absorbed, mechanical = 0, 0
    for i, ld in enumerate(study.loads):
        if not isinstance(ld, (ForceLoad, PressureLoad, MomentLoad)):
            continue
        mechanical += 1
        ids = run.ids(ld.faces)
        areas = [facts.face(f).area for f in ids]
        if not ids or any(a is None for a in areas) or sum(areas) <= 0:
            continue
        total = sum(areas)
        absorbed, hit = 0.0, []
        for fid, a in zip(ids, areas, strict=True):
            if fid not in cons:
                continue
            dirs = [d for _, d in cons[fid]]
            if isinstance(ld, ForceLoad):
                frac = _absorbed_fraction(dirs, np.asarray(ld.vector, dtype=np.float64))
            elif isinstance(ld, MomentLoad):  # its traction points every way over the face: only a face held in all three takes it whole
                frac = 1.0 if np.linalg.matrix_rank(np.array(dirs), tol=1e-6) == 3 else 0.0
            else:
                n = facts.face(fid).normal
                frac = _absorbed_fraction(dirs, n) if n is not None else (1.0 if len(dirs) >= 3 else 0.0)
            if frac > 1e-9:
                absorbed += frac * a / total
                hit.append((fid, sorted({j for j, _ in cons[fid]})))
        if hit:
            sups = sorted({j for _, js in hit for j in js})
            sup_text = ", ".join(f"supports[{j}] ({study.supports[j].kind})" for j in sups)
            run.add("load_on_support", "warn",
                    f"loads[{i}] ({ld.kind}) acts on {faces_text([f for f, _ in hit], facts)}, which {sup_text} also "
                    f"hold{'s' if len(sups) == 1 else ''} in the load's direction: about {100 * absorbed:.0f}% of the load "
                    "goes straight into the support and does not load the part.",
                    "Move the load to the face it really acts on, or free that direction in the support.",
                    subject=f"loads[{i}]", faces=[f for f, _ in hit], value=absorbed, limit=0.0)
            if absorbed > 1 - 1e-6:
                fully_absorbed += 1
    others = [x for x in study.loads if isinstance(x, (Gravity, TemperatureChange, *TEMPERATURE_FIELD_LOADS))] + _moving_supports(study) + _start_motions(study)
    if run.type in NEEDS_LOAD and mechanical and fully_absorbed == mechanical and not others:
        run.add("loads_effective", "fail",
                "Every load lands on a face that a support holds in the load's direction, so nothing loads the part and "
                "every result would be zero.", "Apply the loads to faces that are free to move in the load's direction.")
    _support_value_conflicts(run)
    _thermal_conflicts(run)
    for i, c in enumerate(study.contacts):
        a, b = run.ids(c.faces_a), run.ids(c.faces_b)
        both = sorted(set(a) & set(b))
        if both:
            run.add("contact_overlap", "fail", f"contacts[{i}] has {faces_text(both, facts)} on both sides of the contact.",
                    "Put each face on one side only.", subject=f"contacts[{i}]", faces=both, final=_contact_refused(run, c, a, b))
        ba = {facts.face(f).body for f in a} - {None}
        bb = {facts.face(f).body for f in b} - {None}
        if ba and ba == bb and len(ba) == 1:
            run.add("contact_same_body", "fail",
                    f"contacts[{i}] ({c.kind}) joins faces of the same body ({next(iter(ba))}). Contact is defined between "
                    "different bodies; within one body the faces are already joined by the material.",
                    "Pick the faces of the other body for one side, or remove the contact.", subject=f"contacts[{i}]",
                    faces=sorted(set(a) | set(b)), final=_contact_refused(run, c, a, b))
        heat = _optional("fea.fem.thermal_contact") if run.type is _S.THERMAL and study.solver.backend != "ccx" else None
        if heat is not None:  # the in-house thermal solver passes heat across a contact between separate meshes
            _heat_contact(run, heat, i, c, a, b, "backend_support")
        elif run.type in NO_CONTACT_TYPES:
            _contact_in_a_linear_study(run, i, c, a, b)
        if c.kind == "frictional" and c.friction == 0.0:
            run.add("contact_kind_fit", "warn",
                    f"contacts[{i}] is frictional with a friction coefficient of 0 (the default), which is frictionless.",
                    "Set the friction coefficient (e.g. 0.15 to 0.3 for dry steel), or use kind 'frictionless'.",
                    subject=f"contacts[{i}]")
        if c.kind != "frictional" and c.friction != 0.0:
            run.add("contact_kind_fit", "warn",
                    f"contacts[{i}] is {c.kind} and gives a friction coefficient of {c.friction:g}. Only a frictional contact "
                    "uses it, so it has no effect.", "Set the kind to 'frictional', or remove the friction coefficient.",
                    subject=f"contacts[{i}].friction")
        else:
            _friction_range(run, f"contacts[{i}]", c.friction)
    if run.type is _S.THERMAL and study.solver.backend != "ccx" and _optional("fea.fem.thermal_contact") is not None:
        _contacts_on_the_same_faces(run)
    _thermal_separate_parts(run)
    for i, wall in enumerate(study.rigid_walls):
        _friction_range(run, f"rigid_walls[{i}]", wall.friction)
    if study.general_contact is not None:
        _friction_range(run, "general_contact", study.general_contact.friction)


def _contact_in_a_linear_study(run: _Run, i: int, c: Any, a: list[int], b: list[int]) -> None:
    """A contact that no engine takes in this study, with the ways out. Each case and each way was run on both engines.

    In-house, bodies are joined by shared nodes alone: a bonded contact on such faces needs nothing, one between separate
    meshes is refused, and so is every sliding contact. CalculiX takes a contact in its nonlinear steps only. A thermal
    study comes here only when it is sent to CalculiX, and has its own words (``_thermal_contact_on_ccx``).
    """
    if run.type is _S.THERMAL:  # reached on 'ccx' only: in-house, heat crosses a contact (``_heat_contact``)
        _thermal_contact_on_ccx(run, i, c, a, b)
        return
    study, t, mesh, path = run.study, run.type.value, run.facts.mesh, f"contacts[{i}]"
    on_ccx = study.solver.backend == "ccx"
    shared: bool | None = None if study.mesh.conformal_interfaces else False
    if mesh is not None:
        na, nb = mesh.face_nodes(a), mesh.face_nodes(b)
        shared = int(np.intersect1d(na, nb, assume_unique=True).size) == int(min(na.size, nb.size))
    one_piece = "mesh the bodies with mesh.conformal_interfaces true, so that they share their nodes there and are one piece"
    only = "the in-house solver joins bodies through shared nodes only, and CalculiX takes a contact only in its nonlinear steps"
    if c.kind != "bonded":
        why = (f"{path} is {c.kind} contact in a linear {t} study. Sliding or separating contact is nonlinear, and no engine "
               f"here takes it in a {t} study: {only}.")
        hint = (("Use a nonlinear_static study with this contact; it runs on CalculiX. Or, if" if t == "static" else "If")
                + f" the bodies are joined there, {one_piece}, and remove the contact.")
    elif shared is False:
        why = (f"{path} is a bonded contact between faces that do not share their nodes, and no engine here ties separate "
               f"meshes in a linear {t} study: {only}.")
        hint = (f"{one_piece[0].upper()}{one_piece[1:]}" + (", and remove the contact" if on_ccx else "") + "."
                + (" Or use a nonlinear_static study with this contact: CalculiX ties the faces there." if t == "static" else ""))
    elif on_ccx:
        why = (f"{path} is a bonded contact and solver.backend is 'ccx'. CalculiX takes a contact only in its nonlinear steps, so "
               f"it refuses this {t} study.")
        hint = ("Remove the contact: bodies that share their nodes are joined already. Or set solver.backend to 'auto': the "
                "in-house solver takes a bonded contact on shared nodes as it is.")
    else:
        return
    # With the runner's own sentence about this contact in the message, the study command says the cause once.
    cells, order = run.backends or ({}, [])
    cell = cells.get(order[0]) if order else None
    if cell is not None and cell.status != "yes" and f"contact {i} " in cell.reason:
        why += f" The solver says: {cell.reason}."
    run.add("backend_support", "fail", why, hint, subject=path, faces=sorted(set(a) | set(b)))


def _thermal_contact_on_ccx(run: _Run, i: int, c: Any, a: list[int], b: list[int]) -> None:
    """A contact in a thermal study that is sent to CalculiX, which takes none in a thermal step.

    The in-house solver passes heat across a contact, so the other backend is the way out. That solver is asked about
    this contact first (``contact_refusal``, with the mesh when there is one), so that the hint does not send the study
    to an engine that refuses it too. A contact that gives a conductance has its finding already when CalculiX names the
    conductance (``_check_backend``, subject ``contacts[i].conductance``), and one contact gets one finding. It gets
    this one as well when CalculiX is not there to name it, or when the in-house solver refuses the contact too: the
    other finding cannot say that.
    """
    cells, _ = run.backends or ({}, [])
    problem = run.heat_contacts[i][0] if run.heat_contacts else None
    named = c.conductance is not None and "ccx" in cells and cells["ccx"].code == "ccx_input_not_supported"
    if named and problem is None:  # CalculiX names the conductance, and the way out it gives (the in-house solver) is open
        return
    why = (f"contacts[{i}] is a {c.kind} contact and solver.backend is 'ccx'. CalculiX takes a contact only in its nonlinear steps, so "
           "it refuses this thermal study.")
    if problem is None:
        hint = ("Set solver.backend to 'auto' or 'inhouse': the in-house solver passes heat across this contact, "
                + ("with the conductance it gives." if c.conductance is not None else
                   "as perfect thermal contact where the two sides have their own nodes, and as one piece where they share them."))
    else:
        _, what, way = problem
        why += f" The in-house solver passes heat across a contact, but not across this one as it is: it {what}."
        hint = f"{_sentence(way)} Then set solver.backend to 'auto' or 'inhouse'."
    cells, order = run.backends or ({}, [])
    cell = cells.get(order[0]) if order else None
    if cell is not None and cell.status != "yes" and f"contact {i} " in cell.reason:  # the study command then says the cause once
        why += f" The solver says: {cell.reason}."
    run.add("backend_support", "fail", why, hint, subject=f"contacts[{i}]", faces=sorted(set(a) | set(b)))


def _contact_refused(run: _Run, contact: Any, a: list[int], b: list[int]) -> bool:
    """Whether the engine of this run refuses a contact of one body with itself, or with the same face on both sides. In-house a bond
    needs shared nodes and is then no work at all; only the explicit engine has sliding contact, between faces that share no nodes."""
    if contact.kind == "bonded":
        same = set(a) <= set(b) or set(b) <= set(a)
        return run.engine == "ccx" or (run.engine in ("linear", "nonlinear", "explicit") and not same)
    return run.engine != "explicit" or bool(set(a) & set(b))


def _friction_range(run: _Run, path: str, friction: float) -> None:
    most = run.limits.friction_max
    if friction > most:
        run.add("contact_friction", "warn",
                f"{path} has a friction coefficient of {friction:g}, above {most:g}. Dry metals lie between about 0.1 and 0.8 and rubber "
                "reaches about 1 to 1.5" + (f"; as a percentage it would be {friction / 100:g}." if friction <= 100.0 else "."),
                "Check the value: it is a ratio, not a percentage.", subject=f"{path}.friction", value=float(friction), limit=most)


# --------------------------------------------------------------------------------------------- events
def _check_events(run: _Run) -> None:
    """Start velocities and rigid walls: values that send the part the wrong way, or nowhere near the wall."""
    study, facts, lim, q = run.study, run.facts, run.limits, format_quantity
    if run.type not in (_S.DYNAMIC, _S.QUASI_STATIC) or not (study.initial_velocity or study.rigid_walls):
        return
    speeds = [math.sqrt(m.youngs_modulus / m.density) for m in facts.materials_in_use()]
    sound = min(speeds) if speeds else None

    def fast(path: str, speed: float, what: str) -> None:
        if sound and speed > lim.start_speed_ratio_max * sound:
            run.add("start_speed", "warn",
                    f"{what} {q(speed, 'velocity')}, {speed / sound:.2g} times the speed of a stress wave in the material ({sound:.0f} m/s). An impact at "
                    "that speed strains the part by about that ratio at once. A bare number is m/s (and rad/s for a rotation).",
                    "Check the value and write it with its unit, e.g. '5 m/s' or '3000 rpm'.", subject=path, value=float(speed / sound),
                    limit=lim.start_speed_ratio_max)

    seen: dict[int, int] = {}
    fastest: dict[int, np.ndarray] = {}  # velocity of the body's centre, m/s
    twice = False
    for i, item in enumerate(study.initial_velocity):
        path, ids = f"initial_velocity[{i}]", facts.body_ids(item.bodies) or []
        spin = np.asarray(item.angular_velocity or (0.0, 0.0, 0.0), dtype=np.float64)
        if not any(item.velocity) and not spin.any():
            run.add("zero_load", "warn", f"{path} is zero, so the bodies start at rest as they would without it.", "Set the velocity or remove it.",
                    subject=path)
        again = sorted(b for b in ids if b in seen)
        if again:
            twice = True
            run.add("start_velocity_conflict", "fail",
                    f"{path} and initial_velocity[{seen[again[0]]}] both set how body {', '.join(map(str, again))} starts. A body has one start velocity.",
                    "Name every body in one entry only; one entry can hold a velocity and a rotation.", subject=path)
        known = [facts.bodies[b] for b in ids if b in facts.bodies and facts.bodies[b].lo is not None and facts.bodies[b].centroid is not None]
        weight = [b.volume or 0.0 for b in known]
        about = item.about if item.about is not None else (np.average([b.centroid for b in known], axis=0, weights=weight if sum(weight) > 0 else None) if known else None)
        top = float(np.linalg.norm(item.velocity))
        for b in known:
            corners = np.array(np.meshgrid(*zip(b.lo, b.hi, strict=True))).reshape(3, -1).T
            top = max(top, float(np.linalg.norm(np.asarray(item.velocity) + np.cross(spin, corners - about), axis=1).max()))
            fastest[b.id] = np.asarray(item.velocity) + np.cross(spin, b.centroid - about)
        fast(path, top, f"{path} starts the part at" if not spin.any() else f"{path} starts the outermost point of the part at")
        seen.update(dict.fromkeys(ids, i))
    if study.initial_velocity and not twice and facts.mesh is not None and len(facts.all_body_ids or []) > 1:
        loads, table = _optional("fea.fem.loads"), {b: m for b, m in facts.material_by_body.items() if m is not None}
        if loads is not None and set(facts.all_body_ids) <= set(table):
            try:
                loads.initial_velocity_field(facts.mesh, study, table)
            except FeaError as exc:
                run.add("start_velocity_conflict", "fail", f"The start velocities do not fit together: {exc.message}.",
                        _sentence(exc.hint or "give joined bodies the same motion"), subject="initial_velocity")
    choice = study.solver.extra.get("explicit_contact_initial_penetration")  # the explicit engine's own option
    accepted = choice in ("offset", "allow")
    for i, wall in enumerate(study.rigid_walls):
        path, normal = f"rigid_walls[{i}]", np.asarray(wall.normal, dtype=np.float64)
        normal = normal / np.linalg.norm(normal)
        fast(path, float(np.linalg.norm(wall.velocity)), f"{path} moves at")
        size = facts.size
        if not size or not facts.bodies:
            continue
        for group in run.groups[0]:
            points = [(facts.bodies[b].points - np.asarray(wall.point)) @ normal for b in group if b in facts.bodies and facts.bodies[b].points is not None]
            if not points:
                continue
            gap, far = min(float(x.min()) for x in points), max(float(x.max()) for x in points)
            who = _who(group, len(facts.all_body_ids or []))
            if gap < -1e-6 * size and accepted:
                # "allow" throws the part away: 0.18 m in 50 us for a bar that starts 5 mm inside (scratch/fix_preflight/probe_wall_overlap.txt)
                run.add("rigid_wall_side", "info" if choice == "offset" else "warn",
                        f"{who[0].upper()}{who[1:]} starts {q(-gap, 'length', 3)} behind {path}. The study accepts that "
                        f"(solver.extra.explicit_contact_initial_penetration = '{choice}'): "
                        + ("contact counts from this start, without a force." if choice == "offset" else
                           "the contact force of the whole overlap acts from the first step and can throw the part away."),
                        "" if choice == "offset" else "Use 'offset' to start from this state without a force, or move the wall back.",
                        subject=f"{path}.point", value=float(gap), limit=0.0)
            elif gap < -1e-6 * size:
                behind = far <= 0.0
                run.add("rigid_wall_side", "fail",
                        (f"{who[0].upper()}{who[1:]} lies entirely behind {path}: its normal {format_direction(wall.normal)} points away from it." if behind else
                         f"{path} cuts through {who}: part of it starts {q(-gap, 'length', 3)} behind the wall.")
                        + " The wall would push from the wrong side or throw the part away in the first step; the solver refuses such a start.",
                        "Turn the normal round so it points to the side the part is on." if behind else
                        f"Move the wall back by {q(-gap, 'length', 3)} or more along its normal, or check the unit of its point (a bare number is metres).",
                        subject=f"{path}.normal" if behind else f"{path}.point", value=float(gap), limit=0.0)
            elif gap > 0.0:
                closing = max((-float((v - np.asarray(wall.velocity)) @ normal) for b, v in fastest.items() if b in group),
                              default=float(np.asarray(wall.velocity) @ normal))
                duration = study.transient.duration if study.transient is not None else 0.0
                free = not _mechanical_loads(study) and not _moving_supports(study)
                if (free and duration > 0 and closing * duration < gap) or gap > lim.wall_gap_ratio_max * size:
                    run.add("rigid_wall_reach", "warn",
                            f"{who[0].upper()}{who[1:]} starts {q(gap, 'length', 3)} from {path}" + (
                                f" and closes in at {q(max(closing, 0.0), 'velocity', 3)}, so in {q(duration, 'time')} it never touches the wall." if free and duration > 0 else
                                f", {gap / size:.3g} times the size of the part, so it will hardly reach it."),
                            "Check the wall's point and its unit (a bare number is metres), the direction of the start velocity and the duration.",
                            subject=f"{path}.point", value=float(gap), limit=float(closing * duration) if free and duration > 0 else float(lim.wall_gap_ratio_max * size))


def _may_use_ccx(run: _Run) -> bool:
    """True when CalculiX is named, or when "auto" can end there (the nonlinear and time-dependent structural types)."""
    return run.study.solver.backend == "ccx" or (run.study.solver.backend == "auto" and run.type in NONLINEAR_TYPES)


def _check_repeats(run: _Run) -> None:
    """The same item twice, and conditions the two backends combine differently.

    Forces, moments, pressures, gravity, temperature changes and heat inputs add up on both backends, so an item entered
    twice acts twice. Two films (or radiation conditions) on one face add up in the in-house solvers, while CalculiX
    keeps the last one only: the answer then depends on the backend.
    """
    study, facts = run.study, run.facts
    pairs = []
    for key, items in (("loads", study.loads), ("thermal", study.thermal), ("contacts", study.contacts)):
        first: dict[str, int] = {}
        for i, item in enumerate(items):
            if not isinstance(item, (TemperatureChange, *TEMPERATURE_FIELD_LOADS, Convection, Radiation, FixedTemperature)):
                j = first.setdefault(item.model_dump_json(), i)
                if j != i:
                    pairs.append((f"{key}[{j}]", f"{key}[{i}]", item.kind))
    if pairs:
        said = "; ".join(f"{b} repeats {a} ({kind.replace('_', ' ')})" for a, b, kind in pairs[:6])
        run.add("repeated_item", "warn",
                f"{said}{' ...' if len(pairs) > 6 else ''}: the same item with the same values. Loads and heat inputs add up, so it acts twice.",
                "Remove the repeat, or put the total in one item if twice the value is meant.", subject=pairs[0][1], value=float(len(pairs)))
    ccx = _may_use_ccx(run)

    def overlap(paths: list[str], what: str, faces: list[int]) -> None:
        run.add("film_overlap", "fail" if ccx else "warn",
                f"{' and '.join(paths[:6])}{' ...' if len(paths) > 6 else ''} are {what} on {faces_text(faces, facts)}. The in-house solvers add them up; CalculiX "
                "applies the last one only" + (", and this study can run on CalculiX, so the answer would depend on the solver." if ccx else
                                               ". This study runs on the in-house solver, so they add up."),
                "Put them together in one item, or pick faces that do not overlap.", subject=paths[-1], faces=faces)

    if study_flags(study)["temperature_to_strain"]:
        by_body: dict[int, list[str]] = {}
        fields_at = set()
        for i, ld in enumerate(study.loads):
            if isinstance(ld, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) and getattr(ld, "delta", 1.0) != 0.0:
                ids = facts.body_ids(ld.bodies)
                if isinstance(ld, TEMPERATURE_FIELD_LOADS):
                    fields_at.add(f"loads[{i}]")
                for b in (ids if ids is not None else [0] if ld.bodies.by == "all" else []):  # 0: every body of an unknown model
                    by_body.setdefault(b, []).append(f"loads[{i}]")
        for group, bodies in _by_paths(by_body):
            absolute = [p for p in group if p in fields_at]
            where = "every body" if bodies == [0] else f"body {', '.join(map(str, bodies[:6]))}{' ...' if len(bodies) > 6 else ''}"
            said = f"{' and '.join(group[:6])}{' ...' if len(group) > 6 else ''} all change the temperature of {where}. They add up"
            if absolute:
                run.add("temperature_field_overlap", "warn",
                        f"{said}: each counts its own difference from the stress-free temperature ({format_quantity(study.reference_temperature, 'temperature')}), "
                        f"so the part does not end at the temperature {absolute[0]} states.",
                        "Give each body one temperature field, or pick other bodies.", subject=group[-1])
            else:
                total = sum(study.loads[int(p[6:-1])].delta for p in group)
                run.add("temperature_change_overlap", "warn", f"{said}, to {total:+g} K at full size.",
                        "Put them together in one load, or pick bodies that do not overlap.", subject=group[-1], value=float(total))
    if _solves_thermal(study):
        for kind, what in ((Convection, "convection conditions"), (Radiation, "radiation conditions")):
            by_face: dict[int, list[str]] = {}
            for i, c in enumerate(study.thermal):
                if isinstance(c, kind) and not (kind is Convection and c.coefficient == 0.0):
                    for f in run.ids(c.faces):
                        by_face.setdefault(f, []).append(f"thermal[{i}]")
            for group, faces in _by_paths(by_face):
                overlap(group, what, faces)


def _by_paths(items: dict[int, list[str]]) -> list[tuple[list[str], list[int]]]:
    """The keys (faces or bodies) that two or more items share, gathered by which items those are."""
    out: dict[tuple[str, ...], list[int]] = {}
    for key, paths in items.items():
        if len(paths) > 1:
            out.setdefault(tuple(paths), []).append(key)
    return [(list(paths), sorted(keys)) for paths, keys in out.items()]


def _mean_factor(study: StudySpec, name: str | None) -> float:
    """Average factor of an amplitude over the event: the share of a constant power that goes in. 1 without one."""
    amplitude = next((a for a in study.amplitudes if a.name == name), None) if name else None
    end = study.transient.duration if study.transient is not None else 0.0
    if amplitude is None or not amplitude.points or end <= 0.0:
        return 1.0
    times, factors = (np.array(x, dtype=np.float64) for x in zip(*amplitude.points, strict=True))
    if np.any(np.diff(times) <= 0):
        return 1.0  # amplitude_points reports it
    at = np.unique(np.clip(np.r_[0.0, times, end], 0.0, end))
    return float(np.trapezoid(np.interp(at, times, factors), at) / end)


@dataclass(eq=False)
class _Heat:
    """Heat into one group of bodies that conducts as one piece, and the ways out of it."""

    power: float = 0.0  # W, net, averaged over a transient
    largest: tuple[float, str, np.ndarray | None] = (0.0, "", None)  # |W|, path and centre of the largest input
    films: list[tuple[float, float]] = field(default_factory=list)  # (h A in W/K, ambient K)
    radiation: list[tuple[float, float]] = field(default_factory=list)  # (emissivity sigma A in W/K^4, ambient K)
    fixed: list[tuple[float, np.ndarray | None]] = field(default_factory=list)  # (K, centre of the face)
    known: bool = True  # every selector and area it needs could be read

    def put(self, watts: float, path: str, centre: np.ndarray | None) -> None:
        self.power += watts
        if abs(watts) > self.largest[0]:
            self.largest = (abs(watts), path, centre)

    def surplus(self, T: float) -> float:
        """Heat in minus heat out, W, with every cooled face at ``T``."""
        return (self.power + sum(g * (Ta - T) for g, Ta in self.films)
                + sum(r * (Ts**4 - T**4) for r, Ts in self.radiation))


def _heat_of(run: _Run, group: list[int]) -> _Heat:
    study, facts, out, members = run.study, run.facts, _Heat(), set(group)
    share = (lambda name: _mean_factor(study, name)) if study.thermal_options.transient else (lambda name: 1.0)
    for i, c in enumerate(study.thermal):
        path = f"thermal[{i}]"
        if isinstance(c, InternalHeat):
            ids = facts.body_ids(c.bodies)
            volumes = {b: facts.bodies[b].volume if b in facts.bodies else None for b in ids or []}
            if not volumes or any(v is None for v in volumes.values()) or sum(volumes.values()) <= 0:
                out.known = False
                continue
            inside = [b for b in volumes if b in members]
            if inside:
                out.put(c.power * share(c.amplitude) * sum(volumes[b] for b in inside) / sum(volumes.values()), path, facts.bodies[inside[0]].centroid)
            continue
        ids = run.ids(c.faces)
        ffs = [facts.face(f) for f in ids]
        total = sum(f.area or 0.0 for f in ffs)
        if not ids or total <= 0 or any(f.area is None or f.body is None for f in ffs):
            out.known = False
            continue
        mine = [f for f in ffs if f.body in members]
        area = sum(f.area for f in mine)
        if not mine:
            continue
        if isinstance(c, HeatFlow):
            out.put(c.power * share(c.amplitude) * area / total, path, mine[0].centroid)
        elif isinstance(c, HeatFluxLoad):
            out.put(c.flux * share(c.amplitude) * area, path, mine[0].centroid)
        elif isinstance(c, Convection) and c.coefficient > 0:
            out.films.append((c.coefficient * area, c.ambient_temperature))
        elif isinstance(c, Radiation):
            out.radiation.append((c.effective_emissivity * _SIGMA * area, c.ambient_temperature))
        elif isinstance(c, FixedTemperature):
            out.fixed += [(c.temperature, f.centroid) for f in mine]
    return out


def _conduction_rise(run: _Run, group: list[int], heat: _Heat) -> tuple[float, float] | None:
    """(fixed temperature, rise above it) for the net heat flowing to the nearest fixed face through the mean section."""
    centre = heat.largest[2]
    spots = [(float(np.linalg.norm(centre - x)), T, x) for T, x in heat.fixed if x is not None] if centre is not None else []
    bodies = [run.facts.bodies.get(b) for b in group]
    k = [getattr(run.facts.material_by_body.get(b), "conductivity", None) for b in group]
    if not spots or any(b is None or b.points is None or not b.volume for b in bodies) or any(v is None for v in k):
        return None
    distance, T, spot = min(spots, key=lambda x: x[0])
    if distance <= 0:
        return T, 0.0
    length = _extent(np.vstack([b.points for b in bodies]), (centre - spot) / distance)
    section = sum(b.volume for b in bodies) / length if length > 0 else 0.0
    return (T, heat.power * distance / (max(k) * section)) if section > 0 else None


def _joined_by_heat(run: _Run, groups: list[list[int]]) -> list[list[int]]:
    """``groups`` with those merged that a contact joins, whatever its kind: the bodies on its two sides share their
    heat although they may not move together.

    With the mesh of a thermal study in several parts (``_Run.thermal_parts``), the parts of the mesh are what is joined,
    and only where area of the faces named lies against each other: ``groups`` counts a bonded contact as joining every
    body it names, and a body named in a contact that touches nothing would pass as joined, for the run to refuse it.

    A contact that can part passes heat with its conductance. Without one it is refused by its own check, and a second
    finding that the body 'touches no other body' would contradict that one."""
    facts = run.facts
    if run.thermal_parts is not None:
        known = {body for group in groups for body in group}
        groups = [group for group in ([body for body in part if body in known] for part in run.thermal_parts[0]) if group]
    place = {body: k for k, group in enumerate(groups) for body in group}
    merged = list(range(len(groups)))

    def find(k: int) -> int:
        while merged[k] != k:
            k = merged[k]
        return k

    touching = {frozenset(pair) for pair in run.thermal_parts[1]} if run.thermal_parts is not None else None
    for c in run.study.contacts:
        a, b = run.ids(c.faces_a), run.ids(c.faces_b)
        if touching is not None:
            # with the mesh, a contact joins the bodies of which area was found to lie against each other: a face that
            # it names and that touches nothing joins nothing, and the run then refuses a body left without a level
            met = [(fa, fb) for fa in a for fb in b if frozenset((fa, fb)) in touching]
            a, b = sorted({fa for fa, _ in met}), sorted({fb for _, fb in met})
        sides = [place[f.body] for ids in (a, b) for f in map(facts.face, ids) if f.body in place]
        for k in sides[1:]:
            merged[find(k)] = find(sides[0])
    out: dict[int, list[int]] = {}
    for k, group in enumerate(groups):
        out.setdefault(find(k), []).extend(group)
    return sorted(sorted(group) for group in out.values())


def _check_heat_balance(run: _Run) -> None:
    """Where the temperature must end up from the heat that goes in and the ways out, before any solve.

    With films only, the balance is exact in a steady state: the mean temperature of the cooled faces, weighted by
    h A, is T = (Q + sum(h A T_ambient)) / sum(h A). And whatever the paths, heat drawn out faster than every film
    and every radiating face could supply it at absolute zero has no steady state. The other estimates (radiation,
    conduction to a fixed face, the heat a part can store in a transient) are rough and only warn.
    """
    study, facts, lim, q = run.study, run.facts, run.limits, format_quantity
    if not _solves_thermal(study) or run.type == _S.ELECTRONICS_COOLING or not facts.has_model or not study.thermal or not facts.all_body_ids:
        return
    groups, how = run.groups
    groups = _joined_by_heat(run, groups)
    transient, (_, hot) = study.thermal_options.transient, lim.temperature_range
    for group in groups:
        heat = _heat_of(run, group)
        if not heat.known:
            continue
        who = _who(group, len(facts.all_body_ids))
        level = bool(heat.fixed or heat.films or heat.radiation)
        if not level and not transient:
            if len(groups) > 1:  # with one group, thermal_level_fixed says it
                alone = "it shares no nodes with another body" if how == "shared mesh nodes" else "it touches no other body here"
                contact = ("give the study a contact between the faces that touch (the in-house solver passes heat across it), or "
                           if run.type is _S.THERMAL else "")
                # a contact that names a face of it and joins it to nothing: with the mesh, nothing of that face lies against the other side
                named = [f"contacts[{i}]" for i, c in enumerate(study.contacts)
                         if any(facts.face(f).body in group for f in (*run.ids(c.faces_a), *run.ids(c.faces_b)))]
                no_contact = (f"{' and '.join(named)} names faces of it, but nothing of them lies against the other side of the contact, so no "
                              "contact joins it to one" if named and run.thermal_parts is not None else "no contact joins it to one")
                run.add("thermal_body_level", "fail",
                        f"Nothing sets the temperature of {who}: {alone}, {no_contact}, and no fixed temperature, convection "
                        "or radiation acts on it" + (", though heat goes into it" if heat.power else "") + ". Its steady temperature does not exist. "
                        "Every solver refuses it."
                        + (f" Bodies were grouped by {how}." if how else ""),
                        f"Mesh with mesh.conformal_interfaces on if the parts touch, or {contact}give the body its own convection, "
                        "radiation or fixed temperature.")
            continue
        if not heat.power:
            continue
        ways = [f"films (h·A = {sum(g for g, _ in heat.films):.3g} W/K)"] * bool(heat.films) + ["radiation"] * bool(heat.radiation) + [
            "conduction to a fixed temperature"] * bool(heat.fixed)
        path, start = heat.largest[1], study.thermal_options.initial_temperature
        exact = not transient and not heat.fixed and not heat.radiation
        steady = None  # K, the end state through films and radiation
        if not transient and not heat.fixed and heat.surplus(0.0) < 0.0:
            run.add("heat_balance", "fail",
                    f"{path} takes more heat out of {who} than can flow in: {q(-heat.power, 'power')} net leaves, while {' and '.join(ways)} "
                    f"could supply at most {q(heat.surplus(0.0) - heat.power, 'power', 3)} even at absolute zero. The solvers would return "
                    "temperatures below 0 K without an error.",
                    "Check the sign of the power (positive enters the part) and its unit.", subject=path, value=float(heat.surplus(0.0)), limit=0.0)
            continue
        if (heat.films or heat.radiation) and heat.surplus(0.0) > 0.0:
            top = max(Ta for _, Ta in [*heat.films, *heat.radiation])
            while heat.surplus(top) > 0.0:
                top = 2.0 * top + 1.0
            steady = float(brentq(heat.surplus, 0.0, top))
        rises: list[tuple[float, float, str]] = []  # (from K, rise K, how it was worked out)
        base = start if transient else (steady if steady is not None else heat.fixed[0][0])
        if steady is not None:
            rises.append((base, steady - base, "from heat in = heat out over the cooled faces"))
        if heat.fixed:
            found = _conduction_rise(run, group, heat)
            if found is None and not transient:
                continue
            if found is not None:
                T = found[0] + found[1]
                rises.append((base, T - base, "from ΔT = Q·L/(k·A) between the heat input and the nearest fixed face"))
        if transient:
            store = [(facts.material_by_body.get(b), facts.bodies.get(b)) for b in group]
            if study.transient is None or study.transient.duration <= 0 or any(
                    m is None or m.specific_heat is None or b is None or not b.volume for m, b in store):
                continue
            rises.append((start, heat.power * study.transient.duration / sum(m.density * m.specific_heat * b.volume for m, b in store),
                          "from ΔT = Q·t/(m·c), the heat stored in the part"))
        if not rises:
            continue
        origin, rise, method = min(rises, key=lambda r: abs(r[1])) if transient or not heat.fixed else min(rises, key=lambda r: abs(r[0] + r[1] - heat.fixed[0][0]))
        T = origin + rise
        about = "" if exact else "about "
        said = (f"{q(heat.power, 'power')} net goes into {who} and leaves by {' and '.join(ways) or 'nothing (it is stored)'}: the "
                f"{'mean temperature of the cooled faces settles at' if exact else 'part reaches'} {about}")
        if T > hot:
            run.add("heat_balance", "warn",
                    f"{said}{T:.4g} K ({method}), above {hot:g} K, where no engineering solid is left. The solvers return such a temperature "
                    "without an error. Power in the wrong unit (kW for W, or a flux for a power) looks like this.",
                    "Check the power, the film coefficients and the areas, and write them with their units, e.g. '5 W'.", subject=path,
                    value=float(T), limit=float(hot))
        elif heat.power < 0 and T < lim.cold_temperature:
            run.add("heat_balance", "warn",
                    f"{said}{max(T, 0.0):.4g} K ({method}){' or less' if T < 0 else ''}, below {lim.cold_temperature:g} K. The power is negative, which "
                    "takes heat out.", "Check the sign: positive power enters the part.", subject=path, value=float(T),
                    limit=float(lim.cold_temperature))


def _rows(run: _Run, sup) -> list[tuple[np.ndarray, float]] | None:
    """Constraint rows (direction, value in m) a support puts on each of its nodes; None when they vary by node."""
    if isinstance(sup, Fixed):
        return [(np.eye(3)[k], 0.0) for k in range(3)]
    if isinstance(sup, (Displacement, EdgeDisplacement)):
        return [(np.eye(3)[k], float(v)) for k, v in enumerate((sup.ux, sup.uy, sup.uz)) if v is not None]
    normals = [run.facts.face(f).normal for f in run.ids(sup.faces)]
    if normals and all(n is not None for n in normals) and all(np.allclose(n, normals[0], atol=1e-9) for n in normals):
        return [(normals[0], 0.0)]
    return None


def _consistent(rows: list[tuple[np.ndarray, float]]) -> bool:
    A = np.array([r[0] for r in rows])
    g = np.array([r[1] for r in rows])
    u = np.linalg.lstsq(A, g, rcond=None)[0]
    return float(np.linalg.norm(A @ u - g)) <= 1e-12 + 1e-9 * float(np.abs(g).max(initial=0.0))


def _shared_nodes(run: _Run, item_faces: list[list[int]], edges: Mapping[int, np.ndarray] | None = None) -> dict[tuple[int, ...], int]:
    """Number of nodes shared by two or more items, keyed by the indices of the items that touch them. ``edges`` holds
    the nodes of the items that are on an edge instead of on faces."""
    mesh = run.facts.mesh
    pairs = []
    for i, faces in enumerate(item_faces):
        if faces or i in (edges or {}):
            nodes = mesh.face_nodes(faces) if faces else edges[i]
            pairs.append(np.column_stack([nodes, np.full(len(nodes), i)]))
    if not pairs:
        return {}
    arr = np.unique(np.vstack(pairs), axis=0)
    _, first, counts = np.unique(arr[:, 0], return_index=True, return_counts=True)
    out: dict[tuple[int, ...], int] = {}
    for k in np.flatnonzero(counts > 1):
        sig = tuple(int(x) for x in arr[first[k]: first[k] + counts[k], 1])
        out[sig] = out.get(sig, 0) + 1
    return out


def _support_value_conflicts(run: _Run) -> None:
    sups, facts = run.study.supports, run.facts
    faces = [_support_faces(run, s) for s in sups]
    rows = [_rows(run, s) for s in sups]
    conflicts: dict[tuple[int, int], int] = {}
    if facts.mesh is not None:
        for sig, n in _shared_nodes(run, faces, run.edges).items():
            for x in range(len(sig)):
                for y in range(x + 1, len(sig)):
                    a, b = sig[x], sig[y]
                    if rows[a] is not None and rows[b] is not None and not _consistent(rows[a] + rows[b]):
                        conflicts[(a, b)] = conflicts.get((a, b), 0) + n
    else:
        for a in range(len(sups)):
            for b in range(a + 1, len(sups)):
                if set(faces[a]) & set(faces[b]) and rows[a] is not None and rows[b] is not None \
                        and not _consistent(rows[a] + rows[b]):
                    conflicts[(a, b)] = 0
    for (a, b), n in sorted(conflicts.items()):
        shared = f" on {n} shared node{'s' if n != 1 else ''} (where the faces meet)" if n else " on a shared face"
        run.add("support_conflict", "fail",
                f"supports[{a}] ({sups[a].kind}, {_support_where(run, sups[a])}) and supports[{b}] ({sups[b].kind}, "
                f"{_support_where(run, sups[b])}) prescribe different displacements{shared}: no displacement satisfies both, "
                "so every solver refuses the study.",
                "Make the prescribed values agree, leave that component free (null) in one of them, or split the faces so "
                "they do not touch.", subject=f"supports[{b}]", faces=sorted(set(faces[a]) | set(faces[b])))


def _thermal_conflicts(run: _Run) -> None:
    study, facts = run.study, run.facts
    if not _solves_thermal(study):
        return
    fixed = [(i, c) for i, c in enumerate(study.thermal) if isinstance(c, FixedTemperature)]
    faces = [run.ids(c.faces) for _, c in fixed]
    pairs = set()
    if facts.mesh is not None:
        for sig in _shared_nodes(run, faces):
            for x in range(len(sig)):
                for y in range(x + 1, len(sig)):
                    if fixed[sig[x]][1].temperature != fixed[sig[y]][1].temperature:
                        pairs.add((fixed[sig[x]][0], fixed[sig[y]][0]))
    else:
        for a in range(len(fixed)):
            for b in range(a + 1, len(fixed)):
                if set(faces[a]) & set(faces[b]) and fixed[a][1].temperature != fixed[b][1].temperature:
                    pairs.add((fixed[a][0], fixed[b][0]))
    for a, b in sorted(pairs):
        ta, tb = study.thermal[a].temperature, study.thermal[b].temperature
        run.add("thermal_conflict", "fail",
                f"thermal[{a}] ({format_quantity(ta, 'temperature')}) and thermal[{b}] ({format_quantity(tb, 'temperature')}) "
                "fix different temperatures on shared nodes: the temperature there is undefined and the heat flow at that "
                "edge grows without limit as the mesh is refined.",
                "Fix one temperature per region, or split the faces so they do not touch.", subject=f"thermal[{b}]")
    fixed_faces = {f for fs in faces for f in fs}
    env = _cooling_env(study)
    hit = [f for f in run.ids(env.faces) if f in fixed_faces] if env is not None and env.faces is not None else []
    if hit:
        run.add("heat_on_fixed_temperature", "warn",
                f"environment.faces includes {faces_text(hit, facts)}, whose temperature is fixed, so the {env.fluid} "
                f"changes nothing there (the fixed temperature supplies whatever the {env.fluid} takes).",
                "Take it out of environment.faces, or remove the fixed temperature.", subject="environment.faces", faces=hit)
    for i, c in enumerate(study.thermal):
        if isinstance(c, (HeatFlow, HeatFluxLoad, Convection, Radiation)):
            hit = [f for f in run.ids(c.faces) if f in fixed_faces]
            if hit:
                run.add("heat_on_fixed_temperature", "warn",
                        f"thermal[{i}] ({c.kind}) acts on {faces_text(hit, facts)}, whose temperature is fixed, so it "
                        "changes nothing (the fixed temperature absorbs it).",
                        "Apply it to a face whose temperature is free, or remove the fixed temperature there.",
                        subject=f"thermal[{i}]", faces=hit)


# ----------------------------------------------------------------------------------------------- loads
@dataclass(eq=False)
class _Force:
    path: str
    kind: str
    vector: np.ndarray  # N
    point: np.ndarray | None  # m
    body: int | None


def _forces(run: _Run) -> list[_Force]:
    """Every mechanical load as a resultant force at a point (gravity: one per body)."""
    facts, out = run.facts, []
    for i, ld in enumerate(run.study.loads):
        path = f"loads[{i}]"
        if isinstance(ld, (ForceLoad, PressureLoad)):
            ffs = [facts.face(f) for f in run.ids(ld.faces)]
            if not ffs or any(f.area is None for f in ffs):
                continue
            area = sum(f.area for f in ffs)
            point = (sum(f.area * f.centroid for f in ffs) / area) if area > 0 and all(
                f.centroid is not None for f in ffs) else None
            if isinstance(ld, ForceLoad):
                vec = np.asarray(ld.vector, dtype=np.float64)
            elif any(f.area_vector is None for f in ffs):
                continue
            else:
                vec = -ld.magnitude * np.sum([f.area_vector for f in ffs], axis=0)
            out.append(_Force(path, ld.kind, vec, point, ffs[0].body))
        elif isinstance(ld, Gravity):
            g = np.asarray(ld.acceleration, dtype=np.float64)
            for bid, b in facts.bodies.items():
                mat = facts.material_by_body.get(bid)
                if mat is not None and b.volume is not None:
                    out.append(_Force(path, "gravity", mat.density * b.volume * g, b.centroid, bid))
    return out


@dataclass(eq=False)
class _Beam:
    """A textbook beam estimate of one load against the supports of its body group."""

    load: _Force
    case: str  # "a cantilever beam", "a beam fixed at both ends", "a simply supported beam", "a bar pulled (or pushed) along its length"
    a: float  # distance from the load to the nearest support along the beam axis, m
    b: float  # distance to the support on the far side (0 for a cantilever), m
    width: float  # section width, m
    depth: float  # section depth in the bending plane, m
    axial: float  # N along the beam axis, negative = compression
    stress: float  # nominal stress, Pa
    deflection: float  # m
    E: float
    yield_: float | None
    formula: str
    euler: float | None = None  # N
    k_eff: float = 2.0
    slenderness: float | None = None


def _extent(points: np.ndarray, d: np.ndarray) -> float:
    s = points @ d
    return float(s.max() - s.min()) if len(s) else 0.0


def _held_share(run: _Run, support, centre: np.ndarray, d: np.ndarray) -> float:
    """How much of a push along the unit vector ``d`` this support can take where it holds the part, 0 to 1."""
    if isinstance(support, Fixed):
        return 1.0
    if isinstance(support, (Displacement, EdgeDisplacement)):
        return math.sqrt(sum(float(d[k]) ** 2 for k, v in enumerate((support.ux, support.uy, support.uz)) if v is not None))
    normals = [ff.normal for fid in _support_faces(run, support) if (ff := run.facts.face(fid)).centroid is centre and ff.normal is not None]
    return abs(float(normals[0] @ d)) if normals else 1.0


def _beam(run: _Run, f: _Force, group: list[int]) -> _Beam | None:
    facts = run.facts
    pull = f.vector / (float(np.linalg.norm(f.vector)) or 1.0)
    held = [(s, centre, _held_share(run, s, centre, pull)) for s, body, centre in _support_centres(run) if body in group]
    # Only a support that can take the load is an end of the beam. A symmetry plane along the side of a pulled bar cannot: measured from
    # its middle, the pull looked like a tip load on a cantilever.
    most = max((share for _, _, share in held), default=0.0)
    held = [(s, centre) for s, centre, share in held if share >= 0.5 * most]
    sup_pts, all_fixed = [centre for _, centre in held], all(isinstance(s, Fixed) for s, _ in held)
    mats = [facts.material_by_body.get(b) for b in group]
    bodies = [facts.bodies.get(b) for b in group]
    if not sup_pts or f.point is None or any(m is None for m in mats) or any(
            b is None or b.points is None for b in bodies):
        return None
    E = min(m.youngs_modulus for m in mats)
    ys = [material_yield(m) for m in mats]
    yld = min(ys) if all(y is not None for y in ys) else None
    pts = np.vstack([b.points for b in bodies])
    vol = sum(b.volume or 0.0 for b in bodies)
    sup_pts = np.array(sup_pts)
    F = f.vector
    Fm = float(np.linalg.norm(F))
    away = np.linalg.norm(sup_pts - f.point, axis=1)
    near = sup_pts[int(np.argmin(away))]
    if away.min() > 0:  # one end is often held on several faces, such as the two halves of a bore: its middle counts, not one of them
        same_end = (away <= 1.25 * away.min()) & ((sup_pts - f.point) @ (near - f.point) >= 0.9 * away * away.min())
        near = sup_pts[same_end].mean(axis=0)
    r = f.point - near
    a = float(np.linalg.norm(r))
    if Fm == 0 or a < 1e-6 * (facts.size or 1.0):
        return None
    axis = r / a
    F_ax = float(F @ axis)
    P_vec = F - F_ax * axis
    P = float(np.linalg.norm(P_vec))
    h_dir = P_vec / P if P > 1e-9 * Fm else np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    h_dir = h_dir / np.linalg.norm(h_dir)
    b_dir = np.cross(axis, h_dir)
    depth, width, length = _extent(pts, h_dir), _extent(pts, b_dir), _extent(pts, axis)
    if depth <= 0 or width <= 0:
        return None
    if vol > 0 and length > 0 and vol / length < depth * width:
        k = math.sqrt(vol / length / (depth * width))  # the mean cross-section, same aspect ratio
        depth, width = depth * k, width * k
    I = width * depth**3 / 12.0
    I_min = min(I, depth * width**3 / 12.0)
    A = width * depth
    beyond = [x for x in ((s - f.point) @ axis for s in sup_pts) if x > 0.25 * a]
    if beyond:
        b = float(min(beyond))
        span = a + b
        if all_fixed:
            case, k_eff = "a beam fixed at both ends", 0.5
            M = P * a * b * max(a, b) / span**2
            delta = P * a**3 * b**3 / (3 * E * I * span**3)
            formula = "M = F·a·b·max(a,b)/L², δ = F·a³·b³/(3·E·I·L³)"
        else:
            case, k_eff = "a simply supported beam", 1.0
            M = P * a * b / span
            delta = P * a**2 * b**2 / (3 * E * I * span)
            formula = "M = F·a·b/L, δ = F·a²·b²/(3·E·I·L)"
    else:
        b, case, k_eff = 0.0, "a cantilever beam", 2.0
        M = P * a
        delta = P * a**3 / (3 * E * I)
        formula = "M = F·a, δ = F·a³/(3·E·I)"
    bending, along = M / (width * depth**2 / 6.0), abs(F_ax) / A
    formula += ", I = b·h³/12, σ = 6·M/(b·h²) + |N|/(b·h)"
    if along > bending:
        case = f"a bar {'pulled' if F_ax > 0 else 'pushed'} along its length"
        formula = "σ = |N|/(b·h), δ = |N|·a/(E·b·h)" + (", with a smaller part from bending" if bending > 0.01 * along else "")
    beam = _Beam(f, case, a, b, width, depth, F_ax, bending + along, delta + abs(F_ax) * a / (E * A), E, yld, formula, k_eff=k_eff)
    if F_ax < 0:
        beam.euler = math.pi**2 * E * I_min / (k_eff * a) ** 2
        beam.slenderness = k_eff * a / math.sqrt(I_min / A)
    return beam


@dataclass(eq=False)
class _Couple:
    """A moment load as the traction it puts on its own faces: t = w x (x - c), see ``MomentLoad``."""

    path: str
    vector: np.ndarray  # N m
    point: np.ndarray  # c, the area centroid of the faces, m
    body: int | None
    gradient: np.ndarray | None = None  # w, N/m^3: how the traction grows away from the axis; None without a mesh
    peak: float = 0.0  # largest traction on the faces, Pa


def _couples(run: _Run) -> list[_Couple]:
    facts, out = run.facts, []
    for i, ld in enumerate(run.study.loads):
        if not isinstance(ld, MomentLoad):
            continue
        ffs = [facts.face(f) for f in run.ids(ld.faces)]
        if not ffs or any(f.area is None or f.centroid is None for f in ffs) or sum(f.area for f in ffs) <= 0:
            continue
        couple = _Couple(f"loads[{i}]", np.asarray(ld.vector, dtype=np.float64),
                         sum(f.area * f.centroid for f in ffs) / sum(f.area for f in ffs), ffs[0].body)
        if facts.mesh is not None:
            x = facts.mesh.nodes[facts.mesh.tris[facts.mesh.face_tris(run.ids(ld.faces)), :3]]
            area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
            couple.point = area @ x.mean(axis=1) / area.sum()
            x = x - couple.point
            mid = x.sum(axis=1)
            second = (np.einsum("t,tia,tib->ab", area, x, x) + np.einsum("t,ta,tb->ab", area, mid, mid)) / 12.0  # integral of x x^T, exact for flat triangles
            couple.gradient = np.linalg.lstsq(np.trace(second) * np.eye(3) - second, couple.vector, rcond=None)[0]
            couple.peak = float(np.linalg.norm(np.cross(couple.gradient, x.reshape(-1, 3)), axis=1).max())
        out.append(couple)
    return out


def _moment_checks(run: _Run, couples: list[_Couple]) -> None:
    """The traction a moment puts on its own faces is the least stress the part must carry there: far above yield is a unit slip."""
    facts, lim, t, q = run.facts, run.limits, run.type, format_quantity
    for c in couples:
        m = facts.material_by_body.get(c.body)
        if m is None or c.gradient is None or not c.peak or t == _S.BUCKLING:
            continue
        y = material_yield(m)
        ref, name = (y, "yield strength") if y is not None else (m.youngs_modulus * lim.far_strain, f"stress at {lim.far_strain:.0%} strain")
        ratio = c.peak / ref
        said = (f"{c.path} (moment, {q(float(np.linalg.norm(c.vector)), 'moment', 3)}) needs a traction of up to {q(c.peak, 'pressure', 3)} on its own faces "
                f"(t = w × r), {ratio:.3g}× the {name} ({q(ref, 'pressure', 3)})")
        if ratio > (lim.far_stress_ratio if y is not None else 1.0):
            run.add("load_magnitude", "warn", f"The moment looks far too large for the part: {said}. A moment in the wrong unit (N·mm written as N·m) looks like this.",
                    "Check the value and unit (a bare number is N·m), e.g. '12 N mm'.", subject=c.path, value=ratio, limit=lim.far_stress_ratio if y is not None else 1.0)
        elif y is not None and ratio < lim.tiny_stress_ratio:
            run.add("load_magnitude", "warn", f"The moment looks tiny for the part: {said}. That is fine for a unit load, but a wrong unit looks the same.",
                    "Check the value and unit.", subject=c.path, value=ratio, limit=lim.tiny_stress_ratio)
        elif y is not None and ratio > lim.yield_ratio_nonlinear and (t in LINEAR_TYPES or not run.study.nonlinear.plasticity):
            run.add("beyond_yield", "warn", f"A linear material may not hold: {said}. A linear study then reports stresses the material cannot carry.",
                    "Run a nonlinear_static study with plasticity (and a plastic curve), or reduce the moment.", subject=c.path, value=ratio,
                    limit=lim.yield_ratio_nonlinear)
        near = [centre for _, body, centre in _support_centres(run) if any(body in g and c.body in g for g in run.groups[0])]
        if near and (t in LINEAR_TYPES or not run.study.nonlinear.large_deformation):
            arm = min((c.point - s for s in near), key=np.linalg.norm)
            length = float(np.linalg.norm(arm))
            if length > 1e-6 * (facts.size or 1.0):
                along = arm / length
                bend = float(np.linalg.norm(c.gradient - (c.gradient @ along) * along))  # the rest twists the part
                depth, moved = 2.0 * c.peak / float(np.linalg.norm(c.gradient)), bend * length**2 / (2.0 * m.youngs_modulus)
                if moved > lim.large_deflection_ratio * depth:
                    run.add("large_deflection", "warn",
                            f"The deflection may be too large for small-displacement theory: {c.path} (moment) bends the part over {q(length, 'length', 3)} to the "
                            f"nearest support by about {q(moved, 'length', 2)} (δ = M·a²/(2·E·I)), {moved / depth:.2g}× its depth ({q(depth, 'length', 3)}).",
                            "Run a nonlinear_static study with large deformation on.", subject=c.path, value=moved / depth, limit=lim.large_deflection_ratio)


def _beam_text(bm: _Beam) -> str:
    q = format_quantity
    span = f"a = {q(bm.a, 'length', 3)}" + (f", b = {q(bm.b, 'length', 3)}" if bm.b else "")
    return (f"{bm.load.path} ({bm.load.kind}, {q(float(np.linalg.norm(bm.load.vector)), 'force', 3)}) taken as "
            f"{bm.case} ({span}, section b × h = {q(bm.width, 'length', 3)} × {q(bm.depth, 'length', 3)}, "
            f"E = {q(bm.E, 'pressure', 3)}; {bm.formula}) gives a nominal stress of about {q(bm.stress, 'pressure', 2)} "
            f"and a deflection of about {q(bm.deflection, 'length', 2)}")


def _check_loads(run: _Run) -> None:
    facts, lim, study = run.facts, run.limits, run.study
    if run.type not in STRUCTURAL_TYPES or run.type == _S.MODAL:
        return
    forces, couples = _forces(run), _couples(run)
    if forces or couples:
        total = np.sum([f.vector for f in forces], axis=0) if forces else np.zeros(3)
        mags = sum(float(np.linalg.norm(f.vector)) for f in forces)
        c = facts.centroid if facts.centroid is not None else np.zeros(3)
        located = [f for f in forces if f.point is not None]
        moment = np.sum([*(np.cross(f.point - c, f.vector) for f in located), *(x.vector for x in couples), np.zeros(3)], axis=0)
        run.add("load_resultant", "info",
                f"All loads add up to a net force of {_vec(total)} and a moment of {_vec(moment, 'moment')} about the "
                f"part's centroid {format_point(c, 3)}; the supports carry this.", value=float(np.linalg.norm(total)))
        n_items = len({f.path for f in forces})
        if n_items >= 2 and float(np.linalg.norm(total)) < lim.cancel_tol * mags:
            couple = float(np.linalg.norm(moment)) >= lim.cancel_tol * mags * (facts.size or 1.0)
            run.add("loads_cancel", "warn",
                    f"The {n_items} loads cancel: their net force is zero"
                    + (f" (they still form a couple of {_vec(moment, 'moment')})." if couple else " and so is their net moment.")
                    + (" The supports then carry only that couple." if couple else " The supports then carry nothing.")
                    + " That is right for a self-balanced test (pulling both ends), but a load with a flipped sign gives the same picture.",
                    "Check each load's direction. If the balance is intended, the supports only need to stop rigid-body "
                    "motion.", value=float(np.linalg.norm(total)), limit=lim.cancel_tol * mags)
    for i, ld in enumerate(study.loads):
        if not isinstance(ld, PressureLoad):
            continue
        ids = run.ids(ld.faces)
        ffs = [facts.face(f) for f in ids]
        if not ids or any(f.area_vector is None or f.area is None for f in ffs):
            continue
        ratio = float(np.linalg.norm(np.sum([f.area_vector for f in ffs], axis=0))) / sum(f.area for f in ffs)
        if ratio < lim.closed_surface_tol:
            whole = any(set(facts.body_face_ids(b)) <= set(ids) for b in {f.body for f in ffs} if b is not None)
            run.add("pressure_closed_surface", "warn" if whole else "info",
                    f"loads[{i}] (pressure) acts on a closed set of faces ({faces_text(ids, facts)}): its net force is zero"
                    + (", and since it covers the whole surface it only squeezes the part from all sides (hydrostatic). "
                       "That is rarely what a pressure load means." if whole else
                       ", as in a bore or a vessel: it loads the walls but not the supports."),
                    "Apply the pressure to the faces it acts on." if whole else "Fine if intended.",
                    subject=f"loads[{i}]", faces=ids, value=ratio, limit=lim.closed_surface_tol)
    _magnitude_checks(run, forces)
    _moment_checks(run, couples)
    _thermal_estimate(run)


def _magnitude_checks(run: _Run, forces: list[_Force]) -> None:
    facts, lim, t = run.facts, run.limits, run.type
    if not forces or not facts.all_body_ids:
        return
    groups, _ = run.groups
    beams = []
    for f in forces:
        group = next((g for g in groups if f.body in g), None)
        bm = _beam(run, f, group) if group else None
        if bm is not None:
            beams.append(bm)
    if not beams:
        return
    if t == _S.BUCKLING:
        if all(b.axial > 0.9 * float(np.linalg.norm(b.load.vector)) for b in beams):
            run.add("buckling_load_direction", "warn",
                    f"The reference load pulls the part ({beams[0].load.path} is in tension along its span). A part in "
                    "tension does not buckle: the factors come out negative or very large.",
                    "Reverse the reference load to the compression the part carries in service.", subject=beams[0].load.path)
        return
    size = facts.size or 1.0
    linear = t in LINEAR_TYPES or (t in NONLINEAR_TYPES and not run.study.nonlinear.plasticity)
    small = t in LINEAR_TYPES or (t in NONLINEAR_TYPES and not run.study.nonlinear.large_deformation)
    worst = max(beams, key=lambda b: b.stress / (b.yield_ if b.yield_ is not None else b.E * lim.far_strain))
    has_yield = worst.yield_ is not None
    ref = worst.yield_ if has_yield else worst.E * lim.far_strain
    ref_name = "yield strength" if has_yield else f"stress at {lim.far_strain:.0%} strain"
    ratio = worst.stress / ref
    text = _beam_text(worst)
    far_stress = ratio > (lim.far_stress_ratio if has_yield else 1.0)
    far_defl = max(b.deflection for b in beams) > lim.far_deflection_ratio * size
    if far_stress or far_defl:
        run.add("load_magnitude", "warn",
                f"The load looks far too large for the part: {text}. That is {ratio:.3g}× the {ref_name} "
                f"({format_quantity(ref, 'pressure', 3)}) and {worst.deflection / size:.3g}× the part size "
                f"({format_quantity(size, 'length', 3)}). A force or pressure in the wrong unit (N vs kN, Pa vs MPa) often "
                "looks like this.", "Check the load's value and unit (bare numbers are N and Pa).",
                subject=worst.load.path, value=ratio, limit=lim.far_stress_ratio)
    elif has_yield and 0 < ratio < lim.tiny_stress_ratio:
        run.add("load_magnitude", "warn",
                f"The loads look tiny for the part: {text}, only {ratio:.2g} of the yield strength. That is fine for a "
                "unit load, but a value written in the wrong unit (N instead of kN, Pa instead of MPa) looks the same.",
                "Check the load's value and unit.", subject=worst.load.path, value=ratio, limit=lim.tiny_stress_ratio)
    if linear and has_yield and lim.yield_ratio_nonlinear < ratio and not far_stress:
        run.add("beyond_yield", "warn",
                f"A linear material may not hold: {text}, {ratio:.2g}× the yield strength "
                f"({format_quantity(worst.yield_, 'pressure', 3)}). A linear study then reports stresses the material cannot "
                "carry.", "Run a nonlinear_static study with plasticity (and a plastic curve), or reduce the load. This is "
                "a rough estimate; compare with the linear result's peak stress.",
                subject=worst.load.path, value=ratio, limit=lim.yield_ratio_nonlinear)
    deep = max(beams, key=lambda b: b.deflection / b.depth)
    if small and deep.deflection / deep.depth > lim.large_deflection_ratio and not far_defl:
        run.add("large_deflection", "warn",
                f"The deflection may be too large for small-displacement theory: {_beam_text(deep)}, "
                f"{deep.deflection / deep.depth:.2g}× the section depth ({format_quantity(deep.depth, 'length', 3)}). Beyond "
                "about half the thickness the stiffness changes with the shape (membrane action, loads that turn).",
                "Run a nonlinear_static study with large deformation on.", subject=deep.load.path,
                value=deep.deflection / deep.depth, limit=lim.large_deflection_ratio)
    comp = [b for b in beams if b.euler and b.slenderness and b.slenderness > lim.buckling_slenderness]
    if comp and t in (_S.STATIC, _S.NONLINEAR_STATIC, _S.THERMAL_STRESS, _S.QUASI_STATIC):
        bm = max(comp, key=lambda b: -b.axial / b.euler)
        r = -bm.axial / bm.euler
        if r > lim.buckling_load_ratio:
            run.add("buckling_risk", "warn",
                    f"The part is slender and in compression: {bm.load.path} pushes {format_quantity(-bm.axial, 'force', 3)} "
                    f"along a {format_quantity(bm.a, 'length', 3)} span (slenderness K·L/r ≈ {bm.slenderness:.0f}). The Euler "
                    f"load P = π²·E·I/(K·L)² with K = {bm.k_eff:g} is about {format_quantity(bm.euler, 'force', 3)}, so the "
                    f"load is {r:.2g} of it. A static study does not show buckling.",
                    "Run a buckling study with the same supports and loads.", subject=bm.load.path, value=r,
                    limit=lim.buckling_load_ratio)


def _thermal_estimate(run: _Run) -> None:
    study = run.study
    deltas = [abs(x.delta) for x in study.loads if isinstance(x, TemperatureChange)]
    ranges = [_field_range(run, x) for x in study.loads if isinstance(x, LinearTemperature)]
    deltas += [abs(T - study.reference_temperature) for r in ranges if r is not None for T in r]
    if run.type == _S.THERMAL_STRESS:
        deltas += [abs((c.temperature if isinstance(c, FixedTemperature) else c.ambient_temperature)
                       - study.reference_temperature) for c in study.thermal if isinstance(c, _HEAT_LEVEL)]
    if not deltas or max(deltas) == 0:
        return
    dT = max(deltas)
    for m in run.facts.materials_in_use():
        if m.thermal_expansion is None:
            continue
        sigma = m.youngs_modulus * m.thermal_expansion * dT
        y = material_yield(m)
        nu = m.poisson_ratio  # held in two directions the stress is E·α·ΔT/(1-ν), in all three E·α·ΔT/(1-2ν)
        sideways = (f" Where the part is also held sideways, as next to a fixed face, the stress in each held direction is "
                    f"higher: 1/(1-ν) ≈ {1 / (1 - nu):.2g} times this with two directions held, 1/(1-2ν) ≈ "
                    f"{1 / (1 - 2 * nu):.2g} times with all three (there as an even pressure, which the von Mises stress "
                    "does not show).") if nu > 0 else ""
        run.add("thermal_stress_estimate", "info",
                f"Held in one direction only (a bar between two walls), a temperature change of "
                f"{format_quantity(dT, 'temperature_delta', 3)} gives E·α·ΔT ≈ {format_quantity(sigma, 'pressure', 2)} "
                f"in {material_display_name(m)}" + (f" ({sigma / y:.2g}× its yield strength)" if y else "")
                + f".{sideways} A part that is free to expand has none.", value=sigma, limit=y)


# ----------------------------------------------------------------------------------------------- units
def _gravity_magnitude(run: _Run, path: str, acceleration, *, zero_ok: bool = False) -> None:
    g = float(np.linalg.norm(acceleration))
    lo, hi = run.limits.gravity_range
    if not lo <= g <= hi and not (zero_ok and g == 0.0):
        run.add("gravity_magnitude", "warn",
                f"{path} (gravity) is {format_quantity(g, 'acceleration')} ({g / 9.80665:.3g} g), outside "
                f"{lo:g} to {hi:g} m/s²" + (" (9810 is mm/s² written as m/s²)." if g > hi else "."),
                "Earth gravity is '9.81 m/s^2'; write the acceleration with its unit.", subject=path, value=g,
                limit=hi if g > hi else lo)


def _check_units(run: _Run) -> None:
    study, facts, lim = run.study, run.facts, run.limits
    size = facts.size
    if size is not None:
        lo, hi = lim.part_size_range
        if not lo <= size <= hi:
            unit = f" The STEP file was read in {facts.geometry.length_unit}." if facts.geometry is not None else ""
            guess = "millimetres read as metres?" if size > hi else "metres read as millimetres, or a micro-part?"
            run.add("part_size", "warn",
                    f"The part is {format_quantity(size, 'length', 3)} across, outside the usual range "
                    f"({format_quantity(lo, 'length')} to {format_quantity(hi, 'length')}): {guess}{unit} Every stress and "
                    "deflection scales with size, so a unit slip changes everything.",
                    "Check the geometry's length unit (re-import with the right unit if needed).",
                    value=size, limit=hi if size > hi else lo)
    for i, ld in enumerate(study.loads):
        path = f"loads[{i}]"
        if isinstance(ld, PressureLoad):
            p = abs(ld.magnitude)
            lo, hi = lim.pressure_range
            if p == 0:
                run.add("zero_load", "warn", f"{path} (pressure) is zero, so it does nothing.",
                        "Set the pressure or remove it.", subject=path)
            elif not lo <= p <= hi:
                run.add("pressure_magnitude", "warn",
                        f"{path} (pressure) is {format_quantity(p, 'pressure')}, outside the usual range "
                        f"({format_quantity(lo, 'pressure')} to {format_quantity(hi, 'pressure', 2)}). Bare numbers are Pa"
                        + (f": as MPa it would be {format_quantity(p * 1e6, 'pressure')}." if p < lo else "."),
                        "Write the pressure with its unit, e.g. '2 MPa' or '3 bar'.", subject=path, value=p,
                        limit=hi if p > hi else lo)
        elif isinstance(ld, (ForceLoad, MomentLoad)) and not any(ld.vector):
            run.add("zero_load", "warn", f"{path} ({ld.kind}) is zero, so it does nothing.", f"Set the {ld.kind} or remove it.",
                    subject=path)
        elif isinstance(ld, LinearTemperature):
            _temperature_field_range(run, path, ld)
        elif isinstance(ld, Gravity):
            _gravity_magnitude(run, path, ld.acceleration)
        elif isinstance(ld, TemperatureChange) and ld.delta == 0:
            run.add("zero_load", "warn", f"{path} (temperature change) is zero, so it does nothing.",
                    "Set the temperature change or remove it.", subject=path)
        elif isinstance(ld, TemperatureChange) and study_flags(study)["temperature_to_strain"]:
            _temperature_change_range(run, path, ld)
    if size and run.type in STRUCTURAL_TYPES:
        for i, s in enumerate(study.supports):
            moved = max((abs(v) for v in (s.ux, s.uy, s.uz) if v is not None), default=0.0) if isinstance(s, (Displacement, EdgeDisplacement)) else 0.0
            if moved > lim.prescribed_displacement_ratio * size:
                as_mm = moved * 1e-3 <= lim.prescribed_displacement_ratio * size
                run.add("displacement_magnitude", "warn",
                        f"supports[{i}] ({s.kind}) moves its {'edge' if isinstance(s, EdgeDisplacement) else 'faces'} by {format_quantity(moved, 'length')}, {moved / size:.2g} "
                        f"times the size of the part ({format_quantity(size, 'length', 3)}). A bare number is metres"
                        + (f": if {moved:g} mm was meant, write '{moved:g} mm'." if as_mm else "."),
                        "Write the displacement with its unit, e.g. '0.5 mm'.", subject=f"supports[{i}]", value=moved / size,
                        limit=lim.prescribed_displacement_ratio)
    env = _cooling_env(study)
    if env is not None:
        _gravity_magnitude(run, "environment.gravity", env.gravity, zero_ok=True)
    for i, c in enumerate(study.thermal):
        if isinstance(c, Convection):
            lo, hi = lim.film_coefficient_range
            if not lo <= c.coefficient <= hi:
                run.add("film_coefficient_range", "warn",
                        f"thermal[{i}] (convection) has a film coefficient of {format_quantity(c.coefficient, 'film')}, "
                        f"outside {lo:g} to {hi:g} W/(m²·K) (still air about 5, forced air 25 to 250, water 500 to "
                        "10000).", "Check the value and its unit.", subject=f"thermal[{i}]", value=c.coefficient,
                        limit=hi if c.coefficient > hi else lo)
        elif isinstance(c, _HEAT_INPUTS) and _solves_thermal(study) and not (c.flux if isinstance(c, HeatFluxLoad) else c.power):
            run.add("zero_load", "warn", f"thermal[{i}] ({c.kind.replace('_', ' ')}) is zero, so it does nothing.",
                    "Set the heat input or remove it.", subject=f"thermal[{i}]")
    for i, c in enumerate(study.contacts):
        lo, hi = lim.contact_conductance_range
        if c.conductance is not None and not lo <= c.conductance <= hi:
            run.add("contact_conductance_range", "warn",
                    f"contacts[{i}] ({c.kind}) has a contact conductance of {format_quantity(c.conductance, 'film')}, outside {lo:g} to "
                    f"{hi:g} W/(m²·K) (an air gap of 1 mm about 26, dry metal joints 2000 to 20000, joints with thermal grease up to "
                    "about 200000, soldered joints above that).",
                    "Check the value and its unit: it is the heat per area and per kelvin, not a resistance and not a conductivity.",
                    subject=f"contacts[{i}].conductance", value=c.conductance, limit=hi if c.conductance > hi else lo)


def _field_range(run: _Run, load: LinearTemperature) -> tuple[float, float] | None:
    """Lowest and highest temperature (K) of a linear field in its bodies; None when the bodies are not known.

    With a mesh the surface nodes give both exactly. Without one the bounding boxes do, which is exact for a gradient
    along one axis and an outer bound for others.
    """
    facts, slope = run.facts, np.asarray(load.gradient, dtype=np.float64)
    if not slope.any():
        return load.temperature, load.temperature
    ids = [b for b in facts.body_ids(load.bodies) or [] if b in facts.bodies and facts.bodies[b].lo is not None]
    if not ids:
        return None
    if facts.mesh is not None:
        mesh = facts.mesh
        rise = (mesh.nodes[np.unique(mesh.tris[np.isin(mesh.tet_body[mesh.tri_tet], ids)])] - np.asarray(load.point)) @ slope
    else:
        ends = np.array([[(facts.bodies[b].lo - load.point) * slope, (facts.bodies[b].hi - load.point) * slope] for b in ids])
        rise = np.concatenate([ends.min(axis=1).sum(axis=1), ends.max(axis=1).sum(axis=1)])
    return load.temperature + float(rise.min()), load.temperature + float(rise.max())


def _temperature_field_range(run: _Run, path: str, load: LinearTemperature) -> None:
    """Where a linear temperature field ends up inside the part; its value at the point is checked with the other temperatures."""
    lim, q, ends = run.limits, format_quantity, _field_range(run, load)
    if not study_flags(run.study)["temperature_to_strain"] or run.type == _S.MODAL or ends is None:
        return
    lo, hi = ends
    if max(abs(T - run.study.reference_temperature) for T in ends) < 1e-9:
        run.add("zero_load", "warn", f"{path} (temperature field) is the stress-free temperature {q(lo, 'temperature')} everywhere, so it strains nothing.",
                "Set the temperature the part has, or check reference_temperature.", subject=path)
        return
    said = (f"{path} (temperature field) runs from {lo:.4g} K ({q(lo, 'temperature')}) to {hi:.4g} K ({q(hi, 'temperature')}) inside the part: "
            f"{load.temperature:g} K at {format_point(load.point)}, rising by {format_vector(load.gradient, 'temperature_gradient')}")
    hint = "Check the gradient (a bare number is K/m) and the point it starts from (metres)."
    if lo < 0.0 and (run.facts.mesh is not None or np.count_nonzero(load.gradient) == 1):
        run.add("temperature_field_range", "fail", f"{said}. That is below absolute zero, which no part can reach; the solver refuses it.", hint,
                subject=f"{path}.gradient", value=float(lo), limit=0.0)
    elif any(load.gradient) and (lo < lim.cold_temperature <= load.temperature or load.temperature <= lim.temperature_range[1] < hi):
        cold = lo < lim.cold_temperature
        run.add("temperature_field_range", "warn", f"{said}. That is {'below' if cold else 'above'} {q(lim.cold_temperature if cold else lim.temperature_range[1], 'temperature')}, "
                "and the expansion and stiffness are taken as constant.", hint, subject=f"{path}.gradient", value=float(lo if cold else hi),
                limit=lim.cold_temperature if cold else lim.temperature_range[1])


def _temperature_change_range(run: _Run, path: str, load: TemperatureChange) -> None:
    """Where a uniform temperature change ends, counted from the stress-free temperature."""
    study, lim = run.study, run.limits
    start = study.reference_temperature
    celsius = load.delta - 273.15
    if load.delta > 200.0 and abs(celsius - round(celsius * 2.0) / 2.0) < 1e-6:  # 353.15: 80 degC as an absolute temperature
        run.add("temperature_change_range", "warn",
                f"{path} (temperature change) is {load.delta:g} K, which is exactly {celsius:g} °C as an absolute temperature. The field "
                f"takes the change from the stress-free temperature, so the part would end at {start + load.delta:g} K "
                f"({format_quantity(start + load.delta, 'temperature')}), not at {celsius:g} °C.",
                f"To end at {celsius:g} °C from {format_quantity(start, 'temperature')}, give a change of {load.delta - start:g} K.",
                subject=f"{path}.delta", value=float(load.delta), limit=float(load.delta - start))
        return
    if start < lim.cold_temperature:
        return  # the stress-free temperature itself is reported (temperature_plausible); the end would repeat it
    end = start + load.delta
    q = format_quantity
    said = (f"{path} (temperature change) is {load.delta:+g} K from the stress-free temperature "
            f"{q(start, 'temperature')} ({start:g} K), so the part ends at {end:g} K")
    if end < 0.0:
        run.add("temperature_change_range", "fail", f"{said}: below absolute zero, which no part can reach.",
                "Check the size and the sign of the change (a bare number is kelvin, and a step of 1 degC is 1 K). If the part "
                "starts hotter than that, set reference_temperature.", subject=f"{path}.delta", value=float(end), limit=0.0)
    elif end < lim.cold_temperature or end > lim.temperature_range[1]:
        cold = end < lim.cold_temperature
        run.add("temperature_change_range", "warn",
                f"{said} ({q(end, 'temperature')}), {'below' if cold else 'above'} "
                f"{q(lim.cold_temperature if cold else lim.temperature_range[1], 'temperature')}. The thermal expansion and the "
                "stiffness are taken as constant, and both change over such a range.",
                "Check the size and the sign of the change. If it is meant, use an expansion coefficient averaged over the "
                "range.", subject=f"{path}.delta", value=float(end),
                limit=lim.cold_temperature if cold else lim.temperature_range[1])


# ------------------------------------------------------------------------------------------- the engine
#: Cells of the runner's table that speak of this installation, not of the study.
_NOT_THE_STUDY = frozenset({"ccx_not_installed"})


def _refused_by_ccx(study: StudySpec) -> tuple[dict[str, str], list[str]]:
    """Inputs CalculiX does not take, by name, and what it cannot do with the others; both from its own lists."""
    solve, steps = _optional("fea.ccx.solve"), _optional("fea.ccx.steps_nonlinear")
    handled = getattr(solve, "HANDLED_INPUTS", None)
    unread = {n: text for n, text in added_inputs(study).items() if n not in handled} if handled is not None else {}
    refused = getattr(steps, "refused_inputs", None)
    return unread, list(refused(study)) if refused is not None and StudyType(study.type) in NONLINEAR_TYPES else []


def _refused_in_house(study: StudySpec) -> tuple[dict[str, str], list[str]]:
    """Inputs the in-house linear runner of this study type does not use, by name, from its own list
    (``fea.studies.run._linear_inputs``). Nothing for the other in-house engines: their ``supported`` says it in words."""
    runner, kind = _optional("fea.studies.run"), StudyType(study.type)
    used = getattr(runner, "_linear_inputs", None)
    if used is None or kind not in runner.INHOUSE_LINEAR_TYPES:
        return {}, []
    return {n: text for n, text in added_inputs(study).items() if n not in used(kind)}, []


def _input_path(study: StudySpec, names: Mapping[str, str], reason: str) -> str:
    """The field a refusal speaks of: from the name of the input, else from the words of the reason."""
    for name in names:
        group, _, kind = name.partition(".")
        if group in ("loads", "supports"):
            return next(f"{group}[{i}]" for i, x in enumerate(getattr(study, group)) if x.kind == kind)
        if name == "thermal.view_factor":
            return next(f"thermal[{i}].view_factor" for i, c in enumerate(study.thermal) if isinstance(c, Radiation) and c.view_factor != 1.0)
        if name == "contacts.conductance":
            return next(f"contacts[{i}].conductance" for i, c in enumerate(study.contacts) if c.conductance is not None)
        return name
    if m := re.search(r"\b(load|support|contact) (\d+)\b", reason):
        return f"{m[1]}s[{m[2]}]"
    if not names:  # an input the engine knows but cannot use in this study: its kind is in the words
        spoken = {n: text for n, text in added_inputs(study).items() if n.partition(".")[2] and re.search(rf"\b{n.partition('.')[2].split('_')[0]}\b", reason)
                  and n.startswith(("loads.", "supports."))}
        if spoken:
            return _input_path(study, spoken, reason)
    if m := re.search(r"\b(?:nonlinear|transient|solver|initial_velocity|rigid_walls|general_contact)(?:\.\w+)+", reason):
        return m[0]
    return "solver.backend"


def _backend_cells(run: _Run) -> tuple[Mapping[str, Any], list[str]] | None:
    """What the runner says of each backend for this study, and the backends it would try, in its order. None: it cannot be asked."""
    study, t = run.study, run.type
    asked = study.solver.backend
    if t in _EVENTS and study.transient is None:
        return None  # time_options_present
    runner = _optional("fea.studies.run")
    if runner is None:
        return None
    table = {b: m for b, m in run.facts.material_by_body.items() if m is not None}
    try:
        cells = runner.supported(study, None, table or None)[t.value]
    except FeaError as exc:
        log.warning("preflight does not know which engine can run this study: %s", exc)
        return None
    row = runner.AUTO_BACKEND[t]
    if run.scheme == "explicit":
        row = runner.AUTO_BACKEND_EXPLICIT.get(t, row)
    return cells, [name for name in (row if asked == "auto" else (asked,)) if name in cells]


def _check_backend(run: _Run) -> None:
    """Whether the engine this study would run on can do it, asked of the engines themselves (``fea.studies.run.supported``
    and their own lists of inputs), so that nothing here has to change when an engine learns an input.

    Only for a study that uses one of ``added_inputs``: those are the ones an engine may leave out without a word, and
    the field to change is known. A study without them that no engine takes is refused by the runner itself before
    the solve, in its own words, and the study command shows that (``solver_cannot_run``); saying it here too would give
    one cause twice. The mesh is not passed on: what depends on it takes seconds on a big mesh, and the runner asks again.
    """
    study, t = run.study, run.type
    asked = study.solver.backend
    if not added_inputs(study):
        return
    if run.backends is None:
        return
    cells, order = run.backends
    runner, table = _optional("fea.studies.run"), {b: m for b, m in run.facts.material_by_body.items() if m is not None}
    chosen = next((name for name in order if cells[name].status == "yes"), order[0] if order else None)
    if chosen is None or cells[chosen].status == "pending" or cells[chosen].code in _NOT_THE_STUDY:
        return
    label = {"inhouse": "the in-house solver", "ccx": "CalculiX"}
    # The in-house engines judge every added input in their own ``supported`` (``cells``); the linear ones have a list of
    # the inputs they use, so the field can be named.
    refuse = {"inhouse": _refused_in_house, "ccx": _refused_by_ccx}

    def reasons(name: str) -> tuple[dict[str, str], list[str]]:
        cell = cells[name]
        if cell.status == "yes" or cell.code in ("input_not_supported", "ccx_input_not_supported"):
            named = refuse[name](study)  # when it is an input the engine does not take, name the field and not the backend
            if cell.status == "yes" or named != ({}, []):
                return named
        return {}, [cell.reason]

    unread, why = reasons(chosen)
    if not unread and not why:
        return
    # the table was asked without the mesh: where the heat solver is known to refuse a contact, it is no way out
    closed = t is _S.THERMAL and any(problem is not None for problem, _ in run.heat_contacts)
    others = [name for name in cells if name != chosen and cells[name].status == "yes" and reasons(name) == ({}, [])
              and not (closed and name == "inhouse")]
    said = "; ".join([f"it does not take {', '.join(unread.values())}"] * bool(unread) + why)
    scheme = ""
    if not others and study.transient is not None and study.transient.scheme != "explicit" and t in runner.AUTO_BACKEND_EXPLICIT:
        other = study.model_copy(update={"transient": study.transient.model_copy(update={"scheme": "explicit"})})
        try:
            able = runner.supported(other, None, table or None)[t.value]
            scheme = next((n for n in able if able[n].status == "yes" and refuse[n](other) == ({}, []) and asked in ("auto", n)), "")
        except FeaError as exc:
            log.warning("preflight could not ask about the explicit scheme: %s", exc)
    run.add("backend_support", "fail",
            f"This {t.value} study would run on {label.get(chosen, chosen)}"
            + ("" if asked == chosen else " (solver.backend is 'auto')") + f", which cannot do it as asked: {said}."
            + "".join(f" {label.get(n, n).capitalize() if n == 'inhouse' else label.get(n, n)} was passed over: {cells[n].reason}."
                      for n in order[: order.index(chosen)] if not scheme),
            (f"Set solver.backend to '{others[0]}', which takes this study, or change the input." if others else
             "The in-house solver takes this input, but it refuses a contact of this study as it is: see the finding on that "
             "contact, change it, and then set solver.backend to 'inhouse'." if closed else
             f"Set transient.scheme to 'explicit': {label.get(scheme, scheme)} takes this study then. Or remove the input." if scheme else
             _sentence(cells[chosen].hint) if cells[chosen].status != "yes" and cells[chosen].hint and asked != "auto" else
             "Remove or change that input: no engine here can do it in this study as it stands."),
            subject=_input_path(study, unread, said))


# ------------------------------------------------------------------------------------------------ mesh
def _check_mesh(run: _Run) -> None:
    facts, lim, study = run.facts, run.limits, run.study
    mesh = facts.mesh
    if mesh is None:
        return
    coarse = []
    for key, items in (("supports", study.supports), ("loads", study.loads), ("thermal", study.thermal)):
        for i, it in enumerate(items):
            if hasattr(it, "faces"):
                for f in run.ids(it.faces):
                    n = facts.face(f).n_tris or 0
                    if 0 < n < lim.min_face_triangles:
                        coarse.append((n, f, f"{key}[{i}]"))
    if coarse:
        n, f, path = min(coarse)
        run.add("face_mesh_density", "warn",
                f"{len({c[1] for c in coarse})} loaded or supported face(s) have fewer than {lim.min_face_triangles} "
                f"triangles; the coarsest is face {f} ({path}) with {n}. The load or support is spread over too few nodes, "
                "and stresses near it are coarse.",
                f"Add a local mesh size on face {f} (mesh.refinements), or lower the element size.",
                subject=path, faces=sorted({c[1] for c in coarse}), value=float(n), limit=float(lim.min_face_triangles))
    _mesh_quality(run, mesh)
    if run.type in STRUCTURAL_TYPES:
        _wall_elements(run, mesh)
    if run.type in STRESS_TYPES:
        _sharp_corners(run, mesh)
    tr = study.transient
    mats = facts.materials_in_use()
    if run.type == _S.DYNAMIC and tr is not None and tr.scheme == "explicit" and mats:
        height = _smallest_height(mesh, facts.corner_volumes)
        speed = max(math.sqrt(m.youngs_modulus * (1 - m.poisson_ratio)
                              / (m.density * (1 + m.poisson_ratio) * (1 - 2 * m.poisson_ratio))) for m in mats)
        dt = lim.explicit_step_factor * height / speed
        n = tr.duration / dt
        if _slow_on_ccx(run, mesh, n, dt, height, speed):
            pass  # the same cause, said with its time and the way round it
        elif n > lim.explicit_max_increments:
            run.add("explicit_step_count", "warn",
                    f"An explicit run of {format_quantity(tr.duration, 'time')} needs about {n:.2g} time increments: the "
                    f"stable step is about {lim.explicit_step_factor:g} × h / c = {format_quantity(dt, 'time', 2)} (smallest "
                    f"element height {format_quantity(height, 'length', 2)}, wave speed {speed:.0f} m/s).",
                    "Shorten the event, coarsen the smallest elements, or use the implicit scheme for slow events.",
                    subject="transient", value=n, limit=lim.explicit_max_increments)


def _slow_on_ccx(run: _Run, mesh: Mesh, increments: float, dt: float, height: float, speed: float) -> bool:
    """An explicit event with a contact that would run on CalculiX: how many increments and how long, from the smallest
    element, the wave speed and the duration, and the way to the in-house GPU engine. True when it was said."""
    study, lim, q = run.study, run.limits, format_quantity
    if not study.contacts or run.engine != "ccx":
        return False
    steps = increments / lim.ccx_contact_step_factor
    seconds = steps * mesh.n_tets * lim.ccx_explicit_seconds
    if seconds <= lim.ccx_explicit_time_max:
        return False
    cell = run.backends[0].get("inhouse") if run.backends is not None else None
    if cell is None:
        way = "Shorten the event or coarsen the smallest elements."
    elif cell.status == "yes":
        way = ("Set solver.backend to 'auto' or 'inhouse': the in-house explicit engine takes this study and steps it on the GPU "
               "(the measured case took 18 s there). Or shorten the event.")
    elif "nonlinear.pressure = 'dead'" in cell.reason:
        way = ("Set nonlinear.pressure to 'dead' (the pressure keeps its first direction and area): the in-house explicit engine "
               "then runs the study on the GPU (the measured case took 18 s there). Or shorten the event.")
    else:
        way = (f"The in-house explicit engine, which steps on the GPU, was passed over: {cell.reason}. "
               + (f"{_sentence(cell.hint)} " if cell.hint else "") + "Or shorten the event, or coarsen the smallest elements.")
    run.add("explicit_run_time", "warn",
            f"This explicit event of {q(study.transient.duration, 'time')} would run on CalculiX"
            + ("" if study.solver.backend == "ccx" else " (solver.backend is 'auto')") + f" and may take {_how_long(seconds)}: about "
            f"{steps:.2g} time increments at about {q(mesh.n_tets * lim.ccx_explicit_seconds, 'time', 2)} each. The stable step is about "
            f"{lim.explicit_step_factor:g} × h / c = {q(dt, 'time', 2)} (smallest element height {q(height, 'length', 2)}, wave speed "
            f"{speed:.0f} m/s), and CalculiX cuts it to about {lim.ccx_contact_step_factor:g} of that for a contact; the time of an "
            f"increment is from one measured run ({lim.ccx_explicit_seconds:g} s per element, 8 processor threads).",
            way, subject="transient", value=float(seconds), limit=float(lim.ccx_explicit_time_max))
    return True


def _smallest_height(mesh: Mesh, volumes: np.ndarray, block: int = 65536) -> float:
    """Smallest height of any element, m: 3 V over its largest face. In blocks that fit the processor's cache."""
    smallest = math.inf
    for start in range(0, mesh.n_tets, block):
        x = mesh.nodes[mesh.tets[start: start + block, :4]]
        largest = np.zeros(len(x))  # twice the area, squared
        for i, j, k in TET_FACES[:, :3]:
            u, v = x[:, j] - x[:, i], x[:, k] - x[:, i]
            n = (u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2], u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            np.maximum(largest, n[0] ** 2 + n[1] ** 2 + n[2] ** 2, out=largest)
        smallest = min(smallest, float((6.0 * np.abs(volumes[start: start + block]) / np.sqrt(largest)).min()))
    return smallest


def _optional(module: str) -> ModuleType | None:
    """Another engine's module, or None when it cannot be imported (its check is then skipped)."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        log.warning("preflight skips the checks of %s: %s", module, exc)
        return None


def _stored_gate(run: _Run, mesh: Mesh) -> list[Check] | None:
    """The quality gate the caller passed, or None when there is none to trust (it is then worked out).

    A report must be of this mesh (the same numbers of nodes, elements and surface triangles, and the same area on
    every face) and judged with the default limits: a gate with looser ones would hide a warning. In every form the
    verdict on inverted elements (``mesh.jacobian``) must be among the checks.
    """
    given = run.mesh_checks
    if given is None:
        return None
    if isinstance(given, BaseModel):
        given = given.model_dump()
    why = ""
    if isinstance(given, Mapping):
        quality = _optional("fea.mesh.quality")
        limits = quality.QualityThresholds().model_dump() if quality is not None else None
        if any(given.get(key) != n for key, n in (("n_nodes", mesh.n_nodes), ("n_tets", mesh.n_tets), ("n_tris", mesh.n_tris))):
            why = "it is of another mesh (the counts differ)"
        elif given.get("thresholds") != limits:
            why = "it was judged with other limits than the default ones"
        elif not run.facts.has_face_areas({row.get("face"): row.get("area") for row in given.get("faces") or [] if isinstance(row, Mapping)}):
            why = "it is of another mesh (the face areas differ)"
        given = given.get("checks")
    checks: list[Check] = []
    if not why:
        try:
            checks = [c if isinstance(c, Check) else Check.model_validate(c) for c in given or []]
        except (ValidationError, TypeError) as exc:
            why = f"it cannot be read ({type(exc).__name__})"
        else:
            if not any(c.name in ("mesh.jacobian", "mesh.elements") for c in checks):
                why = "it does not say whether elements are inverted"
    if why:
        log.info("the stored mesh quality report was not used: %s", why)
        return None
    return checks


def _mesh_quality(run: _Run, mesh: Mesh) -> None:
    """The mesh engine's own quality gate: its failures and warnings, and its pass on element validity."""
    found = _stored_gate(run, mesh)
    if found is None:
        quality = _optional("fea.mesh.quality")
        if quality is None:
            return
        found = quality.quality_checks(mesh)
    for c in found:
        if c.status == "pass" and c.name != "mesh.jacobian":
            continue
        hint = ""
        if c.status == "fail":
            hint = ("Remesh: use a smaller element size near these elements, or straight-sided elements (mesh.curved = "
                    "false). An element turned inside out makes the results meaningless.")
        elif c.status == "warn":
            hint = ("Use a smaller element size there. The run can go ahead when these elements are far from the stresses "
                    "you read.")
        run.out.append(PreflightCheck(**c.model_dump(), hint=hint, final=c.status == "fail"))


def _tagged_surface(mesh: Mesh, body: int, volume: float) -> np.ndarray | None:
    """The element sides (4 * element + side) the mesh lists for this body, when they are its whole surface; else None.

    They are when they close (no net area) and enclose the volume of the body's elements. A body that shares nodes
    with another one usually fails this: the shared side is listed for one of the two only.
    """
    own = mesh.tet_body[mesh.tri_tet] == body
    sides = np.sort(mesh.tri_tet[own].astype(np.int64) * 4 + mesh.tri_local[own])
    if not len(sides) or volume <= 0.0:
        return None
    x = mesh.nodes[mesh.tets[sides // 4][np.arange(len(sides))[:, None], TET_FACES[sides % 4, :3]]]
    x = x - x[0, 0]
    normal = 0.5 * np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    area = float(np.linalg.norm(normal, axis=1).sum())
    enclosed = float(np.einsum("ij,ij->", x[:, 0], normal)) / 3.0
    closed = float(np.linalg.norm(normal.sum(axis=0))) <= 1e-9 * area and abs(enclosed - volume) <= 1e-9 * volume
    return sides if closed else None


def _body_surface(mesh: Mesh, body: int, face_of: np.ndarray, volume: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed outward surface of one body: (corner triangles, their tetrahedra, CAD face ids or 0).

    ``volume`` is the sum of the volumes of the body's elements; with it the mesh's own surface triangles are used
    when they prove to be the whole surface, which saves matching every element side of the body.
    """
    sides = _tagged_surface(mesh, body, volume)
    if sides is not None:
        tet, local = sides // 4, sides % 4
        return mesh.tets[tet][np.arange(len(sides))[:, None], TET_FACES[local, :3]], tet, face_of[tet, local]
    tets = np.flatnonzero(mesh.tet_body == body)
    tris = mesh.tets[tets][:, TET_FACES[:, :3]].reshape(-1, 3)
    key = np.sort(tris, axis=1)
    if mesh.n_nodes < 2**21:  # three node numbers fit in one 64-bit key: one sort instead of three (a second at a million elements)
        packed = (key[:, 0].astype(np.int64) << 42) | (key[:, 1].astype(np.int64) << 21) | key[:, 2].astype(np.int64)
        order = np.argsort(packed, kind="stable")
        same = packed[order][1:] == packed[order][:-1]
    else:
        order = np.lexsort(key.T)
        same = (key[order][1:] == key[order][:-1]).all(axis=1)
    alone = order[~(np.r_[False, same] | np.r_[same, False])]
    alone.sort()
    tet, local = tets[alone // 4], alone % 4
    return tris[alone], tet, face_of[tet, local]


def _wall_elements(run: _Run, mesh: Mesh) -> None:
    """Elements through the wall that has the fewest, by ``fea.studies.evidence.wall_layers``: the mesh answer and the confidence card
    count with it too, so all three give one number."""
    evidence, gates, lim = _optional("fea.studies.evidence"), _optional("fea.studies.gates"), run.limits
    if evidence is None or gates is None:
        return
    face_of = np.zeros((mesh.n_tets, 4), dtype=np.int32)
    face_of[mesh.tri_tet, mesh.tri_local] = mesh.tri_face
    bodies = [int(b) for b in mesh.body_ids()]
    signed = run.facts.corner_volumes
    volumes = np.bincount(mesh.tet_body, signed, minlength=max(bodies) + 1)
    defaults = gates.GateDefaults(thin_area_fraction=lim.thin_area_fraction)
    worst = None
    for body in bodies:
        # the surface of a single body in the order of the mesh, as the card takes it: which of two equal walls is named depends on it
        tris, tet, faces = (mesh.tris[:, :3], mesh.tri_tet, mesh.tri_face) if len(bodies) == 1 else _body_surface(mesh, body, face_of, float(volumes[body]))
        try:
            wall = evidence.wall_layers(mesh.nodes, tris, np.abs(signed[tet]), defaults=defaults)
        except FeaError as exc:
            run.add("elements_through_thickness", "info",
                    f"The wall thickness of {_who([body], len(bodies))} could not be measured ({exc.message}), so the number "
                    "of elements through its walls is unknown.")
            continue
        if wall is not None and (worst is None or (wall.layers, wall.measured) < (worst[0].layers, worst[0].measured)):
            worst = (wall, body, mesh.nodes[tris[wall.triangle]].mean(axis=0), sorted({int(f) for f in faces[wall.region]} - {0}))
    if worst is None or worst[0].layers >= lim.min_elements_through_thickness:
        return
    wall, body, point, faces = worst
    n, thick = wall.layers, format_quantity(wall.thickness, "length", 3)
    where = f" on {faces_text(faces)}" if faces else ""
    run.add("elements_through_thickness", "warn",
            f"A wall about {thick} thick{where} of {_who([body], len(bodies))} (near {format_point(point, 3)}) has {n:g} "
            f"element{'' if n == 1 else 's'} through it (wall / element height {format_quantity(wall.element_height, 'length', 3)} = {wall.measured:.2g}); "
            f"at least {lim.min_elements_through_thickness:g} are suggested. "
            "If this wall bends, its stress will be coarse; a wall loaded only in its own plane is fine with one.",
            f"Mesh again with elements_through_thickness {math.ceil(lim.min_elements_through_thickness)} and the wall_thickness that mesh.thickness measures "
            "(mesh.extra.wall_thickness in a study), or with a smaller element size on these faces (mesh.refinements). elements_through_thickness "
            "alone counts from an estimate, the average over the body, and can miss a thin wall on a thick part.",
            faces=faces, value=n, limit=lim.min_elements_through_thickness)


def _sharp_corners(run: _Run, mesh: Mesh) -> None:
    """Sharp inside corners: elastic stress has no finite peak there, which matters most between load and support."""
    error = _optional("fea.fem.error")
    if error is None:
        return
    nodes = error.reentrant_edge_nodes(mesh, angle_deg=run.limits.sharp_corner_angle)
    if not len(nodes):
        return
    hit = np.zeros(mesh.n_nodes, dtype=bool)
    hit[nodes] = True
    points = mesh.nodes[nodes]
    # on the load path: the corner projects between the centre of a support and the point where a load acts
    study = run.study
    supports = [centre for _, _, centre in _support_centres(run)]
    loads = [f.point for f in (*_forces(run), *_couples(run))]
    between = np.zeros(len(points), dtype=bool)
    for a in supports:
        for b in loads:
            if a is None or b is None or not np.any(b - a):
                continue
            along = (points - a) @ (b - a) / float((b - a) @ (b - a))
            between |= (along >= 0.0) & (along <= 1.0)
    heated = study_flags(study)["temperature_to_strain"]
    if heated:
        between[:] = True
    chosen = nodes[between] if between.any() else nodes
    near = np.zeros(mesh.n_nodes, dtype=bool)
    near[chosen] = True
    edges = np.stack([mesh.tris[:, [0, 3, 1]], mesh.tris[:, [1, 4, 2]], mesh.tris[:, [2, 5, 0]]], axis=1)
    touching = (near[edges].all(axis=2)).any(axis=1)
    faces = sorted({int(f) for f in mesh.tri_face[touching]})
    centre = mesh.nodes[chosen].mean(axis=0)
    point = mesh.nodes[chosen[np.argmin(np.linalg.norm(mesh.nodes[chosen] - centre, axis=1))]]
    on_path = bool(between.any())
    place = ("where temperature changes strain the part" if heated else "between the supports and the loads") if on_path else (
        "away from the line between supports and loads")
    run.add("sharp_inside_corner", "warn" if on_path else "info",
            f"The model has a sharp inside corner {place}, at the edges of {faces_text(faces)} (near "
            f"{format_point(point, 3)}). Elastic stress has no finite peak at such a corner: it keeps rising as the mesh is "
            "refined, so a peak stress read there means nothing. Displacements are not affected.",
            "Model the real fillet radius if the stress there matters; otherwise read the stress a short distance away.",
            faces=faces, value=float(len(chosen)))
