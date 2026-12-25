"""The study specification: what to simulate, on what, with which assumptions.

One ``StudySpec`` describes any study type. It is plain data (JSON-safe), so MCP, HTTP and the CLI
all send the same thing. Selectors are resolved to face and body ids before any solver sees the spec
(``resolve_study``); solvers may assume every selector is ``by: "id"``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from fea.core.errors import NotSupportedError
from fea.core.geometry import BodiesAll, BodiesById, BodySelector, EdgeSelector, FacesById, FaceSelector
from fea.core.materials import Material, OneLine
from fea.core.units import (
    AccelerationVector,
    Direction,
    FilmCoefficient,
    ForceVector,
    Frequency,
    HeatFlux,
    Length,
    Moment,
    Point,
    Power,
    Temperature,
    TemperatureDelta,
    Time,
    VelocityVector,
    _quantity,
)
from fea.core.workspace import is_id

SCHEMA_VERSION = 1

#: Longest name of a study, in characters: the limit the name of a part has.
STUDY_NAME_MAX = 120
#: K. The warmest that the fluid around a cooled part, or what the part radiates to, can be given. No solid part is left above it
#: (tungsten melts at 3695 K), so a larger number is a slip; 1e30 made the checks before a run stop with an error.
COOLING_TEMPERATURE_MAX = 4000.0

AngularVelocity = _quantity("rad/s", "3000 rpm")
#: The pressure of the air around a part.
AirPressure = _quantity("Pa", "101.3 kPa")
#: The pressure of a load. ``Pressure`` shows a stiffness as its example ('200 GPa'), which no load is.
LoadPressure = _quantity("Pa", "2 MPa")
TemperatureGradient = _quantity("K/m", "5 K/mm", delta=True)
#: The heat a joint between two parts passes. ``FilmCoefficient`` shows a film of still air as its example ('25 W/(m^2*K)').
ContactConductance = _quantity("W/(m^2*K)", "5000 W/(m^2*K)")
MomentVector = tuple[Moment, Moment, Moment]
AngularVelocityVector = tuple[AngularVelocity, AngularVelocity, AngularVelocity]
GradientVector = tuple[TemperatureGradient, TemperatureGradient, TemperatureGradient]


def _added(default: Any, **kwargs: Any) -> Any:
    """A field added after studies were already stored: left out of a dump while it holds its default.

    So a study that does not use it dumps to the same bytes as before, and every id made from a dump stays the
    same. Read such a field from the model, never by key from the dumped dict.
    """
    if default == []:
        return Field(default_factory=list, exclude_if=lambda v: not v, **kwargs)
    return Field(default=default, exclude_if=lambda v: v == default, **kwargs)


def _coolable(kelvin: float) -> float:
    """Refuse a temperature around a cooled part that no part could be in."""
    if kelvin > COOLING_TEMPERATURE_MAX:
        raise ValueError(f"{kelvin:g} K is above {COOLING_TEMPERATURE_MAX:g} K, where no solid part is left to cool (tungsten melts at "
                         "3695 K); check the value and its unit: a bare number is kelvin")
    return kelvin


#: The temperature of the fluid around a cooled part, or of what the part radiates to.
CoolingTemperature = Annotated[Temperature, AfterValidator(_coolable)]


def _result_id(value: str) -> str:
    """Refuse a text that is not the id of a stored result as the store writes it. So a space after the id or a path is
    named when the study is written, with its field, and not when the run looks for the result."""
    if is_id(value):
        return value
    written = value.strip().lower()
    if is_id(written):
        raise ValueError(f"{value!r} is not the id of a result: an id is written in lower case, with nothing around it; write '{written}'")
    raise ValueError(f"{value!r} is not the id of a result: ids look like 'res_3f9a1c2b7d', and results.list shows the stored ones")


#: The id of a stored result, checked when the study is written.
ResultId = Annotated[str, AfterValidator(_result_id)]


def _units(text: str, unit: str, example: str) -> str:
    """The description of a quantity field: what it is, then the sentence about units that every quantity carries (the
    messages about a wrong unit are read from that sentence, and a description of the field takes its place)."""
    return f"{text} A number in {unit}, or text with units such as '{example}'."


def _describe_extra(schema: dict[str, Any]) -> None:
    """Put the keys of ``solver.extra`` into its JSON schema, from the engines' own tables. It runs when a schema is
    made, never when this module is imported, and loads nothing heavy."""
    from fea.studies.extras import ABOUT, json_properties

    schema["description"], schema["properties"] = ABOUT, json_properties()


class StudyType(StrEnum):
    STATIC = "static"
    MODAL = "modal"
    BUCKLING = "buckling"
    THERMAL = "thermal"
    THERMAL_STRESS = "thermal_stress"
    NONLINEAR_STATIC = "nonlinear_static"
    QUASI_STATIC = "quasi_static"
    DYNAMIC = "dynamic"
    ELECTRONICS_COOLING = "electronics_cooling"


class _Model(BaseModel):
    # NaN and infinity are refused in every number: NaN compares false with everything, so no range check
    # (here, in preflight or in a solver) would catch it later.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# ------------------------------------------------------------------- supports
class Fixed(_Model):
    """All three displacements are zero on these faces."""

    kind: Literal["fixed"] = "fixed"
    faces: FaceSelector


class Displacement(_Model):
    """Prescribed displacement components on faces; ``None`` leaves that direction free."""

    kind: Literal["displacement"] = "displacement"
    faces: FaceSelector
    ux: Length | None = None
    uy: Length | None = None
    uz: Length | None = None
    amplitude: str | None = None


class Frictionless(_Model):
    """Zero displacement normal to planar faces (a sliding or symmetry support)."""

    kind: Literal["frictionless"] = "frictionless"
    faces: FaceSelector


class EdgeDisplacement(_Model):
    """Prescribed displacement components along edges; ``None`` leaves that direction free, 0 holds it.

    Every node on the edge is held, mid nodes included; the faces beside it stay free. An edge has no width, so in
    a solid the stress beside it grows without limit as the mesh is refined, and the displacement of a loaded part
    drifts slowly with it: read stresses away from the edge.
    """

    kind: Literal["edge_displacement"] = "edge_displacement"
    edges: EdgeSelector
    ux: Length | None = None
    uy: Length | None = None
    uz: Length | None = None
    amplitude: str | None = None

    @model_validator(mode="after")
    def _check(self) -> EdgeDisplacement:
        if self.ux is None and self.uy is None and self.uz is None:
            raise ValueError("give at least one of ux, uy and uz: a support that holds nothing has no effect")
        return self


Support = Annotated[Fixed | Displacement | Frictionless | EdgeDisplacement, Field(discriminator="kind")]


# ---------------------------------------------------------------------- loads
class ForceLoad(_Model):
    """A total force vector spread as a uniform traction over the faces."""

    kind: Literal["force"] = "force"
    faces: FaceSelector
    vector: ForceVector
    amplitude: str | None = None


class PressureLoad(_Model):
    """A pressure normal to the faces; positive pushes into the body."""

    kind: Literal["pressure"] = "pressure"
    faces: FaceSelector
    magnitude: LoadPressure
    amplitude: str | None = None


class MomentLoad(_Model):
    """A total moment (a pure couple, no net force) on the faces taken together, by the right-hand rule.

    It is spread as the traction ``t = w x (x - c)`` over the undeformed faces, with ``c`` their common area
    centroid and ``w`` chosen so that the traction adds up to ``vector``. Of all tractions with that moment and no
    net force this one is the smallest in the mean square; on the end of a beam it is the linear bending stress, and
    on a round shaft the exact torsion stress. The faces stay free to warp and deform: this is not a rigid plate.
    There is no point to give, because a couple has the same moment about every point.
    With large deformation on, the couple keeps its size and direction while the faces turn; an engine that can
    only hold nodal forces fixed must refuse that.
    """

    kind: Literal["moment"] = "moment"
    faces: FaceSelector
    vector: MomentVector
    amplitude: str | None = None


class Gravity(_Model):
    """A uniform acceleration on every body. In a dynamic event it acts in full from time zero unless an
    ``amplitude`` says otherwise."""

    kind: Literal["gravity"] = "gravity"
    acceleration: AccelerationVector = (0.0, 0.0, -9.80665)
    amplitude: str | None = None


class TemperatureChange(_Model):
    """A uniform temperature change of bodies from their stress-free state."""

    kind: Literal["temperature_change"] = "temperature_change"
    bodies: BodySelector = Field(default_factory=BodiesAll)
    delta: TemperatureDelta
    amplitude: str | None = None  # scales ``delta`` over time


class LinearTemperature(_Model):
    """A known temperature that varies linearly in space: ``temperature`` at ``point``, plus ``gradient`` times the
    distance from it. The bodies strain by expansion times (T - ``StudySpec.reference_temperature``)."""

    kind: Literal["temperature_linear"] = "temperature_linear"
    bodies: BodySelector = Field(default_factory=BodiesAll)
    point: Point = (0.0, 0.0, 0.0)
    temperature: Temperature  # at ``point``, absolute
    gradient: GradientVector = (0.0, 0.0, 0.0)
    amplitude: str | None = None  # scales T - reference_temperature over time


class TemperatureFromResult(_Model):
    """The temperatures of a finished thermal result on the same mesh, as a load of a structural study.

    The bodies strain by expansion times (T - ``StudySpec.reference_temperature``). A thermal_stress study says the
    same with ``temperature_from``; this load is for the other structural studies.
    """

    kind: Literal["temperature_result"] = "temperature_result"
    result_id: ResultId = Field(min_length=1)
    time: Time | None = None  # linear between the stored steps around it; None = the last step
    bodies: BodySelector = Field(default_factory=BodiesAll)
    amplitude: str | None = None  # scales T - reference_temperature over time


Load = Annotated[
    ForceLoad | PressureLoad | MomentLoad | Gravity | TemperatureChange | LinearTemperature | TemperatureFromResult,
    Field(discriminator="kind"),
]
#: Loads that give a temperature at every node instead of one change per body.
TEMPERATURE_FIELD_LOADS = (LinearTemperature, TemperatureFromResult)


# ------------------------------------------------------- thermal conditions
class FixedTemperature(_Model):
    kind: Literal["fixed_temperature"] = "fixed_temperature"
    faces: FaceSelector
    temperature: Temperature


class HeatFlow(_Model):
    """A total power into the body, spread uniformly over the faces."""

    kind: Literal["heat_flow"] = "heat_flow"
    faces: FaceSelector
    power: Power  # positive enters the body
    amplitude: str | None = None  # scales ``power`` over time


class HeatFluxLoad(_Model):
    """A heat flux through faces. Positive ``flux`` enters the body."""

    kind: Literal["heat_flux"] = "heat_flux"
    faces: FaceSelector
    flux: HeatFlux
    amplitude: str | None = None  # scales ``flux`` over time


class Convection(_Model):
    kind: Literal["convection"] = "convection"
    faces: FaceSelector
    coefficient: FilmCoefficient
    ambient_temperature: Temperature

    @model_validator(mode="after")
    def _check(self) -> Convection:
        if self.coefficient < 0:
            raise ValueError("coefficient must not be negative: it would heat a face that is warmer than the surroundings")
        return self


class Radiation(_Model):
    kind: Literal["radiation"] = "radiation"
    faces: FaceSelector
    emissivity: float = Field(gt=0.0, le=1.0, description=(
        "Emissivity of the faces, above 0 and up to 1: the share of ideal black-body radiation they give off. About 0.9 for paint, "
        "anodised metal and plastics, below 0.1 for bare polished metal."))
    ambient_temperature: Temperature = Field(description=_units(
        "Temperature of the surroundings the faces radiate to (walls, an enclosure). A cooling environment calls the same thing "
        "environment.surroundings_temperature.", "K", "25 degC"))
    #: Share of what the faces see that is the surroundings. The rest is taken to be surfaces at the faces' own
    #: temperature with the same emissivity, which give back what they receive (the sides of a gap between fins).
    view_factor: float = _added(1.0, gt=0.0, le=1.0)

    @property
    def effective_emissivity(self) -> float:
        """The emissivity a solver applies: ``1 / ((1 - e)/e + 1/F)``, and exactly ``emissivity`` when F is 1."""
        if self.view_factor == 1.0:
            return self.emissivity
        return 1.0 / ((1.0 - self.emissivity) / self.emissivity + 1.0 / self.view_factor)


class InternalHeat(_Model):
    """A total power generated uniformly inside the selected bodies."""

    kind: Literal["internal_heat"] = "internal_heat"
    bodies: BodySelector = Field(default_factory=BodiesAll)
    power: Power
    amplitude: str | None = None  # scales ``power`` over time


ThermalCondition = Annotated[
    FixedTemperature | HeatFlow | HeatFluxLoad | Convection | Radiation | InternalHeat, Field(discriminator="kind")
]


# ------------------------------------------------------------------- contact
class Contact(_Model):
    """An interaction between two face sets of different bodies."""

    kind: Literal["bonded", "frictionless", "frictional"] = Field(default="bonded", description=(
        "bonded: the faces move together; frictionless: they can part and slide freely; frictional: they can part and slide against 'friction'. Default: bonded."))
    faces_a: FaceSelector = Field(description="Faces of the one body that touch faces_b.")
    faces_b: FaceSelector = Field(description="Faces of the other body.")
    friction: float = Field(default=0.0, ge=0.0, description="Coulomb coefficient, for kind 'frictional' only (dry metals: 0.1 to 0.8). Default: 0.")
    #: Thermal contact conductance: 1 over the contact resistance of the joint. None: a bonded contact is perfect
    #: thermal contact; a contact that can part has no perfect contact, and the heat solvers refuse it until this is given.
    conductance: ContactConductance | None = _added(None, gt=0.0, description=_units(
        "Heat that crosses the contact per area and per kelvin of temperature difference between its two sides (1 over the contact "
        "resistance), in thermal and electronics_cooling studies. A thermal_stress study accepts the field and every solver refuses "
        "it by name for now. Default: none. A bonded contact is then perfect thermal contact; a frictionless or frictional one must "
        "give it.", "W/(m^2*K)", "5000 W/(m^2*K)"))


# ------------------------------------------------------------- dynamic events
class InitialVelocity(_Model):
    """How bodies move at time zero of a dynamic event: a translation plus, if given, a rotation.

    ``v(x) = velocity + angular_velocity x (x - about)``. ``about`` left out means the centre of mass of the selected
    bodies together, so ``velocity`` is then the velocity of that centre. Give one entry per body to spin each about
    its own centre. A body in no entry starts at rest; a body in two entries is refused.
    """

    bodies: BodySelector = Field(default_factory=BodiesAll, description="The bodies that move. Default: all of them.")
    velocity: VelocityVector = Field(default=(0.0, 0.0, 0.0), description="Velocity [vx, vy, vz] at time zero. Default: none.")
    angular_velocity: AngularVelocityVector | None = Field(default=None, description="Rotation [wx, wy, wz] by the right-hand rule. Default: none.")
    about: Point | None = Field(default=None, description="Point the rotation is about, only with angular_velocity. Default: the centre of mass of the bodies.")

    @model_validator(mode="after")
    def _check(self) -> InitialVelocity:
        if self.about is not None and self.angular_velocity is None:
            raise ValueError("'about' is the point the rotation is taken about: give 'angular_velocity' with it")
        return self


class RigidWall(_Model):
    """A flat, unbounded, rigid wall that the outside of every body can touch."""

    name: OneLine | None = Field(default=None, description="Name of the wall in messages and results. Default: its place in the list.")
    point: Point = Field(description="Any point [x, y, z] on the wall at time zero.")
    normal: Direction = Field(description="Direction from the wall to the side the bodies are on; its length does not matter.")
    velocity: VelocityVector = Field(default=(0.0, 0.0, 0.0), description="Constant velocity of the wall, to push or crush a part with it. Default: at rest.")
    friction: float = Field(default=0.0, ge=0.0, description="Coulomb coefficient between the wall and the bodies. Default: 0, they slide freely.")

    @model_validator(mode="after")
    def _check(self) -> RigidWall:
        if not any(self.normal):
            raise ValueError("normal must not be the zero vector: it points to the side the bodies are on")
        return self


class GeneralContact(_Model):
    """Every outside surface of the selected bodies can touch every other one, with one friction coefficient."""

    friction: float = Field(default=0.0, ge=0.0, description="Coulomb coefficient for every pair of surfaces. Default: 0, they slide freely.")
    bodies: BodySelector = Field(default_factory=BodiesAll, description="Bodies whose outside can touch, itself included; fewer bodies make a run faster. Default: all.")


class Amplitude(_Model):
    """A load history: (time, factor) points, linear in between."""

    name: OneLine = Field(description="Name that a load, a support or a thermal condition gives as its 'amplitude' to follow this history.")
    points: list[tuple[Time, float]] = Field(description=(
        "The history as [[time, factor], ...], for example [[0, 0], ['5 ms', 1]]: the factor multiplies the value of the item that "
        "follows it, linear between the points. A time is a number in s, or text with units such as '5 ms'."))


# ------------------------------------------------------------------- options
class MaterialAssignment(_Model):
    bodies: BodySelector = Field(default_factory=BodiesAll)
    material: str | Material  # a library name or full properties


class LocalSize(_Model):
    faces: FaceSelector
    size: Length


class PointSize(_Model):
    """Smaller elements around a point: ``size`` inside a sphere, growing back to the normal size outside it."""

    point: Point
    size: Length = Field(gt=0.0)
    radius: Length | None = Field(default=None, gt=0.0)  # of the sphere; None = one element (``size``) around the point


class MeshRecipe(_Model):
    """How to mesh. ``fidelity`` is the owner's dial; nothing lowers it automatically."""

    fidelity: Literal["quick", "accurate", "custom"] = Field(default="accurate", description=(
        "The owner's dial between speed and accuracy. quick: about 25 elements along the part's diagonal and 8 around a full circle, "
        "for a first look. accurate: about 60 and 16, and 3 through an estimated wall, for results that count. custom: only what the "
        "recipe states, and 'size' is needed. Default: accurate."))
    size: Length | None = Field(default=None, description=_units(
        "Target element size. Default: chosen from the size of the part and its walls, as 'fidelity' says.", "m", "2 mm"))
    min_size: Length | None = None
    elements_per_circle: int | None = None  # curvature refinement
    refinements: list[LocalSize] = Field(default_factory=list)
    curved: bool = True  # False = straight-sided TET10
    conformal_interfaces: bool = True  # bodies that touch share nodes (bonded)
    deterministic: bool = True
    threads: int | None = None
    elements_through_thickness: int | None = Field(default=None, ge=1, description=(
        "Elements wanted through the thinnest wall. The size is that wall divided by this number: mesh.extra.wall_thickness when given, else an estimate, "
        "the average over a body, which misses a thin wall on a thick part. It can only make the elements smaller; the finished mesh is measured."))
    extra: dict[str, Any] = Field(default_factory=dict)  # mesher-specific options
    point_sizes: list[PointSize] = _added([])  # smaller elements around points, not only on faces
    #: fTetWild only: how far its surface may lie from the CAD surface, in m. None = that mesher's own choice. Gmsh
    #: follows the CAD surface and has no use for it.
    envelope: Length | None = _added(None, gt=0.0)


class SolverOptions(_Model):
    backend: Literal["auto", "inhouse", "ccx"] = Field(default="auto", description=(
        "Which program solves: inhouse (the solvers of this platform) or ccx (CalculiX); name one to compare the two. Default: auto, the first that can run the study."))
    device: Literal["auto", "cpu", "gpu"] = Field(default="auto", description=(
        "Where the in-house solvers compute; it changes the time, not the answer, and CalculiX uses the CPU only. Default: auto, the GPU for large models."))
    #: GPU direct solver arithmetic. mixed = FP32 factor + FP64 refinement; emulated = cuDSS emulated FP64
    #: (direct-solve accuracy, faster than native FP64 on large models); double = native FP64.
    precision: Literal["mixed", "emulated", "double"] = Field(default="mixed", description=(
        "Arithmetic of the GPU: mixed (single precision, refined to double), emulated or double (slower); try double when a GPU solve does not converge or an "
        "explicit run drifts. A linear solve on the CPU is always double. Default: mixed."))
    #: Element integration (see ``fea.fem.shape.INTEGRATION_RULES``): ``standard`` = 4-point stiffness, exact on
    #: straight-sided elements; ``full`` = 15 points, closer on curved elements but not exact there (no point
    #: rule is: the integrand is a ratio of polynomials), about 3.5 times the element cost; ``calculix`` =
    #: CalculiX's own rules, for same-mesh parity. The owner's dial; in-house path only.
    integration: Literal["standard", "full", "calculix"] = Field(default="standard", description=(
        "Integration points of the in-house elements: standard (4), full (15: closer on strongly curved elements, about 3.5 times the element time) or calculix "
        "(CalculiX's own rules, to compare the two on one mesh). Default: standard."))
    linear_solver: str | None = Field(default=None, description=(
        "Solver of the in-house linear systems: cudss (GPU), mumps, cholmod, superlu, or pcg_amg (iterative, least memory); name one when the chosen one fails or "
        "runs out of memory. Default: chosen by size."))
    #: Target for iterative refinement and Krylov solves (relative residual). A solve is accepted on its
    #: backward error (``fea.solvers.base.backward_error``), which does not grow with the condition number.
    tolerance: float = Field(default=1e-10, description=(
        "Relative residual at which an iterative in-house linear solve stops (pcg_amg, or the refinement of a GPU solve in mixed precision); a direct solve on "
        "the CPU does not need it. Default: 1e-10."))
    threads: int | None = Field(default=None, description="CPU threads of the solve; lower it to keep the machine free for other work. Default: the program's setting (16 as delivered).")
    ccx_build: Literal["multisolver", "conda"] = Field(default="multisolver", description=(
        "Which of the two CalculiX programs runs when CalculiX solves; try the other one when a run fails without a reason. Default: multisolver."))
    extra: dict[str, Any] = Field(default_factory=dict, json_schema_extra=_describe_extra)


class ModalOptions(_Model):
    n_modes: int = Field(default=6, ge=1, description="How many natural frequencies and mode shapes to find, the lowest first. Default: 6.")
    #: Bounds on the reported modes. On the CalculiX path the lower bound filters the output (fewer modes come
    #: back); it does not shift the search to start above it.
    min_frequency: Frequency | None = None
    max_frequency: Frequency | None = None


class BucklingOptions(_Model):
    n_modes: int = Field(default=3, ge=1, description="How many buckling load factors to find, the lowest first; more shows whether others lie close to the first. Default: 3.")
    accuracy: float = Field(default=1e-6, gt=0.0, description=(
        "Relative accuracy CalculiX asks of the load factors; the in-house solver works to 1e-10 unless a smaller number is given. Default: 1e-6."))


class NonlinearOptions(_Model):
    large_deformation: bool = Field(default=True, description=(
        "Let forces and stiffness follow the deformed shape; false keeps the first shape, which is faster and right only while the part hardly bends. Default: true."))
    plasticity: bool = Field(default=True, description=(
        "Let a material yield where it has a plastic_curve or a yield_strength; false keeps it elastic at any stress. Default: true."))
    initial_increment: float = Field(default=0.1, description=(
        "First load increment as a share of the whole load; lower it when the run fails in the first increment. Default: 0.1."))
    min_increment: float = Field(default=1e-6, description="Smallest increment, as a share of the whole load, before the run gives up. Default: 1e-6.")
    max_increment: float = Field(default=1.0, description=(
        "Largest increment as a share of the whole load; lower it for more points on the load path or when plastic strain builds up fast. Default: 1."))
    max_increments: int = Field(default=500, description="The run stops after this many increments; raise it when it stops there on its way. Default: 500.")
    #: The solver's tolerances and iteration limit per increment; None = that engine's own default. Each engine
    #: measures a residual in its own way (see its report), so the same number is not the same strictness in two.
    residual_tolerance: float | None = _added(None, gt=0.0, lt=1.0, description=(
        "Force out of balance, over the applied force, at which an increment counts as solved; loosen it a little when a run stalls close to it. "
        "Default: the engine's own (in-house 1e-8, CalculiX 0.005 by its own measure)."))
    correction_tolerance: float | None = _added(None, gt=0.0, lt=1.0, description=(
        "Last correction, over the displacement change of the increment, at which it counts as solved. Default: the engine's own (in-house 1e-6, CalculiX 0.01)."))
    max_iterations: int | None = _added(None, ge=1, description=(
        "Iterations allowed in one increment before it is cut into smaller ones; raise it when many increments are cut. Default: the engine's own (in-house 20, CalculiX 16)."))
    #: Follow the equilibrium path by arc length instead of by load, through a limit point (snap-through).
    #: nonlinear_static only.
    arc_length: bool = _added(False, description=(
        "nonlinear_static, in-house only: follow the load path by arc length, through a load maximum (snap-through) where a plain run stops. Default: false."))
    #: What turning surfaces add to the stiffness under a follower pressure: auto = the engine's rule. It changes how
    #: fast an increment converges and what an eigenvalue of the stiffness means, never where equilibrium lies.
    load_stiffness: Literal["auto", "symmetric", "full", "none"] = _added("auto", description=(
        "What a pressure on turning faces adds to the stiffness; try full when a run with a large pressure converges badly. It never changes the answer. "
        "Default: auto, the engine's rule."))
    #: follower = pressure stays normal to the deformed face and acts on its present area; dead = it keeps the
    #: direction and area of the undeformed face; auto = follower when large_deformation is on, dead when it is off.
    pressure: Literal["auto", "follower", "dead"] = _added("auto", description=(
        "follower: a pressure stays normal to the deformed face; dead: it keeps its first direction and area. Default: auto, follower with large_deformation, else dead."))


class TransientOptions(_Model):
    """Time control for quasi-static events, dynamic events and transient thermal runs."""

    duration: Time = Field(description=_units("How long the event is, from time zero; the run time of an explicit event grows with it. Always needed.", "s", "5 ms"))
    initial_increment: Time | None = Field(default=None, description=_units(
        "First time increment of an implicit or thermal run (thermal runs keep it throughout); lower it to follow fast changes. An explicit run takes its own. "
        "Default: a hundredth of the duration, in a quasi_static study nonlinear.initial_increment times the duration.", "s", "5 ms"))
    output_interval: Time | None = Field(default=None, description=_units(
        "Time between two stored states; lower it for a smoother history, at the cost of disk space. Default: a twentieth of the duration for events, "
        "every increment for thermal runs.", "s", "5 ms"))
    scheme: Literal["implicit", "explicit"] = Field(default="implicit", description=(
        "How time is stepped: implicit (CalculiX, for slow or long events) or explicit (in-house on the GPU, for impacts and contact, many tiny steps). Default: implicit."))
    rayleigh_alpha: float = Field(default=0.0, description="Damping by mass, in 1/s, which calms slow vibrations most. Default: 0, no damping.")
    rayleigh_beta: float = Field(default=0.0, description="Damping by stiffness, in s, which calms fast vibrations most; implicit runs only. Default: 0, no damping.")


class ThermalOptions(_Model):
    transient: bool = Field(default=False, description=(
        "true: the temperatures are followed in time from initial_temperature, over the study's 'transient' time options. false: the "
        "steady state, where the heat that enters leaves. Default: false."))
    initial_temperature: Temperature = Field(default=293.15, description=_units(
        "Temperature of the whole part at time zero of a transient thermal study; a steady study does not depend on it. "
        "Default: 293.15 K (20 degC).", "K", "25 degC"))


class CoolingEnvironment(_Model):
    """The air side of an electronics-cooling study. Film coefficients on the exposed faces are estimated
    from published correlations (``fea.cooling``); the air flow itself is not solved."""

    air_temperature: CoolingTemperature = Field(default=293.15, description=_units(
        "Temperature of the fluid (air or water) far from the part: the film coefficients are worked out for it, and the part "
        f"settles above it. At most {COOLING_TEMPERATURE_MAX:g} K. Default: 293.15 K (20 degC).", "K", "25 degC"))
    pressure: AirPressure = Field(default=101325.0, gt=0.0, description=_units(
        "Pressure of the air around the part. The density of the air follows it, and convection follows the density. "
        "Default: 101325 Pa (sea level).", "Pa", "101.3 kPa"))
    gravity: AccelerationVector = Field(default=(0.0, 0.0, -9.80665), description=(
        "Gravity as [gx, gy, gz] in the axes of the CAD file. It says which faces are tops, sides and bottoms, and so how the warm "
        "fluid rises along them. Numbers in m/s^2, or text with units such as '9.81 m/s^2'. Default: [0, 0, -9.80665], down along -Z."))
    velocity: VelocityVector | None = None  # a fan or wind; None = still air (natural convection)
    surroundings_temperature: CoolingTemperature | None = Field(default=None, description=_units(
        "Temperature of what the cooled faces radiate to (walls, an enclosure); it counts only with emissivity. A radiation condition "
        "calls the same thing ambient_temperature. Default: the air temperature.", "K", "25 degC"))
    emissivity: float | None = Field(default=None, gt=0.0, le=1.0, description=(
        "Emissivity of the cooled faces, above 0 and up to 1. With it every face the fluid cools also radiates to the surroundings: "
        "about 0.9 for paint, anodised metal and plastics, below 0.1 for bare polished metal. Default: radiation is left out, and the "
        "result says so."))
    fluid: Literal["air", "water"] = Field(default="air", description="What flows around the part and cools it: 'air' or 'water'. Default: 'air'.")
    #: Faces cooled by the surrounding fluid. None = every outer face that has no thermal condition of its own.
    faces: FaceSelector | None = None
    #: Reynolds number at which the layer along a flat face turns turbulent. 5e5 is for a smooth face in calm flow;
    #: a fan's rough flow can bring it down several times.
    critical_reynolds: float = _added(5e5, gt=0.0, description=(
        "Reynolds number at which the flow along a flat face turns turbulent; it counts only with a velocity (a fan or wind). 5e5 is "
        "for a smooth face in calm flow, and the rough flow of a fan can bring it down several times. Default: 5e5."))


class StudySpec(_Model):
    schema_version: int = SCHEMA_VERSION
    name: OneLine = Field(min_length=1, max_length=STUDY_NAME_MAX, description=(
        f"Name of the study, as lists, cards and pictures show it: 1 to {STUDY_NAME_MAX} characters on one line."))
    type: StudyType
    geometry_id: str | None = None
    materials: list[MaterialAssignment]
    supports: list[Support] = Field(default_factory=list)
    loads: list[Load] = Field(default_factory=list)
    thermal: list[ThermalCondition] = Field(default_factory=list)
    contacts: list[Contact] = Field(default_factory=list)
    amplitudes: list[Amplitude] = Field(default_factory=list)
    reference_temperature: Temperature = 293.15  # stress-free temperature
    #: thermal_stress only: id of a finished thermal result to take temperatures from (else solved first).
    temperature_from: ResultId | None = None
    mesh: MeshRecipe = Field(default_factory=MeshRecipe)
    solver: SolverOptions = Field(default_factory=SolverOptions)
    modal: ModalOptions = Field(default_factory=ModalOptions)
    buckling: BucklingOptions = Field(default_factory=BucklingOptions)
    nonlinear: NonlinearOptions = Field(default_factory=NonlinearOptions)
    transient: TransientOptions | None = None
    thermal_options: ThermalOptions = Field(default_factory=ThermalOptions)
    environment: CoolingEnvironment | None = None  # electronics_cooling only
    #: Assumptions stated by the owner, kept verbatim on the confidence card.
    assumptions: list[OneLine] = Field(default_factory=list)
    initial_velocity: list[InitialVelocity] = _added([])  # dynamic only
    rigid_walls: list[RigidWall] = _added([])  # dynamic and quasi_static only
    general_contact: GeneralContact | None = _added(None)  # dynamic and quasi_static only; None = off

    @model_validator(mode="after")
    def _check(self) -> StudySpec:
        names = [a.name for a in self.amplitudes]
        if len(set(names)) != len(names):
            raise ValueError("amplitude names must be unique")
        for item in [*self.supports, *self.loads, *self.thermal]:
            amp = getattr(item, "amplitude", None)
            if amp and amp not in names:
                raise ValueError(f"amplitude '{amp}' is not defined")
        if self.type in (StudyType.QUASI_STATIC, StudyType.DYNAMIC) and self.transient is None:
            raise ValueError(f"a {self.type.value} study needs 'transient' time options")
        self._check_added_fields()
        return self

    def _check_added_fields(self) -> None:
        """Refuse an added input in a study type that could only ignore it."""
        kind = self.type.value
        for field, types in _ONLY_IN.items():
            if getattr(self, field) and self.type not in types:
                raise ValueError(f"{field} has no meaning in a {kind} study: only in {_or(types)}")
        if self.type not in _HEAT_TYPES and any(c.conductance is not None for c in self.contacts):
            raise ValueError(f"contacts.conductance has no meaning in a {kind} study: only in {_or(_HEAT_TYPES)}")
        walls = [w.name for w in self.rigid_walls if w.name]
        if len(set(walls)) != len(walls):
            raise ValueError("rigid wall names must be unique")
        for name in NONLINEAR_CONTROLS:
            if getattr(self.nonlinear, name) == type(self.nonlinear).model_fields[name].default:
                continue
            types = _ARC_LENGTH_TYPES if name == "arc_length" else _NONLINEAR_TYPES
            if self.type not in types:
                raise ValueError(f"nonlinear.{name} has no meaning in a {kind} study: only in {_or(types)}")
        self._check_not_given_twice()
        if self.type is StudyType.THERMAL_STRESS and any(isinstance(x, TEMPERATURE_FIELD_LOADS) for x in self.loads):
            raise ValueError("a thermal_stress study takes its temperatures from its thermal conditions or from "
                             "'temperature_from', not from a temperature load: use a static study for a known temperature")

    def _check_not_given_twice(self) -> None:
        """An input that is set here and by its older ``solver.extra`` key could disagree with itself: refuse it."""
        for path, keys in _EXTRA_TWINS.items():
            twins = [k for k in keys if k in self.solver.extra]
            if twins and path in added_inputs(self):
                raise ValueError(f"{path} is also given as solver.extra['{twins[0]}']: give it once, as {path}")


#: Solver controls of ``NonlinearOptions`` that were ``solver.extra`` keys before.
NONLINEAR_CONTROLS = ("residual_tolerance", "correction_tolerance", "max_iterations", "arc_length", "load_stiffness", "pressure")
_EVENT_TYPES = (StudyType.DYNAMIC, StudyType.QUASI_STATIC)
_NONLINEAR_TYPES = (StudyType.NONLINEAR_STATIC, *_EVENT_TYPES)
_ARC_LENGTH_TYPES = (StudyType.NONLINEAR_STATIC,)
#: The study types that solve temperatures: a thermal contact conductance has a meaning in these only.
_HEAT_TYPES = (StudyType.THERMAL, StudyType.THERMAL_STRESS, StudyType.ELECTRONICS_COOLING)
_ONLY_IN = {"initial_velocity": (StudyType.DYNAMIC,), "rigid_walls": _EVENT_TYPES, "general_contact": _EVENT_TYPES}

#: Added inputs by name (``added_inputs``) and the ``solver.extra`` keys that said the same before.
_EXTRA_TWINS = {
    "initial_velocity": ("explicit_initial_velocity",),
    "rigid_walls": ("explicit_rigid_walls",),
    "general_contact": ("explicit_general_contact",),
    "environment.critical_reynolds": ("critical_reynolds",),
    "nonlinear.pressure": ("nl_pressure", "explicit_pressure"),
    "nonlinear.arc_length": ("nl_arc_length",),
    "nonlinear.load_stiffness": ("nl_load_stiffness",),
    **{f"nonlinear.{n}": (f"nl_{n}", f"ccx_{n}") for n in ("residual_tolerance", "correction_tolerance", "max_iterations")},
}


def _or(types: tuple[StudyType, ...]) -> str:
    return " or ".join(t.value for t in types)


STRUCTURAL_TYPES = frozenset(
    {StudyType.STATIC, StudyType.MODAL, StudyType.BUCKLING, StudyType.THERMAL_STRESS,
     StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC, StudyType.DYNAMIC}
)
THERMAL_TYPES = frozenset({StudyType.THERMAL, StudyType.THERMAL_STRESS, StudyType.ELECTRONICS_COOLING})


def resolve_study(
    study: StudySpec,
    resolve_faces: Callable[[Any], list[int]],
    resolve_bodies: Callable[[Any], list[int]],
) -> StudySpec:
    """Return a copy whose selectors are all ``by: "id"``.

    ``resolve_faces`` and ``resolve_bodies`` map a selector to sorted ids
    (see ``fea.geometry.resolve_faces`` / ``resolve_bodies``).
    """

    def faces(sel) -> FacesById:
        return FacesById(ids=sorted(resolve_faces(sel)))

    def bodies(sel) -> BodiesById:
        return BodiesById(ids=sorted(resolve_bodies(sel)))

    def fix(item):
        update: dict[str, Any] = {}
        if hasattr(item, "edges"):
            update["edges"] = fix(item.edges)
        for name in ("faces", "faces_a", "faces_b"):
            if hasattr(item, name):
                update[name] = faces(getattr(item, name))
        if hasattr(item, "bodies"):
            update["bodies"] = bodies(item.bodies)
        return item.model_copy(update=update)

    environment = study.environment
    if environment is not None and environment.faces is not None:
        environment = environment.model_copy(update={"faces": faces(environment.faces)})

    general = study.general_contact
    return study.model_copy(
        update={
            "initial_velocity": [fix(v) for v in study.initial_velocity],
            "general_contact": None if general is None else fix(general),
            "environment": environment,
            "materials": [fix(m) for m in study.materials],
            "supports": [fix(s) for s in study.supports],
            "loads": [fix(x) for x in study.loads],
            "thermal": [fix(t) for t in study.thermal],
            "contacts": [fix(c) for c in study.contacts],
            "mesh": study.mesh.model_copy(update={"refinements": [fix(r) for r in study.mesh.refinements]}),
        }
    )


def is_resolved(study: StudySpec) -> bool:
    """True when every selector in the study is ``by: "id"``."""
    items = [*study.materials, *study.supports, *study.loads, *study.thermal, *study.contacts, *study.mesh.refinements,
             *study.initial_velocity, *(s.edges for s in study.supports if hasattr(s, "edges"))]
    if study.general_contact is not None:
        items.append(study.general_contact)
    for item in items:
        for name in ("faces", "faces_a", "faces_b", "bodies"):
            sel = getattr(item, name, None)
            if sel is not None and sel.by != "id":
                return False
    cooled = study.environment.faces if study.environment is not None else None
    return cooled is None or cooled.by == "id"


# ------------------------------------------------------ inputs an engine must use or refuse
def added_inputs(study: StudySpec) -> dict[str, str]:
    """The inputs this study uses that an engine written before them would not know: ``{name: plain words}``.

    A name is in the list only when the study sets the input to something else than its default.
    """
    out: dict[str, str] = {}
    words = {MomentLoad: ("loads.moment", "a moment load"),
             LinearTemperature: ("loads.temperature_linear", "a linear temperature field"),
             TemperatureFromResult: ("loads.temperature_result", "temperatures from a stored result"),
             EdgeDisplacement: ("supports.edge_displacement", "a support on an edge")}
    for item in (*study.supports, *study.loads):
        if type(item) in words:
            name, text = words[type(item)]
            out[name] = text
    if any(isinstance(c, Radiation) and c.view_factor != 1.0 for c in study.thermal):
        out["thermal.view_factor"] = "a view factor below 1 on a radiating face"
    if any(c.conductance is not None for c in study.contacts):
        out["contacts.conductance"] = "a thermal contact conductance"
    if study.initial_velocity:
        out["initial_velocity"] = "a start velocity"
    if study.rigid_walls:
        out["rigid_walls"] = "a rigid wall"
    if study.general_contact is not None:
        out["general_contact"] = "general contact"
    for name in NONLINEAR_CONTROLS:
        value = getattr(study.nonlinear, name)
        if value != NonlinearOptions.model_fields[name].default:
            out[f"nonlinear.{name}"] = f"nonlinear.{name} = {value!r}"
    env = study.environment
    if env is not None and env.critical_reynolds != CoolingEnvironment.model_fields["critical_reynolds"].default:
        out["environment.critical_reynolds"] = f"environment.critical_reynolds = {env.critical_reynolds:g}"
    return out


def refuse_unhandled(study: StudySpec, engine: str, handled: Collection[str] = ()) -> None:
    """Raise ``NotSupportedError`` when the study uses an added input that ``engine`` does not list in ``handled``.

    ``handled`` holds names of ``added_inputs``. An engine calls this once before it starts, so that an input it
    does not know stops the run instead of being left out without a word.
    """
    missing = {name: text for name, text in added_inputs(study).items() if name not in handled}
    if missing:
        raise NotSupportedError(f"{engine} cannot use {', '.join(missing.values())}", code="input_not_supported",
                                hint="remove it from the study, or choose an engine that supports it",
                                details={"engine": engine, "inputs": sorted(missing)})
