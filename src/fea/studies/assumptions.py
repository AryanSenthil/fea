"""The assumptions record: everything a study takes as true, in plain words, and who decided it.

``collect_assumptions`` returns the full list for the confidence card. ``source`` is honest:

* ``owner``: stated in the study's ``assumptions`` text (kept verbatim), or a value the study gives, such as a
  thermal condition, a mesh size or a solver setting that was used;
* ``default``: a value nobody typed, filled in by a default (named, with its value);
* ``engine``: what the formulation implies for this study type.

What each study type implies is the table ``ENGINE_ASSUMPTIONS``; defaults are the table
``DEFAULT_ASSUMPTIONS``. A value equal to its default counts as a default even when the spec spells it
out: a saved spec cannot tell "typed" from "filled in", and the cautious reading is the right one here.

Three things come from the run itself when they are given: ``provenance`` (which solver, card and precision really
computed the result), the mesh's own record (the element size it was made with) and CalculiX's own statements
(``fea.ccx.assumptions``), which take the place of those that are true of the in-house solvers only.

A setting that a study gives has one row: the owner's when it was used, "was given and is not used" with the reason when it
was not (``settings_not_used`` has those as a mapping).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fea.core.geometry import GeometryModel
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Provenance
from fea.core.study import (
    STRUCTURAL_TYPES,
    THERMAL_TYPES,
    Displacement,
    EdgeDisplacement,
    ForceLoad,
    Frictionless,
    Gravity,
    InternalHeat,
    MeshRecipe,
    PressureLoad,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
)
from fea.studies.describe import (
    StudyFacts,
    arithmetic_text,
    device_text,
    engine_of,
    environment_text,
    faces_text,
    format_quantity,
    format_vector,
    heat_time_steps,
    is_generic,
    item_text,
    material_display_name,
    moving_air,
)
from fea.studies.gates import HEALING_APPROVED_CODE, healing_assumptions
from fea.studies.preflight import material_yield, study_flags, sudden_items, untimed_items

__all__ = ["DEFAULT_ASSUMPTIONS", "ENGINE_ASSUMPTIONS", "TOPICS", "collect_assumptions", "given_options", "group_assumptions", "mesh_settings_not_used",
           "mesh_settings_text", "settings_not_used", "with_geometry"]

#: Topics in the order the confidence card shows them; owner statements without a topic go under "general".
TOPICS = ("general", "geometry", "material", "load", "support", "contact", "mesh", "solver", "physics", "scope")

_S = StudyType
ALL = frozenset(StudyType)
STRUCT = frozenset(STRUCTURAL_TYPES)
LINEAR = frozenset({_S.STATIC, _S.MODAL, _S.BUCKLING, _S.THERMAL_STRESS})
NONLINEAR = frozenset({_S.NONLINEAR_STATIC, _S.QUASI_STATIC, _S.DYNAMIC})
THERMAL = frozenset(THERMAL_TYPES)
LOADED = STRUCT - {_S.MODAL}
#: Types whose increments are fractions of the step (``NonlinearOptions``); a dynamic event uses its time options.
STEPPED = frozenset({_S.NONLINEAR_STATIC, _S.QUASI_STATIC})
COOLING = frozenset({_S.ELECTRONICS_COOLING})
EIGEN = frozenset({_S.MODAL, _S.BUCKLING})


@dataclass(frozen=True)
class EngineAssumption:
    """One thing the formulation takes as true, for the study types listed, when a feature is on (or off)."""

    key: str
    topic: str
    text: str
    types: frozenset[StudyType]
    when: str | None = None  # a feature that must be on
    unless: str | tuple[str, ...] | None = None  # a feature, or several, that must be off
    source: str = "engine"  # "owner": it holds only because the study gave a setting away from its default


E = EngineAssumption
#: What each study type implies. Features are computed once by ``features``.
ENGINE_ASSUMPTIONS: tuple[EngineAssumption, ...] = (
    # geometry
    E("solid_continuum", "geometry", "The part is modelled as a 3D solid of 10-node tetrahedra: no shell, beam or "
      "symmetry simplification.", ALL),
    E("geometry_as_meshed", "geometry", "The geometry is the CAD model as imported and meshed: every feature the mesh "
      "keeps is modelled, and nothing is defeatured.", ALL, unless="envelope_mesh"),
    # material
    E("linear_elastic", "material", "The material is linear elastic: stress is proportional to strain at any level "
      "and nothing yields.", LINEAR),
    E("elastic_no_plasticity", "material", "The material stays linear elastic at any stress: plasticity is switched off.",
      NONLINEAR, unless=("plasticity", "no_yield_data"), source="owner"),
    E("elastic_no_yield_data", "material", "The material stays linear elastic at any stress: no material has a yield strength "
      "or a plastic curve, so nothing can yield and the plasticity setting has no effect.", NONLINEAR, when="no_yield_data"),
    E("elastic_plastic", "material", "Yielding follows von Mises with isotropic hardening along the plastic curve (or "
      "perfectly plastic at the yield strength); there is no kinematic hardening, so reversed loading is approximate.",
      NONLINEAR, when="plasticity"),
    E("isotropic_uniform", "material", "Each material is isotropic and uniform: the same properties at every point "
      "and in every direction (no grain, layers or print direction).", ALL),
    E("temperature_independent", "material", "Material properties do not change with temperature.", ALL),
    E("no_residual_stress", "material", "The part starts stress-free: no residual stress from machining, welding, "
      "casting or assembly.", STRUCT),
    E("no_time_effects", "material", "No creep, relaxation, fatigue or strain-rate effects.", STRUCT),
    E("no_failure", "material", "Nothing cracks or breaks: the model reports stress and strain; it does not predict "
      "failure.", STRUCT),
    # loads
    E("dead_loads", "load", "Loads keep their direction and size as the part deforms; they do not follow the "
      "surface.", LOADED, unless="large_deformation"),
    E("follower_pressure", "load", "Pressures follow the deformed surface; forces keep their original direction.",
      NONLINEAR, when="large_deformation"),
    E("uniform_traction", "load", "A force is spread as a uniform traction over its faces: not a point load and not a "
      "bearing (cosine) distribution.", LOADED, when="has_force"),
    E("slow_loading", "load", "Loads are applied slowly: no inertia, impact or vibration.",
      frozenset({_S.STATIC, _S.NONLINEAR_STATIC, _S.THERMAL_STRESS, _S.BUCKLING})),
    E("proportional_loading", "load", "All loads and prescribed displacements grow together, in proportion, from zero to "
      "their full size over the step.", frozenset({_S.NONLINEAR_STATIC})),
    E("one_load_case", "load", "All loads act together, in one load case.", frozenset({_S.STATIC, _S.THERMAL_STRESS})),
    E("quasi_static", "load", "Loads change with time, but slowly enough that inertia is neglected.",
      frozenset({_S.QUASI_STATIC})),
    E("modal_no_loads", "load", "Loads, prestress and load stiffening do not enter the frequencies.",
      frozenset({_S.MODAL})),
    E("buckling_scales_all", "load", "The buckling factor scales every load together; a load that really stays "
      "constant (a preload, gravity) is scaled too.", frozenset({_S.BUCKLING})),
    E("isothermal", "load", "The part stays at the reference temperature: no thermal strain.", LOADED,
      unless="temperature_to_strain"),
    # supports
    E("rigid_supports", "support", "Supports are perfectly rigid: fixed faces do not move at all, which stiffens the "
      "model and concentrates stress along the edges of the supported faces.", STRUCT, when="has_supports"),
    E("edge_supports", "support", "The part is held along edges only. A solid held that way is softer than plate and beam theory says: "
      "in a benchmark of a thick plate held along its bottom edges the fourth frequency came out 9 % low, and within 0.5 % once "
      "the side faces were held.", STRUCT, when="held_by_edges"),
    E("frictionless_bilateral", "support", "Frictionless supports hold in both directions: the face slides freely in "
      "its plane but cannot lift off.", STRUCT, when="has_frictionless"),
    E("prescribed_exact", "support", "Prescribed displacements are imposed exactly at every node of their faces.",
      STRUCT, when="has_displacement"),
    E("free_free", "support", "With no supports, the part vibrates free in space; the first six modes are rigid-body "
      "modes at about 0 Hz.", frozenset({_S.MODAL}), unless="has_supports"),
    # contact
    E("touching_bonded", "contact", "Bodies that touch are bonded: they share nodes and cannot slide or separate.",
      STRUCT, when="shared_nodes"),
    E("bonded_contact", "contact", "Bonded contact pairs are glued: no sliding and no separation.", ALL,
      when="has_bonded_contact"),
    E("penalty_contact", "contact", "Sliding contact uses a penalty method: a small penetration is allowed, and "
      "friction follows Coulomb's law with a constant coefficient.", NONLINEAR, when="has_sliding_contact"),
    # Measured with the explicit engine by tests/studies/test_loose_rebound.py: a 20 mm steel cube, free, at 5 m/s between two rigid walls,
    # started 1.0 to 2.2 um off the first one. Spread of the speed between the starts, as a share of 5 m/s: below 1 % in the first ten
    # flights (a flight ends with a hit), about half or more from the eleventh on; with half the default time step the same from the thirteenth on.
    E("loose_rebound", "contact", "The bounce of one loose part is not a firm number: each hit (each touch of a wall or of another part) enlarges the smallest difference of the one before. "
      "In a test of a cube rattling between two walls, starts about a micrometre apart gave the same speed within 1 % for ten hits, and after "
      "a few more hits speeds that had nothing in common; a smaller time step does not cure that. Do not read one single bounce after many hits.",
      frozenset({_S.DYNAMIC}), when="loose_parts_touch"),
    E("perfect_thermal_contact", "contact", "Touching bodies conduct heat perfectly: no contact resistance.",
      THERMAL, when="multi_body"),
    # mesh
    E("discretization_error", "mesh", "The answer carries a discretization error that shrinks as the mesh is refined; "
      "the confidence card states the band.", ALL),
    E("singularities", "mesh", "Stress at sharp inside corners and at the edges of fixed faces grows without limit as "
      "the mesh is refined (a singularity); read stress a short distance away.", LOADED),
    E("nodal_stress", "mesh", "Stresses are averaged to the nodes from the integration points; they are less "
      "accurate than displacements.", LOADED),
    # solver
    E("eigen_lowest", "solver", "Only the requested number of eigenvalues is found, lowest first.",
      frozenset({_S.MODAL, _S.BUCKLING})),
    E("newton_increments", "solver", "The load is followed in increments with Newton iterations; an increment that "
      "does not converge is cut back.", NONLINEAR),
    E("buckling_one_way", "solver", "Only the loads in the direction given were looked at. Whether the part would buckle with every "
      "load reversed was not: solver.extra['buckling_negative_modes'] = 1 looks at that too.", EIGEN - {_S.MODAL},
      unless="buckling_both_ways"),
    E("buckling_both_ways", "solver", "The reversed loads were looked at too (solver.extra['buckling_negative_modes']): a negative "
      "factor is buckling with every load reversed.", EIGEN - {_S.MODAL}, when="buckling_both_ways"),
    # physics
    E("small_displacement", "physics", "Displacements and rotations are small: the stiffness is computed on the "
      "undeformed shape, so results scale linearly with the load.", LINEAR),
    E("small_displacement_nl", "physics", "Displacements and rotations are small (large deformation is off).",
      NONLINEAR, unless="large_deformation", source="owner"),
    E("large_deformation", "physics", "Large displacements and rotations are included: the stiffness follows the "
      "deformed shape.", NONLINEAR, when="large_deformation"),
    E("modal_undamped", "physics", "Free vibration without damping; mode shapes are normalized, so their amplitudes "
      "have no physical size.", frozenset({_S.MODAL})),
    E("linear_buckling", "physics", "Linear (eigenvalue) buckling of a perfect structure: no imperfections and no "
      "plasticity, so the factor is an upper bound; real parts often buckle at noticeably lower loads.",
      frozenset({_S.BUCKLING})),
    E("steady_state", "physics", "Temperatures are steady: the part has reached equilibrium.", THERMAL,
      unless="transient_thermal"),
    E("transient_thermal", "physics", "Temperatures evolve in time from a uniform initial temperature.", THERMAL,
      when="transient_thermal"),
    E("conduction_only", "physics", "Heat moves by conduction inside the solid; convection and radiation act only "
      "where given as boundary conditions, with fixed coefficients.", THERMAL, when="heat_conduction",
      unless="cooling_environment"),
    E("no_radiation", "physics", "No radiation exchange (none was given).", THERMAL, when="radiation_not_mentioned"),
    E("no_internal_heat", "physics", "No heat is generated inside the part (none was given).", THERMAL,
      when="heat_conduction", unless="has_internal_heat"),
    E("one_way_coupling", "physics", "One-way coupling: temperatures cause strain, but deformation does not change "
      "the temperatures.", frozenset({_S.THERMAL_STRESS})),
    E("no_fluid", "physics", "No fluid flow is solved: heat leaves only through the convection coefficients given.",
      COOLING, unless="cooling_environment"),
    # electronics cooling with an environment: what the film-coefficient estimate (fea.cooling) takes as true
    E("cooling_films", "physics", "Heat moves by conduction inside the solid. Film coefficients on the cooled faces are "
      "estimated from published correlations at each face's average temperature; the flow itself is not solved. Expect "
      "them to be 10 to 35 % off, and about 50 % where the flow strikes a face.", COOLING, when="cooling_environment"),
    E("cooling_open_air", "physics", "Each cooled face is treated as if alone in the open: air or water already warmed "
      "by other parts, shielding, recirculation and closed boxes are not included. Inside an enclosure the part runs hotter "
      "than this model says.", COOLING, when="cooling_environment"),
    E("cooling_uniform_flow", "physics", "The flow reaches every face at the full speed and direction given: no duct, "
      "blockage or fan curve.", COOLING, when="moving_air"),
    E("cooling_view", "physics", "The cooled faces radiate only to the surroundings; parts do not radiate to each other.",
      COOLING, when="environment_radiation"),
    E("cooling_gaps", "geometry", "Flat faces square to the CAD axes that face each other across a gap (plate fins, slots) "
      "are cooled as channels. Any other narrow gap, such as between pins or curved walls, is cooled as if in the open, "
      "which is too much. The insides of holes get no cooling at all.", COOLING, when="cooling_environment"),
    E("cooling_face_sizes", "geometry", "Face lengths for the correlations come from bounding boxes; cut-outs are ignored.",
      COOLING, when="cooling_environment"),
    E("inertia", "physics", "Inertia is included: the response is integrated in time.", frozenset({_S.DYNAMIC})),
    E("numerical_damping", "physics", "Implicit time integration adds slight numerical damping, mostly at high "
      "frequencies.", frozenset({_S.DYNAMIC}), unless="explicit"),
    E("explicit_step", "solver", "The explicit time step is set by the wave speed and the smallest element; a first "
      "increment given in the study is ignored.", frozenset({_S.DYNAMIC}), when="explicit"),
)


@dataclass(frozen=True)
class DefaultAssumption:
    """A setting that a default fills in when the study does not change it, and what is said when the study does."""

    key: str
    topic: str
    path: str  # dotted path in the StudySpec
    kind: str | None  # quantity kind for format_quantity, or None
    types: frozenset[StudyType]
    text: str  # "{v}" is the value in words
    when: str | None = None
    unless: str | tuple[str, ...] | None = None
    given: str = ""  # the owner's row when the study gives another value ("{how}": as given); empty: another row states it


D = DefaultAssumption
#: Settings whose default is an assumption worth stating.
DEFAULT_ASSUMPTIONS: tuple[DefaultAssumption, ...] = (
    D("reference_temperature", "physics", "reference_temperature", "temperature", STRUCT,
      "The stress-free reference temperature is {v} (the default); thermal strain is measured from it.",
      when="temperature_to_strain", given="The stress-free reference temperature is {v} ({how}); thermal strain is measured from it."),
    D("mesh_fidelity", "mesh", "mesh.fidelity", None, ALL, "Mesh fidelity is '{v}' (the default)."),
    D("mesh_size", "mesh", "mesh.size", "length", ALL, "The element size is chosen from the geometry (no size given)."),
    D("mesh_curvature", "mesh", "mesh.elements_per_circle", None, ALL,
      "Refinement on curved faces uses the mesher's default (no elements per circle given)."),
    D("mesh_curved", "mesh", "mesh.curved", None, ALL,
      "Elements are curved: mid-edge nodes follow the CAD surface (the default).", unless="straight_mesh"),
    D("mesh_through_thickness", "mesh", "mesh.elements_through_thickness", None, STRUCT,
      "The number of elements through thin walls is left to the mesher (none asked for)."),
    D("mesh_conformal", "contact", "mesh.conformal_interfaces", None, ALL,
      "Bodies that touch are meshed with shared nodes, which bonds them (the default).", when="multi_body",
      given="Bodies that touch are meshed apart, without shared nodes ({how}): only a contact joins them."),
    D("solver_backend", "solver", "solver.backend", None, ALL, "The solver backend is chosen automatically (the default)."),
    D("solver_precision", "solver", "solver.precision", None, ALL - EIGEN - NONLINEAR,
      "The precision setting is '{v}' (the default): a solve on the GPU uses mixed precision (FP32 factorization, FP64 "
      "refinement); a solve on the CPU, and CalculiX, use FP64."),
    D("solver_precision_nonlinear", "solver", "solver.precision", None, frozenset({_S.NONLINEAR_STATIC}),
      "The precision setting is '{v}' (the default) and is not used here: Newton's method works in FP64."),
    D("solver_precision_event", "solver", "solver.precision", None, frozenset({_S.QUASI_STATIC, _S.DYNAMIC}),
      "The precision setting is '{v}' (the default): the explicit engine then computes in FP32 with the velocities kept in FP64; "
      "CalculiX uses FP64."),
    D("solver_precision_eigen", "solver", "solver.precision", None, EIGEN,
      "Modes are solved in double precision throughout; on the GPU it is cuDSS's emulated FP64 (the default)."),
    D("solver_tolerance", "solver", "solver.tolerance", None, ALL,
      "Linear solves aim for a relative residual of {v} (the default)."),
    D("integration", "solver", "solver.integration", None, ALL,
      "Element integration is '{v}' (the default): exact on straight-sided elements, slightly approximate on curved ones.",
      given="Element integration is '{v}' ({how})."),
    D("linear_solver", "solver", "solver.linear_solver", None, ALL, "The linear solver is chosen automatically."),
    D("modal_n_modes", "solver", "modal.n_modes", None, frozenset({_S.MODAL}),
      "The first {v} modes are computed (the default); higher modes are not reported.",
      given="The first {v} modes are computed ({how}); higher modes are not reported."),
    D("modal_max_frequency", "solver", "modal.max_frequency", "frequency", frozenset({_S.MODAL}),
      "No highest frequency is set: modes are found from the lowest up, as many as asked for.",
      given="Modes above {v} are left out ({how})."),
    D("buckling_n_modes", "solver", "buckling.n_modes", None, frozenset({_S.BUCKLING}),
      "The first {v} buckling modes are computed (the default).", given="The first {v} buckling modes are computed ({how})."),
    D("buckling_accuracy", "solver", "buckling.accuracy", None, frozenset({_S.BUCKLING}),
      "Buckling factors are solved to a relative accuracy of {v} (the default).",
      given="Buckling factors are solved to a relative accuracy of {v} ({how})."),
    D("large_deformation", "physics", "nonlinear.large_deformation", None, NONLINEAR,
      "Large deformation is {v} (the default)."),
    D("plasticity", "material", "nonlinear.plasticity", None, NONLINEAR, "Plasticity is {v} (the default).", when="plasticity"),
    D("initial_increment", "solver", "nonlinear.initial_increment", None, STEPPED,
      "The first increment is {v} of the step (the default).", unless=("first_increment_given", "explicit"),
      given="The first increment is {v} of the step ({how})."),
    D("min_increment", "solver", "nonlinear.min_increment", None, NONLINEAR,
      "Increments may be cut back to {v} of the step (the default).", unless="explicit",
      given="Increments may be cut back to {v} of the step ({how})."),
    D("max_increment", "solver", "nonlinear.max_increment", None, STEPPED,
      "The largest increment is {v} of the step (the default).", unless="explicit",
      given="The largest increment is {v} of the step ({how})."),
    D("max_increments", "solver", "nonlinear.max_increments", None, STEPPED,
      "At most {v} increments are taken (the default).", unless="explicit", given="At most {v} increments are taken ({how})."),
    D("residual_tolerance", "solver", "nonlinear.residual_tolerance", None, NONLINEAR,
      "Each increment is converged to the solver's own limit on the force residual (none given).", unless="explicit",
      given="Each increment is converged until the force residual is below {v} ({how})."),
    D("correction_tolerance", "solver", "nonlinear.correction_tolerance", None, NONLINEAR,
      "Each increment is converged to the solver's own limit on the last displacement correction (none given).", unless="explicit",
      given="Each increment is converged until the last displacement correction is below {v} ({how})."),
    D("pressure_direction", "load", "nonlinear.pressure", None, NONLINEAR,
      "Pressure stays normal to the deformed face when large deformation is on, and keeps its first direction when it is off "
      "(the default).", when="has_pressure", unless="dead_pressure", given="The direction of a pressure is '{v}' ({how})."),
    D("time_first_increment", "solver", "transient.initial_increment", "time", THERMAL | {_S.DYNAMIC},
      "The first time increment is chosen by the solver (none given).", when="in_time", unless="explicit",
      given="The first time increment is {v} ({how})."),
    D("time_output", "solver", "transient.output_interval", "time", NONLINEAR | THERMAL,
      "Results are written at the solver's default output times (no output interval given).", when="in_time",
      given="Results are written every {v} ({how})."),
    D("time_scheme", "solver", "transient.scheme", None, frozenset({_S.QUASI_STATIC, _S.DYNAMIC}),
      "Time integration is {v} (the default).", given="Time integration is {v} ({how})."),
    D("rayleigh_alpha", "physics", "transient.rayleigh_alpha", None, frozenset({_S.DYNAMIC}),
      "Mass-proportional damping (Rayleigh alpha) is {v} (the default): no damping from it.",
      given="Mass-proportional damping (Rayleigh alpha) is {v} 1/s ({how})."),
    D("rayleigh_beta", "physics", "transient.rayleigh_beta", None, frozenset({_S.DYNAMIC}),
      "Stiffness-proportional damping (Rayleigh beta) is {v} (the default): no damping from it.",
      given="Stiffness-proportional damping (Rayleigh beta) is {v} s ({how})."),
    D("initial_temperature", "physics", "thermal_options.initial_temperature", "temperature", THERMAL,
      "The initial temperature is a uniform {v} (the default).", when="transient_thermal",
      given="The initial temperature is a uniform {v} ({how})."),
    D("cooling_fluid", "load", "environment.fluid", None, COOLING, "The part is cooled by {v} (the default)."),
    D("cooling_air_temperature", "load", "environment.air_temperature", "temperature", COOLING,
      "The {fluid} away from the part is at {v} (the default). Every temperature in the result rises and falls with it; "
      "inside a cabinet or outdoors it is often much warmer."),
    D("cooling_pressure", "load", "environment.pressure", "pressure", COOLING,
      "The {fluid} pressure is {v} (the default, sea level); thinner air at altitude cools less.", unless="water_cooled"),
    D("cooling_gravity", "load", "environment.gravity", "acceleration", COOLING,
      "Gravity is {v} (the default): 'down' is -Z of the CAD file's axes. It decides which faces count as tops, sides "
      "and bottoms, so it must match how the part is mounted."),
    D("cooling_still", "load", "environment.velocity", "velocity", COOLING,
      "The {fluid} is still: no fan, wind or draught (none given), so only natural convection can carry heat away.",
      unless="cooling_weightless"),
    D("cooling_still_weightless", "load", "environment.velocity", "velocity", COOLING,
      "The {fluid} is still: no fan, wind or draught (none given). Gravity is zero, so nothing drives natural convection "
      "either: heat leaves the cooled faces by conduction into the {fluid} only, and by radiation where it is included.",
      when="cooling_weightless"),
    D("cooling_turbulence", "physics", "environment.critical_reynolds", None, COOLING,
      "Flow along a flat face is taken to turn turbulent at a Reynolds number of {v} (the default). A rough edge or a fan's own "
      "turbulence brings that forward, and the part then runs cooler.", when="moving_air",
      given="Flow along a flat face is taken to turn turbulent at a Reynolds number of {v} ({how})."),
    D("cooling_no_radiation", "physics", "environment.emissivity", None, COOLING,
      "Radiation from the cooled faces is left out (no emissivity given). In still air it often carries as much heat as "
      "convection, so the temperatures come out too high.", unless=("water_cooled", "own_radiation")),
    D("cooling_no_radiation_elsewhere", "physics", "environment.emissivity", None, COOLING,
      "The cooled faces do not radiate (no emissivity given for them); only the faces with a radiation condition of their own do.",
      when="own_radiation", unless="water_cooled"),
    D("cooling_surroundings", "physics", "environment.surroundings_temperature", "temperature", COOLING,
      "The part radiates to surroundings at the {fluid} temperature (no surroundings temperature given).",
      when="environment_radiation"),
    D("cooling_faces", "load", "environment.faces", None, COOLING,
      "Every outer face without a thermal condition of its own is cooled (no faces given). A face that carries a heat "
      "flow or heat flux is therefore not cooled."),
)


#: Settings whose default needs no words (how a load path is followed, not what is modelled) but whose given value has a row.
GIVEN_ONLY: tuple[DefaultAssumption, ...] = (
    D("max_iterations", "solver", "nonlinear.max_iterations", None, NONLINEAR, "", unless="explicit",
      given="At most {v} iterations are allowed in one increment ({how})."),
    D("arc_length", "solver", "nonlinear.arc_length", None, frozenset({_S.NONLINEAR_STATIC}), "",
      given="The load path is followed by arc length ({how})."),
    D("load_stiffness", "solver", "nonlinear.load_stiffness", None, NONLINEAR, "", when="has_pressure", unless=("explicit", "dead_pressure"),
      given="The load stiffness of a pressure is '{v}' ({how})."),
    D("modal_min_frequency", "solver", "modal.min_frequency", "frequency", frozenset({_S.MODAL}), "", given="Modes below {v} are left out ({how})."),
    D("event_first_increment", "solver", "transient.initial_increment", "time", frozenset({_S.QUASI_STATIC}), "", unless="explicit",
      given="The first time increment is {v} ({how})."),
    # its default limits nothing: an event may always take the increments its duration and its output times need
    D("event_max_increments", "solver", "nonlinear.max_increments", None, frozenset({_S.DYNAMIC}), "", unless="explicit",
      given="At most {v} increments are taken ({how})."),
)


def _field_default(obj, name: str):
    info = type(obj).model_fields[name]
    return info.get_default(call_default_factory=True)


def _lookup(study: StudySpec, path: str) -> tuple[bool, object]:
    """(found, value) at a dotted path; found is False when a parent (e.g. ``transient``) is not set."""
    obj = study
    parts = path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
        if obj is None:
            return False, None
    return True, (obj, parts[-1])


def _words(v, kind: str | None) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if kind is not None and isinstance(v, (int, float)):
        return format_quantity(v, kind)
    if kind is not None and isinstance(v, tuple):
        return format_vector(v, kind)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def features(study: StudySpec, facts: StudyFacts) -> dict[str, bool]:
    """Feature flags the assumption tables key on."""
    t = StudyType(study.type)
    flags = study_flags(study)
    nonlinear = t in NONLINEAR
    mats = facts.materials_in_use()
    n_bodies = len(facts.all_body_ids or []) or len(study.materials)
    multi = n_bodies > 1 or bool(study.contacts)
    meta = facts.mesh.meta if facts.mesh is not None else {}
    env = study.environment if t == _S.ELECTRONICS_COOLING else None
    has_radiation = any(isinstance(c, Radiation) for c in study.thermal)
    flags.update(
        plasticity=nonlinear and study.nonlinear.plasticity and any(material_yield(m) is not None for m in mats),
        no_yield_data=nonlinear and all(material_yield(m) is None for m in mats),
        buckling_both_ways=t == _S.BUCKLING and bool(study.solver.extra.get("buckling_negative_modes")),
        own_radiation=has_radiation and env is not None,
        large_deformation=nonlinear and study.nonlinear.large_deformation,
        multi_body=multi,
        shared_nodes=multi and study.mesh.conformal_interfaces,
        has_force=any(isinstance(x, ForceLoad) for x in study.loads),
        has_pressure=any(isinstance(x, PressureLoad) for x in study.loads),
        has_gravity=any(isinstance(x, Gravity) for x in study.loads),
        has_supports=bool(study.supports),
        has_frictionless=any(isinstance(s, Frictionless) for s in study.supports),
        has_displacement=any(isinstance(s, Displacement) for s in study.supports),
        held_by_edges=bool(study.supports) and all(isinstance(s, EdgeDisplacement) for s in study.supports),
        has_bonded_contact=any(c.kind == "bonded" for c in study.contacts),
        has_sliding_contact=any(c.kind != "bonded" for c in study.contacts),
        cooling_environment=env is not None,
        cooling_weightless=env is not None and not any(env.gravity),
        moving_air=moving_air(env),
        water_cooled=env is not None and env.fluid == "water",
        environment_radiation=env is not None and env.emissivity is not None,
        radiation_not_mentioned=flags["heat_conduction"] and not has_radiation and env is None,
        has_internal_heat=any(isinstance(c, InternalHeat) for c in study.thermal),
        transient_thermal=t in THERMAL and study.thermal_options.transient,
        envelope_mesh=bool(meta.get("envelope_m")),  # a mesher that may move the surface within an envelope
        straight_mesh=meta.get("curved") is False,
        explicit=t in (_S.QUASI_STATIC, _S.DYNAMIC) and study.transient is not None and study.transient.scheme == "explicit",
        loose_parts_touch=(t == _S.DYNAMIC and study.transient is not None and study.transient.scheme == "explicit" and _can_touch(study)
                           and (multi or not study.supports)),
        in_time=t in (_S.QUASI_STATIC, _S.DYNAMIC) or (t in THERMAL and study.thermal_options.transient),
        # with small deformation every pressure is dead: the row on its direction then says that it was asked for
        dead_pressure=nonlinear and study.nonlinear.large_deformation
        and "dead" in (study.nonlinear.pressure, study.solver.extra.get("nl_pressure"), study.solver.extra.get("explicit_pressure")),
        first_increment_given=t == _S.QUASI_STATIC and study.transient is not None
        and study.transient.initial_increment is not None,
    )
    return flags


def _modes_text(study: StudySpec, asked: int, how: str, found: int | None) -> str:
    """The row on the number of vibration modes: how many were asked for and, where a run gave it, how many were found."""
    lo, hi = study.modal.min_frequency, study.modal.max_frequency
    if found is None or found >= asked:
        text = f"The first {asked} modes are computed ({how}); higher modes are not reported."
        return text + (" Fewer are reported when fewer lie in the frequency range given." if found is None and (lo is not None or hi is not None) else "")
    count, one = "none" if found == 0 else str(found), found <= 1
    if lo is None and hi is None:
        return f"{asked} modes were asked for ({how}); {count} {'was' if one else 'were'} found."
    where = (f"between {format_quantity(lo, 'frequency')} and {format_quantity(hi, 'frequency')}" if lo is not None and hi is not None
             else f"below {format_quantity(hi, 'frequency')}" if hi is not None else f"above {format_quantity(lo, 'frequency')}")
    return f"{asked} modes were asked for ({how}); {count} {'lies' if one else 'lie'} {where}."


def _heat_steps_text(study: StudySpec) -> str | None:
    """The time steps of a transient heat run that gives none, in numbers; None where the run will refuse the time options."""
    steps = heat_time_steps(study)
    return None if steps is None else f"The time is cut into {steps[1]} equal steps of {format_quantity(steps[0], 'time')} (the default: no time step given)."


def _applies(types: frozenset, when: str | None, unless: str | tuple[str, ...] | None, t: StudyType, f: dict[str, bool]) -> bool:
    off = (unless,) if isinstance(unless, str) else (unless or ())
    return t in types and (when is None or f.get(when, False)) and not any(f.get(name, False) for name in off)


def _owner(study: StudySpec) -> list[Assumption]:
    out = []
    for text in study.assumptions:
        head, sep, _ = text.partition(":")
        topic = head.strip().lower() if sep and head.strip().lower() in TOPICS else "general"
        out.append(Assumption(text=text, source="owner", topic=topic))
    return out


def _item_defaults(study: StudySpec, facts: StudyFacts, f: dict[str, bool]) -> list[Assumption]:
    """Defaults inside list items: gravity direction, 'all bodies' selectors, friction, library materials."""
    t = StudyType(study.type)
    out = []
    for i, x in enumerate(study.loads):
        if isinstance(x, Gravity) and tuple(x.acceleration) == tuple(_field_default(x, "acceleration")):
            out.append(Assumption(
                text=f"loads[{i}] (gravity) uses the default {format_vector(x.acceleration, 'acceleration')}: "
                     "'down' is -Z of the CAD file's axes.", source="default", topic="load"))
        if isinstance(x, TemperatureChange) and x.bodies.by == "all" and f["multi_body"]:
            out.append(Assumption(text=f"loads[{i}] (temperature change) applies to all bodies (the default selector).",
                                  source="default", topic="load"))
    if t in STRUCT - {_S.MODAL} and not f["has_gravity"]:
        out.append(Assumption(text="Self-weight is not included (no gravity load given).", source="default", topic="load"))
    untimed = untimed_items(study) if t in (_S.QUASI_STATIC, _S.DYNAMIC) else []
    # gravity on a part that nothing holds, or that moves at time zero, is no sudden step: the part falls under it
    sudden = untimed if t == _S.QUASI_STATIC else sudden_items(study)
    falling = [path for path in untimed if path not in sudden]
    if sudden:
        how = ("ramps linearly from zero to its full size over the event" if t == _S.QUASI_STATIC else
               "acts at its full size from time zero, as a sudden step; the response can overshoot to about twice the static one")
        out.append(Assumption(text=f"With no amplitude given, {', '.join(sudden)} {how}.", source="default", topic="load"))
    if falling:
        out.append(Assumption(text=f"With no amplitude given, {', '.join(falling)} (gravity) acts at its full size from time zero. The part is not "
                                   "at rest on a support then, so it falls under it and there is no rest position it could overshoot.",
                              source="default", topic="load"))
    for i, c in enumerate(study.contacts):
        if c.kind == "frictional" and c.friction == _field_default(c, "friction"):
            out.append(Assumption(text=f"contacts[{i}] uses the default friction coefficient {c.friction:g}.",
                                  source="default", topic="contact"))
    if f["plasticity"]:
        for m in facts.materials_in_use():
            if material_yield(m) is None:
                out.append(Assumption(text=f"Material '{material_display_name(m)}' cannot yield: it has no yield strength and no plastic curve.",
                                      source="engine", topic="material"))
    if len(study.materials) == 1 and f["multi_body"] and study.materials[0].bodies.by == "all":
        out.append(Assumption(text="One material applies to all bodies (the default selector).",
                              source="default", topic="material"))
    for e in facts.material_entries:
        m = e.material
        if m is None or not is_generic(m):
            continue
        props = [f"E {format_quantity(m.youngs_modulus, 'pressure', 3)}", f"ν {m.poisson_ratio:g}",
                 f"ρ {format_quantity(m.density, 'density')}"]
        if m.yield_strength is not None:
            props.append(f"yield {format_quantity(m.yield_strength, 'pressure', 3)}")
        if f["temperature_to_strain"] and m.thermal_expansion is not None:
            props.append(f"α {format_quantity(m.thermal_expansion, 'expansion', 3)}")
        if f["heat_conduction"]:
            if m.conductivity is not None:
                props.append(f"k {format_quantity(m.conductivity, 'conductivity', 3)}")
            if f["heat_storage"] and m.specific_heat is not None:
                props.append(f"c {format_quantity(m.specific_heat, 'specific_heat', 3)}")
        out.append(Assumption(
            text=f"Material '{material_display_name(m)}' uses generic library values ({', '.join(props)}), not a "
                 "supplier's data sheet.", source="default", topic="material"))
    return out


#: Code of the geometry check that fails when a file names no length unit (``fea.geometry.store``).
UNIT_NOT_DECLARED = "unit_not_declared"


def _geometry_record(geometry: GeometryModel | None) -> list[Assumption]:
    if geometry is None:
        return []
    scale = f"({geometry.unit_scale_to_m:g} m per unit)"
    if any(c.code == UNIT_NOT_DECLARED and not c.passed for c in geometry.gate.checks):
        out = [Assumption(text=f"The file of '{geometry.name}' gives no unit; {geometry.length_unit} was assumed {scale}.", source="default", topic="geometry")]
    else:
        out = [Assumption(text=f"Lengths in '{geometry.name}' were read as {geometry.length_unit} {scale}, as the file states.", source="engine", topic="geometry")]
    for h in geometry.healing:
        if h.within_tolerance:
            dev = f" (largest change {format_quantity(h.max_deviation, 'length', 3)})" if h.max_deviation else ""
            out.append(Assumption(text=f"Geometry healing within tolerance ({h.operation}): {h.message}{dev}.",
                                  source="engine", topic="geometry"))
    # changes beyond tolerance: the confidence card's own wording, so the card lists each one once
    approved = any(c.code == HEALING_APPROVED_CODE for c in geometry.gate.checks)
    return out + healing_assumptions(geometry.healing, approved=approved) + _size_as_read(geometry)


def with_geometry(rows: list[Assumption], geometry: GeometryModel | None, *, stated: int = 0) -> list[Assumption]:
    """``rows`` with those about the geometry (its unit, its healing, its outside size) that are not among them yet, at their topic's place.

    The engines build their lists from the mesh alone; the run knows the geometry and adds this to the result of every one of them.
    ``stated``: how many of the owner's own statements stand first; they stay there."""
    have = {a.text for a in rows}
    more = [a for a in _geometry_record(geometry) if a.text not in have]
    later = TOPICS[TOPICS.index("geometry") + 1:]
    at = next((i for i, a in enumerate(rows) if i >= stated and a.topic in later), len(rows))
    return [*rows[:at], *more, *rows[at:]]


def _size_as_read(geometry: GeometryModel) -> list[Assumption]:
    """The outside size in the unit of the file. A file that states the wrong unit gives a part of a plausible size, 25.4 or 1000 times
    off, and nothing in the file or the study can show it: only a person who knows the part can."""
    lo, hi = geometry.bbox[:3], geometry.bbox[3:]
    sides = [(b - a) / geometry.unit_scale_to_m for a, b in zip(lo, hi, strict=True)]
    if not all(math.isfinite(s) for s in sides):
        return []
    size = " x ".join(f"{s:.5g}" for s in sides)
    return [Assumption(text=f"Read in {geometry.length_unit}, '{geometry.name}' is {size} {geometry.length_unit} on the outside. The app cannot tell a wrong unit "
                            "from a right one: compare this size with the real part.", source="engine", topic="geometry")]


#: How the mesher came to its element size (``ResolvedRecipe.size_source``) in words.
_SIZE_FROM = {
    "bounding_box": "from the '{level}' fidelity level: a share of the model's diagonal",
    "wall_thickness": "from the wall thickness given and the elements wanted through it",
    "estimated_thickness": "from an estimated wall thickness and the elements the '{level}' fidelity level wants through it",
    "estimated_thickness_capped": "the finest the '{level}' fidelity level goes to by itself; the estimated wall thickness asked for smaller ones",
    "estimated_thickness_limited": "as fine as the limit on the number of nodes allows; the estimated wall thickness asked for smaller ones",
}
#: The same where the recipe gives the number of elements through a wall: that number is the owner's, not the level's.
_SIZE_FROM_ASKED = {
    "estimated_thickness": "from an estimated wall thickness and the {asked} elements asked for through it",
    "estimated_thickness_capped": "the finest the '{level}' fidelity level goes to by itself; the {asked} elements asked for through the estimated wall "
                                  "would take smaller ones",
    "estimated_thickness_limited": "as fine as the limit on the number of nodes allows; the {asked} elements asked for through the estimated wall would "
                                   "take smaller ones",
}
#: Recipe settings compared to see whether a study's own mesh settings are those of the mesh that was used.
_RECIPE_FIELDS = ("fidelity", "size", "min_size", "elements_per_circle", "elements_through_thickness", "curved", "conformal_interfaces", "envelope")
_RECIPE_LENGTHS = ("size", "min_size", "envelope")
#: Elements measured for the typical edge of a mesh that carries no record of its size.
_MEASURED_ELEMENTS = 20_000


def _asked_through(recipe: Mapping[str, Any]) -> Any:
    """The number of elements through a wall that a recipe gives, by its field or by the older key in ``extra``; None without one."""
    asked = recipe.get("elements_through_thickness")
    return (recipe.get("extra") or {}).get("elements_through_thickness") if asked is None else asked


def _size_reason(resolved: Mapping[str, Any], recipe: Mapping[str, Any], level: str) -> tuple[str, bool]:
    """Where the element size came from, in words, and whether it is the size that was given.

    "As given" is what the recipe says, not what the mesh has: ``_mesh_values`` asks ``fea.mesh.size_check.size_missed`` for that."""
    given, asked = recipe.get("size"), _asked_through(recipe)
    source = str(resolved.get("size_source") or ("given" if given is not None else ""))
    if given is not None and source == "given":
        return "as given", True
    table = _SIZE_FROM if asked is None else {**_SIZE_FROM, **_SIZE_FROM_ASKED}
    text = table.get(source, "chosen by the mesher").format(level=level, asked=asked)
    return text + (f"; finer than the {format_quantity(given, 'length', 3)} given" if given is not None else ""), False


def _local_sizes(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """The local sizes of a recipe in a form that can be compared; one whose faces are still a rule is left out, because it cannot be."""
    faces = [(sorted(r["faces"]["ids"]), r["size"]) for r in recipe.get("refinements") or [] if (r.get("faces") or {}).get("by") == "id"]
    return {"refinements": sorted(faces), "point_sizes": sorted([list(p["point"]), p["size"], p.get("radius") or 0.0] for p in recipe.get("point_sizes") or [])}


def mesh_settings_not_used(asked: MeshRecipe, meta: Mapping[str, Any], *, written: Sequence[str] | None = None) -> dict[str, str]:
    """The mesh settings a study gives (away from their defaults) that the mesh of its run was not made with: setting -> why.

    ``meta`` is the record of the mesh. A run takes a finished mesh, so such a setting did nothing. Threads and the repeatable
    order of meshing are left out: they do not change what the mesh is meant to be.

    ``written``: the names of the mesh settings the owner wrote in the study, where the caller knows them (the study itself
    cannot tell a setting written at its default from one left out). A setting in it counts as given also at its default:
    ``mesh.fidelity = 'accurate'`` written for a run on a quick mesh was not used either.

    A local size of the study whose faces are ids is looked for among the local sizes of the mesh as they were settled when
    it was made (``resolved``), not only in its recipe: a mesh made with a rule ('the holes of 6 mm radius') has that size
    on the faces the rule chose, and a study that carries the settled form asks for nothing else.
    """
    made = meta.get("recipe") or {}
    wrote = set(written or ())
    if not made or (asked == type(asked)() and not wrote):
        return {}
    mine, plain, out = asked.model_dump(mode="json"), type(asked)().model_dump(mode="json"), {}

    def words(name: str, value: Any) -> str:
        return format_quantity(value, "length") if name in _RECIPE_LENGTHS and value is not None else repr(value)

    for name in _RECIPE_FIELDS:
        given, usual = mine.get(name), plain.get(name)  # a recipe leaves out what was added later and is not set
        its = made.get(name, usual)
        if given != its and (given != usual or name in wrote):
            out[f"mesh.{name} = {words(name, given)}"] = "the mesh of this run was made " + (
                "without one" if its is None else f"with {words(name, its)}")
    local, its_local = _local_sizes(mine), _local_sizes(made)
    its_local["refinements"] += [(sorted(int(i) for i in r.get("face_ids") or []), r.get("size"))
                                 for r in (meta.get("resolved") or {}).get("refinements") or []]
    for name, what in (("refinements", "sizes on faces"), ("point_sizes", "sizes around points")):
        missing = [x for x in local[name] if x not in its_local[name]]
        if missing:
            out[f"mesh.{name} ({len(missing)})"] = f"the mesh of this run was made without these {what}"
    for key, value in (mine.get("extra") or {}).items():
        its = (made.get("extra") or {}).get(key)
        if value != its:
            out[f"mesh.extra['{key}'] = {value!r}"] = f"the mesh of this run was made {'without it' if its is None else f'with {its!r}'}"
    return out


def mesh_settings_text(unused: Mapping[str, str]) -> str:
    """The sentence of a result about ``mesh_settings_not_used``."""
    return ("The mesh settings written in the study were not used: " + "; ".join(f"{name} ({why})" for name, why in unused.items())
            + ". A run takes a finished mesh and never makes one; the other mesh rows say how this one was made.")


def _mesh_values(study: StudySpec, facts: StudyFacts, meta: Mapping[str, Any],
                 written: Sequence[str] | None = None) -> tuple[set[str], list[Assumption]]:
    """The settings the mesh of this run was really made with: ``(default rows they replace, rows)``.

    A value given in the recipe is the owner's, one the fidelity level filled in is a default. ``written``: see
    ``mesh_settings_not_used``.
    """
    resolved, recipe = meta.get("resolved") or {}, meta.get("recipe") or {}
    size = resolved.get("size") or meta.get("target_edge_length_m")
    out: list[Assumption] = []

    def add(text: str, given: bool) -> None:
        out.append(Assumption(text=text, source="owner" if given else "default", topic="mesh"))

    if not size:
        if facts.mesh is not None and facts.mesh.n_tets:
            out.append(Assumption(text=f"The mesh has {facts.mesh.n_tets:,} elements with a typical edge of {format_quantity(_typical_edge(facts.mesh), 'length', 3)} "
                                       "(measured); it carries no record of the settings it was made with.", source="engine", topic="mesh"))
        return {"mesh_size", "mesh_curvature", "mesh_through_thickness", "mesh_curved"} if out else set(), out
    level = str(resolved.get("fidelity") or recipe.get("fidelity") or "accurate")
    drop = {"mesh_size", "mesh_curvature", "mesh_through_thickness"}
    if level != "accurate":
        drop.add("mesh_fidelity")
    from fea.mesh.size_check import size_missed  # here: the meshing package is not needed to read a study

    missed = size_missed(meta, facts.geometry)
    why, size_given = _size_reason(resolved, recipe, level)
    if missed is None:
        add(f"The element size is {format_quantity(size, 'length', 3)} ({why}).", size_given)
    else:  # the mesh does not have the size that was asked for: a fact about the mesh, not the owner's value
        said = (f"An element size of {format_quantity(size, 'length', 3)} was asked for, and the mesh does not have it." if size_given
                else f"The element size is {format_quantity(size, 'length', 3)} ({why}).")
        out.append(Assumption(text=f"{said} {missed.text}", source="engine", topic="mesh"))
    circle = resolved.get("elements_per_circle")
    if circle is not None:
        given = recipe.get("elements_per_circle") is not None
        why = "as given" if given else f"from the '{level}' fidelity level"
        floor = resolved.get("min_size")
        text = (f"Curved faces get about {circle} elements around a full circle ({why})"
                + (f", but none smaller than {format_quantity(floor, 'length', 3)}." if floor else ".")) if circle else (
                    f"Curved faces are not refined: elements around a circle is 0 ({why}), so they get the element size above.")
        add(text, given)
    out += _through_wall(resolved, recipe, float(size), level)
    curved = meta.get("curved", resolved.get("curved"))
    if curved is False:
        given = recipe.get("curved") is False
        drop.add("mesh_curved")
        add(f"Elements are straight-sided ({'as given' if given else 'this mesher makes no curved ones'}): round faces are followed by flat facets, "
            "which changes areas, volumes and the stress at small radii a little.", given)
    for r in resolved.get("refinements") or []:
        ids = [int(i) for i in r.get("face_ids") or []]
        add(f"The element size is {format_quantity(r['size'], 'length', 3)} on {faces_text(ids, facts)} (as given).", True)
    for r in resolved.get("point_sizes") or []:
        at = ", ".join(f"{1000 * float(x):g}" for x in r["point"])
        add(f"The element size is {format_quantity(r['size'], 'length', 3)} within {format_quantity(r['radius'], 'length', 3)} of ({at}) mm (as given).", True)
    ignored = [*(resolved.get("ignored_extra") or []), *(meta.get("ignored_options") or [])]
    if ignored:
        out.append(Assumption(text=f"Mesh settings that were given and that this mesher does not use: {', '.join(map(str, ignored))}.",
                              source="engine", topic="mesh"))
    unused = mesh_settings_not_used(study.mesh, meta, written=written)
    if unused:
        out.append(Assumption(text=mesh_settings_text(unused), source="engine", topic="mesh"))
        drop |= {"mesh_fidelity", "mesh_curved", "mesh_conformal"}
    return drop, out


def _through_wall(resolved: Mapping[str, Any], recipe: Mapping[str, Any], size: float, level: str) -> list[Assumption]:
    """How many elements the mesher aimed at through the thinnest wall; the count on the finished mesh is the card's."""
    if not resolved:
        return []
    asked, wall, wanted = _asked_through(recipe), resolved.get("wall_thickness"), resolved.get("elements_through_thickness")
    if not wall:
        text = "The number of elements through a wall was not set: it follows from the element size."
        if asked is not None:
            text = f"{asked} elements through a wall were asked for and not used: no wall thickness is known."
        return [Assumption(text=text, source="default" if asked is None else "engine", topic="mesh")]
    known = "given" if resolved.get("wall_thickness_source") == "given" else "estimated as 2 x volume / surface area"
    has = wall / size
    text = f"The size gives about {has:.2g} element{'' if f'{has:.2g}' == '1' else 's'} through a wall of {format_quantity(wall, 'length', 3)} ({known})"
    if wanted:
        text += f"; {wanted} {'were asked for' if asked is not None else f'is what the {level!r} fidelity level aims at'}"
    if known != "given":
        text += ". The confidence card has the number measured on the finished mesh"
    return [Assumption(text=text + ".", source="default" if asked is None else "owner", topic="mesh")]


def _typical_edge(mesh: Mesh) -> float:
    """Median corner-to-corner edge of up to ``_MEASURED_ELEMENTS`` elements, in m."""
    corners = mesh.nodes[mesh.tets[:: max(1, mesh.n_tets // _MEASURED_ELEMENTS), :4]]
    pairs = np.array([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)])
    return float(np.median(np.linalg.norm(corners[:, pairs[:, 0]] - corners[:, pairs[:, 1]], axis=2)))


def _mesh_record(meta: Mapping[str, Any]) -> list[Assumption]:
    """What the mesher itself wrote down, and the wall thickness it had to guess."""
    out = [Assumption(text=str(text), source="engine", topic="mesh") for text in meta.get("assumptions") or []]
    resolved = meta.get("resolved") or {}
    thickness = resolved.get("wall_thickness")
    if thickness and resolved.get("wall_thickness_source") == "estimated" and "estimated" in str(resolved.get("size_source")):
        out.append(Assumption(
            text=f"The element size rests on an estimated wall thickness of {format_quantity(thickness, 'length', 3)} "
                 "(2 x volume / surface area), not a measured one.", source="default", topic="mesh"))
    return out


#: The in-house linear solvers by the name a result gives them.
_SOLVER_NAMES = {"cudss": "cuDSS (direct)", "mumps": "MUMPS (direct)", "cholmod": "CHOLMOD (direct)", "superlu": "SuperLU (direct)",
                 "pcg_amg": "conjugate gradients with algebraic multigrid"}
#: Settings of ``nonlinear`` that cut a load into steps; an explicit run and a model solved in one step have none.
_LOAD_STEPS = ("initial_increment", "min_increment", "max_increment", "max_increments")
#: (engine, field) -> the key of ``solver.extra`` that takes the place of the field without being its older name: the key has the row.
_GIVEN_BY_KEY = {("nonlinear", "solver.integration"): "nl_rule_points"}
#: Linear solvers that factor the matrix on the CPU: ``solver.tolerance`` changes nothing in their answer (measured, bit for bit).
_DIRECT_ON_CPU = ("superlu", "mumps", "cholmod")
#: What the in-house buckling solve works to unless a smaller number is given (``fea.studies.inhouse_structural.EIGEN_TOLERANCE``).
_BUCKLING_ACCURACY = 1e-10


def _engine_for(study: StudySpec, engine: str | None) -> str:
    """The engine (a name of ``fea.studies.extras.ENGINES``) that runs a study; ``engine``: "ccx", "inhouse", or None when not known."""
    from fea.studies.extras import engine_of as engine_for

    implicit = StudyType(study.type) in (_S.QUASI_STATIC, _S.DYNAMIC) and (study.transient is None or study.transient.scheme != "explicit")
    return engine_for(StudyType(study.type).value, "ccx" if engine == "ccx" or (engine is None and implicit) else "inhouse")


def _foreign_keys(study: StudySpec, explicit: bool, options: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Every key of ``solver.extra`` that the in-house engine of this run did not read: key -> why.

    ``options``: the options a linear run asked for on its way; a key of its own table that is not there had no part in it."""
    from fea.studies.extras import ENGINES, LINEAR_OPTIONS, engine_that_reads, keys_read
    from fea.studies.extras import engine_of as engine_for

    kind = StudyType(study.type).value
    engine, out = "explicit" if explicit else engine_for(kind, "inhouse"), {}
    read = keys_read(engine, kind)
    for key in study.solver.extra:
        if key == "error_estimate":  # the confidence card reads that one, whoever solved
            continue
        if key in read:
            if options is not None and key in LINEAR_OPTIONS and key not in options:
                out[key] = (f"solver.linear_solver = '{study.solver.linear_solver}' names the solver" if study.solver.linear_solver is not None and key != "gpu_assembly_min_elements"
                            else "this run came to no choice that it decides")
            continue
        owner = engine_that_reads(key)
        out[key] = "no part of the program reads it" if owner is None else f"it is an option of {ENGINES[owner]}" + (
            " in another kind of study" if owner == engine else "")
    return out


def _why_on_cpu(study: StudySpec, provenance: Provenance, name: str) -> str:
    """Why the equations of a run with device 'gpu' were solved on the CPU, as the end of a sentence; empty when the run did not record it."""
    if study.solver.linear_solver not in (None, "auto") and study.solver.linear_solver == provenance.linear_solver:
        return f": {name}, which solver.linear_solver names, runs on the CPU only"
    notes = [n for n in provenance.notes if "GPU" in n or "CUDA" in n or "'gpu'" in n]
    if any("small_system_dofs" in n for n in notes):
        more = provenance.model_extra or {}
        small, sizes = more.get("options", {}).get("small_system_dofs"), [r["n"] for r in more.get("linear_systems") or []]
        if small and sizes and max(sizes) > small:  # the note is about a smaller system of the same run
            return "; the notes of the run say why"
        return (f": a system of at most {small} unknowns" if small else ": so small a system") + " is solved there (solver.extra['small_system_dofs'] = 0 sends it to the GPU)"
    return "; the notes of the run say why" if notes else ""


def _can_touch(study: StudySpec) -> bool:
    """Whether an explicit run of the study has anything that can touch."""
    extra = study.solver.extra
    return bool(study.contacts or study.general_contact is not None or study.rigid_walls or extra.get("explicit_rigid_walls") or extra.get("explicit_general_contact"))


def _has_friction(study: StudySpec) -> bool:
    """Whether any contact or wall of an explicit run of the study has friction: named pairs, general contact and rigid walls, by either name."""
    extra, asked = study.solver.extra, study.general_contact
    walls = extra.get("explicit_rigid_walls") or ()
    given = [extra.get("explicit_general_contact"), *([walls] if isinstance(walls, Mapping) else walls)]
    return any(c.kind == "frictional" and c.friction > 0.0 for c in study.contacts) or (asked is not None and asked.friction > 0.0) \
        or any(w.friction > 0.0 for w in study.rigid_walls) or any(isinstance(g, Mapping) and g.get("friction", 0.0) > 0.0 for g in given)


def _changed_keys(study: StudySpec, table: Mapping[str, tuple[Any, str]], *keys: str) -> tuple[str, ...]:
    """Those of these keys of ``solver.extra`` that the study gives away from their defaults."""
    extra = study.solver.extra
    return tuple(k for k in keys if extra.get(k) is not None and extra[k] != table[k][0])


def _idle_event_keys(study: StudySpec) -> dict[str, str]:
    """Keys of the explicit engine that this event has no use for, given its other settings: key -> why."""
    from fea.explicit.extras import EXTRA_OPTIONS as table

    out: dict[str, str] = {}
    if StudyType(study.type) != _S.QUASI_STATIC:
        out.update(dict.fromkeys(_changed_keys(study, table, "explicit_quasi_static_steps"), "only a quasi-static event raises the mass to get down to a number of steps"))
    elif study.solver.extra.get("explicit_mass_scaling_dt") is not None:
        out.update(dict.fromkeys(_changed_keys(study, table, "explicit_quasi_static_steps"), "solver.extra['explicit_mass_scaling_dt'] gives the time step itself"))
    if not _can_touch(study):
        out.update({k: "nothing can touch in this study" for k in study.solver.extra if k.startswith("explicit_contact_")})
    elif not _has_friction(study):
        out.update(dict.fromkeys(_changed_keys(study, table, "explicit_contact_friction_stiffness"), "no contact and no wall has friction"))
    return out


def _idle_newton_keys(study: StudySpec) -> dict[str, str]:
    """Keys of the nonlinear solver that this run has no use for, given its other settings: key -> why."""
    from fea.nonlinear.extras import EXTRA_OPTIONS as table

    out: dict[str, str] = {}
    value = {k: study.solver.extra.get(k, default) for k, (default, _) in table.items()}
    if _follows_arc(study) and value["nl_arc_full_load_stop"] is False:  # with it, the increment that ends on the full load is one of load control
        out.update(dict.fromkeys(_changed_keys(study, table, "nl_line_search", "nl_line_search_tolerance", "nl_line_search_steps"),
                                 "the load path is followed by arc length, which makes no line search"))
    elif value["nl_line_search"] is False:
        out.update(dict.fromkeys(_changed_keys(study, table, "nl_line_search_tolerance", "nl_line_search_steps"),
                                 "solver.extra['nl_line_search'] = False switches the line search off"))
    # an increment that was cut short to end on a load point is followed by one of its own size when it was hard, whatever the factor
    never_smaller = value["nl_shrink_factor"] == 1.0 and not value["nl_load_points"]
    if never_smaller:
        out.update(dict.fromkeys(_changed_keys(study, table, "nl_shrink_iterations"), "solver.extra['nl_shrink_factor'] = 1.0 makes no increment smaller"))
    # an increment that is easy and hard at once counts as easy, so the limit for easy ones then still decides
    if value["nl_growth_factor"] == 1.0 and (never_smaller or value["nl_grow_iterations"] <= value["nl_shrink_iterations"]):
        out.update(dict.fromkeys(_changed_keys(study, table, "nl_grow_iterations"), "solver.extra['nl_growth_factor'] = 1.0 makes no increment larger"))
    return out


def _follows_arc(study: StudySpec) -> bool:
    return bool(study.nonlinear.arc_length or study.solver.extra.get("nl_arc_length"))


def _run_facts(study: StudySpec, provenance: Provenance) -> tuple[set[str], list[Assumption], dict[str, str]]:
    """What computed an in-house result: ``(default rows replaced, rows, settings that had no part in it)``.

    The third is ``settings_not_used``; every entry has a row too, except where the engine's own adapter writes it."""
    s, t, more = study.solver, StudyType(study.type), provenance.model_extra or {}
    explicit = more.get("engine") == "explicit"
    out: list[Assumption] = []
    not_used: dict[str, str] = {}

    def add(text: str, source: str = "engine") -> None:
        out.append(Assumption(text=text, source=source, topic="solver"))

    def unused(group: Any, prefix: str, names: tuple[str, ...], why: str) -> None:
        given = [f"{prefix}.{n} = {getattr(group, n)!r}" for n in names if getattr(group, n) != _field_default(group, n)]
        if given:
            not_used.update(dict.fromkeys(given, why))
            add(f"{', '.join(given)} {'was' if len(given) == 1 else 'were'} given and {'is' if len(given) == 1 else 'are'} not used: {why}.")

    def unused_keys(keys: Mapping[str, str]) -> None:
        for key, why in keys.items():
            not_used[f"solver.extra['{key}'] = {s.extra[key]!r}"] = why
            add(f"solver.extra['{key}'] was given and is not used: {why}.")

    unused_keys(_foreign_keys(study, explicit, more.get("options") if t in LINEAR | THERMAL and not explicit else None))
    unused(s, "solver", ("ccx_build",), "the in-house solver ran, not CalculiX")
    if explicit or not provenance.linear_solver:  # no equations: the explicit adapter states its own arithmetic
        if explicit:
            unused(s, "solver", ("linear_solver", "tolerance", "threads"), "an explicit run solves no equations")
            steps = "the time step of an explicit run follows from the smallest element"
            unused(study.nonlinear, "nonlinear", _LOAD_STEPS, steps)
            if study.transient is not None:
                unused(study.transient, "transient", ("initial_increment",), steps)
            if s.precision == "emulated":
                not_used["solver.precision = 'emulated'"] = "an explicit run computes in single precision with it, the same as with 'mixed'"
            if s.extra.get("explicit_pressure") is not None and not any(isinstance(x, PressureLoad) for x in study.loads):
                unused_keys({"explicit_pressure": "the study has no pressure load"})
            unused_keys(_idle_event_keys(study))
        return set(), out, not_used
    replaced = {"solver_precision", "solver_precision_eigen", "solver_precision_nonlinear", "solver_precision_event", "linear_solver"}
    ran, label = more.get("solve_device") or provenance.device or "cpu", str(provenance.precision or "fp64")
    name = _SOLVER_NAMES.get(provenance.linear_solver, provenance.linear_solver)
    text = f"The equations were solved by {name} on {device_text(ran)} in {arithmetic_text(label)}"
    if provenance.residual is not None and not more.get("residual_meaning"):
        text += f", to a relative residual of {provenance.residual:.1e}"
    add(text + ".")
    if s.device == "gpu" and ran == "cpu":
        why = _why_on_cpu(study, provenance, name)
        half = next((words for key, words in (("assembly_device", "the matrices were assembled"), ("element_device", "the elements were computed"))
                     if str(more.get(key) or "cpu") != "cpu"), "")
        add(f"solver.device = 'gpu' was given and the equations were solved on the CPU all the same{why}." + (f" Only {half} on the GPU." if half else ""))
        if not half:  # it did act on that half
            not_used["solver.device = 'gpu'"] = f"the equations were solved on the CPU{why}"
    if s.linear_solver not in (None, "auto", provenance.linear_solver):
        told = "; the notes of the run say why" if any(s.linear_solver in n for n in provenance.notes) else ""
        add(f"solver.linear_solver = '{s.linear_solver}' was given and '{provenance.linear_solver}' solved the equations{told}.")
        not_used[f"solver.linear_solver = '{s.linear_solver}'"] = f"'{provenance.linear_solver}' solved the equations{told}"
    elif s.linear_solver == provenance.linear_solver:
        add(f"The linear solver is '{s.linear_solver}' (as given).", "owner")
    if t == _S.NONLINEAR_STATIC:
        pressed = any(isinstance(x, PressureLoad) for x in study.loads)
        if not pressed:
            unused(study.nonlinear, "nonlinear", ("load_stiffness",), "the study has no pressure load")  # its direction: _without_effect
            unused_keys({k: "the study has no pressure load" for k in ("nl_pressure", "nl_load_stiffness") if s.extra.get(k) is not None})
        elif more.get("options", {}).get("pressure") == "dead":
            unused(study.nonlinear, "nonlinear", ("load_stiffness",), "the pressure does not follow the deformed faces")
            unused_keys({k: "the pressure does not follow the deformed faces" for k in ("nl_load_stiffness",) if s.extra.get(k) is not None})
        if s.extra:
            idle = _idle_newton_keys(study)
            unused_keys(idle)
            if _follows_arc(study) and any(k.startswith("nl_line_search") and k not in idle for k in s.extra):
                add("The load path is followed by arc length, which makes no line search; only an increment that ends on the full load can make one.")
        if "nl_rule_points" in s.extra and s.integration == "full":  # "calculix" also sets the rule of the loads, so it still acts
            unused(s, "solver", ("integration",), "solver.extra['nl_rule_points'] gives the number of points itself")
        replaced.add("solver_tolerance")
        unused(s, "solver", ("tolerance",), "the nonlinear solver judges an increment by nonlinear.residual_tolerance and nonlinear.correction_tolerance")
    elif provenance.linear_solver in _DIRECT_ON_CPU:
        replaced.add("solver_tolerance")
        unused(s, "solver", ("tolerance",), f"{name} factors the matrix, so its answer is the same whatever is asked")
    elif s.tolerance != _field_default(s, "tolerance"):
        replaced.add("solver_tolerance")
        add(f"Linear solves aim for a relative residual of {s.tolerance:g} (as given).", "owner")
    if t == _S.BUCKLING:
        replaced.add("buckling_accuracy")
        asked = float(study.buckling.accuracy)
        add(f"Buckling factors are solved to a relative accuracy of {min(asked, _BUCKLING_ACCURACY):g}"
            + (f": finer than the {asked:g} of buckling.accuracy, which only a smaller number changes." if asked > _BUCKLING_ACCURACY else " (as given)."),
            "engine" if asked > _BUCKLING_ACCURACY else "owner")
        if asked > _BUCKLING_ACCURACY and asked != _field_default(study.buckling, "accuracy"):
            not_used[f"buckling.accuracy = {asked:g}"] = f"the in-house solver works to {_BUCKLING_ACCURACY:g} unless a smaller number is given"
    why = None
    if s.precision == "mixed" and "fp32" not in label:
        why = ("Newton's method needs an FP64 factorization" if t == _S.NONLINEAR_STATIC else "eigenvalues need an FP64 factorization" if t in EIGEN
               else "it acts on the GPU only" if ran == "cpu" else "FP32 was not accurate enough for this model")
    elif s.precision == "emulated" and "emu" not in label:
        why = "it acts on the GPU only" if ran == "cpu" else "it was not available"
    elif s.precision == "double" and label.startswith(("fp32", "fp64emu")):
        why = "it was not available"
    default = s.precision == _field_default(s, "precision")
    if why:
        add(f"The precision setting '{s.precision}'{' (the default)' if default else ''} was not used: {why}.", "default" if default else "engine")
        if not default:
            not_used[f"solver.precision = '{s.precision}'"] = why
    elif not default:
        add(f"The precision setting is '{s.precision}' (as given).", "owner")
    return replaced, out, not_used


def _without_effect(study: StudySpec, engine: str | None = None) -> dict[str, str]:
    """Settings that the study itself leaves without effect: options of other study types, the direction of a pressure that is not there,
    temperatures and flows that nothing depends on: setting -> why. True of every engine but for what ``engine`` ("ccx" or "inhouse") adds."""
    t, out = StudyType(study.type), {}
    a_study = f"{'an' if t.value[0] in 'aeiou' else 'a'} {t.value} study"

    def given(group: Any, prefix: str, why: str, names: tuple[str, ...] | None = None) -> None:
        for n in type(group).model_fields if names is None else names:
            if (v := getattr(group, n)) != _field_default(group, n):
                out[f"{prefix}.{n} = {f'{v:g}' if isinstance(v, float) else repr(v)}"] = why

    if t not in NONLINEAR:
        given(study.nonlinear, "nonlinear", f"{a_study} follows no load path and changes neither shape nor material as it goes")
    elif not any(isinstance(x, PressureLoad) for x in study.loads):
        given(study.nonlinear, "nonlinear", "the study has no pressure load", ("pressure",))
    if t != _S.MODAL:
        given(study.modal, "modal", f"{a_study} looks for no vibration modes")
    if t != _S.BUCKLING:
        given(study.buckling, "buckling", f"{a_study} looks for no buckling loads")
    elif engine == "ccx" and study.solver.extra.get("ccx_buckle_accuracy") is not None:
        given(study.buckling, "buckling", "solver.extra['ccx_buckle_accuracy'] gives it, and CalculiX takes that one", ("accuracy",))
    if t in COOLING and study.environment is not None and not moving_air(study.environment):
        why = f"the {study.environment.fluid} is still, and only a flow along a face turns turbulent"
        given(study.environment, "environment", why, ("critical_reynolds",))
        if study.solver.extra.get("critical_reynolds") is not None:
            out[f"solver.extra['critical_reynolds'] = {study.solver.extra['critical_reynolds']!r}"] = why
    timed = t in (_S.QUASI_STATIC, _S.DYNAMIC) or (t in THERMAL and study.thermal_options.transient)
    if study.transient is not None and not timed:
        out[f"transient (duration {format_quantity(study.transient.duration, 'time')})"] = f"{a_study} has no time steps" + (
            " unless thermal_options.transient is true" if t in THERMAL - COOLING else "")
    if t not in THERMAL:
        given(study.thermal_options, "thermal_options", f"{a_study} solves no temperatures")
    elif not timed and not any(isinstance(c, Radiation) for c in study.thermal):  # with radiation it is where the iteration starts
        given(study.thermal_options, "thermal_options", "steady temperatures do not depend on where they start", ("initial_temperature",))
    if study.reference_temperature != _field_default(study, "reference_temperature") and not study_flags(study)["temperature_to_strain"]:
        out[f"reference_temperature = {format_quantity(study.reference_temperature, 'temperature')}"] = (
            "nothing in this study changes the temperature of a part that can strain" if t in STRUCT else f"{a_study} has no strain to measure from it")
    if study.solver.extra.get("error_estimate") is False and t not in (_S.STATIC, _S.THERMAL_STRESS):
        out["solver.extra['error_estimate'] = False"] = "the stress error is estimated in a static and a thermal stress study only"
    return out


def settings_not_used(study: StudySpec, provenance: Provenance, *, mesh_meta: Mapping[str, Any] | None = None,
                      mesh_written: Sequence[str] | None = None) -> dict[str, str]:
    """Every setting a study gives (away from its default) that its finished run did not use: ``"path = value"`` -> why.

    For a CalculiX run the list is the one its own provenance holds (``fea.ccx.extras.unused_settings``), with the options that
    belong to other study types. ``mesh_meta``: the record of the mesh, to name the mesh settings it was not made with.
    ``mesh_written``: the mesh settings the owner wrote, also at their defaults (``mesh_settings_not_used``)."""
    more = provenance.model_extra or {}
    engine = engine_of(provenance.backend)
    out = dict(more.get("settings_not_used") or {}) if engine == "ccx" else _run_facts(study, provenance)[2]
    return {**out, **_without_effect(study, engine), **mesh_settings_not_used(study.mesh, mesh_meta or {}, written=mesh_written)}


def _older_names(study: StudySpec, engine: str) -> dict[str, tuple[str, Any]]:
    """Fields of the study that are given under their older name in ``solver.extra``: path -> (key, value)."""
    if not study.solver.extra:
        return {}
    from fea.studies.extras import keys_read, newer_name

    read = keys_read(engine, StudyType(study.type).value)
    return {path: (key, value) for key, value in study.solver.extra.items() if value is not None and key in read and (path := newer_name(key))}


#: How a row says that the settings in front of these words had no part in the run.
_NOT_USED = re.compile(r" (?:was|were) given and (?:is|are) not used: ")


def _states_option(row: Assumption, key: str, owners_words: Sequence[str]) -> bool:
    """Whether a row already tells what became of a key of ``solver.extra``: a row that gives the setting as the owner's, or one that says
    it was not used. Any other row that names the key (advice, a reason, the owner's free text) does not say what was given."""
    if row.text in owners_words:
        return False
    unused = _NOT_USED.search(row.text)
    about = row.text[:unused.start()] if unused else row.text if row.source == "owner" else ""
    return re.search(rf"\b{re.escape(key)}\b", about) is not None


def given_options(study: StudySpec, engine: str, said: list[Assumption]) -> list[Assumption]:
    """One owner row for each key of ``solver.extra`` that the engine of the run read, unless a row in ``said`` states it (``_states_option``)."""
    from fea.studies.extras import keys_read, newer_name, option_tables

    read, tables = keys_read(engine, StudyType(study.type).value) if study.solver.extra else frozenset(), option_tables() if study.solver.extra else {}
    out = []
    for key, value in study.solver.extra.items():
        if key not in read and not (key == "error_estimate" and StudyType(study.type) in (_S.STATIC, _S.THERMAL_STRESS)):
            continue
        default, meaning = next((table[key] for table in tables.values() if key in table), (None, ""))
        plain = list(default) if isinstance(default, tuple) else default
        if value is None or (value == plain and key not in _GIVEN_BY_KEY.values()) or newer_name(key) or any(_states_option(a, key, study.assumptions) for a in said):
            continue
        usual = "" if plain is None else f"; {plain!r} by default"
        out.append(Assumption(text=f"solver.extra['{key}'] is {value!r} (as given{usual}). {meaning}".rstrip(), source="owner", topic="solver"))
    return out


def _unused_inputs(study: StudySpec, t: StudyType, f: dict[str, bool], engine: str | None) -> list[Assumption]:
    """Loads, conditions and curves the study holds that its type does not use."""
    kind, out = f"{t.value} study", []
    if study.thermal and not f["heat_conduction"]:
        out.append(f"The {len(study.thermal)} thermal condition(s) of the study have no effect: this {kind} solves no temperatures.")
    if study.loads and t in THERMAL - STRUCT:
        out.append(f"The {len(study.loads)} structural load(s) of the study have no effect: a {kind} solves temperatures only.")
    if study.environment is not None and t != _S.ELECTRONICS_COOLING:
        out.append(f"The cooling environment of the study has no effect: it acts in electronics_cooling studies only, not in a {kind}.")
    if t in LINEAR | THERMAL and not f["transient_thermal"]:
        names = sorted({a for x in (*study.supports, *study.loads, *study.thermal) if (a := getattr(x, "amplitude", None))})
        if names:
            out.append(f"Amplitude(s) {', '.join(names)} have no effect: a {kind} without time steps applies the full value.")
    rows = [Assumption(text=text, source="engine", topic="load") for text in out]
    by_why: dict[str, list[str]] = {}
    for setting, why in _without_effect(study, engine).items():
        by_why.setdefault(why, []).append(setting)
    return rows + [Assumption(text=f"{', '.join(names)} {'was' if len(names) == 1 else 'were'} given and {'is' if len(names) == 1 else 'are'} not used: {why}.",
                              source="engine", topic="solver") for why, names in by_why.items()]


def _thermal_conditions(study: StudySpec, facts: StudyFacts, f: dict[str, bool]) -> list[Assumption]:
    """Every heat source, film, radiation and fixed temperature with its values, in the words of ``describe``."""
    if not f["heat_conduction"]:
        return []
    out = [Assumption(text=item_text(c, facts) + ".", source="owner", topic="load") for c in study.thermal]
    if f["cooling_environment"]:
        out.append(Assumption(text=environment_text(study.environment, facts) + ".", source="engine", topic="load"))
    return out


def collect_assumptions(
    study: StudySpec,
    *,
    mesh: Mesh | None = None,
    geometry: GeometryModel | None = None,
    materials: dict[int, Material] | None = None,
    provenance: Provenance | None = None,
    engine: str | None = None,
    mesh_meta: Mapping[str, Any] | None = None,
    modes_found: int | None = None,
    mesh_written: Sequence[str] | None = None,
) -> list[Assumption]:
    """Every assumption of the study for the confidence card: owner statements first, then by topic.

    ``provenance``: the record of the run, so that the list says what really computed the result. ``engine``: "ccx" or
    "inhouse" where the caller knows it before a run; else it is read from the provenance or from ``solver.backend``.
    ``mesh_meta``: the record of the mesh (``Mesh.meta``) when the mesh itself is not loaded. ``modes_found``: the number of
    vibration modes a modal run came back with, so that the row on the modes says it beside the number asked for.
    ``mesh_written``: the mesh settings the owner wrote in the study, also at their defaults (``mesh_settings_not_used``).
    """
    facts = StudyFacts(study, mesh=mesh, geometry=geometry, materials=materials)
    t = StudyType(study.type)
    f = features(study, facts)
    fluid = study.environment.fluid if study.environment is not None else ""
    engine = engine_of(engine) or (engine_of(provenance.backend) if provenance is not None else engine_of(study.solver.backend))
    meta = mesh.meta if mesh is not None else (mesh_meta or {})
    drop, rows = _mesh_values(study, facts, meta, mesh_written) if mesh is not None or mesh_meta else (set(), [])
    unused: Mapping[str, str] = {}
    if engine == "ccx":
        from fea.ccx.assumptions import statements
        from fea.ccx.extras import unused_settings

        left_out, own = statements(study, provenance)
        drop, rows = drop | left_out, rows + own
        linear = bool(provenance is not None and (provenance.model_extra or {}).get("linear_model"))
        unused = unused_settings(study, linear_model=linear, event_limits=True)
    elif provenance is not None:
        replaced, own, unused = _run_facts(study, provenance)
        drop, rows = drop | replaced, rows + own
    idle = {setting.partition(" = ")[0] for setting in unused}  # a row says already that these were not used
    if provenance is not None and t in COOLING:  # the cooling solver states the Reynolds number it took itself
        idle.add("environment.critical_reynolds")
    runs_on = _engine_for(study, engine)
    older = _older_names(study, runs_on)
    for d in (*DEFAULT_ASSUMPTIONS, *GIVEN_ONLY):
        if d.key in drop or not _applies(d.types, d.when, d.unless, t, f) or _GIVEN_BY_KEY.get((runs_on, d.path)) in study.solver.extra:
            continue
        found, where = _lookup(study, d.path)
        if not found:
            continue
        obj, name = where
        v, how, by_key = getattr(obj, name), "as given", ""
        if d.path in older:  # the same setting by its older name: it was given, and where a study may give both the key is the one that acts
            key, v = older[d.path]
            by_key = f"solver.extra['{key}']"
            how = f"as given by {by_key}"
        elif v == _field_default(obj, name):
            if not d.text:
                continue
            else:
                text = d.text.format(v=_words(v, d.kind), fluid=fluid)
                if d.key == "solver_backend" and provenance is not None:
                    text = f"The solver backend was chosen automatically (the default): {'CalculiX' if engine == 'ccx' else 'the in-house solver'}."
                elif d.key == "modal_n_modes":
                    text = _modes_text(study, v, "the default", modes_found)
                elif d.key == "time_first_increment" and t in THERMAL:
                    text = _heat_steps_text(study) or text
                rows.append(Assumption(text=text, source="default", topic=d.topic))
                continue
        if d.given and d.path not in idle and by_key not in idle:
            text = _modes_text(study, v, how, modes_found) if d.key == "modal_n_modes" else d.given.format(v=_words(v, d.kind), how=how)
            rows.append(Assumption(text=text, source="owner", topic=d.topic))
    rows += _item_defaults(study, facts, f)
    rows += _thermal_conditions(study, facts, f)
    rows += _unused_inputs(study, t, f, engine)
    rows += _geometry_record(geometry)
    rows += _mesh_record(meta)
    rows += [Assumption(text=e.text, source=e.source, topic=e.topic) for e in ENGINE_ASSUMPTIONS
             if e.key not in drop and _applies(e.types, e.when, e.unless, t, f)]
    if provenance is not None and runs_on != "explicit":  # the explicit adapter states most of its own options, and then calls this
        rows += given_options(study, runs_on, rows)
    order = {name: i for i, name in enumerate(TOPICS)}
    src = {"owner": 0, "default": 1, "engine": 2}
    rows.sort(key=lambda a: (order.get(a.topic, len(TOPICS)), src[a.source]))
    return _owner(study) + rows


def group_assumptions(assumptions: list[Assumption]) -> dict[str, list[Assumption]]:
    """Assumptions by topic, in ``TOPICS`` order (owner statements keep their place in their topic)."""
    out: dict[str, list[Assumption]] = {}
    for topic in TOPICS:
        rows = [a for a in assumptions if a.topic == topic]
        if rows:
            out[topic] = rows
    for a in assumptions:
        if a.topic not in TOPICS:
            out.setdefault(a.topic, []).append(a)
    return out

