"""Run a ``nonlinear_static`` or ``quasi_static`` study on the in-house Newton driver, from the study contract to a ``ResultSet``.

``supported(study)`` says whether this path can run a study and, when it cannot, why in plain words; it
refuses rather than approximates. ``run_nonlinear_study`` maps the contract onto ``solve_nonlinear``:

* loads: forces, gravity and (small deformation) pressures and moments are dead loads from
  ``fea.fem.loads.assemble_loads``; with ``large_deformation`` a pressure follows the deformed surface
  (``fea.nonlinear.follower``) and a moment keeps its size and direction in space while its faces turn
  (``fea.nonlinear.moment``), and the load stiffness of both joins the tangent; ``TemperatureChange``,
  ``LinearTemperature`` and ``TemperatureFromResult`` are thermal strains inside the element kernels. Every load and every prescribed displacement
  grows together with the load factor, from 0 to 1, unless the study is an event;
* events: in a ``quasi_static`` study, and in a ``nonlinear_static`` study in which a load or support names an amplitude, every load and
  support follows its own history over ``transient.duration`` seconds (``fea.nonlinear.timeline``, which has the rules and the
  refusals). The run is static, without inertia. The driver's load factor is then the fraction of the event;
* supports: ``fea.fem.constraints.build_constraints`` (fixed, prescribed, frictionless on any plane, edges);
* contacts: a bonded contact between faces that share their nodes needs nothing. One between separate meshes is refused,
  unless the study gives ``solver.extra["nl_tie_method"]`` ("mortar" or "collocation"): then the faces are tied
  (``fea.fem.ties.build_tied_constraints``, with ``nl_tie_dependent`` and ``nl_tie_position_tolerance``) and the driver
  solves on fewer unknowns (``fea.nonlinear.reduction``). Whether a tie can be built is asked of the tie builder alone
  (``fea.fem.ties.unsupported``); what it refuses keeps its own code when it is all that stands in the way. A gap that
  varies over the joint is refused where the bodies can turn far (``tie_shift_large_rotation``). The summary then holds
  ``ties`` (one entry per tie, measured by the tie builder) and ``tie`` (the unknowns and the tangent of the driver);
* contact that opens or slides, without friction or with it: refused, unless the study gives ``solver.extra["nl_contact_method"] = "stiffness"``.
  Then every such contact is solved here (``fea.nonlinear.contact``): the sides press on each other through a stiff layer, part, and slide a
  small part of an element. ``plan_contacts`` alone judges them, for ``supported`` and for the run, and a refusal keeps its code when the
  contacts are all that stands in the way. With a mesh the rigid motions are counted too: one that is free even with every contact
  closed is refused (``contact_free_motion``), one that contact alone holds is a note. The supports are then built without the contacts.
  The steps have the node fields ``contact_pressure`` and ``contact_opening``, ``meta["contacts"]`` and the summary (``contact``, for an
  event ``contact_history``) what the two sides do to each other, and the checks ``contact_force_balance`` and ``contact_slip`` grade it;
* friction: a ``frictional`` contact holds by a stick stiffness up to its coefficient times the pressure and slides at that limit. The answer
  depends on the order of the loads. The steps then have ``contact_shear`` (Pa, on the following side) and ``contact_slip`` (m) too, the rows
  the friction force and the areas that stick and slide, and ``meta["sliding_share"]`` and the summary the share of the friction limit in
  use where friction alone holds a body. ``contact_stick_stiffness`` warns when the stick stiffness shapes the answer and
  ``contact_near_sliding`` when little friction is left. A run whose loads need more friction than there is stops with ``contact_slides``;
* increments, tolerances and method: ``NonlinearOptions`` (the increments, ``large_deformation``, ``plasticity``,
  ``residual_tolerance``, ``correction_tolerance``, ``max_iterations``, ``arc_length``, ``pressure``,
  ``load_stiffness``). The last six may also come as ``solver.extra["nl_<name>"]`` (older studies), not both ways;
* integration: the preset of ``SolverOptions.integration`` through ``fea.fem.shape.integration_rule``. The
  kernel has the 4, 14, 15 and 24 point rules and integrates the material and the geometric stiffness with
  one rule. A preset that asks for anything else is refused; 14 and 24 points are reached with
  ``nl_rule_points``. Under "calculix" pressure (follower too) and gravity take CalculiX's load rules, as in the linear runner;
* linear solve: one ``SessionSolve`` for the run (cuDSS in float64 on an allowed GPU, else the CPU chain),
  following ``SolverOptions.device``, ``linear_solver`` and ``threads``;
* elements: on the GPU for larger meshes when one is allowed and ``SolverOptions.device`` is not "cpu", else on the CPU;
  ``nl_element_device`` ("auto", "gpu", "cpu") decides it by hand;
* further controls: ``study.solver.extra["nl_<name>"]``, see ``fea.nonlinear.extras.EXTRA_OPTIONS``. An unknown ``nl_`` key is an error.

The result holds one step per converged increment. The increment history is in ``summary["increment_history"]``
(one dict per attempt, valid input for ``fea.studies.gates.nonlinear_gates``), every step's ``meta`` holds its own
numbers, and the graded gates (``nonlinear_converged``, ``nonlinear_cutbacks``, ``nonlinear_iteration_limit``,
``equilibrium``, ``rigid_body_restraint``) are in ``checks``, where ``fea.studies.evidence.card_for_result``
takes them from.

The steps of an event are states at a time, as CalculiX's are: kind ``time``, the value in seconds, and ``meta`` with ``time``,
``event_fraction`` and ``load_factors`` (the factor of every load and support by its path). The summary has ``times``, ``duration`` and
``load_histories``, and ``reached`` and ``target`` in seconds; ``load_factor`` and the increment history stay fractions of the event. The
headline values are those of the last step, and ``peak_displacement`` and ``peak_von_mises_ip`` the largest of all kept steps, each with
its time (``..._time``): a part is seldom at its worst at the end of an unloading.

Arc-length continuation (``nonlinear.arc_length: true``, see ``fea.nonlinear.arclength``) follows the equilibrium path
through a limit load: snap-through, buckling, plastic collapse. The load factor is then an unknown; the summary
holds ``load_factor_history`` (every increment, limit and bifurcation points marked), ``critical_points``,
``limit_load_factor`` and ``path_end`` ("full_load", or "increments" / "displacement" for a trace that the
options ``nl_arc_increments`` or ``nl_arc_stop_displacement`` end, whose last state is then not the full load
and whose ``nonlinear_converged`` gate says so with a warning). ``bifurcations_not_checked`` lists the increments
at which no bifurcation could be looked for, because the linear solver gave no count of negative pivots (a moment
load with large deformation, for one); a note of the run then says so and why. The last increment is checked too.

A run that stops before the full load (a limit load, most often) raises the driver's ``ConvergenceError``;
its hint offers the arc-length option when the run was load controlled.
Nothing converged is lost: ``error.partial`` is the ``ResultSet`` of the converged increments
(``summary["completed"]`` is false), ``error.details["last_load_factor"]`` the last converged load factor, and
``error.nonlinear_result`` the driver's own ``NonlinearResult`` with the state to restart from. The error of an event has
``details["time_reached"]`` in seconds and ``details["event_fraction"]`` instead of ``last_load_factor``, and its message names the time.

A stopped run can be continued (``fea.nonlinear.restart``). The last step of ``error.partial`` is the state the run
stopped in, with the plastic strain tensor at the integration points for a plastic model and the elastic slip of a contact with friction, and
``summary["restart"]`` says where on the load path it is and which inputs it belongs to. Once that result is stored,
a run of the same study on the same mesh goes on from it with ``solver.extra["nl_restart_from"]``, the folder of the
stored result: another mesh, other loads, supports, contacts, materials, model or integration rule are refused by
name (for an event also another study type, duration or load history), increments, tolerances and solver settings may
change. Its first increment is ``nonlinear.initial_increment`` (for an event ``transient.initial_increment`` when it is given), or
the size the stopped run would have tried next when that is smaller (a note then says so). The result of the continuation holds the increments
after that state; a note and ``summary["continued_from"]`` give the load factor it went on from. A run under
arc-length control cannot be continued. No other solver can go on from such a state, so a study with this option that
this path cannot run is an error of ``supported`` as well as of the run: backend 'auto' stops there and does not start
the study again from no load on CalculiX.

When the GPU solver replaced pivots while it factorised a tangent (``linear_solves["gpu_perturbed_pivots"]``), a note
says for how many tangents; a run in which it never did says nothing. It is no check, so it does not change how the
result is graded.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import platform
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from fea.core.errors import ConvergenceError, FeaError, InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Check, Provenance, ResultSet, ResultStep, von_mises
from fea.core.study import (
    NONLINEAR_CONTROLS,
    TEMPERATURE_FIELD_LOADS,
    Displacement,
    EdgeDisplacement,
    Fixed,
    ForceLoad,
    Frictionless,
    Gravity,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    StudySpec,
    StudyType,
    TemperatureChange,
    added_inputs,
    is_resolved,
)
from fea.fem.shape import integration_rule, tet10_shape, tet_rule
from fea.nonlinear.driver import (
    ARC_BRANCHES,
    NewtonControls,
    NonlinearResult,
    NonlinearState,
    resumed_increment,
    solve_nonlinear,
)
from fea.nonlinear.extras import (
    CONTACT_METHOD,
    CONTACT_OPTION,
    CONTACT_PREFIX,
    EXTRA_OPTIONS,
    RESTART_OPTION,
    TIE_OPTION,
    TIE_PREFIX,
)
from fea.nonlinear.follower import LOAD_STIFFNESS, LOAD_STIFFNESS_MODES, FollowerPressure
from fea.nonlinear.gpu_element import ELEMENT_DEVICES
from fea.nonlinear.linsolve import GPU_PRECISIONS, REFUSED_BACKENDS, SESSION_BACKENDS, SessionSolve
from fea.nonlinear.models import AUTO, FINITE_MODELS, MODELS, PLASTIC_MODELS, has_yield_data, resolve_model
from fea.nonlinear.moment import FaceMoment
from fea.nonlinear.restart import BAD_FOLDER, WITH_ARC_LENGTH, input_marks, keep_state, read_state, tie_marks
from fea.nonlinear.timeline import EventLoads, Timeline, is_event, with_ramps
from fea.nonlinear.timeline import problems as event_problems
from fea.results.yield_limit import limit_text, perfectly_plastic_text, small_strain_check, summary_entries

log = logging.getLogger(__name__)

#: Prefix of the keys in ``study.solver.extra`` that this adapter reads.
OPTION_PREFIX = "nl_"
#: Integration-point counts the element kernel has.
KERNEL_RULE_POINTS = (4, 14, 15, 24)
#: ``nl_pressure``: what a pressure does when the part deforms.
PRESSURE_FOLLOWER = "follower"
PRESSURE_DEAD = "dead"
PRESSURE_MODES = (PRESSURE_FOLLOWER, PRESSURE_DEAD)
#: Share of the progress bar before the first increment and after the last one.
PROGRESS_SETUP = 0.03
PROGRESS_SOLVE_END = 0.97
#: Check names shared with the linear in-house path.
CHECK_EQUILIBRIUM = "equilibrium"
#: Loads and reactions below a share of the force that the run converged against are round-off (a part that a change of temperature leaves
#: free: that force is then the floor below which the driver counts a force as zero). The share follows the residual that the run reached,
#: ``ROUND_OFF_RESIDUALS`` times it, so that the gate can still tell a wrong reaction from what the iteration left over; between these two.
ROUND_OFF_FORCE = (1.0e-9, 1.0e-4)
ROUND_OFF_RESIDUALS = 1.0e4
#: An imbalance below this many times the force that the iteration left over is what it left over, and no error of loads or reactions.
LEFT_OVER = 3.0
CHECK_RESTRAINT = "rigid_body_restraint"
#: ``NewtonControls`` fields without a default value that take a whole number (the others take a positive number).
_WHOLE_NUMBER_FIELDS = frozenset({"arc_increments"})
#: Name of the gate that says whether the run reached the requested load (``fea.studies.gates.NL_CONVERGED``).
GATE_CONVERGED = "nonlinear_converged"
#: Code with which the tie builder refuses a gap that varies over a joint of bodies that turn (``fea.fem.ties``).
TIE_LARGE_ROTATION = "tie_shift_large_rotation"
#: Checks of a run with contact: the forces on the two sides against each other, the slide, the scatter of the pressure.
CHECK_CONTACT_FORCE = "contact_force_balance"
CHECK_CONTACT_SLIP = "contact_slip"
CHECK_CONTACT_ROUGHNESS = "contact_roughness"
#: The forces on the two sides of a contact cancel by construction: what is left is round-off.
CONTACT_FORCE_TOL = 1.0e-9
#: Scatter of the point pressures about the nodal ones, over the mean pressure: above it the mesh is too coarse for the shape of the
#: faces (measured: 0.03 on rings with a fair mesh, 0.04 to 0.08 on a ball on a flat, 6 on curved faces meshed with straight edges).
CONTACT_ROUGHNESS_WARN = 0.25
#: The nodal pressures that are shown leave out more than this share of the contact force, or add as much: said in a note.
PRESSURE_FORCE_SAID = 0.05
#: An overlap that a contact starts with counts as a load of time zero above this share of an element edge.
START_OVERLAP_SAID = 1.0e-6
#: Checks of a run with friction: how soft a sticking joint is beside the parts, and how much of the friction is used.
CHECK_STICK = "contact_stick_stiffness"
CHECK_NEAR_SLIDING = "contact_near_sliding"
#: The shear modulus over the stick stiffness times the edge length of the contact mesh: a sticking joint gives in shear as much as this
#: share of an edge of the softer part. The default stick stiffness gives 0.038 for steel.
STICK_GIVE_WARN = 0.1
#: Above this share of the friction limit the movement depends on the size of the increments by several per cent.
NEAR_SLIDING_WARN = 0.95
#: Below this share the loads use nothing of the friction: what is left is round-off.
SHARE_NOTHING = 1.0e-6
#: The moment that friction across a starting gap leaves over with small deformation is said above this share of force times size.
GAP_MOMENT_SAID = 1.0e-6
#: A joint counts as curved when the normals of its other side differ by more than this from the mean one.
CURVED = 1.0e-6
#: The stick stiffness that CalculiX takes by itself, over its contact stiffness (``ccx_contact_stick_slope_ratio``).
CCX_STICK_RATIO = 0.01
#: Units of the numbers in ``summary["contact"]`` and ``summary["contact_history"]``.
CONTACT_UNITS = {"time": "s", "pair_force": "N", "force": "N", "force_b": "N", "peak_force": "N", "max_pressure": "Pa", "max_point_pressure": "Pa",
                 "max_overlap": "m", "min_gap": "m", "closed_area": "m^2", "max_slip": "m", "slip_over_edge": "1", "stiffness": "Pa/m", "edge": "m", "reach": "m", "roughness": "1",
                 "pressure_force_share": "1"}
#: What a run with friction adds to them, with the units of the two fields of its steps.
FRICTION_UNITS = {"friction": "1", "stick_stiffness": "Pa/m", "friction_force": "N", "friction_force_b": "N", "max_shear": "Pa", "sticking_area": "m^2",
                  "sliding_area": "m^2", "friction_used": "1", "max_elastic_slip": "m", "sliding_share": "1", "max_sliding_share": "1",
                  "max_sliding_share_beside_open": "1",
                  "contact_shear": "Pa", "contact_slip": "m"}
#: The study types this path runs.
STUDY_TYPES = (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC)
#: Start of the contact keys that only a contact with friction reads.
STICK_PREFIX = CONTACT_PREFIX + "stick_"
#: Code of a wrong or idle contact option (``fea.nonlinear.contact.OPTION``).
CONTACT_OPTION_CODE = "contact_option"
#: What a refusal of the contacts, by its code, says already: an input of ``added_inputs``, or the type of the study.
CONTACT_SAYS = {"contact_general": "general_contact", "contact_rigid_wall": "rigid_walls", "contact_linear_study": "type"}
_SUPPORT_KINDS = (Fixed, Displacement, Frictionless, EdgeDisplacement)
_LOAD_KINDS = (ForceLoad, PressureLoad, MomentLoad, Gravity, TemperatureChange, *TEMPERATURE_FIELD_LOADS)
#: Inputs of ``fea.core.study.added_inputs`` that this path uses. Any other one is refused by name, never left out.
HANDLED = frozenset({"loads.moment", "loads.temperature_linear", "loads.temperature_result", "supports.edge_displacement",
                     *(f"nonlinear.{name}" for name in NONLINEAR_CONTROLS)})

ProgressFn = Callable[[float, str], None]


# --------------------------------------------------------------------------------------- options
@dataclasses.dataclass
class Plan:
    """How a study will be run: the Newton controls, the model and the load options, with what was noted."""

    controls: NewtonControls
    model: str = AUTO  # as asked for; ``resolve_model`` turns "auto" into a name once the materials are known
    pressure: str = PRESSURE_DEAD  # what a pressure load does: "follower" or "dead"
    load_stiffness: str = LOAD_STIFFNESS
    rule_points: int = 4
    restart_from: str | None = None  # folder of the stored result of a stopped run to go on from (``nl_restart_from``)
    continues: bool = False  # the study has ``nl_restart_from``, whatever its value: no other solver may take it over
    restart_error: FeaError | None = None  # what is wrong with that request itself; its message is in ``problems`` too
    ties: bool = False  # the study gives ``nl_tie_method``: bonded contacts between separate meshes are tied here
    tie_error: FeaError | None = None  # why they cannot be tied, or not under arc-length control (``_contact_problems``)
    contacts: bool = False  # the study gives ``nl_contact_method``: its contacts that open or slide are solved here
    contact_options: dict[str, Any] = dataclasses.field(default_factory=dict)  # fields of ``fea.nonlinear.contact.ContactOptions``
    contact_error: FeaError | None = None  # the first thing that stops them, options included
    contact_problems: int = 0  # how many of the problems are about them
    contact_set: Any = dataclasses.field(default=None, repr=False, compare=False)  # ``ContactSet`` of the mesh the study was judged with
    contact_motions: Any = dataclasses.field(default=None, repr=False, compare=False)  # its ``FreeMotions``
    event_error: FeaError | None = None  # the first thing wrong with the time axis of an event (``fea.nonlinear.timeline``)
    notes: list[str] = dataclasses.field(default_factory=list)
    problems: list[str] = dataclasses.field(default_factory=list)  # why the study cannot run; empty when it can
    typed: set[str] = dataclasses.field(default_factory=set)  # controls that came as fields of ``NonlinearOptions``

    def called(self, name: str) -> str:
        """A control as the study gave it: the field of ``NonlinearOptions``, or the older key."""
        return f"nonlinear.{name}" if name in self.typed else OPTION_PREFIX + name

    def stop_contact(self, error: FeaError) -> None:
        """Count a problem of the contacts and keep the error of the first."""
        self.contact_problems += 1
        if self.contact_error is None:
            self.contact_error = error


def option_names() -> list[str]:
    """Every key this adapter reads from ``study.solver.extra``."""
    return sorted(EXTRA_OPTIONS)


def _control_value(name: str, value: Any, default: Any) -> tuple[Any, str]:
    """A value for a ``NewtonControls`` field, checked against the type of its default; (value, problem)."""
    key = OPTION_PREFIX + name
    if isinstance(default, bool):
        return (value, "") if isinstance(value, bool) else (None, f"{key} must be true or false, got {value!r}")
    if name == "arc_branch":
        return (value, "") if value in ARC_BRANCHES else (None, f"{key} must be one of {', '.join(ARC_BRANCHES)}, got {value!r}")
    if name == "element_device":
        return (value, "") if value in ELEMENT_DEVICES else (None, f"{key} must be one of {', '.join(ELEMENT_DEVICES)}, got {value!r}")
    if isinstance(default, tuple):
        try:
            points = tuple(float(v) for v in value)
        except (TypeError, ValueError):
            return None, f"{key} must be a list of load factors, got {value!r}"
        if not all(math.isfinite(v) and 0.0 < v <= 1.0 for v in points):
            return None, f"{key} must hold load factors above 0 and up to 1, got {value!r}"
        return points, ""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None, f"{key} must be a number, got {value!r}"
    if isinstance(default, int) or name in _WHOLE_NUMBER_FIELDS:
        if int(value) != value or value < 1:
            return None, f"{key} must be a whole number of at least 1, got {value!r}"
        return int(value), ""
    if value <= 0.0:
        return None, f"{key} must be positive, got {value!r}"
    return float(value), ""


def _read_contact_options(plan: Plan, given: Mapping[str, Any]) -> None:
    """The ``nl_contact_`` keys of a study: each is checked by ``ContactOptions``, and one that would be left unread is a problem."""
    plan.contacts = CONTACT_OPTION in given

    def wrong(message: str, hint: str) -> None:
        plan.stop_contact(InputError(message, code=CONTACT_OPTION_CODE, hint=hint))
        plan.problems.append(message)

    others = {key: value for key, value in given.items() if key != CONTACT_OPTION}
    if not plan.contacts:  # a key at its default says nothing
        idle = sorted(key for key, value in others.items() if value != EXTRA_OPTIONS[key][0])
        if idle:
            kind = "frictional" if all(key.startswith(STICK_PREFIX) for key in idle) else "frictionless"
            wrong(f"{', '.join(idle)} {'applies' if len(idle) == 1 else 'apply'} only with {CONTACT_OPTION}: set {CONTACT_OPTION} to '{CONTACT_METHOD}' "
                  f"to solve {kind} contacts in this solver", f"set {CONTACT_OPTION}, or take the other contact keys out of solver.extra")
        return
    if given[CONTACT_OPTION] != CONTACT_METHOD:
        wrong(f"{CONTACT_OPTION} must be '{CONTACT_METHOD}', got {given[CONTACT_OPTION]!r}",
              f"set {CONTACT_OPTION} to '{CONTACT_METHOD}', or leave it out to run the study on CalculiX")
    from fea.nonlinear.contact import ContactOptions  # loaded only for a study that asks for contact

    for key, value in others.items():
        name = key[len(CONTACT_PREFIX):]
        try:
            ContactOptions.of({name: value})
        except InputError as exc:
            wrong(f"solver.extra['{key}']: {exc.message}", exc.hint)
        else:
            plan.contact_options[name] = value
    if others.get("nl_contact_stiffness") is not None and others.get("nl_contact_stiffness_factor", 10.0) != EXTRA_OPTIONS["nl_contact_stiffness_factor"][0]:
        wrong("nl_contact_stiffness and nl_contact_stiffness_factor both set the contact stiffness, and the first would win",
              "give one of the two")
    stick, ratio = "nl_contact_stick_stiffness", "nl_contact_stick_ratio"
    if others.get(stick) is not None and others.get(ratio, EXTRA_OPTIONS[ratio][0]) != EXTRA_OPTIONS[ratio][0]:
        wrong(f"{stick} and {ratio} both set the stick stiffness, and the first would win", "give one of the two")


def plan_study(study: StudySpec, controls: NewtonControls | None = None) -> Plan:
    """Read the integration preset, the controls and the ``nl_`` options of a study; ``Plan.problems`` lists what is wrong.

    ``controls`` is the starting point (the driver defaults when ``None``); the study's ``NonlinearOptions`` and its
    ``nl_`` keys override it. A control given both ways is a problem: the two could disagree.
    The integration-point count is ``nl_rule_points`` when given, else ``controls.rule_points`` when the caller
    set it away from the default, else the study's integration preset.
    """
    base = controls if controls is not None else NewtonControls()
    plan = Plan(controls=base)
    large = bool(study.nonlinear.large_deformation)
    plan.pressure = PRESSURE_FOLLOWER if large else PRESSURE_DEAD

    preset = study.solver.integration
    try:
        rule = integration_rule(preset)
    except InputError as exc:
        plan.problems.append(exc.message)
        rule = {}
    points = int(rule.get("stiffness", 4))
    if rule and points not in KERNEL_RULE_POINTS:
        plan.problems.append(
            f"the integration preset '{preset}' asks for {points} points per element and the nonlinear kernel has "
            f"{', '.join(map(str, KERNEL_RULE_POINTS))}")
    if rule and int(rule.get("geometric", points)) != points:
        plan.problems.append(
            f"the integration preset '{preset}' integrates the geometric stiffness with {rule['geometric']} points and "
            f"the material stiffness with {points}; the nonlinear kernel uses one rule for both")
    default_points = NewtonControls().rule_points
    if base.rule_points != default_points and base.rule_points != points:
        plan.notes.append(f"{base.rule_points} integration points per element were set by the caller's controls; the "
                          f"study's preset '{preset}' would use {points}")
        points = int(base.rule_points)

    known = set(option_names())
    changes: dict[str, Any] = {}
    tie_given: dict[str, Any] = {}
    contact_given: dict[str, Any] = {}
    options = dict(study.solver.extra)
    for name in NONLINEAR_CONTROLS:  # the typed fields go through the same checks as the older keys
        value = getattr(study.nonlinear, name)
        if value == NonlinearOptions.model_fields[name].default:
            continue
        if OPTION_PREFIX + name in options:
            plan.problems.append(f"nonlinear.{name} is also given as solver.extra['{OPTION_PREFIX}{name}']: give it once, as nonlinear.{name}")
        options[OPTION_PREFIX + name] = value
        plan.typed.add(name)
    unread = sorted(str(key) for key in options if not str(key).startswith(OPTION_PREFIX))
    if unread:
        plan.notes.append(f"solver.extra: {', '.join(unread)} was not used: the in-house nonlinear solver reads the "
                          f"{OPTION_PREFIX} options only")
    for key, value in options.items():
        if not str(key).startswith(OPTION_PREFIX):
            continue  # another engine's option, named in the notes
        if key not in known:
            plan.problems.append(f"unknown option '{key}' in solver.extra (known: {', '.join(sorted(known))})")
            continue
        if str(key).startswith(TIE_PREFIX):
            tie_given[str(key)] = value  # the tie builder reads and checks these, once the study asks for a tie (below)
            continue
        if str(key).startswith(CONTACT_PREFIX):
            contact_given[str(key)] = value
            continue
        name = str(key)[len(OPTION_PREFIX):]
        key = plan.called(name)
        if name == "model":
            if value != AUTO and value not in MODELS:
                plan.problems.append(f"{key} must be one of {', '.join((AUTO, *MODELS))}, got {value!r}")
            else:
                plan.model = str(value)
        elif name == "pressure":
            if value not in PRESSURE_MODES:
                plan.problems.append(f"{key} must be '{PRESSURE_FOLLOWER}' or '{PRESSURE_DEAD}', got {value!r}")
            elif value == PRESSURE_FOLLOWER and not large:
                plan.problems.append(f"{key} = '{PRESSURE_FOLLOWER}' needs large_deformation: with small deformation a "
                                     "pressure acts on the undeformed surface")
            else:
                plan.pressure = str(value)
        elif name == "load_stiffness":
            if value not in LOAD_STIFFNESS_MODES:
                plan.problems.append(f"{key} must be one of {', '.join(LOAD_STIFFNESS_MODES)}, got {value!r}")
            else:
                plan.load_stiffness = str(value)
        elif name == "restart_from":
            plan.continues = True
            if not isinstance(value, str) or not value.strip():
                plan.restart_error = InputError(
                    f"{key} must be the folder of the stored result of a stopped run, as text, got {value!r}", code=BAD_FOLDER,
                    hint=f"give {key} the absolute path of that folder, <workspace>/results/<result id>, or take it out of "
                         "solver.extra to run the study from the start")
            else:
                plan.restart_from = value.strip()
        else:
            checked, problem = _control_value(name, value, getattr(NewtonControls(), name))
            if problem:
                plan.problems.append(problem)
            else:
                changes[name] = checked
    if "rule_points" in changes:
        if changes["rule_points"] not in KERNEL_RULE_POINTS:
            plan.problems.append(f"{OPTION_PREFIX}rule_points must be one of {', '.join(map(str, KERNEL_RULE_POINTS))}, "
                                 f"got {changes['rule_points']}")
        elif changes["rule_points"] != points:
            plan.notes.append(f"{changes['rule_points']} integration points per element were set with "
                              f"{OPTION_PREFIX}rule_points; the study's preset '{preset}' would use {points}")
            points = int(changes["rule_points"])
    plan.rule_points = points if points in KERNEL_RULE_POINTS else default_points
    changes["rule_points"] = plan.rule_points
    if base.threads is None and study.solver.threads:
        changes["threads"] = int(study.solver.threads)
    if study.solver.device == "cpu" and changes.get("element_device", base.element_device) == "auto":
        changes["element_device"] = "cpu"
    plan.controls = dataclasses.replace(base, **changes)
    if plan.controls.arc_length and plan.controls.load_points:
        plan.problems.append(f"{plan.called('arc_length')} cannot be combined with {OPTION_PREFIX}load_points: the "
                             "arc-length method finds the load factor itself")
    if plan.restart_from is not None and plan.controls.arc_length:
        plan.restart_error = NotSupportedError(
            f"{RESTART_OPTION} cannot be combined with {plan.called('arc_length')}: a stopped run is continued under "
            "load control, and the arc-length method starts its path at no load", code=WITH_ARC_LENGTH,
            hint=f"go on under load control (nonlinear.arc_length false), or take {RESTART_OPTION} out of solver.extra and "
                 "follow the whole path by arc length from the start")
    if plan.restart_error is not None:
        plan.problems.append(plan.restart_error.message)
    if not plan.controls.arc_length:
        given = sorted(OPTION_PREFIX + name for name in changes if name.startswith("arc_"))
        if given:
            plan.problems.append(f"{', '.join(given)} only apply to arc-length continuation: set nonlinear.arc_length to true")
    plan.ties = TIE_OPTION in tie_given
    if not plan.ties:  # a tie key at its default says nothing; any other value would be left unread
        idle = sorted(key for key, value in tie_given.items() if value != EXTRA_OPTIONS[key][0])
        if idle:
            plan.problems.append(f"{', '.join(idle)} {'applies' if len(idle) == 1 else 'apply'} only with {TIE_OPTION}: set "
                                 f"{TIE_OPTION} to 'mortar' or 'collocation' to tie bonded contacts between separate meshes in this solver")

    _read_contact_options(plan, contact_given)

    has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
    if plan.model in MODELS and has_pressure and plan.pressure == PRESSURE_FOLLOWER and plan.model not in FINITE_MODELS:
        plan.problems.append(f"{OPTION_PREFIX}model = '{plan.model}' is a small-deformation model and cannot carry a "
                             "follower pressure")
    if has_pressure and large and plan.pressure == PRESSURE_DEAD:
        plan.notes.append(f"pressure loads keep their original direction and area (dead loads) although large "
                          f"deformation is on: the owner set {plan.called('pressure')} = '{PRESSURE_DEAD}'")
    return plan


# --------------------------------------------------------------------------------------- what can run
def _large(study: StudySpec, plan: Plan) -> bool:
    """Whether the model of the run is one of large deformation (the rule of ``resolve_model``, which needs the materials)."""
    return bool(study.nonlinear.large_deformation) if plan.model == AUTO else plan.model in FINITE_MODELS


def _held_without_contact(mesh: Mesh, study: StudySpec, plan: Plan, seconds: float | None = None) -> Any:
    """The map of the supports, and of the ties when the study asks for them, with nothing of the contacts that can open or slide: a body
    that only such a contact holds counts as loose in it. ``seconds`` is the time of an event at which its supports are taken."""
    if plan.ties:
        from fea.fem.ties import build_tied_constraints

        return build_tied_constraints(mesh, _tie_study(study, plan)[0], time=seconds, require_restraint=False, sliding_elsewhere=True)
    from fea.fem.constraints import build_constraints

    if seconds is not None:
        study, _ = with_ramps(study)
    bonded = [contact for contact in study.contacts if contact.kind == "bonded"]
    return build_constraints(mesh, study.model_copy(update={"contacts": bonded}), time=seconds, require_restraint=False)


def _sliding_problems(study: StudySpec, mesh: Mesh | None, materials: Mapping[int, Material] | None, plan: Plan) -> tuple[list[str], set[str]]:
    """What stops the contacts that can open or slide in a study that asks for them here, and the codes of it.

    ``fea.nonlinear.contact.plan_contacts`` judges them. When it has nothing against them, the mesh is there and the faces are ids, the
    set is made and the rigid motions are counted; both are kept in ``plan`` for the run. Without materials a stand-in is taken,
    which the answer does not depend on.
    """
    if not plan.contacts:
        return [], set()
    from fea.nonlinear.contact import ARC_LENGTH, ContactSet, arc_length_refusal, plan_contacts

    table = None
    if mesh is not None:
        stand_in = Material(name="stand-in", youngs_modulus=1.0e11, poisson_ratio=0.3, density=1.0e3)
        table = {int(body): (materials or {}).get(int(body), stand_in) for body in mesh.body_ids()}  # a missing one is said elsewhere
    plans = plan_contacts(mesh if plan.contact_error is None else None, study, table, finite=_large(study, plan),
                          options=plan.contact_options if plan.contact_error is None else None, friction=True)  # the state of the friction is stored (``keep_state``)
    errors = [item.problem.error() for item in plans if item.problem is not None]
    if plan.controls.arc_length and any(item.index >= 0 for item in plans) and not any(error.code == ARC_LENGTH for error in errors):
        errors.append(arc_length_refusal())  # the caller's controls ask for it, not the study
    if not errors and plans and mesh is not None and all(item.points is not None for item in plans):
        plan.contact_set = ContactSet(mesh, plans)
        try:
            held = _held_without_contact(mesh, study, plan)
        except FeaError:
            held = None  # the supports or the ties are wrong by themselves; that is said in its own place
        if held is not None:
            plan.contact_motions = plan.contact_set.free_motions(held)
            if plan.contact_motions.problem is not None:
                errors.append(plan.contact_motions.problem.error())
    out, seen = [], set()
    for error in errors:
        text = f"{error.message} ({error.hint})"
        same = (error.code, tuple(error.details["contacts"])) if "contacts" in error.details else text  # two contacts with one face say it twice
        if same not in seen:
            seen.add(same)
            out.append(text)
            plan.stop_contact(error)
    return out, {error.code for error in errors}


def _contact_problems(study: StudySpec, mesh: Mesh | None, plan: Plan | None = None) -> list[str]:
    """Contacts the solver cannot honour. A bonded contact between faces that share their nodes needs nothing.

    A bonded contact between separate meshes is refused, unless the plan says that the study asks for ties
    (``nl_tie_method``). Then the tie builder is asked whether it can tie the contacts
    (``fea.fem.ties.unsupported``, the rule that ``build_tied_constraints`` follows too): its answer is one problem,
    with its hint, and the error it stands for is kept in ``plan.tie_error``. Without the mesh, or with a selector
    that is not resolved to ids, the tie builder judges the options alone, and the contacts when the study runs.
    Ties that can be built are then judged for arc-length control (``_moved_master``), which takes the mesh too.
    """
    tying = plan is not None and plan.ties and StudyType(study.type) in STUDY_TYPES
    out = []
    for index, contact in enumerate(study.contacts):
        if contact.kind != "bonded":
            if plan is None or not plan.contacts:  # else ``_sliding_problems`` judges it
                out.append(f"contact {index} is {contact.kind}: the in-house nonlinear solver has no contact")
            continue
        if tying or mesh is None or getattr(contact.faces_a, "by", "") != "id" or getattr(contact.faces_b, "by", "") != "id":
            continue  # judged again with the mesh when the study runs
        a = mesh.face_nodes(list(contact.faces_a.ids))
        b = mesh.face_nodes(list(contact.faces_b.ids))
        common, smaller = int(np.intersect1d(a, b).size), int(min(a.size, b.size))
        if common < smaller:
            out.append(f"bonded contact {index} joins faces that do not share their nodes ({common} of {smaller} are "
                       "common): the in-house nonlinear solver has no tie between separate meshes")
    if not tying:
        return out
    from fea.fem import ties as tie_builder  # loaded only for a study that asks for a tie

    # a contact that is not bonded was refused above, in the words of this path; the tie options are judged all the same
    asked, named = _tie_study(study.model_copy(update={"contacts": []}) if out else study, plan)
    problem = tie_builder.unsupported(asked, mesh if is_resolved(asked) else None, sliding_elsewhere=plan.contacts)
    if problem is not None:
        if named and problem.code == TIE_LARGE_ROTATION:  # the builder's hint names the field that is off already
            problem = dataclasses.replace(problem, hint=(
                f"make the two faces parallel in the CAD model, or use a small-deformation model ({OPTION_PREFIX}model 'linear_elastic' or "
                f"'j2_small') if the rotations are small: {OPTION_PREFIX}model '{plan.model}' follows large rotations also with "
                "nonlinear.large_deformation false"))
        plan.tie_error = problem.error()
        out.append(f"{problem.reason} ({problem.hint})")
    elif not out and plan.contact_error is None and plan.controls.arc_length and mesh is not None and is_resolved(asked):
        refusal = _moved_master(asked, mesh)
        if refusal is not None:
            plan.tie_error = refusal
            out.append(f"{refusal.message} ({refusal.hint})")
    return out


def _moved_master(asked: StudySpec, mesh: Mesh) -> FeaError | None:
    """The refusal of ``fea.nonlinear.arclength`` for a tie whose following nodes a prescribed displacement moves, or None.

    ``asked`` is the study as the tie builder reads it (``_tie_study``), which can tie it. The answer comes from the
    reduction that the run itself would make, so the two cannot differ.
    """
    if all(isinstance(support, (Fixed, Frictionless)) for support in asked.supports):
        return None  # these hold at zero displacement: nothing moves with the load factor by itself
    from fea.fem.ties import build_tied_constraints
    from fea.nonlinear.arclength import moved_master_refusal
    from fea.nonlinear.frame import supports_from_constraints
    from fea.nonlinear.reduction import TieReduction

    try:
        supports = supports_from_constraints(build_tied_constraints(mesh, asked, require_restraint=False), mesh.n_dof)
    except FeaError:
        return None  # the supports are wrong by themselves; the run, which builds them again, says so
    if supports.tied is None or not TieReduction.from_supports(supports).moved_masters:
        return None
    return moved_master_refusal()


def _tie_study(study: StudySpec, plan: Plan) -> tuple[StudySpec, bool]:
    """The study as the tie builder is to read it, and whether large rotations were switched on in it for that.

    The tie builder takes large rotations from ``nonlinear.large_deformation``. A finite-deformation model named in
    ``nl_model`` follows them with that field off as well, and only this adapter knows the model of the run. The
    builder then reads the field as on, so its one rule about a gap that varies over a joint judges such a run too.
    A tie key that is not an option is left out: ``plan_study`` has named it as an unknown option already.
    An event is handed over as a ``nonlinear_static`` study, the one nonlinear type the tie builder knows, with a history for every support.
    """
    if is_event(study):
        if study.transient is not None and float(study.transient.duration) > 0.0:
            study, _ = with_ramps(study)
        study = study.model_copy(update={"type": StudyType.NONLINEAR_STATIC})
    extra = {key: value for key, value in study.solver.extra.items() if not str(key).startswith(TIE_PREFIX) or key in EXTRA_OPTIONS}
    if len(extra) != len(study.solver.extra):
        study = study.model_copy(update={"solver": study.solver.model_copy(update={"extra": extra})})
    named = plan.model in FINITE_MODELS and not study.nonlinear.large_deformation
    if named:
        study = study.model_copy(update={"nonlinear": study.nonlinear.model_copy(update={"large_deformation": True})})
    return study, named


def _problems(study: StudySpec, mesh: Mesh | None, materials: Mapping[int, Material] | None,
              controls: NewtonControls | None) -> tuple[list[str], Plan]:
    plan = plan_study(study, controls)
    out: list[str] = []
    sliding, codes = _sliding_problems(study, mesh, materials, plan)
    said = {name for code, name in CONTACT_SAYS.items() if code in codes}
    if StudyType(study.type) not in STUDY_TYPES and "type" not in said:
        out.append(f"it runs nonlinear_static studies and quasi_static events, and this is a {StudyType(study.type).value} study")
    out += [f"it cannot use {text}" for name, text in added_inputs(study).items() if name not in HANDLED and name not in said]
    out += sliding
    out += _contact_problems(study, mesh, plan)
    for index, support in enumerate(study.supports):
        if not isinstance(support, _SUPPORT_KINDS):
            out.append(f"support {index} of kind '{getattr(support, 'kind', type(support).__name__)}' is not available")
    for index, load in enumerate(study.loads):
        if not isinstance(load, _LOAD_KINDS):
            out.append(f"load {index} of kind '{getattr(load, 'kind', type(load).__name__)}' is not available")
    wrong = event_problems(study, arc_length=plan.controls.arc_length, output_every=plan.controls.output_every)
    if wrong:
        plan.event_error = wrong[0]
        out += [error.message for error in wrong]
    if study.thermal:
        out.append("the study has heat conditions (study.thermal), which a nonlinear static study does not use: give "
                   "the temperature as a load (temperature_change, temperature_linear or temperature_result)")
    if study.temperature_from:
        out.append("temperatures from another result (temperature_from) are not read by the nonlinear solver: name the "
                   "result in a load of kind temperature_result instead")
    backend = study.solver.linear_solver
    if backend is not None and backend not in SESSION_BACKENDS:
        why = REFUSED_BACKENDS.get(backend, "it is not a solver of this path")
        out.append(f"the linear solver '{backend}' cannot be used: {why} (choices: {', '.join(SESSION_BACKENDS)})")
    if backend == "cudss" and study.solver.device == "cpu":
        out.append("the linear solver 'cudss' runs on the GPU and the study's device is 'cpu'")
    out += plan.problems

    if materials is not None:
        bodies = [int(b) for b in mesh.body_ids()] if mesh is not None else sorted(materials)
        missing = [b for b in bodies if b not in materials]
        if missing:
            out.append(f"no material was given for body id(s) {missing}")
        if any(_heats(load) for load in study.loads):
            heated = _heated_bodies(study, bodies)
            bare = [b for b in heated if b in materials and materials[b].thermal_expansion is None]
            if bare:
                out.append(f"the material of body id(s) {bare} has no thermal expansion coefficient and the study "
                           "changes their temperature")
    return out, plan


def _heats(load: Any) -> bool:
    """Whether a load changes the temperature of the bodies it acts on."""
    return (isinstance(load, TemperatureChange) and load.delta != 0.0) or isinstance(load, TEMPERATURE_FIELD_LOADS)


def _heated_bodies(study: StudySpec, bodies: list[int]) -> list[int]:
    """Body ids a temperature load of the study acts on."""
    heated: set[int] = set()
    for load in study.loads:
        if not _heats(load):
            continue
        if load.bodies.by == "all":
            heated.update(bodies)
        elif load.bodies.by == "id":
            heated.update(int(b) for b in load.bodies.ids)
    return sorted(heated)


def _refusal(problems: list[str], plan: Plan) -> FeaError:
    """The error of a study this path cannot run; a wrong request to continue a stopped run keeps its own type and code,
    and so does a tie that cannot be built, a contact, or a time axis that cannot be followed, when it is all that stands in the way."""
    if plan.restart_error is not None:
        plan.restart_error.details["reasons"] = problems
        return plan.restart_error
    if plan.tie_error is not None and len(problems) == 1:  # the one problem is the tie's
        plan.tie_error.details["reasons"] = problems
        return plan.tie_error
    if plan.contact_error is not None and len(problems) == plan.contact_problems:  # all of them are about the contacts
        error = plan.contact_error
        if len(problems) > 1:
            error.message = "; ".join(problems)
            error.args = (error.message,)
        error.details["reasons"] = problems
        return error
    if plan.event_error is not None and len(problems) == 1:  # the one problem is that of the time axis
        plan.event_error.details["reasons"] = problems
        return plan.event_error
    way_out = (f"no other solver can go on from a stopped run of this one, so take {RESTART_OPTION} out of solver.extra to run "
               "the study from the start on another" if plan.continues else "use backend 'ccx'")
    return NotSupportedError(
        "the in-house nonlinear solver does not cover this study: " + "; ".join(problems),
        code="nonlinear_study_not_supported", hint=f"change the study as the message says, or {way_out}",
        details={"reasons": problems})


def supported(study: StudySpec, *, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None,
              controls: NewtonControls | None = None) -> tuple[bool, str]:
    """Whether the in-house nonlinear solver can run this study, and the plain-words reason when it cannot.

    With the study alone the answer covers what the study itself says. ``mesh`` and ``materials`` add what
    only they can tell (a bonded contact between faces that do not share nodes, a body without a material or
    without a thermal expansion coefficient); ``run_nonlinear_study`` asks again with both. A bonded contact between
    separate meshes is a "no" unless the study gives ``nl_tie_method``; with it the answer is that of the tie builder
    for this mesh (``fea.fem.ties.unsupported``), which builds the ties to give it and keeps them for the run. Under
    arc-length control it is also a "no" when the tied nodes follow a face with a prescribed displacement. A contact that
    opens or slides is a "no" unless the study gives ``nl_contact_method``; with it the answer is that of ``fea.nonlinear.contact`` for this
    mesh, the count of the free rigid motions included. ``refusal`` gives the same answer as the error of the run, with its code.

    A study that asks to go on from a stopped run (``nl_restart_from``) and cannot is not answered but refused, with the
    error of the run: to a "no" backend 'auto' would answer with CalculiX, which would run the study again from no load.
    Only a study that names backend 'ccx' itself gets the plain answer.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    problems, plan = _problems(study, mesh, materials, controls)
    if problems and plan.continues and study.solver.backend != "ccx":
        raise _refusal(problems, plan)
    return (not problems, "; ".join(problems))


def refusal(study: StudySpec, *, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None,
            controls: NewtonControls | None = None) -> FeaError | None:
    """The error ``run_nonlinear_study`` would refuse this study with, or None: ``supported`` with the code, the hint and the details."""
    problems, plan = _problems(study, mesh, materials, controls)
    return _refusal(problems, plan) if problems else None


# --------------------------------------------------------------------------------------- small helpers
def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _plain(value: Any) -> Any:
    """Plain Python numbers, lists and dicts; a number that is not finite becomes None."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _versions() -> dict[str, str]:
    """Versions of the packages this run could have used: only those already loaded."""
    import scipy

    import fea

    out = {"fea": str(getattr(fea, "__version__", "")), "python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__}
    for name in ("cupy", "nvmath", "pydantic"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module is not None else None
        if version:
            out[name] = str(version)
    return out


def _cancel_fn(cancel: Any) -> Callable[[], Any] | None:
    """A callable from what the study runner hands over: a callable, a ``threading.Event`` or nothing."""
    if cancel is None:
        return None
    if hasattr(cancel, "is_set"):
        return cancel.is_set
    if callable(cancel):
        return cancel
    raise InputError("cancel must be a callable or an event with is_set()")


# --------------------------------------------------------------------------------------- loads
@dataclasses.dataclass
class _Loads:
    dead: np.ndarray  # (n_dof,) N at load factor 1
    turning: list[FollowerPressure | FaceMoment]  # loads that depend on the deformed shape
    thermal_strain: np.ndarray | None  # alpha dT at load factor 1: (n_tets,), or (n_tets, n_ip) when it varies in space

    def applied(self, u: np.ndarray, load_factor: float) -> np.ndarray:
        """Nodal forces (n_nodes, 3) of the mechanical loads on the configuration ``u`` at ``load_factor``."""
        force = load_factor * self.dead
        for load in self.turning:
            force = force + load_factor * load.evaluate(np.asarray(u, dtype=np.float64).reshape(-1))
        return force.reshape(-1, 3)


def _load_degrees(study: StudySpec) -> dict[str, int | None]:
    """Quadrature degrees of the loads CalculiX integrates itself (pressure, gravity) under the study's integration preset.

    The table is the linear runner's: "calculix" takes CalculiX's rules, so that both engines solve the same discrete
    problem on curved faces too; every other preset keeps the engines' own, better rules (``None``).
    """
    from fea.studies.inhouse import CALCULIX_LOAD_DEGREES, CALCULIX_PRESET, ENGINE_LOAD_DEGREES

    return dict(CALCULIX_LOAD_DEGREES if study.solver.integration == CALCULIX_PRESET else ENGINE_LOAD_DEGREES)


def _moments_turn(study: StudySpec, plan: Plan) -> bool:
    """Whether a moment load acts on its turning faces: equilibrium is then taken on the deformed shape. A
    small-deformation model named by ``nl_model`` keeps the undeformed one."""
    return bool(study.nonlinear.large_deformation) and (plan.model == AUTO or plan.model in FINITE_MODELS)


def _load_rules(study: StudySpec, plan: Plan) -> dict[str, Any]:
    """What this adapter decides about the loads beyond their definition; a continued run must decide the same."""
    has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
    has_moment = any(isinstance(load, MomentLoad) for load in study.loads)
    has_field = any(isinstance(load, TEMPERATURE_FIELD_LOADS) for load in study.loads)  # these strain by T - reference_temperature
    return {"pressure": plan.pressure if has_pressure else None,
            "stress_free_temperature": float(study.reference_temperature) if has_field else None,
            "moment_turns": _moments_turn(study, plan) if has_moment else None,
            "degrees": _load_degrees(study)}


def _loads(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan,
           temperatures: Mapping[str, Any] | None = None) -> _Loads:
    from fea.fem.loads import (
        assemble_loads,
        selector_ids,
        temperature_change_field,
        uniform_temperature_change,
    )

    follow = plan.pressure == PRESSURE_FOLLOWER
    turn = _moments_turn(study, plan)
    dead = [load for load in study.loads
            if not isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS))
            and not (follow and isinstance(load, PressureLoad)) and not (turn and isinstance(load, MomentLoad))]
    degrees = _load_degrees(study)
    # a total force or moment has the platform's nodal forces in a CalculiX deck too: its rule never changes
    platform = [load for load in dead if isinstance(load, (ForceLoad, MomentLoad))]
    others = [load for load in dead if not isinstance(load, (ForceLoad, MomentLoad))]
    f_dead = assemble_loads(mesh, study.model_copy(update={"loads": platform}), materials)
    f_dead += assemble_loads(mesh, study.model_copy(update={"loads": others}), materials,
                             surface_degree=degrees["surface"], body_degree=degrees["body"])
    turning: list[FollowerPressure | FaceMoment] = []
    pressures = [(selector_ids(load.faces, f"load {k} (pressure)"), float(load.magnitude))
                 for k, load in enumerate(study.loads) if follow and isinstance(load, PressureLoad)]
    if pressures:
        turning.append(FollowerPressure(mesh, pressures, stiffness=plan.load_stiffness, degree=degrees["surface"]))
    turning += [FaceMoment(mesh, selector_ids(load.faces, f"load {k} (moment)"), load.vector)
                for k, load in enumerate(study.loads) if turn and isinstance(load, MomentLoad) and any(load.vector)]
    thermal = None
    delta = uniform_temperature_change(mesh, study)
    nodal = temperature_change_field(mesh, study, stored=temperatures)
    if nodal is not None:  # with the shape functions at the points where the kernel takes the strain
        at_points = nodal[mesh.tets] @ tet10_shape(tet_rule(plan.rule_points)[0]).T
        delta = at_points if delta is None else delta[:, None] + at_points
    if delta is not None and delta.any():
        thermal = np.zeros(delta.shape)
        for body in mesh.body_ids():
            elems = mesh.body_tets([int(body)])
            if not delta[elems].any():
                continue
            material = materials[int(body)]
            if material.thermal_expansion is None:
                raise InputError(
                    f"material '{material.name}' of body {int(body)} has no thermal expansion coefficient",
                    code="missing_thermal_expansion",
                    hint="give the material a thermal_expansion value, or remove the temperature change from this body")
            thermal[elems] = material.thermal_expansion * delta[elems]
    return _Loads(f_dead, turning, thermal)


def _event_loads(mesh: Mesh, timeline: Timeline, materials: Mapping[int, Material], plan: Plan,
                 temperatures: Mapping[str, Any] | None = None) -> EventLoads:
    """The loads of an event: those that share a history are built together, once, at their full size."""
    from fea.fem.loads import temperature_change_field

    study = timeline.study
    # all temperature fields at once first: only then can two times of one stored result be seen and refused
    temperature_change_field(mesh, study, stored=temperatures)
    groups = {}
    for name in timeline.factors:
        loads = [load for load in study.loads if load.amplitude == name]
        if loads:
            groups[name] = _loads(mesh, study.model_copy(update={"loads": loads}), materials, plan, temperatures)
    return EventLoads(mesh.n_dof, timeline.factors, groups)


# --------------------------------------------------------------------------------------- checks and summary
def _equilibrium_check(mesh: Mesh, step: ResultStep, applied: np.ndarray, deformed: bool, *,
                       event: tuple[float, list[np.ndarray]] | None = None, scale: float = 0.0, residual: float = 0.0) -> Check | None:
    """Applied loads against support reactions at one step: force, and moment about the part's centre.

    With large deformation the moments are taken on the deformed shape, where the balance holds. The measure is the size of the loads at this
    step, or of the reactions where none act. ``scale`` is the force that the run converged against, and ``residual`` what it reached, as a
    share of it: loads and reactions that are too small beside it (``ROUND_OFF_FORCE``) are measured by that force, and the message says that
    this check sees nothing of them. An event has a measure of its own for those: ``event`` is the fraction of the event at this step, and its
    nodal forces, the loads at every corner of the histories and the reactions of every kept step. The largest of them is the measure of a part
    that is unloaded again, and of any step when ``scale`` is not known. It is not the measure of a load that can be judged by itself: supports
    that press against each other, by heat or by a movement, carry forces beside which a wrong reaction to that load would pass.

    An imbalance that is no more than what the iteration left over (``LEFT_OVER``) is never called an error: it is a warning, which says that the
    run converged too loosely to judge a load of this size.
    """
    try:
        from fea.studies.gates import equilibrium_gate, nodal_resultant
    except (ImportError, AttributeError):  # the gates belong to another package
        return None
    reaction = step.node_fields["reaction_force"]
    points = mesh.nodes + step.node_fields["displacement"] if deformed else mesh.nodes
    lo, hi = mesh.bbox()
    about = 0.5 * (lo + hi)
    load, load_size = nodal_resultant(points, applied, about)
    reacted, reacted_size = nodal_resultant(points, reaction, about)
    size = reference = load_size if load_size > 0.0 else reacted_size
    least = min(max(ROUND_OFF_FORCE[0], ROUND_OFF_RESIDUALS * residual), ROUND_OFF_FORCE[1]) * scale
    unseen, measure = size < least, "the force that the run converged against"
    if unseen:
        reference = scale
    if event is not None and (unseen or not scale > 0.0):
        largest = max(load_size, reacted_size, *(nodal_resultant(points, force, about)[1] for force in event[1]))
        if largest >= least:
            reference, measure = largest, "the largest load or reaction of the event"
            unseen = unseen and load_size > 0.0  # without a load at this step no reaction can be missing: the part is unloaded, and that is all
    length = float(np.linalg.norm(hi - lo))
    check = equilibrium_gate(load, reacted, reference_magnitude=reference, length_scale=length)
    details = {"applied_force": load[:3].tolist(), "applied_moment": load[3:].tolist(),
               "reaction_force": reacted[:3].tolist(), "reaction_moment": reacted[3:].tolist(),
               "moment_about": about.tolist(), "load_factor": float(step.value) if event is None else event[0],
               "taken_on": "the deformed shape" if deformed else "the undeformed shape"}
    if event is not None:
        details.update({"time": float(step.value), "reference": reference})
    message = check.message
    if unseen:
        details.update({"reference": reference, "reference_is": measure, "loads_and_reactions": size})
        message += (f" The {'loads' if load_size > 0.0 else 'reactions'} at this step ({size:.3g} N) are too small beside the force of the run ({scale:.3g} N) to be "
                    f"checked: they are measured by {measure} here ({reference:.3g} N), and an error in them alone would not show.")
    status, left, off = check.status, LEFT_OVER * residual * scale, np.add(load, reacted)
    if status in ("warn", "fail") and np.linalg.norm(off[:3]) <= left and np.linalg.norm(off[3:]) <= left * length:
        status = "warn"
        details["left_over_by_the_iteration"] = residual * scale
        message = (f"Loads and reactions differ by {np.linalg.norm(off[:3]):.3g} N and {np.linalg.norm(off[3:]):.3g} N m, which is no more than what the iteration left over ({residual * scale:.3g} N, a "
                   f"residual of {residual:.1e} of the force of the run, {scale:.3g} N). The run converged too loosely to judge a load of {size:.3g} N: lower "
                   f"{OPTION_PREFIX}residual_tolerance to check it.")
    return check.model_copy(update={"status": status, "message": message, "details": _plain(details)})


def _restraint_check(constraints: Any) -> Check | None:
    try:
        from fea.studies.inhouse import restraint_check

        return restraint_check(constraints)
    except (ImportError, AttributeError):
        return None


def _path_text(nl: NonlinearResult) -> list[str]:
    """What the arc-length continuation found along the path, in plain words."""
    out = [f"arc-length continuation (Crisfield's cylindrical method) followed the equilibrium path for "
           f"{nl.summary.get('increments', 0)} increments; each is a step of the result, and the value of the step is its load factor "
           f"(results.info lists the steps; the step rows of results.summary show them with max_step_rows)"]
    for point in nl.summary.get("critical_points") or []:
        if point["kind"] == "bifurcation":
            where = (f"at load factor {point['estimate']:.5g}" if point.get("estimate") is not None
                     else f"between load factors {point['between'][0]:.5g} and {point['between'][1]:.5g}")
            what = ("the run left the path there along the buckling mode" if point.get("switched") else
                    f"the run stayed on the path it was on, which is unstable from there ({OPTION_PREFIX}arc_branch = "
                    "'switch' follows the buckled branch)")
            out.append(f"a bifurcation (buckling) point was passed {where}: {what}")
        elif point["kind"] == "plateau":
            out.append(f"the load stopped growing at load factor {point['estimate']:.5g} while the displacement went on (a "
                       "plateau, as in plastic collapse): that is the limit load")
        else:
            kind = "a limit load (maximum)" if point["kind"] == "limit_maximum" else "a minimum of the load"
            out.append(f"{kind} was passed at load factor {point['estimate']:.5g} (increment {point['increment']})")
    out.extend(nl.summary.get("path_notes") or [])
    return out


def _gate_checks(history: list[dict[str, Any]], max_iterations: int) -> list[Check]:
    try:
        from fea.studies.gates import nonlinear_gates
    except (ImportError, AttributeError):
        return []
    return list(nonlinear_gates(history, target_load_factor=1.0, max_iterations=max_iterations))


def _headline(mesh: Mesh, step: ResultStep) -> dict[str, Any]:
    """Peak displacement, von Mises stress and plastic strain of one step."""
    size = np.linalg.norm(step.node_fields["displacement"], axis=1)
    nodal = von_mises(step.node_fields["stress"])
    at_ip = von_mises(step.elem_fields["stress_ip"])
    peeq = step.elem_fields["plastic_strain_ip"]
    return {
        "max_displacement": float(size.max()), "max_displacement_node": int(size.argmax()),
        "max_von_mises": float(nodal.max()), "max_von_mises_node": int(nodal.argmax()),
        "max_von_mises_ip": float(at_ip.max()),
        "max_von_mises_ip_element": int(np.unravel_index(int(at_ip.argmax()), at_ip.shape)[0]),
        "max_plastic_strain": float(peeq.max()) if peeq.size else 0.0,
    }


def _peaks(steps: list[ResultStep]) -> dict[str, float]:
    """The largest displacement and von Mises stress over the kept steps of an event, each with its time in s."""
    out: dict[str, float] = {}
    for step in steps:
        size = float(np.linalg.norm(step.node_fields["displacement"], axis=1).max())
        stress = float(von_mises(step.elem_fields["stress_ip"]).max())
        for name, value in (("peak_displacement", size), ("peak_von_mises_ip", stress)):
            if name not in out or value > out[name]:
                out.update({name: value, f"{name}_time": float(step.value)})
    return out


def _yield_statements(materials: Mapping[int, Material]) -> list[str]:
    """How each body's material yields in a run with plasticity, one sentence per body, in the words of the CalculiX notes."""
    out = []
    for body, material in sorted(materials.items()):
        if not has_yield_data(material):
            continue  # the shared list says that it cannot yield
        text = perfectly_plastic_text(material)
        if text is None:
            first, last = material.plastic_curve[0], material.plastic_curve[-1]
            text = (f"hardens along its plastic curve, from {first[0] / 1e6:g} MPa to {last[0] / 1e6:g} MPa at {last[1]:g} plastic "
                    "strain; past the last point the stress stays constant")
        out.append(f"Body {body} ('{material.name}'): {text}.")
    return out


def _gpu_precision(asked: str) -> str:
    """The cuDSS factor precision for a study's ``solver.precision``: "mixed" has no single-precision factor here."""
    return asked if asked in GPU_PRECISIONS else GPU_PRECISIONS[0]


def _factor_arithmetic(stats: Mapping[str, Any]) -> dict[str, str] | None:
    """The arithmetic of the factors by where they ran, as the solver counted them; None for a solver without statistics."""
    used = stats.get("by_backend") or {}
    if not used:
        return None
    out = {"gpu": str(stats.get("gpu_arithmetic") or stats.get("gpu_precision"))} if "cudss" in used else {}
    return out | ({"cpu": "fp64"} if set(used) - {"cudss"} else {})


def _precision_text(asked: str, stats: Mapping[str, Any]) -> str:
    """What the linear solves of the run computed in, from the solver's own statistics, against the study's ``precision``."""
    ran = _factor_arithmetic(stats)
    if ran is None:
        return f"the study's precision '{asked}' was not passed on: the run used a linear solver that does not report its arithmetic"
    opened = stats.get("gpu_precision")
    kinds = {"double": "native float64", "emulated": "cuDSS's emulated float64"}
    where = [f"on the GPU in {kinds.get(str(opened), str(opened))} ({ran['gpu']})"] if "gpu" in ran else []
    where += ["on the CPU in native float64"] if "cpu" in ran else []
    text = f"the Newton tangent was factorised {' and '.join(where)}"
    if asked == "mixed":
        return f"{text}; the study's precision 'mixed' applies to the linear engines and was not used"
    if asked == "emulated" and "gpu" not in ran:
        return f"{text}; the study's precision 'emulated' is an arithmetic of the GPU solver and was not used"
    if "gpu" in ran and opened != asked:
        return f"{text}; the study's precision '{asked}' was not available there"
    return f"{text}; the study asked for precision '{asked}'"


def _perturbed_pivots(stats: Mapping[str, Any]) -> str | None:
    """The note of a run in which the GPU solver replaced pivots of a tangent; None when it never did.

    The words are those of the linear solver's own note (``fea.solvers.api``): a factor with perturbed pivots is one of
    a nearby matrix, and its answer counts only because it was measured against the matrix itself.
    """
    count = stats.get("gpu_perturbed_pivots")
    if isinstance(count, bool) or not isinstance(count, (int, float)) or not count > 0:
        return None
    count, solved = int(count), int((stats.get("by_backend") or {}).get("cudss", 0))
    share = f"{count} of the {solved} tangents it solved" if solved >= count else f"{count} tangent(s)"
    return (f"cudss: pivots were perturbed in the factorisation of {share}, which is therefore one of a nearby matrix each "
            "time; every answer was measured in float64 against the tangent itself and accepted (the count is in "
            "linear_solves['gpu_perturbed_pivots'])")


# --------------------------------------------------------------------------------------- the run
class _Run:
    """One study run: what was set up, and how its driver result becomes a ``ResultSet``."""

    def __init__(self, mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan):
        self.mesh, self.study, self.materials, self.plan = mesh, study, materials, plan
        self.started, self.t0 = _now(), time.perf_counter()
        self.notes: list[str] = list(plan.notes)
        #: The time axis of an event; None for a run in which every load grows with one load factor.
        self.timeline = Timeline(study) if is_event(study) else None
        self.options = study.nonlinear if self.timeline is None else self.timeline.options
        if self.timeline is not None:
            self.notes += self.timeline.notes
            if plan.controls.load_points:
                self.notes.append(f"{OPTION_PREFIX}load_points are fractions of the event, not times: increments end on "
                                  f"{', '.join(f'{point:g}' for point in plan.controls.load_points)} of its duration as well")
        self.timings: dict[str, float] = {}
        self.model = resolve_model(plan.model, study.nonlinear, materials)
        if self.model in PLASTIC_MODELS:
            self.notes += _yield_statements(materials)
        self.loads: _Loads | EventLoads | None = None
        self.constraints: Any = None
        self.solver: Any = None
        #: The contacts that can open and slide (``fea.nonlinear.contact.ContactSet``); None without one.
        self.sliding: Any = plan.contact_set
        #: Load factor the run starts at, and what it went on from: 0 and nothing, unless a stopped run is continued.
        self.start = 0.0
        self.continued: dict[str, Any] | None = None
        self.started_plastic = False  # the state a continued run starts in has plastic strain

    def hold(self) -> Any:
        """The map of the supports, built once; with the ties of the study when it asks for them (``nl_tie_method``)."""
        if self.constraints is None:
            if self.timeline is not None:
                build = self._held_at if self.sliding is not None else self._tied_at if self.plan.ties else None
                self.constraints = self.timeline.hold(self.mesh, build)
            elif self.sliding is not None:  # ``_problems`` counted the motions that are left free
                self.constraints = _held_without_contact(self.mesh, self.study, self.plan)
            elif self.plan.ties:
                from fea.fem.ties import build_tied_constraints

                # the builder hands back the plain map when no contact needs a tie
                self.constraints = build_tied_constraints(self.mesh, _tie_study(self.study, self.plan)[0], require_restraint=True)
            else:
                from fea.fem.constraints import build_constraints

                self.constraints = build_constraints(self.mesh, self.study, require_restraint=True)
        return self.constraints

    def _tied_at(self, seconds: float) -> Any:
        """The map with the ties of an event, its supports at a time."""
        from fea.fem.ties import build_tied_constraints

        return build_tied_constraints(self.mesh, _tie_study(self.study, self.plan)[0], time=seconds, require_restraint=True)

    def _held_at(self, seconds: float) -> Any:
        """The map of an event beside contacts that can open or slide, its supports at a time."""
        return _held_without_contact(self.mesh, self.study, self.plan, seconds)

    def tie_reports(self) -> list[Any]:
        """The reports of the tie builder, one per tie that was built; empty without a tie."""
        return list(getattr(self.constraints, "reports", None) or ())

    def contact_notes(self) -> list[str]:
        """What became of the contacts of the study, for the notes of the run."""
        reports = self.tie_reports()
        shared = sum(contact.kind == "bonded" for contact in self.study.contacts) - len(reports)
        out = []
        if shared:
            out.append(f"{shared} bonded contact(s) join faces that share their nodes: the bodies are "
                       "already one mesh there, so nothing was added")
        for report in reports:
            other = "a" if report.dependent == "b" else "b"
            out.append(
                f"bonded contact {report.index} joins separate meshes and was tied by {report.method} ({TIE_OPTION}): "
                f"{report.n_tied} of the {report.n_total} nodes of side {report.dependent} follow side {other} ({report.reason}); "
                f"the largest distance a node bridges is {report.max_shift:.3g} m (position tolerance {report.tolerance:.3g} m)")
        if reports:
            out += [f"tie: {text}" for text in self.constraints.summary().get("tie_notes", [])]
        elif self.plan.ties:
            out.append(f"{TIE_OPTION} is set and no bonded contact of the study joins separate meshes: nothing was tied")
        return out + self._sliding_notes()

    def _sliding_notes(self) -> list[str]:
        """How the contacts that open or slide are solved, and what they alone hold."""
        if self.sliding is None:
            return [f"{CONTACT_OPTION} is set and the study has no contact that can open or slide: nothing was added"] if self.plan.contacts else []
        out = []
        for item in self.sliding.plans:
            why = f"set by {CONTACT_PREFIX}following" if self.plan.contact_options.get("following", "auto") != "auto" else item.reason
            of = (f"set by {CONTACT_PREFIX}stiffness" if item.stiffness_given else
                  f"{item.stiffness * item.edge / item.soft_modulus:.3g} times the softer Young's modulus over the edge length {item.edge:.3g} m of the contact mesh")
            out.append(
                f"contact {item.index} is {item.kind} and was solved with a finite stiffness ({CONTACT_OPTION}): {item.n_points} points on side "
                f"{item.following} ({why}) are measured against side {'a' if item.following == 'b' else 'b'}. The stiffness is {item.stiffness:.4g} Pa/m ({of}); "
                f"the sides overlap by the pressure over it. Faces up to {item.reach:.3g} m apart at the start are paired")
            out += item.notes
            if item.friction > 0.0:
                how = "set by an option" if item.stick_given else "the default"
                out.append(
                    f"contact {item.index} has friction with the coefficient {item.friction:g}: a point that presses holds along the face up to that "
                    f"share of its pressure and slides at it. A sticking joint gives by the shear over the stick stiffness {item.stick_stiffness:.4g} Pa/m, "
                    f"{item.stick_stiffness / item.stiffness:.3g} times the contact stiffness ({how}). CalculiX takes {CCX_STICK_RATIO:g} times by default and "
                    f"then gives more before it slides: compare the two engines with the same one ({STICK_PREFIX}stiffness here, ccx_contact_stick_slope there)")
        if self.sliding.has_friction:
            out.append("with friction the answer depends on the order of the loads, and between two increments every point is taken to move straight. "
                       "The field contact_shear is the shear traction on the side with the points, and the field contact_slip its movement along the other "
                       "side since the start, with the elastic part (both in global axes); the check contact_slip compares the largest slide with an element edge")
        out.append("the contact stiffness is a number of the method, and CalculiX takes another one by default: compare the two engines with the same one "
                   f"({CONTACT_PREFIX}stiffness here, ccx_contact_normal_stiffness there)")
        if self.plan.contact_motions is not None and self.plan.contact_motions.note:
            out.append(f"the model is {self.plan.contact_motions.note}")
        return out

    def marks(self) -> dict[str, str]:
        """The marks of the inputs that a run going on from this one must share (``fea.nonlinear.restart``).

        A run that ties bonded contacts has its tie plan among them, so its map is built here if it was not yet. A run with contact has
        the way each contact was set up among them, the coefficient and the stick stiffness of friction included.
        """
        bodies = {int(b) for b in self.mesh.body_ids()}
        return input_marks(self.study, {b: m for b, m in self.materials.items() if int(b) in bodies},
                           _load_rules(self.study, self.plan), tie_marks(self.hold()) if self.plan.ties else None,
                           self.timeline.marks() if self.timeline is not None else None,
                           self.sliding.marks() if self.sliding is not None else None)

    def at(self, factor: float) -> str:
        """Where on the way the run is, in words: the load factor, or the time of an event."""
        return f"load factor {factor:.6g}" if self.timeline is None else f"time {self.timeline.time(factor):.6g} s"

    def stopped(self, exc: ConvergenceError) -> None:
        """Say in the error of an event at which time it stopped; the driver knows only the fraction."""
        if self.timeline is None:
            return
        fraction = float(exc.details.pop("last_load_factor", self.start))
        seconds = self.timeline.time(fraction)
        if "load_factor" in exc.details:  # a contact that stopped the run: where the increment would have ended
            exc.details["time_stopped"] = self.timeline.time(float(exc.details.pop("load_factor")))
        exc.details.update({"time_reached": seconds, "event_fraction": fraction, "duration": self.timeline.duration})
        exc.message = f"{exc.message} (the last converged state is at {seconds:.6g} s of the {self.timeline.duration:.6g} s of the event)"
        exc.args = (exc.message,)

    def continue_from(self, where: str) -> NonlinearState:
        """Read the state of the stopped run stored in the folder ``where`` and note that this run goes on from it."""
        state, about = read_state(where, self.mesh, model=self.model, rule_points=self.plan.rule_points, marks=self.marks(),
                                  study_type=StudyType(self.study.type).value,
                                  contact_points=self.sliding.n_points if self.sliding is not None and self.sliding.has_friction else None)
        self.start, self.continued = float(state.load_factor), about
        self.started_plastic = bool(np.any(state.peeq > 0.0))
        self.notes.append(
            f"the run continued from {self.at(self.start)}: it started in the last converged state of the stopped run "
            f"stored in '{about['folder']}' ({RESTART_OPTION}), and its steps and its increment history are those after that state")
        asked = float(self.options.initial_increment)
        first = asked if state.next_increment is None else resumed_increment(state.next_increment, self.options)
        if first < asked:
            self.notes.append(
                f"the first increment of the continued run was at most {first:.6g}, the size the stopped run had come down to, and "
                f"not nonlinear.initial_increment ({asked:.6g}), which is larger" if self.timeline is None else
                f"the first increment of the continued run was at most {first:.6g} of the event, the size the stopped run had come down "
                f"to, and not the first increment of the study ({asked:.6g} of the event), which is larger")
        if about["stored_as"] != "float64":
            close = "to about seven digits" if about["stored_as"] == "float32" else "only as closely as that type holds it"
            self.notes.append(
                f"the state the run continued from was stored as {about['stored_as']}, so it is the state the other run stopped "
                f"in {close}; the increments of this run are converged to the tolerances of the study all the same")
        return state

    def _first_increment(self, good: list[Any]) -> tuple[float, bool] | None:
        """Where the first increment of the event ended, as a fraction of it, and whether the part yielded in it. A continued run takes both
        from the record of the stopped one; None when that does not say, or when nothing converged."""
        if self.continued is None:
            return (float(good[0].load_factor), good[0].plastic_points > 0) if good else None
        said = self.continued.get("first_increment")
        return None if said is None else (float(said["load_factor"]), bool(said["yielded"]))

    def _yields_at_start(self) -> bool | None:
        """Whether the part yields under what acts at time zero, put on in proportion; None when no equilibrium was found. The run itself
        never sees that state, so it is solved here."""
        dead, history = self.loads.at_start(self.timeline.held)
        options = self.options.model_copy(update={"initial_increment": 1.0, "max_increment": 1.0, "min_increment": 0.2})
        try:
            found = solve_nonlinear(
                self.mesh, self.materials, f_ext=dead, constraints=self.constraints, model=self.model, options=options, linear_solve=self.solver,
                controls=dataclasses.replace(self.plan.controls, load_points=()), follower=self.loads.turning, history=history, contact=self.sliding)
        except ConvergenceError:
            return None
        return bool(found.summary["plastic_points"])

    def _from_zero(self, good: list[Any]) -> Check | None:
        """Say when the state that the loads give at time zero is passed over by the first increment. A warning where the part yields in
        that increment or would yield in that state: what the loads leave behind can then depend on it. Where only starting overlaps of contacts are
        passed over, it depends on them only if they make the part yield by themselves."""
        timeline, known = self.timeline, self._first_increment(good)
        if known is not None:
            first, yielded = known
        elif self.continued is not None:  # a record that does not say it: an increment ended at the first corner, if not before
            first, yielded = min(self.start, *(t for t in timeline.corners if t > 0.0)), self.started_plastic
        else:
            return None
        overlaps = [] if self.sliding is None else [f"contacts[{item.index}] (its starting overlap)" for item in self.sliding.plans
                                                     if item.start_overlap > START_OVERLAP_SAID * item.edge]
        named = timeline.start_left_out(first, overlaps)
        if not named:
            return None
        seconds = timeline.time(first)
        at = ("in this run" if self.continued is None else "at the latest, in the stopped run this one goes on from" if known is None else
              "in the stopped run this one goes on from")
        falls = set(named) & set(timeline.passed_over(first))
        why = ("A factor that falls from time 0 is therefore never applied at its value there" if falls else
               "What acts at time 0 is therefore never applied alone: all loads go straight from zero to their values at that time")
        text = (f"The part is unloaded at time 0 and the first state solved is the end of the first increment ({seconds:.6g} s {at}). {why}: "
                + ", ".join(f"{path} has {start:.6g} at time 0 and {end:.6g} at {seconds:.6g} s" for path, (start, end) in named.items()))
        self.notes.append(text)
        if self.model not in PLASTIC_MODELS:
            return None
        by_overlap = bool(overlaps) and not timeline.start_left_out(first)
        # The pressure of an overlap says nothing of the stress it makes: a thin plate between supports yields in bending under a soft contact
        # whose pressure is a hundredth of the yield stress. So the state is always solved.
        found = True if yielded and not by_overlap else self._yields_at_start()
        if found is False:  # elastic at time zero and in the first increment, so also on the way between the two
            return None
        unsure = "" if found else " (no equilibrium was found under the loads of time 0, so whether the part yields there is not known)"
        return Check(
            name="load_at_time_zero", status="warn", details={"first_increment_ends": seconds, "factors": {k: list(v) for k, v in named.items()}},
            message=f"{text}. With plasticity the end state can depend on that, and so on the size of the first increment{unsure}. Let what acts at "
                    "time 0 rise from zero over a short time, with a point at its largest value, before anything else changes")

    def _path(self, nl: NonlinearResult, summary: dict[str, Any], checks: list[Check], completed: bool) -> None:
        """Add what an arc-length run found to the summary and the notes; grade a trace that ends away from the full load."""
        keys = ("arc_method", "path_end", "full_load_reached", "load_factor_history", "critical_points",
                "limit_load_factor", "bifurcation_between", "bifurcation_load_factor", "bifurcations_not_checked",
                "shifted_solves")
        summary.update({"arc_length": True, **{k: nl.summary.get(k) for k in keys}})
        self.notes.extend(_path_text(nl))
        end = nl.summary.get("path_end")
        if completed and end != "full_load":
            reached = float(summary["load_factor"])
            why = {"increments": f"after {summary['increments']} increments ({OPTION_PREFIX}arc_increments)",
                   "displacement": f"when the largest displacement reached {OPTION_PREFIX}arc_stop_displacement"}.get(str(end), "")
            text = (f"The equilibrium path was followed and the run ended {why} at load factor {reached:.5g}: the last "
                    "state is an equilibrium state of that fraction of the loads, not of the full load.")
            self.notes.append(text)
            grade = Check(name=GATE_CONVERGED, status="warn", value=reached, limit=1.0, message=text)
            for k, check in enumerate(checks):
                if check.name == GATE_CONVERGED:
                    checks[k] = grade
                    break
            else:
                checks.insert(0, grade)

    def _restraint(self) -> Check | None:
        """The rigid motions the supports leave free, and beside a contact that it alone holds them."""
        check = _restraint_check(self.constraints) if self.constraints is not None else None
        if check is None or self.sliding is None or not check.value:
            return check
        text = "Contact holds them, as long as it is closed."
        if self.plan.contact_motions is not None and self.plan.contact_motions.by_friction:
            text = f"Contact holds them, as long as it is closed and friction can carry the loads along it ({'; '.join(self.plan.contact_motions.by_friction)})."
        return check.model_copy(update={"message": f"{check.message} {text}"})

    def _stick_check(self) -> Check:
        """How much a sticking joint gives in shear beside the softer of its parts."""
        worst, named = 0.0, None
        for item in self.sliding.plans:
            if item.friction > 0.0:
                tris = self.mesh.face_tris([*item.faces_a, *item.faces_b])
                bodies = np.unique(self.mesh.tet_body[self.mesh.tri_tet[tris]])
                shear = min(self.materials[int(b)].youngs_modulus / (2.0 * (1.0 + self.materials[int(b)].poisson_ratio)) for b in bodies)
                give = shear / (item.stick_stiffness * item.edge)
                if give > worst:
                    worst, named = give, item
        text = (f"A sticking joint gives in shear as much as {worst:.2g} of an element edge of the softer part (contact {named.index}, stick stiffness "
                f"{named.stick_stiffness:.3g} Pa/m).")
        if worst > STICK_GIVE_WARN:
            text += (" That is soft enough to shape the small movements before a joint slides, and how the shear spreads over it: the stick stiffness is a "
                     f"number of the method, so raise {STICK_PREFIX}stiffness or {STICK_PREFIX}ratio unless the softness is meant.")
        return Check(name=CHECK_STICK, status="warn" if worst > STICK_GIVE_WARN else "pass", value=worst, limit=STICK_GIVE_WARN, message=text)

    def _sliding_check(self, steps: list[ResultStep], increments: int) -> Check:
        """How much of the friction the loads use: ``sliding_share`` where friction alone holds a body, with the points left out that are open
        in that step or that the body moves away from, else ``friction_used``. The largest of the kept steps, because a movement near the limit
        stays in the state. Where a share is known only between two bounds, the upper one is judged."""
        shares = [(float(step.meta.get(f"{name}_bound", step.meta[name])), float(step.meta[name]), step, name != "sliding_share")
                  for step in steps for name in ("sliding_share", "sliding_share_beside_open") if name in step.meta]
        if shares:
            value, low, step, beside = max(shares, key=lambda item: item[0])
            if value < SHARE_NOTHING:  # which of the steps has the largest round-off says nothing
                value, low, step, beside = shares[-1]
                text, beside = f"The loads use nothing of what friction can hold, on the motions that friction alone holds ({step.label}).", False
            else:
                text = f"The loads use at most {value:.3g} of what friction can hold, on the motions that friction alone holds ({step.label})."
            if value > low:
                text += f" The share is known only to lie between {low:.6g} and {value:.6g}, and the larger number is judged."
            if beside:
                catch = step.meta["open_contacts_in_the_way"]
                behind = step.meta["contacts_left_behind"]
                aside = [index for index in step.meta["open_contacts"] if index not in [*catch, *behind]]
                if catch:
                    text += f" Contact(s) {', '.join(map(str, catch))} would hold it too but are open there: they catch the body only after it has slid across the gap."
                if aside:
                    text += f" Contact(s) {', '.join(map(str, aside))} are open there and not in the way of this motion."
                if behind:
                    text += (f" Contact(s) {', '.join(map(str, behind))} press there with a face that lies behind this motion: a face pushes and does not pull, so it "
                             "holds nothing against it, and what it still pushes is not counted as a load.")
                partly = [str(row["contact"]) for row in step.meta["contacts"] if row["contact"] in [*catch, *aside] and row["n_closed"]]
                if partly:
                    text += f" Contact(s) {', '.join(partly)} press on a part of their faces: what is said of them is about the part that is open."
            if value > NEAR_SLIDING_WARN:
                text += (f" The body is about to slide. The movement so close to the limit depends on the size of the increments, by several per cent and more "
                         f"with fewer of them; this run had {increments}. Run it again with smaller increments before the displacement is used. ")
                text += "The share rests on the pressures of this state and is no safety factor: a load that tilts the body changes them as it grows."
        else:
            rows = [(float(row.get("friction_used", 0.0)), row["contact"], step) for step in steps for row in step.meta["contacts"]]
            value, index, step = max(rows, key=lambda item: item[0])
            text = (f"Friction alone holds no body here, so this is the shear in contact {index} over the most its friction can carry (friction_used): at most "
                    f"{value:.3g} ({step.label}).")
            if value > NEAR_SLIDING_WARN:
                text += " The contact slides over its whole area there. What still guides the bodies along it are the supports and the other contacts, as far as those are closed."
        return Check(name=CHECK_NEAR_SLIDING, status="warn" if value > NEAR_SLIDING_WARN else "pass", value=value, limit=NEAR_SLIDING_WARN, message=text)

    def _gap_moment(self, nl: NonlinearResult) -> str:
        """What to say of the moment that friction leaves over with small deformation, where the sides started apart; "" when it is nothing.

        The two sides then pull on each other at their undeformed places, which do not lie on one point."""
        if self.sliding.finite or nl.state.contact_elastic is None or not nl.steps:
            return ""
        u = np.asarray(nl.state.u, dtype=np.float64).reshape(-1)
        force = -self.sliding.evaluate(u, tangent=False, state=self.sliding.first_state(u, nl.state.contact_elastic)).force.reshape(-1, 3)
        moment, size = np.cross(self.mesh.nodes, force).sum(axis=0), float(np.linalg.norm(force, axis=1).sum())
        lo, hi = self.mesh.bbox()
        if not np.linalg.norm(moment) > GAP_MOMENT_SAID * size * float(np.linalg.norm(hi - lo)):
            return ""
        return (f"with small deformation friction acts where the faces lay at the start. They did not lie on each other there, which leaves a moment of "
                f"({', '.join(f'{value:.4g}' for value in moment)}) N m that no support takes: the equilibrium check sees it. With large deformation there is none")

    def _contact(self, nl: NonlinearResult, summary: dict[str, Any], checks: list[Check]) -> None:
        """Add what the contacts did to the summary, the checks and the notes. The steps carry their values already."""
        from fea.nonlinear.contact import SLIP_WARN

        said = dict(nl.summary["contact"])
        last, steps, timed = said.pop("contacts"), nl.steps, self.timeline is not None
        rows, unbalanced = [], 0.0
        for k, now in enumerate(last):
            seen = [(float(step.value), step.meta["contacts"][k]) for step in steps]
            row = {"name": f"contacts[{now['contact']}] ({self.sliding.plans[k].kind})", "index": now["contact"], **now}
            if "max_shear" in now and self._curved(k):
                row["max_shear_note"] = ("the faces of this contact are curved: the shear at single points scatters with the pressure there, so judge the "
                                         "friction force and not max_shear")
            if seen:
                at, top = max(seen, key=lambda item: float(np.linalg.norm(item[1]["force"])))
                size = float(np.linalg.norm(top["force"]))
                row.update({"peak_force": size, "peak_force_vector": top["force"], "peak_time" if timed else "peak_load_factor": at})
                off = max(float(np.linalg.norm(np.add(r["force"], r["force_b"]))) for _, r in seen)
                unbalanced = max(unbalanced, off / size if size > 0.0 else off)
                if top["roughness"] > CONTACT_ROUGHNESS_WARN:
                    text = (f"contact {now['contact']}: the pressure at the points scatters by {top['roughness']:.2g} of its mean about the nodal values at {top['closed_area']:.3g} m^2 "
                            "of closed area: the mesh is too coarse for the shape of the faces there, or its mid-side nodes do not lie on the curved faces")
                    self.notes.append(text)
                    checks.append(Check(name=CHECK_CONTACT_ROUGHNESS, status="warn", value=top["roughness"], limit=CONTACT_ROUGHNESS_WARN, message=text))
                if abs(top["pressure_force_share"] - 1.0) > PRESSURE_FORCE_SAID:
                    self.notes.append(f"contact {now['contact']}: the nodal pressures that are shown add up to {100.0 * top['pressure_force_share']:.3g} % of the contact force where "
                                      "that is largest (summed with the modified functions of the six-node facets that the contact uses, not with the plain ones), because only a part of the facets there is closed. Take the force from the contact row (force) and not from the field")
            rows.append(row)
        everything = [row for step in steps for row in step.meta["contacts"]] or last
        largest = {name: max(float(row[name]) for row in everything) for name in ("max_pressure", "max_point_pressure", "max_overlap", "max_slip", "slip_over_edge")}
        summary["contact"] = {"pairs": rows, **largest, **said}
        summary["contact_units"] = dict(CONTACT_UNITS)
        if self.sliding.has_friction:
            summary["contact_units"].update(FRICTION_UNITS)
            shares = [float(step.meta["sliding_share"]) for step in steps if "sliding_share" in step.meta]
            if shares:
                summary["contact"]["max_sliding_share"] = max(shares)
                if "sliding_share" in steps[-1].meta:
                    summary["contact"]["sliding_share"] = float(steps[-1].meta["sliding_share"])
            beside = [float(step.meta["sliding_share_beside_open"]) for step in steps if "sliding_share_beside_open" in step.meta]
            if beside:
                summary["contact"]["max_sliding_share_beside_open"] = max(beside)
        if timed:
            summary["contact_history"] = {"time": [float(step.value) for step in steps],
                                          "pair_force": [[row["force"] for row in step.meta["contacts"]] for step in steps]}
        if not steps:
            return
        moved = float(summary["max_displacement"])
        for row in last:
            share = f" ({100.0 * row['max_overlap'] / moved:.2g} % of the largest displacement)" if moved > 0.0 else ""
            force = ", ".join(f"{value:.6g}" for value in row["force"])
            self.notes.append(f"contact {row['contact']} at the end: {row['status']}, force on side a ({force}) N, largest nodal pressure {row['max_pressure']:.4g} Pa "
                              f"({row['max_point_pressure']:.4g} Pa at a point), "
                              f"largest overlap {row['max_overlap']:.3g} m{share}, largest slide {row['slip_over_edge']:.2g} of an element edge")
            if "friction" in row:
                along = ", ".join(f"{value:.6g}" for value in row["friction_force"])
                self.notes.append(f"contact {row['contact']} at the end: friction puts ({along}) N of that force on side a, {row['friction_used']:.3g} of the most it can carry "
                                  f"with this pressure; {row['sticking_area']:.3g} m^2 stick and {row['sliding_area']:.3g} m^2 slide, and the sticking part gives by up to "
                                  f"{row['max_elastic_slip']:.3g} m")
        checks.append(Check(
            name=CHECK_CONTACT_FORCE, status="pass" if unbalanced <= CONTACT_FORCE_TOL else "fail", value=unbalanced, limit=CONTACT_FORCE_TOL,
            message=f"The forces on the two sides of every contact cancel to {unbalanced:.1e} of the largest force of that contact."))
        slid = largest["slip_over_edge"]
        text = f"The closed sides slid at most {slid:.3g} of an element edge along each other ({largest['max_slip']:.3g} m)."
        if slid > SLIP_WARN:
            text += (" Each point keeps the place it had on the other side at the start, so the stress beside the contact is wrong by a share of the "
                     "pressure that grows with the slide (measured at 0.03 of an edge: up to 3.5 %).")
        checks.append(Check(name=CHECK_CONTACT_SLIP, status="warn" if slid > SLIP_WARN else "pass", value=slid, limit=SLIP_WARN, message=text))
        if self.sliding.has_friction:
            checks += [self._stick_check(), self._sliding_check(steps, int(summary["increments"]))]
            self.notes += [check.message for check in checks[-2:] if check.status == "warn"]
            left = self._gap_moment(nl)
            if left:
                self.notes.append(left)

    def _curved(self, k: int) -> bool:
        """Whether the other side of contact ``k`` is curved."""
        normal = self.sliding.plans[k].points.normal
        return bool(np.linalg.norm(normal - normal.mean(axis=0), axis=1).max() > CURVED)

    def result(self, nl: NonlinearResult, *, completed: bool, stop_reason: str = "") -> ResultSet:
        """The ``ResultSet`` of a driver result, complete or stopped early."""
        mesh, study, plan = self.mesh, self.study, self.plan
        history = [r.to_dict() for r in nl.reports]
        good = [r for r in nl.reports if r.converged]
        reached = float(good[-1].load_factor) if good else self.start
        timeline, factors = self.timeline, [float(s.value) for s in nl.steps]
        stats = copy.deepcopy(getattr(self.solver, "stats", None) or {})  # of the run: ``_from_zero`` may solve once more
        used = stats.get("by_backend", {})
        main = max(used, key=used.get) if used else str(nl.summary.get("linear_solver", "")) or None
        solve_device = f"cuda:{stats['gpu_device']}" if "cudss" in used and stats.get("gpu_device") is not None else "cpu"
        element_device = str(nl.summary.get("element_device") or "cpu")
        on_gpu = "cudss" in used or element_device != "cpu"
        device = solve_device if solve_device != "cpu" else element_device
        for text in stats.get("notes", []):
            self.notes.append(f"linear solver: {text}")
        if nl.summary.get("element_device_note"):
            self.notes.append(f"element kernel: it ran on the CPU ({nl.summary['element_device_note']})")
        if nl.summary.get("tangents_through_host"):
            self.notes.append(f"linear solver: the card had no room to put the tangent together there, so {nl.summary['tangents_through_host']} time(s) it was "
                              "put together on the host: slower, with the same answer")
        if stats.get("gpu_unused") and study.solver.device != "cpu":
            self.notes.append(f"linear solver: the GPU was not used ({stats['gpu_unused']})")
        perturbed = _perturbed_pivots(stats)
        if perturbed is not None:
            self.notes.append(f"linear solver: {perturbed}")
        self.notes.append(_precision_text(study.solver.precision, stats))

        summary: dict[str, Any] = {
            "study_type": StudyType(study.type).value,
            "backend": "inhouse-gpu" if on_gpu else "inhouse-cpu",
            "n_nodes": mesh.n_nodes, "n_elements": mesh.n_tets, "n_dof": mesh.n_dof,
            "n_free": int(self.constraints.n_free) if self.constraints is not None else None,
            "completed": bool(completed), "load_factor": reached, "target": 1.0,
            "n_steps": len(nl.steps), "load_factors_reached": factors,
            "model": self.model, "large_deformation": self.model in FINITE_MODELS,
            "plasticity": self.model in PLASTIC_MODELS,
            "pressure": plan.pressure if any(isinstance(x, PressureLoad) for x in study.loads) else None,
            "thermal_strain": bool(self.loads is not None and self.loads.thermal_strain is not None),
            "increments": len(good), "cuts": len(nl.reports) - len(good),
            "iterations": int(sum(r.iterations for r in nl.reports)),
            "max_iterations": int(plan.controls.max_iterations),
            "increments_at_iteration_limit": [r.index for r in good if r.iterations >= plan.controls.max_iterations],
            "integration_points": int(plan.rule_points),
            "linear_solver": main, "linear_solves": stats or None, "element_device": element_device,
            "increment_history": history,
        }
        if timeline is not None:
            del summary["load_factors_reached"]
            summary.update({"target": timeline.duration, "duration": timeline.duration, "times": [timeline.time(f) for f in factors],
                            "load_histories": list(timeline.used), "tangent_refreshes": nl.summary.get("tangent_refreshes")})
        if self.continued is not None:
            summary["continued_from"] = dict(self.continued)
        if plan.ties:  # one entry per tie, as the tie builder measured it; empty when no contact needed one
            summary["ties"] = list(self.constraints.summary().get("ties", [])) if self.constraints is not None else []
            reduced = nl.summary.get("tie")  # what the driver made of them: its unknowns and its tangent
            if reduced:
                summary["tie"] = dict(reduced)
                self.notes.append(f"tie: {reduced['note']}")
        if not completed:
            summary.update({"stop_reason": stop_reason, "reached": reached, "reached_quantity": "load factor"} if timeline is None else
                           {"stop_reason": stop_reason, "reached": timeline.time(reached), "reached_quantity": "time"})
            # the state to go on from: on the last step, and where on the load path it is in the summary
            summary["restart"], why_not = keep_state(nl, model=self.model, rule_points=plan.rule_points, marks=self.marks(),
                                                     event=None if timeline is None else (StudyType(study.type).value, timeline.time(reached)),
                                                     first_increment=self._first_increment(good))
            self.notes.append(
                f"the last step is the state the run stopped in, at {self.at(reached)}: once this result is stored, a run of "
                f"this study on this mesh goes on from it with solver.extra['{RESTART_OPTION}'], the folder of the stored result"
                if summary["restart"] is not None else
                f"this stopped run cannot be continued with solver.extra['{RESTART_OPTION}']: {why_not}")

        if timeline is not None:  # only now: the state of a stopped run is known by its fraction of the event
            timeline.label(nl.steps)
        checks = _gate_checks(history, plan.controls.max_iterations)
        if nl.summary.get("arc_length"):
            self._path(nl, summary, checks, completed)
        passed_over = self._from_zero(good) if timeline is not None else None
        if passed_over is not None:
            checks.append(passed_over)
        restraint = self._restraint()
        if restraint is not None:
            checks.append(restraint)
        if nl.steps:
            last = nl.steps[-1]
            summary.update(_headline(mesh, last))
            if timeline is not None:
                summary.update(_peaks(nl.steps))
            # yielded material: the nodal stresses were limited to what the integration points hold (the driver did it)
            summary.update(summary_entries([s.meta.get("yield_limit") for s in nl.steps]))
            said = limit_text(summary.get("yield_limit") or {})
            if said:
                self.notes.append(said)
            if self.model in PLASTIC_MODELS and self.model not in FINITE_MODELS:
                checks.append(small_strain_check(float(summary["max_plastic_strain"])))
            event = None
            if timeline is None:
                applied = self.loads.applied(last.node_fields["displacement"], factors[-1])
            else:
                applied, *at_corners = self.loads.applied(last.node_fields["displacement"], [factors[-1], *timeline.corners])
                event = (factors[-1], [*at_corners, *(step.node_fields["reaction_force"] for step in nl.steps)])
            reaction = last.node_fields["reaction_force"]
            lo, hi = mesh.bbox()
            # moments are taken where the forces act: on the deformed shape when equilibrium is
            points = mesh.nodes + last.node_fields["displacement"] if self.model in FINITE_MODELS else mesh.nodes
            force, moment = applied.sum(axis=0), np.cross(points - 0.5 * (lo + hi), applied).sum(axis=0)
            summary.update({
                "applied_force": force.tolist(), "applied_moment": moment.tolist(),
                "applied_total": force.tolist(),
                "reaction_force": reaction.sum(axis=0).tolist(), "reaction_total": reaction.sum(axis=0).tolist(),
                "support_reactions": [row.tolist() for row in self.constraints.support_reactions(reaction)],
            })
            balance = _equilibrium_check(mesh, last, applied, self.model in FINITE_MODELS, event=event, scale=float(nl.state.force_scale or 0.0),
                                         residual=float(good[-1].residuals[-1]) if good and good[-1].residuals else 0.0)
            if balance is not None:
                checks.append(balance)

        if self.sliding is not None:
            self._contact(nl, summary, checks)

        used_stiffness = sorted(set(nl.summary.get("load_stiffness") or []))
        summary["load_stiffness"] = used_stiffness or None
        rubbing = self.sliding is not None and self.sliding.has_friction
        if rubbing:
            self.notes.append("friction is in the tangent in full: the most it can carry follows the pressure, so the tangent is unsymmetric and the linear "
                              "solver factors it as a general matrix, which takes about twice the memory")
        if not nl.summary.get("symmetric_tangent", True) and (not rubbing or "full" in used_stiffness):
            measured = [a for a in nl.summary.get("load_stiffness_asymmetry") or [] if a is not None]
            why = (f"it is not symmetric on this model (unsymmetric part {max(measured):.2g} of its largest entry: a "
                   "free edge of the loaded surface, or a pressure that varies over it)" if measured
                   else f"the owner set {plan.called('load_stiffness')} = 'full'")
            self.notes.append(f"the full load stiffness of the follower pressure is in the tangent ({why}): the tangent "
                              "is unsymmetric and the linear solver factors it as a general matrix")
        timings = {**{k: float(v) for k, v in nl.summary.get("timings", {}).items()}, **self.timings,
                   "total": time.perf_counter() - self.t0}
        ran = _factor_arithmetic(stats)
        provenance = Provenance(
            backend=summary["backend"], linear_solver=main, precision=(ran or {}).get("gpu" if main == "cudss" else "cpu", "fp64"), device=device,
            iterations=summary["iterations"],
            residual=float(good[-1].residuals[-1]) if good and good[-1].residuals else None,
            n_nodes=mesh.n_nodes, n_elements=mesh.n_tets, n_dof=mesh.n_dof,
            timings=timings, versions=_versions(), started=self.started, finished=_now(), notes=list(self.notes),
            # further fields (the model allows them)
            study_type=StudyType(study.type).value,
            residual_meaning="out-of-balance force of the last converged increment over the force scale",
            linear_residual_worst=_plain(stats.get("worst_residual")),
            precision_requested=study.solver.precision, factor_arithmetic=ran,
            solve_device=solve_device, element_device=element_device, threads=int(nl.summary.get("threads", 0)) or None,
            integration=study.solver.integration, load_degrees=_load_degrees(study), integration_points={"stiffness": plan.rule_points,
                                                                      "geometric": plan.rule_points},
            options=_plain({"model": self.model, "pressure": plan.pressure, "load_stiffness": plan.load_stiffness,
                            "load_stiffness_used": used_stiffness,
                            "controls": dataclasses.asdict(plan.controls),
                            **({"contact": {"method": CONTACT_METHOD, **plan.contact_options}} if self.sliding is not None else {})}),
            constraints=_plain(self.constraints.summary()) if self.constraints is not None else None,
        )
        return ResultSet(study=study.model_dump(mode="json"), steps=list(nl.steps), provenance=provenance,
                         summary=_plain(summary), checks=checks, assumptions=self.assumptions(provenance))

    def assumptions(self, provenance: Provenance | None = None) -> list[Assumption]:
        """The study's assumptions, with what ran and the load options of this run said where they differ from the defaults."""
        study, plan = self.study, self.plan
        try:
            from fea.studies.assumptions import collect_assumptions

            rows = list(collect_assumptions(study, mesh=self.mesh, materials=dict(self.materials), provenance=provenance))
        except (ImportError, AttributeError):
            rows = [Assumption(text=text, source="owner") for text in study.assumptions]
        has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
        if has_pressure and study.nonlinear.large_deformation and plan.pressure == PRESSURE_DEAD:
            rows = [a for a in rows if "follow the deformed surface" not in a.text]
            rows.append(Assumption(
                text="Pressures keep their original direction and area as the part deforms (dead loads), by the "
                     f"owner's option {plan.called('pressure')} = '{PRESSURE_DEAD}'; forces keep their original direction.",
                source="owner", topic="load"))
        if self.model in PLASTIC_MODELS:
            rows += [Assumption(text=text, source="default" if "no hardening curve" in text else "owner", topic="material")
                     for text in _yield_statements(self.materials)]
        if any(isinstance(load, FaceMoment) for load in (self.loads.turning if self.loads is not None else ())):
            rows.append(Assumption(
                text="A moment keeps its size and its direction in space while its faces turn: it does not turn with them. "
                     "It is spread over the faces, which stay free to warp (not a rigid plate).",
                source="default", topic="load"))
        return rows


def run_nonlinear_study(
    mesh: Mesh,
    study: StudySpec,
    materials: dict[int, Material],
    *,
    linear_solve: Callable[[Any, np.ndarray], np.ndarray] | None = None,
    progress: ProgressFn | None = None,
    cancel: Any = None,
    controls: NewtonControls | None = None,
    temperatures: Mapping[str, Any] | None = None,
) -> ResultSet:
    """Run a resolved ``nonlinear_static`` or ``quasi_static`` study on the in-house Newton driver and return its ``ResultSet``.

    ``materials`` maps body id to ``Material``. ``linear_solve(A, b)`` replaces the default solver (it is not
    closed here). ``progress(fraction, message)`` is called after each increment; ``cancel`` is a callable that
    returns true or raises ``JobCancelled``, or an event with ``is_set()``. ``controls`` are the starting Newton
    controls; the study's ``nl_`` options override them. ``temperatures`` holds, by result id, the nodal
    temperatures in K that the study's ``temperature_result`` loads name (``run_study`` reads them). Raises ``NotSupportedError`` for a study this path cannot
    run (see ``supported``) and ``ConvergenceError`` with ``partial`` (a ``ResultSet`` of the converged
    increments) and ``details["last_load_factor"]`` (``details["time_reached"]`` for an event) when the run stops before the full load.

    A study in which loads or supports name amplitudes, and every ``quasi_static`` study, runs as an event of ``transient.duration``
    seconds (``fea.nonlinear.timeline``). Its amplitudes, increments and output times are checked by one list that ``supported`` gives
    too: one problem keeps its own code (``amplitude_order``, ``bad_increments``, ``no_transient`` and the others).

    With ``solver.extra["nl_restart_from"]`` the run goes on from the state of a stopped run of this study on this
    mesh, read from the folder of its stored result; a result that is not there or does not fit is refused with one of
    the codes of ``fea.nonlinear.restart`` before anything is solved.

    With ``solver.extra["nl_tie_method"]`` bonded contacts between separate meshes are tied
    (``fea.fem.ties.build_tied_constraints``). A tie that cannot be built is raised with the code of the tie builder
    (``tie_faces_apart``, ``tie_shift_large_rotation``, ``tie_option_invalid`` and the others) when it is all that
    stands in the way; ``summary["ties"]`` holds what was tied. The tie plan is one of the inputs a continued run must
    share with the run it goes on from.

    With ``solver.extra["nl_contact_method"] = "stiffness"`` contacts without and with friction are solved (``fea.nonlinear.contact``). A contact
    that cannot be is raised with its own code (``contact_self``, ``contact_free_motion``, ``contact_option`` and the others) when the contacts
    are all that stands in the way. A run that loses a body which contact alone holds, needs more friction than there is, slides too far or
    closes a gap from the end of its reach stops with ``contact_lost``, ``contact_slides``, ``contact_slid_too_far`` or
    ``contact_reach_too_small`` and keeps what it reached in ``partial``.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    if not is_resolved(study):
        raise InputError("the study still has selectors that are not resolved to ids", code="study_not_resolved",
                         hint="resolve it against the geometry first: fea.core.study.resolve_study")
    problems, plan = _problems(study, mesh, materials, controls)
    if problems:
        raise _refusal(problems, plan)

    run = _Run(mesh, study, materials, plan)
    t_ties = 0.0
    if plan.ties:  # the tie plan is one of the inputs a continued run must share: the map is built before a state is read
        t0 = time.perf_counter()
        run.hold()
        t_ties = time.perf_counter() - t0
    run.notes += run.contact_notes()
    state = run.continue_from(plan.restart_from) if plan.restart_from is not None else None
    if progress is not None:
        progress(0.0, "assembling loads and supports")
    t0 = time.perf_counter()
    if run.timeline is None:
        run.loads = _loads(mesh, study, materials, plan, temperatures)
    else:
        run.loads = _event_loads(mesh, run.timeline, materials, plan, temperatures)
    run.hold()
    history = None if run.timeline is None else run.timeline.history(run.loads)
    run.timings["setup"] = time.perf_counter() - t0 + t_ties

    own_solver = linear_solve is None
    solver = linear_solve
    if own_solver:
        solver = SessionSolve(threads=plan.controls.threads, device=study.solver.device,
                              backend=study.solver.linear_solver or "auto", gpu_precision=_gpu_precision(study.solver.precision))
    run.solver = solver

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(PROGRESS_SETUP + (PROGRESS_SOLVE_END - PROGRESS_SETUP) * float(fraction), message)

    try:
        try:
            outcome = solve_nonlinear(
                mesh, materials, f_ext=run.loads.dead, constraints=run.constraints, model=run.model,
                options=run.options, linear_solve=solver, progress=report, cancel=_cancel_fn(cancel),
                controls=plan.controls, follower=run.loads.turning,
                thermal_strain=run.loads.thermal_strain if history is None else None,
                initial_state=state, resume=state is not None, history=history, contact=run.sliding)
        except ConvergenceError as exc:
            run.stopped(exc)
            partial = getattr(exc, "partial", None)
            if isinstance(partial, NonlinearResult):
                exc.nonlinear_result = partial
                exc.partial = run.result(partial, completed=False, stop_reason=exc.message)
                exc.details["completed"] = False
                exc.details["increments_converged"] = int(exc.partial.summary["increments"])
            raise
        if progress is not None:
            progress(PROGRESS_SOLVE_END, "building the result")
        return run.result(outcome, completed=True)
    finally:
        if own_solver:
            solver.close()
