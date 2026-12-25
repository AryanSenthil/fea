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
stopped in, with the plastic strain tensor at the integration points for a plastic model, and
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
from fea.nonlinear.extras import EXTRA_OPTIONS, RESTART_OPTION, TIE_OPTION, TIE_PREFIX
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
CHECK_RESTRAINT = "rigid_body_restraint"
#: ``NewtonControls`` fields without a default value that take a whole number (the others take a positive number).
_WHOLE_NUMBER_FIELDS = frozenset({"arc_increments"})
#: Name of the gate that says whether the run reached the requested load (``fea.studies.gates.NL_CONVERGED``).
GATE_CONVERGED = "nonlinear_converged"
#: Code with which the tie builder refuses a gap that varies over a joint of bodies that turn (``fea.fem.ties``).
TIE_LARGE_ROTATION = "tie_shift_large_rotation"
#: The study types this path runs.
STUDY_TYPES = (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC)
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
    event_error: FeaError | None = None  # the first thing wrong with the time axis of an event (``fea.nonlinear.timeline``)
    notes: list[str] = dataclasses.field(default_factory=list)
    problems: list[str] = dataclasses.field(default_factory=list)  # why the study cannot run; empty when it can
    typed: set[str] = dataclasses.field(default_factory=set)  # controls that came as fields of ``NonlinearOptions``

    def called(self, name: str) -> str:
        """A control as the study gave it: the field of ``NonlinearOptions``, or the older key."""
        return f"nonlinear.{name}" if name in self.typed else OPTION_PREFIX + name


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

    has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
    if plan.model in MODELS and has_pressure and plan.pressure == PRESSURE_FOLLOWER and plan.model not in FINITE_MODELS:
        plan.problems.append(f"{OPTION_PREFIX}model = '{plan.model}' is a small-deformation model and cannot carry a "
                             "follower pressure")
    if has_pressure and large and plan.pressure == PRESSURE_DEAD:
        plan.notes.append(f"pressure loads keep their original direction and area (dead loads) although large "
                          f"deformation is on: the owner set {plan.called('pressure')} = '{PRESSURE_DEAD}'")
    return plan


# --------------------------------------------------------------------------------------- what can run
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
    problem = tie_builder.unsupported(asked, mesh if is_resolved(asked) else None)
    if problem is not None:
        if named and problem.code == TIE_LARGE_ROTATION:  # the builder's hint names the field that is off already
            problem = dataclasses.replace(problem, hint=(
                f"make the two faces parallel in the CAD model, or use a small-deformation model ({OPTION_PREFIX}model 'linear_elastic' or "
                f"'j2_small') if the rotations are small: {OPTION_PREFIX}model '{plan.model}' follows large rotations also with "
                "nonlinear.large_deformation false"))
        plan.tie_error = problem.error()
        out.append(f"{problem.reason} ({problem.hint})")
    elif not out and plan.controls.arc_length and mesh is not None and is_resolved(asked):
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
    if StudyType(study.type) not in STUDY_TYPES:
        out.append(f"it runs nonlinear_static studies and quasi_static events, and this is a {StudyType(study.type).value} study")
    out += [f"it cannot use {text}" for name, text in added_inputs(study).items() if name not in HANDLED]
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
    and so does a tie that cannot be built, or a time axis that cannot be followed, when it is all that stands in the way."""
    if plan.restart_error is not None:
        plan.restart_error.details["reasons"] = problems
        return plan.restart_error
    if plan.tie_error is not None and len(problems) == 1:  # the one problem is the tie's
        plan.tie_error.details["reasons"] = problems
        return plan.tie_error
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
    arc-length control it is also a "no" when the tied nodes follow a face with a prescribed displacement.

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
                       event: tuple[float, list[np.ndarray]] | None = None) -> Check | None:
    """Applied loads against support reactions at one step: force, and moment about the part's centre.

    With large deformation the moments are taken on the deformed shape, where the balance holds. ``event`` is the fraction of the event
    at this step, and the nodal forces of the event to measure by: the loads at every corner of the histories and the reactions of every kept
    step. An unloaded part has round-off loads and round-off reactions, and their ratio says nothing.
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
    reference = load_size if load_size > 0.0 else reacted_size
    if event is not None:
        reference = max(load_size, reacted_size, *(nodal_resultant(points, force, about)[1] for force in event[1]))
    check = equilibrium_gate(load, reacted, reference_magnitude=reference,
                             length_scale=float(np.linalg.norm(hi - lo)))
    details = {"applied_force": load[:3].tolist(), "applied_moment": load[3:].tolist(),
               "reaction_force": reacted[:3].tolist(), "reaction_moment": reacted[3:].tolist(),
               "moment_about": about.tolist(), "load_factor": float(step.value) if event is None else event[0],
               "taken_on": "the deformed shape" if deformed else "the undeformed shape"}
    if event is not None:
        details.update({"time": float(step.value), "reference": reference})
    return check.model_copy(update={"details": _plain(details)})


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
        #: Load factor the run starts at, and what it went on from: 0 and nothing, unless a stopped run is continued.
        self.start = 0.0
        self.continued: dict[str, Any] | None = None

    def hold(self) -> Any:
        """The map of the supports, built once; with the ties of the study when it asks for them (``nl_tie_method``)."""
        if self.constraints is None:
            if self.timeline is not None:
                self.constraints = self.timeline.hold(self.mesh, self._tied_at if self.plan.ties else None)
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

    def tie_reports(self) -> list[Any]:
        """The reports of the tie builder, one per tie that was built; empty without a tie."""
        return list(getattr(self.constraints, "reports", None) or ())

    def contact_notes(self) -> list[str]:
        """What became of the bonded contacts of the study, for the notes of the run."""
        reports = self.tie_reports()
        shared = len(self.study.contacts) - len(reports)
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
        return out

    def marks(self) -> dict[str, str]:
        """The marks of the inputs that a run going on from this one must share (``fea.nonlinear.restart``).

        A run that ties bonded contacts has its tie plan among them, so its map is built here if it was not yet.
        """
        bodies = {int(b) for b in self.mesh.body_ids()}
        return input_marks(self.study, {b: m for b, m in self.materials.items() if int(b) in bodies},
                           _load_rules(self.study, self.plan), tie_marks(self.hold()) if self.plan.ties else None,
                           self.timeline.marks() if self.timeline is not None else None)

    def at(self, factor: float) -> str:
        """Where on the way the run is, in words: the load factor, or the time of an event."""
        return f"load factor {factor:.6g}" if self.timeline is None else f"time {self.timeline.time(factor):.6g} s"

    def stopped(self, exc: ConvergenceError) -> None:
        """Say in the error of an event at which time it stopped; the driver knows only the fraction."""
        if self.timeline is None:
            return
        fraction = float(exc.details.pop("last_load_factor", self.start))
        seconds = self.timeline.time(fraction)
        exc.details.update({"time_reached": seconds, "event_fraction": fraction, "duration": self.timeline.duration})
        exc.message = f"{exc.message} (the last converged state is at {seconds:.6g} s of the {self.timeline.duration:.6g} s of the event)"
        exc.args = (exc.message,)

    def continue_from(self, where: str) -> NonlinearState:
        """Read the state of the stopped run stored in the folder ``where`` and note that this run goes on from it."""
        state, about = read_state(where, self.mesh, model=self.model, rule_points=self.plan.rule_points, marks=self.marks(),
                                  study_type=StudyType(self.study.type).value)
        self.start, self.continued = float(state.load_factor), about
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

    def _from_zero(self, good: list[Any]) -> Check | None:
        """Say which factors are smaller at the end of the first increment than at time zero: that value is never applied. A
        warning where the material yields, because what a load leaves behind then depends on its largest value."""
        timeline = self.timeline
        if self.continued is None and not good:
            return None
        # a continued run does not know where the first increment of the stopped one ended: this is the latest it can be
        first = min(self.start, timeline.first_end()) if self.continued is not None else float(good[0].load_factor)
        missed = timeline.passed_over(first)
        if not missed:
            return None
        seconds, at = timeline.time(first), "at the latest" if self.continued is not None else "in this run"
        text = (f"The part is unloaded at time 0 and the first state solved is the end of the first increment ({seconds:.6g} s {at}). A factor that "
                "falls from time 0 is therefore never applied at its value there: "
                + ", ".join(f"{path} has {start:.6g} at time 0 and {end:.6g} at {seconds:.6g} s" for path, (start, end) in missed.items()))
        self.notes.append(text)
        if self.model not in PLASTIC_MODELS:
            return None
        return Check(
            name="load_at_time_zero", status="warn", details={"first_increment_ends": seconds, "factors": {k: list(v) for k, v in missed.items()}},
            message=f"{text}. With plasticity the end state depends on that, and so on the size of the first increment. Let the factor rise "
                    "from zero over a short time, with a point at its largest value")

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

    def result(self, nl: NonlinearResult, *, completed: bool, stop_reason: str = "") -> ResultSet:
        """The ``ResultSet`` of a driver result, complete or stopped early."""
        mesh, study, plan = self.mesh, self.study, self.plan
        history = [r.to_dict() for r in nl.reports]
        good = [r for r in nl.reports if r.converged]
        reached = float(good[-1].load_factor) if good else self.start
        timeline, factors = self.timeline, [float(s.value) for s in nl.steps]
        stats = getattr(self.solver, "stats", None) or {}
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
                                                     event=None if timeline is None else (StudyType(study.type).value, timeline.time(reached)))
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
        restraint = _restraint_check(self.constraints) if self.constraints is not None else None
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
            balance = _equilibrium_check(mesh, last, applied, self.model in FINITE_MODELS, event=event)
            if balance is not None:
                checks.append(balance)

        used_stiffness = sorted(set(nl.summary.get("load_stiffness") or []))
        summary["load_stiffness"] = used_stiffness or None
        if not nl.summary.get("symmetric_tangent", True):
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
                            "controls": dataclasses.asdict(plan.controls)}),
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
                initial_state=state, resume=state is not None, history=history)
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
