"""Run a ``nonlinear_static`` study on the in-house Newton driver, from the study contract to a ``ResultSet``.

``supported(study)`` says whether this path can run a study and, when it cannot, why in plain words; it
refuses rather than approximates. ``run_nonlinear_study`` maps the contract onto ``solve_nonlinear``:

* loads: forces, gravity and (small deformation) pressures and moments are dead loads from
  ``fea.fem.loads.assemble_loads``; with ``large_deformation`` a pressure follows the deformed surface
  (``fea.nonlinear.follower``) and a moment keeps its size and direction in space while its faces turn
  (``fea.nonlinear.moment``), and the load stiffness of both joins the tangent; ``TemperatureChange``,
  ``LinearTemperature`` and ``TemperatureFromResult`` are thermal strains inside the element kernels. Every load and every prescribed displacement
  grows together with the load factor, from 0 to 1;
* supports: ``fea.fem.constraints.build_constraints`` (fixed, prescribed, frictionless on any plane, edges);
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

Arc-length continuation (``nonlinear.arc_length: true``, see ``fea.nonlinear.arclength``) follows the equilibrium path
through a limit load: snap-through, buckling, plastic collapse. The load factor is then an unknown; the summary
holds ``load_factor_history`` (every increment, limit and bifurcation points marked), ``critical_points``,
``limit_load_factor`` and ``path_end`` ("full_load", or "increments" / "displacement" for a trace that the
options ``nl_arc_increments`` or ``nl_arc_stop_displacement`` end, whose last state is then not the full load
and whose ``nonlinear_converged`` gate says so with a warning).

A run that stops before the full load (a limit load, most often) raises the driver's ``ConvergenceError``;
its hint offers the arc-length option when the run was load controlled.
Nothing converged is lost: ``error.partial`` is the ``ResultSet`` of the converged increments
(``summary["completed"]`` is false), ``error.details["last_load_factor"]`` the last converged load factor, and
``error.nonlinear_result`` the driver's own ``NonlinearResult`` with the state to restart from.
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

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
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
from fea.nonlinear.driver import ARC_BRANCHES, NewtonControls, NonlinearResult, solve_nonlinear
from fea.nonlinear.extras import EXTRA_OPTIONS
from fea.nonlinear.follower import LOAD_STIFFNESS, LOAD_STIFFNESS_MODES, FollowerPressure
from fea.nonlinear.gpu_element import ELEMENT_DEVICES
from fea.nonlinear.linsolve import GPU_PRECISIONS, REFUSED_BACKENDS, SESSION_BACKENDS, SessionSolve
from fea.nonlinear.models import AUTO, FINITE_MODELS, MODELS, PLASTIC_MODELS, has_yield_data, resolve_model
from fea.nonlinear.moment import FaceMoment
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
    if not plan.controls.arc_length:
        given = sorted(OPTION_PREFIX + name for name in changes if name.startswith("arc_"))
        if given:
            plan.problems.append(f"{', '.join(given)} only apply to arc-length continuation: set nonlinear.arc_length to true")

    has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
    if plan.model in MODELS and has_pressure and plan.pressure == PRESSURE_FOLLOWER and plan.model not in FINITE_MODELS:
        plan.problems.append(f"{OPTION_PREFIX}model = '{plan.model}' is a small-deformation model and cannot carry a "
                             "follower pressure")
    if has_pressure and large and plan.pressure == PRESSURE_DEAD:
        plan.notes.append(f"pressure loads keep their original direction and area (dead loads) although large "
                          f"deformation is on: the owner set {plan.called('pressure')} = '{PRESSURE_DEAD}'")
    return plan


# --------------------------------------------------------------------------------------- what can run
def _contact_problems(study: StudySpec, mesh: Mesh | None) -> list[str]:
    """Contacts the solver cannot honour. A bonded contact between faces that share their nodes needs nothing."""
    out = []
    for index, contact in enumerate(study.contacts):
        if contact.kind != "bonded":
            out.append(f"contact {index} is {contact.kind}: the in-house nonlinear solver has no contact")
            continue
        if mesh is None or getattr(contact.faces_a, "by", "") != "id" or getattr(contact.faces_b, "by", "") != "id":
            continue  # judged again with the mesh when the study runs
        a = mesh.face_nodes(list(contact.faces_a.ids))
        b = mesh.face_nodes(list(contact.faces_b.ids))
        common, smaller = int(np.intersect1d(a, b).size), int(min(a.size, b.size))
        if common < smaller:
            out.append(f"bonded contact {index} joins faces that do not share their nodes ({common} of {smaller} are "
                       "common): the in-house nonlinear solver has no tie between separate meshes")
    return out


def _problems(study: StudySpec, mesh: Mesh | None, materials: Mapping[int, Material] | None,
              controls: NewtonControls | None) -> tuple[list[str], Plan]:
    plan = plan_study(study, controls)
    out: list[str] = []
    if StudyType(study.type) is not StudyType.NONLINEAR_STATIC:
        out.append(f"it runs nonlinear_static studies and this is a {StudyType(study.type).value} study")
    out += [f"it cannot use {text}" for name, text in added_inputs(study).items() if name not in HANDLED]
    out += _contact_problems(study, mesh)
    for index, support in enumerate(study.supports):
        if not isinstance(support, _SUPPORT_KINDS):
            out.append(f"support {index} of kind '{getattr(support, 'kind', type(support).__name__)}' is not available")
    for index, load in enumerate(study.loads):
        if not isinstance(load, _LOAD_KINDS):
            out.append(f"load {index} of kind '{getattr(load, 'kind', type(load).__name__)}' is not available")
    named = sorted({item.amplitude for item in (*study.supports, *study.loads) if getattr(item, "amplitude", None)})
    if named:
        out.append(f"the load history {', '.join(repr(n) for n in named)} is named by a load or support: this solver "
                   "grows every load and prescribed displacement together with one load factor from 0 to 1")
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


def supported(study: StudySpec, *, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None,
              controls: NewtonControls | None = None) -> tuple[bool, str]:
    """Whether the in-house nonlinear solver can run this study, and the plain-words reason when it cannot.

    With the study alone the answer covers what the study itself says. ``mesh`` and ``materials`` add what
    only they can tell (a bonded contact between faces that do not share nodes, a body without a material or
    without a thermal expansion coefficient); ``run_nonlinear_study`` asks again with both.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    problems, _ = _problems(study, mesh, materials, controls)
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


def _loads(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan,
           temperatures: Mapping[str, Any] | None = None) -> _Loads:
    from fea.fem.loads import (
        assemble_loads,
        selector_ids,
        temperature_change_field,
        uniform_temperature_change,
    )

    follow = plan.pressure == PRESSURE_FOLLOWER
    # equilibrium on the deformed shape: a small-deformation model named by nl_model keeps the undeformed one
    turn = bool(study.nonlinear.large_deformation) and (plan.model == AUTO or plan.model in FINITE_MODELS)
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


# --------------------------------------------------------------------------------------- checks and summary
def _equilibrium_check(mesh: Mesh, step: ResultStep, applied: np.ndarray, deformed: bool) -> Check | None:
    """Applied loads against support reactions at one step: force, and moment about the part's centre.

    With large deformation the moments are taken on the deformed shape, where the balance holds.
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
    check = equilibrium_gate(load, reacted, reference_magnitude=load_size if load_size > 0.0 else reacted_size,
                             length_scale=float(np.linalg.norm(hi - lo)))
    details = {"applied_force": load[:3].tolist(), "applied_moment": load[3:].tolist(),
               "reaction_force": reacted[:3].tolist(), "reaction_moment": reacted[3:].tolist(),
               "moment_about": about.tolist(), "load_factor": float(step.value),
               "taken_on": "the deformed shape" if deformed else "the undeformed shape"}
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


# --------------------------------------------------------------------------------------- the run
class _Run:
    """One study run: what was set up, and how its driver result becomes a ``ResultSet``."""

    def __init__(self, mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan):
        self.mesh, self.study, self.materials, self.plan = mesh, study, materials, plan
        self.started, self.t0 = _now(), time.perf_counter()
        self.notes: list[str] = list(plan.notes)
        self.timings: dict[str, float] = {}
        self.model = resolve_model(plan.model, study.nonlinear, materials)
        if self.model in PLASTIC_MODELS:
            self.notes += _yield_statements(materials)
        self.loads: _Loads | None = None
        self.constraints: Any = None
        self.solver: Any = None

    def _path(self, nl: NonlinearResult, summary: dict[str, Any], checks: list[Check], completed: bool) -> None:
        """Add what an arc-length run found to the summary and the notes; grade a trace that ends away from the full load."""
        keys = ("arc_method", "path_end", "full_load_reached", "load_factor_history", "critical_points",
                "limit_load_factor", "bifurcation_between", "bifurcation_load_factor", "shifted_solves")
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
        reached = float(good[-1].load_factor) if good else 0.0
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
        self.notes.append(_precision_text(study.solver.precision, stats))

        summary: dict[str, Any] = {
            "study_type": StudyType.NONLINEAR_STATIC.value,
            "backend": "inhouse-gpu" if on_gpu else "inhouse-cpu",
            "n_nodes": mesh.n_nodes, "n_elements": mesh.n_tets, "n_dof": mesh.n_dof,
            "n_free": int(self.constraints.n_free) if self.constraints is not None else None,
            "completed": bool(completed), "load_factor": reached, "target": 1.0,
            "n_steps": len(nl.steps), "load_factors_reached": [float(s.value) for s in nl.steps],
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
        if not completed:
            summary.update({"stop_reason": stop_reason, "reached": reached, "reached_quantity": "load factor"})

        checks = _gate_checks(history, plan.controls.max_iterations)
        if nl.summary.get("arc_length"):
            self._path(nl, summary, checks, completed)
        restraint = _restraint_check(self.constraints) if self.constraints is not None else None
        if restraint is not None:
            checks.append(restraint)
        if nl.steps:
            last = nl.steps[-1]
            summary.update(_headline(mesh, last))
            # yielded material: the nodal stresses were limited to what the integration points hold (the driver did it)
            summary.update(summary_entries([s.meta.get("yield_limit") for s in nl.steps]))
            said = limit_text(summary.get("yield_limit") or {})
            if said:
                self.notes.append(said)
            if self.model in PLASTIC_MODELS and self.model not in FINITE_MODELS:
                checks.append(small_strain_check(float(summary["max_plastic_strain"])))
            applied = self.loads.applied(last.node_fields["displacement"], float(last.value))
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
            balance = _equilibrium_check(mesh, last, applied, self.model in FINITE_MODELS)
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
            study_type=StudyType.NONLINEAR_STATIC.value,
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
    """Run a resolved ``nonlinear_static`` study on the in-house Newton driver and return its ``ResultSet``.

    ``materials`` maps body id to ``Material``. ``linear_solve(A, b)`` replaces the default solver (it is not
    closed here). ``progress(fraction, message)`` is called after each increment; ``cancel`` is a callable that
    returns true or raises ``JobCancelled``, or an event with ``is_set()``. ``controls`` are the starting Newton
    controls; the study's ``nl_`` options override them. ``temperatures`` holds, by result id, the nodal
    temperatures in K that the study's ``temperature_result`` loads name (``run_study`` reads them). Raises ``NotSupportedError`` for a study this path cannot
    run (see ``supported``) and ``ConvergenceError`` with ``partial`` (a ``ResultSet`` of the converged
    increments) and ``details["last_load_factor"]`` when the run stops before the full load.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    if not is_resolved(study):
        raise InputError("the study still has selectors that are not resolved to ids", code="study_not_resolved",
                         hint="resolve it against the geometry first: fea.core.study.resolve_study")
    problems, plan = _problems(study, mesh, materials, controls)
    if problems:
        raise NotSupportedError(
            "the in-house nonlinear solver does not cover this study: " + "; ".join(problems),
            code="nonlinear_study_not_supported", hint="change the study as the message says, or use backend 'ccx'",
            details={"reasons": problems})
    from fea.fem.constraints import build_constraints

    run = _Run(mesh, study, materials, plan)
    if study.contacts:
        run.notes.append(f"{len(study.contacts)} bonded contact(s) join faces that share their nodes: the bodies are "
                         "already one mesh there, so nothing was added")
    if progress is not None:
        progress(0.0, "assembling loads and supports")
    t0 = time.perf_counter()
    run.loads = _loads(mesh, study, materials, plan, temperatures)
    run.constraints = build_constraints(mesh, study, require_restraint=True)
    run.timings["setup"] = time.perf_counter() - t0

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
                options=study.nonlinear, linear_solve=solver, progress=report, cancel=_cancel_fn(cancel),
                controls=plan.controls, follower=run.loads.turning, thermal_strain=run.loads.thermal_strain)
        except ConvergenceError as exc:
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
