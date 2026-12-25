"""How a study maps onto the explicit engine: its options, what stands in the way, and the engine inputs.

``plan_study`` reads a ``StudySpec`` (and, when given, its mesh and materials) and returns a ``Plan``. Nothing
here runs the engine.

Start velocities (``study.initial_velocity``, with rotation), rigid walls (``study.rigid_walls``), general contact
(``study.general_contact``) and the way a pressure turns (``study.nonlinear.pressure``) are fields of the study. Each
also has an older ``solver.extra`` key below; the field is used when it is set, and giving both is refused.
Everything the study contract cannot say is read from ``study.solver.extra`` under keys that start with ``explicit_``
(``fea.explicit.extras.EXTRA_OPTIONS`` lists them with their defaults and one line each):

``explicit_initial_velocity``
    ``[vx, vy, vz]`` in m/s for every body, or a mapping ``{body id: [vx, vy, vz]}`` (bodies not named start at
    rest). Default: the model starts at rest. Bodies that share nodes must start with the same velocity.
``explicit_material_model``
    ``"auto"``, one of ``fea.explicit.options.MATERIAL_MODELS``, or a mapping ``{body id: name}``. ``"auto"``
    follows ``study.nonlinear``: with large deformation a body is ``j2`` when plasticity is on and its material
    has a yield strength or a plastic curve, else ``neo_hookean``; without large deformation it is ``linear``.
``explicit_mass_scaling_dt``
    Time step in s that mass scaling raises small elements to. Default: none in a dynamic event; in a
    quasi-static event the duration over ``explicit_quasi_static_steps``.
``explicit_quasi_static_steps``
    Time steps a quasi-static event should take when no mass-scaling step is named (default ``QUASI_STATIC_STEPS``).
``explicit_body_acceleration``
    A list of ``{"acceleration": [ax, ay, az], "amplitude": name or null}``: accelerations in m/s^2 that act on
    every body like gravity (a force per unit mass), each with its own history. They add to the gravity loads.
    For a part on a shaken base, in the frame of the base, give minus the acceleration of the base.
``explicit_pressure``
    Older name of ``nonlinear.pressure``. Not set (``"auto"``): with large deformation a pressure follows the
    surface (it stays normal to the deformed faces and acts on their deformed area), without it the pressure is a
    dead load. ``"dead"`` keeps the original direction and area although large deformation is on. ``"follower"``
    is the default of large deformation said aloud; without large deformation it is refused.
``explicit_dt_safety``, ``explicit_bulk_viscosity`` (``[linear, quadratic]``), ``explicit_energy_balance_limit``,
``explicit_energy_interval`` (s), ``explicit_store_ip_fields``, ``explicit_peak_stress``, ``explicit_max_chunk_steps``
    The fields of ``ExplicitOptions`` with the same names. Without ``explicit_energy_interval`` the energies are
    recorded about ``DEFAULT_ENERGY_RECORDS`` times over the event, fewer when the event has few time steps.

``explicit_rigid_walls``, ``explicit_general_contact`` and the ``explicit_contact_...`` keys
    Contact: rigid planes, contact of every outer face with every other, and the settings of the contact
    module. Their forms are in ``fea.explicit.study_contact``. Contact pairs come from ``study.contacts``.

An unknown ``explicit_`` key is an error; keys with another prefix belong to other engines and are left alone.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Displacement,
    EdgeDisplacement,
    Fixed,
    ForceLoad,
    Frictionless,
    Gravity,
    LinearTemperature,
    MomentLoad,
    PressureLoad,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
    added_inputs,
    is_resolved,
)
from fea.explicit.extras import EXTRA_OPTIONS, default_of
from fea.explicit.options import (
    MATERIAL_MODELS,
    ExplicitOptions,
    FaceMoment,
    FacePressure,
    NodalLoad,
    PrescribedMotion,
    SlidingPlane,
    ThermalStrain,
)
from fea.explicit.study_contact import (
    CONTACT_DEFAULTS,
    CONTACT_ENERGY_RECORDS,
    GENERAL_KEY,
    WALLS_KEY,
    check_contact_option,
    given_as,
    has_contact,
    mesh_problems,
    part_labels,
    parts_without_contact,
    study_notes,
    study_problems,
)
from fea.fem.loads import (
    amplitude_factor,
    assemble_loads,
    find_amplitude,
    initial_velocity_field,
    selector_ids,
    temperature_change_field,
    uniform_temperature_change,
)
from fea.fem.shape import tet10_shape, tet_rule

log = logging.getLogger(__name__)

#: Prefix of the keys in ``study.solver.extra`` that this adapter reads.
OPTION_PREFIX = "explicit_"
AUTO = "auto"
PRESSURE_DEAD = "dead"
PRESSURE_FOLLOWER = "follower"
#: Loads that give temperatures, which the engine turns into thermal strain. Those of a stored result come to the
#: runner as nodal temperatures by result id (``run_explicit_study(..., temperatures=...)``).
TEMPERATURE_LOADS = (TemperatureChange, LinearTemperature, TemperatureFromResult)
#: Study types the engine runs.
EVENT_TYPES = (StudyType.DYNAMIC, StudyType.QUASI_STATIC)
#: Output steps over the event when the study gives no output interval (the step at time zero comes on top).
DEFAULT_OUTPUT_STEPS = 20
#: Energy records over the event when ``explicit_energy_interval`` is not given. They do not shorten the time
#: steps of a short event by more than a tenth: records nearer than ``DEFAULT_ENERGY_MIN_STEPS`` steps are passed over.
DEFAULT_ENERGY_RECORDS = 200
DEFAULT_ENERGY_MIN_STEPS = 10
#: Time steps of a quasi-static event when no mass-scaling step is named: the mass of every element is raised
#: until the event takes about this many steps. Whether that is slow enough is judged after the run, by the
#: share of kinetic energy.
QUASI_STATIC_STEPS = default_of("explicit_quasi_static_steps")
#: Host memory the output steps may take, in bytes, and the float64 values stored per node and step.
MAX_OUTPUT_BYTES = 8.0e9
OUTPUT_VALUES_PER_NODE = 19
#: A frictionless face counts as square to an axis when the other two components of its unit normal are below this.
AXIS_ALIGNED_TOL = 1.0e-9

#: Every key this adapter reads from ``study.solver.extra``, with its default (``fea.explicit.extras`` says what each does).
EXTRA_DEFAULTS: dict[str, Any] = {**{name: default for name, (default, _) in EXTRA_OPTIONS.items()}, **CONTACT_DEFAULTS}

#: Why the third value of ``solver.precision`` does nothing in an event.
NO_EMULATED = ("solver.precision 'emulated' is not available for an event (it is an arithmetic of the GPU's linear solver, and an explicit run "
               "solves no linear system)")

VELOCITY_KEY = "explicit_initial_velocity"
PRESSURE_KEY = "explicit_pressure"
#: Study fields this adapter reads and the older ``solver.extra`` key that said the same.
FIELD_KEYS = {"initial_velocity": VELOCITY_KEY, "rigid_walls": WALLS_KEY, "general_contact": GENERAL_KEY, "nonlinear.pressure": PRESSURE_KEY}

#: Supports and loads this adapter reads.
SUPPORTS = (Fixed, Displacement, EdgeDisplacement, Frictionless)
SURFACE_LOADS = (ForceLoad, MomentLoad, PressureLoad)

History = Callable[[float], float]


@dataclasses.dataclass(frozen=True)
class Problem:
    """One reason a study cannot run here. ``setup_error``: the study itself is wrong, on any engine."""

    code: str
    reason: str
    hint: str = ""
    setup_error: bool = False


@dataclasses.dataclass
class Plan:
    """How a study will be run on the explicit engine, what was noted, and what stands in the way."""

    options: dict[str, Any]  # every ``explicit_`` option with its checked value
    problems: list[Problem] = dataclasses.field(default_factory=list)  # empty when the study can run
    notes: list[str] = dataclasses.field(default_factory=list)
    quasi_static: bool = False
    duration: float = 0.0  # s
    output_interval: float = 0.0  # s
    energy_interval: float = 0.0  # s
    mass_scaling_dt: float | None = None  # s
    dtype: str = "float32"
    device: str | None = None  # None: the configured card (Warp's CPU device when GPU use is switched off)
    pressure: str = PRESSURE_DEAD  # what a pressure load does: "follower" (it follows the deformed surface) or "dead"
    models: dict[int, str] | None = None  # body id -> material model; known once the materials are
    #: the moment loads (their place in ``study.loads``) whose forces are worked out on the deformed faces, so that the
    #: moment keeps its size and direction while they turn; the others are nodal forces that stay as they are at the
    #: start. Known once the mesh and the materials are.
    deformed_moments: tuple[int, ...] = ()
    #: the loads (their place in ``study.loads``) that give temperatures: the bodies strain by their expansion
    #: coefficient times the change from the stress-free temperature
    temperature_loads: tuple[int, ...] = ()
    fixed_dofs: np.ndarray | None = None  # known once the mesh is
    prescribed: list[PrescribedMotion] | None = None
    #: frictionless supports on faces that are inclined to the axes: their nodes slide in the plane of the face
    sliding: list[SlidingPlane] | None = None
    initial_velocity: np.ndarray | None = None  # (n_nodes, 3) m/s, or None for a start at rest
    parts: list[list[int]] | None = None  # body ids of each group of elements that shares no node with the others
    contact: bool = False  # the run has contact pairs, general contact or rigid walls
    #: pairs of parts (body ids of each) that nothing keeps apart: every pair of parts when the run has no contact
    parts_apart: list[list[list[int]]] | None = None
    node_part: np.ndarray | None = None  # the group (index into ``parts``) of every node


def option_names() -> list[str]:
    """Every key this adapter reads from ``study.solver.extra``."""
    return sorted(EXTRA_DEFAULTS)


# ------------------------------------------------------------------------------------------ option values
def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(_is_number(x) for x in value):
        return (float(value[0]), float(value[1]), float(value[2]))
    return None


def _body_id(key: Any) -> int | None:
    """A body id from a mapping key: JSON turns the keys of a mapping into text."""
    if isinstance(key, bool) or not isinstance(key, (int, str)):
        return None
    try:
        return int(key)
    except ValueError:
        return None


def _per_body(value: Mapping, read: Callable[[Any], Any]) -> dict[int, Any] | None:
    out = {}
    for key, item in value.items():
        body, checked = _body_id(key), read(item)
        if body is None or checked is None:
            return None
        out[body] = checked
    return out


def _check_option(name: str, value: Any) -> tuple[Any, str]:
    """The value of one option in the form the adapter uses, or the reason it is unusable: (value, problem)."""
    key = name[len(OPTION_PREFIX):]
    if name in CONTACT_DEFAULTS:
        return check_contact_option(name, value)
    if key == "initial_velocity":
        if value is None:
            return None, ""
        checked = _per_body(value, _vector) if isinstance(value, Mapping) else ({None: v} if (v := _vector(value)) else None)
        return checked, "" if checked else "must be [vx, vy, vz] in m/s, or a mapping of body id to such a vector"
    if key == "material_model":
        choices = (AUTO, *MATERIAL_MODELS)
        if isinstance(value, Mapping):
            checked = _per_body(value, lambda v: v if isinstance(v, str) and v in choices else None)
        else:
            checked = value if isinstance(value, str) and value in choices else None
        return checked, "" if checked else f"must be one of {', '.join(choices)}, or a mapping of body id to one of them"
    if key == "body_acceleration":
        items = [value] if isinstance(value, Mapping) else value
        if items is None:
            return [], ""
        out = []
        for item in items if isinstance(items, (list, tuple)) else [None]:
            vec = _vector(item.get("acceleration")) if isinstance(item, Mapping) else None
            history = item.get("amplitude") if isinstance(item, Mapping) else None
            if vec is None or not (history is None or isinstance(history, str)) or set(item) - {"acceleration", "amplitude"}:
                return None, 'must be a list of {"acceleration": [ax, ay, az], "amplitude": name or null}, in m/s^2'
            out.append((vec, history))
        return out, ""
    if key == "pressure":
        ok = value is None or value in (PRESSURE_DEAD, PRESSURE_FOLLOWER)
        return value, "" if ok else f"must be '{PRESSURE_DEAD}' or '{PRESSURE_FOLLOWER}'"
    if key in ("store_ip_fields", "peak_stress"):
        return value, "" if isinstance(value, bool) else "must be true or false"
    if key == "bulk_viscosity":
        ok = isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(x) and x >= 0.0 for x in value)
        return ([float(x) for x in value] if ok else None), "" if ok else "must be [linear, quadratic], two numbers of zero or more"
    if key in ("quasi_static_steps", "max_chunk_steps"):
        ok = _is_number(value) and int(value) == value and value >= 1
        return (int(value) if ok else None), "" if ok else "must be a whole number of at least 1"
    if value is None and key in ("mass_scaling_dt", "energy_interval"):
        return None, ""
    if not _is_number(value) or value <= 0.0:
        return None, "must be a positive number"
    if key == "dt_safety" and value > 1.0:
        return None, "must be above 0 and at most 1"
    return float(value), ""


def _field_values(study: StudySpec) -> dict[str, Any]:
    """The study fields that have an older ``solver.extra`` key, in the form of that key. The start velocity is not here: it
    can rotate, which the key cannot say, and ``fea.fem.loads.initial_velocity_field`` reads it."""
    out: dict[str, Any] = {}
    if study.rigid_walls:
        out[WALLS_KEY] = [{"point": list(w.point), "normal": list(w.normal), "velocity": list(w.velocity), "friction": w.friction,
                           "name": w.name or f"wall {index}"} for index, w in enumerate(study.rigid_walls)]
    if study.general_contact is not None:
        chosen = study.general_contact.bodies
        out[GENERAL_KEY] = {"friction": study.general_contact.friction, "bodies": list(chosen.ids) if chosen.by == "id" else None}
    if study.nonlinear.pressure != "auto":
        out[PRESSURE_KEY] = study.nonlinear.pressure
    return out


def _read_options(study: StudySpec) -> tuple[dict[str, Any], list[Problem]]:
    options: dict[str, Any] = {}
    problems: list[Problem] = []
    asked = added_inputs(study)
    fields = _field_values(study)
    for field, key in FIELD_KEYS.items():
        if field in asked and key in study.solver.extra:  # the study contract refuses this too, but not for a copy of a study
            problems.append(Problem("given_twice", f"{field} is also given as solver.extra['{key}']", f"give it once, as {field}", True))
    for key in study.solver.extra:
        if str(key).startswith(OPTION_PREFIX) and key not in EXTRA_DEFAULTS:
            problems.append(Problem("bad_option", f"unknown option '{key}' in solver.extra",
                                    f"known: {', '.join(option_names())}", setup_error=True))
    for name, default in EXTRA_DEFAULTS.items():
        given = fields.get(name, study.solver.extra.get(name, default))
        if name == VELOCITY_KEY and study.initial_velocity:
            given = default
        value, problem = _check_option(name, given)
        if problem:
            field = next((f for f, key in FIELD_KEYS.items() if key == name), "")
            problems.append(Problem("bad_option", f"{given_as(study, field, name)} {problem}, got {given!r}",
                                    f"{name}: {EXTRA_OPTIONS[name][1].rstrip('.')}", setup_error=True))
            value, _ = _check_option(name, default)
        options[name] = value
    return options, problems


# ------------------------------------------------------------------------------------------ the study alone
def _history(study: StudySpec, name: str | None, ramp: float | None) -> History | None:
    """Factor of a load history as a function of time. Without a name: None (constant), or a linear ramp over ``ramp`` s.

    A named history follows ``fea.fem.loads.amplitude_factor`` (linear between its points, constant outside
    them). The engine asks for it at every time step, and the shared function builds its table anew at each
    call (20 to 90 microseconds), so the table is built once here; a test holds the two together.
    """
    if name:
        amplitude_factor(study, name, 0.0)  # the shared function checks the history
        points = np.asarray(find_amplitude(study, name).points, dtype=np.float64).reshape(-1, 2)
        times, factors = points[:, 0].copy(), points[:, 1].copy()
        return lambda t: float(np.interp(t, times, factors))
    if ramp is None:
        return None
    return lambda t: min(max(t / ramp, 0.0), 1.0)


def _study_problems(study: StudySpec, options: dict[str, Any]) -> list[Problem]:
    """What the study itself says that the engine cannot do."""
    kind = StudyType(study.type)
    if kind not in EVENT_TYPES:
        return [Problem("study_type_not_supported", f"the explicit engine runs dynamic and quasi_static studies and this is a {kind.value} study")]
    time = study.transient
    if time is None:
        return [Problem("missing_transient", f"a {kind.value} study needs 'transient' time options", "give transient.duration", True)]
    out: list[Problem] = []
    if time.scheme != "explicit":
        out.append(Problem("implicit_scheme", f"the study asks for {time.scheme} time integration and this engine integrates explicitly",
                           "set transient.scheme to 'explicit', or use backend 'ccx' for an implicit run"))
    if not (math.isfinite(time.duration) and time.duration > 0.0):
        out.append(Problem("bad_duration", "transient.duration must be a positive time", "give the length of the event in seconds", True))
    if time.output_interval is not None and not time.output_interval > 0.0:
        out.append(Problem("bad_output_interval", "transient.output_interval must be a positive time", "", True))
    for name in ("rayleigh_alpha", "rayleigh_beta"):
        if not getattr(time, name) >= 0.0:
            out.append(Problem("bad_damping", f"transient.{name} cannot be negative", "", True))
    if study.solver.backend == "ccx":
        out.append(Problem("backend_not_supported", "the study names the CalculiX backend", "use solver.backend 'auto' or 'inhouse'"))
    if study.solver.integration != "standard":
        out.append(Problem("integration_not_supported",
                           f"the integration preset '{study.solver.integration}' is not available: the explicit engine has one rule, "
                           "4 points per element with a lumped mass", "set solver.integration to 'standard'"))
    out += [Problem(*found) for found in study_problems(study, options)]
    # loads, supports and heat conditions of a new kind are refused one by one below
    out += [Problem("input_not_supported", f"the explicit engine cannot use {text}", "remove it from this study")
            for name, text in added_inputs(study).items()
            if name not in FIELD_KEYS and not name.startswith(("loads.", "supports.", "thermal."))]
    for index, support in enumerate(study.supports):
        if not isinstance(support, SUPPORTS):
            out.append(Problem("support_not_supported", f"support {index} of kind '{getattr(support, 'kind', type(support).__name__)}' is not available"))
        elif isinstance(support, (Displacement, EdgeDisplacement)) and all(c is None for c in (support.ux, support.uy, support.uz)):
            out.append(Problem("empty_support", f"support {index} (displacement) prescribes no component", "give at least one of ux, uy, uz", True))
    has_pressure = False
    for index, load in enumerate(study.loads):
        if isinstance(load, PressureLoad):
            has_pressure = True
        elif not isinstance(load, (*SURFACE_LOADS, *TEMPERATURE_LOADS, Gravity)):
            out.append(Problem("load_not_supported", f"load {index} of kind '{getattr(load, 'kind', type(load).__name__)}' is not available"))
    if has_pressure and options["explicit_pressure"] == PRESSURE_FOLLOWER and not study.nonlinear.large_deformation:
        out.append(Problem("follower_pressure_not_supported",
                           f"{given_as(study, 'nonlinear.pressure', PRESSURE_KEY)} = '{PRESSURE_FOLLOWER}' asks for a pressure that follows the "
                           "deformed surface, and large deformation is off: without it the engine keeps the undeformed shape, on which a "
                           "pressure cannot turn",
                           f"set nonlinear.pressure to '{PRESSURE_DEAD}', or nonlinear.large_deformation to true"))
    if study.thermal:
        out.append(Problem("thermal_not_supported", "the study has heat conditions (study.thermal), which the explicit engine does not use",
                           "remove them from this study"))
    if study.temperature_from:
        out.append(Problem("thermal_not_supported", "temperatures from another result (temperature_from) are not read by the explicit engine",
                           "remove temperature_from from this study"))
    if kind is StudyType.QUASI_STATIC and (options[VELOCITY_KEY] or study.initial_velocity):
        out.append(Problem("initial_velocity_in_quasi_static", "a quasi-static event has no initial velocity: its inertia is meant to be negligible",
                           "run a dynamic study, or remove the initial velocity", True))
    defined = {a.name for a in study.amplitudes}
    for _, name in options["explicit_body_acceleration"]:
        if name is not None and name not in defined:
            out.append(Problem("unknown_amplitude", f"amplitude '{name}' of a body acceleration is not defined in the study",
                               f"defined: {', '.join(sorted(defined)) or 'none'}", True))
    used = {getattr(item, "amplitude", None) for item in (*study.supports, *study.loads)} | {n for _, n in options["explicit_body_acceleration"]}
    for name in sorted(n for n in used if n and n in defined):
        try:
            amplitude_factor(study, name, 0.0)
        except InputError as exc:
            out.append(Problem(exc.code, exc.message, exc.hint or "", True))
    return out


# ------------------------------------------------------------------------------------------ materials
def _has_yield(material: Material) -> bool:
    return bool(material.plastic_curve) or bool(material.yield_strength)


def _models(study: StudySpec, options: dict[str, Any], bodies: list[int], materials: Mapping[int, Material],
            notes: list[str]) -> tuple[dict[int, str], list[Problem]]:
    """The material model of every body, from the study's nonlinear options or the owner's choice."""
    problems: list[Problem] = []
    missing = [b for b in bodies if b not in materials]
    if missing:
        return {}, [Problem("missing_material", f"no material was given for body id(s) {missing}",
                            "materials is a dict keyed by body id that covers every body in the mesh", True)]
    asked = options["explicit_material_model"]
    if isinstance(asked, dict):
        unknown = sorted(set(asked) - set(bodies))
        if unknown:
            problems.append(Problem("unknown_body", f"solver.extra['{OPTION_PREFIX}material_model'] names body id(s) {unknown}, which the "
                                    "mesh does not have", f"bodies: {bodies}", True))
    large, plastic = bool(study.nonlinear.large_deformation), bool(study.nonlinear.plasticity)
    models: dict[int, str] = {}
    for body in bodies:
        material = materials[body]
        name = asked.get(body, AUTO) if isinstance(asked, dict) else asked
        if name == AUTO:
            if large:
                name = "j2" if plastic and _has_yield(material) else "neo_hookean"
            elif plastic and _has_yield(material):
                problems.append(Problem(
                    "small_strain_plasticity_not_supported",
                    f"body {body} ('{material.name}') can yield and plasticity is on, but large deformation is off: the plastic "
                    "model of the explicit engine is the finite-strain one",
                    f"set nonlinear.large_deformation to true, or nonlinear.plasticity to false for an elastic run, or name the model "
                    f"in solver.extra['{OPTION_PREFIX}material_model']"))
                name = "linear"
            else:
                name = "linear"
        else:
            if name == "j2" and not _has_yield(material):
                problems.append(Problem("missing_yield", f"body {body} ('{material.name}') has no yield strength and no plastic curve, "
                                        "so the j2 model cannot be used", "give the material a yield_strength or a plastic_curve", True))
            if (name == "linear") == large:
                notes.append(f"body {body} uses the '{name}' model, set in solver.extra, although nonlinear.large_deformation is "
                             f"{'on' if large else 'off'}")
        models[body] = name
    return models, problems


# ------------------------------------------------------------------------------------------ the mesh
def _supports(mesh: Mesh, study: StudySpec, ramp: float | None) -> tuple[np.ndarray, list[PrescribedMotion], list[SlidingPlane], list[Problem]]:
    """Fixed dofs, prescribed motions and sliding planes of the study's supports, and the supports the engine cannot hold.

    A frictionless support on a face square to an axis holds one component of its nodes, as a fixed dof; on any other
    flat face it is a sliding plane, which holds the motion along the face's normal."""
    from fea.fem.constraints import plane_normal, support_edge_nodes

    problems: list[Problem] = []
    fixed = np.zeros(mesh.n_dof, dtype=bool)
    group = np.full(mesh.n_dof, -1, dtype=np.int64)  # index of the history a prescribed dof follows
    value = np.zeros(mesh.n_dof)
    names: list[str | None] = []
    clash: set[int] = set()
    planes: list[tuple[int, np.ndarray, np.ndarray]] = []  # support, nodes and normal of every inclined sliding face
    for index, support in enumerate(study.supports):
        if not isinstance(support, SUPPORTS):
            continue  # refused with the study
        on_edge = isinstance(support, EdgeDisplacement)
        ids = [] if on_edge else sorted({int(i) for i in support.faces.ids})
        if not ids and not on_edge:
            problems.append(Problem("no_faces", f"support {index} ({support.kind}) selects no faces", "select at least one face", True))
            continue
        if isinstance(support, Fixed):
            nodes = mesh.face_nodes(ids)
            fixed[(3 * nodes[:, None] + np.arange(3)[None, :]).ravel()] = True
        elif isinstance(support, (Displacement, EdgeDisplacement)):
            nodes = support_edge_nodes(mesh, support, f"support {index}") if on_edge else mesh.face_nodes(ids)
            for axis, component in enumerate((support.ux, support.uy, support.uz)):
                if component is None:
                    continue
                dofs = 3 * nodes + axis
                if component == 0.0:  # held at zero whatever its history
                    fixed[dofs] = True
                    continue
                if support.amplitude not in names:
                    names.append(support.amplitude)
                g = names.index(support.amplitude)
                other = (group[dofs] >= 0) & ((group[dofs] != g) | (value[dofs] != component))
                if other.any():
                    clash.add(index)
                group[dofs], value[dofs] = g, float(component)
        elif isinstance(support, Frictionless):
            for face in ids:
                try:
                    normal = plane_normal(mesh, face)
                except NotSupportedError as exc:
                    problems.append(Problem(exc.code, f"support {index}: {exc.message}", exc.hint or ""))
                    continue
                axis = int(np.argmax(np.abs(normal)))
                if np.abs(np.delete(normal, axis)).max() > AXIS_ALIGNED_TOL:
                    planes.append((index, mesh.face_nodes(face), normal))
                    continue
                fixed[3 * mesh.face_nodes(face) + axis] = True
    for index, nodes, normal in planes:  # a node that slides in a plane can be moved by a support only within that plane
        across = [axis for axis in range(3) if abs(normal[axis]) > AXIS_ALIGNED_TOL]
        if any(((group[3 * nodes + axis] >= 0) & ~fixed[3 * nodes + axis]).any() for axis in across):
            clash.add(index)
    both = fixed & (group >= 0)
    if both.any() or clash:
        nodes = np.unique(np.flatnonzero(both) // 3)
        where = f" at {nodes.size} node(s), the first of them node {int(nodes[0])}" if nodes.size else ""
        which = f" (supports {sorted(clash)})" if clash else ""
        problems.append(Problem("conflicting_constraints",
                                f"two supports ask for different displacements of the same node and direction{where}{which}",
                                "faces that share an edge must agree there: give them the same value and history, or separate them", True))
    prescribed = []
    for g, name in enumerate(names):
        dofs = np.flatnonzero((group == g) & ~fixed)
        if dofs.size:
            history = _history(study, name, ramp) or (lambda t: 1.0)
            prescribed.append(PrescribedMotion(dofs=dofs, amplitude=history, scale=value[dofs]))
    sliding = [] if clash else [SlidingPlane(nodes=nodes, normal=normal) for _, nodes, normal in planes]
    return np.flatnonzero(fixed), prescribed, sliding, problems


def _initial_velocity(mesh: Mesh, asked: dict | None) -> tuple[np.ndarray | None, list[Problem]]:
    """Nodal start velocities (n_nodes, 3) from a velocity for all bodies or one per body."""
    if not asked:
        return None, []
    if None in asked:
        return np.tile(np.asarray(asked[None]), (mesh.n_nodes, 1)), []
    bodies = [int(b) for b in mesh.body_ids()]
    unknown = sorted(set(asked) - set(bodies))
    if unknown:
        return None, [Problem("unknown_body", f"solver.extra['{OPTION_PREFIX}initial_velocity'] names body id(s) {unknown}, which the "
                              "mesh does not have", f"bodies: {bodies}", True)]
    velocity = np.zeros((mesh.n_nodes, 3))
    owner = np.full(mesh.n_nodes, -1, dtype=np.int64)
    for body in bodies:
        nodes = np.unique(mesh.tets[mesh.body_tets(body)])
        v = np.asarray(asked.get(body, (0.0, 0.0, 0.0)))
        shared = nodes[(owner[nodes] >= 0) & (velocity[nodes] != v).any(axis=1)]
        if shared.size:
            return None, [Problem("initial_velocity_conflict",
                                  f"bodies {int(owner[shared[0]])} and {body} share {shared.size} node(s) and are given different "
                                  "initial velocities", "bodies that share nodes move together: give them one velocity", True)]
        velocity[nodes], owner[nodes] = v, body
    return velocity, []


def mesh_parts(mesh: Mesh, count: int, node_part: np.ndarray) -> list[list[int]]:
    """Body ids of each group of elements that shares no node with the rest of the mesh (``part_labels`` finds the groups)."""
    part = node_part[mesh.tets[:, 0]]
    return [sorted({int(b) for b in np.unique(mesh.tet_body[part == p])}) for p in range(count)]


# ------------------------------------------------------------------------------------------ the plan
def plan_study(study: StudySpec, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None) -> Plan:
    """Read a study for the explicit engine; ``Plan.problems`` lists what stands in the way.

    With the study alone the plan covers what the study itself says. ``materials`` add the material model of
    every body; ``mesh`` adds the supports as dofs, the start velocities, the shared nodes of bonded contacts
    and the parts of the mesh that share no nodes.
    """
    options, problems = _read_options(study)
    plan = Plan(options=options, problems=problems)
    problems += _study_problems(study, options)
    kind = StudyType(study.type)
    if kind not in EVENT_TYPES or study.transient is None:
        return plan
    time = study.transient
    if not (math.isfinite(time.duration) and time.duration > 0.0):
        return plan  # 'bad_duration' is among the problems; nothing below can be worked out from such a time
    plan.quasi_static = kind is StudyType.QUASI_STATIC
    plan.duration = float(time.duration)
    plan.output_interval = float(time.output_interval) if time.output_interval else plan.duration / DEFAULT_OUTPUT_STEPS
    plan.contact = has_contact(study, options)
    records = CONTACT_ENERGY_RECORDS if plan.contact else DEFAULT_ENERGY_RECORDS  # an impact is short: it needs a finer record
    plan.energy_interval = options["explicit_energy_interval"] or plan.duration / records
    plan.notes += study_notes(study)
    plan.mass_scaling_dt = options["explicit_mass_scaling_dt"]
    if plan.quasi_static and plan.mass_scaling_dt is None:
        plan.mass_scaling_dt = plan.duration / options["explicit_quasi_static_steps"]
    plan.dtype = "float64" if study.solver.precision == "double" else "float32"
    if study.solver.precision == "emulated":
        plan.notes.append(f"{NO_EMULATED}: the run computed its forces in single precision, with displacements, velocities and energy sums in double, as with 'mixed'; "
                          "'double' computes everything in double")
    unread = sorted(str(key) for key in study.solver.extra if not str(key).startswith(OPTION_PREFIX))
    if unread:
        plan.notes.append(f"solver.extra: {', '.join(unread)} was not used: the explicit engine reads the {OPTION_PREFIX} options only")
    plan.device = {"auto": None, "cpu": "cpu", "gpu": "cuda"}[study.solver.device]
    if time.initial_increment is not None:
        plan.notes.append("transient.initial_increment is not used: the explicit time step follows from the stability limit")
    if study.solver.linear_solver:
        plan.notes.append(f"solver.linear_solver '{study.solver.linear_solver}' is not used: an explicit run solves no linear system")
    plan.temperature_loads = tuple(index for index, load in enumerate(study.loads) if isinstance(load, TEMPERATURE_LOADS))
    has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
    if study.nonlinear.large_deformation and options["explicit_pressure"] != PRESSURE_DEAD:
        plan.pressure = PRESSURE_FOLLOWER
    if has_pressure and study.nonlinear.large_deformation and options["explicit_pressure"] == PRESSURE_DEAD:
        plan.notes.append(f"pressure loads keep their original direction and area (dead loads) although large deformation is on: "
                          f"the owner set {given_as(study, 'nonlinear.pressure', PRESSURE_KEY)} = '{PRESSURE_DEAD}'")

    bodies = [int(b) for b in mesh.body_ids()] if mesh is not None else (sorted(materials) if materials is not None else [])
    if materials is not None:
        plan.models, found = _models(study, options, bodies, materials, plan.notes)
        problems += found
    if mesh is not None and is_resolved(study):
        ramp = plan.duration if plan.quasi_static else None
        count, node_part = part_labels(mesh)
        try:
            problems += [Problem(*found) for found in mesh_problems(study, mesh, options, node_part)]
            plan.fixed_dofs, plan.prescribed, plan.sliding, found = _supports(mesh, study, ramp)
            problems += found
            problems += _pressure_problems(mesh, study, plan)
            plan.deformed_moments = _deformed_moments(mesh, study, plan)
            problems += _temperature_problems(mesh, study, materials, plan)
            if not study.initial_velocity:
                plan.initial_velocity, found = _initial_velocity(mesh, options[VELOCITY_KEY])
                problems += found
            elif materials is not None or not any(v.angular_velocity and v.about is None for v in study.initial_velocity):
                plan.initial_velocity = initial_velocity_field(mesh, study, materials or {})  # a centre of mass needs the densities
            if plan.initial_velocity is not None and plan.fixed_dofs is not None:
                held = np.concatenate([plan.fixed_dofs, *(motion.dofs for motion in plan.prescribed)])
                left_out = bool(np.any(plan.initial_velocity.reshape(-1)[held] != 0.0))
                plan.initial_velocity.reshape(-1)[held] = 0.0  # a support decides the motion of what it holds
                for plane in plan.sliding or ():
                    normal = np.asarray(plane.normal)
                    along = plan.initial_velocity[plane.nodes] @ normal
                    if np.any(np.abs(along) > AXIS_ALIGNED_TOL * np.linalg.norm(plan.initial_velocity[plane.nodes], axis=1)):
                        left_out = True
                        plan.initial_velocity[plane.nodes] -= np.outer(along, normal)
                if left_out:
                    plan.notes.append("the initial velocity was left out in the directions that supports hold")
        except FeaError as exc:  # a face id the mesh does not have, for example: wrong on any engine
            problems.append(Problem(exc.code, exc.message, exc.hint or "", not isinstance(exc, NotSupportedError)))
        plan.parts, plan.node_part = mesh_parts(mesh, count, node_part), node_part
        if len(plan.parts) > 1:
            try:
                plan.parts_apart = parts_without_contact(mesh, study, options, plan.parts, node_part)
            except FeaError:  # a face id the mesh does not have: already among the problems
                plan.parts_apart = None
        steps = plan.duration / plan.output_interval + 1.0
        if steps * mesh.n_nodes * OUTPUT_VALUES_PER_NODE * 8.0 > MAX_OUTPUT_BYTES:
            problems.append(Problem("too_many_output_steps",
                                    f"{steps:.0f} output steps of {mesh.n_nodes} nodes would take more than {MAX_OUTPUT_BYTES / 1e9:.0f} GB "
                                    "of memory", "raise transient.output_interval", True))
    return plan


def _pressure_problems(mesh: Mesh, study: StudySpec, plan: Plan) -> list[Problem]:
    """A pressure that follows the surface on a body whose model keeps the undeformed shape: the two contradict each other."""
    if plan.pressure != PRESSURE_FOLLOWER or not plan.models:
        return []
    out = []
    for index, load in enumerate(study.loads):
        if isinstance(load, PressureLoad):
            tris = mesh.face_tris(selector_ids(load.faces, f"load {index} (pressure)"))
            bodies = sorted({int(b) for b in mesh.tet_body[mesh.tri_tet[tris]] if plan.models.get(int(b)) == "linear"})
            if bodies:
                out.append(Problem(
                    "follower_pressure_not_supported",
                    f"load {index} is a pressure that follows the deformed surface, on body id(s) {bodies} with the 'linear' model "
                    f"(solver.extra['{OPTION_PREFIX}material_model']): that model keeps the undeformed shape, on which a pressure cannot turn",
                    f"set nonlinear.pressure to '{PRESSURE_DEAD}', or leave the model of the body to nonlinear.large_deformation"))
    return out


def _deformed_moments(mesh: Mesh, study: StudySpec, plan: Plan) -> tuple[int, ...]:
    """The moment loads whose forces are worked out on the deformed shape: all of them with large deformation, as in the
    nonlinear solver. One on a body whose model is 'linear' by the owner's choice stays as it is at the start, with a note:
    that model keeps the undeformed shape, and the owner says by it that the body turns little."""
    if not study.nonlinear.large_deformation or not plan.models:
        return ()
    out = []
    for index, load in enumerate(study.loads):
        if isinstance(load, MomentLoad) and any(load.vector):
            tris = mesh.face_tris(selector_ids(load.faces, f"load {index} (moment)"))
            models = {plan.models.get(int(b)) for b in mesh.tet_body[mesh.tri_tet[tris]]}
            if models == {"linear"}:
                plan.notes.append(f"load {index} (a moment) keeps the nodal forces of the undeformed faces although large deformation is "
                                  f"on: its faces are on a body with the 'linear' model (solver.extra['{OPTION_PREFIX}material_model'])")
            elif tris.size:
                out.append(index)
    return tuple(out)


def _temperature_changes(mesh: Mesh, study: StudySpec, stored: Mapping[str, np.ndarray] | None = None) -> np.ndarray | None:
    """Change from the stress-free temperature (n_tets, 4) in K at the engine's integration points, of the study's
    temperature loads in full (no history applied); None without one. A uniform change is kept per element, because
    bodies that share nodes may change by different amounts; a field is interpolated with the shape functions.
    ``stored``: the nodal temperatures in K of the results that loads name, by result id."""
    change = None
    delta = uniform_temperature_change(mesh, study)
    if delta is not None:
        change = np.repeat(delta[:, None], 4, axis=1)
    nodal = temperature_change_field(mesh, study, stored=stored)
    if nodal is not None:
        at_points = nodal[mesh.tets] @ tet10_shape(tet_rule(4)[0]).T
        change = at_points if change is None else change + at_points
    return change


def _expansions(mesh: Mesh, materials: Mapping[int, Material], change: np.ndarray) -> np.ndarray:
    """Linear thermal expansion (n_tets, 4): the expansion coefficient of each body times its temperature change."""
    out = np.zeros(change.shape)
    for body in mesh.body_ids():
        elems = mesh.body_tets([int(body)])
        if not change[elems].any():
            continue
        material = materials[int(body)]
        if material.thermal_expansion is None:
            raise InputError(f"material '{material.name}' of body {int(body)} has no thermal expansion coefficient",
                             code="missing_thermal_expansion",
                             hint="give the material a thermal_expansion value, or remove the temperature change from this body")
        out[elems] = material.thermal_expansion * change[elems]
    return out


def _temperature_problems(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material] | None, plan: Plan) -> list[Problem]:
    """What is wrong with the temperature loads on this mesh: the shared load functions say it with the study's own load
    numbers (a selection of no body, a temperature below absolute zero, two temperatures at one node), and a heated body
    needs an expansion coefficient. With temperatures of a stored result the plan cannot tell: it has not got them, and
    the run says the same things when it has."""
    if not plan.temperature_loads or any(isinstance(load, TemperatureFromResult) for load in study.loads):
        return []
    change = _temperature_changes(mesh, study)
    if change is not None and materials is not None:
        _expansions(mesh, materials, change)
    return []


# ------------------------------------------------------------------------------------------ engine inputs
def nodal_loads(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan) -> list[NodalLoad]:
    """The study's dead loads as one load pattern per history, from ``fea.fem.loads.assemble_loads``: forces, pressures
    unless they follow the surface (``face_pressures`` then) and moments unless they are taken on the deformed shape
    (``face_moments`` then)."""
    ramp = plan.duration if plan.quasi_static else None
    groups: dict[str | None, list] = {}
    for index, load in enumerate(study.loads):
        follows = (plan.pressure == PRESSURE_FOLLOWER and isinstance(load, PressureLoad)) or index in plan.deformed_moments
        if isinstance(load, SURFACE_LOADS) and not follows:
            groups.setdefault(load.amplitude, []).append(load)
    out = []
    for name, loads in groups.items():
        pattern = assemble_loads(mesh, study.model_copy(update={"loads": loads}), materials)  # the full loads: no time given
        out.append(NodalLoad(pattern.reshape(-1, 3), _history(study, name, ramp)))
    return out


def thermal_strains(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan,
                    stored: Mapping[str, np.ndarray] | None = None) -> list[ThermalStrain]:
    """The study's temperature loads as thermal strains, one record per load history: the expansion coefficient of each
    body times its change from the stress-free temperature, at the integration points. The temperatures are given by the
    loads; no heat flows during the event. ``stored``: the nodal temperatures in K of the results that
    ``temperature_result`` loads name, by result id."""
    ramp = plan.duration if plan.quasi_static else None
    groups: dict[str | None, list] = {}
    for index in plan.temperature_loads:
        load = study.loads[index]
        if isinstance(load, TemperatureFromResult) and load.result_id not in (stored or {}):
            raise InputError(f"load {index} takes its temperatures from result '{load.result_id}', which was not given",
                             code="temperature_missing", hint="pass temperatures={result id: nodal temperatures in K}")
        groups.setdefault(load.amplitude, []).append(load)
    if stored and plan.temperature_loads:
        _temperature_changes(mesh, study, stored)  # all of them at once: what is wrong is said with the study's own load numbers
    out = []
    for name, loads in groups.items():
        change = _temperature_changes(mesh, study.model_copy(update={"loads": loads}), stored)  # in full: no time given
        if change is not None and change.any():
            out.append(ThermalStrain(_expansions(mesh, materials, change), _history(study, name, ramp)))
    return out


def face_pressures(study: StudySpec, plan: Plan) -> list[FacePressure]:
    """The study's pressures when they follow the surface (large deformation, and not set to 'dead'): one record per load."""
    if plan.pressure != PRESSURE_FOLLOWER:
        return []
    ramp = plan.duration if plan.quasi_static else None
    return [FacePressure(selector_ids(load.faces, f"load {index} (pressure)"), float(load.magnitude), _history(study, load.amplitude, ramp))
            for index, load in enumerate(study.loads) if isinstance(load, PressureLoad)]


def face_moments(study: StudySpec, plan: Plan) -> list[FaceMoment]:
    """The study's moments that keep their size and direction while their faces turn (``Plan.deformed_moments``)."""
    ramp = plan.duration if plan.quasi_static else None
    return [FaceMoment(selector_ids(study.loads[index].faces, f"load {index} (moment)"), tuple(float(x) for x in study.loads[index].vector),
                       _history(study, study.loads[index].amplitude, ramp)) for index in plan.deformed_moments]


def body_acceleration(study: StudySpec, plan: Plan):
    """Gravity loads and the ``explicit_body_acceleration`` entries as one acceleration: a vector, a function of time, or None."""
    ramp = plan.duration if plan.quasi_static else None
    terms = [(np.asarray(load.acceleration, dtype=np.float64), _history(study, load.amplitude, ramp))
             for load in study.loads if isinstance(load, Gravity)]
    terms += [(np.asarray(vec), _history(study, name, ramp)) for vec, name in plan.options["explicit_body_acceleration"]]
    if not terms:
        return None
    if all(history is None for _, history in terms):
        return tuple(float(x) for x in sum(vec for vec, _ in terms))
    return lambda t: sum(vec * (1.0 if history is None else history(t)) for vec, history in terms)


def explicit_options(study: StudySpec, plan: Plan) -> ExplicitOptions:
    """The engine options of a planned study."""
    o = plan.options
    return ExplicitOptions(
        material_model=dict(plan.models or {}),
        dt_safety=o["explicit_dt_safety"],
        bulk_viscosity_linear=o["explicit_bulk_viscosity"][0],
        bulk_viscosity_quadratic=o["explicit_bulk_viscosity"][1],
        mass_damping=float(study.transient.rayleigh_alpha),
        stiffness_damping=float(study.transient.rayleigh_beta),
        body_acceleration=body_acceleration(study, plan),
        mass_scaling_dt=plan.mass_scaling_dt,
        energy_balance_limit=o["explicit_energy_balance_limit"],
        energy_interval=plan.energy_interval,
        energy_min_steps=0 if o["explicit_energy_interval"] else DEFAULT_ENERGY_MIN_STEPS,  # an interval the owner names is met exactly
        max_chunk_steps=o["explicit_max_chunk_steps"],
        store_ip_fields=o["explicit_store_ip_fields"],
        peak_stress=o["explicit_peak_stress"],
    )
