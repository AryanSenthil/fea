"""Run one study through CalculiX and return its ``ResultSet`` in the platform's contract.

``run_ccx_study`` joins the finished pieces: it checks the inputs, writes the deck (``fea.ccx.model`` plus the
step writers), runs the solver (``fea.ccx.runner``), reads the ``.frd``, ``.dat`` and MultiSolver JSON files
(``fea.ccx.frd``, ``fea.ccx.dat``) and builds the steps, checks, summary and provenance.

Where each number comes from, best source first:

* Displacements and temperatures: printed for every node when the model is small enough
  (``NODE_PRINT_NODE_LIMIT``), so they come from the MultiSolver JSON (11 digits) or the ``.dat`` file
  (7 digits); otherwise from the ``.frd`` file (6 digits). Mode shapes always come from the ``.frd`` file.
* Reactions: CalculiX's nodal force and heat flow are printed for the support nodes and the
  fixed-temperature nodes (JSON 11 digits for forces, ``.dat`` 7 digits; ``.frd`` as the fallback). They are
  internal forces, so the applied nodal loads are subtracted on the constrained directions
  (``fea.ccx._reactions``). This module owns that subtraction: it has the 11-digit copies of the nodal force
  and, with large deformation, the pressure on the displaced faces, so it asks the reader
  (``fea.ccx.frd.to_result_steps``) only for the masks and passes no ``applied_force``. The reader's
  ``applied_force=`` stays for callers that read a ``.frd`` file without this module. The copies split a
  pressure and a body force between the nodes with CalculiX's own rules (3 points per face, 4 per element):
  on curved elements a better rule gives the same total and other nodal values, which leaves 3e-6 of the
  load in the reactions (measured on a Gmsh cylinder).
  Where a support holds nodes of a bonded contact written as ``*TIE``, the nodal force is printed on both sides of
  the joint too, and the forces of the tie are handed over to the nodes that take them (``_reactions.tie_reaction``);
  the check ``tie_reactions`` says how well that came out.
  In a transient heat step CalculiX's nodal heat also leaves out the stored heat ``C dT/dt``; it is put back
  from the temperatures of two consecutive increments, so such a step has a ``reaction_heat`` only when the
  result one increment earlier (or the uniform initial temperature) is known. The transient step writer
  therefore writes every increment; the results the study did not ask for (``transient.output_interval``)
  are dropped after the read.
* ``stress_ip``: ``*EL PRINT`` S from the ``.dat`` file when the element count allows
  (``IP_STRESS_ELEMENT_LIMIT``). Above the limit the field is left out and a note check says so.
* Nodal stress, strain, heat flux and plastic strain: the ``.frd`` file, CalculiX's own extrapolation
  (0.99999 times the integration-point value on uniform fields).
* Contact opening, slip, pressure and friction stress: the ``.frd`` file, at the nodes of the dependent side of
  each contact pair and NaN ("no value") elsewhere. The force of each pair: the totals of ``*CONTACT PRINT`` in
  the ``.dat`` file (``_pair_forces``), in the summary and in ``ResultStep.meta["contact"]``.
* ``ccx_stress_error_percent``: CalculiX's own estimate of the stress error in the ``.frd`` file. No check uses it.

A run counts as successful by the process exit code and the log only (``fea.ccx.runner``); the ``success``
flag in the JSON is never read. A failed run raises ``SolverError`` and keeps its work folder, with two
exceptions:

* When CalculiX itself stops a nonlinear, quasi-static or dynamic run part-way (too many cutbacks above a
  limit load, for instance), the converged increments are returned with a failed ``ccx_run`` check and
  ``summary["completed"]`` false. The unconverged "best solution" block CalculiX writes at such a stop is
  left out.
* When more eigenvalues are asked for than the model has, CalculiX prints ``*ERROR in arpack: too many
  eigenvalues requested`` with the number it reduced the request to, and finishes normally. That one message
  (``REDUCED_MODES_MESSAGE``, matched in full) is not a failed run: the modes it found are returned with a
  ``modes_reduced`` warning that states how many were asked for and how many exist.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from fea.ccx import _reactions as rx
from fea.ccx import names
from fea.ccx.contact import (
    ContactPlan,
    contact_options,
    contact_pairs,
    dependent_nodes,
    pair_set_name,
    plan_contacts,
)
from fea.ccx.contact_start import started_with
from fea.ccx.dat import DatData, DatModes, DatTable, ip_stress, read_ccx_json, read_dat
from fea.ccx.extras import EXTRA_OPTIONS, TIME_LIMIT_KEY, time_limit, unknown_keys, unused_settings
from fea.ccx.frd import CCX_FIELDS, CONTACT_FIELDS, FrdBlock, FrdData, read_frd, to_result_steps
from fea.ccx.model import MAX_SET_ENTRIES, ModelInfo, write_deck
from fea.ccx.refusal import Refusal
from fea.ccx.runner import BUILDS, CcxRun, ccx_version, run_ccx
from fea.core.config import settings
from fea.core.errors import FeaError, InputError, JobCancelled, NotSupportedError, SolverError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.results import Check, Provenance, ResultSet, ResultStep, von_mises
from fea.core.study import (
    NONLINEAR_CONTROLS,
    STRUCTURAL_TYPES,
    TEMPERATURE_FIELD_LOADS,
    THERMAL_TYPES,
    Displacement,
    EdgeDisplacement,
    FixedTemperature,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    PressureLoad,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
    added_inputs,
    refuse_unhandled,
)
from fea.fem import prestress
from fea.results.yield_limit import limit_text, limit_to_yield, small_strain_check, summary_entries

log = logging.getLogger(__name__)

#: Node count from which the .frd file is written in binary (about 10 times faster to read, not readable
#: as text). ``solver.extra["ccx_frd_binary"]`` (true or false) overrides it.
BINARY_FRD_NODE_THRESHOLD = 100_000
#: Displacements and temperatures of every node are also printed (JSON 11 digits, .dat 7 digits) while the
#: node count times the number of printed results stays at or below this.
#: ``solver.extra["ccx_node_print"]`` overrides it.
NODE_PRINT_NODE_LIMIT = 300_000
#: Stresses at the integration points are printed (``*EL PRINT`` S, four lines per element and result) while
#: the element count times the number of printed results stays at or below this. Above it ``stress_ip`` is
#: left out. ``solver.extra["ccx_ip_stress"]`` overrides it.
IP_STRESS_ELEMENT_LIMIT = 250_000
#: Name of CalculiX's element integration among the presets of ``fea.fem.shape.INTEGRATION_RULES``.
CALCULIX_INTEGRATION = "calculix"
#: Integration points of a C3D10 element, for the platform's own matrices of a state CalculiX found.
CALCULIX_POINTS = 4
CELSIUS_ZERO = 273.15  # K
#: Largest accepted |applied + reaction| relative to the larger of the two, for forces and for heat.
FORCE_BALANCE_LIMIT = 1e-6
HEAT_BALANCE_LIMIT = 1e-5
#: The heat limit of a transient step: the stored heat comes from the difference of two temperature fields,
#: which loses digits (temperatures printed with 7 digits and 1 K apart leave 4).
TRANSIENT_HEAT_BALANCE_LIMIT = 1e-3
#: The force limit for nonlinear and quasi-static studies: CalculiX accepts an increment once the residual
#: force is below 0.5 % of the average force (its default), so equilibrium holds only that well. A study of
#: these types with nothing nonlinear in it is solved without iterations and has the limit of a linear one.
NONLINEAR_FORCE_BALANCE_LIMIT = 5e-3
#: Node set this module adds to a deck when a support holds nodes of a ``*TIE``: every node of both sides of the ties.
TIE_NODES = "NTIED"
#: Forces below this fraction of E L u (stiffness times size times largest displacement), and heat flows
#: below this fraction of k L T, are rounding noise: there is nothing to balance then.
BALANCE_NOISE = 1e-9
#: A first buckling factor that puts the largest stress of the reference state above this fraction of
#: Young's modulus is not a buckling answer one should use (the reference load probably pulls instead of
#: pushing, or stresses nothing); the result gets a warning.
BUCKLING_STRESS_FRACTION = 0.1
#: Largest pull a contact that can open may show, as a share of what presses in it, before its result is called false. A closed
#: contact point can only press; CalculiX's own limit for the residual force is this share of the average force.
CONTACT_TENSION_LIMIT = 5e-3
#: A printed total without an increment number belongs to a result when their times agree to this (7 digits printed).
TIME_MATCH_RTOL = 1e-5
#: What ``fea.ccx.dat`` says of an eigenvalue table that is there and lists no mode.
EMPTY_MODES_WARNING = "eigenvalue table without readable rows"
#: A mode's frequency in the .dat or JSON table belongs to the .frd mode when they agree to this.
MODE_MATCH_RTOL = 1e-5
#: Lines of the CalculiX log quoted in the hint of a failed run.
LOG_HINT_LINES = 15
#: The one ``*ERROR`` of the log that is not a failed run, with the words of a line joined by single spaces:
#: more eigenvalues were asked for than the model has, and CalculiX went on with the number in the message.
REDUCED_MODES_MESSAGE = re.compile(r"\*ERROR in arpack: too many eigenvalues requested number is reduced to: (\d+)")
#: In a transient thermal stress run, kinetic energy above this fraction of the strain energy means inertia
#: took part (CalculiX integrates the mechanical part of that step as dynamics) and the result gets a warning.
#: Measured: 3e-10 with time steps far above the structure's periods, 3e-4 where the strain energy already
#: swings by 0.2 % from increment to increment, 0.17 with a time step below the first period.
QUASI_STATIC_ENERGY_LIMIT = 1e-6
#: A dynamic run whose kinetic plus strain energy passes this many times the most its loads and start velocity can have put
#: in is no solution. The bound itself is never passed by a right answer; the margin is for the lumped mass it is taken with.
ENERGY_GROWTH_LIMIT = 4.0
ENERGY_ADVICE = "use a smaller time step or less damping (transient.rayleigh_alpha), or the implicit scheme"
#: Stands for a ratio to a bound of zero, which JSON cannot hold.
NO_BOUND = 1e300
#: Significant digits of each result source.
SOURCE_DIGITS = {"json": 11, "dat": 7, "frd": 6}
#: Files of a job that are removed when ``keep_files`` is false.
JOB_SUFFIXES = (".inp", ".frd", ".dat", ".json", ".sta", ".cvg", ".12d", ".log", ".rout", ".eig")

LINEAR_TYPES = frozenset({StudyType.STATIC, StudyType.MODAL, StudyType.BUCKLING, StudyType.THERMAL,
                          StudyType.THERMAL_STRESS})
EVENT_TYPES = frozenset({StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC, StudyType.DYNAMIC})
#: How CalculiX ends a step that used up its increments (``INC``).
INCREMENT_LIMIT_MESSAGE = "max. # of increments reached"

_COUPLED_PROCEDURES = ("*UNCOUPLED TEMPERATURE-DISPLACEMENT", "*COUPLED TEMPERATURE-DISPLACEMENT")
_STRUCTURAL_PROCEDURES = ("*STATIC", "*BUCKLE", "*DYNAMIC", "*VISCO", *_COUPLED_PROCEDURES)
_HEAT_PROCEDURES = ("*HEAT TRANSFER", *_COUPLED_PROCEDURES)
_EIGEN_PROCEDURES = ("*FREQUENCY", "*BUCKLE")
_DIRECTIONS = ("x", "y", "z", "rx", "ry", "rz")

ProgressFn = Callable[[float | None, str], None]
CancelFn = Callable[[], Any] | threading.Event


# ------------------------------------------------------------------------------------------- plan
@dataclass
class _DeckStep:
    procedure: str  # first keyword after *STEP, e.g. "*STATIC", "*HEAT TRANSFER"
    parameters: str = ""  # parameters of the step's *NODE FILE card, repeated on the cards added here
    prints_ip: bool = False  # the step already prints element results per integration point
    steady: bool = True  # false: a transient heat step (a heat procedure without STEADY STATE)


@dataclass
class _Plan:
    """What will be written and what the reader may expect back."""

    text: str = ""  # the steps, preceded by the step writer's own model cards
    model_cards: str = ""  # node sets this module adds, written before the step text
    steps: list[_DeckStep] = field(default_factory=list)
    initial_temperature: float | None = None  # the uniform *INITIAL CONDITIONS temperature in the deck, K
    transient: tuple[float, int, int] | None = None  # transient thermal: time step in s, increments, stride kept
    results: int = 1  # results each print request of the deck is expected to produce
    total_time: float = 1.0
    binary: bool = False
    node_print: bool = False
    ip_print: bool = False
    supports: rx.SupportMap | None = None
    tie_points: rx.TiePoints | None = None  # set when a support holds nodes of a bonded contact written as *TIE
    fixed_t_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    contacts: list[ContactPlan] = field(default_factory=list)  # every contact, as it is written
    pairs: list[ContactPlan] = field(default_factory=list)  # the contacts written as contact pairs
    contact_nodes: np.ndarray | None = None  # mask of the nodes on their dependent sides
    starts: list[tuple[float, float, float]] = field(default_factory=list)  # m: rigid motions loose parts start with
    notes: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _cancelled(cancel: CancelFn | None) -> bool:
    if cancel is None:
        return False
    if isinstance(cancel, threading.Event):
        return cancel.is_set()
    try:
        return bool(cancel())
    except JobCancelled:
        return True


def _stop_if_cancelled(cancel: CancelFn | None, where: str) -> None:
    if _cancelled(cancel):
        raise JobCancelled(f"the CalculiX study was cancelled {where}")


def _note(name: str, message: str, **details: Any) -> Check:
    return Check(name=name, status="info", message=message, kind="note", details=details or None)


# -------------------------------------------------------------------------------------- validation
def _selector_ids(item: Any) -> tuple[list[int], list[int]]:
    item = getattr(item, "edges", item)  # an edge is named by the faces beside it
    faces: list[int] = []
    bodies: list[int] = []
    for name in ("faces", "faces_a", "faces_b"):
        sel = getattr(item, name, None)
        if sel is not None and sel.by == "id":
            faces += [int(i) for i in sel.ids]
    sel = getattr(item, "bodies", None)
    if sel is not None and sel.by == "id":
        bodies += [int(i) for i in sel.ids]
    return faces, bodies


def _resolved(study: StudySpec) -> bool:
    """True when every face selector is by id and every body selector is by id or ``all``."""
    for item in (*study.materials, *study.supports, *study.loads, *study.thermal, *study.contacts, *study.initial_velocity):
        for name in ("faces", "faces_a", "faces_b"):
            sel = getattr(getattr(item, "edges", item), name, None)
            if sel is not None and sel.by != "id":
                return False
        sel = getattr(item, "bodies", None)
        if sel is not None and sel.by not in ("id", "all"):
            return False
    return True


def _materials_table(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material] | None) -> dict[int, Material]:
    """Material of every body: the table where it has the body, else the study's assignment (the last wins)."""
    bodies = [int(b) for b in mesh.body_ids()]
    given = {int(k): v for k, v in (materials or {}).items()}
    table = dict(given)
    for assignment in study.materials:
        sel = assignment.bodies
        ids = bodies if sel.by == "all" else [int(i) for i in sel.ids]
        for b in ids:
            if b in bodies and b not in given:
                table[b] = get_material(assignment.material)
    missing = [b for b in bodies if b not in table]
    if missing:
        raise InputError(f"body(ies) {missing} have no material", code="material_missing",
                         hint="pass materials keyed by body id, or add a material assignment for every body")
    return {b: table[b] for b in bodies}


def _need(table: Mapping[int, Material], attribute: str, what: str, why: str) -> None:
    for body, material in table.items():
        if getattr(material, attribute) is None:
            raise InputError(f"material '{material.name}' of body {body} has no {what}", code="missing_property",
                             hint=f"{why} needs '{attribute}' on every material")


#: Names of ``fea.core.study.added_inputs`` this path reads; it refuses the others.
#: What it cannot do with one of these in a given study is said by ``steps_nonlinear.refused_inputs``.
HANDLED_INPUTS = ("loads.moment", "loads.temperature_linear", "loads.temperature_result", "supports.edge_displacement",
                  "thermal.view_factor", "initial_velocity", *(f"nonlinear.{name}" for name in NONLINEAR_CONTROLS))


#: The one refusal of the step writers that ``refusals`` leaves out: ``fea.studies.run`` says a contact in a linear study
#: itself before a run, with hints of its own that depend on the kind of the contact. ``run_refusals`` has it.
SAID_BY_THE_CALLER = frozenset({"ccx_contact_in_linear_study"})


def run_refusals(study: StudySpec, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None) -> list[Refusal]:
    """Every refusal a run of this study on CalculiX would meet before CalculiX starts, in the order the run raises them.

    Each entry is the message in plain words, with the ``code`` and the ``hint`` of the error. The entries come from
    where the run raises them: the inputs this path does not read (``HANDLED_INPUTS``), then the list of the step writer
    that owns the study type (``steps_linear.refused``, ``steps_nonlinear.refused``, which holds that of the contact
    writer). The writers raise the first entry of the same lists, so the two cannot differ. Nothing is written and
    nothing is run. The mesh and the materials are not needed; without the mesh the list leaves out what depends on it:
    the refusals of a bonded contact (``fea.ccx.contact.refused``). A displacement prescribed across an oblique
    frictionless face (``fea.ccx.bc``, code ``ccx_oblique_displacement``) is found in the run only.
    """
    out = [Refusal(f"it cannot use {text}", code="input_not_supported", hint="remove it from the study, or choose an engine that supports it")
           for name, text in added_inputs(study).items() if name not in HANDLED_INPUTS]
    if study.type in LINEAR_TYPES:
        from fea.ccx.steps_linear import refused as refused_linear

        out += refused_linear(study)
    elif study.type in EVENT_TYPES:
        from fea.ccx.steps_nonlinear import refused as refused_events

        out += refused_events(study, mesh, materials)
    return out


def refusals(study: StudySpec, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None) -> list[Refusal]:
    """What this study asks for that the CalculiX path cannot do, in plain words; empty when it can. Nothing is run.

    ``fea.studies.run.supported`` asks this, so that the answer before a run and the refusal in it are the same: it is
    ``run_refusals``, which the step writers raise from, without the refusal the caller states itself
    (``SAID_BY_THE_CALLER``). Each entry is a string that also carries the ``code`` and the ``hint`` of the error.
    """
    return [refusal for refusal in run_refusals(study, mesh, materials) if refusal.code not in SAID_BY_THE_CALLER]


def _validate(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material] | None, build: str,
              threads: int) -> tuple[dict[int, Material], list[Check]]:
    """Refuse what cannot run, with the platform's errors, before anything is written."""
    notes: list[Check] = []
    if build not in BUILDS:
        raise InputError(f"unknown CalculiX build '{build}'", code="bad_build", hint=f"one of {', '.join(BUILDS)}")
    if threads < 1:
        raise InputError(f"threads must be at least 1, got {threads}", code="bad_threads")
    settings().require_ccx(build)
    if mesh.n_tets == 0:
        raise InputError("the mesh has no elements", code="empty_mesh")
    mesh.validate()  # the deck writer checks it too, but only after it has opened the file
    if not _resolved(study):
        raise InputError("the study still has unresolved selectors", code="study_not_resolved",
                         hint="run fea.core.study.resolve_study on the study before solving")
    refuse_unhandled(study, "CalculiX", handled=HANDLED_INPUTS)
    unknown = unknown_keys(study)
    if unknown:
        raise InputError(f"unknown CalculiX option(s) in solver.extra: {', '.join(unknown)}", code="bad_option",
                         hint=f"the options are: {', '.join(sorted(EXTRA_OPTIONS))} (fea.ccx.extras says what each does)")
    kind = study.type
    if kind == StudyType.ELECTRONICS_COOLING:
        raise NotSupportedError("electronics cooling does not run on the CalculiX path",
                                code="ccx_study_type_unsupported", hint="use the in-house backend for this study type")
    mesh_faces = {int(f) for f in mesh.face_ids()}
    mesh_bodies = {int(b) for b in mesh.body_ids()}
    groups = (("support", study.supports), ("load", study.loads), ("thermal condition", study.thermal),
              ("contact", study.contacts), ("start velocity", study.initial_velocity), ("material assignment", study.materials))
    for what, items in groups:
        for index, item in enumerate(items):
            faces, bodies = _selector_ids(item)
            bad = sorted(set(faces) - mesh_faces)
            if bad:
                raise InputError(f"{what} {index} names face(s) {bad} that the mesh does not have", code="unknown_face",
                                 hint=f"the mesh has faces {sorted(mesh_faces)[:20]}", details={"faces": bad})
            bad = sorted(set(bodies) - mesh_bodies)
            if bad and what != "material assignment":
                raise InputError(f"{what} {index} names body(ies) {bad} that the mesh does not have",
                                 code="unknown_body", hint=f"the mesh has bodies {sorted(mesh_bodies)}",
                                 details={"bodies": bad})
            if any(hasattr(item, n) for n in ("faces", "faces_a")) and not faces:
                raise InputError(f"{what} {index} selects no faces", code="no_faces")
    notes += _interface_notes(mesh, study)
    table = _materials_table(mesh, study, materials)
    if kind in THERMAL_TYPES:
        _need(table, "conductivity", "thermal conductivity", "a thermal solve")
        if study.thermal_options.transient:
            _need(table, "specific_heat", "specific heat", "a transient thermal solve")
    if kind == StudyType.THERMAL_STRESS or any(isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for x in study.loads):
        if kind in STRUCTURAL_TYPES:
            _need(table, "thermal_expansion", "thermal expansion coefficient", "thermal strain")
    if kind in STRUCTURAL_TYPES and kind != StudyType.THERMAL_STRESS and study.thermal:
        notes.append(_note("thermal_conditions_ignored",
                           f"{len(study.thermal)} thermal condition(s) are ignored in a {kind.value} study"))
    if kind in (StudyType.THERMAL, StudyType.MODAL) and study.loads and not prestress.wanted(study):
        notes.append(_note("loads_ignored", f"{len(study.loads)} structural load(s) are ignored in a {kind.value} study"))
    if kind in STRUCTURAL_TYPES:
        notes += _check_restraint(mesh, study)
    return table, notes


def _interface_notes(mesh: Mesh, study: StudySpec) -> list[Check]:
    """Loads and thermal conditions on a face between two bodies act on one side of it only: say so.

    A conformal multi-body mesh lists every interface triangle twice, once per body, each under its own
    face id (``mesh.meta["interfaces"]`` holds the pairs). A surface built from one of those ids is the
    element faces of that body only.
    """
    pairs = mesh.meta.get("interfaces") or []
    try:
        partner = {int(a): int(b) for a, b in pairs} | {int(b): int(a) for a, b in pairs}
    except (TypeError, ValueError):
        return []
    hits: dict[int, int] = {}
    for item in (*study.loads, *study.thermal):
        if isinstance(item, FixedTemperature):  # held at the shared nodes: both bodies see it
            continue
        for face in _selector_ids(item)[0]:
            if face in partner:
                hits[face] = partner[face]
    if not hits:
        return []
    listed = ", ".join(f"{a} (other side: {b})" for a, b in sorted(hits.items()))
    return [_note("load_on_interface_face",
                  f"load(s) or thermal condition(s) are on face(s) between two bodies: {listed}. Each acts on "
                  "the element faces of its own body only", faces={str(a): b for a, b in sorted(hits.items())})]


def _check_restraint(mesh: Mesh, study: StudySpec) -> list[Check]:
    """The platform's rigid-body and conflicting-support check (``fea.fem.constraints.build_constraints``)."""
    from fea.fem.constraints import build_constraints

    try:
        # a body held only by a contact counts as free in that check, so contact models are not refused here
        # frequencies under load start with a static solve, which needs a held part although other modal studies do not
        held = True if prestress.wanted(study) else None
        constraints = build_constraints(mesh, study, require_restraint=False if study.contacts else held)
    except NotSupportedError as exc:
        if exc.code != "frictionless_not_planar":
            raise
        return [_note("restraint_check_skipped",
                      "a frictionless support lies on a curved face: CalculiX holds it along averaged nodal "
                      "normals, and the rigid-body check was skipped", **exc.details)]
    if constraints.rigid_body_modes:
        return [_note("rigid_body_modes",
                      f"the supports leave {constraints.rigid_body_modes} rigid-body motion(s) free: "
                      f"{'; '.join(constraints.free_motions)}", motions=list(constraints.free_motions))]
    return []


# ------------------------------------------------------------------------------------- deck text
def _transient_thermal(study: StudySpec) -> bool:
    return study.type in (StudyType.THERMAL, StudyType.THERMAL_STRESS) and bool(study.thermal_options.transient)


def _step_text(study: StudySpec, mesh: Mesh, table: Mapping[int, Material],
               temperatures: Mapping[str, np.ndarray] | None = None) -> str:
    """Model cards and steps from the step writer that owns this study type."""
    if _transient_thermal(study):
        from fea.ccx.steps_linear import transient_thermal_steps

        return transient_thermal_steps(study, mesh, table)
    if study.type in LINEAR_TYPES:
        from fea.ccx.steps_linear import build_steps

        return build_steps(study, mesh, table, temperatures=temperatures)
    from fea.ccx.steps_nonlinear import build_steps as build_event_steps

    return build_event_steps(study, mesh, table, temperatures=temperatures).text


def _planned_results(study: StudySpec, mesh: Mesh, table: Mapping[int, Material], plan: _Plan) -> int:
    """Results each print request of the deck will produce, as far as the study states it."""
    if plan.transient is not None:
        return plan.transient[1]  # every increment is written
    if study.type in EVENT_TYPES:
        from fea.ccx.steps_nonlinear import planned_outputs

        return planned_outputs(study, mesh, table)
    if study.type == StudyType.BUCKLING:
        return study.buckling.n_modes + 1
    return 1


def _keyword(line: str) -> str:
    return line.strip().upper()


def _scan_steps(lines: list[str]) -> list[tuple[int, int, _DeckStep]]:
    """``(first line, *END STEP line, step)`` of every ``*STEP`` block."""
    out: list[tuple[int, int, _DeckStep]] = []
    start: int | None = None
    step = _DeckStep(procedure="")
    for i, line in enumerate(lines):
        key = _keyword(line)
        if key.startswith("*END STEP"):
            if start is not None:
                out.append((start, i, step))
            start = None
        elif key.startswith("*STEP"):
            start, step = i, _DeckStep(procedure="")
        elif start is not None and key.startswith("*") and not key.startswith("**"):
            if not step.procedure:
                step.procedure = key.split(",")[0].strip()
                step.steady = step.procedure not in _HEAT_PROCEDURES or "STEADY STATE" in key
            if key.startswith("*NODE FILE") or key.startswith("*NODE OUTPUT"):
                head = "*NODE FILE" if key.startswith("*NODE FILE") else "*NODE OUTPUT"
                step.parameters = line.strip()[len(head):]
            if key.startswith("*EL PRINT") and "TOTALS" not in key:
                step.prints_ip = True
    return out


def _initial_temperature(lines: list[str]) -> float | None:
    """The temperature of a uniform ``*INITIAL CONDITIONS, TYPE=TEMPERATURE`` card on all nodes, or None."""
    for i, line in enumerate(lines[:-1]):
        key = _keyword(line).replace(" ", "")
        if key.startswith("*INITIALCONDITIONS") and "TYPE=TEMPERATURE" in key:
            data = [x.strip() for x in lines[i + 1].split(",")]
            following = lines[i + 2].strip() if i + 2 < len(lines) else "*"
            if len(data) == 2 and data[0].upper() == names.ALL_NODES and following.startswith("*"):
                try:
                    return float(data[1])
                except ValueError:
                    return None
            return None
    return None


def _id_lines(ids: np.ndarray) -> str:
    values = (np.asarray(ids, dtype=np.int64) + 1).tolist()
    return "".join(", ".join(str(v) for v in values[i : i + MAX_SET_ENTRIES]) + "\n"
                   for i in range(0, len(values), MAX_SET_ENTRIES))


def _model_kind(study: StudySpec, mesh: Mesh, table: Mapping[int, Material], contacts: list[ContactPlan]) -> tuple[bool | None, list[dict[str, Any]]]:
    """Whether a nonlinear or event study has nothing nonlinear in it, and how each contact is written; (None, []) for the linear types."""
    if study.type not in EVENT_TYPES:
        return None, []
    from fea.ccx.steps_nonlinear import is_linear_model

    rows = [{"index": p.index, "kind": p.kind, "method": p.method, "dependent": p.dependent, "reason": p.reason,
             "normal_stiffness": p.normal_stiffness, "stick_slope": p.stick_slope, "tie_tolerance": p.tie_tolerance, "notes": list(p.notes)}
            for p in contacts]
    return is_linear_model(study, mesh, table), rows


def _option(study: StudySpec, key: str, default: bool) -> bool:
    value = study.solver.extra.get(key)
    return default if value is None else bool(value)


def _joint_sides(study: StudySpec, contacts: list[ContactPlan], method: str = "tie") -> list[tuple[Any, Any]]:
    """The faces of the dependent and of the other side of every contact written by ``method``."""
    ties = []
    for contact in contacts:
        if contact.method == method:
            sides = {"a": study.contacts[contact.index].faces_a.ids, "b": study.contacts[contact.index].faces_b.ids}
            ties.append((sides[contact.dependent], sides["b" if contact.dependent == "a" else "a"]))
    return ties


def _tie_points(study: StudySpec, mesh: Mesh, contacts: list[ContactPlan], supports: rx.SupportMap | None) -> rx.TiePoints | None:
    """The joints written as ``*TIE``, when a support holds a node of one: only then do reactions pass through a tie."""
    if supports is None or supports.empty:
        return None
    ties = _joint_sides(study, contacts)
    if not ties or not np.isin(supports.nodes, mesh.face_nodes([f for tie in ties for side in tie for f in side])).any():
        return None
    return rx.tie_points(mesh, ties, max(contact.tie_tolerance for contact in contacts if contact.method == "tie"))


def _plan(study: StudySpec, mesh: Mesh, table: Mapping[int, Material],
          temperatures: Mapping[str, np.ndarray] | None = None) -> _Plan:
    """The deck text with the output requests the result contract needs, and what was asked for."""
    plan = _Plan()
    text = _step_text(study, mesh, table, temperatures)
    lines = text.splitlines()
    blocks = _scan_steps(lines)
    if not blocks:
        raise SolverError("the step writer returned no *STEP block", code="ccx_no_steps")
    plan.steps = [step for _, _, step in blocks]

    plan.initial_temperature = _initial_temperature(lines)
    plan.starts = started_with(lines)

    structural = study.type in STRUCTURAL_TYPES
    thermal = any(s.procedure in _HEAT_PROCEDURES for s in plan.steps)
    transient_heat = any(s.procedure in _HEAT_PROCEDURES and not s.steady for s in plan.steps)
    if structural and study.supports:
        plan.supports = rx.support_map(mesh, study.supports)
    if thermal:
        plan.fixed_t_nodes = rx.fixed_temperature_nodes(mesh, study)
    if study.type in EVENT_TYPES and study.contacts:
        contacts = plan.contacts = plan_contacts(study, mesh, table)
        plan.tie_points = _tie_points(study, mesh, contacts, plan.supports)
        plan.pairs = contact_pairs(contacts)
        plan.contact_nodes = dependent_nodes(study, mesh, plan.pairs) if plan.pairs else None
    if _transient_thermal(study):
        from fea.ccx.steps_linear import transient_increments

        plan.transient = transient_increments(study)

    # how many results each print request produces, for the size limits
    results = plan.results = _planned_results(study, mesh, table, plan)
    if study.type in EVENT_TYPES or transient_heat:
        duration = float(study.transient.duration) if study.transient is not None else 1.0
        plan.total_time = 1.0 if study.type == StudyType.NONLINEAR_STATIC else duration
    else:
        plan.total_time = float(len(plan.steps))
    plan.binary = _option(study, "ccx_frd_binary", mesh.n_nodes >= BINARY_FRD_NODE_THRESHOLD)
    plan.node_print = _option(study, "ccx_node_print", mesh.n_nodes * results <= NODE_PRINT_NODE_LIMIT)
    plan.ip_print = _option(study, "ccx_ip_stress", mesh.n_tets * results <= IP_STRESS_ELEMENT_LIMIT)
    stressed = any(s.procedure in _STRUCTURAL_PROCEDURES for s in plan.steps)
    if stressed and not plan.ip_print and not any(s.prints_ip for s in plan.steps):
        if study.solver.extra.get("ccx_ip_stress") is not None:
            reason = "it is switched off by solver.extra['ccx_ip_stress']"
        else:
            reason = (f"{mesh.n_tets} elements times {results} result(s) is above the limit of "
                      f"{IP_STRESS_ELEMENT_LIMIT}")
        plan.checks.append(_note(
            "stress_ip_not_produced",
            f"stress at the integration points was not printed: {reason}; the result has nodal stress only",
            n_elements=mesh.n_tets, results=results, limit=IP_STRESS_ELEMENT_LIMIT,
        ))

    model = ""
    if plan.supports is not None and not plan.supports.empty:
        model += f"*NSET, NSET={names.SUPPORT_NODES}\n" + _id_lines(plan.supports.nodes)
    if plan.tie_points is not None:
        model += f"*NSET, NSET={TIE_NODES}\n" + _id_lines(plan.tie_points.nodes)
    if plan.fixed_t_nodes.size:
        model += f"*NSET, NSET={names.FIXED_TEMPERATURE_NODES}\n" + _id_lines(plan.fixed_t_nodes)

    added: dict[int, str] = {}
    for _, end, step in blocks:
        p = step.parameters
        cards = ""
        if step.procedure in _STRUCTURAL_PROCEDURES:
            if plan.supports is not None and not plan.supports.empty:
                cards += f"*NODE PRINT, NSET={names.SUPPORT_NODES}, TOTALS=YES{p}\nRF\n"
            if plan.tie_points is not None:
                cards += f"*NODE PRINT, NSET={TIE_NODES}{p}\nRF\n"
            if plan.node_print:
                cards += f"*NODE PRINT, NSET={names.ALL_NODES}{p}\nU\n"
            if plan.ip_print and not step.prints_ip:
                cards += f"*EL PRINT, ELSET={names.ALL_ELEMENTS}{p}\nS\n"
        if step.procedure in _HEAT_PROCEDURES:  # a temperature-displacement step is both
            if plan.fixed_t_nodes.size:
                cards += f"*NODE PRINT, NSET={names.FIXED_TEMPERATURE_NODES}, TOTALS=YES{p}\nRFL\n"
            if plan.node_print:
                cards += f"*NODE PRINT, NSET={names.ALL_NODES}{p}\nNT\n"
        added[end] = cards

    plan.model_cards = model
    out: list[str] = []
    binary_names = (("*NODE FILE", "*NODE OUTPUT"), ("*EL FILE", "*ELEMENT OUTPUT"), ("*CONTACT FILE", "*CONTACT OUTPUT"))
    for i, line in enumerate(lines):
        if i in added:
            out.append(added[i])
        if plan.binary:
            key = _keyword(line)
            for ascii_name, binary_name in binary_names:
                if key.startswith(ascii_name):
                    line = binary_name + line.strip()[len(ascii_name):]
                    break
        out.append(line + "\n")
    plan.text = "".join(out)
    return plan


# ----------------------------------------------------------------------------------- reading
def _groups(frd: FrdData) -> list[list[FrdBlock]]:
    """Consecutive .frd blocks of one output event, the grouping ``to_result_steps`` uses for its steps."""
    groups: list[list[FrdBlock]] = []
    key = None
    for b in frd.blocks:
        k = (b.step, b.increment, b.output, b.ictype, b.value, b.mode)
        if k != key:
            groups.append([])
            key = k
        groups[-1].append(b)
    return groups


def _find(source: DatData | None, name: str, set_name: str, step: int, increment: int,
          mode: int | None) -> DatTable | None:
    """The per-node or per-point table of one result in a .dat or JSON file, or None."""
    if source is None:
        return None
    found = None
    for t in source.tables:
        if (not t.total and t.set_name == set_name and t.step == step and t.mode == mode
                and t.name.lower() == name and (t.increment is None or t.increment == increment)):
            found = t
    return found


def _nodal(table: DatTable, n_nodes: int, width: int, *, fill: float) -> np.ndarray | None:
    """A printed nodal table on all mesh nodes (node id k is mesh node k - 1); None if it does not fit."""
    if table.ids.shape[1] != 1 or table.values.shape[1] != width:
        return None
    idx = table.ids[:, 0] - 1
    if idx.size == 0 or idx.min() < 0 or idx.max() >= n_nodes:
        return None
    out = np.full((n_nodes, width), fill, dtype=np.float64)
    out[idx] = table.values
    return out


def _best_nodal(sources: list[tuple[str, DatData | None]], name: str, set_name: str, key: tuple[int, int, int | None],
                n_nodes: int, width: int, *, fill: float, complete: bool) -> tuple[np.ndarray, str] | None:
    """The most precise printed copy of a nodal result: ``(array, source name)``."""
    for label, source in sources:
        table = _find(source, name, set_name, *key)
        if table is None:
            continue
        arr = _nodal(table, n_nodes, width, fill=fill)
        if arr is None or (complete and not np.isfinite(arr).all()):
            continue
        return arr, label
    return None


def _sta_rows(path: str | None) -> list[tuple[int, int, float, float, float]]:
    """Converged increments in a ``.sta`` file: (step, increment, total time, step time, increment size).

    Rows of attempts that did not converge carry a ``U`` after the attempt number and are skipped.
    """
    rows: list[tuple[int, int, float, float, float]] = []
    if not path:
        return rows
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
            try:
                rows.append((int(parts[0]), int(parts[1]), float(parts[4]), float(parts[5]), float(parts[6])))
            except ValueError:
                continue
    return rows


def _failed_run(exc: SolverError) -> CcxRun | None:
    """The run inside the runner's ``ccx_failed`` error, as the runner recorded it."""
    data = exc.details.get("run")
    if exc.code != "ccx_failed" or not isinstance(data, dict):
        return None
    try:  # keys a later runner adds to the record are left out
        return CcxRun(**{k: v for k, v in data.items() if k in CcxRun.__dataclass_fields__})
    except TypeError:
        return None


def _stopped_run(exc: SolverError, study: StudySpec) -> CcxRun | None:
    """The run of an event study that CalculiX itself stopped part-way with converged increments on file."""
    run = _failed_run(exc) if study.type in EVENT_TYPES else None
    if run is None:
        return None
    if run.cancelled or run.timed_out or not run.errors:  # a crash prints no *ERROR: its files are not trusted
        return None
    if "frd" not in run.outputs:
        return None
    if _sta_rows(run.outputs.get("sta")):
        return run
    # An explicit step writes no .sta rows and has nothing that could fail to converge. Only the stop at the increment
    # limit is trusted: before any other error the numbers may have gone wrong already.
    limit = _is_explicit(study) and all(INCREMENT_LIMIT_MESSAGE in " ".join(e.split()) for e in run.errors)
    return run if limit else None


def _is_explicit(study: StudySpec) -> bool:
    return study.type == StudyType.DYNAMIC and study.transient is not None and study.transient.scheme == "explicit"


def _finished_increments(run: CcxRun, frd: FrdData) -> list[tuple[int, int, float, float]]:
    """The increments of a stopped run whose results count: (step, increment, total time, step time).

    From the ``.sta`` file, or for an explicit step, which writes none, every result in the ``.frd`` file that has all
    its fields (the last one may have been cut off).
    """
    rows = [row[:4] for row in _sta_rows(run.outputs.get("sta"))]
    if rows:
        return rows
    fields: dict[tuple[int, int, float], set[str]] = {}
    for b in frd.blocks:
        fields.setdefault((b.step, b.increment, float(b.value)), set()).add(b.name)
    whole = max(map(len, fields.values()), default=0)
    return [(step, increment, time, time) for (step, increment, time), names_ in fields.items() if len(names_) == whole]


def _reduced_modes_run(exc: SolverError, study: StudySpec) -> tuple[CcxRun, int] | None:
    """The run and the reduced mode count when the only ``*ERROR`` of a modal run is ``REDUCED_MODES_MESSAGE``.

    The named exception to "judge a run by its exit code and its log": CalculiX finished normally (exit code
    0, job finished) and every ``*ERROR`` line is that message in full. Anything else stays a failed run.
    """
    run = _failed_run(exc) if study.type == StudyType.MODAL else None
    if run is None or run.cancelled or run.timed_out or run.returncode != 0 or not run.finished:
        return None
    if not run.errors or "frd" not in run.outputs:
        return None
    reduced = 0
    for error in run.errors:
        match = REDUCED_MODES_MESSAGE.fullmatch(" ".join(error.split()))
        if match is None:
            return None
        reduced = int(match.group(1))
    return run, reduced


def _mode_meta(mode: int, value: float, group: list[FrdBlock], dat_modes: DatModes | None,
               json_modes: DatModes | None) -> tuple[float, dict[str, Any]]:
    """Frequency (best source) and the per-mode scalars of one eigenmode."""
    meta: dict[str, Any] = {"mode": mode, "frequency_source": "frd"}
    frequency = float(value)
    for label, modes in (("dat", dat_modes), ("json", json_modes)):
        if modes is None:
            continue
        hit = np.flatnonzero(modes.mode == mode)
        if hit.size != 1 or not math.isclose(float(modes.frequency[hit[0]]), value, rel_tol=MODE_MATCH_RTOL):
            continue
        j = int(hit[0])
        meta["eigenvalue"] = float(modes.eigenvalue[j])
        meta["omega"] = float(modes.omega[j])
        if label == "json":
            frequency = float(modes.frequency[j])
            meta["frequency_source"] = "json"
        if label != "dat":
            continue
        for attr, out_key in (("participation", "participation_factors"), ("effective_mass", "effective_mass")):
            rows = getattr(modes, attr)  # one row per entry of ``modes.mode``
            if rows is None or len(rows) != len(modes.mode) or not np.isfinite(rows[j]).all():
                continue
            meta[out_key] = {d: float(v) for d, v in zip(_DIRECTIONS, rows[j], strict=True)}
        total = modes.total_effective_mass
        if total is not None and "effective_mass" in meta:
            meta["effective_mass_fraction"] = {
                d: (float(meta["effective_mass"][d] / t) if t > 0.0 else 0.0)
                for d, t in zip(_DIRECTIONS, total, strict=True)
            }
    for b in group:
        for param, out_key in (("GM", "generalised_mass"), ("GK", "generalised_stiffness")):
            token = b.params.get(param, "").split()
            if token and out_key not in meta:
                try:
                    meta[out_key] = float(token[0])
                except ValueError:
                    pass
    meta["frequency_hz"] = frequency
    return frequency, meta


def _load_factor(study: StudySpec, time_value: float) -> Callable[[Any], float] | None:
    """Multiplier of each load at one result of an event; None means the full load."""
    from fea.fem.loads import amplitude_factor

    kind = study.type
    if kind == StudyType.NONLINEAR_STATIC:
        return lambda load: float(time_value)
    if kind in (StudyType.QUASI_STATIC, StudyType.DYNAMIC):
        duration = float(study.transient.duration) if study.transient is not None else 1.0

        def factor(load: Any) -> float:
            name = getattr(load, "amplitude", None)
            if name:
                return amplitude_factor(study, name, time_value)
            return 1.0 if kind == StudyType.DYNAMIC else min(max(time_value / duration, 0.0), 1.0)

        return factor
    if _transient_thermal(study):  # a load or heat load without an amplitude acts in full at every result
        return lambda item: amplitude_factor(study, getattr(item, "amplitude", None), time_value)
    return None


@dataclass
class _Totals:
    """Totals of the last loaded result, for the balance checks and the summary."""

    reaction: np.ndarray | None = None  # (3,) N
    applied: np.ndarray | None = None  # (3,) N
    reaction_scale: float = 0.0
    force_floor: float = 0.0  # N: below this a force total is rounding noise
    force_source: str = ""
    tie: rx.TieBalance | None = None  # when the reactions pass through a tie
    heat_reaction: float | None = None  # W
    heat_scale: float = 0.0  # W: sum of the absolute reaction heat
    heat_floor: float = 0.0  # W: below this a heat flow is rounding noise
    heat_applied: dict[str, float] = field(default_factory=dict)  # W by kind; "stored" is minus the stored heat
    heat_source: str = ""
    heat_transient: bool = False
    no_heat_rate: int = 0  # transient heat results whose rate of change could not be known


def _heat_rate(head: FrdBlock, temperature: np.ndarray, earlier: tuple[int, int, np.ndarray] | None,
               sizes: Mapping[tuple[int, int], float], initial: float | None) -> np.ndarray | None:
    """dT/dt in K/s over the increment a transient heat result closes, or None when it cannot be known.

    CalculiX integrates the heat equation with backward Euler, so the rate is the change since the increment
    before, over the increment size in the ``.sta`` file. ``earlier`` is (step, increment, temperature) of the
    heat result before this one; before the first increment stands the deck's uniform initial temperature.
    """
    dt = sizes.get((head.step, head.increment))
    if dt is None or dt <= 0.0:
        return None
    if earlier is None:
        if head.increment == 1 and initial is not None:
            return (temperature - initial) / dt
        return None
    step, increment, before = earlier
    last = max((i for s, i in sizes if s == step), default=-1)
    if (step, increment) == (head.step, head.increment - 1) or (
            head.increment == 1 and step == head.step - 1 and increment == last):
        return (temperature - before) / dt
    return None


def _pair_forces(dat: DatData | None, pairs: list[ContactPlan], step: int, increment: int, time_value: float) -> list[dict[str, Any] | None]:
    """The force totals of each contact pair at one result, or None for a pair whose totals were not printed.

    ``force`` (N) and ``moment`` (N m, about the origin) are what side b puts on side a, the convention of the contact
    history (``fea.core.results.HistorySeries``). CalculiX prints what acts on the dependent side, so the sign turns
    when that is side b. ``normal_force`` is positive where the sides press on each other (CalculiX counts tension).
    """
    def table(name: str, set_name: str) -> DatTable | None:
        found = None
        for t in dat.tables if dat is not None else []:
            if t.step == step and t.name == name and t.set_name == set_name and t.values.size and (
                    t.increment == increment if t.increment is not None else math.isclose(t.time, time_value, rel_tol=TIME_MATCH_RTOL)):
                found = t
        return found

    out: list[dict[str, Any] | None] = []
    for pair in pairs:
        total, area = (table(name, pair_set_name(pair)) for name in ("surface force and moment", "area and section forces"))
        if total is None or area is None or not (np.isfinite(total.values).all() and np.isfinite(area.values).all()):
            out.append(None)
            continue
        sign = 1.0 if pair.dependent == "a" else -1.0
        row = [sign * float(total.column(name)[0]) + 0.0 for name in ("fx", "fy", "fz", "mx", "my", "mz")]  # no -0.0
        out.append({"force": row[:3], "moment": row[3:], "area": float(area.column("area")[0]),
                    "normal_force": 0.0 - float(area.column("normal_force")[0]), "shear_force": float(area.column("shear_force")[0])})
    return out


def _open_pairs(forces: list[dict[str, Any] | None], study: StudySpec, mesh: Mesh, pairs: list[ContactPlan],
                pressure: np.ndarray | None) -> list[int]:
    """Positions of the pairs without force totals that are open: CalculiX prints none for a face-to-face contact that touches nowhere.

    ``pressure`` is the contact pressure of the same result. A pair is open when it is zero on the whole dependent side; a
    pair that has pressure and no totals stays unknown, and so does every pair of another contact type, which never has totals.
    """
    if pressure is None or contact_options(study).type != "surface_to_surface":
        return []
    return [k for k, (force, pair) in enumerate(zip(forces, pairs, strict=True))
            if force is None and (pressure[dependent_nodes(study, mesh, [pair])] == 0.0).all()]


def _contact_tension(study: StudySpec, mesh: Mesh, pairs: list[ContactPlan], pressure: np.ndarray | None) -> list[float | None]:
    """For each contact pair the pull in it over the push in it (0 when nothing pulls); None for a bonded one, without a pressure, and for
    node-to-face contact, whose springs pull a little by design (0.4 % of the push measured on a right result).

    Both are sums over the nodes of the dependent side of the size of the pressure times the area of the node.
    """
    out: list[float | None] = []
    can_pull = contact_options(study).type != "surface_to_surface"
    for pair in pairs:
        if pressure is None or can_pull or pair.method != "contact_pair":
            out.append(None)
            continue
        contact = study.contacts[pair.index]
        tris = mesh.face_tris(list((contact.faces_a if pair.dependent == "a" else contact.faces_b).ids))
        share = np.zeros(mesh.n_nodes)  # a twelfth of a facet to each corner, a quarter to each middle node: all positive
        np.add.at(share, mesh.tris[tris], mesh.tri_areas_normals(tris)[0][:, None] * np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0]) / 12.0)
        force = np.where(np.isfinite(pressure), pressure, 0.0) * share
        pull, push = float(-force[force < 0.0].sum()), float(force[force > 0.0].sum())
        out.append(0.0 if pull == 0.0 else pull / push if push > 0.0 else NO_BOUND)
    return out


def _false_contact(step: ResultStep) -> bool:
    """Whether a contact that can open pulls in this result (``CONTACT_TENSION_LIMIT``): then it is no solution."""
    return any(t is not None and t > CONTACT_TENSION_LIMIT for t in step.meta.get("contact", {}).get("tension", ()))


def _mark_after_false(steps: list[ResultStep], end: float) -> None:
    """Mark the results between the first false one and the ``end`` of the event: CalculiX still has a share of the overlap of the false
    state in them. Measured on the ball of ``hertz_sphere_flat``: up to 45 % off in the peak pressure, and nothing left at the end."""
    first = next((at for at, step in enumerate(steps) if _false_contact(step)), len(steps))
    for step in steps[first + 1:]:
        if "contact" in step.meta and float(step.value) < end * (1.0 - TIME_MATCH_RTOL):
            step.meta["contact"]["after_false"] = True


def _sound(steps: list[ResultStep]) -> list[ResultStep]:
    """The results whose largest values count: no false one and none marked by ``_mark_after_false``; all of them when none is left."""
    true = [step for step in steps if not _false_contact(step)]
    return [step for step in true if not step.meta.get("contact", {}).get("after_false")] or true or steps


def _build_steps(mesh: Mesh, study: StudySpec, table: Mapping[int, Material], plan: _Plan, frd: FrdData,
                 dat: DatData | None, js: DatData | None, run: CcxRun) -> tuple[list[ResultStep], _Totals, dict[str, str]]:
    """Contract steps from the three result files."""
    n = mesh.n_nodes
    supports = plan.supports
    heated = any(s.procedure in _HEAT_PROCEDURES for s in plan.steps)
    # The reader limits CalculiX's nodal force and heat to the supported directions and the held nodes. What
    # was applied (and, in a transient, stored) there is subtracted below, from the most precise copy of each
    # result and with the pressure on the displaced faces, so nothing is subtracted in the reader: this
    # module owns the applied-load subtraction and passes no ``applied_force``.
    known = supports.mask.copy() if supports is not None else np.zeros((n, 3), dtype=bool)
    if plan.tie_points is not None:  # their nodal force goes into the reactions
        known[plan.tie_points.nodes] = True
    steps = to_result_steps(
        frd, mesh,
        supported=known,
        fixed_temperature=plan.fixed_t_nodes if heated else None,
        applied_heat=lambda step: np.zeros(n),
        contact_nodes=plan.contact_nodes,
    )
    groups = _groups(frd)
    if len(groups) != len(steps):
        raise SolverError("the .frd blocks could not be matched to result steps", code="ccx_step_mismatch",
                          details={"groups": len(groups), "steps": len(steps)})
    totals = _Totals()
    sources_used: dict[str, str] = {}
    force_parts: list[tuple[Any, np.ndarray]] | None = None
    buckle_seen: dict[int, int] = {}
    increment_size = {(row[0], row[1]): row[4] for row in _sta_rows(run.outputs.get("sta"))}
    if plan.transient is not None:  # fixed increments: known without the .sta file too
        for k in range(1, plan.transient[1] + 1):
            increment_size.setdefault((1, k), plan.transient[0])
    earlier_heat: tuple[int, int, np.ndarray] | None = None
    lo, hi = mesh.bbox()
    size = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    stiffest = max(float(m.youngs_modulus) for m in table.values())
    conductive = max(float(m.conductivity or 0.0) for m in table.values())
    # with large deformation CalculiX applies pressure to the current surface
    follower = study.type in EVENT_TYPES and bool(study.nonlinear.large_deformation)
    yield_laws = _yield_laws(study, table)

    for step, group in zip(steps, groups, strict=True):
        head = group[0]
        deck_step = plan.steps[head.step - 1] if 0 < head.step <= len(plan.steps) else _DeckStep(procedure="")
        heat_step = deck_step.procedure in _HEAT_PROCEDURES
        mode: int | None = None
        if head.ictype == 2:
            mode = head.mode if head.mode is not None else head.output
        elif head.ictype == 4:
            seen = buckle_seen.get(head.step, 0)
            buckle_seen[head.step] = seen + 1
            mode = seen if seen > 0 else None
        key = (head.step, head.increment, mode)
        eigen = deck_step.procedure in _EIGEN_PROCEDURES
        printed = [("dat", dat)] if eigen else [("json", js), ("dat", dat)]
        fields, where = step.node_fields, {name: "frd" for name in step.node_fields}
        step.meta.update({"step": int(head.step), "increment": int(head.increment)})

        # kind and value in the contract's terms
        time_value = float(head.value)
        if step.kind == "mode":
            dat_modes = next((m for m in (dat.modes if dat else []) if m.step == head.step), None)
            json_modes = next((m for m in (js.modes if js else []) if m.step == head.step), None)
            step.value, meta = _mode_meta(int(mode or 0), step.value, group, dat_modes, json_modes)
            step.meta.update(meta)
            step.label = f"mode {meta['mode']}: {step.value:.6g} Hz"
        elif step.kind == "buckling_mode":
            step.meta.update({"mode": int(mode or 0), "load_factor": float(step.value)})
            step.label = f"buckling mode {mode}: load factor {step.value:.6g}"
        elif study.type in EVENT_TYPES:
            step.meta.update({"time": time_value, "converged": True})
            if study.type == StudyType.NONLINEAR_STATIC:
                step.kind, step.value = "increment", time_value
                step.label = f"increment {head.increment}: load factor {time_value:.6g}"
            else:
                step.kind, step.value = "time", time_value
                step.label = f"time {time_value:.6g} s"
        elif heat_step and deck_step.steady:
            step.kind, step.value, step.label = "thermal", 1.0, "steady heat transfer"
        elif heat_step:
            step.kind, step.value, step.label = "time", time_value, f"time {time_value:.6g} s"
            step.meta.update({"time": time_value})
            if (head.step, head.increment) in increment_size:
                step.meta["time_step"] = float(increment_size[(head.step, head.increment)])
        else:
            step.kind, step.value = "static", 1.0
            step.label = "base state of the buckling step" if head.ictype == 4 else "static"

        # more precise copies of the nodal results
        if "displacement" in fields and step.kind != "mode":
            best = _best_nodal(printed, "displacements", names.ALL_NODES, key, n, 3, fill=np.nan, complete=True)
            if best is not None:
                fields["displacement"], where["displacement"] = best
        if "temperature" in fields:
            best = _best_nodal(printed, "temperatures", names.ALL_NODES, key, n, 1, fill=np.nan, complete=True)
            if best is not None:
                fields["temperature"], where["temperature"] = best[0][:, 0].copy(), best[1]

        # reactions: CalculiX's internal nodal force minus the applied nodal load, on the constrained directions
        if "reaction_force" in fields and supports is not None:
            internal = fields["reaction_force"]  # the .frd copy, on the supported directions
            best = _best_nodal(printed, "forces", names.SUPPORT_NODES, key, n, 3, fill=0.0, complete=False)
            if best is not None and plan.tie_points is not None:
                tied = _best_nodal(printed, "forces", TIE_NODES, key, n, 3, fill=np.nan, complete=False)
                if tied is None or tied[1] != best[1]:
                    best = None  # both from one file: the .frd copy has every node
                else:
                    best[0][plan.tie_points.nodes] = tied[0][plan.tie_points.nodes]
            if best is not None:
                internal, where["reaction_force"] = best
            if step.kind in ("mode", "buckling_mode"):
                applied = np.zeros((n, 3))
            else:
                if force_parts is None:
                    force_parts = rx.applied_force_parts(mesh, study, table)
                factor = _load_factor(study, time_value)
                applied = np.zeros((n, 3))
                for load, vector in force_parts:
                    if follower and isinstance(load, PressureLoad) and "displacement" in fields:
                        vector = rx.deformed_pressure(mesh, load, fields["displacement"])
                    applied += (1.0 if factor is None else factor(load)) * vector
            if plan.tie_points is not None and "displacement" in fields:
                reaction, totals.tie = rx.tie_reaction(internal, applied, fields["displacement"], supports, plan.tie_points,
                                                       digits=SOURCE_DIGITS[where["displacement"]])
            else:
                reaction = rx.reaction_force(internal, applied, supports)
            fields["reaction_force"] = reaction
            if step.kind not in ("mode", "buckling_mode"):
                totals.reaction, totals.applied = reaction.sum(axis=0), applied.sum(axis=0)
                totals.reaction_scale = float(np.linalg.norm(np.abs(reaction).sum(axis=0)))
                largest = float(np.abs(fields["displacement"]).max()) if "displacement" in fields else 0.0
                totals.force_floor = BALANCE_NOISE * stiffest * size * largest
                totals.force_source = where["reaction_force"]

        # heat the fixed temperatures put in: the conducted nodal heat minus what was applied at those nodes
        if heat_step and "temperature" in fields:
            temperature = fields["temperature"]
            conducted, source = fields.pop("reaction_heat", None), "frd"  # the .frd copy, on the held nodes
            where.pop("reaction_heat", None)
            best = _best_nodal([("dat", dat)], "heat generation", names.FIXED_TEMPERATURE_NODES, key, n, 1, fill=0.0,
                               complete=False)
            if best is not None:
                conducted, source = best[0][:, 0], "dat"
            # in a transient the heat loads follow their amplitudes (value at the end of the increment)
            parts = rx.applied_heat(mesh, study, temperature,
                                    factor=None if deck_step.steady else _load_factor(study, time_value))
            if not deck_step.steady:  # CalculiX's nodal heat leaves out what the nodes store
                rate = _heat_rate(head, temperature, earlier_heat, increment_size, plan.initial_temperature)
                if rate is None:
                    conducted = None
                    totals.no_heat_rate += 1
                else:
                    parts["stored"] = -rx.stored_heat(mesh, table, rate)
            earlier_heat = (head.step, head.increment, temperature)
            if conducted is not None:
                applied_q = sum(parts.values())
                fields["reaction_heat"] = rx.reaction_heat(conducted, applied_q, plan.fixed_t_nodes)
                where["reaction_heat"] = source
                totals.heat_reaction = float(fields["reaction_heat"].sum())
                totals.heat_scale = float(np.abs(fields["reaction_heat"]).sum())
                totals.heat_floor = BALANCE_NOISE * conductive * size * float(np.abs(temperature).max())
                totals.heat_applied = {k: float(v.sum()) for k, v in parts.items()}
                totals.heat_source = source
                totals.heat_transient = not deck_step.steady
        elif "reaction_heat" in fields:  # nodal heat outside a heat-transfer step is not a reaction
            del fields["reaction_heat"]
            where.pop("reaction_heat", None)

        if any(name in fields for name in CONTACT_FIELDS.values()):
            forces = _pair_forces(dat, plan.pairs, int(head.step), int(head.increment), time_value)
            opened = _open_pairs(forces, study, mesh, plan.pairs, fields.get("contact_pressure"))
            for k in opened:  # no totals because nothing touches: the force is zero, not unknown
                forces[k] = {"force": [0.0] * 3, "moment": [0.0] * 3, "area": 0.0, "normal_force": 0.0, "shear_force": 0.0}
            step.meta["contact"] = {"pair_force": [None if f is None else f["force"] for f in forces], "pairs": forces, "open": opened,
                                    "tension": _contact_tension(study, mesh, plan.pairs, fields.get("contact_pressure"))}
            if _false_contact(step):  # CalculiX took it for converged
                step.meta["converged"] = False

        # stress at the integration points
        stresses = _find(dat, "stresses", names.ALL_ELEMENTS, *key)
        if stresses is not None and stresses.ids.shape[1] == 2 and len(stresses.columns) == 6:
            sip = ip_stress(stresses, mesh)
            if np.isfinite(sip).all():
                step.elem_fields["stress_ip"] = sip
                where["stress_ip"] = "dat"

        for name in list(fields):
            fields[name] = np.ascontiguousarray(fields[name], dtype=np.float64)
        # CalculiX's fit of the stress to the nodes overshoots where the stress stops at yield
        if yield_laws and "stress" in fields and "plastic_strain" in fields and np.isfinite(fields["stress"]).all():
            fields["stress"], limit = limit_to_yield(mesh, fields["stress"], yield_laws, fields["plastic_strain"],
                                                     step.elem_fields.get("stress_ip"))
            step.meta["yield_limit"] = limit.record()
        for name in ("displacement", "temperature"):
            if name in fields and not np.isfinite(fields[name]).all():
                bad = int((~np.isfinite(fields[name])).sum())
                raise SolverError(f"CalculiX returned {bad} non-finite {name} value(s)", code="ccx_nonfinite_result",
                                  details={"field": name, "step": int(head.step), "run": run.to_dict()})
        step.meta["sources"] = dict(where)
        for name, source in where.items():
            previous = sources_used.get(name)
            if previous is None or SOURCE_DIGITS[source] < SOURCE_DIGITS[previous]:
                sources_used[name] = source

    _mark_after_false(steps, float(plan.total_time))
    if run.increments and study.type in EVENT_TYPES:
        steps[-1].meta.update({"increments_total": int(run.increments), "iterations_total": int(run.iterations or 0)})
    if plan.transient is not None and steps:
        # every increment was written (the stored heat needs two consecutive ones); keep what the study asked for
        every = plan.transient[2]
        last = max(int(s.meta["increment"]) for s in steps)
        steps = [s for s in steps if int(s.meta["increment"]) % every == 0 or int(s.meta["increment"]) == last]
        for index, step in enumerate(steps):
            step.index = index
    return steps, totals, sources_used


def _yield_laws(study: StudySpec, table: Mapping[int, Material]) -> dict[int, Material]:
    """The bodies whose deck material has *PLASTIC (as ``fea.ccx.model`` writes it): body id -> material."""
    if study.type not in EVENT_TYPES or not study.nonlinear.plasticity:
        return {}
    return {body: m for body, m in table.items() if m.plastic_curve or m.yield_strength is not None}


# -------------------------------------------------------------------------- checks and summary
def _convergence_limits(study: StudySpec) -> dict[str, float | int] | None:
    """The limits the increments of a nonlinear run converged to, CalculiX's own where the study gives none; None without iterations."""
    from fea.ccx.steps_nonlinear import FIELD_DEFAULTS, TIME_INCREMENTATION_DEFAULTS, nonlinear_controls

    if study.type not in EVENT_TYPES or (study.type == StudyType.DYNAMIC and study.transient is not None and study.transient.scheme == "explicit"):
        return None
    given = nonlinear_controls(study)
    return {
        "residual_tolerance": float(FIELD_DEFAULTS["RN"] if given.residual_tolerance is None else given.residual_tolerance),
        # CalculiX eases the residual limit to this from the iteration named on
        "residual_tolerance_late": float(FIELD_DEFAULTS["RP"]), "late_from_iteration": int(TIME_INCREMENTATION_DEFAULTS["IP"]),
        "correction_tolerance": float(FIELD_DEFAULTS["CN"] if given.correction_tolerance is None else given.correction_tolerance),
        "max_iterations": int(TIME_INCREMENTATION_DEFAULTS["IC"] if given.max_iterations is None else given.max_iterations)}


def _run_check(run: CcxRun, stop: dict[str, Any] | None = None) -> Check:
    """The run itself: finished cleanly, or stopped by CalculiX part-way (``stop`` from ``_stop_facts``)."""
    details = {"returncode": run.returncode, "warnings": run.warnings[:20], "solver": run.solver}
    if stop is None:
        errors = "no *ERROR in the log"
        if run.errors:  # only the reduced eigenvalue request gets this far (``_reduced_modes_run``)
            errors = "the only *ERROR in the log is the reduced eigenvalue request (see modes_reduced)"
            details["errors_accepted"] = [" ".join(e.split()) for e in run.errors]
        message = f"CalculiX finished: return code {run.returncode}, {errors}, {len(run.warnings)} warning(s)"
        return Check(name="ccx_run", status="pass", message=message, details=details)
    details.update(stop)
    message = (f"CalculiX stopped before the end of the study: {stop['reason']}. The result holds the "
               f"{stop['results']} converged result(s); the last converged increment is at "
               f"{stop['quantity']} {stop['reached']:.6g} of {stop['target']:.6g}")
    return Check(name="ccx_run", status="fail", message=message, value=float(stop["reached"]),
                 limit=float(stop["target"]), details=details)


def _stop_facts(study: StudySpec, run: CcxRun, plan: _Plan, rows: list[tuple[int, int, float, float]], n_results: int,
                dropped: int) -> dict[str, Any]:
    """Where a stopped event run got to, from its last finished increment (``_finished_increments``)."""
    step, increment, total_time, step_time = rows[-1]
    static = study.type == StudyType.NONLINEAR_STATIC
    reason = " ".join(run.errors[0].split()) if run.errors else f"return code {run.returncode}"
    reason = reason.split(" [JSON]")[0]  # the MultiSolver's export line can follow the message in the log
    return {
        "reason": reason, "errors": [" ".join(e.split()) for e in run.errors[:5]],
        "quantity": "load factor" if static else "time",
        "reached": float(step_time if static else total_time), "target": float(plan.total_time),
        "converged_increments": max(increment, len(rows)) if _is_explicit(study) else len(rows),
        "last_step": step, "last_increment": increment,
        "results": int(n_results), "unconverged_results_dropped": int(dropped),
    }


def _modes_check(study: StudySpec, steps: list[ResultStep], reduced: int) -> Check:
    """The warning for a modal run that asked for more modes than the model has."""
    asked = int(study.modal.n_modes)
    found = sum(1 for s in steps if s.kind == "mode")
    return Check(
        name="modes_reduced", status="warn", value=float(found), limit=float(asked),
        message=(f"{asked} modes were asked for and the model has {found}: CalculiX reduced the request to "
                 f"{reduced} (\"too many eigenvalues requested\") and returned those"),
        details={"requested": asked, "reduced_to": int(reduced), "found": found},
    )


def _frequency_range(study: StudySpec) -> str:
    """The bounds a modal study sets on its frequencies, in words."""
    low, high = study.modal.min_frequency, study.modal.max_frequency
    if not low and high is not None:
        return f"at or below {high:g} Hz"
    return f"at or above {low:g} Hz" + (f" and at or below {high:g} Hz" if high is not None else "")


def _lower_bound_check(study: StudySpec, steps: list[ResultStep], reduced: int | None) -> list[Check]:
    """What ``modal.min_frequency`` did to the number of modes.

    CalculiX computes the ``n_modes`` lowest modes and leaves out those outside the bounds; it has no way to start at
    the lower one. The modes keep their numbers, so the first number that came back says how many lie below, and the
    last one whether the computed modes went past the upper bound (the range is then known to be complete).
    """
    numbers = sorted(int(s.meta["mode"]) for s in steps if s.kind == "mode")
    if not study.modal.min_frequency or not numbers or numbers[0] == 1:
        return []
    asked, found, below = int(study.modal.n_modes), len(numbers), numbers[0] - 1
    computed = asked if reduced is None else int(reduced)
    complete = numbers[-1] < computed or reduced is not None
    message = (f"{asked} modes were asked for and {found} came back {_frequency_range(study)}: CalculiX computes the lowest modes "
               f"from 0 Hz on and leaves out those below the lower bound, here {below}. ")
    if complete:
        message += "It computed all the modes in that range, so none is missing"
    else:
        message += (f"There can be more modes in the range. Ask for {asked + below} modes (modal.n_modes) to get {asked} above the bound, or set "
                    "solver.backend to 'inhouse', which starts at the bound and gives the full count")
    return [Check(name="modes_below_lower_bound", status="info" if complete else "warn", kind="note", message=message, value=float(found), limit=float(asked),
                  details={"requested": asked, "found": found, "below_the_bound": below, "computed": computed, "range_complete": complete,
                           "min_frequency": float(study.modal.min_frequency)})]


def _no_mode_in_range(exc: SolverError, study: StudySpec, dat: DatData | None, reduced: int | None) -> SolverError | None:
    """The error for a modal run whose computed modes all lie outside the study's bounds; None for any other run.

    CalculiX finishes such a run with an empty eigenvalue table and a ``.frd`` file without a node block, which reads
    like a file that was cut off (``exc``).
    """
    if exc.code != "frd_no_nodes" or study.type != StudyType.MODAL or not study.modal.min_frequency or dat is None or dat.modes:
        return None
    if not any(EMPTY_MODES_WARNING in w for w in dat.warnings) or any("eigenvalue row left out" in w for w in dat.warnings):
        return None  # the table itself is missing or damaged: that is a file problem
    return _outside_error(study, reduced)


def _outside_error(study: StudySpec, reduced: int | None) -> SolverError:
    computed = int(study.modal.n_modes) if reduced is None else int(reduced)
    return SolverError(
        f"none of the {computed} lowest modes is {_frequency_range(study)}: CalculiX computes the lowest modes from 0 Hz on and leaves out "
        "those outside the bounds", code="ccx_no_mode_in_range",
        hint=("ask for more modes (modal.n_modes), lower modal.min_frequency, or set solver.backend to 'inhouse', which starts at the lower bound"
              if study.modal.min_frequency else "raise modal.max_frequency, or leave it out"),
        details={"requested": int(study.modal.n_modes), "computed": computed, "min_frequency": study.modal.min_frequency,
                 "max_frequency": study.modal.max_frequency})


# ------------------------------------------------------------------------------- frequencies under load
def _loaded_state_check(mesh: Mesh, study: StudySpec, table: Mapping[int, Material], dat: DatData | None, steps: list[ResultStep],
                        threads: int) -> Check:
    """Stop a modal study with ``modal.prestress`` whose loads are past the buckling load; the check of a stable one.

    CalculiX does not stop there. It prints 0 Hz for a mode with a negative eigenvalue, so the eigenvalues are read from
    the ``.dat`` table. That table can miss one: CalculiX finds the modes nearest to zero, on both sides, and a column at
    1.9 times its buckling load asked for one mode gave a healthy 27.5 Hz (measured on 2.24; the true lowest eigenvalue
    is -78,265). So the negative eigenvalues are counted as well, from the platform's own matrices for the same state.
    Without a solver that counts, the check says up to where the table rules an unstable motion out.
    """
    from fea.solvers.prestress import beyond_buckling, count_unstable

    rows = [m for m in (dat.modes if dat is not None else []) if m.eigenvalue.size]
    if not rows:
        raise SolverError("CalculiX wrote no eigenvalue for the loaded part, so it is not known whether it is stable", code="prestress_not_verified",
                          hint="look at the .dat file in the work folder, or run a buckling study first")
    values = np.concatenate([m.eigenvalue for m in rows])
    if values.min() <= 0.0:
        raise beyond_buckling()  # how many there are is not known: the table holds those near zero only
    static = next((s for s in steps if s.kind == "static"), None)
    reasons: list[str] = []
    count, counter = None, ""
    if static is None or "displacement" not in static.node_fields:
        reasons.append("the static state was not in the result")
    else:
        try:
            count, counter = count_unstable(_loaded_stiffness(mesh, study, table, static.node_fields["displacement"]), reasons, threads=threads)
        except (FeaError, MemoryError) as exc:
            reasons.append(getattr(exc, "message", None) or str(exc) or type(exc).__name__)
    if count:
        raise beyond_buckling(count=count)
    if count == 0:
        return Check(name="prestress_stable", status="pass", value=0.0, limit=0.0, details={"counted_by": counter},
                     message=f"the part is stable under its loads: its stiffness has no negative direction (counted by {counter})")
    reach = math.sqrt(float(values.max())) / (2.0 * math.pi)
    return Check(name="prestress_stable", status="warn", details={"reasons": reasons, "ruled_out_to_hz": reach},
                 message=("it was not fully checked that the part is stable under its loads"
                          f" ({'; '.join(reasons) or 'no solver that counts negative pivots is installed'}). CalculiX finds the modes nearest to zero, "
                          f"and none of them is unstable; a motion that grows faster than {reach:.4g} Hz would not be among them. Run a buckling study to be sure"))


def _loaded_stiffness(mesh: Mesh, study: StudySpec, table: Mapping[int, Material], displacement: np.ndarray) -> Any:
    """``K + K_g + K_p`` on the unknowns, for the static state CalculiX found and with its integration rule."""
    from fea.fem.assembly import assemble_stiffness
    from fea.fem.constraints import build_constraints
    from fea.fem.recovery import strain_stress_ip

    constraints = build_constraints(mesh, study, require_restraint=True)
    _, stress_ip = strain_stress_ip(mesh, table, np.asarray(displacement, dtype=np.float64).ravel(), rule_points=CALCULIX_POINTS)
    added = prestress.prestress_stiffness(mesh, study, table, constraints, stress_ip, rule_points=CALCULIX_POINTS)
    return constraints.reduce_matrix(assemble_stiffness(mesh, table, rule_points=CALCULIX_POINTS)) + added.matrix


def _within_bounds(study: StudySpec, steps: list[ResultStep], dat: DatData, reduced: int | None) -> tuple[list[ResultStep], DatData]:
    """The modes inside the study's bounds, with the numbers they had, and the mass table of just those.

    The deck of a loaded part carries no bounds (``steps_linear``), so they are applied here.
    """
    low, high = study.modal.min_frequency, study.modal.max_frequency
    if not low and high is None:
        return steps, dat

    def inside(frequency: float) -> bool:
        return (not low or frequency >= low) and (high is None or frequency <= high)

    kept = [s for s in steps if s.kind != "mode" or inside(float(s.value))]
    if not any(s.kind == "mode" for s in kept):
        raise _outside_error(study, reduced)
    for index, step in enumerate(kept):
        step.index = index
    numbers = [int(s.meta["mode"]) for s in kept if s.kind == "mode"]
    tables = []
    for m in dat.modes:
        rows = np.isin(m.mode, numbers)
        fraction = m.mass_fraction
        if m.effective_mass is not None and len(m.effective_mass) == len(rows) and m.total_effective_mass is not None:
            total = m.total_effective_mass
            fraction = np.divide(m.effective_mass[rows].sum(axis=0), total, out=np.zeros_like(total), where=total > 0.0)
        tables.append(replace(m, mass_fraction=fraction))
    return kept, replace(dat, modes=tables)


def _energy_totals(dat: DatData | None, name: str) -> list[float]:
    """A whole-model energy printed after every result, in file order."""
    if dat is None:
        return []
    return [float(t.values.ravel()[0]) for t in dat.tables
            if t.total and t.name.lower() == name and t.set_name == names.ALL_ELEMENTS and t.values.size]


def _inertia_check(dat: DatData | None) -> list[Check]:
    """Whether a transient thermal stress run stayed quasi-static: kinetic against strain energy."""
    strain, kinetic = _energy_totals(dat, "total internal energy"), _energy_totals(dat, "total kinetic energy")
    if not strain or len(strain) != len(kinetic):
        return []
    ratios = [k / s for s, k in zip(strain, kinetic, strict=True) if s > 0.0]
    if not ratios:
        return []
    value = float(max(ratios))
    ok = value <= QUASI_STATIC_ENERGY_LIMIT
    message = (f"largest kinetic energy over strain energy is {value:.2e}: "
               + ("the mechanical response is quasi-static" if ok else
                  "inertia took part in the mechanical response. CalculiX integrates the mechanical part of "
                  "a transient thermal stress step as dynamics; the time step is not long against the "
                  "structure's periods, so the displacements and stresses are those of a vibration"))
    return [Check(name="quasi_static_response", status="pass" if ok else "warn", message=message, value=value,
                  limit=QUASI_STATIC_ENERGY_LIMIT, details={"results": len(ratios), "last": float(ratios[-1])})]


def _energy_bound(mesh: Mesh, study: StudySpec, table: Mapping[int, Material], steps: list[ResultStep] | None = None) -> float | None:
    """Most energy (J) the loads can have put into the model by the end of the event; None when that is not known.

    With ``E`` the kinetic plus strain energy and loads ``f``, ``dE/dt <= f.v <= |M^-1/2 f| sqrt(2 E)``, so
    ``sqrt(2 E) <= sqrt(2 E_start) + duration * max |M^-1/2 f|``. Contact, damping and yielding only take energy out. Not known with a
    prescribed motion or a temperature change, which put energy in by themselves.

    That bound knows nothing of how far the model moved, and it is far above any real run (255 J where the loads did 0.049 J),
    so a run that went wrong passed it too. With the ``steps`` of the result the bound is the smaller of it and what the
    result itself allows: the energy of the start velocity plus, for each load, the size of its nodal forces times the
    largest displacement of their nodes in the stored steps. A constant force does the work ``f.u``; one that follows an
    amplitude ``a(t)`` does ``a f.u`` less the integral of ``a' f.u``, which is at most the largest ``|a|`` plus the sum
    of its changes, times that product.
    """
    from fea.fem.assembly import element_mass
    from fea.fem.loads import initial_velocity_field

    moved = any(value for s in study.supports if isinstance(s, Displacement | EdgeDisplacement) for value in (s.ux, s.uy, s.uz))
    if moved or any(isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for x in study.loads):
        return None
    mass = np.bincount(mesh.tets.ravel(), weights=element_mass(mesh, dict(table), lumped=True).ravel(), minlength=mesh.n_nodes)
    if not (mass > 0.0).all():
        return None
    largest = {a.name: max((abs(y) for _, y in a.points), default=0.0) for a in study.amplitudes}
    push = sum(largest.get(getattr(load, "amplitude", None), 1.0) * math.sqrt(float((f**2 / mass[:, None]).sum()))
               for load, f in rx.applied_force_parts(mesh, study, table))
    speed = initial_velocity_field(mesh, study, table) if study.initial_velocity else None
    start = 0.0 if speed is None else math.sqrt(float((mass[:, None] * np.asarray(speed).reshape(-1, 3) ** 2).sum()))
    bound = 0.5 * (start + float(study.transient.duration) * push) ** 2
    moved = [np.linalg.norm(s.node_fields["displacement"], axis=1) for s in steps or [] if "displacement" in s.node_fields]
    if not moved:
        return bound
    furthest = np.max(moved, axis=0)
    swing = {a.name: max((abs(y) for _, y in a.points), default=0.0) + sum(abs(b[1] - a_[1]) for a_, b in zip(a.points, a.points[1:], strict=False))
             for a in study.amplitudes}
    work = sum(swing.get(getattr(load, "amplitude", None), 1.0) * float((np.linalg.norm(f, axis=1) * furthest).sum())
               for load, f in rx.applied_force_parts(mesh, study, table))
    return min(bound, 0.5 * start**2 + work)


def _energy_check(mesh: Mesh, study: StudySpec, table: Mapping[int, Material], steps: list[ResultStep], dat: DatData | None) -> Check:
    """Whether a dynamic run stayed a solution: finite, and no more energy in it than the loads can have put there."""
    strain, kinetic = _energy_totals(dat, "total internal energy"), _energy_totals(dat, "total kinetic energy")
    # the fields of ``CCX_FIELDS`` say nothing about the motion, and the contact ones have no value on most nodes
    finite = all(np.isfinite(field).all() for s in steps for name, field in s.node_fields.items() if name not in CCX_FIELDS)
    totals = [abs(s) + abs(k) for s, k in zip(strain, kinetic, strict=False)]
    if not finite or not all(math.isfinite(e) for e in totals):
        return Check(name="energy_growth", status="fail", message="the result holds numbers that are not finite: the time integration broke down: " + ENERGY_ADVICE)
    bound = _energy_bound(mesh, study, table, steps)
    if bound is None or not totals:
        why = "a prescribed motion or a temperature change puts energy in too" if totals else "CalculiX printed no energies"
        return _note("energy_growth", f"the energy of the run was not compared with what the loads can put in: {why}")
    largest = max(totals)
    value = largest / bound if bound > 0.0 else (0.0 if largest == 0.0 else NO_BOUND)
    ok = value <= ENERGY_GROWTH_LIMIT
    bad = "warn" if study.contacts else "fail"  # faces that overlap at the start push each other apart: energy no load put in
    text = (f"largest kinetic plus strain energy {largest:.3g} J, and the loads and the start velocity can have put in at most {bound:.3g} J "
            "(each load times the largest displacement of its nodes in the result, plus the energy of the start velocity)"
            + ("" if ok else ": the time integration became unstable" + (", or the contact faces overlapped at the start" if study.contacts else "") + ". " + ENERGY_ADVICE))
    return Check(name="energy_growth", status="pass" if ok else bad, message=text, value=min(value, NO_BOUND), limit=ENERGY_GROWTH_LIMIT,
                 details={"largest_energy": largest, "energy_bound": bound})


def _tie_check(tie: rx.TieBalance, scale: float, floor: float, limit: float) -> Check:
    """The reactions that pass through a ``*TIE``: what is left at nodes no support holds is the error of the hand-over."""
    details = {"left_over": tie.left, "unexplained": tie.unexplained, "nodes_unexplained": tie.n_unexplained, "nodes_on_an_edge": tie.n_moved}
    said = "a support holds nodes of a bonded contact written as *TIE, so the reactions include the forces of the tie"
    if scale <= floor:
        return _note("tie_reactions", f"{said}; no force is above rounding noise", **details)
    value = (tie.left + tie.unexplained) / scale
    ok = value <= limit
    more = "" if ok else (". CalculiX does not print the equations of a tie, and those recovered here do not explain its result: how the reaction is "
                          "shared between the held nodes at the joint can be wrong")
    return Check(name="tie_reactions", status="pass" if ok else "warn", value=value, limit=limit, details=details,
                 message=f"{said}; {value:.2e} of the load is left at nodes that no support holds{more}")


def _balance_checks(totals: _Totals, *, dynamic: bool = False,
                    force_limit: float = FORCE_BALANCE_LIMIT) -> list[Check]:
    """Applied load against support reaction, and applied heat against the heat of the fixed temperatures."""
    out: list[Check] = []
    if dynamic and totals.reaction is not None and totals.applied is not None:
        residual = totals.applied + totals.reaction
        out.append(_note(
            "force_balance",
            "dynamic study: applied load plus support reaction is the rate of change of momentum at the last "
            "result, not a balance, and is not judged",
            applied=totals.applied.tolist(), reaction=totals.reaction.tolist(), residual=residual.tolist(),
            source=totals.force_source,
        ))
    elif totals.reaction is not None and totals.applied is not None:
        scale = max(float(np.linalg.norm(totals.applied)), totals.reaction_scale)
        residual = totals.applied + totals.reaction
        digits = SOURCE_DIGITS[totals.force_source]
        details = {"applied": totals.applied.tolist(), "reaction": totals.reaction.tolist(),
                   "residual": residual.tolist(), "source": totals.force_source, "digits": digits}
        if scale > totals.force_floor:
            value = float(np.linalg.norm(residual) / scale)
            ok = value <= force_limit
            out.append(Check(
                name="force_balance", status="pass" if ok else "fail", value=value, limit=force_limit,
                message=(f"applied load plus support reaction is {value:.2e} of the load "
                         f"(reaction from the {totals.force_source} file, {digits} digits)"),
                details=details,
            ))
        else:
            out.append(_note("force_balance", "no load and no reaction above rounding noise: nothing to balance",
                             **details))
        if totals.tie is not None:
            out.append(_tie_check(totals.tie, scale, totals.force_floor, force_limit))
    if totals.no_heat_rate:
        out.append(_note(
            "reaction_heat_not_produced",
            f"{totals.no_heat_rate} transient heat result(s) have no reaction heat: the temperature one increment "
            "earlier is not in the results (results are not written every increment, or the initial temperature "
            "is not uniform), so the stored heat CalculiX leaves out of its nodal heat cannot be put back",
            results=totals.no_heat_rate,
        ))
    if totals.heat_reaction is not None:
        applied = float(sum(totals.heat_applied.values()))
        scale = max(0.5 * totals.heat_scale, float(sum(abs(v) for v in totals.heat_applied.values())))
        digits = SOURCE_DIGITS[totals.heat_source]
        limit = TRANSIENT_HEAT_BALANCE_LIMIT if totals.heat_transient else HEAT_BALANCE_LIMIT
        details = {"reaction": totals.heat_reaction, "applied": dict(totals.heat_applied),
                   "source": totals.heat_source, "digits": digits, "transient": totals.heat_transient}
        if scale > totals.heat_floor:
            value = abs(totals.heat_reaction + applied) / scale
            ok = value <= limit
            what = "applied heat minus stored heat" if totals.heat_transient else "applied heat"
            out.append(Check(
                name="heat_balance", status="pass" if ok else "fail", value=float(value), limit=limit,
                unit=None,
                message=(f"heat put in by fixed temperatures plus {what} is {value:.2e} of the heat flow "
                         f"(from the {totals.heat_source} file, {digits} digits)"),
                details=details,
            ))
        else:
            out.append(_note("heat_balance", "no heat flow above rounding noise: nothing to balance", **details))
    return out


def _buckling_checks(steps: list[ResultStep], table: Mapping[int, Material]) -> list[Check]:
    """A warning when the first buckling factor cannot be a usable answer."""
    base = next((s for s in steps if s.kind == "static"), None)
    modes = [s for s in steps if s.kind == "buckling_mode"]
    if base is None or not modes:
        return []
    if "stress_ip" in base.elem_fields:
        peak = float(von_mises(base.elem_fields["stress_ip"]).max())
    elif "stress" in base.node_fields:
        peak = float(von_mises(base.node_fields["stress"]).max())
    else:
        return []
    softest = min(float(m.youngs_modulus) for m in table.values())
    first = float(modes[0].value)
    details = {"first_load_factor": first, "reference_stress": peak, "critical_stress": first * peak,
               "limit_stress": BUCKLING_STRESS_FRACTION * softest}
    if peak <= BALANCE_NOISE * softest:
        message = "the reference load stresses nothing, so the buckling factors mean nothing"
    elif first * peak > BUCKLING_STRESS_FRACTION * softest:
        message = (f"the first buckling factor {first:.4g} puts the largest stress at {first * peak:.3g} Pa, above "
                   f"{BUCKLING_STRESS_FRACTION:g} of Young's modulus: the reference load probably does not "
                   "compress the structure, and CalculiX reports no negative factors")
    else:
        return []
    return [Check(name="buckling_factor_plausible", status="warn", message=message, value=first * peak,
                  limit=BUCKLING_STRESS_FRACTION * softest, unit="Pa", details=details)]


def _dat_total(dat: DatData | None, name: str) -> float | None:
    """A whole-model total of the last result that printed it."""
    values = _energy_totals(dat, name)
    return values[-1] if values else None


def _contact_summary(study: StudySpec, steps: list[ResultStep], pairs: list[ContactPlan]) -> dict[str, Any]:
    """Headline numbers of the contact pairs, in the shape the explicit engine uses: ``contact``, ``contact_history``, ``contact_units``.

    One row per pair: the force of side b on side a at the last result (zero when the contact is open there) and where it
    was largest, the largest pressure, slip and friction stress over all results that count (``_sound``). The largest force carries its time, or
    the load factor in a nonlinear static study, which has no history because its results are no moments in time. A force
    that is not known at the last result is left out and ``why_no_force`` says so; ``_contact_notes`` says why a history is missing.
    """
    held = [s for s in steps if "contact" in s.meta]
    if not held:
        return {}

    sound = _sound(held)

    def largest(*fields: str) -> float | None:
        """Largest size of a contact value over the sound results and all pairs; None when no node had one."""
        sizes = [np.sqrt(sum(s.node_fields[name] ** 2 for name in fields)) for s in sound if all(name in s.node_fields for name in fields)]
        sizes = [v[np.isfinite(v)] for v in sizes]
        return max((float(v.max()) for v in sizes if v.size), default=None)

    timed = study.type != StudyType.NONLINEAR_STATIC
    rows: list[dict[str, Any]] = []
    for k, pair in enumerate(pairs):
        row: dict[str, Any] = {"name": f"contacts[{pair.index}] ({pair.kind})", "index": pair.index, "dependent": pair.dependent}
        seen = [(float(s.value), s.meta["contact"]["pairs"][k]) for s in sound if s.meta["contact"]["pairs"][k] is not None]
        if seen:
            at, top = max(seen, key=lambda item: float(np.linalg.norm(item[1]["force"])))
            last = held[-1].meta["contact"]["pairs"][k]
            row |= {"why_no_force": "CalculiX printed no force totals for this contact at the last result"} if last is None else last
            row |= {"peak_force": float(np.linalg.norm(top["force"])), "peak_force_vector": top["force"],
                    ("peak_time" if timed else "peak_load_factor"): at}
        else:
            row["why_no_force"] = "CalculiX printed no force totals for this contact: it does so for surface_to_surface contact only (ccx_contact_type)"
        rows.append(row)
    pressure = [s.node_fields["contact_pressure"] for s in sound if "contact_pressure" in s.node_fields]
    top_pressure = max((float(p[np.isfinite(p)].max()) for p in pressure if np.isfinite(p).any()), default=None)
    out: dict[str, Any] = {"contact": {"pairs": rows, "max_pressure": top_pressure, "max_slip": largest("contact_slip_1", "contact_slip_2"),
                                       "max_shear": largest("contact_shear_1", "contact_shear_2")},
                           "contact_units": {"time": "s", "pair_force": "N", "force": "N", "moment": "N m", "area": "m^2", "normal_force": "N",
                                             "shear_force": "N", "peak_force": "N", "max_pressure": "Pa", "max_slip": "m", "max_shear": "Pa"}}
    if timed and all(f is not None for s in held for f in s.meta["contact"]["pair_force"]):
        out["contact_history"] = {"time": [float(s.value) for s in held], "pair_force": [s.meta["contact"]["pair_force"] for s in held]}
    return out


#: The lines of the log that say how far the solution of an increment went, and which increment that was.
_INCREMENT_LINE = re.compile(r"^ increment (\d+) attempt (\d+)")
_LARGEST_CHANGE = "largest increment of disp="


def _loose_increments(run: CcxRun, mesh: Mesh) -> list[dict[str, Any]]:
    """Accepted increments in which an iteration moved a part farther than the model is large: nothing held it there.

    CalculiX accepts an increment when the last correction is below 1 % of the largest change of displacement any iteration of it
    made. After such an iteration that limit is above 1 % of the size of the model, so it was not a test.
    """
    try:
        with open(run.log_path, encoding="utf-8", errors="replace") as log_file:
            lines = [line for line in log_file if line.startswith(" increment ") or _LARGEST_CHANGE in line]
    except (OSError, TypeError):
        return []
    size = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
    found: dict[int, float] = {}
    increment = 0
    for line in lines:
        if head := _INCREMENT_LINE.match(line):
            increment = int(head.group(1))
            found[increment] = 0.0  # a new attempt: the one before it was given up
        elif _LARGEST_CHANGE in line and increment:
            try:
                found[increment] = max(found[increment], float(line.split("=")[1].split()[0]))
            except (IndexError, ValueError):
                continue
    return [{"increment": number, "largest_change": change} for number, change in found.items() if change > size]


def _in_house_contact(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """How to have the contacts of this study solved in-house, in words; empty where that solver would refuse the study.

    Only a ``nonlinear_static`` study reaches it: events in time go to CalculiX or to the explicit engine (``fea.studies.run``).
    """
    if study.type != StudyType.NONLINEAR_STATIC:
        return ""
    from fea.nonlinear.extras import CONTACT_METHOD, CONTACT_OPTION
    from fea.nonlinear.study import refusal

    named = study.solver.backend == "ccx"
    solver = study.solver.model_copy(update={"extra": {**study.solver.extra, CONTACT_OPTION: CONTACT_METHOD}, **({"backend": "inhouse"} if named else {})})
    try:
        if refusal(study.model_copy(update={"solver": solver}), mesh=mesh, materials=materials) is not None:
            return ""
    except (FeaError, MemoryError):  # advice on a run that is over must not end it with another error
        return ""
    backend = " and solver.backend = 'inhouse'" if named else ""
    return f"solver.extra['{CONTACT_OPTION}'] = '{CONTACT_METHOD}'{backend}"


def _contact_check(study: StudySpec, steps: list[ResultStep], run: CcxRun, mesh: Mesh, pairs: list[ContactPlan],
                   materials: Mapping[int, Material]) -> Check | None:
    """Fails when a contact that can open pulls in a result, and warns when a part was loose in an increment CalculiX accepted.

    Both say that CalculiX took a state for converged that need not be one. None when neither is the case.
    """
    if not any(pair.method == "contact_pair" for pair in pairs):
        return None
    false = [step for step in steps if _false_contact(step)]
    loose = _loose_increments(run, mesh) if study.type != StudyType.DYNAMIC else []
    if not false and not loose:
        return None
    static = study.type == StudyType.NONLINEAR_STATIC
    quantity, unit = ("load factor", "") if static else ("time", " s")
    in_house = _in_house_contact(study, mesh, materials)
    advice = ("Drive the part with a prescribed displacement in place of a force, or add a support that holds it"
              + (f", or solve the contact in-house ({in_house})" if in_house else ""))
    later = ("CalculiX works the overlap it found there off until the end of its step, so the results after it are off too, by less and less; only "
             "the one at the end of the step is free of it, and with plasticity not even that")
    rows = [{"increment": int(step.meta["increment"]), "value": float(step.value), "tension": max(t for t in step.meta["contact"]["tension"] if t is not None)}
            for step in false]
    details = {"false_results": rows, "loose_increments": loose, "quantity": quantity}
    if false:
        shown = ", ".join(f"{row['value']:.4g}" for row in rows[:10]) + (f" and {len(rows) - 10} more" if len(rows) > 10 else "")
        worst = max(row["tension"] for row in rows)
        return Check(name="contact_tension", status="fail", value=worst, limit=CONTACT_TENSION_LIMIT, details=details,
                     message=f"{len(false)} of {len(steps)} results are no solution, although CalculiX took them for converged: at {quantity} {shown}{unit} "
                             f"the contact pulls, and a contact that can open only presses. {later}. The largest values of the summary leave out all of these. {advice}")
    numbers = ", ".join(str(row["increment"]) for row in loose[:10])
    return Check(name="contact_tension", status="warn", value=max(row["largest_change"] for row in loose), unit="m",
                 limit=float(np.linalg.norm(np.ptp(mesh.nodes, axis=0))), details=details,
                 message=f"nothing held a part in an iteration of increment(s) {numbers}: it moved farther than the model is large, and CalculiX's test "
                         f"of the correction is measured against that motion. No stored result pulls in a contact, but the state of such an increment "
                         f"may be wrong. {later}. {advice}")


def _contact_notes(study: StudySpec, steps: list[ResultStep], pairs: list[ContactPlan]) -> list[str]:
    """What the reader of the pair forces has to know: which are zero because the contact was open, and why a history is missing."""
    held = [s.meta["contact"] for s in steps if "contact" in s.meta]

    def counted(numbers: list[int]) -> str:
        return ", ".join(f"contacts[{pair.index}] at {n} of {len(held)} results" for pair, n in zip(pairs, numbers, strict=True) if n)

    out = []
    if opened := counted([sum(k in c.get("open", ()) for c in held) for k in range(len(pairs))]):
        out.append("CalculiX prints no force totals while a contact is open. Where the contact pressure is zero on the whole dependent side "
                   f"the force of the pair is recorded as zero: {opened}")
    if study.type != StudyType.NONLINEAR_STATIC and (unknown := counted([sum(c["pairs"][k] is None for c in held) for k in range(len(pairs))])):
        out.append(f"the summary has no contact_history: CalculiX printed no force totals for {unknown}")
    return out


def _summary(study: StudySpec, steps: list[ResultStep], totals: _Totals, dat: DatData | None,
             stop: dict[str, Any] | None = None, plan: _Plan | None = None) -> dict[str, Any]:
    """Headline numbers, JSON-safe, SI."""
    out: dict[str, Any] = {"study_type": study.type.value, "units": "SI", "n_steps": len(steps),
                           "completed": stop is None}
    if plan is not None and plan.transient is not None:
        dt, increments, every = plan.transient
        out.update({"transient": True, "scheme": "backward_euler", "time_step": float(dt),
                    "n_increments": int(increments), "output_every": int(every),
                    "initial_temperature": float(study.thermal_options.initial_temperature)})
    if stop is not None:
        out.update({"stop_reason": stop["reason"], "reached": stop["reached"], "reached_quantity": stop["quantity"],
                    "target": stop["target"]})
    loaded = [s for s in steps if s.kind not in ("mode", "buckling_mode")]
    sound = _sound(loaded)  # the largest values come from results that are solutions
    disp = [float(np.linalg.norm(s.node_fields["displacement"], axis=1).max()) for s in sound
            if "displacement" in s.node_fields]
    if disp:
        out["max_displacement"] = max(disp)
    nodal = [float(von_mises(s.node_fields["stress"]).max()) for s in sound if "stress" in s.node_fields]
    if nodal:
        out["max_von_mises"] = max(nodal)
    at_ip = [float(von_mises(s.elem_fields["stress_ip"]).max()) for s in sound if "stress_ip" in s.elem_fields]
    if at_ip:
        out["max_von_mises_ip"] = max(at_ip)
    peeq = [float(s.node_fields["plastic_strain"].max()) for s in sound if "plastic_strain" in s.node_fields]
    if peeq:
        out["max_plastic_strain"] = max(peeq)
    # yielded material: the nodal stresses were limited to what the material can carry (``_build_steps``)
    out.update(summary_entries([s.meta.get("yield_limit") for s in loaded], stress=bool(nodal)))
    temps = [s.node_fields["temperature"] for s in loaded if "temperature" in s.node_fields]
    if temps:
        out["temperature_min"] = float(min(t.min() for t in temps))
        out["temperature_max"] = float(max(t.max() for t in temps))
    flux = [float(np.linalg.norm(s.node_fields["heat_flux"], axis=1).max()) for s in loaded
            if "heat_flux" in s.node_fields]
    if flux:
        out["max_heat_flux"] = max(flux)
    if plan is not None and plan.pairs:
        out.update(_contact_summary(study, steps, plan.pairs))
    modes = [s for s in steps if s.kind == "mode"]
    if modes:
        out["frequencies_hz"] = [float(s.value) for s in modes]
        out["modes_requested"], out["modes_found"] = int(study.modal.n_modes), len(modes)
        dat_modes = dat.modes[0] if dat is not None and dat.modes else None
        if dat_modes is not None and dat_modes.total_effective_mass is not None:
            out["total_effective_mass"] = dict(zip(_DIRECTIONS, dat_modes.total_effective_mass.tolist(), strict=True))
        if dat_modes is not None and dat_modes.mass_fraction is not None:
            out["effective_mass_fraction"] = dict(zip(_DIRECTIONS, dat_modes.mass_fraction.tolist(), strict=True))
    buckling = [s for s in steps if s.kind == "buckling_mode"]
    if buckling:
        out["load_factors"] = [float(s.value) for s in buckling]
    if study.type == StudyType.NONLINEAR_STATIC and loaded:
        out["load_factors_reached"] = [float(s.value) for s in loaded]
    elif any(s.kind == "time" for s in loaded):
        out["times"] = [float(s.value) for s in loaded if s.kind == "time"]
        out["end_time"] = out["times"][-1]
    if totals.reaction is not None and totals.applied is not None:
        out["reaction_total"] = totals.reaction.tolist()
        out["applied_total"] = totals.applied.tolist()
    if totals.heat_reaction is not None:
        applied_heat = {k: v for k, v in totals.heat_applied.items() if k != "stored"}
        out["reaction_heat_total"] = totals.heat_reaction
        out["applied_heat_total"] = float(sum(applied_heat.values()))
        out["applied_heat"] = applied_heat
        if "stored" in totals.heat_applied:
            out["stored_heat_total"] = -totals.heat_applied["stored"]
    for name, key in (("total internal energy", "strain_energy"), ("total kinetic energy", "kinetic_energy"),
                      ("total volume", "volume"), ("total mass", "mass")):
        value = _dat_total(dat, name)
        if value is not None:
            out[key] = value
    return out


# -------------------------------------------------------------------------------------- failures
def _hint(run_dir: Path, log_tail: str, kept: bool, advice: str = "") -> str:
    """What to do first, then where the files are (a temporary folder is gone by then), the raw log lines last."""
    tail = "\n".join(log_tail.splitlines()[-LOG_HINT_LINES:])
    folder = f"The work folder was kept: {run_dir}. " if kept else ""
    return f"{advice}{' ' if advice else ''}{folder}Last lines of the CalculiX log:\n{tail}"


def _radiation_temperature(study: StudySpec, mesh: Mesh) -> float | None:
    """The temperature at which the radiating faces alone would carry off all the heat put in, in K; None when no heat goes in."""
    from fea.fem.thermal import STEFAN_BOLTZMANN

    def area(item: Any) -> float:
        return float(mesh.tri_areas_normals(mesh.face_tris(list(item.faces.ids)))[0].sum())

    heat = sum(item.flux * area(item) if isinstance(item, HeatFluxLoad) else item.power for item in study.thermal
               if isinstance(item, (HeatFlow, HeatFluxLoad, InternalHeat)))
    if not heat > 0.0:
        return None
    given_off = received = 0.0
    for item in study.thermal:
        if isinstance(item, Radiation):
            per_t4 = item.effective_emissivity * STEFAN_BOLTZMANN * area(item)
            given_off, received = given_off + per_t4, received + per_t4 * item.ambient_temperature**4
    return ((heat + received) / given_off) ** 0.25 if given_off > 0.0 else None


def _radiation_advice(study: StudySpec, mesh: Mesh, errors: list[str]) -> str:
    """What helps when CalculiX gives up on a steady temperature field with radiation; empty for any other failure."""
    if (study.type not in (StudyType.THERMAL, StudyType.THERMAL_STRESS) or study.thermal_options.transient
            or not any(isinstance(c, Radiation) for c in study.thermal)
            or not any(re.search(r"cutback|divergence|smaller than", e, re.I) for e in errors)):
        return ""
    if study.type == StudyType.THERMAL_STRESS:  # its start is the stress-free temperature, which is not free to move
        return ("The iteration on the radiation did not settle. Set solver.backend to 'inhouse': that solver finds its own way to a "
                "steady temperature with strong radiation.")
    start, level = float(study.thermal_options.initial_temperature), _radiation_temperature(study, mesh)
    text = ("The iteration on the radiation did not settle. Set solver.backend to 'inhouse', which finds its own way to a steady temperature "
            "with strong radiation, or start CalculiX nearer to the answer with thermal_options.initial_temperature (now "
            f"{start - CELSIUS_ZERO:.0f} degC; the start does not change a steady answer")
    return text + (f"; radiation alone would carry the heat off at about {level - CELSIUS_ZERO:.0f} degC)." if level else ").")


def _contact_advice(study: StudySpec, errors: list[str], mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """What helps when the increments of a run with a contact that can open or slide do not converge; empty for any other failure."""
    if (study.type not in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC) or all(contact.kind == "bonded" for contact in study.contacts)
            or not any(re.search(r"cutback|divergence|smaller than", e, re.I) for e in errors)):
        return ""
    # a smaller first increment is not named: CalculiX has cut it five times by then
    ways = ["a part driven by a prescribed displacement in place of a force", "a support that holds a part only the contact holds"]
    if in_house := _in_house_contact(study, mesh, materials):
        ways.append(f"the in-house contact ({in_house})")
    return f"The contact did not settle in any increment. What can help: {'; '.join(ways)}."


#: The code of the runner when a run was stopped at its time limit (``fea.ccx.runner``).
TIMED_OUT = "ccx_timeout"
#: How the limit is named when the caller of ``run_ccx_study`` gave it and the study did not.
TIMEOUT_ARGUMENT = "the timeout argument of run_ccx_study"


def _run_limit(study: StudySpec, timeout: float | None) -> tuple[float | None, str]:
    """Seconds the CalculiX run may take and who says so: the smaller of ``solver.extra['ccx_time_limit']`` and ``timeout``.

    (None, "") when neither is given: the run then goes on until it ends or is cancelled.
    """
    own = time_limit(study)
    if own is not None and (timeout is None or own <= float(timeout)):
        return own, f"solver.extra['{TIME_LIMIT_KEY}']"
    return (None, "") if timeout is None else (float(timeout), TIMEOUT_ARGUMENT)


def _run_failure(exc: SolverError, run_dir: Path, study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], kept: bool,
                 limit: tuple[float | None, str] = (None, ""), timeout: float | None = None) -> SolverError:
    """The runner's error with the work folder and the log in its hint. ``limit``: the time limit of the run (``_run_limit``);
    ``timeout``: the argument of ``run_ccx_study``, to name the other limit when both were given."""
    details = dict(exc.details)
    details["workdir"] = str(run_dir)
    errors = [str(e) for e in (details.get("run") or {}).get("errors") or []]
    advice = _radiation_advice(study, mesh, errors)
    message = "CalculiX found no steady temperatures for this study: radiation makes it nonlinear" if advice else exc.message
    if not advice:
        advice = _contact_advice(study, errors, mesh, materials)
    seconds, source = limit
    if exc.code == TIMED_OUT and seconds is not None:  # say whose limit it was and how long the run had
        wall = (details.get("run") or {}).get("wall_time")
        had = f"; it was stopped after {float(wall):.1f} s" if isinstance(wall, (int, float)) else ""
        message = f"CalculiX did not finish within the time limit of {seconds:g} s ({source}){had}"
        own = time_limit(study)
        if own is None or timeout is None:
            way = f"Raise {source}, or leave it out for a run without a time limit"
        else:
            other = f"solver.extra['{TIME_LIMIT_KEY}'] = {own:g} s" if source == TIMEOUT_ARGUMENT else f"{TIMEOUT_ARGUMENT}, {float(timeout):g} s"
            way = f"Raise {source}; the other limit given ({other}) holds too, so raise both or leave both out as needed"
        advice = f"{way}; or make the run shorter (a coarser mesh, fewer increments)."
        details["time_limit"] = {"seconds": seconds, "source": source}
    return type(exc)(message, code=exc.code, hint=_hint(run_dir, str(details.get("log_tail", "")), kept, advice), details=details)


#: What CalculiX says of a node of the dependent side of a ``*TIE`` that it leaves out of the tie, once for each tie.
NOT_TIED_MESSAGE = re.compile(r"no tied MPC\s+generated for node\s+(\d+)")


def _tied_nodes_check(contacts: list[ContactPlan], mesh: Mesh, run: CcxRun) -> Check | None:
    """Whether CalculiX tied the nodes of the ``*TIE`` joints that lie within the position tolerance; None when it tied them all.

    It fails when a node that should be tied was left out, and warns when nodes face the other side across a gap wider
    than the tolerance: those are tied by neither engine, so the joint is bonded in part only. Nodes that do not lie on the
    other side at all are no gap and are not named."""
    ties = [plan for plan in contacts if plan.method == "tie"]
    if not ties:
        return None
    said = np.zeros(mesh.n_nodes, dtype=np.int64)  # how often CalculiX says it left a node out: once for each tie
    for message in run.warnings:
        np.add.at(said, [int(number) - 1 for number in NOT_TIED_MESSAGE.findall(message)], 1)
    for plan in ties:
        if not plan.tie_by_nodes:  # the card names the faces: CalculiX speaks of the nodes outside the tolerance too
            said[plan.tie_nodes[plan.tie_distance > plan.tie_tolerance]] -= 1
    lost = said > 0
    rows, wide = [], 0
    for plan in ties:
        near = plan.tie_distance <= plan.tie_tolerance
        apart = np.isfinite(plan.tie_distance) & ~near
        wide += int(apart.sum())
        rows.append({"contact": plan.index, "nodes": int(near.size), "within_tolerance": int(near.sum()), "left_out": int(lost[plan.tie_nodes[near]].sum()),
                     "across_a_wider_gap": int(apart.sum()), "tolerance": float(plan.tie_tolerance)})
    missing = sum(row["left_out"] for row in rows)
    if not missing and not wide:
        return None
    names_ = " and ".join(f"contacts[{row['contact']}]" for row in rows if row["left_out" if missing else "across_a_wider_gap"])
    if missing:
        text = (f"CalculiX left {missing} node(s) of the bonded contact {names_} out of the tie although they lie within its position tolerance: the "
                "joint is weaker than the study says, or open, and the result is not that of the bonded bodies. The log of the run names the nodes")
    else:
        largest = max(float(plan.tie_tolerance) for plan in ties)
        text = (f"{wide} node(s) of the bonded contact {names_} face the other side across a gap wider than the position tolerance ({largest:.3g} m) and "
                "are not tied: the joint is bonded in part only. Set solver.extra['ccx_contact_tie_position_tolerance'] (in m) above the gap if the "
                "whole face is meant, or make the two faces parallel")
    return Check(name="tied_nodes", status="fail" if missing else "warn", value=float(missing or wide), limit=0.0, message=text, details={"ties": rows})


#: A gap of a bonded joint below this share of the size of the part is round-off of its coordinates.
BONDED_GAP_FLOOR = 1e-9


def _bonded_gap_check(contacts: list[ContactPlan], study: StudySpec, mesh: Mesh, largest: float | None) -> Check | None:
    """Warns that a bonded contact written as a stiff contact (``tied_contact``) pulled a gap, or pushed an overlap, of the joint shut.

    A tie leaves a gap as it is; the contact closes it, which strains the part without any load. The balance of the
    forces does not show it. ``largest`` is the largest displacement of the result. None when the sides lie on each other."""
    gap = 0.0
    for dependent, other in _joint_sides(study, contacts, "tied_contact"):
        area = mesh.tri_areas_normals(mesh.face_tris(list(other)))[0]
        distance = rx.side_distance(mesh, dependent, other, 2.0 * math.sqrt(float(area.max())))[1]  # farther than a facet is wide
        gap = max(gap, float(distance[np.isfinite(distance)].max(initial=0.0)))
    if gap <= BONDED_GAP_FLOOR * float(np.linalg.norm(np.ptp(mesh.nodes, axis=0))):
        return None
    beside = "" if largest is None else f" The largest displacement of the result is {float(largest):.3g} m."
    return Check(
        name="bonded_gap_closed", status="warn", value=gap, unit="m", details={"gap": gap, "max_displacement": largest},
        message=f"the two sides of a bonded joint are up to {gap:.3g} m apart (a gap or an overlap), and the stiff contact that bonds them "
                "(ccx_contact_bonded_method 'tied_contact') pulled them together: displacements of up to that size and the stresses that go with them "
                f"are in the result and come from no load. The force balance does not show them.{beside} Bond them as a tie (the default), which leaves "
                "the gap as it is, or mesh the bodies so that the bonded faces lie on each other")


def _read_failure(exc: SolverError, run: CcxRun, run_dir: Path, kept: bool) -> SolverError:
    if exc.code.endswith("_missing"):
        code = "ccx_output_missing"
    elif exc.code in ("frd_truncated", "frd_incomplete", "frd_empty", "frd_no_nodes", "frd_parse_error",
                      "json_parse_error"):
        code = "ccx_output_truncated"
    else:
        code = exc.code
    details = {"cause": exc.to_dict(), "run": run.to_dict(), "workdir": str(run_dir)}
    return SolverError(f"CalculiX finished but its results could not be read: {exc.message}", code=code,
                       hint=_hint(run_dir, run.log_tail(), kept), details=details)


def _remove_job_files(run_dir: Path, jobname: str) -> None:
    for suffix in JOB_SUFFIXES:
        try:
            (run_dir / f"{jobname}{suffix}").unlink(missing_ok=True)
        except OSError:
            log.debug("could not remove %s%s", jobname, suffix)
    try:
        run_dir.rmdir()  # only when nothing else is in it
    except OSError:
        pass


# ------------------------------------------------------------------------------------ public API
def run_ccx_study(
    mesh: Mesh,
    study: StudySpec,
    materials: Mapping[int, Material] | None,
    *,
    workdir: str | Path,
    jobname: str = "job",
    build: str | None = None,
    threads: int | None = None,
    timeout: float | None = None,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
    keep_files: bool = True,
    temperatures: Mapping[str, np.ndarray] | None = None,
) -> ResultSet:
    """Solve a resolved study with CalculiX in ``workdir`` and return the complete ``ResultSet``.

    ``materials`` maps body id to ``Material``; bodies it lacks take the study's assignment. ``build`` is
    ``"multisolver"`` or ``"conda"`` (default ``study.solver.ccx_build``). Threads come from ``threads``, else
    ``study.solver.threads``, else the machine setting. ``cancel`` and ``progress(fraction, message)`` are
    passed to the runner. A failed run raises ``SolverError`` and leaves the work folder in place; with
    ``keep_files=False`` the job's files are removed after a successful read.

    The CalculiX run has no time limit unless one is given: ``study.solver.extra["ccx_time_limit"]`` (seconds, the
    setting a study started through ``fea.studies.run.run_study`` carries) or ``timeout`` (seconds, for a caller such as
    the verification harness); the smaller one counts when both are given. A run that reaches the limit is stopped and
    raises ``SolverError`` with code ``ccx_timeout``, which names the limit and says how long the run had.

    ``temperatures`` holds, by result id, the nodal temperatures (K, on this mesh) of every stored result a
    ``temperature_result`` load names (``fea.fem.loads.stored_temperature``); a study with such a load is refused without it.

    ``reaction_force`` and ``reaction_heat`` are made here, not in the reader: this function subtracts the
    applied nodal loads from CalculiX's nodal force and heat itself (it has the 11-digit copies and, with
    large deformation, the pressure on the displaced faces) and calls ``fea.ccx.frd.to_result_steps``
    without ``applied_force``. That argument of the reader is for callers that do not come through here.
    """
    started = _now()
    t_start = time.perf_counter()
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    build = build or study.solver.ccx_build
    if threads is None:
        threads = study.solver.threads
    n_threads = int(settings().cpu_threads if threads is None else threads)

    def report(fraction: float | None, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    report(0.0, "checking the study")
    table, checks = _validate(mesh, study, materials, build, n_threads)
    limit = _run_limit(study, timeout)  # a wrong ccx_time_limit is refused here, before anything is written
    plan = _plan(study, mesh, table, temperatures)
    if study.type in LINEAR_TYPES and plan.transient is None:  # a transient step follows its amplitudes
        from fea.ccx.steps_linear import ignored_amplitudes

        ignored = ignored_amplitudes(study)
        if ignored:
            checks.append(_note("amplitudes_ignored",
                                f"amplitude(s) {', '.join(ignored)} are ignored in a {study.type.value} study: "
                                "the full value is applied", amplitudes=ignored))
    checks += plan.checks
    linear_model, contact_methods = _model_kind(study, mesh, table, plan.contacts)
    unused = unused_settings(study, linear_model=linear_model, event_limits=True)
    if unused:
        checks.append(Check(name="settings_not_used", status="warn", kind="note", details={"settings": unused},
                            message="given in the study and not used by CalculiX: " + "; ".join(f"{k} ({why})" for k, why in unused.items())))
    t_checked = time.perf_counter()
    _stop_if_cancelled(cancel, "before the deck was written")

    run_dir = Path(workdir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    for suffix in JOB_SUFFIXES[1:]:  # results of an earlier job of the same name must not be read as this one's
        (run_dir / f"{jobname}{suffix}").unlink(missing_ok=True)
    report(0.02, "writing the CalculiX deck")
    info: ModelInfo = write_deck(run_dir / f"{jobname}.inp", mesh, study, table, plan.text,
                                 model_cards=plan.model_cards)
    t_written = time.perf_counter()

    def solving(fraction: float | None, message: str) -> None:
        report(None if fraction is None else 0.05 + 0.85 * fraction, message)

    stopped: SolverError | None = None
    reduced_modes: int | None = None
    try:
        run = run_ccx(run_dir, jobname, build=build, threads=n_threads, timeout=limit[0], cancel=cancel,
                      progress=solving if progress is not None else None, total_time=plan.total_time)
    except SolverError as exc:
        partial = _stopped_run(exc, study)
        fewer = _reduced_modes_run(exc, study) if partial is None else None
        if partial is not None:
            run, stopped = partial, exc
        elif fewer is not None:
            run, reduced_modes = fewer
        else:
            raise _run_failure(exc, run_dir, study, mesh, table, keep_files, limit, timeout) from exc
    t_solved = time.perf_counter()
    _stop_if_cancelled(cancel, "after the solve")

    report(0.9, "reading the CalculiX results")
    dat: DatData | None = None
    js: DatData | None = None
    dropped = 0
    finished: list[tuple[int, int, float, float]] = []
    try:
        if "frd" not in run.outputs:
            raise SolverError(f"CalculiX wrote no {jobname}.frd file", code="frd_missing")
        if "dat" in run.outputs:  # before the .frd file: it says why that one can hold no result
            dat = read_dat(run.outputs["dat"])
        frd = read_frd(run.outputs["frd"], strict=stopped is None)
        if stopped is not None:  # keep the converged increments only
            finished = _finished_increments(run, frd)
            converged = {(row[0], row[1]) for row in finished}
            kept = [b for b in frd.blocks if (b.step, b.increment) in converged]
            dropped = len({(b.step, b.increment) for b in frd.blocks}) - len({(b.step, b.increment) for b in kept})
            frd = replace(frd, blocks=kept)
        if "json" in run.outputs:
            try:
                js = read_ccx_json(run.outputs["json"])
            except SolverError as exc:
                checks.append(_note("json_not_read", f"the MultiSolver JSON was not used: {exc.message}"))
        steps, totals, sources = _build_steps(mesh, study, table, plan, frd, dat, js, run)
    except SolverError as exc:
        outside = _no_mode_in_range(exc, study, dat, reduced_modes)
        if outside is not None:
            raise outside from exc
        if stopped is not None:
            raise _run_failure(stopped, run_dir, study, mesh, table, keep_files, limit, timeout) from exc
        raise _read_failure(exc, run, run_dir, keep_files) from exc
    if not steps:
        if stopped is not None:
            raise _run_failure(stopped, run_dir, study, mesh, table, keep_files, limit, timeout) from stopped
        raise _read_failure(SolverError("the .frd file holds no result block", code="frd_empty"), run, run_dir, keep_files)
    loaded_state: list[Check] = []
    if prestress.wanted(study):
        loaded_state.append(_loaded_state_check(mesh, study, table, dat, steps, n_threads))
        steps, dat = _within_bounds(study, steps, dat, reduced_modes)
    t_read = time.perf_counter()

    stop = None if stopped is None else _stop_facts(study, run, plan, finished, len(steps), dropped)
    # a transient temperature-displacement step is dynamics too: its balance holds to CalculiX's convergence
    # limit and the (small) inertia force of the body, which the quasi_static_response check watches
    # a nonlinear or event study with nothing nonlinear in it is solved without iterations and balances like a linear one
    loose = (study.type in EVENT_TYPES and not linear_model) or (plan.transient is not None and study.type == StudyType.THERMAL_STRESS)
    force_limit = NONLINEAR_FORCE_BALANCE_LIMIT if loose else FORCE_BALANCE_LIMIT
    balance = _balance_checks(totals, dynamic=study.type == StudyType.DYNAMIC, force_limit=force_limit)
    extra: list[Check] = list(loaded_state)
    if reduced_modes is not None:
        extra.append(_modes_check(study, steps, reduced_modes))
    if study.type == StudyType.MODAL:
        extra += _lower_bound_check(study, steps, reduced_modes)
    if plan.transient is not None and study.type == StudyType.THERMAL_STRESS:
        extra += _inertia_check(dat)
    if study.type == StudyType.DYNAMIC:
        extra.append(_energy_check(mesh, study, table, steps, dat))
    summary = _summary(study, steps, totals, dat, stop, plan)
    if _yield_laws(study, table) and not study.nonlinear.large_deformation and "max_plastic_strain" in summary:
        extra.append(small_strain_check(float(summary["max_plastic_strain"])))
    joints = (_contact_check(study, steps, run, mesh, plan.pairs, table), _tied_nodes_check(plan.contacts, mesh, run), _bonded_gap_check(plan.contacts, study, mesh, summary.get("max_displacement")))
    extra += [check for check in joints if check is not None]
    checks = [_run_check(run, stop), *extra, *balance, *_buckling_checks(steps, table), *checks]
    notes = ["nodal stress, strain and heat flux are CalculiX's own extrapolation from the integration points "
             "(0.99999 times the integration-point value on a uniform field)",
             f"deck numbers carry at most 20 characters; the .frd file is {'binary' if plan.binary else 'ASCII'}"]
    ccx_fields = {name: {"unit": unit, "description": text} for name, (unit, text) in CCX_FIELDS.items() if any(name in s.node_fields for s in steps)}
    if "ccx_stress_error_percent" in ccx_fields:
        notes.append("ccx_stress_error_percent (%): " + CCX_FIELDS["ccx_stress_error_percent"][1])
    if any(name in ccx_fields for name in CONTACT_FIELDS.values()):
        notes.append("contact pressure, friction stress, opening and slip are CalculiX's values on the dependent side of each contact "
                     "(contact_methods names it); every other node has no value (NaN), the other side of the contact too")
        notes += _contact_notes(study, steps, plan.pairs)
    for vector in plan.starts:
        notes.append("a part that only a contact can hold was put into touch before the first iteration, by a rigid motion of "
                     f"({', '.join(f'{v:.3g}' for v in vector)}) m along its load. The displacements count from the geometry of the study; before "
                     "the end of the load CalculiX still has the unfinished share of the overlap this makes at the first points")
    if prestress.wanted(study):
        notes.append("frequencies of the loaded part: a static step under the loads, then the modes with its stress; " + prestress.LINEAR_STATE_NOTE)
        if any(isinstance(load, PressureLoad) for load in study.loads):
            notes.append(prestress.FOLLOWER_NOTE)
    if plan.supports is not None and plan.supports.oblique_nodes.size:
        notes.append(f"{plan.supports.oblique_nodes.size} node(s) are held along oblique normals by equations")
    if study.type in EVENT_TYPES and any("reaction_force" in s.node_fields for s in steps):
        notes.append("reactions of this study type are CalculiX's nodal force minus the applied load at that "
                     "time (pressure on the displaced faces when large deformation is on); in a dynamic study "
                     "the inertia of the supported nodes themselves is not separated out")
    if plan.tie_points is not None:
        notes.append("a support holds nodes of a bonded contact written as *TIE: the reactions include the forces the tie hands to the held "
                     "nodes, with the weights of CalculiX's own equations, recovered from the displacements" + (
                         "; the inertia of the nodes that follow is not separated out" if study.type == StudyType.DYNAMIC else ""))
    if plan.transient is not None:
        dt, increments, every = plan.transient
        notes.append(f"transient: {increments} increments of {dt:.6g} s with backward Euler (fixed increments); "
                     f"CalculiX wrote every increment and the result keeps every {every}. The initial state "
                     f"(time 0, {float(study.thermal_options.initial_temperature):g} K on every node) is not a "
                     "CalculiX result and is not among the steps")
        if study.type == StudyType.THERMAL_STRESS:
            notes.append("transient thermal stress: the stress-free state is the initial temperature; the "
                         "mechanical part is CalculiX's implicit dynamics, which is the static answer while "
                         "the quasi_static_response check passes; a load without an amplitude acts in full "
                         "at every result")
    if stop is not None:
        notes.append(f"CalculiX stopped early ({stop['reason']}); only converged increments are in the result, "
                     f"{stop['unconverged_results_dropped']} unconverged block(s) CalculiX wrote at the stop were left out")
    said = limit_text(summary.get("yield_limit") or {})
    if said:
        notes.append(said)
    notes.append("elements were integrated by CalculiX's own rule, 4 points per element (solver.integration is a setting of the in-house solvers)")
    notes += [f"{setting} was given and not used: {why}" for setting, why in unused.items()]
    notes += list(info.notes) + list(plan.notes)

    files = dict(run.outputs)
    files["inp"] = str(run_dir / f"{jobname}.inp")
    files["log"] = run.log_path
    if not keep_files:
        _remove_job_files(run_dir, jobname)
        files = {}
    version = ccx_version(build)
    thermal_only = study.type == StudyType.THERMAL
    explicit_facts: dict[str, float] = {}
    if _is_explicit(study):  # the estimate the step writer starts from for the increment limit and the output frequency
        from fea.ccx.steps_nonlinear import describe

        facts = describe(study, mesh, table)
        explicit_facts = {name: float(facts[name]) for name in ("element_transit_time", "explicit_increment_estimate", "explicit_increment_planned")}
    provenance = Provenance(
        backend=f"ccx-{build}",
        linear_solver=run.solver,
        precision="fp64",
        device="cpu",
        iterations=int(run.iterations or 0) or None,
        n_nodes=mesh.n_nodes,
        n_elements=mesh.n_tets,
        n_dof=mesh.n_nodes if thermal_only else mesh.n_dof,
        timings={"check": t_checked - t_start, "write": t_written - t_checked, "solve": t_solved - t_written,
                 "read": t_read - t_solved, "total": time.perf_counter() - t_start},
        versions={"calculix": version},
        started=started,
        finished=_now(),
        notes=notes,
        threads=n_threads,
        build=build,
        workdir=str(run_dir),
        jobname=jobname,
        files=files,
        field_sources=sources,
        ccx_fields=ccx_fields,
        source_digits=dict(SOURCE_DIGITS),
        peak_memory_bytes=run.peak_memory_bytes,
        ccx_wall_time=run.wall_time,
        ccx_increments=None if run.increments is None else int(run.increments),
        ccx_increments_note=run.increments_note,
        ccx_warnings=len(run.warnings),
        deck_bytes=int(info.bytes_written),
        frd_binary=bool(plan.binary),
        deck_steps=[s.procedure for s in plan.steps],
        convergence=_convergence_limits(study),
        integration=CALCULIX_INTEGRATION,
        linear_model=linear_model,
        contact_methods=contact_methods,
        settings_not_used=unused,
        # what the size limits were judged on: results each print request was expected to produce
        results_planned=int(plan.results),
        node_print=bool(plan.node_print),
        ip_stress_print=bool(plan.ip_print),
        **explicit_facts,
    )
    from fea.studies.assumptions import collect_assumptions  # at run time: that package is above this one

    result = ResultSet(
        study=study.model_dump(mode="json"),
        steps=steps,
        provenance=provenance,
        summary=summary,
        checks=checks,
        assumptions=collect_assumptions(study, mesh=mesh, materials=table, provenance=provenance, modes_found=summary.get("modes_found")),
    )
    report(1.0, "done")
    return result


__all__ = ["run_ccx_study"]
