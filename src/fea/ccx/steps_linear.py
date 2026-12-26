"""CalculiX steps for the linear study types: static, modal, buckling, steady thermal and thermal stress.

Each public function returns text to append directly after the model part of the deck
(``fea.ccx.model``): first any model-definition cards the steps need (equations for oblique
frictionless faces, initial temperatures, physical constants), then the ``*STEP`` blocks.

Choices (CalculiX 2.24 manual; checked by the tests in ``tests/ccx``):

* Thermal stress is one deck: a ``*HEAT TRANSFER, STEADY STATE`` step followed by a ``*STATIC`` step.
  The static step takes the temperatures computed by the heat step (measured: identical to giving the
  same field with ``*TEMPERATURE``). The stress-free state is the initial temperature, which is set to
  the study's ``reference_temperature``.
* Buckling is one ``*BUCKLE`` step whose loads are the reference load. CalculiX writes the static state
  under that load first (value 0 in the .frd: displacements, stresses, reactions, and the .dat totals),
  then one block per buckling mode (value = buckling factor). Measured: identical to a separate
  ``*STATIC`` step, so none is written.
* A modal study with ``modal.prestress`` is two steps: ``*STATIC`` under the study's loads and supports, then
  ``*FREQUENCY`` in a ``*STEP, PERTURBATION``, which is what makes CalculiX take the stress and the pressures of the
  first step into the stiffness. Measured on 2.24: without PERTURBATION it gives the frequencies of the unloaded part
  and says nothing. The bounds on the frequency are left out of this deck: with one, CalculiX leaves the negative
  eigenvalues of a buckled state out of its table without a word. ``fea.ccx.solve`` reads the lowest eigenvalue first
  and applies the bounds afterwards.
* Reaction totals: ``*NODE PRINT, TOTALS=ONLY`` of ``RF`` per supported face. CalculiX's RF is the
  external force at a node, so the total also contains any load applied to that face's nodes (for
  example gravity's share or a force on a shared edge).
* Amplitudes on loads, prescribed displacements and thermal conditions are ignored here: a linear or
  steady step solves the full value. ``build_steps`` logs the names it ignores (``ignored_amplitudes``).
  ``fea.ccx.bc`` passes amplitudes through for the nonlinear and transient steps; a transient thermal study
  is refused by ``build_steps``, so an amplitude is never dropped on a transient path.
* A transient thermal or thermal stress study (``thermal_options.transient``) is written by
  ``transient_thermal_steps``, not by ``build_steps``: one step with fixed increments (``DIRECT``), which is
  backward Euler with the load at the end of each increment, like the platform's own transient solver and
  with the same time-step rule (``transient_increments``). Results are written every increment, because the
  heat a fixed temperature puts in needs the temperatures of two consecutive increments. Amplitudes are
  honoured. Thermal stress uses ``*UNCOUPLED TEMPERATURE-DISPLACEMENT``, whose mechanical part CalculiX
  integrates as dynamics; the function says what was measured about it and why every mechanical load starts
  from zero at time zero.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping

import numpy as np

from fea.ccx import names
from fea.ccx.bc import (
    AMPLITUDE_PAIRS_PER_LINE,
    Cards,
    face_ids,
    fmt,
    initial_temperature_cards,
    load_cards,
    one_film_per_face,
    support_cards,
    temperature_field_cards,
    temperatures_as_field,
    thermal_cards,
)
from fea.ccx.refusal import WRONG_WRITER, Refusal, raise_first
from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    Convection,
    Displacement,
    EdgeDisplacement,
    FixedTemperature,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
)
from fea.fem import prestress

log = logging.getLogger(__name__)

#: Nodal results written to the .frd file by a static step (displacements, external forces).
NODE_FILE_STATIC = ("U", "RF")
#: Element results (extrapolated to nodes) of a static step: stress and strain. S also writes ERR.
EL_FILE_STATIC = ("S", "E")
#: Whole-model totals printed to the .dat file by a static step: strain energy, volume, mass and inertia.
EL_PRINT_TOTALS_STATIC = ("ELSE", "EVOL", "EMAS")
#: Nodal results of eigenvalue steps (mode shapes; frequency modes are mass-normalised by CalculiX).
NODE_FILE_MODES = ("U",)
#: The output requests of a step hold for the steps after it. These cards end those of the static step of a pre-stress,
#: so that its modes come back as the modes of every other study: shapes, without stresses.
NO_MORE_STATIC_OUTPUT = (f"*NODE PRINT, NSET={names.ALL_NODES}, FREQUENCY=0\n"
                         f"*EL PRINT, ELSET={names.ALL_ELEMENTS}, TOTALS=ONLY, FREQUENCY=0\n*EL FILE\n")
#: Nodal and element results of a heat-transfer step: temperature, reaction heat flow, heat flux.
NODE_FILE_HEAT = ("NT", "RFL")
EL_FILE_HEAT = ("HFL",)
#: ``*BUCKLE`` accuracy (CalculiX default 0.01): the default of ``study.buckling.accuracy``, which is what the
#: step uses. ``solver.extra["ccx_buckle_accuracy"]`` is still honoured and wins when present.
BUCKLE_ACCURACY = 1e-6
#: Keep the eigen data in a binary .eig file (needed later by modal dynamics). Override with
#: ``solver.extra["ccx_frequency_storage"]``.
FREQUENCY_STORAGE = False

#: Results of a transient thermal stress step: those of the heat step and of the static step together, and
#: the strain and kinetic energy of the model (their ratio shows whether inertia took part).
NODE_FILE_TRANSIENT_STRESS = ("NT", "RFL", "U", "RF")
EL_FILE_TRANSIENT_STRESS = ("HFL", "S", "E")
EL_PRINT_TOTALS_TRANSIENT_STRESS = ("ELSE", "ELKE", "EVOL", "EMAS")
#: ``INC`` of a transient step is the planned number of increments (twice that for thermal stress, where
#: CalculiX counts the thermal and the mechanical half of an increment) plus this margin.
TRANSIENT_INC_MARGIN = 10
#: ``ALPHA`` of the transient thermal stress step, CalculiX's default. CalculiX integrates the mechanical part
#: of that step as implicit dynamics (alpha method). Measured on 2.24 with time steps far above the
#: structure's periods, 200 increments: with 0 (trapezoidal rule, no damping) a spurious inertia force swings
#: from increment to increment and grows with their number (0.006 % of the load at first, 0.03 % after 200);
#: with -0.05 it is gone after three increments and stays away.
TRANSIENT_STRESS_ALPHA = -0.05
#: Deck names of the tables that carry the mechanical loads of a transient thermal stress step: this prefix
#: plus 0 for a load without an amplitude, plus the 1-based position of the study's amplitude otherwise.
MECHANICAL_AMPLITUDE_PREFIX = "AMPM"
#: A point of an amplitude counts as later than the first increment when its time exceeds it by this fraction.
FIRST_INCREMENT_REL = 1e-9
#: Initial and stress-free temperature of a transient thermal stress study must agree to this, in K.
STRESS_FREE_TEMPERATURE_TOL = 1e-6

#: Loads that give the model a temperature.
_TEMPERATURE_LOADS = (TemperatureChange, *TEMPERATURE_FIELD_LOADS)

LINEAR_TYPES = frozenset({StudyType.STATIC, StudyType.MODAL, StudyType.BUCKLING, StudyType.THERMAL, StudyType.THERMAL_STRESS})


# ------------------------------------------------------------------------------------- helpers
def _model_text(cards: Iterable[Cards]) -> str:
    """Model-definition text of several cards, each distinct block once, in order."""
    return "".join(dict.fromkeys(c.model for c in cards if c.model))


def _step(procedure: str, *body: str, perturbation: bool = False) -> str:
    head = "*STEP, PERTURBATION\n" if perturbation else "*STEP\n"
    return head + procedure + "".join(body) + "*END STEP\n"


def _check_materials(mesh: Mesh, materials: Mapping[int, Material], *, conductivity: bool = False, expansion: bool = False) -> None:
    for body in (int(b) for b in mesh.body_ids()):
        material = materials.get(body)
        if material is None:
            raise InputError(f"body {body} has no material", code="missing_material",
                             hint="pass materials as a dict keyed by body id that covers every body")
        if conductivity and material.conductivity is None:
            raise InputError(f"material '{material.name}' of body {body} has no thermal conductivity",
                             code="missing_property", hint="a thermal study needs 'conductivity' on every material")
        if expansion and material.thermal_expansion is None:
            raise InputError(f"material '{material.name}' of body {body} has no thermal expansion coefficient",
                             code="missing_property", hint="thermal strain needs 'thermal_expansion' on every material")


def _supports(study: StudySpec, mesh: Mesh, *, homogeneous: bool = False, required: bool = False) -> Cards:
    if required and not study.supports:
        raise InputError("a static or buckling solve needs at least one support", code="no_supports",
                         hint="without supports the stiffness matrix is singular (rigid-body motion)")
    return support_cards(study.supports, mesh, homogeneous=homogeneous)


def _loads(study: StudySpec, mesh: Mesh, temperatures: Mapping[str, np.ndarray] | None = None) -> Cards:
    if not temperatures_as_field(study):
        return Cards.join(load_cards(x, mesh, reference_temperature=study.reference_temperature) for x in study.loads)
    others = [load_cards(x, mesh) for x in study.loads if not isinstance(x, _TEMPERATURE_LOADS)]
    return Cards.join([*others, temperature_field_cards(study, mesh, stored=temperatures)])


def _thermal(study: StudySpec, mesh: Mesh) -> Cards:
    if not any(isinstance(c, FixedTemperature | Convection | Radiation) for c in study.thermal):
        raise InputError(
            "a steady thermal solve needs at least one fixed temperature, convection or radiation condition",
            code="thermal_underconstrained", hint="otherwise the temperature level is undetermined",
        )
    _check_heat_paths(study, mesh)
    return Cards.join(thermal_cards(c, mesh) for c in one_film_per_face(study.thermal))


def _check_heat_paths(study: StudySpec, mesh: Mesh) -> None:
    """Refuse a steady solve in which a part of the mesh has no way to lose heat, as the in-house solver does.

    CalculiX does not stop there: it leaves such a part at the temperature it started from, whatever heats it.
    """
    from fea.fem.thermal import floating_bodies

    held = [f for c in study.thermal if isinstance(c, FixedTemperature | Radiation) or (isinstance(c, Convection) and c.coefficient > 0.0)
            for f in face_ids(c.faces)]
    floating = floating_bodies(mesh, mesh.face_nodes(sorted(set(held))) if held else np.empty(0, dtype=np.int64))
    if floating:
        raise InputError(f"the steady temperature is not determined on bodies {floating}: no fixed temperature, convection or radiation",
                         code="unanchored_thermal", hint="add a fixed temperature or a film/radiation condition, or run a transient",
                         details={"bodies": floating})


def _face_totals(faces: Iterable[int], key: str) -> str:
    return "".join(f"*NODE PRINT, NSET={names.face_node_set(f)}, TOTALS=ONLY\n{key}\n" for f in faces)


def _supported_faces(study: StudySpec) -> list[int]:
    """Faces whose reaction total is printed; the total of an edge support is taken from the nodal reactions."""
    return sorted({f for s in study.supports if not isinstance(s, EdgeDisplacement) for f in face_ids(s.faces)})


def _static_outputs(study: StudySpec, *, temperatures: bool, energy: bool = True) -> str:
    """Output requests of a static step. ``energy=False`` drops ELSE: CalculiX treats a static step
    after a heat-transfer step as nonlinear, and then energy output may only be requested in step 1."""
    node = (*NODE_FILE_STATIC, "NT") if temperatures else NODE_FILE_STATIC
    totals = [k for k in EL_PRINT_TOTALS_STATIC if energy or k != "ELSE"]
    return (
        f"*NODE FILE\n{', '.join(node)}\n*EL FILE\n{', '.join(EL_FILE_STATIC)}\n"
        + _face_totals(_supported_faces(study), "RF")
        + (f"*EL PRINT, ELSET={names.ALL_ELEMENTS}, TOTALS=ONLY\n{', '.join(totals)}\n" if totals else "")
    )


def _heat_outputs(study: StudySpec) -> str:
    fixed = sorted({f for c in study.thermal if isinstance(c, FixedTemperature) for f in face_ids(c.faces)})
    return (
        f"*NODE FILE\n{', '.join(NODE_FILE_HEAT)}\n*EL FILE\n{', '.join(EL_FILE_HEAT)}\n"
        + _face_totals(fixed, "RFL")
    )


def _warn_ignored(study: StudySpec, *, loads: bool = False, thermal: bool = False) -> None:
    if loads and study.loads:
        log.warning("study '%s' (%s): %d structural load(s) are ignored", study.name, study.type.value, len(study.loads))
    if thermal and study.thermal:
        log.warning("study '%s' (%s): %d thermal condition(s) are ignored", study.name, study.type.value, len(study.thermal))


def _extra(study: StudySpec, key: str, default):
    return study.solver.extra.get(key, default)


def ignored_amplitudes(study: StudySpec) -> list[str]:
    """Names of the amplitudes the study's supports, loads and thermal conditions ask for.

    The linear and steady steps written here apply the full value and ignore them.
    """
    items = (*study.supports, *study.loads, *study.thermal)
    return sorted({item.amplitude for item in items if getattr(item, "amplitude", None)})


# ------------------------------------------------------------------------------- what is refused
def _contact_refusals(study: StudySpec) -> list[Refusal]:
    """CalculiX takes a contact in its nonlinear steps only: none of the writers here writes one."""
    if not study.contacts:
        return []
    if is_transient_thermal(study):
        return [Refusal("contacts are not supported in the transient thermal CalculiX step", code="ccx_contact_in_linear_study",
                        hint="use a conformal mesh for bonded bodies")]
    return [Refusal("contacts are not supported in the linear CalculiX steps", code="ccx_contact_in_linear_study",
                    hint="use a conformal mesh for bonded bodies, or a nonlinear study for contact")]


def _buckling_refusals(study: StudySpec) -> list[Refusal]:
    if any(isinstance(x, _TEMPERATURE_LOADS) for x in study.loads):
        return [Refusal("CalculiX takes no thermal loads in a buckling study", code="ccx_thermal_load_in_buckling",
                        hint="remove the temperature change, or run a static study for it")]
    return []


def _prestress_refusals(study: StudySpec) -> list[Refusal]:
    """What the two steps of a modal study with ``modal.prestress`` cannot take; empty for every other study."""
    if not prestress.wanted(study):
        return []
    out: list[Refusal] = []
    if any(isinstance(x, _TEMPERATURE_LOADS) for x in study.loads):
        out.append(Refusal("a temperature change is not taken as the load behind the frequencies on the CalculiX path yet",
                           code="ccx_thermal_load_in_prestress",
                           hint="remove the temperature change, or set solver.backend to 'inhouse'"))
    settings_given = prestress.nonlinear_settings(study)
    if settings_given:
        out.append(Refusal(prestress.nonlinear_state_text(settings_given), code="prestress_nonlinear_state", hint=prestress.NONLINEAR_STATE_HINT))
    return out


def _explicit_thermal_refusals(study: StudySpec) -> list[Refusal]:
    if study.transient is not None and study.transient.scheme != "implicit":
        return [Refusal("transient heat conduction is integrated with backward Euler (implicit) only", code="explicit_thermal",
                        hint="set transient.scheme to 'implicit'")]
    return []


def _thermal_stress_refusals(study: StudySpec) -> list[Refusal]:
    """What neither thermal stress writer takes: the temperatures of another result, and a temperature change on top of the solved field."""
    out: list[Refusal] = []
    if study.temperature_from is not None:
        out.append(Refusal(
            "temperatures from a finished thermal result are not supported on the CalculiX path yet", code="ccx_temperature_from",
            hint="leave 'temperature_from' empty; the deck then solves the heat transfer itself. The in-house backend "
                 "(solver.backend 'inhouse') is the one that reads 'temperature_from'"))
    if any(isinstance(x, TemperatureChange) for x in study.loads):
        out.append(Refusal("a temperature change cannot be combined with a solved temperature field", code="ccx_temperature_change_on_field",
                           hint="drop the temperature change load from the thermal stress study"))
    return out


def _stress_free_refusals(study: StudySpec) -> list[Refusal]:
    """A transient thermal stress run is stress-free at its initial temperature, whatever ``reference_temperature`` says."""
    start = float(study.thermal_options.initial_temperature)
    if abs(start - float(study.reference_temperature)) <= STRESS_FREE_TEMPERATURE_TOL:
        return []
    return [Refusal(
        f"the initial temperature {start:g} K differs from the stress-free temperature "
        f"{float(study.reference_temperature):g} K: CalculiX takes the initial state of a transient as stress-free",
        code="ccx_initial_not_stress_free",
        # every route named here runs: a static study with a temperature_result load on both backends
        # (fea.ccx.solve.HANDLED_INPUTS, fea.studies.run.LINEAR_INPUTS), 'temperature_from' on the in-house backend only
        hint="set reference_temperature equal to thermal_options.initial_temperature. For another stress-free temperature, "
             "solve the temperatures alone in a transient thermal study, then run a static study with a load of kind "
             "'temperature_result' that names that result and the time you want: CalculiX and the in-house backend both run it. "
             "A thermal stress study that names the result in 'temperature_from' runs on the in-house backend only "
             "(solver.backend 'inhouse'), with the temperatures of the last time of that result")]


def _transient_refusals(study: StudySpec) -> list[Refusal]:
    """What ``transient_thermal_steps`` refuses, in the order it raises it."""
    out = _contact_refusals(study) + _explicit_thermal_refusals(study)
    if study.type == StudyType.THERMAL_STRESS:
        out += _thermal_stress_refusals(study) + _stress_free_refusals(study)
    return out


def refused(study: StudySpec) -> list[Refusal]:
    """What the writer of this linear or transient thermal study refuses, in the order it raises it; empty when it writes the study.

    The writers call the same functions and raise the first, so this list is the refusal of the run. Nothing is written
    and nothing but the study is read. A study type that is not written here has no entry.
    """
    if study.type not in LINEAR_TYPES:
        return []
    if is_transient_thermal(study):
        return _transient_refusals(study)
    out = _contact_refusals(study)
    if study.type == StudyType.BUCKLING:
        out += _buckling_refusals(study)
    out += _prestress_refusals(study)
    if study.type == StudyType.THERMAL_STRESS:
        out += _thermal_stress_refusals(study)
    return out


def buckle_accuracy(study: StudySpec) -> float:
    """Accuracy of ``*BUCKLE``: ``study.buckling.accuracy``, or ``solver.extra["ccx_buckle_accuracy"]`` if given."""
    raw = _extra(study, "ccx_buckle_accuracy", study.buckling.accuracy)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = math.nan
    if not (math.isfinite(value) and value > 0.0):
        raise InputError(f"the buckling accuracy must be a positive number, got {raw!r}", code="bad_buckle_accuracy",
                         hint="set buckling.accuracy, or solver.extra['ccx_buckle_accuracy'], to e.g. 1e-6")
    return value


# ---------------------------------------------------------------------------------- the steps
def static_step(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                temperatures: Mapping[str, np.ndarray] | None = None) -> str:
    """A linear ``*STATIC`` step with the study's supports and loads, preceded by any model cards it needs.

    ``temperatures`` holds the nodal temperatures (K) of the stored results its loads name, by result id.
    """
    heated = any(isinstance(x, _TEMPERATURE_LOADS) for x in study.loads)
    _check_materials(mesh, materials, expansion=heated)
    _warn_ignored(study, thermal=True)
    sup, lds = _supports(study, mesh, required=True), _loads(study, mesh, temperatures)
    return _model_text([sup, lds]) + _step("*STATIC\n", sup.step, lds.step, _static_outputs(study, temperatures=heated))


def frequency_step(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """A ``*FREQUENCY`` step: the lowest ``modal.n_modes`` modes, mass-normalised.

    The optional bounds (Hz) go on the data line. Measured on 2.24: CalculiX still computes the
    ``n_modes`` lowest modes and then leaves out of the .dat eigenvalue table those outside the bounds,
    so a lower bound gives fewer modes rather than modes above it. Participation factors and effective
    modal masses are always printed to the .dat file.

    With ``modal.prestress`` the static step of the loads comes first and this step carries no bounds: see the
    module docstring.
    """
    if prestress.wanted(study):
        return _prestressed_frequency_steps(study, mesh, materials)
    _check_materials(mesh, materials)
    _warn_ignored(study, loads=True, thermal=True)
    opts = study.modal
    if opts.min_frequency:
        log.warning("CalculiX computes the %d lowest modes and drops those below %g Hz; it does not shift to the bound",
                    opts.n_modes, opts.min_frequency)
    data = [str(opts.n_modes)]
    if opts.min_frequency is not None or opts.max_frequency is not None:
        data.append(fmt(opts.min_frequency or 0.0))
    if opts.max_frequency is not None:
        data.append(fmt(opts.max_frequency))
    sup = _supports(study, mesh, homogeneous=True)
    return _model_text([sup]) + _step(_frequency_card(study, data), sup.step, f"*NODE FILE\n{', '.join(NODE_FILE_MODES)}\n")


def _frequency_card(study: StudySpec, data: list[str]) -> str:
    storage = ", STORAGE=YES" if _extra(study, "ccx_frequency_storage", FREQUENCY_STORAGE) else ""
    return f"*FREQUENCY{storage}\n{', '.join(data)}\n"


def _prestressed_frequency_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """``*STATIC`` under the loads, then the ``n_modes`` lowest modes of the loaded part, without bounds on the frequency."""
    raise_first(_prestress_refusals(study))
    missing = prestress.missing_load(study)
    if missing is not None:
        raise missing
    static = static_step(study, mesh, materials)
    held = _supports(study, mesh, homogeneous=True)  # its model cards are those of the static step
    return static + _step(_frequency_card(study, [str(study.modal.n_modes)]), held.step,
                          f"*NODE FILE\n{', '.join(NODE_FILE_MODES)}\n" + NO_MORE_STATIC_OUTPUT, perturbation=True)


def buckling_step(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """A ``*BUCKLE`` step: ``buckling.n_modes`` factors of the study's loads (the reference load).

    The step also writes the static state under the reference load, with the static output requests.
    """
    _check_materials(mesh, materials)
    _warn_ignored(study, thermal=True)
    raise_first(_buckling_refusals(study))
    if not study.loads and not any(isinstance(s, Displacement | EdgeDisplacement) for s in study.supports):
        raise InputError("a buckling study needs a reference load", code="no_load")
    sup, lds = _supports(study, mesh, required=True), _loads(study, mesh)
    procedure = f"*BUCKLE\n{study.buckling.n_modes}, {fmt(buckle_accuracy(study))}\n"
    return _model_text([sup, lds]) + _step(procedure, sup.step, lds.step, _static_outputs(study, temperatures=False))


def heat_transfer_step(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """A ``*HEAT TRANSFER, STEADY STATE`` step, preceded by the initial temperatures."""
    if study.thermal_options.transient:
        raise NotSupportedError("transient heat transfer is written by the transient step writer, not here", code=WRONG_WRITER,
                                hint="call fea.ccx.steps_linear.transient_thermal_steps for a study with thermal_options.transient")
    _check_materials(mesh, materials, conductivity=True)
    _warn_ignored(study, loads=True)
    th = _thermal(study, mesh)
    model = initial_temperature_cards(study.thermal_options.initial_temperature) + _model_text([th])
    return model + _step("*HEAT TRANSFER, STEADY STATE\n1., 1.\n", th.step, _heat_outputs(study))


def thermal_stress_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """One deck: a steady heat-transfer step, then a static step that uses its temperatures.

    The stress-free temperature is ``study.reference_temperature`` (the initial temperature of the deck).
    """
    if study.thermal_options.transient:
        raise NotSupportedError("transient thermal stress is written by the transient step writer, not here", code=WRONG_WRITER,
                                hint="call fea.ccx.steps_linear.transient_thermal_steps for a study with thermal_options.transient")
    raise_first(_thermal_stress_refusals(study))
    _check_materials(mesh, materials, conductivity=True, expansion=True)
    th, sup, lds = _thermal(study, mesh), _supports(study, mesh, required=True), _loads(study, mesh)
    model = initial_temperature_cards(study.reference_temperature) + _model_text([th, sup, lds])
    heat = _step("*HEAT TRANSFER, STEADY STATE\n1., 1.\n", th.step, _heat_outputs(study))
    static = _step("*STATIC\n", sup.step, lds.step, _static_outputs(study, temperatures=True, energy=False))
    return model + heat + static


# --------------------------------------------------------------------------- the transient step
def is_transient_thermal(study: StudySpec) -> bool:
    """True for a thermal or thermal stress study that asks for a transient."""
    return study.type in (StudyType.THERMAL, StudyType.THERMAL_STRESS) and bool(study.thermal_options.transient)


def transient_increments(study: StudySpec) -> tuple[float, int, int]:
    """Time step in s, number of increments, and the stride of the results a transient thermal study keeps.

    The rule of the platform's own transient solver (``fea.fem.thermal.transient_steps``):
    ``ceil(duration / initial_increment)`` equal increments (100 without an initial increment), results
    every ``round(output_interval / time step)`` increments and at the end (every increment without an
    output interval).
    """
    options = study.transient
    if options is None:
        raise InputError("the study asks for a transient thermal run and gives no time options",
                         code="missing_transient",
                         hint="set transient=TransientOptions(duration=..., initial_increment=...) on the study")
    raise_first(_explicit_thermal_refusals(study))
    from fea.fem.thermal import transient_steps  # the one place that states the rule

    first = None if options.initial_increment is None else float(options.initial_increment)
    dt, n = transient_steps(float(options.duration), first)
    every = 1 if options.output_interval is None else max(1, int(round(float(options.output_interval) / dt)))
    return dt, n, every


def _deck_amplitudes(study: StudySpec) -> tuple[str, dict[str, str]]:
    """The ``*AMPLITUDE`` tables of the study (on the step time) and the deck name of each."""
    from fea.ccx.steps_nonlinear import amplitude_cards, amplitude_name  # one naming rule for both writers

    return amplitude_cards(study), {a.name: amplitude_name(i) for i, a in enumerate(study.amplitudes)}


def _mechanical_tables(study: StudySpec, dt: float) -> tuple[str, dict[str | None, str]]:
    """``*AMPLITUDE`` tables that start every mechanical load of a transient thermal stress step from zero.

    Returns the tables and the deck name for each amplitude name the supports and loads use (None: no
    amplitude). A table is 0 at time zero, the value of the study's amplitude at the end of the first
    increment (1 without an amplitude) and the study's amplitude from there on. CalculiX takes a load at the
    end of each increment, so every result sees exactly the study's value; only the state at time zero
    changes, from "loaded but undeformed" to "unloaded and undeformed". Measured on 2.24: without this, a
    load that is there from time zero comes out 5.3 % too large at the first increment and 0.28 % too small
    at the second (the alpha method carries the imbalance of the start along); with it the first increment
    is right to 1e-5.
    """
    from fea.fem.loads import amplitude_value, find_amplitude

    used: list[str | None] = []
    for item in (*study.supports, *study.loads):
        if "amplitude" in type(item).model_fields and item.amplitude not in used:
            used.append(item.amplitude)
    position = {a.name: i for i, a in enumerate(study.amplitudes)}
    text, deck_name = "", {}
    for name in used:
        if name is None:
            deck, points = f"{MECHANICAL_AMPLITUDE_PREFIX}0", [(0.0, 0.0), (dt, 1.0)]
        else:
            amplitude = find_amplitude(study, name)
            deck = f"{MECHANICAL_AMPLITUDE_PREFIX}{position[name] + 1}"
            later = [(float(t), float(f)) for t, f in amplitude.points if float(t) > dt * (1.0 + FIRST_INCREMENT_REL)]
            points = [(0.0, 0.0), (dt, amplitude_value(amplitude, dt)), *later]
        pairs = [f"{fmt(t)}, {fmt(f)}" for t, f in points]
        lines = [", ".join(pairs[i : i + AMPLITUDE_PAIRS_PER_LINE]) + "\n"
                 for i in range(0, len(pairs), AMPLITUDE_PAIRS_PER_LINE)]
        text += f"*AMPLITUDE, NAME={deck}\n" + "".join(lines)
        deck_name[name] = deck
    return text, deck_name


def transient_thermal_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> str:
    """The step of a transient thermal or thermal stress study, preceded by the model cards it needs.

    ``thermal``: ``*HEAT TRANSFER, DIRECT`` over ``transient.duration`` in the increments of
    ``transient_increments``, from the uniform ``thermal_options.initial_temperature`` on all nodes.

    ``thermal_stress``: ``*UNCOUPLED TEMPERATURE-DISPLACEMENT, DIRECT`` with the same increments: every
    increment solves the temperatures first and then the displacements they cause. Measured on 2.24 against
    the platform's own solvers (backward Euler temperatures, then a static solve with them): temperatures
    agree to 1e-5 of their rise and displacements to 2e-5 at every increment. Three things to know:

    * The stress-free state is the initial temperature. CalculiX takes the thermal strain relative to the
      initial temperature whatever ``*EXPANSION, ZERO=`` says (measured: a 26.85 K offset between the two
      changed the displacements by 95 %), so a ``reference_temperature`` that differs from
      ``thermal_options.initial_temperature`` is refused.
    * The mechanical part is implicit dynamics with the mass of the model in it. With time steps far above
      the structure's periods that is the static answer (kinetic energy 2e-9 of the strain energy on the
      test bar); with a time step near a period it is a vibration. The step prints both energies so the
      runner can say which it was.
    * Mechanical loads and prescribed displacements follow their amplitudes (value at the end of each
      increment); without one they act in full at every result. In the deck each starts from zero at time
      zero (``_mechanical_tables``), which is what keeps the first results right.

    Heat flows, heat fluxes and internal heat follow their amplitudes too, as they are.
    """
    if not is_transient_thermal(study):
        raise NotSupportedError(
            f"study type '{study.type.value}' without thermal_options.transient is not a transient thermal study", code=WRONG_WRITER,
            hint="steady and linear study types are written by fea.ccx.steps_linear.build_steps",
        )
    raise_first(_transient_refusals(study))
    stressed = study.type == StudyType.THERMAL_STRESS
    _check_materials(mesh, materials, conductivity=True, expansion=stressed)
    for body in (int(b) for b in mesh.body_ids()):
        material = materials[body]
        for attribute, what in (("specific_heat", "specific heat"), ("density", "density")):
            if getattr(material, attribute) is None:
                raise InputError(f"material '{material.name}' of body {body} has no {what}", code="missing_property",
                                 hint=f"a transient thermal study needs '{attribute}' on every material")
    dt, n, _ = transient_increments(study)
    duration = float(study.transient.duration)
    start = float(study.thermal_options.initial_temperature)
    tables, deck_name = _deck_amplitudes(study)
    th = Cards.join(thermal_cards(c, mesh, amplitudes=deck_name) for c in one_film_per_face(study.thermal))
    model = initial_temperature_cards(start) + tables
    if not stressed:
        _warn_ignored(study, loads=True)
        procedure = f"*HEAT TRANSFER, DIRECT\n{fmt(dt)}, {fmt(duration)}\n"
        outputs = f"*NODE FILE\n{', '.join(NODE_FILE_HEAT)}\n*EL FILE\n{', '.join(EL_FILE_HEAT)}\n"
        return (model + _model_text([th]) + f"*STEP, INC={n + TRANSIENT_INC_MARGIN}\n" + procedure + th.step
                + outputs + "*END STEP\n")

    if not study.supports:
        raise InputError("a thermal stress solve needs at least one support", code="no_supports",
                         hint="without supports the stiffness matrix is singular (rigid-body motion)")
    starts, started = _mechanical_tables(study, dt)
    supports = [s.model_copy(update={"amplitude": started[s.amplitude]}) if "amplitude" in type(s).model_fields else s
                for s in study.supports]
    sup = support_cards(supports, mesh, amplitudes=True)
    lds = Cards.join(
        load_cards(x, mesh, reference_temperature=study.reference_temperature, amplitude=started[x.amplitude])
        for x in study.loads
    )
    procedure = (f"*UNCOUPLED TEMPERATURE-DISPLACEMENT, DIRECT, ALPHA={fmt(TRANSIENT_STRESS_ALPHA)}\n"
                 f"{fmt(dt)}, {fmt(duration)}\n")
    outputs = (f"*NODE FILE\n{', '.join(NODE_FILE_TRANSIENT_STRESS)}\n*EL FILE\n{', '.join(EL_FILE_TRANSIENT_STRESS)}\n"
               f"*EL PRINT, ELSET={names.ALL_ELEMENTS}, TOTALS=ONLY\n{', '.join(EL_PRINT_TOTALS_TRANSIENT_STRESS)}\n")
    return (model + starts + _model_text([th, sup, lds]) + f"*STEP, NLGEOM=NO, INC={2 * n + TRANSIENT_INC_MARGIN}\n"
            + procedure + sup.step + th.step + lds.step + outputs + "*END STEP\n")


_WRITERS = {
    StudyType.STATIC: static_step,
    StudyType.MODAL: frequency_step,
    StudyType.BUCKLING: buckling_step,
    StudyType.THERMAL: heat_transfer_step,
    StudyType.THERMAL_STRESS: thermal_stress_steps,
}


def build_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                temperatures: Mapping[str, np.ndarray] | None = None) -> str:
    """The step part of the deck for a linear study type; ``NotSupportedError`` for any other type.

    ``temperatures``: see ``static_step``, the only linear step that takes a temperature field.
    """
    writer = _WRITERS.get(study.type)
    if writer is None:
        raise NotSupportedError(
            f"study type '{study.type.value}' is not a linear CalculiX study", code=WRONG_WRITER,
            hint="nonlinear, quasi-static and dynamic steps come from the nonlinear step writer",
        )
    raise_first(_contact_refusals(study))
    ignored = ignored_amplitudes(study)
    if ignored:
        log.warning("study '%s' (%s): amplitude(s) %s are ignored, the full value is applied",
                    study.name, study.type.value, ", ".join(ignored))
    if writer is static_step:
        return static_step(study, mesh, materials, temperatures=temperatures)
    return writer(study, mesh, materials)
