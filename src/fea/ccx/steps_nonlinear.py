"""CalculiX steps for nonlinear static, quasi-static and dynamic studies.

``build_steps`` returns a ``NonlinearDeck``: ``model_cards`` (amplitudes, output time points, Rayleigh
damping, the model cards of supports, loads and contacts) to place after the model part of the deck and
before the first ``*STEP``, and ``step_text`` (the ``*STEP`` block). ``model_cards + step_text`` is what
``fea.ccx.model.write_deck`` takes as its step text. The model is referred to only through
``fea.ccx.names``; supports and loads are written by ``fea.ccx.bc``, contacts by ``fea.ccx.contact``.

What each study type becomes (CalculiX 2.24 manual; every statement marked "measured" is checked by
``tests/ccx/test_steps_nonlinear*.py``):

* ``nonlinear_static``: one ``*STATIC`` step of time period 1. ``NonlinearOptions`` gives the initial,
  smallest and largest increment as fractions of the step and ``INC``. Loads and prescribed displacements
  are ramped linearly over the step (the CalculiX default for ``*STATIC``). Results are written every
  increment.
* ``quasi_static``: one ``*STATIC`` step of time period ``transient.duration``. Loads follow their
  amplitudes; a load without one ramps over the event. Measured: CalculiX's automatic increments step
  over the corners of an amplitude (a load peak is then never applied and the plastic strain is wrong),
  so the corners of every amplitude are put into a ``*TIME POINTS`` list together with the output times.
  CalculiX ends an increment on every time point and writes results there and nowhere else.
  Measured as well: a model with nothing nonlinear in it (no large deformation, no plasticity, no
  contact pair) is solved by CalculiX in a single linear increment whatever the increments and time
  points say, and only the end state is written. Such an event is therefore written as one linear
  ``*STATIC`` step per output time, with amplitudes on the total time (see ``is_linear_model``).
  The same single increment happens in a ``nonlinear_static`` study of a linear model; there it is
  the right answer.
* ``dynamic``, ``scheme="implicit"``: ``*DYNAMIC`` (Hilber-Hughes-Taylor, ``ALPHA=-0.05`` by default).
  Loads without an amplitude act at full size from time zero (the CalculiX default for ``*DYNAMIC``).
  CalculiX grows the increment whenever iterations converge quickly, which is always the case for a
  linear model, so the largest increment is capped at the initial one unless an option says otherwise.
* ``dynamic``, ``scheme="explicit"``: ``*DYNAMIC, EXPLICIT``. CalculiX picks the increment itself from
  the wave speed and ignores the initial increment. See ``explicit_notes`` for what it can and cannot do.
* Contact pairs in implicit dynamics are written like in static steps, but measured on two stacked
  blocks hit by a step pressure: when the faces start exactly touching and unloaded, the first increment
  does not converge ("too many cutbacks", also with a softer penalty, node-to-face contact or a relaxed
  contact count criterion); with a starting gap of 0.1 micrometre the run goes through and the contact
  force is right (p A, then 2 p A after the reflection), but CalculiX's impact rules shrink the
  increments about tenfold. Bonded contact as ``*TIE`` runs in dynamics without trouble.
* A part that only a contact can hold, with no contact point closed at the start, gets a start position in touch in the two
  static types (``fea.ccx.contact_start`` says why and what was measured).
* Large deformation is ``NLGEOM`` on ``*STEP``; without it ``NLGEOM=NO`` is written so nothing switches
  it on behind the owner's back. With ``NLGEOM`` a pressure follows the deforming face; forces keep their
  direction.

* A temperature change with an amplitude gets its own table, because CalculiX scales the temperature
  and not its change (measured). ``fea.ccx.bc.load_cards(history=)`` derives the table.

Options that are not in ``StudySpec`` come from ``study.solver.extra`` (keys ``ccx_<field>`` of
``NonlinearControls``) or are passed in.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from fea.ccx import names
from fea.ccx.bc import (
    Cards,
    face_ids,
    initial_temperature_cards,
    initial_velocity_cards,
    load_cards,
    support_cards,
    temperature_field_cards,
    temperatures_as_field,
)
from fea.ccx.contact import ContactOptions, contact_cards, contact_options, plan_contacts
from fea.ccx.contact import refused as refused_contacts
from fea.ccx.contact_start import start_cards, start_motions
from fea.ccx.refusal import WRONG_WRITER, Refusal, raise_first
from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import TET_FACES, Mesh
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    EdgeDisplacement,
    MomentLoad,
    PressureLoad,
    StudySpec,
    StudyType,
    TemperatureChange,
)
from fea.fem.loads import amplitude_factor

log = logging.getLogger(__name__)

#: CalculiX reads a real from at most 20 characters and a line of at most 132.
MAX_FIELD_CHARS = 20
MAX_LINE_CHARS = 132
#: Time-factor pairs per data line (CalculiX allows four; three always fit into 132 characters).
PAIRS_PER_LINE = 3
#: Result frames of a quasi-static or dynamic event when ``transient.output_interval`` is not given.
DEFAULT_OUTPUT_FRAMES = 20
#: Increments of an implicit dynamic event when ``transient.initial_increment`` is not given.
DEFAULT_DYNAMIC_INCREMENTS = 100
#: Numerical damping of implicit dynamics (CalculiX default; 0 = none, -1/3 = most).
HHT_ALPHA = -0.05
#: ``INC`` of a dynamic step is at least this many times the increments the event needs at its initial size.
DYNAMIC_INC_SAFETY = 4
#: The same for an explicit step with contact: the penalty makes CalculiX cut its increment to between a sixth and a tenth of
#: the estimate (measured on two bars meeting end on), and a run that reaches ``INC`` stops there. A limit costs nothing.
EXPLICIT_CONTACT_INC_SAFETY = 40
#: CalculiX's explicit increment on C3D10 divided by (smallest element altitude / dilatational wave
#: speed). Measured on 2.24: 0.177 on straight-sided C3D10. Used only to size ``INC`` and the output
#: frequency; CalculiX computes the real increment.
EXPLICIT_STEP_FACTOR = 0.177
#: Name of the output time point list.
TIME_POINTS_NAME = "TPOUT"
#: Name of the ramp over the whole event given to loads without an amplitude in a multi-step event.
RAMP_NAME = "AMPRAMP"
#: Deck names of the temperature histories are this plus the 1-based position of the load in the study.
TEMPERATURE_AMPLITUDE_PREFIX = "AMPT"
#: Two times closer than this fraction of the duration are one time point.
TIME_MERGE_REL = 1e-9
#: Defaults of ``*CONTROLS`` in CalculiX 2.24 (manual 7.24), restated when one of them is changed.
TIME_INCREMENTATION_DEFAULTS = {"I0": 4, "IR": 8, "IP": 9, "IC": 16, "IL": 10, "IG": 4, "IA": 5}
CUTBACK_DEFAULTS = {"DF": 0.25, "DC": 0.5, "DB": 0.75, "DA": 0.85, "DD": 1.5}
FIELD_DEFAULTS = {"RN": 0.005, "CN": 0.01, "RP": 0.02, "EPS": 1e-5, "CEPS": 1e-3, "RL": 1e-8}
LINE_SEARCH_DEFAULTS = {"MAX": 1.01, "MIN": 0.25}
#: Prefix of option keys in ``study.solver.extra``.
EXTRA_PREFIX = "ccx_"

#: Fields of ``study.nonlinear`` that are the controls of the same name here.
TYPED_CONTROLS = ("residual_tolerance", "correction_tolerance", "max_iterations")

NONLINEAR_TYPES = frozenset({StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC, StudyType.DYNAMIC})


@dataclass(frozen=True)
class NonlinearDeck:
    """The step part of a nonlinear deck, split where the deck writer needs it."""

    model_cards: str  # before the first *STEP: amplitudes, time points, damping, constraint and contact definitions
    step_text: str  # the *STEP ... *END STEP block(s)

    @property
    def text(self) -> str:
        """Everything that follows the model part of the deck."""
        return self.model_cards + self.step_text


@dataclass(frozen=True)
class NonlinearControls:
    """Solution controls outside ``StudySpec``; ``None`` keeps the CalculiX default.

    Set them in ``study.solver.extra`` as ``ccx_<field>`` or pass an instance.
    """

    #: Fixed increments (``DIRECT``): no automatic increment size. Not allowed with output time points.
    direct: bool = False
    #: Nonlinear static: write results every Nth increment (the last one is always written).
    output_frequency: int = 1
    #: Events: number of evenly spaced result frames when ``transient.output_interval`` is not given.
    output_frames: int = DEFAULT_OUTPUT_FRAMES
    #: Also print stress, strain and plastic strain at the integration points to the .dat file.
    ip_output: bool = False
    #: ``*CONTROLS, PARAMETERS=FIELD``: largest residual force over average force (default 0.005) and
    #: largest correction over largest increment of the solution (default 0.01).
    residual_tolerance: float | None = None
    correction_tolerance: float | None = None
    #: ``*CONTROLS, PARAMETERS=TIME INCREMENTATION``: iterations allowed per increment (16) and cutbacks (5).
    max_iterations: int | None = None
    max_cutbacks: int | None = None
    #: ``*CONTROLS, PARAMETERS=LINE SEARCH`` (face-to-face contact only): smallest (0.25) and largest (1.01) factor.
    line_search_min: float | None = None
    line_search_max: float | None = None
    #: Implicit dynamics: Hilber-Hughes-Taylor alpha between -1/3 and 0.
    hht_alpha: float = HHT_ALPHA
    #: Implicit dynamics: largest increment in s, the first one included; ``None`` = the first increment (no growth).
    dynamic_max_increment: float | None = None
    #: Explicit dynamics: smallest increment in s the owner accepts. CalculiX adds mass to every element
    #: whose stable increment is smaller (selective mass scaling). ``None`` = no mass scaling.
    explicit_min_increment: float | None = None
    #: Explicit dynamics: write results every Nth increment; ``None`` = from the output interval and
    #: the estimated increment.
    explicit_output_every: int | None = None

    def __post_init__(self) -> None:
        if not -1.0 / 3.0 <= self.hht_alpha <= 0.0:
            raise InputError(f"hht_alpha must lie between -1/3 and 0, got {self.hht_alpha}")
        for name in ("output_frequency", "output_frames"):
            if int(getattr(self, name)) < 1:
                raise InputError(f"control '{name}' must be at least 1")
        for name in ("residual_tolerance", "correction_tolerance", "line_search_min", "line_search_max",
                     "dynamic_max_increment", "explicit_min_increment"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise InputError(f"control '{name}' must be positive, got {value}")
        for name in ("max_iterations", "max_cutbacks", "explicit_output_every"):
            value = getattr(self, name)
            if value is not None and int(value) < 1:
                raise InputError(f"control '{name}' must be at least 1, got {value}")


def nonlinear_controls(study: StudySpec) -> NonlinearControls:
    """Controls from ``study.solver.extra`` (keys ``ccx_<field>``) and from the typed fields of ``study.nonlinear``.

    Other ``ccx_`` keys are left alone. The contract refuses a control that is given in both places.
    """
    known = {f.name for f in fields(NonlinearControls)}
    given = {key[len(EXTRA_PREFIX):]: value for key, value in study.solver.extra.items()
             if key.startswith(EXTRA_PREFIX) and key[len(EXTRA_PREFIX):] in known}
    given |= {name: value for name in TYPED_CONTROLS if (value := getattr(study.nonlinear, name)) is not None}
    return NonlinearControls(**given)


def refused_inputs(study: StudySpec) -> list[str]:
    """What the study asks for that CalculiX 2.24 cannot do in a nonlinear or event study, in plain words."""
    options, out = study.nonlinear, []
    if options.arc_length:
        out.append("it has no arc-length method: it raises the load and stops at a limit point (nonlinear.arc_length)")
    if options.load_stiffness != "auto":
        out.append("it decides itself what a follower pressure adds to the stiffness (nonlinear.load_stiffness)")
    if any(isinstance(load, PressureLoad) for load in study.loads):
        if options.large_deformation and options.pressure == "dead":
            out.append("with large deformation on, its pressure always follows the deformed face (nonlinear.pressure = 'dead')")
        if not options.large_deformation and options.pressure == "follower":
            out.append("with large deformation off, its pressure stays on the undeformed face (nonlinear.pressure = 'follower')")
    if options.large_deformation and any(isinstance(load, MomentLoad) for load in study.loads):
        out.append("with large deformation on, the nodal forces of a moment load would not turn with the face, so the moment would shrink "
                   "as the face turns: use large_deformation = false while rotations are small")
    explicit = study.transient is not None and study.transient.scheme == "explicit"
    given = [name for name in TYPED_CONTROLS if getattr(options, name) is not None]
    if study.type == StudyType.DYNAMIC and explicit and given:
        out.append(f"explicit dynamics has no iterations, so {', '.join('nonlinear.' + n for n in given)} would do nothing")
    return out


#: What to do about an entry of ``refused_inputs``.
INPUT_HINT = "change the setting, or use the in-house backend"


_ONE_HISTORY = Refusal("CalculiX takes one history for the temperature of a node, and the temperature loads of this study follow "
                       "different ones", code="temperature_histories", hint="give every temperature load the same amplitude")


def _history_refusals(study: StudySpec) -> list[Refusal]:
    """Temperature loads that go on one card (``temperatures_as_field``) can only follow one history together."""
    histories = {load.amplitude for load in study.loads if isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS))}
    if len(histories) < 2:
        return []
    if any(isinstance(load, TemperatureChange) and load.bodies.by not in ("all", "id") for load in study.loads):
        return []  # a selector that is not resolved yet: whether two changes meet on a body is not known before it is
    return [_ONE_HISTORY] if temperatures_as_field(study) else []


def _event_refusals(study: StudySpec, direct: bool) -> list[Refusal]:
    """What the builder of this study type refuses before it writes anything, in the order it raises it.

    ``direct``: fixed increments are asked for (``NonlinearControls.direct``).
    """
    out: list[Refusal] = []
    scheme = study.transient.scheme if study.transient is not None else "implicit"
    if study.type == StudyType.QUASI_STATIC:
        if scheme != "implicit":
            # the code fea.studies.run gives the same refusal before a run
            out.append(Refusal("a quasi-static event is solved implicitly", code="ccx_scheme_not_supported",
                               hint="set transient.scheme to 'implicit'"))
        if direct:
            out.append(Refusal("fixed increments (direct) cannot be combined with output time points", code="ccx_direct_in_quasi_static",
                               hint="CalculiX manual 7.133; leave 'direct' (solver.extra['ccx_direct']) off for a quasi-static event"))
    if study.type != StudyType.NONLINEAR_STATIC:  # there an amplitude is an input error, which its writer raises first
        out += _history_refusals(study)
    if study.type == StudyType.DYNAMIC and scheme == "explicit" and study.transient.rayleigh_beta > 0.0:  # below zero: an input error
        out.append(Refusal("explicit dynamics in CalculiX takes only mass-proportional damping", code="explicit_beta_damping",
                           hint="set transient.rayleigh_beta to 0, or use the implicit scheme"))
    return out


def refused(study: StudySpec, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None, *,
            controls: NonlinearControls | None = None, contact: ContactOptions | None = None) -> list[Refusal]:
    """What ``build_steps`` refuses for this study, in the order it raises it; empty when it writes the study. Nothing is written.

    ``build_steps``, the builders and the contact writer call the same functions and raise the first, so this list is
    the refusal of the run. The entries of ``refused_inputs`` come first, one each; ``build_steps`` raises those
    together in one error with the same code. The mesh and the materials only make the answer on the contacts exact
    (``fea.ccx.contact.refused``); ``controls`` and ``contact`` stand for the options of ``study.solver.extra``, as in
    ``build_steps``. A study type that is not written here has no entry.
    """
    if study.type not in NONLINEAR_TYPES:
        return []
    inputs = [Refusal(text, code="ccx_input_not_supported", hint=INPUT_HINT) for text in refused_inputs(study)]
    direct = bool(study.solver.extra.get(EXTRA_PREFIX + "direct", False)) if controls is None else bool(controls.direct)
    return inputs + _event_refusals(study, direct) + refused_contacts(study, mesh, materials, contact)


# --------------------------------------------------------------------------------------- text helpers
def _fmt(value: float) -> str:
    x = float(value)
    if not math.isfinite(x):
        raise InputError(f"cannot write the non-finite number {x} into a CalculiX deck", code="bad_value")
    text = repr(x)
    return text if len(text) <= MAX_FIELD_CHARS else f"{x:.13g}"  # 13 digits never exceed 20 characters


def _comment(text: str) -> str:
    return f"** {text.encode('ascii', 'replace').decode('ascii')}"[:MAX_LINE_CHARS] + "\n"


def _data_lines(values: list[str], per_line: int) -> str:
    return "".join(", ".join(values[i : i + per_line]) + "\n" for i in range(0, len(values), per_line))


def amplitude_name(index: int) -> str:
    """Deck name of the ``index``-th amplitude (0-based) of the study."""
    return f"AMP{index + 1}"


def _amplitude_names(study: StudySpec) -> dict[str, str]:
    return {amplitude.name: amplitude_name(i) for i, amplitude in enumerate(study.amplitudes)}


# ------------------------------------------------------------------------------------- model cards
def amplitude_cards(study: StudySpec, *, total_time: bool = False) -> str:
    """``*AMPLITUDE`` tables for ``study.amplitudes``, named ``AMP1``, ``AMP2``, ... in the study's order.

    Time is the step time (the event starts at zero); between points the factor is linear, outside
    them CalculiX holds the end values. ``total_time`` makes the tables run on the time since the start
    of the first step (``TIME=TOTAL TIME``), for events written as several steps.
    """
    out: list[str] = []
    clock = ", TIME=TOTAL TIME" if total_time else ""
    for index, amplitude in enumerate(study.amplitudes):
        if not amplitude.points:
            raise InputError(f"amplitude '{amplitude.name}' has no points", code="empty_amplitude")
        times = [float(t) for t, _ in amplitude.points]
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise InputError(f"the times of amplitude '{amplitude.name}' must increase", code="amplitude_order",
                             hint="model a jump as a short ramp")
        if times[0] < 0.0:
            raise InputError(f"amplitude '{amplitude.name}' starts before time zero", code="amplitude_order")
        out.append(_comment(f"{amplitude_name(index)} = amplitude '{amplitude.name}'"))
        out.append(f"*AMPLITUDE, NAME={amplitude_name(index)}{clock}\n")
        flat = [text for t, factor in amplitude.points for text in (_fmt(t), _fmt(factor))]
        out.append(_data_lines(flat, 2 * PAIRS_PER_LINE))
    return "".join(out)


def output_times(study: StudySpec, controls: NonlinearControls | None = None) -> list[float]:
    """Times in (0, duration] at which an event ends an increment and writes results.

    Multiples of ``transient.output_interval`` (or ``output_frames`` even parts of the duration), every
    corner of every amplitude, and the end of the event.
    """
    if study.transient is None:
        raise InputError("the study has no 'transient' time options", code="no_transient")
    ctl = controls or nonlinear_controls(study)
    duration = _duration(study)
    interval = study.transient.output_interval
    if interval is None:
        interval = duration / ctl.output_frames
    if not interval > 0.0:
        raise InputError(f"output_interval must be positive, got {interval}", code="bad_time")
    count = int(math.floor(duration / interval * (1.0 + TIME_MERGE_REL)))
    times = [k * interval for k in range(1, count + 1)]
    times += [float(t) for amplitude in study.amplitudes for t, _ in amplitude.points]
    times.append(duration)
    tol = TIME_MERGE_REL * duration
    out: list[float] = []
    for t in sorted(times):
        if t <= tol or t > duration + tol:
            continue
        t = min(t, duration)
        if not out or t - out[-1] > tol:
            out.append(t)
    return out


def time_point_cards(times: list[float]) -> str:
    """A ``*TIME POINTS`` list named ``TPOUT`` (step time)."""
    return f"*TIME POINTS, NAME={TIME_POINTS_NAME}\n" + _data_lines([_fmt(t) for t in times], 2 * PAIRS_PER_LINE)


def damping_cards(study: StudySpec) -> str:
    """Rayleigh damping ``C = alpha M + beta K`` for the whole model, or nothing when both are zero."""
    if study.transient is None:
        return ""
    alpha, beta = float(study.transient.rayleigh_alpha), float(study.transient.rayleigh_beta)
    if alpha < 0.0 or beta < 0.0:
        raise InputError("Rayleigh damping coefficients must not be negative", code="bad_damping")
    if alpha == 0.0 and beta == 0.0:
        return ""
    return f"*DAMPING, ALPHA={_fmt(alpha)}, BETA={_fmt(beta)}\n"


# ------------------------------------------------------------------------------------ step pieces
def _duration(study: StudySpec) -> float:
    duration = float(study.transient.duration)
    if not (math.isfinite(duration) and duration > 0.0):
        raise InputError(f"the event duration must be positive, got {duration}", code="bad_time")
    return duration


def _check_materials(mesh: Mesh, materials: Mapping[int, Material]) -> None:
    missing = [int(b) for b in mesh.body_ids() if int(b) not in materials]
    if missing:
        raise InputError(f"body(ies) {missing} have no material", code="missing_material",
                         hint="pass materials as a dict keyed by body id that covers every body")


def has_plasticity(study: StudySpec, materials: Mapping[int, Material]) -> bool:
    """True when plasticity is on and some material has a hardening curve or a yield strength."""
    return bool(study.nonlinear.plasticity) and any(
        m.plastic_curve or m.yield_strength is not None for m in materials.values()
    )


def _uses_amplitudes(study: StudySpec) -> bool:
    return any(getattr(item, "amplitude", None) for item in (*study.supports, *study.loads))


def _step_line(study: StudySpec, increments: int) -> str:
    nlgeom = "NLGEOM" if study.nonlinear.large_deformation else "NLGEOM=NO"
    return f"*STEP, {nlgeom}, INC={int(increments)}\n"


def _static_increments(study: StudySpec, period: float, initial: float | None = None) -> str:
    """The data line of ``*STATIC``: initial increment, period, smallest and largest increment."""
    opts = study.nonlinear
    first = float(initial) if initial is not None else opts.initial_increment * period
    smallest, largest = opts.min_increment * period, opts.max_increment * period
    if not (0.0 < smallest <= first <= largest * (1.0 + 1e-12) and first <= period * (1.0 + 1e-12)):
        raise InputError(
            f"increments must satisfy 0 < smallest ({smallest:g}) <= initial ({first:g}) <= largest ({largest:g}) "
            f"<= step ({period:g})", code="bad_increments",
        )
    return f"{_fmt(first)}, {_fmt(period)}, {_fmt(smallest)}, {_fmt(largest)}\n"


def controls_cards(controls: NonlinearControls, *, face_to_face_contact: bool = False) -> str:
    """``*CONTROLS`` cards for the entries that differ from the CalculiX defaults."""
    out: list[str] = []
    if controls.max_iterations is not None or controls.max_cutbacks is not None:
        t = dict(TIME_INCREMENTATION_DEFAULTS)
        if controls.max_iterations is not None:
            t["IC"] = int(controls.max_iterations)
            t["IR"] = min(t["IR"], t["IC"])  # CalculiX looks at the limit from iteration IR on only
        if controls.max_cutbacks is not None:
            t["IA"] = int(controls.max_cutbacks)
        c = CUTBACK_DEFAULTS
        out.append(
            "*CONTROLS, PARAMETERS=TIME INCREMENTATION\n"
            f"{t['I0']}, {t['IR']}, {t['IP']}, {t['IC']}, {t['IL']}, {t['IG']}, , {t['IA']}, ,\n"
            f"{_fmt(c['DF'])}, {_fmt(c['DC'])}, {_fmt(c['DB'])}, {_fmt(c['DA'])}, , , {_fmt(c['DD'])},\n"
        )
    if controls.residual_tolerance is not None or controls.correction_tolerance is not None:
        f = FIELD_DEFAULTS
        rn = controls.residual_tolerance if controls.residual_tolerance is not None else f["RN"]
        cn = controls.correction_tolerance if controls.correction_tolerance is not None else f["CN"]
        out.append(
            "*CONTROLS, PARAMETERS=FIELD\n"
            f"{_fmt(rn)}, {_fmt(cn)}, , , {_fmt(f['RP'])}, {_fmt(f['EPS'])}, {_fmt(f['CEPS'])}, {_fmt(f['RL'])}\n"
        )
    if face_to_face_contact and (controls.line_search_min is not None or controls.line_search_max is not None):
        top = controls.line_search_max if controls.line_search_max is not None else LINE_SEARCH_DEFAULTS["MAX"]
        low = controls.line_search_min if controls.line_search_min is not None else LINE_SEARCH_DEFAULTS["MIN"]
        if low > top:
            raise InputError("line_search_min must not exceed line_search_max")
        out.append(f"*CONTROLS, PARAMETERS=LINE SEARCH\n, {_fmt(top)}, {_fmt(low)}, ,\n")
    return "".join(out)


def _joint_temperature(study: StudySpec, mesh: Mesh, deck_name: Mapping[str, str], default: str | None,
                       temperatures: Mapping[str, np.ndarray] | None) -> Cards:
    """All temperature loads of the study on one card; they can only follow one history together."""
    histories = {load.amplitude for load in study.loads if isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS))}
    if len(histories) > 1:  # the builders have raised it already (``_history_refusals``); this is for another caller
        raise _ONE_HISTORY.error()
    name = histories.pop()
    return temperature_field_cards(study, mesh, stored=temperatures, amplitude=deck_name[name] if name else default)


def _boundary_and_loads(study: StudySpec, mesh: Mesh, *, default: str | None = None, total_time: bool = False,
                        temperatures: Mapping[str, np.ndarray] | None = None) -> Cards:
    """Supports and loads through ``fea.ccx.bc``, with the study's amplitude names mapped to deck names.

    ``default`` is the deck amplitude given to every load and prescribed displacement that names none;
    ``total_time`` says the amplitudes run on the total time (events written as several steps).
    """
    deck_name = _amplitude_names(study)
    for item in (*study.supports, *study.loads):
        name = getattr(item, "amplitude", None)
        if name and name not in deck_name:
            raise InputError(f"amplitude '{name}' is not defined in the study", code="unknown_amplitude",
                             hint=f"defined: {', '.join(deck_name) or 'none'}")
    supports = []
    for support in study.supports:
        name = getattr(support, "amplitude", None)
        if name:
            support = support.model_copy(update={"amplitude": deck_name[name]})
        elif default and "amplitude" in type(support).model_fields:
            support = support.model_copy(update={"amplitude": default})
        supports.append(support)
    cards = [support_cards(supports, mesh, amplitudes=True)]
    points = {amplitude.name: amplitude.points for amplitude in study.amplitudes}
    joint = temperatures_as_field(study)
    if joint:
        cards.append(_joint_temperature(study, mesh, deck_name, default, temperatures))
    for index, load in enumerate(study.loads):
        if joint and isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)):
            continue
        name = getattr(load, "amplitude", None)
        amplitude = deck_name[name] if name else default
        if isinstance(load, TemperatureChange) and amplitude:
            # CalculiX scales the temperature itself, not its change (measured on 2.24): the load gets a table
            # of its own, (T_ref + delta * factor) / (T_ref + delta), which fea.ccx.bc derives from the history
            history = points[name] if name else [(0.0, 0.0), (_duration(study), 1.0)]
            own = f"{TEMPERATURE_AMPLITUDE_PREFIX}{index + 1}"
            made = load_cards(load, mesh, reference_temperature=study.reference_temperature, amplitude=own,
                              history=history, total_time=total_time)
            # the stress-free temperature is stated once, however many temperature changes there are
            start = initial_temperature_cards(study.reference_temperature)
            note = _comment(f"{own} = temperature history of load {index + 1}: change {float(load.delta):g} K "
                            f"from {float(study.reference_temperature):g} K")
            cards += [Cards(model=start), Cards(model=note + made.model.removeprefix(start), step=made.step)]
            continue
        cards.append(load_cards(load, mesh, reference_temperature=study.reference_temperature, amplitude=amplitude))
    return Cards(model="".join(dict.fromkeys(c.model for c in cards if c.model)), step="".join(c.step for c in cards))


def _supported_faces(study: StudySpec) -> list[int]:
    """Faces whose reaction total is printed; the total of an edge support is taken from the nodal reactions."""
    return sorted({f for s in study.supports if not isinstance(s, EdgeDisplacement) for f in face_ids(s.faces)})


def output_cards(study: StudySpec, materials: Mapping[int, Material], controls: NonlinearControls, *,
                 parameters: str = "", dynamic: bool = False, contact_step: str = "") -> str:
    """Result requests of a step.

    To the .frd file: displacements and external forces (and velocities in dynamics), stress, strain
    and, with plasticity, equivalent plastic strain; contact output comes with ``contact_step``. To the
    .dat file: the reaction total of every supported face and the strain energy (and kinetic energy) of
    the model. ``parameters`` is appended to every output keyword, e.g. ``", TIME POINTS=TPOUT"``.
    """
    node = ("U", "V", "RF") if dynamic else ("U", "RF")
    element = ("S", "E", "PEEQ") if has_plasticity(study, materials) else ("S", "E")
    energy = ("ELSE", "ELKE") if dynamic else ("ELSE",)
    out = [f"*NODE FILE{parameters}\n{', '.join(node)}\n", f"*EL FILE{parameters}\n{', '.join(element)}\n", contact_step]
    out += [f"*NODE PRINT, NSET={names.face_node_set(f)}, TOTALS=ONLY{parameters}\nRF\n" for f in _supported_faces(study)]
    out.append(f"*EL PRINT, ELSET={names.ALL_ELEMENTS}, TOTALS=ONLY{parameters}\n{', '.join(energy)}\n")
    if controls.ip_output:
        out.append(f"*EL PRINT, ELSET={names.ALL_ELEMENTS}{parameters}\n{', '.join(element)}\n")
    return "".join(out)


def _contact(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], contact: ContactOptions | None,
             parameters: str) -> tuple[str, str, ContactOptions]:
    opts = contact or contact_options(study)
    if not study.contacts:
        return "", "", opts
    model, step = contact_cards(study, mesh, materials, opts, output_parameters=parameters)
    return model, step, opts


def _start(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], opts: ContactOptions, first_time: float | None = None) -> str:
    """Cards that put a part only a contact can hold into touch before the first iteration; empty when every part is held.

    ``first_time`` is the end of the first increment of an event: the loads of that time say which way a loose part goes.
    """
    def factor(load: Any) -> float:
        name = getattr(load, "amplitude", None)
        return amplitude_factor(study, name, first_time) if name else 1.0

    return start_cards(start_motions(study, mesh, materials, factor, opts))


def is_linear_model(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material],
                    contact: ContactOptions | None = None) -> bool:
    """True when nothing in the model is nonlinear: no large deformation, no plasticity, no contact pair.

    CalculiX solves a ``*STATIC`` step of such a model in one linear increment and ignores increments
    and time points (measured on 2.24). A bonded contact written as ``*TIE`` keeps the model linear.
    """
    if study.nonlinear.large_deformation or has_plasticity(study, materials):
        return False
    if not study.contacts:
        return True
    plans = plan_contacts(study, mesh, materials, contact or contact_options(study))
    return not any(plan.method in ("contact_pair", "tied_contact") for plan in plans)


def _assemble(model_parts: list[str], step_parts: list[str]) -> NonlinearDeck:
    step = "".join(step_parts)
    long = [line for line in (*"".join(model_parts).splitlines(), *step.splitlines()) if len(line) > MAX_LINE_CHARS]
    if long:
        raise InputError(f"a deck line is longer than {MAX_LINE_CHARS} characters: {long[0][:60]}...")
    return NonlinearDeck(model_cards="".join(model_parts), step_text=step)


# ------------------------------------------------------------------------------- nonlinear static
def _nonlinear_static(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material],
                      controls: NonlinearControls | None, contact: ContactOptions | None,
                      temperatures: Mapping[str, np.ndarray] | None = None) -> NonlinearDeck:
    _check_materials(mesh, materials)
    ctl = controls or nonlinear_controls(study)
    if _uses_amplitudes(study):
        raise InputError(
            "a nonlinear static study ramps every load over its one step and takes no amplitudes", code="amplitude_in_static",
            hint="use a quasi_static study with 'transient.duration' for a load history",
        )
    raise_first(_event_refusals(study, ctl.direct))
    parameters = f", FREQUENCY={int(ctl.output_frequency)}" if ctl.output_frequency != 1 else ""
    contact_model, contact_step, contact_opts = _contact(study, mesh, materials, contact, parameters)
    bc = _boundary_and_loads(study, mesh, temperatures=temperatures)
    procedure = "*STATIC, DIRECT\n" if ctl.direct else "*STATIC\n"
    step = [
        _step_line(study, study.nonlinear.max_increments), procedure, _static_increments(study, 1.0),
        controls_cards(ctl, face_to_face_contact=bool(contact_step) and contact_opts.type == "surface_to_surface"),
        bc.step, output_cards(study, materials, ctl, parameters=parameters, contact_step=contact_step), "*END STEP\n",
    ]
    return _assemble([bc.model, contact_model, _start(study, mesh, materials, contact_opts)], step)


def nonlinear_static_step(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                          controls: NonlinearControls | None = None, contact: ContactOptions | None = None) -> str:
    """The ``*STATIC`` step of a nonlinear static study: loads ramped over a step of period 1."""
    return _nonlinear_static(study, mesh, materials, controls, contact).step_text


# ----------------------------------------------------------------------------------- quasi-static
def _quasi_static(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material],
                  controls: NonlinearControls | None, contact: ContactOptions | None,
                  temperatures: Mapping[str, np.ndarray] | None = None) -> NonlinearDeck:
    _check_materials(mesh, materials)
    if study.transient is None:
        raise InputError("a quasi-static study needs 'transient' time options", code="no_transient")
    ctl = controls or nonlinear_controls(study)
    raise_first(_event_refusals(study, ctl.direct))
    duration = _duration(study)
    times = output_times(study, ctl)
    if is_linear_model(study, mesh, materials, contact):
        return _linear_event(study, mesh, materials, ctl, contact, times, temperatures)
    parameters = f", TIME POINTS={TIME_POINTS_NAME}"
    contact_model, contact_step, contact_opts = _contact(study, mesh, materials, contact, parameters)
    bc = _boundary_and_loads(study, mesh, temperatures=temperatures)
    increments = max(study.nonlinear.max_increments, increments_always_allowed(study, ctl))
    step = [
        _step_line(study, increments), "*STATIC\n",
        _static_increments(study, duration, study.transient.initial_increment),
        controls_cards(ctl, face_to_face_contact=bool(contact_step) and contact_opts.type == "surface_to_surface"),
        bc.step, output_cards(study, materials, ctl, parameters=parameters, contact_step=contact_step), "*END STEP\n",
    ]
    first = study.transient.initial_increment or study.nonlinear.initial_increment * duration
    start = _start(study, mesh, materials, contact_opts, min(float(first), times[0]))
    return _assemble([amplitude_cards(study), time_point_cards(times), bc.model, contact_model, start], step)


def _linear_event(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], ctl: NonlinearControls,
                  contact: ContactOptions | None, times: list[float],
                  temperatures: Mapping[str, np.ndarray] | None = None) -> NonlinearDeck:
    """A quasi-static event of a linear model: one linear ``*STATIC`` step per output time.

    Amplitudes run on the total time; a load without one gets a ramp over the whole event. Supports and
    loads are stated in the first step and stay in force; every step writes results at its end.
    """
    duration = _duration(study)
    ramp = f"*AMPLITUDE, NAME={RAMP_NAME}, TIME=TOTAL TIME\n0., 0., {_fmt(duration)}, 1.\n"
    contact_model, _, _ = _contact(study, mesh, materials, contact, "")
    bc = _boundary_and_loads(study, mesh, default=RAMP_NAME, total_time=True, temperatures=temperatures)
    output = output_cards(study, materials, ctl)
    step: list[str] = []
    start = 0.0
    for index, end in enumerate(times):
        period = _fmt(float(f"{end - start:.12g}"))
        step += ["*STEP, NLGEOM=NO\n", "*STATIC\n", f"{period}, {period}\n", bc.step if index == 0 else "", output,
                 "*END STEP\n"]
        start = end
    return _assemble([amplitude_cards(study, total_time=True), ramp, bc.model, contact_model], step)


def quasi_static_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                       controls: NonlinearControls | None = None, contact: ContactOptions | None = None) -> str:
    """The implicit ``*STATIC`` step(s) of a quasi-static event over ``transient.duration``.

    One step for a model with something nonlinear in it, one linear step per output time otherwise.
    """
    return _quasi_static(study, mesh, materials, controls, contact).step_text


# ---------------------------------------------------------------------------------------- dynamic
def wave_speed(material: Material) -> float:
    """Speed of longitudinal (dilatational) waves in m/s: ``sqrt(E (1 - nu) / ((1 + nu)(1 - 2 nu) rho))``."""
    nu = material.poisson_ratio
    return math.sqrt(material.youngs_modulus * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * material.density))


def element_transit_time(mesh: Mesh, materials: Mapping[int, Material]) -> float:
    """Shortest time a longitudinal wave needs to cross an element: smallest altitude over wave speed, in s."""
    x = mesh.nodes[mesh.tets[:, :4]]
    volume = np.abs(mesh.corner_volumes())
    faces = x[:, TET_FACES[:, :3]]  # (n, 4, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(faces[:, :, 1] - faces[:, :, 0], faces[:, :, 2] - faces[:, :, 0]), axis=2)
    altitude = 3.0 * volume / area.max(axis=1)
    speed = np.zeros(mesh.n_tets)
    for body in (int(b) for b in mesh.body_ids()):
        speed[mesh.tet_body == body] = wave_speed(materials[body])
    return float((altitude / speed).min())


def explicit_increment_estimate(mesh: Mesh, materials: Mapping[int, Material]) -> float:
    """Estimate of the increment CalculiX's explicit solver will choose on this mesh, in s."""
    return EXPLICIT_STEP_FACTOR * element_transit_time(mesh, materials)


def explicit_increment_planned(mesh: Mesh, materials: Mapping[int, Material], controls: NonlinearControls) -> float:
    """The increment the increment limit and the output frequency of an explicit deck are sized with, in s.

    The estimate, or ``ccx_explicit_min_increment`` where that is larger: mass is then added until the elements allow it.
    """
    return max(explicit_increment_estimate(mesh, materials), controls.explicit_min_increment or 0.0)


#: What ``*DYNAMIC, EXPLICIT`` in CalculiX 2.24 does and does not do, as found in the manual and by test, by name.
EXPLICIT_NOTES = {
    "increment": "The increment is chosen by CalculiX from the wave speed and the element size; the initial increment is ignored.",
    "lumped_mass": "The mass matrix is lumped; no equation system is solved; each increment is one iteration.",
    "elements": "The manual advises linear elements (C3D4, C3D8, C3D6) for explicit runs; this platform meshes C3D10, "
                "which runs and conserves energy on the wave test but with an increment about 6 times smaller than "
                "the element transit time.",
    "damping": "Only mass-proportional Rayleigh damping (beta = 0) is allowed without massless contact.",
    "mass_scaling": "Selective mass scaling is switched on by a smallest increment (third entry of *DYNAMIC); it changes "
                    "the low frequencies if too many elements are scaled.",
    "contact": "Penalty contact in explicit runs should be node-to-face per the manual; node-to-face is inaccurate "
               "on quadratic elements. Mortar contact is static only.",
    "cost": "It is single-purpose and slow: about 40 microseconds per element and increment on this machine.",
}
#: The notes that qualify the result of an explicit run and that nothing else on its card says. The others say how the
#: scheme works (the card has that from the solver and time step rows), name a refusal, or speak of the run time.
_EXPLICIT_RESULT_NOTES = ("elements",)
_EXPLICIT_CONTACT_NOTES = ("contact",)


def explicit_notes(study: StudySpec | None = None) -> tuple[str, ...]:
    """What ``*DYNAMIC, EXPLICIT`` in CalculiX 2.24 does and does not do, as found in the manual and by test.

    Without a study: every note. With the study of an explicit run: the caveats on its result, for the list of what the
    run assumed (``fea.ccx.assumptions``): the advice on elements, and the one on contact when the study has contacts.
    """
    if study is None:
        return tuple(EXPLICIT_NOTES.values())
    chosen = _EXPLICIT_RESULT_NOTES + (_EXPLICIT_CONTACT_NOTES if study.contacts else ())
    return tuple(EXPLICIT_NOTES[name] for name in chosen)


def dynamic_increments(study: StudySpec, controls: NonlinearControls | None = None) -> tuple[float, float, float]:
    """The first, largest and smallest increment of an implicit dynamic step, in s.

    The first is ``transient.initial_increment``, or without it a hundredth of the duration, but never more than
    ``ccx_dynamic_max_increment``. A first increment and a smaller limit that are both given contradict each other and
    are refused. Without a limit the increment never grows beyond the first one.
    """
    ctl = controls or nonlinear_controls(study)
    duration = _duration(study)
    given, limit = study.transient.initial_increment, ctl.dynamic_max_increment
    if given is not None and limit is not None and limit < float(given) * (1.0 - TIME_MERGE_REL):
        raise InputError(
            f"the first increment ({given:g} s, transient.initial_increment) is above the largest one allowed "
            f"({limit:g} s, solver.extra['ccx_dynamic_max_increment'])", code="bad_increments",
            hint=f"set transient.initial_increment to {limit:g} s or less, or raise ccx_dynamic_max_increment")
    first = float(given) if given is not None else duration / DEFAULT_DYNAMIC_INCREMENTS
    if given is None and limit is not None:
        first = min(first, float(limit))
    if not 0.0 < first <= duration:
        raise InputError(f"the initial increment must lie in (0, duration], got {first:g}", code="bad_increments")
    largest = first if limit is None else max(float(limit), first)
    return first, largest, min(study.nonlinear.min_increment * duration, first)


def increments_always_allowed(study: StudySpec, controls: NonlinearControls | None = None) -> int:
    """How many increments a quasi-static or implicit dynamic step may always take, whatever ``nonlinear.max_increments``
    says: a smaller limit would end the event before its last output time."""
    ctl = controls or nonlinear_controls(study)
    needed = 2 * len(output_times(study, ctl))
    if study.type == StudyType.DYNAMIC:
        needed += DYNAMIC_INC_SAFETY * math.ceil(_duration(study) / dynamic_increments(study, ctl)[0])
    return needed


def _dynamic(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material],
             controls: NonlinearControls | None, contact: ContactOptions | None,
             temperatures: Mapping[str, np.ndarray] | None = None) -> NonlinearDeck:
    _check_materials(mesh, materials)
    if study.transient is None:
        raise InputError("a dynamic study needs 'transient' time options", code="no_transient")
    ctl = controls or nonlinear_controls(study)
    duration = _duration(study)
    explicit = study.transient.scheme == "explicit"
    damping = damping_cards(study)
    raise_first(_event_refusals(study, ctl.direct))
    amplitudes = amplitude_cards(study)
    bc = _boundary_and_loads(study, mesh, temperatures=temperatures)
    times = output_times(study, ctl)

    if explicit:
        estimate = explicit_increment_planned(mesh, materials, ctl)
        every = ctl.explicit_output_every
        if every is None:
            interval = study.transient.output_interval or duration / ctl.output_frames
            every = max(1, round(interval / estimate))
        parameters = f", FREQUENCY={int(every)}"
        safety = EXPLICIT_CONTACT_INC_SAFETY if study.contacts else DYNAMIC_INC_SAFETY
        increments = max(study.nonlinear.max_increments, safety * math.ceil(duration / estimate))
        first = study.transient.initial_increment or estimate
        data = [_fmt(first), _fmt(duration)]
        if ctl.explicit_min_increment is not None:
            data.append(_fmt(ctl.explicit_min_increment))
        procedure = "*DYNAMIC, EXPLICIT\n" + ", ".join(data) + "\n"
        time_points = ""
    else:
        first, largest, smallest = dynamic_increments(study, ctl)
        increments = max(study.nonlinear.max_increments, increments_always_allowed(study, ctl))
        if ctl.direct:
            parameters = f", FREQUENCY={max(1, round((study.transient.output_interval or duration / ctl.output_frames) / first))}"
            procedure = f"*DYNAMIC, DIRECT, ALPHA={_fmt(ctl.hht_alpha)}\n{_fmt(first)}, {_fmt(duration)}\n"
            time_points = ""
        else:
            parameters = f", TIME POINTS={TIME_POINTS_NAME}"
            procedure = (f"*DYNAMIC, ALPHA={_fmt(ctl.hht_alpha)}\n"
                         f"{_fmt(first)}, {_fmt(duration)}, {_fmt(smallest)}, {_fmt(largest)}\n")
            time_points = time_point_cards(times)
        log.info("implicit dynamics: increment %.3e s is %.2f element transit times", first,
                 first / element_transit_time(mesh, materials))

    contact_model, contact_step, contact_opts = _contact(study, mesh, materials, contact, parameters)
    if explicit and contact_step and contact_opts.type != "node_to_surface":
        log.warning("explicit dynamics with %s contact: the CalculiX manual advises node-to-face contact", contact_opts.type)
    step = [
        _step_line(study, increments), procedure,
        "" if explicit else controls_cards(ctl, face_to_face_contact=bool(contact_step) and contact_opts.type == "surface_to_surface"),
        bc.step,
        output_cards(study, materials, ctl, parameters=parameters, dynamic=True, contact_step=contact_step), "*END STEP\n",
    ]
    start = initial_velocity_cards(study, mesh, materials)
    return _assemble([amplitudes, time_points, damping, start.model, bc.model, contact_model], step)


def dynamic_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                  controls: NonlinearControls | None = None, contact: ContactOptions | None = None) -> str:
    """The ``*DYNAMIC`` step of a dynamic event: implicit, or ``EXPLICIT`` for ``transient.scheme="explicit"``."""
    return _dynamic(study, mesh, materials, controls, contact).step_text


# ----------------------------------------------------------------------------------------- dispatch
_BUILDERS = {
    StudyType.NONLINEAR_STATIC: _nonlinear_static,
    StudyType.QUASI_STATIC: _quasi_static,
    StudyType.DYNAMIC: _dynamic,
}


def build_steps(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                controls: NonlinearControls | None = None, contact: ContactOptions | None = None,
                temperatures: Mapping[str, np.ndarray] | None = None) -> NonlinearDeck:
    """Model-level cards and step text of a nonlinear, quasi-static or dynamic study.

    ``temperatures`` holds the nodal temperatures (K) of the stored results its loads name, by result id.

    Raises ``NotSupportedError`` for every other study type (those are written by ``fea.ccx.steps_linear``).
    """
    builder = _BUILDERS.get(study.type)
    if builder is None:
        raise NotSupportedError(
            f"study type '{study.type.value}' is not a nonlinear, quasi-static or dynamic study", code=WRONG_WRITER,
            hint="linear study types are written by fea.ccx.steps_linear.build_steps",
        )
    asked = refused_inputs(study)
    if asked:
        raise NotSupportedError(f"CalculiX cannot run this study as asked: {'; '.join(asked)}", code="ccx_input_not_supported",
                                hint=INPUT_HINT)
    return builder(study, mesh, materials, controls, contact, temperatures)


def planned_outputs(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], *,
                    controls: NonlinearControls | None = None, contact: ContactOptions | None = None) -> int:
    """Number of results the deck of ``build_steps`` asks CalculiX to write, for size limits on printed output.

    Exact where the deck names the output times: a quasi-static event and implicit dynamics with automatic
    increments write at the time points and nowhere else, and a linear model is solved once per output time
    (once in all for a nonlinear static study). An estimate where CalculiX picks the increments: a nonlinear
    static step is counted at its initial increment (CalculiX grows it after easy increments and cuts it
    after hard ones), explicit dynamics at ``explicit_increment_planned``.
    """
    if study.type not in NONLINEAR_TYPES:
        raise NotSupportedError(
            f"study type '{study.type.value}' is not a nonlinear, quasi-static or dynamic study", code=WRONG_WRITER,
            hint="linear study types are written by fea.ccx.steps_linear.build_steps",
        )
    ctl = controls or nonlinear_controls(study)
    if study.type == StudyType.NONLINEAR_STATIC:
        if is_linear_model(study, mesh, materials, contact):
            return 1
        increments = math.ceil(1.0 / float(study.nonlinear.initial_increment) * (1.0 - TIME_MERGE_REL))
        return max(1, math.ceil(increments / int(ctl.output_frequency)))
    if study.transient is None:
        raise InputError(f"a {study.type.value} study needs 'transient' time options", code="no_transient")
    duration = _duration(study)
    if study.type == StudyType.QUASI_STATIC:
        return len(output_times(study, ctl))
    interval = study.transient.output_interval or duration / ctl.output_frames
    if study.transient.scheme == "explicit":
        estimate = explicit_increment_planned(mesh, materials, ctl)
        every = ctl.explicit_output_every or max(1, round(interval / estimate))
        return max(1, math.ceil(duration / estimate / every))
    if ctl.direct:
        first = dynamic_increments(study, ctl)[0]
        return max(1, math.ceil(duration / first / max(1, round(interval / first))))
    return len(output_times(study, ctl))


def describe(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> dict[str, Any]:
    """Plain facts about what will be written, for the confidence card: procedure, time control, estimates."""
    info: dict[str, Any] = {
        "type": study.type.value,
        "large_deformation": bool(study.nonlinear.large_deformation),
        "plasticity": has_plasticity(study, materials),
        "contacts": len(study.contacts),
    }
    if study.type == StudyType.DYNAMIC and study.transient is not None:
        transit = element_transit_time(mesh, materials)
        info.update(scheme=study.transient.scheme, element_transit_time=transit,
                    explicit_increment_estimate=EXPLICIT_STEP_FACTOR * transit,
                    explicit_increment_planned=explicit_increment_planned(mesh, materials, nonlinear_controls(study)))
    return info
