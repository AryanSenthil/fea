"""The keys the CalculiX path reads from ``study.solver.extra``: name, default, meaning; and what it does not read.

This table is where the defaults can be looked up; ``fea.ccx.steps_nonlinear.NonlinearControls`` and
``fea.ccx.contact.ContactOptions`` hold the same values (a test keeps them equal). The module imports nothing but the
study model, so reading it costs nothing. A key that starts with ``ccx_`` and is not here is refused.
"""

from __future__ import annotations

import math
from typing import Any

from fea.core.errors import FeaError, InputError
from fea.core.study import StudySpec, StudyType

PREFIX = "ccx_"

#: key -> (default, what it does). ``None``: the text says what happens when it is not given.
EXTRA_OPTIONS: dict[str, tuple[Any, str]] = {
    # output and files
    "ccx_frd_binary": (None, "Write the .frd results in binary. Not given: from 100,000 nodes on."),
    "ccx_node_print": (None, "Also print displacements or temperatures with more digits. Not given: up to 300,000 nodes times results."),
    "ccx_ip_stress": (None, "Print stress at the integration points. Not given: up to 250,000 elements times results."),
    "ccx_ip_output": (False, "Nonlinear and event studies: also print strain and plastic strain at the integration points."),
    "ccx_frequency_storage": (False, "Modal: keep the file of modes for a later step."),
    # the run itself
    "ccx_time_limit": (None, "Seconds the CalculiX run may take; it is stopped at the limit and the study fails with ccx_timeout. Not given: no limit."),
    # accuracy and increments
    "ccx_buckle_accuracy": (None, "Buckling: relative accuracy of the factors (older name of buckling.accuracy, and wins over it)."),
    "ccx_direct": (False, "Fixed increments: none is cut or grown. nonlinear_static and implicit dynamic studies; a quasi_static study "
                          "is refused with it, because its output times need increments that can be cut."),
    "ccx_output_frequency": (1, "nonlinear_static: keep a result for every n-th increment; the last one is always kept."),
    "ccx_output_frames": (20, "Events: evenly spaced results when transient.output_interval is not given."),
    "ccx_residual_tolerance": (None, "Largest residual force over the average force (older name of nonlinear.residual_tolerance). Not given: 0.005."),
    "ccx_correction_tolerance": (None, "Largest correction over the largest change of the solution (older name of nonlinear.correction_tolerance). Not given: 0.01."),
    "ccx_max_iterations": (None, "Iterations allowed per increment (older name of nonlinear.max_iterations). Not given: 16."),
    "ccx_max_cutbacks": (None, "Times one increment may be cut before the run stops. Not given: 5."),
    "ccx_line_search_min": (None, "Surface-to-surface contact: smallest line search factor. Not given: 0.25."),
    "ccx_line_search_max": (None, "Surface-to-surface contact: largest line search factor. Not given: 1.01."),
    # dynamics
    "ccx_hht_alpha": (-0.05, "Implicit dynamics: numerical damping of the time integration, between -1/3 (most) and 0 (none)."),
    "ccx_dynamic_max_increment": (None, "Implicit dynamics: largest increment in s, the first one included. Not given: the first increment, so it never grows."),
    "ccx_explicit_min_increment": (None, "Explicit dynamics: smallest increment in s; mass is added to elements that need a smaller one. Not given: no mass is added."),
    "ccx_explicit_output_every": (None, "Explicit dynamics: keep a result every n-th increment. Not given: from the output interval."),
    # contact
    "ccx_contact_type": ("surface_to_surface", "How contact pairs are treated: surface_to_surface or node_to_surface. mortar is refused unless "
                                               "ccx_contact_allow_mortar is set."),
    "ccx_contact_allow_mortar": (False, "Let ccx_contact_type 'mortar' through (static steps only), to try it on a newer CalculiX build. "
                                        "It crashed both CalculiX 2.24 builds tested here, so it is refused without this."),
    "ccx_contact_bonded_method": ("tie", "Bonded contact as a constraint (tie) or as a stiff contact that never opens (tied_contact)."),
    "ccx_contact_normal_stiffness": (None, "Contact stiffness in Pa/m. Not given: ccx_contact_stiffness_factor times E of the softer side over ccx_contact_reference_length."),
    "ccx_contact_stiffness_factor": (50.0, "Contact stiffness as a multiple of E over the reference length."),
    "ccx_contact_reference_length": (1.0e-3, "The length the stiffness factor refers to, in m; None takes the element edge length."),
    "ccx_contact_stick_slope": (None, "Stiffness of a sticking contact in Pa/m. Not given: ccx_contact_stick_slope_ratio times the contact stiffness."),
    "ccx_contact_stick_slope_ratio": (0.01, "Stiffness of a sticking contact as a share of the contact stiffness."),
    "ccx_contact_tie_position_tolerance": (None, "Nodes farther than this from the other side are not tied, in m. Not given: nl_tie_position_tolerance, "
                                                 "else 2.5 % of the element edge length of the dependent side."),
    "ccx_contact_adjust": (None, "Nodes closer than this to the other side are moved onto it before the run, in m. Not given: none is moved."),
    "ccx_contact_dependent": (None, "Side a or b whose nodes are held to the other side. Not given: the finer mesh, then the smaller face."),
    "ccx_contact_delcon": (None, "Contact control of CalculiX: change in the number of contact elements that still counts as settled, as a share. Not given: 0.001."),
    "ccx_contact_alea": (None, "Contact control of CalculiX: share of the contact elements it drops at random when an increment stalls. Not given: 0.1."),
    "ccx_contact_kscalemax": (None, "Contact control of CalculiX: most it may divide the contact stiffness by when an increment does not converge. Not given: 100."),
    "ccx_contact_max_iterations": (None, "Contact control of CalculiX: iterations of surface-to-surface contact. Not given: 60."),
    "ccx_contact_output": (True, "Write contact distances, contact stresses and the force totals of each pair."),
}

#: Keys that are read after the solve, whichever solver ran it.
SHARED_KEYS = frozenset({"error_estimate"})

_S = StudyType
_EVENTS = frozenset({_S.QUASI_STATIC, _S.DYNAMIC})
_NONLINEAR = _EVENTS | {_S.NONLINEAR_STATIC}
_ITERATIONS = ("ccx_residual_tolerance", "ccx_correction_tolerance", "ccx_max_iterations", "ccx_max_cutbacks")
_LINE_SEARCH = ("ccx_line_search_min", "ccx_line_search_max")
#: Contact keys that act on constraints (``*TIE``) only, on friction only, and on every contact; the others need a contact pair.
_TIE_KEYS = ("ccx_contact_tie_position_tolerance",)
_STICK_KEYS = ("ccx_contact_stick_slope", "ccx_contact_stick_slope_ratio")
_EVERY_CONTACT_KEYS = ("ccx_contact_dependent",)
#: The key of the in-house tie that this path reads too, when its own is not given (``fea.ccx.contact.tie_tolerance``).
_INHOUSE_TOLERANCE = "nl_tie_position_tolerance"
#: Study types a key acts in; a key that is not here acts in every type (or is tied to the contacts).
_TYPES: dict[str, frozenset[StudyType]] = {
    "ccx_frequency_storage": frozenset({_S.MODAL}), "ccx_buckle_accuracy": frozenset({_S.BUCKLING}),
    # quasi_static too: the step writer refuses it there (fea.ccx.steps_nonlinear), which is not "no effect"
    "ccx_direct": _NONLINEAR, "ccx_ip_output": _NONLINEAR,
    "ccx_ip_stress": frozenset(StudyType) - {_S.THERMAL, _S.MODAL},
    "ccx_output_frequency": frozenset({_S.NONLINEAR_STATIC}), "ccx_output_frames": _EVENTS,
    **{key: _NONLINEAR for key in (*_ITERATIONS, *_LINE_SEARCH)},
    **{key: frozenset({_S.DYNAMIC}) for key in EXTRA_OPTIONS if key.startswith(("ccx_hht", "ccx_dynamic", "ccx_explicit"))},
}
#: The increment controls of ``study.nonlinear``, unused by a model that is solved in one linear increment.
_INCREMENT_FIELDS = ("initial_increment", "min_increment", "max_increment", "max_increments", "residual_tolerance",
                     "correction_tolerance", "max_iterations")


def unknown_keys(study: StudySpec) -> list[str]:
    """Keys that start with ``ccx_`` and that nothing here reads."""
    return sorted(k for k in study.solver.extra if k.startswith(PREFIX) and k not in EXTRA_OPTIONS)


#: The key of the time limit of a run, in seconds.
TIME_LIMIT_KEY = "ccx_time_limit"


def time_limit(study: StudySpec) -> float | None:
    """Seconds the CalculiX run of this study may take (``solver.extra["ccx_time_limit"]``), or None for no limit."""
    raw = study.solver.extra.get(TIME_LIMIT_KEY)
    if raw is None:
        return None
    value = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else math.nan
    if not (math.isfinite(value) and value > 0.0):
        raise InputError(f"solver.extra['{TIME_LIMIT_KEY}'] must be a positive number of seconds, got {raw!r}", code="bad_time_limit",
                         hint=f"give the seconds the CalculiX run may take, e.g. 3600, or leave {TIME_LIMIT_KEY} out for no limit")
    return value


#: Limits on the size of an increment that fixed increments (``ccx_direct``) leave nothing to do.
_FIXED_BY_DIRECT = ("min_increment", "max_increment")


def _changed(obj: Any, name: str) -> bool:
    return getattr(obj, name) != type(obj).model_fields[name].get_default(call_default_factory=True)


def _why_not(key: str, study: StudySpec, linear_model: bool) -> str | None:
    """Why a ``ccx_`` key of the table has no effect in this study, or None when it acts."""
    kind = StudyType(study.type)
    types = _TYPES.get(key)
    if types is not None and kind not in types:
        return f"it has no effect in a {kind.value} study"
    explicit = kind == _S.DYNAMIC and study.transient is not None and study.transient.scheme == "explicit"
    if kind == _S.DYNAMIC and explicit != key.startswith("ccx_explicit") and (
            key.startswith(("ccx_explicit", "ccx_hht", "ccx_dynamic")) or key in ("ccx_direct", *_ITERATIONS, *_LINE_SEARCH)):
        return f"it has no effect with transient.scheme '{study.transient.scheme if study.transient else 'implicit'}'"
    if key == "ccx_output_frames" and study.transient is not None and study.transient.output_interval is not None:
        return "transient.output_interval sets the output times"
    if key == "ccx_output_frames" and explicit and study.solver.extra.get("ccx_explicit_output_every") is not None:
        return "ccx_explicit_output_every sets the output times"
    if key == "ccx_dynamic_max_increment" and study.solver.extra.get("ccx_direct"):
        from fea.ccx.steps_nonlinear import dynamic_increments

        try:
            first, largest, _ = dynamic_increments(study)
        except FeaError:  # a study that CalculiX refuses: the run says why
            return None
        return f"ccx_direct keeps every increment at the first one, {first:g} s" if largest > first else None
    if linear_model and kind != _S.DYNAMIC and key in ("ccx_direct", "ccx_output_frequency", *_ITERATIONS, *_LINE_SEARCH):
        return "nothing in the model is nonlinear, so it is solved without iterations"
    if key.startswith("ccx_contact_") or key in _LINE_SEARCH:
        return _why_not_contact(key, study)
    return None


def _why_not_contact(key: str, study: StudySpec) -> str | None:
    kinds, extra = {c.kind for c in study.contacts}, study.solver.extra
    if not kinds:
        return "the study has no contact"
    bonded, tied = "bonded" in kinds, extra.get("ccx_contact_bonded_method", "tie") == "tied_contact"
    if key == "ccx_contact_bonded_method" and not bonded:
        return "the study has no bonded contact"
    if key in _TIE_KEYS and (tied or not bonded):
        return "no contact is written as a tie"
    if key in _STICK_KEYS and "frictional" not in kinds and not (bonded and tied):
        return "no contact has friction"
    pairs = bool(kinds - {"bonded"}) or (bonded and tied)
    if not pairs and key not in ("ccx_contact_bonded_method", *_TIE_KEYS, *_EVERY_CONTACT_KEYS):
        return "every contact is bonded and written as a tie, which has no contact stiffness"
    if key in ("ccx_contact_stiffness_factor", "ccx_contact_reference_length") and extra.get("ccx_contact_normal_stiffness") is not None:
        return "ccx_contact_normal_stiffness gives the stiffness itself"
    if key == "ccx_contact_stick_slope_ratio" and extra.get("ccx_contact_stick_slope") is not None:
        return "ccx_contact_stick_slope gives the stiffness itself"
    if key in _LINE_SEARCH and extra.get("ccx_contact_type", "surface_to_surface") != "surface_to_surface":
        return "it is for surface_to_surface contact"
    if key == "ccx_contact_allow_mortar" and extra.get("ccx_contact_type", "surface_to_surface") != "mortar":
        return "ccx_contact_type is not 'mortar'"
    return None


def _tolerance_is_read(study: StudySpec) -> bool:
    """Whether the position tolerance of the in-house tie is the one on the ``*TIE`` cards of this study."""
    return (StudyType(study.type) in _NONLINEAR and study.solver.extra.get(_TIE_KEYS[0]) is None
            and _why_not_contact(_TIE_KEYS[0], study) is None)


def _why_no_increment_limit(study: StudySpec, explicit: bool) -> str | None:
    """Why a given ``nonlinear.max_increments`` does not limit an event, or None when it does."""
    from fea.ccx.steps_nonlinear import increments_always_allowed

    given = study.nonlinear.max_increments
    if explicit:
        lower = given < type(study.nonlinear).model_fields["max_increments"].default
        return "an explicit run may always take the increments its duration needs" if lower else None
    try:
        allowed = increments_always_allowed(study)
    except FeaError:
        return None
    return f"this event may always take {allowed} increments, which its duration and output times can need" if given < allowed else None


def unused_settings(study: StudySpec, *, linear_model: bool = False, solver: str | None = None,
                    event_limits: bool = False) -> dict[str, str]:
    """The settings the study gives (away from their defaults) that CalculiX does not use in this run: path -> why.

    ``linear_model``: nothing in the model is nonlinear (``steps_nonlinear.is_linear_model``), so CalculiX solves a
    nonlinear static or quasi-static study without increments and iterations. ``solver``: its equation solver, to name.
    ``event_limits``: also name a ``nonlinear.max_increments`` that is below what an event may take anyway.
    """
    s, kind = study.solver, StudyType(study.type)
    out: dict[str, str] = {}
    if s.device == "gpu":
        out["solver.device = 'gpu'"] = "CalculiX runs on the CPU"
    if s.precision == "emulated":
        out["solver.precision = 'emulated'"] = "it is an arithmetic of the in-house GPU solver; CalculiX computes in FP64"
    if s.linear_solver is not None:
        out[f"solver.linear_solver = '{s.linear_solver}'"] = f"CalculiX uses its own equation solver{f' ({solver})' if solver else ''}"
    if _changed(s, "tolerance"):
        out[f"solver.tolerance = {s.tolerance:g}"] = "CalculiX solves its equations directly and takes no such tolerance"
    if s.integration == "full":
        out["solver.integration = 'full'"] = "CalculiX has its own integration rule, 4 points per element"
    for key, value in s.extra.items():
        why = None if key in SHARED_KEYS or (key == _INHOUSE_TOLERANCE and _tolerance_is_read(study)) else "it is an option of another solver"
        if key.startswith(PREFIX):
            why = _why_not(key, study, linear_model) if key in EXTRA_OPTIONS and value != EXTRA_OPTIONS[key][0] else None
        if why:
            out[f"solver.extra['{key}'] = {value!r}"] = why
    if linear_model and kind in (_S.NONLINEAR_STATIC, _S.QUASI_STATIC):
        for name in _INCREMENT_FIELDS:
            if _changed(study.nonlinear, name):
                out[f"nonlinear.{name} = {getattr(study.nonlinear, name):g}"] = (
                    "nothing in the model is nonlinear, so it is solved without increments and iterations")
        if kind == _S.QUASI_STATIC and study.transient is not None and study.transient.initial_increment is not None:
            out[f"transient.initial_increment = {study.transient.initial_increment:g} s"] = (
                "nothing in the model is nonlinear, so each output time is solved directly")
    if kind == _S.NONLINEAR_STATIC and not linear_model and s.extra.get("ccx_direct"):
        for name in _FIXED_BY_DIRECT:
            if _changed(study.nonlinear, name):
                out[f"nonlinear.{name} = {getattr(study.nonlinear, name):g}"] = "solver.extra['ccx_direct'] keeps every increment at the first one"
    if kind == _S.DYNAMIC:
        explicit = study.transient is not None and study.transient.scheme == "explicit"
        for name in ("initial_increment", "max_increment", *(("min_increment",) if explicit else ())):
            if _changed(study.nonlinear, name):
                out[f"nonlinear.{name} = {getattr(study.nonlinear, name):g}"] = (
                    "CalculiX picks the increments of an explicit run itself" if explicit else
                    "a dynamic study takes its increments from transient.initial_increment and solver.extra['ccx_dynamic_max_increment']")
        if explicit and study.transient.initial_increment is not None:
            out[f"transient.initial_increment = {study.transient.initial_increment:g} s"] = "CalculiX picks the increments of an explicit run itself"
    if event_limits and study.transient is not None and _changed(study.nonlinear, "max_increments") and (
            kind == _S.DYNAMIC or (kind == _S.QUASI_STATIC and not linear_model)):
        why = _why_no_increment_limit(study, study.transient.scheme == "explicit")
        if why:
            out[f"nonlinear.max_increments = {study.nonlinear.max_increments}"] = why
    return out
