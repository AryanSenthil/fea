"""What a CalculiX run takes as true: the statements that differ from those of the project's own solvers.

``fea.studies.assumptions.collect_assumptions`` asks here when the solver is CalculiX: ``statements`` names the rows of
its shared tables that are true of the in-house solvers only, and gives CalculiX's own in their place. Everything is
read from the study and, after a run, from the ``Provenance`` that ``fea.ccx.solve`` wrote, so the text says what ran.
"""

from __future__ import annotations

from typing import Any

from fea.ccx.extras import unused_settings
from fea.core.errors import FeaError, InputError
from fea.core.results import Assumption, Provenance
from fea.core.study import Radiation, StudySpec, StudyType
from fea.studies.describe import format_quantity

_S = StudyType
_EVENTS = frozenset({_S.QUASI_STATIC, _S.DYNAMIC})
_NONLINEAR = _EVENTS | {_S.NONLINEAR_STATIC}
_THERMAL = frozenset({_S.THERMAL, _S.THERMAL_STRESS})

#: Rows of the shared tables (``ENGINE_ASSUMPTIONS`` and ``DEFAULT_ASSUMPTIONS``) that speak of the in-house solvers.
REPLACED = frozenset({
    "solver_precision", "solver_precision_eigen", "solver_precision_nonlinear", "solver_precision_event", "solver_tolerance",
    "integration", "linear_solver", "residual_tolerance", "correction_tolerance", "nodal_stress", "numerical_damping",
    "time_first_increment", "time_output", "buckling_one_way", "buckling_both_ways",
})
#: Rows about increments and iterations, left out when nothing in the model is nonlinear.
_INCREMENT_ROWS = frozenset({"newton_increments", "initial_increment", "min_increment", "max_increment", "max_increments"})


#: Rows that speak of increments being cut back or limited in size: not true of fixed increments (``ccx_direct``).
_CUT_BACK_ROWS = frozenset({"newton_increments", "min_increment", "max_increment"})


def _time(value: float) -> str:
    return format_quantity(value, "time")


def _percent(value: float) -> str:
    return f"{100.0 * value:g} %"


def statements(study: StudySpec, provenance: Provenance | None = None, *,
               linear_model: bool | None = None) -> tuple[frozenset[str], list[Assumption]]:
    """``(keys of shared rows to leave out, CalculiX's own rows)`` for one study.

    ``provenance``: the record of the run, None before one. ``linear_model``: nothing in the model is nonlinear; read
    from the provenance when it is not given, and taken as False when neither says.
    """
    kind = StudyType(study.type)
    facts: dict[str, Any] = dict(provenance.model_extra or {}) if provenance is not None else {}
    linear = bool(facts.get("linear_model") if linear_model is None else linear_model)
    explicit = kind == _S.DYNAMIC and study.transient is not None and study.transient.scheme == "explicit"
    out: list[Assumption] = []

    def add(topic: str, text: str, source: str = "engine") -> None:
        out.append(Assumption(text=text, source=source, topic=topic))

    leave = set(REPLACED)
    add("solver", _solver_text(study, provenance, facts, explicit))
    add("solver", "Elements are integrated by CalculiX's own rule: 4 points in each element, 3 on each loaded triangle, and curved "
                  "elements only approximately. solver.integration is a setting of the in-house solvers.")
    if kind != _S.MODAL:
        field = {_S.THERMAL: "Nodal heat flux is", _S.THERMAL_STRESS: "Nodal stress, strain and heat flux are"}.get(kind, "Nodal stress and strain are")
        add("mesh", f"{field} CalculiX's own extrapolation from the integration points, averaged where elements meet: less accurate "
                    "than " + ("temperatures." if kind == _S.THERMAL else "displacements."))
    for text in (provenance.notes if provenance is not None else ()):
        if "(assumption)" in text:  # the material notes of the deck writer
            add("material", text)
    if kind in _NONLINEAR:
        if linear or explicit:
            leave |= _INCREMENT_ROWS
        if kind == _S.DYNAMIC:  # said with the time increments
            leave.add("min_increment")
        leave |= _nonlinear(study, kind, linear, explicit, add)
    if kind == _S.DYNAMIC and study.transient is not None:
        _dynamics(study, explicit, add, facts)
    if kind in _EVENTS and study.transient is not None and not (explicit and study.solver.extra.get("ccx_explicit_output_every")):
        _output_times(study, add)
    if kind in _THERMAL and study.temperature_from is None:
        _thermal(study, kind, add)
    if kind == _S.BUCKLING:
        add("solver", "CalculiX reports positive buckling factors only: whether the part buckles with every load reversed was not looked at. "
                      "The in-house solver looks at that with solver.extra['buckling_negative_modes'] = 1.")
    _contacts(facts.get("contact_methods") or [], add)
    for setting, why in unused_settings(study, linear_model=linear, event_limits=True,
                                        solver=provenance.linear_solver if provenance is not None else None).items():
        add("solver", f"{setting} was given and is not used: {why}.")
    return frozenset(leave), out


def _solver_text(study: StudySpec, provenance: Provenance | None, facts: dict[str, Any], explicit: bool) -> str:
    if provenance is None:
        return ("CalculiX computes on the CPU in FP64" + (" and solves no equation system: the mass is lumped." if explicit
                else ", with its own equation solver."))
    version = str(provenance.versions.get("calculix") or "").split(" ")[0]
    threads = facts.get("threads")
    text = f"CalculiX{f' {version}' if version else ''} ({facts.get('build') or study.solver.ccx_build} build) computed on the CPU in FP64"
    if explicit:
        text += ", without an equation system: the mass is lumped"
    elif provenance.linear_solver:
        text += f" with its equation solver {provenance.linear_solver}"
    return text + (f", on up to {threads} thread{'s' if threads != 1 else ''}." if threads else ".")


def _nonlinear(study: StudySpec, kind: StudyType, linear: bool, explicit: bool, add: Any) -> frozenset[str]:
    """Increments and convergence of a nonlinear static study or an event; returns the shared rows that its own rows replace."""
    from fea.ccx.steps_nonlinear import FIELD_DEFAULTS, TIME_INCREMENTATION_DEFAULTS, nonlinear_controls

    if linear and kind != _S.DYNAMIC:
        each = "one linear increment" if kind == _S.NONLINEAR_STATIC else "one linear increment per output time"
        add("solver", f"Nothing in the model is nonlinear, so CalculiX solves it in {each}, without iterations.")
        return frozenset()
    if explicit:
        return frozenset()
    ctl = nonlinear_controls(study)
    given = ctl.residual_tolerance is not None or ctl.correction_tolerance is not None
    residual = FIELD_DEFAULTS["RN"] if ctl.residual_tolerance is None else float(ctl.residual_tolerance)
    correction = FIELD_DEFAULTS["CN"] if ctl.correction_tolerance is None else float(ctl.correction_tolerance)
    late = f" ({_percent(FIELD_DEFAULTS['RP'])} from iteration {TIME_INCREMENTATION_DEFAULTS['IP']} on)" if residual < FIELD_DEFAULTS["RP"] else ""
    add("solver", f"An increment is accepted when the largest force left over is below {_percent(residual)} of the average force{late} and the "
                  f"last correction is below {_percent(correction)} of the change in the increment"
                  f"{'' if given else ' (the defaults of CalculiX)'}.", "owner" if given else "default")
    if not ctl.direct:
        return frozenset()
    add("solver", "The load is followed in increments of a fixed size with Newton iterations (ccx_direct): none is cut back or grown.", "owner")
    return _CUT_BACK_ROWS


def _dynamics(study: StudySpec, explicit: bool, add: Any, facts: dict[str, Any]) -> None:
    """Time integration of a dynamic study. ``facts``: what the run recorded (``Provenance`` extras), empty before one."""
    from fea.ccx.steps_nonlinear import (
        DEFAULT_DYNAMIC_INCREMENTS,
        EXPLICIT_NOTES,
        EXPLICIT_STEP_FACTOR,
        HHT_ALPHA,
        dynamic_increments,
        explicit_notes,
        nonlinear_controls,
    )

    ctl = nonlinear_controls(study)
    if explicit:
        if ctl.explicit_min_increment is not None:
            add("physics", f"Mass is added to every element that needs a time step below {_time(ctl.explicit_min_increment)} "
                           "(ccx_explicit_min_increment); that lowers the high frequencies.", "owner")
        estimate, transit = facts.get("explicit_increment_estimate"), facts.get("element_transit_time")
        planned = facts.get("explicit_increment_planned")
        if estimate and transit:  # recorded by the run from the mesh and the materials
            larger = (f" ccx_explicit_min_increment is larger, so the run was sized with {_time(float(planned))} instead."
                      if planned and float(planned) > float(estimate) else "")
            add("solver", f"Before the run the time step was estimated at {_time(float(estimate))}: {EXPLICIT_STEP_FACTOR:g} of the "
                          f"{_time(float(transit))} a wave needs to cross the smallest element (measured for this element type). "
                          f"CalculiX computes the step it really takes.{larger}")
        topics = {EXPLICIT_NOTES["elements"]: "mesh", EXPLICIT_NOTES["contact"]: "contact"}
        for text in explicit_notes(study):  # what is known of CalculiX's explicit scheme that bears on this result
            add(topics.get(text, "solver"), text)
        return
    try:
        first, largest, smallest = dynamic_increments(study, ctl)
    except InputError as exc:  # before a run; the run itself refuses it
        add("solver", f"The run will refuse the increments given: {exc.message}.")
        return
    given = study.transient.initial_increment is not None
    why = "as given" if given else (f"1/{DEFAULT_DYNAMIC_INCREMENTS} of the duration, the default" if ctl.dynamic_max_increment is None
                                    or first < float(ctl.dynamic_max_increment) else "ccx_dynamic_max_increment")
    grow = f"may grow to {_time(largest)} (ccx_dynamic_max_increment)" if largest > first else "never grow beyond that"
    text = f"Time increments start at {_time(first)} ({why})"
    text += "." if ctl.direct else f", {grow}, and are cut back to no less than {_time(smallest)} when one does not converge."
    add("solver", text, "owner" if given else "default")
    alpha = "the default" if ctl.hht_alpha == HHT_ALPHA else "as given by ccx_hht_alpha"
    add("physics", "Implicit time integration adds " + (f"slight numerical damping, mostly at high frequencies (alpha {ctl.hht_alpha:g}, {alpha})."
                                                        if ctl.hht_alpha else f"no numerical damping (alpha 0, {alpha})."),
        "engine" if ctl.hht_alpha == HHT_ALPHA else "owner")


def _output_times(study: StudySpec, add: Any) -> None:
    from fea.ccx.steps_nonlinear import nonlinear_controls

    interval, frames = study.transient.output_interval, nonlinear_controls(study).output_frames
    if interval is not None:
        add("solver", f"Results are written every {_time(float(interval))} (as given).", "owner")
        return
    asked = "ccx_output_frames" in study.solver.extra
    add("solver", f"Results are written at {frames} evenly spaced times ({'ccx_output_frames' if asked else 'the default; no output interval given'}), "
                  f"every {_time(float(study.transient.duration) / frames)}"
                  + (" and at the corners of the amplitudes." if study.amplitudes else "."), "owner" if asked else "default")


def _thermal(study: StudySpec, kind: StudyType, add: Any) -> None:
    from fea.ccx.steps_linear import is_transient_thermal, transient_increments

    if not is_transient_thermal(study):
        if any(isinstance(c, Radiation) for c in study.thermal):
            start = study.thermal_options.initial_temperature if kind == _S.THERMAL else study.reference_temperature
            name = "thermal_options.initial_temperature" if kind == _S.THERMAL else "reference_temperature"
            add("solver", f"With radiation the steady temperatures are found by iteration, starting from {format_quantity(start, 'temperature')} "
                          f"({name}); the start does not change the answer.")
        return
    if study.transient is None:
        return
    try:
        dt, n, every = transient_increments(study)
    except FeaError as exc:  # before a run; the run itself refuses it
        add("solver", f"The run will refuse the time options given: {exc.message}.")
        return
    given = study.transient.initial_increment is not None
    add("solver", f"The time step is fixed: {n} equal steps of {_time(dt)} ({'from transient.initial_increment' if given else 'the default'}), backward "
                  f"Euler. The result keeps {'every step' if every == 1 else f'every {every}th step and the last one'}.", "owner" if given else "default")
    if kind == _S.THERMAL_STRESS:
        add("physics", "The part is stress-free at the start temperature. Its deformation is computed as slow implicit dynamics with the mass included; "
                       "the check quasi_static_response says whether that was the static answer.")


def _contacts(methods: list[dict[str, Any]], add: Any) -> None:
    """How each contact of the run was written; ``fea.ccx.solve`` records it as ``contact_methods``."""
    for row in methods:
        name = f"contacts[{row['index']}]"
        if row["method"] == "tie":
            add("contact", f"{name} is written as a constraint (*TIE): the nodes of side {row['dependent']} follow the other side exactly.")
        elif row["method"] == "shared_nodes":
            add("contact", f"{name} joins faces that already share their nodes, so nothing was added for it.")
        else:
            stick = f", sticking stiffness {row['stick_slope']:.3g} Pa/m" if row.get("stick_slope") else ""
            what = "a stiff contact that never opens" if row["method"] == "tied_contact" else "penalty contact"
            add("contact", f"{name} is {what} with a stiffness of {row['normal_stiffness']:.3g} Pa/m{stick}: the sides overlap by the contact "
                           "pressure over that stiffness.")


__all__ = ["REPLACED", "statements"]
