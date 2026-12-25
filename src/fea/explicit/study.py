"""Run a ``dynamic`` (or a slow ``quasi_static``) study on the explicit engine, from the study contract to a ``ResultSet``.

``supported(study)`` says whether this path can run a study and, when it cannot, why in plain words; it refuses
rather than approximates. ``run_explicit_study`` maps the contract onto ``fea.explicit.run_explicit``:

* time: ``transient.duration``; ``transient.output_interval`` (default: ``DEFAULT_OUTPUT_STEPS`` steps over the
  event, and the start); ``transient.scheme`` must be ``"explicit"``; ``transient.rayleigh_alpha`` is the
  mass-proportional damping and ``transient.rayleigh_beta`` the stiffness-proportional one, which shortens the stable
  step (``ExplicitOptions.stiffness_damping``); ``initial_increment`` is not used (the step follows from the
  stability limit);
* loads: forces and, without large deformation, pressures and moments are dead loads from
  ``fea.fem.loads.assemble_loads``, one pattern per load history. With large deformation a pressure follows the surface:
  at every step it acts normal to the deformed faces, on their deformed area (``nonlinear.pressure`` 'dead' keeps it a
  dead load); and a moment keeps its size and direction in space while its faces turn: its forces are worked out on the
  deformed faces at every step, as ``fea.nonlinear.moment`` does. All are scaled in time by
  ``fea.fem.loads.amplitude_factor``. Without a history a load acts in full from
  time zero in a dynamic event and grows linearly over a quasi-static one (the platform's rule for both).
  A temperature change, a linear temperature field and the temperatures of a stored result strain the bodies by their
  expansion coefficient times the change from the stress-free temperature, with the same histories; the temperatures
  are given and no heat flows during the event;
  Gravity is an acceleration of the lumped nodal masses, not the consistent load vector: with a lumped mass
  only that lets a free body fall without straining;
* supports: fixed faces, prescribed displacements of faces and edges with their history, frictionless supports
  on flat faces of any direction (their nodes slide in the plane of the face);
* contact: ``frictionless`` and ``frictional`` pairs of ``study.contacts`` become penalty contact pairs
  (``fea.explicit.contact``); ``bonded`` pairs must share their nodes. Rigid walls (a floor to drop on) are
  ``study.rigid_walls`` and contact of every outer face with every other is ``study.general_contact``; the
  settings of the contact module come from ``solver.extra``, see ``fea.explicit.study_contact``.
  With contact the summary has ``contact`` (largest force and impulse of each wall and pair, deepest
  penetration) and ``contact_history``, and the checks ``contact_made``, ``contact_time_step``,
  ``contact_penetration``, ``contact_energy`` and ``contact_released``, and ``contact_points_friction`` for friction with the scheme "points";
* start velocities: ``study.initial_velocity``, a velocity and a rotation per group of bodies;
* materials: ``nonlinear.large_deformation`` and ``nonlinear.plasticity`` pick the model of each body;
* precision: ``solver.precision`` "mixed" runs in float32 (displacement and energy sums in float64),
  "double" in float64; ``solver.device`` "cpu" uses Warp's CPU device;
* everything else: ``study.solver.extra`` keys that start with ``explicit_``, see ``fea.explicit.study_plan``.

A ``quasi_static`` study is the same integration with the mass raised until the event takes a bearable number
of steps (stated in the checks and the assumptions); the check ``kinetic_energy_share`` judges whether the
result is quasi-static at all.

The result has one step of kind "time" per output time (the start included) with ``displacement``,
``velocity``, ``acceleration``, ``stress``, ``plastic_strain`` and ``reaction_force``; the energy record is in
``summary["energy_history"]``, thinned to ``MAX_ENERGY_HISTORY`` entries when the run kept more
(``summary["energy_records"]`` and ``["energy_records_kept"]`` say how many). The stored steps hold the stress of
their own times; ``summary["max_von_mises_all_steps"]`` is the highest von Mises stress the integration points had at any
time step, with the first energy record that holds it (``_time``: reached by then, not at that instant), its element
(``_element``), the last energy record, up to which the stress was followed (``_until``: before the end only in a run
that stopped) and, to compare, ``summary["max_von_mises_points_stored"]``, the highest of the same points at the
stored times alone. ``summary["max_von_mises_missed"]`` is the most that the stored times show too little of the peak
of one element, with that element (``_element``). All are None with ``solver.extra["explicit_peak_stress"]`` off. A
run that stops early raises the engine's ``SolverError`` with ``error.partial``, the ``ResultSet`` of what was
computed (``summary["completed"]`` is false).
"""

from __future__ import annotations

import logging
import math
import platform
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, NamedTuple

import numpy as np

from fea.core.errors import InputError, JobCancelled, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Check, Provenance, ResultSet, von_mises
from fea.core.study import (
    Displacement,
    EdgeDisplacement,
    MomentLoad,
    PressureLoad,
    StudySpec,
    StudyType,
    is_resolved,
)
from fea.explicit.options import CONTACT_ENERGY_KEYS, ENERGY_KEYS, THERMAL_ENERGY_KEYS, ExplicitResult
from fea.explicit.solver import run_explicit
from fea.explicit.study_contact import (
    GENERAL_KEY,
    contact_checks,
    contact_setup,
    contact_statements,
    contact_summary,
    explain_divergence,
    explain_missed,
    explain_start_penetration,
    extreme_records,
    gap_checks,
    given_as,
    pair_rows,
    step_pair_force,
)
from fea.explicit.study_plan import (
    NO_EMULATED,
    OPTION_PREFIX,
    PRESSURE_DEAD,
    PRESSURE_FOLLOWER,
    PRESSURE_KEY,
    Plan,
    explicit_options,
    face_moments,
    face_pressures,
    nodal_loads,
    option_names,
    plan_study,
    thermal_strains,
)
from fea.results.yield_limit import limit_text, summary_entries

log = logging.getLogger(__name__)

__all__ = ["ENERGY_UNITS", "MAX_ENERGY_HISTORY", "option_names", "plan_study", "run_explicit_study", "supported", "thin_energy_history"]

#: Share of the progress bar before the first time step and after the last one.
PROGRESS_SETUP = 0.03
PROGRESS_SOLVE_END = 0.97
#: The energy balance passes up to this error; between it and the limit the run stops at, it is a warning.
ENERGY_BALANCE_PASS = 0.01
#: Quasi-static events: kinetic over internal energy up to which the event counts as slow, and from which it fails.
KINETIC_SHARE_PASS = 0.05
KINETIC_SHARE_FAIL = 0.10
#: Records with less internal energy than this share of its peak are left out of the kinetic share (0 / 0 at the start).
KINETIC_SHARE_FLOOR = 0.05
#: Dynamic events: mass added by scaling, as a share of the real mass, above which the mass check is a warning.
MASS_ADDED_WARN = 0.02
#: The time-step check is a warning when the stable step fell below this share of its value at the start.
TIME_STEP_DROP_WARN = 0.1
#: Check names.
CHECK_ENERGY = "energy_balance"
#: The stored times are said to have missed a stress peak when the highest stress of all time steps, at the integration
#: points, is above the highest of the stored times by more than this share.
PEAK_MISSED = 0.01
CHECK_TIME_STEP = "explicit_time_step"
CHECK_MASS = "mass_scaling"
CHECK_KINETIC = "kinetic_energy_share"
CHECK_PARTS = "separate_parts"
CHECK_COMPLETED = "run_completed"
#: The energy record in ``summary["energy_history"]`` holds at most this many entries: the summary is read with every
#: results command, and the engine may keep two million records. The checks use the whole record.
MAX_ENERGY_HISTORY = 10_000
#: Unit of every key of ``summary["energy_history"]`` ("1" = dimensionless).
#: The contact keys are in a run's record only when it has contact.
ENERGY_UNITS = {key: "s" if key == "time" else "1" if key.endswith("balance_error") else "J" for key in ENERGY_KEYS + THERMAL_ENERGY_KEYS + CONTACT_ENERGY_KEYS}
#: Settings an explicit run has no use for (increments of a Newton solve, a linear solver): the shared list's
#: statements about their defaults are left out, and so are its general remarks that this run replaces with its own.
_UNUSED_PATHS = ("nonlinear.initial_increment", "nonlinear.min_increment", "nonlinear.max_increment", "nonlinear.max_increments",
                 "solver.precision", "solver.tolerance", "solver.linear_solver", "transient.output_interval")
_REPLACED_KEYS = ("quasi_static", "follower_pressure", "explicit_step", "newton_increments")
#: Order of the sources inside one topic.
_SOURCE_ORDER = {"owner": 0, "default": 1, "engine": 2}
_MODEL_WORDS = {
    "linear": "linear elastic, small strain",
    "neo_hookean": "neo-Hookean hyperelastic, finite strain",
    "svk": "St. Venant-Kirchhoff elastic, finite strain",
    "j2": "finite-strain J2 plasticity with isotropic hardening",
}

ProgressFn = Callable[[float, str], None]


# ------------------------------------------------------------------------------------------ what can run
def supported(study: StudySpec, *, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None) -> tuple[bool, str]:
    """Whether the explicit engine can run this study, and the plain-words reason when it cannot.

    With the study alone the answer covers what the study itself says. ``mesh`` and ``materials`` add what only
    they can tell (a frictionless support on a curved face, a bonded contact between faces that share no
    nodes, a body without a material or with a plastic material and small deformation); ``run_explicit_study``
    asks again with both.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    problems = plan_study(study, mesh, materials).problems
    return (not problems, "; ".join(p.reason for p in problems))


# ------------------------------------------------------------------------------------------ small helpers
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


def _percent(x: float) -> str:
    p = 100.0 * abs(x)
    return "0 %" if p == 0.0 else "less than 0.001 %" if p < 1e-3 else f"{p:.2g} %" if p < 10.0 else f"{p:.0f} %"


def _cancel_fn(cancel: Any) -> Callable[[], bool] | None:
    """``cancel`` as a function: it may be one already, or an event with ``is_set()``."""
    if cancel is None:
        return None
    return cancel.is_set if hasattr(cancel, "is_set") else cancel


def _versions(outcome: ExplicitResult) -> dict[str, str]:
    import fea

    return {"fea": str(getattr(fea, "__version__", "")), "python": platform.python_version(), "numpy": np.__version__,
            "warp": str(outcome.info.get("warp", ""))}


# ------------------------------------------------------------------------------------------ checks
def _energy_check(outcome: ExplicitResult, stop_limit: float) -> Check:
    """The energy balance over the whole record: the gate of an explicit run."""
    plain, leap = outcome.energy["balance_error"], outcome.energy["leapfrog_balance_error"]
    worst = float(np.minimum(plain, leap).max()) if plain.size else 0.0
    passes = min(ENERGY_BALANCE_PASS, float(stop_limit))  # an owner may set the stop below the usual pass mark
    status = "fail" if worst > stop_limit else "pass" if worst <= passes else "warn"
    return Check(
        name=CHECK_ENERGY, status=status, value=worst, limit=passes, unit="1",
        message=f"Kinetic, internal and dissipated energy against the work of loads and supports: off by at most {_percent(worst)} "
                f"of the largest energy in play over {plain.size} records (passes up to {_percent(passes)}; the run "
                f"stops at {_percent(stop_limit)}).",
        details={"plain_max": float(plain.max()) if plain.size else 0.0, "leapfrog_max": float(leap.max()) if leap.size else 0.0,
                 "stop_limit": float(stop_limit), "records": int(plain.size)})


def _time_step_check(outcome: ExplicitResult, safety: float) -> Check:
    """The time steps taken, and whether the stable step fell during the run."""
    drop = outcome.stable_dt_min / outcome.stable_dt_estimate if outcome.stable_dt_estimate > 0.0 else 1.0
    fell = drop < TIME_STEP_DROP_WARN
    text = (f"{outcome.n_steps} time steps of {outcome.dt_min:.3g} to {outcome.dt_max:.3g} s; the stable step was estimated at "
            f"{outcome.stable_dt_estimate:.3g} s at the start and used with a safety factor of {safety:g}.")
    if outcome.rollbacks:
        text += f" {outcome.rollbacks} stretch(es) of steps were repeated with a smaller step because the stable step shrank."
    if fell:
        text += (f" The stable step fell to {_percent(drop)} of its first value: elements are being crushed or stretched "
                 "far beyond what the mesh can follow.")
    return Check(name=CHECK_TIME_STEP, status="warn" if fell else "pass", value=float(outcome.stable_dt_min),
                 limit=float(TIME_STEP_DROP_WARN * outcome.stable_dt_estimate), unit="s", message=text,
                 details={"time_steps": int(outcome.n_steps), "dt_initial": outcome.dt_initial, "dt_min": outcome.dt_min,
                          "dt_max": outcome.dt_max, "stable_dt_start": outcome.stable_dt_estimate,
                          "stable_dt_min": outcome.stable_dt_min, "repeated_stretches": int(outcome.rollbacks)})


def _mass_check(outcome: ExplicitResult, plan: Plan, n_elements: int) -> Check:
    """Mass added by mass scaling: a gate in a dynamic event, a statement in a quasi-static one."""
    real = outcome.mass_total - outcome.mass_added
    share = outcome.mass_added / real if real > 0.0 else 0.0
    details = {"mass": real, "mass_added": outcome.mass_added, "scaled_elements": int(outcome.mass_scaled_elements),
               "elements": int(n_elements), "target_step": plan.mass_scaling_dt}
    if outcome.mass_added == 0.0:
        text = "No mass was added." if plan.mass_scaling_dt is None else (
            f"No mass was added: every element already allows the step of {plan.mass_scaling_dt:.3g} s that mass scaling aims at.")
        return Check(name=CHECK_MASS, status="pass", value=0.0, limit=MASS_ADDED_WARN, unit="1", message=text, details=details)
    where = f"{outcome.mass_scaled_elements} of {n_elements} elements"
    if plan.quasi_static:
        return Check(
            name=CHECK_MASS, status="info", kind="note", value=share, unit="1", details=details,
            message=f"The mass was raised {1.0 + share:.3g} times ({outcome.mass_added:.4g} kg added to {real:.4g} kg, in {where}) so "
                    f"that the event takes steps of {plan.mass_scaling_dt:.3g} s. A slow event has no use for the real mass; "
                    f"whether it stayed slow is the check '{CHECK_KINETIC}'.")
    return Check(
        name=CHECK_MASS, status="pass" if share <= MASS_ADDED_WARN else "warn", value=share, limit=MASS_ADDED_WARN, unit="1",
        details=details,
        message=f"Mass scaling added {outcome.mass_added:.4g} kg, {_percent(share)} of the model's {real:.4g} kg, to {where} to "
                f"reach a step of {plan.mass_scaling_dt:.3g} s: inertia is overstated there, and waves cross those elements too slowly.")


def _kinetic_check(outcome: ExplicitResult) -> tuple[Check, float | None]:
    """Quasi-static events: the largest share of kinetic in internal energy, and the check on it."""
    kinetic, internal = outcome.energy["kinetic"], outcome.energy["internal"]
    peak = float(internal.max()) if internal.size else 0.0
    if not peak > 0.0:
        return Check(name=CHECK_KINETIC, status="info", kind="note",
                     message="Nothing was strained, so the share of kinetic energy cannot be judged."), None
    loaded = internal >= KINETIC_SHARE_FLOOR * peak
    share = float((kinetic[loaded] / internal[loaded]).max())
    status = "pass" if share <= KINETIC_SHARE_PASS else "warn" if share <= KINETIC_SHARE_FAIL else "fail"
    text = (f"The kinetic energy reached {_percent(share)} of the internal energy at most (records below "
            f"{_percent(KINETIC_SHARE_FLOOR)} of the peak internal energy left out). Up to {_percent(KINETIC_SHARE_PASS)} the event "
            f"counts as quasi-static; above {_percent(KINETIC_SHARE_FAIL)} inertia shapes the result.")
    if status != "pass":
        text += (f" Give the event more steps (solver.extra['{OPTION_PREFIX}quasi_static_steps'], or a smaller "
                 f"'{OPTION_PREFIX}mass_scaling_dt') or load it more smoothly.")
    return Check(name=CHECK_KINETIC, status=status, value=share, limit=KINETIC_SHARE_PASS, unit="1", message=text,
                 details={"fail_above": KINETIC_SHARE_FAIL, "kinetic_at_end": float(kinetic[-1]), "internal_at_end": float(internal[-1])}), share


def _parts_check(plan: Plan) -> Check | None:
    """Parts that share no nodes and that no contact keeps apart: nothing stops them from passing through each other."""
    parts, apart = plan.parts or [], plan.parts_apart
    if len(parts) < 2 or (plan.contact and apart is not None and not apart):
        return None

    def words(part: list[int]) -> str:
        return f"bodies {part}" if len(part) > 1 else f"body {part[0]}"

    if not plan.contact:
        shown = "; ".join(words(p) for p in parts[:8])
        text = (f"The mesh is in {len(parts)} parts that share no nodes ({shown}{'; ...' if len(parts) > 8 else ''}), and the study "
                "has no contact: the parts pass through each other without touching, and anything that depends on them meeting is wrong.")
    else:
        pairs = apart if apart is not None else []
        shown = "; ".join(f"{words(a)} and {words(b)}" for a, b in pairs[:6])
        text = (f"The mesh is in {len(parts)} parts that share no nodes, and {len(pairs)} pair(s) of them have no contact between them "
                f"({shown}{'; ...' if len(pairs) > 6 else ''}): those pass through each other without touching. Rigid walls act on "
                "each part but not between parts.")
    return Check(name=CHECK_PARTS, status="warn", message=text, details={"parts": parts, "without_contact": apart})


def _checks(mesh: Mesh, study: StudySpec, plan: Plan, outcome: ExplicitResult, stop: SolverError | JobCancelled | None) -> tuple[list[Check], float | None]:
    checks = [_energy_check(outcome, plan.options["explicit_energy_balance_limit"]),
              _time_step_check(outcome, plan.options["explicit_dt_safety"]), _mass_check(outcome, plan, mesh.n_tets)]
    share = None
    if plan.quasi_static:
        kinetic, share = _kinetic_check(outcome)
        checks.append(kinetic)
    checks += contact_checks(outcome, mesh, study, plan.options)
    if plan.contact and plan.parts is not None and plan.node_part is not None:
        checks += gap_checks(outcome, mesh, study, plan.options, plan.parts, plan.node_part)
    parts = _parts_check(plan)
    if parts is not None:
        checks.append(parts)
    if stop is not None:
        checks.append(Check(
            name=CHECK_COMPLETED, status="fail", value=float(outcome.time_reached), limit=float(plan.duration), unit="s",
            message=f"The run stopped at {outcome.time_reached:.6g} s of {plan.duration:.6g} s: {stop.message}.",
            details={"code": stop.code}))
    return checks, share


# ------------------------------------------------------------------------------------------ assumptions
def _material_statement(body: int, model: str, material: Material) -> str:
    text = f"Body {body} ('{material.name}'): {_MODEL_WORDS[model]}"
    if model == "j2":
        if material.plastic_curve:
            text += f", from its plastic curve; past the last point ({material.plastic_curve[-1][1]:g} plastic strain) the stress stays constant"
        else:
            text += f", perfectly plastic at its yield strength of {material.yield_strength / 1e6:.4g} MPa"
    return text + "."


def _moment_mode(study: StudySpec, plan: Plan) -> str | None:
    moments = [index for index, load in enumerate(study.loads) if isinstance(load, MomentLoad) and any(load.vector)]
    if not moments:
        return None
    on_shape = set(plan.deformed_moments)
    return "deformed" if on_shape.issuperset(moments) else "mixed" if on_shape else "dead"


def _assumptions(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan, outcome: ExplicitResult,
                 kinetic_share: float | None, provenance: Provenance | None = None) -> list[Assumption]:
    """The study's own list, with what does not hold for an explicit run replaced by what this run did."""
    from fea.studies.assumptions import (
        DEFAULT_ASSUMPTIONS,
        ENGINE_ASSUMPTIONS,
        TOPICS,
        collect_assumptions,
        given_options,
    )

    rows = list(collect_assumptions(study, mesh=mesh, materials=dict(materials), provenance=provenance))
    replaced = {e.text for e in ENGINE_ASSUMPTIONS if e.key in _REPLACED_KEYS}
    unused = [d.text.split("{v}")[0] for d in DEFAULT_ASSUMPTIONS if d.path in _UNUSED_PATHS]
    rows = [a for a in rows if a.text not in replaced and not (a.source == "default" and any(a.text.startswith(u) for u in unused))]
    stated = len(study.assumptions)  # the owner's own statements stay first, word for word

    def add(topic: str, text: str, source: str = "engine") -> None:
        rows.append(Assumption(text=text, source=source, topic=topic))

    o = plan.options
    add("physics", "The motion is integrated explicitly (central differences) with a lumped mass. Waves shorter than about ten "
                   "elements travel measurably too slowly.")
    add("solver", f"The time step follows from the wave speed and the smallest element ({outcome.dt_min:.3g} to {outcome.dt_max:.3g} s "
                  "here); a first increment given in the study is not used.")
    b1, b2 = o["explicit_bulk_viscosity"]
    if b1 or b2:
        add("solver", f"Bulk viscosity (linear {b1:g}, quadratic {b2:g}) spreads a shock over a few elements and damps ringing "
                      "behind it; what it takes out is in the energy record as 'viscous'.")
    beta = float(study.transient.rayleigh_beta)
    if beta > 0.0:
        left = float(outcome.info.get("stiffness_damping_step_factor", 1.0))
        add("physics", f"Stiffness damping (transient.rayleigh_beta = {beta:g} s) is a stress of the elastic stiffness the material "
                       "starts with on the rate of deformation: a vibration of frequency f has the damping ratio pi * beta * f, "
                       "and a rigid motion has none. What it takes out is in the energy record as 'damping'; its stress is not in "
                       "the stresses of the result.")
        add("solver", f"Stiffness damping shortened the stable time step of the smallest element to {_percent(left)} of what it is "
                      "without it: it damps the fastest motion most, and an explicit step has to resolve that damping. Damping by "
                      "mass (transient.rayleigh_alpha) costs no steps.")
    add("solver", (f"The setting {NO_EMULATED}, so the run took the arithmetic of 'mixed'. " if study.solver.precision == "emulated" else "")
        + ("Forces and stresses are computed in single precision; displacements, velocities and the energy sums are kept in double."
           if plan.dtype == "float32" else "Everything is computed in double precision."),
        "owner" if study.solver.precision == "double" else "engine")
    if plan.contact:
        for text, source in contact_statements(outcome, study, o, mesh.body_ids()):
            add("contact", text, source)
    else:
        add("contact", "No contact: bodies pass through each other and through themselves.")
    for body, model in sorted((plan.models or {}).items()):
        add("material", _material_statement(body, model, materials[body]))
    add("material", "No rate effects, damage, failure or element erosion: a material never breaks or softens.")
    if study.nonlinear.large_deformation:  # without it the shared list already says that loads are dead
        has_pressure = any(isinstance(load, PressureLoad) for load in study.loads)
        if has_pressure and plan.pressure == PRESSURE_FOLLOWER:
            add("load", "A pressure follows the surface: at every time step it acts normal to the deformed faces, on their deformed area. "
                        "Forces keep their original direction as the part deforms (dead loads).")
        else:
            kept = "Loads" if not plan.deformed_moments else "Forces and pressures" if has_pressure else "Forces"
            add("load", f"{kept} keep their original direction and area as the part deforms (dead loads)"
                        + (f", pressures included, by {given_as(study, 'nonlinear.pressure', PRESSURE_KEY)} = '{PRESSURE_DEAD}'." if has_pressure else "."),
                "owner" if has_pressure else "engine")
        if plan.deformed_moments:
            add("load", "A moment keeps its size and its direction in space while its faces turn: it does not turn with them. "
                        "It is spread over the faces, which stay free to warp (not a rigid plate). It is not a conservative load: "
                        "where its faces strain by more than about a tenth it can feed their vibration, which shows as work of the "
                        "loads that grows while the part is at rest.", "default")
    if plan.temperature_loads:
        sudden = not plan.quasi_static and any(study.loads[index].amplitude is None for index in plan.temperature_loads)
        add("load", "The temperatures are given by the loads and are not solved: no heat flows during the event, and the work of "
                    "deformation heats nothing. A body strains by its expansion coefficient times the change from the stress-free "
                    "temperature, alike in all directions; the material properties do not change with temperature."
                    + (" A temperature with no history is there in full from the first instant: a part that is free to expand "
                       "then rings about its expanded shape. Give it a history to bring it on slowly." if sudden else ""))
    at_once = [index for index, support in enumerate(study.supports)
               if isinstance(support, (Displacement, EdgeDisplacement)) and support.amplitude is None
               and any(component for component in (support.ux, support.uy, support.uz))]
    if at_once and not plan.quasi_static:
        energy = outcome.energy["strain"]
        add("support", f"Support{'s' if len(at_once) > 1 else ''} {', '.join(str(index) for index in at_once)} "
                       f"{'have' if len(at_once) > 1 else 'has'} a displacement and no history, so the displacement is there in full "
                       "from the first instant: the nodes it holds start displaced while the rest of the part starts where it is. "
                       "That is a shock, which strains the elements next to the support far more than the same displacement brought "
                       f"on over time (the part starts with {float(energy[0]) if energy.size else 0.0:.3g} J of strain energy). "
                       "Give the support a history to bring it on over time.")
    if o["explicit_initial_velocity"]:
        where = "; ".join(f"{'every body' if body is None else f'body {body}'} at ({', '.join(f'{x:g}' for x in v)}) m/s"
                          for body, v in o["explicit_initial_velocity"].items())
        add("load", f"The model starts moving: {where} (solver.extra['{OPTION_PREFIX}initial_velocity']); bodies not named start at rest.", "owner")
    for item in study.initial_velocity:
        turning = ""
        if item.angular_velocity is not None:
            about = "their centre of mass" if item.about is None else f"the point ({', '.join(f'{x:g}' for x in item.about)}) m"
            turning = f", turning at ({', '.join(f'{x:g}' for x in item.angular_velocity)}) rad/s about {about}"
        add("load", f"Body(ies) {', '.join(str(b) for b in item.bodies.ids)} start at ({', '.join(f'{x:g}' for x in item.velocity)}) m/s{turning} "
                    "(initial_velocity); bodies not named start at rest.", "owner")
    if o["explicit_body_acceleration"]:
        add("load", f"{len(o['explicit_body_acceleration'])} body acceleration(s) from solver.extra['{OPTION_PREFIX}body_acceleration'] act on "
                    "every body like gravity.", "owner")
    if plan.quasi_static:
        factor = outcome.mass_total / (outcome.mass_total - outcome.mass_added)
        share = "" if kinetic_share is None else f" The kinetic energy reached {_percent(kinetic_share)} of the internal energy at most."
        add("physics", f"The slow event is integrated in time with the mass raised {factor:.3g} times, so that it takes "
                    f"{outcome.n_steps} steps. Inertia is not left out but kept small.{share}")
    elif outcome.mass_added > 0.0:
        add("solver", f"Mass scaling added {outcome.mass_added:.4g} kg to {outcome.mass_scaled_elements} elements "
                      f"(solver.extra['{OPTION_PREFIX}mass_scaling_dt']).", "owner")
    if study.transient.output_interval is None:
        add("solver", f"Results are kept every {plan.output_interval:.3g} s ({len(outcome.steps)} steps, the start included): the default.",
            "default")
    stored = len(outcome.steps)
    if stored and outcome.n_steps > stored - 1:
        said = (f"The highest stress over the event at the nodes (max_von_mises_over_time) is the largest of the {stored} stored times, the start "
                f"included, and not of all {outcome.n_steps} time steps")
        followed = _peak_between(outcome)
        if followed is None:
            add("solver", said + ": a peak between two stored times is missed. A smaller transient.output_interval stores more of them. The stress "
                                 "was not followed at every time step, because solver.extra explicit_peak_stress is off.")
        else:
            more = " A smaller transient.output_interval stores more of them."
            within = f"{100.0 * PEAK_MISSED:g} %"
            if followed.top > 0.0 and followed.at_stored == 0.0:
                compared = "The stored times hold none of it: the same points are at 0 Pa there."
            elif followed.missed > PEAK_MISSED:
                compared = (f"That is {100.0 * followed.missed:.1f} % above the highest of the same points at the stored times "
                            f"({followed.at_stored:.4g} Pa): a peak between two stored times is missed." + more)
            elif followed.element_peak - followed.element_stored > PEAK_MISSED * followed.top:
                compared = (f"The stored times hold that value to within {within}, but not the peak of every element: element {followed.element} "
                            f"reached {followed.element_peak:.4g} Pa and its stored times show {followed.element_stored:.4g} Pa. A peak between two "
                            "stored times is missed there." + more)
            else:
                compared = (f"The stored times hold it to within {within}, and the peak of every element to within {within} of it: no peak between "
                            "two stored times is missed.")
            # a run that stopped: the steps after its last energy record are not in the number
            until = ""
            if followed.until < outcome.time_reached:
                until = f" up to t = {followed.until:.4g} s, the last energy record before the run stopped at t = {outcome.time_reached:.4g} s,"
                compared += " The time steps after that record are not in these numbers."
            add("solver", said + f". At the integration points the stress is followed at every time step{until} "
                          f"(max_von_mises_all_steps): its highest von Mises value was {followed.top:.4g} Pa, reached by t = {followed.when:.4g} s. "
                          + compared + " The stress at the nodes is worked out from these points and averaged between elements, so it can be "
                          "above them: the two numbers are not to be compared with each other.")
    rows += given_options(study, "explicit", rows)
    order = {name: i for i, name in enumerate(TOPICS)}
    rest = sorted(rows[stated:], key=lambda a: (order.get(a.topic, len(order)), _SOURCE_ORDER.get(a.source, 3)))
    return rows[:stated] + rest


# ------------------------------------------------------------------------------------------ the result
def _kept_records(energy: Mapping[str, np.ndarray], limit: int, also: set[int] | frozenset[int] = frozenset()) -> np.ndarray:
    """Indices of the records a thinned history keeps, in time order (see ``thin_energy_history``); ``also`` are kept too."""
    count = int(np.asarray(energy["time"]).size)
    if count <= max(int(limit), 2):
        return np.arange(count)
    must = {0, count - 1} | {int(i) for i in also}
    for key in energy:
        values = np.asarray(energy[key], dtype=np.float64)
        finite = np.isfinite(values)
        must.add(int(np.argmax(np.where(finite, values, -np.inf))))
        must.add(int(np.argmin(np.where(finite, values, np.inf))))
    spread = np.round(np.linspace(0, count - 1, max(int(limit) - len(must), 2))).astype(np.int64)
    return np.union1d(spread, np.fromiter(must, dtype=np.int64))


def thin_energy_history(energy: Mapping[str, np.ndarray], limit: int = MAX_ENERGY_HISTORY) -> dict[str, list[float]]:
    """The energy record with at most ``limit`` entries, in time order.

    Kept: the first and the last record, the records where each quantity is largest and where it is smallest
    (so the peak of each balance error and of each energy survives), and evenly spaced records in between.
    """
    keep = _kept_records(energy, limit)
    return {key: np.asarray(energy[key])[keep].tolist() for key in energy}


class _Peak(NamedTuple):
    """The highest von Mises stress at the integration points of a run that followed it at every time step."""

    top: float  #: the highest of all time steps [Pa]
    when: float  #: the first energy record that holds it [s]
    until: float  #: the last energy record: the stress was followed up to here [s]
    at_stored: float  #: the highest of the same points at the stored times alone [Pa]
    missed: float  #: the share by which ``top`` is above ``at_stored`` (inf: the stored times hold none of it)
    element: int  #: the element of whose own peak the stored times show least (-1: a model without elements)
    element_peak: float  #: its highest value of all time steps [Pa]
    element_stored: float  #: and its highest at the stored times [Pa]


def _peak_between(outcome: ExplicitResult) -> _Peak | None:
    """What the run knows of its highest stress between the stored times. None for a run that did not follow it
    (``explicit_peak_stress`` off)."""
    peak = outcome.stress_peak
    history = np.asarray(peak.get("von_mises", ()), dtype=float)
    if not history.size:
        return None
    times = np.asarray(peak["time"], dtype=float)
    top, at_stored = float(history[-1]), float(peak["stored"])
    when = float(times[int(np.argmax(history >= top))])  # the history never falls
    missed = top / at_stored - 1.0 if at_stored > 0.0 else (math.inf if top > 0.0 else 0.0)
    every, shown = np.asarray(peak["by_element"], dtype=float), np.asarray(peak["stored_by_element"], dtype=float)
    worst = int(np.argmax(every - shown)) if every.size else -1
    return _Peak(top, when, float(times[-1]), at_stored, missed, worst,
                 float(every[worst]) if every.size else 0.0, float(shown[worst]) if every.size else 0.0)


def _headline(outcome: ExplicitResult) -> dict[str, Any]:
    """Peaks of the last output step, the largest values any output step holds, and the highest stress of all time steps."""
    if not outcome.steps:
        return {}
    last = outcome.steps[-1].node_fields
    size, stress = np.linalg.norm(last["displacement"], axis=1), von_mises(last["stress"])
    speed = np.linalg.norm(last["velocity"], axis=1)
    peaks = [(float(von_mises(s.node_fields["stress"]).max()), float(s.value)) for s in outcome.steps]
    top, top_time = max(peaks)
    followed = _peak_between(outcome)
    return {
        # at the integration points, at every time step: what the stored times can miss (None: not followed)
        "max_von_mises_all_steps": followed.top if followed else None, "max_von_mises_all_steps_time": followed.when if followed else None,
        "max_von_mises_all_steps_until": followed.until if followed else None,
        "max_von_mises_all_steps_element": int(outcome.stress_peak["element"]) if followed else None,
        "max_von_mises_points_stored": followed.at_stored if followed else None,
        # the element of whose own peak the stored times show least, and by how much [Pa]
        "max_von_mises_missed": max(followed.element_peak - followed.element_stored, 0.0) if followed else None,
        "max_von_mises_missed_element": followed.element if followed else None,
        "max_displacement": float(size.max()), "max_displacement_node": int(size.argmax()),
        "max_velocity": float(speed.max()), "max_velocity_node": int(speed.argmax()),
        "max_von_mises": float(stress.max()), "max_von_mises_node": int(stress.argmax()),
        "max_plastic_strain": float(last["plastic_strain"].max()),
        "max_von_mises_over_time": top, "max_von_mises_time": top_time, "max_von_mises_stored_times": len(peaks),
        "reaction_force": last["reaction_force"].sum(axis=0).tolist(),
        # yielded material: the nodal stresses were limited to what the material can carry (the engine did it)
        **summary_entries([s.meta.get("yield_limit") for s in outcome.steps]),
    }


def _result(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], plan: Plan, outcome: ExplicitResult, *,
            started: str, t0: float, setup_time: float, stop: SolverError | JobCancelled | None = None) -> ResultSet:
    """The ``ResultSet`` of a finished run, or of the part of a run that came before ``stop``."""
    kind = StudyType(study.type).value
    backend = "inhouse-cpu" if outcome.device == "cpu" else "inhouse-gpu"
    checks, share = _checks(mesh, study, plan, outcome, stop)
    energy = outcome.energy
    keep = _kept_records(energy, MAX_ENERGY_HISTORY, extreme_records(outcome))
    history = {key: np.asarray(energy[key])[keep].tolist() for key in energy}
    if plan.options.get(GENERAL_KEY) is not None and outcome.steps and outcome.contact:
        # general contact has a row per pair of parts that touched, as in the summary: its own row is a sum that cancels
        rows, times = pair_rows(outcome, study, plan.options), np.asarray(outcome.contact["time"], dtype=np.float64)
        for step in outcome.steps:
            if "contact" in step.meta:
                step.meta["contact"]["pair_force"] = step_pair_force(rows, times, float(step.value))
    summary: dict[str, Any] = {
        "study_type": kind, "backend": backend, "engine": "explicit",
        "n_nodes": mesh.n_nodes, "n_elements": mesh.n_tets, "n_dof": mesh.n_dof,
        "completed": stop is None, "duration": plan.duration, "time_reached": outcome.time_reached,
        "n_steps": len(outcome.steps), "times": [float(s.value) for s in outcome.steps], "output_interval": plan.output_interval,
        "time_steps": outcome.n_steps, "dt_initial": outcome.dt_initial, "dt_min": outcome.dt_min, "dt_max": outcome.dt_max,
        "stable_dt_start": outcome.stable_dt_estimate, "stable_dt_min": outcome.stable_dt_min, "repeated_stretches": outcome.rollbacks,
        "models": {str(b): m for b, m in sorted((plan.models or {}).items())}, "precision": plan.dtype,
        "mass": outcome.mass_total - outcome.mass_added, "mass_added": outcome.mass_added,
        "mass_scaled_elements": outcome.mass_scaled_elements, "mass_scaling_dt": plan.mass_scaling_dt,
        "damping_alpha": float(study.transient.rayleigh_alpha), "damping_beta": float(study.transient.rayleigh_beta),
        # what the stiffness damping left of the stable step of the smallest element (1 without it)
        "damping_step_factor": float(outcome.info.get("stiffness_damping_step_factor", 1.0)),
        "pressure": plan.pressure if any(isinstance(load, PressureLoad) for load in study.loads) else None,  # "follower" or "dead"
        # moments: "deformed" (worked out on the deformed faces at every step), "dead" (the nodal forces of the start) or "mixed"
        "moment": _moment_mode(study, plan),
        "thermal_strain": bool(plan.temperature_loads),  # the run strained its bodies by given temperatures
        "energy_balance_error": checks[0].value, "peak_kinetic_energy": float(energy["kinetic"].max()) if energy["kinetic"].size else 0.0,
        "kinetic_energy_share": share,
        "element_steps_per_second": outcome.element_steps_per_second,
        "energy_history": history, "energy_units": {key: ENERGY_UNITS[key] for key in energy},
        "body_energy_history": {str(b): {key: np.asarray(values)[keep].tolist() for key, values in series.items()}
                                for b, series in outcome.body_energy.items()},
        "energy_records": int(energy["time"].size), "energy_records_kept": len(history["time"]),
        **_headline(outcome),
        **contact_summary(outcome, study, plan.options, keep),
    }
    if stop is not None:
        summary.update({"stop_reason": stop.message, "stop_code": stop.code, "reached": outcome.time_reached, "reached_quantity": "time"})
    notes = [*plan.notes, *outcome.notes]
    said = limit_text(summary.get("yield_limit") or {})
    if said:
        notes.append(said)
    if len(history["time"]) < energy["time"].size:
        notes.append(f"the energy record in the summary holds {len(history['time'])} of the run's {energy['time'].size} records: the "
                     "first, the last, the largest and smallest value of each quantity and evenly spaced ones; the checks used all of them")
    if plan.parts is not None and len(plan.parts) > 1 and not plan.contact:
        notes.insert(0, f"the mesh is in {len(plan.parts)} parts that share no nodes: they pass through each other (no contact)")
    provenance = Provenance(
        backend=backend, linear_solver=None, precision="fp32" if plan.dtype == "float32" else "fp64", device=outcome.device,
        n_nodes=mesh.n_nodes, n_elements=mesh.n_tets, n_dof=mesh.n_dof,
        timings={"setup": setup_time, "engine_setup": outcome.timings.get("setup", 0.0), "solve": outcome.wall_time,
                 "output": outcome.timings.get("output", 0.0), "total": time.perf_counter() - t0},
        versions=_versions(outcome), started=started, finished=_now(), notes=notes,
        # further fields (the model allows them)
        precision_requested=study.solver.precision, study_type=kind, engine="explicit", time_steps=int(outcome.n_steps), integrator=outcome.info.get("integrator"),
        mass_lumping=outcome.info.get("mass_lumping"),
        options=_plain({**plan.options, "models": {str(b): m for b, m in (plan.models or {}).items()}}),
    )
    return ResultSet(study=study.model_dump(mode="json"), steps=list(outcome.steps), provenance=provenance, summary=_plain(summary),
                     checks=checks, assumptions=_assumptions(mesh, study, materials, plan, outcome, share, provenance))


# ------------------------------------------------------------------------------------------ the run
def run_explicit_study(
    mesh: Mesh,
    study: StudySpec,
    materials: dict[int, Material],
    *,
    progress: ProgressFn | None = None,
    cancel: Any = None,
    temperatures: Mapping[str, np.ndarray] | None = None,
) -> ResultSet:
    """Run a resolved ``dynamic`` or ``quasi_static`` study on the explicit engine and return its ``ResultSet``.

    ``materials`` maps body id to ``Material``. ``progress(fraction, message)`` is called a few times a second;
    ``cancel`` is a callable that returns true or raises ``JobCancelled``, or an event with ``is_set()``.
    ``temperatures`` holds, by result id, the nodal temperatures in K (one per node of this mesh) of the stored results
    that loads of kind ``temperature_result`` name.
    Raises ``NotSupportedError`` for a study this engine cannot run and ``InputError`` for one that is wrong on
    any engine (see ``supported``); ``SolverError`` with ``partial`` (the ``ResultSet`` so far) when the run stops
    before the end of the event; ``JobCancelled``, with ``partial`` too, when it is cancelled.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    if not is_resolved(study):
        raise InputError("the study still has selectors that are not resolved to ids", code="study_not_resolved",
                         hint="resolve it against the geometry first: fea.core.study.resolve_study")
    started, t0 = _now(), time.perf_counter()
    plan = plan_study(study, mesh, materials)
    if plan.problems:
        wrong = [p for p in plan.problems if p.setup_error]
        first = (wrong or plan.problems)[0]
        reasons = "; ".join(p.reason for p in plan.problems)
        details = {"reasons": [p.reason for p in plan.problems], "codes": [p.code for p in plan.problems]}
        if wrong:
            raise InputError(f"the study cannot run: {reasons}", code=first.code, hint=first.hint or None, details=details)
        raise NotSupportedError(
            f"the explicit engine does not cover this study: {reasons}",
            code=first.code if len(plan.problems) == 1 else "explicit_study_not_supported",
            hint=first.hint or "change the study as the message says, or use backend 'ccx'", details=details)
    stop = _cancel_fn(cancel)
    if stop is not None and stop():
        raise JobCancelled("the run was cancelled before it started")
    if plan.parts is not None and len(plan.parts) > 1 and not plan.contact:
        log.warning("explicit study '%s': the mesh is in %d parts that share no nodes; without contact they pass through each other",
                    study.name, len(plan.parts))
    if progress is not None:
        progress(0.0, "assembling loads and supports")
    loads = nodal_loads(mesh, study, materials, plan)
    options = explicit_options(study, plan)
    setup_time = time.perf_counter() - t0

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(PROGRESS_SETUP + (PROGRESS_SOLVE_END - PROGRESS_SETUP) * float(fraction), message)

    try:
        outcome = run_explicit(
            mesh, materials, duration=plan.duration, f_ext=loads or None, fixed_dofs=plan.fixed_dofs, prescribed=plan.prescribed or None,
            initial_velocity=plan.initial_velocity, output_interval=plan.output_interval, device=plan.device, dtype=plan.dtype,
            options=options, progress=report, cancel=stop, contact=contact_setup(mesh, study, plan.options),
            pressure=face_pressures(study, plan) or None, moment=face_moments(study, plan) or None,
            thermal=thermal_strains(mesh, study, materials, plan, temperatures) or None, sliding=plan.sliding or None)
    except InputError as exc:
        if exc.code == "initial_penetration":
            raise explain_start_penetration(exc, mesh, study, plan.options) from exc
        raise
    except (SolverError, JobCancelled) as exc:
        if exc.code == "contact_search" and exc.hint:
            exc.hint = explain_missed(exc.hint)
        elif exc.code in ("diverged", "energy_balance") and exc.hint:
            exc.hint = explain_divergence(exc.hint, plan.options)
        partial = getattr(exc, "partial", None)
        if isinstance(partial, ExplicitResult):
            exc.explicit_result = partial
            exc.partial = _result(mesh, study, materials, plan, partial, started=started, t0=t0, setup_time=setup_time, stop=exc)
            exc.details["completed"] = False
            exc.details["time_reached"] = float(partial.time_reached)
        raise
    if progress is not None:
        progress(PROGRESS_SOLVE_END, "building the result")
    return _result(mesh, study, materials, plan, outcome, started=started, t0=t0, setup_time=setup_time)
