"""In-house heat conduction studies on TET10 meshes: steady state and backward-Euler transients.

Both go through ``fea.fem.thermal``. The runner takes a ``fea.studies.inhouse.Run`` and returns an ``Output``
with temperature, nodal heat flux and the heat the fixed temperatures put in, plus the heat balance check.

A contact of the study between faces that share no nodes passes heat across (``fea.fem.thermal_contact``). Each step
then lists its contacts with the heat that crosses (``meta["contacts"]``), a check reports them, and the result's
assumptions say what was assumed: the conductance, perfect contact for a bonded one, and the area that found a partner.

Parts of the mesh that share no nodes exchange heat through those contacts alone. A check says so (``separate_parts``),
and warns where two parts lie against each other with no contact and when parts are left that exchange no heat.

``run_transient_thermal_stress`` is the thermal stress study in time: the same temperatures, and at every kept
time the stress they cause (``fea.fem.thermoelastic.solve_transient_thermal_stress``).
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

import numpy as np

from fea.core.errors import InputError, NotSupportedError
from fea.core.results import Assumption, Check, ResultStep
from fea.studies.inhouse import (
    CHECK_HEAT_BALANCE,
    PEAKS_WITHHELD,
    Output,
    Run,
    StudySolver,
    assemble,
    equilibrium_check,
    heat_balance_check,
    load_vector,
    note_support_facts,
    put_peak,
    restraint_check,
    solver_check,
    used_nodes,
)

log = logging.getLogger(__name__)

#: Transient: every step is kept in memory while steps times nodes stays below this, so the heat balance of the
#: last step can be closed exactly; above it only the stored times are kept and that check is not made.
TRANSIENT_HISTORY_VALUES = 200_000_000


def run_thermal(run: Run) -> Output:
    """Steady or transient heat conduction of a resolved thermal study."""
    from fea.fem import thermal

    mesh, study = run.mesh, run.study
    points = run.rule["conductivity"]
    transient = bool(study.thermal_options.transient)
    if transient:
        _check_transient(study)
    run.note("fixed temperatures are eliminated inside the solve stage; the terms of faces (film, radiation, heat flux) are "
             "assembled on the CPU")
    run.stage(0.0, "assembling the conduction system")
    with run.timed("assemble"):
        conductivity = assemble(run, "conductivity")
        capacity = assemble(run, "capacity") if transient else None
        system = thermal.assemble_thermal(mesh, study, run.materials, rule_points=points, conductivity=conductivity,
                                          **run.thermal_surface())
    run.release_gpu()
    solver = StudySolver(run)
    try:
        if transient:
            steps, checks, summary = _transient(run, thermal, system, capacity, solver)
        else:
            steps, checks, summary = _steady(run, thermal, system, solver)
    finally:
        solver.close()
    for text in system.notes:
        run.note(f"thermal: {text}")
    parts = _parts_check(mesh, system)
    if parts is not None:
        checks = [*checks, parts]
    run.info["thermal"] = {
        "nonlinear": bool(system.nonlinear), "n_fixed_temperatures": int(np.size(system.fixed)),
        **{k: v for k, v in system.stats.items() if isinstance(v, (bool, int, float))},
    }
    return Output(steps, [solver_check(solver), *checks], summary, solver, mesh.n_nodes, **_statements(system, parts))


def _check_transient(study: Any) -> None:
    options = study.transient
    if options is None:
        raise InputError(
            "the study asks for a transient thermal run and gives no time options", code="missing_transient",
            hint="set transient=TransientOptions(duration=..., initial_increment=...) on the study",
        )
    if options.scheme != "implicit":
        raise NotSupportedError(
            "transient heat conduction is integrated with backward Euler (implicit) only",
            code="explicit_thermal", hint="set transient.scheme to 'implicit'",
        )


def _parts_check(mesh: Any, system: Any) -> Check | None:
    """The check on parts of the mesh that share no nodes; None when the mesh is one part."""
    from fea.fem.thermal_contact import parts_check

    return parts_check(mesh, system.contacts)


def _statements(system: Any, parts: Check | None) -> dict[str, Any]:
    """What was assumed about the heat between parts, as keywords of ``Output``; nothing for one mesh without contacts.

    When the check on separate parts warns, some of them exchange no heat: the general remark that touching bodies
    conduct heat perfectly is withdrawn, and what the check found is stated in its place.
    """
    from fea.fem.thermal_contact import statements

    out: dict[str, Any] = {}
    rows = []
    if parts is not None and parts.status == "warn":
        rows.append(Assumption(text=parts.message, source="engine", topic="contact"))
        out["withdrawn"] = ["perfect_thermal_contact"]
    rows += statements(system.contacts)
    if rows:
        out["assumptions"] = rows
    return out


def _contact_meta(system: Any, temperature: np.ndarray) -> dict[str, Any]:
    """The contacts that pass heat as a step's ``meta`` holds them, with the heat that crosses each at these temperatures."""
    if not system.contacts:
        return {}
    from fea.fem.thermal_contact import step_meta

    return step_meta(system.contacts, temperature)


def _contact_checks(system: Any, temperature: np.ndarray, when: str = "") -> list[Check]:
    if not system.contacts:
        return []
    from fea.fem.thermal_contact import contact_check

    return [contact_check(system.contacts, temperature, when)]


def _adaptive_tolerance(run: Run) -> float | None:
    """The tolerance of a time step that adapts, or None for equal steps (``solver.extra["adaptive_time_step"]``)."""
    if not run.option("adaptive_time_step"):
        return None
    tolerance = float(run.option("time_step_tolerance"))
    run.note(f"the time step adapts: a step may add an error of {tolerance:g} of the largest temperature change so far; "
             "the scheme is backward Euler, first order, so a tighter tolerance costs steps as the square root does")
    return tolerance


def _adaptive_summary(result: Any) -> dict[str, Any]:
    """What a run with an adaptive step adds to the summary; ``time_step`` there is its last step."""
    if result.steps is None:
        return {}
    stats = result.stats
    return {"adaptive_time_step": True, "time_step_tolerance": float(stats["tolerance"]),
            "shortest_time_step": float(stats["shortest_step"]), "longest_time_step": float(stats["longest_step"]),
            "time_steps_taken_again": int(stats["rejected_steps"]),
            "time_steps_over_tolerance": int(stats["steps_over_tolerance"])}


def _fields(run: Run, thermal: Any, system: Any, temperature: np.ndarray, reaction: np.ndarray | None) -> dict[str, np.ndarray]:
    fields = {
        "temperature": temperature,
        "heat_flux": thermal.heat_flux_nodal(run.mesh, run.materials, temperature, rule_points=run.rule["conductivity"]),
    }
    if reaction is not None:
        fields["reaction_heat"] = reaction
    return fields


def _reaction_heat(thermal: Any, system: Any, temperature: np.ndarray) -> np.ndarray | None:
    """Heat (W) the fixed temperatures put in at each node; None when the thermal engine does not offer it."""
    offered = getattr(thermal, "reaction_heat", None)
    return None if offered is None else offered(system, temperature)


def _balance_summary(balance: Any) -> dict[str, Any]:
    out = {
        "heat_in": float(balance.power_in), "heat_out": float(balance.power_out), "heat_stored_rate": float(balance.stored),
        "heat_imbalance_relative": float(balance.relative),
        "heat_by_condition": [{"kind": e["kind"], "index": int(e["index"]), "ids": [int(i) for i in e["ids"]],
                               "power": float(e["power"])} for e in balance.by_condition],
    }
    if balance.by_contact:  # heat that stays inside the model: from faces_a to faces_b of each contact, W
        out["heat_by_contact"] = [{"contact": int(e["index"]), "faces_a": [int(i) for i in e["faces_a"]],
                                   "faces_b": [int(i) for i in e["faces_b"]], "heat": float(e["power"])} for e in balance.by_contact]
    return out


def _temperature_summary(mesh: Any, temperature: np.ndarray, flux: np.ndarray) -> dict[str, Any]:
    """Headline peaks; one that would be taken over a field with NaN in it is None, with the reason beside it."""
    used = used_nodes(mesh)
    out: dict[str, Any] = {}
    put_peak(out, "max_temperature", temperature, used=used, at="max_temperature_node", what="the temperature")
    put_peak(out, "min_temperature", temperature, used=used, at="min_temperature_node", what="the temperature",
             lowest=True)
    put_peak(out, "max_heat_flux", np.linalg.norm(flux, axis=1), used=used, at="max_heat_flux_node",
             what="the heat flux")
    return out


def _steady(run: Run, thermal: Any, system: Any, solver: StudySolver) -> tuple[list[ResultStep], list[Check], dict[str, Any]]:
    run.stage(0.3, f"solving {system.n} temperatures")
    with run.timed("solve"):
        temperature = thermal.solve_steady(system, solve=solver.solve)
    solver.close()
    run.stage(0.8, "recovering heat flux and heat balance")
    with run.timed("recover"):
        fields = _fields(run, thermal, system, temperature, _reaction_heat(thermal, system, temperature))
        balance = thermal.heat_balance(system, temperature)
    step = ResultStep(index=0, kind="thermal", value=1.0, label="steady temperature", node_fields=fields,
                      meta={"heat_in": float(balance.power_in), "heat_out": float(balance.power_out), **_contact_meta(system, temperature)})
    summary = {**_temperature_summary(run.mesh, temperature, fields["heat_flux"]), **_balance_summary(balance),
               "transient": False}
    return [step], [heat_balance_check(system, temperature, balance), *_contact_checks(system, temperature)], summary


def _transient(run: Run, thermal: Any, system: Any, capacity: Any,
               solver: StudySolver) -> tuple[list[ResultStep], list[Check], dict[str, Any]]:
    mesh, study = run.mesh, run.study
    options = study.transient
    dt, n_steps = thermal.transient_steps(options.duration, options.initial_increment)
    every = 1 if options.output_interval is None else max(1, int(round(options.output_interval / dt)))
    tolerance = _adaptive_tolerance(run)
    keep_all = tolerance is None and (n_steps + 1) * mesh.n_nodes <= TRANSIENT_HISTORY_VALUES
    if tolerance is None:
        run.stage(0.2, f"time stepping: {n_steps} steps of {dt:.6g} s")
    else:
        run.stage(0.2, f"time stepping: the step adapts, from {dt:.6g} s")
    with run.timed("solve"):
        if tolerance is None:
            result = thermal.solve_transient(
                system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
                dt=options.initial_increment, output_every=1 if keep_all else every, solve=solver.solve,
            )
        else:
            result = thermal.solve_transient_adaptive(
                system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
                first_step=options.initial_increment, output_interval=options.output_interval, tolerance=tolerance,
                solve=solver.solve, max_stored_values=TRANSIENT_HISTORY_VALUES,
            )
    solver.close()
    stored = len(result.times)
    if keep_all:  # every step is in memory: hand back the times that were asked for
        picks = [0] + [k for k in range(1, stored) if k % every == 0 or k == stored - 1]
    else:
        picks = list(range(stored))

    run.stage(0.8, "recovering heat flux and heat balance")
    steps: list[ResultStep] = []
    with run.timed("recover"):
        for k in picks:
            temperature = result.temperatures[k]
            reaction = result.reaction_heat(k) if result.fixed is not None and result.fixed_heat is not None else None
            time_value = float(result.times[k])
            own = result.dt if result.steps is None or k == 0 else result.steps[k]  # adaptive: the step that ended here
            steps.append(ResultStep(index=len(steps), kind="time", value=time_value, label=f"time {time_value:.6g} s",
                                    node_fields=_fields(run, thermal, system, temperature, reaction),
                                    meta={"time_step": float(own), **_contact_meta(system, temperature)}))
        last = result.temperatures[-1]
        if result.final_rate is not None or (keep_all and stored >= 2):
            rate = result.final_rate if result.final_rate is not None else (last - result.temperatures[-2]) / result.dt
            balance = thermal.heat_balance(system, last, capacity=capacity, rate=rate, time=float(result.times[-1]))
            check = heat_balance_check(system, last, balance)
            extra = _balance_summary(balance)
        else:
            check = Check(
                name=CHECK_HEAT_BALANCE, status="info",
                message="The heat balance of the last time step was not made: the step before it was not kept "
                        f"(more than {TRANSIENT_HISTORY_VALUES} stored values).",
            )
            extra = {}
    for text in result.notes:
        run.note(f"thermal transient: {text}")
    run.info["transient"] = {
        "scheme": "backward_euler", "time_step": float(result.dt), "n_steps": int(result.n_steps),
        "output_every": every if tolerance is None else None, "adaptive_time_step": tolerance is not None,
        **{k: v for k, v in result.stats.items() if isinstance(v, (bool, int, float))},
    }
    used = used_nodes(run.mesh)
    temperatures = np.stack([s.node_fields["temperature"] for s in steps])[:, used]
    summary = {
        **_temperature_summary(run.mesh, last, steps[-1].node_fields["heat_flux"]), **extra,
        "transient": True, "time_step": float(result.dt), "n_steps": int(result.n_steps),
        "times": [float(s.value) for s in steps], "end_time": float(result.times[-1]), **_adaptive_summary(result),
    }
    put_peak(summary, "max_temperature_over_time", temperatures, what="the temperature over the kept steps")
    put_peak(summary, "min_temperature_over_time", temperatures, what="the temperature over the kept steps", lowest=True)
    return steps, [check, *_contact_checks(system, last, " at the end of the run")], summary


# ---------------------------------------------------------------------------------------------------
# Thermal stress in time
# ---------------------------------------------------------------------------------------------------

#: Headline peaks of a thermal stress run in time, each with the entry that says where it sits.
_PEAKS = {"max_displacement": "max_displacement_node", "max_von_mises": "max_von_mises_node",
          "max_von_mises_ip": "max_von_mises_ip_element"}


def _peaks_over_time(per_time: list[dict[str, Any]], times: list[float]) -> dict[str, Any]:
    """The largest of each headline peak over the kept times, where it sits and when (``<name>_time``).

    A peak that was withheld at one of the times (a field with NaN in it) is withheld here too, with that reason.
    """
    out: dict[str, Any] = {}
    for name, where in _PEAKS.items():
        values = [one.get(name) for one in per_time]
        holes = [k for k, value in enumerate(values) if value is None]
        k = holes[0] if holes else int(np.argmax(values))
        out[name], out[where], out[f"{name}_time"] = values[k], per_time[k].get(where), times[k]
        if holes:
            reason = (per_time[k].get(PEAKS_WITHHELD) or {}).get(name)
            if reason is not None:
                out.setdefault(PEAKS_WITHHELD, {})[name] = reason
    return out


def chain_matrix(run: Run, kind: str):
    """One element matrix of the run for the thermal stress chain, from the run's assembly device.

    The chain solves between its assemblies (temperatures first, then displacements), and a solve may need the card:
    the GPU is freed after the last matrix in front of each solve.
    """
    matrix = assemble(run, kind)
    in_time = bool(run.study.thermal_options.transient) and run.temperature is None
    if kind in ("capacity" if in_time else "conductivity", "stiffness"):
        run.release_gpu()
    return matrix


def run_transient_thermal_stress(run: Run) -> Output:
    """Temperatures in time (backward Euler) and, at every kept time, the static stress they and the loads cause.

    Each kept time is a ``time`` step with the fields of a thermal stress result. The response is static: no mass
    enters, which holds while the temperatures change slowly against the periods of the part. The stress error is
    estimated for the last time; the headline peaks are the largest over the kept times.
    """
    from fea.fem import thermal
    from fea.fem.thermoelastic import solve_transient_thermal_stress
    from fea.studies.inhouse_structural import _reaction_summary, _stress_error, _stress_summary

    mesh, study = run.mesh, run.study
    _check_transient(study)
    options = study.transient
    points, conductivity, capacity = run.rule["stiffness"], run.rule["conductivity"], run.rule["capacity"]
    run.info["integration_points"] = {"stiffness": points, "conductivity": conductivity, "capacity": capacity,
                                      "thermal_load": points}
    dt, n_steps = thermal.transient_steps(options.duration, options.initial_increment)
    every = 1 if options.output_interval is None else max(1, int(round(options.output_interval / dt)))
    tolerance = _adaptive_tolerance(run)
    keep_all = tolerance is None and (n_steps + 1) * mesh.n_nodes <= TRANSIENT_HISTORY_VALUES
    how = f"{n_steps} steps of {dt:.6g} s" if tolerance is None else f"the step adapts, from {dt:.6g} s"
    run.stage(0.0, f"time stepping: {how}, then the stress of every kept time")
    solver = StudySolver(run)
    try:
        with run.timed("chain"):
            solution = solve_transient_thermal_stress(
                mesh, study, run.materials, solve=solver.solve, output_every=every, keep_all_temperatures=keep_all,
                time_tolerance=tolerance, max_stored_values=TRANSIENT_HISTORY_VALUES,
                rule_points=points, conductivity_points=conductivity, capacity_points=capacity,
                surface_degree=run.load_degrees["surface"], loads=partial(load_vector, run), matrices=partial(chain_matrix, run))
    finally:
        solver.close()
    linear = sum(r["factor_seconds"] + r["solve_seconds"] for r in solver.records)
    run.timings["solve"] = linear
    run.timings["assemble_constrain_recover"] = max(run.timings.pop("chain") - linear, 0.0)
    run.note("thermal stress in time: the engine runs assembly, supports and recovery as one stage, so they are timed together")
    for text in solution.notes:
        run.note(f"thermal stress in time: {text}")

    states, heat = solution.states, solution.thermal
    times = [float(t) for t in solution.times]
    last = states[-1]
    run.stage(0.85, "estimating the stress error of the last time")
    with run.timed("recover"):
        error, relative_error, stress_checks, _ = _stress_error(run, last.stress_ip)
    steps = solution.result_steps()
    for step, state in zip(steps, states, strict=True):
        step.elem_fields["strain_ip"] = state.strain_ip
    if error is not None:
        steps[-1].elem_fields["stress_error"] = error
    steps[-1].meta["stress_error_relative"] = relative_error

    note_support_facts(run, last.constraints)
    balances = [equilibrium_check(mesh, state.load, state.reaction_force) for state in states]
    worst = int(np.argmax([c.value if c.value is not None else 0.0 for c in balances]))
    balance_check = balances[worst]
    balance_check.message = f"{balance_check.message} Worst of the {len(states)} kept times, at {times[worst]:.6g} s."
    checks = [restraint_check(last.constraints), solver_check(solver), balance_check, *stress_checks]
    summary: dict[str, Any] = {
        **_peaks_over_time([_stress_summary(mesh, s.displacement, s.stress, s.stress_ip) for s in states], times),
        **_reaction_summary(run, last.load, last.reaction_force, last.constraints),
        "temperature_source": "solved", "stress_error_relative": relative_error, "n_free": last.constraints.n_free,
        "transient": True, "response": "static", "time_step": float(solution.dt), "n_steps": int(solution.n_steps),
        "times": times, "end_time": times[-1], **_adaptive_summary(heat),
    }
    used = used_nodes(mesh)
    put_peak(summary, "min_temperature", last.temperature, used=used, what="the temperature", lowest=True)
    put_peak(summary, "max_temperature", last.temperature, used=used, what="the temperature")
    temperatures = np.stack([s.temperature for s in states])[:, used]
    put_peak(summary, "max_temperature_over_time", temperatures, what="the temperature over the kept steps")
    put_peak(summary, "min_temperature_over_time", temperatures, what="the temperature over the kept steps", lowest=True)
    if heat.final_rate is not None or (keep_all and len(heat.times) >= 2):
        rate = heat.final_rate if heat.final_rate is not None else (heat.temperatures[-1] - heat.temperatures[-2]) / heat.dt
        balance = thermal.heat_balance(solution.thermal_system, last.temperature, capacity=solution.capacity, rate=rate,
                                       time=times[-1])
        checks.append(heat_balance_check(solution.thermal_system, last.temperature, balance))
        summary.update(_balance_summary(balance))
    else:
        checks.append(Check(
            name=CHECK_HEAT_BALANCE, status="info",
            message="The heat balance of the last time step was not made: the step before it was not kept "
                    f"(more than {TRANSIENT_HISTORY_VALUES} stored values).",
        ))
    run.info["transient"] = {
        "scheme": "backward_euler", "response": "static", "time_step": float(solution.dt),
        "n_steps": int(solution.n_steps), "output_every": every if tolerance is None else None,
        "adaptive_time_step": tolerance is not None,
        **{k: v for k, v in heat.stats.items() if isinstance(v, (bool, int, float))},
    }
    return Output(steps, checks, summary, solver, mesh.n_dof)
