"""In-house heat conduction studies on TET10 meshes: steady state and transients.

In time the temperatures are integrated with backward Euler, or with BDF2 (second order) when
``solver.extra["heat_time_scheme"]`` asks for it; the steps are equal, or follow the solution with
``solver.extra["adaptive_time_step"]``.

Both go through ``fea.fem.thermal``. The runner takes a ``fea.studies.inhouse.Run`` and returns an ``Output``
with temperature, nodal heat flux and the heat the fixed temperatures put in, plus the heat balance check.

``run_transient_thermal_stress`` is the thermal stress study in time: the same temperatures, and at every kept
time the stress they cause (``fea.fem.thermoelastic.solve_transient_thermal_stress``).
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

import numpy as np

from fea.core.errors import InputError, NotSupportedError
from fea.core.results import Check, ResultStep
from fea.studies.inhouse import (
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

#: Transient: every step is kept in memory while steps times nodes stays below this; above it only the stored times
#: are kept. The heat balance of the last step is made either way, from the rate the time stepping keeps.
TRANSIENT_HISTORY_VALUES = 200_000_000


def run_thermal(run: Run) -> Output:
    """Steady or transient heat conduction of a resolved thermal study."""
    from fea.fem import thermal

    mesh, study = run.mesh, run.study
    points = run.rule["conductivity"]
    transient = bool(study.thermal_options.transient)
    scheme = None
    if transient:
        _check_transient(study)
        scheme = _time_scheme(run)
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
            steps, checks, summary = _transient(run, thermal, system, capacity, solver, scheme)
        else:
            steps, checks, summary = _steady(run, thermal, system, solver)
    finally:
        solver.close()
    for text in system.notes:
        run.note(f"thermal: {text}")
    run.info["thermal"] = {
        "nonlinear": bool(system.nonlinear), "n_fixed_temperatures": int(np.size(system.fixed)),
        **{k: v for k, v in system.stats.items() if isinstance(v, (bool, int, float))},
    }
    return Output(steps, [solver_check(solver), *checks], summary, solver, mesh.n_nodes)


def _check_transient(study: Any) -> None:
    options = study.transient
    if options is None:
        raise InputError(
            "the study asks for a transient thermal run and gives no time options", code="missing_transient",
            hint="set transient=TransientOptions(duration=..., initial_increment=...) on the study",
        )
    if options.scheme != "implicit":
        raise NotSupportedError(
            "transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)",
            code="explicit_thermal", hint="set transient.scheme to 'implicit'",
        )


def _time_scheme(run: Run) -> str:
    """The scheme the temperatures are integrated with (``solver.extra["heat_time_scheme"]``); one that is not built is
    refused by name, before anything is assembled."""
    from fea.fem import thermal

    scheme = thermal.check_time_scheme(run.option("heat_time_scheme"))
    if scheme == thermal.BDF2:
        run.note(f"the temperatures are integrated in time with BDF2, second order: the error falls by four when the time step is "
                 "halved, as long as no power jumps between two step ends. A jump of a power on a step end keeps the order (the "
                 "step that ends there takes the power from before the jump, and the scheme starts again after it); one between "
                 "two step ends reaches the model as if it fell halfway between them, and with equal steps the error is first "
                 f"order there. The first {thermal.BDF2_START_STEPS} steps, and those after such a jump, are backward Euler. A part "
                 "of the solution whose own time constant is near the time step can pass the value it is heading for, by up to "
                 "0.8 % of its change after a sudden start or a jump of a power on a step end, and 2.2 % after a jump between two "
                 "step ends. Those are the figures of one such part: a temperature is a sum of parts, and with steps of two to "
                 "three time constants of the slowest one the corner between hot walls went above them by 1.0 % of their jump "
                 "(one wall), 1.2 % (two) and 1.4 % (three); backward Euler, the default, never does")
    return scheme


def _adaptive_tolerance(run: Run, scheme: str = "backward_euler") -> float | None:
    """The tolerance of a time step that adapts, or None for equal steps (``solver.extra["adaptive_time_step"]``)."""
    if not run.option("adaptive_time_step"):
        return None
    tolerance = float(run.option("time_step_tolerance"))
    order = ("the scheme is backward Euler, first order, so a tighter tolerance costs steps as the square root does"
             if scheme == "backward_euler" else "the scheme is BDF2, second order, so a tighter tolerance costs steps as the cube root does")
    run.note(f"the time step adapts: a step may add an error of {tolerance:g} of the largest temperature change so far; {order}")
    return tolerance


def _scheme_summary(result: Any) -> dict[str, Any]:
    """What a run with another scheme than backward Euler adds to the summary."""
    scheme = str(result.stats["scheme"])
    return {} if scheme == "backward_euler" else {"time_scheme": scheme}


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
    return {
        "heat_in": float(balance.power_in), "heat_out": float(balance.power_out), "heat_stored_rate": float(balance.stored),
        "heat_imbalance_relative": float(balance.relative),
        "heat_by_condition": [{"kind": e["kind"], "index": int(e["index"]), "ids": [int(i) for i in e["ids"]],
                               "power": float(e["power"])} for e in balance.by_condition],
    }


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
                      meta={"heat_in": float(balance.power_in), "heat_out": float(balance.power_out)})
    summary = {**_temperature_summary(run.mesh, temperature, fields["heat_flux"]), **_balance_summary(balance),
               "transient": False}
    return [step], [heat_balance_check(system, temperature, balance)], summary


def _transient(run: Run, thermal: Any, system: Any, capacity: Any, solver: StudySolver,
               scheme: str) -> tuple[list[ResultStep], list[Check], dict[str, Any]]:
    mesh, study = run.mesh, run.study
    options = study.transient
    dt, n_steps = thermal.transient_steps(options.duration, options.initial_increment)
    every = 1 if options.output_interval is None else max(1, int(round(options.output_interval / dt)))
    tolerance = _adaptive_tolerance(run, scheme)
    keep_all = tolerance is None and (n_steps + 1) * mesh.n_nodes <= TRANSIENT_HISTORY_VALUES
    if tolerance is None:
        run.stage(0.2, f"time stepping: {n_steps} steps of {dt:.6g} s")
    else:
        run.stage(0.2, f"time stepping: the step adapts, from {dt:.6g} s")
    with run.timed("solve"):
        if tolerance is None:
            result = thermal.solve_transient(
                system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
                dt=options.initial_increment, output_every=1 if keep_all else every, solve=solver.solve, scheme=scheme,
            )
        else:
            result = thermal.solve_transient_adaptive(
                system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
                first_step=options.initial_increment, output_interval=options.output_interval, tolerance=tolerance,
                solve=solver.solve, max_stored_values=TRANSIENT_HISTORY_VALUES, scheme=scheme,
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
                                    meta={"time_step": float(own), **result.jump_meta(k)}))
        last = result.temperatures[-1]
        # with the rate of the last step as the scheme has it, whatever was stored of the steps before
        # and with the powers as that step took them (a BDF2 step that ends on a jump of a power: from before the jump)
        balance = thermal.heat_balance(result.system_at(system), last, capacity=capacity, rate=result.final_rate)
        check = heat_balance_check(system, last, balance)
        extra = _balance_summary(balance)
    for text in result.notes:
        run.note(f"thermal transient: {text}")
    run.info["transient"] = {
        "scheme": scheme, "time_step": float(result.dt), "n_steps": int(result.n_steps),
        "output_every": every if tolerance is None else None, "adaptive_time_step": tolerance is not None,
        **{k: v for k, v in result.stats.items() if isinstance(v, (bool, int, float))},
    }
    used = used_nodes(run.mesh)
    temperatures = np.stack([s.node_fields["temperature"] for s in steps])[:, used]
    summary = {
        **_temperature_summary(run.mesh, last, steps[-1].node_fields["heat_flux"]), **extra,
        "transient": True, "time_step": float(result.dt), "n_steps": int(result.n_steps),
        "times": [float(s.value) for s in steps], "end_time": float(result.times[-1]), **_adaptive_summary(result),
        **_scheme_summary(result),
    }
    put_peak(summary, "max_temperature_over_time", temperatures, what="the temperature over the kept steps")
    put_peak(summary, "min_temperature_over_time", temperatures, what="the temperature over the kept steps", lowest=True)
    return steps, [check], summary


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
    """Temperatures in time (backward Euler or BDF2) and, at every kept time, the static stress they and the loads cause.

    Each kept time is a ``time`` step with the fields of a thermal stress result. The response is static: no mass
    enters, which holds while the temperatures change slowly against the periods of the part. The stress error is
    estimated for the last time; the headline peaks are the largest over the kept times.
    """
    from fea.fem import thermal
    from fea.fem.thermoelastic import solve_transient_thermal_stress
    from fea.studies.inhouse_structural import _reaction_summary, _stress_error, _stress_summary

    mesh, study = run.mesh, run.study
    _check_transient(study)
    scheme = _time_scheme(run)
    options = study.transient
    points, conductivity, capacity = run.rule["stiffness"], run.rule["conductivity"], run.rule["capacity"]
    run.info["integration_points"] = {"stiffness": points, "conductivity": conductivity, "capacity": capacity,
                                      "thermal_load": points}
    dt, n_steps = thermal.transient_steps(options.duration, options.initial_increment)
    every = 1 if options.output_interval is None else max(1, int(round(options.output_interval / dt)))
    tolerance = _adaptive_tolerance(run, scheme)
    keep_all = tolerance is None and (n_steps + 1) * mesh.n_nodes <= TRANSIENT_HISTORY_VALUES
    how = f"{n_steps} steps of {dt:.6g} s" if tolerance is None else f"the step adapts, from {dt:.6g} s"
    run.stage(0.0, f"time stepping: {how}, then the stress of every kept time")
    solver = StudySolver(run)
    try:
        with run.timed("chain"):
            solution = solve_transient_thermal_stress(
                mesh, study, run.materials, solve=solver.solve, output_every=every, keep_all_temperatures=keep_all,
                time_tolerance=tolerance, time_scheme=scheme, max_stored_values=TRANSIENT_HISTORY_VALUES,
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
        "times": times, "end_time": times[-1], **_adaptive_summary(heat), **_scheme_summary(heat),
    }
    used = used_nodes(mesh)
    put_peak(summary, "min_temperature", last.temperature, used=used, what="the temperature", lowest=True)
    put_peak(summary, "max_temperature", last.temperature, used=used, what="the temperature")
    temperatures = np.stack([s.temperature for s in states])[:, used]
    put_peak(summary, "max_temperature_over_time", temperatures, what="the temperature over the kept steps")
    put_peak(summary, "min_temperature_over_time", temperatures, what="the temperature over the kept steps", lowest=True)
    # with the rate of the last step as the scheme has it, whatever was stored of the steps before
    # and with the powers as that step took them (a BDF2 step that ends on a jump of a power: from before the jump)
    balance = thermal.heat_balance(heat.system_at(solution.thermal_system), last.temperature, capacity=solution.capacity,
                                   rate=heat.final_rate)
    checks.append(heat_balance_check(solution.thermal_system, last.temperature, balance))
    summary.update(_balance_summary(balance))
    run.info["transient"] = {
        "scheme": scheme, "response": "static", "time_step": float(solution.dt),
        "n_steps": int(solution.n_steps), "output_every": every if tolerance is None else None,
        "adaptive_time_step": tolerance is not None,
        **{k: v for k, v in heat.stats.items() if isinstance(v, (bool, int, float))},
    }
    return Output(steps, checks, summary, solver, mesh.n_dof)
