"""In-house heat conduction studies on TET10 meshes: steady state and backward-Euler transients.

Both go through ``fea.fem.thermal``. The runner takes a ``fea.studies.inhouse.Run`` and returns an ``Output``
with temperature, nodal heat flux and the heat the fixed temperatures put in, plus the heat balance check.

A contact of the study between faces that share no nodes passes heat across (``fea.fem.thermal_contact``). Each step
then lists its contacts with the heat that crosses (``meta["contacts"]``), a check reports them, and the result's
assumptions say what was assumed: the conductance, perfect contact for a bonded one, and the area that found a partner.

Parts of the mesh that share no nodes exchange heat through those contacts alone. A check says so (``separate_parts``),
and warns where two parts lie against each other with no contact and when parts are left that exchange no heat.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from fea.core.errors import InputError, NotSupportedError
from fea.core.results import Assumption, Check, ResultStep
from fea.studies.inhouse import (
    CHECK_HEAT_BALANCE,
    Output,
    Run,
    StudySolver,
    heat_balance_check,
    put_peak,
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
    run.info["assembly_device"] = "cpu"
    run.note("thermal matrices are assembled on the CPU; fixed temperatures are eliminated inside the solve stage")
    run.stage(0.0, "assembling the conduction system")
    with run.timed("assemble"):
        system = thermal.assemble_thermal(mesh, study, run.materials, rule_points=points, **run.thermal_surface())
        capacity = thermal.assemble_capacity(mesh, run.materials, rule_points=run.rule["capacity"]) if transient else None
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
    keep_all = (n_steps + 1) * mesh.n_nodes <= TRANSIENT_HISTORY_VALUES
    run.stage(0.2, f"time stepping: {n_steps} steps of {dt:.6g} s")
    with run.timed("solve"):
        result = thermal.solve_transient(
            system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
            dt=options.initial_increment, output_every=1 if keep_all else every, solve=solver.solve,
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
            steps.append(ResultStep(index=len(steps), kind="time", value=time_value, label=f"time {time_value:.6g} s",
                                    node_fields=_fields(run, thermal, system, temperature, reaction),
                                    meta={"time_step": float(result.dt), **_contact_meta(system, temperature)}))
        last = result.temperatures[-1]
        if keep_all and stored >= 2:
            rate = (last - result.temperatures[-2]) / result.dt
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
        "output_every": every, **{k: v for k, v in result.stats.items() if isinstance(v, (bool, int, float))},
    }
    used = used_nodes(run.mesh)
    temperatures = np.stack([s.node_fields["temperature"] for s in steps])[:, used]
    summary = {
        **_temperature_summary(run.mesh, last, steps[-1].node_fields["heat_flux"]), **extra,
        "transient": True, "time_step": float(result.dt), "n_steps": int(result.n_steps),
        "times": [float(s.value) for s in steps], "end_time": float(result.times[-1]),
    }
    put_peak(summary, "max_temperature_over_time", temperatures, what="the temperature over the kept steps")
    put_peak(summary, "min_temperature_over_time", temperatures, what="the temperature over the kept steps", lowest=True)
    return steps, [check, *_contact_checks(system, last, " at the end of the run")], summary
