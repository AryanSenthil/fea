"""An electronics cooling study in time: conduction stepped by backward Euler, with films that follow the surface temperatures.

The model is that of the steady study (``fea.cooling.study``): conduction in the parts and, on every cooled face, a film
coefficient from a published correlation at the face's mean temperature, with radiation where the study has it. Here the
part starts at one temperature and the heat it stores is counted. Two things are assumed on top of the steady model:

* The films are quasi-steady. A correlation gives the film of a face whose flow has settled. In time it is evaluated at
  the momentary temperature of the face, as if the fluid adjusted at once: the time the flow needs to build up after a
  change, and the heat the fluid itself stores, are left out.
* Inside every time step the films are settled at the temperatures of the end of that step
  (``fea.cooling.coupling.march_film``). The answer is then the backward-Euler solution of conduction and films
  together: first order in the time step, and stable for any step.

The result has one step per stored time. Each holds the film records, the heat balance of its time step, and the heat put
in, given off and stored up to then; the summary holds the last state and the totals of the run. A fixed temperature
holds from the start, as in a transient thermal study: its nodes are at it at t = 0, and the heat that jump would take
is not in these books. Heat that crosses a contact between parts that are meshed apart stays inside the model: each
step lists it (``contacts``), and it is in none of the sums.

The band the film uncertainties leave is followed beside the run: two more histories from the same start, each time
step taken with the films of the run moved to the low or to the high end of their uncertainty. As in the steady study the
films are those of the run itself, not evaluated again at the temperatures of these two histories, so a long run ends at
the band of the steady study.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from fea.cooling.coupling import FilmIteration, StudyThermalSolve, StudyThermalStep, march_film
from fea.cooling.fluids import fluid_state
from fea.cooling.model import CoolingConditions, Environment, FilmResult
from fea.cooling.study import (
    BAND_SHARE_WARN,
    Apart,
    Solved,
    _face_records,
    _film_check,
    _scaled,
    environment_record,
    heat_record,
)
from fea.core.geometry import GeometryModel
from fea.core.results import Assumption, Check, ResultStep

#: Where the progress stands when the march in time begins and when it ends.
MARCH_BEGINS_AT, MARCH_ENDS_AT = 0.1, 0.75
#: The heat and the energy that a step and the summary add up, as their keys are ended.
CHANNELS = ("in", "out", "stored", "by_convection", "by_radiation")


@dataclass
class _Stored:
    """One stored time of the march."""

    time: float  # s
    temperature: np.ndarray  # K
    reaction: np.ndarray | None  # W at the nodes with a fixed temperature; None at the start, where no step ends
    cooling: CoolingConditions  # the films the time step ended with
    surface: dict[int, float]  # K, mean of every cooled face
    leaving: dict[int, tuple[float, float]]  # W per face: convection, radiation
    history: list[float]  # K, change of the face temperatures in each film update of the time step
    heat: dict[str, Any] | None  # heat balance of the time step; None at the start
    energy: dict[str, float]  # J up to this time


def _least_sure(states: Iterable[CoolingConditions], environment: Environment) -> dict[int, FilmResult]:
    """Per face, the film of the stored time at which it was least sure: outside the published range first, then the
    largest stated uncertainty. The check on the correlations then covers the whole run."""
    def doubt(film: FilmResult) -> tuple[bool, float]:
        outside = not all(c.in_range for c in film.correlations)
        return outside or bool(fluid_state(environment.fluid, film.film_temperature, environment.pressure).flags), film.uncertainty

    worst: dict[int, FilmResult] = {}
    for cooling in states:
        for i, film in cooling.films.items():
            if i not in worst or doubt(film) > doubt(worst[i]):
                worst[i] = film
    return worst


def _history_energy(terms: Iterable[Any], dt: float, n_steps: int) -> list[dict[str, Any]]:
    """Energy (J) each power with a load history put in: as the time steps applied it, and as the history asks.

    Backward Euler takes every power at the end of its step, so a ramp is led by half a step and a pulse between two
    time levels is missed. ``fea.fem.thermal.solve_transient`` records the same comparison for its own runs.
    """
    from fea.fem.loads import amplitude_integral, amplitude_value

    ends = dt * np.arange(1, n_steps + 1)
    out = []
    for term in terms:
        power = float(term.f_full.sum())
        factors = np.array([amplitude_value(term.history, t) for t in ends])
        applied, specified = dt * float(factors.sum()), amplitude_integral(term.history, 0.0, float(ends[-1]))
        size = max(dt * float(np.abs(factors).sum()), amplitude_integral(term.history, 0.0, float(ends[-1]), magnitude=True))
        out.append({"index": int(term.index), "kind": term.kind, "amplitude": term.history.name, "applied": power * applied,
                    "specified": power * specified, "relative_error": abs(applied - specified) / size if size > 0.0 else 0.0})
    return out


def _band_check(times: list[float], low: list[float], high: list[float], computed: list[float], air: float) -> Check:
    """Whether the spread the film uncertainties leave in the highest temperature is acceptable, over the stored times.

    The spread is judged where it is widest, against the largest distance the highest temperature has from the fluid
    during the run: late in a cool-down both go to nothing, and their ratio would say nothing.
    """
    spread = [max(h - c, c - lo) for lo, h, c in zip(low, high, computed, strict=True)]
    k = int(np.argmax(spread))
    limit = BAND_SHARE_WARN * max(abs(c - air) for c in computed)
    return Check(
        name="film_uncertainty", status="pass" if spread[k] <= limit else "warn", value=spread[k], limit=limit, unit="K",
        message=f"The film coefficients alone put the highest temperature at the end of the run between {low[-1] - 273.15:.1f} and "
                f"{high[-1] - 273.15:.1f} degC (computed {computed[-1] - 273.15:.1f} degC). The spread is widest at t = {times[k]:.6g} s: "
                f"{low[k] - 273.15:.1f} to {high[k] - 273.15:.1f} degC. Mesh, material and time step errors come on top.",
        details={"max_temperature_low": low[-1], "max_temperature_high": high[-1], "max_temperature": computed[-1],
                 "widest": {"time": times[k], "max_temperature_low": low[k], "max_temperature_high": high[k], "max_temperature": computed[k]}})


def solve_in_time(run: Any, solve: StudyThermalSolve, films: Callable[..., CoolingConditions], options: dict[str, Any],
                  environment: Environment, geometry: GeometryModel, capacity: Any) -> Solved:
    """The history of a cooling study from its start temperature over its time options, for ``run_cooling_study``.

    ``solve`` is the conduction model with the cooled faces, ``films`` gives the conditions at given face temperatures
    and ``options`` are the film options of the run; ``capacity`` is the heat capacity matrix of the mesh [J/K],
    assembled with the conduction system on the run's device. With ``film_band`` two more histories are followed beside the
    run, with every film at the low and at the high end of its uncertainty all the way. It is called inside the solve
    stage of the run.
    """
    from fea.fem import thermal, thermal_contact
    from fea.studies.gates import thermal_balance_gate
    from fea.studies.inhouse import HEAT_ROUNDOFF_FACTOR, heat_round_off

    mesh, study, materials = run.mesh, run.study, run.materials
    time_options = study.transient
    dt, n_steps = thermal.transient_steps(time_options.duration, time_options.initial_increment)
    every = 1 if time_options.output_interval is None else max(1, round(time_options.output_interval / dt))
    banded, tolerance = bool(options["film_band"]), float(options["film_tolerance"])
    how = {"duration": time_options.duration, "dt": time_options.initial_increment, "tolerance": tolerance,
           "max_iterations": options["film_max_iterations"], "relaxation": options["film_relaxation"]}
    if time_options.rayleigh_alpha or time_options.rayleigh_beta:
        run.note("transient.rayleigh_alpha and rayleigh_beta were not used: heat conduction has no motion to damp")
    size = abs(capacity)

    def stored(k: int) -> bool:
        return k % every == 0 or k == n_steps

    step = StudyThermalStep(solve, capacity, study.thermal_options.initial_temperature)
    first = films(step.face_temperatures())
    energy = dict.fromkeys(CHANNELS, 0.0)
    kept = [_Stored(0.0, step.temperature, None, first, step.face_temperatures(), step.heat_leaving(first.conditions), [], None, dict(energy))]
    last: dict[str, Any] = {}
    worst: list[Any] = []  # the heat balance check of the time step that closes worst, and the time it ends at
    beside = dict.fromkeys((1.0, -1.0) if banded else (), step.temperature)  # the two histories of the film band, K
    tops = {side: [float(step.temperature.max())] for side in (0.0, *beside)}  # highest temperature at the stored times

    def after(k: int, settled: FilmIteration) -> None:
        run.stage(MARCH_BEGINS_AT + (MARCH_ENDS_AT - MARCH_BEGINS_AT) * k / n_steps,
                  f"time step {k} of {n_steps}: films settled in {settled.iterations} thermal solve{'s' if settled.iterations > 1 else ''}")
        balance, leaving, temperature = step.heat_balance(), step.heat_leaving(), step.temperature
        heat, given_off, own_off = heat_record(study, balance, leaving)
        heat["stored"] = float(balance.stored)
        for name, power in (("in", balance.power_in), ("out", balance.power_out), ("stored", balance.stored),
                            *((f"by_{kind}", given_off[kind] + own_off[kind]) for kind in given_off)):
            energy[name] += dt * float(power)
        # what rounding alone can leave: the terms that cancel in each row, the stored heat among them
        floor = heat_round_off(step.system, temperature) + HEAT_ROUNDOFF_FACTOR * float(np.finfo(np.float64).eps) * float((size @ np.abs(temperature)).sum()) / dt
        gate = thermal_balance_gate(balance.power_in, balance.power_out, stored_rate=balance.stored, round_off=floor)
        if not worst or (gate.value or 0.0) > (worst[0].value or 0.0):
            worst[:] = [gate, step.time]
        last.update(given_off=given_off, own_off=own_off, heat=heat)
        if banded:
            with Apart(run, "film_band"):
                for side in beside:
                    beside[side] = step.beside(_scaled(settled.cooling, side), beside[side])
        if stored(k):
            kept.append(_Stored(step.time, temperature, step.reaction_heat(), settled.cooling, settled.surface_temperatures, leaving,
                                [float(x) for x in settled.history], heat, dict(energy)))
            for side in tops:
                tops[side].append(float((beside[side] if side else temperature).max()))

    marched = march_film(step, films, on_step=after, **how)
    system = step.system
    low, high = ([float(pick(values)) for values in zip(*tops.values(), strict=True)] for pick in (min, max))

    run.stage(0.8, "recovering heat flux and heat balance")
    steps: list[ResultStep] = []
    flux = np.zeros((mesh.n_nodes, 3))
    with Apart(run, "recover"):
        at_start = np.zeros(mesh.n_nodes)
        at_start[system.fixed] = np.nan  # a temperature imposed as a jump has no finite heat flow at that instant
        for k in kept:
            flux = thermal.heat_flux_nodal(mesh, materials, k.temperature, rule_points=run.rule["conductivity"])
            band = {"max_temperature_low": low[len(steps)], "max_temperature_high": high[len(steps)]} if banded else {}
            steps.append(ResultStep(
                index=len(steps), kind="time", value=k.time, label=f"time {k.time:.6g} s",
                node_fields={"temperature": k.temperature, "heat_flux": flux, "reaction_heat": at_start if k.reaction is None else k.reaction},
                meta={
                    "time_step": dt, "environment": environment_record(environment, k.cooling),
                    "films": _face_records(geometry, k.cooling, k.surface, solve, k.leaving),
                    "film_iterations": len(k.history), "film_history": k.history, "film_tolerance": tolerance,
                    "not_cooled": sorted(k.cooling.skipped), "heat_balance": k.heat, "energy": k.energy, **band,
                    **thermal_contact.step_meta(system.contacts, k.temperature),
                }))

    gate, when = worst
    gate.message += f" Heat stored in the part is counted. This is the time step that closes worst, of {n_steps}: it ends at t = {when:.6g} s."
    gate.details = {**(gate.details or {}), "time": float(when), "time_steps": n_steps}
    states = [k.cooling for k in kept]
    correlations = _film_check(replace(states[-1], films=_least_sure(states, environment)), environment)
    correlations.message += " Each face is judged at the stored time at which its film was least sure."
    checks = [gate, marched.check, correlations]
    if banded:
        checks.append(_band_check([k.time for k in kept], low, high, tops[0.0], environment.air_temperature))
    if system.contacts:
        checks.append(thermal_contact.contact_check(system.contacts, kept[-1].temperature, " at the end of the run"))
    for entry in _history_energy(step.histories(), dt, n_steps):
        if entry["relative_error"] > thermal.HISTORY_ENERGY_WARN:
            run.note(f"thermal condition {entry['index']} ({entry['kind']}): the time steps put in {entry['applied']:.4g} J, its amplitude "
                     f"'{entry['amplitude']}' asks for {entry['specified']:.4g} J; use a shorter time step")

    largest = max(abs(energy[name]) for name in ("in", "out", "stored"))
    summary = {
        "transient": True, "time_step": dt, "n_steps": n_steps, "times": [k.time for k in kept], "end_time": kept[-1].time,
        "max_temperature_over_time": max(tops[0.0]), "min_temperature_over_time": min(float(k.temperature.min()) for k in kept),
        "heat_stored_rate": last["heat"]["stored"], **{f"energy_{name}": energy[name] for name in CHANNELS},
        "energy_imbalance_relative": abs(energy["in"] - energy["out"] - energy["stored"]) / largest if largest > 0.0 else 0.0,
        "film_iterations_most_in_a_step": max(marched.solves),
        **({"max_temperature_low": low[-1], "max_temperature_high": high[-1]} if banded else {}),
    }
    statements = (
        Assumption(text="The film coefficients follow the surface temperatures in time as if the flow settled at once: each is the steady-state "
                        "correlation at the momentary mean temperature of its face. The time the flow needs to build up after a change, and "
                        f"the heat the {environment.fluid} itself stores, are left out.", source="engine", topic="physics"),
        Assumption(text=f"Time is stepped by backward Euler in {n_steps} equal steps of {dt:.6g} s, which is first order in the step. Inside every "
                        f"step the film coefficients are settled at the temperatures of its end, to {tolerance:g} K, as a steady cooling study "
                        "settles them.", source="engine", topic="solver"),
    )
    return Solved(states[-1], system, kept[-1].temperature, flux, steps, checks, last["heat"], last["given_off"], last["own_off"],
                  sum(marched.solves), summary, states=tuple(states), statements=statements)
