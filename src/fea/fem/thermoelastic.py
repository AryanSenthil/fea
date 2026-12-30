"""Thermal stress on TET10 meshes: temperatures, steady or in time, then the linear-elastic response to them.

The chain is one-way: the temperature field drives the thermal strain ``alpha (T - T_ref)``; the
deformation does not change the temperatures. ``T_ref`` is ``StudySpec.reference_temperature``, the
stress-free temperature. ``Material.reference_temperature`` plays no part: with a constant expansion
coefficient it cancels out (CalculiX, which gets it as ``*EXPANSION, ZERO=``, behaves the same).

In time (``solve_transient_thermal_stress``) the temperatures are integrated with backward Euler, or with BDF2 when
that scheme is asked for, and every stored time gets the static response to its own temperatures: the part is
taken to be in equilibrium at every instant, which holds while the temperatures change slowly against its
vibration periods. No mass enters.

The stiffness, the thermal load and the stress recovery all use the same points per element (4 by default,
``rule_points`` to change all three together). They have to: with a more exact rule for the load alone, a free
expansion of a curved mesh shows a false stress of 0.8 % of ``E alpha dT``. With one rule for the three, a free
body under a uniform temperature change is stress-free to rounding on any mesh, whatever the rule.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import ResultStep
from fea.core.study import StudySpec
from fea.fem.assembly import assemble_stiffness
from fea.fem.constraints import Constraints, build_constraints
from fea.fem.loads import THERMAL_QUAD_DEGREE, assemble_loads, uniform_temperature_change
from fea.fem.recovery import element_property, extrapolate_to_nodes, strain_stress_ip
from fea.fem.shape import CONDUCTIVITY_RULE_POINTS, STIFFNESS_RULE_POINTS
from fea.fem.thermal import (
    BACKWARD_EULER,
    CAPACITY_RULE_POINTS,
    RESIDUAL_WARN,
    Solve,
    ThermalSystem,
    TransientResult,
    assemble_capacity,
    assemble_thermal,
    check_time_scheme,
    default_solve,
    heat_balance,
    heat_flux_nodal,
    reaction_heat,
    solve_steady,
    solve_transient,
    solve_transient_adaptive,
)

log = logging.getLogger(__name__)

__all__ = ["ThermalStressSolution", "TransientThermalStress", "solve_thermal_stress", "solve_transient_thermal_stress"]

#: Degree to ask ``assemble_loads`` for, so that the thermal load is integrated at the very points of a
#: stiffness rule of this size (``tet_rule_degree(degree)`` is then ``tet_rule(points)``).
THERMAL_DEGREE_FOR_POINTS = {STIFFNESS_RULE_POINTS: THERMAL_QUAD_DEGREE, 14: 4, 15: 5, 24: 6}


@dataclass(eq=False)
class ThermalStressSolution:
    """Temperatures, displacements, reactions, strain and stress of one thermal-stress solve (SI units)."""

    temperature: np.ndarray  # (n_nodes,) K
    delta_t: np.ndarray  # (n_nodes,) K, temperature minus the stress-free temperature
    #: (n_tets,) K, what ``TemperatureChange`` loads add to ``delta_t`` in each element; None without such loads.
    extra_delta_t: np.ndarray | None
    displacement: np.ndarray  # (n_nodes, 3) m
    reaction_force: np.ndarray  # (n_nodes, 3) N the supports put on the body, zero away from supports
    strain_ip: np.ndarray  # (n_tets, rule_points, 6) total strain at the points of tet_rule(rule_points)
    stress_ip: np.ndarray  # (n_tets, rule_points, 6) Pa
    strain: np.ndarray  # (n_nodes, 6) nodal averages of the total strain
    stress: np.ndarray  # (n_nodes, 6) Pa, nodal averages (mean of the per-body values on an interface)
    load: np.ndarray  # (3 n_nodes,) N, the structural load vector, thermal part included
    constraints: Constraints
    #: Only when the temperatures were solved here; None when a temperature field was given.
    reaction_heat: np.ndarray | None = None  # (n_nodes,) W the fixed temperatures put in
    heat_flux: np.ndarray | None = None  # (n_nodes, 3) W/m^2
    thermal_system: ThermalSystem | None = None
    stats: dict[str, Any] = field(default_factory=dict)  # JSON-safe: residuals, balances, sizes
    notes: list[str] = field(default_factory=list)

    def result_step(self, index: int = 0, *, value: float = 1.0, label: str = "thermal stress") -> ResultStep:
        """The solution as a ``static`` ``ResultStep`` with the contract's field names."""
        node_fields = {
            "displacement": self.displacement, "temperature": self.temperature, "stress": self.stress,
            "strain": self.strain, "reaction_force": self.reaction_force,
        }
        if self.reaction_heat is not None:
            node_fields["reaction_heat"] = self.reaction_heat
        if self.heat_flux is not None:
            node_fields["heat_flux"] = self.heat_flux
        return ResultStep(index=index, kind="static", value=value, label=label, node_fields=node_fields,
                          elem_fields={"stress_ip": self.stress_ip}, meta={**self.stats, "notes": list(self.notes)})


@dataclass(eq=False)
class TransientThermalStress:
    """Temperatures of a run in time and the stress they cause, at the stored times."""

    times: np.ndarray  # (n_out,) s, the first is the start
    states: list[ThermalStressSolution]  # one per stored time; each carries its time in ``stats["time"]``
    dt: float  # the time step used, s
    n_steps: int
    thermal: TransientResult  # the temperature run the states were made from
    kept: np.ndarray  # (n_out,) where each state sits in ``thermal.times``
    thermal_system: ThermalSystem  # as assembled; ``thermal.system_at`` gives it as the step to a time took it
    capacity: Any  # the heat capacity matrix of the run, J/K
    stats: dict[str, Any] = field(default_factory=dict)  # JSON-safe
    notes: list[str] = field(default_factory=list)

    def result_steps(self) -> list[ResultStep]:
        """The states as ``time`` result steps, numbered from 0, with the contract's field names."""
        steps = []
        own = self.thermal.steps  # adaptive runs: the length of the step that ended at each stored time
        for k, (time, state) in enumerate(zip(self.times, self.states, strict=True)):
            step = state.result_step(k, value=float(time), label=f"time {float(time):.6g} s")
            step.kind = "time"
            step.meta["time_step"] = float(self.dt if own is None or k == 0 else own[self.kept[k]])
            step.meta.update(self.thermal.jump_meta(int(self.kept[k])))  # a BDF2 step that ended on a jump of a power
            steps.append(step)
        return steps


def _check(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], given: bool, *, in_time: bool = False) -> None:
    if study.contacts:
        raise NotSupportedError(
            "the in-house thermal stress solve has no contact", code="contact_not_supported",
            hint="bodies that share nodes (a conformal mesh) are already bonded; leave the contacts out",
        )
    if not given and study.temperature_from is not None:
        raise InputError(
            f"the study takes its temperatures from result '{study.temperature_from}', which was not passed in",
            code="temperature_missing", hint="load that result's nodal temperatures and pass them as temperature=",
        )
    if not given and study.thermal_options.transient and not in_time:
        raise NotSupportedError(
            "this chain solves the steady temperatures, and the study asks for a transient", code="transient_thermal_stress",
            hint="call solve_transient_thermal_stress, or pass the temperatures of the time you want as temperature=",
        )
    for body in (int(b) for b in mesh.body_ids()):
        material = materials.get(body)
        if material is None:
            raise InputError(f"body {body} has no material", code="missing_material",
                             hint="pass materials as a dict keyed by body id that covers every body in the mesh")
        if material.thermal_expansion is None:
            raise InputError(
                f"material '{material.name}' of body {body} has no thermal expansion coefficient",
                code="missing_thermal_expansion",
                hint="give every material a thermal_expansion; 0 states that a body does not expand",
            )


def _given_temperature(mesh: Mesh, temperature) -> np.ndarray:
    T = np.asarray(temperature, dtype=np.float64)
    if T.ndim == 0:
        T = np.full(mesh.n_nodes, float(T))
    if T.shape != (mesh.n_nodes,) or not np.isfinite(T).all():
        raise InputError(f"temperature must be one finite value per node ({mesh.n_nodes}) or a single number",
                         code="bad_field")
    if T.min() < 0.0:
        raise InputError(f"temperature goes down to {T.min():.6g}, below absolute zero", code="bad_field",
                         hint="temperatures are kelvin")
    return T.copy()


def _solve_structure(K, f: np.ndarray, constraints: Constraints, solve: Solve, reduced=None) -> tuple[np.ndarray, float]:
    """Displacements (3n,) and the relative residual of the reduced system.

    ``reduced`` is ``constraints.reduce_matrix(K)`` when the caller keeps it: a solver that factors a matrix once
    then meets the same one at every call.
    """
    if reduced is None:
        A, b = constraints.reduce(K, f)
    else:
        A, b = reduced, constraints.reduce_vector(f - K @ constraints.u0 if constraints.u0.any() else f)
    if constraints.n_free == 0:
        return constraints.expand(np.zeros(0)), 0.0
    hint = "check the supports and that every body is attached; a mechanism leaves the stiffness singular"
    try:
        x = np.asarray(solve(A, b), dtype=np.float64).reshape(-1)
    except RuntimeError as exc:  # SuperLU: "Factor is exactly singular"
        raise SolverError(f"the stiffness matrix is singular: {exc}", code="singular_system", hint=hint) from exc
    if x.shape != b.shape or not np.isfinite(x).all():
        raise SolverError("the structural system could not be solved (singular matrix or non-finite result)",
                          code="singular_system", hint=hint)
    size = float(np.linalg.norm(b))
    return constraints.expand(x), float(np.linalg.norm(b - A @ x)) / (size if size > 0.0 else 1.0)


def solve_thermal_stress(
    mesh: Mesh,
    study: StudySpec,
    materials: dict[int, Material],
    *,
    solve: Solve | None = None,
    temperature: np.ndarray | float | None = None,
    time: float | None = None,
    rule_points: int = STIFFNESS_RULE_POINTS,
    conductivity_points: int = CONDUCTIVITY_RULE_POINTS,
    surface_degree: int | None = None,
    loads: Callable[..., np.ndarray] | None = None,
    matrices: Callable[[str], Any] | None = None,
) -> ThermalStressSolution:
    """Steady temperatures of a resolved study, then the displacements and stresses they cause.

    ``solve(A, b)`` solves both linear systems, first the thermal one (one unknown per node), then the
    structural one; the default is SciPy's direct solver, which suits small meshes only. ``temperature`` (one
    value per node, or a single number, in K) replaces the thermal solve, for example with one time of a
    transient; the solution then has no ``reaction_heat`` or ``heat_flux``. ``time`` (s) evaluates every
    amplitude of the study at that time; without it all loads act in full.

    ``TemperatureChange`` loads add to the temperature field, body by body: that is how one body gets a
    different stress-free temperature from the rest. Use ``temperature=study.reference_temperature`` when they
    are the only thermal load.

    ``rule_points`` (4, 14, 15 or 24) is the number of integration points per element of the stiffness, of the
    thermal load and of the stress recovery, always the same for the three. ``conductivity_points`` is the rule
    of the conductivity matrix and of the heat flux when the temperatures are solved here, and
    ``surface_degree`` the face rule of film, radiation and heat flux (default: the thermal engine's own).
    ``loads`` stands in for ``fea.fem.loads.assemble_loads`` and is called the same way; it lets a caller
    choose the rules of the mechanical loads (a same-mesh comparison with another solver needs that solver's).
    ``matrices`` stands in for the assembly of the element matrices: it is called with "conductivity" and
    "stiffness" and returns that matrix of the mesh, by the rule the caller answers for (a GPU assembly).
    """
    if rule_points not in THERMAL_DEGREE_FOR_POINTS:
        raise InputError(f"no stiffness rule with {rule_points} points for a thermal stress solve", code="bad_rule",
                         hint="choices: " + ", ".join(str(n) for n in sorted(THERMAL_DEGREE_FOR_POINTS)))
    given = temperature is not None
    _check(mesh, study, materials, given)
    solve = solve or default_solve
    constraints = build_constraints(mesh, study, time=time, require_restraint=True)  # before the costly part
    stats: dict[str, Any] = {} if time is None else {"time": float(time)}  # the summary needs it for load histories
    notes: list[str] = []

    system = q_fixed = flux = None
    if given:
        T = _given_temperature(mesh, temperature)
        if study.thermal:
            notes.append("a temperature field was given, so the study's thermal conditions were not used")
    else:
        face_rule = {} if surface_degree is None else {"surface_degree": surface_degree}
        system = assemble_thermal(mesh, study, materials, time=time, rule_points=conductivity_points, **face_rule,
                                  conductivity=None if matrices is None else matrices("conductivity"))
        T = solve_steady(system, solve=solve)
        q_fixed = reaction_heat(system, T)
        flux = heat_flux_nodal(mesh, materials, T, rule_points=conductivity_points)
        balance = heat_balance(system, T)
        stats.update(thermal_residual=system.stats["residual"], thermal_iterations=system.stats["iterations"],
                     heat_in=balance.power_in, heat_imbalance=balance.relative)
        notes += system.notes

    K = assemble_stiffness(mesh, materials, rule_points=rule_points) if matrices is None else matrices("stiffness")
    stats["conductivity_points"] = int(conductivity_points)
    return _response(mesh, study, materials, K, constraints, T, time=time, rule_points=rule_points, loads=loads, solve=solve,
                     stats=stats, notes=notes, reaction_heat=q_fixed, heat_flux=flux, thermal_system=system)


def _response(mesh: Mesh, study: StudySpec, materials: dict[int, Material], K, constraints: Constraints, T: np.ndarray, *,
              time: float | None, rule_points: int, loads: Callable[..., np.ndarray] | None, solve: Solve, stats: dict[str, Any],
              notes: list[str], reduced=None, **thermal: Any) -> ThermalStressSolution:
    """The static response to one temperature field: loads, displacements, reactions, strain and stress."""
    delta_t = T - float(study.reference_temperature)
    extra = uniform_temperature_change(mesh, study, time=time)
    if extra is not None:
        notes.append("temperature change loads add to the temperature field; the reported temperature does not include them")

    f = (loads or assemble_loads)(mesh, study, materials, time=time, delta_t_nodal=delta_t,
                                  thermal_degree=THERMAL_DEGREE_FOR_POINTS[rule_points])  # the stiffness points, see the top
    u, residual = _solve_structure(K, f, constraints, solve, reduced)
    if residual > RESIDUAL_WARN:
        notes.append(f"relative residual of the structural solve {residual:.2e} exceeds {RESIDUAL_WARN:.0e}")
        log.warning(notes[-1])
    reaction = constraints.reactions(K, u, f)

    strain_ip, stress_ip = strain_stress_ip(mesh, materials, u, delta_t_nodal=delta_t, rule_points=rule_points)
    if extra is not None:  # a change per element: every point of the element loses the same E alpha dT / (1 - 2 nu)
        E, nu, alpha = (element_property(mesh, materials, p) for p in ("youngs_modulus", "poisson_ratio", "thermal_expansion"))
        stress_ip[..., :3] -= (E * alpha * extra / (1.0 - 2.0 * nu))[:, None, None]

    # the thermal load has no resultant, so the reactions balance the mechanical loads alone
    size = float(np.abs(reaction).sum() + np.abs(f).sum())
    unbalanced = float(np.abs(reaction.sum(axis=0) + f.reshape(-1, 3).sum(axis=0)).max())
    stats.update(structural_residual=residual, force_imbalance=unbalanced / size if size > 0.0 else 0.0,
                 n_free=constraints.n_free, n_dof=mesh.n_dof, rule_points=int(rule_points))
    return ThermalStressSolution(
        temperature=T, delta_t=delta_t, extra_delta_t=extra, displacement=u.reshape(-1, 3), reaction_force=reaction,
        strain_ip=strain_ip, stress_ip=stress_ip, strain=extrapolate_to_nodes(mesh, strain_ip),
        stress=extrapolate_to_nodes(mesh, stress_ip), load=f, constraints=constraints, stats=stats, notes=notes, **thermal,
    )


def solve_transient_thermal_stress(
    mesh: Mesh,
    study: StudySpec,
    materials: dict[int, Material],
    *,
    solve: Solve | None = None,
    output_every: int = 1,
    keep_all_temperatures: bool = True,
    time_tolerance: float | None = None,
    time_scheme: str = BACKWARD_EULER,
    max_stored_values: int | None = None,
    rule_points: int = STIFFNESS_RULE_POINTS,
    conductivity_points: int = CONDUCTIVITY_RULE_POINTS,
    capacity_points: int = CAPACITY_RULE_POINTS,
    surface_degree: int | None = None,
    loads: Callable[..., np.ndarray] | None = None,
    matrices: Callable[[str], Any] | None = None,
) -> TransientThermalStress:
    """Temperatures of a resolved study in time, and at every stored time the displacements and stresses they cause.

    The temperatures run from ``thermal_options.initial_temperature`` over ``transient.duration`` in steps of
    ``transient.initial_increment`` (``fea.fem.thermal.solve_transient``, backward Euler unless ``time_scheme`` names
    another). Every ``output_every``-th step, the start and the end are stored, and each stored time gets one static
    solve with the temperatures, the loads and the prescribed displacements of that time: an amplitude is read at
    the time, a load without one acts in full throughout. The stress-free temperature is
    ``study.reference_temperature``; it need not be the initial one. ``TemperatureChange`` loads add to the field as
    in ``solve_thermal_stress``. The temperatures of every step are kept in ``thermal`` (one value per node and
    step); with ``keep_all_temperatures`` False only those of the stored times are. The heat balance of the last
    step needs neither: ``thermal.final_rate`` is the rate of that step.

    With ``time_tolerance`` the time step adapts (``fea.fem.thermal.solve_transient_adaptive``, that tolerance):
    ``transient.initial_increment`` is the first step, and the stored times are the multiples of
    ``transient.output_interval``, or every step without one. ``output_every`` and ``keep_all_temperatures`` are
    not used then, and ``max_stored_values`` stops a run that would store more temperatures than that.

    ``time_scheme`` is the scheme of the temperatures: "backward_euler" (first order) or "bdf2" (second order), with
    equal steps or steps that adapt, as ``fea.fem.thermal.solve_transient`` describes them. The static solves do not
    change with it. A scheme that is not built is refused by name before anything is assembled.

    The response is static: no mass and no damping enter, so it is right while the temperatures change slowly
    against the periods of the part. (CalculiX integrates the mechanical part of its coupled step as dynamics and
    gives the same displacements to 2e-5 under that condition.)

    ``solve(A, b)`` solves every linear system. All thermal steps come first and all static solves after them, each
    group with one matrix object, so a solver that keeps the factorization of the matrix it last saw factors twice.
    The rules are those of ``solve_thermal_stress``; ``capacity_points`` is the rule of the heat capacity matrix.
    ``matrices`` is called with "conductivity", "capacity" and "stiffness", as there.
    """
    if rule_points not in THERMAL_DEGREE_FOR_POINTS:
        raise InputError(f"no stiffness rule with {rule_points} points for a thermal stress solve", code="bad_rule",
                         hint="choices: " + ", ".join(str(n) for n in sorted(THERMAL_DEGREE_FOR_POINTS)))
    options = study.transient
    if not study.thermal_options.transient or options is None:
        raise InputError("the study does not ask for a transient thermal run with time options", code="missing_transient",
                         hint="set thermal_options.transient and transient=TransientOptions(duration=..., initial_increment=...)")
    if options.scheme != "implicit":
        raise NotSupportedError("transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)",
                                code="explicit_thermal", hint="set transient.scheme to 'implicit'")
    check_time_scheme(time_scheme)
    if study.temperature_from is not None:
        raise InputError(f"the study takes its temperatures from result '{study.temperature_from}' and also asks for a transient",
                         code="temperature_given_twice", hint="leave temperature_from empty, or solve one time with solve_thermal_stress")
    _check(mesh, study, materials, False, in_time=True)
    solve = solve or default_solve
    moving = any(getattr(s, "amplitude", None) for s in study.supports)
    constraints = build_constraints(mesh, study, time=0.0 if moving else None, require_restraint=True)  # before the costly part

    face_rule = {} if surface_degree is None else {"surface_degree": surface_degree}
    system = assemble_thermal(mesh, study, materials, rule_points=conductivity_points, **face_rule,
                              conductivity=None if matrices is None else matrices("conductivity"))
    capacity = assemble_capacity(mesh, materials, rule_points=capacity_points) if matrices is None else matrices("capacity")
    every = max(1, int(output_every))
    if time_tolerance is None:
        run = solve_transient(system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
                              dt=options.initial_increment, output_every=1 if keep_all_temperatures else every, solve=solve,
                              scheme=time_scheme)
    else:
        run = solve_transient_adaptive(
            system, capacity, initial=study.thermal_options.initial_temperature, duration=options.duration,
            first_step=options.initial_increment, output_interval=options.output_interval, tolerance=time_tolerance,
            solve=solve, max_stored_values=max_stored_values, scheme=time_scheme)
    last = len(run.times) - 1
    everything = time_tolerance is not None or not keep_all_temperatures
    kept = list(range(last + 1)) if everything else [k for k in range(last + 1) if k % every == 0 or k == last]

    K = assemble_stiffness(mesh, materials, rule_points=rule_points) if matrices is None else matrices("stiffness")
    reduced, held = constraints.reduce_matrix(K), constraints.T
    states: list[ThermalStressSolution] = []
    for k in kept:
        time = float(run.times[k])
        if moving and k:  # the same degrees of freedom are held at every time, only by how much changes
            constraints = build_constraints(mesh, study, time=time, require_restraint=True)
            if constraints.T.shape != held.shape or (constraints.T != held).nnz:
                raise SolverError(f"the supports hold other degrees of freedom at {time:.6g} s than at the start",
                                  code="supports_changed_in_time", hint="give every support the same directions at all times")
        T = run.temperatures[k]
        now = run.system_at(system, k)  # the powers as the step that ended here took them (BDF2 on a jump: from before it)
        states.append(_response(
            mesh, study, materials, K, constraints, T, time=time, rule_points=rule_points, loads=loads, solve=solve,
            stats={"time": time, "conductivity_points": int(conductivity_points)}, notes=[], reduced=reduced,
            reaction_heat=run.reaction_heat(k), heat_flux=heat_flux_nodal(mesh, materials, T, rule_points=conductivity_points),
            thermal_system=now))
    worst = max(state.stats["structural_residual"] for state in states)
    stats = {"scheme": str(run.stats["scheme"]), "response": "static", "time_step": float(run.dt), "n_steps": int(run.n_steps),
             "n_stored": len(states), "thermal_residual": float(run.stats["max_residual"]), "structural_residual": float(worst),
             "adaptive_time_step": time_tolerance is not None,
             **{key: value for key, value in run.stats.items() if key in ("newton_iterations", "heat_input")}}
    notes = [*system.notes, *run.notes,
             "the stress of each time is the static response to the temperatures of that time; no mass enters"]
    return TransientThermalStress(times=np.asarray(run.times, dtype=np.float64)[kept], states=states, dt=float(run.dt),
                                  n_steps=int(run.n_steps), thermal=run, kept=np.asarray(kept, dtype=np.int64),
                                  thermal_system=system, capacity=capacity, stats=stats, notes=notes)
