"""Thermal stress on TET10 meshes: steady temperatures, then the linear-elastic response to them.

The chain is one-way: the temperature field drives the thermal strain ``alpha (T - T_ref)``; the
deformation does not change the temperatures. ``T_ref`` is ``StudySpec.reference_temperature``, the
stress-free temperature. ``Material.reference_temperature`` plays no part: with a constant expansion
coefficient it cancels out (CalculiX, which gets it as ``*EXPANSION, ZERO=``, behaves the same).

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
    RESIDUAL_WARN,
    Solve,
    ThermalSystem,
    assemble_thermal,
    default_solve,
    heat_balance,
    heat_flux_nodal,
    reaction_heat,
    solve_steady,
)

log = logging.getLogger(__name__)

__all__ = ["ThermalStressSolution", "solve_thermal_stress"]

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


def _check(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], given: bool) -> None:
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
    if not given and study.thermal_options.transient:
        raise NotSupportedError(
            "this chain solves the steady temperatures, and the study asks for a transient", code="transient_thermal_stress",
            hint="run fea.fem.thermal.solve_transient, then pass the temperatures of the time you want as temperature=",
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


def _solve_structure(K, f: np.ndarray, constraints: Constraints, solve: Solve) -> tuple[np.ndarray, float]:
    """Displacements (3n,) and the relative residual of the reduced system."""
    A, b = constraints.reduce(K, f)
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
        system = assemble_thermal(mesh, study, materials, time=time, rule_points=conductivity_points, **face_rule)
        T = solve_steady(system, solve=solve)
        q_fixed = reaction_heat(system, T)
        flux = heat_flux_nodal(mesh, materials, T, rule_points=conductivity_points)
        balance = heat_balance(system, T)
        stats.update(thermal_residual=system.stats["residual"], thermal_iterations=system.stats["iterations"],
                     heat_in=balance.power_in, heat_imbalance=balance.relative)
        notes += system.notes

    delta_t = T - float(study.reference_temperature)
    extra = uniform_temperature_change(mesh, study, time=time)
    if extra is not None:
        notes.append("temperature change loads add to the temperature field; the reported temperature does not include them")

    f = (loads or assemble_loads)(mesh, study, materials, time=time, delta_t_nodal=delta_t,
                                  thermal_degree=THERMAL_DEGREE_FOR_POINTS[rule_points])  # the stiffness points, see the top
    K = assemble_stiffness(mesh, materials, rule_points=rule_points)
    u, residual = _solve_structure(K, f, constraints, solve)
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
                 n_free=constraints.n_free, n_dof=mesh.n_dof, rule_points=int(rule_points),
                 conductivity_points=int(conductivity_points))
    return ThermalStressSolution(
        temperature=T, delta_t=delta_t, extra_delta_t=extra, displacement=u.reshape(-1, 3), reaction_force=reaction,
        strain_ip=strain_ip, stress_ip=stress_ip, strain=extrapolate_to_nodes(mesh, strain_ip),
        stress=extrapolate_to_nodes(mesh, stress_ip), load=f, constraints=constraints, reaction_heat=q_fixed,
        heat_flux=flux, thermal_system=system, stats=stats, notes=notes,
    )
