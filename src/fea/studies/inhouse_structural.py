"""In-house structural studies on TET10 meshes: linear static, modal, linear buckling and thermal stress.

Each runner takes a ``fea.studies.inhouse.Run`` and returns an ``Output``. Matrices are assembled once and
reused, the factorization is freed before stress recovery (buckling keeps it for the eigen solve, then frees
it), and every stage is timed under ``assemble``, ``constrain``, ``solve`` and ``recover``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import FeaError, InputError, JobCancelled
from fea.core.results import Check, ResultStep, von_mises
from fea.core.study import TemperatureFromResult
from fea.studies.inhouse import (
    CHECK_EIGEN,
    CHECK_HEAT_BALANCE,
    DEGREE_FOR_POINTS,
    INTEGRATION_POINTS,
    NON_FINITE_STRESS,
    THERMAL_FORCE_SUM,
    Output,
    Run,
    StudySolver,
    assemble,
    eigen_precision,
    equilibrium_check,
    heat_balance_check,
    load_vector,
    note_support_facts,
    put_peak,
    restraint_check,
    solver_check,
    stress_error_failed,
    used_nodes,
)
from fea.studies.stress_error import CHANGE_RANGE

log = logging.getLogger(__name__)

#: Lanczos tolerance of the eigen solves (the eigen engine's own default). ``BucklingOptions.accuracy`` can
#: tighten it; a looser accuracy never loosens it.
EIGEN_TOLERANCE = 1e-10
#: Elements per block when the elastic energy is summed under a temperature change.
ENERGY_CHUNK_ELEMENTS = 100_000


# ---------------------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class _Static:
    """A solved static system; ``factor`` and ``K_ff`` are kept only when the eigen solve reuses them."""

    K: sp.csr_matrix
    load: np.ndarray  # (n_dof,) N
    constraints: Any
    u: np.ndarray  # (n_dof,) m
    solver: StudySolver
    K_ff: sp.csr_matrix | None = None
    factor: Any = None


def _near_nullspace(run: Run, constraints: Any) -> np.ndarray:
    """Rigid-body modes seen by the free unknowns, for the multigrid solver."""
    from fea.fem.rigid import rigid_body_modes

    return np.asarray(constraints.T.T @ rigid_body_modes(run.mesh, orthonormal=False))


def _note_amplitudes(run: Run) -> None:
    study = run.study
    used = sorted({a for item in [*study.supports, *study.loads, *study.thermal] if (a := getattr(item, "amplitude", None))})
    if used:
        run.note(f"amplitude(s) {', '.join(used)} are ignored in a {study.type.value} study: the full value is applied")


def _solve_static(run: Run, *, keep: bool = False, precision: str | None = None, end: float = 0.7) -> _Static:
    """Assemble, constrain and solve ``K u = f``; progress runs from 0 to ``end``."""
    from fea.fem.constraints import build_constraints

    mesh, study, materials = run.mesh, run.study, run.materials
    _note_amplitudes(run)
    run.stage(0.0, "checking the supports")
    with run.timed("constrain"):
        constraints = build_constraints(mesh, study)  # an under-restrained model stops here, before the costly part
    note_support_facts(run, constraints)
    run.stage(0.03 * end, "assembling the stiffness matrix and the loads")
    with run.timed("assemble"):
        K = assemble(run, "stiffness")
        load = load_vector(run, mesh, study, materials, load_field_change=run.field_change,
                           thermal_degree=DEGREE_FOR_POINTS[run.rule["stiffness"]])
    run.stage(0.45 * end, "applying the supports")
    with run.timed("constrain"):
        K_ff, f_f = constraints.reduce(K, load)
    run.stage(0.5 * end, f"solving {constraints.n_free} equations")
    solver = StudySolver(run, near_nullspace=lambda: _near_nullspace(run, constraints), precision=precision)
    factor = None
    try:
        with run.timed("solve"):
            if constraints.n_free:
                factor = solver.factorize(K_ff)
                u_f = factor.solve(f_f)
            else:
                u_f = np.zeros(0)
        u = constraints.expand(u_f)
    except BaseException:
        solver.close()
        raise
    if not keep:
        solver.close()  # recovery does not need the factorization: free it, and any worker process, first
        run.release_gpu()
        return _Static(K, load, constraints, u, solver)
    return _Static(K, load, constraints, u, solver, K_ff=K_ff, factor=factor)


def _stresses(run: Run, u: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Total strain and stress at the integration points, and the temperature change there (or None).

    The change is (n_tets, 1) when it is uniform in every element, and (n_tets, n_points) with a temperature field.
    """
    from fea.fem.loads import uniform_temperature_change
    from fea.fem.recovery import element_property, strain_stress_ip

    mesh, materials = run.mesh, run.materials
    nodal = run.field_change
    strain_ip, stress_ip = strain_stress_ip(mesh, materials, u, delta_t_nodal=nodal, rule_points=points)
    change = uniform_temperature_change(mesh, run.study)
    if change is not None:  # every point of an element loses the same E alpha dT / (1 - 2 nu)
        E, nu, alpha = (element_property(mesh, materials, p) for p in ("youngs_modulus", "poisson_ratio", "thermal_expansion"))
        stress_ip[..., :3] -= (E * alpha * change / (1.0 - 2.0 * nu))[:, None, None]
        change = change[:, None]
    if nodal is not None:
        from fea.fem.shape import tet10_shape, tet_rule

        at_points = nodal[mesh.tets] @ tet10_shape(tet_rule(points)[0]).T
        change = at_points if change is None else at_points + change
    return strain_ip, stress_ip, change


def _elastic_energy(run: Run, static: _Static, strain_ip: np.ndarray, stress_ip: np.ndarray,
                    change: np.ndarray | None, points: int) -> float:
    """Elastic strain energy in J: ``0.5 u.K.u``, or half of stress times mechanical strain under a temperature change."""
    if change is None:
        return 0.5 * float(static.u @ (static.K @ static.u))
    from fea.fem.elemgeom import tet_jacobian_det
    from fea.fem.recovery import element_property
    from fea.fem.shape import tet_rule

    mesh = run.mesh
    pts, weights = tet_rule(points)
    thermal = element_property(mesh, run.materials, "thermal_expansion")[:, None] * change  # alpha dT at the points
    total = 0.0
    for start in range(0, mesh.n_tets, ENERGY_CHUNK_ELEMENTS):
        sl = slice(start, start + ENERGY_CHUNK_ELEMENTS)
        wdet, _ = tet_jacobian_det(mesh.nodes, mesh.tets[sl], pts, weights)
        s, e = stress_ip[sl], strain_ip[sl]
        density = np.einsum("eqc,eqc->eq", s[..., :3], e[..., :3]) + 2.0 * np.einsum("eqc,eqc->eq", s[..., 3:], e[..., 3:])
        density -= thermal[sl] * s[..., :3].sum(axis=2)
        total += 0.5 * float(np.einsum("eq,eq->", wdet, density))
    return total


def _stress_error(run: Run, stress_ip: np.ndarray) -> tuple[np.ndarray | None, float | None, list[Check], Any]:
    """The ``stress_error`` element field, the relative energy-norm error, the checks this stage leaves, and
    the estimate itself (for the confidence card, which would otherwise compute it again).

    The field, the number and the estimate are None when the estimate is switched off, and when the stress is
    not finite: the estimator refuses such a stress, and that becomes a failed check on the result instead of a
    lost run.
    """
    if not run.option("error_estimate"):
        run.note("the stress error estimate was switched off (solver.extra['error_estimate'] = false)")
        return None, None, _finite_stress_checks(stress_ip), None
    from fea.fem.error import zz_estimate

    try:
        estimate = zz_estimate(run.mesh, run.materials, stress_ip)
    except InputError as exc:
        if exc.code != NON_FINITE_STRESS:
            raise
        log.error("the stress error estimate was not made: %s", exc.message)
        return None, None, [stress_error_failed(exc)], None
    return estimate.stress_error, float(estimate.relative_error), [], estimate


def _finite_stress_checks(stress_ip: np.ndarray) -> list[Check]:
    """The same failed check when the estimate is switched off: a broken stress is said either way."""
    bad = int(np.count_nonzero(~np.isfinite(stress_ip).all(axis=tuple(range(1, stress_ip.ndim)))))
    if not bad:
        return []
    return [stress_error_failed(InputError(
        f"the stress is not finite (NaN or infinity) in {bad} element(s)", code=NON_FINITE_STRESS,
        hint="check the solve and the elements that produced it", details={"count": bad}))]


def _stress_summary(mesh: Any, u: np.ndarray, stress: np.ndarray, stress_ip: np.ndarray) -> dict[str, Any]:
    """Headline peaks; one that would be taken over a field with NaN in it is None, with the reason beside it."""
    used = used_nodes(mesh)
    out: dict[str, Any] = {}
    put_peak(out, "max_displacement", np.linalg.norm(u.reshape(-1, 3), axis=1), used=used, at="max_displacement_node",
             what="the displacement")
    put_peak(out, "max_von_mises", von_mises(stress), used=used, at="max_von_mises_node", what="the nodal stress")
    vm_ip = von_mises(stress_ip)
    put_peak(out, "max_von_mises_ip", vm_ip.max(axis=1) if vm_ip.size else vm_ip, at="max_von_mises_ip_element",
             what="the stress at the integration points")
    return out


def _reaction_summary(run: Run, static_load: np.ndarray, reaction: np.ndarray, constraints: Any) -> dict[str, Any]:
    from fea.fem.loads import resultant

    force, moment = resultant(run.mesh, static_load)
    per_support = constraints.support_reactions(reaction)
    return {
        "applied_force": force.tolist(), "applied_moment": moment.tolist(),
        "reaction_force": reaction.sum(axis=0).tolist(),
        "support_reactions": [row.tolist() for row in per_support],
    }


# ---------------------------------------------------------------------------------------------------
# Linear static
# ---------------------------------------------------------------------------------------------------


def run_static(run: Run) -> Output:
    """Linear static study: displacement, reactions, strain and stress at points and nodes, energy, error field."""
    from fea.fem.recovery import extrapolate_to_nodes

    mesh = run.mesh
    points = run.rule["stiffness"]
    static = _solve_static(run)
    run.stage(0.72, "recovering reactions, strain and stress")
    with run.timed("recover"):
        u, constraints = static.u, static.constraints
        reaction = constraints.reactions(static.K, u, static.load)
        strain_ip, stress_ip, change = _stresses(run, u, points)
        energy = _elastic_energy(run, static, strain_ip, stress_ip, change, points)
        static.K = None  # the stiffness is no longer needed: let it go before the nodal fields are built
        stress = extrapolate_to_nodes(mesh, stress_ip)
        strain = extrapolate_to_nodes(mesh, strain_ip)
        run.stage(0.85, "estimating the stress error")
        error, relative_error, stress_checks, estimate = _stress_error(run, stress_ip)

    summary = {
        **_stress_summary(mesh, u, stress, stress_ip),
        **_reaction_summary(run, static.load, reaction, constraints),
        "strain_energy": energy,
        "stress_error_relative": relative_error,
        "n_free": constraints.n_free,
    }
    elem_fields = {"stress_ip": stress_ip, "strain_ip": strain_ip}
    if error is not None:
        elem_fields["stress_error"] = error
    meta = {"strain_energy": energy, "stress_error_relative": relative_error, INTEGRATION_POINTS: points}
    if any(isinstance(load, TemperatureFromResult) for load in run.study.loads):  # the card cannot work it out: those temperatures are not in the study
        meta[THERMAL_FORCE_SUM] = float(np.linalg.norm(static.load.reshape(-1, 3), axis=1).sum())
        if run.field_change is not None:
            nodal = run.field_change[used_nodes(mesh)]
            meta[CHANGE_RANGE] = [float(nodal.min()), float(nodal.max())]
    step = ResultStep(
        index=0, kind="static", value=1.0, label="static",
        node_fields={"displacement": u.reshape(-1, 3), "stress": stress, "strain": strain, "reaction_force": reaction},
        elem_fields=elem_fields, meta=meta,
    )
    checks = [restraint_check(constraints), solver_check(static.solver), equilibrium_check(mesh, static.load, reaction)]
    return Output([step], checks + stress_checks, summary, static.solver, mesh.n_dof, estimate)


# ---------------------------------------------------------------------------------------------------
# Modal
# ---------------------------------------------------------------------------------------------------


def run_modal(run: Run) -> Output:
    """Natural frequencies and mass-normalised mode shapes; a free body reports its rigid-body modes as such."""
    from fea.fem.constraints import build_constraints
    from fea.solvers import eigen
    from fea.studies.gates import eigen_gates

    mesh, study = run.mesh, run.study
    options = study.modal
    if study.loads:
        run.note("loads are not used in a modal study (no pre-stress): the frequencies are those of the unloaded part")
    run.stage(0.0, "checking the supports")
    with run.timed("constrain"):
        constraints = build_constraints(mesh, study)
    note_support_facts(run, constraints)
    if np.any(constraints.u0):
        run.note("prescribed displacements are held at zero in a modal study")
    _check_mode_count(options.n_modes, constraints.n_free)
    run.stage(0.03, "assembling stiffness and mass")
    with run.timed("assemble"):
        K = assemble(run, "stiffness")
        M = assemble(run, "mass")
    run.release_gpu()
    run.stage(0.35, "applying the supports")
    with run.timed("constrain"):
        K_ff = constraints.reduce_matrix(K)
        M_ff = constraints.reduce_matrix(M)
    del K
    run.stage(0.4, f"finding {options.n_modes} modes")
    solver = StudySolver(run, near_nullspace=lambda: _near_nullspace(run, constraints), precision=eigen_precision(run))
    try:
        with run.timed("solve"):
            result = eigen.modal(K_ff, M_ff, options.n_modes, solver=solver, tol=EIGEN_TOLERANCE,
                                 min_frequency=options.min_frequency, max_frequency=options.max_frequency,
                                 directions=None)
    finally:
        solver.close()
    difference = _run_twice(run, constraints.n_free, result, partial(
        eigen.modal, K_ff, M_ff, options.n_modes, tol=EIGEN_TOLERANCE, min_frequency=options.min_frequency,
        max_frequency=options.max_frequency, directions=None), near_nullspace=lambda: _near_nullspace(run, constraints))
    del K_ff, M_ff

    run.stage(0.85, "expanding the mode shapes")
    with run.timed("recover"):
        shapes = np.asarray(constraints.expand(result.vectors, homogeneous=True)).reshape(mesh.n_dof, -1)
        # participation of each mode in a unit base translation along x, y, z: phi' M d over all dofs, so the
        # mass carried by the supported nodes is counted (phi is zero there, M couples them to their neighbours)
        directions = np.zeros((mesh.n_dof, 3))
        for axis in range(3):
            directions[axis::3, axis] = 1.0
        mass_d = M @ directions
        total_mass = np.einsum("ij,ij->j", directions, mass_d)
        participation = shapes.T @ mass_d  # (n_modes, 3); generalised mass is 1
        effective = participation**2
        fraction = effective / total_mass

    steps = []
    for i in range(result.n_modes):
        meta = result.mode_meta(i)
        rigid = bool(meta.get("rigid", False))
        meta.update(
            eigenvalue=float(result.eigenvalues[i]), participation=participation[i].tolist(),
            effective_mass=effective[i].tolist(), effective_mass_fraction=fraction[i].tolist(),
            total_mass=total_mass.tolist(), directions=["x", "y", "z"], normalization="mass",
        )
        frequency = float(result.frequencies[i])
        label = f"mode {i + 1}: rigid-body motion, 0 Hz" if rigid else f"mode {i + 1}: {frequency:.6g} Hz"
        steps.append(ResultStep(index=i, kind="mode", value=frequency, label=label,
                                node_fields={"displacement": np.ascontiguousarray(shapes[:, i]).reshape(-1, 3)}, meta=meta))

    for text in result.notes:
        run.note(f"eigen solver: {text}")
    run.info["eigen"] = _eigen_info(result)
    n_rigid_found = int(np.count_nonzero(result.rigid)) if result.rigid is not None else 0
    expected = min(int(constraints.rigid_body_modes), options.n_modes) if options.min_frequency is None else None
    checks = [restraint_check(constraints), solver_check(solver)]
    checks += eigen_gates(result.residuals, difference, rigid_modes_found=n_rigid_found, rigid_modes_expected=expected, kind="modal")
    if not result.converged:
        checks.append(Check(name="eigen_converged", status="warn", value=None,
                            message="The eigen solver did not confirm every mode (see provenance notes)."))
    summary = {
        "frequencies": [float(f) for f in result.frequencies],
        "n_modes": result.n_modes, "n_modes_requested": options.n_modes,
        "n_rigid_modes": n_rigid_found, "rigid_body_motions_free": int(constraints.rigid_body_modes),
        "total_mass": float(total_mass[0]),
        "effective_mass_fraction_sum": fraction.sum(axis=0).tolist(),
        "band_complete": result.band_complete,
        "n_free": constraints.n_free,
    }
    return Output(steps, checks, summary, solver, mesh.n_dof)


def _run_twice(run: Run, n_free: int, first: Any, solve: Callable[..., Any], *, near_nullspace: Any = None) -> float | None:
    """The largest relative difference between the eigenvalues of two identical eigen solves, or None when no second one was made.

    ``solve(solver=...)`` makes the second one, with a linear solver of its own: the matrix is factored afresh, so a
    factorization that is not repeatable shows too. The matrices are the same ones. Rigid-body modes are left out (their
    eigenvalue is round-off around zero); another number of modes is an infinite difference. What was done, or why it was
    not, goes into the provenance (``eigen_repeat``), where the confidence card reads the reason.
    """
    limit = run.option("eigen_repeat_max_dofs")
    if n_free > limit:
        why = (f"the modes were computed once: the model has {n_free:,} unknowns, and solver.extra eigen_repeat_max_dofs = {limit} "
               "asks for a second run up to that many") if limit else "the modes were computed once: solver.extra eigen_repeat_max_dofs = 0"
        run.info["eigen_repeat"] = {"made": False, "reason": why}
        return None
    run.stage(0.8, "computing the modes a second time to compare")
    second = StudySolver(run, near_nullspace=near_nullspace, precision=eigen_precision(run))
    try:
        with run.timed("repeat"):
            again = solve(solver=second)
    except JobCancelled:
        raise
    except FeaError as exc:  # the first solve stands: a second one that fails must not lose it
        run.note(f"the second eigen solve, made to compare, failed: {exc.message}")
        run.info["eigen_repeat"] = {"made": False, "reason": f"the second run failed: {exc.message.rstrip('.')}"}
        return None
    finally:
        second.close()
    difference = _eigen_difference(first, again)
    if difference is None:
        run.info["eigen_repeat"] = {"made": True, "reason": "the modes were computed twice, and there is no elastic mode to compare"}
        return None
    run.info["eigen_repeat"] = {"made": True, "difference": difference if math.isfinite(difference) else None}
    return difference


def _eigen_difference(first: Any, second: Any) -> float | None:
    """The largest relative difference of the eigenvalues, mode by mode, reversed-load factors included; None without a mode."""
    worst: float | None = None
    for a, b in ((first, second), (getattr(first, "negative", None), getattr(second, "negative", None))):
        if a is None and b is None:
            continue
        if a is None or b is None:
            return math.inf
        x, y = (np.asarray(r.eigenvalues, dtype=np.float64)[~(np.zeros(len(r.eigenvalues), bool) if r.rigid is None else np.asarray(r.rigid, bool))]
                for r in (a, b))
        if x.shape != y.shape:
            return math.inf
        if x.size:
            found = float(np.max(np.abs(x - y) / np.maximum(np.maximum(np.abs(x), np.abs(y)), np.finfo(np.float64).tiny)))
            worst = found if worst is None else max(worst, found)
    return worst


def _check_mode_count(n_modes: int, n_free: int) -> None:
    if n_modes > n_free - 2:
        raise InputError(
            f"{n_modes} modes were asked for, and the model has {n_free} free degrees of freedom",
            code="too_many_modes", hint="ask for at most n_free - 2 modes, or refine the mesh",
        )


def _eigen_info(result: Any) -> dict[str, Any]:
    """What the eigen solve did, JSON-safe, for the provenance."""
    return {
        "kind": result.kind, "backend": result.backend, "precision": result.precision, "sigma": float(result.sigma),
        "iterations": int(result.iterations), "factor_solves": int(result.factor_solves),
        "converged": bool(result.converged), "tolerance": EIGEN_TOLERANCE,
        "worst_residual": float(np.max(result.residuals)) if result.residuals.size else None,
        "normalization": result.normalization,
        "timings": {k: float(v) for k, v in result.timings.items()},
    }


# ---------------------------------------------------------------------------------------------------
# Linear buckling
# ---------------------------------------------------------------------------------------------------


def run_buckling(run: Run) -> Output:
    """Lowest positive load factors of ``(K + lambda K_g) phi = 0`` under the study's loads.

    The static factorization is reused for the eigen solve. Negative factors (buckling under the reversed
    load) are looked for only when ``solver.extra['buckling_negative_modes']`` asks; they follow the positive
    ones as steps with a negative ``value`` and ``meta['reversed_load']``.
    """
    from fea.fem.recovery import extrapolate_to_nodes
    from fea.solvers import eigen
    from fea.studies.evidence import von_mises_by_body
    from fea.studies.gates import eigen_gates

    mesh, study = run.mesh, run.study
    options = study.buckling
    points = run.rule["geometric"]
    n_negative = run.option("buckling_negative_modes")
    tolerance = min(EIGEN_TOLERANCE, float(options.accuracy))
    static = _solve_static(run, keep=True, precision=eigen_precision(run), end=0.45)
    try:
        constraints = static.constraints
        _check_mode_count(max(options.n_modes, n_negative), constraints.n_free)
        run.stage(0.5, "assembling the geometric stiffness of the pre-stress")
        with run.timed("recover"):
            reaction = constraints.reactions(static.K, static.u, static.load)
            _, stress_ip, _ = _stresses(run, static.u, points)
        with run.timed("assemble"):
            K_g = assemble(run, "geometric", stress_ip=stress_ip)
        run.release_gpu()
        with run.timed("constrain"):
            Kg_ff = constraints.reduce_matrix(K_g)
        del K_g
        run.stage(0.6, f"finding {options.n_modes} buckling modes")
        with run.timed("solve"):
            result = eigen.buckling(static.K_ff, Kg_ff, options.n_modes, factorization=static.factor, tol=tolerance,
                                    n_negative=n_negative)
    finally:
        static.solver.close()
    difference = _run_twice(run, constraints.n_free, result, partial(
        eigen.buckling, static.K_ff, Kg_ff, options.n_modes, tol=tolerance, n_negative=n_negative),
        near_nullspace=lambda: _near_nullspace(run, constraints)) if result.n_modes or result.negative is not None else None
    del Kg_ff

    run.stage(0.9, "expanding the buckling modes")
    steps: list[ResultStep] = []
    with run.timed("recover"):
        for part, reversed_load in ((result, False), (result.negative, True)):
            if part is None:
                continue
            shapes = np.asarray(constraints.expand(part.vectors, homogeneous=True)).reshape(mesh.n_dof, -1)
            for i in range(part.n_modes):
                factor = float(part.eigenvalues[i])
                meta = part.mode_meta(i)
                meta.update(reversed_load=reversed_load, normalization=part.normalization)
                word = "reversed load, " if reversed_load else ""
                steps.append(ResultStep(
                    index=len(steps), kind="buckling_mode", value=factor,
                    label=f"buckling mode {i + 1}: {word}load factor {factor:.6g}",
                    node_fields={"displacement": np.ascontiguousarray(shapes[:, i]).reshape(-1, 3)}, meta=meta,
                ))
        nodal = extrapolate_to_nodes(mesh, stress_ip)

    for text in result.notes + (result.negative.notes if result.negative is not None else []):
        run.note(f"eigen solver: {text}")
    run.info["eigen"] = {**_eigen_info(result), "tolerance": tolerance, "reused_static_factorization": True}
    factors = [float(v) for v in result.eigenvalues]
    checks = [restraint_check(constraints), solver_check(static.solver), equilibrium_check(mesh, static.load, reaction)]
    if factors:
        checks += eigen_gates(result.residuals, difference, kind="buckling")
        if not result.converged:
            checks.append(Check(name="eigen_converged", status="warn",
                                message="The eigen solver did not confirm every buckling mode (see provenance notes)."))
    else:
        checks.append(Check(
            name=CHECK_EIGEN, status="warn",
            message="No positive load factor was found: these loads do not buckle the model (for example pure "
                    "tension). Set solver.extra['buckling_negative_modes'] to look at the reversed load.",
            details={"notes": list(result.notes)},
        ))
    summary = {
        "load_factors": factors,
        "critical_load_factor": factors[0] if factors else None,
        "negative_load_factors": [float(v) for v in result.negative.eigenvalues] if result.negative is not None else None,
        "n_modes": len(factors), "n_modes_requested": options.n_modes,
        # the stress before buckling is not a step of the result: these rows are what the card compares with yielding
        "prestress": {**_stress_summary(mesh, static.u, nodal, stress_ip), "von_mises_by_body": von_mises_by_body(mesh, nodal),
                      **_reaction_summary(run, static.load, reaction, constraints)},
        "n_free": constraints.n_free,
    }
    return Output(steps, checks, summary, static.solver, mesh.n_dof)


# ---------------------------------------------------------------------------------------------------
# Thermal stress
# ---------------------------------------------------------------------------------------------------


def run_thermal_stress(run: Run) -> Output:
    """Steady temperatures (or the given ones), then the stress they cause, through ``fea.fem.thermoelastic``."""
    from fea.fem.thermal import heat_balance
    from fea.fem.thermoelastic import solve_thermal_stress

    mesh, study = run.mesh, run.study
    # one rule for the stiffness, the thermal load and the stress recovery: the engine keeps the three together
    points, conductivity = run.rule["stiffness"], run.rule["conductivity"]
    run.info["integration_points"] = {"stiffness": points, "conductivity": conductivity, "thermal_load": points}
    _note_amplitudes(run)
    run.stage(0.0, "solving temperatures, then displacements")
    solver = StudySolver(run)
    try:
        with run.timed("chain"):
            solution = solve_thermal_stress(mesh, study, run.materials, solve=solver.solve, temperature=run.temperature,
                                            rule_points=points, conductivity_points=conductivity,
                                            surface_degree=run.load_degrees["surface"], loads=partial(load_vector, run))
    finally:
        solver.close()
    linear = sum(r["factor_seconds"] + r["solve_seconds"] for r in solver.records)
    run.timings["solve"] = linear
    run.timings["assemble_constrain_recover"] = max(run.timings.pop("chain") - linear, 0.0)
    run.note("thermal stress: the engine runs assembly, supports and recovery as one stage, so they are timed together")
    for text in solution.notes:
        run.note(f"thermal stress: {text}")

    run.stage(0.85, "estimating the stress error")
    with run.timed("recover"):
        error, relative_error, stress_checks, estimate = _stress_error(run, solution.stress_ip)
    step = solution.result_step(0, value=1.0, label="thermal stress")
    step.elem_fields["strain_ip"] = solution.strain_ip
    if error is not None:
        step.elem_fields["stress_error"] = error
    step.meta.update({"stress_error_relative": relative_error, INTEGRATION_POINTS: points})

    constraints = solution.constraints
    note_support_facts(run, constraints)
    checks = [restraint_check(constraints), solver_check(solver),
              equilibrium_check(mesh, solution.load, solution.reaction_force), *stress_checks]
    summary = {
        **_stress_summary(mesh, solution.displacement, solution.stress, solution.stress_ip),
        **_reaction_summary(run, solution.load, solution.reaction_force, constraints),
        "temperature_source": "given" if solution.thermal_system is None else "solved",
        "stress_error_relative": relative_error,
        "n_free": constraints.n_free,
    }
    used = used_nodes(mesh)
    put_peak(summary, "min_temperature", solution.temperature, used=used, what="the temperature", lowest=True)
    put_peak(summary, "max_temperature", solution.temperature, used=used, what="the temperature")
    if solution.thermal_system is not None:
        balance = heat_balance(solution.thermal_system, solution.temperature)
        checks.append(heat_balance_check(solution.thermal_system, solution.temperature, balance))
        summary.update(heat_in=float(balance.power_in), heat_out=float(balance.power_out))
    else:
        checks.append(Check(name=CHECK_HEAT_BALANCE, status="info",
                            message="The temperatures were given, so no heat balance was made."))
    return Output([step], checks, summary, solver, mesh.n_dof, estimate)
