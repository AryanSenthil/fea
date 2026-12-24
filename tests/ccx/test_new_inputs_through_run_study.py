"""Moment, edge support and temperature field through ``run_study``, on both backends: against closed forms and each other.

The closed forms are states that straight-sided elements hold exactly, so the limits are those of a direct solve in-house
and of the printed digits from CalculiX.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_new_inputs import (
    ALPHA,
    ALU,
    NU,
    SLEEVE,
    T_REF,
    X0,
    X1,
    Y0,
    Y1,
    Z0,
    Z1,
    E,
    close,
    edge,
    held,
    ids,
    study,
)

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.fem.loads import resultant, stored_temperature
from fea.fem.recovery import strain_energy
from fea.studies.run import run_study

#: A direct solve in-house, and CalculiX's printed digits (displacement, nodal stress, stress at the points).
EXACT, TOL_U, TOL_FRD, TOL_IP = 1e-9, 1e-7, 3e-5, 1e-5
#: Thermal buckling of a bar 50 times as long as wide against the slender-beam formula (measured 1.6e-3: shear and the
#: held ends), and a temperature that varies along it against its mean (measured 3.6e-6).
BUCKLING_TOL, SAME_MEAN = 3e-3, 2e-5
BACKENDS = ["inhouse", pytest.param("ccx", marks=pytest.mark.ccx)]
CPU = {"device": "cpu", "threads": 4}


def run(mesh, spec, backend, material=ALU, **more):
    result = run_study(mesh, spec, {1: material}, backend=backend, confidence=False, **more)
    assert not [f"{c.name}: {c.message}" for c in result.checks if c.status == "fail"]
    return result, result.steps[-1].node_fields, result.steps[-1].elem_fields


def limit(backend, tol):
    return EXACT if backend == "inhouse" else tol


# ---------------------------------------------------------------------------------------------- closed forms
@pytest.mark.parametrize("backend", BACKENDS)
def test_moment_on_a_beam_held_at_an_edge(backend):
    """``u = k (x z, 0, -x^2/2)``, ``k = M / (E I)``, stress ``E k z``, energy ``M^2 L / (2 E I)``; no lateral contraction."""
    L, b, h, M = 0.2, 0.02, 0.03, 50.0
    mesh, soft = box_mesh((L, b, h), (6, 2, 2)), ALU.model_copy(update={"poisson_ratio": 0.0})
    spec = study(material=soft, solver=CPU, supports=[held(X0, ux=0), edge(X0, Z0, uz=0), held(Y0, uy=0)],
                 loads=[{"kind": "moment", "faces": ids(X1), "vector": [0, M, 0]}])
    result, node, _ = run(mesh, spec, backend, soft)
    x, _, z = mesh.nodes.T
    k, zero = M / (E * b * h**3 / 12), 0 * x
    close(node["displacement"], k * np.column_stack([x * (z - h / 2), zero, -(x**2) / 2]), limit(backend, TOL_U))
    close(node["stress"], np.column_stack([E * k * (z - h / 2), *[zero] * 5]), limit(backend, TOL_FRD))
    force, moment = resultant(mesh, node["reaction_force"].ravel())
    close(moment, [0, -M, 0], limit(backend, 1e-5))
    assert np.abs(force).max() < 1e-5 * M / h
    if backend == "inhouse":
        assert result.summary["strain_energy"] == pytest.approx(M**2 * L / (2 * E * b * h**3 / 12), rel=EXACT)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_temperature_and_a_uniform_change_in_a_sleeve(backend):
    """``T - T_ref = t0 + g x`` in two loads, all sides held: one strain along x; the energy is that of the elastic strain."""
    L, t0, more, g, A = 0.4, 12.0, 8.0, 150.0, 0.01
    mesh = box_mesh((L, 0.1, 0.1), (4, 1, 1))
    spec = study(supports=SLEEVE, solver=CPU, loads=[{"kind": "temperature_linear", "bodies": ids(1), "temperature": T_REF + t0, "gradient": [g, 0, 0]},
                                                     {"kind": "temperature_change", "bodies": ids(1), "delta": more}])
    result, node, elem = run(mesh, spec, backend)
    x, zero = mesh.nodes[:, 0], 0 * mesh.nodes[:, 0]
    close(node["displacement"][:, 0], ALPHA * (1 + NU) / (1 - NU) * g * (x**2 - L * x) / 2, limit(backend, TOL_U))
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))

    def stress(x):
        strain, free = ALPHA * (1 + NU) / (1 - NU) * g * (x - L / 2), (3 * lam + 2 * mu) * ALPHA * (t0 + more + g * x)
        return np.stack([(lam + 2 * mu) * strain - free, lam * strain - free, lam * strain - free], axis=-1)

    close(node["stress"], np.column_stack([stress(x), zero, zero, zero]), limit(backend, TOL_FRD))
    corners = mesh.nodes[mesh.tets[:, :4], 0]
    a, b = 0.5854101966249685, 0.1381966011250105
    at_points = corners @ np.array([[a, b, b, b], [b, a, b, b], [b, b, a, b], [b, b, b, a]]).T
    ours = np.sort(elem["stress_ip"][..., :3], axis=1)
    close(ours, np.sort(stress(at_points), axis=1), limit(backend, TOL_IP))
    if backend == "inhouse":
        xs, w = np.polynomial.legendre.leggauss(3)
        s = stress(L / 2 * (xs + 1))
        density = ((s**2).sum(-1) - 2 * NU * (s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2] + s[:, 0] * s[:, 2])) / (2 * E)
        assert result.summary["strain_energy"] == pytest.approx(A * L / 2 * w @ density, rel=EXACT)


# ---------------------------------------------------------------------------------------- a stored result, chained
@pytest.mark.ccx
def test_temperatures_of_a_thermal_result_give_what_the_thermal_stress_study_gives():
    """Heat study, then a structural study that names its result: the same as one thermal stress study, and as CalculiX."""
    mesh = box_mesh((0.2, 0.05, 0.05), (5, 2, 2))
    heat = [{"kind": "fixed_temperature", "faces": ids(X0), "temperature": 400.0},
            {"kind": "convection", "faces": ids(X1, Y1, Z1), "coefficient": 900.0, "ambient_temperature": 300.0}]
    supports = [{"kind": "fixed", "faces": ids(X0)}]
    warm = run_study(mesh, study("thermal", solver=CPU, thermal=heat), {1: ALU}, confidence=False)
    spec = study(solver=CPU, supports=supports, loads=[{"kind": "temperature_result", "bodies": ids(1), "result_id": "res_1"}])
    given = {"res_1": stored_temperature(warm.steps)}
    ours, node, elem = run(mesh, spec, "inhouse", temperatures=given)
    _, theirs, _ = run(mesh, spec, "ccx", temperatures=given)
    close(theirs["displacement"], node["displacement"], TOL_U)
    close(theirs["reaction_force"], node["reaction_force"], 1e-5)
    chained = run_study(mesh, study("thermal_stress", solver=CPU, supports=supports, thermal=heat), {1: ALU}, confidence=False).steps[-1]
    close(node["displacement"], chained.node_fields["displacement"], EXACT)
    close(elem["stress_ip"], chained.elem_fields["stress_ip"], EXACT)
    energy = strain_energy(mesh, {1: ALU}, node["displacement"].ravel(), delta_t_nodal=given["res_1"] - T_REF)
    assert ours.summary["strain_energy"] == pytest.approx(energy, rel=EXACT)


def test_a_bar_that_cannot_lengthen_buckles_at_the_same_temperature_however_it_is_given():
    """``P = E A alpha dT`` against ``4 pi^2 E I / L^2``; as a change per body, a linear field and a stored result."""
    L, h, dT = 0.5, 0.01, 10.0
    mesh = box_mesh((L, h, h), (20, 1, 1))
    supports, bodies = [{"kind": "fixed", "faces": ids(X0)}, {"kind": "fixed", "faces": ids(X1)}], {"bodies": ids(1)}
    stored = {"res_1": T_REF + dT + 40.0 * (mesh.nodes[:, 0] / L - 0.5)}
    factors = []
    for load, more in (({"kind": "temperature_change", "delta": dT}, {}), ({"kind": "temperature_linear", "temperature": T_REF + dT}, {}),
                       ({"kind": "temperature_result", "result_id": "res_1"}, {"temperatures": stored})):
        spec = study("buckling", solver=CPU, supports=supports, loads=[{**load, **bodies}], buckling={"n_modes": 1})
        factors.append(run_study(mesh, spec, {1: ALU}, confidence=False, **more).steps[0].value)
    exact = 4 * np.pi**2 * h**2 / 12 / L**2 / (ALPHA * dT)
    assert factors[0] == pytest.approx(exact, rel=BUCKLING_TOL)
    assert factors[1] == pytest.approx(factors[0], rel=1e-7)  # the tolerance of the eigenvalue solver
    assert factors[2] == pytest.approx(factors[0], rel=SAME_MEAN)  # the same mean along the bar, so the same axial force


def test_the_temperatures_given_are_those_the_study_names():
    mesh = box_mesh()
    spec = study(supports=[{"kind": "fixed", "faces": ids(X0)}], loads=[{"kind": "temperature_result", "bodies": ids(1), "result_id": "res_1"}])
    with pytest.raises(InputError, match="res_1") as caught:
        run_study(mesh, spec, {1: ALU})
    assert caught.value.code == "temperature_missing"
    with pytest.raises(InputError, match="res_2") as caught:
        run_study(mesh, spec, {1: ALU}, temperatures={"res_1": np.full(mesh.n_nodes, 300.0), "res_2": np.full(mesh.n_nodes, 300.0)})
    assert caught.value.code == "temperature_not_used"


@pytest.mark.parametrize("backend", ["inhouse"])
@pytest.mark.parametrize("nonlinear", [{"large_deformation": False}, {"large_deformation": True}])
def test_a_stored_linear_field_is_the_linear_field_for_the_nonlinear_solver(backend, nonlinear):
    """A thermal result with a linear temperature against ``temperature_linear``: the same answer to rounding."""
    L, mesh = 0.2, box_mesh((0.2, 0.05, 0.05), (4, 2, 2))
    warm = run_study(mesh, study("thermal", solver=CPU, thermal=[{"kind": "fixed_temperature", "faces": ids(X0), "temperature": 300.0},
                                                                 {"kind": "fixed_temperature", "faces": ids(X1), "temperature": 380.0}]), {1: ALU}, confidence=False)
    common = {"solver": CPU, "supports": [{"kind": "fixed", "faces": ids(X0)}], "nonlinear": {"plasticity": False, **nonlinear}}
    linear = study("nonlinear_static", loads=[{"kind": "temperature_linear", "bodies": ids(1), "temperature": 300.0, "gradient": [80.0 / L, 0, 0]}], **common)
    stored = study("nonlinear_static", loads=[{"kind": "temperature_result", "bodies": ids(1), "result_id": "res_1"}], **common)
    _, want, stress = run(mesh, linear, backend)
    _, node, elem = run(mesh, stored, backend, temperatures={"res_1": warm})
    close(node["displacement"], want["displacement"], 1e-11)
    close(elem["stress_ip"], stress["stress_ip"], EXACT)


def test_a_result_that_does_not_fit_is_refused_by_name():
    mesh, moved = box_mesh((0.2, 0.05, 0.05), (4, 2, 2)), box_mesh((0.2, 0.05, 0.06), (4, 2, 2))
    heat = [{"kind": "fixed_temperature", "faces": ids(X0), "temperature": 300.0}, {"kind": "heat_flow", "faces": ids(X1), "power": 40.0}]
    steady = run_study(mesh, study("thermal", solver=CPU, thermal=heat), {1: ALU}, confidence=False)
    over_time = run_study(mesh, study("thermal", solver=CPU, thermal=heat, thermal_options={"transient": True, "initial_temperature": 300.0},
                                      transient={"duration": 20.0, "initial_increment": 5.0}), {1: ALU}, confidence=False)
    hold = [{"kind": "fixed", "faces": ids(X0)}]
    structural = run_study(mesh, study(solver=CPU, supports=hold, loads=[{"kind": "gravity"}]), {1: ALU}, confidence=False)

    def ask(on, result, time=None, kind="static"):
        load = {"kind": "temperature_result", "bodies": ids(1), "result_id": "res_1", **({} if time is None else {"time": time})}
        return run_study(on, study(kind, solver=CPU, supports=hold, loads=[load]), {1: ALU}, temperatures={"res_1": result}, confidence=False)

    for kind in ("static", "nonlinear_static"):
        # the moved mesh has the same number of nodes and elements: the fingerprint of the mesh tells them apart
        for on, result, time, code in ((moved, steady, None, "temperature_mesh_mismatch"), (box_mesh(), steady, None, "temperature_mesh_mismatch"),
                                       (mesh, structural, None, "temperature_wrong_type"), (mesh, steady, 5.0, "no_time_axis"),
                                       (mesh, over_time, 25.0, "time_out_of_range")):
            with pytest.raises(InputError, match="res_1") as caught:
                ask(on, result, time, kind)
            assert caught.value.code == code, (kind, caught.value)
    late, early = (np.abs(ask(mesh, over_time, t).steps[-1].node_fields["displacement"]).max() for t in (20.0, 5.0))
    assert late > 1.05 * early  # the time asked for is the time used


# ----------------------------------------------------------------------------------------- curved faces
@pytest.mark.ccx
def test_moment_and_temperature_field_on_curved_faces():
    """One discrete problem on both backends under "calculix": the deck carries the platform's nodal forces of a moment."""
    box = box_mesh((1.0, 1.0, 0.2), (2, 4, 2))
    r, t = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]  # a quarter of a thick cylinder, mid nodes on it too
    mesh = replace(box, nodes=np.column_stack([r * np.cos(t), r * np.sin(t), box.nodes[:, 2]]))
    mesh.validate()
    for loads in ([{"kind": "moment", "faces": ids(X1), "vector": [300.0, -200.0, 500.0]}],
                  [{"kind": "temperature_linear", "bodies": ids(1), "temperature": 320.0, "gradient": [60.0, -30.0, 90.0]}]):
        spec = study(solver={**CPU, "integration": "calculix"}, supports=[{"kind": "fixed", "faces": ids(Y0)}], loads=loads)
        _, ours, _ = run(mesh, spec, "inhouse")
        _, theirs, _ = run(mesh, spec, "ccx")
        close(theirs["displacement"], ours["displacement"], 1e-9)
        close(theirs["reaction_force"], ours["reaction_force"], 1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_all_three_together_and_with_a_confidence_card(backend):
    """The card is built and none of its checks fails for a model with a moment, an edge support and a temperature field."""
    mesh = box_mesh((0.2, 0.03, 0.02), (8, 2, 2))
    spec = study(solver=CPU, supports=[{"kind": "fixed", "faces": ids(X0)}, edge(X1, Z0, uz=0)],
                 loads=[{"kind": "moment", "faces": ids(X1), "vector": [4.0, -20.0, 9.0]},
                        {"kind": "temperature_linear", "bodies": ids(1), "temperature": 320.0, "gradient": [0, 0, 400.0]}])
    result = run_study(mesh, spec, {1: ALU}, backend=backend)
    assert result.confidence is not None
    assert not [f"{c.name}: {c.message}" for c in [*result.checks, *result.confidence.checks] if c.status == "fail"]


@pytest.mark.ccx
def test_a_calculix_run_carries_the_same_stress_error_estimate():
    """The same mesh, integration points and estimator as in-house. Tolerance 1e-4: CalculiX prints the stress with 7 digits."""
    mesh = box_mesh((0.2, 0.05, 0.05), (4, 2, 2))
    spec = study(solver={**CPU, "integration": "calculix"}, supports=[{"kind": "fixed", "faces": ids(X0)}],
                 loads=[{"kind": "force", "faces": ids(X1), "vector": [0.0, 0.0, -500.0]}])
    ours, theirs = (run_study(mesh, spec, {1: ALU}, backend=b) for b in ("inhouse", "ccx"))
    for result in (ours, theirs):
        assert result.steps[-1].meta["stress_error_relative"] == result.summary["stress_error_relative"] > 0.01
    close(theirs.steps[-1].elem_fields["stress_error"], ours.steps[-1].elem_fields["stress_error"], 1e-4)
    off = spec.model_copy(update={"solver": spec.solver.model_copy(update={"extra": {"error_estimate": False}})})
    assert "stress_error" not in run_study(mesh, off, {1: ALU}, backend="ccx", confidence=False).steps[-1].elem_fields
