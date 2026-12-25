"""The Newton driver: increment control, line search, failure reporting, restart, cancellation, determinism."""

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from nonlinear_helpers import face_dofs, traction_vector, uniaxial_supports

from fea.core.errors import ConvergenceError, InputError, JobCancelled, NotSupportedError
from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.core.testing import box_mesh
from fea.nonlinear import (
    ElementKernel,
    NewtonControls,
    TangentPattern,
    resolve_model,
    solve_nonlinear,
)

E, SY = 200e9, 250e6
ELASTIC = Material(name="elastic", youngs_modulus=E, poisson_ratio=0.3, density=7800.0)
EPP = Material(name="epp", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, yield_strength=SY)
HARDENING = Material(name="hardening", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, plastic_curve=[(SY, 0.0), (SY + 10e9, 1.0)])


def _cantilever(divisions=(10, 1, 1)):
    mesh = box_mesh((1.0, 0.05, 0.05), divisions)
    mat = Material(name="beam", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
    force = 4.0 * E * (0.05 * 0.05**3 / 12.0)
    f_ext = traction_vector(mesh, 2, (0.0, 0.0, force / 0.05**2))
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)])
    return mesh, mat, f_ext, fixed


def test_failed_increments_are_cut_and_quick_ones_grow():
    mesh, mat, f_ext, fixed = _cantilever()
    reference = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model="svk",
                                options=NonlinearOptions(initial_increment=0.05, max_increment=0.05))
    res = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model="svk",
                          options=NonlinearOptions(initial_increment=1.0), controls=NewtonControls(max_iterations=6))
    failed = [r for r in res.reports if not r.converged]
    good = [r for r in res.reports if r.converged]
    assert failed and failed[0].increment == 1.0 and "no convergence in 6 iterations" in failed[0].reason
    assert good[0].increment == pytest.approx(failed[-1].increment * 0.25) or good[0].increment < 1.0
    assert res.summary["cuts"] == len(failed) and res.summary["increments"] == len(good)
    assert any(b.increment > a.increment for a, b in zip(good, good[1:], strict=False))  # growth after quick convergence
    assert good[-1].load_factor == 1.0
    # the elastic answer does not depend on the path taken
    assert np.abs(res.state.u - reference.state.u).max() < 1e-7 * np.abs(reference.state.u).max()
    # the history is what the confidence gates read
    history = res.increment_history()
    assert [h["cutback"] for h in history] == [not r.converged for r in res.reports]
    assert res.steps[-1].meta["converged"] and res.steps[-1].meta["iterations"] == good[-1].iterations
    assert res.steps[0].meta["cut_backs"] == len(failed) or res.steps[0].meta["cut_backs"] >= 1
    gates = pytest.importorskip("fea.studies.gates")
    checks = {c.name: c.status for c in gates.nonlinear_gates(history, max_iterations=6)}
    assert checks[gates.NL_CONVERGED] == "pass"


def test_line_search_engages_and_does_not_change_the_answer():
    mesh, mat, f_ext, fixed = _cantilever()
    opts = NonlinearOptions(initial_increment=0.25, max_increment=1.0)
    with_ls = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model="svk", options=opts)
    without = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model="svk", options=opts,
                              controls=NewtonControls(line_search=False))
    assert sum(r.line_search_steps for r in with_ls.reports) >= 1
    assert sum(r.line_search_steps for r in without.reports) == 0
    assert np.abs(with_ls.state.u - without.state.u).max() < 1e-8 * np.abs(without.state.u).max()


def test_convergence_error_carries_the_history_at_a_limit_load():
    """A perfectly plastic bar pulled by a force 20 % above its yield load has no equilibrium."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    f_ext = traction_vector(mesh, 2, (1.2 * SY, 0.0, 0.0))
    with pytest.raises(ConvergenceError) as info:
        solve_nonlinear(mesh, {1: EPP}, f_ext=f_ext, fixed_dofs=uniaxial_supports(mesh), model="j2_small",
                        options=NonlinearOptions(initial_increment=0.25, min_increment=1e-4))
    err = info.value
    assert err.code == "not_converged" and "last converged load factor" in err.hint
    # equilibrium exists up to the yield load, load factor 1 / 1.2
    assert 1.0 / 1.2 - 2e-3 < err.details["last_load_factor"] <= 1.0 / 1.2 + 1e-12
    assert err.details["reports"][-1]["converged"] is False and err.details["reports"][-1]["residuals"]
    assert err.partial.converged is False and err.partial.steps
    assert err.partial.steps[-1].value == pytest.approx(err.details["last_load_factor"])
    assert np.abs(err.partial.steps[-1].elem_fields["stress_ip"][..., 0]).max() <= SY * (1 + 1e-8)
    import json

    json.dumps(err.to_dict())  # the history is JSON-safe


def test_max_increments_is_enforced():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    f_ext = traction_vector(mesh, 2, (1e6, 0.0, 0.0))
    with pytest.raises(ConvergenceError, match="max_increments"):
        solve_nonlinear(mesh, {1: ELASTIC}, f_ext=f_ext, fixed_dofs=uniaxial_supports(mesh), model="linear_elastic",
                        options=NonlinearOptions(initial_increment=0.01, max_increment=0.01, max_increments=3))


def test_missing_support_is_reported_not_crashed():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    f_ext = traction_vector(mesh, 2, (1e6, 0.0, 0.0))
    with pytest.raises(ConvergenceError) as info:
        solve_nonlinear(mesh, {1: ELASTIC}, f_ext=f_ext, fixed_dofs=face_dofs(mesh, 1, 0), model="linear_elastic",
                        options=NonlinearOptions(initial_increment=1.0, min_increment=0.5))
    assert info.value.reports and not info.value.reports[-1].converged
    assert "singular" in info.value.reports[-1].reason and "singular" in info.value.message


def test_progress_and_cancel():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    f_ext = traction_vector(mesh, 2, (1e6, 0.0, 0.0))
    seen = []
    solve_nonlinear(mesh, {1: ELASTIC}, f_ext=f_ext, fixed_dofs=uniaxial_supports(mesh), model="svk",
                    options=NonlinearOptions(initial_increment=0.25, max_increment=0.25), progress=lambda frac, msg: seen.append((frac, msg)))
    assert [round(f, 12) for f, _ in seen] == [0.25, 0.5, 0.75, 1.0] and "increment 4" in seen[-1][1]
    with pytest.raises(JobCancelled):
        solve_nonlinear(mesh, {1: ELASTIC}, f_ext=f_ext, fixed_dofs=uniaxial_supports(mesh), model="svk",
                        options=NonlinearOptions(initial_increment=0.25, max_increment=0.25), cancel=lambda: len(seen) >= 4)


def test_restart_from_a_state_continues_the_same_path():
    """Load a hardening bar to 300 MPa in one call, or to 270 MPa and then on to 300 MPa in a second call."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    fixed = uniaxial_supports(mesh)
    full = traction_vector(mesh, 2, (300e6, 0.0, 0.0))
    one = solve_nonlinear(mesh, {1: HARDENING}, f_ext=full, fixed_dofs=fixed, model="j2_small")
    first = solve_nonlinear(mesh, {1: HARDENING}, f_ext=0.9 * full, fixed_dofs=fixed, model="j2_small")
    second = solve_nonlinear(mesh, {1: HARDENING}, f_ext=lambda t: (0.9 + 0.1 * t) * full, fixed_dofs=fixed, model="j2_small",
                             initial_state=first.state)
    assert first.state.peeq.max() > 0
    assert np.abs(second.state.u - one.state.u).max() < 1e-10 * np.abs(one.state.u).max()
    assert np.abs(second.state.peeq - one.state.peeq).max() < 1e-12


def test_a_custom_linear_solve_gives_the_same_answer():
    mesh, mat, f_ext, fixed = _cantilever((6, 1, 1))
    calls = []

    def solve(a, b):
        calls.append(a.shape[0])
        assert a.format == "csr" and a.has_sorted_indices and abs(a - a.T).max() < 1e-9 * abs(a).max()
        return spla.spsolve(a.tocsc(), b)

    opts = NonlinearOptions(initial_increment=0.5)
    custom = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model="svk", options=opts, linear_solve=solve)
    default = solve_nonlinear(mesh, {1: mat}, f_ext=f_ext, fixed_dofs=fixed, model="svk", options=opts)
    assert calls and set(calls) == {mesh.n_dof - fixed.size}
    assert np.abs(custom.state.u - default.state.u).max() < 1e-9 * np.abs(default.state.u).max()
    assert default.summary["linear_solver"] == "superlu" and all(r.negative_pivots == 0 for r in default.reports)


def test_negative_pivots_flag_an_unstable_tangent():
    """St. Venant-Kirchhoff loses stability in strong confined compression (stretch below 1 / sqrt 3)."""
    mesh = box_mesh((0.2, 0.2, 0.2), (2, 2, 2))
    boundary = np.unique(mesh.tris)
    fixed = (3 * boundary[:, None] + np.arange(3)).reshape(-1)

    def values(t):
        return (mesh.nodes[boundary] @ (np.diag([1.0 - 0.5 * t, 1.0, 1.0]) - np.eye(3)).T).reshape(-1)

    res = solve_nonlinear(mesh, {1: ELASTIC}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, fixed_values=values, model="svk",
                          options=NonlinearOptions(initial_increment=0.1, max_increment=0.1))
    by_stretch = {round(1.0 - 0.5 * r.load_factor, 2): r for r in res.reports}
    assert by_stretch[0.8].negative_pivots == 0 and by_stretch[0.8].stiffness_sign == 1
    assert by_stretch[0.5].negative_pivots > 0 and by_stretch[0.5].stiffness_sign == -1
    assert res.steps[-1].meta["negative_pivots"] > 0


def test_threads_and_chunks_do_not_change_a_single_bit():
    mesh = box_mesh((0.1, 0.1, 0.1), (4, 4, 4))
    rng = np.random.default_rng(5)
    u = rng.uniform(-1.0, 1.0, mesh.n_dof) * 2e-4
    pattern = TangentPattern(mesh.tets, mesh.n_nodes)
    results = []
    for threads in (1, 8, 8):
        kernel = ElementKernel(mesh, {1: HARDENING}, "j2_log", threads=threads, chunk_elements=32)
        ev = kernel.evaluate(u, kernel.new_state(), pattern=pattern)
        kernel.close()
        results.append((ev.f_int.copy(), ev.blocks.copy(), ev.state.peeq.copy()))
    for other in results[1:]:
        for a, b in zip(results[0], other, strict=True):
            assert np.array_equal(a, b)
    assert results[0][2].max() > 0


def test_the_kernel_takes_its_threads_from_the_lane_or_the_machine_when_none_are_given(monkeypatch):
    """No count from the caller: the lane's count in a worker, else the machine's ``cpu_threads``, at most eight."""
    import os
    import types

    from fea.engine import worker
    from fea.nonlinear import kernels
    from fea.nonlinear.linsolve import SparseLU

    def machine(cpu_threads: int) -> None:
        monkeypatch.setattr("fea.core.config.settings", lambda: types.SimpleNamespace(cpu_threads=cpu_threads, lane_threads=None))

    assert kernels.MAX_DEFAULT_THREADS == 8
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    for cpu_threads, want in ((1, 1), (6, 6), (8, 8), (16, 8), (64, 8)):
        machine(cpu_threads)
        assert kernels.default_threads() == want
    # a worker of the engine: the lane's count wins over the machine's, in both directions
    machine(16)
    for lane, want in ((3, 3), (12, 8)):
        for name, value in worker.lane_environment("cpu", lane).items():
            monkeypatch.setenv(name, value)
        assert kernels.default_threads() == want
    machine(2)
    assert kernels.default_threads() == 8
    monkeypatch.setenv("OMP_NUM_THREADS", "3,2")  # nested levels: the first one counts
    assert kernels.default_threads() == 3
    for unusable in ("", "0", "many"):  # as if it were not set
        monkeypatch.setenv("OMP_NUM_THREADS", unusable)
        assert kernels.default_threads() == 2

    # the kernel and the run's record use that count; a count that is given is taken as it is
    cores = os.cpu_count() or 1
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    for given, want in ((None, 3), (1, 1), (12, 12)):
        kernel = ElementKernel(mesh, {1: ELASTIC}, "svk", threads=given)
        assert kernel.threads == min(want, cores)
        kernel.close()
    res = solve_nonlinear(mesh, {1: ELASTIC}, f_ext=traction_vector(mesh, 2, (1e6, 0.0, 0.0)), fixed_dofs=uniaxial_supports(mesh),
                          model="linear_elastic", controls=NewtonControls(element_device="cpu"), linear_solve=SparseLU())
    assert res.summary["threads"] == min(3, cores)


def test_model_selection_and_input_errors():
    opts = NonlinearOptions
    assert resolve_model("auto", opts(large_deformation=False, plasticity=True), {1: EPP}) == "j2_small"
    assert resolve_model("auto", opts(large_deformation=False, plasticity=True), {1: ELASTIC}) == "linear_elastic"
    assert resolve_model("auto", opts(large_deformation=False, plasticity=False), {1: EPP}) == "linear_elastic"
    assert resolve_model("auto", opts(large_deformation=True, plasticity=False), {1: EPP}) == "svk"
    assert resolve_model("auto", opts(), {1: EPP}) == "j2_log"
    assert resolve_model("neo_hookean", opts(), {1: EPP}) == "neo_hookean"
    with pytest.raises(NotSupportedError):
        resolve_model("neo_hookean_j2", opts(), {1: EPP})
    with pytest.raises(InputError):
        resolve_model("mooney", opts(), {1: EPP})

    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    f_ext = traction_vector(mesh, 2, (1e6, 0.0, 0.0))
    fixed = uniaxial_supports(mesh)
    with pytest.raises(InputError, match="no material"):
        solve_nonlinear(mesh, {2: ELASTIC}, f_ext=f_ext, fixed_dofs=fixed)
    with pytest.raises(InputError, match="duplicates"):
        solve_nonlinear(mesh, {1: ELASTIC}, f_ext=f_ext, fixed_dofs=np.concatenate([fixed, fixed[:1]]))
    with pytest.raises(InputError, match="f_ext"):
        solve_nonlinear(mesh, {1: ELASTIC}, f_ext=f_ext[:-1], fixed_dofs=fixed)
    with pytest.raises(InputError, match="softens"):
        bad = Material(name="bad", youngs_modulus=E, poisson_ratio=0.3, density=1.0, plastic_curve=[(SY, 0.0), (1e6, 1e-6)])
        solve_nonlinear(mesh, {1: bad}, f_ext=f_ext, fixed_dofs=fixed, model="j2_small")
    # with default options and a material that can yield, "auto" is finite-strain J2
    res = solve_nonlinear(mesh, {1: EPP}, f_ext=f_ext, fixed_dofs=fixed)
    assert res.model == "j2_log" and res.converged and res.steps[-1].kind == "increment" and res.steps[-1].value == 1.0
    assert set(res.steps[-1].node_fields) == {"displacement", "stress", "strain", "plastic_strain", "reaction_force"}


def test_default_solve_through_the_solver_engine_matches_superlu():
    """Large systems go to the CPU chain of ``fea.solvers`` (float64, MUMPS first); forced here on a small one."""
    pytest.importorskip("fea.solvers.api")
    from fea.nonlinear.linsolve import SessionSolve, SparseLU

    mesh, mat, f_ext, fixed = _cantilever((6, 1, 1))
    opts = NonlinearOptions(initial_increment=1.0)
    with SessionSolve(device="cpu", small_system_dof=0) as engine:
        via_engine = solve_nonlinear(mesh, {1: mat}, f_ext=0.25 * f_ext, fixed_dofs=fixed, model="svk", options=opts, linear_solve=engine)
        used, notes = dict(engine.stats["by_backend"]), list(engine.stats["notes"])
        assert via_engine.summary["linear_solver"] == engine.info["backend"]
    via_superlu = solve_nonlinear(mesh, {1: mat}, f_ext=0.25 * f_ext, fixed_dofs=fixed, model="svk", options=opts, linear_solve=SparseLU())
    print("solver engine backends used:", used)
    assert sum(used.values()) == via_engine.summary["iterations"] and "cudss" not in used
    assert set(used) == {"mumps"} or notes, "another backend answered without a note saying why"
    assert np.abs(via_engine.state.u - via_superlu.state.u).max() < 1e-8 * np.abs(via_superlu.state.u).max()


def test_a_node_shared_by_two_bodies_holds_the_mean_of_its_per_body_values():
    """The results contract: nodal fields average inside each body first, then across the bodies at a node."""
    from fea.nonlinear.recovery import to_nodes

    mesh = box_mesh((2.0, 1.0, 1.0), (4, 1, 1))
    centroid_x = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0]
    mesh.tet_body[:] = np.where(centroid_x < 0.5, 1, 2)  # body 1 is a quarter of the bar, body 2 the rest
    field = np.where(mesh.tet_body == 1, 1.0, 3.0)[:, None] * np.ones((1, 4))
    nodal = to_nodes(mesh, field)
    in_1 = np.zeros(mesh.n_nodes, dtype=bool)
    in_2 = np.zeros(mesh.n_nodes, dtype=bool)
    in_1[mesh.tets[mesh.tet_body == 1]] = True
    in_2[mesh.tets[mesh.tet_body == 2]] = True
    assert (in_1 & in_2).any()
    assert np.allclose(nodal[in_1 & ~in_2], 1.0) and np.allclose(nodal[in_2 & ~in_1], 3.0)
    assert np.allclose(nodal[in_1 & in_2], 2.0)
