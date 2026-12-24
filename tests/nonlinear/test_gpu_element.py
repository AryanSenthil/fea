"""The element kernel on the GPU against the CPU kernel: force, tangent, stress and history to rounding, and whole runs."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import scipy.sparse as sp
from nonlinear_helpers import traction_vector, uniaxial_supports
from test_arc_length import SOFT, bar_study

from fea.core.errors import InputError, SolverError
from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.core.testing import box_mesh
from fea.nonlinear import NewtonControls, SessionSolve, solve_nonlinear
from fea.nonlinear import gpu_element as ge
from fea.nonlinear.assembly import TangentPattern
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.frame import NodalFrame
from fea.nonlinear.kernels import ElementKernel
from fea.nonlinear.linsolve import gpu_usable
from fea.nonlinear.models import FINITE_MODELS, MODELS
from fea.nonlinear.study import option_names, plan_study, run_nonlinear_study

STEEL = Material(name="steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0,
                 plastic_curve=[(250e6, 0.0), (300e6, 0.01), (350e6, 0.05)])
OTHER = Material(name="other", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0, yield_strength=120e6)
MATERIALS = {1: STEEL, 2: OTHER}
#: For whole runs: the weaker body hardens, so it yields without a collapse load.
RUN_MATERIALS = {1: STEEL, 2: Material(name="hardening", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0,
                                       plastic_curve=[(120e6, 0.0), (400e6, 0.1)])}
#: Largest difference of any entry over the largest entry. Measured: 6e-15 on this mesh, 2.2e-14 at 20,250 elements.
AGREE = 1.0e-13
#: The same for whole runs, after some tens of linear solves (each to about 1e-11). Measured: 1e-14 to 1e-12.
RUN_AGREE = 1.0e-9


@pytest.fixture
def card():
    """Skips without a GPU, and checks that the test gave back what it took."""
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    import cupy as cp

    from fea.core.gpu import resolve_device

    with cp.cuda.Device(resolve_device(None)):
        before = cp.get_default_memory_pool().used_bytes()
        yield cp
        gc.collect()  # what a caught error still holds
        assert cp.get_default_memory_pool().used_bytes() <= before


def two_bodies(n: int = 3):
    mesh = box_mesh((1.0, 1.0, 1.0), (n, n, n))
    mesh.tet_body[: mesh.n_tets // 3] = 2
    return mesh


def bent(mesh, size: float) -> np.ndarray:
    """A displacement field with every component of strain in it, some rotation and a rough part."""
    x, y, z = mesh.nodes.T
    u = size * np.stack([np.sin(3 * y) + x**2, x * z, np.cos(2 * x) * y], axis=1)
    return (u + 0.005 * size * np.random.default_rng(1).standard_normal(u.shape)).reshape(-1)


def apart(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    size = np.abs(a).max()
    return float(np.abs(a - b).max() / size) if size > 0.0 else float(np.abs(b).max())


def both(mesh, model: str, fields, *, thermal=None, **options):
    """The increments ``fields`` on the CPU kernel and on the GPU kernel: evaluations of the last one, and the pattern."""
    pattern = TangentPattern(mesh.tets, mesh.n_nodes)
    rule = {"rule_points": options.pop("rule_points", 4)}
    out = []
    for kernel in (ElementKernel(mesh, MATERIALS, model, threads=2, **rule), ge.GpuElementKernel(mesh, MATERIALS, model, **rule, **options)):
        state = kernel.new_state()
        for u in fields:
            ev = kernel.evaluate(u, state, pattern=pattern, thermal=thermal)
            assert ev.ok
            state = ev.state
        if isinstance(ev, ge.DeviceEvaluation):
            ev = ev.to_host(pattern)
        kernel.close()
        out.append(ev)
    return (*out, pattern)


def check_same(a, b) -> None:
    for name in ("f_int", "blocks", "stress_ip", "strain_ip"):
        assert apart(getattr(a, name), getattr(b, name)) < AGREE, name
    assert apart(a.state.plastic_strain, b.state.plastic_strain) < AGREE and apart(a.state.peeq, b.state.peeq) < AGREE
    assert np.array_equal(a.yielding, b.yielding)


# ------------------------------------------------------------------------------ one evaluation
@pytest.mark.gpu
@pytest.mark.parametrize("heated", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_every_model_agrees_with_the_cpu_kernel(card, model, heated):
    mesh = two_bodies()
    thermal = 2e-3 * np.random.default_rng(2).random(mesh.n_tets) if heated else None
    for size, chunk in ((0.01, None), (0.2, 50)):  # the elastic-plastic range, then strains to 0.5 in several chunks
        u = bent(mesh, size)
        a, b, _ = both(mesh, model, (0.6 * u, u), thermal=thermal, chunk_elements=chunk)
        check_same(a, b)
        if model.startswith("j2"):
            assert a.yielding.any() and a.state.peeq.max() > 0.5 * size


@pytest.mark.gpu
@pytest.mark.parametrize("points", [14, 15, 24])
def test_the_other_integration_rules_agree(card, points):
    mesh = two_bodies(2)
    u = bent(mesh, 0.02)
    a, b, _ = both(mesh, "j2_log", (0.6 * u, u), rule_points=points)
    assert b.stress_ip.shape == (mesh.n_tets, points, 6)
    check_same(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("model", sorted(FINITE_MODELS))
def test_equal_principal_stretches_and_large_rotations_agree(card, model):
    """Where the principal axes are not unique (none, one or two different stretches) and under a large rotation."""
    mesh = two_bodies(2)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for stretch in ((1.0, 1.0, 1.0), (1.1, 1.1, 1.1), (1.1, 1.0, 1.0), (1.1, 1.1, 1.0), (1.0 + 1e-9, 1.0, 1.0 - 1e-9)):
        f = turn @ np.diag(stretch)
        u = (mesh.nodes @ (f - np.eye(3)).T).reshape(-1)
        a, b, _ = both(mesh, model, (u,))
        assert apart(a.blocks, b.blocks) < AGREE
        size = 200e9  # stress is compared on the scale of the stiffness: it is zero for a rotation alone
        assert np.abs(a.stress_ip - b.stress_ip).max() < AGREE * size
        assert np.abs(a.f_int - b.f_int).max() < AGREE * size


@pytest.mark.gpu
def test_an_inverted_element_is_reported_and_a_rerun_gives_the_same_bits(card):
    mesh = two_bodies(2)
    u = bent(mesh, 0.05)
    pattern = TangentPattern(mesh.tets, mesh.n_nodes)
    kernel = ge.GpuElementKernel(mesh, MATERIALS, "j2_log")
    state = kernel.new_state()
    first = kernel.evaluate(u, state, pattern=pattern)
    kept = first.blocks.to_host(pattern)
    folded = u.copy()
    folded[0::3] -= 2.0 * mesh.nodes[:, 0]  # x -> -x
    assert not kernel.evaluate(folded, state, pattern=pattern).ok
    not_finite = u.copy()
    not_finite[5] = np.nan
    assert not kernel.evaluate(not_finite, state, pattern=pattern).ok
    again = kernel.evaluate(u, state, pattern=pattern, blocks=first.blocks)  # the memory of the first tangent is reused
    assert again.blocks.values is first.blocks.values
    assert np.array_equal(again.blocks.to_host(pattern), kept) and np.array_equal(again.f_int, first.f_int)
    assert np.array_equal(again.stress_ip, first.stress_ip)
    force_only = kernel.evaluate(u, state, tangent=False)
    assert force_only.blocks is None and np.array_equal(force_only.f_int, first.f_int)
    kernel.close()
    kernel.close()  # safe to call twice
    with pytest.raises(SolverError) as info:
        kernel.evaluate(u, state)
    assert info.value.code == "kernel_closed"


@pytest.mark.gpu
def test_a_tangent_on_the_card_does_what_the_host_array_does(card):
    """Sub-matrices, diagonal, rotated axes at some nodes and the stiffness of a follower load."""
    mesh = two_bodies(2)
    u = bent(mesh, 0.02)
    pattern = TangentPattern(mesh.tets, mesh.n_nodes)
    kernel = ge.GpuElementKernel(mesh, MATERIALS, "svk")
    tangent = kernel.evaluate(u, kernel.new_state(), pattern=pattern).blocks
    host = tangent.to_host(pattern)

    nodes = mesh.face_nodes(2)
    axes = np.linalg.qr(np.random.default_rng(3).standard_normal((nodes.size, 3, 3)))[0]
    frame = NodalFrame(nodes, axes, mesh.n_nodes).bind(pattern)
    load = FollowerPressure(mesh, [([4], 3e9)], pattern, stiffness="full")
    for blocks in (host, tangent):
        load.evaluate(u, blocks=blocks, scale=0.7)
        frame.rotate_blocks(blocks)
    assert apart(host, tangent.to_host(pattern)) < AGREE
    assert apart(pattern.diagonal(host), pattern.diagonal(tangent)) < AGREE

    fixed = np.unique(uniaxial_supports(mesh))
    free = np.setdiff1d(np.arange(mesh.n_dof), fixed)
    for rows, cols in ((free, free), (free, fixed)):
        sub = pattern.submatrix(rows, cols)
        want = pattern.to_csr(host)[rows][:, cols]
        here, there = sub.matrix(tangent), tangent.matrix(sub).get()
        assert sp.issparse(here) and abs(here - there).max() == 0.0
        assert abs(want - here).max() < AGREE * abs(want).max()
    kernel.close()


# ------------------------------------------------------------------------------ the linear solve
@pytest.mark.gpu
def test_the_linear_solve_takes_a_matrix_that_is_on_the_card(card, monkeypatch):
    import cupyx.scipy.sparse as csp

    from fea.core.gpu import resolve_device

    index = resolve_device(None)
    n = 5000
    a = sp.csr_matrix(sp.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(n, n)))
    b = np.random.default_rng(4).standard_normal(n)
    with SessionSolve() as solver:
        assert solver.takes_matrix_on(index, n) and not solver.takes_matrix_on(index + 1, n)
        assert not solver.takes_matrix_on(index, 100)  # small systems are solved in this process
        for k in range(3):
            system = sp.csr_matrix(a + 0.1 * k * sp.identity(n, format="csr"))
            x = solver(csp.csr_matrix(system), b)
            assert np.linalg.norm(b - system @ x) < 1e-11 * np.linalg.norm(b)
            assert solver.info["backend"] == "cudss" and solver.info["negative_pivots"] == 0
            y = solver.again(2.0 * b)
            assert apart(2.0 * x, y) < 1e-11
        assert solver.stats["refactorizations"] == 2 and solver.stats["further_right_hand_sides"] == 3
    monkeypatch.setattr("fea.nonlinear.linsolve.ACCEPT_BACKWARD", -1.0)  # nor may a small backward error save an answer
    with SessionSolve(accept_residual=1e-30) as strict:  # every answer misses: the host gets the system
        x = strict(csp.csr_matrix(a), b)
        assert strict.info["backend"] == "superlu" and strict.stats["gpu_missed"] == 1
        assert np.linalg.norm(b - a @ x) < 1e-11 * np.linalg.norm(b)
    with SessionSolve(device="cpu") as cpu:
        assert not cpu.takes_matrix_on(index, 10**6)


# ------------------------------------------------------------------------------ whole runs
def pull(mesh, device: str, solver=None, model: str = "j2_log"):
    f_ext = traction_vector(mesh, 2, (200e6, 0.0, 10e6))
    return solve_nonlinear(mesh, RUN_MATERIALS, f_ext=f_ext, fixed_dofs=np.unique(uniaxial_supports(mesh)), model=model,
                           linear_solve=solver, options=NonlinearOptions(initial_increment=0.25, max_increment=0.25),
                           controls=NewtonControls(element_device=device, threads=2))


def check_same_run(a, b) -> None:
    assert [r.iterations for r in a.reports] == [r.iterations for r in b.reports]
    assert apart(a.u, b.u) < RUN_AGREE and apart(a.state.peeq, b.state.peeq) < RUN_AGREE
    for name, field in a.steps[-1].node_fields.items():
        assert apart(field, b.steps[-1].node_fields[name]) < RUN_AGREE, name


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["superlu", "cudss"])
def test_a_run_gives_the_cpu_answer_with_either_linear_solver(card, backend):
    mesh = two_bodies(3)
    runs = []
    for device in ("cpu", "gpu"):
        with SessionSolve(backend=backend) as solver:
            runs.append(pull(mesh, device, solver))
    cpu, gpu = runs
    assert cpu.summary["element_device"] == "cpu" and gpu.summary["element_device"].startswith("cuda:")
    assert gpu.summary["linear_solver"] == backend and gpu.summary["max_peeq"] > 1e-3
    check_same_run(cpu, gpu)


@pytest.mark.gpu
def test_arc_length_with_yielding_follower_pressure_and_oblique_supports_gives_the_cpu_path(card):
    angle = 0.5
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    runs = []
    for device in ("cpu", "gpu"):
        mesh, study, _, _ = bar_study(pressure=True, turn=turn, material=SOFT, extra={"nl_element_device": device})
        runs.append(run_nonlinear_study(mesh, study, {1: SOFT}))
    cpu, gpu = runs
    assert cpu.summary["element_device"] == "cpu" and gpu.summary["element_device"].startswith("cuda:")
    assert gpu.provenance.backend == "inhouse-gpu" and gpu.provenance.device == gpu.summary["element_device"]
    assert gpu.summary["limit_load_factor"] == pytest.approx(cpu.summary["limit_load_factor"], rel=1e-7)
    a, b = ([s.value for s in r.steps] for r in runs)
    assert len(a) == len(b) and np.allclose(a, b, rtol=1e-7, atol=0.0)
    assert apart(cpu.steps[-1].node_fields["displacement"], gpu.steps[-1].node_fields["displacement"]) < 1e-7


@pytest.mark.gpu
def test_a_card_that_fills_up_during_the_run_hands_over_to_the_cpu(card, monkeypatch):
    mesh = two_bodies(2)
    want = pull(mesh, "cpu")
    evaluate, calls = ge.GpuElementKernel._evaluate, []

    def crowded(self, *args):
        calls.append(1)
        if len(calls) == 9:
            raise card.cuda.memory.OutOfMemoryError(1 << 30, 1 << 30)
        return evaluate(self, *args)

    monkeypatch.setattr(ge.GpuElementKernel, "_evaluate", crowded)
    got = pull(mesh, "gpu")
    assert len(calls) == 9 and got.summary["element_device"] == "cpu"
    assert "moved to the CPU during the run" in got.summary["element_device_note"]
    check_same_run(want, got)


# ------------------------------------------------------------------------------ which kernel runs
def test_the_choice_of_the_kernel_and_its_study_option(monkeypatch):
    mesh = two_bodies(2)
    assert "nl_element_device" in option_names()
    with pytest.raises(InputError, match="unknown element_device"):
        pull(mesh, "tpu")
    _, study, _, _ = bar_study(extra={"nl_element_device": "tpu"})
    assert any("nl_element_device must be one of auto, cpu, gpu" in p for p in plan_study(study).problems)
    _, study, _, _ = bar_study()
    assert plan_study(study).controls.element_device == "auto"
    study.solver.device = "cpu"  # a study kept off the GPU keeps its elements off it too
    assert plan_study(study).controls.element_device == "cpu"

    monkeypatch.setattr("fea.nonlinear.linsolve.gpu_usable", lambda: (False, "no CUDA device was found"))
    kernel, why = ge.choose_kernel(mesh, MATERIALS, "svk", device="gpu")
    assert isinstance(kernel, ElementKernel) and why == "no CUDA device was found"
    kernel.close()
    monkeypatch.setattr(ge, "GPU_MIN_ELEMENTS", 1)
    kernel, why = ge.choose_kernel(mesh, MATERIALS, "svk")  # nobody asked for the GPU, so there is nothing to explain
    assert isinstance(kernel, ElementKernel) and why == ""
    kernel.close()


@pytest.mark.gpu
def test_auto_takes_the_gpu_from_the_measured_size_on(card, monkeypatch):
    mesh = two_bodies(2)
    assert mesh.n_tets < ge.GPU_MIN_ELEMENTS
    for size, options, on_gpu in ((ge.GPU_MIN_ELEMENTS, {}, False), (mesh.n_tets, {}, True), (mesh.n_tets, {"keep_off_gpu": True}, False)):
        monkeypatch.setattr(ge, "GPU_MIN_ELEMENTS", size)
        kernel, why = ge.choose_kernel(mesh, MATERIALS, "svk", **options)
        assert isinstance(kernel, ge.GpuElementKernel) is on_gpu and why == ""
        kernel.close()
