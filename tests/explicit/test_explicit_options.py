"""Loads, supports, damping, mass scaling, the step control and the error paths of the explicit run."""

import dataclasses

import numpy as np
import pytest
from explicit_cases import dofs, material, wave_speeds

from fea.core.errors import InputError, JobCancelled, SolverError
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ENERGY_KEYS,
    ExplicitOptions,
    NodalLoad,
    PrescribedMotion,
    lumped_mass,
    run_explicit,
    stable_time_step,
)

pytestmark = pytest.mark.gpu

MAT = material()
NO_VISCOSITY = dict(bulk_viscosity_linear=0.0, bulk_viscosity_quadratic=0.0)


def block(divisions=(4, 2, 2)):
    return box_mesh((0.1, 0.05, 0.05), divisions)


def last(result, field):
    return result.steps[-1].node_fields[field]


# ------------------------------------------------------------------------------------------ loads
def test_body_acceleration_gives_free_fall_without_stress():
    mesh = block()
    g, duration = np.array([0.0, 0.0, -9.81]), 2.0e-4
    result = run_explicit(mesh, {1: MAT}, duration=duration, output_interval=duration, dtype="float64",
                          options=ExplicitOptions(body_acceleration=g))
    np.testing.assert_allclose(last(result, "displacement"), np.tile(0.5 * g * duration**2, (mesh.n_nodes, 1)), rtol=1e-10, atol=1e-18)
    np.testing.assert_allclose(last(result, "velocity"), np.tile(g * duration, (mesh.n_nodes, 1)), rtol=1e-10, atol=1e-14)
    assert np.abs(last(result, "stress")).max() < 1e-3  # pascals: a lumped mass needs the lumped body force for this
    mass = lumped_mass(mesh, {1: MAT}).sum()
    e = result.energy
    assert e["external"][-1] == pytest.approx(mass * 9.81 * 0.5 * 9.81 * duration**2, rel=1e-10)
    assert e["kinetic"][-1] == pytest.approx(e["external"][-1], rel=1e-10)
    assert result.mass_total == pytest.approx(MAT.density * 0.1 * 0.05 * 0.05, rel=1e-12)


def test_body_acceleration_may_depend_on_time():
    mesh = block()
    amp, omega, duration = 50.0, 2.0e4, 3.0e-4
    result = run_explicit(mesh, {1: MAT}, duration=duration, output_interval=duration, dtype="float64",
                          options=ExplicitOptions(body_acceleration=lambda t: (amp * np.sin(omega * t), 0.0, 0.0)))
    exact = amp / omega**2 * (omega * duration - np.sin(omega * duration))
    assert last(result, "displacement")[:, 0] == pytest.approx(exact, rel=1e-4)
    assert np.abs(last(result, "displacement")[:, 1:]).max() < 1e-12 * exact


def test_the_three_ways_to_give_a_load_agree():
    mesh = block()
    pattern = np.zeros((mesh.n_nodes, 3))
    pattern[mesh.face_nodes(BOX_FACES["x1"]), 0] = 10.0
    duration = 6.0e-5
    fixed = dofs(mesh.face_nodes(BOX_FACES["x0"]))

    def ramp(t):
        return min(t / 2.0e-5, 1.0)

    def run(f_ext, dtype="float64"):
        return run_explicit(mesh, {1: MAT}, duration=duration, f_ext=f_ext, fixed_dofs=fixed, output_interval=duration, dtype=dtype)

    constant = [run(pattern), run(NodalLoad(pattern)), run(pattern.reshape(-1)), run(lambda t: pattern)]
    for other in constant[1:]:
        np.testing.assert_allclose(last(other, "displacement"), last(constant[0], "displacement"), rtol=1e-12, atol=1e-22)
    varying = [run(NodalLoad(pattern, ramp)), run(lambda t: ramp(t) * pattern), run([NodalLoad(0.25 * pattern, ramp), NodalLoad(0.75 * pattern, ramp)])]
    for other in varying[1:]:
        np.testing.assert_allclose(last(other, "displacement"), last(varying[0], "displacement"), rtol=1e-11, atol=1e-22)
        assert other.energy["external"][-1] == pytest.approx(varying[0].energy["external"][-1], rel=1e-10)
    assert np.abs(last(varying[0], "displacement") - last(constant[0], "displacement")).max() > 1e-12  # the ramp matters


def test_a_uniform_force_accelerates_a_free_block_rigidly():
    mesh = block()
    mass = lumped_mass(mesh, {1: MAT})
    accel, duration = 3.0, 1.0e-4
    load = np.zeros((mesh.n_nodes, 3))
    load[:, 1] = accel * mass  # a force in proportion to the nodal mass moves the block without straining it
    result = run_explicit(mesh, {1: MAT}, duration=duration, f_ext=load, output_interval=duration, dtype="float64")
    assert last(result, "displacement")[:, 1] == pytest.approx(0.5 * accel * duration**2, rel=1e-10)
    assert result.energy["strain"][-1] < 1e-20 * result.energy["kinetic"][-1] + 1e-30


# ---------------------------------------------------------------------------------------- supports
def test_prescribed_motion_is_followed_exactly_and_its_work_is_counted():
    mesh = block()
    cd, _ = wave_speeds(MAT)
    duration = 8 * 0.1 / cd
    travel = 2.0e-5

    def history(t):
        s = min(t / duration, 1.0)
        return s * s * (3.0 - 2.0 * s)

    left, right = mesh.face_nodes(BOX_FACES["x0"]), mesh.face_nodes(BOX_FACES["x1"])
    scale = np.linspace(1.0, 1.0, len(right)) * travel
    moves = [PrescribedMotion(dofs(right, (0,)), history, scale), PrescribedMotion(dofs(left, (1,)), history, -0.5 * travel)]
    result = run_explicit(mesh, {1: MAT}, duration=duration, fixed_dofs=dofs(left, (0, 2)), prescribed=moves, output_interval=duration / 5,
                          dtype="float64")
    for step in result.steps:
        np.testing.assert_allclose(step.node_fields["displacement"][right, 0], travel * history(step.value), rtol=1e-12, atol=1e-20)
        np.testing.assert_allclose(step.node_fields["displacement"][left, 1], -0.5 * travel * history(step.value), rtol=1e-12, atol=1e-20)
        assert np.abs(step.node_fields["displacement"][left][:, [0, 2]]).max() == 0.0
    e = result.energy
    assert e["external"][-1] > 0.0  # the grips put energy in
    assert e["strain"][-1] > 0.5 * e["external"][-1]
    assert e["balance_error"][2:].max() < 0.01
    assert last(result, "stress")[:, 0].mean() == pytest.approx(MAT.youngs_modulus * travel / 0.1, rel=0.1)  # roughly E times strain


# --------------------------------------------------------------------------------- damping, viscosity
def test_mass_damping_slows_a_free_block_exponentially():
    mesh = block()
    alpha, duration, speed = 2.0e4, 1.0e-4, 2.0
    result = run_explicit(mesh, {1: MAT}, duration=duration, initial_velocity=(speed, 0.0, 0.0), output_interval=duration / 4, dtype="float64",
                          options=ExplicitOptions(mass_damping=alpha))
    for step in result.steps:
        # the damping term is centred in the step: (1 - a dt / 2) / (1 + a dt / 2) per step against exp(-a dt)
        assert step.node_fields["velocity"][:, 0] == pytest.approx(speed * np.exp(-alpha * step.value), rel=1e-4)
    e = result.energy
    assert e["damping"][-1] == pytest.approx(e["kinetic"][0] - e["kinetic"][-1], rel=1e-3)  # second order in alpha dt
    assert e["balance_error"].max() < 1e-3
    assert e["kinetic"][-1] / e["kinetic"][0] == pytest.approx(np.exp(-2 * alpha * duration), rel=1e-3)


def test_bulk_viscosity_takes_energy_out_of_a_vibration_and_reports_it():
    mesh = block()
    x = mesh.nodes
    v0 = np.column_stack([np.sin(np.pi * x[:, 0] / 0.1), np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes)])
    cd, _ = wave_speeds(MAT)
    duration = 10 * 0.2 / cd

    def run(**opt):
        return run_explicit(mesh, {1: MAT}, duration=duration, initial_velocity=v0, output_interval=duration, dtype="float64",
                            options=ExplicitOptions(energy_interval=duration / 50, **opt))

    plain, viscous = run(**NO_VISCOSITY), run()
    mechanical = viscous.energy["kinetic"] + viscous.energy["strain"]
    assert plain.energy["viscous"][-1] == 0.0
    assert viscous.energy["viscous"][-1] > 0.01 * mechanical[0]
    assert mechanical[-1] < mechanical[0] - 0.9 * viscous.energy["viscous"][-1]
    assert np.all(np.diff(viscous.energy["viscous"]) >= 0.0)  # dissipation only grows
    assert abs(viscous.energy["shadow_total"][-1] - viscous.energy["shadow_total"][0]) / mechanical[0] < 1e-9  # and it is all accounted for
    assert viscous.dt_max < plain.dt_max  # the linear term costs a little step


# ------------------------------------------------------------------------------------ mass scaling
def graded_block():
    """A block whose cells shrink toward x = 0, so a few elements set the time step."""
    mesh = box_mesh((1.0, 0.05, 0.05), (8, 2, 2))
    nodes = mesh.nodes.copy()
    nodes[:, 0] = 0.1 * nodes[:, 0] ** 2.5
    return dataclasses.replace(mesh, nodes=nodes)


def test_mass_scaling_raises_the_step_and_reports_the_added_mass():
    mesh = graded_block()
    base_dt = stable_time_step(mesh, {1: MAT})
    base_mass = lumped_mass(mesh, {1: MAT}).sum()
    plain = run_explicit(mesh, {1: MAT}, duration=20 * base_dt, output_interval=1.0, dtype="float64")
    assert plain.mass_added == 0.0 and plain.mass_scaled_elements == 0
    assert plain.mass_total == pytest.approx(base_mass, rel=1e-12)

    target = 3.0 * plain.dt_initial
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[:, 0] = np.sin(np.pi * mesh.nodes[:, 0] / 0.1)
    scaled = run_explicit(mesh, {1: MAT}, duration=600 * target, initial_velocity=v0, output_interval=1.0, dtype="float64",
                          options=ExplicitOptions(mass_scaling_dt=target, **NO_VISCOSITY))
    assert scaled.dt_initial >= target * (1 - 1e-9)
    assert scaled.dt_initial < 1.2 * target  # only as much mass as the target needs
    assert 0 < scaled.mass_scaled_elements < mesh.n_tets
    assert scaled.mass_added > 0.0
    assert scaled.mass_total == pytest.approx(base_mass + scaled.mass_added, rel=1e-12)
    assert scaled.mass_added / base_mass < 0.2  # measured: a few percent
    e = scaled.energy
    assert abs(e["shadow_total"][-1] / e["shadow_total"][0] - 1.0) < 1e-10  # stable at the larger step
    assert any("mass scaling added" in note.lower() for note in scaled.notes)
    assert not any("mass scaling added" in note.lower() for note in plain.notes)


# ----------------------------------------------------------------------------------- step control
def squeeze(model, dtype="float64", **opt):
    """A soft block squeezed by 40 % in six wave transits: elements shrink, so the stable step must follow."""
    rubber = material(name="rubber", E=10e6, nu=0.4, rho=1100.0)
    mesh = box_mesh((0.04, 0.02, 0.02), (8, 4, 4))
    cd, _ = wave_speeds(rubber)
    duration = 6 * 0.04 / cd

    def history(t):
        s = min(t / duration, 1.0)
        return -0.4 * 0.04 * s * s * (3.0 - 2.0 * s)

    grip = PrescribedMotion(dofs(mesh.face_nodes(BOX_FACES["x1"]), (0,)), history)
    return run_explicit(mesh, {1: rubber}, duration=duration, fixed_dofs=dofs(mesh.face_nodes(BOX_FACES["x0"]), (0,)), prescribed=grip,
                        output_interval=duration / 4, dtype=dtype, options=ExplicitOptions(material_model=model, **opt))


def test_step_follows_shrinking_elements_and_a_chunk_is_repeated_when_needed():
    chunked = squeeze("svk")
    stepwise = squeeze("svk", max_chunk_steps=1)  # the bound is read after every step: nothing to repeat
    assert chunked.rollbacks >= 1 and stepwise.rollbacks == 0
    assert chunked.dt_min < 0.6 * chunked.dt_initial
    for result in (chunked, stepwise):
        assert result.energy["balance_error"].max() < 0.01
    scale = np.abs(last(stepwise, "displacement")).max()
    assert np.abs(last(chunked, "displacement") - last(stepwise, "displacement")).max() / scale < 2e-3
    assert chunked.energy["strain"][-1] == pytest.approx(stepwise.energy["strain"][-1], rel=1e-3)


def test_a_collapsing_time_step_stops_the_run():
    with pytest.raises(SolverError) as info:
        squeeze("svk", dt_collapse_fraction=0.7)
    assert info.value.code == "time_step_collapsed"
    assert info.value.details["dt"] > 0.0


def test_two_bodies_may_use_different_models():
    mesh = block((6, 2, 2))
    centroid_x = mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1)
    two = dataclasses.replace(mesh, tet_body=np.where(centroid_x > 0.05, 2, 1).astype(np.int32))
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[:, 0] = 1e-3 * np.sin(np.pi * mesh.nodes[:, 0] / 0.1)  # strains of 1e-7: the two models agree to that order
    soft = material(name="soft", E=100e9)
    common = dict(duration=4.0e-5, initial_velocity=v0, output_interval=4.0e-5, dtype="float64")
    mixed = run_explicit(two, {1: MAT, 2: soft}, options=ExplicitOptions(material_model={1: "linear", 2: "neo_hookean"}), **common)
    linear = run_explicit(two, {1: MAT, 2: soft}, **common)
    same = run_explicit(two, {1: MAT, 2: MAT}, **common)
    scale = np.abs(last(linear, "displacement")).max()
    assert np.abs(last(mixed, "displacement") - last(linear, "displacement")).max() / scale < 1e-5
    assert np.abs(last(same, "displacement") - last(linear, "displacement")).max() / scale > 1e-2  # the second material is in use


# ---------------------------------------------------------------------- determinism, output, control
def test_two_runs_are_bit_identical():
    mesh = block()
    v0 = np.random.default_rng(1).normal(size=(mesh.n_nodes, 3))
    plastic = material(yield_strength=250e6)
    runs = [
        run_explicit(mesh, {1: plastic}, duration=3.0e-5, initial_velocity=200.0 * v0, output_interval=1.0e-5, dtype="float32",
                     options=ExplicitOptions(material_model="j2"))
        for _ in range(2)
    ]
    assert runs[0].n_steps == runs[1].n_steps
    assert last(runs[0], "plastic_strain").max() > 1e-3
    for field in ("displacement", "velocity", "stress", "plastic_strain"):
        assert np.array_equal(last(runs[0], field), last(runs[1], field))
    for key in ENERGY_KEYS:
        assert np.array_equal(runs[0].energy[key], runs[1].energy[key])


def test_output_steps_carry_fields_energies_and_notes():
    mesh = block()
    result = run_explicit(mesh, {1: MAT}, duration=2.5e-5, initial_velocity=(0.0, 1.0, 0.0), output_interval=1.0e-5,
                          options=ExplicitOptions(store_ip_fields=True, energy_interval=2.0e-6))
    assert [round(s.value, 12) for s in result.steps] == [0.0, 1.0e-5, 2.0e-5, 2.5e-5]
    assert all(s.kind == "time" for s in result.steps) and [s.index for s in result.steps] == [0, 1, 2, 3]
    step = result.steps[-1]
    assert step.node_fields["displacement"].shape == (mesh.n_nodes, 3) and step.node_fields["velocity"].shape == (mesh.n_nodes, 3)
    assert step.node_fields["stress"].shape == (mesh.n_nodes, 6) and step.node_fields["plastic_strain"].shape == (mesh.n_nodes,)
    assert step.node_fields["acceleration"].shape == (mesh.n_nodes, 3) and step.node_fields["reaction_force"].shape == (mesh.n_nodes, 3)
    assert all(values.dtype == np.float64 for values in step.node_fields.values())
    assert step.elem_fields["stress_ip"].shape == (mesh.n_tets, 4, 6) and step.elem_fields["plastic_strain_ip"].shape == (mesh.n_tets, 4)
    assert set(ENERGY_KEYS) <= set(step.meta) and step.meta["n_steps"] == result.n_steps
    assert set(result.energy) == set(ENERGY_KEYS) and len(ENERGY_KEYS) == 13 and ENERGY_KEYS[-1] == "leapfrog_balance_error"
    assert result.time_reached == 2.5e-5 and 0.0 < result.stable_dt_min <= result.stable_dt_estimate
    assert len(result.energy["time"]) == 14  # t = 0, twelve energy records, and the end
    assert np.all(np.diff(result.energy["time"]) > 0.0)
    assert result.dtype == "float32" and result.device.startswith("cuda")
    assert result.element_steps_per_second > 0 and result.wall_time > 0
    assert any("contact" in note.lower() for note in result.notes)


def test_a_body_carried_by_its_supports_shows_their_acceleration_and_the_force_they_need():
    mesh = block()
    carried = 3 * np.arange(mesh.n_nodes)  # every node follows u_x = a t^2 / 2; the other directions are held
    rate = 4.0e5
    result = run_explicit(mesh, {1: MAT}, duration=4.0e-5, output_interval=1.0e-5, dtype="float64",
                          fixed_dofs=np.setdiff1d(np.arange(mesh.n_dof), carried),
                          prescribed=[PrescribedMotion(dofs=carried, amplitude=lambda t: 0.5 * rate * t * t)])
    mass = lumped_mass(mesh, {1: MAT})
    for step in result.steps:
        acceleration, reaction = step.node_fields["acceleration"], step.node_fields["reaction_force"]
        np.testing.assert_allclose(acceleration[:, 0], rate, rtol=1e-9)  # the second difference of the prescribed path
        assert np.all(acceleration[:, 1:] == 0.0)
        np.testing.assert_allclose(reaction[:, 0], mass * rate, rtol=1e-9)  # nothing strains, so each support carries m a
        assert reaction[:, 0].sum() == pytest.approx(mass.sum() * rate, rel=1e-9)
        assert np.abs(reaction[:, 1:]).max() < 1e-9 * mass.max() * rate
    assert np.abs(last(result, "stress")).max() < 1.0  # Pa


def test_acceleration_of_free_nodes_includes_gravity_and_damping_and_they_have_no_reaction():
    mesh = block()
    alpha, gravity = 5.0e3, np.array([0.0, 0.0, -9.81])
    result = run_explicit(mesh, {1: MAT}, duration=4.0e-5, initial_velocity=(0.0, 2.0, 0.0), output_interval=1.0e-5, dtype="float64",
                          options=ExplicitOptions(mass_damping=alpha, body_acceleration=tuple(gravity)))
    for step in result.steps:
        np.testing.assert_allclose(step.node_fields["acceleration"], gravity - alpha * step.node_fields["velocity"], rtol=1e-9, atol=1e-9)
        assert np.all(step.node_fields["reaction_force"] == 0.0)
    assert last(result, "velocity")[:, 1].max() < 2.0 * np.exp(-0.99 * alpha * 4.0e-5)


def test_energy_records_need_not_shorten_the_time_steps():
    mesh = block()
    common = dict(duration=2.0e-5, initial_velocity=(0.0, 1.0, 0.0), output_interval=1.0e-5)
    plain = run_explicit(mesh, {1: MAT}, **common)
    exact = run_explicit(mesh, {1: MAT}, options=ExplicitOptions(energy_interval=1.0e-7), **common)
    loose = run_explicit(mesh, {1: MAT}, options=ExplicitOptions(energy_interval=1.0e-7, energy_min_steps=10), **common)
    assert exact.n_steps == 200 and len(exact.energy["time"]) == 201  # every record time is met: the steps shrink to 1e-7 s
    assert plain.n_steps < 100 and loose.n_steps <= 1.1 * plain.n_steps + 1  # at most a tenth more steps than without records
    assert 5 <= len(loose.energy["time"]) <= loose.n_steps // 10 + 3
    assert [round(s.value, 12) for s in loose.steps] == [0.0, 1.0e-5, 2.0e-5]  # output times are always met
    with pytest.raises(InputError):
        run_explicit(mesh, {1: MAT}, options=ExplicitOptions(energy_min_steps=-1), **common)


def test_cancel_and_progress():
    mesh = block()
    calls = []
    with pytest.raises(JobCancelled):
        run_explicit(mesh, {1: MAT}, duration=1.0, output_interval=1.0, cancel=lambda: len(calls) >= 3 or calls.append(1) is not None)
    seen = []
    run_explicit(mesh, {1: MAT}, duration=2.0e-5, output_interval=1.0e-5, progress=lambda fraction, message: seen.append((fraction, message)))
    assert seen[-1][0] == 1.0 and all(0.0 <= f <= 1.0 for f, _ in seen)


def test_one_step_per_host_visit_gives_the_same_answer():
    mesh = block()
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[:, 0] = np.sin(np.pi * mesh.nodes[:, 0] / 0.1)
    common = dict(duration=5.0e-5, initial_velocity=v0, output_interval=5.0e-5, dtype="float64")
    a = run_explicit(mesh, {1: MAT}, **common)
    b = run_explicit(mesh, {1: MAT}, options=ExplicitOptions(max_chunk_steps=1), **common)
    assert a.n_steps == b.n_steps
    np.testing.assert_allclose(last(a, "displacement"), last(b, "displacement"), rtol=1e-9, atol=1e-18)


def test_cpu_device_matches_the_gpu():
    mesh = block()
    v0 = np.random.default_rng(0).normal(size=(mesh.n_nodes, 3))
    common = dict(duration=2.0e-5, initial_velocity=v0, output_interval=1.0e-5, dtype="float64", options=ExplicitOptions(material_model="neo_hookean"))
    cpu = run_explicit(mesh, {1: MAT}, device="cpu", **common)
    cuda = run_explicit(mesh, {1: MAT}, **common)
    assert cpu.device == "cpu" and any("cpu device" in note.lower() for note in cpu.notes)
    np.testing.assert_allclose(last(cpu, "displacement"), last(cuda, "displacement"), rtol=1e-11, atol=1e-20)
    np.testing.assert_allclose(last(cpu, "stress"), last(cuda, "stress"), rtol=1e-9, atol=1e-3)


GPU_OFF = """
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from fea.core import gpu
from fea.core.errors import ToolMissingError
from fea.core.materials import get_material
from fea.core.testing import box_mesh
from fea.explicit import run_explicit

assert not gpu.gpu_allowed()
mesh, mats = box_mesh((0.1, 0.05, 0.05), (2, 1, 1)), {1: get_material("steel")}
run = dict(duration=1e-5, initial_velocity=(1.0, 0.0, 0.0), output_interval=1e-5, dtype="float64")
for device in (0, "cuda", "cuda:1"):
    try:
        run_explicit(mesh, mats, device=device, **run)
    except ToolMissingError as exc:
        assert "FEA_GPU_DEVICE" in exc.hint
    else:
        raise AssertionError("no error")
assert not {"warp", "cupy"} & set(sys.modules)
for device in (None, "cpu"):  # the default falls back to Warp's CPU device
    result = run_explicit(mesh, mats, device=device, **run)
    assert result.device == "cpu" and result.n_steps > 0
    assert np.allclose(result.steps[-1].node_fields["displacement"][:, 0], 1e-5, rtol=1e-12)
assert "cupy" not in sys.modules
wp = gpu.warp(cpu_only=True)
assert not any(card.has_context for card in wp.get_cuda_devices())
"""


def test_gpu_switched_off_runs_on_the_cpu_and_refuses_a_named_card():
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")} | {"FEA_GPU_DEVICE": "none"}
    done = subprocess.run([sys.executable, "-c", GPU_OFF, str(src)], capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, done.stderr


# -------------------------------------------------------------------------------------- bad input
def test_bad_input_is_refused_with_a_reason():
    mesh = block((2, 1, 1))
    ok = dict(duration=1e-5, output_interval=1e-5)
    bad_calls = [
        dict(duration=-1.0, output_interval=1e-5),
        dict(duration=1e-5, output_interval=0.0),
        dict(ok, dtype="float16"),
        dict(ok, options=ExplicitOptions(dt_safety=1.5)),
        dict(ok, options=ExplicitOptions(mass_damping=-1.0)),
        dict(ok, options=ExplicitOptions(material_model="rubber")),
        dict(ok, options=ExplicitOptions(material_model="j2")),  # no yield data
        dict(ok, options=ExplicitOptions(max_chunk_steps=0)),
        dict(ok, f_ext=np.zeros(7)),
        dict(ok, initial_velocity=np.zeros((3, 3))),
        dict(ok, fixed_dofs=[mesh.n_dof]),
        dict(ok, fixed_dofs=[0], prescribed=PrescribedMotion(np.array([0]), lambda t: t)),
        dict(ok, prescribed=PrescribedMotion(np.array([4, 4]), lambda t: t)),
        dict(duration=1.0, output_interval=1e-9),
    ]
    for kwargs in bad_calls:
        with pytest.raises(InputError):
            run_explicit(mesh, {1: MAT}, **kwargs)
    with pytest.raises(InputError):
        run_explicit(mesh, {2: MAT}, **ok)
