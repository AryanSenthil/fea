"""A cooling study large enough for the GPU solver: it goes there by itself, and the answer is the CPU's and the closed form's.

The other cooling tests are a few hundred unknowns and stay on the CPU. This one is past the size from which the GPU
solver is tried first (``gpu_solve_min_dofs``), so every conduction solve of the film iteration and of the uncertainty
band runs on the card.
"""

import math

import numpy as np
import pytest
from cooling_models import box_model
from cooling_stacks import Z0, Z1, face, stack
from scipy.optimize import brentq

from fea.cooling import air
from fea.cooling.study import run_cooling_study
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Contact,
    CoolingEnvironment,
    HeatFlow,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh

pytest.importorskip("fea.fem.thermal")
pytest.importorskip("fea.studies.inhouse")

pytestmark = pytest.mark.gpu

ALUMINIUM = get_material("aluminum_6061_t6")
#: A wall 100 x 100 mm and 20 mm thick: 8 W enter through the face at z = 0 (face 5), a fan blows 3 m/s along x over
#: the face at z = 20 mm (face 6). No gravity, so only the fan cools.
SIZE, CELLS = (0.1, 0.1, 0.02), (32, 32, 6)
POWER, T_AIR, SPEED = 8.0, 303.15, 3.0
FILM_TOLERANCE = 1.0e-3  # K
#: The two solvers must give the same temperatures to this [K]. Measured: 7e-11.
SAME_ANSWER = 1.0e-6


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(SIZE, CELLS)


def _run(mesh, device: str, *, in_time: TransientOptions | None = None, **extra):
    """The wall in its steady state, or with ``in_time`` its history after the power is switched on at the air temperature."""
    more = {} if in_time is None else {"thermal_options": ThermalOptions(transient=True, initial_temperature=T_AIR), "transient": in_time}
    study = StudySpec(
        type="electronics_cooling", name="wall", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
        thermal=[HeatFlow(faces=FacesById(ids=[5]), power=POWER)],
        environment=CoolingEnvironment(air_temperature=T_AIR, velocity=(SPEED, 0.0, 0.0), gravity=(0.0, 0.0, 0.0), faces=FacesById(ids=[6])),
        solver=SolverOptions(device=device, extra={"film_tolerance": FILM_TOLERANCE, **extra}), **more)
    return run_cooling_study(mesh, study, {1: ALUMINIUM}, box_model(*SIZE))


@pytest.fixture(scope="module")
def on_gpu(mesh):
    return _run(mesh, "auto")


@pytest.fixture(scope="module")
def on_cpu(mesh):
    return _run(mesh, "cpu")


def test_a_cooling_study_of_this_size_goes_to_the_gpu_by_itself(mesh, on_gpu):
    from fea.studies.inhouse import GPU_SOLVE_MIN_DOFS

    assert mesh.n_nodes == 54_925 >= GPU_SOLVE_MIN_DOFS, "one unknown per node: make the mesh finer if the limit moves up"
    made = on_gpu.provenance
    assert made.backend == "inhouse-gpu" and made.device.startswith("cuda") and made.linear_solver == "cudss"
    assert made.n_dof == mesh.n_nodes
    assert {c.name: c.status for c in on_gpu.checks} == {
        "solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
        "film_uncertainty": "pass"}


def test_the_gpu_and_the_cpu_give_the_same_temperatures(on_gpu, on_cpu):
    assert on_cpu.provenance.backend == "inhouse-cpu" and on_cpu.provenance.device == "cpu"
    gpu, cpu = (r.steps[0] for r in (on_gpu, on_cpu))
    np.testing.assert_allclose(gpu.node_fields["temperature"], cpu.node_fields["temperature"], rtol=0.0, atol=SAME_ANSWER)
    assert gpu.meta["film_iterations"] == cpu.meta["film_iterations"]
    for end in ("max_temperature_low", "max_temperature_high"):  # the two extra solves at the ends of the uncertainty
        assert gpu.meta[end] == pytest.approx(cpu.meta[end], abs=SAME_ANSWER)
    assert gpu.meta["max_temperature_low"] < gpu.node_fields["temperature"].max() < gpu.meta["max_temperature_high"]


def test_the_answer_on_the_gpu_is_the_closed_form(mesh, on_gpu):
    """Cooled face: T_air + q / h with h = 0.664 Re_L^(1/2) Pr^(1/3) k / L at the film temperature (Incropera eq. 7.30).
    Heated face: q t / k_wall above that. Both are written out here."""
    length, _, thickness = SIZE
    flux = POWER / (SIZE[0] * SIZE[1])

    def film(T):
        a = air((T + T_AIR) / 2)
        return 0.664 * math.sqrt(SPEED * length / a.nu) * a.prandtl ** (1 / 3) * a.conductivity / length

    cooled = brentq(lambda T: film(T) * (T - T_AIR) - flux, T_AIR + 1.0, T_AIR + 200.0, xtol=1e-12)
    (row,) = on_gpu.steps[0].meta["films"]
    assert row["face"] == 6
    assert row["film_coefficient"] == pytest.approx(film(cooled), rel=1e-4, abs=0.0)
    assert row["surface_temperature"] == pytest.approx(cooled, abs=FILM_TOLERANCE)
    temperature, z = on_gpu.steps[0].node_fields["temperature"], mesh.nodes[:, 2]
    assert temperature[z == thickness] == pytest.approx(cooled, abs=FILM_TOLERANCE)
    assert temperature[z == 0.0] == pytest.approx(cooled + flux * thickness / ALUMINIUM.conductivity, abs=FILM_TOLERANCE)
    assert on_gpu.summary["heat_by_convection"] == pytest.approx(POWER, rel=1e-8, abs=0.0)


def test_a_run_in_time_on_the_gpu_gives_the_history_of_the_cpu(mesh):
    """Two time steps of 150 s after power-on. Every solve of a time step runs on the card: those that settle its films,
    and the two beside it with the films at the ends of their uncertainty.

    Measured: the temperatures of the three stored times differ by 2.3e-11 K between the two solvers and the band by
    7e-12 K; on the card the heat put in, 2400 J, is the heat stored and given off to 2.5e-10. 11 conduction solves settle
    the films of the two steps, and 15 linear systems are solved with the band (9 s on the card, 21 s on the CPU).
    """
    stepping = TransientOptions(duration=300.0, initial_increment=150.0)
    gpu, cpu = (_run(mesh, device, in_time=stepping) for device in ("auto", "cpu"))
    assert gpu.provenance.backend == "inhouse-gpu" and gpu.provenance.device.startswith("cuda") and gpu.provenance.linear_solver == "cudss"
    assert cpu.provenance.backend == "inhouse-cpu" and cpu.provenance.device == "cpu"
    assert [s.value for s in gpu.steps] == [s.value for s in cpu.steps] == [0.0, 150.0, 300.0]
    for a, b in zip(gpu.steps, cpu.steps, strict=True):
        np.testing.assert_allclose(a.node_fields["temperature"], b.node_fields["temperature"], rtol=0.0, atol=SAME_ANSWER)
        for end in ("max_temperature_low", "max_temperature_high"):
            assert a.meta[end] == pytest.approx(b.meta[end], abs=SAME_ANSWER)
    assert gpu.summary["film_iterations"] == cpu.summary["film_iterations"] and gpu.provenance.linear_solves == cpu.provenance.linear_solves
    assert {c.name: c.status for c in gpu.checks} == {
        "solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
        "film_uncertainty": "pass"}
    assert gpu.summary["energy_in"] == pytest.approx(POWER * 300.0, rel=1e-9, abs=0.0) and gpu.summary["energy_imbalance_relative"] < 1e-8
    assert gpu.summary["max_temperature_low"] < gpu.summary["max_temperature"] < gpu.summary["max_temperature_high"]


#: The contact heat of the two-layer wall is the power to this (relative), and the jump is the flux over the conductance
#: to this. The heat is the conductance times a temperature jump of 6.4e-5 K, so the round-off of the temperatures shows
#: in it, and on the card that round-off is what the refinement to a residual of 1e-10 leaves, which differs from run to
#: run. Measured on the card in three runs: 5.0e-10, 6.8e-10 and 1.6e-9 for the heat, 5.7e-10 for the jump; on the CPU
#: 1.1e-10 and 3.2e-10. The limit is ten times the largest.
CONTACT_HEAT_RTOL = 2.0e-8
#: The two solvers give the same temperatures of the two-layer wall to this [K]. Measured in three runs: 4.5e-10 to
#: 9.5e-10 with perfect contact, 7.1e-12 in time with a conductance of 2000 W/(m^2 K).
CONTACT_SAME_ANSWER = 1.0e-8
CONTACT_SAME_ANSWER_IN_TIME = 1.0e-10
#: Areas cut on flat faces (relative). Measured: 1.7e-15.
CONTACT_AREA_RTOL = 2.0e-14
#: In time, the heat that crosses in a step against the power less what the heated layer stored (relative to the power):
#: what the solves to a relative residual of 1e-10 leave. Measured: 3.3e-11 on the card, 3.2e-11 on the CPU.
CONTACT_STORED_RTOL = 3.0e-10
#: In time, the heat that crosses on the card against the CPU's (relative). Measured: 4.7e-12.
CONTACT_HEAT_BOTH_RTOL = 5.0e-11


def two_layers():
    """The wall as two layers of 10 mm, each with its own mesh (32 x 32 cells against 28 x 28) and its own nodes."""
    from fea.studies.inhouse import GPU_SOLVE_MIN_DOFS

    width, layer = SIZE[0], SIZE[2] / 2
    mesh, model = stack(width, (layer, layer), ((32, 32, 3), (28, 28, 3)))
    assert mesh.n_nodes == 52_318 >= GPU_SOLVE_MIN_DOFS, "one unknown per node: make the meshes finer if the limit moves up"
    return mesh, model


def run_two_layers(mesh, model, device: str, *, conductance: float | None = None, in_time: TransientOptions | None = None):
    """8 W into the bottom of the lower layer, the fan over the top of the upper one, and a contact where they touch."""
    more = {} if in_time is None else {"thermal_options": ThermalOptions(transient=True, initial_temperature=T_AIR), "transient": in_time}
    extra = {"film_tolerance": FILM_TOLERANCE} if in_time is None else {"film_tolerance": FILM_TOLERANCE, "film_band": False}
    study = StudySpec(
        type="electronics_cooling", name="two layers", materials=[MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="aluminum_6061_t6")],
        thermal=[HeatFlow(faces=FacesById(ids=[face(1, Z0)]), power=POWER)],
        contacts=[Contact(faces_a=FacesById(ids=[face(1, Z1)]), faces_b=FacesById(ids=[face(2, Z0)]), conductance=conductance)],
        environment=CoolingEnvironment(air_temperature=T_AIR, velocity=(SPEED, 0.0, 0.0), gravity=(0.0, 0.0, 0.0),
                                       faces=FacesById(ids=[face(2, Z1)])),
        solver=SolverOptions(device=device, extra=extra), **more)
    return run_cooling_study(mesh, study, {1: ALUMINIUM, 2: ALUMINIUM}, model)


def test_two_layers_meshed_apart_and_bonded_are_solved_on_the_gpu_as_on_the_cpu():
    """The wall as two layers of 10 mm, each with its own mesh (32 x 32 cells against 28 x 28), bonded where they touch.

    The matrix now holds the interface term, with the large conductance of perfect contact in it (250 times the 167
    W/(m K) of aluminium over an element depth of 3.3 mm, 1.25e7 W/(m^2 K)): the solver on the card must take that as
    the CPU's does. Measured: the temperatures of the two differ by 4.5e-10 to 9.5e-10 K, the cooled and the heated face
    are the closed form to 1.2e-4 K (the film tolerance is 1e-3 K), 4.5 to 10 s on the card and 13 to 15 s on the CPU.
    """
    mesh, model = two_layers()
    width, layer = SIZE[0], SIZE[2] / 2
    gpu, cpu = run_two_layers(mesh, model, "auto"), run_two_layers(mesh, model, "cpu")
    assert gpu.provenance.backend == "inhouse-gpu" and gpu.provenance.device.startswith("cuda") and gpu.provenance.linear_solver == "cudss"
    assert cpu.provenance.backend == "inhouse-cpu" and cpu.provenance.device == "cpu"
    temperature = gpu.steps[0].node_fields["temperature"]
    np.testing.assert_allclose(temperature, cpu.steps[0].node_fields["temperature"], rtol=0.0, atol=CONTACT_SAME_ANSWER)
    assert gpu.steps[0].meta["film_iterations"] == cpu.steps[0].meta["film_iterations"]
    assert {c.name: c.status for c in gpu.checks} == {
        "solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
        "film_uncertainty": "pass", "thermal_contact": "pass", "separate_parts": "pass",
        "cavity_between_parts": "warn"}  # the last: a cavity between parts is not looked for
    (joint,) = gpu.steps[0].meta["contacts"]
    assert joint["basis"] == "perfect contact" and joint["area"] == pytest.approx(width**2, rel=CONTACT_AREA_RTOL, abs=0.0)
    assert joint["conductance"] == pytest.approx(250.0 * ALUMINIUM.conductivity / (layer / 3), rel=CONTACT_AREA_RTOL, abs=0.0)  # 1.25e7 W/(m^2 K)
    assert joint["heat"] == pytest.approx(POWER, rel=CONTACT_HEAT_RTOL, abs=0.0)  # all the power crosses, from the heated layer to the cooled one
    # the closed form of the one wall above, with the small jump that perfect contact by a large conductance leaves
    flux = POWER / width**2

    def film(T):
        a = air((T + T_AIR) / 2)
        return 0.664 * math.sqrt(SPEED * width / a.nu) * a.prandtl ** (1 / 3) * a.conductivity / width

    cooled = brentq(lambda T: film(T) * (T - T_AIR) - flux, T_AIR + 1.0, T_AIR + 200.0, xtol=1e-12)
    jump = flux / joint["conductance"]
    assert joint["temperature_a"] - joint["temperature_b"] == pytest.approx(jump, rel=CONTACT_HEAT_RTOL, abs=0.0) and jump < 1e-4
    z = mesh.nodes[:, 2]
    assert temperature[np.isclose(z, 2 * layer)] == pytest.approx(cooled, abs=FILM_TOLERANCE)
    assert temperature[z == 0.0] == pytest.approx(cooled + flux * 2 * layer / ALUMINIUM.conductivity + jump, abs=FILM_TOLERANCE)


def test_two_layers_with_a_contact_are_solved_in_time_on_the_gpu_as_on_the_cpu():
    """The two layers from the air temperature, with 2000 W/(m^2 K) across the joint, over six steps of 20 s.

    Every step is a solve on the card with the interface term in the matrix. The lower layer has the 8 W and the joint
    and nothing else, so what crosses at the end of a step is the power less what that layer stored over it (3.00 W in
    the first step, 4.18 W in the sixth): measured to 3.3e-11 of the power on the card and 3.2e-11 on the CPU. The two
    solvers give the same temperatures to 7.1e-12 K and the same heat across to 4.7e-12. 10 s on the card, 24 s on the CPU.
    """
    from fea.fem import thermal

    mesh, model = two_layers()
    steps, dt = 6, 20.0
    in_time = TransientOptions(duration=steps * dt, initial_increment=dt)
    gpu, cpu = (run_two_layers(mesh, model, device, conductance=2000.0, in_time=in_time) for device in ("auto", "cpu"))
    assert gpu.provenance.backend == "inhouse-gpu" and gpu.provenance.device.startswith("cuda") and gpu.provenance.linear_solver == "cudss"
    assert cpu.provenance.backend == "inhouse-cpu" and len(gpu.steps) == len(cpu.steps) == steps + 1
    capacity = thermal.assemble_capacity(mesh, {1: ALUMINIUM, 2: ALUMINIUM})
    heated = np.unique(mesh.tets[mesh.tet_body == 1])
    for result in (gpu, cpu):
        stored = [float((capacity[heated] @ (b.node_fields["temperature"] - a.node_fields["temperature"])).sum()) / dt
                  for a, b in zip(result.steps, result.steps[1:], strict=False)]
        crossed = [step.meta["contacts"][0]["heat"] for step in result.steps[1:]]
        assert crossed == pytest.approx([POWER - s for s in stored], rel=0.0, abs=CONTACT_STORED_RTOL * POWER)
        assert crossed[0] == pytest.approx(3.00, abs=0.01) and crossed[-1] == pytest.approx(4.18, abs=0.01)
        assert all(step.meta["contacts"][0]["basis"] == "given" and step.meta["contacts"][0]["conductance"] == 2000.0 for step in result.steps)
    for a, b in zip(gpu.steps, cpu.steps, strict=True):
        np.testing.assert_allclose(a.node_fields["temperature"], b.node_fields["temperature"], rtol=0.0, atol=CONTACT_SAME_ANSWER_IN_TIME)
    assert [s.meta["contacts"][0]["heat"] for s in gpu.steps[1:]] == pytest.approx([s.meta["contacts"][0]["heat"] for s in cpu.steps[1:]],
                                                                                 rel=CONTACT_HEAT_BOTH_RTOL, abs=0.0)
    assert {c.name: c.status for c in gpu.checks} == {
        "solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
        "thermal_contact": "pass", "separate_parts": "pass", "cavity_between_parts": "warn"}  # the last: a cavity between parts is not looked for
