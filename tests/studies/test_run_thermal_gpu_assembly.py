"""Heat matrices assembled on the GPU: thermal and thermal stress studies give the CPU's answer, and say where they were assembled."""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.errors import SolverError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.study import (
    Convection,
    FixedTemperature,
    Frictionless,
    HeatFlow,
    MaterialAssignment,
    Radiation,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies import inhouse
from fea.studies.run import run_study

pytestmark = pytest.mark.gpu

#: Largest difference between the two devices over the largest value: the element sums run in another order.
DEVICE_RTOL = 1e-9
STEEL = Material(name="metal", youngs_modulus=210e9, poisson_ratio=0.3, density=7850.0, thermal_expansion=12e-6, conductivity=50.0,
                 specific_heat=460.0)
SIZE, CELLS = (0.1, 0.03, 0.02), (10, 3, 2)


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(kind: str, device: str, *, transient: bool = False, radiation: bool = False, extra: dict | None = None) -> StudySpec:
    heat = [FixedTemperature(faces=faces("x0"), temperature=400.0), Convection(faces=faces("x1"), coefficient=40.0, ambient_temperature=300.0),
            HeatFlow(faces=faces("z1"), power=2.0)]
    if radiation:
        heat.append(Radiation(faces=faces("y1"), emissivity=0.8, ambient_temperature=300.0))
    return StudySpec(
        name="heat on the gpu", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)], thermal=heat,
        supports=[Frictionless(faces=faces("x0", "y0", "z0"))] if kind == "thermal_stress" else [],
        thermal_options=ThermalOptions(transient=transient, initial_temperature=300.0), reference_temperature=300.0,
        transient=TransientOptions(duration=200.0, initial_increment=20.0, output_interval=100.0) if transient else None,
        solver=SolverOptions(device=device, linear_solver="superlu", extra=extra or {}))


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(SIZE, CELLS)


def both(mesh, kind, **how):
    cpu = run_study(mesh, study(kind, "cpu", **how), {1: STEEL}, confidence=False)
    gpu = run_study(mesh, study(kind, "gpu", **how), {1: STEEL}, confidence=False)
    return cpu, gpu


def same(cpu, gpu, names) -> None:
    assert len(cpu.steps) == len(gpu.steps)
    for a, b in zip(cpu.steps, gpu.steps, strict=True):
        for name in names:
            x, y = a.node_fields[name], b.node_fields[name]
            assert np.abs(x - y).max() <= DEVICE_RTOL * np.abs(x).max(), name


@pytest.mark.parametrize(("transient", "radiation"), [(False, False), (False, True), (True, False)])
def test_a_thermal_study_assembles_on_the_gpu_and_gives_the_cpu_answer(mesh, transient, radiation):
    from fea.core.gpu import resolve_device

    cpu, gpu = both(mesh, "thermal", transient=transient, radiation=radiation)
    assert cpu.provenance.assembly_device == "cpu" and gpu.provenance.assembly_device == f"cuda:{resolve_device()}"
    assert gpu.provenance.solve_device == "cpu" and gpu.provenance.backend == "inhouse-gpu"
    same(cpu, gpu, ("temperature", "heat_flux"))
    assert {c.name: c.status for c in gpu.checks} == {c.name: c.status for c in cpu.checks}
    assert not any("thermal matrices are assembled on the CPU" in note for note in gpu.provenance.notes)


@pytest.mark.parametrize("transient", [False, True])
def test_a_thermal_stress_study_assembles_all_its_matrices_on_the_gpu(mesh, transient):
    cpu, gpu = both(mesh, "thermal_stress", transient=transient)
    assert cpu.provenance.assembly_device == "cpu" and gpu.provenance.assembly_device.startswith("cuda")
    same(cpu, gpu, ("temperature", "displacement", "stress"))
    assert {c.name: c.status for c in gpu.checks} == {c.name: c.status for c in cpu.checks}


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_bdf2_in_time_with_the_matrices_and_the_solves_on_the_gpu_gives_the_cpu_answer(mesh, kind, adaptive):
    """``heat_time_scheme`` "bdf2" with the heat matrices from the GPU and every time step solved there (cuDSS).

    BDF2 changes its matrix once in a run with equal steps (after the backward-Euler steps of the start) and at every
    change of length with steps that adapt; the GPU solver takes the new values each time.
    """
    extra = {"heat_time_scheme": "bdf2", "adaptive_time_step": adaptive}
    cpu = run_study(mesh, study(kind, "cpu", transient=True, extra=extra), {1: STEEL}, confidence=False)
    spec = study(kind, "gpu", transient=True, extra={**extra, "small_system_dofs": 0})
    spec = spec.model_copy(update={"solver": SolverOptions(device="gpu", extra=spec.solver.extra)})  # no solver named: the GPU's
    gpu = run_study(mesh, spec, {1: STEEL}, confidence=False)
    assert gpu.provenance.assembly_device.startswith("cuda") and gpu.provenance.solve_device.startswith("cuda")
    assert gpu.provenance.linear_solver == "cudss" and cpu.provenance.solve_device == "cpu"
    assert gpu.summary["time_scheme"] == "bdf2" == cpu.summary["time_scheme"] and gpu.summary["n_steps"] == cpu.summary["n_steps"]
    assert gpu.provenance.model_extra["transient"]["scheme"] == "bdf2"
    names = ("temperature", "heat_flux") if kind == "thermal" else ("temperature", "displacement", "stress")
    worst = {name: max(float(np.abs(a.node_fields[name] - b.node_fields[name]).max() / np.abs(a.node_fields[name]).max())
                       for a, b in zip(cpu.steps[1:], gpu.steps[1:], strict=True)) for name in names}
    print(f"[measured] {kind}, {'steps that adapt' if adaptive else 'equal steps'}: {gpu.summary['n_steps']} steps, largest difference "
          f"between the devices { {name: f'{value:.1e}' for name, value in worst.items()} }")
    # measured, equal steps and steps that adapt: temperature 3.3e-12 and 2.7e-12, heat flux 3.8e-11 and 4.8e-11, displacement
    # 1.2e-11 and 7.9e-12, stress 2.0e-11 and 1.4e-11 (a float32 factor refined in float64); the limit is the one of this file
    same(cpu, gpu, names)
    assert {c.name: c.status for c in gpu.checks} == {c.name: c.status for c in cpu.checks}
    # and it is the second-order scheme that ran there: backward Euler on the same device is another answer
    first = run_study(mesh, spec.model_copy(update={"solver": SolverOptions(device="gpu", extra={**spec.solver.extra, "heat_time_scheme": "backward_euler"})}),
                      {1: STEEL}, confidence=False)
    assert "time_scheme" not in first.summary
    assert np.abs(first.steps[1].node_fields["temperature"] - gpu.steps[1].node_fields["temperature"]).max() > 1e-3


def test_a_small_study_stays_on_the_cpu_unless_the_gpu_is_asked_for(mesh):
    """Device 'auto' sends the matrices to the GPU from ``gpu_assembly_min_elements`` elements on, as for a static study."""
    small = run_study(mesh, study("thermal", "auto"), {1: STEEL}, confidence=False)
    assert small.provenance.assembly_device == "cpu"
    large = run_study(mesh, study("thermal", "auto", extra={"gpu_assembly_min_elements": 0}), {1: STEEL}, confidence=False)
    assert large.provenance.assembly_device.startswith("cuda")
    same(small, large, ("temperature",))


def test_a_gpu_without_memory_hands_the_heat_matrices_to_the_cpu(mesh, monkeypatch):
    def full(run, kind, points, stress_ip):
        raise SolverError(f"GPU 0 ran out of memory while assembling the {kind} matrix", code="gpu_out_of_memory")

    cpu = run_study(mesh, study("thermal", "cpu", transient=True), {1: STEEL}, confidence=False)
    monkeypatch.setattr(inhouse, "_assemble_gpu", full)
    handed = run_study(mesh, study("thermal", "gpu", transient=True), {1: STEEL}, confidence=False)
    assert handed.provenance.assembly_device == "cpu"
    assert any("GPU assembly of the conductivity matrix was refused" in note for note in handed.provenance.notes)
    for a, b in zip(cpu.steps, handed.steps, strict=True):
        assert np.array_equal(a.node_fields["temperature"], b.node_fields["temperature"])
