"""A cooling study large enough for the GPU solver: it goes there by itself, and the answer is the CPU's and the closed form's.

The other cooling tests are a few hundred unknowns and stay on the CPU. This one is past the size from which the GPU
solver is tried first (``gpu_solve_min_dofs``), so every conduction solve of the film iteration and of the uncertainty
band runs on the card.
"""

import math

import numpy as np
import pytest
from cooling_models import box_model
from scipy.optimize import brentq

from fea.cooling import air
from fea.cooling.study import run_cooling_study
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import CoolingEnvironment, HeatFlow, MaterialAssignment, SolverOptions, StudySpec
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


def _run(mesh, device: str, **extra):
    study = StudySpec(
        type="electronics_cooling", name="wall", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
        thermal=[HeatFlow(faces=FacesById(ids=[5]), power=POWER)],
        environment=CoolingEnvironment(air_temperature=T_AIR, velocity=(SPEED, 0.0, 0.0), gravity=(0.0, 0.0, 0.0), faces=FacesById(ids=[6])),
        solver=SolverOptions(device=device, extra={"film_tolerance": FILM_TOLERANCE, **extra}))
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
    assert row["film_coefficient"] == pytest.approx(film(cooled), rel=1e-4)
    assert row["surface_temperature"] == pytest.approx(cooled, abs=FILM_TOLERANCE)
    temperature, z = on_gpu.steps[0].node_fields["temperature"], mesh.nodes[:, 2]
    assert temperature[z == thickness] == pytest.approx(cooled, abs=FILM_TOLERANCE)
    assert temperature[z == 0.0] == pytest.approx(cooled + flux * thickness / ALUMINIUM.conductivity, abs=FILM_TOLERANCE)
    assert on_gpu.summary["heat_by_convection"] == pytest.approx(POWER, rel=1e-8)
