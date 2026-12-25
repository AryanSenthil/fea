"""``run_study`` on modal studies: frequencies against beam theory, mode-shape scaling, participation, free bodies.

Tolerances (each a named constant below):
- free-free beam against the Timoshenko beam: 0.3 % on the mesh used (measured 0.07 % and 0.04 % for the first
  bending mode in each plane);
- cantilever against the Timoshenko beam: 1 % on the fine mesh (measured 0.76 % and 0.53 %; a solid clamped on its
  whole end face is stiffer than the beam, about 0.5 % in the limit), and the error falls with refinement;
- mass-normalisation and orthogonality: 1e-9 (measured 1e-15 for the mass products, 1e-11 for the stiffness ones);
- the run against a dense eigen solve of the same matrices: 1e-7 on frequencies (measured 3e-10), 1e-8 of the total
  mass on effective masses (measured 1e-11).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, ModalOptions, SolverOptions, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.assembly import assemble_mass, assemble_stiffness
from fea.fem.constraints import build_constraints
from fea.studies.run import run_study
from fea.verify import analytic

STEEL = get_material("steel")
E, NU, RHO = STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.density
MATERIALS = {1: STEEL}

LENGTH, THICK_Y, THICK_Z = 1.0, 0.05, 0.1
SIZE = (LENGTH, THICK_Y, THICK_Z)
AREA = THICK_Y * THICK_Z
#: Second moment for bending that deflects along y (the thin direction) and along z.
SECOND_MOMENT = {"y": THICK_Z * THICK_Y**3 / 12.0, "z": THICK_Y * THICK_Z**3 / 12.0}
TOTAL_MASS = RHO * LENGTH * AREA

FREE_BEAM_RTOL = 0.003
CLAMPED_BEAM_RTOL = 0.01
SCALING_TOL = 1e-9
DENSE_FREQUENCY_RTOL = 1e-7
DENSE_MASS_TOL = 1e-8


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(**kw) -> StudySpec:
    return StudySpec(name="t", type="modal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)], **kw)


def clamped(n_modes: int = 6, **modal) -> StudySpec:
    return study(supports=[Fixed(faces=faces("x0"))], modal=ModalOptions(n_modes=n_modes, **modal))


def run(mesh, spec):
    return run_study(mesh, spec, MATERIALS, confidence=False)


def beam_frequency(ends: str, direction: str, mode: int = 1) -> float:
    shear = analytic.shear_correction_factor("rectangle", NU) * STEEL.shear_modulus * AREA
    reference = analytic.beam_frequencies(LENGTH, E, SECOND_MOMENT[direction], AREA, RHO, ends=ends, n_modes=mode,
                                          shear_stiffness=shear)
    return reference[f"f{mode}"]


def direction_of(step) -> str:
    """The axis the mode moves along most."""
    return "xyz"[int(np.argmax(np.abs(step.node_fields["displacement"]).max(axis=0)))]


def statuses(result) -> dict[str, str]:
    return {c.name: c.status for c in result.checks}


def shapes(result) -> np.ndarray:
    return np.column_stack([s.node_fields["displacement"].ravel() for s in result.steps])


# --------------------------------------------------------------------------------- against beam theory
def test_cantilever_frequencies_converge_to_the_beam():
    errors = {"y": [], "z": []}
    for divisions in ((10, 1, 2), (20, 2, 4)):
        result = run(box_mesh(SIZE, divisions), clamped())
        first, second = result.steps[0], result.steps[1]
        assert (direction_of(first), direction_of(second)) == ("y", "z")
        errors["y"].append(abs(first.value / beam_frequency("cantilever", "y") - 1.0))
        errors["z"].append(abs(second.value / beam_frequency("cantilever", "z") - 1.0))
        assert statuses(result) == {"rigid_body_restraint": "pass", "solver_residual": "pass", "eigen_residual": "pass",
                                    "rigid_body_modes": "pass", "eigen_determinism": "pass"}
        assert result.summary["n_rigid_modes"] == 0
        assert not any(s.meta["rigid"] for s in result.steps)
    for direction in "yz":  # measured y: 1.66 %, 0.76 %; z: 1.03 %, 0.53 %
        assert errors[direction][1] < errors[direction][0]
        assert errors[direction][1] < CLAMPED_BEAM_RTOL
    # the second bending mode along y is third in the list
    third = result.steps[2]
    assert direction_of(third) == "y"
    assert third.value == pytest.approx(beam_frequency("cantilever", "y", 2), rel=1.5 * CLAMPED_BEAM_RTOL)


def test_free_body_reports_six_rigid_modes_then_the_free_free_beam():
    mesh = box_mesh(SIZE, (20, 2, 4))
    result = run(mesh, study(modal=ModalOptions(n_modes=8)))
    rigid, elastic = result.steps[:6], result.steps[6:]
    assert all(s.value == 0.0 and s.meta["rigid"] and "rigid-body" in s.label for s in rigid)
    assert not any(s.meta["rigid"] for s in elastic)
    assert result.summary["n_rigid_modes"] == 6 and result.summary["rigid_body_motions_free"] == 6
    checks = statuses(result)
    assert checks["rigid_body_restraint"] == "info"  # nothing is held, and a modal study may be free
    assert checks["rigid_body_modes"] == "pass" and checks["eigen_residual"] == "pass"

    assert (direction_of(elastic[0]), direction_of(elastic[1])) == ("y", "z")
    assert elastic[0].value == pytest.approx(beam_frequency("free-free", "y"), rel=FREE_BEAM_RTOL)
    assert elastic[1].value == pytest.approx(beam_frequency("free-free", "z"), rel=FREE_BEAM_RTOL)

    # the three rigid translations carry the whole mass in each direction; elastic modes carry none
    total = np.array(rigid[0].meta["total_mass"])
    assert total == pytest.approx([TOTAL_MASS] * 3, rel=1e-10)
    rigid_mass = np.sum([s.meta["effective_mass"] for s in rigid], axis=0)
    assert rigid_mass == pytest.approx(total, rel=DENSE_MASS_TOL)
    assert np.abs([s.meta["effective_mass"] for s in elastic]).max() < DENSE_MASS_TOL * TOTAL_MASS
    assert result.summary["effective_mass_fraction_sum"] == pytest.approx([1.0, 1.0, 1.0], abs=DENSE_MASS_TOL)


# --------------------------------------------------------------------------------- scaling
def test_mode_shapes_are_mass_normalised_and_orthogonal():
    mesh = box_mesh(SIZE, (10, 1, 2))
    result = run(mesh, clamped())
    phi = shapes(result)
    mass = assemble_mass(mesh, MATERIALS)
    stiffness = assemble_stiffness(mesh, MATERIALS)
    omega2 = (2.0 * np.pi * np.array([s.value for s in result.steps])) ** 2
    assert np.abs(phi.T @ (mass @ phi) - np.eye(6)).max() < SCALING_TOL
    modal_stiffness = phi.T @ (stiffness @ phi)
    assert np.abs(modal_stiffness / np.sqrt(np.outer(omega2, omega2)) - np.eye(6)).max() < SCALING_TOL
    # the supported face does not move in any mode
    assert np.abs(phi.reshape(-1, 3, 6)[mesh.face_nodes([BOX_FACES["x0"]])]).max() == 0.0
    for step in result.steps:
        assert step.meta["generalized_mass"] == 1.0 and step.meta["normalization"] == "mass"
        assert step.meta["eigenvalue"] == pytest.approx((2.0 * np.pi * step.value) ** 2, rel=1e-12)
        assert step.meta["effective_mass"] == pytest.approx(np.square(step.meta["participation"]), rel=1e-12)


def dense_modes(mesh, spec):
    """Every mode of the supported model by a dense solve, with participation of unit translations."""
    constraints = build_constraints(mesh, spec)
    mass = assemble_mass(mesh, MATERIALS)
    stiffness = assemble_stiffness(mesh, MATERIALS)
    k = constraints.reduce_matrix(stiffness).toarray()
    m = constraints.reduce_matrix(mass).toarray()
    omega2, vectors = scipy.linalg.eigh(k, m)
    unit = np.zeros((mesh.n_dof, 3))
    for axis in range(3):
        unit[axis::3, axis] = 1.0
    seen = constraints.T.T @ (mass @ unit)  # what the free unknowns feel of a unit translation of everything
    total = np.einsum("ij,ij->j", unit, mass @ unit)
    limit = np.einsum("ij,ij->j", seen, np.linalg.solve(m, seen))
    return np.sqrt(omega2) / (2.0 * np.pi), (vectors.T @ seen) ** 2, total, limit


def test_effective_mass_sums_to_the_movable_mass_in_the_limit():
    """With every mode included the effective masses add up to the mass that can move.

    That is the total mass less the share carried by the supported nodes, a share that halves when the mesh
    along the beam is halved (2.5 % with 4 elements, 1.3 % with 8).
    """
    held_share = []
    for divisions in ((4, 1, 1), (8, 1, 1)):
        mesh = box_mesh(SIZE, divisions)
        spec = clamped(10)
        frequencies, effective, total, limit = dense_modes(mesh, spec)
        result = run(mesh, spec)
        assert [s.value for s in result.steps] == pytest.approx(frequencies[:10], rel=DENSE_FREQUENCY_RTOL)
        ours = np.array([s.meta["effective_mass"] for s in result.steps])
        assert np.abs(ours - effective[:10]).max() < DENSE_MASS_TOL * TOTAL_MASS
        assert total == pytest.approx([TOTAL_MASS] * 3, rel=1e-10)

        cumulative = np.cumsum(effective, axis=0)
        assert np.all(np.diff(cumulative, axis=0) >= 0.0)
        assert cumulative[-1] == pytest.approx(limit, rel=1e-9)  # all modes: exactly the movable mass
        assert np.all(cumulative[9] < limit) and np.all(limit < total)
        assert np.array(result.summary["effective_mass_fraction_sum"]) == pytest.approx(cumulative[9] / total, abs=DENSE_MASS_TOL)
        held_share.append(1.0 - limit[0] / total[0])
    assert held_share[0] == pytest.approx(0.0254, abs=5e-4) and held_share[1] == pytest.approx(0.0127, abs=5e-4)


# --------------------------------------------------------------------------------- options
def test_frequency_bounds():
    mesh = box_mesh(SIZE, (10, 1, 2))
    base = [s.value for s in run(mesh, clamped()).steps]  # 42.4, 83.8, 264.1, 503.3, 630.3, 735.3 Hz
    above = run(mesh, clamped(3, min_frequency=100.0))
    assert [s.value for s in above.steps] == pytest.approx(base[2:5], rel=1e-8)
    assert statuses(above)["eigen_residual"] == "pass"
    below = run(mesh, clamped(6, max_frequency=300.0))
    assert [s.value for s in below.steps] == pytest.approx(base[:3], rel=1e-8)
    assert below.summary["band_complete"] is True and below.summary["n_modes"] == 3


def test_loads_are_noted_and_not_used():
    mesh = box_mesh(SIZE, (10, 1, 2))
    plain = run(mesh, clamped(2))
    loaded = run(mesh, study(supports=[Fixed(faces=faces("x0"))], modal=ModalOptions(n_modes=2),
                             loads=[ForceLoad(faces=faces("x1"), vector=(1.0e6, 0.0, 0.0))]))
    assert [s.value for s in loaded.steps] == [s.value for s in plain.steps]
    assert any("loads are not used in a modal study" in note for note in loaded.provenance.notes)


def test_more_modes_than_the_model_has():
    mesh = box_mesh(SIZE, (1, 1, 1))
    with pytest.raises(InputError) as caught:
        run(mesh, clamped(500))
    assert caught.value.code == "too_many_modes"


def test_eigen_solves_use_a_float64_factorization():
    result = run(box_mesh(SIZE, (10, 1, 2)), clamped(2))
    assert result.provenance.precision.startswith("fp64")
    assert result.provenance.eigen["kind"] == "modal" and result.provenance.eigen["converged"] is True
    assert any("float64 factorization" in note for note in result.provenance.notes)


def test_eigen_precision_follows_the_study_unless_it_is_mixed():
    """ "mixed" (a float32 factor) is replaced; a float64-accurate precision the owner names is kept."""
    from types import SimpleNamespace

    from fea.studies.inhouse import EIGEN_PRECISION, eigen_precision

    def asked(precision: str) -> str:
        return eigen_precision(SimpleNamespace(solver=SimpleNamespace(precision=precision)))

    assert EIGEN_PRECISION == "emulated"
    assert (asked("mixed"), asked("double"), asked("emulated")) == ("emulated", "double", "emulated")


@pytest.mark.gpu
def test_emulated_float64_factor_serves_the_eigen_solve_on_the_gpu():
    """ "emulated" (cuDSS emulated float64) is kept for an eigen run; frequencies match the float64 CPU factor.

    Measured: 5.3e-11 relative on six modes of a 1,617-node cantilever. Limit: 1e-9 (the eigen tolerance is 1e-10).
    """
    mesh = box_mesh(SIZE, (16, 3, 3))
    on_gpu = {"small_system_dofs": 0, "gpu_solve_min_dofs": 0}
    emulated = run(mesh, clamped().model_copy(update={"solver": SolverOptions(device="gpu", precision="emulated", extra=on_gpu)}))
    reference = run(mesh, clamped().model_copy(update={"solver": SolverOptions(device="cpu", precision="double")}))
    record = emulated.provenance.linear_systems[0]
    assert record["backend"] == "cudss" and record["precision"].startswith("fp64emu"), record
    assert not any("eigen solves use a float64 factorization" in note for note in emulated.provenance.notes)
    a, b = np.array([s.value for s in emulated.steps]), np.array([s.value for s in reference.steps])
    assert np.abs(a / b - 1.0).max() < 1.0e-9
