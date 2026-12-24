"""``run_study`` on linear static studies against closed forms, on ``box_mesh``.

Tolerances (each a named constant below):
- cases whose exact answer TET10 can represent (uniform stress, linear or quadratic displacement) must match
  to round-off: 1e-10 relative, about 10^4 times what was measured (4e-15 to 1.5e-14);
- the cantilever is compared with the Timoshenko beam; a solid clamped on its whole end face is stiffer than the
  beam (warping and Poisson contraction are held), so the fine mesh must be within 1.5 % (measured 0.99 %) and
  the error must fall with every refinement;
- "standard" (4 points) and "full" (15 points) integration agree to 1e-8 on a straight-sided mesh, where the
  4-point stiffness is exact (measured 1e-10);
- GPU against CPU: 1e-8 relative (measured 9e-12 for assembly alone, 5e-11 with the GPU solver).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    Gravity,
    MaterialAssignment,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import run_study
from fea.verify import analytic

STEEL = get_material("steel")
E, NU = STEEL.youngs_modulus, STEEL.poisson_ratio

#: Relative tolerance where the finite element answer is exact up to round-off.
EXACT_RTOL = 1e-10
#: Cantilever tip deflection on the finest mesh, against the Timoshenko beam.
BEAM_RTOL = 0.015
#: "standard" against "full" integration on a straight-sided mesh.
PRESET_RTOL = 1e-8
#: GPU against CPU.
DEVICE_RTOL = 1e-8

SIZE = (1.0, 0.2, 0.3)


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(kind: str = "static", material=STEEL, **kw) -> StudySpec:
    return StudySpec(name="t", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)], **kw)


def symmetry() -> list:
    """Sliding supports on three perpendicular faces: they hold the block and leave it free to strain."""
    return [Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0")), Frictionless(faces=faces("z0"))]


def run(mesh, spec, material=STEEL, **kw):
    return run_study(mesh, spec, {1: material}, confidence=False, **kw)


def worst(value, exact) -> float:
    return float(np.abs(np.asarray(value) - exact).max() / np.abs(exact).max())


def statuses(result) -> dict[str, str]:
    return {c.name: c.status for c in result.checks}


@pytest.fixture(scope="module")
def block():
    return box_mesh(SIZE, (4, 2, 2))


# --------------------------------------------------------------------------------- exact cases
def test_uniform_tension_is_exact(block):
    force = 6.0e4
    result = run(block, study(supports=symmetry(), loads=[ForceLoad(faces=faces("x1"), vector=(force, 0.0, 0.0))]))
    step = result.step(0)
    stress = force / (SIZE[1] * SIZE[2])
    x = block.nodes
    exact = np.column_stack([stress * x[:, 0] / E, -NU * stress * x[:, 1] / E, -NU * stress * x[:, 2] / E])
    assert worst(step.node_fields["displacement"], exact) < EXACT_RTOL
    uniform = np.array([stress, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.abs(step.elem_fields["stress_ip"] - uniform).max() < EXACT_RTOL * stress
    assert np.abs(step.node_fields["stress"] - uniform).max() < EXACT_RTOL * stress
    assert np.abs(step.node_fields["strain"][:, 0] - stress / E).max() < EXACT_RTOL * stress / E
    assert result.summary["strain_energy"] == pytest.approx(0.5 * stress**2 / E * np.prod(SIZE), rel=EXACT_RTOL)
    assert result.summary["max_von_mises"] == pytest.approx(stress, rel=EXACT_RTOL)
    # a uniform stress has no discretisation error, and the estimate says so
    assert result.summary["stress_error_relative"] < 1e-8
    assert step.elem_fields["stress_error"].shape == (block.n_tets,)
    assert np.allclose(result.summary["reaction_force"], [-force, 0.0, 0.0], rtol=0.0, atol=EXACT_RTOL * force)
    assert statuses(result) == {"rigid_body_restraint": "pass", "solver_residual": "pass", "equilibrium": "pass"}


def test_pressure_is_exact(block):
    pressure = 2.0e6
    result = run(block, study(supports=symmetry(), loads=[PressureLoad(faces=faces("z1"), magnitude=pressure)]))
    x = block.nodes
    exact = np.column_stack([NU * pressure * x[:, 0] / E, NU * pressure * x[:, 1] / E, -pressure * x[:, 2] / E])
    assert worst(result.step(0).node_fields["displacement"], exact) < EXACT_RTOL
    total = pressure * SIZE[0] * SIZE[1]
    assert np.allclose(result.summary["reaction_force"], [0.0, 0.0, total], rtol=0.0, atol=EXACT_RTOL * total)
    # the z0 support (third in the study) carries all of it
    assert np.allclose(result.summary["support_reactions"][2], [0.0, 0.0, total], rtol=0.0, atol=EXACT_RTOL * total)
    assert np.allclose(result.summary["applied_force"], [0.0, 0.0, -total], rtol=0.0, atol=EXACT_RTOL * total)


def test_gravity_column_is_exact():
    """A standing column with zero Poisson ratio: u_z = -(rho g / E)(L z - z^2 / 2), which TET10 holds exactly."""
    material = STEEL.model_copy(update={"name": "steel, nu = 0", "poisson_ratio": 0.0})
    height, side, g = 1.0, 0.1, 9.81
    mesh = box_mesh((side, side, height), (1, 1, 6))
    spec = study(material=material, supports=[Frictionless(faces=faces("z0")), Frictionless(faces=faces("x0")),
                                               Frictionless(faces=faces("y0"))],
                 loads=[Gravity(acceleration=(0.0, 0.0, -g))])
    result = run(mesh, spec, material)
    z = mesh.nodes[:, 2]
    exact = -(material.density * g / E) * (height * z - z**2 / 2.0)
    u = result.step(0).node_fields["displacement"]
    assert worst(u[:, 2], exact) < EXACT_RTOL
    assert np.abs(u[:, :2]).max() < EXACT_RTOL * np.abs(exact).max()
    weight = material.density * g * side * side * height
    assert np.allclose(result.summary["reaction_force"], [0.0, 0.0, weight], rtol=0.0, atol=EXACT_RTOL * weight)
    assert statuses(result)["equilibrium"] == "pass"


def test_prescribed_displacement_is_exact(block):
    stretch = 1.0e-4
    result = run(block, study(supports=[*symmetry(), Displacement(faces=faces("x1"), ux=stretch)]))
    step = result.step(0)
    strain = stretch / SIZE[0]
    x = block.nodes
    exact = np.column_stack([strain * x[:, 0], -NU * strain * x[:, 1], -NU * strain * x[:, 2]])
    assert np.abs(step.node_fields["displacement"] - exact).max() < EXACT_RTOL * stretch
    assert np.abs(step.elem_fields["stress_ip"][..., 0] - E * strain).max() < EXACT_RTOL * E * strain
    force = E * strain * SIZE[1] * SIZE[2]
    reactions = np.array(result.summary["support_reactions"])
    assert reactions[3, 0] == pytest.approx(force, rel=EXACT_RTOL)  # the pulled face
    assert reactions[0, 0] == pytest.approx(-force, rel=EXACT_RTOL)  # the face that holds it
    # nothing is applied, the two reactions cancel, and the check still judges the balance
    assert np.abs(result.summary["reaction_force"]).max() < EXACT_RTOL * force
    assert statuses(result)["equilibrium"] == "pass"


def test_frictionless_supports_on_oblique_faces(block):
    """The same uniform tension on a block turned in space: every sliding support is oblique to the axes."""
    a, b = np.deg2rad(25.0), np.deg2rad(40.0)
    turn_z = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    turn_y = np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])
    rotation = turn_z @ turn_y
    turned = dataclasses.replace(block, nodes=block.nodes @ rotation.T)
    stress = 1.0e6
    result = run(turned, study(supports=symmetry(), loads=[PressureLoad(faces=faces("x1"), magnitude=-stress)]))
    x = block.nodes
    local = np.column_stack([stress * x[:, 0] / E, -NU * stress * x[:, 1] / E, -NU * stress * x[:, 2] / E])
    assert worst(result.step(0).node_fields["displacement"], local @ rotation.T) < EXACT_RTOL
    assert result.summary["max_von_mises"] == pytest.approx(stress, rel=EXACT_RTOL)
    assert statuses(result)["equilibrium"] == "pass"


def test_temperature_change_free_and_restrained(block):
    """A uniform temperature change: free expansion is stress-free; held on all six faces it is E a dT / (1 - 2 nu)."""
    delta = 50.0
    alpha = STEEL.thermal_expansion
    heat = [TemperatureChange(bodies=BodiesById(ids=[1]), delta=delta)]
    free = run(block, study(supports=symmetry(), loads=heat))
    assert np.abs(free.step(0).node_fields["displacement"] - alpha * delta * block.nodes).max() < EXACT_RTOL * alpha * delta
    blocked = E * alpha * delta / (1.0 - 2.0 * NU)
    assert np.abs(free.step(0).elem_fields["stress_ip"]).max() < EXACT_RTOL * blocked
    assert abs(free.summary["strain_energy"]) < EXACT_RTOL * blocked * alpha * delta

    held = run(block, study(supports=[Frictionless(faces=faces(k)) for k in BOX_FACES], loads=heat))
    reference = analytic.restrained_thermal_stress(E, NU, alpha, delta, restraint="triaxial")
    stress = held.step(0).elem_fields["stress_ip"]
    assert np.abs(stress[..., :3] - reference["stress_xx"]).max() < EXACT_RTOL * blocked
    assert np.abs(stress[..., 3:]).max() < EXACT_RTOL * blocked
    # elastic energy of the blocked strain: half of stress times the mechanical strain -alpha dT, three directions
    assert held.summary["strain_energy"] == pytest.approx(1.5 * blocked * alpha * delta * np.prod(SIZE), rel=EXACT_RTOL)
    assert statuses(held)["equilibrium"] == "pass"


# --------------------------------------------------------------------------------- cantilever
LENGTH, WIDTH, HEIGHT, END_FORCE = 1.0, 0.1, 0.1, 1000.0


def cantilever(divisions, **solver):
    mesh = box_mesh((LENGTH, WIDTH, HEIGHT), divisions)
    spec = study(supports=[Fixed(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=(0.0, END_FORCE, 0.0))],
                 solver=SolverOptions(**solver))
    return mesh, run(mesh, spec)


def test_cantilever_converges_to_the_beam():
    section = analytic.rectangle_section(WIDTH, HEIGHT)
    shear = analytic.shear_correction_factor("rectangle", NU) * STEEL.shear_modulus * section["area"]
    reference = analytic.cantilever_beam(LENGTH, E, section["I_z"], end_force=END_FORCE, shear_stiffness=shear)["tip_deflection"]
    errors = []
    for divisions in ((5, 1, 1), (10, 2, 2), (20, 4, 4)):
        mesh, result = cantilever(divisions)
        tip = result.step(0).node_fields["displacement"][mesh.face_nodes([BOX_FACES["x1"]]), 1].mean()
        errors.append(abs(tip / reference - 1.0))
        # reactions balance the load on every mesh, and the work of the load is twice the strain energy
        assert np.allclose(result.summary["reaction_force"], [0.0, -END_FORCE, 0.0], rtol=0.0, atol=1e-6 * END_FORCE)
        assert statuses(result)["equilibrium"] == "pass"
        assert result.summary["strain_energy"] == pytest.approx(0.5 * END_FORCE * tip, rel=1e-4)
    assert errors[0] > errors[1] > errors[2], errors  # measured 4.5 %, 1.7 %, 0.99 %
    assert errors[2] < BEAM_RTOL


def test_stress_error_estimate_falls_with_refinement():
    estimates = [cantilever(divisions)[1].summary["stress_error_relative"] for divisions in ((5, 1, 1), (10, 2, 2))]
    assert 0.0 < estimates[1] < estimates[0] < 1.0  # measured 0.16, 0.076


def test_standard_and_full_integration_agree_on_a_straight_mesh():
    _, standard = cantilever((10, 2, 2), integration="standard")
    _, full = cantilever((10, 2, 2), integration="full")
    assert standard.provenance.integration_points["stiffness"] == 4
    assert full.provenance.integration_points["stiffness"] == 15
    assert full.step(0).elem_fields["stress_ip"].shape[1] == 15
    for name in ("displacement", "stress", "reaction_force"):
        a, b = standard.step(0).node_fields[name], full.step(0).node_fields[name]
        assert np.abs(a - b).max() < PRESET_RTOL * np.abs(a).max(), name
    assert full.summary["strain_energy"] == pytest.approx(standard.summary["strain_energy"], rel=PRESET_RTOL)


def test_error_estimate_can_be_switched_off():
    _, result = cantilever((5, 1, 1), extra={"error_estimate": False})
    assert "stress_error" not in result.step(0).elem_fields
    assert result.summary["stress_error_relative"] is None
    assert result.provenance.options["error_estimate"] is False
    assert any("error estimate was switched off" in note for note in result.provenance.notes)


def test_unheld_model_is_refused_with_the_free_motions():
    mesh = box_mesh(SIZE, (2, 1, 1))
    spec = study(supports=[Frictionless(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=(1.0, 0.0, 0.0))])
    with pytest.raises(InputError) as caught:
        run(mesh, spec)
    assert caught.value.code == "unconstrained"
    assert caught.value.details["rigid_body_modes"] == 3
    assert "translation along y" in caught.value.message


# --------------------------------------------------------------------------------- GPU against CPU
@pytest.mark.gpu
def test_gpu_assembly_and_solver_match_cpu():
    """One static case three ways: all on the CPU, GPU assembly with the same CPU solver, and all on the GPU."""
    cpu_mesh, cpu = cantilever((20, 3, 3), device="cpu", linear_solver="superlu")
    _, assembled = cantilever((20, 3, 3), device="gpu", linear_solver="superlu", extra={"gpu_assembly_min_elements": 0})
    _, solved = cantilever((20, 3, 3), device="gpu", extra={"small_system_dofs": 0, "gpu_solve_min_dofs": 0})
    assert cpu.provenance.backend == "inhouse-cpu" and cpu.provenance.assembly_device == "cpu"
    assert assembled.provenance.backend == "inhouse-gpu"
    assert assembled.provenance.assembly_device.startswith("cuda") and assembled.provenance.solve_device == "cpu"
    assert solved.provenance.linear_solver == "cudss"
    from fea.core.gpu import resolve_device

    card = f"cuda:{resolve_device()}"  # the card that ran it, which the provenance must name
    assert solved.provenance.solve_device == card and solved.provenance.device == card
    assert assembled.provenance.assembly_device == card and solved.provenance.linear_systems[0]["gpu_card"] == resolve_device()
    for other in (assembled, solved):
        for name in ("displacement", "stress"):
            a, b = cpu.step(0).node_fields[name], other.step(0).node_fields[name]
            assert np.abs(a - b).max() < DEVICE_RTOL * np.abs(a).max(), name
        assert statuses(other) == {"rigid_body_restraint": "pass", "solver_residual": "pass", "equilibrium": "pass"}


@pytest.mark.gpu
def test_small_system_on_the_cpu_is_said_when_the_gpu_was_asked_for():
    """The small-system rule is a named default: when it overrides device 'gpu' for the solve, a note says so."""
    _, result = cantilever((5, 1, 1), device="gpu")
    assert result.provenance.linear_solver == "superlu" and result.provenance.solve_device == "cpu"
    assert any("although device 'gpu' was asked for" in note and "small_system_dofs" in note for note in result.provenance.notes)
    _, quiet = cantilever((5, 1, 1))  # device "auto": the rule is the default path, with nothing to explain
    assert not any("was asked for" in note for note in quiet.provenance.notes)


# --------------------------------------------------------------------------------- what the engines refuse or hold
def test_node_in_no_element_changes_nothing_and_is_named():
    """A node no element uses is held at zero by ``build_constraints``: same answer, and the count says what it is.

    Limit: displacement and reactions equal to 1e-12 of their largest value (the engine reports exactly 0).
    """
    import json

    from fea.core.mesh import Mesh

    box = box_mesh(SIZE, (4, 1, 1))
    extra = Mesh(np.vstack([box.nodes, [[5.0, 5.0, 5.0]]]), box.tets, box.tet_body, box.tris, box.tri_face, box.tri_tet,
                 box.tri_local)
    spec = study(supports=[Fixed(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=(0.0, 100.0, 0.0))])
    reference, result = run(box, spec), run(extra, spec)
    for name in ("displacement", "reaction_force"):
        a, b = reference.step(0).node_fields[name], result.step(0).node_fields[name]
        assert np.abs(a - b[:-1]).max() <= 1.0e-12 * np.abs(a).max() and not b[-1].any(), name
    assert result.summary["max_von_mises"] == pytest.approx(reference.summary["max_von_mises"], rel=1.0e-12)
    json.dumps(result.summary, allow_nan=False)  # NaN stress at the unused node must not reach the headline numbers
    assert "peaks_withheld" not in result.summary and result.summary["max_von_mises_node"] == reference.summary["max_von_mises_node"]
    restraint = {c.name: c for c in result.checks}["rigid_body_restraint"]
    n_fixed = reference.step(0).node_fields["reaction_force"].any(axis=1).sum() * 3
    assert f"{n_fixed} of {extra.n_dof} degrees of freedom are prescribed by the supports" in restraint.message
    assert "3 more belong to 1 node(s) that no element uses and are held at zero" in restraint.message
    assert "no element uses" not in {c.name: c for c in reference.checks}["rigid_body_restraint"].message
    assert any("1 node(s) belong to no element" in note for note in result.provenance.notes)


@pytest.mark.parametrize("estimate", [True, False])
def test_stress_that_is_not_finite_is_a_failed_check_not_a_lost_run(monkeypatch, estimate):
    """``zz_estimate`` refuses a NaN stress (``non_finite_stress``): the run is kept and carries a failed check."""
    import fea.fem.recovery as recovery

    real = recovery.strain_stress_ip

    def broken(*args, **kw):
        strain, stress = real(*args, **kw)
        stress = stress.copy()
        stress[0, 0, 0] = np.nan
        return strain, stress

    monkeypatch.setattr(recovery, "strain_stress_ip", broken)
    mesh = box_mesh(SIZE, (4, 1, 1))
    spec = study(supports=[Fixed(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=(0.0, 100.0, 0.0))],
                 solver=SolverOptions(extra={"error_estimate": estimate}))
    result = run_study(mesh, spec, {1: STEEL})  # with the confidence card: it must not lose the run either
    checks = {c.name: c for c in result.checks}
    assert checks["stress_finite"].status == "fail" and "not finite" in checks["stress_finite"].message
    assert checks["stress_finite"].details["count"] == 1
    assert result.summary["stress_error_relative"] is None and "stress_error" not in result.step(0).elem_fields
    assert checks["solver_residual"].status == "pass" and np.isfinite(result.step(0).node_fields["displacement"]).all()
    # a peak over a field with NaN in it is not given: the largest finite value would only look like the peak
    summary = result.summary
    assert summary["max_von_mises"] is None and summary["max_von_mises_node"] == -1
    assert summary["max_von_mises_ip"] is None and summary["max_von_mises_ip_element"] == -1
    assert set(summary["peaks_withheld"]) == {"max_von_mises", "max_von_mises_ip"}
    assert "not finite" in summary["peaks_withheld"]["max_von_mises"] and "nodal stress" in summary["peaks_withheld"]["max_von_mises"]
    assert summary["max_displacement"] > 0.0  # the displacement is whole, so its peak stands
    assert result.confidence is not None or "confidence_card" in checks
