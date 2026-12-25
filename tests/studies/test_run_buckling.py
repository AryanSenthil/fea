"""``run_study`` on linear buckling studies against the Euler column, with mesh trends.

The reference is the Euler load corrected for shear (``euler_column(...)["critical_load_shear_corrected"]``): a
3D solid column sits below raw Euler by that much, plus about 0.2 % from the continuum term beam theory drops.

Tolerances (each a named constant below):
- clamped-free: 0.6 % on the finest mesh (measured +1.45 %, +0.52 %, +0.31 %; the clamp also stops warping, so
  the solid stays a little above the beam), error falling with every refinement;
- pinned-pinned, zero Poisson ratio: 0.3 % (measured -0.16 %, -0.20 %, -0.20 %: converged at the continuum term);
- pinned-pinned, steel: 2 % (measured -1.6 %, -1.2 %, -1.05 %). The pin here is "no lateral motion on the whole
  end face", the nearest thing face supports allow; it also stops the Poisson expansion of the end face, which
  costs about 1 % and converges slowly because the edge of that face is a stress singularity;
- reversed load, load scaling, repeated run: 1e-8 relative (measured 1e-10).
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    BucklingOptions,
    Displacement,
    Fixed,
    Frictionless,
    MaterialAssignment,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import run_study
from fea.verify import analytic

STEEL = get_material("steel")
STEEL_NU0 = STEEL.model_copy(update={"name": "steel, nu = 0", "poisson_ratio": 0.0})
E = STEEL.youngs_modulus

LENGTH, SIDE, PRESSURE = 1.0, 0.05, 1.0e6
SECTION = analytic.rectangle_section(SIDE, SIDE)
REFERENCE_LOAD = PRESSURE * SECTION["area"]  # the load the factor multiplies

CLAMPED_RTOL = 0.006
PINNED_NU0_RTOL = 0.003
PINNED_STEEL_RTOL = 0.02
REPEAT_RTOL = 1e-8


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(material=STEEL, **kw) -> StudySpec:
    return StudySpec(name="t", type="buckling", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)], **kw)


def run(mesh, spec, material=STEEL):
    return run_study(mesh, spec, {1: material}, confidence=False)


def euler(ends: str, material=STEEL) -> float:
    reference = analytic.euler_column(LENGTH, E, SECTION["I_z"], ends=ends, area=SECTION["area"],
                                      poisson_ratio=material.poisson_ratio, section="rectangle")
    return reference["critical_load_shear_corrected"]


def clamped_free(divisions, pressure=PRESSURE, **kw):
    mesh = box_mesh((LENGTH, SIDE, SIDE), divisions)
    spec = study(supports=[Fixed(faces=faces("x0"))], loads=[PressureLoad(faces=faces("x1"), magnitude=pressure)], **kw)
    return mesh, run(mesh, spec)


def pinned_pinned(divisions, material):
    """Half the column: a pin at x = 0 (the loaded end face cannot move sideways), a symmetry plane at mid-span."""
    mesh = box_mesh((LENGTH / 2.0, SIDE, SIDE), divisions)
    spec = study(material, supports=[Displacement(faces=faces("x0"), uy=0.0, uz=0.0), Frictionless(faces=faces("x1"))],
                 loads=[PressureLoad(faces=faces("x0"), magnitude=PRESSURE)])
    return run(mesh, spec, material)


def statuses(result) -> dict[str, str]:
    return {c.name: c.status for c in result.checks}


# --------------------------------------------------------------------------------- Euler column
def test_clamped_free_column_converges_to_euler():
    errors = []
    for divisions in ((10, 1, 1), (20, 2, 2), (40, 2, 2)):
        mesh, result = clamped_free(divisions)
        factors = result.summary["load_factors"]
        errors.append(abs(factors[0] * REFERENCE_LOAD / euler("fixed-free") - 1.0))
        assert factors == sorted(factors) and len(factors) == 3
        assert factors[1] == pytest.approx(factors[0], rel=0.01)  # a square section buckles alike both ways
        assert statuses(result) == {"rigid_body_restraint": "pass", "solver_residual": "pass", "equilibrium": "pass",
                                    "eigen_residual": "pass", "eigen_determinism": "pass"}
    assert errors[0] > errors[1] > errors[2], errors
    assert errors[2] < CLAMPED_RTOL


def test_pinned_pinned_column():
    meshes = ((10, 2, 2), (20, 2, 2), (40, 2, 2))
    clean = [pinned_pinned(d, STEEL_NU0).summary["critical_load_factor"] * REFERENCE_LOAD / euler("pinned-pinned", STEEL_NU0) - 1.0
             for d in meshes]
    assert all(abs(e) < PINNED_NU0_RTOL for e in clean), clean
    assert abs(clean[2] - clean[1]) < abs(clean[1] - clean[0])  # settling: -0.164 %, -0.196 %, -0.198 %
    assert all(e < 0.0 for e in clean)  # a solid is below the beam value

    steel = [pinned_pinned(d, STEEL).summary["critical_load_factor"] * REFERENCE_LOAD / euler("pinned-pinned") - 1.0
             for d in meshes]
    assert abs(steel[0]) > abs(steel[1]) > abs(steel[2]), steel
    assert abs(steel[2]) < PINNED_STEEL_RTOL


# --------------------------------------------------------------------------------- what a result holds
def test_buckling_steps_and_provenance():
    mesh, result = clamped_free((10, 1, 1), buckling=BucklingOptions(n_modes=2))
    assert [s.kind for s in result.steps] == ["buckling_mode", "buckling_mode"]
    assert [s.value for s in result.steps] == result.summary["load_factors"]
    assert result.summary["critical_load_factor"] == result.steps[0].value
    assert result.summary["negative_load_factors"] is None
    first = result.steps[0]
    shape = first.node_fields["displacement"]
    assert shape.shape == (mesh.n_nodes, 3)
    assert np.abs(shape).max() == pytest.approx(1.0, abs=1e-12) and shape.max() == pytest.approx(1.0, abs=1e-12)
    assert np.abs(shape[mesh.face_nodes([BOX_FACES["x0"]])]).max() == 0.0
    assert np.abs(shape[mesh.face_nodes([BOX_FACES["x1"]])]).max() == pytest.approx(1.0, abs=1e-12)  # the free end
    assert first.meta["reversed_load"] is False and first.meta["converged"] is True
    # one factorization serves the static pre-stress and the eigen solve
    assert len(result.provenance.linear_systems) == 1
    assert result.provenance.eigen["reused_static_factorization"] is True
    assert result.provenance.precision.startswith("fp64")
    # the pre-stress state is reported: uniform compression equal to the pressure, reaction equal to the load
    assert result.summary["prestress"]["max_von_mises_ip"] == pytest.approx(PRESSURE, rel=0.5)
    assert result.summary["prestress"]["reaction_force"][0] == pytest.approx(REFERENCE_LOAD, rel=1e-8)


def test_load_factor_scales_with_the_load_and_repeats():
    _, once = clamped_free((10, 1, 1))
    _, again = clamped_free((10, 1, 1))
    _, doubled = clamped_free((10, 1, 1), pressure=2.0 * PRESSURE)
    assert again.summary["load_factors"] == once.summary["load_factors"]  # deterministic
    assert np.array(doubled.summary["load_factors"]) == pytest.approx(0.5 * np.array(once.summary["load_factors"]), rel=REPEAT_RTOL)


def test_integration_presets():
    """The geometric stiffness integrand is cubic on straight elements, so 4 and 15 points differ a little."""
    _, standard = clamped_free((10, 1, 1))
    _, full = clamped_free((10, 1, 1), solver=SolverOptions(integration="full"))
    _, calculix = clamped_free((10, 1, 1), solver=SolverOptions(integration="calculix"))
    assert calculix.summary["load_factors"] == pytest.approx(standard.summary["load_factors"], rel=REPEAT_RTOL)  # same rules
    difference = np.array(full.summary["load_factors"]) / np.array(standard.summary["load_factors"]) - 1.0
    assert np.abs(difference).max() < 1e-4  # measured 3e-6 on the first factor, 3e-5 on the third
    assert full.provenance.integration_points["geometric"] == 15


# --------------------------------------------------------------------------------- negative factors
def held_block(pressure, **solver):
    """A block held by sliding supports on three faces: the end pressure gives a uniform stress and nothing else."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (10, 1, 1))
    supports = [Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0")), Frictionless(faces=faces("z0"))]
    spec = study(supports=supports, loads=[PressureLoad(faces=faces("x1"), magnitude=pressure)], solver=SolverOptions(**solver))
    return run(mesh, spec)


def test_tension_has_no_positive_factor():
    result = held_block(-PRESSURE)
    assert result.steps == [] and result.summary["load_factors"] == []
    assert result.summary["critical_load_factor"] is None and result.summary["n_modes"] == 0
    checks = statuses(result)
    assert checks["eigen_residual"] == "warn" and checks["equilibrium"] == "pass"
    assert any("no compressive direction" in note for note in result.provenance.notes)


def test_negative_factors_are_reported_when_asked_for():
    compression = held_block(PRESSURE).summary["load_factors"]
    result = held_block(-PRESSURE, extra={"buckling_negative_modes": 2})
    assert result.summary["load_factors"] == []
    negative = result.summary["negative_load_factors"]
    assert negative == pytest.approx([-compression[0], -compression[1]], rel=REPEAT_RTOL)
    assert [s.value for s in result.steps] == negative
    assert all(s.meta["reversed_load"] and "reversed load" in s.label for s in result.steps)
    assert result.provenance.options["buckling_negative_modes"] == 2
