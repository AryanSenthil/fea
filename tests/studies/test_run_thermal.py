"""``run_study`` on thermal and thermal stress studies: slab conduction, heat balance, a short transient.

Tolerances (each a named constant below):
- steady conduction through a slab is linear or quadratic in x, which TET10 holds exactly: 1e-10 relative
  (measured 2e-15 to 3e-13) for temperature, heat flux and the heat balance;
- transient against the lumped-capacity solution at one time constant: backward Euler is first order in time, so
  the error halves with the step (measured 0.91 %, 0.46 %, 0.23 % of the temperature drop for 20, 40, 80 steps);
  the 80-step run must be within 0.4 %. The Biot number is 7e-4, so the body is uniform to 0.11 % of the drop;
- thermal stress with a uniform temperature against the restrained-bar closed forms: 1e-9 relative (measured 1e-15).
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.errors import InputError, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Convection,
    Fixed,
    FixedTemperature,
    Frictionless,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    Radiation,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import run_study
from fea.verify import analytic

STEEL = get_material("steel")
E, NU, ALPHA, K = STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.thermal_expansion, STEEL.conductivity
MATERIALS = {1: STEEL}

EXACT_RTOL = 1e-10
TRANSIENT_TOL = 0.004  # of the temperature drop, 80 steps
THERMAL_STRESS_RTOL = 1e-9

THICKNESS, AREA = 0.2, 0.01  # the slab: 0.2 m along x, 0.1 m x 0.1 m across


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(kind: str = "thermal", **kw) -> StudySpec:
    return StudySpec(name="t", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)], **kw)


def run(mesh, spec, **kw):
    return run_study(mesh, spec, MATERIALS, confidence=False, **kw)


def statuses(result) -> dict[str, str]:
    return {c.name: c.status for c in result.checks}


@pytest.fixture(scope="module")
def slab():
    return box_mesh((THICKNESS, 0.1, 0.1), (4, 2, 2))


GENERATION = 2.0e5  # W/m^3
SLAB_CASES = {
    "temperature-temperature": (
        [FixedTemperature(faces=faces("x0"), temperature=400.0), FixedTemperature(faces=faces("x1"), temperature=300.0)],
        {"left": ("temperature", 400.0), "right": ("temperature", 300.0)},
    ),
    "flux-film": (
        [HeatFluxLoad(faces=faces("x0"), flux=5000.0), Convection(faces=faces("x1"), coefficient=25.0, ambient_temperature=293.15)],
        {"left": ("flux", 5000.0), "right": ("film", 25.0, 293.15)},
    ),
    "temperature-film with heat generation": (
        [FixedTemperature(faces=faces("x0"), temperature=350.0),
         Convection(faces=faces("x1"), coefficient=100.0, ambient_temperature=300.0),
         InternalHeat(bodies=BodiesById(ids=[1]), power=GENERATION * THICKNESS * AREA)],
        {"left": ("temperature", 350.0), "right": ("film", 100.0, 300.0), "heat_generation": GENERATION},
    ),
}


@pytest.mark.parametrize("name", list(SLAB_CASES))
def test_slab_conduction_is_exact(slab, name):
    conditions, sides = SLAB_CASES[name]
    reference = analytic.slab_conduction(THICKNESS, K, **sides)
    result = run(slab, study(thermal=conditions))
    step = result.step(0)
    assert step.kind == "thermal" and set(step.node_fields) == {"temperature", "heat_flux", "reaction_heat"}
    x = slab.nodes[:, 0]
    exact_t, exact_q = reference["temperature"](x), reference["heat_flux"](x)
    assert np.abs(step.node_fields["temperature"] - exact_t).max() < EXACT_RTOL * np.abs(exact_t).max()
    flux = step.node_fields["heat_flux"]
    scale = np.abs(exact_q).max()
    assert np.abs(flux[:, 0] - exact_q).max() < EXACT_RTOL * scale
    assert np.abs(flux[:, 1:]).max() < EXACT_RTOL * scale

    # heat balance: what enters equals what leaves, and each side carries the closed-form heat flow
    assert statuses(result) == {"solver_residual": "pass", "thermal_balance": "pass"}
    heat_in_left, heat_in_right = reference["heat_in_left"] * AREA, reference["heat_in_right"] * AREA
    generated = reference["heat_generated"] * AREA
    expected_in = sum(q for q in (heat_in_left, heat_in_right, generated) if q > 0.0)
    assert result.summary["heat_in"] == pytest.approx(expected_in, rel=EXACT_RTOL)
    assert result.summary["heat_out"] == pytest.approx(expected_in, rel=EXACT_RTOL)
    by_condition = {entry["index"]: entry["power"] for entry in result.summary["heat_by_condition"]}
    assert by_condition[0] == pytest.approx(heat_in_left, rel=EXACT_RTOL)
    assert by_condition[1] == pytest.approx(heat_in_right, rel=EXACT_RTOL)
    # reaction heat lives on fixed-temperature nodes only and adds up to the heat through those faces
    reaction = step.node_fields["reaction_heat"]
    fixed = [i for i, c in enumerate(conditions) if isinstance(c, FixedTemperature)]
    assert reaction.sum() == pytest.approx(sum(by_condition[i] for i in fixed), rel=EXACT_RTOL, abs=EXACT_RTOL * expected_in)
    assert result.summary["max_temperature"] == pytest.approx(float(exact_t.max()), rel=EXACT_RTOL)
    assert result.provenance.n_dof == slab.n_nodes


def test_steady_run_without_an_anchor_is_refused(slab):
    with pytest.raises(InputError) as caught:
        run(slab, study(thermal=[HeatFluxLoad(faces=faces("x0"), flux=10.0)]))
    assert caught.value.code == "unanchored_thermal"


# --------------------------------------------------------------------------------- transient
EDGE, FILM, T_START, T_AIR = 0.02, 10.0, 400.0, 300.0


def cooling_cube(n_steps: int, tau: float, **options):
    mesh = box_mesh((EDGE, EDGE, EDGE), (2, 2, 2))
    spec = study(
        thermal=[Convection(faces=faces(*BOX_FACES), coefficient=FILM, ambient_temperature=T_AIR)],
        thermal_options=ThermalOptions(transient=True, initial_temperature=T_START),
        transient=TransientOptions(duration=tau, initial_increment=tau / n_steps, **options),
    )
    return run(mesh, spec)


def test_transient_cooling_follows_the_lumped_solution():
    reference = analytic.lumped_cooling(EDGE**3, 6.0 * EDGE**2, STEEL.density, STEEL.specific_heat, FILM, T_START, T_AIR,
                                        conductivity=K)
    tau = reference["time_constant"]
    assert reference["biot"] < 1e-3
    errors = []
    for n_steps in (20, 40, 80):
        result = cooling_cube(n_steps, tau, output_interval=tau / 4.0)
        times = [s.value for s in result.steps]
        assert times == pytest.approx([0.0, tau / 4, tau / 2, 3 * tau / 4, tau], rel=1e-12)
        assert all(s.kind == "time" for s in result.steps)
        mean = np.array([s.node_fields["temperature"].mean() for s in result.steps])
        exact = reference["temperature"](np.array(times))
        errors.append(np.abs(mean - exact).max() / (T_START - T_AIR))
        assert mean[0] == pytest.approx(T_START, rel=1e-12)
        # the heat balance of the last step closes: convection out equals the heat leaving storage
        assert statuses(result) == {"solver_residual": "pass", "thermal_balance": "pass"}
        assert result.summary["heat_stored_rate"] == pytest.approx(-result.summary["heat_out"], rel=1e-8)
        assert result.summary["n_steps"] == n_steps and result.summary["time_step"] == pytest.approx(tau / n_steps)
    assert errors[0] > errors[1] > errors[2]
    assert errors[1] == pytest.approx(errors[0] / 2.0, rel=0.1)  # first order in the time step
    assert errors[2] < TRANSIENT_TOL


def test_transient_keeps_every_step_by_default():
    result = cooling_cube(10, 100.0)
    assert len(result.steps) == 11
    assert result.provenance.transient["scheme"] == "backward_euler"
    assert result.summary["max_temperature_over_time"] == pytest.approx(T_START, rel=1e-3)


def test_radiation_steps_keep_one_factored_system(monkeypatch):
    """Radiation changes the matrix values at every iteration of every step and never its pattern: one system is
    factored and then given new values. Factoring afresh each time gives the same temperatures (limit 1e-9 of the
    largest; the Newton loop of the thermal engine stops far below that)."""
    from fea.studies.inhouse import StudyFactor

    mesh = box_mesh((0.2, 0.05, 0.05), (6, 2, 2))
    spec = study(thermal=[FixedTemperature(faces=faces("x0"), temperature=900.0),
                          Radiation(faces=faces("x1"), emissivity=0.8, ambient_temperature=300.0)],
                 thermal_options=ThermalOptions(transient=True, initial_temperature=300.0),
                 transient=TransientOptions(duration=100.0, initial_increment=20.0))
    kept = run(mesh, spec)
    systems = kept.provenance.linear_systems
    assert len(systems) == 1 and systems[0]["refactorizations"] >= 5  # at least one new matrix in each of 5 steps
    assert systems[0]["n_solves"] == systems[0]["refactorizations"] + 1 and systems[0]["converged"]
    monkeypatch.setattr(StudyFactor, "refactorize", lambda self, A: False)
    afresh = run(mesh, spec)
    assert len(afresh.provenance.linear_systems) == systems[0]["refactorizations"] + 1
    a, b = kept.steps[-1].node_fields["temperature"], afresh.steps[-1].node_fields["temperature"]
    assert np.abs(a - b).max() < 1e-9 * b.max() and b.max() > 899.0


def test_transient_needs_time_options():
    mesh = box_mesh((EDGE, EDGE, EDGE), (1, 1, 1))
    conditions = [Convection(faces=faces("x0"), coefficient=FILM, ambient_temperature=T_AIR)]
    with pytest.raises(InputError) as caught:
        run(mesh, study(thermal=conditions, thermal_options=ThermalOptions(transient=True)))
    assert caught.value.code == "missing_transient"
    explicit = study(thermal=conditions, thermal_options=ThermalOptions(transient=True),
                     transient=TransientOptions(duration=1.0, scheme="explicit"))
    with pytest.raises(NotSupportedError) as caught:
        run(mesh, explicit)
    assert caught.value.code == "explicit_thermal"


# --------------------------------------------------------------------------------- thermal stress
BLOCK = (1.0, 0.2, 0.3)
DELTA = 50.0


def held_along_x() -> list:
    """Both x faces cannot move along x; sliding supports on y0 and z0 leave the block free to grow sideways."""
    return [Frictionless(faces=faces(k)) for k in ("x0", "x1", "y0", "z0")]


def test_thermal_stress_with_given_temperature():
    mesh = box_mesh(BLOCK, (4, 2, 2))
    result = run(mesh, study("thermal_stress", supports=held_along_x()), temperature=293.15 + DELTA)
    reference = analytic.restrained_thermal_stress(E, NU, ALPHA, DELTA, restraint="axial")
    step = result.step(0)
    stress = step.elem_fields["stress_ip"]
    scale = abs(reference["stress_xx"])
    assert np.abs(stress[..., 0] - reference["stress_xx"]).max() < THERMAL_STRESS_RTOL * scale
    assert np.abs(stress[..., 1:]).max() < THERMAL_STRESS_RTOL * scale
    assert np.abs(step.node_fields["strain"][:, 1] - reference["strain_yy"]).max() < THERMAL_STRESS_RTOL * reference["strain_yy"]
    assert np.all(step.node_fields["temperature"] == 293.15 + DELTA)
    assert result.summary["temperature_source"] == "given"
    assert result.summary["max_von_mises"] == pytest.approx(reference["von_mises"], rel=THERMAL_STRESS_RTOL)
    assert set(step.elem_fields) == {"stress_ip", "strain_ip", "stress_error"}
    checks = statuses(result)
    assert checks["equilibrium"] == "pass" and checks["thermal_balance"] == "info" and checks["rigid_body_restraint"] == "pass"


def test_thermal_stress_solves_the_temperatures_first():
    """One fixed temperature and insulation elsewhere: the solved field is uniform, so the closed form applies."""
    mesh = box_mesh(BLOCK, (4, 2, 2))
    conditions = [FixedTemperature(faces=faces("x0"), temperature=293.15 + DELTA)]
    result = run(mesh, study("thermal_stress", supports=held_along_x(), thermal=conditions))
    reference = analytic.restrained_thermal_stress(E, NU, ALPHA, DELTA, restraint="axial")
    step = result.step(0)
    assert np.abs(step.node_fields["temperature"] - (293.15 + DELTA)).max() < EXACT_RTOL * 400.0
    stress = step.elem_fields["stress_ip"]
    assert np.abs(stress[..., 0] - reference["stress_xx"]).max() < THERMAL_STRESS_RTOL * abs(reference["stress_xx"])
    assert result.summary["temperature_source"] == "solved"
    checks = statuses(result)
    assert checks["thermal_balance"] == "pass" and checks["equilibrium"] == "pass" and checks["solver_residual"] == "pass"
    assert len(result.provenance.linear_systems) == 2  # the thermal system, then the structural one
    assert result.provenance.n_dof == mesh.n_dof
    assert {"reaction_heat", "heat_flux", "temperature", "displacement"} <= set(step.node_fields)


def test_thermal_stress_matches_its_engine_on_a_temperature_gradient():
    """The runner adds a solver and checks around ``solve_thermal_stress``; the numbers must be the engine's own."""
    from fea.fem.thermoelastic import solve_thermal_stress

    mesh = box_mesh(BLOCK, (4, 2, 2))
    spec = study("thermal_stress", supports=[Fixed(faces=faces("x0"))],
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=293.15),
                          Convection(faces=faces("x1"), coefficient=200.0, ambient_temperature=293.15 + DELTA)])
    result = run(mesh, spec)
    direct = solve_thermal_stress(mesh, spec, MATERIALS)
    step = result.step(0)
    for name, expected in (("displacement", direct.displacement), ("temperature", direct.temperature),
                           ("stress", direct.stress), ("reaction_force", direct.reaction_force)):
        assert np.abs(step.node_fields[name] - expected).max() < THERMAL_STRESS_RTOL * np.abs(expected).max(), name
    assert np.abs(step.elem_fields["stress_ip"] - direct.stress_ip).max() < THERMAL_STRESS_RTOL * np.abs(direct.stress_ip).max()
    assert result.summary["heat_in"] == pytest.approx(direct.stats["heat_in"], rel=THERMAL_STRESS_RTOL)
    assert statuses(result)["thermal_balance"] == "pass"


def quarter_cylinder(n_radius: int = 2, n_angle: int = 3, n_height: int = 1):
    """A quarter of a thick cylinder (radii 0.6 and 1.0 m): every node of a box, mid-edge ones too, moved onto
    cylinders, so the elements are curved. Faces: x0 inner, x1 outer, y0 on y = 0, y1 on x = 0, z0 and z1 the ends."""
    from fea.core.mesh import Mesh

    box = box_mesh((1.0, 1.0, 0.2), (n_radius, n_angle, n_height))
    r, t = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    mesh = Mesh(np.column_stack([r * np.cos(t), r * np.sin(t), box.nodes[:, 2]]), box.tets, box.tet_body, box.tris,
                box.tri_face, box.tri_tet, box.tri_local)
    mesh.validate()
    return mesh


#: Stress of a free expansion, relative to E alpha dT, and its displacement error: rounding only.
FREE_EXPANSION_RTOL = 1e-10
PRESET_POINTS = {"standard": 4, "full": 15, "calculix": 4}


@pytest.mark.parametrize("source", ["given", "solved"])
@pytest.mark.parametrize("preset", sorted(PRESET_POINTS))
def test_free_expansion_of_a_curved_body_is_stress_free_under_every_preset(preset, source):
    """Sliding supports on three planes through the origin leave a uniform expansion free: u = alpha dT x, no stress.

    That holds to rounding on curved elements only when the stiffness, the thermal load and the stress recovery
    use the same points, which the engine keeps together for every preset. Measured on 36 curved elements,
    relative to E alpha dT: stress 2.7e-14 to 3.6e-14 at the points and 3.0e-14 to 3.4e-14 at the nodes,
    displacement 1.7e-14 to 3.1e-14, the largest under "full". Limit: 1e-10.
    """
    mesh = quarter_cylinder()
    supports = [Frictionless(faces=faces(k)) for k in ("y0", "y1", "z0")]
    hot = 293.15 + DELTA
    options = SolverOptions(integration=preset)
    if source == "given":
        result = run(mesh, study("thermal_stress", supports=supports, solver=options), temperature=hot)
    else:
        conditions = [FixedTemperature(faces=faces("x0"), temperature=hot)]
        result = run(mesh, study("thermal_stress", supports=supports, thermal=conditions, solver=options))
    step, size = result.step(0), E * ALPHA * DELTA
    points = PRESET_POINTS[preset]
    assert step.elem_fields["stress_ip"].shape[1:] == (points, 6)
    assert result.provenance.integration_points == {"stiffness": points, "conductivity": points, "thermal_load": points}
    assert np.abs(step.elem_fields["stress_ip"]).max() < FREE_EXPANSION_RTOL * size
    assert np.abs(step.node_fields["stress"]).max() < FREE_EXPANSION_RTOL * size
    want = ALPHA * DELTA * mesh.nodes
    assert np.abs(step.node_fields["displacement"] - want).max() < FREE_EXPANSION_RTOL * np.abs(want).max()
    assert statuses(result)["equilibrium"] == "pass"


def test_thermal_stress_under_the_full_preset_matches_the_closed_form():
    """The restrained block again, with 15 points for every matrix: the same exact state."""
    mesh = box_mesh(BLOCK, (4, 2, 2))
    spec = study("thermal_stress", supports=held_along_x(), solver=SolverOptions(integration="full"))
    result = run(mesh, spec, temperature=293.15 + DELTA)
    reference = analytic.restrained_thermal_stress(E, NU, ALPHA, DELTA, restraint="axial")
    stress = result.step(0).elem_fields["stress_ip"]
    assert stress.shape[1] == 15
    assert np.abs(stress[..., 0] - reference["stress_xx"]).max() < THERMAL_STRESS_RTOL * abs(reference["stress_xx"])
    assert np.abs(stress[..., 1:]).max() < THERMAL_STRESS_RTOL * abs(reference["stress_xx"])
    assert result.summary["max_von_mises"] == pytest.approx(reference["von_mises"], rel=THERMAL_STRESS_RTOL)


def test_thermal_stress_refuses_what_its_engine_cannot_do():
    mesh = box_mesh(BLOCK, (2, 1, 1))
    waiting = study("thermal_stress", supports=[Fixed(faces=faces("x0"))], temperature_from="result-17")
    with pytest.raises(InputError) as caught:
        run(mesh, waiting)
    assert caught.value.code == "temperature_missing"
    with pytest.raises(InputError) as caught:
        run(mesh, study("static", supports=[Fixed(faces=faces("x0"))]), temperature=300.0)
    assert caught.value.code == "temperature_not_used"
