"""Loads beyond dead forces: a pressure that follows the surface (with its load stiffness) and thermal strain."""

from functools import cache

import numpy as np
import pytest
from nonlinear_helpers import assigned, faces, quarter_cylinder, rotated_mesh, rotation_matrix
from scipy.integrate import solve_bvp
from scipy.optimize import brentq

from fea.core.errors import InputError, MeshError
from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.study import (
    Fixed,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import box_mesh
from fea.fem.loads import pressure_vector
from fea.nonlinear import MODELS, TangentPattern, solve_nonlinear, tangent_and_force
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.study import run_nonlinear_study

#: The follower force on the undeformed mesh against the dead pressure load of ``fea.fem.loads``, relative.
FORCE_TOL = 1.0e-12
#: The load stiffness against central differences of the force, relative to its largest entry.
STIFFNESS_FD_TOL = 1.0e-7
#: Homogeneous states against closed forms, relative.
CLOSED_FORM_TOL = 1.0e-8
#: Tip displacement of a solid strip against a beam solution, relative (the tolerance of the elastica tests).
ELASTICA_TOL = 0.02
#: Stress of a free thermal expansion against ``E alpha dT`` ("round-off").
FREE_EXPANSION_TOL = 1.0e-10

E, NU, SY = 200e9, 0.3, 250e6
ALPHA = 1.2e-5
BULK = E / (3.0 * (1.0 - 2.0 * NU))
ELASTIC = Material(name="elastic", youngs_modulus=E, poisson_ratio=NU, density=7800.0, thermal_expansion=ALPHA)
EPP = Material(name="epp", youngs_modulus=E, poisson_ratio=NU, density=7800.0, yield_strength=SY, thermal_expansion=ALPHA)
TURN = rotation_matrix((1.0, 2.0, 3.0), 0.7)


# --------------------------------------------------------------------------- follower pressure
@pytest.mark.parametrize("curved", [False, True])
def test_follower_force_on_the_undeformed_mesh_is_the_dead_pressure_load(curved):
    mesh = quarter_cylinder(0.1, 0.2, 0.05, (3, 4, 1)) if curved else box_mesh((2.0, 1.0, 1.0), (2, 2, 1))
    loaded = [1] if curved else [2, 4]
    load = FollowerPressure(mesh, [(loaded, 3.0e6)])
    reference = pressure_vector(mesh, loaded, 3.0e6)
    assert np.abs(load.evaluate(np.zeros(mesh.n_dof)) - reference).max() < FORCE_TOL * np.abs(reference).max()
    # a pressure given as a function of position, constant here, is the same load
    varying = FollowerPressure(mesh, [(loaded, lambda x: np.full(len(x), 3.0e6))])
    assert np.abs(varying.evaluate(np.zeros(mesh.n_dof)) - reference).max() < FORCE_TOL * np.abs(reference).max()
    # a rigid rotation turns the force with the surface
    u = (mesh.nodes @ (TURN - np.eye(3)).T).reshape(-1)
    turned = load.evaluate(u).reshape(-1, 3)
    assert np.abs(turned - reference.reshape(-1, 3) @ TURN.T).max() < FORCE_TOL * np.abs(reference).max()


def test_load_stiffness_is_the_derivative_of_the_follower_force():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 2, 1))
    pattern = TangentPattern(mesh.tets, mesh.n_nodes)
    rng = np.random.default_rng(1)
    u = 0.05 * rng.standard_normal(mesh.n_dof)
    full = FollowerPressure(mesh, [([2, 4], lambda x: 3.0e6 * (1.0 + x[:, 2]))], pattern, stiffness="full")
    k_load = full.stiffness_matrix(u, pattern, scale=0.7).toarray()
    step = 1.0e-6
    numeric = np.zeros_like(k_load)
    for j in np.flatnonzero(np.abs(k_load).sum(axis=0) > 0.0):
        d = np.zeros(mesh.n_dof)
        d[j] = step
        numeric[:, j] = -0.7 * (full.evaluate(u + d) - full.evaluate(u - d)) / (2.0 * step)
    scale = np.abs(k_load).max()
    assert np.abs(k_load - numeric).max() < STIFFNESS_FD_TOL * scale
    assert np.abs(k_load - k_load.T).max() > 0.1 * scale  # a patch with a free edge: not symmetric
    symmetric = FollowerPressure(mesh, [([2, 4], lambda x: 3.0e6 * (1.0 + x[:, 2]))], pattern, stiffness="symmetric")
    assert symmetric.symmetric and not full.symmetric
    k_sym = symmetric.stiffness_matrix(u, pattern, scale=0.7).toarray()
    assert np.abs(k_sym - 0.5 * (k_load + k_load.T)).max() < 1e-12 * scale
    none = FollowerPressure(mesh, [([2, 4], 3.0e6)], pattern, stiffness="none")
    assert abs(none.stiffness_matrix(u, pattern)).max() == 0.0
    # a closed surface under a uniform pressure has a symmetric load stiffness
    closed = FollowerPressure(mesh, [([1, 2, 3, 4, 5, 6], 3.0e6)], pattern, stiffness="full").stiffness_matrix(u, pattern).toarray()
    assert np.abs(closed - closed.T).max() < 1e-9 * np.abs(closed).max()
    # left on "auto" (the default) a load assembles all of its stiffness until the driver has measured its asymmetry
    auto = FollowerPressure(mesh, [([2, 4], 3.0e6)], pattern)
    assert auto.asked == "auto" and auto.undecided and auto.stiffness == "full"
    assert auto.settle(1e-14) == "symmetric" and auto.symmetric and not auto.undecided
    assert auto.settle(0.3) == "full" and not auto.symmetric and auto.asymmetry == 0.3
    assert full.settle(0.0) == "full" and symmetric.settle(0.3) == "symmetric"  # a mode that was asked for stays
    with pytest.raises(InputError, match="unknown load stiffness"):
        FollowerPressure(mesh, [([2], 1.0)], stiffness="exact")
    with pytest.raises(InputError, match="selects no faces"):
        FollowerPressure(mesh, [([], 1.0)])
    with pytest.raises(MeshError):  # a face the mesh does not have
        FollowerPressure(mesh, [([9], 1.0)])
    with pytest.raises(InputError, match="bind"):
        FollowerPressure(mesh, [([2], 1.0)]).evaluate(u, blocks=pattern.new_blocks())


def _hydrostatic_study(pressure: float, **extra) -> StudySpec:
    """A block on three sliding planes with the pressure on its three other faces: a hydrostatic state."""
    return StudySpec(
        name="hydrostatic", type="nonlinear_static", materials=[assigned(ELASTIC)],
        supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))],
        loads=[PressureLoad(faces=faces(2, 4, 6), magnitude=pressure)],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=False, initial_increment=0.25, max_increment=0.25),
        solver=SolverOptions(extra={"nl_model": "hencky", **extra}),
    )


@pytest.mark.parametrize("oblique", [False, True])
def test_hydrostatic_follower_pressure_matches_the_closed_form(oblique):
    """Hencky elasticity under a pressure p on the deformed surface: Cauchy stress -p I, so K ln(J) / J = -p.

    A dead pressure acts on the undeformed area instead and gives K ln(J) / J = -p / J^(2/3): a different volume.
    """
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    if oblique:
        mesh = rotated_mesh(mesh, TURN)
    pressure = 0.2 * BULK
    j_follower = brentq(lambda j: BULK * np.log(j) / j + pressure, 0.5, 1.0, xtol=1e-15)
    j_dead = brentq(lambda j: BULK * np.log(j) / j + pressure / j ** (2.0 / 3.0), 0.5, 1.0, xtol=1e-15)
    assert abs(j_follower - j_dead) > 0.01  # the two readings of "pressure" differ by 1.6 % of the volume here

    result = run_nonlinear_study(mesh, _hydrostatic_study(pressure), {1: ELASTIC})
    assert result.summary["pressure"] == "follower" and result.summary["model"] == "hencky"
    # the edge of the loaded surface lies in the sliding planes: the load stiffness is symmetric on the unknowns,
    # the driver measures that and keeps the symmetric solvers
    assert result.summary["load_stiffness"] == ["symmetric"] and result.provenance.options["load_stiffness"] == "auto"
    assert not any("unsymmetric" in note for note in result.provenance.notes)
    stretch = j_follower ** (1.0 / 3.0)
    u = result.steps[-1].node_fields["displacement"]
    assert np.abs(u - (stretch - 1.0) * mesh.nodes).max() < CLOSED_FORM_TOL
    stress = result.steps[-1].elem_fields["stress_ip"]
    assert np.abs(stress[..., :3] + pressure).max() < CLOSED_FORM_TOL * pressure
    assert np.abs(stress[..., 3:]).max() < CLOSED_FORM_TOL * pressure
    # the applied force is the pressure on the deformed faces, and the supports balance it
    area = stretch**2 * np.array([1.0, 2.0, 2.0])  # deformed areas of the faces with normals x, y, z
    applied = np.array(result.summary["applied_force"])
    expected = -pressure * area if not oblique else TURN @ (-pressure * area)
    assert np.abs(applied - expected).max() < CLOSED_FORM_TOL * pressure
    assert {c.name: c.status for c in result.checks}["equilibrium"] == "pass"
    assert any("follow the deformed surface" in a.text for a in result.assumptions)

    dead = run_nonlinear_study(mesh, _hydrostatic_study(pressure, nl_pressure="dead"), {1: ELASTIC})
    assert dead.summary["pressure"] == "dead"
    u_dead = dead.steps[-1].node_fields["displacement"]
    assert np.abs(u_dead - (j_dead ** (1.0 / 3.0) - 1.0) * mesh.nodes).max() < CLOSED_FORM_TOL
    # running a pressure as a dead load under large deformation is the owner's explicit choice, and the result says so
    assert any("nl_pressure = 'dead'" in note for note in dead.provenance.notes)
    said = [a for a in dead.assumptions if "dead loads" in a.text and "nl_pressure" in a.text]
    assert said and said[0].source == "owner" and not any("follow the deformed surface" in a.text for a in dead.assumptions)


def follower_elastica_tip(load: float) -> tuple[float, float]:
    """Tip deflection w/L and shortening u/L of a cantilever under a uniform load that stays normal to its axis.

    ``load = q L^3 / (E I)``. Inextensible beam, local axial and shear force N, V, curvature kappa:
    ``theta' = kappa, kappa' = -V, N' = kappa V, V' = -kappa N + load``, with ``theta(0) = 0`` and
    ``kappa = N = V = 0`` at the free end; solved as a boundary value problem, the load raised in steps.
    """
    def ends(a, b):
        return np.array([a[0], a[4], a[5], b[1], b[2], b[3]])

    s = np.linspace(0.0, 1.0, 201)
    y = np.zeros((6, s.size))
    y[4] = s
    for q in np.linspace(0.0, load, 13)[1:]:
        def slope(_, y, q=q):
            theta, kappa, n, v = y[:4]
            return np.vstack([kappa, -v, kappa * v, -kappa * n + q, np.cos(theta), np.sin(theta)])

        sol = solve_bvp(slope, ends, s, y, tol=1e-10, max_nodes=20000)
        assert sol.success
        s, y = sol.x, sol.y
    return float(-y[5, -1]), float(1.0 - y[4, -1])  # the load pushes towards -z in these axes


def test_follower_beam_reference_has_the_linear_limit():
    w, u = follower_elastica_tip(0.01)
    assert w == pytest.approx(0.01 / 8.0, rel=1e-4) and 0.0 < u < 1e-5  # q L^4 / (8 E I)


STRIP = (1.0, 0.05, 0.05)  # length, width, depth in m
STRIP_LINE_LOAD = 6.0 * E * (STRIP[1] * STRIP[2] ** 3 / 12.0) / STRIP[0] ** 3  # N/m


@cache
def _strip(stiffness: str):
    """The strip under the follower load with one load stiffness: (mesh, result)."""
    mesh = box_mesh(STRIP, (20, 1, 1))
    beam = Material(name="beam", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
    study = StudySpec(
        name="strip", type="nonlinear_static", materials=[assigned(beam)], supports=[Fixed(faces=faces(1))],
        loads=[PressureLoad(faces=faces(6), magnitude=0.5 * STRIP_LINE_LOAD / STRIP[1]),
               PressureLoad(faces=faces(5), magnitude=-0.5 * STRIP_LINE_LOAD / STRIP[1])],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=False, initial_increment=0.1, max_increment=0.25),
        solver=SolverOptions(extra={"nl_load_stiffness": stiffness}),
    )
    return mesh, run_nonlinear_study(mesh, study, {1: beam})


@pytest.mark.parametrize("stiffness", ["auto", "full", "symmetric", "none"])
def test_follower_pressure_on_a_bending_strip_matches_the_beam_solution(stiffness):
    """q L^3 / (E I) = 6, the load turning with the strip: w/L = 0.6420, u/L = 0.2837 (linear: 0.75, 0).

    Half of the load pushes on the top face and half pulls on the bottom face, so that the stretched and the
    shortened surface together carry the load of the axis. The load stiffness changes the path, not the answer.
    """
    mesh, result = _strip(stiffness)
    tip = result.steps[-1].node_fields["displacement"][mesh.face_nodes(2)].mean(axis=0)
    w_ref, u_ref = follower_elastica_tip(6.0)
    reaction = np.array(result.summary["reaction_force"])
    print(f"load stiffness {stiffness}: {result.summary['increments']} increments, {result.summary['iterations']} iterations, "
          f"w/L = {-tip[2]:.5f} (beam {w_ref:.5f}), u/L = {-tip[0]:.5f} (beam {u_ref:.5f})")
    assert abs(-tip[2] - w_ref) < ELASTICA_TOL * w_ref
    assert abs(-tip[0] - u_ref) < ELASTICA_TOL * u_ref
    # the load has turned with the strip: the supports carry a force along the strip as well, and less across it
    total = STRIP_LINE_LOAD * STRIP[0]
    assert abs(reaction[0]) > 0.3 * total and abs(reaction[2]) < 0.9 * total
    assert {c.name: c.status for c in result.checks}["equilibrium"] == "pass"
    assert result.provenance.options["load_stiffness"] == stiffness
    used = result.provenance.options["load_stiffness_used"]
    if stiffness == "auto":  # the loaded faces have free edges: measured, and all of the load stiffness is used
        assert used == ["full"] and result.summary["iterations"] == _strip("full")[1].summary["iterations"]
        assert any("not symmetric on this model" in note for note in result.provenance.notes)
    elif stiffness == "full":
        assert used == ["full"] and any("the owner set nl_load_stiffness = 'full'" in note for note in result.provenance.notes)
    else:
        assert used == [stiffness] and not any("unsymmetric" in note for note in result.provenance.notes)
        mesh, exact = _strip("full")
        exact_tip = exact.steps[-1].node_fields["displacement"][mesh.face_nodes(2)].mean(axis=0)
        assert np.abs(tip - exact_tip).max() < 1e-6 * np.abs(exact_tip).max()
        # only the full load stiffness is the exact tangent on a surface with a free edge
        assert result.summary["iterations"] > exact.summary["iterations"]


# --------------------------------------------------------------------------- thermal strain
@pytest.mark.parametrize("model", MODELS)
def test_free_thermal_expansion_is_stress_free(model):
    mesh = rotated_mesh(box_mesh((2.0, 1.0, 1.0), (2, 2, 1)), TURN)
    study = StudySpec(
        name="free", type="nonlinear_static", materials=[assigned(ELASTIC)],
        supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))],
        loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=400.0)],
        nonlinear=NonlinearOptions(large_deformation=model in ("svk", "neo_hookean", "hencky", "j2_log"), plasticity=False,
                                   initial_increment=0.5, max_increment=0.5),
        solver=SolverOptions(extra={"nl_model": model}),
    )
    result = run_nonlinear_study(mesh, study, {1: ELASTIC})
    assert result.summary["thermal_strain"] is True
    expansion = ALPHA * 400.0
    for step in result.steps:
        u = step.node_fields["displacement"]
        assert np.abs(u - step.value * expansion * mesh.nodes).max() < 1e-12
        assert np.abs(step.elem_fields["stress_ip"]).max() < FREE_EXPANSION_TOL * E * expansion
        assert np.abs(step.node_fields["reaction_force"]).max() < FREE_EXPANSION_TOL * E * expansion
    # nothing acts and nothing holds: the round-off of the reactions was judged against itself, and the check failed
    assert {check.name: check.status for check in result.checks}["equilibrium"] == "pass"
    # the reported strain is the total one
    total = result.steps[-1].elem_fields["strain_ip"][..., :3]
    exact = expansion if not study.nonlinear.large_deformation else expansion + 0.5 * expansion**2  # Green-Lagrange
    assert np.abs(total - exact).max() < 1e-12


def _held_bar_study(delta: float, material: Material, *, large: bool, model: str | None = None) -> StudySpec:
    """A bar held between two sliding planes at its ends (and on two sides), heated: it cannot grow along x."""
    return StudySpec(
        name="held", type="nonlinear_static", materials=[assigned(material)],
        supports=[Frictionless(faces=faces(k)) for k in (1, 2, 3, 5)],
        loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=delta)],
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=True, initial_increment=0.25, max_increment=0.25),
        solver=SolverOptions(extra={} if model is None else {"nl_model": model}),
    )


def test_restrained_thermal_expansion_yields_at_the_closed_form_temperature():
    """Small strain: sigma_x = -E alpha dT until yield at dT = sy / (E alpha), then -sy with plastic strain alpha dT - sy / E."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    delta = 2.0 * SY / (E * ALPHA)  # twice the temperature rise at first yield
    result = run_nonlinear_study(mesh, _held_bar_study(delta, EPP, large=False), {1: EPP})
    assert result.summary["model"] == "j2_small"
    for step in result.steps:
        thermal = step.value * ALPHA * delta
        sigma = -min(E * thermal, SY)
        plastic = max(thermal - SY / E, 0.0)
        stress = step.elem_fields["stress_ip"]
        assert np.abs(stress[..., 0] - sigma).max() < CLOSED_FORM_TOL * SY
        assert np.abs(stress[..., 1:]).max() < CLOSED_FORM_TOL * SY
        assert np.abs(step.elem_fields["plastic_strain_ip"] - plastic).max() < CLOSED_FORM_TOL
        lateral = thermal + NU * (-sigma) / E + 0.5 * plastic  # free sides: thermal, Poisson and plastic (volume kept)
        assert np.abs(step.node_fields["displacement"][mesh.face_nodes(4), 1] - lateral).max() < CLOSED_FORM_TOL
        # the two end planes push with equal and opposite forces: the area is 1 m^2
        ends = step.node_fields["reaction_force"][mesh.face_nodes(2), 0].sum()
        assert ends == pytest.approx(sigma, abs=CLOSED_FORM_TOL * SY)
    balance = {c.name: c for c in result.checks}["equilibrium"]
    assert balance.status == "pass"  # no applied resultant: judged against the size of the reactions
    assert result.summary["applied_force"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_restrained_thermal_expansion_at_finite_strain_matches_the_closed_form():
    """Hencky: the mechanical stretch along the bar is 1 / (1 + alpha dT), the sides are free.

    Log strain -ln(1 + alpha dT), uniaxial stress E times that (Kirchhoff, in the unheated volume), and the
    Cauchy stress divides by the mechanical volume ratio (1 + alpha dT)^(2 nu - 1).
    """
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    delta = 2000.0
    result = run_nonlinear_study(mesh, _held_bar_study(delta, ELASTIC, large=True, model="hencky"), {1: ELASTIC})
    theta = 1.0 + ALPHA * delta
    sigma = -E * np.log(theta) * theta ** (1.0 - 2.0 * NU)
    stress = result.steps[-1].elem_fields["stress_ip"]
    assert np.abs(stress[..., 0] - sigma).max() < CLOSED_FORM_TOL * abs(sigma)
    assert np.abs(stress[..., 1:]).max() < CLOSED_FORM_TOL * abs(sigma)
    lateral = theta * theta**NU - 1.0  # thermal stretch times the mechanical side stretch exp(-nu * log strain)
    assert np.abs(result.steps[-1].node_fields["displacement"][mesh.face_nodes(4), 1] - lateral).max() < CLOSED_FORM_TOL


@pytest.mark.parametrize("model", ["j2_small", "neo_hookean", "j2_log"])
def test_tangent_is_consistent_with_the_internal_force_under_thermal_strain(model):
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    rng = np.random.default_rng(3)
    u = 2e-3 * rng.standard_normal(mesh.n_dof)
    thermal = 1e-3 * (1.0 + rng.random(mesh.n_tets))
    k, _ = tangent_and_force(mesh, {1: EPP}, u, model=model, thermal_strain=thermal)
    direction = rng.standard_normal(mesh.n_dof)
    step = 1e-7
    plus = tangent_and_force(mesh, {1: EPP}, u + step * direction, model=model, thermal_strain=thermal)[1]
    minus = tangent_and_force(mesh, {1: EPP}, u - step * direction, model=model, thermal_strain=thermal)[1]
    numeric = (plus - minus) / (2.0 * step)
    assert np.abs(k @ direction - numeric).max() < 1e-6 * np.abs(numeric).max()
    # the thermal strain changes the force: the check above is not the isothermal one
    cold = tangent_and_force(mesh, {1: EPP}, u, model=model)[1]
    hot = tangent_and_force(mesh, {1: EPP}, u, model=model, thermal_strain=thermal)[1]
    assert np.abs(hot - cold).max() > 0.1 * np.abs(cold).max()


def test_thermal_strain_input_is_checked():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    with pytest.raises(InputError, match="one finite value per element"):
        solve_nonlinear(mesh, {1: ELASTIC}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=np.arange(6), model="svk",
                        thermal_strain=np.zeros(3))
