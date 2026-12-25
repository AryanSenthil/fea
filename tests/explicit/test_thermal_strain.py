"""Thermal strain in the explicit engine: given temperatures strain the bodies by their expansion.

The kernels against closed forms (a body free to grow has no stress, a held one has the stress of its law, a linear
temperature field bends a free body without stress); the time loop against the wave in a bar heated at once and against
the energy it must keep; events against the static Newton solver and Timoshenko's curvature (a bimetal strip) and
against the yield of a held bar; and how a study's temperature loads reach the engine.
"""

import dataclasses

import numpy as np
import pytest
from explicit_cases import material

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Amplitude,
    Fixed,
    Frictionless,
    LinearTemperature,
    MaterialAssignment,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    TemperatureFromResult,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ENERGY_KEYS,
    THERMAL_ENERGY_KEYS,
    ExplicitOptions,
    ThermalStrain,
    internal_forces,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit.study import ENERGY_UNITS
from fea.explicit.study_plan import plan_study, thermal_strains
from fea.fem.shape import tet10_shape, tet_rule
from fea.nonlinear.study import run_nonlinear_study

pytestmark = pytest.mark.gpu

X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[name] for name in ("x0", "x1", "y0", "y1", "z0", "z1"))
E, NU, RHO = 200e9, 0.3, 7800.0
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
KAPPA = LAM + 2 * MU / 3
STEEL = material(E=E, nu=NU, rho=RHO, thermal_expansion=1.2e-5)
#: The plastic model with a yield stress it never reaches here.
STRONG = material(name="strong", E=E, nu=NU, rho=RHO, yield_strength=1e12)
ELASTIC = ("linear", "neo_hookean", "svk")

#: A body grown by its expansion: nodal forces and stress over those of the same shape without heat (measured: 9e-16 in
#: float64, 1.9e-7 in float32).
FREE_TOL = {"float64": 1e-13, "float32": 2e-6}
#: A held body: stress against the closed form of its law (measured: 9e-13 in float64, 2.4e-7 in float32).
HELD_TOL = {"float64": 1e-11, "float32": 2e-6}
#: A bar heated at once: the leapfrog energy of the linear model (measured: 4e-16; central differences keep it to
#: round-off), that of the neo-Hookean one (measured: 1e-6), the mean of its length change over two periods against the
#: growth x L (measured: 0.007 % and 0.02 %) and the root mean square distance from the triangle wave over its height
#: (measured: 1.0 % on 50 elements: the corners of the wave are rounded by the mesh).
BAR_ENERGY_TOL = {"linear": 1e-12, "neo_hookean": 1e-5}
BAR_MEAN_TOL = 1e-3
BAR_WAVE_TOL = 0.02
#: Heat that comes slowly on a free body: its shape against the grown one, over the growth, and its stress over the
#: stress of the same heat in a held body (measured: 1.3e-7 and less).
GROWN_TOL = 1e-5
#: A bimetal strip: its tip against the static Newton solver, over the deflection (measured: 5.6e-7 with forces in single
#: precision), and against Timoshenko's arc (measured: 0.11 %).
STRIP_TOL = 1e-5
STRIP_BEAM_TOL = 5e-3
#: A held bar heated past yield: stress against the yield stress (measured: 0.17 % at the worst node), plastic strain against the
#: expansion less the yield strain (measured: 0.33 % in the mean, 1.3 % at the worst node; the closed forms are those
#: of small strain).
YIELD_STRESS_TOL = 3e-3
YIELD_STRAIN_TOL = 1e-2


def faces(*ids):
    return FacesById(ids=list(ids))


def event(kind="dynamic", *, duration=1.0e-4, mats=((1, STEEL),), large=True, plastic=False, extra=None, solver=None, **fields) -> StudySpec:
    """A resolved study with large deformation on."""
    timing = {key: fields.pop(key) for key in ("output_interval", "rayleigh_alpha") if key in fields}
    return StudySpec(
        name="heated", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=mat) for body, mat in mats],
        transient=TransientOptions(duration=duration, scheme="explicit", **timing),
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=plastic), solver=SolverOptions(extra=extra or {}, **(solver or {})), **fields)


def held_stress(model: str, x: float) -> float:
    """Normal stress of a body that cannot move and whose stress-free size has grown by the factor 1 + x."""
    if model == "linear":
        return -3.0 * KAPPA * x
    if model == "neo_hookean":  # tau = mu (b - I) + lambda ln J I at F = I / (1 + x), over J
        return (1 + x) ** 3 * (MU * ((1 + x) ** -2 - 1) - 3 * LAM * np.log1p(x))
    if model == "svk":  # S = (3 lambda + 2 mu) E I with E = ((1 + x)^-2 - 1) / 2; sigma = F S F^T / J
        return (1 + x) * (3 * LAM + 2 * MU) * 0.5 * ((1 + x) ** -2 - 1)
    jm = (1 + x) ** -3  # j2: the volume part kappa / 2 (J^2 - 1) of the Kirchhoff stress, over J
    return 0.5 * KAPPA * (jm * jm - 1) / jm


# ------------------------------------------------------------------------------------------ the kernels
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ELASTIC)
def test_a_body_free_to_grow_has_no_stress(model, dtype):
    """Every line of the body is longer by the factor 1 + x, which is what the heat asks for: nothing is strained."""
    mesh, x = box_mesh((0.1, 0.08, 0.06), (3, 2, 2)), 2e-3
    options = ExplicitOptions(material_model=model)
    grown = x * mesh.nodes
    force, stress = internal_forces(mesh, {1: STEEL}, grown, dtype=dtype, options=options, thermal=ThermalStrain(np.full(mesh.n_tets, x)))
    cold_force, cold_stress = internal_forces(mesh, {1: STEEL}, grown, dtype=dtype, options=options)
    assert np.abs(force).max() < FREE_TOL[dtype] * np.abs(cold_force).max(), np.abs(force).max() / np.abs(cold_force).max()
    assert np.abs(stress).max() < FREE_TOL[dtype] * np.abs(cold_stress).max(), np.abs(stress).max() / np.abs(cold_stress).max()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", [*ELASTIC, "j2"])
def test_a_held_body_has_the_stress_of_its_law(model, dtype):
    """Nothing moves, so the material is squeezed by the factor 1 / (1 + x) in every direction: a pressure, the same
    everywhere, that each law gives in closed form. Two histories add up to the expansion."""
    mesh, x = box_mesh((0.1, 0.08, 0.06), (3, 2, 2)), 2e-3
    heat = [ThermalStrain(np.full(mesh.n_tets, 0.75 * x)), ThermalStrain(np.full((mesh.n_tets, 4), 0.25 * x))]
    options = ExplicitOptions(material_model=model)
    if model == "j2":  # the plastic model needs a run: all of it held, and the state at the start
        result = run_explicit(mesh, {1: STRONG}, duration=1e-9, fixed_dofs=np.arange(3 * mesh.n_nodes), thermal=heat, dtype=dtype, options=options,
                              output_interval=1e-9)
        stress = result.steps[0].node_fields["stress"]
    else:
        stress = internal_forces(mesh, {1: STEEL}, np.zeros_like(mesh.nodes), dtype=dtype, options=options, thermal=heat)[1]
    expected = held_stress(model, x)
    assert np.abs(stress[:, :3] - expected).max() < HELD_TOL[dtype] * abs(expected), np.abs(stress[:, :3] - expected).max() / abs(expected)
    assert np.abs(stress[:, 3:]).max() < HELD_TOL[dtype] * abs(expected)


def test_a_linear_temperature_field_bends_a_free_body_without_stress():
    """A temperature that is linear in space asks for the strain alpha (T - T0) I, which a body can take without stress:
    the displacement alpha ((a + g . X) X - |X|^2 g / 2) has exactly that strain (and a rotation). It is quadratic, so the
    ten-node elements hold it, and the study's load reaches the engine as that expansion at every integration point."""
    mesh = box_mesh((0.1, 0.02, 0.01), (5, 1, 1))
    alpha, reference, at_origin, gradient = STEEL.thermal_expansion, 293.15, 320.0, np.array([150.0, -400.0, 2000.0])
    study = event(loads=[LinearTemperature(bodies=BodiesById(ids=[1]), temperature=at_origin, gradient=tuple(gradient))], reference_temperature=reference)
    assert supported(study, mesh=mesh, materials={1: STEEL}) == (True, "")
    plan = plan_study(study, mesh, {1: STEEL})
    (heat,) = thermal_strains(mesh, study, {1: STEEL}, plan)
    points = np.einsum("qa,eak->eqk", tet10_shape(tet_rule(4)[0]), mesh.nodes[mesh.tets])  # the integration points
    assert heat.amplitude is None and heat.expansion.shape == (mesh.n_tets, 4)
    assert np.allclose(heat.expansion, alpha * (at_origin - reference + points @ gradient), rtol=1e-12, atol=0.0)
    change = at_origin - reference + mesh.nodes @ gradient
    bent = alpha * (change[:, None] * mesh.nodes - 0.5 * (mesh.nodes**2).sum(axis=1)[:, None] * gradient)
    options = ExplicitOptions(material_model="linear")
    force, stress = internal_forces(mesh, {1: STEEL}, bent, options=options, thermal=heat)
    cold_force, cold_stress = internal_forces(mesh, {1: STEEL}, bent, options=options)
    assert np.abs(force).max() < FREE_TOL["float64"] * np.abs(cold_force).max()
    assert np.abs(stress).max() < FREE_TOL["float64"] * np.abs(cold_stress).max()


def test_a_record_that_is_no_thermal_strain_is_refused():
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    for thermal, words in (
        ([np.zeros(mesh.n_tets)], "thermal must be ThermalStrain records, got ndarray"),
        (ThermalStrain(np.zeros(mesh.n_tets + 1)), f"one finite value per element ({mesh.n_tets},) or per integration point ({mesh.n_tets}, 4)"),
        (ThermalStrain(np.full((mesh.n_tets, 4), np.nan)), "one finite value per element"),
        (ThermalStrain(np.full(mesh.n_tets, 0.6)), "a thermal expansion of 0.6 is no thermal strain"),
    ):
        with pytest.raises(InputError) as info:
            run_explicit(mesh, {1: STEEL}, duration=1e-6, output_interval=1e-6, thermal=thermal)
        assert words in info.value.message


# ------------------------------------------------------------------------------------------ the time loop
@pytest.mark.parametrize("model", ["linear", "neo_hookean"])
def test_a_bar_heated_at_once_rings_between_its_length_and_twice_its_growth(model):
    """A free bar whose temperature jumps at the start. Its ends move out at the speed c x until the wave from the other
    end arrives, so its length change is a triangle wave between 0 and 2 x L with the period 2 L / c, about the growth
    x L that heat gives a bar at rest. Poisson's ratio is zero and the sides are held, so the bar is the one-dimensional
    one of the closed form.

    The energy: the heat puts E x^2 / 2 per volume into each of the three directions at the start (nothing has moved
    yet), and from then on nothing is added, so the total stays where it was. With the linear model the leapfrog energy
    keeps it to round-off, as it does without heat.
    """
    length, side, n, x = 0.1, 0.004, 50, 1.2e-3
    mesh = box_mesh((length, side, side), (n, 1, 1))
    bar = material(E=E, nu=0.0, rho=RHO)
    period = 2.0 * length / np.sqrt(E / RHO)
    sides = np.concatenate([3 * np.arange(mesh.n_nodes) + 1, 3 * np.arange(mesh.n_nodes) + 2])
    result = run_explicit(mesh, {1: bar}, duration=2.0 * period, fixed_dofs=sides, thermal=ThermalStrain(np.full(mesh.n_tets, x)),
                          dtype="float64", options=ExplicitOptions(material_model=model), output_interval=period / 40)
    energy = result.energy
    assert set(energy) == set(ENERGY_KEYS + THERMAL_ENERGY_KEYS)
    stored = 1.5 * E * x * x * length * side * side
    assert energy["thermal"][0] == pytest.approx(energy["strain"][0], rel=1e-12) and energy["total"][0] == pytest.approx(0.0, abs=1e-12 * stored)
    assert energy["thermal"][0] == pytest.approx(stored, rel=1e-12 if model == "linear" else 3 * x)
    assert np.ptp(energy["thermal"]) < 1e-12 * stored  # nothing is added after the start
    assert max(energy["leapfrog_balance_error"]) < BAR_ENERGY_TOL[model], max(energy["leapfrog_balance_error"])
    times = np.array([step.value for step in result.steps])
    ends = [mesh.face_nodes(X1), mesh.face_nodes(X0)]
    change = np.array([step.node_fields["displacement"][ends[0], 0].mean() - step.node_fields["displacement"][ends[1], 0].mean() for step in result.steps])
    triangle = 2.0 * x * length * (1.0 - np.abs(2.0 * ((times / period) % 1.0) - 1.0))
    assert abs(change[:-1].mean() - x * length) < BAR_MEAN_TOL * x * length, abs(change[:-1].mean() - x * length) / (x * length)
    distance = np.sqrt(np.mean((change - triangle) ** 2)) / (2.0 * x * length)
    assert distance < BAR_WAVE_TOL, distance


def test_a_thermal_strain_of_nothing_changes_nothing():
    """With an expansion of zero the kernels take the same path as without heat, bit for bit, and the heat record stays at zero."""
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    mat = material(E=E, nu=NU, rho=RHO, yield_strength=250e6)
    setup = dict(duration=2e-5, fixed_dofs=np.flatnonzero(np.repeat(mesh.nodes[:, 0] < 1e-12, 3)), initial_velocity=np.tile([0.0, 0.0, 40.0], (mesh.n_nodes, 1)),
                 options=ExplicitOptions(material_model="j2"), output_interval=1e-5)
    cold = run_explicit(mesh, {1: mat}, **setup)
    warm = run_explicit(mesh, {1: mat}, **setup, thermal=ThermalStrain(np.zeros(mesh.n_tets), lambda t: 1.0 + t))
    assert cold.n_steps == warm.n_steps and cold.steps[-1].node_fields["plastic_strain"].max() > 0.0
    for a, b in zip(cold.steps, warm.steps, strict=True):
        for name in a.node_fields:
            assert np.array_equal(a.node_fields[name], b.node_fields[name]), name
    assert all(np.array_equal(cold.energy[key], warm.energy[key]) for key in cold.energy)
    assert not np.any(warm.energy["thermal"]) and "thermal" not in cold.energy


# ------------------------------------------------------------------------------------------ studies
def two_layers(length, width, thick, divisions):
    """A strip of two bodies that share their nodes: body 1 below mid-thickness, body 2 above."""
    box = box_mesh((length, width, thick), divisions)
    upper = box.nodes[box.tets[:, :4]].mean(axis=1)[:, 2] > 0.5 * thick
    return dataclasses.replace(box, tet_body=np.where(upper, 2, 1).astype(np.int32))


def test_a_study_gives_its_temperature_loads_to_the_engine_one_record_per_history():
    mesh = two_layers(0.1, 0.02, 0.01, (4, 1, 2))
    brass = material(name="brass", E=100e9, nu=0.3, rho=8500.0, thermal_expansion=1.9e-5)
    mats = {1: STEEL, 2: brass}
    loads = [TemperatureChange(bodies=BodiesById(ids=[1, 2]), delta=50.0, amplitude="warm"),
             TemperatureChange(bodies=BodiesById(ids=[2]), delta=-20.0),
             TemperatureChange(bodies=BodiesById(ids=[2]), delta=30.0, amplitude="warm")]
    warm = Amplitude(name="warm", points=[(0.0, 0.0), (1.0e-4, 2.0)])
    study = event(mats=tuple(mats.items()), loads=loads, amplitudes=[warm])
    assert supported(study, mesh=mesh, materials=mats) == (True, "")
    plan = plan_study(study, mesh, mats)
    assert plan.temperature_loads == (0, 1, 2) and not plan.problems
    with_history, constant = thermal_strains(mesh, study, mats, plan)
    lower = mesh.tet_body == 1
    assert np.array_equal(with_history.expansion[lower], np.full((lower.sum(), 4), 1.2e-5 * 50.0))
    assert np.array_equal(with_history.expansion[~lower], np.full(((~lower).sum(), 4), 1.9e-5 * 80.0))
    assert [with_history.amplitude(t) for t in (0.0, 0.5e-4, 1.0e-4, 1.0)] == [0.0, 1.0, 2.0, 2.0]
    assert constant.amplitude is None and not constant.expansion[lower].any()
    assert np.array_equal(constant.expansion[~lower], np.full(((~lower).sum(), 4), 1.9e-5 * -20.0))
    # a slow event brings a load with no history on linearly, like every other load
    slow = event("quasi_static", mats=tuple(mats.items()), loads=[loads[1]], duration=2e-3)
    (ramped,) = thermal_strains(mesh, slow, mats, plan_study(slow, mesh, mats))
    assert [ramped.amplitude(t) for t in (0.0, 0.5e-3, 2e-3)] == [0.0, 0.25, 1.0]
    # a load that changes nothing gives no record, and a study without one runs as before
    nothing = event(mats=tuple(mats.items()), loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=0.0)])
    assert thermal_strains(mesh, nothing, mats, plan_study(nothing, mesh, mats)) == []
    assert plan_study(event(mats=tuple(mats.items())), mesh, mats).temperature_loads == ()


def test_the_temperatures_of_a_stored_result_strain_like_the_same_field_given_as_a_load():
    """A load that names a stored result gets its nodal temperatures from the caller. Here they are those of a linear
    field, so the load must do what the linear temperature load of that field does."""
    mesh = box_mesh((0.1, 0.02, 0.01), (5, 1, 1))
    reference, at_origin, gradient = 293.15, 320.0, np.array([150.0, -400.0, 2000.0])
    nodal = at_origin + mesh.nodes @ gradient
    warm = Amplitude(name="warm", points=[(0.0, 0.0), (5.0e-5, 1.0)])
    common = dict(duration=1.0e-4, output_interval=1.0e-4, reference_temperature=reference, amplitudes=[warm])
    stored = event(loads=[TemperatureFromResult(result_id="heat", bodies=BodiesById(ids=[1]), amplitude="warm")], **common)
    linear = event(loads=[LinearTemperature(bodies=BodiesById(ids=[1]), temperature=at_origin, gradient=tuple(gradient), amplitude="warm")], **common)
    assert supported(stored, mesh=mesh, materials={1: STEEL}) == (True, "")
    plan = plan_study(stored, mesh, {1: STEEL})
    assert plan.temperature_loads == (0,) and not plan.problems
    (from_result,) = thermal_strains(mesh, stored, {1: STEEL}, plan, {"heat": nodal})
    (from_load,) = thermal_strains(mesh, linear, {1: STEEL}, plan_study(linear, mesh, {1: STEEL}))
    assert np.allclose(from_result.expansion, from_load.expansion, rtol=1e-12, atol=0.0)
    assert [from_result.amplitude(t) for t in (0.0, 2.5e-5, 1.0e-4)] == [0.0, 0.5, 1.0]
    ran = run_explicit_study(mesh, stored, {1: STEEL}, temperatures={"heat": nodal})
    same = run_explicit_study(mesh, linear, {1: STEEL})
    moved, expected = ran.steps[-1].node_fields["displacement"], same.steps[-1].node_fields["displacement"]
    assert ran.summary["thermal_strain"] is True and np.abs(expected).max() > 0.0
    assert np.abs(moved - expected).max() < 1e-6 * np.abs(expected).max(), np.abs(moved - expected).max() / np.abs(expected).max()
    # without the temperatures the run says which load wants them, by its place in the study
    pushed = event(loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=5.0), *stored.loads], **common)
    for given in (None, {}, {"other": nodal}):
        with pytest.raises(InputError) as info:
            run_explicit_study(mesh, pushed, {1: STEEL}, temperatures=given)
        assert info.value.code == "temperature_missing" and "load 1 takes its temperatures from result 'heat', which was not given" in info.value.message
    # and temperatures of the wrong size are refused by the shared load function
    with pytest.raises(InputError) as info:
        run_explicit_study(mesh, stored, {1: STEEL}, temperatures={"heat": nodal[:-1]})
    assert info.value.code == "bad_field" and "the temperature of result 'heat'" in info.value.message


def test_a_heated_body_needs_an_expansion_coefficient():
    mesh = two_layers(0.1, 0.02, 0.01, (4, 1, 2))
    bare = material(name="bare", E=100e9, nu=0.3, rho=8500.0)
    mats = {1: STEEL, 2: bare}
    study = event(mats=tuple(mats.items()), loads=[TemperatureChange(bodies=BodiesById(ids=[1, 2]), delta=50.0)])
    assert supported(study) == (True, "")  # the study alone cannot tell
    ok, reason = supported(study, mesh=mesh, materials=mats)
    assert not ok and "material 'bare' of body 2 has no thermal expansion coefficient" in reason
    assert [p.code for p in plan_study(study, mesh, mats).problems] == ["missing_thermal_expansion"]
    with pytest.raises(InputError) as info:
        run_explicit_study(mesh, study, mats)
    assert info.value.code == "missing_thermal_expansion" and "remove the temperature change from this body" in info.value.hint
    # heat on the body that has one is fine
    only = event(mats=tuple(mats.items()), loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=50.0)])
    assert supported(only, mesh=mesh, materials=mats) == (True, "")


def test_heat_that_comes_slowly_leaves_a_free_body_grown_and_at_rest():
    """A block that nothing holds, warmed over many of its periods and damped: it ends larger by the factor 1 + x about
    its centre, with no stress, and the result says what it assumed about the temperatures."""
    mesh, delta = box_mesh((0.02, 0.016, 0.012), (3, 2, 2)), 150.0
    x = STEEL.thermal_expansion * delta
    period = 2.0 * 0.02 / np.sqrt(E / RHO)
    study = event(duration=80 * period, rayleigh_alpha=2.0 * 2.0 * np.pi / period, output_interval=80 * period,
                  loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=delta, amplitude="warm")],
                  amplitudes=[Amplitude(name="warm", points=[(0.0, 0.0), (50 * period, 1.0), (1.0, 1.0)])])
    result = run_explicit_study(mesh, study, {1: STEEL})
    last = result.steps[-1].node_fields
    centre = mesh.nodes.mean(axis=0)
    grown = x * (mesh.nodes - centre)
    moved = last["displacement"] - last["displacement"].mean(axis=0)
    assert np.abs(moved - grown).max() < GROWN_TOL * np.abs(grown).max(), np.abs(moved - grown).max() / np.abs(grown).max()
    assert np.abs(last["stress"]).max() < GROWN_TOL * 3.0 * KAPPA * x, np.abs(last["stress"]).max() / (3.0 * KAPPA * x)
    history = result.summary["energy_history"]
    assert result.summary["thermal_strain"] is True and "thermal" in history and result.summary["energy_units"]["thermal"] == ENERGY_UNITS["thermal"] == "J"
    # the heat worked only against the damping of the motion that the growth takes: a small part of what it would store
    # in the same block held (9 kappa x^2 / 2 per volume)
    assert history["thermal"][-1] == pytest.approx(history["damping"][-1] + history["viscous"][-1] + history["internal"][-1], rel=1e-3)
    assert 0.0 < history["thermal"][-1] < 1e-2 * 4.5 * KAPPA * x * x * 0.02 * 0.016 * 0.012
    (said,) = [a.text for a in result.assumptions if "temperatures are given by the loads" in a.text]
    assert "no heat flows during the event" in said and "A temperature with no history" not in said
    # a temperature with no history is there at once, and the result says what that does
    sudden = run_explicit_study(mesh, event(duration=period, loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=delta)]), {1: STEEL})
    (said,) = [a.text for a in sudden.assumptions if "temperatures are given by the loads" in a.text]
    assert "A temperature with no history is there in full from the first instant" in said
    # and a run without heat says nothing of it
    cold = run_explicit_study(mesh, event(duration=period), {1: STEEL})
    assert cold.summary["thermal_strain"] is False and "thermal" not in cold.summary["energy_history"]
    assert not [a for a in cold.assumptions if "temperatures are given by the loads" in a.text]


def test_a_bimetal_strip_bends_to_where_the_static_solver_puts_it():
    """Two layers of equal thickness and stiffness, the upper one with three times the expansion, clamped at one end and
    warmed by 100 K: the strip curls away from the layer that grows more. The event brings the heat on, holds it and
    damps the motion; what it settles on is the answer of the Newton solver (``fea.nonlinear``, with the same thermal
    strain) on the same mesh, and both are Timoshenko's arc of curvature 3 (alpha_2 - alpha_1) dT / (2 h) within the
    error of the mesh and of the clamp. Measured: the tip is 5.6e-7 of its deflection from the static solver's and 0.11 %
    from the arc. Poisson's ratio is zero so that the solid bends as the beam does.
    """
    length, width, thick, delta = 0.05, 0.005, 0.004, 100.0
    mesh = two_layers(length, width, thick, (12, 1, 2))
    low = material(name="low", E=1.0e7, nu=0.0, rho=1000.0, thermal_expansion=1.0e-4)
    high = material(name="high", E=1.0e7, nu=0.0, rho=1000.0, thermal_expansion=3.0e-4)
    mats = {1: low, 2: high}
    held = [Fixed(faces=faces(X0))]
    heat = dict(bodies=BodiesById(ids=[1, 2]), delta=delta)
    omega = 1.875**2 * np.sqrt(1.0e7 * thick**2 / (12.0 * 1000.0 * length**4))  # the first bending mode
    moving = event(duration=0.12, mats=tuple(mats.items()), rayleigh_alpha=2.0 * omega, output_interval=0.12, supports=held,
                   loads=[TemperatureChange(**heat, amplitude="warm")], amplitudes=[Amplitude(name="warm", points=[(0.0, 0.0), (0.02, 1.0), (1.0, 1.0)])])
    at_rest = run_explicit_study(mesh, moving, mats)
    history = at_rest.summary["energy_history"]
    assert history["kinetic"][-1] < 1e-8 * max(history["internal"])
    # what the heat put in is stored or was damped away
    assert history["thermal"][-1] == pytest.approx(history["internal"][-1] + history["damping"][-1] + history["viscous"][-1], rel=1e-3)
    static = StudySpec(name="bimetal", type="nonlinear_static", materials=moving.materials, supports=held, loads=[TemperatureChange(**heat)],
                       nonlinear=NonlinearOptions(large_deformation=True), solver=SolverOptions(device="cpu", extra={"nl_model": "neo_hookean"}))
    newton = run_nonlinear_study(mesh, static, mats).steps[-1].node_fields
    here = at_rest.steps[-1].node_fields
    tip = mesh.face_nodes(X1)
    curvature = 3.0 * (3.0e-4 - 1.0e-4) * delta / (2.0 * thick)
    arc = -(1.0 - np.cos(curvature * length)) / curvature  # of the tip, towards the layer that grows less
    deflection = abs(newton["displacement"][tip, 2].mean())
    assert np.abs(here["displacement"] - newton["displacement"]).max() < STRIP_TOL * deflection, np.abs(here["displacement"] - newton["displacement"]).max() / deflection
    assert abs(newton["displacement"][tip, 2].mean() - arc) < STRIP_BEAM_TOL * abs(arc), abs(newton["displacement"][tip, 2].mean() - arc) / abs(arc)
    # the stress too, away from the plane the layers share (there the two solvers average over different elements)
    inside = np.abs(mesh.nodes[:, 2] - 0.5 * thick) > 1e-9
    assert np.abs(here["stress"] - newton["stress"])[inside].max() < 1e-3 * np.abs(newton["stress"]).max()


@pytest.mark.parametrize("delta", [60.0, 250.0])
def test_a_held_bar_heated_past_yield_keeps_the_yield_stress_and_flows_by_the_rest(delta):
    """A bar that cannot grow along its length and is free at its sides is squeezed by E alpha dT, until that reaches the
    yield stress (at 104 K here). Past it the stress stays at the yield stress and the rest of the expansion,
    alpha dT - sigma_y / E, is plastic strain. Below it there is none."""
    length, side, strength = 0.04, 0.004, 250e6
    mesh = box_mesh((length, side, side), (8, 1, 1))
    mild = material(name="mild steel", E=E, nu=NU, rho=RHO, yield_strength=strength, thermal_expansion=1.2e-5)
    period = 2.0 * length / np.sqrt(E / RHO)
    study = event(duration=60 * period, mats=((1, mild),), plastic=True, rayleigh_alpha=2.0 * 2.0 * np.pi / period, output_interval=60 * period,
                  supports=[Frictionless(faces=faces(face)) for face in (X0, X1, Y0, Z0)],
                  loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=delta, amplitude="warm")],
                  amplitudes=[Amplitude(name="warm", points=[(0.0, 0.0), (40 * period, 1.0), (1.0, 1.0)])])
    result = run_explicit_study(mesh, study, {1: mild})
    last = result.steps[-1].node_fields
    x = 1.2e-5 * delta
    stress, flowed = -min(E * x, strength), max(x - strength / E, 0.0)
    assert np.abs(last["stress"][:, 0] - stress).max() < YIELD_STRESS_TOL * abs(stress), np.abs(last["stress"][:, 0] - stress).max() / abs(stress)
    assert np.abs(last["stress"][:, 1:]).max() < YIELD_STRESS_TOL * abs(stress)
    if flowed:
        assert last["plastic_strain"].mean() == pytest.approx(flowed, rel=YIELD_STRAIN_TOL)
        assert np.abs(last["plastic_strain"] - flowed).max() < 3.0 * YIELD_STRAIN_TOL * flowed  # node by node: extrapolated from the points
        history = result.summary["energy_history"]
        assert history["plastic"][-1] == pytest.approx(strength * flowed * length * side * side, rel=YIELD_STRAIN_TOL)
    else:
        assert not last["plastic_strain"].any()
