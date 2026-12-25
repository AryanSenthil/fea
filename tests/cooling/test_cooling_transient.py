"""Electronics cooling studies in time: small bodies against closed forms and a tight ODE solve, the steady study as the
end of a long run, energy balances, the order in the time step, and the refusals.

The figures in the comments and docstrings were measured on these meshes with these options.
"""

import json
import threading

import numpy as np
import pytest
from cooling_models import box_model
from cooling_parts import plate_fin_part
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from fea.cooling import (
    CoolingConditions,
    Environment,
    StudyThermalSolve,
    StudyThermalStep,
    film_reevaluator,
    march_film,
)
from fea.cooling.study import run_cooling_study, supported
from fea.core.errors import ConvergenceError, FeaError, InputError, JobCancelled, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Amplitude,
    Contact,
    Convection,
    CoolingEnvironment,
    FixedTemperature,
    InternalHeat,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh

thermal = pytest.importorskip("fea.fem.thermal")
pytest.importorskip("fea.studies.inhouse")
lumped_cooling = pytest.importorskip("fea.verify.analytic").lumped_cooling

TA = 293.15
SIGMA = 5.670374419e-8
ALUMINIUM = get_material("aluminum_6061_t6")
HEAT_CAPACITY = ALUMINIUM.density * ALUMINIUM.specific_heat  # J/(m^3 K)


def volumes(mesh) -> np.ndarray:
    x = mesh.nodes[mesh.tets[:, :4]]
    return np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0


def volume_mean(mesh, field) -> float:
    """Volume mean of a nodal field on straight 10-node tetrahedra, without the heat capacity matrix of the code: the
    integral of a corner's shape function is -1/20 of the element and that of a mid-edge node 1/5."""
    volume = volumes(mesh)
    return float(volume @ (field[mesh.tets] @ np.array([-0.05] * 4 + [0.2] * 6)) / volume.sum())


def order(values) -> list[float]:
    """Observed order between neighbours of a list whose time step halves from one entry to the next."""
    return [float(np.log2(abs(a / b))) for a, b in zip(values, values[1:], strict=False)]


# ------------------------------------------------------------------ the march with given films: a small cube
SIDE = 0.02
CUBE_AREA, CUBE_VOLUME = 6 * SIDE**2, SIDE**3
START = 80.0  # K above the air
#: 1/s per W/(m^2 K): the rate of the lumped cube is this times its film coefficient.
RATE = CUBE_AREA / (HEAT_CAPACITY * CUBE_VOLUME)


def given_films(C, exponent):
    """Films with h = C dT^exponent on the six faces of the cube, each at its own mean temperature."""
    def conditions(temperatures):
        return CoolingConditions([Convection(faces=FacesById(ids=[i]), coefficient=C * max(abs(T - TA), 1e-9) ** exponent, ambient_temperature=TA)
                                  for i, T in temperatures.items()], [], {}, dict(temperatures))
    return conditions


def cube():
    mesh = box_mesh((SIDE,) * 3, (2, 2, 2))
    study = StudySpec(name="cube", type="thermal", materials=[MaterialAssignment(material="aluminum_6061_t6")], thermal=[])
    return mesh, StudyThermalSolve(mesh, study, {1: ALUMINIUM}, range(1, 7)), thermal.assemble_capacity(mesh, {1: ALUMINIUM})


def cube_march(films, duration, steps, **options):
    """The cube from START above the air: the march, its mean temperature after every step [K] and the heat that left [J]."""
    mesh, solve, capacity = cube()
    step = StudyThermalStep(solve, capacity, TA + START)
    means, left = [], []

    def after(k, settled):
        means.append(volume_mean(mesh, step.temperature))
        left.append(step.dt * sum(convection for convection, _ in step.heat_leaving().values()))

    options = {"tolerance": 1e-9, "relaxation": 1.0, **options}  # a film that is given needs no relaxation: it is confirmed by the second solve
    return march_film(step, films, duration=duration, dt=duration / steps, on_step=after, **options), np.array(means), sum(left)


def lumped_cube(C, exponent, t):
    """The cube at one temperature with h = C dT^n, K above the air: dT' = -lam dT^(1+n), so
    dT = dT0 (1 + n lam dT0^n t)^(-1/n), and dT0 exp(-lam t) for a constant film."""
    lam = C * RATE
    return START * np.exp(-lam * t) if exponent == 0 else START * (1.0 + exponent * lam * START**exponent * t) ** (-1.0 / exponent)


def slowest_mode(h) -> tuple[float, float]:
    """The cube with one constant film on all faces, exactly: the product of three plane walls (Incropera sec. 5.5 and 5.8).
    Returns the share of the start that the slowest mode carries in the mean temperature, and its rate [1/s]; the next
    mode dies ten thousand times faster. z tan z = Bi gives the mode, with Bi on the half side."""
    half, diffusivity = SIDE / 2.0, ALUMINIUM.conductivity / HEAT_CAPACITY
    z = brentq(lambda x: x * np.tan(x) - h * half / ALUMINIUM.conductivity, 1e-12, 1.5, xtol=1e-15)
    wall = 4.0 * np.sin(z) / (2.0 * z + np.sin(2.0 * z)) * np.sin(z) / z
    return wall**3, 3.0 * z**2 * diffusivity / half**2


def test_a_small_cube_with_a_constant_film_cools_as_the_closed_forms_say():
    """Lumped (Incropera eq. 5.6): T = Ta + dT0 exp(-t / tau), tau = rho c V / (h A); the Biot number is 4e-4.
    Exact: the product solution of three walls, whose slowest mode is 0.04 % slower than the lumped body."""
    h, steps = 20.0, 50
    lumped = lumped_cooling(CUBE_VOLUME, CUBE_AREA, ALUMINIUM.density, ALUMINIUM.specific_heat, h, TA + START, TA, conductivity=ALUMINIUM.conductivity)
    tau = lumped["time_constant"]
    assert lumped["biot"] < 1e-3
    marched, means, left = cube_march(given_films(h, 0.0), 2 * tau, steps)
    count, dt = np.arange(1, steps + 1), 2 * tau / steps
    # every step is backward Euler of the exact slowest mode: dT_k = share dT0 / (1 + rate dt)^k. Measured 5.7e-8 K
    share, rate = slowest_mode(h)
    assert np.abs(means - TA - START * share / (1.0 + rate * dt) ** count).max() < 1e-6
    assert rate * tau == pytest.approx(0.99960, abs=1e-5)
    # against the lumped exponential the error is that of the time step: measured 0.591 K at t = tau and 0.439 K at the end,
    # of which the Biot number gives 0.009 K
    error = means - lumped["temperature"](dt * count)
    assert 0.55 < error.max() < 0.62 and error.min() > 0.0 and error[-1] == pytest.approx(0.439, abs=0.005)
    assert left == pytest.approx(HEAT_CAPACITY * CUBE_VOLUME * (TA + START - means[-1]), rel=1e-9)  # measured 4e-12: what left is what the cube lost
    assert left == pytest.approx(lumped["heat_released"](2 * tau), rel=0.01)  # measured 0.63 % low: the same time step error
    assert marched.n_steps == steps and marched.solves == [2] * steps and marched.dt == pytest.approx(dt)
    assert marched.check.status == "pass" and marched.check.details == {"time_steps": steps, "thermal_solves": 2 * steps, "most_in_a_step": 2}


@pytest.mark.parametrize("C, exponent, offset", [(20.0, 0.0, 0.0090), (3.78, 0.25, 0.0052), (1.3, 1 / 3, 0.0028)])
def test_the_error_of_the_march_is_first_order_in_the_time_step(C, exponent, offset):
    """A step-size study against the closed form of the lumped cube with h = C dT^n, over two time constants of the start.

    Measured, mean temperature at the end with 25, 50, 100 and 200 steps:
                error against the closed form, K     order between successive runs   the last two runs taken together
      n = 0     0.8632  0.4388  0.2245  0.1167       0.985  0.993                    0.0090 K from the closed form
      n = 1/4   0.8456  0.4286  0.2175  0.1114       0.983  0.991                    0.0052 K
      n = 1/3   0.8358  0.4225  0.2133  0.1081       0.982  0.991                    0.0028 K
    The order is taken between successive runs, (T25 - T50) / (T50 - T100), so that it does not hang on the reference. What is
    left when two runs are taken together (twice the finer less the coarser) is the Biot number: the cube is not quite at one
    temperature (Bi / 3 on the half side is 4e-4 of the rate for a constant film). With the exact solution of the cube in
    its place, for the constant film, 0.0004 K are left.
    """
    duration = 2.0 / (C * RATE * START**exponent)
    exact = lumped_cube(C, exponent, duration)
    ends = [cube_march(given_films(C, exponent), duration, steps)[1][-1] - TA for steps in (25, 50, 100, 200)]
    assert all(0.97 < p < 1.0 for p in order(np.diff(ends)))
    assert 0.82 < ends[0] - exact < 0.88 and 0.10 < ends[3] - exact < 0.12
    together = 2.0 * ends[3] - ends[2]
    assert together - exact == pytest.approx(offset, abs=5e-4)
    if exponent == 0:
        share, rate = slowest_mode(C)
        assert together == pytest.approx(START * share * np.exp(-rate * duration), abs=1e-3)  # measured 3.6e-4 K: the term of second order


def test_the_films_of_a_time_step_are_those_of_its_end():
    """One long step with h = C dT^(1/4). Backward Euler with the film of the end of the step is the root of
    x + dt lam x^(5/4) = dT0; with the film left at the start of the step it would be dT0 / (1 + dt lam dT0^(1/4))."""
    C, n = 3.78, 0.25
    lam = C * RATE
    dt = 1.0 / (lam * START**n)
    marched, means, _ = cube_march(given_films(C, n), dt, 1)
    implicit = brentq(lambda x: x + dt * lam * x ** (1 + n) - START, 0.0, START, xtol=1e-13)
    lagged = START / (1.0 + dt * lam * START**n)
    assert means[0] - TA == pytest.approx(implicit, abs=0.01)  # measured 0.0043 K above it (Bi): 43.092 K against 43.088 K
    assert implicit - lagged > 3.0  # a film left at the start would give 40 K
    assert marched.solves[0] > 2 and marched.changes[0] <= 1e-9  # 13 solves


def test_a_time_step_whose_films_do_not_settle_is_named():
    with pytest.raises(ConvergenceError) as err:
        cube_march(given_films(3.78, 0.25), 400.0, 4, tolerance=1e-12, max_iterations=2)
    assert "in time step 1 of 4 (t = 100 s)" in err.value.message and "shorten the time step" in err.value.hint
    assert err.value.details["step"] == 1 and err.value.details["time"] == 100.0 and len(err.value.details["history"]) == 2


def test_a_history_beside_the_march_leaves_the_march_as_it_is():
    """``beside`` takes the open step from other temperatures with other films, as the film band needs it."""
    mesh, solve, capacity = cube()
    step, films = StudyThermalStep(solve, capacity, TA + START), given_films(20.0, 0.0)
    step.open(30.0)
    step(films(step.face_temperatures()).conditions)
    reached, leaving, system = step.temperature.copy(), step.heat_leaving(), step.system
    other = step.beside(given_films(10.0, 0.0)(step.face_temperatures()).conditions, np.full(mesh.n_nodes, TA + 40.0))
    assert np.array_equal(step.temperature, reached) and step.heat_leaving() == leaving and step.system is system and solve.system is system
    # the other history is backward Euler of the lumped cube with its own film and start. Measured 2.8e-4 K off (Bi)
    assert volume_mean(mesh, other) - TA == pytest.approx(40.0 / (1.0 + 30.0 * 10.0 * RATE), abs=1e-3)


def test_bad_inputs_of_a_step_in_time():
    mesh, solve, capacity = cube()
    for bad, start, code in ((capacity[:5, :5], TA, "bad_shape"), (capacity, 0.0, "bad_value")):
        with pytest.raises(InputError) as err:
            StudyThermalStep(solve, bad, start)
        assert err.value.code == code
    step = StudyThermalStep(solve, capacity, TA + START)
    assert step.time == 0.0 and step.histories() == [] and all(T == pytest.approx(TA + START) for T in step.face_temperatures().values())
    with pytest.raises(InputError) as err:
        step(given_films(20.0, 0.0)(step.face_temperatures()).conditions)
    assert err.value.code == "missing_value" and "open a time step" in err.value.message
    with pytest.raises(InputError):
        step.open(0.0)


# ------------------------------------------------------------------ the study: a thin plate that stands in the air
PLATE = (0.10, 0.004, 0.12)  # m: wide, thin, tall. Faces 3 and 4 are its two large sides.
PLATE_HEAT_CAPACITY = HEAT_CAPACITY * float(np.prod(PLATE))  # 116.1 J/K
SIDES = (3, 4)
#: Films settled far below the time step error, and without relaxation, which suits a short time step (four solves in each).
TIGHT = {"film_tolerance": 1e-7, "film_relaxation": 1.0, "film_band": False}
RADIATING = {"emissivity": 0.85}


def plate():
    return box_mesh(PLATE, (4, 1, 4)), box_model(*PLATE)


def plate_study(duration, steps, *, power=0.0, start=TA, extra=None, air=None, **more) -> StudySpec:
    """The plate from ``start`` [K] with ``power`` [W] generated in it, cooled on its two large sides, in ``steps`` equal steps."""
    more = {"thermal": [InternalHeat(bodies=BodiesById(ids=[1]), power=power)] if power else [],
            "transient": TransientOptions(duration=duration, initial_increment=duration / steps),
            "solver": SolverOptions(device="cpu", extra=TIGHT if extra is None else extra), **more}
    return StudySpec(name="plate", type="electronics_cooling", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
                     environment=CoolingEnvironment(faces=FacesById(ids=list(SIDES)), **(air or {})),
                     thermal_options=ThermalOptions(transient=True, initial_temperature=start), **more)


def lumped_plate(study: StudySpec):
    """The plate as one temperature, integrated by SciPy to 1e-10: C T' = P - what its two sides give off, with the films
    of the same correlation function at that temperature. Returns T(t) over the study's duration."""
    model = box_model(*PLATE)
    films = film_reevaluator(model, SIDES, Environment.from_contract(study.environment))
    area = {f.id: f.area for f in model.faces}
    power = sum(c.power for c in study.thermal)

    def rate(t, y):
        out = 0.0
        for c in films(dict.fromkeys(SIDES, float(y[0]))).conditions:
            if c.kind == "convection":
                out += c.coefficient * area[c.faces.ids[0]] * (y[0] - c.ambient_temperature)
            else:
                out += c.effective_emissivity * SIGMA * area[c.faces.ids[0]] * (y[0] ** 4 - c.ambient_temperature**4)
        return [(power - out) / PLATE_HEAT_CAPACITY]

    solved = solve_ivp(rate, (0.0, study.transient.duration), [study.thermal_options.initial_temperature], method="LSODA",
                       rtol=1e-10, atol=1e-10, dense_output=True)
    return lambda t: solved.sol(t)[0]


def mean_history(result, mesh):
    """Times [s] and volume mean temperatures [K] of the stored steps."""
    return np.array([s.value for s in result.steps]), np.array([volume_mean(mesh, s.node_fields["temperature"]) for s in result.steps])


LUMPED_CASES = {
    "cool-down in still air": ({"start": TA + 60.0}, 1200.0),
    "cool-down in an air stream": ({"start": TA + 60.0, "air": {"velocity": (0.0, 0.0, 2.0)}}, 400.0),
    "power-on in still air with radiation": ({"power": 12.0, "air": RADIATING}, 1200.0),
}


@pytest.mark.parametrize("case", LUMPED_CASES)
def test_a_thin_plate_follows_the_lumped_equation_with_the_same_correlations(case):
    """A step-size study of the whole study against SciPy's solve of the lumped equation (Biot number below 1e-3).

    Measured, mean temperature with 20, 40 and 80 steps:
                                                          error at the end, K         order         largest error of the history, K
      cool-down from 80 degC in still air, 1200 s          +0.7380  +0.3733  +0.1879   0.983  0.990  0.864  0.441  0.223
        (Churchill-Chu, h from 6.6 down to 4.6 W/(m^2 K))
      cool-down from 80 degC in air at 2 m/s, 400 s        +0.6940  +0.3515  +0.1774   0.981  0.987  0.726  0.369  0.186
        (h 16.3 down to 16.1)
      power-on of 12 W in still air with radiation, 1200 s -0.3927  -0.1928  -0.0948   1.027  1.024  1.084  0.555  0.281
        (h from 1.3 up to 5.9)
    The largest error of the history falls with order 0.972 0.984, 0.978 0.984 and 0.965 0.983. The last two runs taken
    together (twice the finer less the coarser) are 0.0026, 0.0033 and 0.0032 K from SciPy at the end: the term of second
    order. The plate is even to 0.003 K.
    """
    more, duration = LUMPED_CASES[case]
    mesh, model = plate()
    exact = lumped_plate(plate_study(duration, 1, **more))
    ends, largest = [], []
    for steps in (20, 40, 80):
        r = run_cooling_study(mesh, plate_study(duration, steps, **more), {1: ALUMINIUM}, model)
        times, means = mean_history(r, mesh)
        assert len(r.steps) == steps + 1 and times[-1] == pytest.approx(duration, rel=1e-12)
        assert np.ptp(r.steps[-1].node_fields["temperature"]) < 0.01
        ends.append(means[-1])
        largest.append(np.abs(means - exact(times)).max())
    at_end = [end - exact(duration) for end in ends]
    assert all(0.97 < p < 1.04 for p in order(at_end))
    assert 0.38 < abs(at_end[0]) < 0.75 and 0.09 < abs(at_end[2]) < 0.19
    assert abs(2.0 * ends[2] - ends[1] - exact(duration)) < 5e-3
    assert all(0.95 < p < 1.04 for p in order(largest))  # the whole history closes in at first order, not the end alone


# ------------------------------------------------------------------ energy
def carried_off(result) -> dict[str, float]:
    """Energy [J] the films carried off over the run, from the film records of the stored steps alone: h A (T - Ta) and
    eps sigma A (T^4 - Ta^4) of every face at the end of every time step, times the step."""
    out = {"convection": 0.0, "radiation": 0.0}
    for step in result.steps[1:]:
        for row in step.meta["films"]:
            T = row["surface_temperature"]
            out["convection"] += step.meta["time_step"] * row["film_coefficient"] * row["area"] * (T - TA)
            out["radiation"] += step.meta["time_step"] * (row["applied_emissivity"] or 0.0) * SIGMA * row["area"] * (T**4 - TA**4)
    return out


def test_power_on_puts_in_what_is_stored_and_what_the_films_carried_off():
    """12 W switched on in the plate at air temperature, 1200 s in 40 steps: heat put in = heat stored + heat that left.

    Each side of the balance is taken without the code's own book-keeping: the heat put in is P t, the heat stored is
    rho c V times the rise of the mean temperature (integrated here), and the heat that left is summed from the film
    records. Measured: 14400 J = 4672.40 J stored + 4806.08 J by convection + 4921.52 J by radiation, to 1.7e-11 of the
    heat put in; each of the three agrees with the summary to 4e-15.
    """
    P, duration, steps = 12.0, 1200.0, 40
    mesh, model = plate()
    study = plate_study(duration, steps, power=P, air=RADIATING)
    r = run_cooling_study(mesh, study, {1: ALUMINIUM}, model)
    s = r.summary
    stored = PLATE_HEAT_CAPACITY * (volume_mean(mesh, r.steps[-1].node_fields["temperature"]) - TA)
    carried = carried_off(r)
    assert P * duration == pytest.approx(stored + carried["convection"] + carried["radiation"], rel=1e-9)
    assert s["energy_in"] == pytest.approx(P * duration, rel=1e-12) and s["energy_stored"] == pytest.approx(stored, rel=1e-12)
    assert s["energy_by_convection"] == pytest.approx(carried["convection"], rel=1e-12) and carried["convection"] == pytest.approx(4806.08, abs=0.01)
    assert s["energy_by_radiation"] == pytest.approx(carried["radiation"], rel=1e-12) and carried["radiation"] == pytest.approx(4921.52, abs=0.01)
    assert s["energy_out"] == pytest.approx(s["energy_by_convection"] + s["energy_by_radiation"], rel=1e-12)
    assert s["energy_imbalance_relative"] < 1e-9  # measured 1.7e-11
    # against the lumped equation the stored heat carries the time step error: measured 0.48 % low
    assert stored == pytest.approx(PLATE_HEAT_CAPACITY * (lumped_plate(study)(duration) - TA), rel=0.01)
    balance = next(c for c in r.checks if c.name == "thermal_balance")
    assert balance.status == "pass" and balance.value < 1e-9 and balance.details["time_steps"] == steps  # the worst step: 2.5e-11
    assert "Heat stored in the part is counted" in balance.message
    for step in r.steps[1:]:  # every time step closes, and the books of every stored time add up
        heat, energy = step.meta["heat_balance"], step.meta["energy"]
        assert heat["relative"] < 1e-9 and heat["heat_in"] == pytest.approx(heat["heat_out"] + heat["stored"], rel=1e-9)
        assert energy["in"] == pytest.approx(P * step.value, rel=1e-12) and energy["in"] == pytest.approx(energy["out"] + energy["stored"], rel=1e-9)
    # at the end 11.48 W leave and 0.52 W are still stored
    assert s["heat_in"] == pytest.approx(P) and s["heat_stored_rate"] == pytest.approx(P - s["heat_out"], rel=1e-8) and 0.4 < s["heat_stored_rate"] < 0.6


# ------------------------------------------------------------------ the steady state
SINK = {"width": 0.1, "length": 0.1, "height": 0.03, "thickness": 0.0015, "count": 15, "base": 0.005}
SETTLED = {"film_tolerance": 1e-7}


def sink_case():
    """A plate-fin heat sink that stands in still air and radiates, 20 W generated in it, from the air temperature:
    62 cooled faces, the channels between the fins among them. 18000 s is some thirty of its time constants."""
    mesh, model = plate_fin_part(**SINK, along=2, up=2)
    study = StudySpec(name="sink", type="electronics_cooling", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                      thermal=[InternalHeat(bodies=BodiesById(ids=[1]), power=20.0)],
                      environment=CoolingEnvironment(gravity=(0.0, -9.80665, 0.0), emissivity=0.85), solver=SolverOptions(device="cpu", extra=SETTLED))
    return mesh, model, study, TransientOptions(duration=18000.0, initial_increment=600.0, output_interval=6000.0)


def block_case():
    """A block held at 80 degC on its underside in air at 3 m/s, from 20 degC: the fixed temperature is a jump at t = 0."""
    size = (0.06, 0.04, 0.02)
    mesh, model = box_mesh(size, (3, 2, 2)), box_model(*size)
    study = StudySpec(name="block", type="electronics_cooling", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                      thermal=[FixedTemperature(faces=FacesById(ids=[5]), temperature=353.15)],
                      environment=CoolingEnvironment(velocity=(3.0, 0.0, 0.0)), solver=SolverOptions(device="cpu", extra=SETTLED))
    return mesh, model, study, TransientOptions(duration=400.0, initial_increment=20.0, output_interval=200.0)


@pytest.mark.parametrize("case", [sink_case, block_case])
def test_a_long_run_ends_at_the_steady_cooling_study(case):
    """The steady state of the run in time is the steady cooling study of the same model: temperatures, films, heat and band.

    Measured, steady study against the last step of the run in time (films settled to 1e-7 K in both):
                                     heat sink, 30 steps of 600 s      block, 20 steps of 20 s
      temperature, largest at a node 5.9e-10 K (rise 29.7 K)           2.7e-12 K (rise 60 K)
      film coefficients              3.4e-10 relative, 62 faces        6.7e-12 relative, 5 faces
      heat by convection, radiation  2.5e-10 W, 9.8e-11 W of 20 W      4.4e-11 W of 11.9 W
      band of the film uncertainty   5.3e-10 K, 6.2e-10 K              0 (the hottest node is held)
    Backward Euler has the steady state as its fixed point whatever the step, so the steps can be long.
    """
    mesh, model, study, long = case()
    steady = run_cooling_study(mesh, study, {1: ALUMINIUM}, model)
    in_time = run_cooling_study(mesh, study.model_copy(update={"thermal_options": ThermalOptions(transient=True), "transient": long}), {1: ALUMINIUM}, model)
    a, b = steady.steps[0], in_time.steps[-1]
    assert [s.value for s in in_time.steps] == np.arange(0.0, long.duration + 1.0, long.output_interval).tolist()
    assert np.abs(a.node_fields["temperature"] - b.node_fields["temperature"]).max() < 1e-7
    assert np.abs(a.node_fields["heat_flux"] - b.node_fields["heat_flux"]).max() < 1e-4  # W/m^2, of 4072 and 8914: measured 1.2e-6 and 4e-8
    assert np.abs(a.node_fields["reaction_heat"] - b.node_fields["reaction_heat"]).max() < 1e-8  # W, of 0.64 at a node of the block
    before, after = ({row["face"]: row for row in step.meta["films"]} for step in (a, b))
    assert sorted(before) == sorted(after) and len(before) == (62 if case is sink_case else 5)
    for i, row in before.items():
        assert after[i]["film_coefficient"] == pytest.approx(row["film_coefficient"], rel=1e-8)
        assert after[i]["convection"] == pytest.approx(row["convection"], abs=1e-8) and after[i]["radiation"] == pytest.approx(row["radiation"], abs=1e-8)
    for key in ("max_temperature", "heat_in", "heat_out", "heat_by_convection", "heat_by_radiation", "max_temperature_low", "max_temperature_high"):
        assert in_time.summary[key] == pytest.approx(steady.summary[key], abs=1e-7), key
    assert abs(in_time.summary["heat_stored_rate"]) < 1e-8  # W: nothing is stored any more
    # the books of the whole run: what went in is what left and what the part holds more than at the start, where the
    # fixed temperature already held. Measured for the sink 360000 J = 351591.07 J + 8408.93 J; for the block 11109.96 J = 4750.24 J + 6359.72 J
    s, start = in_time.summary, in_time.steps[0].node_fields["temperature"]
    stored = HEAT_CAPACITY * volumes(mesh).sum() * volume_mean(mesh, b.node_fields["temperature"] - start)
    assert s["energy_stored"] == pytest.approx(stored, rel=1e-10) and s["energy_in"] == pytest.approx(s["energy_out"] + stored, rel=1e-9)
    fixed = np.isnan(in_time.steps[0].node_fields["reaction_heat"])
    if case is sink_case:
        assert s["energy_in"] == pytest.approx(20.0 * long.duration, rel=1e-12) and not fixed.any()
    else:  # the jump of the held face has no finite heat flow at t = 0, and the heat it puts in afterwards is counted
        assert fixed.sum() == 35 and np.all(start[fixed] == 353.15) and np.all(start[~fixed] == TA)
        assert not np.isnan(b.node_fields["reaction_heat"]).any() and b.node_fields["reaction_heat"].sum() == pytest.approx(s["heat_in"], rel=1e-9)
        assert in_time.provenance.notes == steady.provenance.notes == ["not cooled, because they carry a thermal condition of their own: face 5"]


# ------------------------------------------------------------------ switching the heat off
def switched(steps, points):
    """The plate with 12 W that follow a load history, over 1200 s."""
    history = Amplitude(name="on then off", points=points)
    return plate_study(1200.0, steps, air=RADIATING, amplitudes=[history],
                       thermal=[InternalHeat(bodies=BodiesById(ids=[1]), power=12.0, amplitude="on then off")])


def test_heat_that_is_switched_off_warms_the_part_up_and_lets_it_cool_down():
    """12 W for 600 s, then nothing: warm-up and cool-down in one run, against SciPy's solve of the two halves.

    Measured error of the mean temperature with 20 and 40 steps: at switch-off -0.999 and -0.508 K (order 0.97), at the
    end +0.522 and +0.275 K (order 0.93); with 80 steps -0.256 and +0.141 K. The power of a time step is that of its end.
    """
    mesh, model = plate()
    warm_up = lumped_plate(plate_study(600.0, 1, power=12.0, air=RADIATING))
    cool_down = lumped_plate(plate_study(600.0, 1, start=warm_up(600.0), air=RADIATING))
    at_switch, at_end = [], []
    for steps in (20, 40):
        r = run_cooling_study(mesh, switched(steps, [(0.0, 1.0), (600.0, 1.0), (600.5, 0.0), (1200.0, 0.0)]), {1: ALUMINIUM}, model)
        times, means = mean_history(r, mesh)
        half = steps // 2
        assert times[half] == pytest.approx(600.0) and int(np.argmax(means)) == half
        at_switch.append(means[half] - warm_up(600.0))
        at_end.append(means[-1] - cool_down(600.0))
        powers = [s.meta["heat_balance"]["heat_in"] for s in r.steps[1:]]
        assert powers[:half] == pytest.approx([12.0] * half) and powers[half:] == [0.0] * half
        assert r.summary["energy_in"] == pytest.approx(7200.0, rel=1e-12) and r.summary["heat_in"] == 0.0
        assert r.summary["energy_imbalance_relative"] < 1e-9 and r.provenance.notes == []
        assert r.summary["max_temperature_over_time"] == pytest.approx(means[half], abs=0.01) and r.summary["max_temperature"] < means[half] - 20.0
    assert at_switch == pytest.approx([-0.999, -0.508], abs=0.01) and at_end == pytest.approx([0.522, 0.275], abs=0.01)
    assert 0.9 < order(at_switch)[0] < 1.05 and 0.9 < order(at_end)[0] < 1.05


def test_a_pulse_that_the_time_steps_miss_is_reported():
    """10 s of heat between two time levels of a 30 s step: backward Euler takes the power at the end of each step and sees none."""
    mesh, model = plate()
    r = run_cooling_study(mesh, switched(40, [(0.0, 0.0), (100.0, 0.0), (101.0, 1.0), (110.0, 1.0), (111.0, 0.0), (1200.0, 0.0)]), {1: ALUMINIUM}, model)
    assert r.summary["energy_in"] == 0.0 and r.summary["max_temperature_over_time"] == pytest.approx(TA, abs=1e-6)
    assert r.provenance.notes == ["thermal condition 0 (internal_heat): the time steps put in 0 J, its amplitude 'on then off' asks for 120 J; "
                                  "use a shorter time step"]


# ------------------------------------------------------------------ what the result holds
def test_the_result_of_a_run_in_time_with_the_default_options():
    """What a reader finds: the stored times, the films and the books of each, the band, the checks and what was assumed."""
    mesh, model = plate()
    stepping = TransientOptions(duration=1200.0, initial_increment=30.0, output_interval=300.0, rayleigh_alpha=2.0)
    r = run_cooling_study(mesh, plate_study(1200.0, 40, power=12.0, air=RADIATING, extra={}, transient=stepping), {1: ALUMINIUM}, model)
    s = r.summary
    assert [(step.index, step.kind, step.value, step.label) for step in r.steps] == [
        (0, "time", 0.0, "time 0 s"), (1, "time", 300.0, "time 300 s"), (2, "time", 600.0, "time 600 s"), (3, "time", 900.0, "time 900 s"),
        (4, "time", 1200.0, "time 1200 s")]
    assert s["transient"] is True and s["times"] == [0.0, 300.0, 600.0, 900.0, 1200.0] and s["end_time"] == 1200.0
    assert s["time_step"] == 30.0 and s["n_steps"] == 40 and s["study_type"] == "electronics_cooling"
    assert s["max_temperature_over_time"] == s["max_temperature"] and s["min_temperature_over_time"] == TA
    first, last = r.steps[0], r.steps[-1]
    assert set(first.node_fields) == {"temperature", "heat_flux", "reaction_heat"} and np.all(first.node_fields["temperature"] == TA)
    assert first.meta["heat_balance"] is None and first.meta["film_iterations"] == 0 and set(first.meta["energy"].values()) == {0.0}
    assert [row["face"] for row in first.meta["films"]] == [3, 4] and first.meta["films"][0]["convection"] == pytest.approx(0.0, abs=1e-12)
    for step in r.steps:
        assert step.meta["time_step"] == 30.0 and step.meta["film_tolerance"] == 0.05 and step.meta["environment"]["faces"] == [3, 4]
        assert step.meta["max_temperature_low"] <= step.node_fields["temperature"].max() <= step.meta["max_temperature_high"]
        json.dumps(step.meta)
    json.dumps(s)
    assert last.meta["film_iterations"] == len(last.meta["film_history"]) >= 1 and last.meta["film_history"][-1] <= 0.05
    assert last.meta["films"][0]["film_coefficient"] > 4.0 * first.meta["films"][0]["film_coefficient"]  # 5.9 against 1.3 W/(m^2 K): the films followed
    # the band: the same 12 W on films 10 % high and 10 % low all the way. Measured 58.72 to 61.85 degC around 60.24 degC at the
    # end; the steady state of this plate has 59.90 to 63.68 degC around 61.72 degC
    assert s["max_temperature_low"] == last.meta["max_temperature_low"] and s["max_temperature_high"] == last.meta["max_temperature_high"]
    assert s["max_temperature"] - s["max_temperature_low"] == pytest.approx(1.52, abs=0.05) and s["max_temperature_high"] - s["max_temperature"] == pytest.approx(1.61, abs=0.05)
    checks = {c.name: c for c in r.checks}
    assert list(checks) == ["solver_residual", "thermal_balance", "film_iteration", "film_correlations", "film_uncertainty"]
    assert all(c.status == "pass" for c in checks.values())
    assert checks["film_uncertainty"].details["widest"]["time"] == 1200.0 and "at the end of the run" in checks["film_uncertainty"].message
    settled = checks["film_iteration"]
    assert settled.details["time_steps"] == 40 and settled.value <= settled.limit == 0.05
    assert settled.details["thermal_solves"] == s["film_iterations"] == r.provenance.film_iterations
    assert 40 <= s["film_iterations"] <= 80 and s["film_iterations_most_in_a_step"] <= 4  # measured 65 solves for 40 steps
    said = " ".join(a.text for a in r.assumptions)
    assert "as if the flow settled at once" in said and "the heat the air itself stores, are left out" in said
    assert "backward Euler in 40 equal steps of 30 s, which is first order in the step" in said and "to 0.05 K" in said
    assert "natural convection, 1.32 to 5.94 W/(m^2 K) over the run" in said
    assert r.provenance.options["film_tolerance"] == 0.05 and r.provenance.options["film_relaxation"] == 0.8
    assert r.provenance.notes == ["transient.rayleigh_alpha and rayleigh_beta were not used: heat conduction has no motion to damp"]
    assert set(r.provenance.timings) == {"prepare", "assemble", "solve", "film_band", "recover", "total"}
    # the default film tolerance of 0.05 K against films settled to 1e-7 K: measured 0.0025 K in the stored mean temperatures
    tight = run_cooling_study(mesh, plate_study(1200.0, 40, power=12.0, air=RADIATING, transient=stepping), {1: ALUMINIUM}, model)
    assert np.abs(mean_history(r, mesh)[1] - mean_history(tight, mesh)[1]).max() < 0.01
    assert "max_temperature_low" not in tight.summary and "max_temperature_low" not in tight.steps[-1].meta  # film_band: false
    assert [c.name for c in tight.checks] == ["solver_residual", "thermal_balance", "film_iteration", "film_correlations"]
    assert "film_band" not in tight.provenance.timings


def test_progress_and_cancel_in_time():
    mesh, model, seen = *plate(), []
    args = mesh, plate_study(100.0, 5, power=5.0, extra={}), {1: ALUMINIUM}, model
    run_cooling_study(*args, progress=lambda f, text: seen.append((f, text)))
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and 0.0 <= fractions[0] and fractions[-1] <= 1.0
    assert [text.split(":")[0] for _, text in seen if text.startswith("time step")] == [f"time step {k} of 5" for k in range(1, 6)]
    stop = threading.Event()
    with pytest.raises(JobCancelled):
        run_cooling_study(*args, progress=lambda f, text: stop.set() if text.startswith("time step 2 of 5") else None, cancel=stop)


def test_a_run_in_time_goes_through_the_study_runner():
    """The platform's runner sends it to the cooling engine and puts the confidence card on it."""
    run = pytest.importorskip("fea.studies.run")
    mesh, model = plate()
    study = plate_study(600.0, 20, power=12.0, air=RADIATING, extra={})
    assert run.supported(study)["electronics_cooling"]["inhouse"].status == "yes"
    r = run.run_study(mesh, study, {1: ALUMINIUM}, geometry=model)
    assert r.summary["transient"] is True and len(r.steps) == 21 and r.steps[-1].kind == "time" and r.steps[-1].value == 600.0
    assert r.summary["energy_in"] == pytest.approx(7200.0, rel=1e-12) and r.summary["energy_imbalance_relative"] < 1e-9
    assert {"thermal_balance", "film_iteration", "film_correlations", "film_uncertainty"} <= {c.name for c in r.checks}
    assert not r.provenance.settings_not_used and "settings_not_used" not in {c.name for c in r.checks}
    card = r.confidence
    band = card.other_errors["temperature"][0]
    assert band["source"] == "film coefficients" and band["low"] == r.summary["max_temperature_low"] and band["high"] == r.summary["max_temperature_high"]
    assert {c.name: c.status for c in card.checks}["thermal_balance"] == "pass"
    assert any("as if the flow settled at once" in a.text for a in card.assumptions)


# ------------------------------------------------------------------ refusals
def touching() -> Contact:
    return Contact(kind="frictionless", faces_a=FacesById(ids=[1]), faces_b=FacesById(ids=[2]))


@pytest.mark.parametrize("change, error, code, words", [
    ({"transient": None}, InputError, "missing_transient", "no time options"),
    ({"transient": TransientOptions(duration=60.0, scheme="explicit")}, NotSupportedError, "explicit_thermal", "backward Euler (implicit) only"),
    ({"solver": SolverOptions(extra={"adaptive_time_step": True})}, NotSupportedError, "adaptive_time_step_not_supported", "equal time steps"),
    ({"solver": SolverOptions(extra={"adaptive_time_step": {"tolerance": 0.01}})}, NotSupportedError, "adaptive_time_step_not_supported", "equal time steps"),
    ({"solver": SolverOptions(backend="ccx")}, NotSupportedError, "backend_not_supported", "CalculiX"),
    ({"contacts": [touching()]}, NotSupportedError, "contact_not_supported", "frictionless"),
    ({"environment": None}, InputError, "missing_environment", "no cooling environment"),
])
def test_what_a_run_in_time_still_refuses_is_refused_by_name(change, error, code, words):
    mesh, model = plate()
    study = plate_study(60.0, 6, power=5.0).model_copy(update=change)
    ok, reason = supported(study)
    assert not ok and words in reason
    with pytest.raises(FeaError) as e:
        run_cooling_study(mesh, study, {1: ALUMINIUM}, model)
    assert type(e.value) is error and e.value.code == code and words in e.value.message and e.value.hint


def test_the_runner_hands_on_the_name_of_a_refusal_and_an_adaptive_step_switched_off_is_none():
    run = pytest.importorskip("fea.studies.run")
    mesh, model = plate()
    asked = plate_study(60.0, 6, power=5.0, extra={"adaptive_time_step": True})
    cell = run.supported(asked)["electronics_cooling"]["inhouse"]
    assert cell.status == "no" and "equal time steps" in cell.reason and "initial_increment" in cell.hint
    with pytest.raises(NotSupportedError) as e:
        run.run_study(mesh, asked, {1: ALUMINIUM}, geometry=model)
    assert e.value.code == "adaptive_time_step_not_supported" and "leave solver.extra['adaptive_time_step'] out" in e.value.hint
    off = plate_study(60.0, 6, power=5.0, extra={"adaptive_time_step": False, "film_band": False})
    assert supported(off) == (True, "")
    r = run_cooling_study(mesh, off, {1: ALUMINIUM}, model)
    assert r.summary["n_steps"] == 6 and r.provenance.notes == ["solver.extra: adaptive_time_step was not used by this cooling study"]
