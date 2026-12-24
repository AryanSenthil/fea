"""Powers that follow a load history, and the heat the fixed temperatures put in."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import shape
from fea.fem import thermal as th
from fea.fem.elemgeom import tri_geometry
from fea.verify import analytic

#: Heat balances from assembled reactions close to round-off (relative to the power that enters).
BALANCE_RTOL = 1e-11
#: In a transient the stored heat is a small difference of large terms C T / dt, so round-off weighs more.
TRANSIENT_BALANCE_RTOL = 1e-9
RTOL = 1e-12
#: Agreement asked of numbers read from the CalculiX MultiSolver JSON, which holds 11 digits.
JSON_PRECISION = 1e-9

RAMP = {"name": "ramp", "points": [(0.0, 0.0), (10.0, 1.0), (20.0, 0.25)]}


def _mat(k=45.0, rho=7800.0, c=470.0):
    return Material(name="m", youngs_modulus=2e11, poisson_ratio=0.3, density=rho, conductivity=k, specific_heat=c)


def _faces(*ids):
    return {"by": "id", "ids": list(ids)}


def _study(thermal, *amplitudes):
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal, amplitudes=list(amplitudes))


def _distorted(size=(0.1, 0.06, 0.04), divisions=(4, 3, 2)) -> Mesh:
    """A box with its inner corner nodes moved at random; the elements stay straight-sided."""
    mesh = box_mesh(size, divisions)
    lo, hi = mesh.bbox()
    corners = np.unique(mesh.tets[:, :4])
    inner = corners[np.all((mesh.nodes[corners] > lo + 1e-9) & (mesh.nodes[corners] < hi - 1e-9), axis=1)]
    mesh.nodes[inner] += 0.15 * min(s / d for s, d in zip(size, divisions, strict=True)) * np.random.default_rng(7).uniform(-1, 1, (len(inner), 3))
    a, b = mesh.tets[:, [0, 1, 0, 0, 1, 2]], mesh.tets[:, [1, 2, 2, 3, 3, 3]]
    mesh.nodes[mesh.tets[:, 4:]] = 0.5 * (mesh.nodes[a] + mesh.nodes[b])
    mesh.validate()
    return mesh


EVERY_KIND = [
    {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 420.0},
    {"kind": "fixed_temperature", "faces": _faces(5), "temperature": 400.0},  # shares an edge with face 1
    {"kind": "heat_flow", "faces": _faces(2), "power": 60.0, "amplitude": "ramp"},
    {"kind": "heat_flux", "faces": _faces(3), "flux": -5.0e3, "amplitude": "ramp"},
    {"kind": "convection", "faces": _faces(4), "coefficient": 60.0, "ambient_temperature": 300.0},
    {"kind": "radiation", "faces": _faces(6), "emissivity": 0.8, "ambient_temperature": 290.0},
    {"kind": "internal_heat", "power": 25.0, "amplitude": "ramp"},
]


def test_the_conductivity_rule_is_the_shared_constant():
    assert th.CONDUCTIVITY_RULE_POINTS is shape.CONDUCTIVITY_RULE_POINTS


# --------------------------------------------------------------------- steady
@pytest.mark.parametrize("condition", [
    {"kind": "heat_flow", "faces": _faces(2), "power": 60.0},
    {"kind": "heat_flux", "faces": _faces(3), "flux": 5.0e3},
    {"kind": "internal_heat", "power": 25.0},
], ids=lambda c: c["kind"])
def test_each_power_scales_with_its_amplitude(condition):
    mesh, mats = _distorted(), {1: _mat()}
    film = {"kind": "convection", "faces": _faces(1), "coefficient": 50.0, "ambient_temperature": 300.0}
    full = th.assemble_thermal(mesh, _study([film, condition]), mats)
    power = full.terms[1].f
    study = _study([film, {**condition, "amplitude": "ramp"}], RAMP)
    for time, factor in ((None, 1.0), (0.0, 0.0), (4.0, 0.4), (15.0, 0.625), (99.0, 0.25)):
        system = th.assemble_thermal(mesh, study, mats, time=time)
        assert np.abs(system.f - (full.terms[0].f + factor * power)).max() <= RTOL * np.abs(full.f).max(), time
        assert (system.K != full.K).nnz == 0
        assert system.time == time and system.time_dependent
    assert not full.time_dependent and full.at_time(4.0) is full


def test_ramped_heat_flow_through_a_slab_at_three_times():
    """Quasi-steady: heat flow P * a(t) enters at x = 0, x = L is held; T is the slab solution at each time."""
    L, k, area, power = 0.1, 45.0, 0.06 * 0.04, 120.0
    mesh, mats = _distorted((L, 0.06, 0.04)), {1: _mat(k)}
    study = _study([
        {"kind": "heat_flow", "faces": _faces(1), "power": power, "amplitude": "ramp"},
        {"kind": "fixed_temperature", "faces": _faces(2), "temperature": 300.0}], RAMP)
    for time, factor in ((2.5, 0.25), (10.0, 1.0), (16.0, 0.55)):
        system = th.assemble_thermal(mesh, study, mats, time=time)
        T = th.solve_steady(system)
        ref = analytic.slab_conduction(L, k, left=("flux", factor * power / area), right=("temperature", 300.0))
        assert np.abs(T - ref.fields["temperature"](mesh.nodes[:, 0])).max() < 1e-10 * T.max()
        assert th.reaction_heat(system, T).sum() == pytest.approx(-factor * power, rel=1e-10)


def test_at_time_keeps_the_radiation_part_of_the_load():
    mesh, mats = _distorted(), {1: _mat()}
    system = th.assemble_thermal(mesh, _study(EVERY_KIND, RAMP), mats)
    later = system.at_time(4.0)
    K, f = later.linearized(later.temperature)
    assert np.abs(later.f - f).max() <= RTOL * np.abs(f).max() and abs(later.K - K).max() <= RTOL * abs(K).max()
    direct = th.assemble_thermal(mesh, _study(EVERY_KIND, RAMP), mats, time=4.0)
    assert np.array_equal(direct.f, later.f) and np.array_equal(direct.f_linear, later.f_linear)


def _recovered_outflow(mesh, mats, T, face) -> float:
    """Heat leaving through a face from the recovered nodal flux: the approximate way."""
    q = th.heat_flux_nodal(mesh, mats, T)
    tris = mesh.tris[mesh.face_tris(face)]
    N, wdA, normal, _ = tri_geometry(mesh.nodes, tris, *shape.tri_rule_degree(6))
    return float(np.einsum("tq,qa,tai,tqi->", wdA, N, q[tris], normal))


@pytest.mark.parametrize("time", [None, 4.0])
def test_reaction_heat_closes_the_balance_with_every_condition(time):
    mesh, mats = _distorted(), {1: _mat()}
    system = th.assemble_thermal(mesh, _study(EVERY_KIND, RAMP), mats, time=time)
    T = th.solve_steady(system)
    r = th.reaction_heat(system, T)
    held = mesh.face_nodes([1, 5])
    assert r.shape == (mesh.n_nodes,) and np.array_equal(system.fixed, held)
    assert not np.delete(r, held).any()  # exactly zero away from the fixed temperatures
    # what the other conditions put in, each evaluated on its own
    film, radiation = system.terms[4], system.terms[5]
    others = sum(system.terms[i].f.sum() for i in (2, 3, 6)) + film.f.sum() - (film.H @ T).sum()
    others -= radiation.radiation.residual(mesh.n_nodes, T).sum()
    balance = th.heat_balance(system, T)
    closure = abs(r.sum() + others) / balance.power_in
    by_kind = [e["power"] for e in balance.by_condition if e["kind"] == "fixed_temperature"]
    # exact power of one held face against the recovered-flux estimate of it
    alone = th.assemble_thermal(mesh, _study([EVERY_KIND[0], *EVERY_KIND[2:]], RAMP), mats, time=time)
    T1 = th.solve_steady(alone)
    exact, recovered = th.reaction_heat(alone, T1).sum(), -_recovered_outflow(mesh, mats, T1, 1)
    print(f"time {time}: fixed temperatures put in {r.sum():.4f} W; balance closes to {closure:.1e}; "
          f"recovered nodal flux gives {recovered:.4f} W for {exact:.4f} W ({abs(recovered / exact - 1):.1e} off)")
    assert closure < BALANCE_RTOL and balance.relative < BALANCE_RTOL
    assert sum(by_kind) == pytest.approx(r.sum(), rel=1e-12)
    assert abs(recovered / exact - 1.0) > 1e3 * BALANCE_RTOL  # why the field exists


# ------------------------------------------------------------------ transient
def test_a_backward_euler_step_takes_the_power_at_its_end():
    mesh, mats = _distorted(), {1: _mat()}
    study = _study([{"kind": "heat_flow", "faces": _faces(2), "power": 500.0, "amplitude": "ramp"}], RAMP)
    system = th.assemble_thermal(mesh, study, mats, time=3.0)  # the time it is assembled at must not matter
    C = th.assemble_capacity(mesh, mats)
    run = th.solve_transient(system, C, initial=300.0, duration=10.0, dt=2.5)
    for k in range(1, 5):
        T0, T1 = run.temperatures[k - 1], run.temperatures[k]
        r = C @ (T1 - T0) / run.dt + system.K @ T1
        at_end, at_start = (system.at_time(t).f for t in (run.times[k], run.times[k - 1]))
        assert np.abs(r - at_end).max() < 1e-9 * np.abs(at_end).max()
        assert np.abs(r - at_start).max() > 0.1 * np.abs(at_end).max()
    # insulated: all the heat stays in, and it is the end-of-step sum of the ramp, not its integral
    stored = float((C @ (run.temperatures[-1] - 300.0)).sum())
    report = run.stats["heat_input"][0]
    assert stored == pytest.approx(500.0 * 2.5 * (0.25 + 0.5 + 0.75 + 1.0), rel=1e-10)
    assert report["applied"] == pytest.approx(stored, rel=1e-10) and report["specified"] == pytest.approx(2500.0, rel=1e-14)
    assert report["relative_error"] == pytest.approx(0.2, rel=1e-12) and len(run.notes) == 1  # dt / duration = 25 % over


def test_lumped_block_with_a_film_and_a_ramped_source():
    """C dtheta/dt = -h A theta + P t / t_r at Biot 4e-5, from a hot start: closed form and exact recurrence."""
    a, k, rho, c, h, Ta, T0, power = 0.01, 400.0, 8960.0, 385.0, 10.0, 300.0, 400.0, 0.5
    mesh, mats = box_mesh((a, a, a), (2, 2, 2)), {1: _mat(k, rho, c)}
    cooling = analytic.lumped_cooling(a**3, 6 * a * a, rho, c, h, T0, Ta, conductivity=k)
    tau, biot, hA = cooling.values["time_constant"], cooling.values["biot"], h * 6 * a * a
    study = _study([
        {"kind": "convection", "faces": _faces(1, 2, 3, 4, 5, 6), "coefficient": h, "ambient_temperature": Ta},
        {"kind": "internal_heat", "power": power, "amplitude": "warm-up"}],
        {"name": "warm-up", "points": [(0.0, 0.0), (tau, 1.0)]})
    system, C = th.assemble_thermal(mesh, study, mats), th.assemble_capacity(mesh, mats)

    def exact(t):
        return cooling.fields["temperature"](t) + power / (hA * tau) * (t - tau * -np.expm1(-t / tau))

    errors, discrete, wrong_end, closure = [], [], [], 0.0
    for n in (10, 20, 40, 80):
        run = th.solve_transient(system, C, initial=T0, duration=tau, dt=tau / n)
        late, early = [T0 - Ta], [T0 - Ta]
        for i in range(n):  # the recurrence a lumped mass follows, with the power at the end or the start of the step
            late.append((late[-1] + power / hA * (i + 1) / n / n) / (1 + 1 / n))
            early.append((early[-1] + power / hA * i / n / n) / (1 + 1 / n))
        errors.append(np.abs(run.temperatures - exact(run.times)[:, None]).max() / (T0 - Ta))
        discrete.append(np.abs(run.temperatures - Ta - np.array(late)[:, None]).max() / (T0 - Ta))
        wrong_end.append(np.abs(run.temperatures - Ta - np.array(early)[:, None]).max() / (T0 - Ta))
        for i in range(1, n + 1, n // 5):
            rate = (run.temperatures[i] - run.temperatures[i - 1]) / run.dt
            closure = max(closure, th.heat_balance(system, run.temperatures[i], capacity=C, rate=rate, time=run.times[i]).relative)
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"Bi {biot:.1e}: error vs closed form {[f'{e:.2e}' for e in errors]}, rates {np.round(rates, 3).tolist()}; "
          f"vs end-of-step recurrence {max(discrete):.1e}, vs start-of-step {min(wrong_end):.1e}; step balance {closure:.1e}")
    assert closure < TRANSIENT_BALANCE_RTOL
    assert np.all(np.abs(rates - 1.0) < 0.1)  # first order in time
    assert max(discrete) < 5 * biot and min(wrong_end) > 100 * biot  # measured 3 and 157


def test_transient_reaction_heat_at_stored_steps():
    """With every condition, radiation included, and only every third step stored."""
    mesh, mats = _distorted(), {1: _mat()}
    system, C = th.assemble_thermal(mesh, _study(EVERY_KIND, RAMP), mats), th.assemble_capacity(mesh, mats)
    every = th.solve_transient(system, C, initial=350.0, duration=20.0, dt=2.0)
    third = th.solve_transient(system, C, initial=350.0, duration=20.0, dt=2.0, output_every=3)
    assert np.allclose(third.times, [0.0, 6.0, 12.0, 18.0, 20.0])
    held = mesh.face_nodes([1, 5])
    assert np.isnan(every.reaction_heat(0)[held]).all() and not np.delete(every.reaction_heat(0), held).any()
    for i, t in enumerate(third.times[1:], start=1):
        k = int(round(t / 2.0))
        assert np.array_equal(third.reaction_heat(i), every.reaction_heat(k))
        rate = (every.temperatures[k] - every.temperatures[k - 1]) / every.dt
        balance = th.heat_balance(system, every.temperatures[k], capacity=C, rate=rate, time=t)
        fixed = sum(e["power"] for e in balance.by_condition if e["kind"] == "fixed_temperature")
        assert balance.relative < TRANSIENT_BALANCE_RTOL and third.reaction_heat(i).sum() == pytest.approx(fixed, rel=1e-9)
    direct = th.reaction_heat(system, every.temperatures[-1], capacity=C, rate=(every.temperatures[-1] - every.temperatures[-2]) / 2.0, time=20.0)
    assert np.abs(direct - every.reaction_heat()).max() < 1e-9 * np.abs(direct).max()


def test_restart_continues_on_the_load_history():
    mesh, mats = _distorted(), {1: _mat()}
    system, C = th.assemble_thermal(mesh, _study(EVERY_KIND, RAMP), mats), th.assemble_capacity(mesh, mats)
    whole = th.solve_transient(system, C, initial=350.0, duration=20.0, dt=2.0)
    first = th.solve_transient(system, C, initial=350.0, duration=8.0, dt=2.0)
    second = th.solve_transient(system, C, initial=first.temperatures[-1], duration=12.0, dt=2.0, start_time=8.0)
    assert np.allclose(second.times, whole.times[4:])
    assert np.abs(second.temperatures[-1] - whole.temperatures[-1]).max() < 1e-9 * whole.temperatures[-1].max()
    with pytest.raises(InputError):
        th.solve_transient(system, C, initial=350.0, duration=1.0, start_time=float("nan"))


def test_a_pulse_between_time_levels_is_noted():
    mesh, mats = box_mesh((0.01, 0.01, 0.01), (1, 1, 1)), {1: _mat()}
    pulse = {"name": "pulse", "points": [(0.0, 0.0), (4.0, 0.0), (4.5, 1.0), (5.0, 0.0)]}
    study = _study([{"kind": "internal_heat", "power": 100.0, "amplitude": "pulse"}], pulse)
    system, C = th.assemble_thermal(mesh, study, mats), th.assemble_capacity(mesh, mats)
    missed = th.solve_transient(system, C, initial=300.0, duration=10.0, dt=2.0)
    assert missed.temperatures[-1].max() == pytest.approx(300.0, abs=1e-9)
    assert missed.stats["heat_input"][0]["specified"] == pytest.approx(50.0) and "shorter time step" in missed.notes[0]
    caught = th.solve_transient(system, C, initial=300.0, duration=10.0, dt=0.05)
    assert caught.stats["heat_input"][0]["relative_error"] < 1e-12 and not caught.notes


# ------------------------------------------------------------------ CalculiX
@pytest.mark.ccx
def test_ramped_transient_matches_calculix_with_its_capacity_rule(tmp_path):
    """Fixed face, a heat flow that ramps, body heat. Same mesh, same steps; 4-point against 15-point capacity.

    Straight elements, so only the capacity rule can differ. Agreement also shows that CalculiX takes an
    amplitude at the end of the increment. The mesh is coarse for the 50 K jump at the held face, so the two
    rules are visibly apart here; against a refined mesh neither is clearly nearer, and both converge.
    """
    from fea.ccx.bc import initial_temperature_cards, thermal_cards
    from fea.ccx.dat import read_ccx_json
    from fea.ccx.model import write_deck
    from fea.ccx.runner import run_ccx

    mesh, mats, dt, duration, start = _distorted(), {1: _mat()}, 2.0, 20.0, 300.0
    study = _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
        {"kind": "heat_flow", "faces": _faces(2), "power": 400.0, "amplitude": "ramp"},
        {"kind": "internal_heat", "power": 100.0}], RAMP)
    held, flow, body = study.thermal
    steps = "".join([
        "*AMPLITUDE, NAME=RAMP\n0., 0., 10., 1., 20., 0.25\n*AMPLITUDE, NAME=ONE\n0., 1., 1.E6, 1.\n",
        initial_temperature_cards(start), f"*STEP, INC=1000\n*HEAT TRANSFER, DIRECT\n{dt}, {duration}\n",
        thermal_cards(held, mesh, amplitude="ONE").step, thermal_cards(flow, mesh, amplitude="RAMP").step,
        thermal_cards(body, mesh, amplitude="ONE").step, "*NODE PRINT, NSET=NALL\nNT\n*END STEP\n"])
    write_deck(tmp_path / "ramp.inp", mesh, study, mats, steps)
    run_ccx(tmp_path, "ramp", threads=4)
    tables = read_ccx_json(tmp_path / "ramp.json").find("temperatures")
    assert len(tables) == 10
    fields = []
    for table in tables:
        T = np.full(mesh.n_nodes, np.nan)
        T[table.ids[:, 0] - 1] = table.values[:, 0]
        fields.append(T)

    system = th.assemble_thermal(mesh, study, mats)
    rise = max(np.abs(T - start).max() for T in fields)
    worst = {}
    for points in (4, th.CAPACITY_RULE_POINTS):
        run = th.solve_transient(system, th.assemble_capacity(mesh, mats, rule_points=points), initial=start, duration=duration, dt=dt)
        worst[points] = max(np.abs(a - b).max() for a, b in zip(run.temperatures[1:], fields, strict=True)) / rise
    print(f"CalculiX transient, 10 steps, rise {rise:.1f} K: worst difference / rise with 4-point capacity {worst[4]:.1e}, "
          f"with 15-point {worst[15]:.1e}")
    assert worst[4] < JSON_PRECISION
    assert worst[15] > 1e4 * worst[4]  # so CalculiX integrates the capacity with 4 points, not with 15
