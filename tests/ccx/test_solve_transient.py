"""Transient thermal and transient thermal stress studies through ``run_ccx_study``.

The step text comes from ``fea.ccx.steps_linear.transient_thermal_steps``. Every CalculiX result is compared
with the platform's own solvers (``fea.fem.thermal.solve_transient``, backward Euler with CalculiX's integration
rules, and ``fea.fem.thermoelastic.solve_thermal_stress`` on its temperatures) and with a closed form (lumped
cooling of a small block, and its free contraction). Helpers come from ``test_solve_linear``; 4 threads.

Stated tolerances, each relative to the largest value of the reference:

* Heat step against the in-house backward Euler: temperature rise ``TOL_JSON`` (11 digits), reaction heat
  ``TOL_DAT`` (7 digits).
* Temperature-displacement step against the in-house solvers: ``STRESS_TOL`` for every field. Its temperatures
  agree to about 1e-5 of the rise only (measured; the plain heat step agrees to 1e-10), and everything else
  follows from them.
* Closed form: ``LUMPED_TOL`` of the temperature difference to the surroundings. The lumped model neglects
  temperature differences inside the block (Biot number 3.3e-4) and backward Euler with 200 steps over one
  time constant is 9e-4 of that difference above the exponential.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_solve_linear import (
    ALPHA,
    SLIDE,
    STEEL,
    THREADS,
    TOL_DAT,
    TOL_JSON,
    assert_close,
    check,
    faces,
    solve,
    study,
)

import fea.ccx.solve as solve_module
from fea.ccx import steps_linear
from fea.ccx.steps_linear import transient_increments, transient_thermal_steps
from fea.core.errors import InputError, NotSupportedError
from fea.core.geometry import FacesById
from fea.core.study import (
    Amplitude,
    Contact,
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    PressureLoad,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.fem.thermoelastic import solve_thermal_stress
from fea.verify import analytic

#: Every field of a transient temperature-displacement step against the in-house solvers (measured <= 3e-5).
STRESS_TOL = 1e-4
#: A cooling block against the lumped closed form, as a fraction of the initial temperature difference.
LUMPED_TOL = 2e-3
T_START = 300.0
PLATE = dict(size=(0.5, 0.2, 0.1), divisions=(6, 2, 1))
PULSE = Amplitude(name="pulse", points=[(0.0, 0.0), (4.0, 1.0), (10.0, 0.25)])


def heat_conditions() -> list:
    return [FixedTemperature(faces=faces("x0"), temperature=350.0),
            HeatFluxLoad(faces=faces("y0"), flux=5.0e3, amplitude="pulse"),
            InternalHeat(power=200.0, amplitude="pulse"),
            HeatFlow(faces=faces("y1"), power=30.0),
            Convection(faces=faces("z0"), coefficient=40.0, ambient_temperature=290.0)]


def transient_study(kind: str = "thermal", **kw):
    kw.setdefault("transient", {"duration": 10.0, "initial_increment": 1.0, "output_interval": 2.0})
    kw.setdefault("thermal", heat_conditions())
    kw.setdefault("amplitudes", [PULSE])
    return study(kind, thermal_options={"transient": True, "initial_temperature": T_START},
                 reference_temperature=T_START, **kw)


def inhouse_transient(mesh, spec):
    """The platform's own backward Euler with CalculiX's rules: 2-degree surface rule, 4-point capacity rule."""
    system = thermal.assemble_thermal(mesh, spec, {1: STEEL}, surface_degree=thermal.CCX_SURFACE_RULE_DEGREE)
    capacity = thermal.assemble_capacity(mesh, {1: STEEL}, rule_points=4)
    return thermal.solve_transient(system, capacity, initial=spec.thermal_options.initial_temperature,
                                   duration=spec.transient.duration, dt=spec.transient.initial_increment)


# ============================================================================ the step text
@pytest.mark.parametrize(("duration", "first", "interval"), [
    (10.0, 1.0, 2.0), (10.0, None, None), (1.0, 0.3, 0.5), (7.0, 2.0, 2.9), (1.0 / 3.0, 1.0 / 70.0, 1.0 / 9.0),
])
def test_transient_increments_are_the_inhouse_rule(duration, first, interval):
    spec = transient_study(transient={"duration": duration, "initial_increment": first, "output_interval": interval})
    dt, n, every = transient_increments(spec)
    assert (dt, n) == thermal.transient_steps(duration, first)
    assert dt * n == pytest.approx(duration, rel=1e-15) and (first is None or dt <= first * (1 + 1e-12))
    assert every == (1 if interval is None else max(1, round(interval / dt)))


def test_transient_heat_step_text():
    mesh = box_mesh(**PLATE)
    text = transient_thermal_steps(transient_study(), mesh, {1: STEEL})
    model, step = text.split("*STEP", 1)
    assert model.startswith(f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, {T_START}\n")
    assert "*AMPLITUDE, NAME=AMP1\n0.0, 0.0, 4.0, 1.0, 10.0, 0.25\n" in model
    assert step.startswith(f", INC={10 + steps_linear.TRANSIENT_INC_MARGIN}\n*HEAT TRANSFER, DIRECT\n1.0, 10.0\n")
    assert step.count("*DFLUX, AMPLITUDE=AMP1\n") == 2  # the heat flux and the internal heat follow the pulse
    assert step.count("*DFLUX\n") == 1 and "*FILM\n" in step and "*BOUNDARY\nNF1, 11, 11, 350.0\n" in step
    assert "*NODE FILE\nNT, RFL\n*EL FILE\nHFL\n*END STEP\n" in step  # every increment: no FREQUENCY
    assert "FREQUENCY" not in text and "STEADY STATE" not in text and text.count("*STEP") == 1
    # awkward numbers stay within what CalculiX reads
    odd = transient_study(transient={"duration": 1.0 / 3.0, "initial_increment": 1.0 / 70.0},
                          amplitudes=[Amplitude(name="pulse", points=[(0.0, 1.0 / 7.0), (1.0 / 3.0, 1.0 / 9.0)])])
    for line in transient_thermal_steps(odd, mesh, {1: STEEL}).splitlines():
        assert len(line) <= 132 and line.isascii(), line
        if not line.startswith("*"):
            assert all(len(number.strip()) <= 20 for number in line.split(",")), line


def test_transient_thermal_stress_step_text():
    mesh = box_mesh(**PLATE)
    spec = transient_study("thermal_stress", supports=[Fixed(faces=faces("x0")), Displacement(faces=faces("x1"), uy=1e-5, amplitude="pulse")],
                           loads=[PressureLoad(faces=faces("z1"), magnitude=2.0e6, amplitude="pulse"),
                                  ForceLoad(faces=faces("y1"), vector=(0.0, 0.0, 500.0))])
    text = transient_thermal_steps(spec, mesh, {1: STEEL})
    assert f"*STEP, NLGEOM=NO, INC={20 + steps_linear.TRANSIENT_INC_MARGIN}\n" in text
    assert "*UNCOUPLED TEMPERATURE-DISPLACEMENT, DIRECT, ALPHA=-0.05\n1.0, 10.0\n" in text
    # every mechanical load starts from zero and has the study's value from the end of the first increment on
    assert "*AMPLITUDE, NAME=AMPM1\n0.0, 0.0, 1.0, 0.25, 4.0, 1.0\n10.0, 0.25\n" in text  # the pulse is 0.25 at 1 s
    assert "*AMPLITUDE, NAME=AMPM0\n0.0, 0.0, 1.0, 1.0\n" in text
    assert "*DSLOAD, AMPLITUDE=AMPM1\n" in text and "*CLOAD, AMPLITUDE=AMPM0\n" in text
    assert "*BOUNDARY, AMPLITUDE=AMPM1\n" in text and "*DFLUX, AMPLITUDE=AMP1\n" in text  # heat loads: as they are
    assert "*NODE FILE\nNT, RFL, U, RF\n*EL FILE\nHFL, S, E\n" in text
    assert "*EL PRINT, ELSET=EALL, TOTALS=ONLY\nELSE, ELKE, EVOL, EMAS\n" in text
    assert text.count("*INITIAL CONDITIONS") == 1 and text.count("*STEP") == 1


def test_what_the_transient_writer_refuses():
    mesh = box_mesh(**PLATE)
    mats = {1: STEEL}
    hold = [Fixed(faces=faces("x0"))]
    with pytest.raises(NotSupportedError):  # a steady study is the linear writer's
        transient_thermal_steps(study("thermal", thermal=heat_conditions(), amplitudes=[PULSE]), mesh, mats)
    with pytest.raises(NotSupportedError):  # and build_steps still refuses the transient one
        steps_linear.build_steps(transient_study(), mesh, mats)
    with pytest.raises(InputError) as err:
        transient_thermal_steps(transient_study(transient=None), mesh, mats)
    assert err.value.code == "missing_transient"
    with pytest.raises(NotSupportedError) as err:
        transient_thermal_steps(transient_study(transient={"duration": 1.0, "scheme": "explicit"}), mesh, mats)
    assert err.value.code == "explicit_thermal"
    with pytest.raises(InputError) as err:
        transient_thermal_steps(transient_study(), mesh, {1: STEEL.model_copy(update={"specific_heat": None})})
    assert err.value.code == "missing_property"
    with pytest.raises(InputError) as err:
        transient_thermal_steps(transient_study("thermal_stress"), mesh, mats)
    assert err.value.code == "no_supports"
    with pytest.raises(NotSupportedError):
        transient_thermal_steps(transient_study("thermal_stress", supports=hold, loads=[TemperatureChange(delta=5.0)]),
                                mesh, mats)
    with pytest.raises(NotSupportedError):
        transient_thermal_steps(transient_study("thermal_stress", supports=hold, temperature_from="earlier"), mesh, mats)
    with pytest.raises(NotSupportedError):
        touching = Contact(faces_a=faces("x0"), faces_b=faces("x1"))
        transient_thermal_steps(transient_study(contacts=[touching]), mesh, mats)
    offset = transient_study("thermal_stress", supports=hold).model_copy(update={"reference_temperature": T_START + 1.0})
    with pytest.raises(NotSupportedError) as err:
        transient_thermal_steps(offset, mesh, mats)
    assert err.value.code == "ccx_initial_not_stress_free"


# ================================================================ against the in-house solvers
@pytest.mark.ccx
def test_transient_thermal_matches_the_inhouse_backward_euler():
    """Ten increments, results every second one, loads that follow an amplitude (value at the end of an increment)."""
    mesh = box_mesh(**PLATE)
    spec = transient_study()
    result = solve(spec, mesh, "transient_thermal")
    assert [(s.kind, s.value) for s in result.steps] == [("time", t) for t in (2.0, 4.0, 6.0, 8.0, 10.0)]
    assert [s.index for s in result.steps] == [0, 1, 2, 3, 4]
    assert [s.meta["increment"] for s in result.steps] == [2, 4, 6, 8, 10]
    assert all(s.meta["time_step"] == 1.0 and s.meta["time"] == s.value for s in result.steps)
    assert all(set(s.node_fields) == {"temperature", "heat_flux", "reaction_heat"} for s in result.steps)
    assert result.steps[-1].meta["sources"] == {"temperature": "json", "heat_flux": "frd", "reaction_heat": "dat"}
    ours = inhouse_transient(mesh, spec)
    assert ours.n_steps == 10 and ours.dt == 1.0
    for step in result.steps:
        k = int(round(step.value / ours.dt))
        rise = float(np.abs(ours.temperatures[k] - T_START).max())
        assert_close(step.node_fields["temperature"], ours.temperatures[k], TOL_JSON, scale=rise,
                     what=f"temperature at {step.value:g} s against the in-house backward Euler")
        assert_close(step.node_fields["reaction_heat"], ours.reaction_heat(k), TOL_DAT,
                     what=f"reaction heat at {step.value:g} s")
    balance = check(result, "heat_balance")
    assert balance.status == "pass" and balance.value < TOL_DAT and balance.details["transient"] is True
    summary = result.summary
    assert summary["transient"] is True and summary["scheme"] == "backward_euler"
    assert (summary["time_step"], summary["n_increments"], summary["output_every"]) == (1.0, 10, 2)
    assert summary["times"] == [2.0, 4.0, 6.0, 8.0, 10.0] and summary["end_time"] == 10.0
    assert summary["initial_temperature"] == T_START
    assert not [c for c in result.checks if c.name in ("amplitudes_ignored", "reaction_heat_not_produced")]
    notes = result.provenance.notes
    assert any("10 increments of 1 s" in n and "keeps every 2" in n and "initial state" in n for n in notes)
    assert result.provenance.model_extra["deck_steps"] == ["*HEAT TRANSFER"]


@pytest.mark.ccx
def test_transient_thermal_stress_matches_the_inhouse_solvers():
    """Temperatures by backward Euler, then the displacements they and the loads of that time cause."""
    mesh = box_mesh(**PLATE)
    spec = transient_study("thermal_stress", supports=[Fixed(faces=faces("x0"))],
                           loads=[PressureLoad(faces=faces("x1"), magnitude=2.0e6, amplitude="pulse"),
                                  ForceLoad(faces=faces("y1"), vector=(0.0, 0.0, 500.0))])
    result = solve(spec, mesh, "transient_thermal_stress")
    assert [(s.kind, s.value) for s in result.steps] == [("time", t) for t in (2.0, 4.0, 6.0, 8.0, 10.0)]
    assert result.provenance.model_extra["deck_steps"] == ["*UNCOUPLED TEMPERATURE-DISPLACEMENT"]
    expected = {"temperature", "heat_flux", "reaction_heat", "displacement", "stress", "strain", "reaction_force", "ccx_stress_error_percent"}
    assert all(set(s.node_fields) == expected and set(s.elem_fields) == {"stress_ip"} for s in result.steps)
    sources = result.steps[0].meta["sources"]
    assert sources["displacement"] == sources["temperature"] == sources["reaction_force"] == "json"
    ours = inhouse_transient(mesh, spec)
    for step in result.steps:
        k = int(round(step.value / ours.dt))
        own = solve_thermal_stress(mesh, spec, {1: STEEL}, temperature=ours.temperatures[k], time=float(step.value))
        at = f"at {step.value:g} s"
        assert_close(step.node_fields["temperature"], ours.temperatures[k], STRESS_TOL,
                     scale=float(np.abs(ours.temperatures[k] - T_START).max()), what=f"temperature {at}")
        assert_close(step.node_fields["reaction_heat"], ours.reaction_heat(k), STRESS_TOL, what=f"reaction heat {at}")
        assert_close(step.node_fields["displacement"], own.displacement, STRESS_TOL, what=f"displacement {at}")
        assert_close(step.node_fields["reaction_force"], own.reaction_force, STRESS_TOL, what=f"reaction force {at}")
        assert_close(step.elem_fields["stress_ip"], own.stress_ip, STRESS_TOL, what=f"stress_ip {at}")
        factor = float(np.interp(step.value, *zip(*PULSE.points, strict=True)))
        pushed = -factor * 2.0e6 * 0.2 * 0.1  # the pressure on x1 follows the pulse
        total = step.node_fields["reaction_force"].sum(axis=0)
        # applied load plus reaction is the inertia force of the body here, small but not zero
        print(f"[measured] {at}: reaction total off by {total[0] + pushed:+.3e} N in x, {total[2] + 500.0:+.3e} N in z")
        assert total[0] == pytest.approx(-pushed, abs=0.1) and total[2] == pytest.approx(-500.0, abs=0.1)
    balance = check(result, "force_balance")
    print(f"[measured] force balance {balance.value:.2e} (limit {balance.limit:.0e})")
    assert balance.status == "pass" and balance.limit == solve_module.NONLINEAR_FORCE_BALANCE_LIMIT
    assert balance.value < 1e-5
    assert check(result, "heat_balance").status == "pass"
    quiet = check(result, "quasi_static_response")
    print(f"[measured] kinetic over strain energy {quiet.value:.2e}")
    assert quiet.status == "pass" and quiet.value < solve_module.QUASI_STATIC_ENERGY_LIMIT == quiet.limit
    assert result.summary["kinetic_energy"] < 1e-6 * result.summary["strain_energy"]
    assert any("stress-free state is the initial temperature" in n for n in result.provenance.notes)


@pytest.mark.ccx
def test_transient_thermal_stress_with_gravity_and_a_prescribed_displacement():
    """The other two mechanical inputs with a history: a body force and a support that moves."""
    mesh = box_mesh(**PLATE)
    spec = transient_study("thermal_stress", thermal=[FixedTemperature(faces=faces("x0"), temperature=350.0)],
                           supports=[Fixed(faces=faces("x0")), Displacement(faces=faces("x1"), uz=2.0e-5, amplitude="pulse")],
                           loads=[Gravity(acceleration=(0.0, -9.81, 0.0)),
                                  Gravity(acceleration=(0.0, 0.0, 30.0), amplitude="pulse")])
    result = solve(spec, mesh, "transient_gravity")
    ours = inhouse_transient(mesh, spec)
    moved = mesh.face_nodes(faces("x1").ids)
    for step in result.steps:
        k = int(round(step.value / ours.dt))
        factor = float(np.interp(step.value, *zip(*PULSE.points, strict=True)))
        own = solve_thermal_stress(mesh, spec, {1: STEEL}, temperature=ours.temperatures[k], time=float(step.value))
        at = f"at {step.value:g} s"
        assert step.node_fields["displacement"][moved, 2] == pytest.approx(factor * 2.0e-5, rel=1e-9)
        assert_close(step.node_fields["displacement"], own.displacement, STRESS_TOL, what=f"displacement {at}")
        assert_close(step.node_fields["reaction_force"], own.reaction_force, STRESS_TOL, what=f"reaction force {at}")
        assert_close(step.elem_fields["stress_ip"], own.stress_ip, STRESS_TOL, what=f"stress_ip {at}")
    assert check(result, "force_balance").status == "pass"
    assert check(result, "quasi_static_response").status == "pass"


@pytest.mark.ccx
@pytest.mark.parametrize("history", [None, [(0.0, 0.5), (4.0, 1.0), (10.0, 0.75)]], ids=["no_amplitude", "starts_at_half"])
def test_a_load_that_is_there_from_time_zero_is_right_from_the_first_increment(history):
    """As it stands in the study such a load came out 5.3 % too large in the first result (measured on 2.24)."""
    mesh = box_mesh(**PLATE)
    amplitudes = [] if history is None else [Amplitude(name="held", points=history)]
    load = PressureLoad(faces=faces("x1"), magnitude=2.0e6, amplitude=None if history is None else "held")
    spec = transient_study("thermal_stress", supports=[Fixed(faces=faces("x0"))], amplitudes=amplitudes,
                           thermal=[FixedTemperature(faces=faces("x0"), temperature=350.0)],
                           transient={"duration": 10.0, "initial_increment": 2.0}, loads=[load])
    result = solve(spec, mesh, f"transient_step_load_{'plain' if history is None else 'history'}")
    assert [s.value for s in result.steps] == [2.0, 4.0, 6.0, 8.0, 10.0]
    unloaded = spec.model_copy(update={"loads": []})
    for step in result.steps:
        factor = 1.0 if history is None else float(np.interp(step.value, *zip(*history, strict=True)))
        temperature = step.node_fields["temperature"]
        full = solve_thermal_stress(mesh, spec.model_copy(update={"amplitudes": [], "loads": [
            load.model_copy(update={"amplitude": None})]}), {1: STEEL}, temperature=temperature).displacement
        without = solve_thermal_stress(mesh, unloaded, {1: STEEL}, temperature=temperature).displacement
        share = (full - without).ravel()
        fraction = float(share @ (step.node_fields["displacement"] - without).ravel() / (share @ share))
        print(f"[measured] fraction of the load in the result at {step.value:g} s: {fraction:.6f} (study: {factor:g})")
        assert fraction == pytest.approx(factor, abs=2e-4)
        assert float(step.node_fields["reaction_force"][:, 0].sum()) == pytest.approx(factor * 2.0e6 * 0.02, rel=1e-5)


@pytest.mark.ccx
def test_time_steps_near_the_structures_periods_are_flagged():
    """The mechanical part is dynamics: with 20 microsecond steps the bar vibrates, and the result says so."""
    mesh = box_mesh(**PLATE)
    spec = transient_study("thermal_stress", supports=[Fixed(faces=faces("x0"))], amplitudes=[],
                           thermal=[FixedTemperature(faces=faces("x0"), temperature=350.0)],
                           transient={"duration": 1.0e-4, "initial_increment": 2.0e-5},
                           loads=[PressureLoad(faces=faces("x1"), magnitude=2.0e6)])
    result = solve(spec, mesh, "transient_fast")
    warning = check(result, "quasi_static_response")
    print(f"[measured] kinetic over strain energy with 20 microsecond steps: {warning.value:.3f}")
    assert warning.status == "warn" and warning.value > 0.01 and "inertia" in warning.message
    assert check(result, "ccx_run").status == "pass" and len(result.steps) == 5


# ============================================================================ a closed form
CUBE = 0.02
FILM, T_HOT, T_AIR = 5.0, 400.0, 300.0
COOLING_TIME, COOLING_STEP = 2400.0, 12.0


def cooling_study(kind: str, **kw):
    """A 20 mm steel cube at 400 K in still air of 300 K: Biot number 3.3e-4, time constant about 2400 s."""
    every_face = FacesById(ids=sorted(BOX_FACES.values()))
    return study(kind, thermal_options={"transient": True, "initial_temperature": T_HOT}, reference_temperature=T_HOT,
                 transient={"duration": COOLING_TIME, "initial_increment": COOLING_STEP, "output_interval": 240.0},
                 thermal=[Convection(faces=every_face, coefficient=FILM, ambient_temperature=T_AIR)], **kw)


def lumped():
    ref = analytic.lumped_cooling(CUBE**3, 6.0 * CUBE**2, STEEL.density, STEEL.specific_heat, FILM, T_HOT, T_AIR,
                                  conductivity=STEEL.conductivity)
    assert ref["biot"] < 5e-4 and not ref.notes and 2350.0 < ref["time_constant"] < 2450.0
    return ref


@pytest.mark.ccx
def test_cooling_block_against_the_lumped_closed_form():
    mesh = box_mesh((CUBE, CUBE, CUBE), (2, 2, 2))
    result = solve(cooling_study("thermal"), mesh, "transient_lumped")
    ref = lumped()
    assert [s.value for s in result.steps] == pytest.approx([240.0 * k for k in range(1, 11)])
    worst = 0.0
    for step in result.steps:
        exact = float(ref["temperature"](step.value))
        worst = max(worst, float(np.abs(step.node_fields["temperature"] - exact).max()) / (T_HOT - T_AIR))
        assert not step.node_fields["reaction_heat"].any(), "no fixed temperature, so no reaction heat"
    print(f"[measured] cooling block against T_inf + (T_i - T_inf) exp(-t / tau): {worst:.2e} of the initial "
          f"difference (tolerance {LUMPED_TOL:.0e}); backward Euler alone is 9e-4 above the exponential")
    assert worst <= LUMPED_TOL
    # the discrete closed form of backward Euler removes the time error: what is left is the lumped assumption
    tau, dt = ref["time_constant"], COOLING_STEP
    last = result.steps[-1]
    discrete = T_AIR + (T_HOT - T_AIR) * (1.0 + dt / tau) ** -(last.value / dt)
    spread = float(np.abs(last.node_fields["temperature"] - discrete).max()) / (T_HOT - T_AIR)
    print(f"[measured] against T_inf + (T_i - T_inf) (1 + dt / tau)^-n at the end: {spread:.2e}")
    assert spread <= 5e-4
    assert result.summary["temperature_min"] > T_AIR and result.summary["temperature_max"] < T_HOT
    # with no fixed temperature the balance is the film heat against the stored heat
    balance = check(result, "heat_balance")
    assert balance.status == "pass" and result.summary["reaction_heat_total"] == 0.0
    assert result.summary["applied_heat_total"] == pytest.approx(result.summary["stored_heat_total"], rel=1e-5)
    assert result.summary["applied_heat_total"] < 0.0  # the block gives heat off


@pytest.mark.ccx
def test_cooling_block_shrinks_freely():
    """Held on three sliding faces the cube contracts by alpha (T - T_i) and stays free of stress."""
    mesh = box_mesh((CUBE, CUBE, CUBE), (2, 2, 2))
    result = solve(cooling_study("thermal_stress", supports=SLIDE), mesh, "transient_lumped_stress")
    ref = lumped()
    worst = stress = 0.0
    full = ALPHA * (T_HOT - T_AIR) * CUBE  # what a face moves when the cube has reached the air temperature
    for step in result.steps:
        change = float(ref["temperature"](step.value)) - T_HOT
        exact = ALPHA * change * mesh.nodes
        worst = max(worst, float(np.abs(step.node_fields["displacement"] - exact).max()) / full)
        restrained = STEEL.youngs_modulus * ALPHA * (T_HOT - T_AIR)  # the stress if the cube could not move at all
        stress = max(stress, float(np.abs(step.elem_fields["stress_ip"]).max()) / restrained)
        assert np.abs(step.node_fields["reaction_force"]).max() <= 1e-3 * restrained * CUBE**2
    print(f"[measured] free contraction against alpha (T(t) - T_i) x: {worst:.2e} of alpha (T_i - T_inf) a "
          f"(tolerance {LUMPED_TOL:.0e}); largest stress {stress:.2e} of the fully restrained value")
    assert worst <= LUMPED_TOL and stress <= 1e-3
    assert check(result, "quasi_static_response").status == "pass"


# ================================================================================ the conda build
@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_transient_on_the_conda_build(kind):
    """No JSON there: temperatures and reactions come with the 7 digits of the .dat file.

    Stated tolerances against the MultiSolver build: 2e-5 for the fields of a heat step (.dat 7 digits on a
    temperature rise of a sixth of the temperature, .frd 6 digits), ``STRESS_TOL`` for a temperature-displacement
    step, and ``STRESS_TOL`` for the reaction heat of both: it holds the stored heat, which is built from the
    difference of two temperature fields of 7 digits (measured 1.9e-5 and 2.3e-5).
    """
    mesh = box_mesh(**PLATE)
    extra = {} if kind == "thermal" else {"supports": [Fixed(faces=faces("x0"))],
                                          "loads": [PressureLoad(faces=faces("x1"), magnitude=2.0e6)]}
    spec = transient_study(kind, **extra)
    first = solve(spec, mesh, f"transient_{kind}_ms")
    second = solve(spec, mesh, f"transient_{kind}_conda", build="conda")
    assert second.provenance.backend == "ccx-conda" and second.steps[-1].meta["sources"]["temperature"] == "dat"
    assert [s.value for s in first.steps] == [s.value for s in second.steps]
    for a, b in zip(first.steps, second.steps, strict=True):
        for name in a.node_fields:
            tolerance = 2e-5 if kind == "thermal" and name != "reaction_heat" else STRESS_TOL
            scale = float(np.abs(a.node_fields[name] - (T_START if name == "temperature" else 0.0)).max())
            assert_close(b.node_fields[name], a.node_fields[name], tolerance, scale=scale,
                         what=f"conda against MultiSolver, {name} at {a.value:g} s")
    assert check(second, "heat_balance").status == "pass"
    assert THREADS == second.provenance.model_extra["threads"]
