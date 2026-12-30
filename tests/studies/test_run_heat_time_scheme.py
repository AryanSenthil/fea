"""Transient thermal and thermal stress studies with ``solver.extra["heat_time_scheme"]`` through ``run_study``.

The scheme itself is tested against closed forms in ``tests/fem/test_thermal_bdf2.py``. Here: the option reaches the
solvers, the result says which scheme ran, a scheme that is not built is refused by name, a run can be cancelled, and
the heat balance of the last step is made on every run, also on one too long to keep all its steps.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fea.core.errors import InputError, JobCancelled, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.study import (
    Amplitude,
    Convection,
    FixedTemperature,
    Frictionless,
    InternalHeat,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.results.query import result_summary
from fea.studies import extras, inhouse, inhouse_thermal
from fea.studies.run import run_study, supported

ALL = ("x0", "x1", "y0", "y1", "z0", "z1")
BDF2_NOTE = "integrated in time with BDF2, second order"


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(kind: str, material: Material, *, duration: float, first: float, interval: float | None = None,
          extra: dict | None = None, start: float = 293.15, **kw) -> StudySpec:
    return StudySpec(
        name="time scheme", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)],
        thermal_options=ThermalOptions(transient=True, initial_temperature=start), reference_temperature=293.15,
        transient=TransientOptions(duration=duration, initial_increment=first, output_interval=interval),
        solver=SolverOptions(extra=extra or {}), **kw)


def check(result, name: str):
    found = [c for c in result.checks if c.name == name]
    assert len(found) == 1, [c.name for c in result.checks]
    return found[0]


def test_the_option_is_declared_once_and_agrees():
    default = inhouse.EXTRA_DEFAULTS["heat_time_scheme"]
    assert default == inhouse.HEAT_TIME_SCHEME == thermal.BACKWARD_EULER == extras.LINEAR_OPTIONS["heat_time_scheme"][0]
    assert all(f"'{name}'" in extras.LINEAR_OPTIONS["heat_time_scheme"][1] for name in thermal.TIME_SCHEMES)
    for kind, read in (("thermal", True), ("thermal_stress", True), ("static", False), ("modal", False)):
        assert ("heat_time_scheme" in extras.keys_read("linear", kind)) is read
    assert inhouse.option_problem("heat_time_scheme", "bdf2") == "" and inhouse.option_problem("heat_time_scheme", "any name") == ""
    assert inhouse.option_problem("heat_time_scheme", 2) == "solver.extra['heat_time_scheme'] must be a name (text), got 2"


# ----------------------------------------------------------------- thermal
A, H_FILM, T_AIR, T_HOT = 0.01, 10.0, 300.0, 400.0
COPPER = Material(name="copper", youngs_modulus=110e9, poisson_ratio=0.34, density=8960.0, conductivity=400.0, specific_heat=385.0,
                  thermal_expansion=17e-6)
TAU = 8960.0 * 385.0 * A**3 / (H_FILM * 6 * A * A)
E, NU, ALPHA, RHO, C_P, K_COND = 210e9, 0.3, 12e-6, 7850.0, 460.0, 50.0
STEEL = Material(name="metal", youngs_modulus=E, poisson_ratio=NU, density=RHO, thermal_expansion=ALPHA, conductivity=K_COND,
                 specific_heat=C_P)


@pytest.fixture(scope="module")
def block():
    return box_mesh((A, A, A), (2, 2, 2))


def cooling(**kw) -> StudySpec:
    kw.setdefault("duration", TAU)
    kw.setdefault("first", TAU / 10)
    return study("thermal", COPPER, start=T_HOT,
                 thermal=[Convection(faces=faces(*ALL), coefficient=H_FILM, ambient_temperature=T_AIR)], **kw)


def test_a_cooling_block_with_bdf2_and_what_the_result_says(block):
    """T - Ta = (T0 - Ta) exp(-t / tau) at t = tau with 10 and 20 equal steps: the error falls by four, by two without the option."""
    errors = {}
    for scheme in (None, "backward_euler", "bdf2"):
        for n in (10, 20):
            extra = {} if scheme is None else {"heat_time_scheme": scheme}
            result = run_study(block, cooling(first=TAU / n, extra=extra), {1: COPPER}, confidence=False)
            assert [s.value for s in result.steps] == pytest.approx([TAU / n * k for k in range(n + 1)], rel=1e-12)
            end = result.steps[-1].node_fields["temperature"]
            errors[scheme, n] = float(np.abs((end - T_AIR) / (T_HOT - T_AIR) - np.exp(-1.0)).max())
            timed = result.provenance.model_extra["transient"]
            said = [note for note in result.provenance.notes if BDF2_NOTE in note]
            assert check(result, "thermal_balance").status == "pass" and result.summary["heat_imbalance_relative"] < 1e-9
            stated = [a.text for a in result.assumptions if "heat_time_scheme" in a.text]
            assert len(stated) == (scheme == "bdf2") and all("is 'bdf2'" in text for text in stated)  # the assumptions name it
            if scheme == "bdf2":
                assert result.summary["time_scheme"] == "bdf2" and timed["scheme"] == "bdf2" and timed["start_steps"] == 2
                assert result.provenance.options["heat_time_scheme"] == "bdf2"
                assert len(said) == 1 and "can pass the value it is heading for" in said[0] and "0.8 %" in said[0] and "2.2 %" in said[0]
                # the order is not claimed across a jump of a power between two step ends, and the two figures are
                # said to be those of one part, with what fields gave (tests/fem/test_thermal_bdf2.py measures them)
                assert "falls by four when the time step is halved, as long as no power jumps between two step ends" in said[0]
                assert "the error is first order there" in said[0] and "Those are the figures of one such part" in said[0]
                assert all(figure in said[0] for figure in ("1.0 %", "1.2 %", "1.4 %"))
            else:  # the default: nothing new in the summary or the notes
                assert "time_scheme" not in result.summary and timed["scheme"] == "backward_euler" and not said
                assert result.provenance.options["heat_time_scheme"] == "backward_euler"
            json.dumps(result.summary, allow_nan=False)
    print(f"[measured] error at one time constant: { {key: f'{value:.3e}' for key, value in errors.items()} }")
    for n in (10, 20):  # naming the default is the default, number for number
        assert errors[None, n] == errors["backward_euler", n]
    # measured: backward Euler 1.770e-2 and 9.049e-3; BDF2 3.580e-3 and 8.974e-4
    assert errors[None, 10] / errors[None, 20] == pytest.approx(1.96, rel=0.03)
    assert errors["bdf2", 10] / errors["bdf2", 20] == pytest.approx(3.99, rel=0.05)
    assert errors["bdf2", 20] < 1e-3 < errors[None, 20]


@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_with_a_step_that_adapts_bdf2_takes_fewer_steps_and_the_notes_name_the_order(block, kind):
    """Both kinds of study hand the scheme to the note of the step that adapts (each has its own call for it)."""
    more = {"supports": [Frictionless(faces=faces(*ALL))]} if kind == "thermal_stress" else {}
    found = {}
    for scheme in ("backward_euler", "bdf2"):
        spec = study(kind, COPPER, duration=6 * TAU, first=TAU / 10, interval=TAU / 2, start=T_HOT,
                     extra={"adaptive_time_step": True, "heat_time_scheme": scheme},
                     thermal=[Convection(faces=faces(*ALL), coefficient=H_FILM, ambient_temperature=T_AIR)], **more)
        result = run_study(block, spec, {1: COPPER}, confidence=False)
        assert [s.value for s in result.steps] == pytest.approx([TAU / 2 * k for k in range(13)], rel=1e-12)
        worst = max(float(np.abs(s.node_fields["temperature"] - (T_AIR + (T_HOT - T_AIR) * np.exp(-s.value / TAU))).max())
                    for s in result.steps) / (T_HOT - T_AIR)
        found[scheme] = (result.summary["n_steps"], worst)
        adapts = [note for note in result.provenance.notes if "the time step adapts" in note]
        assert len(adapts) == 1 and result.summary["adaptive_time_step"] and check(result, "thermal_balance").status == "pass"
        if scheme == "bdf2":
            assert adapts[0].endswith("the scheme is BDF2, second order, so a tighter tolerance costs steps as the cube root does")
            assert result.summary["time_scheme"] == "bdf2" and result.provenance.model_extra["transient"]["scheme"] == "bdf2"
            assert sum(BDF2_NOTE in note for note in result.provenance.notes) == 1
        else:
            assert adapts[0].endswith("the scheme is backward Euler, first order, so a tighter tolerance costs steps as the square root does")
            assert "time_scheme" not in result.summary
    print(f"[measured] {kind}: steps and worst error at the stored times: {found}")
    # measured, both kinds: backward Euler 117 steps with 4.7e-3, BDF2 42 steps with 1.2e-3
    assert found["bdf2"][0] < 0.6 * found["backward_euler"][0] and found["bdf2"][1] < 0.5 * found["backward_euler"][1]
    assert found["bdf2"][1] < 3e-3


@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_a_scheme_that_is_not_built_is_refused_by_name(block, kind):
    more = {"supports": [Frictionless(faces=faces(*ALL))]} if kind == "thermal_stress" else {}
    conditions = [Convection(faces=faces(*ALL), coefficient=H_FILM, ambient_temperature=T_AIR)]
    seen = []
    for name in ("crank_nicolson", "explicit", "BDF2"):
        spec = study(kind, COPPER, duration=TAU, first=TAU / 10, start=T_HOT, thermal=conditions, extra={"heat_time_scheme": name}, **more)
        with pytest.raises(NotSupportedError) as refused:
            run_study(block, spec, {1: COPPER}, confidence=False, progress=lambda fraction, message: seen.append(message))
        assert refused.value.code == "heat_time_scheme" and f"'{name}'" in refused.value.message
        assert "'backward_euler'" in refused.value.hint and "'bdf2'" in refused.value.hint
    assert not any("time stepping" in message for message in seen)  # refused before the first step
    spec = study(kind, COPPER, duration=TAU, first=TAU / 10, start=T_HOT, thermal=conditions, extra={"heat_time_scheme": 2}, **more)
    with pytest.raises(InputError) as bad:
        run_study(block, spec, {1: COPPER}, confidence=False)
    assert bad.value.code == "bad_option" and "heat_time_scheme" in str(bad.value)
    # the explicit heat scheme of the study's own field stays refused, in words that are true of what is built
    spec = study(kind, COPPER, duration=TAU, first=TAU / 10, start=T_HOT, thermal=conditions, **more)
    spec = spec.model_copy(update={"transient": spec.transient.model_copy(update={"scheme": "explicit"})})
    with pytest.raises(NotSupportedError) as explicit:
        run_study(block, spec, {1: COPPER}, confidence=False, backend="inhouse")
    assert explicit.value.code == "explicit_thermal"
    assert explicit.value.message == "transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)"
    # and the check before the run says the same of what is built
    from fea.studies.preflight import check_study

    said = [c.message for c in check_study(spec, mesh=block) if c.status == "fail" and c.subject == "transient.scheme"]
    assert said == ["The transient thermal study asks for the explicit scheme. Heat conduction is stepped with an implicit scheme only "
                    "(backward Euler, or BDF2 in-house), so both solvers refuse it."]


@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_a_scheme_the_run_would_refuse_is_refused_when_the_engines_are_asked(block, kind):
    """``supported`` is what the check before a run and the study command ask: it has to say no where the run says no.

    It said yes to a name that is not built and to a value that is no name, and the run then stopped. A study that is
    not in time does not read the option, and neither does a thermal stress study that is given its temperatures.
    """
    more = {"supports": [Frictionless(faces=faces(*ALL))]} if kind == "thermal_stress" else {}
    conditions = [Convection(faces=faces(*ALL), coefficient=H_FILM, ambient_temperature=T_AIR)]

    def cell(value, **changes):
        spec = study(kind, COPPER, duration=TAU, first=TAU / 10, start=T_HOT, thermal=conditions, extra={"heat_time_scheme": value}, **more)
        if changes:
            spec = spec.model_copy(update=changes)
        return spec, supported(spec, block, {1: COPPER})[kind]["inhouse"]

    for name in thermal.TIME_SCHEMES:
        assert cell(name)[1].status == "yes"
    for name in ("crank_nicolson", "BDF2", ""):
        spec, found = cell(name)
        assert found.status == "no" and found.code == "heat_time_scheme" and not found.setup_error
        assert found.reason == f"the time scheme '{name}' is not built for heat conduction"
        assert found.hint == "the schemes are 'backward_euler' (first order) and 'bdf2' (second order)"
        with pytest.raises(NotSupportedError) as refused:  # the run says no in the same words
            run_study(block, spec, {1: COPPER}, confidence=False)
        assert refused.value.code == found.code and found.reason in refused.value.message and refused.value.hint == found.hint
    for value in (2, None, True):
        spec, found = cell(value)
        assert found.status == "no" and found.code == "bad_option" and found.setup_error
        assert found.reason == inhouse.option_problem("heat_time_scheme", value) != ""
        with pytest.raises(InputError) as bad:
            run_study(block, spec, {1: COPPER}, confidence=False)
        assert bad.value.code == "bad_option" and found.reason in bad.value.message
    # a study that is not in time does not read the option: the run takes it, and so does the answer
    spec, found = cell("crank_nicolson", thermal_options=ThermalOptions(transient=False, initial_temperature=T_HOT), transient=None)
    assert found.status == "yes"
    assert run_study(block, spec.model_copy(update={"thermal": [*conditions, FixedTemperature(faces=faces("x0"), temperature=T_HOT)]}),
                     {1: COPPER}, confidence=False).steps
    assert supported()[kind]["inhouse"].status == "yes"  # asked without a study
    if kind == "thermal_stress":  # given its temperatures the study is one static solve, whatever the option names
        spec, _ = cell("crank_nicolson")
        given = run_study(block, spec, {1: COPPER}, confidence=False, temperature=np.full(block.n_nodes, 350.0))
        assert given.summary["temperature_source"] == "given" and len(given.steps) == 1


def test_the_check_before_a_run_names_the_option_where_it_does_nothing(block):
    """CalculiX integrates the temperatures with backward Euler and does not read the key: that is said, not passed over."""
    from fea.studies.preflight import check_study

    def said(spec: StudySpec) -> dict[str, str]:
        return {c.subject: c.message for c in check_study(spec, mesh=block) if c.name == "setting_not_used" and c.status != "pass"}

    own = cooling(extra={"heat_time_scheme": "bdf2"})
    assert "solver.extra.heat_time_scheme" not in said(own)
    other = said(own.model_copy(update={"solver": SolverOptions(backend="ccx", extra={"heat_time_scheme": "bdf2"})}))
    assert "is not used" in other["solver.extra.heat_time_scheme"] and "CalculiX" in other["solver.extra.heat_time_scheme"]


@pytest.mark.parametrize("extra", [{"heat_time_scheme": "bdf2"}, {"heat_time_scheme": "bdf2", "adaptive_time_step": True}])
def test_a_run_with_bdf2_can_be_cancelled_between_its_time_steps(block, monkeypatch, extra):
    """The linear solve of every step asks whether the run was stopped (at most every ``CANCEL_POLL_SECONDS``: always, here)."""
    monkeypatch.setattr(inhouse, "CANCEL_POLL_SECONDS", 0.0)
    seen, asked = [], []

    def cancel() -> bool:
        asked.append(any("time stepping" in message for message in seen))
        return sum(asked) > 5  # the sixth time it is asked from inside the time stepping

    with pytest.raises(JobCancelled) as caught:
        run_study(block, cooling(first=TAU / 400, extra=extra), {1: COPPER}, confidence=False, cancel=cancel,
                  progress=lambda fraction, message: seen.append(message))
    assert caught.value.code == "cancelled" and sum(asked) == 6
    assert not any("recovering" in message for message in seen)  # stopped among the first of 400 steps


# ----------------------------------------------------------------- the heat balance of the end, whatever was kept
@pytest.mark.parametrize("scheme", ["backward_euler", "bdf2"])
@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_the_heat_balance_of_the_end_is_made_on_a_run_too_long_to_keep_every_step(monkeypatch, kind, scheme):
    """Above ``TRANSIENT_HISTORY_VALUES`` only the stored times are kept; the step before the last is then not among them.

    The balance of the last step used to be left out there. It is made now, from the rate the time stepping keeps, and
    gives the numbers of the run that keeps every step. A steel bar with one end held hot and a film on the other, 48
    steps of 5 s stored every 60 s: at the end it still warms, so the stored heat is part of the balance.
    """
    mesh = box_mesh((0.1, 0.02, 0.02), (16, 1, 1))
    more = {"supports": [Frictionless(faces=faces(*ALL))]} if kind == "thermal_stress" else {}
    spec = study(kind, STEEL, duration=240.0, first=5.0, interval=60.0, extra={"heat_time_scheme": scheme},
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=400.0),
                          Convection(faces=faces("x1"), coefficient=200.0, ambient_temperature=280.0)], **more)
    kept = run_study(mesh, spec, {1: STEEL}, confidence=False)
    monkeypatch.setattr(inhouse_thermal, "TRANSIENT_HISTORY_VALUES", 10 * mesh.n_nodes)  # 49 time levels do not fit
    long = run_study(mesh, spec, {1: STEEL}, confidence=False)
    assert [s.value for s in long.steps] == pytest.approx([60.0 * k for k in range(5)], rel=1e-12) == [s.value for s in kept.steps]
    for result in (kept, long):
        balance = check(result, "thermal_balance")
        assert balance.status == "pass" and "was not made" not in balance.message
        assert result.summary["heat_imbalance_relative"] < 1e-9
        assert result.summary["heat_stored_rate"] > 0.2 * result.summary["heat_in"] > 0.0  # most of what comes in is still stored
    print(f"[measured] {kind}, {scheme}: heat in {long.summary['heat_in']:.4f} W, stored {long.summary['heat_stored_rate']:.4f} W, "
          f"balance closes to {long.summary['heat_imbalance_relative']:.1e}")
    for key in ("heat_in", "heat_out", "heat_stored_rate"):
        assert long.summary[key] == pytest.approx(kept.summary[key], rel=1e-12)
    assert np.array_equal(long.steps[-1].node_fields["temperature"], kept.steps[-1].node_fields["temperature"])
    assert check(long, "thermal_balance").message == check(kept, "thermal_balance").message


@pytest.mark.parametrize("scheme", ["backward_euler", "bdf2"])
@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_the_heat_balance_of_a_run_that_ends_on_a_jump_of_a_power_is_made_with_the_power_its_last_step_took(block, kind, scheme):
    """A block in air is heated with 1 W, 2 W from half the run on, and the power is gone at the very end of the run.

    Both jumps are step ends. A BDF2 step that ends on a jump takes the power from before it, so the heat balance of
    the end is made with the 2 W, and closes. (Made with the power after the jump, none, it would be off by what the
    2 W are of the flows.) Backward Euler takes the power after the jump, as it always did: nothing comes in at the end.
    """
    more = {"supports": [Frictionless(faces=faces(*ALL))]} if kind == "thermal_stress" else {}
    spec = study(kind, COPPER, duration=TAU, first=TAU / 10, start=T_AIR, extra={"heat_time_scheme": scheme},
                 thermal=[Convection(faces=faces(*ALL), coefficient=H_FILM, ambient_temperature=T_AIR),
                          InternalHeat(bodies=BodiesById(ids=[1]), power=2.0, amplitude="on")],
                 amplitudes=[Amplitude(name="on", points=[(0.0, 0.5), (TAU / 2, 0.5), (TAU / 2, 1.0), (TAU, 1.0), (TAU, 0.0)])], **more)
    result = run_study(block, spec, {1: COPPER}, confidence=False)
    summary, timed = result.summary, result.provenance.model_extra["transient"]
    print(f"[measured] {kind}, {scheme}: heat in {summary['heat_in']:.6f} W, out {summary['heat_out']:.6f} W, stored "
          f"{summary['heat_stored_rate']:.6f} W, balance closes to {summary['heat_imbalance_relative']:.1e}")
    assert check(result, "thermal_balance").status == "pass" and summary["heat_imbalance_relative"] < 1.5e-10  # measured 7.7e-12, 1.2e-11
    on_jump = {5: TAU / 2, 10: TAU} if scheme == "bdf2" else {}  # the steps that took the powers from before a jump say so
    assert [step.meta.get(thermal.POWERS_BEFORE_JUMP) for step in result.steps] == [on_jump.get(k) for k in range(11)]
    if scheme == "bdf2":
        assert summary["heat_in"] == pytest.approx(2.0, rel=1e-9) and summary["heat_stored_rate"] > 0.5  # still warming
        assert timed["restarts"] == 1  # after the jump at half the run; no step follows the one at the end
    else:
        assert summary["heat_in"] == pytest.approx(0.0, abs=1e-9) and summary["heat_stored_rate"] < -0.3  # the power is gone: it cools
        assert "restarts" not in timed
    # the summary of the stored result works the powers out again from the study and the step: it has to take the
    # same side of the jump as the step did, or the heat it calls stored is off by the jump (1 W at half the run, 2 W
    # at the end). For the last step the engine's own balance says what is stored.
    rows = result_summary(result, block, {1: COPPER})["steps"]
    source = [next(c["heat_in"] for c in row["heat_balance"]["conditions"] if c["kind"] == "internal_heat") for row in rows[1:]]
    assert source == pytest.approx([1.0] * 5 + [2.0] * 5 if scheme == "bdf2" else [1.0] * 4 + [2.0] * 5 + [0.0], abs=1e-12)
    assert rows[-1]["heat_balance"]["stored"] == pytest.approx(summary["heat_stored_rate"], rel=1e-9)
    C = thermal.assemble_capacity(block, {1: COPPER})
    T = [step.node_fields["temperature"] for step in result.steps]
    half = (3 * T[5] - 4 * T[4] + T[3]) / (2 * TAU / 10) if scheme == "bdf2" else (T[5] - T[4]) / (TAU / 10)
    assert rows[5]["heat_balance"]["stored"] == pytest.approx(float((C @ half).sum()), rel=1e-9)  # measured 0.613390 W and 1.530027 W


# ----------------------------------------------------------------- thermal stress


def slab_mean(fourier: float, terms: int = 400) -> float:
    """Mean of (T - T0) / (T1 - T0) in a slab with one face held at T1 from t = 0 and the other insulated."""
    n = 2 * np.arange(terms) + 1
    return float(1.0 - (8.0 / (np.pi * n) ** 2 * np.exp(-(n * np.pi / 2) ** 2 * fourier)).sum())


def test_a_wall_held_hot_loads_a_blocked_bar_with_bdf2():
    """sigma = -E alpha (mean T - T_ref) / (1 - 2 nu), with the mean from the series of a slab, at 60, 120, 180 and 240 s.

    Equal steps of 5 s: with BDF2 the stress is several times closer to the series than with backward Euler.
    """
    L, hot, start, duration = 0.1, 400.0, 293.15, 240.0
    mesh = box_mesh((L, 0.02, 0.02), (16, 1, 1))
    diffusivity = K_COND / (RHO * C_P)
    conditions = dict(supports=[Frictionless(faces=faces(*ALL))], thermal=[FixedTemperature(faces=faces("x0"), temperature=hot)])
    worst = {}
    for scheme in ("backward_euler", "bdf2"):
        spec = study("thermal_stress", STEEL, duration=duration, first=5.0, interval=60.0, start=start,
                     extra={"heat_time_scheme": scheme}, **conditions)
        result = run_study(mesh, spec, {1: STEEL}, confidence=False)
        assert [s.value for s in result.steps] == pytest.approx([60.0 * k for k in range(5)])
        off = 0.0
        for step in result.steps[1:]:
            mean = start + (hot - start) * slab_mean(diffusivity * step.value / L**2)
            want = -E * ALPHA * (mean - 293.15) / (1 - 2 * NU)
            wall = step.node_fields["reaction_force"][mesh.face_nodes(BOX_FACES["x0"]), 0].sum() / 0.02**2
            off = max(off, abs(-wall - want) / (E * ALPHA * (hot - start) / (1 - 2 * NU)))
        worst[scheme] = off
        timed = result.provenance.model_extra["transient"]
        assert timed["scheme"] == scheme and result.summary["response"] == "static" and check(result, "thermal_balance").status == "pass"
        assert (result.summary.get("time_scheme") == "bdf2") is (scheme == "bdf2")
        assert any(BDF2_NOTE in note for note in result.provenance.notes) is (scheme == "bdf2")
    print(f"[measured] axial stress against the series, worst of 4 times: {worst}")
    # measured: backward Euler 3.4e-3, BDF2 4.2e-4
    assert worst["bdf2"] < 1e-3 and worst["bdf2"] < 0.2 * worst["backward_euler"]
