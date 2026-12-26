"""Frequencies of a loaded part in CalculiX: a static step, then ``*FREQUENCY`` in a ``*STEP, PERTURBATION``.

The frequencies are compared with the program's own matrices on the same mesh, which the closed forms of
``tests/fem/test_prestress.py`` hold. CalculiX takes the stress on the deformed shape and the program on the undeformed
one, so the loads are small. Beyond the buckling load CalculiX goes on without a word; the tests of the second group
hold what ``fea.ccx.solve`` does about it.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
from test_solve_linear import THREADS, run_dir

from fea.ccx import run_ccx_study
from fea.ccx import solve as solve_module
from fea.ccx.steps_linear import build_steps
from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    NonlinearOptions,
    PressureLoad,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import box_mesh
from fea.solvers import prestress as stability

sys.path.append(str(Path(__file__).resolve().parents[1] / "fem"))  # the loaded parts of the closed forms

from loaded_parts import EULER, PLAIN, STEEL, Loaded, faces, loaded_study, pinned_beam, pulled_beam  # noqa: E402

#: CalculiX against the program, every mode compared. Measured: see the printed numbers.
RTOL = 5e-5
#: The same with a prescribed displacement, whose stress goes with a visible change of shape.
MOVED_RTOL = 5e-4
CANTILEVER = box_mesh((0.4, 0.04, 0.02), (16, 3, 2))
CLAMP = Fixed(faces=faces("x0"))


def solve(mesh, study, name, material=PLAIN):
    return run_ccx_study(mesh, study, {1: material}, workdir=run_dir(f"prestress_{name}"), threads=THREADS, keep_files=False)


def frequencies(result) -> np.ndarray:
    return np.array([step.value for step in result.steps if step.kind == "mode"])


def named(result, name):
    return next(check for check in result.checks if check.name == name)


def beam(load, *, elements=25, across=(1, 1), **modal):
    """The pinned beam under ``load`` times its Euler load, positive in tension."""
    return pinned_beam(load * EULER, elements, across, modal={"n_modes": 4, **modal})


# -------------------------------------------------------------------------------- against the program
@pytest.mark.ccx
@pytest.mark.parametrize("load", [2.0, -0.5])
def test_the_pinned_beam_in_tension_and_compression(load):
    mesh, study = beam(load, across=(2, 2))
    result, own = solve(mesh, study, f"pinned_{load:g}"), Loaded(mesh, study)
    error = abs(frequencies(result) / own.modes(4).frequencies - 1.0).max()
    print(f"[measured] N/Ncr {load:g}: {error:.1e} (limit {RTOL:g})")
    assert error <= RTOL
    assert abs(own.modes(1).frequencies[0] / own.unloaded(1).frequencies[0] - 1.0) > 0.2  # the load counts


SMALL_LOADS = {
    "axial": ForceLoad(faces=faces("x1"), vector=(2000.0, 0.0, 0.0)),
    "bending": ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -20.0)),
    "pressure on the end": PressureLoad(faces=faces("x1"), magnitude=2e6),
    "pressure on the top": PressureLoad(faces=faces("z1"), magnitude=2e4),
}


@pytest.mark.ccx
@pytest.mark.parametrize("name", SMALL_LOADS)
def test_a_cantilever_under_small_loads(name):
    """Steel, five modes. The pressures check the load stiffness: CalculiX lets a pressure follow the surface."""
    study = loaded_study([CLAMP], [SMALL_LOADS[name]], material=STEEL, modal={"n_modes": 5})
    result, own = solve(CANTILEVER, study, name.replace(" ", "_"), STEEL), Loaded(CANTILEVER, study)
    ours, still = own.modes(5).frequencies, own.unloaded(5).frequencies
    error, change = abs(frequencies(result) / ours - 1.0).max(), abs(ours / still - 1.0).max()
    print(f"[measured] {name}: {error:.1e} (limit {RTOL:g}); the load changes a frequency by {change:.1e}")
    assert error <= RTOL
    if name == "pressure on the end":  # a dead pressure would be far outside
        dead = Loaded(CANTILEVER, study, pressure="dead").modes(5).frequencies
        assert abs(frequencies(result) / dead - 1.0).max() > 100 * RTOL
        assert any("pressures follow the surface" in note for note in result.provenance.notes)


@pytest.mark.ccx
def test_a_beam_pulled_by_a_prescribed_displacement():
    mesh, study = pulled_beam(0.2e-3, modal={"n_modes": 4})
    error = abs(frequencies(solve(mesh, study, "pulled")) / Loaded(mesh, study).modes(4).frequencies - 1.0)
    print(f"[measured] pulled by 0.2 mm: {error.max():.1e}, first mode {error[0]:.1e} (limit {MOVED_RTOL:g})")
    assert error.max() <= MOVED_RTOL


@pytest.mark.ccx
def test_what_comes_back(caplog):
    """The static state with its fields and balance, then the modes as in every modal study: shapes only."""
    mesh, study = beam(-0.5)
    with caplog.at_level(logging.WARNING):
        result = solve(mesh, study, "contents")
    assert [step.kind for step in result.steps] == ["static"] + ["mode"] * 4 and [step.index for step in result.steps] == list(range(5))
    static, *modes = result.steps
    assert "stress" in static.node_fields and "stress_ip" in static.elem_fields
    assert static.elem_fields["stress_ip"][..., 0] == pytest.approx(-0.5 * EULER / 6e-4, rel=1e-5)
    assert all(set(mode.node_fields) == {"displacement"} and not mode.elem_fields for mode in modes)
    assert named(result, "force_balance").status == "pass"
    check = named(result, "prestress_stable")
    assert check.status == "pass" and check.details == {"counted_by": "mumps"}
    assert result.provenance.deck_steps == ["*STATIC", "*FREQUENCY"]
    assert "loads_ignored" not in [c.name for c in result.checks] and "are ignored" not in caplog.text
    assert any("linear static solve" in note for note in result.provenance.notes)
    assert result.summary["frequencies_hz"] == [mode.value for mode in modes]


# ------------------------------------------------------------------------------- beyond the buckling load
@pytest.mark.ccx
@pytest.mark.parametrize("load, bounds", [(1.05, {}), (1.05, {"min_frequency": 10.0}), (1.05, {"max_frequency": 5000.0}),
                                          (30.0, {"min_frequency": 10.0})])
def test_a_buckled_state_is_refused_whatever_the_bounds(load, bounds):
    """With a bound CalculiX itself leaves the negative eigenvalue out: 51.28 Hz first, or no mode at all at 30 times the load."""
    mesh, study = beam(-load, **bounds)
    with pytest.raises(SolverError) as raised:
        solve(mesh, study, "buckled")
    assert raised.value.code == "prestress_beyond_buckling" and "buckling study" in raised.value.hint


@pytest.mark.ccx
def test_a_buckled_state_is_refused_when_calculix_does_not_find_the_unstable_mode(monkeypatch):
    """CalculiX finds the modes nearest to zero, on both sides. At 1.9 times the buckling load the mode in the other plane
    is nearer than the unstable one, so with one mode asked for its table holds a healthy 27.5 Hz and nothing else."""
    mesh, study = beam(-1.9, across=(2, 2), n_modes=1)
    with pytest.raises(SolverError) as raised:
        solve(mesh, study, "missed")
    assert raised.value.code == "prestress_beyond_buckling" and raised.value.details["negative_pivots"] == 1

    monkeypatch.setattr(stability, "COUNTING_SOLVERS", ())  # nobody counts: the result says what was not checked
    result = solve(mesh, study, "missed")
    check = named(result, "prestress_stable")
    print(f"[measured] CalculiX alone: {frequencies(result)[0]:.4f} Hz")
    assert frequencies(result) == pytest.approx([27.53], abs=0.05)
    assert check.status == "warn" and "not fully checked" in check.message and check.details["ruled_out_to_hz"] == pytest.approx(27.53, abs=0.05)


@pytest.mark.ccx
def test_the_bounds_are_applied_after_the_check_and_the_modes_keep_their_numbers():
    everything = solve(*beam(-0.5), "all")
    values = frequencies(everything)
    split = 0.5 * (values[1] + values[2])
    above, below = solve(*beam(-0.5, min_frequency=split), "above"), solve(*beam(-0.5, max_frequency=split), "below")
    assert frequencies(above).tolist() == values[2:].tolist() and frequencies(below).tolist() == values[:2].tolist()
    assert [s.meta["mode"] for s in above.steps if s.kind == "mode"] == [3, 4] and [s.index for s in above.steps] == [0, 1, 2]
    assert named(above, "modes_below_lower_bound").details["below_the_bound"] == 2
    parts = [r.summary["effective_mass_fraction"]["z"] for r in (above, below, everything)]
    assert parts[0] + parts[1] == pytest.approx(parts[2], rel=1e-5)  # the mass of the modes that are there
    for bounds, words in (({"min_frequency": 1e5}, "at or above 100000 Hz"), ({"max_frequency": 1.0}, "at or below 1 Hz")):
        with pytest.raises(SolverError) as raised:
            solve(*beam(-0.5, **bounds), "none")
        assert raised.value.code == "ccx_no_mode_in_range" and words in raised.value.message
        assert next(iter(bounds)) in raised.value.hint


# ------------------------------------------------------------------------------------------------ the deck
PULL = ForceLoad(faces=faces("x1"), vector=(1e3, 0.0, -50.0))
#: First 16 digits of the SHA-256 of the step text the writer gave before pre-stress was added to it.
TEXT_BEFORE = {
    "modal": ("92cc617e727fda65", "modal", {"supports": [CLAMP]}),
    "free": ("5383ce97da02c742", "modal", {"modal": {"n_modes": 8}}),
    "loads": ("c6d1cc3f27824ee8", "modal", {"supports": [CLAMP, Displacement(faces=faces("x1"), ux=1e-5)],
                                            "loads": [PULL, PressureLoad(faces=faces("z1"), magnitude=1e5)]}),
    "lower bound": ("7a553dab437f0fda", "modal", {"supports": [CLAMP], "loads": [PULL], "modal": {"n_modes": 4, "min_frequency": 150.0}}),
    "band": ("6c63678d7912b639", "modal", {"supports": [CLAMP], "modal": {"n_modes": 4, "min_frequency": 150.0, "max_frequency": 800.0}}),
    "upper bound": ("15a0c95c189fc566", "modal", {"supports": [CLAMP], "modal": {"n_modes": 4, "max_frequency": 800.0},
                                                  "solver": {"extra": {"ccx_frequency_storage": True}}}),
    "static": ("9061ff76663c191c", "static", {"supports": [CLAMP], "loads": [PULL, PressureLoad(faces=faces("z1"), magnitude=1e5)]}),
    "buckling": ("a95e64ea5cc630e1", "buckling", {"supports": [CLAMP], "loads": [PULL]}),
}


@pytest.mark.parametrize("name", TEXT_BEFORE)
def test_the_deck_of_every_other_study_is_what_it_was(name):
    digest, kind, fields = TEXT_BEFORE[name]
    study = StudySpec(name="t", type=kind, materials=loaded_study([]).materials, **fields)
    mesh = box_mesh((0.4, 0.04, 0.02), (4, 2, 1))
    text = build_steps(study, mesh, {1: STEEL})
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest
    if kind == "modal":  # the field there and off is the same as no field
        off = loaded_study(study.supports, study.loads, prestress=False, modal=study.modal.model_dump(), solver=study.solver)
        assert build_steps(off, mesh, {1: STEEL}) == text


def test_the_deck_of_a_loaded_part():
    mesh, study = beam(1.0, elements=2, min_frequency=10.0, max_frequency=500.0)
    first, second = build_steps(study, mesh, {1: PLAIN}).split("*STEP, PERTURBATION\n")
    assert first.startswith("*STEP\n*STATIC\n") and "*CLOAD" in first and first.count("*END STEP") == 1
    assert second.startswith("*FREQUENCY\n4\n") and "*CLOAD" not in second and "*BOUNDARY" in second  # no bounds on the card
    assert solve_module._plan(study, mesh, {1: PLAIN}).steps[1].procedure == "*FREQUENCY"
    moved = build_steps(pulled_beam(1e-4, elements=2)[1], box_mesh((1.0, 0.03, 0.02), (2, 2, 2)), {1: PLAIN})
    static, modes = moved.split("*STEP, PERTURBATION\n")
    assert "0.0001" in static and "0.0001" not in modes  # the part vibrates about the moved state


# ------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("changes, code", [
    ({"loads": [TemperatureChange(delta=10.0)]}, "ccx_thermal_load_in_prestress"),
    ({"nonlinear": NonlinearOptions(initial_increment=0.05)}, "prestress_nonlinear_state"),
    ({"contacts": [Contact(kind="frictional", faces_a=faces("x1"), faces_b=faces("y1"))]}, "ccx_contact_in_linear_study"),
])
def test_what_the_two_steps_cannot_take(changes, code):
    mesh = box_mesh((0.4, 0.04, 0.02), (2, 1, 1))
    study = loaded_study([CLAMP], **{"loads": [PULL], "material": STEEL, **changes})
    with pytest.raises(NotSupportedError) as raised:
        build_steps(study, mesh, {1: STEEL})
    listed = solve_module.run_refusals(study)
    assert raised.value.code == code == listed[0].code and raised.value.hint == listed[0].hint
    assert [r.code for r in solve_module.run_refusals(study.model_copy(update={"modal": loaded_study([], prestress=False).modal}))] == (
        [code] if "contacts" in changes else [])


@pytest.mark.ccx
def test_a_part_that_is_not_held_or_not_loaded_is_refused():
    mesh = box_mesh((0.4, 0.04, 0.02), (2, 1, 1))
    loose = loaded_study([Displacement(faces=faces("x0"), ux=0.0)], [PULL])
    with pytest.raises(InputError) as raised:
        solve(mesh, loose, "loose")
    assert raised.value.code == "unconstrained"
    with pytest.raises(InputError) as raised:
        solve(mesh, loaded_study([CLAMP]), "idle")
    assert raised.value.code == "prestress_without_load"
