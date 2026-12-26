"""Frequencies of loaded parts: the added stiffness of ``fea.fem.prestress`` and the modes it leads to, against closed forms.

The formulas are derived in ``loaded_parts`` and in the tests, and share no code with the program. What they leave out
(shear, rotary inertia) and the mesh make up the measured differences, which the tests print.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tie_cases as tc
import tie_eigen_cases as te
from loaded_parts import (
    EULER,
    PLAIN,
    RHO,
    STEEL,
    E,
    Loaded,
    clamped_frequency,
    faces,
    loaded_study,
    pinned_beam,
    pinned_frequency,
    pulled_beam,
)

from fea.core.errors import InputError, NotSupportedError
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import prestress
from fea.fem.constraints import build_constraints
from fea.fem.prestress import prestress_stiffness
from fea.fem.rigid import rigid_body_modes
from fea.fem.ties import build_tied_constraints
from fea.nonlinear.follower import SYMMETRY_TOL

#: (f / f0)^2 - 1 from N / (n^2 Ncr), over |N| / Ncr. Measured 1.04e-3 for both modes at every load: the discrete Euler load.
SQUARE_TOL = 2e-3
#: First frequency of the pinned beam in tension. Measured 4.7e-5 to 5.2e-4.
PINNED_RTOL = 1e-3
#: First frequency of the plate at four loads. Measured 1.0e-3 to 2.3e-3.
PLATE_RTOL = 4e-3
#: First frequency of the clamped beam. Measured 0.7e-3 to 1.5e-3.
CLAMPED_RTOL = 3e-3
#: omega^2 at 0.999 times the buckling load against 0.001 times the unloaded one, relative.
ZERO_RTOL = 1e-5
#: A load that vanishes against no load at all. Measured 2e-10 on the pinned beam of this file; the number belongs to that beam and is no promise for other shapes.
VANISHING_RTOL = 1e-9
#: Tied halves with unlike meshes against one mesh. Measured 1.6e-4 (frequencies) and 6e-5 (buckling load).
TIED_RTOL = 5e-4


@pytest.fixture(scope="module")
def pinned() -> Loaded:
    return Loaded(*pinned_beam())


# -------------------------------------------------------------------------------------------- closed forms
@pytest.mark.parametrize("load", [1.0, 2.0, 10.0, -0.5, -0.9])
def test_the_square_of_the_frequency_grows_with_the_axial_force(pinned, load):
    """``(f_n / f_n(0))^2 - 1 = N / (n^2 Ncr)`` for the modes with one and with three half waves."""
    assert abs(pinned.stress[..., 0] * 6e-4 / EULER - 1.0).max() < 1e-9  # N / A everywhere, as the formula takes it
    still, moving = pinned.unloaded().frequencies, pinned.modes(4, load).frequencies
    for index, half_waves in ((0, 1), (2, 3)):  # the modes between them bend in the other plane
        change = (moving[index] / still[index]) ** 2 - 1.0
        error = abs(change - load / half_waves**2) / abs(load)
        print(f"[measured] N/Ncr {load:g}, mode {half_waves}: {error:.2e} (limit {SQUARE_TOL:g})")
        assert error <= SQUARE_TOL


@pytest.mark.parametrize("load", [0.0, 1.0, 2.0, 10.0])
def test_a_pulled_beam_on_pinned_ends(pinned, load):
    error = pinned.modes(1, load).frequencies[0] / pinned_frequency(load * EULER) - 1.0
    print(f"[measured] N/Ncr {load:g}: {error:.2e} (limit {PINNED_RTOL:g})")
    assert abs(error) <= PINNED_RTOL


def test_a_plate_on_simple_supports_under_tension_and_compression():
    """``rho h w^2 = D ((pi/a)^2 + (pi/b)^2)^2 + Nx (pi/a)^2``, a quarter of a 1 x 0.8 x 0.01 m plate."""
    a, b, h = 1.0, 0.8, 0.01
    bending = E * h**3 / 12 * ((math.pi / a) ** 2 + (math.pi / b) ** 2) ** 2
    supports = [Displacement(faces=faces("x0"), ux=0.0), Displacement(faces=faces("y0"), uy=0.0),
                Displacement(faces=faces("x1"), uy=0.0, uz=0.0), Displacement(faces=faces("y1"), uz=0.0)]
    plate = Loaded(box_mesh((a / 2, b / 2, h), (20, 20, 1)),
                   loaded_study(supports, [ForceLoad(faces=faces("x1"), vector=(1e6 * b / 2, 0.0, 0.0))]))
    for line_load in (0.0, 0.2e6, 1e6, -0.2e6):  # N/m
        exact = math.sqrt((bending + line_load * (math.pi / a) ** 2) / (RHO * h)) / (2 * math.pi)
        error = plate.modes(1, line_load / 1e6).frequencies[0] / exact - 1.0
        print(f"[measured] Nx {line_load:g} N/m: {error:.2e} (limit {PLATE_RTOL:g})")
        assert abs(error) <= PLATE_RTOL


@pytest.mark.parametrize("delta", [0.0, 0.2e-3, 1e-3, -0.2e-3])
def test_a_clamped_beam_pulled_by_a_prescribed_displacement(delta):
    beam = Loaded(*pulled_beam(delta))
    found = (beam.modes(1) if delta else beam.unloaded(1)).frequencies[0]
    error = found / clamped_frequency(delta) - 1.0
    print(f"[measured] pulled by {delta * 1e3:g} mm: {error:.2e} (limit {CLAMPED_RTOL:g})")
    assert abs(error) <= CLAMPED_RTOL


def test_the_square_of_the_frequency_falls_to_zero_at_the_buckling_load(pinned):
    """For a uniform stress ``w^2 = w0^2 (1 - t)`` at ``t`` times the program's own buckling load."""
    critical, still = pinned.buckling_factor(-1.0), pinned.unloaded(1).eigenvalues[0]
    for t in (0.9, 0.99, 0.999):
        error = pinned.modes(1, -t * critical).eigenvalues[0] / still / (1.0 - t) - 1.0
        print(f"[measured] t = {t}: {error:.2e} (limit {ZERO_RTOL:g})")
        assert abs(error) <= ZERO_RTOL


def test_a_load_that_vanishes_gives_the_frequencies_without_load(pinned):
    still = pinned.unloaded().frequencies
    for load in (1e-13, 0.0):
        error = abs(pinned.modes(4, load).frequencies / still - 1.0).max()
        print(f"[measured] load {load:g}: {error:.2e} (limit {VANISHING_RTOL:g})")
        assert error <= VANISHING_RTOL


def test_a_column_of_two_tied_halves_against_one_mesh():
    """The ties enter through the same map ``T`` as in the static solve: 2 x 2 x 10 tied to 3 x 3 x 14 against 2 x 2 x 20."""
    side, length = 0.02, 0.4
    critical = math.pi**2 * tc.STEEL.youngs_modulus * side**4 / 12 / (4 * length**2)

    def column(mesh, top, contacts):
        study = tc.tie_study(contacts, study_type="modal", supports=[Fixed(faces=tc.faces(te.BASE))],
                             loads=[ForceLoad(faces=tc.faces(top), vector=(0.0, 0.0, critical))])
        return Loaded(mesh, study, constraints=build_tied_constraints(mesh, study))

    tied = column(te.tied_column(side, length / 2, (2, 2, 10), (3, 3, 14)), te.TOP, None)
    one = column(box_mesh((side, side, length), (2, 2, 20)), BOX_FACES["z1"], [])
    for load in (0.0, 1.0, -0.5):
        error = abs(tied.modes(4, load).frequencies / one.modes(4, load).frequencies - 1.0).max()
        print(f"[measured] N/Ncr {load:g}: {error:.2e} (limit {TIED_RTOL:g})")
        assert error <= TIED_RTOL
    error = abs(tied.buckling_factor(-1.0) / one.buckling_factor(-1.0) - 1.0)
    print(f"[measured] buckling load: {error:.2e} (limit {TIED_RTOL:g})")
    assert error <= TIED_RTOL


# ------------------------------------------------------------------------------------------------ pressures
def test_a_body_under_pressure_all_round_is_free_to_turn():
    """The stress ``-p I`` alone resists a rotation, the load stiffness of a pressure that follows takes that away: a body
    in water turns without effort. A wrong sign or a missing term leaves a stiffness."""
    mesh, p = box_mesh((0.1, 0.06, 0.04), (3, 2, 2)), 2e6
    study = loaded_study([], [PressureLoad(faces=faces(*BOX_FACES), magnitude=p)], material=STEEL)
    free = build_constraints(mesh, study)
    stress = np.array([-p, -p, -p, 0.0, 0.0, 0.0])
    turns = rigid_body_modes(mesh)[:, 3:]
    follows = prestress_stiffness(mesh, study, {1: STEEL}, free, stress, rule_points=4)
    dead = prestress_stiffness(mesh, study, {1: STEEL}, free, stress, rule_points=4, pressure="dead")
    scale = abs(dead.matrix @ turns).max()
    left = abs(follows.matrix @ turns).max() / scale
    print(f"[measured] {left:.1e} of the stiffness against a turn is left")
    assert left < 1e-12
    assert follows.pressure_asymmetry < SYMMETRY_TOL and dead.pressure_asymmetry is None  # a closed surface: symmetric


def test_a_dead_pressure_is_the_same_as_a_force():
    """On a flat face a pressure of fixed direction is a uniform traction; one that follows is not."""
    mesh, fixed = box_mesh((0.4, 0.04, 0.02), (12, 2, 2)), [Fixed(faces=faces("x0"))]
    pushed = loaded_study(fixed, [PressureLoad(faces=faces("x1"), magnitude=20e6)], material=STEEL)
    force = Loaded(mesh, loaded_study(fixed, [ForceLoad(faces=faces("x1"), vector=(-16e3, 0.0, 0.0))], material=STEEL)).modes(3).frequencies
    dead, follows = Loaded(mesh, pushed, pressure="dead"), Loaded(mesh, pushed)
    assert dead.modes(3).frequencies == pytest.approx(force, rel=1e-9)
    first = follows.modes(3).frequencies[0]
    print(f"[measured] {force[0]:.4f} Hz dead, {first:.4f} Hz following, {follows.unloaded(1).frequencies[0]:.4f} Hz without load")
    assert force[0] < 0.92 * follows.unloaded(1).frequencies[0] < first
    assert prestress.DEAD_NOTE in dead.added.notes and prestress.FOLLOWER_NOTE in follows.added.notes
    # the rim of the end face is free: said, measured, and the symmetric part used
    assert follows.added.pressure_asymmetry > 0.1 and any(note.startswith("warning") and "not symmetric" in note for note in follows.added.notes)
    assert abs(follows.added.matrix - follows.added.matrix.T).max() == 0.0


def test_a_pressure_with_a_held_rim_is_symmetric_and_gives_no_warning():
    mesh = box_mesh((0.2, 0.2, 0.01), (6, 6, 1))
    rim = [Fixed(faces=faces("x0", "x1", "y0", "y1"))]
    plate = Loaded(mesh, loaded_study(rim, [PressureLoad(faces=faces("z1"), magnitude=1e5)], material=STEEL))
    print(f"[measured] asymmetry {plate.added.pressure_asymmetry:.1e} (limit {SYMMETRY_TOL:g})")
    assert plate.added.pressure_asymmetry <= SYMMETRY_TOL and not any("warning" in note for note in plate.added.notes)


def test_what_the_notes_say_and_what_is_refused_of_the_arguments():
    mesh, study = pinned_beam(elements=3)
    ramp = {"amplitudes": [{"name": "ramp", "points": [(0.0, 0.0), (1.0, 1.0)]}]}
    study = StudySpec.model_validate({**study.model_dump(exclude={"modal"}), **ramp})
    study.loads[0].amplitude = "ramp"
    free = build_constraints(mesh, study)
    added = prestress_stiffness(mesh, study, {1: PLAIN}, free, np.zeros(6), rule_points=4)
    assert added.notes[0] == prestress.LINEAR_STATE_NOTE and "ramp" in added.notes[1] and added.pressure_asymmetry is None
    assert added.matrix.shape == (free.n_free, free.n_free) and not added.matrix.data.any()
    with pytest.raises(InputError):
        prestress_stiffness(mesh, study, {1: PLAIN}, free, np.zeros(6), rule_points=4, pressure="sideways")
    with pytest.raises(InputError):  # a static solve that went wrong stops here, not as a strange frequency
        prestress_stiffness(mesh, study, {1: PLAIN}, free, np.full(6, np.nan), rule_points=4)


# ------------------------------------------------------------------------------------------------ refusals
def test_what_is_refused_before_any_work():
    fixed, pull = [Fixed(faces=faces("x0"))], [ForceLoad(faces=faces("x1"), vector=(1.0, 0.0, 0.0))]
    pair = {"faces_a": faces("x1"), "faces_b": faces("y1")}

    def codes(study):
        found = prestress.refusals(study)
        assert all(error.hint for error in found)
        return [error.code for error in found]

    assert codes(loaded_study(fixed, pull)) == []
    assert codes(loaded_study(fixed)) == ["prestress_without_load"]
    assert codes(loaded_study([*fixed, Displacement(faces=faces("x1"), ux=0.0)])) == ["prestress_without_load"]
    assert codes(loaded_study([*fixed, Displacement(faces=faces("x1"), ux=1e-5)])) == []
    assert codes(loaded_study(fixed, pull, contacts=[Contact(kind="bonded", **pair)])) == []
    for kind in ("frictionless", "frictional"):
        assert codes(loaded_study(fixed, pull, contacts=[Contact(kind=kind, **pair)])) == ["prestress_contact"]
    everything = loaded_study(fixed, contacts=[Contact(kind="frictionless", **pair)], nonlinear=NonlinearOptions(initial_increment=0.05, max_increments=9))
    assert codes(everything) == ["prestress_contact", "prestress_nonlinear_state", "prestress_without_load"]
    contact, state, load = prestress.refusals(everything)
    assert isinstance(contact, NotSupportedError) and isinstance(state, NotSupportedError) and isinstance(load, InputError)
    assert "nonlinear.initial_increment" in state.message and "nonlinear.max_increments" in state.message


def test_the_defaults_of_the_nonlinear_options_are_no_wish():
    """They are true in every stored study, a modal one too; and asking for the linear state is what happens anyway."""
    fixed, pull = [Fixed(faces=faces("x0"))], [ForceLoad(faces=faces("x1"), vector=(1.0, 0.0, 0.0))]
    for options in ({}, {"large_deformation": True, "plasticity": True}, {"large_deformation": False, "plasticity": False}):
        assert prestress.refusals(loaded_study(fixed, pull, nonlinear=NonlinearOptions(**options))) == []


def test_a_study_that_does_not_ask_is_never_refused():
    held = [Frictionless(faces=faces("x0"))]
    material = loaded_study(held).materials
    plain = StudySpec(name="s", type="modal", supports=held, materials=material)
    assert not prestress.wanted(plain) and prestress.refusals(plain) == []
    assert prestress.refusals(loaded_study([Fixed(faces=faces("x0"))], prestress=False)) == []
    assert prestress.refusals(StudySpec(name="s", type="static", materials=material, nonlinear={"initial_increment": 0.05})) == []


def test_the_matrix_module_does_not_load_the_nonlinear_engine():
    src = str(Path(prestress.__file__).resolve().parents[2])
    code = "import sys; sys.path.insert(0, sys.argv[1]); import fea.fem.prestress; print(any(m.startswith('fea.nonlinear') for m in sys.modules))"
    done = subprocess.run([sys.executable, "-c", code, src], capture_output=True, text=True, timeout=120, check=True)
    assert done.stdout.strip() == "False"
