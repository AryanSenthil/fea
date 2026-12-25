"""Load histories in the Newton driver: every kind of load up, down and round, against closed forms and independent runs.

The tests are those of package A of research/synthesis/stream-1-load-history-design.md (A1 to A10, A13 to A15); the ones
across a tie are in ``test_load_history_tie.py`` and ``tests/ccx/test_load_history_tie_ccx.py``.
"""

from __future__ import annotations

import json
import platform
import weakref
from dataclasses import replace
from pathlib import Path

import history_cases as hc
import numpy as np
import pytest
import scipy
import sphere_cases as sc
from history_cases import ELASTIC, HARDENING, SY, TIGHT, TURN, E
from nonlinear_helpers import (
    assigned,
    face_dofs,
    faces,
    pressure_vector,
    rotated_mesh,
    traction_vector,
    uniaxial_supports,
)

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import Displacement, Frictionless, NonlinearOptions, StudySpec
from fea.core.testing import box_mesh
from fea.fem.constraints import build_constraints
from fea.nonlinear import driver
from fea.nonlinear.assembly import TangentPattern
from fea.nonlinear.driver import NewtonControls, solve_nonlinear
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.history import FRACTION_TOL, LoadHistory, PiecewiseLinear, turning_points
from fea.nonlinear.linsolve import SparseLU, gpu_usable
from fea.nonlinear.moment import FaceMoment

#: Stress against the one-dimensional return by hand, in yield stresses, and equivalent plastic strain (gates of A1, A2).
STRESS_TOL, PEEQ_TOL = 1.0e-10, 1.0e-12
#: The same on rotated axes (A10).
TURNED_TOL = 1.0e-9
#: Cauchy stress against the applied pressures, relative to the largest one (A3).
PRESSURE_TOL = 1.0e-8
#: An elastic answer against a run that gets there another way, relative (A4, A9).
ELASTIC_TOL = 1.0e-8
#: With against without the refreshed tangent (A7), and a continued run against the run in one go (A8), relative.
REFRESH_TOL, RESUME_TOL = 1.0e-10, 1.0e-12
#: The recorded runs on another processor or another NumPy or SciPy than the one they were made with (A14), relative.
OTHER_MACHINE_TOL = 1.0e-14

TRIANGLE = PiecewiseLinear([0.0, 0.5, 1.0], [0.0, 1.0, 0.0])


def equal_steps(size: float, **options) -> NonlinearOptions:
    return NonlinearOptions(initial_increment=size, max_increment=size, **options)


def step_at(result, fraction: float):
    """The step that ends on ``fraction`` exactly."""
    return next(step for step in result.steps if step.value == fraction)


def on_device(controls: NewtonControls, device: str) -> NewtonControls:
    return replace(controls, element_device=device)


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request) -> str:
    if request.param == "gpu":
        ok, why = gpu_usable()
        if not ok:
            pytest.skip(why)
    return request.param


def check_device(result, device: str) -> None:
    assert result.summary["element_device"].startswith("cuda" if device == "gpu" else "cpu"), result.summary["element_device_note"]


# ---------------------------------------------------------------------------------------------- the history itself
def test_a_piecewise_linear_value_is_exact_at_its_points_and_constant_outside():
    factor = PiecewiseLinear([0.1, 0.3, 0.7], [0.1, 0.7, -0.2])
    assert [factor(t) for t in (0.0, 0.1, 0.3, 0.7, 1.0)] == [0.1, 0.1, 0.7, -0.2, -0.2]
    assert factor(0.2) == pytest.approx(0.4, rel=1e-15) and isinstance(factor(0.2), float)
    vectors = PiecewiseLinear([0.0, 1.0], [[0.0, 1.0], [2.0, 1.0]])
    assert np.array_equal(vectors(0.25), [0.5, 1.0])
    vectors(1.0)[0] = 7.0  # what is handed out is a copy
    assert np.array_equal(vectors(1.0), [2.0, 1.0])
    flat = PiecewiseLinear([0.1, 0.9], [0.3, 0.3])
    assert {flat(t) for t in np.linspace(0.0, 1.0, 101)} == {0.3}  # a hold is a hold to the last bit
    for at, values in (([0.0, 1.2], [0, 1]), ([-0.1, 1.0], [0, 1]), ([0.0, np.nan], [0, 1]), ([0.5, 0.5], [0, 1]), ([0.7, 0.2], [0, 1]),
                       ([], []), ([0.0, 1.0], [0]), ([0.0], [np.inf]), (0.5, 1.0), ([0.0, 1.0], ["a", "b"])):
        with pytest.raises(InputError) as info:
            PiecewiseLinear(at, values)
        assert info.value.code == "history_mismatch"


def test_turns_are_where_a_factor_changes_its_way_and_not_where_only_its_slope_changes():
    up_down = PiecewiseLinear([0.0, 0.4, 1.0], [0.0, 1.0, -1.0])  # through zero without a stop: no turn there
    assert turning_points([up_down]) == (0.4,)
    assert turning_points([PiecewiseLinear([0.0, 0.3, 1.0], [0.0, 0.8, 1.0])]) == ()
    hold = PiecewiseLinear([0.0, 0.2, 0.6, 1.0], [0.0, 1.0, 1.0, 2.0])
    assert turning_points([hold]) == (0.2, 0.6)  # comes to rest, goes on
    late = PiecewiseLinear([0.3, 0.8], [0.0, 1.0])  # constant outside its points
    assert turning_points([late]) == (0.3, 0.8)
    assert turning_points([hold, up_down, late]) == (0.2, 0.3, 0.4, 0.6, 0.8)
    assert turning_points([PiecewiseLinear([0.0, 0.5, 1.0], [[0, 0], [1, 1], [2, 0]])]) == (0.5,)
    assert turning_points([]) == () and turning_points([PiecewiseLinear([0.5], [1.0])]) == ()


def test_the_targets_are_the_corners_and_a_result_beside_a_corner_is_that_corner():
    history = LoadHistory(points=(0.5, 0.0, 1.0), follower=(PiecewiseLinear([0.0, 0.25], [0, 1]),), results=(0.4999999999, 0.75, 0.9999999999))
    assert history.points == (0.0, 0.5, 1.0) and history.corners == (0.0, 0.25, 0.5, 1.0)
    assert history.targets() == [0.25, 0.5, 0.75, 1.0]
    assert history.targets([0.1, 0.25 + 0.5 * FRACTION_TOL]) == [0.1, 0.25, 0.5, 0.75, 1.0]
    close = 0.5 + 1e-10  # two corners this close are a jump that somebody cut: both stay
    assert LoadHistory(points=(0.5, close)).targets() == [0.5, close, 1.0]
    for fields in ({"points": (1.5,)}, {"points": (np.nan,)}, {"results": (-0.1,)}, {"turns": (0.5,)}, {"points": (0.5,), "turns": (0.4,)},
                   {"follower": (lambda t: t,)}, {"follower": (PiecewiseLinear([0.0], [[1.0, 2.0]]),)}, {"thermal": np.zeros(3)},
                   {"held": np.zeros(3)}):
        with pytest.raises(InputError) as info:
            LoadHistory(**fields)
        assert info.value.code == "history_mismatch", fields


# ------------------------------------------------------------------------------------ A1, A2, A10: plastic bars by hand
#: Corners of the strain history of the bars: past yield each way, half way back, zero.
CORNERS, WAY = (0.25, 0.5, 0.75, 1.0), (1.0, -1.0, 0.5, 0.0)


def test_a1_a_bar_strained_past_yield_each_way(device):
    """The end of a bar is moved to and fro through ``history.held``; the sides are free."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    top = 6e-3
    study = StudySpec(name="bar", type="nonlinear_static", materials=[assigned(HARDENING)],
                      supports=[Frictionless(faces=faces(k)) for k in (1, 3, 5)] + [Displacement(faces=faces(2), ux=2.0 * top)])
    constraints = build_constraints(mesh, study)
    factor = PiecewiseLinear((0.0, *CORNERS), (0.0, *WAY))
    history = LoadHistory(points=CORNERS, turns=turning_points([factor]), held=lambda t: factor(t) * constraints.u0)
    result = solve_nonlinear(mesh, {1: HARDENING}, f_ext=np.zeros(mesh.n_dof), constraints=constraints, model="j2_small",
                             options=equal_steps(0.1), controls=on_device(TIGHT, device), history=history)
    check_device(result, device)
    stress, peeq = hc.uniaxial_stress_path(top * np.array(WAY))
    assert stress == pytest.approx([295.238e6, -381.406e6, 430.796e6, -169.204e6], rel=1e-5)  # the numbers of the design
    off = []
    for k, corner in enumerate(CORNERS):
        fields = step_at(result, corner).elem_fields
        want = np.array([stress[k], 0, 0, 0, 0, 0])
        off.append((np.abs(fields["stress_ip"] - want).max() / SY, np.abs(fields["plastic_strain_ip"] - peeq[k]).max()))
    print(f"\nA1 on {device}: stress {max(o[0] for o in off):.1e} Y, peeq {max(o[1] for o in off):.1e}")
    assert max(o[0] for o in off) < STRESS_TOL and max(o[1] for o in off) < PEEQ_TOL
    assert result.summary["cuts"] == 0 and result.summary["load_history"] is True and result.summary["tangent_refreshes"] == 3
    end = step_at(result, 0.75).node_fields["displacement"][mesh.face_nodes(2), 0]
    assert np.abs(end - 0.5 * 2.0 * top).max() < 1e-15


def _clamped_bar():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    fixed = np.unique(np.concatenate([uniaxial_supports(mesh), face_dofs(mesh, 2, 0)]))
    return mesh, fixed


@pytest.mark.parametrize("patterns", [1, 2])
def test_a2_a_clamped_bar_heated_past_yield_and_cooled(patterns):
    """Thermal strain through ``history.thermal``: the bar sees the strain ``-alpha dT``. With two temperatures that have
    histories of their own the strain is their sum."""
    mesh, fixed = _clamped_bar()
    warm = [(PiecewiseLinear((0.0, 0.4, 1.0), (0.0, 1.0, 0.0)), 5e-3)]
    if patterns == 2:
        warm.append((PiecewiseLinear((0.1, 0.6, 0.8), (0.0, 1.0, -0.5)), 3e-3))
    corners = sorted({float(t) for factor, _ in warm for t in factor.at if t > 0.0} | {1.0})

    def expansion(t: float) -> float:
        return sum(factor(t) * size for factor, size in warm)

    history = LoadHistory(points=tuple(corners), turns=turning_points([factor for factor, _ in warm]),
                          thermal=lambda t: np.full(mesh.n_tets, expansion(t)))
    result = solve_nonlinear(mesh, {1: HARDENING}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, model="j2_small",
                             options=equal_steps(0.1), controls=TIGHT, history=history)
    stress, peeq = hc.uniaxial_stress_path(np.zeros(len(corners)), [expansion(t) for t in corners])
    assert peeq[-1] > peeq[0] and result.summary["thermal_strain"] is True and result.summary["cuts"] == 0
    off_stress = off_peeq = 0.0
    for k, corner in enumerate(corners):
        fields = step_at(result, corner).elem_fields
        off_stress = max(off_stress, np.abs(fields["stress_ip"] - np.array([stress[k], 0, 0, 0, 0, 0])).max() / SY)
        off_peeq = max(off_peeq, np.abs(fields["plastic_strain_ip"] - peeq[k]).max())
    print(f"\nA2, {patterns} temperature(s): stress {off_stress:.1e} Y, peeq {off_peeq:.1e}")
    assert off_stress < STRESS_TOL and off_peeq < PEEQ_TOL


def test_a10_prescribed_history_along_oblique_axes():
    """Uniaxial strain on a block that lies askew in space: sliding planes on five faces, the whole vector on the sixth."""
    mesh = rotated_mesh(box_mesh((2.0, 1.0, 1.0), (2, 2, 1)), TURN)
    top = 4e-3
    push = TURN @ np.array([2.0 * top, 0.0, 0.0])
    study = StudySpec(name="block", type="nonlinear_static", materials=[assigned(HARDENING)],
                      supports=[Frictionless(faces=faces(k)) for k in (1, 3, 4, 5, 6)]
                      + [Displacement(faces=faces(2), ux=push[0], uy=push[1], uz=push[2])])
    constraints = build_constraints(mesh, study)
    factor = PiecewiseLinear((0.0, *CORNERS), (0.0, *WAY))
    history = LoadHistory(points=CORNERS, turns=turning_points([factor]), held=lambda t: factor(t) * constraints.u0)
    result = solve_nonlinear(mesh, {1: HARDENING}, f_ext=np.zeros(mesh.n_dof), constraints=constraints, model="j2_small",
                             options=equal_steps(0.1), controls=TIGHT, history=history)
    assert result.summary["oblique_nodes"] > 20 and result.summary["cuts"] == 0
    axial, side, peeq = hc.uniaxial_strain_path(top * np.array(WAY))
    off_stress = off_peeq = 0.0
    for k, corner in enumerate(CORNERS):
        fields = step_at(result, corner).elem_fields
        want = TURN @ np.diag([axial[k], side[k], side[k]]) @ TURN.T
        want = want[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
        off_stress = max(off_stress, np.abs(fields["stress_ip"] - want).max() / SY)
        off_peeq = max(off_peeq, np.abs(fields["plastic_strain_ip"] - peeq[k]).max())
    print(f"\nA10, {result.summary['oblique_nodes']} oblique nodes: stress {off_stress:.1e} Y, peeq {off_peeq:.1e}")
    assert peeq[1] > 1.5 * peeq[0] > 0.0 and off_stress < TURNED_TOL and off_peeq < TURNED_TOL


# ----------------------------------------------------------------------------------------- A3, A4: follower loads
@pytest.mark.parametrize("model", ["svk", "hencky", "neo_hookean"])
def test_a3_three_follower_pressures_with_a_history_each(model, device):
    """The Cauchy stress is ``diag(-p1, -p2, -p3)`` at every moment, whatever the elastic law."""
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    fixed = np.unique(uniaxial_supports(mesh))
    size = np.array([0.08, -0.05, 0.12]) * E
    factors = (PiecewiseLinear((0.0, 0.3, 0.9), (0.0, 1.0, -0.4)), PiecewiseLinear((0.2, 0.5, 1.0), (0.0, 1.0, 0.3)),
               PiecewiseLinear((0.0, 0.6, 0.7, 1.0), (0.0, 1.0, 1.0, 0.0)))
    loads = [FollowerPressure(mesh, [([face], p)]) for face, p in zip((2, 4, 6), size, strict=True)]
    history = LoadHistory(points=(0.0,), turns=turning_points(factors), follower=factors)  # the driver finds the corners of these itself
    result = solve_nonlinear(mesh, {1: ELASTIC}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, follower=loads, model=model,
                             options=equal_steps(0.1), controls=on_device(TIGHT, device), history=history)
    check_device(result, device)
    assert {t for f in factors for t in f.at if t > 0.0} <= {step.value for step in result.steps}
    off = 0.0
    for step in result.steps:
        want = np.concatenate([-size * [f(step.value) for f in factors], np.zeros(3)])
        off = max(off, np.abs(step.elem_fields["stress_ip"] - want).max() / np.abs(size).max())
    iterations = result.summary["iterations"]
    print(f"\nA3, {model} on {device}: stress {off:.1e} of the largest pressure, {iterations} iterations, {result.summary['cuts']} cuts")
    assert off < PRESSURE_TOL and result.summary["cuts"] == 0
    # the first iteration of an increment sees the new pressures; it does not wait for the second one to find them
    assert all(report.residuals[0] > 1e-3 for report in result.reports)
    if device == "cpu":
        # the reaction holds what is applied at this moment and not that times the fraction
        last = step_at(result, 0.9)
        area = (1.0 + last.node_fields["displacement"][mesh.face_nodes(4), 1].mean()) * (1.0 + last.node_fields["displacement"][mesh.face_nodes(6), 2].mean())
        reaction = last.node_fields["reaction_force"][mesh.face_nodes(1), 0].sum()
        assert reaction == pytest.approx(size[0] * factors[0](0.9) * area, rel=1e-8)


def test_a4_a_moment_and_a_pressure_with_different_histories_against_single_proportional_runs():
    """An elastic cantilever: where one of the two loads is zero the state is that of the other one alone."""
    mesh = box_mesh((1.0, 0.1, 0.1), (6, 1, 1))
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)])
    moment = np.array([0.0, 0.0, 0.3 * E * (0.1**4 / 12.0)])

    def loads():
        return [FaceMoment(mesh, [2], moment), FollowerPressure(mesh, [([4], 4e-5 * E)])]

    def run(follower, history=None):
        return solve_nonlinear(mesh, {1: ELASTIC}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed, follower=follower, model="neo_hookean",
                               options=equal_steps(0.125), controls=TIGHT, linear_solve=SparseLU(), history=history)

    factors = (PiecewiseLinear((0.0, 0.25, 0.5), (0.0, 1.0, 0.0)), PiecewiseLinear((0.125, 0.25, 0.75, 1.0), (0.0, 0.5, 1.0, 0.0)))
    both = run(loads(), LoadHistory(turns=turning_points(factors), follower=factors))
    alone = {0.5: run(loads()[1:], LoadHistory(follower=(PiecewiseLinear((0.0, 1.0), (0.0, factors[1](0.5))),))), 0.75: run(loads()[1:])}
    first = run(loads(), LoadHistory(turns=(0.25, 0.5), follower=(factors[0], PiecewiseLinear((0.5, 1.0), (0.0, 1.0)))))
    pairs = {"pressure 0.75": (step_at(both, 0.5), alone[0.5]), "pressure": (step_at(both, 0.75), alone[0.75]),
             "moment": (step_at(first, 0.25), run(loads()[:1])), "pressure last": (step_at(first, 1.0), alone[0.75])}
    for name, (step, reference) in pairs.items():
        want = reference.u
        off = np.abs(step.node_fields["displacement"] - want).max() / np.abs(want).max()
        print(f"\nA4, {name}: displacement {off:.1e}, largest {np.abs(want).max():.3g} m")
        assert np.abs(want).max() > 0.02 and off < ELASTIC_TOL
    assert np.abs(both.u).max() < ELASTIC_TOL * np.abs(alone[0.75].u).max()  # everything off again
    assert both.summary["cuts"] == first.summary["cuts"] == 0


# ---------------------------------------------------------------------------------- A5, A6, A9: increments and holds
def _bar_pulled(history, *, size=1.0, options=None, controls=TIGHT, factor=TRIANGLE, material=HARDENING, **more):
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    load = traction_vector(mesh, 2, (size * SY, 0.0, 0.0))
    return solve_nonlinear(mesh, {1: material}, f_ext=lambda t: factor(t) * load, fixed_dofs=uniaxial_supports(mesh), model="j2_small",
                           options=options or equal_steps(0.1), controls=controls, history=history, **more)


def test_a5_increments_end_on_every_corner_and_the_peak_is_a_converged_step():
    factor = PiecewiseLinear((0.0, 0.37, 0.61, 0.83, 1.0), (0.0, 1.2, 0.2, 1.5, 0.0))
    history = LoadHistory(points=tuple(factor.at), turns=turning_points([factor]))
    options = NonlinearOptions(initial_increment=0.15, max_increment=0.4)
    result = _bar_pulled(history, factor=factor, options=options)
    values = [step.value for step in result.steps]
    assert {0.37, 0.61, 0.83, 1.0} <= set(values) and 0.15 in values and len(result.steps) == result.summary["increments"]
    for corner in (0.37, 0.61, 0.83):
        stress = step_at(result, corner).elem_fields["stress_ip"][..., 0]
        assert np.abs(stress - factor(corner) * SY).max() < STRESS_TOL * SY
    assert np.abs(result.state.peeq - 0.5 * SY / 10e9).max() < PEEQ_TOL  # the higher peak decides, by linear hardening
    # with results only these are kept, exactly, and the end always is; the increments are the same
    kept = _bar_pulled(LoadHistory(points=tuple(factor.at), turns=turning_points([factor]), results=(0.0, 0.37, 0.5)), factor=factor, options=options)
    assert [step.value for step in kept.steps] == [0.37, 0.5, 1.0]
    assert 0.5 in [r.load_factor for r in kept.reports] and 0.83 in [r.load_factor for r in kept.reports]
    # without results the driver's own output_every counts
    every = _bar_pulled(LoadHistory(points=(0.5,), turns=(0.5,)), controls=NewtonControls(output_every=4))
    assert [step.meta["increment"] for step in every.steps] == [4, 8, 10]


def test_a5_results_beside_a_corner_or_beside_the_end_give_no_increment_of_their_own():
    history = LoadHistory(points=(0.5,), turns=(0.5,), results=(0.1, 0.2, 0.3, 0.4, 0.4999999999, 0.6, 0.7, 0.8, 0.9, 0.9999999999))
    result = _bar_pulled(history, size=1.2)
    assert len(result.steps) == len(result.reports) == 10 and result.summary["tangent_refreshes"] == 1
    assert result.steps[4].value == 0.5 and result.steps[-1].value == 1.0


def _sphere(sphere: sc.Sphere, n: int, layers: int, factor, history, *, options=None, controls=None, **more):
    mesh = sc.octant(sphere.a, sphere.b, n, layers)
    load = pressure_vector(mesh, sc.INNER, sphere.pressure)
    return solve_nonlinear(mesh, {1: sphere.material}, f_ext=lambda t: factor(t) * load, fixed_dofs=sc.symmetry_dofs(mesh), model="j2_small",
                           options=options or equal_steps(0.1), controls=controls or on_device(NewtonControls(), "cpu"), history=history, **more)


def test_a6_a_hold_after_yielding_converges_with_newton_taken_to_round_off(monkeypatch):
    """In a hold the displacement of the increment is round-off, and no correction is small against that: ``CORRECTION_FLOOR``."""
    factor = PiecewiseLinear((0.0, 0.3, 0.5, 0.6, 0.8, 1.0), (0.0, 0.9, 0.9, 1.0, 0.0, 0.0))
    history = LoadHistory(points=tuple(factor.at), turns=turning_points([factor]))
    assert history.turns == (0.3, 0.5, 0.6, 0.8)
    sphere = sc.Sphere(H=10e9)
    result = _sphere(sphere, 3, 4, factor, history, controls=TIGHT)
    assert result.summary["cuts"] == 0
    peeq = {step.value: step.elem_fields["plastic_strain_ip"] for step in result.steps}
    assert peeq[0.3].max() > 1e-3 and len(peeq) == 10
    fractions = sorted(peeq)
    before, after = fractions[fractions.index(0.3) + 1], 0.5
    assert np.array_equal(peeq[0.3], peeq[before]) and np.array_equal(peeq[0.3], peeq[after])  # nothing flows in a hold
    assert peeq[0.6].max() > peeq[0.5].max()  # and it flows on when the load does
    assert np.array_equal(peeq[0.6], peeq[1.0])  # unloading and the hold at zero load
    holds = [r for r in result.reports if 0.3 < r.load_factor <= 0.5 or r.load_factor > 0.8]
    print(f"\nA6: iterations in the holds {[r.iterations for r in holds]}, residuals {[f'{r.residuals[-1]:.0e}' for r in holds]}")
    assert len(holds) == 4 and max(r.iterations for r in holds) <= 3 and not any(r.yielding_points for r in holds)
    with monkeypatch.context() as patch:
        patch.setattr(driver, "CORRECTION_FLOOR", 0.0)
        with pytest.raises(ConvergenceError):
            _sphere(sphere, 3, 4, factor, history, controls=TIGHT)
    # nothing at all happens before the load starts
    late = PiecewiseLinear((0.3, 1.0), (0.0, 0.5))
    quiet = _sphere(sphere, 3, 4, late, LoadHistory(points=(0.3,), turns=(0.3,)), controls=TIGHT)
    assert quiet.summary["cuts"] == 0 and not step_at(quiet, 0.3).node_fields["displacement"].any()


def _strip(controls, options, history=None):
    mesh = box_mesh((1.0, 0.05, 0.05), (8, 1, 1))
    slim = Material(name="strip", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
    load = traction_vector(mesh, 2, (0.0, 0.0, 3.0 * E * (0.05**4 / 12.0) / 0.05**2))
    history = history or LoadHistory(points=(0.5,), turns=(0.5,))
    return solve_nonlinear(mesh, {1: slim}, f_ext=lambda t: TRIANGLE(t) * load, model="svk", controls=controls, history=history, options=options,
                           fixed_dofs=np.concatenate([face_dofs(mesh, 1, k) for k in range(3)]))


def test_a9_cut_attempts_inside_a_segment_end_on_the_corner_with_the_same_answer():
    fine = {"residual_tolerance": 1e-11, "correction_tolerance": 1e-9, "element_device": "cpu"}
    uncut = _strip(NewtonControls(**fine, max_iterations=40), equal_steps(0.05))
    cut = _strip(NewtonControls(**fine, max_iterations=7), NonlinearOptions(initial_increment=0.5, max_increment=0.5))
    failed = [r for r in cut.reports if not r.converged]
    assert uncut.summary["cuts"] == 0 and any(r.load_factor <= 0.5 for r in failed) and any(r.load_factor > 0.5 for r in failed)
    assert cut.summary["tangent_refreshes"] == 1  # the attempts that were cut at the turn use one refreshed tangent
    peak = step_at(uncut, 0.5).node_fields["displacement"]
    off = np.abs(step_at(cut, 0.5).node_fields["displacement"] - peak).max() / np.abs(peak).max()
    back = np.abs(cut.u).max() / np.abs(peak).max()
    print(f"\nA9: {len(failed)} failed attempts; at the peak {off:.1e}, back at zero load {back:.1e} of the peak displacement {np.abs(peak).max():.3g} m")
    assert np.abs(peak).max() > 0.4 and off < ELASTIC_TOL and back < ELASTIC_TOL


# --------------------------------------------------------------------------------------------- A7, A8: the way back
@pytest.mark.parametrize("hardening", [0.0, 10e9])
@pytest.mark.parametrize("ratio, zone", [(2.0, 1.3), (2.0, 1.6), (2.0, 1.9), (3.0, 1.9)])
def test_a7_the_first_unloading_increment_near_collapse(ratio, zone, hardening):
    """The refreshed tangent changes the iterations and not the answer. Where the bore yields the other way the plastic strain
    depends on the increments, so both runs get the same ones: 0.1 each, whatever number of iterations they take."""
    sphere = sc.Sphere(b=ratio * 0.01, c=zone * 0.01, H=hardening)
    tenths = tuple(k / 10 for k in range(1, 10))
    runs = {}
    for name, turns in (("refreshed", (0.5,)), ("as before", ())):
        controls = NewtonControls(max_iterations=60, shrink_iterations=60, load_points=tenths, element_device="cpu",
                                  residual_tolerance=1e-10, correction_tolerance=1e-8)
        runs[name] = _sphere(sphere, 4, 6, TRIANGLE, LoadHistory(points=(0.5,), turns=turns), controls=controls)
        assert [r.load_factor for r in runs[name].reports] == [*tenths, 1.0]
    default = _sphere(sphere, 4, 6, TRIANGLE, LoadHistory(points=(0.5,), turns=(0.5,)))
    first = [r for r in default.reports if r.load_factor > 0.5][0]
    new, old = runs["refreshed"], runs["as before"]
    u = np.abs(new.state.u - old.state.u).max() / np.abs(old.state.u).max()
    stress = max(np.abs(a.elem_fields["stress_ip"] - b.elem_fields["stress_ip"]).max() for a, b in zip(new.steps, old.steps, strict=True)) / sphere.Y
    peeq = np.abs(new.state.peeq - old.state.peeq).max()
    print(f"\nA7, b/a {ratio:g}, plastic to {zone:g} a, H {hardening:.0e}, p/Y {sphere.pressure / sphere.Y:.3f}: first unloading increment "
          f"{first.iterations} iterations, without the refresh {old.reports[5].iterations}; apart u {u:.1e}, stress {stress:.1e} Y, peeq {peeq:.1e}")
    assert first.converged and first.iterations <= 2 and new.reports[5].iterations <= 2 <= old.reports[5].iterations
    assert not any(not r.converged for r in default.reports if r.load_factor > 0.5)
    assert max(u, stress, peeq) < REFRESH_TOL
    if sphere.reverse_yield_share < 0.9:  # elastic on the way back: nothing flows and nothing is lost
        assert not any(r.yielding_points for r in default.reports if r.load_factor > 0.5)
        assert np.array_equal(default.state.peeq, step_at(default, 0.5).elem_fields["plastic_strain_ip"])
    elif ratio == 3.0 and hardening == 0.0:
        assert default.state.peeq.max() > 1.05 * step_at(default, 0.5).elem_fields["plastic_strain_ip"].max()


def test_a_refresh_needs_no_fourth_tangent(monkeypatch):
    """A card has room for three tangents (``gpu_element.LIVE_TANGENTS``): the refreshed one takes the memory of the old one."""
    alive: set[int] = set()
    most = 0
    new_blocks = TangentPattern.new_blocks

    def counted(self):
        nonlocal most
        blocks = new_blocks(self)
        alive.add(id(blocks))
        weakref.finalize(blocks, alive.discard, id(blocks))
        most = max(most, len(alive))
        return blocks

    monkeypatch.setattr(TangentPattern, "new_blocks", counted)
    factor = PiecewiseLinear((0.0, 0.3, 0.6, 0.8, 1.0), (0.0, 1.0, -0.5, 0.8, 0.0))
    result = _sphere(sc.Sphere(H=10e9), 3, 4, factor, LoadHistory(points=tuple(factor.at), turns=turning_points([factor])))
    assert result.summary["tangent_refreshes"] == 3 and result.summary["iterations"] > 10 and 2 <= most <= 3


@pytest.mark.parametrize("stop", [5, 7], ids=["on the turn", "on the way back"])
def test_a8_a_run_that_stopped_goes_on_within_its_history(stop):
    sphere, history = sc.Sphere(H=10e9), LoadHistory(points=(0.5,), turns=(0.5,))
    whole = _sphere(sphere, 3, 4, TRIANGLE, history, controls=TIGHT)
    with pytest.raises(ConvergenceError) as info:
        _sphere(sphere, 3, 4, TRIANGLE, history, controls=TIGHT, options=equal_steps(0.1, max_increments=stop))
    state = info.value.partial.state
    assert state.load_factor == pytest.approx(stop / 10, abs=1e-15) and "fraction of the event reached only" in info.value.message
    rest = _sphere(sphere, 3, 4, TRIANGLE, history, controls=TIGHT, initial_state=state, resume=True)
    assert len(rest.steps) == 10 - stop and rest.summary["tangent_refreshes"] == 0  # ``start`` has just evaluated it
    u = np.abs(rest.state.u - whole.state.u).max() / np.abs(whole.state.u).max()
    stress = np.abs(rest.steps[-1].elem_fields["stress_ip"] - whole.steps[-1].elem_fields["stress_ip"]).max() / sphere.Y
    peeq = np.abs(rest.state.peeq - whole.state.peeq).max()
    print(f"\nA8, stopped after {stop} of 10: u {u:.1e}, stress {stress:.1e} Y, peeq {peeq:.1e}")
    assert max(u, stress, peeq) < RESUME_TOL


# ----------------------------------------------------------------------------------- A13, A15: refusals and messages
def test_a13_what_does_not_fit_a_history_is_refused():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    fixed = uniaxial_supports(mesh)
    pressure = FollowerPressure(mesh, [([2], 1e6)])
    study = StudySpec(name="bar", type="nonlinear_static", materials=[assigned(ELASTIC)],
                      supports=[Frictionless(faces=faces(k)) for k in (1, 3, 5)])
    constraints = build_constraints(mesh, study)

    def refused(kind, code, history, **more):
        given = {"f_ext": np.zeros(mesh.n_dof), "fixed_dofs": fixed, "model": "linear_elastic", "history": history, **more}
        with pytest.raises(kind) as info:
            solve_nonlinear(mesh, {1: ELASTIC}, **given)
        assert info.value.code == code
        return info.value

    def never(t):
        raise AssertionError("arc length must be refused before anything is asked of the history")

    error = refused(NotSupportedError, "arc_length_needs_proportional_load", LoadHistory(points=(0.5,), held=None, thermal=never),
                    controls=NewtonControls(arc_length=True), f_ext=never)
    assert "load control" in error.hint and "one proportional load" in error.hint
    one = (PiecewiseLinear([0.0, 1.0], [0.0, 1.0]),)
    refused(InputError, "history_mismatch", LoadHistory(), follower=pressure)
    refused(InputError, "history_mismatch", LoadHistory(follower=one))
    refused(InputError, "history_mismatch", LoadHistory(follower=2 * one), follower=[pressure])
    refused(InputError, "history_input_twice", LoadHistory(), thermal_strain=np.zeros(mesh.n_tets))
    refused(InputError, "history_input_twice", LoadHistory(thermal=lambda t: np.zeros(mesh.n_tets)), thermal_strain=np.zeros(mesh.n_tets))
    refused(InputError, "history_mismatch", LoadHistory(held=lambda t: np.zeros(mesh.n_dof)))  # supports as plain numbers
    refused(InputError, "history_mismatch", one[0])
    refused(InputError, "history_mismatch", LoadHistory(results=(0.5,)), controls=NewtonControls(output_every=2))
    with_map = {"fixed_dofs": None, "constraints": constraints}
    refused(InputError, "history_mismatch", LoadHistory(held=lambda t: np.zeros(3)), **with_map)
    refused(InputError, "history_mismatch", LoadHistory(held=lambda t: np.full(mesh.n_dof, np.nan)), **with_map)
    loose = refused(InputError, "history_mismatch", LoadHistory(held=lambda t: np.full(mesh.n_dof, 1e-6 * t)), **with_map)
    assert "no support holds" in loose.message  # a displacement where nothing is held is not dropped without a word


def test_a15_a_run_that_stops_in_a_history_does_not_offer_the_arc_length_method():
    """Perfect plasticity past collapse on the way up. The message speaks of the event, and nothing is offered that is refused."""
    bar = Material(name="bar", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, yield_strength=SY)
    options = NonlinearOptions(initial_increment=0.1, max_increment=0.1, min_increment=1e-3)
    with pytest.raises(ConvergenceError) as info:
        _bar_pulled(LoadHistory(points=(0.5,), turns=(0.5,)), size=1.25, material=bar, options=options, controls=NewtonControls())
    error = info.value
    assert 0.39 < error.details["last_load_factor"] <= 0.4 + 1e-12  # 1 / 1.25 of the peak at 0.5
    assert "no convergence at fraction of the event" in error.message and "load factor" not in error.message
    assert error.details["arc_length_offered"] is False and "arc" not in error.hint.lower()
    assert "fraction of the event" in error.hint and "limit load" in error.hint and "one proportional load" in error.hint
    assert error.details["loads_at_start"] == [] and error.details["limit_load_suspected"] is True
    assert error.partial.steps[-1].label.startswith("fraction of the event") and error.partial.summary["load_history"] is True
    json.dumps(error.to_dict())
    # without a history the offer stands
    with pytest.raises(ConvergenceError) as info:
        _bar_pulled(None, size=1.25, material=bar, options=options, controls=NewtonControls(), factor=lambda t: t)
    assert info.value.details["arc_length_offered"] is True and "Arc-length" in info.value.hint and "load factor" in info.value.message


def test_a15_a_load_that_is_there_from_the_start_is_named_when_the_first_increment_fails():
    """A factor of 1 at time 0 is put on within the first increment, however small: cutting does not help, and the hint says so."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    soft = Material(name="bar", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, yield_strength=SY)
    load = traction_vector(mesh, 2, (1.0, 0.0, 0.0))
    ramp, there = PiecewiseLinear((0.0, 1.0), (0.0, 1.0)), PiecewiseLinear((0.0, 1.0), (1.0, 1.0))
    run = {"fixed_dofs": uniaxial_supports(mesh), "model": "j2_small", "options": NonlinearOptions(initial_increment=0.5, min_increment=0.2)}
    with pytest.raises(ConvergenceError) as info:
        solve_nonlinear(mesh, {1: soft}, f_ext=lambda t: 1.5 * SY * load, history=LoadHistory(), **run)
    assert info.value.details["loads_at_start"] == ["the dead load"]
    assert "do not start at zero at time 0" in info.value.hint and "let them rise over a short time" in info.value.hint
    # the other kinds of load are named too, a follower load by its place in the list; a ramp is not
    several = LoadHistory(follower=(ramp, there), thermal=lambda t: np.full(mesh.n_tets, 1e-6))
    solver = driver._Solver(mesh, {1: soft}, None, uniaxial_supports(mesh), None, "j2_small", NonlinearOptions(), None, NewtonControls(), None,
                            follower=[FollowerPressure(mesh, [([4], 1e3)]), FollowerPressure(mesh, [([2], 1e3)])], history=several)
    assert solver.loads_at_start() == ["follower load 2", "the thermal strain"]
    solver.close()
    # the same share below yield is put on at once and stays: the constant history of section 1.1
    follower = [FollowerPressure(mesh, [([2], -0.5 * SY)])]
    held = solve_nonlinear(mesh, {1: soft}, f_ext=np.zeros(mesh.n_dof), follower=follower, history=LoadHistory(follower=(there,)), **run)
    stress = 0.5 * SY
    for _ in range(20):  # the pull acts on the section as it is, narrower by ``nu`` times the strain in both directions
        stress = 0.5 * SY * (1.0 - 0.3 * stress / E) ** 2
    assert [step.value for step in held.steps] == [0.5, 1.0]
    for step in held.steps:
        assert np.abs(step.elem_fields["stress_ip"][..., 0] - stress).max() < 1e-8 * SY


# ------------------------------------------------------------------------------------------ A14: runs without a history
@pytest.mark.parametrize("name", list(hc.RECORDED_RUNS))
def test_a14_a_run_without_a_history_is_what_it_was(name):
    """Against the numbers recorded before the driver knew about histories (``made`` in the file says how)."""
    stored = json.loads((Path(__file__).parent / "history_records.json").read_text(encoding="ascii"))
    want = stored["runs"][name]
    got = json.loads(json.dumps(hc.record_of(hc.RECORDED_RUNS[name]())))
    assert got["increments"] == want["increments"]
    here = {"processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__}
    if here == stored["machine"]:
        assert got["sha256"] == want["sha256"]
        assert got["picked"] == want["picked"]
        return
    print(f"\nA14, {name}: on {here}, not the machine of the record; values to {OTHER_MACHINE_TOL:g} in place of every bit")
    for field, values in want["picked"].items():
        a = np.array([float.fromhex(v) for _, v in values])
        b = np.array([float.fromhex(v) for _, v in got["picked"][field]])
        assert np.abs(a - b).max() <= OTHER_MACHINE_TOL * np.abs(a).max(), field
