"""The order of the loads: the shear of a uniform joint along eight paths against dry friction worked out by hand.

One point stands for the joint. The two blocks (``2 H / G``) and the stick stiffness are one spring to the moved top, the shear is cut at the
coefficient times the pressure of the moment. The shear loads on the sides of the blocks are those of the hand calculation, which makes the
stress uniform: an error of the law would show as a shear that is not that of the hand.
"""

from __future__ import annotations

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, traction_vector

from fea.core.errors import InputError
from fea.core.study import Displacement, Fixed
from fea.nonlinear.driver import NewtonControls, NonlinearState
from fea.nonlinear.history import LoadHistory

PATH_TOL = 1.0e-8  # of the largest limit mu P
P, MU, TOP = cc.P, cc.MU, 12
G = cc.E / 2.0
#: Moments, pressure over P, push of the top over the push that makes the shear 0.8 mu P, and the shear over mu P at the moments after the first.
PATHS = {
    "press, then push": ([0, 0.5, 1], [0, 1, 1], [0, 0, 1], [0, 0.8]),
    "press lightly, push, press": ([0, 0.25, 0.5, 1], [0, 0.01, 0.01, 1], [0, 0, 1, 1], [0, 0.01, 0.01]),
    "both together": ([0, 1], [0, 1], [0, 1], [0.8]),
    "press, push, half the pressure, press again": ([0, 0.25, 0.5, 0.75, 1], [0, 1, 1, 0.5, 1], [0, 0, 1, 1, 1], [0, 0.8, 0.5, 0.5]),
    "press, push past the limit, back, forth": ([0, 0.2, 0.5, 0.75, 1], [0, 1, 1, 1, 1], [0, 0, 2, -2, 0], [0, 1, -1, 0.6]),
    "press, push, back a little": ([0, 0.25, 0.5, 1], [0, 1, 1, 1], [0, 0, 1, 0.5], [0, 0.8, 0.4]),
}


def by_hand(times, pressure, push, give: float) -> tuple[np.ndarray, np.ndarray]:
    """The shear at many moments: a spring ``give`` (m/Pa) to the pushed end, and a slider that yields at ``MU`` times the pressure."""
    fine = np.unique(np.r_[times, np.linspace(0.0, times[-1], 4001)])
    shear, slid, out = 0.0, 0.0, []
    for p, end in zip(np.interp(fine, times, pressure), np.interp(fine, times, push), strict=True):
        shear = (end - slid) / give
        if abs(shear) > MU * p:
            shear = np.sign(shear) * MU * p
            slid = end - give * shear
        out.append(shear)
    return fine, np.array(out)


def path(name: str):
    """Everything a run along a path needs, and the shear by hand at its moments."""
    times, pressure, push, want = PATHS[name]
    mesh = tc.two_blocks(lower=(3, 3, 2), upper=(4, 4, 2))
    spec = cc.base_held(Displacement(faces=faces(TOP), ux=1.0, uy=0.0))
    contacts = cc.contact_set(mesh, spec)
    give = 2 * tc.HEIGHT / G + 1.0 / contacts.plans[0].stick_stiffness
    pressure, push = P * np.array(pressure, dtype=float), 0.8 * MU * P * give * np.array(push, dtype=float)
    fine, shear = by_hand(times, pressure, push, give)
    down, aside = cc.shear_load(mesh, 1.0, 0.0), cc.shear_load(mesh, 0.0, 1.0) - traction_vector(mesh, TOP, (1.0, 0.0, 0.0))
    u0 = cc.supports_of(mesh, spec).u0
    history = LoadHistory(points=tuple(times[1:-1]), turns=tuple(times[1:-1]), held=lambda t: np.interp(t, times, push) * u0)
    more = {"f_ext": lambda t: np.interp(t, times, pressure) * down + np.interp(t, fine, shear) * aside, "history": history, "controls": cc.TIGHT}
    hand = np.interp(times[1:], fine, shear) / (MU * P)
    assert np.allclose(hand, want, atol=2e-12)  # the table is the hand calculation
    return mesh, spec, contacts, more, np.array(times[1:]), hand


def shear_in_x(contacts, state) -> np.ndarray:
    """The shear traction at the points in global axes over mu P, on the lower block (n_points, 3)."""
    sign = 1.0 if contacts.plans[0].following == "b" else -1.0
    return sign * np.einsum("ni,nij->nj", cc.point_shear(contacts, state), contacts._along) / (MU * P)


@pytest.mark.parametrize("increment", [0.05, 0.5])
@pytest.mark.parametrize("name", PATHS)
def test_the_shear_follows_the_order_of_the_loads(name, increment):
    mesh, spec, contacts, more, times, hand = path(name)
    states = cc.watched_states(contacts)
    result = cc.run(mesh, spec, contacts=contacts, steps=cc.steps_of(increment), **more)
    moments = np.array([report.load_factor for report in result.reports if report.converged])
    assert len(moments) == len(states)
    worst = 0.0
    for t, value in zip(times, hand, strict=True):
        state = states[int(np.abs(moments - t).argmin())][1]
        worst = max(worst, np.abs(shear_in_x(contacts, state) - [value, 0.0, 0.0]).max())
    print(f"\n{name}, increments of {increment}: {hand.round(4)} by hand, off by {worst:.1e} of mu P, {len(moments)} increments")
    assert worst < PATH_TOL


@pytest.mark.parametrize("increment", [0.05, 0.25, 0.5])
@pytest.mark.parametrize("model, slide", [("linear_elastic", 3e-5), ("svk", 3e-5), ("svk", 3e-6)])
@pytest.mark.parametrize("name", ["shear while open, then press", "press, slide, lift, press"])
def test_an_open_joint_forgets(name, model, slide, increment):
    """A movement along the joint while it is open leaves no shear, and lifting takes away what a slide has left.

    With large deformation the pressure acts where the blocks have gone: off the middle by the slide, which bends them. The stress of
    that is at most ``6 slide / side`` of the pressure, at the edge of a square column, and goes with the slide."""
    gap = 1e-5 if name.startswith("shear") else 0.0
    mesh = tc.two_blocks(lower=(3, 3, 2), upper=(4, 4, 2), gap=gap)
    spec = cc.base_held(Displacement(faces=faces(TOP), ux=1.0, uy=0.0, uz=1.0))
    if gap:
        times, aside, down = [0, 0.5, 1], [0, slide, slide], [0, 0, -2e-5]
    else:
        times, aside, down = [0, 0.25, 0.5, 0.75, 1], [0, 0, slide, slide, slide], [0, -1e-5, -1e-5, 1e-5, -1e-5]
    unit = cc.supports_of(mesh, spec).u0
    x, z = unit * (np.arange(unit.size) % 3 == 0), unit * (np.arange(unit.size) % 3 == 2)
    contacts = cc.contact_set(mesh, spec, finite=model == "svk")
    states = cc.watched_states(contacts)
    history = LoadHistory(points=tuple(times[1:-1]), turns=tuple(times[1:-1]), held=lambda t: np.interp(t, times, aside) * x + np.interp(t, times, down) * z)
    result = cc.run(mesh, spec, model=model, contacts=contacts, history=history, controls=cc.TIGHT, steps=cc.steps_of(increment))
    most = max(np.abs(cc.point_shear(contacts, state)).max() for _, state in states) / (MU * P)
    left = np.abs(cc.point_shear(contacts, states[-1][1])).max() / (MU * P)
    print(f"\n{name}, {model}, increments of {increment}: largest shear on the way {most:.3g}, at the end {left:.1e} of mu P")
    assert result.reports[-1].n_closed == contacts.n_points and left < (PATH_TOL if model == "linear_elastic" else 6.0 * slide / tc.SIDE / MU)
    assert gap or most > 0.1


def test_a_failed_attempt_leaves_the_state_bit_for_bit():
    """The first attempts of a sliding run are cut short by the limit of iterations: every trial starts from what the last accepted increment left."""
    mesh = cc.pushed_block()
    spec = cc.base_held(Displacement(faces=faces(TOP), ux=2e-5, uy=0.0))
    times, u0, down = [0.0, 0.2, 1.0], cc.supports_of(mesh, spec).u0, traction_vector(mesh, TOP, (0.0, 0.0, -P))
    history = LoadHistory(points=(0.2,), turns=(0.2,), held=lambda t: np.interp(t, times, [0.0, 0.0, 1.0]) * u0)
    contacts = cc.contact_set(mesh, spec)
    seen, evaluate, advance = [], contacts.evaluate, contacts.advance

    def content(state):
        return state.elastic.tobytes() + state.slip.tobytes() + state.gap.tobytes() + state.sliding.tobytes()

    def watched(u, *, tangent, closing=False, state=None):
        seen.append(("trial", content(state)))
        return evaluate(u, tangent=tangent, closing=closing, state=state)

    def accepted(u, state):
        out = advance(u, state)
        seen.append(("accepted", content(out)))
        return out

    contacts.evaluate, contacts.advance = watched, accepted
    result = cc.run(mesh, spec, contacts=contacts, f_ext=lambda t: np.interp(t, times, [0.0, 1.0, 1.0]) * down, history=history, steps=cc.steps_of(1.0),
                    controls=NewtonControls(element_device="cpu", threads=1, max_iterations=5))
    failed = [report for report in result.reports if not report.converged]
    print(f"\n{len(failed)} attempts failed, {len(result.reports) - len(failed)} increments accepted, {len(seen)} evaluations")
    assert failed and seen[0][1] == content(contacts.first_state(np.zeros(mesh.n_dof)))
    now, changes = seen[0][1], 0
    for what, value in seen:
        if what == "accepted":
            now, changes = value, changes + 1
        assert value == now
    assert changes == len(result.reports) - len(failed) and result.state.contact_elastic.tobytes() == now[: contacts.n_points * 16]


def test_a_run_goes_on_from_its_state_and_not_without_it():
    name = "press, push, half the pressure, press again"
    mesh, spec, contacts, more, _, _ = path(name)
    states = cc.watched_states(contacts)
    whole = cc.run(mesh, spec, contacts=contacts, steps=cc.steps_of(0.125), **more)
    moments = [report.load_factor for report in whole.reports]
    u, state = states[moments.index(0.5)]

    def start(elastic, u=u):
        return NonlinearState(u.reshape(-1, 3), np.zeros((mesh.n_tets, 4, 6)), np.zeros((mesh.n_tets, 4)), load_factor=0.5,
                              force_scale=whole.reports[-1].force_scale, contact_elastic=elastic)

    again = cc.contact_set(mesh, spec)
    rest = cc.run(mesh, spec, contacts=again, steps=cc.steps_of(0.125), initial_state=start(state.elastic), resume=True, **more)
    off = np.abs(rest.u - whole.u).max() / np.abs(whole.u).max()
    shear = np.abs(rest.state.contact_elastic - whole.state.contact_elastic).max() / np.abs(whole.state.contact_elastic).max()
    print(f"\ngone on from the middle: displacement off by {off:.1e}, elastic slip by {shear:.1e}")
    assert off < 1e-9 and shear < PATH_TOL
    for resume in (True, False):
        with pytest.raises(InputError) as info:
            cc.run(mesh, spec, steps=cc.steps_of(0.125), initial_state=start(None), resume=resume, **more)
        assert info.value.code == "contact_state_missing"
    with pytest.raises(InputError) as info:
        cc.run(mesh, spec, steps=cc.steps_of(0.125), initial_state=start(state.elastic[:-1]), resume=True, **more)
    assert info.value.code == "contact_state_missing"
    smooth = cc.base_held(Displacement(faces=faces(TOP), ux=1.0, uy=0.0), contacts=[cc.touching(*cc.JOINT)])
    with pytest.raises(InputError) as info:
        cc.run(mesh, smooth, steps=cc.steps_of(0.125), initial_state=start(state.elastic), resume=True, **more)
    assert info.value.code == "contact_state_missing"


def test_an_undeformed_start_needs_no_state():
    mesh, spec = tc.two_blocks(), cc.study([Fixed(faces=faces(5))], [cc.rubbing()], {1: cc.NO_LATERAL, 2: cc.NO_LATERAL})
    load = cc.shear_load(mesh, P, 0.1 * P)
    zero = NonlinearState(np.zeros((mesh.n_nodes, 3)), np.zeros((mesh.n_tets, 4, 6)), np.zeros((mesh.n_tets, 4)))
    a, b = cc.run(mesh, spec, f_ext=load), cc.run(mesh, spec, f_ext=load, initial_state=zero)
    assert np.array_equal(a.u, b.u) and np.array_equal(a.state.contact_elastic, b.state.contact_elastic)
