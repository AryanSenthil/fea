"""What friction can hold, and the name of the stop when it cannot.

The largest load that friction holds is known by hand for blocks on blocks and on a tilted plane. A run below it must converge and give the share
of it in use; a run above it must end in ``contact_slides``. Stops for other reasons must keep their own names.
"""

from __future__ import annotations

import math

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, rotation_matrix, traction_vector
from scipy.optimize import linprog, minimize

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
from fea.core.study import Fixed, Gravity
from fea.core.testing import box_mesh
from fea.fem.loads import assemble_loads
from fea.nonlinear.contact import (
    ContactOptions,
    arc_length_refusal,
    balance_rest,
    largest_share,
    plan_contacts,
    share_bounds,
)
from fea.nonlinear.driver import NewtonControls

SHARE_TOL, ROUTINE_TOL = 1.0e-3, 1.0e-4
P, MU, TOP = cc.P, cc.MU, 12


def share_of(result) -> float:
    return result.steps[-1].meta["sliding_share"]


def stopped(*args, **more) -> ConvergenceError:
    with pytest.raises(ConvergenceError) as info:
        cc.run(*args, **more)
    error = info.value
    print(f"\n{error.code}: {error.message}\n{ {k: v for k, v in error.details.items() if k not in ('reports', 'model')} }")
    return error


# ------------------------------------------------------------------------------------------ the routines alone
def face_points():
    """Points of a square contact of side ``a`` under a uniform pressure: places from the middle, areas, and the movements for unit
    motions along x, along y and a turn whose speed is 1 at ``a / 2``."""
    mesh = tc.two_blocks(lower=(3, 3, 2), upper=(4, 4, 2))
    contacts = cc.contact_set(mesh, cc.base_held())
    x = np.einsum("na,nai->ni", contacts.shape, mesh.nodes[contacts.nodes])[:, :2] - tc.SIDE / 2
    moves = np.zeros((contacts.n_points, 2, 3))
    moves[:, 0, 0] = moves[:, 1, 1] = 1.0
    moves[:, 0, 2], moves[:, 1, 2] = -x[:, 1] / (tc.SIDE / 2), x[:, 0] / (tc.SIDE / 2)
    return x, contacts.weight, moves


@pytest.mark.parametrize("share", [0.5, 1.0])
def test_the_torque_that_a_square_contact_holds(share):
    """By hand: the coefficient times the pressure times the mean distance from the middle, ``mu p a^3 (sqrt 2 + ln(1 + sqrt 2)) / 6``."""
    _, weight, moves = face_points()
    most = MU * P * tc.SIDE**3 * (math.sqrt(2.0) + math.log(1.0 + math.sqrt(2.0))) / 6.0
    got, motion = largest_share(np.array([0.0, 0.0, share * most / (tc.SIDE / 2)]), moves, weight * MU * P)
    print(f"\n{got:.8f}")
    assert got == pytest.approx(share, rel=ROUTINE_TOL)
    assert np.abs(motion[:2]).max() < 1e-3 * abs(motion[2])


@pytest.mark.parametrize("arm", [0.002, 0.008])
def test_an_eccentric_push(arm):
    """Against a search for the centre about which the face turns: the push does its work there, and the friction of every point resists."""
    x, weight, moves = face_points()
    push = 0.4 * MU * P * tc.SIDE**2

    def ratio(centre):  # a unit turn about ``centre``; the push acts along y at x = arm
        return push * abs(arm - centre[0]) / (weight * MU * P * np.linalg.norm(x - centre, axis=1)).sum()

    best = max(-minimize(lambda c: -ratio(c), start, method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-14, "maxiter": 4000}).fun
               for start in ((-0.01, 0.0), (-0.003, 1e-4), (-0.05, 0.0)))
    got, _ = largest_share(np.array([0.0, push, push * arm / (tc.SIDE / 2)]), moves, weight * MU * P)
    print(f"\narm {arm}: {got:.10f}, by the search {best:.10f}")
    assert got == pytest.approx(best, rel=ROUTINE_TOL)


def two_joints(ratio: float):
    """Body 2 on a base and body 3 on body 2, with ``ratio`` times the pressure between the upper two: loose motions x, y and a turn of each."""
    places = (np.arange(4) + 0.5) / 2.0 - 1.0
    x, y = (part.ravel() for part in np.meshgrid(places, places))
    face, none = np.zeros((x.size, 2, 3)), np.zeros((x.size, 2, 3))
    face[:, 0, 0] = face[:, 1, 1] = 1.0
    face[:, 0, 2], face[:, 1, 2] = -y, x
    moves = np.concatenate([np.concatenate([face, none], axis=2), np.concatenate([-face, face], axis=2)])
    return moves, np.concatenate([np.full(x.size, 1.0 / x.size), np.full(x.size, ratio / x.size)])


@pytest.mark.parametrize("ratio", [1.0, 0.1, 0.01, 1e-3])
def test_two_joints_of_unequal_force_against_a_linear_programme(ratio):
    """The motion where the lighter joint slides or sticks, by an independent solver: the length of a movement is the largest of its
    components along 180 directions, which is short by at most ``1 - cos(1 degree)``."""
    moves, holds = two_joints(ratio)
    angles = 2.0 * np.pi * np.arange(180) / 180
    ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    n, short = len(holds), math.cos(math.pi / 180)
    random, sticks = np.random.default_rng(3), 0
    for trial in range(6):
        loads = random.normal(size=6) * np.repeat([1.0, ratio], 3)
        turned = np.linalg.qr(random.normal(size=(6, 6)))[0]  # the motions of the kernel mix the bodies
        # unknowns: the motion, the one of body 3 in units of 1 / ratio, and the work of every point
        unit = np.repeat([1.0, 1.0 / ratio], 3)
        rows = np.einsum("kd,ndq->nkq", ways, moves * unit * holds[:, None, None]).reshape(-1, 6)
        work = np.kron(np.eye(n), np.ones((180, 1)))
        found = linprog(np.r_[-loads * unit, np.zeros(n)], A_ub=np.vstack([np.hstack([rows, -work]), np.r_[np.zeros(6), np.ones(n)]]),
                        b_ub=np.r_[np.zeros(len(rows)), 1.0], bounds=[(None, None)] * 6 + [(0, None)] * n, method="highs")
        most = -found.fun  # at least the share, and at most the share over ``short``
        low, motion, high = share_bounds(loads @ turned, moves @ turned, holds)
        print(f"ratio {ratio}, {trial}: {low:.8f} to {high:.8f}, the programme {most * short:.8f} to {most:.8f}")
        assert found.status == 0 and short * most * (1.0 - 1e-6) <= low <= most * (1.0 + 1e-6)
        assert low <= high * (1.0 + 1e-12) and high - low <= 1e-4 * high
        assert largest_share(loads @ turned, moves @ turned, holds)[0] == low
        slides = np.linalg.norm(moves @ (turned @ motion), axis=1)
        sticks += min(slides[:16].max(), slides[16:].max()) < 1e-5 * slides.max()
    assert sticks  # in some of them one joint does not move at all


@pytest.mark.parametrize("ratio", [1e-2, 1e-4, 1e-6, 1e-9])
def test_a_light_body_on_a_heavy_one_counts(ratio):
    """By hand: the upper body is pushed with 0.97 of what its own joint holds, which is nothing beside the lower joint."""
    moves, holds = two_joints(ratio)
    turned = np.linalg.qr(np.random.default_rng(5).normal(size=(6, 6)))[0]
    loads = np.array([0.0, 0.0, 0.0, 0.97 * ratio, 0.0, 0.0])
    got, _ = largest_share(loads @ turned, moves @ turned, holds)
    assert got == pytest.approx(0.97, rel=1e-5)


def test_a_load_that_nothing_resists_has_no_bound():
    _, weight, moves = face_points()
    assert largest_share(np.array([1.0, 0.0, 0.0]), moves, 0.0 * weight)[0] == math.inf
    assert largest_share(np.zeros(3), moves, weight)[0] == 0.0


def test_a_trace_of_load_on_a_motion_that_nothing_resists_leaves_no_bound():
    """Up to 1e-6 of the loads it is the rounding of an iterate, and the share is that of the rest. But nothing is proven then: the bound says so."""
    moves = np.zeros((4, 2, 2))
    moves[:, 0, 0] = 1.0  # nothing resists the second motion
    for trace, bound in ((0.0, 0.5), (1e-15, 0.5), (1e-9, math.inf), (1e-7, math.inf)):
        low, _, high = share_bounds(np.array([1000.0, 1000.0 * trace]), moves, np.full(4, 500.0))
        assert low == pytest.approx(0.5, rel=1e-9) and high == pytest.approx(bound, rel=1e-9)
    assert share_bounds(np.array([1000.0, 0.01]), moves, np.full(4, 500.0))[0] == math.inf


def test_loads_far_below_the_limit_keep_their_share():
    """One motion that a friction of 2000 N holds, by hand: the load over that. The motion was scaled by the share at every step, and below 0.4 of
    the limit it left the range of the numbers: the share came out as infinite."""
    moves = np.zeros((4, 2, 1))
    moves[:, 0, 0] = 1.0
    for load in (1200.0, 700.0, 2.0, 2.0e-3, 2.0e-9):
        got, motion = largest_share(np.array([load]), moves, np.full(4, 500.0))
        assert got == pytest.approx(load / 2000.0, rel=1e-12) and np.isfinite(motion).all()


@pytest.mark.parametrize("scale", [1e-1, 1e-6, 1e-12])
def test_the_share_goes_with_the_size_of_the_loads(scale):
    random = np.random.default_rng(7)
    for _ in range(30):
        moves, holds, loads = random.normal(size=(12, 2, 3)), random.uniform(0.0, 5.0, 12), random.normal(size=3)
        whole, part = (largest_share(size * loads, moves, holds)[0] for size in (1.0, scale))
        assert math.isfinite(whole) and part == pytest.approx(scale * whole, rel=1e-9)
        ways = random.normal(size=(200, 3))  # no motion gives more than the share
        assert (ways @ loads / (holds @ np.linalg.norm(moves @ ways.T, axis=1))).max() <= whole * (1.0 + ROUTINE_TOL)


def test_the_balance_agrees_with_a_linear_programme():
    """The same question put to an independent solver, with the cone of friction as a polygon of 48 sides inside the round one."""
    random = np.random.default_rng(4)
    angles = 2.0 * np.pi * np.arange(48) / 48
    seen = set()
    for trial in range(24):
        across, along, friction = random.normal(size=(9, 5)), random.normal(size=(9, 2, 5)), random.uniform(0.0, 0.6, 9)
        loads = random.normal(size=5)
        rest, left = balance_rest(loads, across, along, friction)
        ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        columns = (friction[:, None, None] * np.einsum("ki,nim->nkm", ways, along) - across[:, None]).reshape(-1, 5)
        found = linprog(np.zeros(len(columns)), A_eq=columns.T, b_eq=loads / np.linalg.norm(loads), bounds=(0, None), method="highs")
        if found.status == 0:  # the polygon balances the loads: so does the round cone
            assert rest < 1e-6, trial
            seen.add("balanced")
        elif rest > 1e-3:  # the motion that is left proves it: the loads drive it and no point can resist it
            pull = np.linalg.norm(along @ left, axis=1)
            assert left @ loads > 0.0 and (friction * pull - across @ left).max() < 1e-6 * np.linalg.norm(left)
            seen.add("not balanced")
    assert seen == {"balanced", "not balanced"}


# ------------------------------------------------------------------------------------------ blocks and planes
def uniform(q: float):
    mesh = tc.two_blocks(lower=(3, 3, 2), upper=(4, 4, 2))
    return mesh, cc.base_held(), cc.shear_load(mesh, P, q * MU * P), 1.0


def small_on_large(q: float):
    mesh = cc.pushed_block()
    return mesh, cc.study([Fixed(faces=faces(5))], [cc.rubbing()]), traction_vector(mesh, TOP, (q * MU * P, 0.0, -P)), 1.0


def tilted_plane(q: float):
    """Two blocks under their weight on a base whose slope is ``atan(q mu)``."""
    mesh = tc.moved(tc.two_blocks(lower=(3, 3, 2), upper=(4, 4, 2)), rotation_matrix((0.0, 1.0, 0.0), math.atan(q * MU)))
    spec = cc.base_held(loads=[Gravity(acceleration=(0.0, 0.0, -9810.0))])
    return mesh, spec, assemble_loads(mesh, spec, tc.materials_of(spec)), 0.5


@pytest.mark.parametrize("case, q", [(uniform, 0.5), (uniform, 0.99), (small_on_large, 0.8), (small_on_large, 0.999), (tilted_plane, 0.99)])
def test_below_the_limit_the_body_holds(case, q):
    mesh, spec, load, step = case(q)
    result = cc.run(mesh, spec, f_ext=load, steps=cc.steps_of(step))
    row, = result.steps[-1].meta["contacts"]
    print(f"\nshare {share_of(result):.6f}, used {row['friction_used']:.6f}, sliding {result.reports[-1].n_sliding} of {result.reports[-1].n_closed}")
    assert share_of(result) == pytest.approx(q, abs=SHARE_TOL)
    assert result.summary["contact"]["held_by_friction"] and not result.summary["symmetric_tangent"]


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
@pytest.mark.parametrize("case, q", [(uniform, 1.01), (small_on_large, 1.01), (tilted_plane, 1.01)])
def test_above_the_limit_the_body_slides_away(case, q, model):
    mesh, spec, load, step = case(q)
    error = stopped(mesh, spec, f_ext=load, model=model, steps=cc.steps_of(step))
    assert error.code == "contact_slides" and "slides away" in error.message and "body 2" in error.message
    assert error.details["sliding_share"] == pytest.approx(q, abs=SHARE_TOL)
    assert error.details["unbalanced_with_friction"] > 1e-6 >= error.details["unbalanced_with_any_friction"]
    slope = math.atan(q * MU)
    along = f"({math.cos(slope):.3f}, 0.000, {-math.sin(slope):.3f})" if case is tilted_plane else "x"  # down the plane, or the way of the push
    assert error.details["free_motions"] == [f"body 2: translation along {along}"]
    assert error.partial is not None


def test_just_above_the_limit_the_share_names_the_stop():
    """At 1.001 an uneven pressure could still hold the block, so the pressures of the best iterate decide."""
    mesh, spec, load, step = small_on_large(1.001)
    error = stopped(mesh, spec, f_ext=load, steps=cc.steps_of(step))
    assert error.code == "contact_slides" and error.details["sliding_share"] == pytest.approx(1.001, abs=SHARE_TOL)


# ------------------------------------------------------------------------------------------ stops with other names
def test_a_stop_by_the_limit_of_iterations_is_not_a_slide():
    mesh, spec, load, _ = small_on_large(0.8)
    error = stopped(mesh, spec, f_ext=load, steps=cc.steps_of(1.0, min_increment=0.2), controls=NewtonControls(element_device="cpu", threads=1, max_iterations=3))
    assert error.code not in ("contact_slides", "contact_lost") and error.details["sliding_share"] < 0.995
    assert "press the faces together first and push after that" in error.hint


#: By hand: a force along x on the top of the block of 10 x 5 mm (width x height) tips it when it is half the width over the height of the pressing force.
TIPS = 0.5 * 0.01 / 0.005


def ramp(mesh, push: float, first: float = 0.0):
    """The push and the pressure on the top: together, or the pressure first until ``first``."""
    down, aside = traction_vector(mesh, TOP, (0.0, 0.0, -P)), traction_vector(mesh, TOP, (push * P, 0.0, 0.0))
    if not first:
        return down + aside
    return lambda t: min(1.0, t / first) * down + max(0.0, (t - first) / (1.0 - first)) * aside


def grippy():
    return cc.pushed_block(), cc.study([Fixed(faces=faces(5))], [cc.rubbing(5.0)])


def test_a_load_that_tips_the_body_is_not_a_slide():
    mesh, spec = grippy()
    error = stopped(mesh, spec, f_ext=ramp(mesh, 1.1 * TIPS), steps=cc.steps_of(0.25))
    assert error.code != "contact_slides" and "tip a body over or lift it" in error.message
    assert min(error.details["unbalanced_with_friction"], error.details["unbalanced_with_any_friction"]) > 1e-3


def test_a_stop_that_is_neither_is_not_called_a_slide():
    """Pushed at 0.9 of the load that tips it, pressed and pushed together: an equilibrium exists, and pressing first finds it."""
    mesh, spec = grippy()
    error = stopped(mesh, spec, f_ext=ramp(mesh, 0.9 * TIPS), steps=cc.steps_of(0.25))
    assert error.code != "contact_slides" and error.details["sliding_share"] < 0.5 and "tip a body" not in error.message
    assert error.details["unbalanced_with_friction"] < 1e-6 and "press the faces together first and push after that" in error.hint
    result = cc.run(mesh, spec, f_ext=ramp(mesh, 0.9 * TIPS, first=0.5), steps=cc.steps_of(0.25))
    print(f"pressed first: share {share_of(result):.4f}")
    assert share_of(result) == pytest.approx(0.9 * TIPS / 5.0, abs=SHARE_TOL)


def test_a_body_that_only_touches_and_is_pushed_gets_a_name():
    """No pressure at all: whatever is said, it is not an error of the linear solver."""
    mesh, spec = cc.pushed_block(), cc.study([Fixed(faces=faces(5))], [cc.rubbing()])
    error = stopped(mesh, spec, f_ext=traction_vector(mesh, TOP, (0.1 * P, 0.0, 0.0)), steps=cc.steps_of(1.0))
    assert error.code == "contact_lost" or "tip a body over or lift it" in error.message


def test_a_body_that_is_lifted_has_lost_contact():
    mesh = tc.two_blocks()
    error = stopped(mesh, cc.base_held(), f_ext=traction_vector(mesh, TOP, (0.0, 0.0, 1e6)))
    assert error.code == "contact_lost"


@pytest.mark.parametrize("gap", [0.0, 1e-6, 1e-5])
@pytest.mark.parametrize("q", [0.5, 1.5, 3.0])
def test_a_block_pushed_against_an_open_stop(q, gap):
    """Friction holds the block or a stop does. The stop is a third block beside the upper one."""
    base, block, wall = (tc.shift_faces(part, 6 * k) for k, part in enumerate((
        box_mesh((0.03, 0.02, 0.01), (6, 4, 2), body=1), box_mesh((0.01, 0.01, 0.005), (3, 3, 2), origin=(0.004, 0.005, 0.01), body=2),
        box_mesh((0.005, 0.014, 0.008), (1, 3, 2), origin=(0.014 + gap, 0.003, 0.0101), body=3))))
    mesh = tc.merge_meshes([base, block, wall])
    spec = cc.study([Fixed(faces=faces(5, 14))], [cc.rubbing(), cc.rubbing(MU, ((8,), (13,)))], {body: cc.STEEL for body in (1, 2, 3)})
    result = cc.run(mesh, spec, f_ext=traction_vector(mesh, TOP, (q * MU * P, 0.0, -P)), steps=cc.steps_of(0.25))
    joint, stop = result.steps[-1].meta["contacts"]
    area = 1e-4
    print(f"\npushed {q}, gap {gap}: friction {joint['friction_force'][0] / (MU * P * area):.4f}, the stop takes {stop['force_b'][0] / (MU * P * area):.4f}, "
          f"iterations {[r.iterations for r in result.reports]}")
    last = result.steps[-1].meta
    # friction alone holds the block along y, and nothing pushes it there; while the stop is open, x rests on friction too
    assert all(report.converged for report in result.reports) and last["sliding_share"] < 1e-9
    if stop["n_closed"] == 0:
        assert last["sliding_share_beside_open"] == pytest.approx(q, abs=SHARE_TOL) and last["open_contacts"] == [1]
    else:
        assert "sliding_share_beside_open" not in last
    total = np.array(joint["force"]) + np.array(stop["force_b"])
    assert np.allclose(total, [q * MU * P * area, 0.0, -P * area], rtol=0, atol=1e-6 * P * area)
    if gap == 1e-5 and q < 1.0:  # the block gives by more than 1 micrometre before it slides
        assert stop["closed_area"] == 0.0
    if q > 1.0:
        assert stop["force_b"][0] > 0.0


# ------------------------------------------------------------------------------------------ refusals
def plan_of(spec, finite=False, friction=True, **options):
    mesh = tc.two_blocks()
    return plan_contacts(mesh, spec, tc.materials_of(spec), finite=finite, options=options, friction=friction)


@pytest.mark.parametrize("coefficient", [-0.1, math.nan, math.inf])
def test_a_wrong_coefficient_is_refused(coefficient):
    contact = cc.rubbing().model_copy(update={"friction": coefficient})
    plan, = plan_of(cc.base_held(contacts=[contact]))
    assert plan.problem.code == "contact_friction" and plan.problem.kind is InputError and "coefficient" in plan.problem.reason


def test_a_caller_who_does_not_ask_for_friction_is_refused_by_name():
    plan, = plan_of(cc.base_held(), friction=False)
    assert plan.problem.code == "contact_friction" and plan.problem.kind is NotSupportedError
    assert "contact 0 is" in plan.problem.reason and "ccx" in plan.problem.hint


def test_the_other_refusals_still_come_with_friction():
    same = cc.base_held(contacts=[cc.rubbing(sides=((6,), (6, 11)))])
    assert plan_of(same)[0].problem.code == "contact_same_face"
    spec = cc.base_held()
    assert plan_of(spec.model_copy(update={"type": "modal"}))[0].problem.code == "contact_linear_study"
    arc = spec.model_copy(update={"nonlinear": spec.nonlinear.model_copy(update={"arc_length": True})})
    assert plan_of(arc)[0].problem.code == arc_length_refusal().code == "contact_arc_length"


def test_the_options_of_the_stick_stiffness():
    plan, = plan_of(cc.base_held())
    assert plan.stick_stiffness == plan.stiffness and not plan.stick_given
    plan, = plan_of(cc.base_held(), stick_stiffness=2e13)
    assert plan.stick_stiffness == 2e13 and plan.stick_given
    for wrong in ({"stick_stiffness": 0.0}, {"stick_stiffness": math.nan}, {"stick_ratio": -1.0}, {"stick_ratio": None}, {"stick_stiffness": True}):
        with pytest.raises(InputError) as info:
            ContactOptions.of(wrong)
        assert info.value.code == "contact_option"
    with pytest.raises(InputError, match="both set the stick stiffness"):
        ContactOptions.of({"stick_stiffness": 1e13, "stick_ratio": 0.5})
    for contacts in ([cc.touching(*cc.JOINT)], [cc.rubbing(0.0)]):  # nothing would use it
        plans = plan_of(cc.base_held(contacts=contacts), stick_ratio=0.5)
        assert plans[0].index == -1 and plans[0].problem.code == "contact_option" and "no contact has friction" in plans[0].problem.reason
