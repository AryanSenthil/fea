"""Friction on uniform states between meshes that do not match: everything by hand.

Without lateral strain (nu = 0) a pressure and a shear on the outside make one uniform stress in both blocks. The upper block is held by the
joint alone. Sticking, it moves aside by the shear of the material and the give of the joint, ``tau 2 H / G + tau / Kt``; sliding, the shear
at every point is the coefficient times its pressure.
"""

from __future__ import annotations

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, rotation_matrix, traction_vector

from fea.core.errors import ConvergenceError
from fea.core.study import Displacement, Fixed, Frictionless

#: Gates of the design (benchmarks 1 and 2). With large deformation a dead load gives the closed form of small strain to the strain itself.
UNIFORM_TOL, STRAINS = 1.0e-9, 2.0
#: The same model turned in space, at half the friction limit, relative.
TURNED_TOL = 1.0e-6
G = cc.E / 2.0  # Pa, with nu = 0
TURN = rotation_matrix((1.0, 2.0, 0.5), 0.7)
TOP = 12


def blocks(turn=np.eye(3)):
    return tc.moved(tc.two_blocks(lower=(4, 4, 2), upper=(5, 5, 2)), turn)


def turned_load(load: np.ndarray, turn) -> np.ndarray:
    return (load.reshape(-1, 3) @ np.asarray(turn).T).ravel()


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("ratio", [1.0, 0.01])
@pytest.mark.parametrize("turn", [np.eye(3), TURN], ids=["flat", "tilted"])
def test_a_sticking_joint_passes_pressure_and_shear(turn, ratio, following):
    shear = 0.5 * cc.MU * cc.P
    mesh, spec = blocks(turn), cc.base_held()
    contacts = cc.contact_set(mesh, spec, following=following, stick_ratio=ratio)
    states = cc.watched_states(contacts)
    result = cc.run(mesh, spec, contacts=contacts, f_ext=turned_load(cc.shear_load(blocks(), cc.P, shear), turn), controls=cc.TIGHT)
    plan, last = contacts.plans[0], result.steps[-1]
    assert plan.stick_stiffness == pytest.approx(ratio * plan.stiffness, rel=1e-15) and plan.friction == cc.MU
    stress = cc.off_sheared(last, cc.P, shear, turn)
    hand = shear * 2 * tc.HEIGHT / G + shear / plan.stick_stiffness
    shift = np.abs((result.u @ turn)[mesh.face_nodes(TOP)] / hand - [1.0, 0.0, 0.0])[:, :2].max()
    size = np.abs(np.linalg.norm(cc.point_shear(contacts, states[-1][1]), axis=1) / shear - 1.0).max()
    print(f"\nstress {stress:.1e} of P, shift {shift:.1e}, shear at the points {size:.1e}, iterations {[r.iterations for r in result.reports]}")
    assert max(stress, shift, size) < UNIFORM_TOL
    side = mesh.face_nodes(tc.LOWER_TOP if following == "a" else tc.UPPER_BOTTOM)
    sign = -1.0 if following == "b" else 1.0  # the lower block drags the upper one back, the upper one takes the lower one along
    nodal, slip = last.node_fields["contact_shear"], last.node_fields["contact_slip"]
    assert np.abs(nodal[side] / shear - sign * turn[:, 0]).max() < UNIFORM_TOL and np.isnan(np.delete(nodal, side, axis=0)).all()
    assert np.abs(slip[side] / (shear / plan.stick_stiffness) + sign * turn[:, 0]).max() < 1e-7
    row, = last.meta["contacts"]
    area = tc.SIDE**2
    assert np.allclose(row["friction_force"], shear * area * turn[:, 0], rtol=0, atol=UNIFORM_TOL * cc.P * area)  # on the lower block
    assert np.allclose(np.add(row["friction_force"], row["friction_force_b"]), 0.0, atol=1e-12 * cc.P * area)
    assert np.allclose(row["force"], area * turn @ [shear, 0.0, -cc.P], rtol=0, atol=UNIFORM_TOL * cc.P * area)
    assert row["max_shear"] == pytest.approx(shear, rel=UNIFORM_TOL) and row["friction_used"] == pytest.approx(0.5, rel=UNIFORM_TOL)
    assert row["sliding_area"] == 0.0 and row["sticking_area"] == pytest.approx(area, rel=1e-12)
    assert row["max_elastic_slip"] == pytest.approx(shear / plan.stick_stiffness, rel=UNIFORM_TOL)
    assert (row["friction"], row["stick_stiffness"]) == (cc.MU, plan.stick_stiffness)
    assert last.meta["sliding_share"] == pytest.approx(0.5, rel=1e-8)


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("turn", [np.eye(3), TURN], ids=["flat", "tilted"])
def test_with_large_deformation_a_sticking_joint_is_right_to_the_strain(turn, following):
    shear, strain = 0.5 * cc.MU * cc.P, cc.P / cc.E
    mesh, spec = blocks(turn), cc.base_held()
    contacts = cc.contact_set(mesh, spec, finite=True, following=following)
    states = cc.watched_states(contacts)
    result = cc.run(mesh, spec, model="svk", contacts=contacts, f_ext=turned_load(cc.shear_load(blocks(), cc.P, shear), turn), controls=cc.TIGHT)
    pressure = np.abs(contacts.pressure(contacts.gap(result.u)) / cc.P - 1.0).max()
    size = np.abs(np.linalg.norm(cc.point_shear(contacts, states[-1][1]), axis=1) / shear - 1.0).max()
    print(f"\nstrain {strain:.1e}: pressure {pressure:.1e}, shear {size:.1e}")
    assert max(pressure, size) < STRAINS * strain


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_sliding_joint_carries_the_coefficient_times_the_pressure(model, following):
    """The top is moved beyond what friction can follow, obliquely, on a joint whose pressure is not uniform."""
    mesh = cc.pushed_block()
    spec = cc.base_held(Displacement(faces=faces(TOP), ux=1.5e-5, uy=0.4e-5))
    contacts = cc.contact_set(mesh, spec, finite=model == "svk", following=following)
    states = cc.watched_states(contacts)
    result = cc.run(mesh, spec, model=model, contacts=contacts, f_ext=traction_vector(mesh, TOP, (0.0, 0.0, -cc.P)))
    u, state = states[-1]
    pressure = contacts.pressure(contacts.gap(u))
    closed = pressure > 0.0
    shear = cc.point_shear(contacts, state)
    size = np.linalg.norm(shear, axis=1)
    off = np.abs(size[closed] / (cc.MU * pressure[closed]) - 1.0).max()
    moved = state.slip - states[-2][1].slip  # nearly straight: the shear follows the slide of the last increment
    along = np.einsum("ni,ni->n", shear, moved)[closed] / size[closed] / np.linalg.norm(moved[closed], axis=1)
    row, = result.steps[-1].meta["contacts"]
    print(f"\n{model}: {closed.sum()} points, shear over the limit {off:.1e}, direction at least {along.min():.5f}, sliding {row['sliding_area']:.4g} m^2")
    assert state.sliding[closed].all() and off < UNIFORM_TOL
    assert along.min() > 0.99
    assert row["friction_used"] == pytest.approx(1.0, abs=1e-9) and row["sticking_area"] == 0.0
    assert result.reports[-1].n_sliding == closed.sum() == result.reports[-1].n_closed
    assert row["force_b"][0] < 0.0 < row["friction_force"][0]  # the lower block holds the upper one back
    assert "sliding_share" not in result.steps[-1].meta  # the top is guided: friction alone holds nothing


def test_a_uniform_state_at_the_limit():
    """The whole face slides under a shear of the limit on the sides, and the slide is the push less the shear of the material."""
    push = 2e-5
    mesh, spec = tc.two_blocks(), cc.base_held(Displacement(faces=faces(TOP), ux=push, uy=0.0))
    contacts = cc.contact_set(mesh, spec)
    states = cc.watched_states(contacts)
    result = cc.run(mesh, spec, contacts=contacts, f_ext=cc.shear_load(mesh, cc.P, cc.MU * cc.P), controls=cc.TIGHT)
    slide = np.linalg.norm(states[-1][1].slip, axis=1)
    want = push - cc.MU * cc.P / G * 2 * tc.HEIGHT
    assert cc.off_sheared(result.steps[-1], cc.P, cc.MU * cc.P) < UNIFORM_TOL
    assert np.abs(slide / want - 1.0).max() < UNIFORM_TOL


@pytest.mark.parametrize("coefficients", [(0.2, 0.5), (0.5, 0.2)])
def test_each_contact_has_its_own_coefficient(coefficients):
    """Three blocks: every joint carries the same shear, so the weaker one decides. 0.19 of the pressure holds and 0.21 does not."""
    mesh = cc.stack(0.0, 0.0)
    spec = cc.base_held(contacts=[cc.rubbing(coefficients[0], ((6,), (11,))), cc.rubbing(coefficients[1], ((12,), (17,)))], bodies=(1, 2, 3))
    result = cc.run(mesh, spec, f_ext=cc.shear_load(mesh, cc.P, 0.19 * cc.P, 3), controls=cc.TIGHT)
    assert cc.off_sheared(result.steps[-1], cc.P, 0.19 * cc.P) < UNIFORM_TOL
    assert result.steps[-1].meta["sliding_share"] == pytest.approx(0.95, rel=1e-6)
    assert [row["friction_used"] for row in result.steps[-1].meta["contacts"]] == pytest.approx([0.19 / mu for mu in coefficients], rel=1e-6)
    with pytest.raises(ConvergenceError) as info:
        cc.run(mesh, spec, f_ext=cc.shear_load(mesh, cc.P, 0.21 * cc.P, 3))
    assert info.value.code == "contact_slides"
    moving = "body 3" if coefficients[1] == 0.2 else "bodies 2 and 3"
    print(f"\n{moving}: {info.value.message}")


def test_oblique_supports_give_the_answer_of_straight_ones():
    """Rotated nodal axes: the whole model turned in space, supports that slide on its planes, some points sliding."""
    answers = []
    for turn in (np.eye(3), TURN):
        mesh = tc.moved(tc.two_blocks(), turn)
        spec = cc.study([Frictionless(faces=faces(1, 3, 5, 9))], [cc.rubbing()])
        load = traction_vector(mesh, TOP, turn @ [0.5 * cc.MU * cc.P, 0.0, -cc.P])
        result = cc.run(mesh, spec, f_ext=load, controls=cc.TIGHT, contact_options={"following": "b"})
        answers.append((result.u @ turn, result.reports[-1].n_sliding, result.summary["oblique_nodes"]))
    off = np.abs(answers[0][0] - answers[1][0]).max() / np.abs(answers[0][0]).max()
    print(f"\nturned against straight {off:.1e}, points sliding {answers[0][1]} and {answers[1][1]}")
    assert answers[1][2] > 0 and off < TURNED_TOL


def test_a_starting_gap_leaves_its_moment_with_small_deformation_and_none_with_large():
    """Known and reported to the reader of the design: the forces act at the undeformed places, a gap ``g0`` apart, which leaves ``T g0``."""
    gap = 1e-5
    mesh = tc.two_blocks(gap=gap)
    spec = cc.study([Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=5e-6, uy=0.0, uz=-(gap + 2e-5))], [cc.rubbing()], {1: cc.NO_LATERAL, 2: cc.NO_LATERAL})
    for model in ("linear_elastic", "svk"):
        contacts = cc.contact_set(mesh, spec, finite=model == "svk")
        states = cc.watched_states(contacts)
        result = cc.run(mesh, spec, model=model, contacts=contacts)
        force = contacts.evaluate(states[-1][0], tangent=False, state=states[-1][1]).force.reshape(-1, 3)
        at = mesh.nodes + (result.u if model == "svk" else 0.0)
        moment = np.linalg.norm(np.cross(at - at.mean(axis=0), force).sum(axis=0))
        friction = np.linalg.norm(force[tc.body_nodes(mesh, 2), :2].sum(axis=0))
        size = np.linalg.norm(force, axis=1).sum() * tc.SIDE
        print(f"\n{model}: moment {moment:.6g} N m, T g0 {friction * gap:.6g} N m, over force times size {moment / size:.1e}")
        assert friction > 0.0
        if model == "svk":
            assert moment < 1e-13 * size
        else:
            assert moment == pytest.approx(friction * gap, rel=1e-4)
