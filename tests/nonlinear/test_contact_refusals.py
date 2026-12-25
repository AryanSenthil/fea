"""What contact in the nonlinear driver refuses or stops at, each by its code, with a hint and with the work done before the stop."""

from __future__ import annotations

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, pressure_vector

from fea.core.errors import ConvergenceError, InputError, NotSupportedError
from fea.core.geometry import FacesById
from fea.core.study import Contact, Displacement, Fixed, Frictionless, GeneralContact, RigidWall
from fea.core.testing import box_mesh
from fea.nonlinear.contact import SLIP_LIMIT, SLIP_LIMIT_MAX, ContactOptions, ContactSet, plan_contacts
from fea.nonlinear.driver import NewtonControls, solve_nonlinear

TOP = 12


def refused(study, mesh=None, **options):
    """The first problem among the plans, raised as ``ContactSet`` raises it."""
    mesh = tc.two_blocks() if mesh is None else mesh
    plans = plan_contacts(mesh, study, tc.materials_of(study), finite=False, options=options)  # raises nothing itself
    with pytest.raises((InputError, NotSupportedError)) as info:
        ContactSet(mesh, plans)
    assert info.value.hint
    return info.value


# ------------------------------------------------------------------------------------------ before the run
def test_friction_is_refused_by_name():
    error = refused(cc.guided(contacts=[cc.touching(*cc.JOINT, kind="frictional", friction=0.2)]))
    assert isinstance(error, NotSupportedError) and error.code == "contact_friction" and "ccx" in error.hint


def test_general_contact_and_rigid_walls_are_problems_of_the_whole_study():
    spec = cc.guided(contacts=[])
    general = spec.model_copy(update={"general_contact": GeneralContact()})
    assert refused(general).code == "contact_general"
    wall = spec.model_copy(update={"rigid_walls": [RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))]})
    assert refused(wall).code == "contact_rigid_wall"
    plan, = plan_contacts(tc.two_blocks(), general, tc.materials_of(general), finite=False)
    assert plan.index == -1 and not plan.ok


def test_a_body_that_touches_itself():
    assert refused(cc.guided(contacts=[cc.touching((6,), (5,))])).code == "contact_self"


def test_a_face_has_one_side_and_one_contact():
    error = refused(cc.guided(contacts=[cc.touching((6,), (6, 11))]))
    assert isinstance(error, InputError) and error.code == "contact_same_face"
    for other in ("frictionless", "bonded"):
        twice = cc.guided(contacts=[cc.touching(*cc.JOINT), Contact(kind=other, faces_a=faces(6), faces_b=faces(8))])
        assert refused(twice).code == "contact_same_face"


@pytest.mark.parametrize("kind", ["static", "modal", "buckling"])
def test_a_linear_study_has_no_place_for_contact(kind):
    assert refused(cc.guided().model_copy(update={"type": kind})).code == "contact_linear_study"


def test_arc_length_is_refused_by_the_plan_and_by_the_driver():
    mesh, spec = tc.two_blocks(), cc.guided()
    arc = spec.model_copy(update={"nonlinear": spec.nonlinear.model_copy(update={"arc_length": True})})
    assert refused(arc).code == "contact_arc_length"
    with pytest.raises(NotSupportedError) as info:
        cc.run(mesh, spec, f_ext=pressure_vector(mesh, TOP, cc.P), controls=NewtonControls(element_device="cpu", threads=1, arc_length=True))
    assert info.value.code == "contact_arc_length"


def test_sides_that_share_nodes_cannot_part():
    mesh = box_mesh((0.02, 0.02, 0.02), (2, 2, 2))
    mesh.tet_body[mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 2] > 0.01] = 2
    halves = mesh.nodes[mesh.tris[:, :3]].mean(axis=1)[:, 2]
    mesh.tri_face[(mesh.tri_face == 1) & (halves > 0.01)] = 7  # one side face of the box in two parts, which share the nodes of the cut
    error = refused(cc.study([Fixed(faces=faces(5))], [cc.touching((1,), (7,))]), mesh)
    assert isinstance(error, InputError) and error.code == "contact_shared_nodes"


def test_nothing_in_reach():
    error = refused(cc.guided(), tc.two_blocks(gap=1e-3), reach=1e-4)
    assert isinstance(error, InputError) and error.code == "contact_no_facing_area" and "nl_contact_reach" in error.hint


@pytest.mark.parametrize("options", [{"following": "c"}, {"stiffness": 0.0}, {"stiffness": True}, {"stiffness_factor": -1.0}, {"stiffness_factor": None},
                                     {"reach": float("nan")}, {"slip_limit": 0.31}, {"wrong": 1}])
def test_an_option_with_a_wrong_value(options):
    assert refused(cc.guided(), **options).code == "contact_option"


def test_options_that_are_taken():
    chosen = ContactOptions.of({"slip_limit": SLIP_LIMIT_MAX, "following": "a"})
    assert ContactOptions.of(chosen) is chosen and ContactOptions.of(None) == ContactOptions()
    mesh, spec = tc.two_blocks(), cc.guided()
    plan, = plan_contacts(mesh, spec, tc.materials_of(spec), finite=False, options={"slip_limit": 0.2, "stiffness": 3e14})
    assert plan.ok and plan.stiffness == 3e14 and plan.stiffness_given and any("slip limit was raised" in note for note in plan.notes)
    plain, = plan_contacts(mesh, spec, tc.materials_of(spec), finite=False)
    assert plain.slip_limit == SLIP_LIMIT and not plain.stiffness_given and not plain.notes


def test_a_plan_without_a_mesh_judges_the_kind_alone():
    spec = cc.guided()
    plan, = plan_contacts(None, spec, None, finite=False)
    assert plan.ok and plan.n_points == 0
    with pytest.raises(InputError) as info:
        ContactSet(tc.two_blocks(), [plan])
    assert info.value.code == "contact_option"
    assert not plan_contacts(None, spec.model_copy(update={"contacts": [Contact(kind="bonded", faces_a=FacesById(ids=[6]), faces_b=FacesById(ids=[11]))]}),
                             None, finite=False)


def test_a_set_made_for_another_kind_of_deformation():
    mesh, spec = tc.two_blocks(), cc.guided()
    with pytest.raises(InputError) as info:
        cc.run(mesh, spec, model="svk", contacts=cc.contact_set(mesh, spec, finite=False), f_ext=pressure_vector(mesh, TOP, cc.P))
    assert info.value.code == "contact_kinematics"


def test_a_block_without_side_supports_is_free_in_three_ways():
    mesh, spec = tc.two_blocks(), cc.study([Fixed(faces=faces(5))])
    motions = cc.contact_set(mesh, spec).free_motions(cc.supports_of(mesh, spec))
    assert motions.with_contact == ("body 2: translation along x", "body 2: translation along y", "body 2: rotation about z")
    assert len(motions.without_contact) == 6 and motions.problem.code == "contact_free_motion"
    with pytest.raises(InputError) as info:
        cc.run(mesh, spec, f_ext=pressure_vector(mesh, TOP, cc.P))
    assert info.value.code == "contact_free_motion" and "body 2: rotation about z" in info.value.message


def test_a_block_with_side_supports_is_held_by_contact_alone():
    mesh, spec = tc.two_blocks(), cc.guided()
    motions = cc.contact_set(mesh, spec).free_motions(cc.supports_of(mesh, spec))
    assert motions.problem is None and motions.held_by_contact and "body 2: translation along z" in motions.note


# ------------------------------------------------------------------------------------------- in the run
def stopped(mesh, spec, *, reports_last: bool = True, **more) -> ConvergenceError:
    with pytest.raises(ConvergenceError) as info:
        cc.run(mesh, spec, **more)
    error = info.value
    assert error.hint and not error.reports[-1].converged
    assert error.partial.state.load_factor == pytest.approx(max([r.load_factor for r in error.reports if r.converged], default=0.0))
    return error


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_block_pulled_off_from_the_start(model):
    mesh = tc.two_blocks()
    error = stopped(mesh, cc.guided(), model=model, f_ext=-pressure_vector(mesh, TOP, cc.P), steps=cc.steps_of(0.05, 0.2))
    assert error.code == "contact_lost" and "body 2: translation along z" in error.message
    assert not error.partial.steps


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_block_pressed_and_then_pulled_off(model):
    """The load goes up, and back through zero at the load factor 5/6."""
    mesh = tc.two_blocks()
    load = pressure_vector(mesh, TOP, cc.P)
    error = stopped(mesh, cc.guided(), model=model, f_ext=lambda t: (2.0 * t if t <= 0.5 else 2.5 - 3.0 * t) * load, steps=cc.steps_of(0.1),
                    controls=NewtonControls(element_device="cpu", threads=1, load_points=(0.5,)))
    assert error.code == "contact_lost"
    assert error.partial.state.load_factor == pytest.approx(5.0 / 6.0, abs=1e-5)
    assert len(error.partial.steps) > 5 and error.partial.steps[-1].meta["contacts"][0]["status"] == "closed"


def test_only_the_body_that_is_lost_is_named():
    """The upper of three blocks is pulled off, the middle one is pressed down: that one stays held."""
    mesh = cc.stack(0.0, 0.0)
    spec = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [cc.touching((6,), (11,)), cc.touching((12,), (17,))],
                    {body: cc.STEEL for body in (1, 2, 3)})
    load = 3.0 * pressure_vector(mesh, 12, cc.P) - pressure_vector(mesh, 18, cc.P)
    error = stopped(mesh, spec, f_ext=load, steps=cc.steps_of(0.05, 0.2))
    assert error.code == "contact_lost" and "body 3" in error.message and "body 2" not in error.message


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_slide_over_the_limit(model):
    mesh = cc.small_on_large()
    spec = cc.study([Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=1e-3, uy=0.0)])
    error = stopped(mesh, spec, model=model, f_ext=pressure_vector(mesh, TOP, cc.P), steps=cc.steps_of(0.05))
    assert error.code == "contact_slid_too_far" and "nl_contact_slip_limit" in error.hint
    row, = error.partial.steps[-1].meta["contacts"]
    assert 0.0 < row["slip_over_edge"] <= SLIP_LIMIT


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_gap_that_closes_from_the_end_of_the_reach(model):
    mesh = tc.two_blocks(gap=9.5e-4)
    spec = cc.guided(Displacement(faces=faces(TOP), uz=-1e-3))
    error = stopped(mesh, spec, model=model, contact_options={"reach": 1e-3}, steps=cc.steps_of(0.2))
    assert error.code == "contact_reach_too_small" and "nl_contact_reach" in error.hint
    assert error.partial.state.load_factor == pytest.approx(0.8) and len(error.partial.steps) == 4
    assert cc.run(mesh, spec, model=model, contact_options={"reach": 2e-3}, steps=cc.steps_of(0.2)).summary["contact"]["contacts"][0]["n_closed"] > 0


def test_the_driver_takes_no_other_contact_object():
    mesh, spec = tc.two_blocks(), cc.guided()
    contacts = cc.contact_set(tc.two_blocks(lower=(2, 2, 1)), spec)
    with pytest.raises(InputError):
        solve_nonlinear(mesh, tc.materials_of(spec), f_ext=np.zeros(mesh.n_dof), constraints=cc.supports_of(mesh, spec), contact=contacts)
