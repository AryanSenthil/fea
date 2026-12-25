"""Ties on curved faces: the measurement that decides whether ``tie_curved_interface`` stays. Then ties on meshes of the real
mesher, and the two repairs of a joint that is covered in part only.

The decision: the refusal stays. With curved elements a tied cylinder meets every gate of the plan on stress and
displacement, but a pair of rings that is free to move resists a rotation: the energy of the rotations is 7e-7 to 1e-5 of the
seventh eigenvalue on meshes of 32 and 48 elements around, and the gate is 1e-10. With straight edges the bore displacement
misses its gate on the finest mesh too. ``test_the_refusal_stands_and_nothing_of_a_study_gets_past_it``
holds the refusal, the others hold the numbers it rests on.

The models and the way past the refusal are in ``tie_curved_cases.py``. Numbers called measured are from the run in which the
test was written.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import tie_cases as tc
import tie_curved_cases as cc
import tie_oracle as oracle
import tie_static_cases as sc
from tie_static_cases import SIDE

import fea
from fea.core.errors import InputError, NotSupportedError
from fea.core.study import Fixed, ForceLoad, Frictionless, PressureLoad
from fea.fem import ties
from fea.fem.constraints import build_constraints
from fea.fem.recovery import strain_stress_ip
from fea.verify import mms

# the gates of the plan for a curved joint
BORE_GATE = 1e-3  # displacement of the bore against the closed form
STRESS_GATE = 0.05  # radial and hoop stress in the bore
ORDER_GATE = 1.5  # of the error in the energy norm
JUMP_GATE = 0.05  # of the radial stress across the joint, as a share of the pressure
RIGID_GATE = 1e-10  # energy of the six rigid motions over the seventh eigenvalue

LEVELS = (1, 2, 4)
#: Divisions along the radius, around the quarter and along the axis, inner and outer ring, on the first level. The next
#: levels cut every element edge in two and in four, so around the joint an element turns by 22.5, 11.25 and 5.6 degrees
#: (inner) and 15, 7.5 and 3.75 degrees (outer) in the first pair; along the axis it is 5, 2.5, 1.25 mm and 3.3, 1.7, 0.8 mm.
RATIOS = [pytest.param((2, 4, 2), (3, 6, 3), id="2:3"), pytest.param((3, 3, 2), (2, 5, 3), id="3:5")]
#: Divisions of the inner ring along the radius and side that follows -> errors on the first level: bore displacement,
#: radial and hoop stress, jump.
COARSEST = {
    (2, "a"): (1.738e-3, 6.279e-2, 2.119e-2, 2.556e-2), (2, "b"): (1.605e-3, 6.266e-2, 2.037e-2, 2.333e-2),
    (3, "a"): (1.010e-3, 4.018e-2, 1.527e-2, 4.770e-2), (3, "b"): (7.503e-4, 3.937e-2, 1.396e-2, 5.594e-2),
}
SIDES = pytest.mark.parametrize("dependent", ["a", "b"])
WIDE = 0.2 * cc.LENGTH  # m: a position tolerance that lets the coarsest rings through


# --------------------------------------------------------------------------------- the pressed cylinder (plan, test 6)
@pytest.mark.parametrize("inner, outer", RATIOS)
@SIDES
def test_a_tied_cylinder_with_curved_elements_meets_the_closed_form(inner, outer, dependent):
    """Measured on the finest level, over both ratios and both sides: bore displacement 1.8e-5 to 4.5e-5, radial stress 2.3e-3
    to 4.5e-3, hoop stress 1.1e-3 to 1.5e-3, jump 1.7e-3 to 6.5e-3; orders between two levels 1.65 to 2.07 (the finer side
    following 1.94 and more). The energy error is 8.8e-4 (2:3, a) and 6.4e-4 (b). The gates hold on the middle level too
    (2:3 a: 2.99e-4, 1.69e-2, 5.8e-3 and 9.9e-3). On the coarsest the bore displacement misses its gate but for one case, and
    the radial stress (2:3) or the jump (3:5, b) misses as well: pinned in ``COARSEST``."""
    errors = [cc.pressed(inner, outer, dependent, True, level) for level in LEVELS]
    energy = [error.energy for error in errors]
    assert min(sc.order(energy[:2]), sc.order(energy[1:])) >= ORDER_GATE
    for error in errors[1:]:
        assert error.bore <= BORE_GATE
        assert max(error.radial, error.hoop) <= STRESS_GATE
        assert error.jump <= JUMP_GATE
    first, finest = errors[0], errors[-1]
    assert (first.bore, first.radial, first.hoop, first.jump) == pytest.approx(COARSEST[inner[0], dependent], rel=0.02)
    assert finest.report.method == "mortar" and finest.report.least_cover >= ties.COVER_MIN
    # the two curved sides are not the same surface: as a share of the element, the distance falls by 3.3 to 4.0 per level
    shares = [error.report.shift_spread / error.report.edge for error in errors]
    assert shares[0] >= 3.0 * shares[1] >= 9.0 * shares[2] > 0.0


def test_the_tie_adds_little_to_the_error_of_one_mesh():
    """One mesh of the finer division around and along everywhere has an energy error of 6.1e-4 on the finest level, the tied
    rings with the finer side following 6.4e-4."""
    study = cc.pressed_rings().model_copy(update={"contacts": []})
    whole = tc.welded(cc.rings((8, 24, 12), (12, 24, 12)))
    u = cc.solve(whole, study, build_constraints(whole, study)).u
    one = mms.energy_error(whole, u, cc.lame().field, relative=True)
    assert cc.pressed((2, 4, 2), (3, 6, 3), "b", True, 4).energy <= 1.1 * one


def test_matching_rings_answer_as_one_ring():
    """With the same division on both sides every node follows its twin, curved or not."""
    mesh, study = cc.rings((2, 6, 2), (3, 6, 2)), cc.pressed_rings(tie_position_tolerance=WIDE)
    tied = cc.solve(mesh, study, cc.tie_anyway(mesh, study).constraints).u.reshape(-1, 3)
    whole, alone = tc.welded(mesh), study.model_copy(update={"contacts": []})
    one = cc.solve(whole, alone, build_constraints(whole, alone)).u.reshape(-1, 3)
    twin = np.linalg.norm(mesh.nodes[:, None] - whole.nodes[None], axis=2).argmin(axis=1)
    assert sc.relative(tied, one[twin]) <= 1e-10


@SIDES
def test_with_straight_edges_the_same_meshes_miss_the_gates(dependent):
    """The joint and the bore are then prisms. Measured on the finest level at 2:3: bore displacement 1.69e-3 (gate 1e-3), hoop
    stress 0.0399, jump 0.031; on the level before, 6.8e-3, 0.076 and 0.079, and every gate but the order is missed. The order
    of the energy error holds: 1.82 to 1.86."""
    errors = [cc.pressed((2, 4, 2), (3, 6, 3), dependent, False, level) for level in LEVELS]
    assert min(sc.order([a.energy, b.energy]) for a, b in zip(errors, errors[1:], strict=False)) >= ORDER_GATE
    assert errors[2].bore == pytest.approx(1.69e-3, rel=0.02) and errors[2].bore > BORE_GATE
    assert errors[2].hoop == pytest.approx(0.0399, rel=0.02)
    assert min(errors[1].hoop, errors[1].jump) > STRESS_GATE


@SIDES
def test_shear_crosses_a_curved_joint(dependent):
    """The outside turned and pushed along the axis against a fixed bore: the joint carries shear only. Measured, energy error on
    the three levels: 1.09e-2, 3.44e-3, 1.12e-3 with side a following (orders 1.66 and 1.62) and 9.5e-3, 2.4e-3, 6.2e-4 with
    side b (1.96 and 1.98); largest jump of the turning shear on the finest 1.4 % and 0.13 % of its value."""
    field, energy = cc.sheared(), []
    for level in LEVELS:
        mesh = cc.rings((2 * level, 4 * level, 2 * level), (3 * level, 6 * level, 3 * level))
        study = sc.study([Fixed(faces=tc.faces(cc.BORE_FACE))], contacts=cc.ring_contact(), tie_dependent=dependent,
                         tie_position_tolerance=WIDE)
        tie = cc.tie_anyway(mesh, study)
        u = cc.solve(mesh, study, tie.constraints, load=mms.traction_vector(mesh, [cc.OUTER_FACE, *cc.PLANES], field)).u
        energy.append(mms.energy_error(mesh, u, field, relative=True))
    assert min(sc.order(energy[:2]), sc.order(energy[1:])) >= ORDER_GATE
    one, other = cc.joint_stress(mesh, tie, u)
    assert np.abs(one.turning - other.turning).max() <= JUMP_GATE * np.abs(other.turning).max()
    assert np.abs(one.axial - other.axial).max() <= JUMP_GATE * np.abs(other.axial).max()


# ----------------------------------------------------------------------------- the gate that does not hold: free motions
@pytest.mark.parametrize("dependent, coarse, fine", [("a", 1.85e-5, 8.25e-7), ("b", 1.99e-4, 1.05e-5)])
def test_a_free_pair_of_curved_rings_resists_its_rotations(dependent, coarse, fine):
    """This is why the refusal stays. The three translations cost nothing. The three rotations do, because a node that follows is
    not at the weighted place of the nodes it follows: the two curved sides are two different surfaces. The energy falls by a
    factor of 19 to 22 when the elements are halved, so the gate of 1e-10 would take some hundreds of elements around. If this test ever
    fails because the rotations are free, the decision on ``tie_curved_interface`` has to be taken again."""
    for level, worst in ((1, coarse), (2, fine)):
        mesh = cc.closed_rings((1, 16 * level, level), (1, 24 * level, 2 * level))
        energy, report = cc.rigid_energies(mesh, cc.ring_contact()[0], tie_dependent=dependent, tie_position_tolerance=WIDE)
        assert energy[2] <= RIGID_GATE
        assert energy[3] > 1e3 * RIGID_GATE
        assert energy[5] == pytest.approx(worst, rel=0.05)
        assert report.shift_varies  # a study would be refused for this as well: tie_shift_free_body


def test_a_free_pair_with_straight_edges_resists_its_rotations_a_thousand_times_more():
    """Measured 1.55e-2 and 4.1e-3 of the seventh eigenvalue on two levels."""
    mesh = cc.closed_rings((1, 32, 2), (1, 48, 4), curved=False)
    energy, _ = cc.rigid_energies(mesh, cc.ring_contact()[0], tie_dependent="a", tie_position_tolerance=WIDE)
    assert energy[2] <= RIGID_GATE and energy[5] == pytest.approx(4.14e-3, rel=0.05)


@pytest.mark.parametrize("level, code", [(1, "tie_faces_apart"), (2, "tie_partial_overlap"), (4, None)])
def test_the_default_tolerance_does_not_know_curved_facets_either(level, code):
    """Whoever lifts the refusal has this to do too: a facet that bulges is searched as the flat triangle of its corners. Two of
    them are up to an eighth of an element's angle times its edge apart, although the curved facets touch, and the default
    tolerance is 2.5 % of the edge. So rings of 16 against 24 and of 32 against 48 elements around are not joined without a
    larger ``tie_position_tolerance``; the mesher's default is 16 around."""
    mesh = cc.rings((2 * level, 4 * level, 2 * level), (3 * level, 6 * level, 3 * level))
    if code is None:
        assert cc.tie_anyway(mesh, cc.pressed_rings()).report.least_cover >= ties.COVER_MIN
        return
    with pytest.raises(NotSupportedError) as caught:
        cc.tie_anyway(mesh, cc.pressed_rings())
    assert caught.value.code == code


# ------------------------------------------------------------------------------------------------- the refusal stays
def test_the_refusal_stands_and_nothing_of_a_study_gets_past_it(monkeypatch):
    """Every way a study can ask, on a mesh that was tied a moment before for the measurement."""
    mesh = cc.rings((2, 16, 2), (3, 24, 3))
    assert cc.tie_anyway(mesh, cc.pressed_rings()).relation.dependent.size  # it could be built ...
    for name in ("FEA_TIE_CURVED", "FEA_TIES_CURVED", "TIE_CURVED", "FEA_TESTING", "FEA_DEBUG"):
        monkeypatch.setenv(name, "1")
    for method in ties.METHODS:  # ... and is refused with every value of every option
        for dependent in ties.DEPENDENT_CHOICES:
            for tolerance in ({}, {"tie_position_tolerance": WIDE}):
                study = cc.pressed_rings(tie_method=method, tie_dependent=dependent, **tolerance)
                with pytest.raises(NotSupportedError) as caught:
                    ties.build_tied_constraints(mesh, study)
                assert caught.value.code == "tie_curved_interface" and caught.value.hint
                assert ties.unsupported(study, mesh).code == "tie_curved_interface"
    assert set(ties.EXTRA_OPTIONS) == {"tie_method", "tie_dependent", "tie_position_tolerance"}
    for key in ("tie_curved", "tie_allow_curved", "tie_check_flat"):  # a key that sounds like a switch is an error, not ignored
        with pytest.raises(InputError) as unknown:
            ties.build_tied_constraints(mesh, cc.pressed_rings(**{key: True}))
        assert unknown.value.code == "tie_option_invalid"


def test_the_way_past_the_refusal_is_in_the_tests_only():
    """The product asks ``_check_flat`` of every plan, without a condition that a caller could set, and names no switch."""
    source = Path(ties.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    assert not imported & {"os", "environ", "getenv"}  # it cannot read the environment
    assert list(inspect.signature(ties._check_flat).parameters) == ["mesh", "label", "geo"]
    plan = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_plan_one")
    always = [node for node in plan.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and getattr(node.value.func, "id", "") == "_check_flat"]
    assert len(always) == 1  # at the top level of the function: under no condition
    package = Path(fea.__file__).parent
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "past_the_refusal" not in text and "tie_curved_cases" not in text, path
        if path != Path(ties.__file__):
            assert "_check_flat" not in text, path


def test_the_way_past_the_refusal_closes_again():
    kept = ties._check_flat
    with pytest.raises(RuntimeError), cc.past_the_refusal():
        assert ties._check_flat is not kept
        raise RuntimeError
    assert ties._check_flat is kept
    # what a study was given meanwhile is not handed out afterwards, and what it was refused before is not either
    mesh, study = cc.rings((2, 8, 2), (3, 12, 3)), cc.pressed_rings(tie_position_tolerance=WIDE)
    assert ties.unsupported(study, mesh).code == "tie_curved_interface"
    with cc.past_the_refusal():
        assert ties.build_tied_constraints(mesh, study).ties
    assert ties.unsupported(study, mesh).code == "tie_curved_interface"


# ------------------------------------------------------------- curved facets are cut without an inside test (left open before)
@pytest.mark.parametrize("rims, dependent, far, least, change", [
    ((8, 12), "a", 5e-3, 5e-6, 2e-5), ((16, 24), "a", 1e-3, 2e-7, 1e-6), ((16, 24), "b", 1e-5, 0.0, 1e-9)])
def test_points_counted_for_the_neighbour_do_not_limit_the_weights(rims, dependent, far, least, change):
    """Points beside an edge between two facets of the other side can lie outside the facet they are counted for. Measured: up to
    3.6e-3 of a facet at rims of 8 and 12 edges, on 8e-5 of the area; 6.0e-4 on 1.6e-5 of it at 16 and 24. Giving each of
    them to the facet it lies on changes the weights by 9.7e-6, 4.5e-7 and nothing, while they are 2.2e-5, 4.5e-6 and
    8.2e-6 from the reference before and 1.6e-5, 4.5e-6 and 8.2e-6 after. So what limits them is how the curved outline
    is followed, and an inside test alone is not worth its search."""
    mesh = tc.round_pads(*rims, curved=True)
    plan, relation, _ = tc.build_tie(mesh, [tc.bonded((tc.CONE_A,), (tc.CONE_B,))], tie_dependent=dependent)
    pairing = ties.tie_pairing(mesh, plan)
    as_built = cc.weights_from_points(mesh, pairing, pairing.facet_independent, pairing.at_independent)
    assert np.abs(as_built - relation.weights.toarray()).max() <= 1e-12  # made of the same points, by other means
    away = cc.outside(pairing.at_independent)
    assert away.max() <= far
    assert pairing.weight[away > 1e-12].sum() <= 1e-4 * pairing.weight.sum()
    facet, at, moved = cc.with_an_inside_test(mesh, pairing, oracle.locate)
    if least:  # points did change their facet (measured: 73 and 34), and lie on it then
        assert moved > 0 and away.max() > 5e-4 and cc.outside(at).max() <= 1e-4
    else:
        assert moved == 0
    asked = cc.weights_from_points(mesh, pairing, facet, at)
    assert least <= np.abs(asked - as_built).max() <= change
    sides = [tc.side_tris(mesh, [tc.CONE_A]), tc.side_tris(mesh, [tc.CONE_B])]
    reference = oracle.curved_mortar_reference(mesh.nodes, *(sides if dependent == "a" else sides[::-1])).weights
    before, after = np.abs(as_built - reference).max(), np.abs(asked - reference).max()
    assert after <= before * (1.0 + 1e-6) and before <= 1.5 * after


# ------------------------------------------------------------------------------------------ meshes of the real mesher
#: part -> places (axis, mm, body) of the joint on both bodies, of the held face and of the loaded one
MESHER_JOINTS = {
    "two_boxes": ((0, 20.0, 1), (0, 20.0, 2), (0, 0.0, 1), (0, 40.0, 2)),
    "box_on_box": ((2, 10.0, 1), (2, 10.0, 2), (2, 0.0, 1), (2, 25.0, 2)),
}


@pytest.mark.parametrize("force", [(400.0, 0.0, 0.0), (0.0, 0.0, -400.0)], ids=["along-x", "along-z"])
@pytest.mark.parametrize("part", MESHER_JOINTS)
def test_a_tied_part_of_the_mesher_answers_as_its_conformal_mesh(part, force):
    """The mesher makes both bodies without shared nodes in one call. The work of the load on the tied mesh is as near to that on
    the conformal mesh of the same element size as this one is to a mesh of half to a third the size, and the joint hands the whole load
    over. Measured, difference over that mesh error: two_boxes 0.007 to 0.05, box_on_box 0.07 to 0.55."""
    a, b, held, loaded = (cc.plane_face(part, *place) for place in MESHER_JOINTS[part])

    def study(contacts):
        return sc.study([Fixed(faces=tc.faces(held))], [ForceLoad(faces=tc.faces(loaded), vector=force)], contacts=contacts)

    def conformal(size):
        mesh = cc.mesher_parts().mesh(part, size=size)
        return cc.solve(mesh, study([]), build_constraints(mesh, study([]))).work

    best = conformal(0.0014)
    for size in (0.004, 0.0028):
        one = conformal(size)
        for second in (None, 0.7 * size):
            mesh = cc.two_meshes(part, size, second)
            assert np.intersect1d(mesh.face_nodes(a), mesh.face_nodes(b)).size == 0
            tied = ties.build_tied_constraints(mesh, study([tc.bonded((a,), (b,))]))
            report, = tied.reports
            assert report.least_cover >= ties.COVER_MIN and report.transfer_defect <= 1e-12
            solved = cc.solve(mesh, study([]), tied)
            assert abs(solved.work - one) <= abs(one - best)
            handed = np.abs(tied.tie_resultants(solved.stiffness, solved.u, solved.load)[0])
            assert np.abs(handed - np.abs(force)).max() <= 1e-10 * 400.0


@pytest.mark.parametrize("curved", [True, False], ids=["curved", "straight"])
@pytest.mark.parametrize("sizes", [(0.004, 0.0025), (0.003, 0.0028)], ids=["4:2.5", "3:2.8"])
@pytest.mark.parametrize("part", ["pad_on_pad", "boss_on_plate"])
def test_round_faces_of_the_mesher_are_tied(part, sizes, curved):
    """The default recipe makes curved elements, so a flat joint with a round outline has edges curved in its plane. Measured:
    largest weight 1.06 to 1.34, reported hand-over error 1.6e-6 to 1.8e-5 with curved edges and round-off with straight
    ones; the pads with straight rims are covered to 0.9966 and 0.9690 and say so."""
    mesh = cc.two_meshes(part, *sizes, curved=curved)
    a, b = cc.plane_face(part, 2, 6.0, 1), cc.plane_face(part, 2, 6.0, 2)
    assert len(mesh.face_tris([a])) != len(mesh.face_tris([b]))  # two different meshes
    plan, relation, report = tc.build_tie(mesh, [tc.bonded((a,), (b,))])
    size = 0.02
    assert report.method == "mortar" and report.n_tied == report.n_total
    assert np.abs(relation.weights.sum(axis=1) - 1.0).max() <= 1e-13
    linear = mesh.nodes @ np.array([[1.0, 0.3], [-0.4, 1.0], [0.2, 0.7]])
    assert np.abs(relation.weights @ linear - linear[relation.dependent]).max() <= 1e-10 * size
    assert relation.area.min() > 0.0 and report.largest_weight < ties.WEIGHT_MAX
    assert report.transfer_defect <= (5e-5 if curved else 1e-12)
    covered = curved or part == "boss_on_plate"
    assert (report.least_cover >= ties.COVER_MIN) == covered and bool(report.notes) != covered
    assert plan.least_cover >= ties.COVER_FLOOR


@pytest.mark.slow
def test_a_shaft_in_a_hub_from_the_mesher():
    """The most common curved joint. It is refused; past the refusal the default tolerance does not reach over the flat triangles,
    and with a larger one the rotations cost 1.4e-7 to 1.7e-7 of the seventh eigenvalue (gate 1e-10)."""
    size = 0.003
    mesh = cc.two_meshes("shaft_in_hub", size)
    faces = [face.id for face in cc.mesher_parts().model("shaft_in_hub").faces
             if face.surface_type == "cylinder" and abs(face.bbox[3] - 0.01) < 1e-6]
    contact = tc.bonded(faces[:1], faces[1:])
    assert ties.unsupported(tc.tie_study([contact]), mesh).code == "tie_curved_interface"
    with pytest.raises(NotSupportedError) as caught:
        cc.tie_anyway(mesh, tc.tie_study([contact]))
    assert caught.value.code == "tie_partial_overlap"
    energy, report = cc.rigid_energies(mesh, contact, tie_position_tolerance=0.1 * size)
    assert report.least_cover >= ties.COVER_MIN
    assert energy[2] <= RIGID_GATE and 1e2 * RIGID_GATE < energy[5] < 1e-6


# ------------------------------------------------------------------------- a joint that is covered in part: two repairs
def test_the_joint_of_nitsche_passes_a_uniform_stress():
    """The method the lap joint is compared with is right in itself: a uniform stress is exact on meshes that do not match."""
    mesh, p = tc.two_blocks(), 1e6
    study = sc.study([Frictionless(faces=tc.faces(sc.BASE, 1, 3))], [PressureLoad(faces=tc.faces(sc.TOP), magnitude=p)])
    plan, = ties.plan_ties(mesh, study)
    supports = build_constraints(mesh, study, require_restraint=False)
    joint = cc.nitsche(mesh, plan)
    assert abs(joint - joint.T).max() <= 1e-12 * abs(joint).max()
    solved = cc.solve(mesh, study, supports, extra_stiffness=joint)
    stress = strain_stress_ip(mesh, sc.materials_of(study), solved.u)[1]
    assert np.abs(stress - [0.0, 0.0, -p, 0.0, 0.0, 0.0]).max() <= 1e-10 * p
    assert np.linalg.eigvalsh(supports.reduce_matrix(solved.stiffness).toarray())[0] > 0.0
    assert mesh.nodes[:, 0].max() == pytest.approx(SIDE)


KEPT = 99  # face id of the facets that are tied


@pytest.mark.slow
@pytest.mark.parametrize("force", [(1000.0, 0.0, 0.0), (0.0, 0.0, -20.0)], ids=["pulled", "bent"])
def test_two_repairs_of_the_lap_joint_against_its_conformal_mesh(force, monkeypatch):
    """Two plates that overlap over 40 of their 100 mm, meshed by the mesher. The product refuses the joint. Error of the work of the
    load against a conformal mesh of 1.5 mm, at 5 mm and 4 mm (the finer lower face of plate 2 follows, its elements 0.7 of that):

    =====================================  ==================  ==================
    way                                    pulled              bent
    =====================================  ==================  ==================
    conformal mesh of the same size        -8.9e-3, -6.1e-3    -8.2e-3, -5.5e-3
    Nitsche, gamma 2                       -8.3e-3, -5.8e-3    -7.6e-3, -4.9e-3
    dual functions on the covered part     -1.03e-2, -7.5e-3   -9.2e-3, -5.4e-3
    =====================================  ==================  ==================

    The second repair ties the facets covered to a half and leaves the others out. With a lower limit an integral of a dual
    function vanishes on some meshes, and with the coarser side following half the meshes are refused for a weight above
    ``WEIGHT_MAX`` even at a half."""
    lower, upper, held, loaded = (cc.plane_face("lap_joint", *place) for place in ((2, 5.0, 1), (2, 5.0, 2), (0, 0.0, 1), (0, 160.0, 2)))

    def study(contacts, **extra):
        return cc.lap_study(contacts, Fixed(faces=tc.faces(held)), ForceLoad(faces=tc.faces(loaded), vector=force), **extra)

    def conformal(size):
        mesh = cc.mesher_parts().mesh("lap_joint", size=size)
        return cc.solve(mesh, study([]), build_constraints(mesh, study([]))).work

    best = conformal(0.0015)
    for size in (0.005, 0.004):
        one = abs(conformal(size) / best - 1.0)
        mesh = cc.two_meshes("lap_joint", size, 0.7 * size)
        contact = tc.bonded((lower,), (upper,))
        assert ties.unsupported(study([contact]), mesh).code == "tie_partial_overlap"
        plan, = ties.plan_ties(mesh, study([contact], tie_method="collocation", tie_dependent="b"))

        joined = cc.solve(mesh, study([]), build_constraints(mesh, study([]), require_restraint=False), extra_stiffness=cc.nitsche(mesh, plan))
        assert abs(joined.work / best - 1.0) <= one

        kept = cc.kept_facets(mesh, plan, 0.5, KEPT)
        with monkeypatch.context() as limits:
            limits.setattr(ties, "COVER_FLOOR", 0.5)
            part = study([tc.bonded((lower,), (KEPT,))], tie_dependent="b")
            tied = ties.build_tied_constraints(kept, part)
        report, = tied.reports
        assert report.largest_weight <= 2.0 and report.max_shift <= 1e-12 and tied.ties[0].area.min() > 0.0
        assert abs(cc.solve(kept, part, tied).work / best - 1.0) <= 1.3 * one
