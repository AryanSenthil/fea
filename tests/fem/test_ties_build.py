"""What is built for a bonded contact between separate meshes: options, side choice, plan, report, refusals.

The weights themselves are tested in ``test_ties_weights.py``.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import subprocess
import sys
import warnings
import weakref

import numpy as np
import pytest
import tie_cases as tc
import tie_oracle as oracle

import fea.ccx.contact as ccx_contact
from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.geometry import EdgesBetween, FacesByName
from fea.core.study import Amplitude, Contact, Displacement, EdgeDisplacement, Fixed, Frictionless
from fea.core.testing import box_mesh
from fea.fem import ties
from fea.fem.constraints import Constraints, build_constraints
from fea.fem.mpc import TiedConstraints, compose, joint_conductance
from fea.nonlinear.models import FINITE_MODELS, MODELS

SIDE = 0.02  # m: side length of the joint of ``tc.two_blocks``
CONES = [tc.bonded((tc.CONE_A,), (tc.CONE_B,))]


def refused(code: str, mesh, contacts=None, *, kind=NotSupportedError, **extra):
    """Build the tie and give back the refusal, after checking its code, its kind and that it has a hint."""
    with pytest.raises(kind) as caught:
        tc.build_tie(mesh, contacts, **extra)
    error = caught.value
    assert error.code == code, error
    assert isinstance(error.hint, str) and error.hint.strip()
    assert "bonded contact" in error.message
    return error


# ------------------------------------------------------------------------- one rule for both solvers
def test_the_calculix_cards_use_the_side_choice_of_the_tie():
    assert ccx_contact.choose_dependent is ties.choose_dependent
    assert ccx_contact._Side is ties._Side and ccx_contact._side is ties._side
    assert ccx_contact.supported_nodes is ties.supported_nodes
    assert ccx_contact.MESH_TIE_TOL == ties.MESH_TIE_TOL == 0.10
    assert ccx_contact.AREA_TIE_TOL == ties.AREA_TIE_TOL == 0.01


def test_the_tie_module_does_not_import_the_calculix_package():
    code = "import sys, fea.fem.ties; bad = sorted(m for m in sys.modules if m.startswith('fea.ccx')); assert not bad, bad"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("lower, upper, supports, expected", [
    ((2, 2, 1), (3, 3, 1), (), "b"),  # the finer mesh follows
    ((3, 3, 1), (2, 2, 1), (), "a"),
    ((2, 2, 1), (3, 3, 1), (7,), "a"),  # face 7 touches side b: a side with supported nodes does not follow
    ((2, 2, 1), (3, 3, 1), (1,), "b"),
    ((2, 2, 1), (3, 3, 1), (7, 1), "b"),  # supports on both sides: the finer mesh again
    ((2, 2, 1), (2, 2, 1), (), "a"),  # alike: side a
])
def test_the_dependent_side_is_the_one_the_calculix_cards_take(lower, upper, supports, expected):
    mesh = tc.two_blocks(lower=lower, upper=upper)
    study = tc.tie_study(supports=[Fixed(faces=tc.faces(face)) for face in supports])
    plan = ties.plan_ties(mesh, study)[0]
    card = ccx_contact.plan_contacts(study, mesh)[0]
    assert plan.dependent == card.dependent == expected
    assert plan.reason == card.reason and not plan.swapped


def test_supported_nodes_are_the_nodes_of_the_supported_faces():
    mesh = tc.two_blocks()
    study = tc.tie_study(supports=[Fixed(faces=tc.faces(7)), Fixed(faces=tc.faces(1, 3))])
    assert np.array_equal(ties.supported_nodes(study, mesh), np.unique(tc.side_tris(mesh, [1, 3, 7])))
    assert ties.supported_nodes(tc.tie_study(), mesh).size == 0
    study = tc.tie_study(supports=[Fixed(faces=FacesByName(names=["lid"]))])
    with pytest.raises(InputError) as caught:
        ties.supported_nodes(study, mesh)
    assert caught.value.code == "unresolved_selector" and "resolve_study" in caught.value.hint
    with pytest.raises(InputError) as caught:
        ties.supported_nodes(study, mesh, hint="do this first")
    assert caught.value.hint == "do this first"


# --------------------------------------------------------------------------------------------- options
def test_tie_options_defaults_and_table():
    assert ties.tie_options(tc.tie_study()) == ties.TieOptions(method="mortar", dependent="auto", position_tolerance=None, prefix="tie_")
    assert set(ties.EXTRA_OPTIONS) == {"tie_method", "tie_dependent", "tie_position_tolerance"}
    assert [ties.EXTRA_OPTIONS[key][0] for key in ("tie_method", "tie_dependent", "tie_position_tolerance")] == ["mortar", "auto", None]
    assert all(isinstance(text, str) and text for _, text in ties.EXTRA_OPTIONS.values())
    # each text is one entry of a list of options: short, one paragraph, plain characters, and it names its choices
    for _, text in ties.EXTRA_OPTIONS.values():
        assert len(text) < 260 and text.isascii() and "\n" not in text and text == text.strip() and text.endswith(".")
    assert all(method in ties.EXTRA_OPTIONS["tie_method"][1] for method in ties.METHODS)
    assert all(f"{choice}," in ties.EXTRA_OPTIONS["tie_dependent"][1] or f"{choice} (" in ties.EXTRA_OPTIONS["tie_dependent"][1]
               for choice in ties.DEPENDENT_CHOICES)
    assert ties.EXTRA_PREFIX == "tie_"


def test_tie_options_are_read_from_the_study():
    study = tc.tie_study(extra={"tie_method": "collocation", "tie_dependent": "b", "tie_position_tolerance": 1e-4, "other_key": 3})
    assert ties.tie_options(study) == ties.TieOptions("collocation", "b", 1e-4)
    assert isinstance(ties.tie_options(tc.tie_study(extra={"tie_position_tolerance": 2})).position_tolerance, float)


def test_tie_options_with_another_prefix():
    study = tc.tie_study(extra={"nl_tie_method": "collocation", "nl_tie_dependent": "a", "tie_method": "mortar", "tie_dependent": "b"})
    assert ties.tie_options(study, "nl_tie_") == ties.TieOptions("collocation", "a", None, "nl_tie_")
    assert ties.tie_options(study) == ties.TieOptions("mortar", "b", None, "tie_")
    with pytest.raises(InputError) as caught:
        ties.tie_options(tc.tie_study(extra={"nl_tie_method": "glue"}), "nl_tie_")
    assert caught.value.code == "tie_option_invalid" and "nl_tie_method" in caught.value.hint


@pytest.mark.parametrize("extra", [
    {"tie_method": "glue"}, {"tie_method": None}, {"tie_method": 1},
    {"tie_dependent": "c"}, {"tie_dependent": None}, {"tie_dependent": "A"},
    {"tie_position_tolerance": 0.0}, {"tie_position_tolerance": -1e-3}, {"tie_position_tolerance": "1 mm"},
    {"tie_position_tolerance": True}, {"tie_position_tolerance": math.nan}, {"tie_position_tolerance": math.inf},
    {"tie_methd": "mortar"}, {"tie_": 1},
])
def test_tie_option_invalid(extra):
    study = tc.tie_study(extra=extra)
    with pytest.raises(InputError) as caught:
        ties.tie_options(study)
    assert caught.value.code == "tie_option_invalid" and caught.value.hint.strip()
    with pytest.raises(InputError) as caught:  # the plan reads the options itself
        ties.plan_ties(tc.two_blocks(), study)
    assert caught.value.code == "tie_option_invalid" and caught.value.hint.strip()


# ------------------------------------------------------------------------------------------------ plan
def test_plan_of_the_two_to_three_joint():
    mesh = tc.two_blocks()
    plans = ties.plan_ties(mesh, tc.tie_study())
    assert len(plans) == 1
    plan = plans[0]
    assert (plan.index, plan.method, plan.dependent, plan.reason, plan.swapped) == (0, "mortar", "b", "finer mesh", False)
    assert plan.faces_dependent == (tc.UPPER_BOTTOM,) and plan.faces_independent == (tc.LOWER_TOP,)
    assert np.array_equal(plan.nodes, np.unique(tc.side_tris(mesh, [tc.UPPER_BOTTOM]))) and plan.n_total == 49
    assert plan.least_cover >= 1.0 - 1e-12 and plan.notes == ()
    mean_area = SIDE**2 / 18.0  # eighteen facets on the bottom of the upper block
    assert abs(plan.edge - math.sqrt(4.0 * mean_area / math.sqrt(3.0))) <= 1e-15  # edge of an equilateral triangle of that area
    assert abs(plan.tolerance - 0.025 * plan.edge) <= 1e-18 and ties.POSITION_TOLERANCE_FACTOR == 0.025


def test_plan_takes_the_options_it_is_given():
    mesh = tc.two_blocks()
    study = tc.tie_study(extra={"tie_method": "mortar"})
    plan = ties.plan_ties(mesh, study, ties.TieOptions(method="collocation", dependent="a", position_tolerance=3e-4))[0]
    assert (plan.method, plan.dependent, plan.tolerance) == ("collocation", "a", 3e-4)
    assert plan.reason == "set by tie_dependent"
    plan = ties.plan_ties(mesh, tc.tie_study(extra={"nl_tie_dependent": "a"}), ties.tie_options(tc.tie_study(extra={"nl_tie_dependent": "a"}), "nl_tie_"))[0]
    assert plan.reason == "set by nl_tie_dependent" and plan.prefix == "nl_tie_"


def test_only_bonded_contacts_are_planned():
    mesh = tc.two_blocks()
    assert ties.plan_ties(mesh, tc.tie_study([])) == []
    sliding = Contact(kind="frictionless", faces_a=tc.faces(tc.LOWER_TOP), faces_b=tc.faces(tc.UPPER_BOTTOM))
    assert ties.plan_ties(mesh, tc.tie_study([sliding])) == []
    mesh = tc.three_blocks()
    plans = ties.plan_ties(mesh, tc.tie_study([sliding, tc.bonded((13,), (8,))], bodies=(1, 2, 3)))
    assert [plan.index for plan in plans] == [1]


def test_sides_that_share_their_nodes_need_no_tie():
    mesh = tc.welded(tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1)))
    plan = ties.plan_ties(mesh, tc.tie_study())[0]
    assert plan.method == "shared_nodes" and plan.nodes.size == 0 and plan.geometry is None
    assert len(plan.notes) == 1 and "one mesh already" in plan.notes[0]
    for weights in (ties.mortar_weights, ties.collocation_weights):
        with pytest.raises(InputError) as caught:
            weights(mesh, plan)
        assert caught.value.code == "bad_tie_plan" and caught.value.hint


def test_one_face_named_on_both_sides_stays_one_mesh():
    mesh = tc.two_blocks()
    for contact in (tc.bonded((2,), (2,)), tc.bonded((tc.LOWER_TOP,), (tc.LOWER_TOP,))):
        plan = ties.plan_ties(mesh, tc.tie_study([contact]))[0]
        assert plan.method == "shared_nodes"


def test_weights_are_built_by_the_method_of_the_plan():
    mesh = tc.two_blocks()
    mortar = ties.plan_ties(mesh, tc.tie_study())[0]
    collocation = ties.plan_ties(mesh, tc.tie_study(extra={"tie_method": "collocation"}))[0]
    for weights, plan in ((ties.mortar_weights, collocation), (ties.collocation_weights, mortar)):
        with pytest.raises(InputError) as caught:
            weights(mesh, plan)
        assert caught.value.code == "bad_tie_plan" and "tie_method" in caught.value.hint


def test_the_other_side_follows_when_only_it_is_covered():
    mesh = tc.small_on_big()
    plan, relation, report = tc.build_tie(mesh)
    # side a has the finer mesh and would follow, but the small block does not cover it
    assert (plan.dependent, plan.swapped) == ("b", True) and report.swapped
    assert "finer mesh" in plan.reason and "does not lie fully" in plan.reason
    assert len(report.notes) == 1 and "follows instead" in report.notes[0]
    assert plan.faces_dependent == (tc.UPPER_BOTTOM,) and (report.n_tied, report.n_total) == (25, 25)
    assert plan.least_cover >= 1.0 - 1e-12 and report.transfer_defect <= 1e-13
    assert abs(relation.area.sum() - (SIDE / 2) ** 2) <= 1e-13 * SIDE**2
    # side b by hand is the same tie, and is not a swap
    forced, same, _ = tc.build_tie(mesh, tie_dependent="b")
    assert not forced.swapped and forced.reason == "set by tie_dependent"
    assert np.abs((same.weights - relation.weights).toarray()).max() == 0.0
    # side a by hand cannot be built, and the hint names the way out
    error = refused("tie_partial_overlap", mesh, tie_dependent="a")
    assert "'auto'" in error.hint and "collocation" in error.hint


def test_collocation_ties_the_nodes_that_lie_on_the_other_side():
    mesh = tc.small_on_big()
    plan, relation, report = tc.build_tie(mesh, tie_method="collocation")
    assert plan.dependent == "a" and not plan.swapped  # collocation never swaps
    assert (report.n_tied, report.n_total) == (49, 169) == (relation.dependent.size, plan.n_total)
    assert np.array_equal(plan.nodes, relation.dependent)
    x = mesh.nodes[relation.dependent]
    assert (x[:, :2] >= SIDE / 4 - 1e-12).all() and (x[:, :2] <= 3 * SIDE / 4 + 1e-12).all()
    assert any("49 of 169" in note for note in report.notes)


def test_the_report_is_plain_data():
    plan, relation, report = tc.build_tie(tc.two_blocks(gap=1e-6))
    data = report.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert set(data) == {"index", "method", "dependent", "reason", "swapped", "n_tied", "n_total", "least_cover", "edge", "tolerance",
                         "max_shift", "shift_spread", "transfer_defect", "weights_per_row", "largest_weight", "warnings", "notes"}
    assert (data["method"], data["dependent"], data["n_tied"], data["n_total"]) == ("mortar", "b", 49, 49)
    assert data["weights_per_row"] == [1, 22] and abs(data["max_shift"] - 1e-6) <= 1e-15
    assert data["edge"] == plan.edge and data["tolerance"] == plan.tolerance
    assert dataclasses.is_dataclass(report)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.method = "other"


def test_an_unresolved_selector_is_an_input_error():
    contact = Contact(kind="bonded", faces_a=FacesByName(names=["lid"]), faces_b=tc.faces(tc.UPPER_BOTTOM))
    with pytest.raises(InputError) as caught:
        ties.plan_ties(tc.two_blocks(), tc.tie_study([contact]))
    assert caught.value.code == "unresolved_selector" and "resolve_study" in caught.value.hint


# -------------------------------------------------------------------------------------------- refusals
def test_tie_same_face():
    mesh = tc.two_blocks()
    error = refused("tie_same_face", mesh, [tc.bonded((tc.LOWER_TOP, 12), (tc.LOWER_TOP, tc.UPPER_BOTTOM))])
    assert error.details["faces"] == [tc.LOWER_TOP]
    refused("tie_same_face", mesh, [tc.bonded((tc.LOWER_TOP, 2), (tc.LOWER_TOP, 1))])


def test_tie_same_body():
    mesh = tc.two_blocks()
    error = refused("tie_same_body", mesh, [tc.bonded((1,), (2,))])  # two opposite faces of the lower block
    assert error.details["bodies"] == [1]
    refused("tie_same_body", mesh, [tc.bonded((tc.LOWER_TOP, 12), (tc.UPPER_BOTTOM,))])  # body 2 on both sides


def test_tie_partly_shared_nodes():
    matching = tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1))
    mesh = tc.welded(matching, where=lambda x: x[:, 0] < 1e-9)  # the joint is one mesh along the edge x = 0 only
    assert mesh.n_nodes == matching.n_nodes - 5
    error = refused("tie_partly_shared_nodes", mesh)
    assert error.details == {"shared_nodes": 5, "nodes_of_smaller_side": 25}
    refused("tie_partly_shared_nodes", mesh, tie_method="collocation")


def test_tie_faces_apart_at_twice_the_tolerance():
    tolerance = ties.plan_ties(tc.two_blocks(), tc.tie_study())[0].tolerance
    mesh = tc.two_blocks(gap=2.0 * tolerance)
    for method in ("mortar", "collocation"):
        error = refused("tie_faces_apart", mesh, tie_method=method)
        assert "tie_position_tolerance" in error.hint and error.details["tolerance"] == tolerance
    # a gap of the tolerance itself is still inside it, and a larger gap is tied when the tolerance says it is meant
    _, _, report = tc.build_tie(tc.two_blocks(gap=tolerance))
    assert abs(report.max_shift - tolerance) <= 1e-12 * SIDE
    _, _, report = tc.build_tie(mesh, tie_position_tolerance=2.5 * tolerance)
    assert abs(report.max_shift - 2.0 * tolerance) <= 1e-12 * SIDE and report.tolerance == 2.5 * tolerance
    error = refused("tie_faces_apart", tc.two_blocks(gap=1.01 * tolerance))
    assert "nl_tie" not in error.hint


def test_tie_faces_apart_for_faces_that_do_not_lie_on_each_other():
    mesh = tc.two_blocks()
    refused("tie_faces_apart", mesh, [tc.bonded((5,), (12,))])  # the bottom of one block and the top of the other
    refused("tie_faces_apart", mesh, [tc.bonded((2,), (8,))])  # two side faces in one plane, one above the other
    refused("tie_faces_apart", mesh, [tc.bonded((2,), (8,))], tie_method="collocation")
    refused("tie_faces_apart", mesh, [tc.bonded((tc.LOWER_TOP,), (12,))])  # the top of the upper block faces away


def test_the_hints_name_the_keys_of_the_prefix_the_options_were_read_with():
    study = tc.tie_study()
    tolerance = ties.plan_ties(tc.two_blocks(), study)[0].tolerance
    with pytest.raises(NotSupportedError) as caught:
        ties.plan_ties(tc.two_blocks(gap=2.0 * tolerance), study, ties.tie_options(study, "nl_tie_"))
    assert caught.value.code == "tie_faces_apart" and "nl_tie_position_tolerance" in caught.value.hint
    with pytest.raises(NotSupportedError) as caught:
        ties.plan_ties(tc.two_blocks(shift=(SIDE / 2, 0.0)), study, ties.tie_options(study, "nl_tie_"))
    assert caught.value.code == "tie_partial_overlap" and "nl_tie_method" in caught.value.hint


def test_tie_partial_overlap_for_a_block_shifted_by_half_a_side():
    mesh = tc.two_blocks(shift=(SIDE / 2, 0.0))
    error = refused("tie_partial_overlap", mesh)
    assert "collocation" in error.hint and "imprint" in error.hint
    assert error.details["cover_min"] == ties.COVER_MIN and error.details["least_cover"] < 0.5
    refused("tie_partial_overlap", mesh, tie_dependent="a")
    refused("tie_partial_overlap", mesh, tie_dependent="b")
    # the same joint by collocation is built, and the report says how much of it is tied
    plan, relation, report = tc.build_tie(mesh, tie_method="collocation")
    assert plan.dependent == "b" and (report.n_tied, report.n_total) == (28, 49)
    assert relation.dependent.size == 28 and (mesh.nodes[relation.dependent, 0] <= SIDE + 1e-12).all()
    assert any("28 of 49" in note for note in report.notes)
    _, _, report = tc.build_tie(mesh, tie_method="collocation", tie_dependent="a")
    assert (report.n_tied, report.n_total) == (15, 25)


def test_tie_partial_overlap_when_no_node_of_the_dependent_side_lies_on_the_other():
    """Collocation: one large facet over a small one in its middle. No node of the large facet lies on the small one."""
    large = np.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.9]])
    small = np.array([[0.3, 0.2], [0.5, 0.2], [0.4, 0.4]])
    mesh = tc.cone_pair(large, [[0, 1, 2]], small, [[0, 1, 2]])
    error = refused("tie_partial_overlap", mesh, CONES, tie_method="collocation", tie_dependent="a")
    assert "nothing to tie" in error.message and "'b'" in error.hint
    for method in ("collocation", "mortar"):  # the small facet lies fully on the large one, and follows by itself
        plan, _, report = tc.build_tie(mesh, CONES, tie_method=method)
        assert plan.dependent == "b" and (report.n_tied, report.n_total) == (6, 6) and report.transfer_defect <= 1e-13


def test_a_side_without_faces_is_an_input_error():
    contact = Contact(kind="bonded", faces_a=tc.faces(), faces_b=tc.faces(tc.UPPER_BOTTOM))
    with pytest.raises(InputError) as caught:
        ties.plan_ties(tc.two_blocks(), tc.tie_study([contact]))
    assert caught.value.code == "no_faces" and "faces_a" in caught.value.message
    assert "at least one face" in caught.value.hint  # the plan is asked directly here, and still says what to do


def test_a_face_the_mesh_does_not_have_is_answered_with_the_faces_it_has():
    mesh = tc.two_blocks()
    with pytest.raises(MeshError) as caught:
        ties.plan_ties(mesh, tc.tie_study([tc.bonded((tc.LOWER_TOP,), (99,))]))
    error = caught.value
    assert error.code == "unknown_face" and "99" in error.message
    assert "bonded contact 0" in error.hint and str(list(range(1, 13))) in error.hint and "more" not in error.hint
    # a mesh with many faces is not listed in full
    many = dataclasses.replace(mesh, tri_face=np.arange(1, len(mesh.tris) + 1), meta=dict(mesh.meta))
    with pytest.raises(MeshError) as caught:
        ties.plan_ties(many, tc.tie_study([tc.bonded((1,), (10_000,))]))
    assert str(list(range(1, 21))) in caught.value.hint and f"and {len(mesh.tris) - 20} more" in caught.value.hint
    # the same from the build, and from the question that comes before it
    study = tc.tie_study([tc.bonded((tc.LOWER_TOP,), (99,))])
    with pytest.raises(MeshError) as caught:
        ties.build_tied_constraints(mesh, study)
    assert caught.value.hint == error.hint == ties.unsupported(study, mesh).hint


def moved_node(mesh, node: int, by) -> object:
    nodes = mesh.nodes.copy()
    nodes[node] += np.asarray(by, dtype=np.float64)
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))


@pytest.mark.parametrize("face", [tc.UPPER_BOTTOM, tc.LOWER_TOP])
def test_tie_curved_interface_for_one_mid_node_out_of_the_face(face):
    mesh = tc.two_blocks()
    facet = tc.side_tris(mesh, [face])[0]
    ends = mesh.nodes[facet[[0, 1]]]
    chord = ends[1] - ends[0]
    off = np.array([0.0, 0.0, np.linalg.norm(chord)])
    assert np.abs(mesh.nodes[facet[3]] - ends.mean(axis=0)).max() <= 1e-15  # the mid-side node of that edge
    curved = moved_node(mesh, int(facet[3]), 1e-3 * off)  # a thousandth of the edge off its chord
    for method in ("mortar", "collocation"):
        error = refused("tie_curved_interface", curved, tie_method=method)
        assert error.details["curved_facets"] >= 1 and "conformal_interfaces" in error.hint
    # round-off on a mid-side node is not a curve
    tc.build_tie(moved_node(mesh, int(facet[3]), 1e-9 * off))
    # the limit itself is a millionth of the edge: just inside it the joint is tied, just outside it is refused, and the
    # facets counted are those of the face that have the edge
    with_the_edge = int((tc.side_tris(mesh, [face])[:, 3:] == facet[3]).any(axis=1).sum())
    for method in ("mortar", "collocation"):
        assert tc.build_tie(moved_node(mesh, int(facet[3]), 0.9e-6 * off), tie_method=method)[2].n_tied == 49
        error = refused("tie_curved_interface", moved_node(mesh, int(facet[3]), 1.1e-6 * off), tie_method=method)
        assert error.details == {"curved_facets": with_the_edge, "curved_faces": [], "tilted_pairs": 0, "folded_facets": 0}
    assert ties.OUT_OF_PLANE_TOL == 1e-6


def test_tie_curved_interface_for_a_face_folded_by_two_hundred_thousandths():
    """The joint is folded along the line through its middle, which is an edge of both meshes, so every facet stays flat
    and each half turns by half the fold from the mean of its face. The limit is ``FACE_NORMAL_TOL`` for that half."""
    flat = tc.two_blocks(lower=(2, 2, 1), upper=(4, 4, 1))
    beyond = np.flatnonzero(flat.nodes[:, 0] > SIDE / 2 + 1e-12)
    hinge = np.array([SIDE / 2, 0.0, 0.01])
    for fold, built in ((1.8e-5, True), (2.2e-5, False)):
        turn = tc.rotation((0.0, 1.0, 0.0), fold)
        mesh = tc.moved(flat, turn, hinge - turn @ hinge, nodes=beyond)
        for method in ("mortar", "collocation"):
            if built:
                assert tc.build_tie(mesh, tie_method=method)[2].n_tied == 81
            else:
                error = refused("tie_curved_interface", mesh, tie_method=method)
                assert error.details == {"curved_facets": 0, "curved_faces": [tc.LOWER_TOP, tc.UPPER_BOTTOM], "tilted_pairs": 0,
                                         "folded_facets": 0}
                assert "do not lie in one plane" in error.message and "conformal_interfaces" in error.hint
    assert ties.FACE_NORMAL_TOL == 1e-5


#: share of the edge that the mid-side node is moved by -> what the weights and the areas may be off by, for a joint
#: that stays covered and for one whose dependent side reaches past the curved rim of the other. Measured: weights
#: 7.9e-7 and 1.2e-6 on the covered joints, with a true error of the hand-over of 4.2e-8 and 1.8e-6; past the rim the
#: areas are off by 5.6e-6 and 2.7e-5 of the largest and the cover by 8e-6 and 3.8e-5.
MID_NODE_GATES = {1e-3: (3e-6, 2e-5), 0.02: (1e-5, 8e-5)}


@pytest.mark.parametrize("face", [tc.UPPER_BOTTOM, tc.LOWER_TOP])
@pytest.mark.parametrize("dependent", ["a", "b"])
def test_one_mid_node_off_its_chord_inside_the_face_leaves_the_joint_flat(face, dependent):
    """The edge is curved, but every node of the joint still lies in its plane: it is tied, and a linear field is exact.
    The weights are those of an independent calculation, and the report says at least the true error of the hand-over."""
    mesh = tc.two_blocks()
    facet = tc.side_tris(mesh, [face])[0]
    chord = mesh.nodes[facet[1]] - mesh.nodes[facet[0]]
    past_the_rim = (face, dependent) == (tc.LOWER_TOP, "b")  # the edge is on the rim of side a, and bulges inwards
    for share, gates in MID_NODE_GATES.items():
        curved = moved_node(mesh, int(facet[3]), share * np.cross([0.0, 0.0, 1.0], chord))
        for method in ("mortar", "collocation"):
            plan, relation, report = tc.build_tie(curved, tie_method=method, tie_dependent=dependent)
            if method == "mortar":
                assert report.n_tied == report.n_total
                dep, ind = (tc.side_tris(curved, faces) for faces in (plan.faces_dependent, plan.faces_independent))
                reference = oracle.curved_mortar_reference(curved.nodes, dep, ind)
                tc.assert_as_the_reference(relation, report, reference, gates[past_the_rim])
                cover = float((reference.covered / oracle.facet_areas(curved.nodes, dep)).min())
                assert abs(plan.least_cover - cover) <= gates[past_the_rim] and (cover < 0.999) == past_the_rim
            assert np.abs(relation.weights @ curved.nodes - curved.nodes[relation.dependent]).max() <= 1e-13 * SIDE
            assert report.max_shift <= 1e-13 * SIDE


@pytest.mark.parametrize("face", [tc.UPPER_BOTTOM, tc.LOWER_TOP])
def test_tie_curved_interface_for_an_edge_curved_until_its_facet_nearly_folds(face):
    """A mid-side node inside the joint is pushed off its edge, in the plane of the joint. On the facet it is pushed into,
    the area per unit of reference area falls to 1 - 4 share of its largest value; ``FOLD_MIN``, 0.2, is the least allowed."""
    mesh = tc.two_blocks()
    tris = tc.side_tris(mesh, [face])
    mids, count = np.unique(tris[:, 3:], return_counts=True)
    inner = int(mids[count == 2][0])  # on an edge that two facets of the face share
    row, col = np.argwhere(tris[:, 3:] == inner)[0]
    chord = mesh.nodes[tris[row, (col + 1) % 3]] - mesh.nodes[tris[row, col]]
    grid = np.array([(i / 40, j / 40) for i in range(41) for j in range(41 - i)])
    for share, built in ((0.1, True), (0.19, True), (0.22, False)):
        for sign in (1.0, -1.0):
            curved = moved_node(mesh, inner, sign * share * np.cross([0.0, 0.0, 1.0], chord))
            # the same number from the slopes of the shape functions on a fine grid of every facet
            slope = np.einsum("qkj,fki->fqij", oracle.shape_slopes(grid), curved.nodes[tris][:, :, :2])
            area = np.abs(slope[..., 0, 0] * slope[..., 1, 1] - slope[..., 0, 1] * slope[..., 1, 0])
            least = float((area.min(axis=1) / area.max(axis=1)).min())
            assert abs(least - (1.0 - 4.0 * share)) <= 1e-12 and (least >= 0.2) == built
            for method in ("mortar", "collocation"):
                for dependent in ("a", "b"):
                    if not built:
                        error = refused("tie_curved_interface", curved, tie_method=method, tie_dependent=dependent)
                        assert error.details == {"curved_facets": 0, "curved_faces": [], "tilted_pairs": 0, "folded_facets": 1}
                        assert "mesh.curved" in error.hint and "folded over" in error.message
                        continue
                    plan, relation, report = tc.build_tie(curved, tie_method=method, tie_dependent=dependent)
                    assert report.n_tied == report.n_total and np.abs(relation.weights.sum(axis=1) - 1.0).max() <= 1e-13
                    assert np.abs(relation.weights @ curved.nodes - curved.nodes[relation.dependent]).max() <= 1e-13 * SIDE
                    if method == "collocation":
                        continue
                    # the joint is covered whatever its inner edges do, and its area is that of the square
                    assert abs(plan.least_cover - 1.0) <= 1e-12 and abs(relation.area.sum() - SIDE**2) <= 1e-13 * SIDE**2
                    assert 0.0 < report.transfer_defect <= 2e-3 and report.largest_weight <= 1.2
                    if share > 0.1:
                        continue  # the independent calculation is not sure of itself on an edge curved this much
                    # measured at a tenth of the edge: weights off by 1.8e-5, the hand-over by 2.7e-5, and the report says
                    # 1.07 to 10 times the true error
                    dep, ind = (tc.side_tris(curved, faces) for faces in (plan.faces_dependent, plan.faces_independent))
                    reference = oracle.curved_mortar_reference(curved.nodes, dep, ind)
                    assert np.abs(relation.weights.toarray() - reference.weights).max() <= 6e-5
                    true = tc.true_hand_over_error(relation, reference)
                    assert 0.0 < true <= 8e-5 and true <= report.transfer_defect <= 30.0 * true
    assert ties.FOLD_MIN == 0.2


@pytest.mark.parametrize("share", [0.25, 0.8])
def test_a_folded_facet_is_refused_by_name_and_without_numpy_warnings(share):
    """Tiles of a facet folded over have no area; an outline crosses them before the joint is refused."""
    mesh = tc.two_blocks()
    nodes, tris = mesh.nodes.copy(), tc.side_tris(mesh, [tc.LOWER_TOP])
    mids, count = np.unique(tris[:, 3:], return_counts=True)
    for mid in mids[count == 2]:
        row, col = np.argwhere(tris[:, 3:] == mid)[0]
        nodes[mid] += share * np.cross([0.0, 0.0, 1.0], nodes[tris[row, (col + 1) % 3]] - nodes[tris[row, col]])
    folded = dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "folded over" in refused("tie_curved_interface", folded, tie_dependent="a").message


@pytest.mark.parametrize("radius, lower, upper", [(0.2, 40, 60), (0.2, 20, 30), (0.1, 80, 120), (5.0, 40, 60)])
def test_a_joint_on_a_cylinder_is_refused_however_fine_its_straight_facets_are(radius, lower, upper):
    """No facet bulges, and the facets that lie on each other are nearly parallel; the face as a whole is curved."""
    mesh = tc.bent_strips(radius, lower, upper)
    for method in ("mortar", "collocation"):
        error = refused("tie_curved_interface", mesh, tie_method=method)
        assert error.details["curved_faces"] == [tc.LOWER_TOP, tc.UPPER_BOTTOM] and error.details["curved_facets"] == 0
        if radius * lower >= 8.0:
            assert error.details["tilted_pairs"] == 0
    assert refused("tie_curved_interface", tc.bent_strips(radius, lower, upper, curved=True)).details["curved_facets"] > 0


def test_a_large_mesh_offset_does_not_make_a_flat_face_look_curved():
    mesh = tc.moved(tc.two_blocks(), tc.rotation((1.0, 1.0, 0.4), 1.0), (900.0, -700.0, 500.0))  # a joint of 2 cm a kilometre away
    assert tc.build_tie(mesh)[2].n_tied == 49


def test_tie_curved_interface_for_facets_that_are_not_parallel():
    base = tc.two_blocks()
    upper = np.unique(base.tets[base.tet_body == 2])
    turn = tc.rotation((0.0, 1.0, 0.0), -0.08)  # the sine of the angle between the sides is 0.08
    hinge = np.array([0.0, 0.0, 0.01])
    mesh = tc.moved(base, turn, hinge - turn @ hinge, nodes=upper)
    assert math.sin(0.08) > ties.FACET_ANGLE_TOL
    error = refused("tie_curved_interface", mesh, tie_position_tolerance=0.1 * SIDE)
    assert error.details["tilted_pairs"] >= 1 and error.details["curved_facets"] == 0
    # with the tolerance of the mesh, no two facets of such a wedge are close over the whole of their overlap
    refused("tie_faces_apart", mesh)


def test_tie_node_tied_twice_where_three_bodies_meet():
    mesh = tc.three_blocks()
    contacts = [tc.bonded((tc.LOWER_TOP,), (tc.UPPER_BOTTOM,)), tc.bonded((13,), (8,))]
    study = tc.tie_study(contacts, bodies=(1, 2, 3))
    for method in ("mortar", "collocation"):
        study.solver.extra["tie_method"] = method
        with pytest.raises(NotSupportedError) as caught:
            ties.plan_ties(mesh, study)
        error = caught.value
        assert error.code == "tie_node_tied_twice" and error.hint.strip()
        assert error.details["contacts"] == [0, 1]
        # the nodes named are on the edge that the two faces of the middle block share
        x = mesh.nodes[error.details["nodes"]]
        assert len(x) == 7 and np.abs(x[:, 0] - SIDE).max() <= 1e-12 and np.abs(x[:, 2] - 0.01).max() <= 1e-12
    # what the hint says helps: with the other sides dependent, no node follows twice
    study.solver.extra.update({"tie_method": "mortar", "tie_dependent": "a"})
    plans = ties.plan_ties(mesh, study)
    assert [plan.dependent for plan in plans] == ["a", "a"]
    assert np.intersect1d(plans[0].nodes, plans[1].nodes).size == 0
    for plan in plans:
        relation = ties.mortar_weights(mesh, plan)
        assert ties.tie_report(mesh, plan, relation).transfer_defect <= 1e-13


def corner_cut(cover: float):
    """One facet (side a) under a side b that leaves a similar triangle at one corner uncovered."""
    facet = np.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.9]])
    size = math.sqrt(1.0 - cover)
    below = np.array([size * facet[1], facet[1], facet[2], size * facet[2]])
    return tc.cone_pair(facet, [[0, 1, 2]], below, [[0, 1, 2], [0, 2, 3]])


def test_tie_bad_weights_on_a_large_corner_cut(monkeypatch):
    mesh = corner_cut(0.44)
    refused("tie_partial_overlap", mesh, CONES, tie_dependent="a")  # what the cover limit makes of it
    assert tc.build_tie(corner_cut(0.95), CONES, tie_dependent="a")[2].largest_weight < 1.5  # a small cut is tied
    monkeypatch.setattr(ties, "COVER_FLOOR", 0.3)  # without the limit, the safety net behind it must hold
    error = refused("tie_bad_weights", mesh, CONES, tie_dependent="a")
    assert error.details["dual_area"] < 0.0 and abs(error.details["least_cover"] - 0.44) <= 1e-12
    assert "collocation" in error.hint
    # a cut that leaves the integral positive but small gives a weight above the limit: refused as well
    error = refused("tie_bad_weights", corner_cut(0.46), CONES, tie_dependent="a")
    assert error.details["largest_weight"] > ties.WEIGHT_MAX
    # and a plan that was made before the limit was put back is refused when its weights are asked for
    plan = ties.plan_ties(corner_cut(0.8), tc.tie_study(CONES, extra={"tie_dependent": "a"}))[0]
    monkeypatch.setattr(ties, "COVER_FLOOR", 0.9)
    with pytest.raises(NotSupportedError) as caught:
        ties.mortar_weights(corner_cut(0.8), plan)
    assert caught.value.code == "tie_partial_overlap" and caught.value.hint


def test_the_largest_weight_and_the_worst_condition_that_are_still_built(monkeypatch):
    """One facet with a corner that is not covered, the cover limit out of the way: the cut grows until first the largest
    weight and then the condition of the facet's own mass matrix pass their limits. Both numbers are worked out again
    here, the weights by the oracle and the matrix by its rule. The limits are 3 and 1000."""
    limits = (ties.WEIGHT_MAX, ties.CONDITION_MAX)
    monkeypatch.setattr(ties, "COVER_FLOOR", 0.3)

    def largest(cover: float) -> float:
        mesh = corner_cut(cover)
        return float(np.abs(oracle.mortar_weights(mesh.nodes, tc.side_tris(mesh, [tc.CONE_A]), tc.side_tris(mesh, [tc.CONE_B]), own=True)[1]).max())

    def condition(cover: float) -> float:
        size = math.sqrt(1.0 - cover)  # the part with r + s below this is not covered
        parts = ([(size, 0.0), (1.0, 0.0), (0.0, 1.0)], [(size, 0.0), (0.0, 1.0), (0.0, size)])
        return float(np.linalg.cond(sum(oracle.integrate(lambda p: oracle.modified(p)[:, :, None] * oracle.modified(p)[:, None, :], np.array(part))
                                        for part in parts)))

    assert 2.92 < largest(0.80) < 3.0 < largest(0.79) < 3.13
    _, _, report = tc.build_tie(corner_cut(0.80), CONES, tie_dependent="a")
    assert abs(report.largest_weight - largest(0.80)) <= 1e-9
    error = refused("tie_bad_weights", corner_cut(0.79), CONES, tie_dependent="a")
    assert abs(error.details["largest_weight"] - largest(0.79)) <= 1e-9 and "condition" not in error.details
    assert abs(error.details["least_cover"] - 0.79) <= 1e-12 and "collocation" in error.hint
    # where the weight passes its limit the condition is 130: far from its own, which only shows without the other
    assert 120.0 < condition(0.79) < 140.0
    monkeypatch.setattr(ties, "WEIGHT_MAX", 1e6)
    assert 940.0 < condition(0.60) < 1e3 < condition(0.59) < 1060.0
    _, _, report = tc.build_tie(corner_cut(0.60), CONES, tie_dependent="a")
    assert abs(report.largest_weight - largest(0.60)) <= 1e-8 and report.largest_weight > 9.0
    error = refused("tie_bad_weights", corner_cut(0.59), CONES, tie_dependent="a")
    assert abs(error.details["condition"] - condition(0.59)) <= 1e-6 * condition(0.59) and "largest_weight" not in error.details
    assert "condition" in error.message and "collocation" in error.hint
    assert limits == (3.0, 1e3)


def test_a_node_counts_as_on_a_facet_up_to_a_billionth_outside_it():
    """Collocation: one corner of the small facet lies outside the large one, by ``outside`` in the reference
    coordinates of that facet. Inside ``INSIDE_TOL`` it is tied like the rest; beyond it, it is left out and named."""
    large = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # its reference coordinates are x and y
    for outside, tied in ((0.5e-9, 6), (2e-9, 5)):
        small = np.array([[0.3, -outside], [0.5, 0.2], [0.2, 0.3]])
        mesh = tc.cone_pair(large, [[0, 1, 2]], small, [[0, 1, 2]])
        _, relation, report = tc.build_tie(mesh, CONES, tie_method="collocation", tie_dependent="b")
        assert (report.n_tied, report.n_total) == (tied, 6) and relation.dependent.size == tied
        left_out = np.setdiff1d(np.unique(tc.side_tris(mesh, [tc.CONE_B])), relation.dependent)
        assert (left_out.size == 0) if tied == 6 else (mesh.nodes[left_out, 1].tolist() == [-outside])
        assert any("5 of 6" in note for note in report.notes) == (tied == 5)
    assert ties.INSIDE_TOL == 1e-9


def test_the_side_that_is_covered_well_enough_follows_when_neither_is_covered_fully():
    # rims of 12 and 20 straight edges: a facet of the finer side is covered to 0.83 only, every one of the coarser side to 0.996
    plan, _, report = tc.build_tie(tc.round_pads(12, 20, curved=False), CONES)
    assert (plan.dependent, plan.swapped) == ("a", True) and ties.COVER_FLOOR < plan.least_cover < ties.COVER_MIN
    assert len(report.notes) == 2 and "follows instead" in report.notes[0] and "same outline" in report.notes[1]
    error = refused("tie_partial_overlap", tc.round_pads(12, 20, curved=False), CONES, tie_dependent="b")
    assert "mesh.curved" in error.hint and error.details["cover_floor"] == ties.COVER_FLOOR
    # both sides good enough and neither covered fully: the side of the usual rule stays
    plan, _, _ = tc.build_tie(tc.round_pads(16, 24, curved=False), CONES)
    assert (plan.dependent, plan.reason, plan.swapped) == ("b", "finer mesh", False)


@pytest.mark.parametrize("make, contacts, gate", [
    (tc.two_blocks, None, 1e-12), (lambda: tc.round_pads(16, 24, curved=False), CONES, 1e-12),
    # curved rims: the flows are those of the weights, which are not exact there. Measured: 8.1e-7 and 1.0e-5
    (lambda: tc.round_boss(12, curved=True), CONES, 3e-6), (lambda: tc.round_pads(16, 24, curved=True), CONES, 3e-5)])
def test_a_joint_that_conducts_can_be_made_of_every_mortar_tie(make, contacts, gate):
    """A uniform jump of the temperature gives the nodal heat flows of a uniform flux on both sides."""
    mesh = make()
    for dependent in ("a", "b") if contacts is None else (tc.build_tie(mesh, contacts)[0].dependent,):
        plan, relation, _ = tc.build_tie(mesh, contacts, tie_dependent=dependent)
        dep, ind = (tc.side_tris(mesh, faces) for faces in (plan.faces_dependent, plan.faces_independent))
        jump = np.zeros(mesh.n_nodes)
        jump[relation.dependent] = 1.0
        flow = joint_conductance(relation, 1000.0) @ jump
        assert abs(flow.sum()) <= 1e-12 * np.abs(flow).sum()
        assert abs(flow[relation.dependent].sum() - 1000.0 * relation.area.sum()) <= 1e-12 * 1000.0 * relation.area.sum()
        curved = bool(plan.geometry.curved_dep.any() or plan.geometry.curved_ind.any())
        assert curved == (gate > 1e-12)
        if contacts is None:
            expected = 1000.0 * (oracle.pressure_loads(mesh.nodes, dep) - oracle.pressure_loads(mesh.nodes, ind))
        elif not curved:
            own, other = oracle.overlap_loads(mesh.nodes, dep, ind)
            expected = 1000.0 * (own - other)
        else:
            reference = oracle.curved_mortar_reference(mesh.nodes, dep, ind)
            expected = 1000.0 * (reference.load_dep - reference.load_ind)
        assert np.abs(flow - expected).max() <= gate * np.abs(expected).max()


def test_the_change_of_basis_goes_with_every_relation_that_has_whole_areas():
    mesh = tc.two_blocks()
    for method in ("mortar", "collocation"):
        for face, dependent in ((tc.LOWER_TOP, "a"), (tc.UPPER_BOTTOM, "b")):
            _, relation, _ = tc.build_tie(mesh, tie_method=method, tie_dependent=dependent)
            expected = np.zeros((relation.dependent.size,) * 2)
            for tri in np.searchsorted(relation.dependent, tc.side_tris(mesh, [face])):
                expected[np.ix_(tri, tri)] = ties.TRI6_MODIFY.T
            assert np.abs(relation.nodal_from_area_basis.toarray() - expected).max() <= 1e-15
            # nodal loads of a unit pressure, seen by the modified functions, are the areas
            load = oracle.pressure_loads(mesh.nodes, tc.side_tris(mesh, [face]))[relation.dependent]
            assert np.abs(expected.T @ load - relation.area).max() <= 1e-13 * relation.area.max()
    # collocation that ties only a part of the side has no such basis, and a conducting joint is refused by name
    _, relation, _ = tc.build_tie(tc.small_on_big(), tie_method="collocation")
    assert relation.nodal_from_area_basis is None
    with pytest.raises(NotSupportedError) as caught:
        joint_conductance(relation, 1.0)
    assert caught.value.code == "joint_basis_missing"


# ------------------------------------------------------------------ one judgement: unsupported and the build
BOTTOM = [Fixed(faces=tc.faces(5))]  # the lower block is held, the upper one only through the tie
TOLERANCE = 0.025 * math.sqrt(4.0 * SIDE**2 / 18.0 / math.sqrt(3.0))  # m: default tolerance with the finer side dependent
FAR = 0.8 * TOLERANCE  # m: a gap that opens to this at the far end of the joint is inside the tolerance


def curved_joint():
    mesh = tc.two_blocks()
    facet = tc.side_tris(mesh, [tc.UPPER_BOTTOM])[0]
    return moved_node(mesh, int(facet[3]), [0.0, 0.0, 1e-3 * np.linalg.norm(mesh.nodes[facet[1]] - mesh.nodes[facet[0]])])


def tilted_joint():
    return tc.wedge(SIDE * math.tan(0.08))


def half_welded():
    return tc.welded(tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1)), where=lambda x: x[:, 0] < 1e-9)


CORNER = [tc.bonded((tc.LOWER_TOP,), (tc.UPPER_BOTTOM,)), tc.bonded((8,), (13,))]
THREE = [tc.bonded((tc.LOWER_TOP,), (tc.UPPER_BOTTOM,)), tc.bonded((13,), (8,))]

#: name -> (code, mesh, fields of the study, kind of error)
REFUSED = {
    "option value": ("tie_option_invalid", tc.two_blocks, {"extra": {"tie_method": "glue"}}, InputError),
    "option name": ("tie_option_invalid", tc.two_blocks, {"extra": {"tie_methd": "mortar"}}, InputError),
    "option of the nonlinear solver": (
        "tie_option_invalid", tc.two_blocks, {"extra": {"nl_tie_method": "glue"}, "study_type": "nonlinear_static"}, InputError),
    "same face": ("tie_same_face", tc.two_blocks, {"contacts": [tc.bonded((6, 12), (6, 11))]}, NotSupportedError),
    "same body": ("tie_same_body", tc.two_blocks, {"contacts": [tc.bonded((1,), (2,))]}, NotSupportedError),
    "partly shared": ("tie_partly_shared_nodes", half_welded, {}, NotSupportedError),
    "apart": ("tie_faces_apart", lambda: tc.two_blocks(gap=2.0 * TOLERANCE), {}, NotSupportedError),
    "partial overlap": ("tie_partial_overlap", lambda: tc.two_blocks(shift=(SIDE / 2, 0.0)), {}, NotSupportedError),
    "forced side": ("tie_partial_overlap", tc.small_on_big, {"extra": {"tie_dependent": "a"}}, NotSupportedError),
    "curved": ("tie_curved_interface", curved_joint, {}, NotSupportedError),
    "on a cylinder": ("tie_curved_interface", lambda: tc.bent_strips(0.2), {}, NotSupportedError),
    "tilted": ("tie_curved_interface", tilted_joint, {"extra": {"tie_position_tolerance": 0.1 * SIDE}}, NotSupportedError),
    "tied twice": ("tie_node_tied_twice", tc.three_blocks, {"contacts": THREE, "bodies": (1, 2, 3)}, NotSupportedError),
    "circle": ("mpc_cycle", tc.corner_joint, {"contacts": CORNER, "bodies": (1, 2, 3), "extra": {"tie_dependent": "a"}}, NotSupportedError),
    "uneven gap, free": ("tie_shift_free_body", lambda: tc.wedge(FAR), {"study_type": "modal"}, NotSupportedError),
    "uneven gap, static and free": ("tie_shift_free_body", lambda: tc.wedge(FAR), {}, NotSupportedError),
    "uneven gap, large rotation": (
        "tie_shift_large_rotation", lambda: tc.wedge(FAR), {"study_type": "nonlinear_static", "supports": BOTTOM}, NotSupportedError),
    "thermal": ("thermal_tie_not_supported", tc.two_blocks, {"study_type": "thermal"}, NotSupportedError),
    "sliding": ("contact_not_supported", tc.two_blocks,
                {"contacts": [Contact(kind="frictionless", faces_a=tc.faces(6), faces_b=tc.faces(11))]}, NotSupportedError),
    "no faces": ("no_faces", tc.two_blocks, {"contacts": [tc.bonded((), (11,))]}, InputError),
    "unknown face": ("unknown_face", tc.two_blocks, {"contacts": [tc.bonded((6,), (99,))]}, MeshError),
    "unresolved": ("unresolved_selector", tc.two_blocks,
                   {"contacts": [Contact(kind="bonded", faces_a=FacesByName(names=["lid"]), faces_b=tc.faces(11))]}, InputError),
}


def same_refusal(mesh, study, code: str, kind) -> ties.TieProblem:
    """``unsupported`` and ``build_tied_constraints`` refuse alike, on the first call and from what is kept."""
    for _ in range(2):
        problem = ties.unsupported(study, mesh)
        with pytest.raises(kind) as caught:
            ties.build_tied_constraints(mesh, study)
        error = caught.value
        assert problem is not None and problem.code == error.code == code, error
        assert (problem.reason, problem.hint, problem.details) == (error.message, error.hint, error.details)
        assert type(error) is problem.kind is kind and error.hint.strip()
    return problem


@pytest.mark.parametrize("name", REFUSED)
def test_unsupported_says_what_the_build_raises(name):
    code, mesh, fields, kind = REFUSED[name]
    problem = same_refusal(mesh(), tc.tie_study(**fields), code, kind)
    json.dumps(problem.error().to_dict())


def test_unsupported_and_the_build_agree_on_bad_weights(monkeypatch):
    mesh, study = corner_cut(0.44), tc.tie_study(CONES, extra={"tie_dependent": "a"})
    same_refusal(mesh, study, "tie_partial_overlap", NotSupportedError)
    monkeypatch.setattr(ties, "COVER_FLOOR", 0.3)  # the refusal kept under the other limit is not given again
    same_refusal(mesh, study, "tie_bad_weights", NotSupportedError)


@pytest.mark.parametrize("mesh, fields", [
    (tc.two_blocks, {}),
    (tc.small_on_big, {}),  # the other side follows
    (lambda: tc.two_blocks(shift=(SIDE / 2, 0.0)), {"extra": {"tie_method": "collocation"}}),
    (lambda: tc.two_blocks(gap=TOLERANCE), {}),
    (lambda: tc.wedge(FAR), {}),  # held: the uneven gap is a note
    (tc.two_blocks, {"study_type": "nonlinear_static", "extra": {"nl_tie_method": "collocation"}}),
    (tc.two_blocks, {"study_type": "modal"}),
    (lambda: corner_cut(0.9995), {"contacts": CONES, "extra": {"tie_dependent": "a"}, "study_type": "modal", "supports": []}),
    (lambda: tc.round_boss(12, curved=True), {"contacts": CONES, "study_type": "modal", "supports": []}),
    (tc.two_blocks, {"contacts": []}),
])
def test_what_unsupported_lets_pass_is_built(mesh, fields):
    mesh, study = mesh(), tc.tie_study(**{"supports": [*BOTTOM, Fixed(faces=tc.faces(12))], **fields})
    assert ties.unsupported(study, mesh) is None
    built = ties.build_tied_constraints(mesh, study)
    assert isinstance(built, TiedConstraints if study.contacts else Constraints)
    assert built.rigid_body_modes == (0 if study.supports else 6)


def test_heat_does_not_cross_a_tie_but_given_temperatures_need_no_heat_solve():
    mesh = tc.two_blocks()
    study = tc.tie_study(supports=BOTTOM, study_type="thermal_stress")
    problem = ties.unsupported(study, mesh)
    assert problem.code == "thermal_tie_not_supported" and "conformal_interfaces" in problem.hint
    assert ties.unsupported(study, mesh, given_temperature=True) is None
    assert ties.unsupported(study.model_copy(update={"temperature_from": "r1"}), mesh) is None
    assert ties.build_tied_constraints(mesh, study).rigid_body_modes == 0  # the mechanical map of given temperatures
    # given temperatures are of no use to a study that solves for them; sides that share their nodes conduct as one mesh
    assert ties.unsupported(tc.tie_study(study_type="thermal"), mesh, given_temperature=True).code == "thermal_tie_not_supported"
    whole = tc.welded(tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1)))
    assert ties.unsupported(tc.tie_study(study_type="thermal"), whole) is None
    # one body against itself keeps its own name, which the study layer turns into the code it reports today
    assert ties.unsupported(tc.tie_study([tc.bonded((1,), (2,))], study_type="thermal"), mesh).code == "tie_same_body"


def test_without_a_mesh_only_the_options_and_the_kind_of_contact_are_judged():
    assert ties.unsupported(tc.tie_study(), None) is None
    assert ties.unsupported(tc.tie_study(extra={"tie_dependent": "c"}), None).code == "tie_option_invalid"
    sliding = Contact(kind="frictional", friction=0.2, faces_a=tc.faces(6), faces_b=tc.faces(11))
    assert ties.unsupported(tc.tie_study([sliding]), None).code == "contact_not_supported"


def test_the_nonlinear_solver_reads_its_own_keys():
    mesh = tc.two_blocks()
    extra = {"tie_method": "collocation", "nl_tie_dependent": "a"}
    tied = ties.build_tied_constraints(mesh, tc.tie_study(supports=BOTTOM, study_type="nonlinear_static", extra=extra))
    assert (tied.reports[0].method, tied.reports[0].reason) == ("mortar", "set by nl_tie_dependent")
    tied = ties.build_tied_constraints(mesh, tc.tie_study(supports=BOTTOM, extra=extra))
    assert (tied.reports[0].method, tied.reports[0].dependent) == ("collocation", "b")


def test_large_rotations_follow_the_model_of_the_nonlinear_solver():
    assert set(ties.SMALL_STRAIN_MODELS) == set(MODELS) - set(FINITE_MODELS)
    mesh = tc.wedge(FAR)
    study = tc.tie_study(supports=BOTTOM, study_type="nonlinear_static")
    assert ties.unsupported(study, mesh).code == "tie_shift_large_rotation"
    study.nonlinear.large_deformation = False
    assert ties.unsupported(study, mesh) is None
    for model in ("auto", *MODELS):
        study = tc.tie_study(supports=BOTTOM, study_type="nonlinear_static", extra={"nl_model": model})
        assert (ties.unsupported(study, mesh) is not None) == (model not in ties.SMALL_STRAIN_MODELS)
    # a gap of one size turns with the bodies
    assert ties.unsupported(tc.tie_study(supports=BOTTOM, study_type="nonlinear_static"), tc.two_blocks(gap=FAR)) is None


def test_an_uneven_gap_is_a_note_when_the_model_is_held():
    mesh = tc.wedge(FAR)
    study = tc.tie_study(supports=BOTTOM, study_type="modal")
    tied = ties.build_tied_constraints(mesh, study)
    assert tied.rigid_body_modes == 0 and any("varies" in note for note in tied.summary()["tie_notes"])
    # held along z only: free to slide along x and y and to turn about z
    study = tc.tie_study(supports=[Frictionless(faces=tc.faces(5))], study_type="modal")
    problem = ties.unsupported(study, mesh)
    assert problem.code == "tie_shift_free_body" and len(problem.details["free_motions"]) == 3
    # held along one edge, free to turn about it: only the uneven gap stops the turn, which must not pass in silence
    edge = EdgeDisplacement(edges=EdgesBetween(faces_a=tc.faces(5), faces_b=tc.faces(1)), ux=0.0, uy=0.0, uz=0.0)
    study = tc.tie_study(supports=[edge], study_type="modal")
    supports = build_constraints(mesh, study)
    assert supports.free_motions == ["rotation about y"]
    assert compose(supports, tc.build_tie(mesh)[1], mesh=mesh).rigid_body_modes == 0
    problem = ties.unsupported(study, mesh)
    assert problem.code == "tie_shift_free_body" and problem.details["free_motions"] == ["rotation about y"]
    # an even gap on free bodies is fine, and all six motions are counted
    tied = ties.build_tied_constraints(tc.two_blocks(gap=FAR), tc.tie_study(study_type="modal"))
    assert tied.rigid_body_modes == 6 and len(tied.free_motions) == 6


def test_the_corner_joint_is_tied_when_one_contact_names_all_its_faces():
    """What the hint of ``mpc_cycle`` says helps."""
    mesh = tc.corner_joint()
    for dependent in ("a", "b"):
        study = tc.tie_study([tc.bonded((8, 11), (6, 13))], bodies=(1, 2, 3), extra={"tie_dependent": dependent},
                             supports=[Fixed(faces=tc.faces(5, 17))])
        tied = ties.build_tied_constraints(mesh, study)
        assert tied.rigid_body_modes == 0
        assert abs(tied.ties[0].area.sum() - (SIDE**2 + SIDE * 0.01)) <= 1e-13 * SIDE**2
        assert tied.reports[0].transfer_defect <= 1e-12


# ------------------------------------------------------------------------------------------- the composed map
def assert_same(a, b) -> None:
    """Two results of ``build_constraints`` are equal, field by field and bit by bit."""
    assert type(a) is type(b)
    for item in dataclasses.fields(a):
        x, y = getattr(a, item.name), getattr(b, item.name)
        if dataclasses.is_dataclass(x):
            assert_same(x, y)
        elif hasattr(x, "indptr"):
            assert x.shape == y.shape and all(np.array_equal(getattr(x, k), getattr(y, k)) for k in ("data", "indices", "indptr"))
        elif isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and np.array_equal(x, y), item.name
        else:
            assert x == y, item.name


@pytest.mark.parametrize("name", ["fully shared", "one face on both sides", "no contact"])
def test_nothing_changes_for_a_study_that_needs_no_tie(name):
    if name == "fully shared":
        mesh, contacts, bodies = tc.welded(tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1))), [tc.bonded()], (1, 2)
    else:
        mesh, bodies = box_mesh((SIDE, SIDE, SIDE), (2, 2, 2)), (1,)
        contacts = [tc.bonded((2,), (2,))] if name == "one face on both sides" else []
    supports = [Displacement(faces=tc.faces(5), ux=0.0, uy=0.0, uz=2e-6, amplitude="ramp"), Frictionless(faces=tc.faces(3))]
    study = tc.tie_study(contacts, bodies=bodies, supports=supports, amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])])
    for time in (None, 0.5):
        built = ties.build_tied_constraints(mesh, study, time=time)
        assert type(built) is Constraints
        assert_same(built, build_constraints(mesh, study, time=time))
    assert ties.unsupported(study, mesh) is None
    # a study that is not held is answered by build_constraints itself
    loose = tc.tie_study(contacts, bodies=bodies)
    caught = []
    for build in (ties.build_tied_constraints, build_constraints):
        with pytest.raises(InputError) as error:
            build(mesh, loose)
        caught.append(error.value.to_dict())
    assert caught[0] == caught[1] and caught[0]["code"] == "unconstrained"
    assert_same(ties.build_tied_constraints(mesh, loose, require_restraint=False), build_constraints(mesh, loose, require_restraint=False))


def test_the_tied_map_meets_the_supports_and_the_tie():
    mesh = tc.two_blocks()
    study = tc.tie_study(supports=[Displacement(faces=tc.faces(5), ux=1e-5, uy=0.0, uz=-2e-5, amplitude="ramp")],
                         amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])])
    plan, relation, report = tc.build_tie(mesh)
    for time, factor in ((None, 1.0), (0.25, 0.25)):
        tied = ties.build_tied_constraints(mesh, study, time=time)
        assert type(tied) is TiedConstraints and tied.rigid_body_modes == 0
        assert tied.reports == (report,) and tied.n_tied_dofs == 3 * plan.nodes.size
        u = tied.expand(np.random.default_rng(3).standard_normal(tied.n_free) * 1e-5).reshape(-1, 3)
        assert np.abs(u[mesh.face_nodes(5)] - factor * np.array([1e-5, 0.0, -2e-5])).max() <= 1e-20
        assert np.abs(u[relation.dependent] - relation.weights @ u).max() <= 1e-13 * np.abs(u).max()
    summary = tied.summary()
    assert summary["ties"][0]["method"] == "mortar" and summary["ties"][0]["n_tied"] == 49
    json.dumps(summary)


def test_the_restraint_is_checked_with_the_tie_in_place():
    mesh = tc.two_blocks()
    # held only through the tie, on either side of it
    for face in (5, 12):
        assert ties.build_tied_constraints(mesh, tc.tie_study(supports=[Fixed(faces=tc.faces(face))])).rigid_body_modes == 0
    loose = tc.tie_study()
    with pytest.raises(InputError) as caught:
        ties.build_tied_constraints(mesh, loose)
    assert caught.value.code == "unconstrained" and caught.value.hint and caught.value.details["rigid_body_modes"] == 6
    assert ties.unsupported(loose, mesh) is None  # the tie itself is sound
    assert ties.build_tied_constraints(mesh, loose, require_restraint=False).rigid_body_modes == 6
    modal = tc.tie_study(study_type="modal")
    assert ties.build_tied_constraints(mesh, modal).rigid_body_modes == 6
    with pytest.raises(InputError):
        ties.build_tied_constraints(mesh, modal, require_restraint=True)


def test_a_block_tied_along_a_line_can_turn_about_it():
    """Collocation with a narrow overlap ties the nodes of one edge only. The supports alone take the two sides of a
    contact for one rigid piece and see nothing free; the composed map sees the hinge."""
    mesh = tc.two_blocks(lower=(2, 2, 1), upper=(2, 2, 1), shift=(0.9 * SIDE, 0.0))
    study = tc.tie_study(supports=BOTTOM, extra={"tie_method": "collocation", "tie_dependent": "b"})
    assert build_constraints(mesh, study).rigid_body_modes == 0
    with pytest.raises(InputError) as caught:
        ties.build_tied_constraints(mesh, study)
    assert caught.value.code == "unconstrained" and caught.value.details["rigid_body_modes"] == 1
    assert "rotation about y" in caught.value.message
    assert ties.build_tied_constraints(mesh, study, require_restraint=False).reports[0].n_tied == 5


# --------------------------------------------------------------------------------------------- what is kept
@pytest.fixture
def made(monkeypatch):
    """The studies for which ties were really worked out, in order."""
    calls, make = [], ties._make_ties

    def counted(mesh, study, opts):
        calls.append(study)
        return make(mesh, study, opts)

    monkeypatch.setattr(ties, "_make_ties", counted)
    return calls


def test_ties_are_worked_out_once_per_mesh_and_study(made):
    mesh, study = tc.two_blocks(), tc.tie_study(supports=BOTTOM)
    assert ties.unsupported(study, mesh) is None
    first, second = (ties.build_tied_constraints(mesh, study, time=time) for time in (None, 0.5))
    assert len(made) == 1 and first.ties[0] is second.ties[0]
    ties.build_tied_constraints(mesh, tc.tie_study(supports=BOTTOM))  # an equal study is the same study
    assert len(made) == 1
    ties.build_tied_constraints(tc.two_blocks(), study)  # another mesh object
    assert len(made) == 2
    refused_mesh = tc.two_blocks(shift=(SIDE / 2, 0.0))  # a refusal is kept as well
    assert ties.unsupported(study, refused_mesh).code == ties.unsupported(study, refused_mesh).code == "tie_partial_overlap"
    assert len(made) == 3


def test_a_change_of_anything_a_tie_depends_on_gives_a_new_plan(made):
    mesh, study = tc.two_blocks(), tc.tie_study(supports=BOTTOM)
    build = ties.build_tied_constraints
    assert build(mesh, study).reports[0].dependent == "b"
    study.solver.extra["tie_dependent"] = "a"  # an option
    assert build(mesh, study).reports[0].dependent == "a" and len(made) == 2
    study.solver.extra["tie_method"] = "collocation"
    assert build(mesh, study).reports[0].method == "collocation" and len(made) == 3
    study.solver.extra.clear()
    study.contacts[0] = tc.bonded((tc.UPPER_BOTTOM,), (tc.LOWER_TOP,))  # the contact: its sides change places
    assert build(mesh, study).reports[0].dependent == "a" and len(made) == 4
    study.contacts[0] = tc.bonded((5,), (12,))
    assert ties.unsupported(study, mesh).code == "tie_faces_apart" and len(made) == 5
    study.contacts[0] = tc.bonded()
    study.supports = [Fixed(faces=tc.faces(8))]  # a support that touches the finer side: the other side follows
    assert build(mesh, study).reports[0].dependent == "a" and len(made) == 6
    study.supports = BOTTOM
    assert build(mesh, study).reports[0].dependent == "b"
    before = len(made)
    mesh.nodes[np.unique(mesh.tets[mesh.tet_body == 2]), 2] += 2.0 * TOLERANCE  # the mesh, changed in place
    assert ties.unsupported(study, mesh).code == "tie_faces_apart" and len(made) == before + 1


@pytest.mark.parametrize("limit, value, make, before, after", [
    ("OUT_OF_PLANE_TOL", 1.0, curved_joint, "tie_curved_interface", None),
    ("MID_NODE_TOL", 1.0, tc.two_blocks, None, None),
    ("FACE_NORMAL_TOL", 1.0, lambda: tc.bent_strips(0.2), "tie_curved_interface", None),
    ("FACET_ANGLE_TOL", 1e-9, lambda: tc.wedge(FAR), None, "tie_curved_interface"),
    ("POSITION_TOLERANCE_FACTOR", 1e-12, lambda: tc.two_blocks(gap=FAR), None, "tie_faces_apart"),
    ("COVER_FLOOR", 0.99, lambda: tc.two_blocks(shift=(0.02 * SIDE, 0.0)), None, "tie_partial_overlap"),
    ("WEIGHT_MAX", 0.5, tc.two_blocks, None, "tie_bad_weights"),
])
def test_a_change_of_a_limit_gives_a_new_plan(limit, value, make, before, after, made, monkeypatch):
    def code(problem):
        return None if problem is None else problem.code

    mesh, study = make(), tc.tie_study(supports=BOTTOM)
    assert code(ties.unsupported(study, mesh)) == before and len(made) == 1
    monkeypatch.setattr(ties, limit, value)
    assert code(ties.unsupported(study, mesh)) == after and len(made) == 2


def test_every_limit_of_the_module_is_part_of_what_is_kept():
    """A new limit that is left out of ``_limits`` would serve old answers after a test has changed it."""
    number = {name for name, value in vars(ties).items() if name.isupper() and not name.startswith("_")
              and isinstance(value, (int, float)) and not isinstance(value, bool)}
    kept = set(ties._limits.__code__.co_names)
    # one is used at import only; the other two change the working memory and the number of kept answers, not an answer
    assert number - kept == {"DUAL_ALPHA", "PAIR_CHUNK", "KEPT_PER_MESH"}


def test_what_is_kept_is_bounded_read_only_and_goes_with_the_mesh():
    mesh = tc.two_blocks()
    for k in range(ties.KEPT_PER_MESH + 3):
        study = tc.tie_study(supports=BOTTOM, extra={"tie_position_tolerance": (1 + k) * 1e-5})
        tied = ties.build_tied_constraints(mesh, study)
    assert len(ties._kept[mesh]) == ties.KEPT_PER_MESH
    for array in (tied.ties[0].dependent, tied.ties[0].shift, tied.ties[0].weights.data, tied.ties[0].nodal_from_area_basis.data):
        with pytest.raises(ValueError):
            array[0] = 0
    with pytest.raises(NotSupportedError):  # a refusal does not hold on to the mesh either
        ties.build_tied_constraints(mesh, tc.tie_study([tc.bonded((5,), (12,))]))
    gone = weakref.ref(mesh)
    del mesh, tied, array
    gc.collect()
    assert gone() is None


def test_tie_relation_takes_the_method_of_the_plan():
    mesh = tc.two_blocks()
    for method, weights in (("mortar", ties.mortar_weights), ("collocation", ties.collocation_weights)):
        plan = ties.plan_ties(mesh, tc.tie_study(extra={"tie_method": method}))[0]
        relation, same = ties.tie_relation(mesh, plan), weights(mesh, plan)
        assert np.array_equal(relation.dependent, same.dependent) and (relation.weights != same.weights).nnz == 0
    plan = ties.plan_ties(mesh, tc.tie_study([tc.bonded((2,), (2,))]))[0]
    with pytest.raises(InputError) as caught:
        ties.tie_relation(mesh, plan)
    assert caught.value.code == "bad_tie_plan"


@pytest.mark.parametrize("method", ["mortar", "collocation"])
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("share", [0.5, 0.3, 0.0], ids=["middle of an edge", "on a line", "on a neighbour"])
def test_a_facet_without_area_is_refused_by_name(share, side, method):
    """An inner corner node of the joint is put onto the line between two of its neighbours: the facet of the three has no normal and no area.
    Before, the plan was made and the covered share of that facet was zero over zero."""
    mesh = tc.two_blocks(lower=(3, 3, 1), upper=(3, 3, 1) if side == "a" else (4, 4, 1))
    face = {"a": tc.LOWER_TOP, "b": tc.UPPER_BOTTOM}[side]
    corners, plane = tc.side_tris(mesh, [face])[:, :3], mesh.nodes[:, :2]
    inside = ((plane > 1e-9) & (plane < SIDE - 1e-9)).all(axis=1)
    tri = next(t for t in corners if inside[t].any())
    k = int(np.flatnonzero(inside[tri])[0])
    node, first, second = int(tri[k]), int(tri[k - 1]), int(tri[k - 2])
    nodes = mesh.nodes.copy()
    nodes[node] = nodes[first] + share * (nodes[second] - nodes[first])
    nodes[mesh.tets[:, 4:]] = nodes[mesh.tets[:, tc.TET_EDGES]].mean(axis=2)  # all edges stay straight
    broken = dataclasses.replace(mesh, nodes=nodes, meta={})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        error = refused("tie_facet_without_area", broken, tie_method=method)
    assert error.details["side"] == side and error.details["facets"] >= 1 and f"side {side} have no area" in error.message
    assert ties.unsupported(tc.tie_study(extra={"tie_method": method}), broken) is not None
    plan, _, _ = tc.build_tie(mesh, tie_method=method)  # the same joint before the node was moved
    pairing = ties.tie_pairing(mesh, plan)
    assert np.isfinite(pairing.cover_dependent).all() and np.isfinite(pairing.cover_independent).all()
