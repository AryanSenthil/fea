"""The text of the contact cards, the dependent-side rule and the input errors (no CalculiX run)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx import contact as cc
from fea.ccx.contact import ContactOptions, choose_dependent, contact_cards, contact_options, plan_contacts
from fea.core.errors import InputError, NotSupportedError
from fea.core.geometry import FacesByName
from fea.core.materials import Material
from fea.core.study import Contact, Fixed, TransientOptions

E = 200e9
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=0.3, density=7800.0)
SOFT = Material(name="soft", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0)
LOWER_TOP, UPPER_BOTTOM = 6, 11


def study_with(contacts, *, materials=None, study_type="nonlinear_static", extra=None, **fields):
    materials = materials or {1: STEEL, 2: STEEL}
    if study_type in ("quasi_static", "dynamic"):
        fields.setdefault("transient", TransientOptions(duration=1.0))
    study = h.make_study(study_type, materials, contacts=contacts, **fields)
    if extra:
        study.solver.extra.update(extra)
    return study, materials


def pair(kind="frictionless", a=(LOWER_TOP,), b=(UPPER_BOTTOM,), friction=0.0) -> Contact:
    return Contact(kind=kind, faces_a=h.faces(*a), faces_b=h.faces(*b), friction=friction)


def welded(mesh):
    """The same mesh with coincident nodes merged: the interface becomes conformal."""
    key = np.round(mesh.nodes / 1e-9).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    return dataclasses.replace(mesh, nodes=mesh.nodes[first], tets=inverse[mesh.tets], tris=inverse[mesh.tris])


# ------------------------------------------------------------------------------------------ the cards
def test_frictionless_pair_cards():
    study, materials = study_with([pair()])
    model, step = contact_cards(study, h.two_blocks(), materials)
    assert model == (
        "** contact 1: frictionless, contact_pair; dependent side b (finer mesh)\n"
        "*SURFACE INTERACTION, NAME=CI1\n"
        "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n"
        "1e+16\n"
        "*CONTACT PAIR, INTERACTION=CI1, TYPE=SURFACE TO SURFACE\n"
        "SF11, SF6\n"
    )
    assert step == "*CONTACT FILE\nCDIS, CSTR\n*CONTACT PRINT, SLAVE=SF11, MASTER=SF6\nCF\n"


def test_default_stiffness_is_fifty_times_the_softer_modulus_per_millimetre():
    study, materials = study_with([pair("frictional", friction=0.2)], materials={1: STEEL, 2: SOFT})
    plan = plan_contacts(study, h.two_blocks(), materials)[0]
    assert plan.normal_stiffness == pytest.approx(cc.STIFFNESS_FACTOR * SOFT.youngs_modulus / cc.REFERENCE_LENGTH)
    assert plan.stick_slope == pytest.approx(cc.STICK_SLOPE_RATIO * plan.normal_stiffness)
    assert plan.friction == 0.2
    model, _ = contact_cards(study, h.two_blocks(), materials)
    assert "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n3500000000000000.0\n*FRICTION\n0.2, 35000000000000.0\n" in model


def test_stiffness_options():
    study, materials = study_with([pair()])
    mesh = h.two_blocks()
    assert plan_contacts(study, mesh, materials, ContactOptions(normal_stiffness=3e13))[0].normal_stiffness == 3e13
    assert plan_contacts(study, mesh, materials, ContactOptions(stiffness_factor=5.0))[0].normal_stiffness == pytest.approx(5 * E / 1e-3)
    # no reference length: the element edge on the dependent side (0.02 m / 3 divisions, equilateral equivalent)
    by_edge = plan_contacts(study, mesh, materials, ContactOptions(reference_length=None))[0].normal_stiffness
    edge = np.sqrt(4.0 * (0.02 / 3) ** 2 / 2.0 / np.sqrt(3.0))
    assert by_edge == pytest.approx(50.0 * E / edge)
    assert plan_contacts(study, mesh, materials, ContactOptions(stick_slope=1e12))[0].stick_slope is None  # frictionless


def test_materials_come_from_the_study_when_not_passed():
    study, materials = study_with([pair()], materials={1: STEEL, 2: SOFT})
    assert plan_contacts(study, h.two_blocks())[0].normal_stiffness == plan_contacts(study, h.two_blocks(), materials)[0].normal_stiffness


def tie_tolerance_written(model: str) -> float:
    """The position tolerance on the one ``*TIE`` card, which ends the model cards and must keep CalculiX from moving nodes."""
    card, sides = model.splitlines()[-2:]
    head, value, adjust = card.rsplit(", ", 2)
    assert (head, adjust, sides) == ("*TIE, NAME=TIE1", "ADJUST=NO", "SF11, SF6")
    return float(value.removeprefix("POSITION TOLERANCE="))


def test_bonded_is_a_tie_by_default_and_tied_contact_on_request():
    study, materials = study_with([pair("bonded")])
    mesh = h.two_blocks()
    model, step = contact_cards(study, mesh, materials)
    assert step == "" and "*SURFACE" not in model  # every node of the side is tied: the card names the faces
    # 2.5 % of the edge of an equilateral triangle of the mean area of the dependent side, as the in-house tie takes it
    edge = np.sqrt(4.0 * (0.02 / 3) ** 2 / 2.0 / np.sqrt(3.0))
    assert tie_tolerance_written(model) == pytest.approx(0.025 * edge, rel=2e-9)
    model, _ = contact_cards(study, mesh, materials, ContactOptions(tie_position_tolerance=1e-4))
    assert 1e-4 < tie_tolerance_written(model) == pytest.approx(1e-4, rel=2e-9)  # a hair more: a gap of just that much is tied
    study.solver.extra["nl_tie_position_tolerance"] = 3e-4  # the key of the in-house tie counts when the own one is not given
    assert tie_tolerance_written(contact_cards(study, mesh, materials)[0]) == pytest.approx(3e-4, rel=2e-9)
    study.solver.extra["ccx_contact_tie_position_tolerance"] = 2e-4
    assert tie_tolerance_written(contact_cards(study, mesh, materials)[0]) == pytest.approx(2e-4, rel=2e-9)
    model, step = contact_cards(study, mesh, materials, ContactOptions(bonded_method="tied_contact"))
    assert "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TIED\n1e+16\n*FRICTION\n1., 100000000000000.0\n" in model
    assert "*CONTACT PAIR, INTERACTION=CI1, TYPE=SURFACE TO SURFACE\nSF11, SF6\n" in model
    assert "*CONTACT PRINT, SLAVE=SF11, MASTER=SF6\nCF\n" in step


def test_a_side_with_several_faces_gets_its_own_surface():
    mesh = h.two_blocks()
    study, materials = study_with([pair(a=(LOWER_TOP, 2))])
    model, step = contact_cards(study, mesh, materials)
    assert "*SURFACE, NAME=CS1A, TYPE=ELEMENT\n" in model
    rows = model.split("*SURFACE, NAME=CS1A, TYPE=ELEMENT\n")[1].split("*SURFACE INTERACTION")[0].splitlines()
    tris = mesh.face_tris([LOWER_TOP, 2])
    assert rows == [f"{int(mesh.tri_tet[i]) + 1}, S{int(mesh.tri_local[i]) + 1}" for i in tris]
    assert "SF11, CS1A\n" in model and "MASTER=CS1A" in step


def test_several_contacts_are_numbered_in_study_order():
    mesh = h.merge_meshes([h.two_blocks(), h.shift_faces(_third_block(), 12)])
    materials = {1: STEEL, 2: STEEL, 3: STEEL}
    study, _ = study_with([pair("bonded"), pair("frictional", a=(12,), b=(17,), friction=0.1)], materials=materials)
    model, step = contact_cards(study, mesh, materials)
    assert "*TIE, NAME=TIE1, POSITION TOLERANCE=" in model and ", ADJUST=NO\nSF11, SF6\n" in model and "*SURFACE INTERACTION, NAME=CI2\n" in model
    assert step.count("*CONTACT PRINT") == 1 and step.count("*CONTACT FILE") == 1


def _third_block():
    from fea.core.testing import box_mesh

    return box_mesh((0.02, 0.02, 0.01), (2, 2, 1), origin=(0.0, 0.0, 0.02), body=3)


def test_output_and_control_options():
    study, materials = study_with([pair()])
    mesh = h.two_blocks()
    assert contact_cards(study, mesh, materials, ContactOptions(output=False))[1] == ""
    _, step = contact_cards(study, mesh, materials, ContactOptions(delcon=0.002, max_iterations=80))
    assert step.endswith("*CONTROLS, PARAMETERS=CONTACT\n0.002, 0.1, 100, 80\n")
    _, step = contact_cards(study, mesh, materials, output_parameters=", TIME POINTS=TPOUT")
    assert step == "*CONTACT FILE, TIME POINTS=TPOUT\nCDIS, CSTR\n*CONTACT PRINT, TIME POINTS=TPOUT, SLAVE=SF11, MASTER=SF6\nCF\n"
    model, step = contact_cards(study, mesh, materials, ContactOptions(type="node_to_surface", adjust=1e-6))
    assert "*CONTACT PAIR, INTERACTION=CI1, TYPE=NODE TO SURFACE, ADJUST=1e-06\n" in model
    assert "*CONTACT PRINT" not in step  # force totals exist for face-to-face contact only


def test_options_from_the_study():
    study, _ = study_with([pair()], extra={"ccx_contact_type": "node_to_surface", "ccx_contact_stiffness_factor": 5.0,
                                           "ccx_output_frames": 7})
    options = contact_options(study)
    assert options.type == "node_to_surface" and options.stiffness_factor == 5.0
    study.solver.extra["ccx_contact_stifness"] = 1.0
    with pytest.raises(InputError, match="unknown contact option"):
        contact_options(study)


@pytest.mark.parametrize("bad", [{"type": "magnetic"}, {"bonded_method": "glue"}, {"normal_stiffness": -1.0},
                                 {"stiffness_factor": 0.0}, {"adjust": -1e-6}, {"dependent": "c"}])
def test_bad_options_are_refused(bad):
    with pytest.raises(InputError):
        ContactOptions(**bad)


def test_cards_fit_the_calculix_limits():
    mesh = h.two_blocks()
    study, materials = study_with([pair("frictional", a=(LOWER_TOP, 2), friction=1.0 / 3.0)], materials={1: STEEL, 2: SOFT})
    model, step = contact_cards(study, mesh, materials, ContactOptions(normal_stiffness=1e16 / 3.0, delcon=1.0 / 3000.0))
    for line in (model + step).splitlines():
        assert len(line) <= 132 and line.isascii()
        if not line.startswith("*"):
            assert all(len(field.strip()) <= 20 for field in line.split(","))


# ------------------------------------------------------------------------------- the dependent side
def test_dependent_side_rule():
    mesh = h.two_blocks()  # body 1: 2 x 2 divisions, body 2: 3 x 3
    study, materials = study_with([pair()])
    plan = plan_contacts(study, mesh, materials)[0]
    assert (plan.dependent, plan.reason) == ("b", "finer mesh")
    assert (plan.dependent_surface, plan.independent_surface) == ("SF11", "SF6")
    # the same contact stated the other way round picks the same body
    plan = plan_contacts(study_with([pair(a=(UPPER_BOTTOM,), b=(LOWER_TOP,))])[0], mesh, materials)[0]
    assert (plan.dependent, plan.dependent_surface) == ("a", "SF11")
    # equally fine meshes: the smaller area
    alike = h.two_blocks(upper=(2, 2, 1))
    small = pair(a=(LOWER_TOP, 2), b=(UPPER_BOTTOM,))
    plan = plan_contacts(study_with([small])[0], alike, materials)[0]
    assert (plan.dependent, plan.reason) == ("b", "smaller area")
    # alike in both: side a
    plan = plan_contacts(study_with([pair()])[0], alike, materials)[0]
    assert plan.dependent == "a" and "convention" in plan.reason
    # forced
    plan = plan_contacts(study_with([pair()])[0], mesh, materials, ContactOptions(dependent="a"))[0]
    assert (plan.dependent, plan.dependent_surface) == ("a", "SF6")


def test_a_tie_prefers_the_side_without_supports_as_dependent():
    mesh = h.two_blocks()
    # face 7 (a side of the upper, finer block) is supported and touches the interface
    study, materials = study_with([pair("bonded")], supports=[Fixed(faces=h.faces(7))])
    plan = plan_contacts(study, mesh, materials)[0]
    assert (plan.method, plan.dependent, plan.reason) == ("tie", "a", "side b has supported nodes")
    # contact pairs are penalty contact, not constraints: the rule does not apply
    study, _ = study_with([pair("frictionless")], supports=[Fixed(faces=h.faces(7))])
    assert plan_contacts(study, mesh, materials)[0].dependent == "b"
    # both sides supported: back to the finer mesh, with a note about the left-out degrees of freedom
    study, _ = study_with([pair("bonded")], supports=[Fixed(faces=h.faces(7, 1))])
    plan = plan_contacts(study, mesh, materials)[0]
    assert plan.dependent == "b" and any("supports" in note for note in plan.notes)


def test_choose_dependent_is_symmetric():
    mesh = h.two_blocks()
    a, b = cc._side(mesh, (LOWER_TOP,)), cc._side(mesh, (UPPER_BOTTOM,))
    none = np.empty(0, dtype=np.int64)
    assert choose_dependent(a, b, none, tie=False)[0] == "b"
    assert choose_dependent(b, a, none, tie=False)[0] == "a"


# -------------------------------------------------------------------------------------- input errors
def test_conformal_interface_is_an_input_error_for_contact():
    mesh = welded(h.two_blocks(upper=(2, 2, 1)))
    assert np.intersect1d(mesh.face_nodes([LOWER_TOP]), mesh.face_nodes([UPPER_BOTTOM])).size == 25
    for kind, friction in (("frictionless", 0.0), ("frictional", 0.3)):
        study, materials = study_with([pair(kind, friction=friction)])
        with pytest.raises(InputError) as err:
            contact_cards(study, mesh, materials)
        assert err.value.code == "conformal_interface"
        assert "conformal_interfaces=false" in err.value.hint
        assert err.value.details["shared_nodes"] == 25


def test_bonded_on_a_conformal_interface_writes_nothing():
    mesh = welded(h.two_blocks(upper=(2, 2, 1)))
    study, materials = study_with([pair("bonded")])
    plan = plan_contacts(study, mesh, materials)[0]
    assert plan.method == "shared_nodes"
    model, step = contact_cards(study, mesh, materials)
    assert model.startswith("** contact 1:") and "*TIE" not in model and "*CONTACT" not in model and step == ""


def test_partly_shared_interface_is_an_error_even_for_bonded():
    mesh = h.two_blocks(upper=(2, 2, 1))
    # weld only the first interface node pair
    lower, upper = mesh.face_nodes([LOWER_TOP]), mesh.face_nodes([UPPER_BOTTOM])
    twin = upper[np.argmin(np.linalg.norm(mesh.nodes[upper] - mesh.nodes[lower[0]], axis=1))]
    remap = np.arange(mesh.n_nodes)
    remap[twin] = lower[0]
    mesh = dataclasses.replace(mesh, tets=remap[mesh.tets], tris=remap[mesh.tris])
    study, materials = study_with([pair("bonded")])
    with pytest.raises(InputError) as err:
        plan_contacts(study, mesh, materials)
    assert err.value.code == "conformal_interface"


def test_other_input_errors():
    mesh = h.two_blocks()
    cases = [
        (pair(a=(LOWER_TOP,), b=(LOWER_TOP,)), "contact_same_face"),
        (pair(a=(LOWER_TOP,), b=(1,)), "contact_same_body"),
        (pair("frictional"), "no_friction"),
        (pair("bonded", a=(5,), b=(12,)), "contact_gap"),  # bottom of one block, top of the other
    ]
    for contact, code in cases:
        study, materials = study_with([contact])
        with pytest.raises(InputError) as err:
            contact_cards(study, mesh, materials)
        assert err.value.code == code, contact
    study, materials = study_with([Contact(kind="frictionless", faces_a=FacesByName(names=["lid"]), faces_b=h.faces(UPPER_BOTTOM))])
    with pytest.raises(InputError) as err:
        contact_cards(study, mesh, materials)
    assert err.value.code == "unresolved_selector"
    study, _ = study_with([pair()])
    with pytest.raises(InputError) as err:
        contact_cards(study, mesh, {1: STEEL})
    assert err.value.code == "missing_material"


def test_formulations_calculix_cannot_combine():
    mesh = h.two_blocks()
    study, materials = study_with([pair()], study_type="dynamic")
    with pytest.raises(NotSupportedError, match="static steps only") as err:  # also for someone who lets mortar through
        contact_cards(study, mesh, materials, ContactOptions(type="mortar", allow_mortar=True))
    assert err.value.code == "ccx_mortar_in_dynamics"
    study, materials = study_with([pair("bonded")])
    with pytest.raises(NotSupportedError, match="tied contact") as err:
        contact_cards(study, mesh, materials, ContactOptions(type="node_to_surface", bonded_method="tied_contact"))
    assert err.value.code == "ccx_tied_contact_type"


@pytest.mark.parametrize("study_type", ["nonlinear_static", "quasi_static", "dynamic"])
def test_mortar_contact_is_refused_by_name(study_type, caplog):
    """It crashed both CalculiX 2.24 builds on the two-block test: before, a run only logged a warning and then crashed."""
    mesh = h.two_blocks()
    study, materials = study_with([pair()], study_type=study_type, extra={"ccx_contact_type": "mortar"})
    for options in (None, ContactOptions(type="mortar")):  # from solver.extra, and passed in
        with caplog.at_level("WARNING", logger="fea.ccx.contact"), pytest.raises(NotSupportedError, match="mortar contact is not offered") as err:
            contact_cards(study, mesh, materials, options)
        assert err.value.code == "ccx_mortar_contact" and not caplog.records  # refused, not warned about
        for working in cc.WORKING_TYPES:
            assert f"'{working}'" in err.value.hint
        assert "ccx_contact_allow_mortar" in err.value.hint
        assert [r.code for r in cc.refused(study, mesh, materials, options)][0] == "ccx_mortar_contact"
    assert cc.refused(study)[0].code == "ccx_mortar_contact"  # known from the study alone, before a run
    for working in cc.WORKING_TYPES:  # the types the hint names are written
        fine, _ = study_with([pair()], study_type=study_type, extra={"ccx_contact_type": working})
        assert cc.refused(fine, mesh, materials) == [] and "*CONTACT PAIR" in contact_cards(fine, mesh, materials)[0]


def test_mortar_contact_is_written_only_with_the_override(caplog):
    mesh = h.two_blocks()
    asked = {"ccx_contact_type": "mortar", "ccx_contact_allow_mortar": True}
    study, materials = study_with([pair()], study_type="quasi_static", extra=asked)
    assert contact_options(study).allow_mortar is True and ContactOptions().allow_mortar is False
    with caplog.at_level("WARNING", logger="fea.ccx.contact"):
        model, _ = contact_cards(study, mesh, materials)
    assert "TYPE=MORTAR" in model and cc.refused(study, mesh, materials) == [] and cc.refused(study) == []
    assert "ccx_contact_allow_mortar" in caplog.text and "crashed both CalculiX 2.24 builds" in caplog.text  # still said
    # the override is for mortar alone, and it must be a plain yes
    off, _ = study_with([pair()], study_type="quasi_static", extra={**asked, "ccx_contact_allow_mortar": False})
    assert [r.code for r in cc.refused(off, mesh, materials)] == ["ccx_mortar_contact"]
    with pytest.raises(InputError, match="allow_mortar"):
        contact_cards(*study_with([pair()], extra={**asked, "ccx_contact_allow_mortar": "yes"})[:1], mesh, materials)
    # a deck that writes no contact pair uses no formulation: nothing to refuse
    tie, _ = study_with([pair("bonded")], extra={"ccx_contact_type": "mortar"})
    assert cc.refused(tie, mesh, materials) == [] and cc.refused(tie) == [] and "*TIE" in contact_cards(tie, mesh, materials)[0]
    none, _ = study_with([], extra={"ccx_contact_type": "mortar"})
    assert cc.refused(none) == [] and contact_cards(none, mesh, materials) == ("", "")


def test_no_contacts_no_cards():
    study, materials = study_with([])
    assert contact_cards(study, h.two_blocks(), materials) == ("", "")
    assert plan_contacts(study, h.two_blocks(), materials) == []
