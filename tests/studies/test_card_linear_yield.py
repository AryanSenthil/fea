"""An elastic study whose stress passes the yield strength says so on its card, and one that stays below says nothing."""

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import ResultStep
from fea.core.study import Displacement, Fixed, ForceLoad, MaterialAssignment, PressureLoad, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.confidence import card_text
from fea.studies.evidence import linear_yield_evidence
from fea.studies.gates import LINEAR_YIELD, linear_yield_gate
from fea.studies.run import run_study

STEEL = get_material("steel")


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def steel(strength, name="test steel"):
    return STEEL.model_copy(update={"name": name, "yield_strength": strength, "plastic_curve": None})


def pulled(material, stress=100.0e6, kind="static", **more):
    """A bar pulled along x and free to grow thinner: the stress is ``stress`` everywhere, exactly."""
    return StudySpec(name="bar", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)], loads=[PressureLoad(faces=faces("x1"), magnitude=-stress)],
                     supports=[Displacement(faces=faces("x0"), ux=0.0), Displacement(faces=faces("y0"), uy=0.0), Displacement(faces=faces("z0"), uz=0.0)], **more)


def card(material, **more):
    result = run_study(box_mesh((0.1, 0.02, 0.02), (5, 1, 1)), pulled(material, **more), {1: material}, backend="inhouse")
    return result.confidence, [c for c in result.confidence.checks if c.name == LINEAR_YIELD]


def test_a_bar_at_twice_its_yield_strength_is_named_on_the_card():
    whole, (check,) = card(steel(50.0e6))
    assert check.status == "warn" and check.value == pytest.approx(2.0, rel=1e-3) and check.limit == 1.0
    assert "2 times the yield strength (50 MPa)" in check.message and "displacements are too small" in check.message
    assert "nonlinear static study" in check.message and whole.status == "warn" and check.message in card_text(whole)


@pytest.mark.parametrize("strength", [100.1e6, None])
def test_below_yield_or_without_a_strength_there_is_no_row(strength):
    assert card(steel(strength))[1] == []


def test_a_nonlinear_study_has_the_row_only_with_its_plasticity_off():
    mesh = box_mesh((0.1, 0.02, 0.02), (5, 1, 1))
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = 100.0e6
    step = ResultStep(index=1, kind="increment", value=1.0, node_fields={"stress": stress})
    soft = steel(50.0e6)
    for plastic in (True, False):
        found = linear_yield_evidence(mesh, pulled(soft, kind="nonlinear_static", nonlinear={"plasticity": plastic}), {1: soft}, step)
        assert (found is None) == plastic


def test_one_hot_spot_is_told_from_a_part_past_yield():
    """A bent bar: past yield near the root only."""
    soft = steel(60.0e6)
    study = StudySpec(name="bent", type="static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=soft)], supports=[Fixed(faces=faces("x0"))],
                      loads=[ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -1000.0))])  # 1000 N x 0.1 m / (0.02^3 / 6) = 75 MPa
    result = run_study(box_mesh((0.1, 0.02, 0.02), (20, 4, 4)), study, {1: soft}, backend="inhouse")
    check, = (c for c in result.confidence.checks if c.name == LINEAR_YIELD)
    assert check.status == "warn" and "one spot, or a thin layer" in check.message and "displacements" not in check.message
    assert check.details["von_mises_by_body"][0]["body"] == 1


def test_a_peak_at_the_edge_of_a_support_is_said_to_grow_with_the_mesh():
    mesh, soft = box_mesh((0.1, 0.02, 0.02), (10, 2, 2)), steel(50.0e6)
    study = StudySpec(name="bent", type="static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=soft)], supports=[Fixed(faces=faces("x0"))],
                      loads=[ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -1.0))])
    stress = np.zeros((mesh.n_nodes, 6))
    corner = int(np.argmin(np.linalg.norm(mesh.nodes - (0.0, 0.01, 0.02), axis=1)))  # on the edge of the held face
    stress[corner, 0] = 100.0e6
    found = linear_yield_evidence(mesh, study, {1: soft}, ResultStep(index=1, kind="static", value=1.0, node_fields={"stress": stress}))
    assert "where it grows as the mesh is refined" in found.checks()[0].message and found.details["peak_singular"] and not found.spreads


def test_each_body_is_held_against_its_own_strength():
    mesh = box_mesh((0.2, 0.05, 0.05), (4, 1, 1))
    mesh.tet_body[mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] > 0.1] = 2
    weak, strong = steel(40.0e6, "weak"), steel(400.0e6, "strong")
    study = StudySpec(name="two", type="static", supports=[Fixed(faces=faces("x0"))], loads=[PressureLoad(faces=faces("x1"), magnitude=1e6)],
                      materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=weak), MaterialAssignment(bodies=BodiesById(ids=[2]), material=strong)])
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = 100.0e6
    step = ResultStep(index=1, kind="static", value=1.0, node_fields={"stress": stress})
    found = linear_yield_evidence(mesh, study, {1: weak, 2: strong}, step)
    assert found.strength == 40.0e6 and found.peak == pytest.approx(100.0e6) and found.others == () and "body 1 (weak)" in found.where
    also = linear_yield_evidence(mesh, study, {1: weak, 2: steel(80.0e6)}, step)
    assert also.others == ("body 2 (1.25 times)",) and also.spreads
    stress[0] = np.nan  # the peak-stress check speaks of that
    assert linear_yield_evidence(mesh, study, {1: weak, 2: strong}, step) is None


def test_the_gate_is_silent_at_the_strength_itself():
    assert linear_yield_gate(50.0, 50.0) is None and linear_yield_gate(float("nan"), 50.0) is None
    assert linear_yield_gate(50.1, 50.0).status == "warn"
