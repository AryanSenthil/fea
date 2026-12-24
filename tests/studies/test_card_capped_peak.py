"""A peak stress that is capped by yielding, on the card of every study type.

Where material yields the stress stops at the yield stress, on any mesh. The result says so in its summary
(``peak_stress_source``, ``yield_limit``), and the card then

* gives the stress no band, from one mesh or from a series: two meshes that both report the cap agree to round-off, and
  "within less than 0.001 percent" would be a band of the cap against itself;
* never says that such a peak keeps rising as the mesh is refined: it says that the stress is capped by yielding and that
  the plastic strain is the number that grows;
* does this for a run in time (quasi-static, dynamic) as for a static one, and for a nodal peak that was cut back to the
  yield stress before any integration point yielded.

The results here are made as an engine with a plastic law makes them: the nodal stress of a bar pulled past its yield
stress is cut back by ``fea.results.yield_limit.limit_to_yield``, and the summary entries are its own.
"""

import dataclasses

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import von_mises
from fea.core.study import ForceLoad, Frictionless, MaterialAssignment, StudySpec, StudyType
from fea.core.testing import BOX_FACES, box_mesh
from fea.results.yield_limit import limit_to_yield, summary_entries
from fea.studies.confidence import card_text
from fea.studies.evidence import (
    CUT_NO_BAND,
    NO_STATIC_STEP,
    YIELDED_NO_BAND,
    _step_of_peak,
    capped_by_yield,
    card_for_result,
    peak_stress_evidence,
)
from fea.studies.gates import stress_peak_gate
from fea.studies.run import run_study

STEEL = get_material("steel")
MATERIALS = {1: STEEL}
YIELD = STEEL.yield_strength  # 250 MPa, no hardening curve
SIZE = (0.2, 0.02, 0.02)


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def check(card, name):
    return next(c for c in card.checks if c.name == name)


def pulled() -> StudySpec:
    """A bar on three sliding faces pulled to 1.25 times its yield stress: an even stress, and no singular edge anywhere."""
    return StudySpec(name="pulled bar", type="static", geometry_id="geo_1",
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     supports=[Frictionless(faces=faces(n)) for n in ("x0", "y0", "z0")],
                     loads=[ForceLoad(faces=faces("x1"), vector=(1.25 * YIELD * SIZE[1] * SIZE[2], 0.0, 0.0))])


def as_yielded(mesh, result, *, plastic_strain: float, kind: str = "static", study_type=StudyType.STATIC):
    """(study, result) as an engine with a plastic law writes them: nodal stress cut back, the summary entries with it.

    ``plastic_strain`` above zero: the integration points hold the yield stress and that much plastic strain. Zero: none
    has yielded yet, and only the stress carried to the nodes is above the yield stress. ``kind`` "time" with a study
    type in time makes the one step a step of an event.
    """
    step = result.steps[-1]
    points = np.asarray(step.elem_fields["stress_ip"], dtype=np.float64)
    plastic = np.full(points.shape[:2], plastic_strain)
    if plastic_strain > 0.0:  # the points returned to the yield surface
        points = points * np.minimum(1.0, YIELD / von_mises(points))[..., None]
    stress, limit = limit_to_yield(mesh, step.node_fields["stress"], MATERIALS, plastic, points)
    kept = dataclasses.replace(step, kind=kind, label="time 1 s" if kind == "time" else step.label,
                               node_fields={**step.node_fields, "stress": stress}, elem_fields={**step.elem_fields, "stress_ip": points},
                               meta={**step.meta, "yield_limit": limit.record()})
    spec = pulled().model_copy(update={"type": study_type})
    summary = {**result.summary, **summary_entries([limit.record()]), "max_von_mises": limit.peak, "max_plastic_strain": plastic_strain}
    return spec, dataclasses.replace(result, study=spec.model_dump(mode="json"), steps=[kept], summary=summary, checks=[], confidence=None)


@pytest.fixture(scope="module")
def bars():
    """The pulled bar on two meshes, solved as a linear static study: 312.5 MPa everywhere."""
    out = []
    for divisions in ((6, 2, 2), (12, 3, 3)):
        mesh = box_mesh(SIZE, divisions)
        out.append((mesh, run_study(mesh, pulled(), MATERIALS, backend="inhouse", confidence=False)))
    return out


# ----------------------------------------------------------------------------- the rule
def test_the_rule_for_a_peak_that_is_capped_by_yielding():
    assert not capped_by_yield(None) and not capped_by_yield({}) and not capped_by_yield({"peak_stress_source": None})
    assert capped_by_yield({"peak_stress_source": "integration_points"})
    record = {"yielded": True, "nodes_limited": 137, "limit": {"1": 250e6}, "limit_from": {"1": "yield_stress"},
              "nodal_peak_before": 267.4e6, "nodal_peak": 250e6 * (1.0 - 4e-16)}
    assert capped_by_yield({"peak_stress_source": "nodes", "yield_limit": record})  # the peak is one of the values that were cut
    assert not capped_by_yield({"peak_stress_source": "nodes", "yield_limit": {**record, "nodes_limited": 0}})
    assert not capped_by_yield({"peak_stress_source": "nodes"})  # no record: a nodal peak as fitted
    # a higher nodal stress in a body that cannot yield is an elastic peak, although nodes of the other body were cut
    assert not capped_by_yield({"peak_stress_source": "nodes", "yield_limit": {**record, "nodal_peak": 410e6}})
    # two bodies with a law each: the peak is at the limit of one of them
    assert capped_by_yield({"peak_stress_source": "nodes", "yield_limit": {**record, "limit": {"1": 250e6, "2": 355e6}, "nodal_peak": 355e6}})
    # a record without the numbers is taken at its word
    assert capped_by_yield({"peak_stress_source": "nodes", "yield_limit": {"nodes_limited": 3}})


# ----------------------------------------------------------------------------- a run in time on two meshes
@pytest.mark.parametrize("study_type", [StudyType.QUASI_STATIC, StudyType.NONLINEAR_STATIC])
def test_two_meshes_that_both_report_the_yield_stress_give_no_stress_band(bars, study_type):
    """The replay case: a yielded beam as a quasi-static event on a 5 mm and a 3 mm mesh, 250.00 MPa on both."""
    (coarse_mesh, coarse), (mesh, fine) = bars
    kind = "time" if study_type is StudyType.QUASI_STATIC else "increment"
    _, first = as_yielded(coarse_mesh, coarse, plastic_strain=0.00039, kind=kind, study_type=study_type)
    spec, last = as_yielded(mesh, fine, plastic_strain=0.00046, kind=kind, study_type=study_type)
    assert first.summary["peak_stress_source"] == last.summary["peak_stress_source"] == "integration_points"
    assert first.summary["max_von_mises"] == pytest.approx(YIELD, rel=1e-12) and last.summary["max_von_mises"] == pytest.approx(YIELD, rel=1e-12)

    card = card_for_result(mesh, spec, MATERIALS, last, earlier={"res_coarse": first})
    assert card.error_band["stress"] is None  # was, in time: "Stress within less than 0.001 percent (2-mesh convergence study)"
    assert card.error_band_method["stress"] == f"unknown: {YIELDED_NO_BAND}"
    assert "2-mesh" in card.error_band_method["displacement"]  # the series still judges what is not capped
    peak = check(card, "stress_peak")
    assert peak.status == "pass" and peak.value is None
    assert peak.message.startswith("Peak von Mises stress 250 MPa is at the yield stress of the material: the material has yielded there, "
                                   "so the stress is capped by yielding")
    assert "Judge the part by the plastic strain (largest 0.046 percent), which is the number that grows there." in peak.message
    assert peak.details["peak_stress_source"] == "integration_points" and peak.details["capped_by_yield"] is True
    text = card_text(card)
    assert "keeps rising" not in text and "does not settle" not in text and "less than 0.001 percent" not in text.split("Error bands:")[1].split("displacement")[0]
    # one mesh: the same
    alone = card_for_result(mesh, spec, MATERIALS, last)
    assert alone.error_band["stress"] is None and alone.error_band_method["stress"] == card.error_band_method["stress"]
    assert check(alone, "stress_peak").message == peak.message


def test_a_dynamic_run_says_that_its_peak_is_capped_and_states_no_stress_band(bars):
    """A dynamic study states no stress band at all; with yielded material its card still says what the peak stress is."""
    (coarse_mesh, coarse), (mesh, fine) = bars
    _, first = as_yielded(coarse_mesh, coarse, plastic_strain=0.012, kind="time", study_type=StudyType.DYNAMIC)
    spec, last = as_yielded(mesh, fine, plastic_strain=0.013, kind="time", study_type=StudyType.DYNAMIC)
    for card in (card_for_result(mesh, spec, MATERIALS, last), card_for_result(mesh, spec, MATERIALS, last, earlier={"res_coarse": first})):
        assert "stress" not in card.error_band and "stress" not in card.error_band_method
        peak = check(card, "stress_peak")
        assert peak.status == "pass" and "capped by yielding" in peak.message and "(largest 1.3 percent)" in peak.message
        assert "keeps rising" not in card_text(card)
    # without yielding a dynamic card has no peak-stress check, as before
    plain = dataclasses.replace(last, summary={k: v for k, v in last.summary.items() if k not in ("peak_stress_source", "yield_limit")})
    assert all(c.name != "stress_peak" for c in card_for_result(mesh, spec, MATERIALS, plain).checks)


# ----------------------------------------------------------------------------- cut back at the nodes only
def test_a_nodal_peak_cut_back_to_the_yield_stress_before_a_point_yielded(bars):
    """Just past first yield: no integration point has plastic strain, the fit to the nodes is above the yield stress."""
    (coarse_mesh, coarse), (mesh, fine) = bars
    for kind, study_type in (("static", StudyType.NONLINEAR_STATIC), ("time", StudyType.QUASI_STATIC)):
        _, first = as_yielded(coarse_mesh, coarse, plastic_strain=0.0, kind=kind, study_type=study_type)
        spec, last = as_yielded(mesh, fine, plastic_strain=0.0, kind=kind, study_type=study_type)
        record = last.summary["yield_limit"]
        assert last.summary["peak_stress_source"] == "nodes" and record["nodes_limited"] > 0 and record["limit_from"] == {"1": "yield_stress"}
        card = card_for_result(mesh, spec, MATERIALS, last, earlier={"res_coarse": first})
        peak = check(card, "stress_peak")
        assert peak.status == "pass" and peak.details["peak_stress_source"] == "nodes"
        assert peak.message == (
            "Peak von Mises stress 250 MPa is the yield stress of the material: the stress carried to the nodes was above it "
            "(312.5 MPa at most) and was cut back to it, while nothing has yielded yet at the integration points of this mesh. "
            "The stress is capped by yielding and not set by the mesh, so no stress band is given; from here on the plastic strain "
            "is the number that grows, and the one to judge the part by.")
        assert card.error_band["stress"] is None and card.error_band_method["stress"] == f"unknown: {CUT_NO_BAND}"
        text = card_text(card)
        assert "keeps rising" not in text and "has yielded there" not in text and "has yielded at the peak" not in text
        # a summary without the largest plastic strain: the record of the peak's step says that nothing has yielded
        short = dataclasses.replace(last, summary={k: v for k, v in last.summary.items() if k != "max_plastic_strain"})
        assert check(card_for_result(mesh, spec, MATERIALS, short), "stress_peak").message == peak.message
    # a nodal peak that was not cut is an elastic peak and is judged as one
    spec, last = as_yielded(mesh, fine, plastic_strain=0.0, study_type=StudyType.NONLINEAR_STATIC)
    uncut = dataclasses.replace(last, summary={**last.summary, "yield_limit": {**last.summary["yield_limit"], "nodes_limited": 0}})
    judged = check(card_for_result(mesh, spec, MATERIALS, uncut), "stress_peak")
    assert "is resolved: estimated error there" in judged.message and "capped" not in judged.message


def test_the_gate_texts_of_a_capped_peak():
    cut = stress_peak_gate(250e6, {"face": 3}, None, at_yield=True, plastic_strain=0.0, cut_from=267.4e6)
    assert cut.status == "pass" and "(267.4 MPa at most)" in cut.message and "keeps rising" not in cut.message
    assert "capped by yielding" in cut.message and "the plastic strain is the number that grows" in cut.message
    assert "at most)" not in stress_peak_gate(250e6, None, None, at_yield=True, plastic_strain=0.0).message  # no number, no bracket
    corner = stress_peak_gate(250e6, None, None, "edge of a fixed support", singular_kind="support", at_yield=True, plastic_strain=0.0)
    assert corner.status == "pass" and "keeps rising" not in corner.message
    assert corner.message.endswith("The peak sits where no mesh gives a converged value (edge of a fixed support), so the plastic strain "
                                   "there depends on the mesh.")
    yielded = stress_peak_gate(250e6, None, None, at_yield=True, plastic_strain=0.0042)
    assert "capped by yielding (set by the yield curve of the material, not by the mesh)" in yielded.message
    assert yielded.message.endswith("Judge the part by the plastic strain (largest 0.42 percent), which is the number that grows there.")
    unknown = stress_peak_gate(250e6, None, None, at_yield=True)  # the result does not say how much plastic strain there is
    assert "the material has yielded there" in unknown.message and "(largest" not in unknown.message


# ----------------------------------------------------------------------------- which step, and a result without a stress field
def test_the_step_of_a_capped_peak_is_the_one_the_headline_is_from(bars):
    _, (mesh, fine) = bars
    spec, last = as_yielded(mesh, fine, plastic_strain=0.002, kind="time", study_type=StudyType.QUASI_STATIC)
    loaded = last.steps[0]
    record = loaded.meta["yield_limit"]
    unloaded = dataclasses.replace(loaded, index=1, label="time 2 s", node_fields={**loaded.node_fields, "stress": 0.2 * loaded.node_fields["stress"]},
                                   meta={**loaded.meta, "yield_limit": {**record, "nodal_peak": 0.2 * record["nodal_peak"], "nodes_limited": 0}})
    event = dataclasses.replace(last, steps=[loaded, unloaded])
    assert _step_of_peak(event, True) is loaded and _step_of_peak(event, False) is unloaded
    bare = dataclasses.replace(unloaded, meta={})  # a step without the record: the last one, as for any run in time
    assert _step_of_peak(dataclasses.replace(last, steps=[loaded, bare]), True) is bare
    assert _step_of_peak(dataclasses.replace(last, steps=[]), True) is None
    # a step in time whose peak the screen does not mark gives a record only when the result says that the peak is capped
    assert peak_stress_evidence(mesh, MATERIALS, loaded, spec).reason == NO_STATIC_STEP
    found = peak_stress_evidence(mesh, MATERIALS, loaded, spec, capped=True)
    assert found.available and not found.singular and found.no_estimate == NO_STATIC_STEP and found.relative_error is None


def test_a_result_in_time_without_a_stress_field_still_says_that_its_peak_is_capped(bars):
    _, (mesh, fine) = bars
    spec, last = as_yielded(mesh, fine, plastic_strain=0.002, kind="time", study_type=StudyType.QUASI_STATIC)
    step = last.steps[0]
    bare = dataclasses.replace(last, steps=[dataclasses.replace(step, node_fields={k: v for k, v in step.node_fields.items() if k != "stress"})])
    card = card_for_result(mesh, spec, MATERIALS, bare)
    assert check(card, "stress_peak").status == "pass" and "capped by yielding" in check(card, "stress_peak").message
    assert card.error_band["stress"] is None and card.error_band_method["stress"] == f"unknown: {YIELDED_NO_BAND}"
    assert "the result holds no static load step" in card.error_band_method["displacement"]
