"""What the card of a buckling study says besides the factor: whether the part yields first, and which modes are not real ones."""

import json

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.study import (
    BucklingOptions,
    Fixed,
    ForceLoad,
    MaterialAssignment,
    MomentLoad,
    PressureLoad,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.confidence import card_text
from fea.studies.evidence import (
    buckling_place_evidence,
    buckling_yield_evidence,
    critical_load,
    von_mises_by_body,
)
from fea.studies.gates import buckling_place_gate, buckling_yield_gate
from fea.studies.run import run_study

STEEL = get_material("steel")
E = STEEL.youngs_modulus


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def column(pressure=1.0e6, material=STEEL, **more) -> StudySpec:
    return StudySpec(name="column", type="buckling", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)],
                     supports=[Fixed(faces=faces("x0"))], loads=[PressureLoad(faces=faces("x1"), magnitude=pressure)],
                     buckling=BucklingOptions(n_modes=2), **more)


def with_yield(strength):
    return STEEL.model_copy(update={"name": "test steel", "yield_strength": strength, "plastic_curve": None})


def run(length, material, side=0.05, divisions=(20, 1, 1)):
    result = run_study(box_mesh((length, side, side), divisions), column(material=material), {1: material}, backend="inhouse")
    return result, {c.name: c for c in result.confidence.checks}


# ----------------------------------------------------------------------------- yielding against buckling
def test_a_stocky_column_yields_first_and_the_card_gives_both_numbers():
    """1 MPa on a clamped-free 1 m column, 50 mm square: Euler gives a factor near 200 for E = 200 GPa, and the stress is 1 MPa,
    so a material that yields at 100 MPa is past its strength at half the buckling load."""
    result, checks = run(1.0, with_yield(100.0e6))
    check, factor = checks["buckling_yield"], result.summary["critical_load_factor"]
    assert check.status == "warn" and check.limit == pytest.approx(factor)
    assert check.value < check.details["volume_yield_factor"] < factor
    assert check.details["volume_yield_factor"] == pytest.approx(100.0, rel=0.05)  # 100 MPa over the 1 MPa of the shaft
    assert "yields before it buckles" in check.message
    assert f"{check.value:.4g} times the load" in check.message and f"{factor:.4g}" in check.message
    assert "yields before it buckles" in card_text(result.confidence).split("Passed")[1]  # among the most important lines


def test_a_slender_column_buckles_first():
    result, checks = run(1.0, with_yield(2000.0e6))
    check = checks["buckling_yield"]
    assert check.status == "pass" and check.value > result.summary["critical_load_factor"] and "buckles before it yields" in check.message


def test_without_a_yield_strength_the_card_says_it_could_not_compare():
    result, checks = run(1.0, with_yield(None))
    check = checks["buckling_yield"]
    assert check.status == "info" and "could not be compared with yielding" in check.message and "test steel has no yield strength" in check.message
    assert "could not be compared" in card_text(result.confidence)


def test_only_a_peak_past_yield_is_told_apart_from_a_part_past_yield():
    local = buckling_yield_gate(50.0, 20.0, 80.0, peak=10e6, strength=200e6)
    whole = buckling_yield_gate(50.0, 20.0, 40.0, peak=10e6, strength=200e6)
    assert local.status == whole.status == "warn"
    assert "in one place" in local.message and "yields before it buckles" in whole.message
    assert buckling_yield_gate(50.0, 51.0, 90.0).status == "pass"
    assert buckling_yield_gate(None, 20.0, 40.0).status == "info"
    assert buckling_yield_gate(50.0, None, None, reason="the result does not hold the stress before buckling").status == "info"


def test_a_material_without_strength_beside_one_with_is_named():
    mesh = box_mesh((0.2, 0.05, 0.05), (4, 1, 1))
    mesh.tet_body[mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] > 0.1] = 2
    glue = with_yield(None).model_copy(update={"name": "glue"})
    spec = StudySpec(name="two", type="buckling", supports=[Fixed(faces=faces("x0"))], loads=[PressureLoad(faces=faces("x1"), magnitude=1e6)],
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL), MaterialAssignment(bodies=BodiesById(ids=[2]), material=glue)])
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = -10.0e6
    result = buckled(mesh, spec, stress=stress)
    record = buckling_yield_evidence(mesh, spec, {1: STEEL, 2: glue}, result)
    assert record.no_strength == ("glue",) and record.first_yield == pytest.approx(STEEL.yield_strength / 10.0e6)
    assert "of body 1 (" in record.where and "Not compared: glue has no yield strength" in record.checks()[0].message


def test_the_volume_figure_is_the_stress_a_share_of_the_volume_exceeds():
    mesh = box_mesh((1.0, 0.1, 0.1), (100, 1, 1))
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = 100.0 * mesh.nodes[:, 0]  # 0 to 100 Pa along the bar: 5 percent of it is above 95
    row, = von_mises_by_body(mesh, stress)
    assert row["peak"] == pytest.approx(100.0) and row["exceeded"] == pytest.approx(95.0, abs=0.6) and row["point"][0] == 1.0
    json.dumps(row)
    stress[3, 0] = np.nan
    assert von_mises_by_body(mesh, stress)[0]["peak"] is None


# ----------------------------------------------------------------------------- the critical load
@pytest.mark.parametrize("backend", ["inhouse", pytest.param("ccx", marks=pytest.mark.ccx)])
def test_the_result_holds_the_critical_load_and_not_only_the_factor(backend):
    spec = StudySpec(name="column", type="buckling", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     supports=[Fixed(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=(-500.0, 0.0, 0.0))])
    result = run_study(box_mesh((1.0, 0.05, 0.05), (10, 1, 1)), spec, {1: STEEL}, backend=backend)
    factor = result.summary["critical_load_factor"]
    load = result.summary["critical_load"]
    assert load["unit"] == "N" and load["value"] == pytest.approx(500.0 * factor) and load["factor"] == factor
    euler = np.pi**2 * E * (0.05**4 / 12.0) / 4.0
    assert load["value"] == pytest.approx(euler, rel=0.03)
    check = next(c for c in result.confidence.checks if c.name == "buckling_yield")
    assert check.status in ("pass", "warn") and f"({load['short']})" in check.message and "kN in -X" in load["short"]


def test_several_loads_are_all_named_at_the_critical_point():
    spec = column().model_copy(update={"loads": [PressureLoad(faces=faces("x1"), magnitude=2.0e5), MomentLoad(faces=faces("x1"), vector=(0.0, 3.0, 4.0))]})
    mesh = box_mesh((1.0, 0.1, 0.1), (4, 1, 1))
    record = buckling_yield_evidence(mesh, spec, {1: STEEL}, buckled(mesh, spec, factors=(10.0,), stress=np.ones((mesh.n_nodes, 6))))
    assert "2 MPa" in record.critical and "50 N" in record.critical and record.critical in record.checks()[0].message
    assert critical_load(spec, None) is None


# ----------------------------------------------------------------------------- where the modes sit
def buckled(mesh, spec, shapes=(), stress=None, factors=None) -> ResultSet:
    """A buckling result with these mode shapes, as a runner stores it."""
    shapes = shapes or [bow(mesh)]
    steps = [] if stress is None else [ResultStep(index=0, kind="static", value=1.0, node_fields={"stress": stress})]
    for i, shape in enumerate(shapes):
        steps.append(ResultStep(index=len(steps), kind="buckling_mode", value=float((factors or range(10, 99, 10))[i]), node_fields={"displacement": shape}))
    return ResultSet(study=spec.model_dump(mode="json"), steps=steps, summary={},
                     provenance=Provenance(backend="test", n_nodes=mesh.n_nodes, n_elements=mesh.n_tets))


def bow(mesh):
    out = np.zeros((mesh.n_nodes, 3))
    out[:, 1] = 1.0 - np.cos(0.5 * np.pi * mesh.nodes[:, 0] / mesh.nodes[:, 0].max())
    return out


def wrinkle(mesh, at):
    out = np.zeros((mesh.n_nodes, 3))
    out[int(np.argmin(np.linalg.norm(mesh.nodes - at, axis=1))), 2] = 1.0
    return out


@pytest.fixture(scope="module")
def beam():
    return box_mesh((1.0, 0.1, 0.1), (20, 2, 2))


def test_a_wrinkle_at_the_edge_of_a_support_is_named_and_a_real_mode_is_not(beam):
    spec = column()
    result = buckled(beam, spec, [bow(beam), wrinkle(beam, (0.05, 0.1, 0.1))], factors=(20.0, 750.0))
    record = buckling_place_evidence(beam, spec, result)
    assert [w["mode"] for w in record.wrinkles] == ["2"] and record.lowest == "1"
    check, = record.checks()
    assert check.status == "warn" and "mode 2 (factor 750)" in check.message and "fixed support" in check.message
    assert "Mode 1" not in check.message and "is the lowest" not in check.message


def test_a_wrinkle_that_is_the_lowest_mode_puts_the_factor_itself_in_doubt(beam):
    spec = column()
    result = buckled(beam, spec, [wrinkle(beam, (0.05, 0.1, 0.1)), bow(beam)], factors=(20.0, 30.0))
    check, = buckling_place_evidence(beam, spec, result).checks()
    assert check.status == "warn" and "Mode 1 is the lowest" in check.message and "may depend on the mesh" in check.message


def test_a_wrinkle_away_from_every_edge_and_a_short_column_pass(beam):
    spec = column()
    away = buckling_place_evidence(beam, spec, buckled(beam, spec, [wrinkle(beam, (0.5, 0.05, 0.1))]))
    assert away.checks()[0].status == "pass"  # ten elements from the support, no sharp inside edge
    stub = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))  # its free end is two elements from the support, but half of it moves
    short = buckling_place_evidence(stub, spec, buckled(stub, spec, [bow(stub)]))
    assert short.modes[0]["elements"] < 3.0 and short.checks()[0].status == "pass"


def test_the_edge_of_the_load_does_not_make_a_mode_a_wrinkle(beam):
    """A part may well buckle under its load: only support edges and sharp inside edges count."""
    spec = column().model_copy(update={"loads": [ForceLoad(faces=faces("x1"), vector=(-1.0, 0.0, 5.0))]})
    assert buckling_place_evidence(beam, spec, buckled(beam, spec, [wrinkle(beam, (1.0, 0.1, 0.1))])).checks()[0].status == "pass"


def test_modes_of_the_reversed_load_are_named_as_such():
    text = buckling_place_gate([{"mode": "1 of the reversed load", "factor": -40.0, "edge": "edge of a fixed support", "distance": 0.001,
                                 "elements": 0.5}], "1").message
    assert "1 of the reversed load" in text and "is the lowest" not in text


def test_a_real_run_carries_both_checks():
    result, checks = run(1.0, STEEL)
    assert checks["buckling_mode_place"].status == "pass" and len(checks["buckling_mode_place"].details["modes"]) == 2
    assert {"buckling_yield", "buckling_mode_place"} <= set(checks)
    json.dumps(result.summary)
