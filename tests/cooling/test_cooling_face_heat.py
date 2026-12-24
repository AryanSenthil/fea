"""Heat through one face of a cooled part: what its film and its radiation carry, as the run wrote it, not a recovered flux.

A 100 x 4 x 120 mm aluminium plate, 7 W into one narrow edge, still air on every other face. By hand the two large
faces carry nearly all of it in equal parts (the plate is thin, so both see the same temperatures).
"""

from __future__ import annotations

import pytest
from cooling_models import box_model

from fea.cooling.study import run_cooling_study
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import CoolingEnvironment, HeatFlow, MaterialAssignment, StudySpec
from fea.core.testing import box_mesh
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call
from fea.results import query
from fea.results.store import save_result

POWER = 7.0
W, T, H = 0.10, 0.004, 0.12


@pytest.fixture(scope="module")
def cooled(tmp_path_factory):
    import fea.commands.results  # noqa: F401  (registers results.face)

    mesh = box_mesh((W, T, H), (5, 1, 6))
    study = StudySpec(type="electronics_cooling", name="plate", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
                      thermal=[HeatFlow(faces=FacesById(ids=[5]), power=POWER)], environment=CoolingEnvironment(emissivity=0.85))
    result = run_cooling_study(mesh, study, {1: get_material("aluminum_6061_t6")}, box_model(W, T, H))
    ws = Workspace(tmp_path_factory.mktemp("cooled") / "ws").ensure()
    save_result(ws, result, mesh, result_id="res_cooled", dtype="float64")
    return mesh, result, LocalContext(ws)


def test_each_cooled_face_reports_what_its_film_and_radiation_carry(cooled):
    mesh, result, _ = cooled
    hb = query.result_summary(result, mesh)["heat_balance"]
    rows = {e["face"]: e for e in hb["outflow_by_face"]}
    films = {f["face"]: f["convection"] + f["radiation"] for f in result.steps[0].meta["films"]}
    assert sorted(films) == [1, 2, 3, 4, 6]
    for face, carried in films.items():
        assert rows[face] == {"face": face, "outflow": pytest.approx(carried, rel=1e-12), "source": "condition"}
    assert rows[5] == {"face": 5, "outflow": pytest.approx(-POWER, rel=1e-12), "source": "condition"}
    # every face has its own number, they add up to nothing left over, and the films carry what went in
    assert hb["recovered_flux_faces"] is None and hb["net_outflow"] == pytest.approx(0.0, abs=1e-8 * POWER)
    assert sum(films.values()) == pytest.approx(POWER, rel=1e-8)
    # by hand: the two large faces carry the same and nearly everything; the estimate that stood here before does not say so
    assert rows[3]["outflow"] == pytest.approx(rows[4]["outflow"], rel=1e-6) and rows[3]["outflow"] + rows[4]["outflow"] > 0.9 * POWER
    recovered = query.face_flux(mesh, result.steps[0].node_fields["heat_flux"], [3])
    assert abs(recovered - rows[3]["outflow"]) > 1e-3 * rows[3]["outflow"]


def test_results_face_states_the_film_heat_and_says_what_it_rests_on(cooled):
    mesh, result, ctx = cooled
    carried = next(f["convection"] + f["radiation"] for f in result.steps[0].meta["films"] if f["face"] == 3)
    out = call("results.face", {"result_id": "res_cooled", "field": "heat_flux", "faces": [3]}, ctx)
    assert out.outward_flux == pytest.approx(carried, rel=1e-9) and out.outward_flux_source == "condition" and out.outward_flux_error is None
    assert out.text.endswith("leaves the part through face 3") and not out.text.startswith("about")
    assert any("exact for the solved temperatures" in n and "recovered nodal flux would say" in n for n in out.notes)
    both = call("results.face", {"result_id": "res_cooled", "field": "heat_flux", "faces": [3, 4, 5]}, ctx)
    assert both.outward_flux == pytest.approx(2 * carried - POWER, rel=1e-6) and both.outward_flux_source == "condition"


def test_a_face_without_a_film_is_given_as_an_estimate_with_its_error(tmp_path):
    """Only the two large faces are cooled: nothing can leave through the edges, and the estimate for them says how far off it is."""
    mesh = box_mesh((W, T, H), (5, 1, 6))
    study = StudySpec(type="electronics_cooling", name="plate", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
                      thermal=[HeatFlow(faces=FacesById(ids=[5]), power=POWER)],
                      environment=CoolingEnvironment(emissivity=0.85, faces=FacesById(ids=[3, 4])))
    result = run_cooling_study(mesh, study, {1: get_material("aluminum_6061_t6")}, box_model(W, T, H))
    ws = Workspace(tmp_path / "ws").ensure()
    save_result(ws, result, mesh, result_id="res_two", dtype="float64")
    block = query.result_summary(result, mesh)["heat_balance"]["recovered_flux_faces"]
    assert block["faces"] == [1, 2, 6] and block["expected"] == pytest.approx(0.0, abs=1e-8 * POWER) and block["error"] > 0.0
    out = call("results.face", {"result_id": "res_two", "field": "heat_flux", "faces": [1]}, LocalContext(ws))
    assert out.outward_flux_source == "recovered_flux" and out.outward_flux_error == pytest.approx(block["error"], rel=1e-9)
    assert out.text.startswith("about ") and "an estimate from the recovered nodal heat flux" in out.text and "off by" in out.text
    assert "over the 3 faces with no film, radiation or given heat flow of their own (face 1, 2, 6)" in out.text
    assert "where the thermal conditions leave nothing: off by" in out.text
