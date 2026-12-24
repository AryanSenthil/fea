"""Heat through one face: from the thermal condition on it where there is one, else an estimate that says how far it is off.

Reference: the solver's own balance of the assembled equations (``fea.fem.thermal.heat_balance``) and the film law
``h (T - T_air)`` integrated here over the face. Tolerance 1e-9 relative.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fea.core.geometry import FacesById
from fea.core.materials import get_material
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.study import Convection, FixedTemperature, HeatFlow, MaterialAssignment, StudySpec, StudyType
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.results import query

ALUMINIUM = {1: get_material("aluminum_6061_t6")}
AIR, FILM, POWER = 298.15, 12.0, 7.0  # K, W/(m^2 K), W


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def plate():
    """A 60 x 4 x 60 mm plate: 7 W into one narrow edge, a film on the two large faces and on the far edge."""
    mesh = box_mesh((0.06, 0.004, 0.06), (6, 1, 6))
    study = StudySpec(name="plate", type=StudyType.THERMAL, materials=[MaterialAssignment(material="aluminum_6061_t6")], thermal=[
        HeatFlow(faces=faces("x0"), power=POWER),
        Convection(faces=faces("y0", "y1", "x1"), coefficient=FILM, ambient_temperature=AIR)])
    system = thermal.assemble_thermal(mesh, study, ALUMINIUM)
    T = thermal.solve_steady(system)
    fields = {"temperature": T, "reaction_heat": thermal.reaction_heat(system, T), "heat_flux": thermal.heat_flux_nodal(mesh, ALUMINIUM, T)}
    return mesh, study, fields, thermal.heat_balance(system, T)


def summary(mesh, study, fields, meta=None, backend="inhouse-cpu"):
    step = ResultStep(index=0, kind="thermal", value=1.0, node_fields=fields, meta=meta or {})
    out = query.result_summary(ResultSet(study=study.model_dump(mode="json"), steps=[step], provenance=Provenance(backend=backend)), mesh)
    json.dumps(out, allow_nan=False)
    assert out["heat_balance"]["outflow_note"] == query.FACE_SOURCE_NOTE and "outflow_note" not in out["steps"][0]["heat_balance"]
    return out["heat_balance"], step


def test_a_face_with_a_film_reports_the_film_and_not_the_recovered_flux():
    """Before: the recovered nodal flux, which next to the heat source is off by tens of percent, as a plain number."""
    mesh, study, fields, reference = plate()
    hb, step = summary(mesh, study, fields)
    rows = {e["face"]: e for e in hb["outflow_by_face"]}
    film = [BOX_FACES[n] for n in ("y0", "y1", "x1")]
    for f in film:
        law = FILM * (query.face_integral(mesh, fields["temperature"], [f]) - AIR * query.face_area(mesh, [f]))
        assert rows[f] == {"face": f, "outflow": pytest.approx(law, rel=1e-9), "source": "condition"}, f
    # together they carry what the solver's balance says the film carries, and all that went in
    carried = -next(e["power"] for e in reference.by_condition if e["kind"] == "convection")
    assert sum(rows[f]["outflow"] for f in film) == pytest.approx(carried, rel=1e-9) == pytest.approx(POWER, rel=1e-9)
    assert rows[BOX_FACES["x0"]] == {"face": BOX_FACES["x0"], "outflow": pytest.approx(-POWER, rel=1e-12), "source": "condition"}
    # the estimate this replaces is not the same number (here 0.2 % off; 50 % on a pad beside its heat source)
    estimate = query.face_flux(mesh, fields["heat_flux"], [BOX_FACES["y0"]])
    assert abs(estimate - rows[BOX_FACES["y0"]]["outflow"]) > 1e-3 * rows[BOX_FACES["y0"]]["outflow"]
    one = query.face_heat_flow(mesh, study.model_dump(mode="json"), step, [BOX_FACES["y0"]], backend="inhouse-cpu")
    assert one["source"] == "condition" and one["outflow"] == rows[BOX_FACES["y0"]]["outflow"] and one["recovered"] == pytest.approx(estimate)
    assert "error" not in one


def test_a_face_with_only_the_recovered_flux_says_so_and_how_far_off_it_is():
    """The two free edges have no condition: nothing leaves there, and the estimate's miss is stated beside it."""
    mesh, study, fields, _ = plate()
    hb, step = summary(mesh, study, fields)
    rest = [e for e in hb["outflow_by_face"] if e["source"] == "recovered_flux"]
    assert sorted(e["face"] for e in rest) == sorted([BOX_FACES["z0"], BOX_FACES["z1"]]) == sorted(hb["recovered_flux_faces"]["faces"])
    said = sum(e["outflow"] for e in rest)
    block = hb["recovered_flux_faces"]
    assert block["outflow"] == pytest.approx(said) and block["expected"] == pytest.approx(0.0, abs=1e-9 * POWER)
    assert block["error"] == pytest.approx(abs(said), rel=1e-6) and block["error"] > 1e-6
    assert "names the source of each face" in hb["note"]
    both = query.face_heat_flow(mesh, study.model_dump(mode="json"), step, [BOX_FACES["z0"], BOX_FACES["y0"]], backend="inhouse-cpu")
    assert both["source"] == "mixed" and both["error"] == block["error"] and both["error_faces"] == block["faces"]


def test_a_face_held_at_a_temperature_keeps_the_estimate_with_its_error():
    """Its heat is the reaction heat; what the estimate misses is measured against it."""
    mesh = box_mesh((0.06, 0.004, 0.06), (6, 1, 6))
    study = StudySpec(name="plate", type=StudyType.THERMAL, materials=[MaterialAssignment(material="aluminum_6061_t6")], thermal=[
        FixedTemperature(faces=faces("x0"), temperature=350.0), Convection(faces=faces("y0", "y1"), coefficient=FILM, ambient_temperature=AIR)])
    system = thermal.assemble_thermal(mesh, study, ALUMINIUM)
    T = thermal.solve_steady(system)
    fields = {"temperature": T, "reaction_heat": thermal.reaction_heat(system, T), "heat_flux": thermal.heat_flux_nodal(mesh, ALUMINIUM, T)}
    hb, _ = summary(mesh, study, fields)
    block = hb["recovered_flux_faces"]
    assert BOX_FACES["x0"] in block["faces"] and block["expected"] == pytest.approx(-fields["reaction_heat"].sum(), rel=1e-9)
    assert block["error"] == pytest.approx(abs(block["outflow"] - block["expected"]))
    # without reaction_heat the film faces are still exact, and the error of the rest is unknown, not zero
    del fields["reaction_heat"]
    hb, _ = summary(mesh, study, fields)
    assert {e["face"]: e["source"] for e in hb["outflow_by_face"]}[BOX_FACES["y0"]] == "condition"
    assert hb["recovered_flux_faces"]["error"] is None and hb["recovered_flux_faces"]["expected"] is None


def test_the_films_of_a_cooling_run_are_read_from_the_step():
    """An electronics-cooling run cools faces through films that are not conditions of the study; it writes what each gave off."""
    mesh, study, fields, _ = plate()
    bare = study.model_copy(update={"thermal": [study.thermal[0]]})
    films = [{"face": BOX_FACES[n], "convection": c, "radiation": r} for n, c, r in (("y0", 2.5, 0.75), ("y1", 2.25, 0.5), ("x1", 0.75, 0.25))]
    hb, _ = summary(mesh, bare, fields, meta={"films": films})
    rows = {e["face"]: e for e in hb["outflow_by_face"]}
    assert rows[BOX_FACES["y0"]] == {"face": BOX_FACES["y0"], "outflow": 3.25, "source": "condition"}
    assert rows[BOX_FACES["y1"]]["outflow"] == 2.75 and rows[BOX_FACES["x1"]]["outflow"] == 1.0
    assert rows[BOX_FACES["z0"]]["source"] == "recovered_flux"


def test_a_face_between_two_bodies_is_never_called_exact():
    """Heat also passes through it into the other body, which no condition on the face says."""
    mesh, study, fields, _ = plate()
    mesh.meta["interfaces"] = [[BOX_FACES["y0"], BOX_FACES["z0"]]]
    hb, _ = summary(mesh, study, fields)
    assert {e["face"]: e["source"] for e in hb["outflow_by_face"]}[BOX_FACES["y0"]] == "recovered_flux"


def test_nothing_is_called_exact_when_a_condition_names_no_faces():
    mesh, study, fields, _ = plate()
    record = study.model_dump(mode="json")
    record["thermal"][1]["faces"] = {"by": "name", "names": ["top"]}
    step = ResultStep(index=0, kind="thermal", value=1.0, node_fields=fields)
    flow = query.face_heat_flow(mesh, record, step, [BOX_FACES["x0"]])
    assert flow["source"] == "recovered_flux" and flow["error"] is None
    assert np.isfinite(flow["outflow"])
