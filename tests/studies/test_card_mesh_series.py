"""The route the card names for an error band it cannot give: the same study on a finer mesh, run with the earlier results.

Every result here is really solved. The reference is the same problem on a much finer mesh.
"""

import dataclasses
import re

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import Check
from fea.core.study import (
    BucklingOptions,
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    MaterialAssignment,
    MeshRecipe,
    ModalOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.results.store import save_result
from fea.studies.confidence import card_text
from fea.studies.evidence import NO_ESTIMATE, series_evidence, stored_series
from fea.studies.gates import DEFAULTS
from fea.studies.run import run_study

STEEL = get_material("steel")
MESHES = ((4, 1, 1), (8, 2, 2), (16, 4, 4))


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def study(kind="static", **more) -> StudySpec:
    parts = {
        "static": {"supports": [Fixed(faces=faces("x0"))], "loads": [ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -100.0))]},
        "modal": {"supports": [Fixed(faces=faces("x0"))], "modal": ModalOptions(n_modes=2)},
        "buckling": {"supports": [Fixed(faces=faces("x0"))], "loads": [PressureLoad(faces=faces("x1"), magnitude=1e6)],
                     "buckling": BucklingOptions(n_modes=1)},
        "thermal": {"thermal": [FixedTemperature(faces=faces("x0"), temperature=400.0),
                                Convection(faces=faces("x1", "y1"), coefficient=500.0, ambient_temperature=300.0)]},
    }[kind]
    return StudySpec(**{"name": "bar", "type": kind, "geometry_id": "geo_1",
                        "materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)], **parts, **more})


def solve(spec, divisions, backend="inhouse", **more):
    return run_study(box_mesh((0.2, 0.02, 0.02), divisions), spec, {1: STEEL}, backend=backend, **more)


def message(card, name) -> str:
    return next(c.message for c in card.checks if c.name == name)


@pytest.mark.parametrize("kind", ["static", "modal", "buckling"])
def test_the_bands_appear_with_two_and_with_three_meshes_and_hold(kind):
    spec = study(kind)
    quantity = {"static": "displacement", "modal": "frequency", "buckling": "buckling_factor"}[kind]
    key = {"static": "max_displacement", "modal": "frequencies", "buckling": "critical_load_factor"}[kind]
    runs, cards = {}, []
    for i, divisions in enumerate(MESHES):
        result = solve(spec, divisions, earlier=dict(runs))
        runs[f"res_{i}"] = result
        cards.append(result.confidence)
    assert "mesh_series" not in {c.name for c in cards[0].checks}
    assert "2-mesh" in cards[1].error_band_method[quantity] and "3-mesh" in cards[2].error_band_method[quantity]
    assert "compared with the same study on 1 coarser mesh of the part" in message(cards[1], "mesh_series")
    assert "2 coarser meshes" in message(cards[2], "mesh_series")

    if kind == "static":  # the peak sits at the rim of the support: no number of meshes gives that stress a band
        assert all(card.error_band["stress"] is None for card in cards)

    def value(result) -> float:
        found = result.summary[key]
        return float(found[0] if isinstance(found, (list, tuple)) else found)

    truth = value(solve(spec, (32, 6, 6), confidence=False))
    for divisions, result, card in zip(MESHES[1:], list(runs.values())[1:], cards[1:], strict=True):
        band = card.error_band[quantity]
        assert band is not None and abs(value(result) - truth) / truth <= band, (divisions, band)


def test_the_card_names_the_steps_that_give_a_band_and_no_command_that_does_not_exist():
    """A result with one mesh and no estimate: what the card says to do is what the test above does."""
    text = card_text(solve(study("modal"), (4, 1, 1)).confidence)  # one element through: no band from one mesh
    assert "mesh the same geometry with smaller elements, run this study on that mesh and compare the two results" in text
    assert "mesh-convergence study" not in text and "mesh-convergence study" not in NO_ESTIMATE
    for kind in ("static", "buckling", "thermal"):
        assert "run a mesh-convergence study" not in card_text(solve(study(kind), (4, 1, 1)).confidence)


def test_results_that_are_not_the_same_study_are_left_out_with_the_reason():
    spec = study()
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    here = run_study(mesh, spec, {1: STEEL}, backend="inhouse", confidence=False)
    good = solve(spec.model_copy(update={"name": "the bar again", "description": "coarser", "mesh": MeshRecipe(size=0.05)}), (4, 1, 1), confidence=False)
    other_load = solve(study(loads=[ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -50.0))]), (4, 1, 1), confidence=False)
    finer = solve(spec, (12, 3, 3), confidence=False)
    stopped = dataclasses.replace(good, checks=[Check(name="run_completed", status="fail", message="stopped")])
    straight = solve(spec.model_copy(update={"mesh": MeshRecipe(curved=False)}), (4, 1, 1), confidence=False)
    other_engine = dataclasses.replace(good, provenance=good.provenance.model_copy(update={"backend": "ccx-2.23"}))
    found = series_evidence(mesh, here, {"res_good": good, "res_load": other_load, "res_finer": finer, "res_stopped": stopped,
                                         "res_straight": straight, "res_ccx": other_engine})
    assert [m["name"] for m in found.meshes] == ["res_good", "this result"]
    why = dict(re.match(r"(\w+) \((.*)\)$", text, re.S).groups() for text in found.left_out)
    assert set(why) == {"res_load", "res_finer", "res_stopped", "res_straight", "res_ccx"}
    assert "loads" in why["res_load"] and "finer" in why["res_finer"] and "stopped early" in why["res_stopped"]
    assert "curved" in why["res_straight"] and "CalculiX" in why["res_ccx"]
    note, = found.checks()
    assert note.status == "info" and "Not compared:" in note.message
    only_bad = series_evidence(mesh, here, [other_load])
    assert only_bad.bands == () and only_bad.meshes == () and only_bad.checks()[0].message.startswith("Not compared:")


def test_settings_that_do_not_change_the_system_may_differ():
    spec = study()
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    here = run_study(mesh, spec, {1: STEEL}, backend="inhouse", confidence=False)
    looser = solve(study(solver=SolverOptions(tolerance=1e-9, extra={"small_system_dofs": 10})), (4, 1, 1), confidence=False)
    assert len(series_evidence(mesh, here, [looser]).meshes) == 2
    reduced = solve(study(solver=SolverOptions(integration="calculix")), (4, 1, 1), confidence=False)
    assert "solver" in series_evidence(mesh, here, [reduced]).left_out[0]


def test_a_prescribed_highest_temperature_makes_no_series():
    """It is 400 K on every mesh: a series would find no error at all, whatever the mesh does elsewhere."""
    spec = study("thermal")
    coarse = solve(spec, (4, 1, 1))
    fine = solve(spec, (8, 2, 2), earlier={"res_0": coarse})
    method = fine.confidence.error_band_method["temperature"]
    assert "mesh" in method and "2-mesh" not in method and "not prescribed" in method


@pytest.mark.ccx
def test_the_route_works_for_calculix_too():
    spec = study()
    coarse = solve(spec, (4, 1, 1), backend="ccx")
    fine = solve(spec, (8, 2, 2), backend="ccx", earlier={"res_0": coarse})
    assert "2-mesh" in fine.confidence.error_band_method["displacement"]


def test_the_workspace_lookup_finds_the_results_a_run_can_use(tmp_path):
    from fea.core.workspace import Workspace

    ws, spec = Workspace(tmp_path), study()
    mesh = box_mesh((0.2, 0.02, 0.02), (4, 1, 1))
    kept = solve(spec, (4, 1, 1))
    old = save_result(ws, kept, mesh, result_id="res_old")
    new = save_result(ws, kept, mesh, result_id="res_new")
    save_result(ws, solve(study(loads=[ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -50.0))]), (4, 1, 1)), mesh, result_id="res_load")
    save_result(ws, solve(spec.model_copy(update={"geometry_id": "geo_2"}), (4, 1, 1)), mesh, result_id="res_part")
    fine = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    save_result(ws, run_study(fine, spec, {1: STEEL}, backend="inhouse"), fine, result_id="res_fine")
    found = stored_series(ws, spec, fine.n_tets)
    assert list(found) == [new] and old not in found
    assert not any(s.node_fields for s in found[new].steps)  # read without the fields
    card = run_study(fine, spec, {1: STEEL}, backend="inhouse", earlier=found).confidence
    assert "2-mesh" in card.error_band_method["displacement"] and set(card.error_band) == set(DEFAULTS.required_bands["static"])
    assert stored_series(ws, spec, mesh.n_tets) == {}  # nothing coarser than the coarsest
    assert set(stored_series(ws, spec, 10**6)) == {new, "res_fine"}
    assert stored_series(ws, spec.model_copy(update={"geometry_id": None}), 10**6) == {}  # its faces could be another part's
    assert np.isfinite(card.error_band["displacement"])
