"""study.mesh_series: one job that makes the meshes of a series, runs the study on each and leaves the finest result judged by all.

The part is the bar of 100 x 10 x 10 mm; its lowest frequencies are known from a mesh far finer than those of the series.
"""

from __future__ import annotations

import numpy as np
import pytest
from mesh_shop import go
from test_study_parts import FIXED, ask, bar_study, job, own_copy, study_shop

from fea.commands import study_series
from fea.commands.study import SERIES_SIZE_RATIO
from fea.core.errors import FeaError
from fea.core.materials import get_material
from fea.core.testing import BOX_FACES, box_mesh
from fea.engine.registry import get_command
from fea.results.store import list_results, load_result, result_info

APART = SERIES_SIZE_RATIO ** 3


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("mesh_series"))


def modal(shop, name, **more) -> str:
    made = ask(shop.ws, "study.create", name=name, type="modal", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED]}, modal={"n_modes": 5}, **more)
    return made.study_id


def refused(shop, study_id, **args) -> dict:
    """The error of a series that is refused, whether at the door or in the job."""
    try:
        done, _ = job(shop.ws, "study.mesh_series", study_id=study_id, **args)
    except FeaError as exc:
        return {"code": exc.code, "message": exc.message, "hint": exc.hint, "details": exc.details}
    assert done.state == "failed", done
    return done.error if isinstance(done.error, dict) else done.error.model_dump()


def test_three_meshes_give_the_finest_result_the_bands_of_a_series_that_hold_the_truth(shop):
    study_id = modal(shop, "Series of three")
    done, events = job(shop.ws, "study.mesh_series", study_id=study_id, finest_size="3 mm", note="bands")
    assert done.state == "succeeded", done.error
    out = done.result
    counts = [level["elements"] for level in out["levels"]]
    assert len(counts) == 3 and all(APART * a <= b for a, b in zip(counts, counts[1:], strict=False)) and counts[-1] < 5000
    assert [round(1e3 * level["size"], 3) for level in out["levels"]] == [6.75, 4.5, 3.0]
    assert out["result_id"] == out["levels"][-1]["result_id"] and len({level["result_id"] for level in out["levels"]}) == 3
    card = result_info(shop.ws, out["result_id"])["confidence"]
    assert "3-mesh" in card["error_band_method"]["frequency"]
    compared, = [c for c in card["checks"] if c["name"] == "mesh_series"]
    assert [m["name"] for m in compared["details"]["meshes"][:-1]] == [level["result_id"] for level in out["levels"][:-1]]
    assert compared["details"]["values"]["frequency"] == pytest.approx([level["values"]["frequency"] for level in out["levels"]])

    from fea.core.geometry import BodiesById, FacesById
    from fea.core.study import Fixed, MaterialAssignment, ModalOptions, StudySpec
    from fea.studies.run import run_study

    spec = StudySpec(name="truth", type="modal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")],
                     supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))], modal=ModalOptions(n_modes=5))
    truth = [s.value for s in run_study(box_mesh((0.1, 0.01, 0.01), (50, 6, 6)), spec, {1: get_material("steel")}, confidence=False).steps]
    mine = [s.value for s in load_result(shop.ws, out["result_id"], fields=[]).steps]
    assert abs(mine[0] / truth[0] - 1) <= card["error_band"]["frequency"]
    if card["error_band"]["higher_frequencies"] is not None:
        assert np.max(np.abs(np.divide(mine[1:], truth[1:]) - 1)) <= card["error_band"]["higher_frequencies"]
    # progress only goes up, and names the mesh and the run it is at
    shown = [e.fraction for e in events if e.fraction is not None]
    assert shown == sorted(shown) and shown[-1] == 1.0
    assert any("mesh 2 of 3" in e.message for e in events) and any("run 3 of 3" in e.message for e in events)
    assert "3 meshes" in out["verdict"] and "frequency" in out["verdict"]
    # once more: the meshes are there already
    again, _ = job(shop.ws, "study.mesh_series", study_id=study_id, finest_size="3 mm", levels=2)
    assert [level["mesh_reused"] for level in again.result["levels"]] == [True, True]


def test_the_sizes_come_from_the_mesh_settings_of_the_study_and_every_local_size_is_scaled(shop):
    load = {"by": "name", "names": ["load"]}
    study_id = bar_study(shop, "Local sizes", mesh={"fidelity": "custom", "size": "4 mm", "elements_per_circle": 12, "refinements": [{"faces": load, "size": "2 mm"}],
                                                    "extra": {"wall_thickness": 0.01, "optimize_threshold": 0.4}})
    plan = study_series._plan(shop.ws, study_series.SeriesArgs(study_id=study_id, levels=3, ratio=2.0))
    assert plan.sizes == pytest.approx([4 * plan.sizes[-1], 2 * plan.sizes[-1], plan.sizes[-1]])
    assert [r.refinements[0].size for r in plan.recipes] == pytest.approx([0.008, 0.004, 0.002])
    assert [r.elements_per_circle for r in plan.recipes] == [3, 6, 12]
    assert plan.recipes[0].extra == {"optimize_threshold": 0.4} and plan.recipes[-1] == plan.stored.spec.mesh


def test_a_series_beyond_the_element_limit_is_refused_before_anything_is_made(shop):
    study_id = modal(shop, "Too large")
    before = len(list_results(shop.ws))
    error = refused(shop, study_id, finest_size="1 mm", max_elements=5000)
    assert error["code"] == "mesh_series_too_large" and "max_elements = 5,000" in error["message"] and "finest_size" in error["hint"]
    assert len(list_results(shop.ws)) == before
    # the expected count can be too low: what the meshes really have is held against the limit too
    plan = study_series._plan(shop.ws, study_series.SeriesArgs(study_id=study_id, finest_size="3 mm"))
    real = [level["elements"] for level in job(shop.ws, "study.mesh_series", study_id=study_id, finest_size="3 mm")[0].result["levels"]]
    if sum(plan.elements) < sum(real):
        assert refused(shop, study_id, finest_size="3 mm", max_elements=sum(real) - 1)["code"] == "mesh_series_too_large"


def test_meshes_that_come_out_too_alike_are_refused_before_a_solve(shop, monkeypatch):
    study_id = modal(shop, "Alike")
    monkeypatch.setattr(study_series.store, "mesh_size", lambda mesh: (3000, 1000))
    before = len(list_results(shop.ws))
    error = refused(shop, study_id, finest_size="4 mm", levels=2)
    assert error["code"] == "mesh_series_too_close" and "2.2 times" in error["message"] and len(list_results(shop.ws)) == before


def test_a_study_on_the_temperatures_of_another_result_is_refused_by_name(shop):
    made = ask(shop.ws, "study.create", name="Foreign", type="thermal_stress", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED]}, temperature_from="res_0123456789")
    assert refused(shop, made.study_id)["code"] == "mesh_series_needs_one_mesh"


def test_a_run_that_fails_on_a_finer_mesh_keeps_and_names_the_results_before_it(shop, monkeypatch):
    study_id, real = bar_study(shop, "Stops"), study_series.study.run
    calls = []

    def second_fails(ctx, args):
        calls.append(args.mesh_id)
        if len(calls) == 2:
            raise FeaError("no memory left", code="out_of_memory")
        return real(ctx, args)

    monkeypatch.setattr(study_series.study, "run", second_fails)
    error = refused(shop, study_id, finest_size="4 mm", levels=2)
    assert error["code"] == "out_of_memory" and "mesh 2 of 2" in error["message"]
    kept, = error["details"]["mesh_series"]["finished"]
    assert kept in error["message"] and result_info(shop.ws, kept)["result_id"] == kept


def test_the_peak_at_the_clamped_end_gets_no_band_from_the_series(shop):
    """More meshes must not turn a peak that never settles into a number with a band."""
    study_id = bar_study(shop, "Clamped end")
    done, _ = job(shop.ws, "study.mesh_series", study_id=study_id, finest_size="3 mm")
    assert done.state == "succeeded", done.error
    bands = {b["quantity"]: b["band"] for b in done.result["confidence"]["bands"]}
    assert bands["stress"] is None and bands["displacement"] is not None
    peaks = [level["values"]["stress"] for level in done.result["levels"]]
    assert peaks[-1] > peaks[0]


def test_registered_as_a_job_with_limits_in_its_schema():
    spec = get_command("study.mesh_series")
    assert spec.long_running and not spec.read_only and not spec.is_destructive and spec.gpu_for is not None
    fields = spec.input_model.model_json_schema()["properties"]
    assert (fields["levels"]["minimum"], fields["levels"]["maximum"]) == (2, 5) and fields["ratio"]["minimum"] == SERIES_SIZE_RATIO
    assert all(f.get("description") for name, f in fields.items())


def test_the_lane_follows_the_finest_mesh_and_the_solver(shop):
    needs = get_command("study.mesh_series")
    study_id = bar_study(shop, "Lane")
    args = {"study_id": study_id, "levels": 2, "max_elements": 20_000_000}
    assert not needs.needs_gpu(needs.input_model(**args, finest_size="4 mm"))
    assert needs.needs_gpu(needs.input_model(**args, finest_size="0.4 mm"))
    ask(shop.ws, "study.update", study_id=study_id, solver={"device": "cpu"})
    assert not needs.needs_gpu(needs.input_model(**args, finest_size="0.4 mm"))
    # a run with both solvers needs what the in-house one needs, whichever solver the study names
    from fea.commands import _studyio

    big = go(shop.ws, "mesh.generate", geometry_id=shop.bar, fidelity="custom", size="1.2 mm").mesh_id
    ask(shop.ws, "study.update", study_id=study_id, solver={"device": "auto", "backend": "ccx"})
    alone, both = (_studyio.wants_gpu(study_id, big, both_solvers=both) for both in (False, True))
    ask(shop.ws, "study.update", study_id=study_id, solver={"backend": "inhouse"})
    assert not alone and both == _studyio.wants_gpu(study_id, big) is True


def test_study_run_compares_two_solvers_on_request(shop):
    mesh = go(shop.ws, "mesh.generate", geometry_id=shop.bar, fidelity="custom", size="5 mm").mesh_id
    done, _ = job(shop.ws, "study.run", study_id=modal(shop, "Both"), mesh_id=mesh, compare_solvers=True)
    assert done.state == "succeeded", done.error
    card = result_info(shop.ws, done.result["result_id"])["confidence"]
    said, = [c for c in card["checks"] if c["name"] == "solvers_compared"]
    assert said["status"] == "info" and said["details"]["compared"] == ["frequency", "higher_frequencies"], said
    assert "solver agreement" in card["error_band_method"]["frequency"]
