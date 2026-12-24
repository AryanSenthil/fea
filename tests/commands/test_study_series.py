"""A study run on a coarser and then on a finer mesh, all through study.run: the finer result is judged by both, and by nothing else."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from mesh_shop import bring_in, go
from test_study_parts import FIXED, TIP_LOAD, ask, job, own_copy, study_shop

from fea.commands import study as study_commands
from fea.core.study import StudySpec
from fea.results.store import result_info
from fea.studies.gates import DEFAULTS as CARD_DEFAULTS

#: Elements that a mesh must have more than the next coarser one of a series: 1.3 in element size.
APART = study_commands.SERIES_SIZE_RATIO ** 3
TOP = {"by": "extreme", "direction": [0, 0, 1]}
HEAT = {"kind": "heat_flow", "faces": TOP, "power": "20 W"}
AIR = {"kind": "convection", "faces": {"by": "name", "names": ["fixed"]}, "coefficient": 2000, "ambient_temperature": "20 degC"}
#: Study type -> what it holds, and the quantities its card must give a band from the meshes for. The peak stress sits at
#: the rim of the support, where no number of meshes gives a band.
KINDS = {
    "static": ({"supports": [FIXED], "loads": [TIP_LOAD]}, ["displacement"]),
    "modal": ({"supports": [FIXED]}, ["frequency"]),
    "buckling": ({"supports": [FIXED], "loads": [{**TIP_LOAD, "vector": ["-100 N", 0, 0]}]}, ["buckling_factor"]),
    "thermal": ({"thermal": [HEAT, AIR]}, ["temperature"]),
    "thermal_stress": ({"supports": [FIXED], "thermal": [HEAT, AIR]}, ["displacement", "temperature"]),
}


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    """The bar in a workspace of its own with meshes of 5, 3, 2.4, 2.05 and 2 mm."""
    mine = own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("series"))
    made = {size: go(mine.ws, "mesh.generate", geometry_id=mine.bar, fidelity="custom", size=f"{size} mm") for size in (5, 3, 2.4, 2.05, 2)}
    count = {size: m.counts.elements for size, m in made.items()}
    assert APART * count[5] <= count[3] and APART * count[3] <= count[2]  # 5, 3 and 2 mm are a series
    assert 0.9 * count[2] < count[2.05] < count[2]  # nearly one count
    assert APART * count[2.4] > count[2] > 1.4 * count[2.4] and APART * count[3] > count[2.4]  # clearly other meshes, and still too close
    return SimpleNamespace(ws=mine.ws, folder=mine.folder, bar=mine.bar, mesh={size: m.mesh_id for size, m in made.items()}, count=count)


def new_study(series, name, kind="static", geometry_id=None, material="steel", parts=None, **more) -> str:
    made = ask(series.ws, "study.create", name=name, type=kind, geometry_id=geometry_id or series.bar, material=material)
    ask(series.ws, "study.update", study_id=made.study_id, add=parts if parts is not None else KINDS[kind][0], **more)
    return made.study_id


def solve(series, study_id, size, mesh_id=None):
    """Run it; returns the answer of study.run and the stored card."""
    done, _ = job(series.ws, "study.run", study_id=study_id, mesh_id=mesh_id or series.mesh[size])
    assert done.state == "succeeded", done.error
    return done.result, result_info(series.ws, done.result["result_id"])["confidence"]


def compared(card) -> list[str]:
    """The earlier results that the card compares its own with."""
    return [m["name"] for c in card["checks"] if c["name"] == "mesh_series" for m in c["details"]["meshes"][:-1]]


@pytest.mark.parametrize("kind", list(KINDS))
def test_each_finer_mesh_is_judged_by_all_the_coarser_ones(series, kind):
    study_id, before = new_study(series, f"Series {kind}", kind), []
    for meshes, size in enumerate((5, 3, 2), 1):
        answer, card = solve(series, study_id, size)
        assert compared(card) == before, (size, card["checks"])
        for quantity in KINDS[kind][1]:
            method, band = card["error_band_method"][quantity], card["error_band"][quantity]
            assert (f"{meshes}-mesh" in method) == (meshes > 1), (size, quantity, method)
            assert band is not None and band > 0, (size, quantity)
        assert not any("compared" in n.lower() or "do not balance" in n for n in answer["notes"]), answer["notes"]
        before.append(answer["result_id"])
    named = [ask(series.ws, "results.info", result_id=r).fidelity for r in before]
    assert named == ["5 mm", "3 mm", "2 mm"]  # how each mesh was made, not 'custom' three times


def test_only_results_of_the_same_problem_and_the_same_solver_settings_enter(series):
    """One coarse result of every other problem, and then the study itself on the fine mesh."""
    by_id = {"supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}], "loads": [{**TIP_LOAD, "faces": {"by": "id", "ids": [2]}, "vector": [0, 0, "-70 N"]}]}
    half = {**by_id, "loads": [{**by_id["loads"][0], "vector": [0, 0, "-35 N"]}]}
    bracket = bring_in(series.ws, series.folder, ["l_bracket"])["l_bracket"]
    others = {
        "load": solve(series, new_study(series, "Half the load", parts=half), 5)[0],
        "material": solve(series, new_study(series, "Aluminum", parts=by_id, material="aluminum 6061-T6"), 5)[0],
        "geometry": solve(series, new_study(series, "Bracket", parts=by_id, geometry_id=bracket), None,
                          mesh_id=go(series.ws, "mesh.generate", geometry_id=bracket, fidelity="custom", size="15 mm").mesh_id)[0],
    }
    answer, card = solve(series, new_study(series, "The study", parts=by_id), 3)
    assert compared(card) == [] and "-mesh convergence" not in card["error_band_method"]["displacement"]
    assert not any(r["result_id"] in str(card) for r in others.values())
    # a result of the same problem with another solver setting is left out by name, in the answer and on the stored card
    other = solve(series, new_study(series, "Looser solver", parts=by_id, solver={"tolerance": 1e-7}), 5)[0]
    answer, card = solve(series, new_study(series, "The study again", parts=by_id), 3)
    assert compared(card) == [] and "-mesh convergence" not in card["error_band_method"]["displacement"]
    said, = [n for n in answer["notes"] if other["result_id"] in n]
    assert "other solver settings: tolerance" in said
    assert [c["message"] for c in card["checks"] if other["result_id"] in c["message"]] == [said]


def test_two_meshes_of_nearly_one_count_make_no_band(series):
    """A band from the two would be next to nothing. Only the counts are known, so only they are said: 'practically the same
    mesh' was not known, and with local refinement it is not true."""
    study_id = new_study(series, "Twins", "modal", modal={"n_modes": 3})
    twin, _ = solve(series, study_id, 2.05)
    answer, card = solve(series, study_id, 2)
    assert compared(card) == [] and "2-mesh" not in card["error_band_method"]["frequency"]
    said, = [n for n in answer["notes"] if twin["result_id"] in n]
    assert f"({series.count[2.05]:,} elements; the mesh of this run has {series.count[2]:,}, less than 2.2 times as many: too few more for a convergence band)" in said
    assert "same mesh" not in said and "would agree" not in said
    # with a mesh that is really coarser the finer twin makes the series, and the other one stays out of it
    study_id = new_study(series, "Twins and a coarse one", "modal", modal={"n_modes": 2})
    coarse, _ = solve(series, study_id, 3)
    solve(series, study_id, 2.05)
    answer, card = solve(series, study_id, 2)
    assert compared(card) == [coarse["result_id"]] and "2-mesh" in card["error_band_method"]["frequency"]


def test_a_mesh_less_than_the_size_ratio_apart_stays_out_and_is_named(series):
    """2.4 mm against 2 mm is 1.2 in element size (1.5 in count): another mesh, and still too close for a band."""
    assert study_commands.SERIES_SIZE_RATIO == CARD_DEFAULTS.min_refinement_ratio == 1.3  # one number: what the card can make a band from
    study_id = new_study(series, "Close meshes", "modal", modal={"n_modes": 2})
    coarse, _ = solve(series, study_id, 3)
    answer, card = solve(series, study_id, 2.4)  # 3 mm is less than 1.3 away from it
    assert compared(card) == [] and "2-mesh" not in card["error_band_method"]["frequency"]
    said, = [n for n in answer["notes"] if coarse["result_id"] in n]
    assert f"({series.count[3]:,} elements; the mesh of this run has {series.count[2.4]:,}, less than 2.2 times as many" in said
    close = answer
    answer, card = solve(series, study_id, 2)  # 2.4 mm is too close to it, 3 mm is not
    assert compared(card) == [coarse["result_id"]] and "2-mesh" in card["error_band_method"]["frequency"]
    said, = [n for n in answer["notes"] if close["result_id"] in n]
    assert f"'{close['result_id']}' ({series.count[2.4]:,} elements; the mesh of this run has {series.count[2]:,}, less than 2.2 times as many: too few more for a convergence band)" in said
    assert coarse["result_id"] not in said
    assert [c["message"] for c in card["checks"] if c["name"] == "mesh_series_left_out"] == [said]  # on the stored card too


def test_the_series_is_chosen_from_the_finest_down_and_every_pair_is_far_enough_apart(monkeypatch):
    """Each mesh of the series has at least 1.3 times the element size of the next finer one: of this run, and of each other."""
    study = StudySpec.model_validate({"name": "Series", "type": "static", "materials": [{"material": "steel"}]})

    def stored(count: int, **solver) -> SimpleNamespace:
        return SimpleNamespace(provenance=SimpleNamespace(n_elements=count), study={"solver": {**study.solver.model_dump(mode="json"), **solver}})

    earlier = {f"res_{count}": stored(count) for count in (1_000, 1_500, 2_300, 4_000, 9_000, 9_300)} | {"res_loose": stored(1_200, tolerance=1e-6)}
    monkeypatch.setattr("fea.studies.evidence.stored_series", lambda *_: earlier)
    kept, said = study_commands._earlier_results(None, study, 20_000)
    assert list(kept) == ["res_9000", "res_4000", "res_1500"]  # 20,000 / 9,000, 9,000 / 4,000 and 4,000 / 1,500 are all above 2.197
    assert "'res_9300' (9,300 elements; the mesh of this run has 20,000, less than 2.2 times as many: too few more for a convergence band)" in said
    assert "'res_2300' (2,300 elements; the mesh of 'res_4000', which is compared, has 4,000, less than 2.2 times as many" in said
    assert "'res_1000' (1,000 elements; the mesh of 'res_1500', which is compared, has 1,500, less than 2.2 times as many" in said
    assert "'res_loose' (1,200 elements; other solver settings: tolerance)" in said and "same mesh" not in said
    # the line is at 1.3 in element size, which is 2.197 in count
    monkeypatch.setattr("fea.studies.evidence.stored_series", lambda *_: {"res_edge": stored(10_000)})
    assert list(study_commands._earlier_results(None, study, 21_980)[0]) == ["res_edge"]
    assert study_commands._earlier_results(None, study, 21_960)[0] == {}


def test_a_fault_in_the_look_up_is_a_note_and_never_stops_a_run(series, monkeypatch):
    def broken(*_):
        raise OSError("the results folder is not readable")

    monkeypatch.setattr("fea.studies.evidence.stored_series", broken)
    answer, card = solve(series, new_study(series, "Fault"), 5)
    assert any("compared with no other mesh" in n and "the results folder is not readable" in n for n in answer["notes"]), answer["notes"]
    assert card["error_band"]["displacement"] is not None and compared(card) == []
