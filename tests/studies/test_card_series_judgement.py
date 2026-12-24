"""How the card judges a series of meshes: what a series may say, and what it may not.

* a peak stress that the singularity screen marks gets no band from a series, also in a run in time that has no static step;
* the band of a series is for the mesh: in a run in time the time steps are named as left out, and the band is not a pass;
* a series whose changes are far below the estimate of one mesh is no finding that the value "does not settle", and meshes
  that are too alike do not make the band worse than that of one mesh;
* a coarser result that could not be compared is said to exist, not to have been compared;
* the newest result of a mesh size does not hide an older one that was made with the same solver settings.
"""

import dataclasses

import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    StudyType,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.results.store import save_result
from fea.studies.confidence import card_text, headline
from fea.studies.errorband import beside_one_mesh, combine_bands, convergence_band, estimator_bands
from fea.studies.evidence import (
    NO_STATIC_STEP,
    TIME_WARNING,
    card_for_result,
    peak_stress_evidence,
    stored_series,
)
from fea.studies.gates import DEFAULTS
from fea.studies.run import run_study

STEEL = get_material("steel")
MATERIALS = {1: STEEL}
SIZE = (0.2, 0.02, 0.02)


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def bar(**more) -> StudySpec:
    return StudySpec(**{"name": "bar", "type": "static", "geometry_id": "geo_1",
                        "materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                        "supports": [Fixed(faces=faces("x0"))], "loads": [ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -100.0))], **more})


def solve(spec, divisions, **more):
    mesh = box_mesh(SIZE, divisions)
    return mesh, run_study(mesh, spec, MATERIALS, backend="inhouse", **more)


def check(card, name):
    return next(c for c in card.checks if c.name == name)


# ----------------------------------------------------------------------------- 1a: a singular peak in a run in time
def in_time(spec: StudySpec, result):
    """The same numbers as the result of a quasi-static event: its study type, and one step in time instead of a static one."""
    event = spec.model_copy(update={"type": StudyType.QUASI_STATIC})
    steps = [dataclasses.replace(s, kind="time", label="time 1 s") for s in result.steps]
    return event, dataclasses.replace(result, study=event.model_dump(mode="json"), steps=steps, checks=[], confidence=None)


@pytest.fixture(scope="module")
def beams():
    """A beam fixed at one end on two meshes: the peak stress sits at the rim of the support."""
    spec = bar()
    return spec, [solve(spec, divisions, confidence=False) for divisions in ((6, 2, 2), (12, 3, 3))]


def test_a_singular_peak_gets_no_band_from_a_series_in_a_run_without_a_static_step(beams):
    spec, ((_, coarse), (mesh, fine)) = beams
    static = card_for_result(mesh, spec, MATERIALS, fine, earlier={"res_coarse": coarse})
    assert static.error_band["stress"] is None and "rim of a support" in static.error_band_method["stress"]

    event, last = in_time(spec, fine)
    _, first = in_time(spec, coarse)
    card = card_for_result(mesh, event, MATERIALS, last, earlier={"res_coarse": first})
    assert card.error_band["stress"] is None  # was: a pass at "about 5 percent" from the two meshes
    assert card.error_band_method["stress"] == static.error_band_method["stress"]
    peak = check(card, "stress_peak")
    assert peak.status == "warn" and "sits at the rim of a support" in peak.message and "keeps rising as the mesh is refined" in peak.message
    assert peak.message == check(static, "stress_peak").message  # the screen of the last step says what the static twin says
    assert "2-mesh" in card.error_band_method["displacement"]  # the series still judges what is not singular
    alone = card_for_result(mesh, event, MATERIALS, last)  # one mesh: the same refusal
    assert alone.error_band["stress"] is None and "rim of a support" in alone.error_band_method["stress"]


def test_a_time_step_is_screened_and_nothing_else_is_made_of_it(beams):
    spec, (_, (mesh, fine)) = beams
    event, last = in_time(spec, fine)
    found = peak_stress_evidence(mesh, MATERIALS, last.steps[-1], event)
    assert found.available and found.singular_kind == "support" and found.error_at_peak is None and found.relative_error is None
    assert found.no_estimate == NO_STATIC_STEP and [b.quantity for b in found.bands()] == ["stress"]  # no estimator band of a time step
    # a peak that the screen does not mark: as before, the record only says that there is no static step
    free = spec.model_copy(update={"type": StudyType.QUASI_STATIC, "supports": [], "loads": []})
    smooth = dataclasses.replace(last.steps[-1], node_fields={**last.steps[-1].node_fields,
                                                              "stress": 0.0 * last.steps[-1].node_fields["stress"] + [1e6, 0, 0, 0, 0, 0]})
    assert peak_stress_evidence(mesh, MATERIALS, smooth, free).reason == NO_STATIC_STEP
    assert peak_stress_evidence(mesh, MATERIALS, None, event).reason == NO_STATIC_STEP


# ----------------------------------------------------------------------------- 1b: the time steps are not in a series band
def test_the_band_of_a_series_in_time_names_the_time_steps_and_is_not_a_pass(beams):
    spec, ((_, coarse), (mesh, fine)) = beams
    event, last = in_time(spec, fine)
    card = card_for_result(mesh, event, MATERIALS, last, earlier={"res_coarse": in_time(spec, coarse)[1]})
    band = check(card, "error_band.displacement")
    assert card.error_band["displacement"] is not None and band.status == "warn" and TIME_WARNING in band.message
    assert card.other_errors["displacement"] == [{"source": "time steps", "text": "the error of the time steps, which a finer mesh does not show"}]
    assert "displacement within about" in headline(card) and "not counting the error of the time steps" in headline(card)
    # the static twin has no time steps: its band from the same two meshes says nothing of them and may pass
    static = card_for_result(mesh, spec, MATERIALS, fine, earlier={"res_coarse": coarse})
    assert "displacement" not in static.other_errors and "time steps" not in check(static, "error_band.displacement").message


def test_transient_heat_on_two_meshes_does_not_pass_on_the_mesh_alone():
    """5 W into one end, a film at the other, 3 steps of 20 s: the two meshes agree, and the time steps are off by more."""
    spec = StudySpec(name="heated bar", type="thermal", geometry_id="geo_1",
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     thermal=[HeatFlow(faces=faces("x0"), power=5.0), Convection(faces=faces("x1"), coefficient=500.0, ambient_temperature=293.15)],
                     thermal_options=ThermalOptions(transient=True, initial_temperature=293.15),
                     transient=TransientOptions(duration=60.0, initial_increment=20.0))
    _, coarse = solve(spec, (6, 1, 1))
    assert coarse.confidence.error_band["temperature"] is None and "time steps" in coarse.confidence.error_band_method["temperature"]
    _, fine = solve(spec, (12, 2, 2), earlier={"res_coarse": coarse})
    card = fine.confidence
    band = check(card, "error_band.temperature")
    assert card.error_band["temperature"] is not None and "2-mesh" in card.error_band_method["temperature"]
    assert band.status == "warn" and TIME_WARNING in band.message  # was: pass, "within less than 0.001 percent"
    assert [e["source"] for e in card.other_errors["temperature"]] == ["time steps"]
    assert "(warning) Temperature within" in card_text(card) and "Not in this band, time steps: the error of the time steps" in card_text(card)
    # a steady study on the same two meshes has no time steps to name
    steady = spec.model_copy(update={"thermal_options": ThermalOptions(), "transient": None})
    _, first = solve(steady, (6, 1, 1))
    _, second = solve(steady, (12, 2, 2), earlier={"res_coarse": first})
    assert "temperature" not in second.confidence.other_errors and TIME_WARNING not in card_text(second.confidence)


# ----------------------------------------------------------------------------- 1c: what a series may not say
def test_changes_far_below_the_estimate_of_one_mesh_are_no_finding_that_the_value_does_not_settle():
    sizes = [0.144, 0.12, 0.1]
    values = [100.0, 100.014, 100.031]  # it moved by 0.014 percent, then by 0.017 percent
    series = convergence_band("displacement", values, sizes)
    assert series.band is None and series.convergence == "divergent" and "does not settle" in series.summary
    one = estimator_bands(0.0146)[1]  # the displacement band of one mesh: 2 percent
    assert one.band == pytest.approx(0.02)
    judged = beside_one_mesh(series, one, values, sizes)
    assert judged.band is None and judged.convergence == "unknown" and "does not settle" not in judged.summary
    assert "shows no trend (it moved by 0.014 percent, then by 0.017 percent, with each refinement; the estimate from one mesh is about 2 percent)" in judged.how
    both = combine_bands([one, judged])["displacement"]
    assert both.band == pytest.approx(0.02) and "does not settle" not in both.summary + both.detail and "shows no trend" in both.detail
    assert combine_bands([one, series])["displacement"].band is None  # what the card said before
    # the rule is a share of the band of one mesh, and a real finding stays one
    assert DEFAULTS.series_small_change == 0.25
    tight = estimator_bands(0.0004)[1]  # 0.055 percent: the changes are a third of it
    assert beside_one_mesh(series, tight, values, sizes) is series
    corner = [100.0, 127.0, 171.0]  # a peak at a sharp corner: 27, then 35 percent, beside a band of 62 percent
    rising = convergence_band("stress", corner, [0.4, 0.2, 0.1])
    assert rising.convergence == "divergent" and beside_one_mesh(rising, estimator_bands(0.45)[0], corner, [0.4, 0.2, 0.1]) is rising
    assert beside_one_mesh(series, None, values, sizes) is series  # nothing to hold it against


def test_meshes_that_are_too_alike_do_not_make_the_band_worse_than_one_mesh():
    one = estimator_bands(0.073)[0]  # stress within about 10 percent
    values, alike = [10.0, 10.5], [0.0101, 0.01]
    series = convergence_band("stress", values, alike)
    assert series.band == pytest.approx(3 * (0.5 / 10.5) / 0.01, rel=1e-6) and series.warnings  # 1,400 percent: a difference over a ratio near 1
    judged = beside_one_mesh(series, one, values, alike)
    assert judged.band is None and judged.convergence == "unknown" and "too alike" in judged.how and "refinement ratio 1.01, below 1.3" in judged.how
    assert combine_bands([one, judged])["stress"].band == pytest.approx(one.band)
    apart = [0.02, 0.01]  # a real series: it stands, also when it is the wider one
    real = convergence_band("stress", values, apart)
    assert real.band > one.band and beside_one_mesh(real, one, values, apart) is real
    narrow = convergence_band("stress", [10.0, 10.00001], alike)  # too alike, but not worse than one mesh: nothing to take back
    assert narrow.band < one.band and beside_one_mesh(narrow, one, [10.0, 10.00001], alike) is narrow


def like(result, n_elements: int, **summary):
    """The result as an earlier run on a mesh of ``n_elements`` would have stored it, with other headline numbers."""
    return dataclasses.replace(result, summary={**result.summary, **summary}, confidence=None,
                               provenance=result.provenance.model_copy(update={"n_elements": n_elements}))


def test_the_card_keeps_the_band_of_one_mesh_when_the_series_shows_no_trend(beams):
    spec, (_, (mesh, fine)) = beams
    alone = card_for_result(mesh, spec, MATERIALS, fine)
    one = alone.error_band["displacement"]
    assert one is not None and one > 0.005
    u = fine.summary["max_displacement"]
    earlier = {"res_a": like(fine, mesh.n_tets // 4, max_displacement=u * (1 - 0.00031)),
               "res_b": like(fine, mesh.n_tets // 2, max_displacement=u * (1 - 0.00017))}
    card = card_for_result(mesh, spec, MATERIALS, fine, earlier=earlier)
    assert card.error_band["displacement"] == pytest.approx(one)  # was: unknown, "the value does not settle"
    band = check(card, "error_band.displacement")
    assert "does not settle" not in band.message and "the mesh series shows no trend" in band.message
    assert "unknown" not in card.error_band_method["displacement"]
    assert "compared with the same study on 2 coarser meshes" in check(card, "mesh_series").message
    said = check(card, "fidelity").message
    assert "one mesh with an error estimate; the comparison with a result on another mesh gave no band" in said
    # a series that really does not settle still outranks the estimate
    earlier = {"res_a": like(fine, mesh.n_tets // 4, max_displacement=u * 0.80), "res_b": like(fine, mesh.n_tets // 2, max_displacement=u * 0.87)}
    card = card_for_result(mesh, spec, MATERIALS, fine, earlier=earlier)
    assert card.error_band["displacement"] is None and "does not settle" in card.error_band_method["displacement"]


def test_the_card_keeps_the_band_of_one_mesh_when_the_other_mesh_is_practically_the_same(beams):
    spec, (_, (mesh, fine)) = beams
    one = card_for_result(mesh, spec, MATERIALS, fine).error_band["displacement"]
    twin = like(fine, int(mesh.n_tets * 0.97), max_displacement=fine.summary["max_displacement"] * 0.99)  # 1 percent over 1 percent in size
    card = card_for_result(mesh, spec, MATERIALS, fine, earlier={"res_twin": twin})
    assert card.error_band["displacement"] == pytest.approx(one)  # was: several times the band of one mesh
    assert "the meshes are too alike for a band from the series" in check(card, "error_band.displacement").message


# ----------------------------------------------------------------------------- 1d: a coarser result that was not compared
def test_a_prescribed_temperature_is_said_to_be_the_same_on_every_mesh_not_to_have_been_compared():
    spec = StudySpec(name="held bar", type="thermal", geometry_id="geo_1",
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     thermal=[FixedTemperature(faces=faces("x0"), temperature=363.15),
                              Convection(faces=faces("x1", "y1"), coefficient=500.0, ambient_temperature=293.15)])
    _, coarse = solve(spec, (4, 1, 1))
    _, fine = solve(spec, (8, 2, 2), earlier={"res_coarse": coarse})
    card, text = fine.confidence, card_text(fine.confidence)
    note = check(card, "mesh_series")
    assert note.message.startswith("A result of the same study on 1 coarser mesh of the part (")
    assert note.message.endswith("exists. It was not compared: the highest temperature is prescribed by the study, so it is the same on every mesh.")
    assert note.details["compared"] == [] and "was compared" not in text
    assert "not compared with a result on another mesh" in check(card, "fidelity").message
    for one in (card, coarse.confidence):
        assert "no result on another mesh" not in card_text(one)
    assert "one mesh with an error estimate (not compared with a result on another mesh)" in check(coarse.confidence, "fidelity").message


# ----------------------------------------------------------------------------- 1e: which stored results a run can use
def test_a_newer_result_with_other_solver_settings_does_not_hide_an_older_one_that_matches(tmp_path):
    from fea.core.workspace import Workspace

    ws, spec = Workspace(tmp_path), bar()
    loose = spec.model_copy(update={"solver": SolverOptions(tolerance=1e-8)})
    mesh, same = solve(spec, (4, 1, 1), confidence=False)
    _, other = solve(loose, (4, 1, 1), confidence=False)
    older = save_result(ws, same, mesh, result_id="res_same_settings")
    newer = save_result(ws, other, mesh, result_id="res_other_tolerance")  # stored later, on a mesh of the same size
    assert list(stored_series(ws, spec, 10**6)) == [older]  # was: [newer], and the caller left it out for its solver settings
    assert list(stored_series(ws, loose, 10**6)) == [newer]
    # with no result of the same settings the latest one is still returned, so that the caller can say why it was not used
    tight = spec.model_copy(update={"solver": SolverOptions(tolerance=1e-12)})
    assert list(stored_series(ws, tight, 10**6)) == [newer]
    again = save_result(ws, same, mesh, result_id="res_same_again")  # of two that match, the later one
    assert list(stored_series(ws, spec, 10**6)) == [again]
