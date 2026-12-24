"""The headline of study.run says no more than the result holds: a stress that yielding holds is not said to keep rising, the
reaction of an explicit run is given as the one instant it is, and the method behind an error band is not cut inside a sentence."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_study_parts import FIXED, TIP_LOAD, ask, bar_study, job, own_copy, study_shop

from fea.commands import study as study_commands


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    own = own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("headline_says"))
    done, _ = job(own.ws, "study.run", study_id=bar_study(own, "Held bar"), mesh_id=own.mesh)
    assert done.state == "succeeded", done.error
    own.static = done.result
    return own


def test_a_peak_stress_that_yielding_holds_is_not_said_to_keep_rising(shop, monkeypatch):
    """The toggle, perfectly plastic at 276 MPa: "Largest von Mises stress 277 MPa ...; it likely sits on a singularity, so it may
    keep rising as the mesh is refined", beside a verdict that said the peak is the yield stress."""
    import fea.results.query as query

    real = query.result_summary

    def at_a_corner(*args, **kwargs):  # the summary of the bar, with its peak marked as one that sits on a singularity
        out = real(*args, **kwargs)
        out["von_mises_max"]["singularity"] = {"likely_singular": True}
        return out

    monkeypatch.setattr(query, "result_summary", at_a_corner)
    peak = next(r["value"] for r in shop.static["headline"] if r["name"] == "von_mises_max")

    def said(summary) -> str:
        rows, _ = study_commands._headline(shop.ws, shop.static["result_id"], None, summary=summary)
        return next(r.text for r in rows if r.name == "von_mises_max")

    rising = "it may keep rising as the mesh is refined"
    assert rising in said({}) and rising in said({"peak_stress_source": "nodes"})  # elastic: as before
    record = {"yielded": True, "plastic_strain": 0.004, "nodes_limited": 12, "limit": {"1": peak * (1 + 4e-16)}, "limit_from": {"1": "yield_stress"},
              "nodal_peak_before": 1.3 * peak, "nodal_peak": peak, "peak_stress_source": "nodes"}
    for summary in ({"peak_stress_source": "nodes", "yield_limit": record},  # cut back to the yield stress
                    {"peak_stress_source": "integration_points", "yield_limit": {**record, "limit": {"1": 1.2 * peak}, "limit_from": {"1": "integration_points"}}}):
        text = said(summary)
        assert rising not in text and "singularity" not in text
        assert "the material has yielded there, which holds this stress" in text and "the plastic strain grows, not the stress" in text
    # a peak far from what yielding allows (in a body that cannot yield, or below the yield stress) is judged as before
    assert rising in said({"peak_stress_source": "nodes", "yield_limit": {**record, "limit": {"2": 3 * peak}}})
    assert rising in said({"peak_stress_source": "nodes", "yield_limit": {**record, "yielded": False}})
    assert study_commands._held_by_yielding({"yield_limit": record}, peak) and not study_commands._held_by_yielding({"yield_limit": record}, 0.9 * peak)
    assert not study_commands._held_by_yielding(None, peak) and not study_commands._held_by_yielding({"yield_limit": "none"}, peak)


def test_a_bar_bent_past_yield_says_that_yielding_holds_its_peak(shop):
    """The real thing: the bar held at one end and bent until its root yields. The peak sits at the edge of the held face."""
    made = ask(shop.ws, "study.create", name="Yielding bar", type="nonlinear_static", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, nonlinear={"plasticity": True, "large_deformation": False},
        add={"supports": [FIXED], "loads": [{**TIP_LOAD, "vector": [0, 0, "-700 N"]}]})
    done, _ = job(shop.ws, "study.run", study_id=made.study_id, mesh_id=shop.mesh)
    assert done.state == "succeeded", done.error
    rows = {r["name"]: r for r in done.result["headline"]}
    assert rows["plastic_strain_max"]["value"] > 0 and rows["von_mises_max"]["value"] == pytest.approx(250e6, rel=0.01)
    text = rows["von_mises_max"]["text"]
    assert "may keep rising" not in text and "singularity" not in text
    assert text.endswith("the material has yielded there, which holds this stress: with more load or a finer mesh the plastic strain grows, not the stress.")


def test_the_reaction_of_an_explicit_run_is_given_as_the_last_stored_time(shop):
    """It read "Total reaction force (-7.7, -9.1, 27.0) N" for a run whose force chatters from step to step: that was the last stored instant."""
    static = next(r["text"] for r in shop.static["headline"] if r["name"] == "reactions")
    assert static.endswith("N in x, y, z.") and "last stored time" not in static  # one state, nothing to add
    made = ask(shop.ws, "study.create", name="Struck bar", type="dynamic", geometry_id=shop.bar, material="steel", transient={"duration": "20 us", "scheme": "explicit"})
    ask(shop.ws, "study.update", study_id=made.study_id, solver={"device": "cpu"}, add={"supports": [FIXED], "loads": [TIP_LOAD]})
    done, _ = job(shop.ws, "study.run", study_id=made.study_id, mesh_id=shop.mesh)
    assert done.state == "succeeded", done.error
    row = next(r["text"] for r in done.result["headline"] if r["name"] == "reactions")
    assert row.startswith("Total reaction force (") and row.endswith("N in x, y, z at the last stored time, t = 2e-05 s: one instant of an explicit run, not a mean over time.")


def test_the_method_of_an_error_band_is_not_cut_inside_a_sentence():
    short = "Two meshes; the change between them."
    assert study_commands._whole_sentences(short, study_commands.METHOD_CHARS) == short
    first = "The band is the change of the value between the two finest of three meshes, which were each at least 1.3 times finer than the one before."
    second = "The order of convergence that they show is 1.4, below the 2 that these elements reach on a smooth solution, so the band was widened by a factor."
    third = "Nothing else was added."
    long = f"{first} {second} {third}"
    assert len(first) < study_commands.METHOD_CHARS < len(f"{first} {second}")
    assert study_commands._whole_sentences(long, study_commands.METHOD_CHARS) == f"{first} ..."  # it ended "...below the 2 that these elem..."
    assert study_commands._whole_sentences(f"{first} {third} {second}", study_commands.METHOD_CHARS) == f"{first} {third} ..."
    abbreviated = f"{first[:-1]}, e.g. on the three meshes of 1.3 times finer elements each that were made for this very run of the study here. {third}"
    assert study_commands._whole_sentences(abbreviated, study_commands.METHOD_CHARS) == abbreviated.removesuffix(f" {third}") + " ..."  # not cut at 'e.g.'
    endless = "a method written as one sentence without an end " * 8
    assert study_commands._whole_sentences(endless, study_commands.METHOD_CHARS) == endless.strip()  # a first sentence is never cut
    card = SimpleNamespace(error_band={"stress": 0.1, "displacement": None}, error_band_method={"stress": long, "displacement": f"unknown: {short}"}, other_errors={})
    rows = {r.quantity: r.text for r in study_commands._band_rows(card)}
    assert rows == {"stress": f"stress: within about 10 % ({first} ...)", "displacement": f"displacement: band unknown ({short})"}
