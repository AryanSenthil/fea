"""The study types with a history or with air around them, from a STEP file to a checked result; runs that stop early; and
what the engine is told before it queues a run.

Same rules as ``test_pipeline_cases.py``: every step is a command with JSON arguments, the long ones as jobs. The closed
forms and the measured differences are stated at each comparison. ``scratch/integ_commands_study/e2e_cases.py`` runs all
study types through the engine service and an MCP client, with times.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
from test_pipeline_cases import TIP, headline, probe, run
from test_study_parts import (
    AREA,
    E_STEEL,
    FIXED,
    LENGTH,
    RHO_STEEL,
    TIP_LOAD,
    ask,
    bar_study,
    job,
    own_copy,
    study_shop,
)

from fea.commands import _studyio as store
from fea.commands import study as commands
from fea.core.errors import InputError, NotSupportedError

YIELD, HARDENING = 250e6, 2.1e9  # Pa; Pa per unit of plastic strain
PLASTIC = {"name": "bilinear steel", "youngs_modulus": E_STEEL, "poisson_ratio": 0.3, "density": RHO_STEEL, "yield_strength": YIELD}
#: Three sliding faces hold the bar without hindering its section from shrinking: the pulled bar is in uniform tension.
SLIDING = [{"kind": "frictionless", "faces": {"by": "name", "names": ["fixed", "bottom", "front"]}}]
PULL = {"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": [1.2 * YIELD * AREA, 0, 0]}  # 20 % above the yield load
SUDDEN = {"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": ["10 kN", 0, 0]}


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def part(ws, folder, fixture, fidelity="quick", **params) -> SimpleNamespace:
    """A fixture written as a STEP file, imported and meshed."""
    from fea.geometry.fixtures import build

    got = ask(ws, "geometry.import", path=str(build(fixture, folder, **params).step_path))
    assert got.may_simulate
    mesh = ask(ws, "mesh.generate", geometry_id=got.geometry_id, fidelity=fidelity)
    assert mesh.usable == "yes"
    return SimpleNamespace(ws=ws, bar=got.geometry_id, mesh=mesh.mesh_id)


def filled(shop, name, kind, pieces, *, transient=None, **options) -> str:
    made = ask(shop.ws, "study.create", name=name, type=kind, geometry_id=shop.bar, **({"transient": transient} if transient else {}))
    changed = ask(shop.ws, "study.update", study_id=made.study_id, add=pieces, **options)
    assert changed.rule_problems == []
    return made.study_id


def plastic_bar(shop, name, material, **nonlinear) -> str:
    return filled(shop, name, "nonlinear_static", {"materials": [{"material": material}], "supports": SLIDING, "loads": [PULL]},
                  nonlinear={"large_deformation": False, "plasticity": True, **nonlinear})


# ------------------------------------------------------------------------------------ nonlinear static
def test_a_bar_pulled_past_yield_against_the_bilinear_law(shop):
    study_id = plastic_bar(shop, "Bar, 20 % past yield", {**PLASTIC, "plastic_curve": [[YIELD, 0.0], [YIELD + HARDENING, 1.0]]})
    assert ask(shop.ws, "study.check", study_id=study_id).can_run == "yes"
    out, _ = run(shop.ws, study_id)
    # uniform tension: stretch = L (s / E + (s - s_y) / H) with s = 1.2 s_y, 2.5238 mm, of which the elastic part is 0.143 mm.
    # Tolerance 1e-4: the uniform state is exact for these elements, so only the Newton tolerance is left. Measured: below 1e-6.
    strain = 0.2 * YIELD / HARDENING
    assert probe(shop.ws, out["result_id"], "displacement", TIP)[0] == pytest.approx(LENGTH * (1.2 * YIELD / E_STEEL + strain), rel=1e-4)
    assert headline(out)["plastic_strain_max"]["value"] == pytest.approx(strain, rel=1e-4)
    assert out["type"] == "nonlinear_static" and out["confidence"]["status"] in ("pass", "warn")


# ----------------------------------------------------------------------------------- electronics cooling
@pytest.mark.ccx
def test_a_heat_sink_in_moving_air_against_calculix_with_the_same_films(shop, tmp_path):
    """The air is not solved: published formulas give a film coefficient per face. Those films, given to CalculiX as plain
    convection on the same mesh, must lead to the same temperatures."""
    own = part(own_copy(shop, tmp_path).ws, tmp_path, "heat_sink", base_length=60.0, base_width=40.0, fin_count=4, fin_height=15.0)
    heat = {"kind": "heat_flow", "faces": {"by": "name", "names": ["base_bottom"]}, "power": "10 W"}
    aluminum = {"materials": [{"material": "aluminum_6061_t6"}]}
    study_id = filled(own, "Heat sink, 10 W, 2 m/s", "electronics_cooling", {**aluminum, "thermal": [heat]},
                      environment={"air_temperature": "25 degC", "velocity": ["2 m/s", 0, 0]})
    out, _ = run(own.ws, study_id)
    step = json.loads((own.ws.result_dir(out["result_id"]) / "result.json").read_text(encoding="utf-8"))["steps"][-1]["meta"]
    assert step["heat_balance"]["heat_out"] == pytest.approx(10.0, rel=1e-6)  # what goes in leaves through the films
    # a laminar flat plate of the sink's length (60 mm, 2 m/s) has 22.4 W/(m^2 K); channels between fins lie above it, not far
    films = {row["face"]: row["film_coefficient"] for row in step["films"]}
    assert all(20.0 < h < 60.0 for h in films.values())
    said = ask(own.ws, "results.summary", result_id=out["result_id"]).summary
    assert said["heat_by_convection"]["value"] + said["heat_by_radiation"]["value"] == pytest.approx(10.0, rel=1e-6)  # nothing else carries heat away
    assert ask(own.ws, "results.info", result_id=out["result_id"]).numbers["heat_by_convection"] == said["heat_by_convection"]

    same = [{"kind": "convection", "faces": {"by": "id", "ids": [face]}, "coefficient": h, "ambient_temperature": "25 degC"} for face, h in films.items()]
    other, _ = run(own.ws, filled(own, "The same films", "thermal", {**aluminum, "thermal": [heat, *same]}, solver={"backend": "ccx"}))
    mine, theirs = (headline(o)["temperature_max"]["value"] - 298.15 for o in (out, other))
    assert mine > 10.0 and mine == pytest.approx(theirs, rel=1e-4)  # rise above the air. Measured on the larger sink: below 1e-6


# ------------------------------------------------------------------------------------- explicit dynamics
def struck_bar(shop, name, **solver) -> tuple[str, float]:
    """The bar held at one end and pulled suddenly at the other; also the time a wave needs there and back, 2 L / c."""
    back = 2 * LENGTH / math.sqrt(E_STEEL / RHO_STEEL)
    return filled(shop, name, "dynamic", {"materials": [{"material": "steel"}], "supports": [FIXED], "loads": [SUDDEN]},
                  transient={"duration": 1.25 * back, "scheme": "explicit", "output_interval": back / 20}, solver={"device": "cpu", **solver}), back


def test_a_sudden_pull_stretches_the_bar_twice_as_far_as_a_slow_one(shop):
    study_id, back = struck_bar(shop, "Sudden pull")
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert seen.can_run == "yes" and seen.solver.device == "cpu"
    out, _ = run(shop.ws, study_id)
    # one-dimensional wave: the end moves at F / (rho c A) until the wave is back at 2 L / c, and has then gone 2 F L / (E A) = 95.2 um,
    # twice the static stretch. Tolerance 4 %: the peak is a corner that the finite section and the quick mesh round off. Measured: -2.1 %.
    twice = 2 * 1e4 * LENGTH / (E_STEEL * AREA)
    peak = ask(shop.ws, "results.probe", result_id=out["result_id"], fields=["displacement"], points=[TIP], step=20).points[0].values["displacement"][0]
    assert peak == pytest.approx(twice, rel=0.04) and headline(out)["displacement_max"]["value"] == pytest.approx(twice, rel=0.04)
    half = ask(shop.ws, "results.probe", result_id=out["result_id"], fields=["displacement"], points=[TIP], step=10).points[0].values["displacement"][0]
    assert half == pytest.approx(twice / 2, rel=0.05)  # halfway there: the end moves at a constant speed
    assert back == pytest.approx(38.67e-6, rel=1e-3)


# --------------------------------------------------------------------------------- runs that stop early
def stopped_run(shop, study_id) -> tuple[dict, str]:
    """A run that must stop before its end: the error of the failed job, and the one result it stored."""
    folder = shop.ws.root / "results"
    before = {p.name for p in folder.iterdir()}
    done, events = job(shop.ws, "study.run", study_id=study_id)
    assert done.state == "failed" and done.result is None  # the study was not solved as asked, so the job did not succeed
    [stored] = {p.name for p in folder.iterdir()} - before
    assert done.error["details"]["result_id"] == stored and f"stored as result '{stored}'" in done.error["message"]
    assert "not the answer to the study as asked" in done.error["message"] and stored in done.error["hint"]
    assert any("stopped early" in e.message for e in events)
    [row] = ask(shop.ws, "study.get", study_id=study_id).results
    assert (row.result_id, row.complete, row.status) == (stored, False, "fail")
    card = ask(shop.ws, "results.confidence", result_id=stored)
    assert card.status == "fail" and [c["status"] for c in card.card["checks"] if c["name"] == "run_completed"] == ["fail"]
    return done.error, stored


def test_a_limit_load_is_an_error_that_keeps_what_was_reached(shop):
    """Without hardening the pulled bar has no equilibrium above its yield load, load factor 1 / 1.2 = 0.8333."""
    error, stored = stopped_run(shop, plastic_bar(shop, "Past the limit load", PLASTIC, initial_increment=0.25, min_increment=1e-3))
    assert error["code"] == "not_converged" and error["message"].startswith("The run stopped at load factor 0.83")
    at = error["details"]["stopped_at"]
    assert at["quantity"] == "load factor" and at["target"] == 1.0 and 1 / 1.2 - 2e-3 < at["value"] <= 1 / 1.2 + 1e-9  # min_increment 1e-3
    assert "limit load" in error["hint"] and "arc_length" in error["hint"]  # the solver's own advice stays
    summary = ask(shop.ws, "results.summary", result_id=stored).summary
    assert summary["von_mises_max"]["value"] == pytest.approx(at["value"] * 1.2 * YIELD, rel=1e-3)  # the last state that was in equilibrium


def test_an_explicit_run_that_loses_its_energy_balance_keeps_what_was_reached(shop):
    study_id, back = struck_bar(shop, "Energy stop", extra={"explicit_energy_balance_limit": 1e-12})  # no run can hold this limit
    error, _ = stopped_run(shop, study_id)
    assert error["code"] == "energy_balance" and error["message"].startswith("The run stopped at time ")
    at = error["details"]["stopped_at"]
    assert at["quantity"] == "time" and 0 < at["value"] < at["target"] == pytest.approx(1.25 * back)


def test_an_error_without_a_partial_result_and_a_partial_that_cannot_be_stored():
    from fea.core.errors import ConvergenceError
    from fea.core.results import Provenance, ResultSet, ResultStep
    from fea.core.study import StudySpec

    spec = StudySpec(name="x", type="static", materials=[])
    kept = []
    bare = ConvergenceError("it did not converge", hint="try again")
    commands._keep_partial(bare, spec, lambda result, complete: kept.append(result) or "res_1")
    bare.partial = ResultSet(study={}, steps=[], provenance=Provenance(backend="test"))  # nothing was reached: nothing to store
    commands._keep_partial(bare, spec, lambda result, complete: kept.append(result) or "res_1")
    assert kept == [] and (bare.message, bare.hint, bare.details) == ("it did not converge", "try again", {})

    def full_disk(result, complete):
        raise OSError("no space left")

    bare.partial = ResultSet(study={}, steps=[ResultStep(index=0, kind="static", value=0.5)], provenance=Provenance(backend="test"),
                             summary={"reached": 0.5, "reached_quantity": "load factor", "target": 1.0})
    commands._keep_partial(bare, spec, full_disk)  # why the run stopped is still what the caller hears
    assert bare.message == "The run stopped at load factor 0.5 of 1: it did not converge" and bare.code == "not_converged"


# ------------------------------------------------------------------------------- before a run is queued
def test_a_run_that_the_records_speak_against_never_becomes_a_job(shop, tmp_path):
    """The real engine service: the refusal comes from ``submit`` itself, and the catalog holds no job afterwards."""
    from fea.engine.scheduler import make_lanes
    from fea.engine.service import EngineService

    own = own_copy(shop, tmp_path)
    no_load = filled(own, "No load yet", "static", {"materials": [{"material": "steel"}], "supports": [FIXED]})
    cold = filled(own, "Bare number", "thermal", {"materials": [{"material": "steel"}], "thermal": [
        {"kind": "fixed_temperature", "faces": {"by": "name", "names": ["fixed"]}, "temperature": 25}, {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "2 W"}]})
    lost = bar_study(own, "A rule that picks nothing")
    ask(own.ws, "study.update", study_id=lost, add={"loads": [{**TIP_LOAD, "faces": {"by": "name", "names": ["flange"]}}]})
    with EngineService(own.ws, lanes=make_lanes(1, 0, pin=False)) as engine:
        for study_id, code, words in ((no_load, "preflight_failed", "no loads"), (cold, "preflight_failed", "was read as 25 K"), (lost, "selection_error", "flange")):
            with pytest.raises(InputError) as refused:
                engine.submit("study.run", {"study_id": study_id, "mesh_id": own.mesh})
            assert refused.value.code == code and words in refused.value.message and refused.value.hint
        assert engine.list_jobs() == []


def test_what_the_lane_question_lets_through(shop, monkeypatch):
    def lane(**args) -> bool:
        return commands._run_needs_gpu(commands.RunArgs(**args))

    assert lane(study_id=bar_study(shop, "Fine"), mesh_id=shop.mesh) is False
    no_load = filled(shop, "No load, the owner's decision", "static", {"materials": [{"material": "steel"}], "supports": [FIXED]})
    with pytest.raises(InputError):
        lane(study_id=no_load, mesh_id=shop.mesh)
    assert lane(study_id=no_load, mesh_id=shop.mesh, override_checks=["loads_present"]) is False
    assert lane(study_id="study_0000000000") is False  # not in a workspace this process knows: the job says so
    sliding = bar_study(shop, "Implicit in-house dynamics", solver={"backend": "inhouse"})
    ask(shop.ws, "study.update", study_id=sliding, type="dynamic", transient={"duration": "1 ms"})
    with pytest.raises(NotSupportedError) as cannot:
        lane(study_id=sliding, mesh_id=shop.mesh)
    assert cannot.value.code == "implicit_scheme_not_supported" and "ccx" in cannot.value.hint

    def broken(ws, args):
        raise RuntimeError("a fault in the checks")

    monkeypatch.setattr(commands, "_refuse_on_records", broken)
    assert lane(study_id=no_load, mesh_id=shop.mesh) is False  # it goes to the queue, and the job makes the checks


# ------------------------------------------------------------------------- jobs that still need something
def test_the_jobs_that_still_need_a_mesh_or_a_geometry(shop, tmp_path):
    """What a delete command has to ask before it deletes. The jobs are written into the catalog and never started."""
    from fea.engine.store import Catalog

    own = own_copy(shop, tmp_path)
    assert store.jobs_on(own.ws, mesh_id=own.mesh) == []  # no catalog yet: no engine service ever ran here
    study_id = bar_study(own, "Queued")
    with Catalog(own.ws) as catalog:
        named, _ = catalog.create_job("study.run", {"study_id": study_id, "mesh_id": own.mesh})
        only, _ = catalog.create_job("study.run", {"study_id": study_id, "mesh_id": None})  # it would take the one mesh of the part
        meshing, _ = catalog.create_job("mesh.generate", {"geometry_id": own.bar})
        catalog.create_job("study.run", {"study_id": "study_0000000000", "mesh_id": None})  # a study that is gone needs nothing
        assert {j["job_id"] for j in store.jobs_on(own.ws, mesh_id=own.mesh)} == {named.id, only.id}
        assert {j["job_id"] for j in store.jobs_on(own.ws, geometry_id=own.bar)} == {named.id, only.id, meshing.id}
        assert store.jobs_on(own.ws, mesh_id="mesh_000000000000") == []
        for wanted in ({"mesh_id": own.mesh}, {"geometry_id": own.bar}):
            with pytest.raises(InputError) as refused:
                store.refuse_while_in_use(own.ws, **wanted)
            assert refused.value.code == "in_use_by_job" and refused.value.message.startswith("nothing was deleted: ") and named.id in refused.value.message
        for command, wanted in (("mesh.delete", {"mesh_id": own.mesh}), ("geometry.delete", {"geometry_id": own.bar, "dependents": "delete"})):
            with pytest.raises(InputError) as refused:
                ask(own.ws, command, **wanted)
            assert refused.value.code == "in_use_by_job"
        for made in (named, only, meshing):
            catalog.request_cancel(made.id)
        checking, _ = catalog.create_job("mesh.quality", {"mesh_id": own.mesh})  # names the mesh and not its geometry
        with pytest.raises(InputError) as refused:
            ask(own.ws, "geometry.delete", geometry_id=own.bar, dependents="delete")
        assert refused.value.code == "in_use_by_job" and checking.id in refused.value.message
        catalog.request_cancel(checking.id)
        catalog.create_job("geometry.delete", {"geometry_id": own.bar})  # a delete that runs as a job does not wait for itself
        catalog.create_job("mesh.delete", {"mesh_id": own.mesh})
        store.refuse_while_in_use(own.ws, mesh_id=own.mesh)  # cancelled in the queue: nothing needs it any more
        store.refuse_while_in_use(own.ws, geometry_id=own.bar)
