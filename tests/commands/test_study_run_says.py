"""What study.check and study.run say, and what the stored result says with them: nothing in one that the other leaves out.

A setting that was not used and an amplitude that nothing follows are on the stored card, a mesh whose size was not made is warned of
before and after the run, the check counts the unknowns as the run does, every warning of the card is counted and listed, and a
second refusal of the solver is not hidden behind the first.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from mesh_shop import go
from test_study_parts import FIXED, TIP_LOAD, ask, bar_study, job, own_copy, study_shop

from fea.commands import _studyio as store
from fea.commands import study as study_commands
from fea.core.config import settings
from fea.engine.registry import get_command
from fea.results.store import result_info

WHOLE = {"type": "static", "materials": [{"material": "steel"}], "supports": [FIXED], "loads": [TIP_LOAD]}


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("run_says"))


def run(shop, study_id, **more):
    """Run it on the mesh of the shop unless another is named; the answer of study.run and the stored card."""
    done, _ = job(shop.ws, "study.run", study_id=study_id, **{"mesh_id": shop.mesh, **more})
    assert done.state == "succeeded", done.error
    return done.result, result_info(shop.ws, done.result["result_id"])["confidence"]


# ------------------------------------------------------------------------------- said in the stored result too
def test_mesh_settings_that_the_run_did_not_use_are_on_the_stored_card(shop):
    """The run puts the recipe of the mesh in place of the study's own mesh settings, so only the command can say which were asked for."""
    made = ask(shop.ws, "study.create", study={**WHOLE, "name": "Round faces asked for", "geometry_id": shop.bar, "mesh": {"elements_per_circle": 24}})
    answer, card = run(shop, made.study_id)
    unused, = [c for c in card["checks"] if c["name"] == "settings_not_used"]
    assert unused["status"] == "warn" and any(key.startswith("mesh.elements_per_circle") for key in unused["details"]["settings"]), unused
    assert card["status"] == "warn" and any("elements_per_circle" in a["text"] for a in card["assumptions"])
    # and the answer says it once, in the words of the card
    told = [t for t in answer["warning_texts"] if "elements_per_circle" in t]
    assert len(told) == 1 and "not used" in told[0], answer["warning_texts"]
    assert not [c for c in card["checks"] if c["name"] == "mesh_settings_not_used"]  # the card's own row names every setting: once
    # 'accurate' is the default, so only the study record knows that it was written: the finding of before the run goes onto the card
    made = ask(shop.ws, "study.create", study={**WHOLE, "name": "Accurate asked for", "geometry_id": shop.bar, "mesh": {"fidelity": "accurate"}})
    answer, card = run(shop, made.study_id)
    kept, = [c for c in card["checks"] if c["name"] == "mesh_settings_not_used"]
    assert kept["status"] == "warn" and kept["kind"] == "note" and "mesh.fidelity = 'accurate' (the mesh: 'quick')" in kept["message"] and card["status"] == "warn"
    assert len([t for t in answer["warning_texts"] if "mesh.fidelity = 'accurate'" in t]) == 1


def test_an_amplitude_that_nothing_follows_is_on_the_stored_card(shop):
    study_id = bar_study(shop, "Ramp nobody follows")
    ask(shop.ws, "study.update", study_id=study_id, add={"amplitudes": [{"name": "ramp", "points": [[0, 0], [1, 1]]}]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    before, = [f for f in seen.findings if f.name == "amplitude_unused"]
    answer, card = run(shop, study_id)
    kept, = [c for c in card["checks"] if c["name"] == "amplitude_unused"]
    assert kept["status"] == "warn" and kept["kind"] == "note" and "Amplitude 'ramp' is defined, but no support, load or thermal condition follows it" in kept["message"]
    assert before.message in kept["message"] and card["status"] == "warn"
    assert len([t for t in answer["warning_texts"] if "Amplitude 'ramp'" in t]) == 1  # once: the card's row, not the finding before the run as well
    assert answer["confidence"]["status"] == "warn" and answer["warnings"] == answer["confidence"]["checks"]["warn"] + answer["confidence"]["checks"]["fail"]


def test_the_stored_card_gives_the_unit_and_the_size_of_the_part_as_the_check_does(shop):
    """A file in the wrong unit is seen by its size alone, so the size has to be on the result and not only in the check before the run."""
    study_id = bar_study(shop, "Size of the part")
    _, card = run(shop, study_id)
    rows = [a["text"] for a in card["assumptions"] if a["topic"] == "geometry"]
    size, = [t for t in rows if "on the outside" in t and "compare this size with the real part" in t]
    assert len([t for t in rows if "were read as" in t]) == 1
    assert size in [a.text for a in study_commands.assess(shop.ws, study_id, None).assumptions]


# ------------------------------------------------------------------------------- a mesh whose size was not made
def test_a_mesh_whose_size_was_not_used_is_warned_of_by_the_check_and_the_run(shop, tmp_path):
    """A mesh from before the size correction: Gmsh's own size at the CAD points won over the larger one that was asked for."""
    mine = own_copy(shop, tmp_path)
    made = go(mine.ws, "mesh.generate", geometry_id=mine.bar, fidelity="custom", size="20 mm")
    study_id = bar_study(mine, "Old mesh")
    clean = ask(mine.ws, "study.check", study_id=study_id, mesh_id=made.mesh_id)
    assert not [f for f in clean.findings if f.name == "mesh_size_missed"] and "20 mm elements," in " ".join(clean.description)
    record = mine.ws.root / "meshes" / made.mesh_id / "mesh.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["meta"]["gmsh_options"] = {**(data["meta"].get("gmsh_options") or {}), "Mesh.MeshSizeFromPoints": 1}
    record.write_text(json.dumps(data), encoding="utf-8")
    warned, = [w for w in go(mine.ws, "mesh.info", mesh_id=made.mesh_id).warnings if "was not used" in w]  # what mesh.info says
    seen = ask(mine.ws, "study.check", study_id=study_id, mesh_id=made.mesh_id)
    finding, = [f for f in seen.findings if f.name == "mesh_size_missed"]
    assert finding.status == "warn" and warned in finding.message and made.mesh_id in finding.message and seen.can_run == "yes"
    assert "Read the" in seen.verdict and "20 mm elements asked for and not made" in " ".join(seen.description)
    done, _ = job(mine.ws, "study.run", study_id=study_id, mesh_id=made.mesh_id)
    assert done.state == "succeeded", done.error
    assert any(warned in t for t in done.result["warning_texts"]), done.result["warning_texts"]
    kept = result_info(mine.ws, done.result["result_id"])["summary"]["preflight"]["not_passed"]
    assert [c["name"] for c in kept if "was not used" in c["message"]] == ["mesh_size_missed"]


# ------------------------------------------------------------------------------- where the equations are solved
def test_the_check_counts_the_unknowns_that_the_supports_leave_free_as_the_run_does(shop, monkeypatch):
    """The run solves the system without the held unknowns and picks the solver by its size; the check said 'GPU' from all of them."""
    if settings().gpu_device is None:
        pytest.skip("GPU use is switched off here: every run computes on the CPU")
    study_id = bar_study(shop, "Near the limit")
    found = study_commands.assess(shop.ws, study_id, None)
    nodes, _ = store.mesh_size(found.mesh)
    total, free = 3 * nodes, store.free_unknowns(found.mesh, found.study)
    assert 0 < free < total  # the fixed face holds some

    def device(**extra):
        ask(shop.ws, "study.update", study_id=study_id, solver={"extra": {"small_system_dofs": 0, **extra}})
        row = ask(shop.ws, "study.check", study_id=study_id).solver
        return row.device, row.device_reason

    where, why = device(gpu_solve_min_dofs=total)  # all the unknowns reach the limit, the free ones do not
    assert where == "cpu" and f"{free:,} unknowns left free by the supports (of {total:,})" in why and "below" in why
    answer, _ = run(shop, study_id)
    assert answer["solver"]["device"] == "cpu" and answer["solver"]["unknowns"] == total  # the run: the same
    # the lane is chosen from the records alone, before the count: with the GPU in reach, the GPU lane
    assert get_command("study.run").needs_gpu(get_command("study.run").input_model(study_id=study_id))
    where, why = device(gpu_solve_min_dofs=free)
    assert where == "gpu" and f"{free:,} unknowns left free by the supports" in why
    where, why = device(gpu_solve_min_dofs=100, small_system_dofs=total)  # a small system goes to the CPU whatever the other size says
    assert where == "cpu" and f"{total + 1:,}" in why
    # when the count cannot be made, the answer is 'not known' and never a guess

    def broken(*_):
        raise OSError("the mesh file is not readable")

    monkeypatch.setattr(store, "free_unknowns", broken)
    where, why = device(gpu_solve_min_dofs=total)
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert where is None and "could not be counted here (the mesh file is not readable)" in why and "CPU or the GPU" in why
    assert "on the CPU or GPU" in seen.verdict and seen.can_run == "yes"


def test_a_thermal_study_counts_the_nodes_without_a_fixed_temperature(shop):
    made = ask(shop.ws, "study.create", name="Hot end", type="thermal", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"thermal": [
        {"kind": "fixed_temperature", "faces": {"by": "name", "names": ["fixed"]}, "temperature": "20 degC"},
        {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "5 W"}]})
    found = study_commands.assess(shop.ws, made.study_id, None)
    nodes, _ = store.mesh_size(found.mesh)
    from fea.core.mesh import Mesh

    held = len(Mesh.load(found.mesh.folder / "mesh.h5").face_nodes([1]))
    assert store.free_unknowns(found.mesh, found.study) == nodes - held and held > 0


# ------------------------------------------------------------------------------- every warning of the card
def test_a_drop_counts_and_lists_its_one_mesh_warning_and_shows_the_floor_force(shop, tmp_path):
    """The bar falls 0.01 mm onto a rigid floor at 4 m/s, on one mesh of accurate fidelity. An explicit run has no error estimate, so
    the card warns that nothing says how good the mesh is. The answer showed 0 warnings, no text, and a reaction force of zero."""
    mine = own_copy(shop, tmp_path)
    mesh = go(mine.ws, "mesh.generate", geometry_id=mine.bar, fidelity="accurate", size="5 mm")
    made = ask(mine.ws, "study.create", name="Drop", type="dynamic", geometry_id=mine.bar, material="steel", transient={"duration": "20 us", "scheme": "explicit"})
    ask(mine.ws, "study.update", study_id=made.study_id, solver={"device": "cpu"},
        add={"initial_velocity": [{"velocity": [0, 0, "-4 m/s"]}], "rigid_walls": [{"name": "floor", "point": [0, 0, "-5.01 mm"], "normal": [0, 0, 1]}]})
    answer, card = run(mine, made.study_id, mesh_id=mesh.mesh_id)
    note, = [c for c in card["checks"] if c["name"] == "fidelity"]
    assert note["status"] == "warn" and note["kind"] == "note" and card["status"] == "warn"
    # the counts of the answer are those of the card's own headline
    row, on_card = answer["confidence"], [c for c in card["checks"] if c["kind"] != "error_band"]
    assert row["checks"]["warn"] == sum(c["status"] == "warn" for c in on_card) >= 1
    assert f"with {row['checks']['warn']} warning" in row["headline"] and answer["warnings"] >= row["checks"]["warn"]
    first, = [t for t in answer["warning_texts"] if "one mesh" in t.lower()]
    assert first.startswith("WARN: Only one mesh was run, so the error that the mesh leaves is not known.")
    assert "Only one mesh was run" in answer["verdict"]
    # the force of the floor, from the run's own summary, and no reaction of a support that the study does not have
    stored = result_info(mine.ws, answer["result_id"])["summary"]["wall_force_max"]
    rows = {r["name"]: r for r in answer["headline"]}
    assert "reactions" not in rows and not any("Total reaction force" in r["text"] for r in answer["headline"])
    force = rows["wall_force_max"]
    assert stored["wall"] == "floor" and stored["value"] > 0 and (force["value"], force["unit"]) == (stored["value"], "N")
    # the wall by its name (the row said "Largest floor force", whatever the wall was), and the value as what it is: a mean over a
    # stated window, with the largest single record beside it named as one instant
    assert force["text"].startswith("Largest force on rigid wall 'floor' ") and f" at t = {stored['time']:.4g} s" in force["text"] and "floor force" not in force["text"]
    assert stored["window"] > 0 and f", averaged over {stored['window']:.3g} s" in force["text"]
    assert stored["peak"] == stored["value"] or "; the largest single record is " in force["text"]


def test_the_headline_of_a_drop_has_the_floor_force_and_no_reaction_of_a_support_that_is_not_there(shop):
    answer, _ = run(shop, bar_study(shop, "For its headline"))  # a held part
    assert [r["name"] for r in answer["headline"] if r["name"] in ("reactions", "wall_force_max")] == ["reactions"]  # as before
    wall = {"value": 17882.0, "time": 6.0e-6, "wall": "floor", "text": "Rigid wall 'floor' carried 17,880 N at most, at t = 6e-06 s."}
    rows, _ = study_commands._headline(shop.ws, answer["result_id"], None, summary={"wall_force_max": wall}, supported=False)
    by_name = {r.name: r for r in rows}
    assert "reactions" not in by_name and not any("Total reaction force" in r.text for r in rows)
    force = by_name["wall_force_max"]
    assert force.text == "Largest force on rigid wall 'floor' 17.9 kN at t = 6e-06 s." and (force.value, force.unit) == (17882.0, "N")
    # a wall that is no floor is called by its name, and a mean is called a mean
    press = {"value": 15200.0, "peak": 22700.0, "time": 1.2e-5, "wall": "press", "window": 2.0e-6, "text": "..."}
    rows, _ = study_commands._headline(shop.ws, answer["result_id"], None, summary={"wall_force_max": press}, supported=False)
    said, = [r.text for r in rows if r.name == "wall_force_max"]
    assert said == ("Largest force on rigid wall 'press' 15.2 kN at t = 1.2e-05 s, averaged over 2e-06 s; "
                    "the largest single record is 22.7 kN, one instant of the contact.") and "floor" not in said
    single = {**press, "peak": 15200.0, "window": 0.0}
    rows, _ = study_commands._headline(shop.ws, answer["result_id"], None, summary={"wall_force_max": single}, supported=False)
    assert [r.text for r in rows if r.name == "wall_force_max"] == [
        "Largest force on rigid wall 'press' 15.2 kN at t = 1.2e-05 s: the one record of the wall force there is, so not an average."]
    untouched = {"value": 0.0, "time": None, "wall": "floor", "text": "Nothing touched rigid wall 'floor' during the run."}
    rows, _ = study_commands._headline(shop.ws, answer["result_id"], None, summary={"wall_force_max": untouched}, supported=False)
    assert [r.text for r in rows if r.name == "wall_force_max"] == ["Nothing touched rigid wall 'floor' during the run."]


def test_the_told_text_leads_only_where_one_mesh_is_the_point():
    one = SimpleNamespace(name="fidelity", status="warn", message="Run at accurate fidelity.", details={"convergence_meshes": 1, "error_estimate": False})
    assert study_commands._told(one).startswith("Only one mesh was run") and study_commands._told(one).endswith("Run at accurate fidelity.")
    for other in (SimpleNamespace(name="fidelity", status="warn", message="Gates are missing.", details={"convergence_meshes": 3, "error_estimate": False}),
                  SimpleNamespace(name="fidelity", status="warn", message="Gates are missing.", details={"convergence_meshes": 1, "error_estimate": True}),
                  SimpleNamespace(name="stress_peak", status="warn", message="The peak sits at a corner.", details=None)):
        assert study_commands._told(other) == other.message


# ------------------------------------------------------------------------------- two refusals
def test_a_refused_solver_option_does_not_hide_that_the_solver_cannot_take_the_study(shop):
    """Two causes are two points, one cause is one. CalculiX solves a quasi-static event implicitly, which only the runner says,
    and it refuses 0 threads: two things to correct, both listed at once."""
    made = ask(shop.ws, "study.create", name="Two refusals", type="quasi_static", geometry_id=shop.bar, material="steel", transient={"duration": "0.1 ms", "scheme": "explicit"})
    ask(shop.ws, "study.update", study_id=made.study_id, solver={"backend": "ccx", "threads": 0}, add={"supports": [FIXED], "loads": [TIP_LOAD]})
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    codes = [b.code for b in seen.blocked_by]
    assert seen.can_run == "no" and codes == ["solver_options", "solver_cannot_run"], codes
    cannot = seen.blocked_by[1]
    assert "CalculiX solves a quasi-static event implicitly" in cannot.text and cannot.where == "solver"
    # The in-house solver has no sliding contact. The check of the backend names the contact and carries the solver's sentence: that
    # is one cause, listed once (it was asked for as 'solver_cannot_run' here, which the check of the contact has replaced).
    study_id = bar_study(shop, "A contact, and no threads", solver={"backend": "inhouse", "threads": 0})
    ask(shop.ws, "study.update", study_id=study_id, add={"contacts": [{"kind": "frictional", "faces_a": {"by": "id", "ids": [3]}, "faces_b": {"by": "id", "ids": [4]}, "friction": 0.2}]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    codes = [b.code for b in seen.blocked_by]
    assert seen.can_run == "no" and "solver_options" in codes and "solver_cannot_run" not in codes, codes
    assert seen.solver.status == "no" and [(b.code, b.where) for b in seen.blocked_by if "has no contact" in b.text] == [("backend_support", "contacts[0]")]
    # CalculiX takes no rigid wall. The check of the backend is made from that refusal and names the wall in its own words: once
    made = ask(shop.ws, "study.create", name="CalculiX and a wall", type="dynamic", geometry_id=shop.bar, material="steel", transient={"duration": "0.1 ms", "scheme": "explicit"})
    ask(shop.ws, "study.update", study_id=made.study_id, solver={"backend": "ccx", "threads": 0},
        add={"initial_velocity": [{"velocity": [0, 0, "-1 m/s"]}], "rigid_walls": [{"point": [0, 0, "-5.01 mm"], "normal": [0, 0, 1]}]})
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    assert seen.solver.status == "no" and "rigid wall" in seen.solver.reason
    assert [(b.code, b.where) for b in seen.blocked_by] == [("solver_options", "solver.threads"), ("backend_support", "rigid_walls")]
    # and it has no electronics cooling, which the check of the chosen backend says: once
    cooling = ask(shop.ws, "study.create", name="CalculiX and cooling", type="electronics_cooling", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=cooling.study_id, solver={"backend": "ccx"})
    seen = ask(shop.ws, "study.check", study_id=cooling.study_id)
    assert seen.solver.status == "no" and "solver_cannot_run" not in [b.code for b in seen.blocked_by]
    assert [b.code for b in seen.blocked_by if b.where == "solver.backend"] == ["cooling_backend"]
    # a failing check that carries the solver's own words stands for it: the same sentence is not listed twice
    made = ask(shop.ws, "study.create", name="Implicit, in house", type="dynamic", geometry_id=shop.bar, material="steel", transient={"duration": "0.1 ms"})
    ask(shop.ws, "study.update", study_id=made.study_id, solver={"backend": "inhouse"},
        add={"initial_velocity": [{"velocity": [0, 0, "-1 m/s"]}], "rigid_walls": [{"point": [0, 0, "-5.01 mm"], "normal": [0, 0, 1]}]})
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    words = "the in-house solver for a dynamic study is explicit, and this study asks for the implicit scheme"
    assert seen.solver.status != "yes" and words in seen.solver.reason
    assert [b.code for b in seen.blocked_by if words in b.text] == ["backend_support"]
