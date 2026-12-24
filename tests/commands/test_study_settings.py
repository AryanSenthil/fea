"""What study.create, study.update and study.check do with settings: used, refused, or named, and never dropped without a word."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
from mesh_shop import go
from test_study_parts import FIXED, TIP_LOAD, ask, bar_study, job, own_copy, study_shop

from fea.commands import _studyio as store
from fea.commands.study import assess
from fea.core.errors import InputError
from fea.core.study import (
    BucklingOptions,
    Contact,
    GeneralContact,
    InitialVelocity,
    NonlinearOptions,
    RigidWall,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.engine.registry import command_schemas, get_command
from fea.studies.extras import option_tables

DROP = {"velocity": [0, 0, "-4 m/s"]}
FLOOR = {"point": [0, 0, "-5.01 mm"], "normal": [0, 0, 1]}
EXPLICIT = {"duration": "20 us", "scheme": "explicit"}


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def drop_study(shop, name="Drop", **pieces) -> str:
    made = ask(shop.ws, "study.create", name=name, type="dynamic", geometry_id=shop.bar, material="steel", transient=EXPLICIT)
    if pieces:
        ask(shop.ws, "study.update", study_id=made.study_id, add=pieces)
    return made.study_id


def spec_of(shop, study_id) -> StudySpec:
    return store.open_study(shop.ws, study_id).spec


# --------------------------------------------------------------------------------- start velocities, walls, general contact
def test_event_pieces_are_added_replaced_and_removed_like_loads(shop):
    study_id = drop_study(shop, "Pieces of an event")
    out = ask(shop.ws, "study.update", study_id=study_id, add={"initial_velocity": [DROP], "rigid_walls": [FLOOR, {**FLOOR, "point": [0, 0, "-9 mm"]}], "general_contact": {"friction": 0.1}})
    spec = spec_of(shop, study_id)
    assert spec.initial_velocity[0].velocity == (0.0, 0.0, -4.0) and len(spec.rigid_walls) == 2 and spec.general_contact.friction == 0.1
    said = " ".join(out.changes)
    assert "Start velocity" in said and "4 m/s" in said and "Rigid wall" in said and "General contact" in said
    assert "1 start velocity" in out.holds and "2 rigid walls" in out.holds and "general contact" in out.holds
    out = ask(shop.ws, "study.update", study_id=study_id, replace={"initial_velocity": [{**DROP, "velocity": [0, 0, "-2 m/s"]}], "general_contact": {"friction": 0.3}}, remove=["rigid_walls[0]"])
    spec = spec_of(shop, study_id)
    assert spec.initial_velocity[0].velocity[2] == -2.0 and [w.point[2] for w in spec.rigid_walls] == pytest.approx([-0.009]) and spec.general_contact.friction == 0.3
    part = ask(shop.ws, "study.get", study_id=study_id, part="rigid_walls")
    assert len(part.study["rigid_walls"]) == 1
    ask(shop.ws, "study.update", study_id=study_id, remove=["initial_velocity", "rigid_walls", "general_contact"])
    spec = spec_of(shop, study_id)
    assert spec.initial_velocity == [] and spec.rigid_walls == [] and spec.general_contact is None


def test_a_start_velocity_without_bodies_means_every_body_and_runs(shop):
    """Its default rule was never settled: the check said yes and the run failed with study_not_resolved."""
    study_id = drop_study(shop, "Drop without bodies", initial_velocity=[DROP], rigid_walls=[FLOOR])
    assert ask(shop.ws, "study.check", study_id=study_id).can_run == "yes"
    done, _ = job(shop.ws, "study.run", study_id=study_id)
    assert done.state == "succeeded", done.error
    assert done.result["type"] == "dynamic" and done.result["result_id"]
    kept = ask(shop.ws, "results.info", result_id=done.result["result_id"])
    assert kept.load.startswith("start velocity 4 m/s in -Z for ") and kept.numbers["max_von_mises_over_time"]["stored_times"] > 1  # both were missing


def test_rules_in_event_pieces_are_settled_and_a_wrong_one_is_named(shop):
    bodies = {"by": "name", "names": ["no such body"]}
    study_id = drop_study(shop, "Wrong body")
    out = ask(shop.ws, "study.update", study_id=study_id, add={"initial_velocity": [DROP, {**DROP, "bodies": bodies}], "general_contact": {"bodies": bodies}})
    assert [p.split(":")[0] for p in out.rule_problems] == ["initial_velocity[1]", "general_contact"]
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert {"initial_velocity[1]", "general_contact"} <= {b.where for b in seen.blocked_by}


def test_what_is_not_settled_is_named_by_its_field():
    spec = StudySpec(name="x", type="dynamic", materials=[{"material": "steel"}], transient=TransientOptions(duration=1e-5), initial_velocity=[InitialVelocity(velocity=(0, 0, -1))],
                     general_contact=GeneralContact(), loads=[{**TIP_LOAD, "faces": {"by": "plane", "normal": [1, 0, 0]}}])
    assert store.unsettled_rules(spec) == ["materials[0].bodies", "loads[0].faces", "initial_velocity[0].bodies", "general_contact.bodies"]
    with pytest.raises(InputError, match=r"initial_velocity\[0\]\.bodies") as caught:
        store.require_resolved(store.Resolution(study=spec))
    assert "unknown" not in caught.value.message


def test_the_picture_shows_a_drop_and_says_what_it_does_not_show(shop, can_render):
    study_id = drop_study(shop, "Drop, drawn", initial_velocity=[DROP], rigid_walls=[FLOOR, {**FLOOR, "point": [0, 0, "-2 m"]}], general_contact={}, supports=[FIXED])
    shown = ask(shop.ws, "setup.render", study_id=study_id, views=["iso"])
    first, second = shown.notes[0].split("; ")
    assert first.startswith("Not on the picture, so confirm them in words: Rigid wall: through (0, 0, -2) m") and second.startswith("General contact")
    rows = {line.split(" ", 1)[0]: line for line in shown.conditions}
    assert list(rows) == ["S1", "V1", "W1", "W2", "G1"] and "Start velocity: 4 m/s in -Z" in rows["V1"] and "through (0, 0, -5.01) mm" in rows["W1"]
    assert "not drawn" not in rows["V1"] + rows["W1"] and rows["W2"].endswith("not drawn, too far from the part") and rows["G1"].endswith("not drawn")
    assert "3 conditions drawn on the grey part, each with its tag, and 2 only in the list" in shown.description
    assert not any("Every supported and loaded face" in n or "On faces" in n for n in shown.notes)


# --------------------------------------------------------------------------------- solver.extra
def test_solver_options_are_merged_key_by_key_and_null_takes_one_out(shop):
    study_id = bar_study(shop, "Options one by one", "nonlinear_static", solver={"extra": {"nl_growth_factor": 1.2, "nl_cut_factor": 0.4}})
    out = ask(shop.ws, "study.update", study_id=study_id, solver={"extra": {"nl_growth_factor": 1.5, "nl_output_every": 2}})
    assert spec_of(shop, study_id).solver.extra == {"nl_growth_factor": 1.5, "nl_cut_factor": 0.4, "nl_output_every": 2}  # nl_cut_factor was lost
    assert out.changes == ["Solver option 'nl_growth_factor' changed from 1.2 to 1.5.", "Solver option 'nl_output_every' added: 2."]
    out = ask(shop.ws, "study.update", study_id=study_id, solver={"extra": {"nl_cut_factor": None}, "device": "cpu"})
    assert spec_of(shop, study_id).solver.extra == {"nl_growth_factor": 1.5, "nl_output_every": 2}
    assert "Solver option 'nl_cut_factor' removed; it was 0.4." in out.changes and len(out.changes) == 2
    assert ask(shop.ws, "study.diff", study_id=study_id).changes == out.changes
    with pytest.raises(InputError, match="no option 'nl_cut_factor' to take out") as caught:
        ask(shop.ws, "study.update", study_id=study_id, solver={"extra": {"nl_cut_factor": None}})
    assert "nl_growth_factor" in caught.value.hint
    ask(shop.ws, "study.update", study_id=study_id, remove=["solver"])
    assert spec_of(shop, study_id).solver.extra == {}


def test_an_unknown_option_is_named_at_once_with_the_right_spelling(shop):
    out = ask(shop.ws, "study.update", study_id=bar_study(shop, "Typo"), solver={"extra": {"smal_system_dofs": 0}})
    assert any("'smal_system_dofs' (did you mean 'small_system_dofs'?)" in w for w in out.warnings), out.warnings
    whole = {"name": "Typo, whole", "type": "nonlinear_static", "geometry_id": shop.bar, "materials": [{"material": "steel"}], "solver": {"extra": {"nl_growth_facto": 1.2}}}
    out = ask(shop.ws, "study.create", study=whole)
    assert any(w.startswith("Blocks a run") and "did you mean 'nl_growth_factor'?" in w for w in out.warnings), out.warnings


def test_a_setting_of_another_engine_is_named_at_once_and_in_the_check(shop):
    study_id = bar_study(shop, "Other engine")
    out = ask(shop.ws, "study.update", study_id=study_id, solver={"extra": {"explicit_dt_safety": 0.5}, "precision": "emulated"})
    assert any("explicit_dt_safety" in w and "not used" in w for w in out.warnings) and any("solver.precision" in w and "not used" in w for w in out.warnings)
    seen = ask(shop.ws, "study.check", study_id=study_id, detail="checks")
    named = {f.where: f for f in seen.findings if f.name == "setting_not_used"}
    assert set(named) == {"solver.extra.explicit_dt_safety", "solver.precision"} and seen.can_run == "yes"
    # 'double' is what a solve on the CPU computes in: nothing was left unused, so nothing is said of it
    out = ask(shop.ws, "study.update", study_id=study_id, solver={"precision": "double"})
    assert not any("solver.precision" in w for w in out.warnings), out.warnings
    assert {f.where for f in ask(shop.ws, "study.check", study_id=study_id, detail="checks").findings if f.name == "setting_not_used"} == {"solver.extra.explicit_dt_safety"}


def test_the_gpu_solver_on_the_cpu_fails_the_check_once(shop):
    study_id = bar_study(shop, "cudss on the CPU", solver={"linear_solver": "cudss", "device": "cpu"})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert seen.can_run == "no" and [(b.code, b.where, b.can_override) for b in seen.blocked_by] == [("solver_options", "solver.linear_solver", False)]
    done, _ = job(shop.ws, "study.run", study_id=study_id, override_checks=["solver_options"])
    assert done.state == "failed" and done.error["code"] == "preflight_failed" and "override_checks" not in done.error["hint"]


def test_a_run_of_a_part_that_nothing_holds_is_not_offered_an_override(shop):
    """The error said "override_checks=['supports_present', ...]"; the solver then refused the model all the same."""
    made = ask(shop.ws, "study.create", name="Nothing holds it", type="static", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"loads": [TIP_LOAD]})
    for more in ({}, {"override_checks": ["supports_present", "rigid_body_free"]}):
        done, _ = job(shop.ws, "study.run", study_id=made.study_id, **more)
        assert done.state == "failed" and done.error["code"] == "preflight_failed" and "no supports" in done.error["message"]
        assert "override_checks" not in done.error["hint"] and "fixed support" in done.error["hint"]
        assert [c["can_override"] for c in done.error["details"]["checks"]] == [False, False]


def test_a_piece_given_as_an_argument_of_its_own_is_told_where_it_goes(shop):
    study_id = drop_study(shop, "Astray")
    for piece, value in (("general_contact", {"friction": 0.1}), ("loads", [TIP_LOAD])):
        with pytest.raises(InputError, match=f"'{piece}' is no argument of study.update: give it under 'add'.* or 'replace'"):
            ask(shop.ws, "study.update", study_id=study_id, **{piece: value})
    ask(shop.ws, "study.update", study_id=study_id, add={"general_contact": {"friction": 0.1}})
    assert spec_of(shop, study_id).general_contact.friction == 0.1


def test_an_error_inside_a_study_does_not_name_study_fields_as_arguments(shop):
    static = bar_study(shop, "Static, made dynamic")
    for name, args in (("study.update", {"study_id": static, "type": "dynamic"}),
                       ("study.create", {"study": {"name": "x", "type": "dynamic", "materials": [{"material": "steel"}]}})):
        with pytest.raises(InputError, match="needs 'transient' time options") as caught:
            ask(shop.ws, name, **args)
        assert "arguments of" not in caught.value.hint and "the study" in caught.value.hint and "transient" in caught.value.hint


# --------------------------------------------------------------------------------- the mesh of the study and the mesh of the run
def test_the_stored_mesh_settings_can_be_changed_and_taken_out(shop):
    """They could only be given with the whole study: the warning about them could not be answered."""
    def unused(study_id) -> str:
        return " ".join(f"{f.message} {f.hint}" for f in ask(shop.ws, "study.check", study_id=study_id, detail="checks").findings if f.name == "mesh_settings_not_used")

    study_id = bar_study(shop, "Mesh settings")
    out = ask(shop.ws, "study.update", study_id=study_id, mesh={"size": "2 mm", "elements_per_circle": 24})
    assert spec_of(shop, study_id).mesh.size == pytest.approx(0.002) and spec_of(shop, study_id).mesh.fidelity == "accurate"
    assert any("mesh.elements_per_circle = 24" in w for w in out.warnings) and "remove=['mesh']" in unused(study_id)
    ask(shop.ws, "study.update", study_id=study_id, mesh={"size": None})  # only the settings given change
    assert spec_of(shop, study_id).mesh.size is None and spec_of(shop, study_id).mesh.elements_per_circle == 24
    assert "mesh.size" not in unused(study_id) and "mesh.elements_per_circle" in unused(study_id)
    out = ask(shop.ws, "study.update", study_id=study_id, remove=["mesh"])
    assert spec_of(shop, study_id).mesh == type(spec_of(shop, study_id).mesh)() and unused(study_id) == ""
    assert out.changed and not [w for w in out.warnings if "mesh" in w]


def test_a_mesh_setting_asked_for_at_its_default_can_be_taken_out_too(shop):
    """'accurate' is the default: only the list of what was asked for knows it, and that list follows the study."""
    whole = {"name": "Accurate asked for", "type": "static", "geometry_id": shop.bar, "materials": [{"material": "steel"}], "supports": [FIXED], "loads": [TIP_LOAD],
             "mesh": {"fidelity": "accurate", "size": None}}
    made = ask(shop.ws, "study.create", study=whole)
    assert len([w for w in made.warnings if "mesh.fidelity = 'accurate'" in w]) == 1
    out = ask(shop.ws, "study.update", study_id=made.study_id, remove=["mesh"])
    assert out.changed and out.changes == ["Mesh setting taken out: mesh.fidelity, which has its default value."] and not [w for w in out.warnings if "mesh" in w]
    assert not ask(shop.ws, "study.update", study_id=made.study_id, remove=["mesh"]).changed  # nothing is left to take out
    again = ask(shop.ws, "study.update", study_id=made.study_id, mesh={"fidelity": "accurate"})
    assert again.changed and any("mesh.fidelity = 'accurate'" in w for w in again.warnings)
    first, second = (ask(shop.ws, "study.copy", study_id=made.study_id, revision=r).study_id for r in (1, 2))
    says = [[f.where for f in ask(shop.ws, "study.check", study_id=s).findings if f.name == "mesh_settings_not_used"] for s in (first, second)]
    assert says == [["mesh.fidelity"], []]  # a copy takes what was asked for at that revision


def test_mesh_settings_of_a_study_that_the_run_does_not_use_are_named(shop, tmp_path):
    """The workspace holds one mesh, made with fidelity 'quick'."""
    whole = {"name": "Fine mesh asked for", "type": "static", "geometry_id": shop.bar, "materials": [{"material": "steel"}], "supports": [FIXED], "loads": [TIP_LOAD],
             "mesh": {"fidelity": "accurate", "elements_per_circle": 24}}
    made = ask(shop.ws, "study.create", study=whole)
    text, = [w for w in made.warnings if "mesh" in w]
    assert "mesh.fidelity = 'accurate' (the mesh: 'quick')" in text and "mesh.elements_per_circle = 24" in text and shop.mesh in text and "mesh.generate" in text
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    finding, = [f for f in seen.findings if f.name == "mesh_settings_not_used"]
    assert finding.status == "warn" and finding.where == "mesh.fidelity" and seen.can_run == "yes" and "'accurate' (the mesh: 'quick')" in finding.message
    done, _ = job(shop.ws, "study.run", study_id=made.study_id)
    assert done.state == "succeeded", done.error
    assert any("mesh.elements_per_circle = 24" in t for t in done.result["warning_texts"]), done.result["warning_texts"]
    # 'accurate' is the default, so the study alone cannot tell that it was asked for; it is kept, and a copy keeps it
    only = ask(shop.ws, "study.create", study={**whole, "name": "Accurate asked for", "mesh": {"fidelity": "accurate"}})
    copied = ask(shop.ws, "study.copy", study_id=only.study_id)
    changed = ask(shop.ws, "study.update", study_id=copied.study_id, name="Accurate, renamed")
    assert all(any("mesh.fidelity = 'accurate'" in w for w in o.warnings) for o in (only, changed))
    assert [f.where for f in ask(shop.ws, "study.check", study_id=copied.study_id).findings if f.name == "mesh_settings_not_used"] == ["mesh.fidelity"]
    assert not [w for w in ask(shop.ws, "study.update", study_id=bar_study(shop, "No mesh settings"), name="Still none").warnings if "mesh" in w]
    same = ask(shop.ws, "study.create", study={**whole, "name": "The mesh there is", "mesh": {"fidelity": "quick", "threads": 2}})
    assert not [w for w in same.warnings if "mesh" in w]
    assert not [f for f in ask(shop.ws, "study.check", study_id=same.study_id).findings if f.name == "mesh_settings_not_used"]
    mine = own_copy(shop, tmp_path)
    ask(mine.ws, "mesh.delete", mesh_id=mine.mesh)
    none = ask(mine.ws, "study.create", study=whole)
    assert any("the part has no mesh yet" in w and "mesh.elements_per_circle" in w for w in none.warnings)


# --------------------------------------------------------------------------------- what the import assumed about the part
def test_a_study_says_that_the_part_had_no_unit(shop, tmp_path, can_render):
    """Only the answers about the part said it: the description, the run and the picture of a study took the size as given."""
    source = next(shop.folder.rglob("cantilever_bar*.st*p"))
    text = source.read_text()
    lengths = "|".join(re.findall(r"(#\d+) = \( LENGTH_UNIT\(\)", text))
    text, n = re.subn(rf"(GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\()({lengths}),", r"\1", text)
    assert n
    (tmp_path / "no_unit.step").write_text(text)
    mine = own_copy(shop, tmp_path)
    bare = go(mine.ws, "geometry.import", path=str(tmp_path / "no_unit.step")).geometry_id
    go(mine.ws, "mesh.generate", geometry_id=bare, fidelity="quick")
    said = "The file gives no length unit and was read as mm: check that the part really is 100 x 10 x 10 mm."
    study_id = bar_study(SimpleNamespace(ws=mine.ws, bar=bare), "No unit")
    for detail in ("description", "assumptions"):
        seen = ask(mine.ws, "study.check", study_id=study_id, detail=detail)
        assert json.dumps(seen.model_dump(mode="json")).count(said[:-1]) >= 1, detail
    row, = [a for a in assess(mine.ws, study_id, None).assumptions if a.text == said]
    assert row.source == "engine"  # nobody approved it
    shown = ask(mine.ws, "setup.render", study_id=study_id, views=["iso"], width=480, height=360)
    assert shown.notes[0] == said
    done, _ = job(mine.ws, "study.run", study_id=study_id)
    assert done.state == "succeeded" and done.result["notes"][0] == said
    assert not any("length unit" in n for n in ask(shop.ws, "setup.render", study_id=bar_study(shop, "With a unit"), views=["iso"], width=480, height=360).notes)


# --------------------------------------------------------------------------------- what to do next
def test_rule_problems_come_first_in_next(shop):
    study_id = bar_study(shop, "Wrong rule")
    wrong = {"kind": "pressure", "faces": {"by": "name", "names": ["flange"]}, "magnitude": "1 MPa"}
    out = ask(shop.ws, "study.update", study_id=study_id, add={"loads": [wrong]})
    assert out.rule_problems and out.next.startswith("First correct what rule_problems names") and "geometry.highlight" in out.next and "study.check" in out.next
    out = ask(shop.ws, "study.update", study_id=study_id, remove=["loads[1]"])
    assert not out.rule_problems and out.next.startswith("setup.render")
    whole = {"name": "Wrong from the start", "type": "static", "geometry_id": shop.bar, "materials": [{"material": "steel"}], "loads": [wrong]}
    assert ask(shop.ws, "study.create", study=whole).next.startswith("First correct what rule_problems names")


def test_the_help_of_study_check_says_what_its_exit_code_means():
    text = " ".join(get_command("study.check").description.split())
    assert "exit code 0" in text and "can_run" in text and "not an error" in text


# --------------------------------------------------------------------------------- the descriptions of the settings
@pytest.mark.parametrize("model", [SolverOptions, BucklingOptions, NonlinearOptions, TransientOptions, Contact, InitialVelocity, RigidWall, GeneralContact])
def test_every_setting_says_what_it_does_and_its_default(model):
    schema = model.model_json_schema()
    for name, field in model.model_fields.items():
        text = schema["properties"][name].get("description") or ""
        assert text.endswith(".") and 20 < len(text) < 900, (model.__name__, name, text)
        assert field.is_required() or "Default" in text or name == "kind", (model.__name__, name, text)


def test_the_options_of_every_engine_are_in_the_schema_an_agent_sees():
    given, _ = command_schemas(get_command("study.update"), titles=False)
    extra = given["$defs"]["SolverOptions"]["properties"]["extra"]
    keys = {key for table in option_tables().values() for key in table}
    assert set(extra["properties"]) == keys and extra["additionalProperties"] is True and "null" in extra["description"]
    assert all(row["description"] for row in extra["properties"].values()) and extra["properties"]["explicit_contact_penalty"]["default"] == 0.05
    assert {"initial_velocity", "rigid_walls", "general_contact"} <= set(given["$defs"]["Pieces"]["properties"])
    json.dumps(given, allow_nan=False)


def test_descriptions_change_nothing_in_a_stored_study():
    spec = StudySpec(name="x", type="static", materials=[{"material": "steel"}], solver={"extra": {"anything": 1}})
    data = spec.model_dump(mode="json")
    assert data["solver"]["extra"] == {"anything": 1} and "initial_velocity" not in data and StudySpec.model_validate(data) == spec
