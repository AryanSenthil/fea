"""study.check: one answer that leads with whether a study can run and why not, then describes it.

Everything here reads stored records only: no CAD shape, no mesh arrays, no solver. The refusals that need a second
mesh or a failed geometry are in test_pipeline_refusals.py, next to the runs they stop.
"""

from __future__ import annotations

import json

import pytest
from mesh_shop import go
from test_study_parts import AIM_CHARS, FIXED, TIP_LOAD, ask, bar_study, chars, own_copy, study_shop

from fea.commands import _studyio as store
from fea.commands.study import assess
from fea.core.config import settings
from fea.core.errors import FeaError, InputError, NotFoundError
from fea.engine.registry import get_command


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def test_a_finished_study_can_run_and_the_answer_leads_with_that(shop):
    study_id = bar_study(shop, "Tip load", replace={"assumptions": ["The wall the bar is welded to does not give."]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    text = json.dumps(seen.model_dump(mode="json"), ensure_ascii=False)
    assert text.startswith('{"can_run": "yes", "verdict": "YES: the study \'Tip load\' can run on mesh ')
    assert "Confirm the description and the assumptions with the owner" in seen.verdict
    assert (seen.study_id, seen.revision, seen.type, seen.geometry_id, seen.mesh_id) == (study_id, 2, "static", shop.bar, shop.mesh)
    assert seen.blocked_by == [] and seen.ask_owner == [] and all(n.startswith("assumptions:") for n in seen.notes)  # only what was cut
    assert "quick fidelity" in seen.mesh and "usable: yes" in seen.mesh
    # the description is the study in the owner's words, with the faces the rules settled to
    said = " ".join(seen.description)
    assert "Static stress study of 'Tip load'" in said and "100 × 10 × 10 mm" in said and "steel" in said
    assert "Fixed: face 1 'fixed' (100 mm²)" in said and "Force: 100 N in -Z spread over face 2 'load'" in said and f"Mesh used: {shop.mesh}" in said
    # assumptions: the owner's first, then the defaults nobody chose and what the software decided
    assert seen.assumptions[0].source == "owner" and seen.assumptions[0].text == "The wall the bar is welded to does not give."
    assert seen.assumption_counts["owner"] == 1 and seen.assumption_counts["default"] >= 5 and seen.assumption_counts["engine"] >= 5
    # checks: nothing fails, the load resultant is stated
    assert seen.check_counts["fail"] == 0 and seen.check_counts["pass"] >= 3
    assert any(f.name == "load_resultant" and "100 N in -Z" in f.message for f in seen.findings)
    assert any("mesh itself" in line for line in seen.not_checked_yet)
    # the solver, and where it would compute
    assert (seen.solver.backend, seen.solver.status, seen.solver.device) == ("inhouse", "yes", "cpu")
    assert "below the sizes from which the GPU is used" in seen.solver.device_reason
    assert chars(seen) < AIM_CHARS / 2


def test_the_assumptions_are_those_of_the_solver_and_the_mesh_that_will_be_used(shop, tmp_path):
    """They named settings of the in-house linear solver for a study that goes to CalculiX, and mesher defaults for a mesh made otherwise."""
    mine = own_copy(shop, tmp_path)
    mesh = go(mine.ws, "mesh.generate", geometry_id=mine.bar, fidelity="custom", size="5 mm", elements_per_circle=20).mesh_id

    def texts(name, backend) -> list[str]:
        seen = assess(mine.ws, bar_study(mine, name, solver={"backend": backend}), mesh)
        assert seen.solver.backend == backend
        out = [a.text for a in seen.assumptions]
        assert len(out) == len(set(out)), sorted(t for t in out if out.count(t) > 1)
        return out

    inhouse, ccx = texts("In house", "inhouse"), texts("On CalculiX", "ccx")
    assert any("relative residual" in t for t in inhouse) and not any("Linear solves aim for a relative residual" in t for t in ccx)
    for rows in (inhouse, ccx):  # the mesh as it was made, not the default of the study
        assert any("5 mm" in t for t in rows) and any("20" in t and "circle" in t for t in rows), rows


def test_check_changes_nothing(shop):
    study_id = bar_study(shop, "Read only")
    folder = store.find_folder(shop.ws, study_id)
    before = {p.name: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    ask(shop.ws, "study.check", study_id=study_id), ask(shop.ws, "study.check", study_id=study_id, detail="assumptions")
    assert {p.name: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before
    assert get_command("study.check").read_only and not get_command("study.check").long_running


def test_an_unfinished_study_says_no_and_what_to_add(shop):
    made = ask(shop.ws, "study.create", name="Just started", type="static", geometry_id=shop.bar, material="steel")
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    assert seen.can_run == "no" and seen.verdict.startswith("NO: the study 'Just started' cannot run yet. The static study has no supports.")
    assert "blocked_by has 2 more points" in seen.verdict
    assert [b.code for b in seen.blocked_by] == ["supports_present", "loads_present", "rigid_body_free"]
    assert all(b.fix for b in seen.blocked_by)
    # a run without loads works, so the owner may ask for one; a part that nothing holds is refused by every static solver
    assert [b.can_override for b in seen.blocked_by] == [False, True, False]
    assert seen.check_counts["fail"] == 3 and "Supports: none." in seen.description


def test_a_study_without_a_geometry_or_a_material_says_so(shop):
    made = ask(shop.ws, "study.create", name="Nothing yet", type="static")
    assert "a geometry and a material" in made.next
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    codes = {b.code: b for b in seen.blocked_by}
    assert seen.can_run == "no" and seen.mesh_id is None and seen.solver.device is None
    assert codes["study_without_geometry"].where == "geometry_id" and "geometry.list" in codes["study_without_geometry"].fix
    assert not codes["study_without_geometry"].can_override and not codes["material_missing"].can_override


def test_a_rule_that_picks_nothing_blocks_and_names_its_place(shop):
    study_id = bar_study(shop, "Wrong name")
    ask(shop.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "pressure", "faces": {"by": "name", "names": ["flange"]}, "magnitude": "1 MPa"}]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert [b.code for b in seen.blocked_by] == ["selection_error"]  # said once, in the words that name the faces that do exist
    block = seen.blocked_by[0]
    assert seen.can_run == "no" and block.where == "loads[1]" and "flange" in block.text and not block.can_override


def test_a_name_that_disagrees_with_its_own_rule_blocks_under_its_own_code(shop):
    """'load' is the face at the tip; the rule beside it picks the face at the root. Said once, and not as a name that is missing."""
    study_id = bar_study(shop, "Moved name")
    faces = {"by": "name", "names": ["load"], "rule": {"by": "extreme", "direction": [-1, 0, 0]}}
    ask(shop.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "pressure", "faces": faces, "magnitude": "1 MPa"}]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert [b.code for b in seen.blocked_by] == ["face_name_rule"] and seen.blocked_by[0].where == "loads[1]"


def test_a_missing_temperature_result_blocks_a_thermal_stress_study(shop):
    study_id = bar_study(shop, "Hot bar", kind="thermal_stress", temperature_from="res_0123456789")
    seen = ask(shop.ws, "study.check", study_id=study_id)
    block = next(b for b in seen.blocked_by if b.code == "unknown_result")
    assert seen.can_run == "no" and block.where == "temperature_from" and "res_0123456789" in block.text and "results.list" in block.fix


def test_a_missing_temperature_result_of_a_load_blocks_the_study(shop):
    study_id = bar_study(shop, "Hot bar, static")
    ask(shop.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "temperature_result", "result_id": "res_0123456789"}]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    block = next(b for b in seen.blocked_by if b.code == "unknown_result")
    assert seen.can_run == "no" and block.where == "loads[1].result_id" and "res_0123456789" in block.text and "results.list" in block.fix


def test_which_mesh_is_the_owners_choice(shop, tmp_path):
    """No mesh: say so. Two meshes: never pick one silently, because the mesh sets the accuracy."""
    own = own_copy(shop, tmp_path)
    from fea.geometry.fixtures import build

    plate = ask(own.ws, "geometry.import", path=str(build("plate_with_hole", tmp_path).step_path))
    bare = ask(own.ws, "study.create", name="No mesh yet", type="static", geometry_id=plate.geometry_id, material="steel")
    seen = ask(own.ws, "study.check", study_id=bare.study_id)
    assert seen.can_run == "no" and [b.code for b in seen.blocked_by][0] == "no_mesh" and "mesh.generate" in seen.blocked_by[0].fix
    assert seen.solver.device is None and "no mesh is chosen yet" in seen.solver.device_reason and "Mesh: none chosen yet." in seen.description

    study_id = bar_study(own, "Two meshes")
    second = ask(own.ws, "mesh.generate", geometry_id=own.bar, fidelity="custom", size="4 mm")
    seen = ask(own.ws, "study.check", study_id=study_id)
    assert seen.can_run == "no" and [b.code for b in seen.blocked_by] == ["mesh_not_chosen"]
    assert own.mesh in seen.blocked_by[0].fix and second.mesh_id in seen.blocked_by[0].fix and "the owner's" in seen.blocked_by[0].text
    for mesh_id in (own.mesh, second.mesh_id):
        named = ask(own.ws, "study.check", study_id=study_id, mesh_id=mesh_id)
        assert named.can_run == "yes" and named.mesh_id == mesh_id
    plate_mesh = ask(own.ws, "mesh.generate", geometry_id=plate.geometry_id, fidelity="quick")
    other = ask(own.ws, "study.check", study_id=study_id, mesh_id=plate_mesh.mesh_id)
    assert other.can_run == "no" and [b.code for b in other.blocked_by] == ["mesh_of_other_geometry"] and not other.blocked_by[0].can_override


def test_the_solver_row_follows_the_study(shop):
    study_id = bar_study(shop, "On CalculiX", solver={"backend": "ccx"})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert (seen.solver.backend, seen.solver.device) == ("ccx", "cpu") and "CalculiX computes on the CPU" in seen.solver.device_reason
    ask(shop.ws, "study.update", study_id=study_id, solver={"backend": "inhouse", "device": "gpu"})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    has_gpu = settings().gpu_device is not None
    assert seen.solver.backend == "inhouse" and seen.solver.device == ("gpu" if has_gpu else "cpu")
    needs_gpu = get_command("study.run").needs_gpu(get_command("study.run").input_model(study_id=study_id))
    assert needs_gpu is has_gpu  # the job is sent to the GPU lane only when the run will use the GPU
    ask(shop.ws, "study.update", study_id=study_id, solver={"device": "auto"})
    assert not get_command("study.run").needs_gpu(get_command("study.run").input_model(study_id=study_id))  # 6,069 unknowns: the CPU
    assert not get_command("study.run").needs_gpu(get_command("study.run").input_model(study_id="study_0000000000"))  # unknown: the run says so


def test_a_solver_that_cannot_run_the_study_blocks(shop):
    made = ask(shop.ws, "study.create", name="Cooling on CalculiX", type="electronics_cooling", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, solver={"backend": "ccx"})
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    # The check of the chosen backend says it, with the setting to change. The solver's own refusal is the same cause and is
    # not listed beside it any more (it was, as 'solver_cannot_run'): one cause is one point.
    block, = [b for b in seen.blocked_by if b.where in ("solver", "solver.backend")]
    assert seen.can_run == "no" and seen.solver.status != "yes" and block.code == "cooling_backend" and "CalculiX" in block.text and "solver.backend" in block.fix
    # what only the solver knows is listed in its words: CalculiX solves a quasi-static event implicitly
    slow = ask(shop.ws, "study.create", name="Explicit on CalculiX", type="quasi_static", geometry_id=shop.bar, material="steel", transient={"duration": "0.1 ms", "scheme": "explicit"})
    ask(shop.ws, "study.update", study_id=slow.study_id, solver={"backend": "ccx"}, add={"supports": [FIXED], "loads": [TIP_LOAD]})
    seen = ask(shop.ws, "study.check", study_id=slow.study_id)
    block = next(b for b in seen.blocked_by if b.code == "solver_cannot_run")
    assert seen.can_run == "no" and seen.solver.status != "yes" and "ccx" in block.text and block.where == "solver"


def test_long_lists_are_cut_and_read_on_with_detail(shop):
    study_id = bar_study(shop, "Long", replace={"assumptions": [f"Owner statement number {i}, written out at some length to take room." for i in range(40)]})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert chars(seen) < AIM_CHARS and seen.assumption_counts["owner"] == 40 and len(seen.assumptions) < 40
    note = next(n for n in seen.notes if n.startswith("assumptions:"))
    assert "read on with detail='assumptions', offset=" in note
    total, read, offset = sum(seen.assumption_counts.values()), [], 0
    while len(read) < total:
        page = ask(shop.ws, "study.check", study_id=study_id, detail="assumptions", offset=offset)
        assert chars(page) < AIM_CHARS and page.can_run == "yes" and page.description == [] and page.findings == []  # the decision is always there
        assert page.assumptions
        read += page.assumptions
        offset = len(read)
    assert len(read) == total and [a.text for a in read[:40]] == [f"Owner statement number {i}, written out at some length to take room." for i in range(40)]
    checks = ask(shop.ws, "study.check", study_id=study_id, detail="checks")
    assert checks.findings and checks.assumptions == [] and sum(checks.check_counts.values()) >= len(checks.findings)
    words = ask(shop.ws, "study.check", study_id=study_id, detail="description")
    assert words.description and words.findings == []
    with pytest.raises(InputError) as late:
        ask(shop.ws, "study.check", study_id=study_id, detail="assumptions", offset=total)
    assert late.value.code == "bad_offset"


def test_bad_arguments_are_project_errors(shop):
    study_id = bar_study(shop, "Bad calls")
    for args, kind, code in (({"study_id": "study_0000000000"}, NotFoundError, "unknown_study"),
                             ({"study_id": study_id, "mesh_id": "mesh_000000000000"}, NotFoundError, "unknown_mesh"),
                             ({"study_id": study_id, "detail": "everything"}, InputError, "invalid_input"),
                             ({"study_id": study_id, "offset": -1}, InputError, "invalid_input"),
                             ({}, InputError, "invalid_input")):
        with pytest.raises(FeaError) as caught:
            ask(shop.ws, "study.check", **args)
        assert type(caught.value) is kind and caught.value.code == code and caught.value.hint, (args, caught.value)


def test_many_blocking_points_still_fit(shop):
    made = ask(shop.ws, "study.create", name="Many wrong names", type="static", geometry_id=shop.bar, material="steel")
    loads = [{"kind": "pressure", "faces": {"by": "name", "names": [f"face that does not exist, number {i}"]}, "magnitude": "1 MPa"} for i in range(60)]
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [TIP_LOAD, *loads]})
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    assert chars(seen) < AIM_CHARS and seen.can_run == "no" and 0 < len(seen.blocked_by) < 60
    assert any(n.startswith("blocked_by: the first") and "of 60" in n for n in seen.notes), seen.notes
