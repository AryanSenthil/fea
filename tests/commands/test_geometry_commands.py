"""Geometry commands on the fixture parts, good and broken, and on a plate with 486 faces. Tolerances are stated inline.

The parts are imported once for the whole module; tests that change a workspace make their own.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from stored_results import checked

import fea.commands._geometryio as geometryio
import fea.commands.geometry as geometry
from fea.core.errors import FeaError, GeometryError, InputError, NotFoundError, SelectionError
from fea.core.geometry import GateCheck, HealingRecord
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call, get_command

SHORT = ("geometry.list", "geometry.info", "geometry.gate", "geometry.bodies", "geometry.faces", "geometry.face")
JOBS = ("geometry.import", "geometry.accept_healing", "geometry.render", "geometry.highlight")
EVERY = (*SHORT, *JOBS, "geometry.delete")
#: An MCP client gets no text copy of a longer answer, and no picture above this size.
MCP_CHARS, MCP_PICTURE_BYTES = 20_000, 3 * 1024 * 1024
#: Broken fixture -> what it is imported with.
BROKEN = {"open_shell": {}, "two_bodies_unexpected": {"expect_bodies": 1}, "sliver_face": {}, "tiny_edge": {}, "self_intersecting": {},
          "wrong_scale": {}, "zero_thickness_wall": {}, "non_manifold_edge": {}}


def _parts():
    """The part builders of the geometry tests (blocks with gaps, the perforated plate)."""
    path = Path(__file__).parents[1] / "geometry" / "test_importer_parts.py"
    name = "geometry_part_builders"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _go(ws, name, /, **args):
    return checked(call(name, args, LocalContext(ws)))


def _chars(out) -> int:
    """Length of an answer as the MCP server measures it."""
    return len(json.dumps(out.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), allow_nan=False))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """STEP files by name."""
    from fea.geometry.fixtures import build

    folder = tmp_path_factory.mktemp("parts")
    out = {n: str(Path(build(n, folder).step_path).resolve()) for n in ("l_bracket", "two_plate_assembly", "stepped_shaft", "inch_units", *BROKEN)}
    parts = _parts()
    # a block whose top face floats 5 um above the rest: closing the gap moves more than the 1 um that needs no approval
    out["gapped"] = str(parts.write_step(parts.gapped_box(gap=5e-3), folder / "gapped.step", product_name="gapped").resolve())
    return out


@pytest.fixture(scope="module")
def shop(files, tmp_path_factory):
    """A workspace with every part imported; ``ids`` maps the part name to its geometry id."""
    ws = Workspace(tmp_path_factory.mktemp("geometry") / "ws").ensure()
    imported = {n: _go(ws, "geometry.import", path=p, **BROKEN.get(n, {})) for n, p in files.items()}
    return SimpleNamespace(ws=ws, imported=imported, ids={n: o.geometry_id for n, o in imported.items()})


@pytest.fixture
def run(shop):
    """Call a command on a part of the shared workspace, by part name."""

    def go(command, part, /, **args):
        return _go(shop.ws, command, geometry_id=shop.ids[part], **args)

    return go


# ------------------------------------------------------------------------------------------ registry
def test_registered_with_flags_and_valid_schemas():
    jsonschema = pytest.importorskip("jsonschema")
    for name in EVERY:
        spec = get_command(name)
        assert spec.summary.endswith(".") and len(spec.summary) < 120 and spec.description
        assert spec.read_only == (name in SHORT) and spec.long_running == (name in JOBS)
        # the other jobs only add to the workspace; accepting repairs changes the part, so a client must ask first
        assert spec.is_destructive == (name in ("geometry.delete", "geometry.accept_healing")), name
        for model, mode in ((spec.input_model, "validation"), (spec.output_model, "serialization")):
            jsonschema.Draft202012Validator.check_schema(model.model_json_schema(mode=mode))
        for field, prop in spec.input_model.model_json_schema()["properties"].items():
            assert prop.get("description"), f"{name}.{field} has no description"


def test_the_verdict_comes_first_in_every_answer_about_a_whole_part():
    for name in ("geometry.import", "geometry.accept_healing", "geometry.info", "geometry.gate"):
        assert list(get_command(name).output_model.model_fields)[:2] == ["may_simulate", "verdict"], name


def test_healing_can_be_approved_in_one_command_only():
    """No other command has an input that could approve a repair, or widen what needs no approval. The one other approval is
    that of looser limits of the check, which geometry.import has under a name of its own."""
    for name in EVERY:
        schema = get_command(name).input_model.model_json_schema()
        text = json.dumps(schema).lower()
        approvals = set(re.findall(r"\w*approved\w*", " ".join([*schema["properties"], *(f for d in schema.get("$defs", {}).values() for f in d.get("properties", {}))])))
        assert approvals == {"geometry.accept_healing": {"owner_approved"}, "geometry.import": {"owner_approved_limits"}}.get(name, set())
        assert not re.search(r"\bowner_approved\b", text) or name == "geometry.accept_healing"
        assert "beyond_tolerance" not in text and "allowed_deviation" not in text
    for field in ("approved_beyond_tolerance", "owner_approved"):
        with pytest.raises(InputError):
            call("geometry.import", {"path": "C:\\a.step", field: True}, LocalContext(None))


def test_short_commands_load_no_cad_mesh_or_picture_library(shop):
    """In a fresh process: import the module, then run every short command on a stored part."""
    heavy = "{'OCP', 'vtk', 'vtkmodules', 'gmsh', 'h5py', 'pyvista', 'warp', 'cupy', 'PIL'}"
    code = f"""
import sys, time
sys.path[:0] = {sys.path!r}
import fea.commands.geometry
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call
def loaded(): return sorted({{m.split('.')[0] for m in sys.modules}} & {heavy})
assert loaded() == [], loaded()
ctx = LocalContext(Workspace({str(shop.ws.root)!r}))
part = {{"geometry_id": {shop.ids['l_bracket']!r}}}
call("geometry.list", {{}}, ctx)
for name in ("info", "gate", "bodies", "faces"):
    call("geometry." + name, part, ctx)
call("geometry.faces", part | {{"select": {{"by": "cylinder", "radius": "4 mm", "holes_only": True}}}}, ctx)
call("geometry.face", part | {{"face_id": 1}}, ctx)
assert loaded() == [], loaded()
print("light")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "light"


def test_names_repeated_from_the_geometry_package_still_agree():
    """The short commands may not import these modules (they load OpenCascade), so a few names are repeated."""
    from fea.geometry import store
    from fea.geometry.gate import GateOptions
    from fea.geometry.heal import HealOptions
    from fea.viz import faces as viz

    defaults = GateOptions().model_dump()
    assert geometryio.GATE_DEFAULTS == {k: defaults[k] for k in geometryio.GATE_DEFAULTS}
    assert (geometryio.RECORD_NAME, geometryio.IMPORT_LOG_NAME, geometryio.PROPOSED_PREFIX) == (store.RECORD_NAME, store.IMPORT_LOG_NAME, store.PROPOSED_PREFIX)
    assert {"approved_beyond_tolerance", "sew", "sew_tolerance", "unit_scale_to_m", "even_if_gate_passes"} <= set(HealOptions.model_fields)
    assert HealOptions().allowed_deviation == 1e-6 and HealOptions().sew_tolerance == 1e-5  # stated in the field descriptions
    assert set(geometry.VIEW_NAMES) == set(viz.VIEWS) and geometry.MAX_LABELS == viz.MAX_LABELS
    # every limit the import takes reaches the check under its real name
    given = geometry.GateLimits(min_size=1, max_size=2, expected_unit="inch", tolerance_fail_rel=0.1, tiny_edge_rel=0.1, sliver_face_rel=0.1, face_area_mismatch_rel=0.1,
                                check_self_intersection=False, self_intersection_time_limit=3, check_overlap=False, overlap_time_limit=4, unchecked="fail")
    options = given.engine_options()
    assert set(options) == set(geometryio.GATE_DEFAULTS) and GateOptions(**options).expected_unit_scale_to_m == 0.0254


# -------------------------------------------------------------------------------------------- import
def test_import_of_a_good_part(shop):
    out = shop.imported["l_bracket"]
    assert out.may_simulate and out.verdict.startswith("PASSED") and out.failed_checks == []
    assert (out.name, out.length_unit, out.unit_scale_to_m, out.size_text) == ("l_bracket", "mm", 1e-3, "60 x 40 x 50 mm")
    assert out.bbox_max == pytest.approx([0.06, 0.02, 0.05], abs=1e-9) and (out.n_bodies, out.n_faces) == (1, 11)
    assert {s.surface_type: s.count for s in out.surface_types} == {"plane": 8, "cylinder": 3}
    assert out.healing.mode == "report" and out.healing.state == "not_needed" and out.healing.next_step is None  # it passes as it is
    assert not out.reused and out.seconds > 0 and out.changed_limits == {}


def test_a_repeated_import_is_reused_and_can_rename(files, workspace):
    first = _go(workspace, "geometry.import", path=files["l_bracket"])
    # a name alone no longer renames a part that is stored already: that takes rename=true (tests/commands/test_small_refusals.py)
    again = _go(workspace, "geometry.import", path=files["l_bracket"], name="bracket rev B", rename=True)
    assert again.geometry_id == first.geometry_id and again.reused and not first.reused
    assert _go(workspace, "geometry.info", geometry_id=first.geometry_id).name == "bracket rev B"
    assert _go(workspace, "geometry.list").total == 1


@pytest.mark.parametrize("part", BROKEN)
def test_a_broken_part_is_a_normal_answer_that_forbids_simulation(part, shop, run):
    from fea.geometry.fixtures import catalog

    out = shop.imported[part]
    assert out.may_simulate is False and out.verdict.startswith("FAILED: do not mesh or simulate")
    codes = {c.code for c in out.failed_checks}
    assert codes & set(catalog()[part].fault.codes), codes
    assert codes and all(c.status == "fail" and c.message for c in out.failed_checks)
    assert all(code in out.verdict for code in codes) and out.healing.next_step
    report = run("geometry.gate", part)
    assert not report.may_simulate and report.counts["fail"] == len(out.failed_checks) and report.checks[0].status == "fail"
    assert not run("geometry.info", part).may_simulate
    if part == "open_shell":  # its repair would leave no solid at all
        h = out.healing
        assert h.volume_before == pytest.approx(8e-6, rel=1e-6) and h.volume_after is None and "no closed body is left" in geometry._volume_text(h)
    assert any("must not be simulated" in n for n in run("geometry.faces", part).notes)
    assert any("must not be simulated" in n for n in run("geometry.face", part, face_id=1).notes)


def test_an_inch_file_passes_with_a_warning_unless_inches_are_expected(shop, files, workspace):
    out = shop.imported["inch_units"]
    assert out.may_simulate and out.length_unit == "inch" and [c.code for c in out.warnings] == ["unit_not_mm"]
    assert any("inch" in n and "size" in n for n in out.notes) and out.bbox_max[0] == pytest.approx(0.1, abs=1e-6)
    expected = _go(workspace, "geometry.import", path=files["inch_units"], limits={"expected_unit": "inch"}, owner_approved_limits=True)
    assert expected.warnings == [] and "expected_unit_scale_to_m" in expected.changed_limits


def test_changed_limits_are_named_in_every_report(files, workspace):
    """A looser limit lets the 0.1 m bar labelled 0.1 mm through; every later report must say that a limit was changed."""
    out = _go(workspace, "geometry.import", path=files["wrong_scale"], limits={"min_size": "0.01 mm", "tiny_edge_rel": 0.0}, owner_approved_limits=True)
    assert "scale_suspect" not in {c.code for c in out.failed_checks}
    for answer in (out, _go(workspace, "geometry.info", geometry_id=out.geometry_id), _go(workspace, "geometry.gate", geometry_id=out.geometry_id)):
        assert answer.changed_limits["min_size_m"] == "1e-05 (default 0.001; looser)" and set(answer.changed_limits) == {"min_size_m", "tiny_edge_rel"}


#: A value of each limit that lets more through than the default, and one that lets less through (None: there is none).
LOOSER = {"min_size": ("0.5 mm", "2 mm"), "max_size": ("60 m", "10 m"), "expected_unit": ("inch", None), "tolerance_fail_rel": (0.01, 1e-4), "tiny_edge_rel": (1e-6, 1e-4),
          "sliver_face_rel": (0.0, 1e-4), "face_area_mismatch_rel": (0.5, 0.2), "check_self_intersection": (False, None), "self_intersection_time_limit": ("1 s", "5 min"),
          "check_overlap": (False, None), "overlap_time_limit": (59, 61), "unchecked": (None, "fail")}


def test_a_looser_limit_needs_the_owners_approval(files, workspace):
    from fea.geometry.gate import GateOptions

    assert set(LOOSER) == set(geometry.GateLimits.model_fields)
    for field, (loose, _) in LOOSER.items():
        if loose is None:
            continue
        with pytest.raises(InputError) as e:
            _go(workspace, "geometry.import", path=files["l_bracket"], limits={field: loose})
        (name,) = geometry.GateLimits(**{field: loose}).engine_options()
        assert e.value.code == "approval_required" and f"{name} = " in e.value.message and "default" in e.value.message, field
        assert "owner_approved_limits=true" in e.value.hint and "ask the owner" in e.value.hint
    assert _go(workspace, "geometry.list").total == 0  # refused before anything was read
    with pytest.raises(InputError) as mixed:  # one stricter and one looser: only the looser one is asked about
        _go(workspace, "geometry.import", path=files["l_bracket"], limits={"max_size": 10, "tiny_edge_rel": 0})
    assert "tiny_edge_rel" in mixed.value.message and "max_size" not in mixed.value.message
    for bad in (float("nan"), float("inf")):
        with pytest.raises(InputError):
            _go(workspace, "geometry.import", path=files["l_bracket"], limits={"face_area_mismatch_rel": bad}, owner_approved_limits=True)

    # stricter limits, and the defaults written out, need no approval
    strict = {field: value for field, (_, value) in LOOSER.items() if value is not None}
    out = _go(workspace, "geometry.import", path=files["l_bracket"], limits=strict)
    assert out.verdict.startswith("PASSED: ") and len(out.changed_limits) == len(strict) and all("stricter" in v for v in out.changed_limits.values())
    defaults = {k: v for k, v in GateOptions().model_dump().items() if k in ("tolerance_fail_rel", "tiny_edge_rel", "sliver_face_rel", "face_area_mismatch_rel")}
    assert _go(workspace, "geometry.import", path=files["l_bracket"], limits=defaults | {"expected_unit": "mm"}).changed_limits == {}


def test_a_pass_against_looser_limits_says_so_in_every_answer(files, workspace):
    limits = {"expected_unit": "any", "face_area_mismatch_rel": 0.5}
    out = _go(workspace, "geometry.import", path=files["inch_units"], limits=limits, owner_approved_limits=True)
    names = "expected_unit_scale_to_m, face_area_mismatch_rel"
    whole = [out, *(_go(workspace, f"geometry.{c}", geometry_id=out.geometry_id) for c in ("info", "gate"))]
    for answer in whole:
        assert answer.may_simulate and answer.verdict.startswith("PASSED, but only against limits looser than the default") and names in answer.verdict
    for command, args in (("bodies", {}), ("faces", {}), ("face", {"face_id": 1})):
        assert any(names in n for n in _go(workspace, f"geometry.{command}", geometry_id=out.geometry_id, **args).notes), command
    (row,) = _go(workspace, "geometry.list").geometries
    assert row.looser_limits == names.split(", ")


def test_repairs_of_a_part_that_passes_only_when_asked(files, workspace):
    plain = _go(workspace, "geometry.import", path=files["l_bracket"], heal="apply")
    asked = _go(workspace, "geometry.import", path=files["l_bracket"], heal="apply", repair_even_if_passed=True)
    assert (plain.healing.state, asked.healing.state) == ("not_needed", "nothing_to_change") and plain.geometry_id != asked.geometry_id
    assert asked.may_simulate and asked.healing.n_changes == 0
    # no fixture passes and still has a repair to propose, so the advice for that case is asked for directly
    passed = geometryio.open_geometry(workspace, asked.geometry_id)
    assert "optional" in geometryio._next_step(passed, "proposed", False, True)
    assert "would fail: leave them" in geometryio._next_step(passed, "proposed", True, False)
    with pytest.raises(InputError, match="repair_even_if_passed"):
        _go(workspace, "geometry.import", path=files["l_bracket"], heal="never", repair_even_if_passed=True)


@pytest.mark.parametrize(("args", "words"), [
    ({"path": "bracket.step"}, "full path"),
    ({"path": "C:\\a.step", "heal": "never", "sew": True}, "heal"),
    ({"path": "C:\\a.step", "sew_tolerance": "0.02 mm"}, "sew=true"),
    ({"path": "C:\\a.step", "limits": {"min_size": -1}}, "min_size"),
    ({"path": "C:\\a.step", "limits": {"allowed_deviation": 1}}, "allowed_deviation"),
])
def test_wrong_import_arguments(args, words, workspace):
    with pytest.raises(InputError, match=words):
        call("geometry.import", args, LocalContext(workspace))


def test_a_missing_or_unreadable_file_is_an_error(tmp_path, workspace):
    with pytest.raises(NotFoundError) as missing:
        _go(workspace, "geometry.import", path=str(tmp_path / "none.step"))
    assert missing.value.code == "file_not_found" and missing.value.hint
    (tmp_path / "text.step").write_text("this is not a STEP file", encoding="utf-8")
    with pytest.raises(FeaError) as unreadable:
        _go(workspace, "geometry.import", path=str(tmp_path / "text.step"))
    assert unreadable.value.code.startswith("step_") and _go(workspace, "geometry.list").total == 0


def test_import_reports_progress_and_stops_when_cancelled(files, workspace):
    ctx = LocalContext(workspace)
    call("geometry.import", {"path": files["l_bracket"]}, ctx)
    assert ctx.events[-1] == (1.0, "passed the geometry check") and [f for f, _ in ctx.events] == sorted(f for f, _ in ctx.events)

    class Cancelled(Exception):
        pass

    class Stopped(LocalContext):
        def check_cancelled(self):
            raise Cancelled

    with pytest.raises(Cancelled):
        call("geometry.import", {"path": files["stepped_shaft"]}, Stopped(workspace))
    assert _go(workspace, "geometry.list").total == 1


# ----------------------------------------------------------------------------------- accepting repairs
def test_accepting_a_repair_beyond_tolerance(files, workspace):
    """A 5 um gap: proposed, refused without approval in two ways, applied only with every change named and approved."""
    plain = _go(workspace, "geometry.import", path=files["gapped"])
    assert not plain.may_simulate and "sew=true" in plain.healing.next_step
    for heal in ("report", "apply"):  # 'apply' may not make it either: it is beyond the allowed movement
        asked = _go(workspace, "geometry.import", path=files["gapped"], sew=True, heal=heal)
        assert not asked.may_simulate and asked.healing.state == "proposed" and asked.healing.needs_owner_approval
        # 'apply' does not work out whether the healed part would pass; the answer says how to find out
        assert asked.healing.check_would_pass is (True if heal == "report" else None) and "owner" in asked.healing.next_step
        assert ("heal='report'" in asked.healing.next_step) == (heal == "apply")
        assert not any(c.applied for c in asked.healing.changes)
    sew = next(c for c in asked.healing.changes if c.operation == "sew")
    assert sew.largest_move == pytest.approx(5e-6, rel=0.1) and not sew.within_tolerance  # the gap plus the CAD tolerance

    # the block of 100 x 100 x 10 mm grows by the gap it closes
    assert asked.healing.volume_before is None and 1e-4 < asked.healing.volume_after < 1.0001e-4
    names = [c.operation for c in asked.healing.changes]
    before = _go(workspace, "geometry.list").total
    with pytest.raises(InputError) as partly:
        _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=["sew"], owner_approved=True)
    assert partly.value.code == "approval_mismatch" and all(n in partly.value.hint for n in names)
    with pytest.raises(InputError) as refused:
        _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=names, owner_approved=False)
    assert refused.value.code == "approval_required" and "sew (moves up to 5.25 µm" in refused.value.hint
    assert "volume would be 0.0001 m^3" in refused.value.hint
    assert _go(workspace, "geometry.list").total == before

    done = _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=names, owner_approved=True)
    assert done.may_simulate and done.replaces == asked.geometry_id != done.geometry_id and done.n_bodies == 1
    assert done.healing.state == "applied" and {c.operation for c in done.healing.changes if c.applied} == set(names)
    assert "healing_beyond_tolerance" in {c.code for c in done.warnings}  # the approval stays visible for good
    assert done.renumbered_faces and any("pick faces again" in n for n in done.notes)
    assert not _go(workspace, "geometry.info", geometry_id=asked.geometry_id).may_simulate  # the old one is as it was
    with pytest.raises(InputError) as twice:
        _go(workspace, "geometry.accept_healing", geometry_id=done.geometry_id, operations=names, owner_approved=True)
    assert twice.value.code == "no_healing_proposed" and "applied already" in twice.value.hint


def test_accepting_uses_the_stored_copy_when_the_file_has_changed(files, workspace, tmp_path):
    step = tmp_path / "part.step"
    step.write_bytes(Path(files["gapped"]).read_bytes())
    asked = _go(workspace, "geometry.import", path=str(step), sew=True)
    step.write_bytes(Path(files["l_bracket"]).read_bytes())  # another part under the same name
    names = [c.operation for c in asked.healing.changes]
    done = _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=names, owner_approved=True)
    assert done.n_faces == 6 and done.may_simulate
    assert _go(workspace, "geometry.info", geometry_id=done.geometry_id).source_sha256 == _go(workspace, "geometry.info", geometry_id=asked.geometry_id).source_sha256


def test_face_names_are_held_against_rules_at_the_import(files, workspace):
    """A name on another face than its rule picks stops the part before anything is meshed, and says which name."""
    import fea.commands.mesh  # noqa: F401  (registers mesh.generate)

    path = files["gapped"]
    rule = {"by": "extreme", "direction": [0, 0, 1]}
    with pytest.raises(InputError) as by_id:
        _go(workspace, "geometry.import", path=path, face_rules={"top": {"by": "id", "ids": [1]}})
    assert "'top'" in str(by_id.value) and "cannot vouch" in str(by_id.value)

    part = _go(workspace, "geometry.import", path=files["l_bracket"])
    named = _go(workspace, "geometry.info", geometry_id=part.geometry_id).named_faces
    wrong = _go(workspace, "geometry.import", path=files["l_bracket"], face_rules={"no_such_face": rule})
    assert part.may_simulate and not wrong.may_simulate and wrong.geometry_id != part.geometry_id
    (failure,) = wrong.failed_checks
    assert failure.code == "face_name_rule" and "'no_such_face'" in failure.message
    assert "no_such_face" not in named
    with pytest.raises(FeaError) as stopped:
        _go(workspace, "mesh.generate", geometry_id=wrong.geometry_id)
    assert "no_such_face" in stopped.value.message


def test_accepting_a_repair_keeps_the_face_rules(files, workspace):
    rules = {"missing": {"by": "extreme", "direction": [0, 0, 1]}}
    asked = _go(workspace, "geometry.import", path=files["gapped"], sew=True, face_rules=rules)
    names = [c.operation for c in asked.healing.changes]
    done = _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=names, owner_approved=True)
    assert not done.may_simulate and [c.code for c in done.failed_checks] == ["face_name_rule"]


def test_the_settled_volume_of_spline_faces_is_shown(workspace, tmp_path):
    """A shaft written as B-splines: the first estimate is off by 0.8 %, and the volume is what an owner compares with CAD."""
    from fea.geometry.gate import volume_of
    from fea.geometry.importer import read_step

    sys.path.insert(0, str(Path(__file__).parents[1] / "geometry"))
    try:
        import cad_files
        import test_importer_parts as parts
    finally:
        sys.path.pop(0)
    path = parts.write_step(cad_files.nurbs(parts.stepped_shaft()), tmp_path / "shaft.step")
    exact = parts.stepped_shaft_volume() * 1e-9
    out = _go(workspace, "geometry.import", path=str(path))
    info = _go(workspace, "geometry.info", geometry_id=out.geometry_id)
    assert out.may_simulate and out.volume == pytest.approx(exact, rel=1e-4)
    assert info.volume == pytest.approx(exact, rel=1e-4) and info.bodies[0].volume == pytest.approx(exact, rel=1e-4)
    area = _go(workspace, "geometry.faces", geometry_id=out.geometry_id).total_area
    assert area == pytest.approx(sum(f.area for f in _go(workspace, "geometry.faces", geometry_id=out.geometry_id, limit=50).faces), rel=1e-3)
    assert volume_of(read_step(path).shape) * 1e-9 == pytest.approx(exact, rel=1e-6)

    # the mesh is held against the settled figures, and so are the mass and volume of a study
    import fea.commands.mesh  # noqa: F401  (registers mesh.generate)
    from fea.core.study import StudySpec
    from fea.geometry.store import load_geometry
    from fea.studies.describe import StudyFacts

    model = load_geometry(workspace, out.geometry_id)
    assert abs(sum(b.volume for b in model.bodies) / exact - 1.0) > 5e-3  # what is stored for the mesher stays the first estimate
    study = StudySpec.model_validate({"name": "shaft", "type": "static", "geometry_id": model.id, "materials": [{"material": "steel"}]})
    assert sum(b.volume for b in StudyFacts(study, geometry=model)._geo_bodies.values()) == pytest.approx(exact, rel=1e-4)
    mesh = _go(workspace, "mesh.generate", geometry_id=out.geometry_id, size="4 mm")
    assert not [w for w in mesh.warnings if "volume" in str(w)]


def test_nothing_to_accept(run, files, workspace):
    with pytest.raises(InputError) as e:
        run("geometry.accept_healing", "l_bracket", operations=["sew"], owner_approved=True)
    assert e.value.code == "no_healing_proposed" and "needs no repair" in e.value.hint
    never = _go(workspace, "geometry.import", path=files["open_shell"], heal="never")
    assert never.healing.state == "not_asked"
    with pytest.raises(InputError) as e:
        _go(workspace, "geometry.accept_healing", geometry_id=never.geometry_id, operations=["sew"], owner_approved=True)
    assert "heal='never'" in e.value.hint


def test_a_repair_that_differs_from_the_approved_one_is_not_kept(tmp_path):
    def record(operation, move):
        return HealingRecord(operation=operation, message=f"{operation} {move}", where=[1], max_deviation=move, within_tolerance=False)

    def healed(*records):
        folder = tmp_path / "geo_x"
        folder.mkdir(exist_ok=True)
        return SimpleNamespace(folder=folder, model=SimpleNamespace(healing=list(records)))

    approved = [record("proposed:sew", 5e-6)]
    geometry._check_as_approved(healed(record("sew", 5e-6), record("reader_seam", 1e-3)), approved, reused=False)
    assert (tmp_path / "geo_x").is_dir()
    for different in (record("sew", 6e-6), record("fix_shape", 1e-9), record("sew", None)):
        with pytest.raises(GeometryError) as e:
            geometry._check_as_approved(healed(different), approved, reused=False)
        assert e.value.code == "healing_differs" and not (tmp_path / "geo_x").exists()


# ---------------------------------------------------------------------------------------- list and info
def test_list(shop):
    out = _go(shop.ws, "geometry.list")
    assert out.total == len(shop.ids) == len(out.geometries) and out.next_offset is None and out.notes == []
    row = next(g for g in out.geometries if g.geometry_id == shop.ids["open_shell"])
    assert not row.may_simulate and "not_closed" in row.failed_checks and row.source_file == "open_shell.step" and not row.healed
    assert [g.created for g in out.geometries] == sorted((g.created for g in out.geometries), reverse=True)
    page = _go(shop.ws, "geometry.list", limit=3, offset=2)
    assert [g.geometry_id for g in page.geometries] == [g.geometry_id for g in out.geometries[2:5]] and page.next_offset == 5


def test_list_of_an_empty_workspace_and_a_damaged_record(files, workspace):
    assert _go(workspace, "geometry.list").total == 0
    with pytest.raises(NotFoundError) as e:
        _go(workspace, "geometry.info", geometry_id="geo_x")
    assert e.value.code == "unknown_geometry" and "geometry.import" in e.value.hint
    good = _go(workspace, "geometry.import", path=files["l_bracket"]).geometry_id
    broken = workspace.root / "geometry" / "geo_broken"
    broken.mkdir()
    (broken / "geometry.json").write_text("{", encoding="utf-8")
    (workspace.root / "geometry" / "geo_unfinished").mkdir()  # an import that was stopped: no record yet
    out = _go(workspace, "geometry.list")
    assert [g.geometry_id for g in out.geometries] == [good] and "geo_broken" in out.notes[0]
    with pytest.raises(GeometryError) as e:
        _go(workspace, "geometry.gate", geometry_id="geo_broken")
    assert e.value.code == "damaged_geometry"
    assert _go(workspace, "geometry.delete", geometry_id="geo_broken").deleted


@pytest.mark.parametrize("bad", ["../meshes", "..", "", "a/b", "C:\\x", ".hidden"])
def test_an_id_cannot_leave_the_geometry_folder(bad, workspace):
    for name in ("geometry.info", "geometry.delete"):
        with pytest.raises(InputError):
            _go(workspace, name, geometry_id=bad)


def test_unknown_ids_name_the_stored_ones(shop):
    with pytest.raises(NotFoundError) as e:
        _go(shop.ws, "geometry.faces", geometry_id="geo_none")
    assert "stored geometries" in e.value.hint and "geo_" in e.value.hint


def test_info(run, files):
    out = run("geometry.info", "l_bracket")
    holes = [g for g in out.cylinders if g.is_hole]
    assert len(holes) == 1 and holes[0].radius == pytest.approx(0.004, abs=1e-9) and holes[0].diameter_text == "8 mm"
    assert holes[0].count == 2 and out.cylinders[0] is holes[0] and holes[0].axis in ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
    assert out.named_faces["hole_1"].isdigit() and out.source_path == files["l_bracket"] and len(out.source_sha256) == 64
    assert out.bodies[0].name == "bracket" and out.notes == []
    two = run("geometry.info", "two_plate_assembly")
    assert two.n_bodies == 2 and any("expect_bodies" in n for n in two.notes)


def test_bodies(run):
    out = run("geometry.bodies", "two_plate_assembly")
    assert out.total == 2 and [b.id for b in out.bodies] == [1, 2] and out.next_offset is None
    assert out.total_volume == pytest.approx(2 * 0.1 * 0.05 * 0.005, rel=1e-6)  # two plates 100 x 50 x 5 mm
    faces = [i for b in out.bodies for i in _expand(b.faces)]
    assert sorted(faces) == list(range(1, sum(b.n_faces for b in out.bodies) + 1))
    page = run("geometry.bodies", "two_plate_assembly", limit=1)
    assert len(page.bodies) == 1 and page.next_offset == 1
    assert run("geometry.bodies", "two_plate_assembly", offset=1).bodies == out.bodies[1:]
    assert any("wrong" in n for n in run("geometry.bodies", "open_shell").notes)


def _expand(text: str) -> list[int]:
    out: list[int] = []
    for part in filter(None, text.split(", ")):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


# ---------------------------------------------------------------------------------------------- gate
def test_gate_report(run, shop):
    out = run("geometry.gate", "l_bracket")
    assert out.may_simulate and out.counts["fail"] == 0 and len(out.checks) == sum(out.counts.values())
    assert run("geometry.gate", "l_bracket", only_problems=True).checks == []
    broken = run("geometry.gate", "open_shell", only_problems=True)
    assert {c.status for c in broken.checks} == {"fail", "warn"}
    for c in out.checks + broken.checks:
        assert "Options." not in c.message, c.message  # names of Python options mean nothing to a client
    free = next(c for c in broken.checks if c.code == "free_edge")
    assert (free.faces, free.value, free.unit) == ("2-5", 4.0, "1") and any("geometry.highlight" in n for n in broken.notes)
    scale = next(c for c in run("geometry.gate", "wrong_scale").checks if c.code == "scale_suspect")
    assert scale.unit == "m" and scale.value == pytest.approx(math.hypot(1e-4, 1e-5, 1e-5), rel=1e-6) and scale.limit == 1e-3


def test_every_number_of_a_check_has_a_unit(run, shop):
    for part in shop.ids:
        for c in run("geometry.gate", part).checks:
            assert (c.value is None and c.limit is None) or c.unit, f"{c.code} has a number without a unit"


def test_a_number_that_is_not_finite_is_null():
    row = geometryio.check_row(GateCheck(code="tiny_edge", severity="warn", passed=False, message="m", value=math.nan, limit=math.inf, details={"x": math.nan}))
    assert row.value is None and row.limit is None and row.details == {"x": None}


# --------------------------------------------------------------------------------------------- faces
def test_faces(run):
    out = run("geometry.faces", "l_bracket")
    assert out.total == 11 and out.face_ids == "1-11" and [f.id for f in out.faces] == list(range(1, 12)) and out.next_offset is None
    top = next(f for f in out.faces if f.name == "load")
    assert (top.surface_type, top.body, top.normal, top.axis) == ("plane", 1, [0.0, 0.0, 1.0], None)
    assert top.area == pytest.approx(0.005 * 0.04, rel=1e-6) and top.centroid == pytest.approx([0.0025, 0.0, 0.05], abs=1e-9)
    hole = next(f for f in out.faces if f.name == "hole_1")
    assert hole.is_hole and hole.radius == pytest.approx(0.004, abs=1e-9) and hole.normal is None and "mm" in hole.description
    largest = run("geometry.faces", "l_bracket", order="area", limit=2)
    assert len(largest.faces) == 2 and largest.faces[0].area >= largest.faces[1].area == sorted((f.area for f in out.faces), reverse=True)[1]


def test_rules_pick_faces(run):
    def ids(select, **more):
        return _expand(run("geometry.faces", "l_bracket", select=select, **more).face_ids)

    by_name = {f.name: f.id for f in run("geometry.faces", "l_bracket").faces}
    assert ids({"by": "extreme", "direction": [0, 0, 1]}) == [by_name["load"]]
    assert ids({"by": "cylinder", "radius": "4 mm", "holes_only": True}, expect=2) == sorted((by_name["hole_1"], by_name["hole_2"]))
    assert ids({"by": "plane", "normal": [0, 0, 1], "offset": "5 mm"}) == [by_name["base_top"]]
    assert ids({"by": "name", "names": ["fillet"]}) == [by_name["fillet"]] and ids({"by": "id", "ids": [3, 1]}) == [1, 3]
    assert ids(None, surface_type="cylinder") == sorted((by_name["hole_1"], by_name["hole_2"], by_name["fillet"]))
    second = run("geometry.faces", "two_plate_assembly", body=2)
    assert second.total == 6 and {f.body for f in second.faces} == {2}


def test_wrong_choices_of_faces(run):
    with pytest.raises(SelectionError) as nothing:
        run("geometry.faces", "l_bracket", select={"by": "cylinder", "radius": "9 mm"})
    assert nothing.value.hint and "describe_faces" not in nothing.value.hint and "suggest_selectors" not in nothing.value.hint
    with pytest.raises(InputError) as count:
        run("geometry.faces", "l_bracket", select={"by": "cylinder", "holes_only": True}, expect=4)
    assert count.value.code == "unexpected_face_count" and "2 faces" in count.value.message
    with pytest.raises(InputError) as nearest:
        run("geometry.faces", "l_bracket", select={"by": "nearest", "point": [0, 0, 0]})
    assert nearest.value.code == "needs_cad_shape" and "geometry.highlight" in nearest.value.hint
    with pytest.raises(NotFoundError) as body:
        run("geometry.faces", "l_bracket", body=2)
    assert body.value.code == "unknown_body"
    with pytest.raises(FeaError):
        run("geometry.faces", "l_bracket", select={"by": "id", "ids": [99]})


def _tilted(shop, ws, tilt_deg):
    """The L-bracket's record with two flat faces turned to a slanted direction, ``tilt_deg`` apart; stored in ``ws``."""
    m = geometryio.open_geometry(shop.ws, shop.ids["l_bracket"]).model
    a, b = math.radians(45.0), math.radians(45.0 + tilt_deg)
    turned = {2: (math.cos(a), 0.0, math.sin(a)), 5: (math.cos(b), 0.0, math.sin(b))}
    m = m.model_copy(update={"id": "geo_tilted", "faces": [f.model_copy(update={"normal": turned[f.id], "name": None}) if f.id in turned else f for f in m.faces]})
    folder = ws.geometry_dir("geo_tilted")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "geometry.json").write_text(m.model_dump_json(), encoding="utf-8")


def test_a_rule_that_needs_the_cad_shape_is_left_to_a_job(shop, workspace):
    """Two faces 0.2 degrees apart compete along a slanted direction: only the CAD shape can tell which is outermost, and
    loading it would bring OpenCascade into the engine process. Runs in a fresh process to see that it is not loaded."""
    _tilted(shop, workspace, 0.2)
    code = f"""
import sys
sys.path[:0] = {sys.path!r}
import fea.commands.geometry
from fea.core.errors import InputError
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call
ctx = LocalContext(Workspace({str(workspace.root)!r}))
try:
    call("geometry.faces", {{"geometry_id": "geo_tilted", "select": {{"by": "extreme", "direction": [1, 0, 1]}}}}, ctx)
except InputError as e:
    assert e.code == "needs_cad_shape" and "geometry.highlight" in e.hint, (e.code, e.hint)
else:
    raise AssertionError("not refused")
for i in range(1, 12):
    call("geometry.face", {{"geometry_id": "geo_tilted", "face_id": i}}, ctx)
assert not {{"OCP", "gmsh", "vtkmodules"}} & {{m.split(".")[0] for m in sys.modules}}
print("light")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "light", done.stderr
    # a slanted direction with one candidate is settled without the shape
    _tilted(shop, workspace, 5.0)
    assert _go(workspace, "geometry.faces", geometry_id="geo_tilted", select={"by": "extreme", "direction": [1, 0, 1]}).face_ids == "2"


def test_face_in_detail_and_its_rules(run, shop):
    """Every rule offered for a face picks that face and nothing else, on three kinds of part."""
    for part in ("l_bracket", "stepped_shaft", "two_plate_assembly"):
        for i in range(1, shop.imported[part].n_faces + 1):
            out = run("geometry.face", part, face_id=i)
            assert out.id == i and out.rules, f"{part} face {i} has no rule"
            for rule in out.rules:
                assert run("geometry.faces", part, select=rule, expect=1).face_ids == str(i)
    out = run("geometry.face", "l_bracket", face_id=1)
    assert out.name == "base_bottom" and out.body_name == "bracket" and out.rules[0] == {"by": "name", "names": ["base_bottom"]}
    assert out.bbox_max == pytest.approx([0.06, 0.02, 0.0], abs=1e-9) and out.n_edges == 6 and out.checks == []
    assert "free_edge" in run("geometry.face", "open_shell", face_id=2).checks
    with pytest.raises(NotFoundError) as e:
        run("geometry.face", "l_bracket", face_id=12)
    assert e.value.code == "unknown_face" and "1 to 11" in e.value.hint


def test_rule_wording(shop):
    m = geometryio.open_geometry(shop.ws, shop.ids["l_bracket"]).model
    args = geometry.HighlightArgs
    for select, text in (({"by": "extreme", "direction": [0, 0, -1]}, "along -Z"), ({"by": "extreme", "direction": [1, 1, 0]}, "(0.7"),
                         ({"by": "plane", "normal": [1, 0, 0], "offset": "5 mm"}, "facing +X, 5 mm from"),
                         ({"by": "cylinder", "radius": "4 mm", "holes_only": True}, "round holes of radius 4 mm"),
                         ({"by": "nearest", "point": ["10 mm", 0, 0]}, "(10 mm, 0 mm, 0 mm)"), ({"by": "name", "names": ["load"]}, "name ('load')")):
        words = geometryio.rule_text(args(geometry_id="g", select=select).select, m)
        assert text in words or (text == "(0.7" and "(1, 1, 0)" in words), words


# -------------------------------------------------------------------------------------------- delete
def _dependents(ws, a, b) -> dict[str, Path]:
    """The records of a mesh and a study of ``a``, a mesh of ``b``, and a mesh and a study of neither, laid out as they are stored."""
    out = {}
    for folder, name, data in (("meshes", "mesh_a", {"meta": {"geometry_id": a}}), ("studies", "study_a", {"name": "x", "geometry_id": a}),
                               ("meshes", "mesh_b", {"meta": {"geometry_id": b}}), ("meshes", "mesh_c", {"meta": {"geometry_id": "geo_other"}}),
                               ("studies", "study_c", {"name": "y", "geometry_id": None})):
        path = ws.root / folder / name / ("mesh.json" if folder == "meshes" else "study.json")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        out[name] = path
    return out


def test_delete_sees_a_mesh_made_by_the_mesh_command(files, workspace):
    """The layout of a real mesh record, and that its deletion through its geometry leaves nothing of it."""
    import fea.commands.mesh  # noqa: F401 - registers the commands

    a = _go(workspace, "geometry.import", path=files["l_bracket"]).geometry_id
    mesh = _go(workspace, "mesh.generate", geometry_id=a, fidelity="quick", size="20 mm").mesh_id
    with pytest.raises(InputError, match=f"1 mesh depends on geometry '{a}': mesh {mesh}"):
        _go(workspace, "geometry.delete", geometry_id=a)
    assert _go(workspace, "mesh.info", mesh_id=mesh).geometry_id == a
    size = sum(p.stat().st_size for d in (workspace.geometry_dir(a), workspace.mesh_dir(mesh)) for p in d.rglob("*") if p.is_file())
    out = _go(workspace, "geometry.delete", geometry_id=a, dependents="delete")
    assert out.deleted_dependents == [f"mesh {mesh}"] and out.freed_bytes == size
    assert not workspace.mesh_dir(mesh).exists() and _go(workspace, "mesh.list").total == 0


def test_delete_says_what_it_could_not_read(files, workspace):
    a = _go(workspace, "geometry.import", path=files["l_bracket"]).geometry_id
    (workspace.root / "meshes" / "mesh_odd").mkdir(parents=True)
    (workspace.root / "meshes" / "mesh_odd" / "mesh.json").write_text("{", encoding="utf-8")
    out = _go(workspace, "geometry.delete", geometry_id=a)
    assert out.deleted and any("mesh mesh_odd" in n and "not known" in n for n in out.notes)


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to move a folder with an open file")
def test_delete_with_dependents_is_all_or_nothing(files, workspace):
    a = _go(workspace, "geometry.import", path=files["l_bracket"]).geometry_id
    record = _dependents(workspace, a, "geo_b")
    with record["study_a"].open("rb"), pytest.raises(FeaError) as e:
        _go(workspace, "geometry.delete", geometry_id=a, dependents="delete")
    assert e.value.code == "geometry_busy" and "study_a" in e.value.message
    assert all(p.is_file() for p in record.values()) and _go(workspace, "geometry.info", geometry_id=a).may_simulate


def test_delete(files, workspace):
    a = _go(workspace, "geometry.import", path=files["l_bracket"]).geometry_id
    b = _go(workspace, "geometry.import", path=files["stepped_shaft"]).geometry_id
    record = _dependents(workspace, a, b)
    with pytest.raises(InputError) as used:
        _go(workspace, "geometry.delete", geometry_id=a)
    assert used.value.code == "geometry_in_use" and "1 mesh and 1 study depend on" in used.value.message
    assert used.value.details["dependents"] == ["mesh mesh_a", "study study_a"] and all(n in used.value.message for n in ("mesh mesh_a", "study study_a"))
    assert "mesh_b" not in used.value.message and all(f"dependents='{way}'" in used.value.hint for way in ("delete", "keep"))
    assert workspace.geometry_dir(a).is_dir() and all(p.is_file() for p in record.values())
    out = _go(workspace, "geometry.delete", geometry_id=a, dependents="keep")
    assert out.deleted and out.freed_bytes > 1000 and out.orphaned == ["mesh mesh_a", "study study_a"] and out.deleted_dependents == []
    assert all(p.is_file() for p in record.values())
    out = _go(workspace, "geometry.delete", geometry_id=b, dependents="delete")
    assert out.deleted_dependents == ["mesh mesh_b"] and out.orphaned == [] and not record["mesh_b"].parent.exists() and record["mesh_a"].is_file()
    assert not [p for p in (workspace.root / "meshes").iterdir() if p.name.startswith(".")]
    assert _go(workspace, "geometry.list").total == 0 and list((workspace.root / "geometry").iterdir()) == []
    assert Path(files["l_bracket"]).is_file()  # the STEP file it came from is not touched
    with pytest.raises(NotFoundError):
        _go(workspace, "geometry.delete", geometry_id=a)


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to move a folder with an open file")
def test_delete_of_a_geometry_in_use(files, workspace):
    a = _go(workspace, "geometry.import", path=files["l_bracket"]).geometry_id
    with (workspace.geometry_dir(a) / "model.brep").open("rb"), pytest.raises(FeaError) as e:
        _go(workspace, "geometry.delete", geometry_id=a)
    assert e.value.code == "geometry_busy" and _go(workspace, "geometry.info", geometry_id=a).may_simulate


def test_the_engine_process_never_loads_the_cad_library(shop, workspace):
    """The real engine service with every command module, in a fresh process: every short geometry command, with every kind of
    rule, and mesh.plan with rules that need the CAD shape."""
    shutil.copytree(shop.ws.geometry_dir(shop.ids["l_bracket"]), workspace.geometry_dir(shop.ids["l_bracket"]))
    _tilted(shop, workspace, 0.2)
    code = f"""
import sys
sys.path[:0] = {sys.path!r}
from fea.core.errors import SelectionError
from fea.engine.service import HEAVY_PACKAGES, EngineService
def loaded(): return sorted({{m.split(".")[0] for m in sys.modules}} & {{*HEAVY_PACKAGES, "OCP", "gmsh", "vtkmodules"}})
good, tilted = {{"geometry_id": {shop.ids["l_bracket"]!r}}}, {{"geometry_id": "geo_tilted"}}
slanted, nearest = {{"by": "extreme", "direction": [1, 0, 1]}}, {{"by": "nearest", "point": [0, 0, 0]}}
with EngineService({str(workspace.root)!r}) as engine:
    engine.call("geometry.list", {{}})
    for name in ("info", "gate", "bodies", "faces"):
        engine.call("geometry." + name, good)
    for i in range(1, 12):
        engine.call("geometry.face", good | {{"face_id": i}})
        engine.call("geometry.face", tilted | {{"face_id": i}})
    for rule in ({{"by": "id", "ids": [1, 2]}}, {{"by": "name", "names": ["load"]}}, {{"by": "plane", "normal": [0, 0, 1]}}, {{"by": "extreme", "direction": [0, 0, 1]}},
                 {{"by": "cylinder", "holes_only": True}}, {{"by": "box", "min": [-1, -1, -1], "max": [1, 1, 1]}}):
        assert engine.call("geometry.faces", good | {{"select": rule}}).face_ids, rule
    for part, rule in ((tilted, slanted), (good, nearest)):
        try:
            engine.call("geometry.faces", part | {{"select": rule}})
        except SelectionError as e:
            assert e.code == "needs_cad_shape" and "geometry.highlight" in e.hint, (e.code, e.hint)
        else:
            raise AssertionError("not refused")
    plan = engine.call("mesh.plan", good | {{"refinements": [{{"faces": nearest, "size": "1 mm"}}]}})
    assert any("needs the CAD shape" in n for n in [*plan.notes, *map(str, plan.choices)]), plan
    assert loaded() == [], loaded()
    engine.call("geometry.delete", good)
assert loaded() == [], loaded()
print("light")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=170)
    assert done.returncode == 0 and done.stdout.strip() == "light", done.stderr


# ------------------------------------------------------------------------------------------ pictures
def _is_picture(image, size) -> Path:
    from PIL import Image

    path = Path(image.path)
    with Image.open(path) as picture:
        assert picture.size == size == (image.width, image.height)
        assert len(picture.convert("RGB").resize((64, 48)).getcolors(64 * 48)) > 5  # not blank
    assert path.stat().st_size < MCP_PICTURE_BYTES and path.parent.name == "renders"
    return path


@pytest.mark.usefixtures("can_render")
def test_render(run, shop):
    out = run("geometry.render", "l_bracket")
    path = _is_picture(out.image, (1600, 1200))
    assert out.numbered == "1-11" and out.not_visible == "" and len(out.views) == 4 and out.notes == [] and "face ids" in out.description
    assert path.parent.parent.name == shop.ids["l_bracket"]
    assert run("geometry.render", "l_bracket").image.path == out.image.path  # the same picture replaces its file
    one = run("geometry.render", "l_bracket", view="top", width=640, height=480)
    _is_picture(one.image, (640, 480))
    assert [v.view for v in one.views] == ["top"] and "1" in _names(one.not_visible)  # the bottom is hidden from above
    second = run("geometry.render", "two_plate_assembly", bodies=[2], view="iso")
    assert set(_expand(second.numbered)) <= set(_expand(run("geometry.bodies", "two_plate_assembly").bodies[1].faces))
    with pytest.raises(NotFoundError):
        run("geometry.render", "two_plate_assembly", bodies=[3])


def _names(ranges: str) -> list[str]:
    return [str(i) for i in _expand(ranges)]


@pytest.mark.usefixtures("can_render")
def test_render_of_a_part_that_failed_says_so(run):
    out = run("geometry.render", "open_shell", view="iso")
    _is_picture(out.image, (1280, 960))
    assert not out.may_simulate and "failed the geometry check" in out.notes[0] and "failed" in out.image.caption


@pytest.mark.usefixtures("can_render")
def test_highlight(run):
    load = run("geometry.highlight", "l_bracket", select={"by": "extreme", "direction": [0, 0, 1]})
    _is_picture(load.image, (1280, 960))
    assert (load.n_faces, load.face_ids, load.numbered) == (1, "8", "8") and load.faces[0].name == "load" and load.not_visible == ""
    assert load.total_area == pytest.approx(2e-4, rel=1e-6) and "along +Z" in load.question and load.question.endswith("?")
    holes = run("geometry.highlight", "l_bracket", select={"by": "cylinder", "radius": "4 mm", "holes_only": True}, expect=2, caption="Bolted here?", view="top")
    assert holes.n_faces == 2 and holes.image.caption == "Bolted here?" and holes.views[0].view == "top"
    near = run("geometry.highlight", "l_bracket", select={"by": "nearest", "point": ["2.5 mm", 0, "51 mm"]})
    assert near.face_ids == "8"
    with pytest.raises(SelectionError) as e:
        run("geometry.highlight", "l_bracket", select={"by": "cylinder", "holes_only": True}, expect=3)
    assert e.value.code == "unexpected_face_count"


@pytest.mark.usefixtures("can_render")
def test_highlight_of_a_failed_check(run):
    out = run("geometry.highlight", "open_shell", check="free_edge")
    _is_picture(out.image, (1280, 960))
    assert out.face_ids == "2-5" and "free_edge" in out.question and not out.may_simulate


def test_wrong_arguments_of_highlight(run):
    for args in ({}, {"select": {"by": "id", "ids": [1]}, "check": "free_edge"}):
        with pytest.raises(InputError, match="either 'select' or 'check'"):
            run("geometry.highlight", "open_shell", **args)
    with pytest.raises(NotFoundError) as unknown:
        run("geometry.highlight", "open_shell", check="no_such_check")
    assert "free_edge" in unknown.value.hint
    with pytest.raises(InputError) as none:
        run("geometry.highlight", "l_bracket", check="free_edge")
    assert none.value.code == "check_names_no_faces"
    with pytest.raises(ValidationError):
        geometry.HighlightArgs(geometry_id="g", select={"by": "colour"})


@pytest.mark.usefixtures("can_render")
def test_which_faces_get_a_number(shop, run):
    """All of them, or the largest ones up to the caller's limit, and then the answer says how many are left out."""
    m = geometryio.open_geometry(shop.ws, shop.ids["l_bracket"]).model
    ids = [f.id for f in m.faces]
    largest = sorted(ids, key=lambda i: -m.face(i).area)
    assert _expand(run("geometry.render", "l_bracket").numbered) == ids
    few = {view: run("geometry.render", "l_bracket", max_labels=4, view=view) for view in ("sheet", "iso")}
    sheet, iso = (_expand(few[view].numbered) for view in ("sheet", "iso"))
    assert len(sheet) == 4 and largest[0] in sheet and min(m.face(i).area for i in sheet) >= m.face(largest[4]).area * 0.999
    assert len(iso) == 4 and not set(iso) & set(_expand(few["iso"].not_visible))  # one view: numbers go only to faces it shows
    assert all(any("4 of 11 faces carry a number" in n for n in out.notes) for out in few.values())


# ------------------------------------------------------------------------- a part with 486 faces
@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    parts = _parts()
    folder = tmp_path_factory.mktemp("plate")
    step = parts.write_step(parts.perforated_plate(), folder / "perforated.step", product_name="plate")
    ws = Workspace(folder / "ws").ensure()
    out = _go(ws, "geometry.import", path=str(step.resolve()))
    assert out.n_faces == 486 and out.may_simulate
    return SimpleNamespace(ws=ws, id=out.geometry_id, imported=out)


def test_answers_on_a_large_part_stay_small(plate):
    odd = list(range(1, 487, 2))  # as ranges this is the longest list of ids the plate can give
    answers = {"import": plate.imported, "list": _go(plate.ws, "geometry.list")}
    for name in ("info", "gate", "bodies", "faces"):
        answers[name] = _go(plate.ws, f"geometry.{name}", geometry_id=plate.id)
    answers["faces, 200 asked"] = _go(plate.ws, "geometry.faces", geometry_id=plate.id, limit=200)
    answers["faces, odd ids"] = _go(plate.ws, "geometry.faces", geometry_id=plate.id, limit=200, select={"by": "id", "ids": odd})
    answers["face"] = _go(plate.ws, "geometry.face", geometry_id=plate.id, face_id=486)
    sizes = {k: _chars(v) for k, v in answers.items()}
    assert max(sizes.values()) < MCP_CHARS, sizes
    first = answers["faces"]
    assert first.total == 486 and first.face_ids == "1-486" and first.next_offset and "of 486 faces are listed" in first.notes[0]
    assert {s.surface_type: s.count for s in first.surface_types} == {"cylinder": 480, "plane": 6}
    assert answers["info"].cylinders[0].count == 480 and answers["info"].cylinders[0].diameter_text == "6 mm"


def test_answers_stay_small_for_the_worst_record(plate, tmp_path):
    """The plate's record with everything long at once: 12 failed checks and 12 warnings with long texts that name every
    second face, 12 proposed repairs, a name on every face, 60 bodies with scattered faces and 60 sizes of hole."""
    m = geometryio.open_geometry(plate.ws, plate.id).model
    odd = list(range(1, 487, 2))
    checks = [GateCheck(code=f"check_{s}_{i}", severity=s, passed=False, message="long " * 400, where=odd, value=1.0, limit=2.0, details={"x": "y" * 400})
              for s in ("fail", "warn") for i in range(12)]
    healing = [HealingRecord(operation=f"proposed:op_{i}", message="long " * 400, where=odd, max_deviation=1e-3, within_tolerance=False, applied=False) for i in range(12)]
    faces = [f.model_copy(update={"name": f"a rather long face name, number {f.id}", "radius": 0.001 + 1e-5 * (f.id % 60) if f.radius else None}) for f in m.faces]
    bodies = [m.bodies[0].model_copy(update={"id": i, "name": "n" * 60, "face_ids": odd}) for i in range(1, 61)]
    ws = Workspace(tmp_path / "ws").ensure()
    folder = ws.geometry_dir("geo_worst")
    folder.mkdir(parents=True)
    worst = m.model_copy(update={"id": "geo_worst", "name": "x" * 120, "faces": faces, "bodies": bodies, "healing": healing,
                                 "gate": m.gate.model_copy(update={"passed": False, "checks": checks})})
    (folder / "geometry.json").write_text(worst.model_dump_json(), encoding="utf-8")
    stored = geometryio.open_geometry(ws, "geo_worst")
    answers = {n: _go(ws, f"geometry.{n}", geometry_id="geo_worst") for n in ("info", "gate", "bodies", "faces")}
    answers["import"] = geometry.ImportOutput(**geometry._summary(stored), reused=False, seconds=1.0, notes=geometry._import_notes(stored))
    sizes = {k: _chars(v) for k, v in answers.items()}
    assert max(sizes.values()) < MCP_CHARS and sizes["import"] < MCP_CHARS - 2000, sizes
    for name in ("info", "import"):
        assert "24 failed checks and warnings" in " ".join(answers[name].notes) and "12 blocking checks failed" in answers[name].verdict
    assert any("of 24 checks are listed" in n for n in answers["gate"].notes) and answers["gate"].healing.n_changes == 12
    assert answers["bodies"].next_offset == len(answers["bodies"].bodies) < 60


def test_pages_cover_every_face_once(plate):
    seen, offset = [], 0
    while offset is not None:
        page = _go(plate.ws, "geometry.faces", geometry_id=plate.id, limit=200, offset=offset)
        assert page.faces and _chars(page) < MCP_CHARS
        seen += [f.id for f in page.faces]
        offset = page.next_offset
    assert seen == list(range(1, 487))
    past = _go(plate.ws, "geometry.faces", geometry_id=plate.id, offset=486)
    assert past.faces == [] and past.next_offset is None and "past the last" in past.notes[0]


@pytest.mark.usefixtures("can_render")
def test_pictures_of_a_large_part(plate):
    sheet = _go(plate.ws, "geometry.render", geometry_id=plate.id)
    _is_picture(sheet.image, (1600, 1200))
    assert {"1", "2", "3", "4", "485", "486"} <= set(_names(sheet.numbered)) and len(_expand(sheet.numbered)) <= geometry.MAX_LABELS
    assert any("of 486 faces carry a number" in n for n in sheet.notes) and sheet.not_visible == ""
    holes = _go(plate.ws, "geometry.highlight", geometry_id=plate.id, select={"by": "cylinder", "holes_only": True}, expect=480)
    _is_picture(holes.image, (1280, 960))
    assert 0 < len(_expand(holes.numbered)) <= geometry.MAX_LABELS and set(_expand(holes.numbered)) <= set(_expand(holes.face_ids))
    assert holes.n_faces == 480 and len(holes.faces) == geometry.HIGHLIGHT_ROWS and any("40 of 480 faces carry a number" in n for n in holes.notes)
    assert max(_chars(sheet), _chars(holes)) < MCP_CHARS - 2000  # the job record comes on top


# ------------------------------------------------------------------------------- the real engine service
@pytest.mark.usefixtures("can_render")
def test_jobs_through_the_engine_service(files, workspace):
    """Import, look and highlight in worker processes; the short commands answer from the engine process."""
    from fea.engine.scheduler import make_lanes
    from fea.engine.service import EngineService

    with EngineService(workspace, lanes=make_lanes(2, 2, pin=False), cancel_grace_seconds=1.0) as service:

        def job(name, **args):
            done = service.wait(service.submit(name, args).id, timeout=300)
            assert done.state == "succeeded", done.error
            assert len(done.model_dump_json()) < MCP_CHARS
            return done.result

        with pytest.raises(InputError, match="long-running"):
            service.call("geometry.import", {"path": files["l_bracket"]})
        good, bad = job("geometry.import", path=files["l_bracket"]), job("geometry.import", path=files["open_shell"])
        assert good["may_simulate"] is True and bad["may_simulate"] is False  # a failed check is a job that succeeded
        assert {g.geometry_id for g in service.call("geometry.list", {}).geometries} == {good["geometry_id"], bad["geometry_id"]}
        faces = service.call("geometry.faces", {"geometry_id": good["geometry_id"], "select": {"by": "name", "names": ["load"]}})
        shown = job("geometry.highlight", geometry_id=good["geometry_id"], select={"by": "id", "ids": [faces.faces[0].id]})
        assert Path(shown["image"]["path"]).is_file() and shown["face_ids"] == faces.face_ids
        failed = service.wait(service.submit("geometry.highlight", {"geometry_id": good["geometry_id"], "check": "nope"}).id, timeout=300)
        assert failed.state == "failed" and failed.error["code"] == "unknown_check" and failed.error["hint"]
