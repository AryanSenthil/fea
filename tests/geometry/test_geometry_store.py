"""import_step end to end: the stored folder, units, names, the cache, healing modes and the gate."""

from __future__ import annotations

import json
import shutil
import time

import pytest

pytest.importorskip("OCP")

import test_importer_parts as parts  # noqa: E402
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID  # noqa: E402

from fea.core.errors import GateFailure, InputError, NotFoundError  # noqa: E402
from fea.core.geometry import GeometryModel  # noqa: E402
from fea.core.workspace import Workspace, file_sha256  # noqa: E402
from fea.geometry import importer, store  # noqa: E402
from fea.geometry.gate import GateOptions, area_of, items  # noqa: E402
from fea.geometry.heal import HealOptions  # noqa: E402

INLINE = GateOptions(isolation="inline")
BOX_BBOX_M = (0.0, 0.0, 0.0, 0.1, 0.05, 0.02)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("store")
    out = {
        "mm": parts.write_step(parts.box(), d / "box_mm.step", product_name="Block", face_names=parts.BOX_FACE_NAMES),
        "inch": parts.write_step(parts.box(), d / "box_in.step", unit="INCH", product_name="Block", face_names=parts.BOX_FACE_NAMES),
        "two": parts.write_step(
            parts.two_boxes(), d / "two.step", product_name="pair", face_names={1: "a", 7: "b"}, body_names={1: "left", 2: "right"}
        ),
        "bracket": parts.write_step(parts.filleted_bracket(), d / "bracket.step", product_name="bracket"),
        "shaft": parts.write_step(parts.stepped_shaft(), d / "shaft.step", product_name="shaft"),
        "open": parts.write_step(parts.open_box(), d / "open.step", product_name="open"),
        "loose": parts.write_step(parts.box_with_loose_face(), d / "loose.step", product_name="loose"),
        "gapped": parts.write_step(parts.gapped_box(gap=5e-3), d / "gapped.step", product_name="gapped"),
        "nearly": parts.write_step(parts.gapped_box(gap=2e-4), d / "nearly.step", product_name="nearly"),
    }
    out["flip"] = parts.flip_face_in_step(out["mm"], d / "box_flip.step", "x_max")
    out["uncertain"] = parts.set_step_uncertainty(out["mm"], d / "box_unc.step", 1.0)
    return out


def not_passed(model: GeometryModel, severity: str = "fail") -> set[str]:
    return {c.code for c in model.gate.checks if not c.passed and c.severity == severity}


def check(model: GeometryModel, code: str):
    found = [c for c in model.gate.checks if c.code == code]
    assert len(found) == 1, f"{code}: {len(found)} checks"
    return found[0]


def face_names(model: GeometryModel) -> dict[int, str]:
    return {f.id: f.name for f in model.faces if f.name}


def test_good_part_is_stored(files, workspace):
    model = store.import_step(files["mm"], workspace, gate_options=INLINE)
    assert model.id.startswith("geo_") and model.name == "box_mm"
    assert model.gate.passed and not_passed(model) == set() and not_passed(model, "warn") == set()
    assert model.length_unit == "mm" and model.unit_scale_to_m == pytest.approx(1e-3)
    assert model.bbox == pytest.approx(BOX_BBOX_M, abs=1e-12)
    assert len(model.bodies) == 1 and len(model.faces) == 6
    assert model.bodies[0].name == "Block" and model.bodies[0].volume == pytest.approx(1e-4, rel=1e-9)
    assert model.bodies[0].face_ids == [1, 2, 3, 4, 5, 6]
    assert face_names(model) == parts.BOX_FACE_NAMES
    assert [f.id for f in model.faces] == [1, 2, 3, 4, 5, 6] and all(f.body == 1 for f in model.faces)
    assert sorted(f.area for f in model.faces) == pytest.approx([1e-3, 1e-3, 2e-3, 2e-3, 5e-3, 5e-3], rel=1e-9)
    assert model.healing == []
    assert model.source_sha256 == file_sha256(files["mm"])

    folder = workspace.geometry_dir(model.id)
    assert sorted(p.name for p in folder.iterdir()) == ["geometry.json", "import.json", "model.brep", "source.step"]
    assert (folder / "source.step").read_bytes() == files["mm"].read_bytes()
    assert model.brep_path == str(folder / "model.brep")
    log = json.loads((folder / "import.json").read_text())
    assert log["reader"]["fixes"] == "none" and log["healing"] == {"requested": "never", "applied": False, "ran": False}
    assert log["seconds"]["total"] > 0


def test_inch_file_is_stored_in_metres(files, workspace):
    model = store.import_step(files["inch"], workspace, gate_options=INLINE)
    assert model.length_unit == "inch" and model.unit_scale_to_m == pytest.approx(0.0254)
    assert model.bbox == pytest.approx(BOX_BBOX_M, abs=1e-12)
    assert model.bodies[0].volume == pytest.approx(1e-4, rel=1e-9)
    assert face_names(model) == parts.BOX_FACE_NAMES
    assert model.gate.passed and not_passed(model, "warn") == {"unit_not_mm"}
    quiet = GateOptions(isolation="inline", expected_unit_scale_to_m=None)
    assert not_passed(store.import_step(files["inch"], workspace, gate_options=quiet), "warn") == set()
    # the cached shape stays in the file's own unit
    shape = store.load_shape(model)
    areas = sorted(area_of(f) for f in items(importer.shape_map(shape, TopAbs_FACE)))
    assert areas == pytest.approx([a / 25.4**2 for a in (1000, 1000, 2000, 2000, 5000, 5000)], rel=1e-9)


def test_names_of_two_bodies(files, workspace):
    model = store.import_step(files["two"], workspace, expect_bodies=2, gate_options=INLINE)
    assert [b.name for b in model.bodies] == ["left", "right"]
    assert face_names(model) == {1: "a", 7: "b"}
    assert model.bodies[0].face_ids == [1, 2, 3, 4, 5, 6] and model.bodies[1].face_ids == [7, 8, 9, 10, 11, 12]
    assert model.gate.passed


def test_brep_reloads_with_the_same_faces_in_the_same_order(files, workspace):
    for key in ("bracket", "two", "shaft"):
        model = store.import_step(files[key], workspace, gate_options=INLINE)
        shape = store.load_shape(model)
        faces = items(importer.shape_map(shape, TopAbs_FACE))
        assert len(faces) == len(model.faces)
        assert importer.shape_map(shape, TopAbs_SOLID).Extent() == len(model.bodies)
        scale2 = model.unit_scale_to_m**2
        assert [area_of(f) * scale2 for f in faces] == pytest.approx([f.area for f in model.faces], rel=1e-9)
        # and it is the raw read, face for face
        raw = importer.read_step(files[key])
        raw_areas = [area_of(f) for f in items(importer.shape_map(raw.shape, TopAbs_FACE))]
        assert [area_of(f) for f in faces] == pytest.approx(raw_areas, rel=1e-9)


def test_same_file_twice_reuses_the_cache(files, workspace, monkeypatch):
    first = store.import_step(files["mm"], workspace, gate_options=INLINE)
    record = workspace.geometry_dir(first.id) / "geometry.json"
    stamp = record.stat().st_mtime_ns

    def must_not_read(*args, **kwargs):
        raise AssertionError("the file was read again instead of using the cache")

    monkeypatch.setattr(store, "read_step", must_not_read)
    second = store.import_step(files["mm"], workspace, gate_options=INLINE)
    assert second == first
    assert record.stat().st_mtime_ns == stamp
    assert len(list((workspace.root / "geometry").iterdir())) == 1


def test_id_depends_on_bytes_and_options_not_on_name_or_place(files, workspace, tmp_path):
    base = store.import_step(files["mm"], workspace, gate_options=INLINE)
    copy = shutil.copyfile(files["mm"], tmp_path / "renamed.step")
    assert store.import_step(copy, workspace, gate_options=INLINE).id == base.id
    named = store.import_step(files["mm"], workspace, name="bracket A", gate_options=INLINE)
    assert named.id == base.id and named.name == "bracket A"
    assert store.load_geometry(workspace, base.id).name == "bracket A"

    others = [
        store.import_step(files["mm"], workspace, expect_bodies=1, gate_options=INLINE),
        store.import_step(files["mm"], workspace, heal="report", gate_options=INLINE),
        store.import_step(files["mm"], workspace, gate_options=GateOptions(isolation="inline", tiny_edge_rel=2e-5)),
        store.import_step(files["inch"], workspace, gate_options=INLINE),
    ]
    assert len({base.id, *(m.id for m in others)}) == 5
    assert store.geometry_id(file_sha256(files["mm"]), gate_options=INLINE) == base.id


def test_load_geometry_and_shape(files, workspace, tmp_path):
    model = store.import_step(files["bracket"], workspace, gate_options=INLINE)
    assert store.load_geometry(workspace, model.id) == model
    with pytest.raises(NotFoundError):
        store.load_geometry(workspace, "geo_000000000000")
    # a workspace that was moved still finds its B-rep
    moved = Workspace(tmp_path / "moved")
    shutil.copytree(workspace.root, moved.root)
    again = store.load_geometry(moved, model.id)
    assert again.brep_path == str(moved.geometry_dir(model.id) / "model.brep")
    assert importer.shape_map(store.load_shape(again), TopAbs_FACE).Extent() == len(model.faces)
    (moved.geometry_dir(model.id) / "model.brep").unlink()
    with pytest.raises(NotFoundError):
        store.load_shape(again)


def test_failed_gate_is_stored_and_blocks_the_next_step(files, workspace):
    model = store.import_step(files["open"], workspace, gate_options=INLINE)
    assert not model.gate.passed
    assert not_passed(model) == {"invalid_shape", "not_closed", "free_edge"}
    assert len(model.faces) == 5  # the model is still described
    assert store.load_geometry(workspace, model.id) == model  # and the report is on disk
    with pytest.raises(GateFailure) as err:
        store.require_gate(model)
    assert err.value.code == "geometry_gate_failed" and err.value.hint
    assert {f["code"] for f in err.value.details["failed"]} == {"invalid_shape", "not_closed", "free_edge"}
    assert err.value.details["geometry_id"] == model.id

    good = store.import_step(files["mm"], workspace, gate_options=INLINE)
    assert store.require_gate(good) is good


def test_face_outside_every_body_fails_the_gate(files, workspace):
    model = store.import_step(files["loose"], workspace, gate_options=INLINE)
    assert not model.gate.passed and "loose_faces" in not_passed(model)
    assert [f.id for f in model.faces if f.body == 0] == check(model, "loose_faces").where


def test_expected_body_count(files, workspace):
    model = store.import_step(files["two"], workspace, expect_bodies=1, gate_options=INLINE)
    assert not model.gate.passed and not_passed(model) == {"body_count_mismatch"}


def test_reader_repairs_are_recorded(files, workspace):
    model = store.import_step(files["shaft"], workspace, gate_options=INLINE)
    assert model.gate.passed
    assert model.bodies[0].volume == pytest.approx(parts.stepped_shaft_volume() * 1e-9, rel=1e-9)
    assert [h.operation for h in model.healing] == ["reader_boundary_direction"]
    record = model.healing[0]
    assert record.within_tolerance and record.max_deviation < 1e-12 and record.where
    repair = check(model, "reader_repair")
    assert repair.passed and repair.severity == "info" and repair.where == record.where
    plain = store.import_step(files["mm"], workspace, gate_options=INLINE)
    assert check(plain, "reader_repair").where == [] and plain.healing == []


def test_large_file_uncertainty_is_a_warning(files, workspace):
    model = store.import_step(files["uncertain"], workspace, gate_options=INLINE)
    c = check(model, "file_uncertainty_large")
    assert model.gate.passed and not c.passed and c.severity == "warn"
    assert c.value == pytest.approx(1e-3) and c.limit < c.value


def test_heal_never_report_apply(files, workspace):
    never = store.import_step(files["flip"], workspace, gate_options=INLINE)
    assert not never.gate.passed and not_passed(never) == {"invalid_shape"}
    assert face_names(never) == parts.BOX_FACE_NAMES

    report = store.import_step(files["flip"], workspace, heal="report", gate_options=INLINE)
    assert not report.gate.passed  # nothing was applied: the stored shape is the raw one
    assert face_names(report) == parts.BOX_FACE_NAMES
    proposed = [h for h in report.healing if h.operation.startswith(store.PROPOSED_PREFIX)]
    assert [h.operation for h in proposed] == ["proposed:flip_face", "proposed:renumber_faces"]
    assert all(h.message.startswith("Proposed, not applied") for h in proposed)
    assert proposed[0].where == [2]  # ids of the stored (raw) shape
    assert not any(h.applied for h in proposed)
    assert [h.applied for h in report.healing if h not in proposed] == [True]  # what the reader did is in the stored shape
    note = check(report, "healing")
    assert note.severity == "info" and "would pass" in note.message
    assert note.details["ran"] and note.details["would_pass"] and note.details["operations"] == ["flip_face", "renumber_faces"]
    # turning one face of the block over moves the computed volume, and the owner is told
    assert note.details["volume_after_m3"] == pytest.approx(1e-4, rel=1e-9)
    assert note.details["volume_before_m3"] != pytest.approx(1e-4, rel=1e-3) and "volume goes from" in note.message

    # the block measures 1.3e-4 m^3 with that face inside out, so the repair changes its volume and waits for the owner
    waiting = store.import_step(files["flip"], workspace, heal="apply", gate_options=INLINE)
    assert not waiting.gate.passed and not_passed(waiting) >= {"healing_needs_approval"}
    applied = store.import_step(files["flip"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(approved_beyond_tolerance=True))
    assert applied.gate.passed
    operations = [h.operation for h in applied.healing]
    assert operations == ["reader_boundary_direction", "flip_face", "renumber_faces"]
    assert all(h.within_tolerance and h.applied for h in applied.healing)
    names = face_names(applied)
    assert sorted(names.values()) == sorted(parts.BOX_FACE_NAMES.values())
    flipped = next(h for h in applied.healing if h.operation == "flip_face")
    assert [names[i] for i in flipped.where] == ["x_max"]  # the name followed the face
    assert applied.bodies[0].volume == pytest.approx(1e-4, rel=1e-9)
    assert len({never.id, report.id, waiting.id, applied.id}) == 4
    log = json.loads((workspace.geometry_dir(applied.id) / "import.json").read_text())
    assert log["healing"]["applied"] is True and log["healing"]["face_map"]


def test_healing_is_not_run_on_a_part_that_passes_unless_asked(files, workspace, monkeypatch):
    plain = store.import_step(files["bracket"], workspace, gate_options=INLINE)
    asked = store.import_step(
        files["bracket"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(even_if_gate_passes=True)
    )
    assert asked.gate.passed and asked.healing == []
    assert "nothing to change" in check(asked, "healing").message and check(asked, "healing").details == {"ran": True}
    assert [f.area for f in asked.faces] == pytest.approx([f.area for f in plain.faces], rel=1e-12)

    def never(*args, **kwargs):
        raise AssertionError("healing ran although the part passes")

    monkeypatch.setattr(store, "heal_shape_detailed", never)
    for mode in ("report", "apply"):
        skipped = store.import_step(files["bracket"], workspace, heal=mode, gate_options=INLINE)
        note = check(skipped, "healing")
        assert skipped.gate.passed and skipped.healing == [] and note.passed and note.severity == "info"
        assert "healing was not run" in note.message and note.details == {"ran": False}
        assert [f.area for f in skipped.faces] == [f.area for f in plain.faces]
        log = json.loads((workspace.geometry_dir(skipped.id) / "import.json").read_text())
        assert log["healing"] == {"requested": mode, "applied": False, "ran": False}
    with pytest.raises(AssertionError, match="healing ran"):  # a part that fails still gets healed
        store.import_step(files["open"], workspace, heal="report", gate_options=INLINE)


def test_healing_within_tolerance_is_applied(files, workspace):
    raw = store.import_step(files["nearly"], workspace, gate_options=INLINE)
    assert not raw.gate.passed and len(raw.bodies) == 0
    healed = store.import_step(files["nearly"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(sew=True))
    assert healed.gate.passed and len(healed.bodies) == 1
    assert healed.bodies[0].volume == pytest.approx(1e-4, rel=1e-5)
    assert all(h.within_tolerance for h in healed.healing)
    sew = next(h for h in healed.healing if h.operation == "sew")
    assert 1e-7 < sew.max_deviation <= 1e-6 and sew.where == [1, 2, 3, 4, 5, 6]


def test_healing_beyond_tolerance_is_never_applied_silently(files, workspace):
    asked = store.import_step(files["gapped"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(sew=True))
    assert not asked.gate.passed
    stop = check(asked, "healing_needs_approval")
    assert not stop.passed and stop.severity == "fail"
    assert stop.value == pytest.approx(5.25e-6, rel=0.02) and stop.limit == pytest.approx(1e-6)
    assert len(asked.bodies) == 0  # the stored shape is still the six loose faces
    assert all(h.operation.startswith(store.PROPOSED_PREFIX) and not h.applied for h in asked.healing)
    assert any(not h.within_tolerance for h in asked.healing)
    with pytest.raises(GateFailure):
        store.require_gate(asked)

    approved = store.import_step(
        files["gapped"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(sew=True, approved_beyond_tolerance=True)
    )
    assert approved.gate.passed and len(approved.bodies) == 1
    flagged = check(approved, "healing_beyond_tolerance")
    assert not flagged.passed and flagged.severity == "warn" and flagged.where
    beyond = [h for h in approved.healing if not h.within_tolerance]
    assert beyond and all(h.max_deviation == pytest.approx(5.25e-6, rel=0.02) for h in beyond)
    assert approved.id != asked.id

    wider = store.import_step(
        files["gapped"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(sew=True, allowed_deviation=1e-5)
    )
    assert wider.gate.passed and all(h.within_tolerance for h in wider.healing)


def test_bad_requests(files, workspace, tmp_path):
    with pytest.raises(NotFoundError):
        store.import_step(tmp_path / "nothing.step", workspace)
    with pytest.raises(InputError):
        store.import_step(files["mm"], workspace, heal="always")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        store.import_step(files["mm"], workspace, expect_bodies=0)


def test_default_options_use_the_helper_process(files, workspace):
    model = store.import_step(files["bracket"], workspace)
    assert model.gate.passed and check(model, "self_intersection").passed


def test_card_and_tessellation_read_the_model(files, workspace):
    """The engines downstream read the stored model as it is."""
    surface = pytest.importorskip("fea.mesh.surface")
    model = store.import_step(files["bracket"], workspace, gate_options=INLINE)
    tess = surface.tessellate_model(model)
    assert tess.n_faces == len(model.faces)
    checks = surface.surface_checks(tess)
    assert checks["closed"] and checks["bodies"][0]["volume_rel_error"] < 0.01

    gates = pytest.importorskip("fea.studies.gates")
    asked = store.import_step(files["gapped"], workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(sew=True))
    card = gates.geometry_gates(asked.gate, asked.healing)
    assert any(c.status == "fail" for c in card)


def test_catalogue_through_the_store(workspace, tmp_path):
    fixtures = pytest.importorskip("fea.geometry.fixtures")
    for name, spec in fixtures.catalog().items():
        if spec.kind != "good":
            continue
        built = fixtures.build(name, tmp_path)
        model = store.import_step(built.step_path, workspace, expect_bodies=built.body_count, gate_options=INLINE)
        assert model.gate.passed, f"{name}: {[c.code for c in model.gate.checks if not c.passed]}"
        assert len(model.faces) == built.face_count and len(model.bodies) == built.body_count
        assert sum(b.volume for b in model.bodies) == pytest.approx(built.volume, rel=1e-9), name
        if built.volume_exact is not None:
            assert sum(b.volume for b in model.bodies) == pytest.approx(built.volume_exact, rel=1e-6), name
        assert model.bbox == pytest.approx(built.bbox, abs=1e-9), name
        assert {f.name for f in model.faces if f.name} == set(built.face_names), name
        assert {b.name for b in model.bodies if b.name} == set(built.body_names), name
        for face_name, facts in built.named_faces.items():
            mine = [f for f in model.faces if f.name == face_name]
            assert len(mine) == facts.count, f"{name}/{face_name}"
            assert sum(f.area for f in mine) == pytest.approx(facts.area, rel=1e-9), f"{name}/{face_name}"


def test_import_time_of_a_part_with_about_500_faces(workspace, tmp_path, record_property):
    path = parts.write_step(parts.perforated_plate(), tmp_path / "perforated.step", product_name="plate")
    started = time.perf_counter()
    model = store.import_step(path, workspace)  # default options: heavy checks in the helper process
    seconds = time.perf_counter() - started
    record_property("faces", len(model.faces))
    record_property("import_seconds", round(seconds, 2))
    assert len(model.faces) == 486 and model.gate.passed
    assert seconds < 120.0
    again = time.perf_counter()
    assert store.import_step(path, workspace).id == model.id
    assert time.perf_counter() - again < 5.0  # the cache


def test_a_geometry_id_in_capitals_or_with_a_space_does_not_open_the_stored_part(files, workspace):
    """Windows finds the folder whatever the case of its name: 'GEO_...' opened the part, and what guards a part
    (its meshes, its studies, the jobs that use it) compares ids as text and did not know that spelling."""
    model = store.import_step(files["mm"], workspace, gate_options=INLINE)
    assert store.load_geometry(workspace, model.id).id == model.id
    for given in (model.id.upper(), model.id + " ", " " + model.id, model.id.capitalize()):
        with pytest.raises(InputError) as err:
            store.load_geometry(workspace, given)
        assert err.value.code == "bad_id" and err.value.hint == f"write '{model.id}'"
