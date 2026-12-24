"""``mesh.generate`` as a job: cancelled, timed out, failing in Gmsh, falling back to fTetWild, and through the real engine service.

Gmsh really fails here on two thin tubes that are meshed far too coarsely; where a test needs one certain failure, the
call to Gmsh is replaced.
"""

from __future__ import annotations

import contextlib
import time

import h5py
import psutil
import pytest
from mesh_shop import MCP_CHARS, TOO_COARSE, bring_in, chars, go, make_shop

from fea.core.errors import MeshError
from fea.core.mesh import FORMAT_VERSION, Mesh
from fea.engine.local import LocalEngine
from fea.engine.registry import get_command

GRACE_SECONDS = 5.0  # a cancelled job must be over within this time
#: The half-millimetre tube's surface mesh crosses itself at 15 mm. That is what Gmsh made of the 30 mm of TOO_COARSE (its minimum
#: size) while its own size at the CAD points still won over a larger one; at a real 30 mm this tube fails with folded elements.
CROSSING = TOO_COARSE | {"size": "15 mm"}


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return make_shop(tmp_path_factory.mktemp("mesh_jobs"), ("l_bracket", "two_plate_assembly", "open_shell", "tube_1mm", "tube_half_mm"))


@pytest.fixture
def gmsh_fails(monkeypatch):
    """Replace the call to Gmsh by one certain failure; returns the number of calls so far."""

    def arm(code: str = "invalid_elements", **details) -> list[int]:
        calls = []

        def generate_mesh(model, recipe, **options):
            calls.append(1)
            raise MeshError("forced for a test", code=code, details=details)

        monkeypatch.setattr("fea.mesh.generate.generate_mesh", generate_mesh)
        return calls

    return arm


def test_a_size_larger_than_the_part_leads_the_hint_of_a_failed_mesh(shop, gmsh_fails):
    """'size': 2 is read as 2 m. mesh.plan says so; the hint of the failed job suggested 'try size 1 m'."""
    part = shop.ids["l_bracket"]
    plan, = [n for n in go(shop.ws, "mesh.plan", geometry_id=part, fidelity="custom", size=2).notes if "larger than the whole part" in n]
    assert "2 was read as 2 m; write '2 mm' if millimetres were meant" in plan
    gmsh_fails("surface_mesh_intersects")
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=part, fidelity="custom", size=2)
    assert e.value.hint == plan and "1 m" not in e.value.hint.replace("2 was read as 2 m", "")  # the plan's sentence, and no size derived from 2 m
    # another length that is larger than the part is named first, and the usual step follows
    gmsh_fails("invalid_elements")
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=part, fidelity="custom", size="7 mm", wall_thickness=3, elements_through_thickness=2)
    assert e.value.hint.startswith("The wall_thickness of 3 m is larger than the whole part") and " Apart from that: this run used elements of 7 mm" in e.value.hint
    # a recipe that fits the part: the usual step alone
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=part, fidelity="custom", size="7 mm")
    assert e.value.hint.startswith("this run used elements of 7 mm")


def _stored(shop) -> set[str]:
    return {p.name for p in (shop.ws.root / "meshes").iterdir() if (p / "mesh.json").is_file()}


def _children() -> set[int]:
    return {p.pid for p in psutil.Process().children(recursive=True)}


# ------------------------------------------------------------------------------------ cancel, timeout
@pytest.mark.parametrize("mesher", ["gmsh", "tetwild"])
def test_a_cancelled_job_stops_the_mesher_and_stores_nothing(shop, mesher):
    before, running = _stored(shop), _children()
    with LocalEngine(shop.ws) as engine:
        job = engine.submit("mesh.generate", {"geometry_id": shop.ids["l_bracket"], "fidelity": "custom", "size": "0.45 mm", "mesher": mesher})
        end = time.monotonic() + 60
        while time.monotonic() < end and not _children() - running:  # until the mesher's own process runs
            time.sleep(0.02)
        started = _children() - running
        assert started and engine.get_job(job.id).state == "running"
        t = time.perf_counter()
        engine.cancel(job.id)
        done = engine.wait(job.id, timeout=30)
        took = time.perf_counter() - t
    assert done.state == "cancelled" and took < GRACE_SECONDS, took
    assert _stored(shop) == before
    left = []
    for pid in started:
        with contextlib.suppress(psutil.NoSuchProcess):  # it may end at any moment, also between a look and the next line
            left.append(psutil.Process(pid))
    psutil.wait_procs(left, timeout=5)
    assert not started & _children()


@pytest.mark.parametrize("mesher", ["gmsh", "tetwild", "auto"])
def test_a_timeout_is_an_error_with_the_next_step(shop, mesher):
    before = _stored(shop)
    with LocalEngine(shop.ws) as engine:
        t = time.perf_counter()
        job = engine.submit("mesh.generate", {"geometry_id": shop.ids["l_bracket"], "fidelity": "custom", "size": "0.45 mm", "mesher": mesher, "timeout": "1.5 s"})
        done = engine.wait(job.id, timeout=60)
    assert done.state == "failed" and time.perf_counter() - t < 1.5 + GRACE_SECONDS
    error = done.error
    assert error["code"] == "mesh_timeout"  # and 'auto' did not start the slower mesher after it
    assert "timeout=3" in error["hint"] and "0.45 mm" in error["hint"] and "larger elements" in error["hint"] and "mesh.plan" in error["hint"]
    assert _stored(shop) == before


def test_progress_only_rises_and_names_what_is_done(shop):
    with LocalEngine(shop.ws) as engine:
        done = engine.wait(engine.submit("mesh.generate", {"geometry_id": shop.ids["l_bracket"], "fidelity": "quick", "reuse": False}).id, timeout=60)
        events = [e for e in engine.events(done.id) if e.kind == "progress" and e.fraction is not None]
    assert done.state == "succeeded" and len(events) > 5
    assert [e.fraction for e in events] == sorted(e.fraction for e in events) and events[-1].fraction == 1.0
    assert any("mm" in e.message for e in events) and all(e.message for e in events)


# ----------------------------------------------------------------------- a stored mesh that cannot be read
def _cut(folder):
    file = folder / "mesh.h5"
    file.write_bytes(file.read_bytes()[: file.stat().st_size // 2])


def _change(folder):
    with h5py.File(folder / "mesh.h5", "r+") as f:
        f["nodes"][0, 0] = 0.123


def _newer(folder):
    with h5py.File(folder / "mesh.h5", "r+") as f:
        f.attrs["format_version"] = FORMAT_VERSION + 1


def _record(folder):
    (folder / "mesh.json").write_text("{not json", encoding="utf-8")


@pytest.mark.parametrize(("mesher", "damage", "reason"), [
    ("gmsh", _cut, "cannot be read as an HDF5 file"), ("gmsh", _change, "does not match what was recorded"), ("gmsh", _newer, "was written in mesh format"),
    ("gmsh", _record, "the record of mesh"), ("tetwild", _change, "does not match what was recorded"), ("tetwild", _record, "the record of mesh")])
def test_a_stored_mesh_that_cannot_be_read_is_told_and_made_again(tmp_path, workspace, mesher, damage, reason):
    args = {"geometry_id": bring_in(workspace, tmp_path, ["l_bracket"])["l_bracket"], "fidelity": "quick", "mesher": mesher}
    if mesher == "tetwild":
        args |= {"size": "12 mm", "elements_per_circle": 0, "envelope": "0.5 mm"}  # as coarse as it goes, because it is the slow one
    first = go(workspace, "mesh.generate", **args)
    before = [go(workspace, name, mesh_id=first.mesh_id) for name in ("mesh.info", "mesh.quality")]
    damage(workspace.mesh_dir(first.mesh_id))
    for name, good in zip(("mesh.info", "mesh.quality"), before, strict=True):
        if damage is _record:
            with pytest.raises(MeshError, match=reason) as e:
                go(workspace, name, mesh_id=first.mesh_id)
            assert e.value.code == "damaged_mesh" and "mesh.generate" in e.value.hint
            continue
        bad = go(workspace, name, mesh_id=first.mesh_id)
        assert good.usable != "no" and bad.usable == "no" and bad.verdict.startswith("NOT USABLE: the stored mesh file cannot be read.")
        assert reason in bad.verdict and "mesh.generate" in bad.verdict and any("as it was made" in n for n in bad.notes)

    def told(out):  # without the notes on the walls and on the size, which the 12 mm elements of the slow mesher earn
        return [n for n in out.notes if "measured on this mesh" not in n and "where 12 mm was asked for" not in n]

    assert (first.notes == []) == (mesher == "gmsh")
    again = go(workspace, "mesh.generate", **args)
    assert again.mesh_id == first.mesh_id and not again.reused and again.usable == first.usable
    assert len(told(again)) == 1 and "made again" in told(again)[0] and reason in told(again)[0]
    if mesher == "gmsh":  # repeatable, so it is the same mesh
        assert again.counts == first.counts and again.quality == first.quality
    third = go(workspace, "mesh.generate", **args)
    assert third.reused and third.usable == first.usable and told(third) == []  # said once, by the call that replaced it
    for name in ("mesh.info", "mesh.quality"):
        after = go(workspace, name, mesh_id=first.mesh_id)
        assert after.usable == first.usable and told(after) == []


def test_reading_a_stored_mesh_is_remembered_until_the_file_changes(tmp_path, workspace, monkeypatch):
    made = go(workspace, "mesh.generate", geometry_id=bring_in(workspace, tmp_path, ["l_bracket"])["l_bracket"], fidelity="quick")
    reads, load = [], Mesh.load
    monkeypatch.setattr(Mesh, "load", lambda path: (reads.append(str(path)), load(path))[1])
    for name in ("mesh.info", "mesh.quality", "mesh.info"):
        assert go(workspace, name, mesh_id=made.mesh_id).usable == "yes"
    assert len(reads) == 1
    _change(workspace.mesh_dir(made.mesh_id))
    assert go(workspace, "mesh.info", mesh_id=made.mesh_id).usable == "no" and len(reads) == 2


# ------------------------------------------------------------------------------ failures and fallback
def test_folded_elements_are_an_error_with_numbers_to_try(shop):
    before = _stored(shop)
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=shop.ids["tube_1mm"], **TOO_COARSE)
    assert e.value.code == "invalid_elements" and "invalid" in e.value.message
    for step in ("size='15 mm'", "elements_per_circle=16", "curved=false", "mesher='auto'", "the owner must agree"):
        assert step in e.value.hint, step
    assert e.value.details["mesher"] == "gmsh" and e.value.details["used"]["size_m"] == 0.03 and len(str(e.value.details)) < 2000
    places = e.value.details["places"]
    assert len(places) == 3 and "; near (" in e.value.message and f"face {places[0]['nearest_face']}" in e.value.message
    for place in places:  # in the 1 mm wall's neighbourhood: radius 30 mm, height 40 mm, and the coarse chords cut at most 5 mm inside
        x, y, z = place["position_m"]
        assert 0.020 < (x * x + y * y) ** 0.5 < 0.030 and 0.0 < z < 0.040 and place["nearest_face"] in (1, 2, 3, 4)
    assert _stored(shop) == before


def test_a_surface_that_crosses_itself_is_reported_with_the_place_and_the_face(shop):
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=shop.ids["tube_half_mm"], **CROSSING)
    assert e.value.code == "surface_mesh_intersects" and " m" in e.value.message and "face" in e.value.message
    (place, *_) = e.value.details["places"]
    x, y, z = place["position_m"]
    assert (x * x + y * y) ** 0.5 <= 0.030 + 1e-6 and -1e-6 <= z <= 0.040 + 1e-6  # inside the tube: radius 30 mm, height 40 mm
    assert place["nearest_face"] in (1, 2, 3, 4) and "wall_thickness" in e.value.hint


def test_the_fallback_after_a_real_failure_says_what_happened(shop):
    """Gmsh folds elements on this tube; fTetWild meshes it at the same element size."""
    out = go(shop.ws, "mesh.generate", geometry_id=shop.ids["tube_1mm"], mesher="auto", envelope="0.2 mm", **TOO_COARSE)
    assert out.mesher == "ftetwild" and "Gmsh was tried first and failed (invalid_elements)" in out.why_this_mesher
    assert out.usable == "ask_owner" and any("fTetWild" in a and "flat triangles" in a for a in out.ask_owner)
    assert out.quality.certified and out.quality.invalid_elements == 0 and out.settings.curved is False and out.settings.deterministic is False
    assert out.cad_agreement.volume_relative_error is not None and out.element_size.target == 0.03
    info = go(shop.ws, "mesh.info", mesh_id=out.mesh_id)  # the reason is kept with the mesh
    assert (info.mesher, info.why_this_mesher, info.ask_owner, info.warnings) == (out.mesher, out.why_this_mesher, out.ask_owner, out.warnings)
    assert next(m for m in go(shop.ws, "mesh.list").meshes if m.mesh_id == out.mesh_id).mesher == "ftetwild"


def test_a_forced_failure_takes_the_fallback_only_when_it_was_asked_for(shop, gmsh_fails):
    calls = gmsh_fails("invalid_elements", worst=[{"centroid": [0.01, 0.0, 0.002]}])
    args = {"geometry_id": shop.ids["two_plate_assembly"], "fidelity": "custom", "size": "5 mm"}
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", **args)  # 'gmsh' is the default
    assert e.value.code == "invalid_elements" and "(0.01, 0, 0.002) m" in e.value.message and len(calls) == 1
    asked = go(shop.ws, "mesh.generate", mesher="tetwild", **args)
    assert len(calls) == 1 and asked.why_this_mesher == "fTetWild was asked for." and asked.usable == "ask_owner"
    out = go(shop.ws, "mesh.generate", mesher="auto", **args)
    assert out.reused and out.mesh_id == asked.mesh_id and len(calls) == 2  # the same mesh as before,
    assert "Gmsh was tried first and failed (invalid_elements): forced for a test; near" in out.why_this_mesher  # but not in silence
    assert go(shop.ws, "mesh.info", mesh_id=out.mesh_id).why_this_mesher == out.why_this_mesher


@pytest.mark.parametrize("code", ["bodies_overlap", "geometry_mismatch", "mesh_timeout", "brep_missing", "process_conflict"])
def test_faults_of_the_part_or_the_time_limit_are_not_hidden_by_the_fallback(shop, gmsh_fails, code, monkeypatch):
    gmsh_fails(code, bodies=[1, 2])
    monkeypatch.setattr("fea.commands._meshmake.run_tetwild", lambda *a, **k: pytest.fail("the fallback was used"))
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=shop.ids["two_plate_assembly"], mesher="auto", fidelity="quick", reuse=False)
    assert e.value.code == code and e.value.hint
    if code == "bodies_overlap":
        assert "conformal_interfaces=false" in e.value.hint and "CAD" in e.value.hint


def test_when_both_meshers_fail_both_reasons_are_told(shop, gmsh_fails, monkeypatch):
    gmsh_fails("empty_face")

    def also_fails(*args, **options):
        raise MeshError("no tetrahedra came out", code="tetwild_empty")

    monkeypatch.setattr("fea.mesh.tetwild.generate_mesh_tetwild", also_fails)
    with pytest.raises(MeshError) as e:
        go(shop.ws, "mesh.generate", geometry_id=shop.ids["l_bracket"], mesher="auto", fidelity="custom", size="7 mm")
    assert e.value.code == "empty_face" and "forced for a test" in e.value.message and "no tetrahedra came out" in e.value.message
    assert e.value.details["ftetwild_error"]["code"] == "tetwild_empty" and "repair the part in CAD" in e.value.hint and "mesher='auto'" not in e.value.hint


def test_an_open_part_the_owner_accepts_is_filled_by_the_fallback_with_every_warning(shop):
    out = go(shop.ws, "mesh.generate", geometry_id=shop.ids["open_shell"], fidelity="quick", mesher="auto", owner_accepts_failed_geometry=True)
    assert out.mesher == "ftetwild" and out.usable == "ask_owner" and len(out.ask_owner) == 3
    assert any("invented surface" in w for w in out.warnings) and "open or crosses itself" in out.why_this_mesher


# --------------------------------------------------------------------------------- the engine service
def test_through_the_real_engine_service(shop):
    """Generate in a worker process, then the short commands in the engine process, which stays free of heavy packages."""
    from fea.engine.scheduler import make_lanes
    from fea.engine.service import EngineService

    assert get_command("mesh.generate").long_running
    with EngineService(shop.ws, lanes=make_lanes(1, 4, pin=False), cancel_grace_seconds=GRACE_SECONDS) as service:
        done = service.wait(service.submit("mesh.generate", {"geometry_id": shop.ids["two_plate_assembly"], "fidelity": "quick", "size": "4 mm"}).id, timeout=120)
        assert done.state == "succeeded", done.error
        assert done.result["usable"] == "yes" and done.result["interfaces"]["count"] == 1
        mesh_id = done.result["mesh_id"]
        info = service.call("mesh.info", {"mesh_id": mesh_id})
        assert info.counts.nodes == done.result["counts"]["nodes"] and chars(info) < MCP_CHARS
        assert service.call("mesh.quality", {"mesh_id": mesh_id}).certified
        assert mesh_id in [m.mesh_id for m in service.call("mesh.list", {}).meshes]
        # an error of the mesher arrives with its code, place and next step
        failed = service.wait(service.submit("mesh.generate", {"geometry_id": shop.ids["tube_half_mm"], **CROSSING}).id, timeout=120)
        assert failed.state == "failed" and failed.error["code"] == "surface_mesh_intersects"
        assert failed.error["details"]["places"][0]["position_m"] and "wall_thickness" in failed.error["hint"]
        # cancelling ends the worker and the mesher below it
        slow = service.submit("mesh.generate", {"geometry_id": shop.ids["l_bracket"], "fidelity": "custom", "size": "0.45 mm"})
        end = time.monotonic() + 60
        while time.monotonic() < end and not [e for e in service.events(slow.id) if e.kind == "progress"]:
            time.sleep(0.05)
        service.cancel(slow.id)
        assert service.wait(slow.id, timeout=30).state == "cancelled"
        assert service.call("mesh.delete", {"mesh_id": mesh_id}).deleted
