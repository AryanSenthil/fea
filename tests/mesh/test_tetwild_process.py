"""The fTetWild worker process: where it writes, how it stops, how it fails, what crosses the boundary."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

pytest.importorskip("pytetwild")

from fea.core.errors import InputError, JobCancelled, MeshError, SelectionError, ToolMissingError
from fea.core.mesh import Mesh
from fea.core.study import MeshRecipe
from fea.engine.affinity import Lane
from fea.mesh import tetwild, tetwild_worker
from fea.mesh.surface import Tessellation
from fea.mesh.tetwild import generate_mesh_tetwild

SRC = Path(tetwild.__file__).resolve().parents[2]
#: How long a killed process may still be listed by Windows, s.
GONE_WITHIN = 5.0

_V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * 0.02
_T = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
               [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
_F = np.repeat(np.arange(1, 7), 2)


def cube(open_top: bool = False) -> Tessellation:
    keep = _F != 2 if open_top else np.ones(12, bool)
    return Tessellation(_V, _T[keep], _F[keep], n_faces=6)


def two_cubes() -> Tessellation:
    return Tessellation(np.vstack([_V, _V + [0.05, 0, 0]]), np.vstack([_T, _T + 8]), np.concatenate([_F, _F + 6]),
                        body_faces=[np.arange(1, 7), np.arange(7, 13)], body_volume_cad=np.array([8e-6, 8e-6]))


QUICK = MeshRecipe(size=0.01, deterministic=False)
#: Takes minutes: long enough to be stopped in the middle.
LONG = MeshRecipe(size=0.0004, deterministic=False)


def _gone(pid: int) -> bool:
    end = time.monotonic() + GONE_WITHIN
    while psutil.pid_exists(pid) and time.monotonic() < end:
        time.sleep(0.02)
    return not psutil.pid_exists(pid)


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A current folder of its own; after the test nothing may have been written to it."""
    cwd = tmp_path / "current"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    yield tmp_path / "work"
    assert list(cwd.iterdir()) == []


# ------------------------------------------------------------------------------- files
def test_a_run_leaves_nothing_behind(here):
    mesh = generate_mesh_tetwild(cube(), QUICK, workdir=here)
    mesh.validate()
    assert mesh.corner_volumes().sum() == pytest.approx(8e-6, rel=1e-2)
    assert list(here.iterdir()) == [] and "run_folder" not in mesh.meta


def test_kept_files_and_what_the_worker_loaded(here):
    mesh = generate_mesh_tetwild(cube(), QUICK, workdir=here, keep_files=True)
    folder = Path(mesh.meta["run_folder"])
    assert folder.parent == here.resolve()
    names = {p.name for p in folder.iterdir()}
    assert {"job.json", "surface.h5", "mesh.h5", "report.json", "worker.log", "__tracked_surface.stl"} <= names
    loaded = json.loads((folder / "report.json").read_text())["loaded"]
    assert "pytetwild" in loaded
    assert "OCP" not in loaded and "gmsh" not in loaded  # never both in one process; the worker needs neither
    assert Mesh.load(folder / "mesh.h5").content_hash() == mesh.content_hash()


def test_the_caller_does_not_load_the_binary():
    code = f"""
        import sys
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        from test_tetwild_process import QUICK, cube
        for name in [n for n in sys.modules if n.split(".")[0] in ("pytetwild", "pyvista", "vtkmodules")]:
            del sys.modules[name]  # importorskip above loaded them
        from fea.mesh.tetwild import generate_mesh_tetwild
        generate_mesh_tetwild(cube(), QUICK)
        print("LOADED", [n for n in ("pytetwild", "pyvista", "vtkmodules", "OCP", "gmsh") if n in sys.modules])
    """
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    assert "LOADED []" in out.stdout, out.stdout + out.stderr


def test_a_surface_survives_the_file(tmp_path):
    full = two_cubes()
    full.face_area_cad, full.deflection, full.meta = np.full(12, 4e-4), 1e-5, {"note": "x"}
    for tess in (full, cube(open_top=True)):
        tetwild_worker.write_surface(tmp_path / "s.h5", tess)
        back = tetwild_worker.read_surface(tmp_path / "s.h5")
        for name in ("vertices", "triangles", "tri_face", "face_area_cad", "body_volume_cad"):
            a, b = getattr(tess, name), getattr(back, name)
            assert (a is None and b is None) or (np.array_equal(a, b) and a.dtype == b.dtype), name
        for name in ("body_faces", "body_face_signs"):
            assert len(getattr(tess, name)) == len(getattr(back, name))
            assert all(np.array_equal(a, b) for a, b in zip(getattr(tess, name), getattr(back, name), strict=True))
        assert (tess.n_faces, tess.deflection, tess.welded, tess.meta) == (back.n_faces, back.deflection, back.welded, back.meta)


# ---------------------------------------------------------------- what comes back
def test_warnings_and_body_tables_cross_the_boundary(here, caplog):
    mesh = generate_mesh_tetwild(cube(open_top=True), QUICK, workdir=here, keep_files=True)
    stored = Mesh.load(Path(mesh.meta["run_folder"]) / "mesh.h5").meta["warnings"]
    assert any("invented surface" in w for w in stored)  # an open box was closed by the mesher
    assert mesh.meta["warnings"] == stored
    assert set(stored) <= set(caplog.messages) and set(stored) <= set(mesh.meta["assumptions"])
    bodies = generate_mesh_tetwild(two_cubes(), QUICK, workdir=here).meta["bodies"]
    for table in ("tets_per_body", "volume_per_body_m3", "cad_volume_per_body_m3"):
        assert list(bodies[table]) == [1, 2]  # numbers, not the text JSON makes of them


def test_progress_is_monotone_and_complete(here):
    seen = []
    generate_mesh_tetwild(cube(), QUICK, workdir=here, progress=lambda f, m: seen.append((f, m)))
    fractions = [f for f, _ in seen]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert any("running fTetWild" in m for _, m in seen)


def test_threads_come_from_the_recipe_then_the_lane(here):
    lane = Lane(index=0, group=0, mask=0b1111, cores=(0, 1), numa_node=0, threads=3)
    assert generate_mesh_tetwild(cube(), QUICK, workdir=here, lane=lane).meta["threads"] == 3
    recipe = QUICK.model_copy(update={"threads": 2})
    assert generate_mesh_tetwild(cube(), recipe, workdir=here, lane=lane).meta["threads"] == 2


# --------------------------------------------------------------------------- stopping
def _cancel_event():
    event = threading.Event()
    return event, event.set


def _cancel_flag():
    asked = []
    return (lambda: bool(asked)), (lambda: asked.append(1))


def _cancel_raising():
    asked = []

    def check():
        if asked:
            raise JobCancelled("the job was cancelled")

    return check, (lambda: asked.append(1))


@pytest.mark.parametrize("make", [_cancel_event, _cancel_flag, _cancel_raising])
def test_cancel_kills_the_worker(here, make):
    cancel, ask = make()
    asked_at = []

    def progress(fraction, message):
        if message == "running fTetWild":
            time.sleep(0.3)  # into the native call
            ask()
            asked_at.append(time.monotonic())

    with pytest.raises(JobCancelled) as info:
        generate_mesh_tetwild(cube(), LONG, workdir=here, cancel=cancel, progress=progress)
    assert time.monotonic() - asked_at[0] < 5.0
    assert info.value.details["stage"] == "running fTetWild" and _gone(info.value.details["pid"])
    assert list(here.iterdir()) == []


def test_timeout_kills_the_worker(here):
    t0 = time.monotonic()
    with pytest.raises(MeshError) as info:
        generate_mesh_tetwild(cube(), LONG, workdir=here, timeout=2.5)
    assert info.value.code == "mesh_timeout" and 2.4 < time.monotonic() - t0 < 10.0
    assert _gone(info.value.details["pid"]) and list(here.iterdir()) == []
    with pytest.raises(InputError):
        generate_mesh_tetwild(cube(), QUICK, timeout=0)


def test_an_error_in_the_callers_progress_function_stops_the_worker(here):
    others = {p.pid for p in psutil.Process().children(recursive=True)}  # left running by other tests of the session
    children = []

    def progress(fraction, message):
        if message == "running fTetWild":
            children.extend(p.pid for p in psutil.Process().children(recursive=True) if p.pid not in others)
            raise RuntimeError("the screen went away")

    with pytest.raises(RuntimeError, match="screen"):
        generate_mesh_tetwild(cube(), LONG, workdir=here, progress=progress)
    assert children and all(_gone(pid) for pid in children) and list(here.iterdir()) == []


def test_the_worker_dies_with_its_parent(tmp_path):
    code = f"""
        import os, sys, psutil
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        from test_tetwild_process import LONG, cube
        from fea.mesh.tetwild import generate_mesh_tetwild
        def progress(fraction, message):
            if message == "running fTetWild":
                print("PIDS", *[p.pid for p in psutil.Process().children(recursive=True)], flush=True)
                os._exit(7)  # no cleanup code runs
        generate_mesh_tetwild(cube(), LONG, workdir={str(tmp_path)!r}, progress=progress)
    """
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    line = next((x for x in out.stdout.splitlines() if x.startswith("PIDS")), None)
    assert out.returncode == 7 and line, out.stdout + out.stderr
    pids = [int(x) for x in line.split()[1:]]
    assert pids and all(_gone(pid) for pid in pids)


# ---------------------------------------------------------------------------- failing
def test_a_memory_limit_is_reported_as_such(here):
    with pytest.raises(MeshError) as info:
        generate_mesh_tetwild(cube(), LONG, workdir=here, memory_limit_bytes=400 * 2**20)
    assert info.value.code == "mesh_out_of_memory" and "0.391 GiB" in info.value.message
    assert list(here.iterdir()) == []


def _fake_worker(monkeypatch, tmp_path, body: str) -> None:
    path = tmp_path / "fake_worker.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    monkeypatch.setattr(tetwild, "WORKER_PATH", path)


def test_a_native_crash_is_an_error_with_the_last_output(here, tmp_path, monkeypatch):
    _fake_worker(monkeypatch, tmp_path, """
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8003)
        print("about to fall over", flush=True)
        ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), 0xC0000005)
    """)
    with pytest.raises(MeshError) as info:
        generate_mesh_tetwild(cube(), QUICK, workdir=here)
    assert info.value.code == "worker_crashed" and "0xc0000005, access violation" in info.value.message
    assert "about to fall over" in info.value.details["log"] and list(here.iterdir()) == []


@pytest.mark.parametrize("error", [SelectionError("no such face", code="unresolved_selector", hint="look again"),
                                   MeshError("fTetWild failed: x", code="tetwild_failed", details={"n": 3})])
def test_an_engine_error_in_the_worker_comes_back_as_itself(here, tmp_path, monkeypatch, error):
    report = json.dumps({"ok": False, "error": tetwild_worker._describe(error)})
    _fake_worker(monkeypatch, tmp_path, f"""
        import pathlib, sys
        (pathlib.Path(sys.argv[1]).parent / "report.json").write_text({report!r})
        sys.exit(1)
    """)
    with pytest.raises(type(error)) as info:
        generate_mesh_tetwild(cube(), QUICK, workdir=here)
    assert type(info.value) is type(error)
    assert (info.value.code, info.value.message, info.value.hint) == (error.code, error.message, error.hint)
    assert error.details.items() <= info.value.details.items()


def test_a_real_failure_inside_the_worker_is_typed(here):
    flat = Tessellation(np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0.0]]), np.array([[0, 1, 2]]), [1])
    with pytest.raises(MeshError) as info:
        generate_mesh_tetwild(flat, QUICK, workdir=here, keep_files=True)
    assert info.value.code in ("tetwild_empty", "tetwild_failed")
    assert (Path(info.value.details["run_folder"]) / "worker.log").is_file()


def test_unexpected_and_missing_library_errors_keep_their_cause(monkeypatch):
    try:
        raise KeyError("size_m")
    except KeyError as exc:
        data = tetwild_worker._describe(exc)
    assert data["type"] == "MeshError" and "KeyError" in data["message"] and "Traceback" in data["details"]["traceback"]
    assert tetwild_worker._describe(MemoryError())["code"] == "mesh_out_of_memory"
    monkeypatch.setitem(sys.modules, "pytetwild", None)
    with pytest.raises(ToolMissingError):
        tetwild._pytetwild()


# ------------------------------------------------------------------------------ inputs
@pytest.mark.parametrize("update", [{"size": 0.0}, {"size": -0.001}])
def test_a_size_that_is_not_positive_is_refused(here, update):
    with pytest.raises(InputError, match="positive"):
        generate_mesh_tetwild(cube(), MeshRecipe(**update), workdir=here)


def test_a_body_without_triangles_gets_no_elements():
    """It used to get a box around the origin, and every element whose centroid fell in it."""
    tess = Tessellation(_V - 0.01, _T, _F, n_faces=7, body_faces=[np.arange(1, 7), np.array([7])])
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]) * 1e-4
    body, stats = tetwild._assign_bodies(points, np.array([[0, 1, 2, 3]]), tess, 1e-3, None)
    assert body.tolist() == [1] and stats["tets_per_body"] == {1: 1, 2: 0} and stats["winding_evaluations"] == 0


def test_a_first_body_without_triangles_does_not_stop_the_run():
    tess = Tessellation(_V, _T, _F, n_faces=7, body_faces=[np.array([7]), np.arange(1, 7)])
    assert not tetwild._coincident_copies(tess, 1e-5).any()
