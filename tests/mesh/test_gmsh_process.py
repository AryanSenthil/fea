"""The Gmsh worker as a process: determinism, cancel, timeout, broken input, the cache, progress, entry points."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402

from fea.core.errors import JobCancelled, MeshError  # noqa: E402
from fea.core.mesh import Mesh  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.mesh import generate as gen  # noqa: E402
from fea.mesh.generate import generate_mesh  # noqa: E402
from fea.mesh.recipes import resolve_recipe  # noqa: E402

SMALL = {"size": 0.003}  # about 10 thousand tetrahedra on the plate
# About 1.9 million tetrahedra on the plate: more than 10 s of work, so the worker is surely busy when it is stopped.
LONG = {"size": 0.0005}
STOP_WITHIN = 5.0  # seconds from the stop request to generate_mesh returning with the worker gone
SAFETY_TIMEOUT = 90.0  # so a broken cancel fails the test instead of hanging it
WORKER_ALLOWED_IMPORTS = {"numpy", "h5py", "gmsh"} | set(sys.stdlib_module_names)


def gone(pids: list[int]) -> bool:
    """True when none of these worker processes is still alive."""
    for pid in pids:
        try:
            if any("gmsh_worker" in part for part in psutil.Process(pid).cmdline()):
                return False
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return True


class Watch:
    """A progress callback that notes the worker's pids and says when meshing has reached a fraction."""

    def __init__(self, stop_at: float):
        self.stop_at = stop_at
        self.events: list[tuple[float, str]] = []
        self.pids: list[int] = []
        self.reached: float | None = None

    def __call__(self, fraction: float, message: str) -> None:
        self.events.append((fraction, message))
        if not self.pids:
            self.pids = parts.worker_processes()
        if self.reached is None and fraction >= self.stop_at:
            self.reached = time.perf_counter()


# ------------------------------------------------------------------ determinism
def test_same_recipe_gives_the_same_mesh_for_any_thread_count():
    """Deterministic mode (the default): Mesh.MaxNumThreads3D = 1; General.NumThreads, the 1D/2D meshers and the
    second-order pass use ``threads``. Two runs, and runs with 1, 8 and 16 threads, give identical arrays."""
    model = parts.model("plate")
    first = generate_mesh(model, MeshRecipe(**SMALL))
    again = generate_mesh(model, MeshRecipe(**SMALL))
    assert first.meta["from_cache"] is False and again.meta["from_cache"] is False  # no workspace: really meshed twice
    assert first.content_hash() == again.content_hash()
    assert np.array_equal(first.nodes, again.nodes) and np.array_equal(first.tets, again.tets)
    hashes = {first.content_hash()}
    for threads in (1, 16):
        mesh = generate_mesh(model, MeshRecipe(threads=threads, **SMALL))
        assert mesh.meta["resolved"]["threads"] == threads and mesh.meta["resolved"]["threads_3d"] == 1
        assert mesh.meta["gmsh_options"]["General.NumThreads"] == threads
        assert mesh.meta["gmsh_options"]["Mesh.MaxNumThreads3D"] == 1
        assert mesh.meta["gmsh_options"]["order_2_threads"] == threads
        hashes.add(mesh.content_hash())
        assert mesh.meta["mesh_id"] == first.meta["mesh_id"]  # so they also share one cache entry
    assert len(hashes) == 1
    free = resolve_recipe(model, MeshRecipe(deterministic=False, threads=8, **SMALL))
    assert free.threads_3d == 8
    assert gen.mesh_id_for(model, free) != first.meta["mesh_id"]


# ------------------------------------------------------------ cancel and timeout
def test_cancel_kills_the_worker_and_leaves_no_process():
    watch = Watch(stop_at=0.4)  # 0.4 = the volume mesher has started
    with pytest.raises(JobCancelled) as err:
        generate_mesh(parts.model("plate"), MeshRecipe(**LONG), cancel=lambda: watch.reached is not None,
                      progress=watch, timeout=SAFETY_TIMEOUT)
    stopped = time.perf_counter()
    assert watch.pids, "the worker was never seen running"
    assert gone(watch.pids) and parts.worker_processes() == []
    assert stopped - watch.reached < STOP_WITHIN
    assert err.value.details["stage"] in ("mesh_3d", "order_2")


def test_cancel_accepts_an_event_and_a_function_that_raises():
    model = parts.model("plate")
    event, watch = threading.Event(), Watch(stop_at=2.0)
    timer = threading.Timer(0.6, event.set)
    timer.start()
    try:
        with pytest.raises(JobCancelled):
            generate_mesh(model, MeshRecipe(**LONG), cancel=event, progress=watch, timeout=SAFETY_TIMEOUT)
    finally:
        timer.cancel()
    assert watch.pids and gone(watch.pids)

    started = time.perf_counter()

    def check_cancelled() -> None:  # the shape of JobContext.check_cancelled
        if time.perf_counter() - started > 0.6:
            raise JobCancelled("stop")

    watch = Watch(stop_at=2.0)
    with pytest.raises(JobCancelled):
        generate_mesh(model, MeshRecipe(**LONG), cancel=check_cancelled, progress=watch, timeout=SAFETY_TIMEOUT)
    assert watch.pids and gone(watch.pids)


def test_timeout_kills_the_worker_and_says_where_it_was():
    watch = Watch(stop_at=2.0)
    started = time.perf_counter()
    with pytest.raises(MeshError) as err:
        generate_mesh(parts.model("plate"), MeshRecipe(**LONG), timeout=1.0, progress=watch)
    assert time.perf_counter() - started < 1.0 + STOP_WITHIN
    assert err.value.code == "mesh_timeout" and "1 s" in err.value.message
    assert err.value.details["log"] and err.value.hint
    assert watch.pids and gone(watch.pids) and parts.worker_processes() == []


def test_an_error_in_the_progress_callback_still_stops_the_worker():
    seen: list[int] = []

    def progress(fraction: float, message: str) -> None:
        if fraction >= 0.14:
            seen.extend(parts.worker_processes())
            raise RuntimeError("the caller went away")

    with pytest.raises(RuntimeError, match="went away"):
        generate_mesh(parts.model("plate"), MeshRecipe(**LONG), progress=progress, timeout=SAFETY_TIMEOUT)
    assert seen and gone(seen)


def test_the_worker_stops_by_itself_when_its_parent_dies(tmp_path):
    model = parts.model("plate")
    report, out = tmp_path / "report.json", tmp_path / "raw.h5"
    # A middle process starts the worker, tells us the worker's pids, and exits without stopping it.
    middle = (
        "import json, os, subprocess, sys, time, psutil\n"
        "job = json.load(open(sys.argv[1]))\n"
        "job['parent_pid'] = os.getpid()\n"
        "json.dump(job, open(sys.argv[1], 'w'))\n"
        "p = subprocess.Popen([sys.executable, '-I', '-u', sys.argv[2], sys.argv[1]], stdin=subprocess.DEVNULL,\n"
        "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "time.sleep(1.5)\n"
        "pids = [p.pid] + [c.pid for c in psutil.Process(p.pid).children(recursive=True)]\n"
        "print(json.dumps({'pids': pids, 'running': p.poll() is None}))\n"
        "sys.stdout.flush()\n"
        "os._exit(0)\n"
    )
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(gen._job(model, resolve_recipe(model, MeshRecipe(**LONG)), out, report)), encoding="utf-8")
    done = subprocess.run([sys.executable, "-c", middle, str(job_path), str(gen.WORKER_PATH)], capture_output=True, text=True,
                          timeout=60, check=True)
    info = json.loads(done.stdout.strip().splitlines()[-1])
    assert info["running"], "the worker should still have been meshing when its parent left"
    deadline = time.monotonic() + STOP_WITHIN
    while not gone(info["pids"]) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert gone(info["pids"])
    assert not out.exists()  # it did not simply finish


# ------------------------------------------------------------------ broken input
def test_broken_input_gives_a_mesh_error_with_the_worker_log():
    box, plate = parts.model("box"), parts.model("plate")
    folder = parts.parts_dir()
    garbage = folder / "garbage.brep"
    garbage.write_text("this is not a brep file\n" * 20, encoding="utf-8")
    text = Path(plate.brep_path).read_text(encoding="utf-8")
    truncated = folder / "truncated.brep"
    truncated.write_text(text[: len(text) // 2], encoding="utf-8")
    cases = {
        "no_solid": box.model_copy(update={"brep_path": str(garbage)}),
        "brep_unreadable": plate.model_copy(update={"brep_path": str(truncated)}),
        "geometry_mismatch": box.model_copy(update={"brep_path": plate.brep_path}),  # a model of another part
    }
    for code, model in cases.items():
        with pytest.raises(MeshError) as err:
            generate_mesh(model, MeshRecipe(size=0.005))
        error = err.value
        assert error.code == code, (code, error.message)
        assert error.hint and error.message.startswith("meshing failed: ")
        log = error.details["log"]
        assert any("reading the .brep" in line for line in log) and any(code in line for line in log)
        json.dumps(error.to_dict())
    assert parts.worker_processes() == []

    with pytest.raises(MeshError) as err:
        generate_mesh(box.model_copy(update={"brep_path": str(folder / "missing.brep")}), MeshRecipe(size=0.005))
    assert err.value.code == "brep_missing"


def test_a_face_count_that_disagrees_with_the_model_is_refused():
    plate = parts.model("plate")
    fewer = plate.model_copy(update={"faces": plate.faces[:-1]})
    with pytest.raises(MeshError) as err:
        generate_mesh(fewer, MeshRecipe(size=0.005))
    assert err.value.code == "geometry_mismatch" and "7 faces" in err.value.message and "lists 6" in err.value.message


def test_a_failed_run_keeps_its_log_in_the_workspace(workspace):
    box = parts.model("box")
    garbage = parts.parts_dir() / "garbage_ws.brep"
    garbage.write_text("not a brep\n", encoding="utf-8")
    with pytest.raises(MeshError) as err:
        generate_mesh(box.model_copy(update={"brep_path": str(garbage)}), MeshRecipe(size=0.005), workspace=workspace)
    log_path = Path(err.value.details["log_path"])
    assert log_path.is_file() and "reading the .brep" in log_path.read_text(encoding="utf-8")


# ----------------------------------------------------------------------- cache
def test_workspace_saves_the_mesh_and_answers_the_same_request_from_the_cache(workspace):
    model = parts.model("box")
    recipe = MeshRecipe(size=0.005)
    mesh = generate_mesh(model, recipe, workspace=workspace)
    mesh_id = mesh.meta["mesh_id"]
    assert mesh_id == gen.mesh_id_for(model, resolve_recipe(model, recipe))
    folder = workspace.mesh_dir(mesh_id)
    assert {p.name for p in folder.iterdir()} == {"mesh.h5", "mesh.json", "gmsh.log"}
    summary = json.loads((folder / "mesh.json").read_text(encoding="utf-8"))
    assert summary["id"] == mesh_id and summary["content_hash"] == mesh.content_hash()
    assert summary["meta"]["resolved"]["size"] == 0.005
    assert "Done meshing 3D" in (folder / "gmsh.log").read_text(encoding="utf-8")
    loaded = Mesh.load(folder / "mesh.h5")
    loaded.validate()
    assert loaded.content_hash() == mesh.content_hash() and loaded.meta["mesh_id"] == mesh_id
    # the scratch folder of the run is gone
    assert not list(workspace.run_dir("probe").parent.glob("mesh_*"))

    events: list[tuple[float, str]] = []
    started = time.perf_counter()
    cached = generate_mesh(model, recipe, workspace=workspace, progress=lambda f, m: events.append((f, m)))
    assert time.perf_counter() - started < 0.5  # no worker was started
    assert cached.meta["from_cache"] is True and cached.content_hash() == mesh.content_hash()
    assert events == [(1.0, "mesh loaded from the cache")]

    fresh = generate_mesh(model, recipe, workspace=workspace, use_cache=False)
    assert fresh.meta["from_cache"] is False and fresh.content_hash() == mesh.content_hash()
    other = generate_mesh(model, MeshRecipe(size=0.006), workspace=workspace)
    assert other.meta["mesh_id"] != mesh_id and workspace.mesh_dir(other.meta["mesh_id"]).is_dir()


def test_a_stored_mesh_that_cannot_be_read_is_meshed_again(workspace):
    model, recipe = parts.model("box"), MeshRecipe(size=0.01)
    mesh = generate_mesh(model, recipe, workspace=workspace)
    folder = workspace.mesh_dir(mesh.meta["mesh_id"])
    file = folder / "mesh.h5"
    file.write_bytes(file.read_bytes()[: file.stat().st_size // 2])
    again = generate_mesh(model, recipe, workspace=workspace)
    assert again.meta["from_cache"] is False and "cannot be read" in again.meta["replaced_unreadable"]
    assert again.content_hash() == mesh.content_hash()
    third = generate_mesh(model, recipe, workspace=workspace)  # the file was replaced, and the record does not repeat the story
    assert third.meta["from_cache"] is True and "replaced_unreadable" not in third.meta
    assert "replaced_unreadable" not in (folder / "mesh.json").read_text(encoding="utf-8")


# -------------------------------------------------------------------- progress
def test_progress_follows_the_worker_and_never_goes_backwards():
    events: list[tuple[float, str]] = []
    generate_mesh(parts.model("plate"), MeshRecipe(**SMALL), progress=lambda f, m: events.append((f, m)))
    fractions = [f for f, _ in events]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert all(b >= a for a, b in zip(fractions, fractions[1:], strict=False))
    assert all(0.0 <= f <= 1.0 for f in fractions) and all(m for _, m in events)
    messages = " | ".join(m for _, m in events)
    for text in ("reading the .brep", "setting element sizes", "adding mid-edge nodes", "mesh ready"):
        assert text in messages, text
    assert len(events) >= 10


# ---------------------------------------------------------------- entry points
def _job_files(tmp_path: Path, model, **recipe) -> tuple[Path, Path, Path]:
    report, out, job_path = tmp_path / "report.json", tmp_path / "raw.h5", tmp_path / "job.json"
    job = gen._job(model, resolve_recipe(model, MeshRecipe(**recipe)), out, report)
    job.pop("parent_pid")
    job_path.write_text(json.dumps(job), encoding="utf-8")
    return job_path, report, out


def test_the_worker_runs_as_a_module_and_reports_versions_timings_and_counts(tmp_path):
    job_path, report_path, out = _job_files(tmp_path, parts.model("box"), size=0.005)
    done = subprocess.run([sys.executable, "-m", "fea.mesh.gmsh_worker", str(job_path)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-2000:]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["ok"] is True and out.is_file()
    assert "OCC version" in report["build_info"] and report["occ_version"].count(".") == 2
    assert report["gmsh_version"] and report["python_version"] and report["numpy_version"]
    assert report["counts"]["tets"] > 0 and report["counts"]["nodes"] > 0 and report["counts"]["surface_triangles"] > 0
    assert report["quality"]["min_det_jac"] > 0
    for stage in ("import", "mesh_1d", "mesh_2d", "mesh_3d", "order_2", "quality", "extract", "write"):
        assert report["timings"][stage] >= 0.0
    assert {s["faces"][0] for s in report["surfaces"]} == {1, 2, 3, 4, 5, 6}
    lines = [json.loads(line[len(gen.PROTOCOL_PREFIX):]) for line in done.stdout.splitlines() if line.startswith(gen.PROTOCOL_PREFIX)]
    assert lines[0]["stage"] == "start" and lines[0]["pid"] > 0 and lines[-1]["stage"] == "done"


def test_the_worker_refuses_to_run_in_a_process_that_holds_ocp(tmp_path):
    job_path, report_path, out = _job_files(tmp_path, parts.model("box"), size=0.005)
    code = ("import sys, types\n"
            "sys.modules['OCP'] = types.ModuleType('OCP')\n"
            "from fea.mesh.gmsh_worker import main\n"
            "raise SystemExit(main([sys.argv[1]]))\n")
    done = subprocess.run([sys.executable, "-c", code, str(job_path)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and not out.exists()
    assert json.loads(report_path.read_text(encoding="utf-8"))["error"]["code"] == "process_conflict"


def test_the_worker_imports_only_the_standard_library_numpy_h5py_and_gmsh():
    tree = ast.parse(gen.WORKER_PATH.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports in the worker"
            names.add((node.module or "").split(".")[0])
    assert names <= WORKER_ALLOWED_IMPORTS, names - WORKER_ALLOWED_IMPORTS
    assert {"gmsh", "numpy", "h5py"} <= names
