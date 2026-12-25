"""The render helper process: the same pictures and errors as in this process, and no way for it to hang or outlive the engine."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import pytest

pytest.importorskip("vtkmodules")
pytest.importorskip("PIL")
if sys.platform != "win32":
    pytest.skip("the helper sits in a Windows job object", allow_module_level=True)

from fea.core.errors import InputError, JobCancelled, ToolMissingError  # noqa: E402
from fea.core.study import StudySpec, resolve_study  # noqa: E402
from fea.core.testing import box_mesh  # noqa: E402
from fea.viz import helper, wire  # noqa: E402
from fea.viz.info import Camera, RenderInfo  # noqa: E402

SRC = Path(helper.__file__).resolve().parents[2]
SMALL = (320, 240)
VARIES = {"path", "seconds", "timings"}


@pytest.fixture(scope="module")
def mesh():
    return box_mesh((0.2, 0.04, 0.02), (8, 4, 2))


@pytest.fixture(scope="module")
def shared():
    """One running helper for the tests that do not stop it."""
    h = helper.RenderHelper()
    yield h
    h.close()


@pytest.fixture
def own():
    h = helper.RenderHelper()
    yield h
    h.close()


def picture(h: helper.RenderHelper, mesh, path, **options) -> RenderInfo:
    return h.call("render_field", (mesh, mesh.nodes[:, 0] * 1e9, path), {"title": "t", "unit": "Pa", "size": SMALL, **options})


def slow(mesh, folder) -> tuple:
    """A request that takes a minute: a long animation."""
    return "render_mode_frames", (mesh, mesh.nodes, folder), {"n_frames": 2000, "size": (1600, 1200)}


def wait_until(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited in vain"
        time.sleep(0.02)


# ------------------------------------------------------------------------------------ same as here
def test_every_kind_of_picture_is_the_same_in_the_helper(shared, mesh, tmp_path):
    study = resolve_study(StudySpec.model_validate({
        "name": "check", "type": "static", "materials": [{"material": "steel"}], "supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
        "loads": [{"kind": "force", "faces": {"by": "id", "ids": [6]}, "vector": [0, 0, -1000]}]}), lambda s: sorted(s.ids), lambda s: [1])
    x = mesh.nodes[:, 0]
    camera = Camera(position=(1.0, -1.0, 1.0), focal_point=(0.1, 0.02, 0.01), view_up=(0.0, 0.0, 1.0), parallel_scale=0.1)
    requests = {
        "render_field": ((mesh, x), {"title": "t", "field": "stress.von_mises", "displacement": mesh.nodes * 1e-3, "view": camera, "size": SMALL, "value_range": (0.0, 0.1)}),
        "render_views": ((mesh, x.astype(np.float32)), {"title": "t", "unit": "m", "clip": {"origin": [0.1, 0, 0], "normal": (1, 0, 0)}, "size": SMALL}),
        "render_vectors": ((mesh, mesh.nodes), {"title": "t", "unit": "N", "size": SMALL, "faces": [1, 2]}),
        "render_faces": ((mesh,), {"size": SMALL}),
        "render_face_sheet": ((mesh,), {"size": SMALL, "face_ids": np.array([1, 4])}),
        "highlight_faces": ((mesh, [1, 6]), {"size": SMALL, "caption": "these?"}),
        "render_setup": ((mesh, study), {"size": SMALL, "view": "auto"}),
        "render_mesh": ((mesh,), {"size": SMALL, "quality": np.linspace(0, 1, mesh.n_tets)}),
    }
    assert {*requests, "render_mode_frames", "render_step_frames", "choose_views", "export_vtu"} == set(helper.PICTURE_FUNCTIONS)
    for name, (args, options) in requests.items():
        there, here = tmp_path / "there.png", tmp_path / "here.png"
        position = 2 if name in ("render_field", "render_views", "render_vectors", "highlight_faces", "render_setup") else 1
        got = shared.call(name, (*args[:position], there, *args[position:]), options)
        want = helper.run_picture(name, *args[:position], here, *args[position:], **options)
        assert isinstance(got, RenderInfo) and got.model_dump(exclude=VARIES) == want.model_dump(exclude=VARIES), name
        assert there.read_bytes() == here.read_bytes(), name
    assert shared.call("choose_views", (mesh, [1])) == helper.run_picture("choose_views", mesh, [1])
    assert shared.starts == 1


def test_a_mesh_is_sent_once(shared, mesh, tmp_path):
    picture(shared, mesh, tmp_path / "a.png")
    process = shared._process
    message, block, _ = helper._request(process, 99, "render_field", (mesh, mesh.nodes[:, 0]), {})
    block.close()
    assert not message["keep"] and len(message["arrays"]) == 1  # only the values
    others = [box_mesh((1, 1, 1), (k, 1, 1)) for k in range(1, 1 + helper.KEPT_MESHES)]
    for other in others:
        picture(shared, other, tmp_path / "a.png")
    held = [ref() for _, ref in process.sent]
    assert len(held) == helper.KEPT_MESHES and mesh not in held  # the oldest was dropped
    assert picture(shared, mesh, tmp_path / "a.png").data_range == pytest.approx((0.0, 0.2e9))  # and is sent again


def test_errors_are_the_same_kind(shared, mesh, tmp_path):
    with pytest.raises(InputError) as e:
        shared.call("render_field", (mesh, mesh.nodes[:3, 0], tmp_path / "a.png"), {"title": "t", "unit": "Pa"})
    assert e.value.code == "bad_field_shape"
    with pytest.raises(TypeError):
        shared.call("render_field", (mesh,), {"no_such_option": 1})
    with pytest.raises(TypeError, match="cannot be sent"):
        shared.call("render_mode_frames", (mesh, mesh.nodes, tmp_path), {"on_frame": print})
    assert shared.starts == 1  # none of them cost the process
    with pytest.raises(InputError):
        helper.run_picture("system", "whoami")


def test_values_travel_unchanged():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    value = {"a": a.T, "b": (1, 2.5, None, True), "c": {3: "x"}, "p": Path("x/y"), "n": np.float64(0.5), "i": np.int64(4), "e": np.zeros((0, 3)), "$": 1}
    arrays: list = []
    text = json.dumps(wire.pack(value, arrays))
    block, where = wire.place(arrays)
    try:
        back = wire.unpack(json.loads(text), wire.take(block.name, where))
    finally:
        block.close()
    assert np.array_equal(back.pop("a"), a.T) and back.pop("e").shape == (0, 3)
    del value["a"], value["e"]
    assert back == value and isinstance(back["b"], tuple)


def test_nothing_holds_the_arrays_after_a_request():
    """Without a run of the garbage collector: a cycle here once kept the arrays of every picture alive."""
    a = np.zeros(1000)
    ref = weakref.ref(a)
    gc.disable()
    try:
        arrays: list = []
        packed = wire.pack({"x": [a]}, arrays)
        wire.unpack(packed, arrays)
        del arrays, a
        assert ref() is None
    finally:
        gc.enable()


# ------------------------------------------------------------------------------------- where it runs
def test_only_a_service_thread_uses_the_helper(mesh, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(helper._HELPER, "call", lambda name, *a, **k: called.append(name))
    go = lambda: helper.run_picture("render_mesh", mesh, tmp_path / "a.png", size=SMALL)  # noqa: E731
    assert go().kind == "mesh" and not called
    with ThreadPoolExecutor(1, thread_name_prefix="fea-job") as pool:
        assert pool.submit(go).result().kind == "mesh" and not called
    with ThreadPoolExecutor(1, thread_name_prefix="fea-call") as pool:
        pool.submit(go).result()
    assert called == ["render_mesh"]


def test_the_helper_may_not_use_the_compute_card():
    env = helper._environment()
    assert env["FEA_GPU_DEVICE"] == "none" and env["OMP_NUM_THREADS"] == str(helper.HELPER_THREADS)


# ----------------------------------------------------------------------------------- when things go wrong
def test_killed_in_the_middle_of_a_picture(own, mesh, tmp_path):
    with ThreadPoolExecutor(1) as pool:
        work = pool.submit(own.call, *slow(mesh, tmp_path / "f"))
        wait_until(lambda: list((tmp_path / "f").glob("frame_*.png")))
        victims = own.pids
        began = time.perf_counter()
        for pid in victims:
            if psutil.Process(pid).name() == "python.exe":
                psutil.Process(pid).kill()
        with pytest.raises(ToolMissingError) as e:
            work.result(timeout=20)
    assert e.value.code == "render_helper_lost" and "render_mode_frames" in e.value.message and "again" in e.value.hint
    assert time.perf_counter() - began < 5.0
    assert picture(own, mesh, tmp_path / "a.png").kind == "field" and own.starts == 2  # the next one works


def test_one_that_died_between_pictures_is_replaced_without_a_word(own, mesh, tmp_path):
    picture(own, mesh, tmp_path / "a.png")
    process = own._process
    process.job.terminate()
    process.popen.wait(10)
    assert picture(own, mesh, tmp_path / "a.png").kind == "field" and own.starts == 2
    # and when that is noticed only while writing to it
    own._process.job.terminate()
    own._process.popen.wait(10)
    own._process.alive = lambda: True
    assert picture(own, mesh, tmp_path / "a.png").kind == "field" and own.starts == 3


def test_a_picture_that_takes_too_long_is_stopped(own, mesh, tmp_path):
    picture(own, mesh, tmp_path / "a.png")
    pids = own.pids
    name, args, kwargs = slow(mesh, tmp_path / "f")
    began = time.perf_counter()
    with pytest.raises(ToolMissingError) as e:
        own.call(name, args, kwargs, timeout=0.5)
    assert e.value.code == "render_timeout" and time.perf_counter() - began < 5.0
    wait_until(lambda: not any(psutil.pid_exists(p) for p in pids))
    assert picture(own, mesh, tmp_path / "a.png").kind == "field"


def test_a_cancel_stops_it_at_once(own, mesh, tmp_path):
    picture(own, mesh, tmp_path / "a.png")
    asked = time.perf_counter() + 0.4

    def check() -> None:
        if time.perf_counter() > asked:
            raise JobCancelled("stop")

    with pytest.raises(JobCancelled):
        own.call(*slow(mesh, tmp_path / "f"), check_cancelled=check)
    assert time.perf_counter() - asked < 2.0
    assert picture(own, mesh, tmp_path / "a.png").kind == "field" and own.starts == 2


def test_requests_wait_in_line_up_to_a_limit(own, mesh, tmp_path):
    picture(own, mesh, tmp_path / "a.png")
    order: list[int] = []

    def ask(k: int) -> None:
        picture(own, mesh, tmp_path / f"{k}.png")
        order.append(k)

    stop = threading.Event()

    def check() -> None:
        if stop.is_set():
            raise JobCancelled("stop")

    with ThreadPoolExecutor(6) as pool:
        first = pool.submit(own.call, *slow(mesh, tmp_path / "f"), check_cancelled=check)
        wait_until(lambda: len(own._waiting) == 1)
        own.queue_wait = 0.3
        with pytest.raises(ToolMissingError) as e:
            picture(own, mesh, tmp_path / "late.png")
        assert e.value.code == "render_busy" and not first.done()
        own.queue_wait = 60.0
        waiting = []
        for k in range(4):
            waiting.append(pool.submit(ask, k))
            wait_until(lambda k=k: len(own._waiting) == k + 2)
        stop.set()  # the long one goes; the others follow in the order they came
        with pytest.raises(JobCancelled):
            first.result(timeout=20)
        for w in waiting:
            w.result(timeout=60)
    assert order == [0, 1, 2, 3] and not own._waiting


_ENGINE = """
import sys, time
sys.path.insert(0, sys.argv[1])
from fea.core.testing import box_mesh
from fea.viz import helper
m = box_mesh((1, 1, 1), (1, 1, 1))
helper._HELPER.call("render_field", (m, m.nodes[:, 0], sys.argv[2]), {"title": "t", "unit": "m", "size": (128, 96)})
print(*helper._HELPER.pids, "|", *sorted({n.partition(".")[0] for n in sys.modules} & {"vtk", "vtkmodules", "pyvista"}), flush=True)
if sys.argv[3] == "hold":
    time.sleep(600)
"""


@pytest.mark.parametrize("end", ["hold", "exit"])
def test_it_never_outlives_the_engine(tmp_path, end):
    engine = subprocess.Popen([sys.executable, "-c", _ENGINE, str(SRC), str(tmp_path / "p.png"), end], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        pids, _, heavy = engine.stdout.readline().partition("|")
        pids = [int(p) for p in pids.split()]
        assert len(pids) >= 2 and not heavy.strip()
        if end == "hold":  # killed hard, launcher and interpreter
            assert all(psutil.pid_exists(p) for p in pids)
            for process in [*psutil.Process(engine.pid).children(), psutil.Process(engine.pid)]:
                if process.pid not in pids:
                    process.kill()
        wait_until(lambda: not any(psutil.pid_exists(p) for p in pids))
        if end == "exit":
            assert engine.wait(20) == 0
            assert "Traceback" not in engine.stderr.read()  # the handle of the job is still open when the helper is stopped
    finally:
        engine.kill()
        engine.wait(10)
        engine.stdout.close()
        engine.stderr.close()
