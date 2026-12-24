"""One writer per mesh id: two identical requests at once make the mesh once, and the second is answered from the store.

Before, both ran the mesher and wrote the same folder; on Windows the second ``os.replace`` of ``mesh.json`` could fail
with PermissionError, which ended one of two identical ``mesh.generate`` jobs with an internal error.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402

from fea.core.errors import JobCancelled, MeshError  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.mesh import generate as gen  # noqa: E402
from fea.mesh.generate import generate_mesh, one_writer  # noqa: E402

SAFETY_TIMEOUT = 120.0  # so a lock that is never given back fails the test instead of hanging it

_HOLD = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from fea.mesh.generate import one_writer
with one_writer(Path(sys.argv[2])):
    print("held", flush=True)
    sys.stdin.readline()
"""


def test_two_identical_requests_at_once_make_one_mesh(workspace, monkeypatch):
    model, recipe = parts.model("plate"), MeshRecipe(size=0.004)
    real, workers = gen._run_worker, []

    def counted(*args, **kwargs):
        workers.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(gen, "_run_worker", counted)
    together, made, errors, said = threading.Barrier(2), {}, [], {"a": [], "b": []}

    def ask(name: str) -> None:
        try:
            together.wait(timeout=30)
            made[name] = generate_mesh(model, recipe, workspace=workspace, progress=lambda fraction, message: said[name].append(message))
        except BaseException as exc:  # noqa: BLE001 - whatever it is, the test must see it
            errors.append(exc)

    threads = [threading.Thread(target=ask, args=(name,)) for name in said]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=SAFETY_TIMEOUT)
    assert not errors and not any(t.is_alive() for t in threads), errors
    assert len(workers) == 1  # the mesher ran once
    assert sorted(m.meta["from_cache"] for m in made.values()) == [False, True]
    assert made["a"].meta["mesh_id"] == made["b"].meta["mesh_id"] and made["a"].content_hash() == made["b"].content_hash()
    second = next(name for name, m in made.items() if m.meta["from_cache"])
    assert said[second][0] == "waiting for another job that is making the same mesh" and said[second][-1] == "mesh loaded from the cache"
    if sys.platform == "win32":  # nothing is left beside the mesh folders
        assert not list((workspace.root / "meshes").glob(".*.lock"))


def test_the_lock_holds_between_processes_and_ends_with_its_process(workspace):
    folder = workspace.mesh_dir("mesh_000000000000")
    src = str(Path(gen.__file__).resolve().parents[2])
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, src, str(folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        assert holder.stdout.readline().strip() == "held"
        began = time.monotonic()
        with pytest.raises(MeshError) as timed_out, one_writer(folder, timeout=0.5):
            pass
        assert timed_out.value.code == "mesh_timeout" and 0.5 <= time.monotonic() - began < 5.0
        stop = threading.Event()
        stop.set()
        with pytest.raises(JobCancelled), one_writer(folder, cancel=stop):
            pass
        waiting: list[bool] = []

        def wait_for_it() -> None:
            with one_writer(folder, timeout=SAFETY_TIMEOUT) as waited:
                waiting.append(waited)

        second = threading.Thread(target=wait_for_it)
        second.start()
        time.sleep(3 * gen.WRITER_POLL_SECONDS)
        assert waiting == []  # still waiting for the other process
        holder.stdin.write("\n")
        holder.stdin.flush()
        second.join(timeout=30)
        assert waiting == [True]
    finally:
        holder.kill()
        holder.wait(timeout=30)
    with one_writer(folder, timeout=5.0) as waited:  # a holder that died holds nothing
        assert waited is False
    assert not folder.exists()  # the lock lies beside the folder and makes none
