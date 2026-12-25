"""``mesh.generate`` runs a crashed fTetWild once more, says so in the mesh record, and tries no other failure again."""

from __future__ import annotations

import json
import re
import textwrap
from types import SimpleNamespace

import pytest

pytest.importorskip("OCP")
pytest.importorskip("pytetwild")

import test_gmsh_parts as parts  # noqa: E402

import fea.commands._meshmake as make  # noqa: E402
from fea.core.errors import JobCancelled, MeshError  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.core.workspace import Workspace  # noqa: E402
from fea.engine.registry import LocalContext  # noqa: E402
from fea.mesh import tetwild, tetwild_worker  # noqa: E402
from fea.mesh.recipes import resolve_recipe  # noqa: E402

RECIPE = MeshRecipe(size=0.012, elements_per_circle=0, curved=False)
CRASH = "ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), 0xC0000005)"


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """A fake worker that counts its runs: ``plan(n)`` is the Python line of run n (the last one repeats); "real" is the true worker."""
    count, script, plans = tmp_path / "runs.txt", tmp_path / "fake_worker.py", tmp_path / "plans.json"
    script.write_text(textwrap.dedent(f"""
        import ctypes, json, pathlib, runpy, sys, time
        ctypes.windll.kernel32.SetErrorMode(0x8003)
        count, plans = pathlib.Path({str(count)!r}), json.loads(pathlib.Path({str(plans)!r}).read_text())
        n = len(count.read_text()) if count.exists() else 0
        count.write_text("x" * (n + 1))
        print("fake run", n + 1, flush=True)
        plan = plans[min(n, len(plans) - 1)]
        if plan == "real":
            sys.path.insert(0, {str(tetwild.WORKER_PATH.parents[2])!r})
            runpy.run_path({str(tetwild.WORKER_PATH)!r}, run_name="__main__")
        exec(plan)
    """), encoding="utf-8")
    monkeypatch.setattr(tetwild, "WORKER_PATH", script)
    ws, model = Workspace(tmp_path / "ws").ensure(), parts.model("box")

    def run(*steps: str, timeout: float | None = None, reuse: bool = True, ctx=None):
        plans.write_text(json.dumps(steps), encoding="utf-8")
        return make.run_tetwild(ctx or LocalContext(ws), model, RECIPE, resolve_recipe(model, RECIPE), envelope=None, timeout=timeout, reuse=reuse, start=0.1)

    return SimpleNamespace(ws=ws, model=model, run=run, runs=lambda: len(count.read_text()) if count.exists() else 0)


def reported(error: MeshError) -> str:
    """The line of a worker that reports ``error``, as the real one does, and ends."""
    text = json.dumps({"ok": False, "error": tetwild_worker._describe(error)})
    return f"(pathlib.Path(sys.argv[1]).parent / 'report.json').write_text({text!r}); sys.exit(1)"


def test_a_crash_is_tried_once_more_and_the_record_says_so(shop):
    ctx = LocalContext(shop.ws)
    mesh, reused = shop.run(CRASH, "real", ctx=ctx)
    assert shop.runs() == 2 and not reused and mesh.n_tets > 0
    record = json.loads((shop.ws.mesh_dir(mesh.meta["mesh_id"]) / "mesh.json").read_text(encoding="utf-8"))["meta"]
    crash, = record["crashed_attempts"]
    assert crash["exit_code"] == 0xC0000005 and "access violation" in crash["message"] and "fake run 1" in crash["log_end"]
    told = record["resolved"]["notes"][0]  # what mesh.generate lists under 'choices'
    assert "crashed" in told and "run once more" in told
    assert not any("crash" in w for w in record["warnings"])  # a warning would say that the mesh is not the CAD part
    fractions = [f for f, _ in ctx.events if f is not None]
    assert fractions == sorted(fractions) and any("crashed; running it once more" in m for _, m in ctx.events)
    again, reused = shop.run(CRASH)
    assert reused and shop.runs() == 2 and again.meta["mesh_id"] == mesh.meta["mesh_id"]


def test_a_run_without_a_crash_has_no_such_note(shop):
    mesh, _ = shop.run("real")
    assert shop.runs() == 1 and "crashed_attempts" not in mesh.meta and not any("crash" in n for n in mesh.meta["resolved"]["notes"])


def test_a_second_crash_is_reported_and_there_is_no_third_run(shop):
    with pytest.raises(MeshError) as e:
        shop.run(CRASH)
    assert shop.runs() == 2 and e.value.code == "worker_crashed" and "0xc0000005, access violation" in e.value.message
    assert "fake run 2" in e.value.details["log"] and "fake run 1" in e.value.details["crashed_attempts"][0]["log_end"]
    assert not list((shop.ws.root / "meshes").glob("*/mesh.json")) and not list((shop.ws.root / "runs").iterdir())
    told = make.explain(e.value, shop.model, resolve_recipe(shop.model, RECIPE), mesher="ftetwild", timeout=None)
    assert told.code == "worker_crashed" and told.message == e.value.message and len(told.details["crashed_attempts"]) == 1
    both = make.both_failed(MeshError("folded", code="invalid_elements"), told)
    assert len(both.details["ftetwild_error"]["crashed_attempts"]) == 1


@pytest.mark.parametrize("code", ["tetwild_failed", "tetwild_empty", "mesh_out_of_memory", "tetwild_worker_error"])
def test_a_failure_that_was_reported_is_not_tried_again(shop, code):
    with pytest.raises(MeshError) as e:
        shop.run(reported(MeshError("told by the worker", code=code)))
    assert shop.runs() == 1 and e.value.code == code and "crashed_attempts" not in e.value.details


def test_a_timeout_is_not_tried_again(shop):
    with pytest.raises(MeshError) as e:
        shop.run("time.sleep(60)", timeout=2.0)
    assert shop.runs() == 1 and e.value.code == "mesh_timeout"


def test_a_worker_that_had_to_be_killed_after_its_last_output_did_not_crash():
    assert not tetwild.worker_crashed(MeshError("it did not end", code="worker_crashed", details={"pid": 1}))
    assert tetwild.worker_crashed(MeshError("it crashed", code="worker_crashed", details={"exit_code": 3}))


def test_another_failure_of_the_second_run_is_that_failure_with_the_crash_in_its_details(shop):
    with pytest.raises(MeshError) as e:
        shop.run(CRASH, reported(MeshError("told by the worker", code="tetwild_empty")))
    assert shop.runs() == 2 and e.value.code == "tetwild_empty" and len(e.value.details["crashed_attempts"]) == 1


def test_no_second_run_without_time_for_it(shop):
    with pytest.raises(MeshError) as e:
        shop.run(CRASH, "real", timeout=make.MIN_FALLBACK_SECONDS)
    assert shop.runs() == 1 and e.value.code == "worker_crashed"


def test_the_second_run_gets_the_time_that_is_left(shop, monkeypatch):
    given = []

    def crash(*args, timeout, **options):
        given.append(timeout)
        raise MeshError("it crashed", code="worker_crashed", details={"exit_code": 3, "log": []})

    monkeypatch.setattr(tetwild, "generate_mesh_tetwild", crash)
    with pytest.raises(MeshError):
        shop.run("real", timeout=100.0)
    assert len(given) == 2 and given[0] == 100.0 and 90.0 < given[1] < 100.0


def test_a_cancelled_job_does_not_start_the_second_run(shop):
    class Cancelled(LocalContext):
        def check_cancelled(self) -> None:
            if any("fake" in m for _, m in self.events):
                raise JobCancelled("the job was cancelled")

    ctx, line = Cancelled(shop.ws), tetwild_worker.PROTOCOL_PREFIX + json.dumps({"fraction": 0.1, "message": "fake"})
    with pytest.raises(JobCancelled):
        shop.run(f"print({line!r}, flush=True); {CRASH}", "real", ctx=ctx)
    assert shop.runs() == 1


def test_a_second_run_out_of_time_tells_of_the_crash_and_of_the_time_that_was_asked_for(shop):
    """The message named the seconds that were left (7.82488 s of 12 s) and said nothing of the crash."""
    with pytest.raises(MeshError) as e:
        shop.run(f"time.sleep(1); {CRASH}", "time.sleep(60)", timeout=8.0)
    error = e.value
    assert shop.runs() == 2 and error.code == "mesh_timeout" and error.hint and len(error.details["crashed_attempts"]) == 1
    seconds = re.fullmatch(r"meshing did not finish within 8 s: the first run of fTetWild crashed after (\d+\.\d) s, "
                           r"and the second had only the remaining (\d+\.\d) s \(stopped during '.+'\)", error.message)
    assert seconds and float(seconds[1]) >= 1.0 and abs(float(seconds[1]) + float(seconds[2]) - 8.0) < 0.11, error.message
    told = make.explain(error, shop.model, resolve_recipe(shop.model, RECIPE), mesher="ftetwild", timeout=8.0)
    assert told.message == error.message and "timeout=16" in told.hint
