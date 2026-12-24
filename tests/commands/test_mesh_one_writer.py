"""Two identical new ``mesh.generate`` jobs at once: both succeed, the mesher runs once, and a record that is being read can be written."""

from __future__ import annotations

import sys
import threading
import time

import pytest
from mesh_shop import make_shop

from fea.commands import _meshio as store

SIZE = "3.37 mm"  # a size that no other test of this module has stored


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return make_shop(tmp_path_factory.mktemp("one_writer"), ("l_bracket",))


def test_two_identical_new_mesh_jobs_at_once_both_succeed(shop):
    """Through the real engine service, each job in a worker process of its own. One of two such jobs ended with internal_error
    (PermissionError in os.replace) in one pair of six; now the second waits for the first and returns its mesh."""
    from fea.engine.scheduler import make_lanes
    from fea.engine.service import EngineService

    args = {"geometry_id": shop.ids["l_bracket"], "fidelity": "custom", "size": SIZE}
    with EngineService(shop.ws, lanes=make_lanes(2, 4, pin=False)) as service:
        jobs = [service.submit("mesh.generate", dict(args)) for _ in range(2)]
        assert jobs[0].id != jobs[1].id
        done = [service.wait(job.id, timeout=180) for job in jobs]
    assert [d.state for d in done] == ["succeeded", "succeeded"], [d.error for d in done]
    assert done[0].result["mesh_id"] == done[1].result["mesh_id"] and done[0].result["counts"] == done[1].result["counts"]
    assert sorted(d.result["reused"] for d in done) == [False, True]  # the mesher ran once
    assert store.open_mesh(shop.ws, done[0].result["mesh_id"]).report  # and the report beside the mesh is whole


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to replace a file that is open")
def test_a_record_is_written_while_another_program_reads_it(tmp_path):
    path = tmp_path / "mesh.json"
    path.write_text("{}", encoding="utf-8")
    reader = open(path, encoding="utf-8")  # noqa: SIM115 - held open on purpose
    threading.Timer(4 * store.REPLACE_DELAY_S, reader.close).start()
    began = time.monotonic()
    store.write_json(path, {"written": True})  # PermissionError before
    assert time.monotonic() - began >= 3 * store.REPLACE_DELAY_S and path.read_text(encoding="utf-8").replace("\n", "").replace(" ", "") == '{"written":true}'
    assert [p.name for p in tmp_path.iterdir()] == ["mesh.json"]  # no temporary file is left
