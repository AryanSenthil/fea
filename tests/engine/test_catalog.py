"""The catalog: schema, jobs, events, artifacts, and behaviour under concurrent writers."""

import sqlite3
import subprocess
import sys
import threading
import time

import pytest
from test_worker_commands import worker_env

from fea.core.errors import FeaError, InputError, NotFoundError
from fea.engine import store
from fea.engine.store import Catalog


@pytest.fixture
def catalog(workspace):
    cat = Catalog(workspace)
    yield cat
    cat.close()


def test_schema_is_wal_and_versioned(catalog, workspace):
    catalog.count_jobs()  # opens the file
    raw = sqlite3.connect(workspace.catalog_path)
    try:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert raw.execute("PRAGMA user_version").fetchone()[0] == store.SCHEMA_VERSION
        tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"jobs", "job_events", "artifacts"} <= tables
    finally:
        raw.close()


def test_job_round_trip_and_listing(catalog):
    args = {"seconds": 0.5, "nested": {"list": [1, 2.5, "x"], "none": None}}
    job, created = catalog.create_job("study.run", args)
    assert created and job.state == "queued" and job.args == args and job.lane is None and job.created
    assert catalog.get_job(job.id) == job
    others = [catalog.create_job("mesh.build", {"i": i})[0] for i in range(3)]
    listed = catalog.list_jobs()
    assert [j.id for j in listed] == [o.id for o in reversed(others)] + [job.id]  # newest first
    assert [j.id for j in catalog.list_jobs(limit=2)] == [others[2].id, others[1].id]
    assert catalog.claim_job(others[0].id, "cpu-0").state == "running"
    assert [j.id for j in catalog.list_jobs(state="running")] == [others[0].id]
    assert catalog.count_jobs() == {"queued": 3, "running": 1}
    with pytest.raises(NotFoundError):
        catalog.get_job("job_missing")
    with pytest.raises(NotFoundError):
        catalog.events("job_missing")


def test_idempotency_key_returns_the_same_job(catalog):
    first, created = catalog.create_job("study.run", {"a": 1}, idempotency_key="key-1")
    again, created_again = catalog.create_job("study.run", {"a": 2}, idempotency_key="key-1")
    assert created and not created_again and again.id == first.id and again.args == {"a": 1}
    assert catalog.create_job("study.run", {}, idempotency_key="key-2")[0].id != first.id
    assert catalog.create_job("study.run", {})[0].id != catalog.create_job("study.run", {})[0].id  # no key, no dedup

    results = []
    barrier = threading.Barrier(8)

    def racer():
        barrier.wait()
        results.append(catalog.create_job("study.run", {}, idempotency_key="race"))

    threads = [threading.Thread(target=racer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({job.id for job, _ in results}) == 1 and sum(created for _, created in results) == 1
    with pytest.raises(sqlite3.IntegrityError):  # the database itself refuses a second row with the key
        catalog._write(lambda conn: conn.execute(
            "INSERT INTO jobs (id, command, args, state, created, idempotency_key) VALUES ('x', 'c', '{}', 'queued', 't', 'race')"))


def test_queue_is_first_in_first_out_per_lane_kind(catalog):
    a = catalog.create_job("c", {}, lane_kind="cpu")[0]
    b = catalog.create_job("c", {}, lane_kind="gpu")[0]
    c = catalog.create_job("c", {}, lane_kind="cpu")[0]
    assert catalog.next_queued("cpu") == a.id and catalog.next_queued("gpu") == b.id
    first = catalog.claim_next("cpu", "cpu-0")
    assert first.id == a.id and first.state == "running" and first.lane == "cpu-0" and first.started
    assert catalog.claim_next("cpu", "cpu-1").id == c.id
    assert catalog.claim_next("cpu", "cpu-0") is None and catalog.next_queued("cpu") is None
    assert catalog.claim_next("gpu", "gpu-1").id == b.id
    assert catalog.claim_job(a.id, "cpu-3") is None  # already running: a second claim does nothing
    assert catalog.get_job(a.id).lane == "cpu-0"


def test_events_are_ordered_without_gaps(catalog):
    job = catalog.create_job("c", {})[0]
    catalog.claim_job(job.id, "cpu-0")

    def writer(tag):
        for i in range(50):
            assert catalog.add_event(job.id, "log", f"{tag}-{i}")

    threads = [threading.Thread(target=writer, args=(tag,)) for tag in "abcd"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    events = catalog.events(job.id)
    assert [e.seq for e in events] == list(range(1, 203))  # queued, running, 200 log events
    for tag in "abcd":  # each writer's own events stay in its order
        mine = [e.message for e in events if e.message.startswith(tag)]
        assert mine == [f"{tag}-{i}" for i in range(50)]
    assert [e.seq for e in catalog.events(job.id, after=200)] == [201, 202]
    assert catalog.get_job(job.id, with_events=True).events == events and catalog.get_job(job.id).events == []


def test_progress_updates_the_job_row(catalog):
    job = catalog.create_job("c", {})[0]
    catalog.claim_job(job.id, "cpu-0")
    catalog.add_events(job.id, [("t1", "progress", 0.25, "meshing"), ("t2", "log", None, "note"), ("t3", "progress", 1.7, "solving")])
    row = catalog.get_job(job.id, with_events=True)
    assert row.progress == 1.0 and row.message == "solving"  # clipped to 0..1
    assert [(e.kind, e.fraction, e.message, e.time) for e in row.events[2:]] == [
        ("progress", 0.25, "meshing", "t1"), ("log", None, "note", "t2"), ("progress", 1.0, "solving", "t3")]
    catalog.add_event(job.id, "progress", "unknown", float("nan"))
    assert catalog.get_job(job.id).progress is None
    catalog.add_event(job.id, "progress", "negative", -3)
    assert catalog.get_job(job.id).progress == 0.0


def test_a_job_finishes_once_and_the_state_event_is_last(catalog):
    job = catalog.create_job("c", {})[0]
    catalog.claim_job(job.id, "cpu-0")
    assert catalog.finish_job(job.id, "succeeded", result={"x": [1, 2]}, events=[("t", "progress", 0.9, "almost")])
    assert not catalog.finish_job(job.id, "failed", error={"code": "late"})  # the first final state wins
    assert not catalog.add_event(job.id, "log", "too late")  # dropped
    done = catalog.get_job(job.id, with_events=True)
    assert done.state == "succeeded" and done.result == {"x": [1, 2]} and done.error is None
    assert done.progress == 1.0 and done.finished and done.done
    assert [(e.kind, e.message) for e in done.events] == [
        ("state", "queued"), ("state", "running"), ("progress", "almost"), ("state", "succeeded")]
    failed = catalog.create_job("c", {})[0]
    assert catalog.finish_job(failed.id, "failed", error={"code": "mesh_error", "message": "m"})
    assert catalog.get_job(failed.id).error == {"code": "mesh_error", "message": "m"}
    with pytest.raises(InputError):
        catalog.finish_job(job.id, "running")
    with pytest.raises(NotFoundError):
        catalog.finish_job("job_missing", "failed")


def test_cancel_request(catalog):
    queued = catalog.create_job("c", {})[0]
    assert not catalog.cancel_requested(queued.id)
    cancelled = catalog.request_cancel(queued.id)
    assert cancelled.state == "cancelled" and cancelled.finished and catalog.cancel_requested(queued.id)
    assert catalog.claim_next("cpu", "cpu-0") is None  # a cancelled job never starts

    running = catalog.create_job("c", {})[0]
    catalog.claim_job(running.id, "cpu-0")
    assert catalog.request_cancel(running.id).state == "running"  # the worker has to stop first
    assert catalog.cancel_requested(running.id) and catalog.runtime(running.id)["cancel_requested"]
    catalog.request_cancel(running.id)
    assert [e.message for e in catalog.events(running.id)].count("cancel requested") == 1
    catalog.finish_job(running.id, "succeeded")
    assert catalog.request_cancel(running.id).state == "succeeded"  # too late: nothing changes
    with pytest.raises(NotFoundError):
        catalog.request_cancel("job_missing")
    assert not catalog.cancel_requested("job_missing")


def test_runtime_facts(catalog):
    job = catalog.create_job("c", {}, lane_kind="gpu")[0]
    catalog.claim_job(job.id, "gpu-1")
    catalog.set_runtime(job.id, pid=11, worker_pid=22)
    facts = catalog.runtime(job.id)
    assert (facts["pid"], facts["worker_pid"], facts["lane"], facts["lane_kind"], facts["handler_started"]) == (11, 22, "gpu-1", "gpu", None)
    assert [row["id"] for row in catalog.running_jobs()] == [job.id]
    with pytest.raises(InputError):
        catalog.set_runtime(job.id, state="succeeded")


def test_artifacts(catalog, workspace):
    geometry = catalog.put_artifact("geometry", name="bracket", path=workspace.geometry_dir("geo_1"), meta={"faces": 12})
    assert geometry.id.startswith("geometry_") and geometry.path == "geometry/geo_1" and geometry.meta == {"faces": 12}
    assert catalog.artifact_path(geometry) == workspace.root / "geometry" / "geo_1"
    mesh = catalog.put_artifact("mesh", id="mesh_abc", name="2 mm", path="meshes/mesh_abc", parents=[geometry.id], meta={"nodes": 100})
    study = catalog.put_artifact("study", parents=[geometry.id, mesh.id])
    result = catalog.put_artifact("result", parents=[study.id], path=workspace.root.parent / "elsewhere")
    assert result.path == str(workspace.root.parent / "elsewhere")  # outside the workspace: kept absolute
    assert catalog.get_artifact("mesh_abc") == mesh
    assert [a.id for a in catalog.list_artifacts()] == [result.id, study.id, mesh.id, geometry.id]  # newest first
    assert [a.id for a in catalog.list_artifacts("mesh")] == ["mesh_abc"]
    assert {a.id for a in catalog.list_artifacts(parent=geometry.id)} == {"mesh_abc", study.id}
    assert [a.id for a in catalog.list_artifacts("study", parent=mesh.id)] == [study.id]
    assert len(catalog.list_artifacts(limit=2)) == 2

    again = catalog.put_artifact("mesh", id="mesh_abc", name="2 mm, refined", meta={"nodes": 400})
    assert again.created == mesh.created and again.name == "2 mm, refined" and again.meta == {"nodes": 400} and again.parents == []
    assert len(catalog.list_artifacts("mesh")) == 1
    with pytest.raises(InputError):
        catalog.put_artifact("result", id="mesh_abc")  # an id keeps its kind
    with pytest.raises(InputError):
        catalog.put_artifact("render")
    with pytest.raises(InputError):
        catalog.list_artifacts("render")
    with pytest.raises(NotFoundError):
        catalog.get_artifact("mesh_missing")


def test_numpy_values_are_stored_as_numbers_not_as_text(catalog, workspace):
    """A count that reached the catalog as a NumPy integer came back as the text "42"."""
    np = pytest.importorskip("numpy")
    values = {"count": np.int64(42), "ratio": np.float32(0.5), "ids": np.arange(3), "ok": np.bool_(True),
              "where": workspace.root, "pair": (1, 2), "nested": [{"n": np.uint8(7)}]}
    plain = {"count": 42, "ratio": 0.5, "ids": [0, 1, 2], "ok": True, "where": str(workspace.root), "pair": [1, 2], "nested": [{"n": 7}]}

    def same(stored):
        assert stored == plain
        assert type(stored["count"]) is int and type(stored["ratio"]) is float and stored["ok"] is True
        assert type(stored["nested"][0]["n"]) is int and all(type(i) is int for i in stored["ids"])

    job = catalog.create_job("c", values)[0]
    same(job.args)
    catalog.claim_job(job.id, "cpu-0")
    assert catalog.finish_job(job.id, "failed", error={"code": "bad", "message": "m", "details": values})
    same(catalog.get_job(job.id).error["details"])
    other = catalog.create_job("c", {})[0]
    catalog.claim_job(other.id, "cpu-0")
    assert catalog.finish_job(other.id, "succeeded", result=values)
    same(catalog.get_job(other.id).result)
    mesh = catalog.put_artifact("mesh", meta=values)
    same(mesh.meta)
    same(catalog.get_artifact(mesh.id).meta)  # and the same after reading it back


def test_an_artifact_id_that_is_not_a_plain_name_is_refused(catalog):
    """The workspace builds folder names from ids, so the catalog takes no id that could point somewhere else."""
    for bad in ("a/b", "..\\x", "..", "C:evil", "mesh_abc.", " mesh"):
        with pytest.raises(InputError) as refused:
            catalog.put_artifact("mesh", id=bad)
        assert refused.value.code == "bad_id"
    assert catalog.list_artifacts() == []
    assert catalog.put_artifact("mesh", id="mesh_abc").id == "mesh_abc" and catalog.put_artifact("mesh", id="").id.startswith("mesh_")


def test_an_artifact_record_can_be_deleted(catalog, workspace):
    geometry = catalog.put_artifact("geometry", name="bracket", path=workspace.geometry_dir("geo_1"))
    folder = catalog.artifact_path(geometry)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "shape.brep").write_text("solid")
    mesh = catalog.put_artifact("mesh", parents=[geometry.id])
    assert catalog.delete_artifact(geometry.id) is True
    with pytest.raises(NotFoundError):
        catalog.get_artifact(geometry.id)
    assert [a.id for a in catalog.list_artifacts()] == [mesh.id] and catalog.list_artifacts("geometry") == []
    assert catalog.get_artifact(mesh.id).parents == [geometry.id]  # what it was made from stays on record
    assert (folder / "shape.brep").is_file()  # only the record goes; the files are the caller's
    assert catalog.delete_artifact(geometry.id) is False and catalog.delete_artifact("mesh_missing") is False
    again = catalog.put_artifact("geometry", id=geometry.id, name="bracket, again")  # the id is free again
    assert again.name == "bracket, again" and again.created >= geometry.created


def test_idempotency_key_rules(catalog):
    first, created = catalog.create_job("solve", {"n": 1}, idempotency_key="k1")
    assert created and catalog.create_job("solve", {"n": 2}, idempotency_key="k1") == (first, False)
    with pytest.raises(InputError) as reused:
        catalog.create_job("mesh", {}, idempotency_key="k1")
    assert reused.value.code == "idempotency_key_reused" and reused.value.details == {"command": "solve", "job_id": first.id}
    for bad in ("", " \t", "k" * 256):
        with pytest.raises(InputError):
            catalog.create_job("solve", {}, idempotency_key=bad)
    assert catalog.count_jobs()["queued"] == 1
    assert catalog.create_job("solve", {}, idempotency_key="k" * 255)[1] is True
    assert len({catalog.create_job("solve", {})[0].id for _ in range(3)}) == 3  # no key: a new job each time


def test_queue_order_with_a_job_that_takes_every_lane(catalog):
    a = catalog.create_job("c", {})[0]
    g = catalog.create_job("c", {}, lane_kind="gpu")[0]
    x = catalog.create_job("c", {}, exclusive=True)[0]
    b = catalog.create_job("c", {})[0]
    assert catalog.oldest_queued()["id"] == a.id and catalog.oldest_queued(exclusive=True)["id"] == x.id
    barrier = catalog.oldest_queued(exclusive=True)
    assert barrier == {"id": x.id, "seq": catalog.runtime(x.id)["seq"], "lane_kind": "cpu", "exclusive": 1}
    assert catalog.next_queued("cpu", before=barrier["seq"]) == a.id and catalog.next_queued("gpu", before=barrier["seq"]) == g.id
    assert catalog.claim_next("cpu", "cpu-0", before=barrier["seq"]).id == a.id
    assert catalog.next_queued("cpu", before=barrier["seq"]) is None  # b was submitted after it: it waits
    assert catalog.claim_next("cpu", "cpu-0", before=barrier["seq"]) is None
    assert catalog.next_queued("cpu") == x.id  # without the bound the queue is first in, first out
    assert catalog.claim_next("gpu", "gpu-0", before=barrier["seq"]).id == g.id
    assert catalog.oldest_queued()["id"] == x.id and catalog.claim_job(x.id, "all").lane == "all"
    assert catalog.oldest_queued(exclusive=True) is None and catalog.claim_next("cpu", "cpu-0").id == b.id
    assert catalog.oldest_queued() is None


def test_migration_hook(workspace, monkeypatch):
    now = store.SCHEMA_VERSION
    with Catalog(workspace) as cat:
        job = cat.create_job("c", {})[0]

    def add_priority(conn):
        conn.execute("ALTER TABLE jobs ADD COLUMN priority INTEGER NOT NULL DEFAULT 0")

    monkeypatch.setattr(store, "SCHEMA_VERSION", now + 1)
    monkeypatch.setitem(store.MIGRATIONS, now, add_priority)
    with Catalog(workspace) as cat:
        assert cat.get_job(job.id).state == "queued"  # data survives the upgrade
        assert cat._read("SELECT priority FROM jobs")[0]["priority"] == 0
        assert cat._read("PRAGMA user_version")[0][0] == now + 1

    monkeypatch.setattr(store, "SCHEMA_VERSION", now)  # an older engine meets the newer file
    with Catalog(workspace) as cat, pytest.raises(FeaError) as info:
        cat.count_jobs()
    assert info.value.code == "catalog_too_new"

    monkeypatch.setattr(store, "SCHEMA_VERSION", now + 2)  # a version bump without its migration is refused, and rolled back
    with Catalog(workspace) as cat, pytest.raises(FeaError):
        cat.count_jobs()
    raw = sqlite3.connect(workspace.catalog_path)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == now + 1
    raw.close()


def test_a_version_1_catalog_gains_the_exclusive_column(workspace):
    """A workspace written before jobs could be exclusive opens, keeps its jobs, and can queue an exclusive one."""
    with Catalog(workspace) as cat:
        old = cat.create_job("c", {"n": 1}, idempotency_key="kept")[0]
    raw = sqlite3.connect(workspace.catalog_path)
    for column in ("exclusive", "time_limit_s", "memory_limit_bytes"):
        raw.execute(f"ALTER TABLE jobs DROP COLUMN {column}")  # the table as version 1 had it
    raw.execute("PRAGMA user_version = 1")
    raw.commit()
    assert "exclusive" not in {row[1] for row in raw.execute("PRAGMA table_info(jobs)")}
    raw.close()
    assert store.SCHEMA_VERSION == 3 and set(store.MIGRATIONS) == {1, 2}
    with Catalog(workspace) as cat:
        assert cat._read("PRAGMA user_version")[0][0] == 3
        assert cat.runtime(old.id)["time_limit_s"] is None and cat.runtime(old.id)["memory_limit_bytes"] is None
        assert cat.get_job(old.id) == old and cat.create_job("c", {"n": 1}, idempotency_key="kept") == (old, False)
        assert cat.oldest_queued(exclusive=True) is None and cat.oldest_queued()["id"] == old.id
        whole = cat.create_job("c", {}, exclusive=True)[0]
        assert cat.oldest_queued(exclusive=True)["id"] == whole.id
        assert [row["exclusive"] for row in cat._read("SELECT exclusive FROM jobs ORDER BY seq")] == [0, 1]


def test_a_reader_does_not_block_a_writer(catalog, workspace):
    job = catalog.create_job("c", {})[0]
    reader = sqlite3.connect(workspace.catalog_path, isolation_level=None)
    try:
        reader.execute("BEGIN")
        assert reader.execute("SELECT COUNT(*) FROM job_events").fetchone()[0] == 1  # a read snapshot is now open
        start = time.perf_counter()
        for i in range(20):
            catalog.add_event(job.id, "log", str(i))
        assert time.perf_counter() - start < 2.0  # nowhere near the 30 s busy timeout
        assert reader.execute("SELECT COUNT(*) FROM job_events").fetchone()[0] == 1  # the reader keeps its snapshot
        reader.execute("COMMIT")
        assert reader.execute("SELECT COUNT(*) FROM job_events").fetchone()[0] == 21
    finally:
        reader.close()


def test_connections_are_per_thread_and_closed(workspace):
    cat = Catalog(workspace)
    job = cat.create_job("c", {})[0]
    seen = {}

    def other():
        seen["conn"] = cat._conn()
        seen["job"] = cat.get_job(job.id)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert seen["conn"] is not cat._conn() and seen["job"].id == job.id
    cat.close()
    with pytest.raises(sqlite3.ProgrammingError):
        seen["conn"].execute("SELECT 1")  # closed, although its thread is gone
    assert cat.get_job(job.id).id == job.id  # reopens on demand
    cat.close()


_WRITER = """
import sys, time
from fea.core.workspace import Workspace
from fea.engine.store import Catalog
cat = Catalog(Workspace(sys.argv[1]))
start = time.perf_counter()
for i in range(int(sys.argv[3])):
    cat.add_event(sys.argv[2], "log", f"process {i}")
print(time.perf_counter() - start)
"""


def test_no_database_is_locked_under_load(workspace):
    """Two threads and a second process write events to one job while a third thread reads: no error, nothing lost."""
    cat = Catalog(workspace)
    job = cat.create_job("c", {})[0]
    cat.claim_job(job.id, "cpu-0")
    n_thread, n_process = 400, 400
    errors, reads = [], [0]
    stop = threading.Event()

    def writer(tag):
        try:
            for i in range(n_thread):
                cat.add_event(job.id, "log", f"{tag} {i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            last = 0
            while not stop.is_set():
                events = cat.events(job.id, after=last)
                assert [e.seq for e in events] == list(range(last + 1, last + 1 + len(events)))
                last += len(events)
                cat.get_job(job.id)
                cat.list_jobs(limit=5)
                reads[0] += 3
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    process = subprocess.Popen(
        [sys.executable, "-c", _WRITER, str(workspace.root), job.id, str(n_process)],
        env=worker_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    threads = [threading.Thread(target=writer, args=(tag,)) for tag in ("a", "b")] + [threading.Thread(target=reader)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads[:2]:
        t.join()
    out, err = process.communicate(timeout=120)
    elapsed = time.perf_counter() - start
    stop.set()
    threads[2].join()
    assert process.returncode == 0, err
    assert not errors, errors
    assert "locked" not in err
    events = cat.events(job.id)
    assert len(events) == 2 + 2 * n_thread + n_process
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    for tag, n in (("a", n_thread), ("b", n_thread), ("process", n_process)):
        assert [e.message for e in events if e.message.startswith(tag + " ")] == [f"{tag} {i}" for i in range(n)]
    rate = (2 * n_thread + n_process) / elapsed
    print(f"\ncatalog under load: {rate:.0f} event writes/s from 3 writers, {reads[0] / elapsed:.0f} reads/s alongside")
    assert rate > 100  # a floor far below what was measured; a lock storm would fall under it
    cat.close()
