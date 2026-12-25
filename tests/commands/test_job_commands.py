"""job.remove and job.limit: what they delete, what they leave alone, and what they refuse."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from stored_results import checked

import fea.commands.jobs as jobs
from fea.core.errors import FeaError, InputError, NotFoundError
from fea.engine import limits
from fea.engine.registry import REGISTRY, LocalContext, call
from fea.engine.store import Catalog


@pytest.fixture
def catalog(workspace):
    with Catalog(workspace) as cat:
        yield cat


def _go(workspace, name, /, **args):
    return checked(call(name, args, LocalContext(workspace)))


def _finished(catalog, *, size=1000, state="succeeded", key=None):
    """A finished job with a folder that holds a log of ``size`` bytes and a file one folder down."""
    job = catalog.create_job("etest.sleep", {}, idempotency_key=key)[0]
    catalog.claim_next("cpu", "cpu-0")
    catalog.finish_job(job.id, state, error=None if state == "succeeded" else {"code": "x", "message": "x"})
    folder = catalog.workspace.run_dir(job.id)
    (folder / "deep").mkdir(parents=True)
    (folder / "worker.log").write_bytes(b"x" * size)
    (folder / "deep" / "more.bin").write_bytes(b"y" * 24)
    return job.id


def _junction(link, target):
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        os.symlink(target, link, target_is_directory=True)


# ------------------------------------------------------------------------------------- remove
def test_a_finished_job_goes_with_its_record_events_and_folder(workspace, catalog):
    gone, stays = _finished(catalog), _finished(catalog)
    out = _go(workspace, "job.remove", job_ids=[gone])
    assert out.removed == 1 and out.job_ids == [gone] and out.freed_bytes == 1024 and out.notes == []
    assert not workspace.run_dir(gone).exists() and (workspace.run_dir(stays) / "worker.log").is_file()
    assert sorted(p.name for p in (workspace.root / "runs").iterdir()) == [stays]  # nothing is left under another name
    with pytest.raises(NotFoundError):
        catalog.get_job(gone)
    assert catalog._read("SELECT COUNT(*) FROM job_events WHERE job_id = ?", (gone,))[0][0] == 0
    assert catalog.get_job(stays).state == "succeeded" and len(catalog.events(stays)) > 0


@pytest.mark.parametrize("running", [False, True])
def test_a_job_that_has_not_finished_is_refused_by_name_and_nothing_goes(workspace, catalog, running):
    done = _finished(catalog)
    live = catalog.create_job("etest.sleep", {})[0].id
    if running:
        catalog.claim_next("cpu", "cpu-0")
    with pytest.raises(InputError) as info:
        _go(workspace, "job.remove", job_ids=[done, live])
    assert info.value.code == "job_not_finished" and live in info.value.message and ("running" if running else "queued") in info.value.message
    assert done not in info.value.message
    assert catalog.get_job(done).done and (workspace.run_dir(done) / "worker.log").is_file() and catalog.get_job(live).id == live


def test_what_a_link_in_the_job_folder_points_to_stays(workspace, catalog, tmp_path):
    outside = tmp_path / "precious"
    (outside / "sub").mkdir(parents=True)
    (outside / "keep.txt").write_text("k" * 5000, encoding="ascii")
    (outside / "sub" / "keep2.txt").write_text("k", encoding="ascii")
    job = _finished(catalog)
    folder = workspace.run_dir(job)
    _junction(folder / "link", outside)
    _junction(folder / "deep" / "link", outside / "sub")
    os.link(outside / "keep.txt", folder / "same_file.txt")  # a second name of a file outside
    out = _go(workspace, "job.remove", job_ids=[job])
    assert out.freed_bytes == 1024  # neither the linked folders nor the shared file were counted
    assert not folder.exists() and list((workspace.root / "runs").iterdir()) == []
    assert (outside / "keep.txt").read_text(encoding="ascii") == "k" * 5000 and (outside / "sub" / "keep2.txt").is_file()


def test_a_job_folder_that_is_itself_a_link_loses_only_the_link(workspace, catalog, tmp_path):
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("k", encoding="ascii")
    job = _finished(catalog)
    folder = workspace.run_dir(job)
    folder.rename(tmp_path / "moved")
    _junction(folder, outside)
    out = _go(workspace, "job.remove", job_ids=[job])
    assert out.removed == 1 and out.freed_bytes == 0 and not os.path.lexists(folder)
    assert (outside / "keep.txt").is_file() and list((workspace.root / "runs").iterdir()) == []


def test_read_only_files_go_too(workspace, catalog):
    job = _finished(catalog)
    os.chmod(workspace.run_dir(job) / "worker.log", 0o444)
    assert _go(workspace, "job.remove", job_ids=[job]).freed_bytes == 1024
    assert list((workspace.root / "runs").iterdir()) == []


def test_a_read_only_file_outside_keeps_its_protection_when_the_job_holds_a_second_name_of_it(workspace, catalog, tmp_path):
    """The attribute is the file's and not the name's: clearing it to delete the name in the job folder cleared it outside too."""
    outside = tmp_path / "precious.txt"
    outside.write_text("keep", encoding="ascii")
    os.chmod(outside, 0o444)
    job = _finished(catalog)
    os.link(outside, workspace.run_dir(job) / "deep" / "same_file.txt")
    before = outside.stat()
    assert before.st_nlink == 2
    try:
        _go(workspace, "job.remove", job_ids=[job])
        after = outside.stat()
        assert list((workspace.root / "runs").iterdir()) == [] and outside.read_text(encoding="ascii") == "keep"
        assert after.st_nlink == 1 and after.st_mode == before.st_mode and not os.access(outside, os.W_OK)
        assert getattr(after, "st_file_attributes", 0) == getattr(before, "st_file_attributes", 0)
    finally:
        os.chmod(outside, 0o644)


@pytest.mark.skipif(sys.platform != "win32", reason="a read-only file is deleted like any other elsewhere")
def test_a_drive_that_cannot_delete_by_handle_never_costs_a_file_outside_its_protection(workspace, catalog, tmp_path, monkeypatch):
    from fea.engine import removal

    def refuse(path):
        raise OSError("not supported by this file system")

    outside = tmp_path / "precious.txt"
    outside.write_text("keep", encoding="ascii")
    job = _finished(catalog)
    folder = workspace.run_dir(job)
    os.link(outside, folder / "same_file.txt")
    for path in (outside, folder / "worker.log"):
        os.chmod(path, 0o444)
    try:
        monkeypatch.setattr(removal, "_delete_name", refuse)
        assert not removal.delete_tree(folder)  # what cannot go without harm stays, and the caller is told
        assert [p.name for p in folder.iterdir()] == ["same_file.txt"] and not os.access(outside, os.W_OK)
        monkeypatch.undo()
        assert removal.delete_tree(folder) and not folder.exists() and not os.access(outside, os.W_OK)
    finally:
        os.chmod(outside, 0o644)


def test_jobs_are_removed_by_age(workspace, catalog):
    old, new = _finished(catalog), _finished(catalog, state="failed")
    live = catalog.create_job("etest.sleep", {})[0].id
    catalog._write(lambda c: c.execute("UPDATE jobs SET finished = '2020-01-01T00:00:00.000+00:00' WHERE id = ?", (old,)))
    assert _go(workspace, "job.remove", finished_before="7 day").job_ids == [old]
    assert catalog.get_job(new).state == "failed"
    out = _go(workspace, "job.remove", finished_before=0)
    assert out.job_ids == [new] and catalog.get_job(live).state == "queued"  # a waiting job is no finished one
    assert _go(workspace, "job.remove", finished_before=0).removed == 0


def test_one_call_removes_a_bounded_number(workspace, catalog, monkeypatch):
    ids = [_finished(catalog) for _ in range(3)]
    monkeypatch.setattr(jobs, "REMOVE_MAX", 2)
    out = _go(workspace, "job.remove", finished_before=0)
    assert out.job_ids == ids[:2] and "1 more" in out.notes[0]


def test_a_job_without_a_folder_can_be_removed(workspace, catalog):
    job = catalog.create_job("etest.sleep", {})[0].id
    catalog.request_cancel(job)  # it never started
    out = _go(workspace, "job.remove", job_ids=[job, job])
    assert out.removed == 1 and out.freed_bytes == 0


@pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks a folder on Windows only")
def test_a_job_whose_files_are_open_stays_whole(workspace, catalog):
    first, held = _finished(catalog), _finished(catalog)
    with open(workspace.run_dir(held) / "worker.log", "rb"):
        with pytest.raises(FeaError) as info:
            _go(workspace, "job.remove", job_ids=[first, held])
        assert info.value.code == "job_busy" and held in info.value.message
        assert catalog.get_job(first).done and (workspace.run_dir(first) / "worker.log").is_file()  # put back
        out = _go(workspace, "job.remove", finished_before=0)  # by age: the others go, and the answer names this one
        assert out.job_ids == [first] and held in out.notes[0]
    assert _go(workspace, "job.remove", finished_before=0).job_ids == [held]


def test_the_key_of_a_removed_job_is_free_again(workspace, catalog):
    job = _finished(catalog, key="mine")
    assert catalog.create_job("etest.sleep", {}, idempotency_key="mine")[0].id == job
    _go(workspace, "job.remove", job_ids=[job])
    again, new = catalog.create_job("etest.sleep", {}, idempotency_key="mine")
    assert new and again.id != job


@pytest.mark.parametrize("args", [{}, {"job_ids": ["job_a"], "finished_before": 0}])
def test_what_to_remove_must_be_said_one_way(workspace, args):
    with pytest.raises(InputError) as info:
        _go(workspace, "job.remove", **args)
    assert info.value.code == "bad_choice"


@pytest.mark.parametrize("bad", ["..", "..\\meshes", "job_nowhere"])
def test_an_id_that_is_no_job_is_refused(workspace, catalog, bad):
    other = _finished(catalog)
    with pytest.raises(FeaError):
        _go(workspace, "job.remove", job_ids=[other, bad])
    assert catalog.get_job(other).done and workspace.run_dir(other).is_dir()


def test_a_workspace_without_jobs_gets_no_catalog(workspace):
    assert _go(workspace, "job.remove", finished_before=0).removed == 0
    for name, args in (("job.remove", {"job_ids": ["job_a"]}), ("job.limit", {"job_id": "job_a", "time_limit": 5})):
        with pytest.raises(NotFoundError):
            _go(workspace, name, **args)
    assert not workspace.catalog_path.exists()


# ------------------------------------------------------------------------------------- limit
def test_limits_are_set_shown_and_taken_away(workspace, catalog):
    job = catalog.create_job("etest.sleep", {})[0].id
    shown = _go(workspace, "job.limit", job_id=job)
    assert shown.state == "queued" and shown.time_limit_s is None and shown.memory_limit_gb is None
    out = _go(workspace, "job.limit", job_id=job, time_limit="2 h", memory_limit_gb=0.5)
    assert out.time_limit_s == 7200.0 and out.memory_limit_gb == 0.5
    out = _go(workspace, "job.limit", job_id=job, time_limit=0)
    assert out.time_limit_s == 0.0 and out.memory_limit_gb == 0.5  # the other one stays


def test_impossible_limits_are_refused(workspace, catalog, monkeypatch):
    monkeypatch.setattr(limits, "machine_memory_bytes", lambda: 16 * limits.GB)
    job = catalog.create_job("etest.sleep", {})[0].id
    with pytest.raises(InputError) as info:
        _go(workspace, "job.limit", job_id=job, time_limit=60, memory_limit_gb=17)
    assert info.value.code == "memory_limit_too_large" and "16.0 GB" in info.value.message
    assert catalog.runtime(job)["time_limit_s"] is None  # neither was set
    catalog.claim_next("cpu", "cpu-0")
    with pytest.raises(InputError) as info:
        _go(workspace, "job.limit", job_id=job, memory_limit_gb=1)
    assert info.value.code == "job_already_running"
    assert _go(workspace, "job.limit", job_id=job, time_limit=60).time_limit_s == 60.0


# ------------------------------------------------------------------------------------- the interfaces
def test_the_flags_of_the_two_commands():
    remove, limit = REGISTRY["job.remove"], REGISTRY["job.limit"]
    assert remove.destructive and not remove.read_only and not remove.long_running and remove.tool_name == "job_remove"
    assert not limit.destructive and not limit.read_only and not limit.long_running and limit.tool_name == "job_limit"


def test_the_http_route_removes_a_job(workspace, catalog):
    from fastapi.testclient import TestClient

    from fea.engine.local import LocalEngine
    from fea.interfaces.http import create_app

    job, live = _finished(catalog), catalog.create_job("etest.sleep", {})[0].id
    engine = LocalEngine(workspace)
    try:
        with TestClient(create_app(engine, token="t" * 40), base_url="http://127.0.0.1:8000") as client:
            assert client.post("/api/commands/job.remove", json={"job_ids": [job]}).status_code == 401
            client.headers.update({"Authorization": "Bearer " + "t" * 40})
            refused = client.post("/api/commands/job.remove", json={"job_ids": [live]})
            assert 400 <= refused.status_code < 500 and "job_not_finished" in refused.text and live in refused.text
            done = client.post("/api/commands/job.remove", json={"job_ids": [job]})
            assert done.status_code == 200 and '"freed_bytes":1024' in done.text.replace(" ", "")
    finally:
        engine.close()
    assert not workspace.run_dir(job).exists()
