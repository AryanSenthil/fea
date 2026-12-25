"""Job commands: change the limits of a job, and remove finished jobs with their folders.

Submitting, listing, reading and cancelling jobs belong to the engine itself and to each interface; these two work on
the catalog of the workspace this engine serves, so they do not see the jobs of ``fea --local``, which leave no record.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import stat
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import FeaError, InputError, NotFoundError
from fea.core.units import Time
from fea.engine import limits
from fea.engine.registry import Context, command

if TYPE_CHECKING:
    from fea.engine.store import Catalog

log = logging.getLogger(__name__)

#: Most jobs one call removes; the answer says when more are left.
REMOVE_MAX = 1000
#: Most job ids an answer lists.
IDS_LISTED = 100
#: Windows refuses to rename a folder while a program has a file in it open, often only for a moment: tried this often, this far apart (s).
BUSY_ATTEMPTS, BUSY_DELAY_S = 5, 0.1


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


@contextlib.contextmanager
def _catalog(ctx: Context):
    """The catalog of this workspace; one that does not exist is not made."""
    from fea.engine.store import Catalog

    if not ctx.workspace.catalog_path.is_file():
        raise NotFoundError("this workspace has no recorded jobs", code="job_not_found",
                            hint="jobs are recorded by the engine service; those of fea --local are not")
    with Catalog(ctx.workspace) as catalog:
        yield catalog


# --------------------------------------------------------------------------------------------- limit
class LimitArgs(_Input):
    job_id: str = Field(description="The job, e.g. 'job_3f9a1c2b7d4e'.")
    time_limit: Time | None = Field(None, ge=0, description=(
        "Stop the job when it has run this long: s, or text such as '2 h'. 0: no limit. It counts from the start of the job, not from now."))
    memory_limit_gb: float | None = Field(None, ge=0, description=(
        "Stop the job when all its processes together need more memory than this, GB. 0: no limit. Only while the job waits in the queue."))


class LimitOutput(BaseModel):
    job_id: str
    state: str
    time_limit_s: float | None = Field(description="The job's own time limit. 0: none. null: that of the machine counts (system.settings, job_time_limit_s).")
    memory_limit_gb: float | None = Field(description="The job's own memory limit. 0: none. null: that of its lane counts (system.settings, lanes).")


@command("job.limit", summary="Give one waiting or running job a time limit or a memory limit, or take its limit away.",
         input=LimitArgs, output=LimitOutput, read_only=False, destructive=False, idempotent=True, tags=("job",))
def limit(ctx: Context, args: LimitArgs) -> LimitOutput:
    """A job has no limits unless the machine's settings or this command give it one. The job's own limit goes before the
    machine's. A job that reaches a limit ends as failed with 'job_time_limit' or 'out_of_memory', and its error says how much
    it used. A program that the command started can be refused memory while the command goes on without it: the job can then succeed,
    and its events say that the limit was reached. A time limit shorter than the job has already run stops it at once. Without a limit this only shows the ones in force."""
    given: dict[str, Any] = {}
    if args.time_limit is not None:
        given["time_limit_s"] = limits.check_time_limit(args.time_limit)
    if args.memory_limit_gb is not None:
        given["memory_limit_bytes"] = limits.check_memory_limit(args.memory_limit_gb)
    with _catalog(ctx) as catalog:
        job = catalog.set_limits(args.job_id, **given) if given else catalog.get_job(args.job_id)
        own = catalog.runtime(job.id)
    memory = own["memory_limit_bytes"]
    return LimitOutput(job_id=job.id, state=job.state, time_limit_s=own["time_limit_s"], memory_limit_gb=None if memory is None else memory / limits.GB)


# -------------------------------------------------------------------------------------------- remove
class RemoveArgs(_Input):
    job_ids: list[str] = Field(default_factory=list, max_length=REMOVE_MAX, description="The finished jobs to remove.")
    finished_before: Time | None = Field(None, ge=0, description=(
        "In place of job_ids: every job that finished at least this long ago: s, or text such as '7 day'. 0: every finished job."))


class RemoveOutput(BaseModel):
    removed: int = Field(description="Jobs removed.")
    job_ids: list[str] = Field(description=f"Their ids, at most {IDS_LISTED}.")
    freed_bytes: int = Field(description="Disk space that their folders took.")
    notes: list[str] = Field(default_factory=list)


@command("job.remove", summary="Permanently remove finished jobs: their records, events, logs and working folders. Studies, meshes and results stay.",
         input=RemoveArgs, output=RemoveOutput, read_only=False, destructive=True, tags=("job",))
def remove(ctx: Context, args: RemoveArgs) -> RemoveOutput:
    """There is no undo. Name the jobs, or give an age. A queued or running job is refused by name, and then nothing is removed.
    Only the job's own folder under 'runs' is deleted; a link in it is removed and what it points to stays. The answer of a removed
    job and its log are gone, and its idempotency key is free again: the same request then starts a new job."""
    if bool(args.job_ids) == (args.finished_before is not None):
        raise InputError("give either job_ids or finished_before", code="bad_choice",
                         hint="job_ids names the jobs; finished_before='7 day' takes every job that ended a week ago or earlier, 0 every finished one")
    if args.finished_before is not None and not ctx.workspace.catalog_path.is_file():
        return RemoveOutput(removed=0, job_ids=[], freed_bytes=0, notes=["this workspace has no recorded jobs"])
    notes: list[str] = []
    with _catalog(ctx) as catalog:
        by_age = args.finished_before is not None
        ids = _old_ids(catalog, float(args.finished_before or 0.0)) if by_age else list(dict.fromkeys(args.job_ids))
        if len(ids) > REMOVE_MAX:
            notes.append(f"{len(ids) - REMOVE_MAX} more jobs match: run it again for them")
            ids = ids[:REMOVE_MAX]
        aside, busy = _take_out(ctx, catalog, ids, skip_busy=by_age)
    if busy:
        notes.append(f"{len(busy)} finished job(s) were left because a program has their files open: {', '.join(busy[:5])}")
    freed = 0
    stuck = 0
    for trash in aside.values():
        if trash is not None:
            freed += _delete(trash)
            stuck += os.path.lexists(trash)
    if stuck:
        notes.append(f"{stuck} folder(s) could not be deleted completely; the engine tries again when it starts")
    return RemoveOutput(removed=len(aside), job_ids=list(aside)[:IDS_LISTED], freed_bytes=freed, notes=notes)


def _old_ids(catalog: Catalog, age: float) -> list[str]:
    try:
        before = datetime.now(UTC) - timedelta(seconds=age)
    except OverflowError:
        return []
    return catalog.finished_before(before.isoformat(timespec="milliseconds"))


def _take_out(ctx: Context, catalog: Catalog, ids: list[str], *, skip_busy: bool) -> tuple[dict[str, Path | None], list[str]]:
    """Move the folders of finished jobs aside and take the jobs out of the catalog, all or none.

    Returns job id -> the folder's new name (None: the job had none), and the jobs left alone because their files are in use.
    The folders move first: a folder that is in use then keeps its job, and no job is lost whose folder stays behind."""
    live = [job for job in map(catalog.get_job, ids) if not job.done]
    if live:
        catalog.delete_jobs([job.id for job in live])  # refuses, in the catalog's words
    aside: dict[str, Path | None] = {}
    busy: list[str] = []
    try:
        for job_id in ids:
            try:
                aside[job_id] = _set_aside(ctx.workspace.run_dir(job_id))
            except PermissionError as exc:
                if not skip_busy:
                    raise FeaError(f"nothing was removed: a program has a file of job {job_id} open", code="job_busy",
                                   hint="close programs that show its log or files, then try again") from exc
                busy.append(job_id)
        catalog.delete_jobs(list(aside))
    except BaseException:
        for job_id, trash in aside.items():
            if trash is not None:
                with contextlib.suppress(OSError):
                    trash.rename(ctx.workspace.run_dir(job_id))
        raise
    return aside, busy


def _set_aside(folder: Path) -> Path | None:
    """Give a job's folder a hidden name, so that it is gone at once; None when there is none. A link is renamed, not followed."""
    trash = folder.with_name(f".{folder.name}.{uuid.uuid4().hex[:8]}.deleting")
    for attempt in range(1, BUSY_ATTEMPTS + 1):
        try:
            folder.rename(trash)
            return trash
        except FileNotFoundError:
            return None
        except PermissionError:
            if attempt == BUSY_ATTEMPTS:
                raise
            time.sleep(BUSY_DELAY_S)
    return None


def _is_link(path: str | Path) -> bool:
    return os.path.islink(path) or os.path.isjunction(path)


def _delete(trash: Path) -> int:
    """Delete a folder and say how many bytes that frees. A link or a junction is removed itself; nothing behind it is touched or counted."""
    if _is_link(trash):
        with contextlib.suppress(OSError):
            os.unlink(trash)
        return 0
    before = _size(trash)

    def writable(function: Any, path: str, exc: BaseException) -> None:  # a read-only file is deleted all the same
        with contextlib.suppress(OSError):
            if not _is_link(path):
                os.chmod(path, stat.S_IWRITE)
            function(path)

    shutil.rmtree(trash, onexc=writable)  # does not go through links or junctions
    if trash.exists():
        log.warning("could not remove all of %s", trash)
        return before - _size(trash)
    return before


def _size(folder: Path) -> int:
    """The bytes of the files in a folder, without following a link. A file that also has another name elsewhere frees nothing."""
    total = 0
    for root, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if not _is_link(os.path.join(root, name))]
        for name in files:
            with contextlib.suppress(OSError):
                about = os.lstat(os.path.join(root, name))
                total += about.st_size if stat.S_ISREG(about.st_mode) and about.st_nlink <= 1 else 0
    return total
