"""Mesh a CAD model with Gmsh: run the worker process, convert its arrays to a ``Mesh``, cache the result.

Gmsh never loads in this process. ``generate_mesh`` writes a job file, starts
``fea/mesh/gmsh_worker.py`` as a child, streams its progress, and kills it on cancel or timeout.

How bodies meet in the returned ``Mesh``:

* Touching bodies with ``conformal_interfaces=True`` (the default): the bodies share the nodes of the
  contact area. Each interface triangle is in ``tris`` twice, once per side: with the CAD face id of
  that side's body, a parent tetrahedron in that body, and a normal pointing out of that body.
  ``meta["interfaces"]`` lists the face-id pairs. A face only partly covered keeps its one id.
* Touching bodies with ``conformal_interfaces=False``: no shared nodes; each body has its own triangles
  on its own face id, and the two triangulations do not match.
* Bodies glued in the CAD file (one face with one id between two solids): shared nodes, and the
  triangles appear once, on the body that owns the face (the lower body id). ``meta["shared_faces"]``.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import JobCancelled, MeshError, NotSupportedError
from fea.core.geometry import GeometryModel
from fea.core.mesh import FORMAT_VERSION, GMSH_TO_VTK_TET10, TET_FACES, Mesh
from fea.core.study import MeshRecipe
from fea.core.workspace import Workspace, content_id, file_sha256, new_id
from fea.fem.shape import tet10_grad
from fea.mesh.gmsh_worker import PROTOCOL_PREFIX, STAGE_FRACTION, WORKER_VERSION
from fea.mesh.recipes import GMSH_POINT_SIZE, ResolvedPointSize, ResolvedRecipe, resolve_recipe

log = logging.getLogger(__name__)

WORKER_PATH = Path(__file__).with_name("gmsh_worker.py")

# --- suggested values, for the owner to review -----------------------------------------------------
#: Area, volume and centroid of a Gmsh entity must agree with the geometry model to this relative
#: tolerance (lengths relative to the model's bounding-box diagonal).
MATCH_REL_TOL = 1.0e-4
#: Bounding boxes only break ties between candidates; they may differ by this fraction of the diagonal.
MATCH_BBOX_REL_TOL = 1.0e-2
#: Among several candidates the best wins only if its mismatch is below this fraction of the runner-up's.
MATCH_AMBIGUITY_RATIO = 0.1
#: After touching bodies are joined, the pieces of a face must add up to its original area this closely.
AREA_SUM_REL_TOL = 1.0e-3
#: Quality levels the report counts elements below (reported, not enforced).
QUALITY_THRESHOLDS = {"sicn": [0.1, 0.2, 0.3]}
#: The mesh volume and face areas are compared with the CAD values; larger differences become warnings in
#: ``mesh.meta["warnings"]`` (coarse or straight-sided meshes of curved faces exceed them legitimately).
VOLUME_WARN_REL = 1.0e-3
AREA_WARN_REL = 1.0e-2


def agreement_limits() -> dict[str, float]:
    """Those two limits as a mesh record keeps them (``cad_agreement["limits"]``), so that a later change can be told."""
    return {"volume_warn_rel": VOLUME_WARN_REL, "area_warn_rel": AREA_WARN_REL}


#: A point size counts as reached when the mean edge in its sphere is at most this many times the size asked for. Gmsh's
#: edges are longer than the size it is given: in the same spheres of a part meshed at that size throughout the mean was
#: 1.02 to 1.53 times the size (short on CAD edges, long inside the material), with point sizes 1.05 to 1.73 times.
POINT_SIZE_REACHED = 1.8
#: How many of the worst face-area differences ``mesh.meta["quality"]`` lists.
WORST_FACES_LISTED = 5

# --- process handling ------------------------------------------------------------------------------
POLL_SECONDS = 0.05  # how often cancel and timeout are checked while the worker is silent
KILL_WAIT_SECONDS = 10.0
PROGRESS_MIN_INTERVAL = 0.1  # seconds between progress calls driven by Gmsh's own percentage lines
LOG_KEEP_LINES = 20000
LOG_TAIL_LINES = 60  # lines of the worker log attached to a MeshError
#: A request for a mesh that another job is making right now looks this often whether that job has finished, s.
WRITER_POLL_SECONDS = 0.2
#: Windows refuses a rename for a moment while another program reads the file. It is tried this often, this far apart (s).
REPLACE_ATTEMPTS, REPLACE_DELAY_S = 20, 0.05

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PERCENT = re.compile(r"\[\s*(\d+)%\]")
_STAGES = list(STAGE_FRACTION)
#: Swapping corners 1 and 2 of a TET10 in the contract's order (makes a left-handed element right-handed).
_FLIP_TET10 = np.array([0, 2, 1, 3, 6, 5, 4, 7, 9, 8], dtype=np.int64)
#: Below this many corner nodes the three corners of a triangle fit into one 64-bit number (the cube root of 2^64 is 2.64 million).
PACKED_CORNERS = 2_600_000
#: Most nodes a mesh can have: ``Mesh`` and its file number them in 32 bits.
MOST_NODES = int(np.iinfo(np.int32).max)

_HINTS = {
    "geometry_mismatch": "the cached .brep and the geometry model disagree; import the geometry again",
    "invalid_elements": "use a smaller size or more elements_per_circle, or set curved=False (straight-sided elements)",
    "bodies_overlap": "fix the overlap in CAD, or set conformal_interfaces=False to mesh the bodies separately",
    "mesh_timeout": "raise the timeout or use a coarser recipe",
    "mesh_out_of_memory": "use a coarser recipe, or allow more memory",
    "surface_mesh_intersects": "use a smaller size or more elements_per_circle, or state extra['wall_thickness'] so "
                               "thin walls get enough elements",
    "brep_missing": "import the geometry again so the .brep cache is rebuilt",
    "brep_unreadable": "the cached .brep is damaged; import the geometry again",
    "no_solid": "the .brep must hold at least one solid body; check the import report, then import the geometry again",
    "gmsh_error": "see details['log'] for Gmsh's last messages; a coarser or finer size often gets past a meshing failure",
    "gmsh_option": "correct or remove that name in extra['gmsh_options']: it takes Gmsh's own number options as its reference manual "
                   "spells them, for example 'Mesh.Algorithm3D'; another size or mesher does not help",
    "worker_crashed": "see details['log'] for Gmsh's last messages",
    "face_mismatch": "this is a defect in the mesher's bookkeeping; keep details['log'] and report it",
    "unknown_face": "use face ids from the geometry model",
    "empty_face": "the face is smaller than the mesh can resolve; lower min_size or remove the face in CAD",
}

Progress = Callable[[float | None, str], None]


# ------------------------------------------------------------------------ ids
def mesh_id_for(model: GeometryModel, resolved: ResolvedRecipe) -> str:
    """The cache id of the mesh this geometry and resolved recipe produce."""
    # In deterministic mode the 1D/2D and order-2 thread counts do not change the mesh, so they are not part of the key.
    drop = {"notes", "ignored_extra", "estimated_tets", "estimated_nodes"}
    if resolved.deterministic:
        drop |= {"threads", "threads_high_order"}
    # Sizes above Gmsh's own size at CAD points were not used by earlier versions. Only those recipes get another id than
    # they had, so that a mesh stored for them then is not taken for the one that was asked for.
    s = float(model.unit_scale_to_m)
    options = resolved.gmsh_number_options(s)
    now_used = options["Mesh.MeshSizeMax"] * s > 0.999 * GMSH_POINT_SIZE * resolved.model_diagonal and not options["Mesh.MeshSizeFromPoints"]
    return content_id(
        "mesh",
        {
            **({"size_from_points": False} if now_used else {}),
            "mesher": "gmsh",
            "gmsh": _gmsh_version(),
            "worker": WORKER_VERSION,
            "format": FORMAT_VERSION,
            "geometry_id": model.id,
            "brep_sha256": file_sha256(model.brep_path),
            "unit_scale_to_m": model.unit_scale_to_m,
            "faces": [(f.id, f.body) for f in model.faces],
            "body_faces": [(b.id, sorted(b.face_ids)) for b in model.bodies],
            "recipe": resolved.model_dump(mode="json", exclude=drop),
        },
    )


def _gmsh_version() -> str:
    try:
        return importlib.metadata.version("gmsh")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# ---------------------------------------------------------------- the worker
def _point_size_job(resolved: ResolvedRecipe, s: float) -> dict[str, Any]:
    """The point sizes that refine, for the worker; nothing at all when there are none."""
    balls = [{"point": [c / s for c in p.point], "size": p.size / s, "radius": p.radius / s, "transition": p.transition / s}
             for p in resolved.point_sizes if p.transition > 0.0]
    return {"point_sizes": balls, "target_size": resolved.size / s} if balls else {}


def point_size_report(mesh: Mesh, resolved: ResolvedRecipe) -> list[dict[str, Any]]:
    """What became of each point size: corner-to-corner edges with their middle in the sphere, against the size asked for (m)."""
    return measure_point_sizes(mesh, resolved.point_sizes)


def measure_point_sizes(mesh: Mesh, point_sizes: list[ResolvedPointSize]) -> list[dict[str, Any]]:
    """``point_size_report`` from the point sizes alone, for a mesh of either mesher."""
    if not point_sizes:
        return []
    corners = mesh.tets[:, :4]
    pairs = np.unique(np.sort(np.concatenate([corners[:, list(p)] for p in combinations(range(4), 2)]), axis=1), axis=0)
    a, b = mesh.nodes[pairs[:, 0]], mesh.nodes[pairs[:, 1]]
    length, middle = np.linalg.norm(b - a, axis=1), 0.5 * (a + b)
    out = []
    for index, p in enumerate(point_sizes):
        inside = length[np.linalg.norm(middle - p.point, axis=1) <= p.radius]
        mean = float(inside.mean()) if inside.size else None
        reached = mean is not None and mean <= POINT_SIZE_REACHED * p.size
        entry = {"index": index, "size": p.size, "radius": p.radius, "n_edges": int(inside.size), "mean_edge": mean,
                 "longest_edge": float(inside.max()) if inside.size else None, "reached": reached}
        if mean is None:
            entry["message"] = (f"no element edge lies in the sphere of point size {index}: the point is outside the material, or in a cavity; "
                                "only elements close to the sphere are smaller")
        elif not reached:
            entry["message"] = f"the elements at point size {index} are {mean:.4g} m on average, where {p.size:.4g} m was asked for"
        out.append(entry)
    return out


def _job(model: GeometryModel, resolved: ResolvedRecipe, out_path: Path, report_path: Path) -> dict[str, Any]:
    """The worker's job description, in the ``.brep``'s length unit."""
    s = float(model.unit_scale_to_m)

    def sig(item, measure: float, power: int) -> dict[str, Any]:
        return {"id": item.id, "measure": measure / s**power, "centroid": [c / s for c in item.centroid],
                "bbox": [b / s for b in item.bbox]}

    bodies_of: dict[int, list[int]] = {f.id: [f.body] for f in model.faces}
    for body in model.bodies:
        for fid in body.face_ids:
            if fid in bodies_of and body.id not in bodies_of[fid]:
                bodies_of[fid].append(body.id)  # a face shared by two glued bodies

    return {
        "version": WORKER_VERSION,
        "brep_path": str(model.brep_path),
        "out_path": str(out_path),
        "report_path": str(report_path),
        "bodies": [sig(b, b.volume, 3) for b in model.bodies],
        "faces": [{**sig(f, f.area, 2), "body": f.body, "bodies": bodies_of[f.id]} for f in model.faces],
        "match": {"rel_tol": MATCH_REL_TOL, "bbox_rel_tol": MATCH_BBOX_REL_TOL,
                  "ambiguity_ratio": MATCH_AMBIGUITY_RATIO, "area_sum_rel_tol": AREA_SUM_REL_TOL},
        "conformal_interfaces": resolved.conformal_interfaces,
        "curved": resolved.curved,
        "threads": resolved.threads,
        "threads_3d": resolved.threads_3d,
        "threads_high_order": resolved.threads_high_order,
        "options": resolved.gmsh_number_options(s),
        "refinements": [{"faces": r.face_ids, "size": r.size / s} for r in resolved.refinements],
        **_point_size_job(resolved, s),
        "repair_ladder": resolved.repair_ladder if resolved.curved else [],
        "allow_invalid": resolved.allow_invalid,
        "quality_thresholds": QUALITY_THRESHOLDS,
        "terminal": True,
        "parent_pid": os.getpid(),
    }


def _is_cancelled(cancel: Any) -> bool:
    """True when the caller asked to stop: an event that is set, or a callable that returns true or raises ``JobCancelled``."""
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())
    try:
        return bool(cancel())
    except JobCancelled:
        return True


def _kill(proc: subprocess.Popen) -> None:
    """Stop the worker and anything it started, and wait until it is gone."""
    victims = []
    try:
        import psutil

        victims = psutil.Process(proc.pid).children(recursive=True)
    except Exception:  # noqa: BLE001 - the process may already be gone, or psutil missing
        victims = []
    if proc.poll() is None:
        proc.kill()
    for child in victims:
        try:
            child.kill()
        except Exception:  # noqa: BLE001
            pass
    try:
        proc.wait(timeout=KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        log.error("the Gmsh worker (pid %s) did not exit after being killed", proc.pid)


class _Run:
    """One worker run: the process, its log and the progress it reported."""

    def __init__(self, progress: Progress | None):
        self.progress = progress
        self.lines: deque[str] = deque(maxlen=LOG_KEEP_LINES)
        self.stage = "start"
        self.error: dict[str, Any] | None = None
        self.pid: int | None = None
        self.first_event: float | None = None
        self.memory: dict[str, Any] = {}  # the memory limit and the most the worker had, when it ran under one
        self.memory_limit_hit = False
        self._last_call = 0.0
        self._fraction = 0.0

    def tail(self) -> list[str]:
        return list(self.lines)[-LOG_TAIL_LINES:]

    def _report(self, fraction: float | None, message: str) -> None:
        """Pass progress on; the fraction never goes backwards (Gmsh's threads print out of order)."""
        if fraction is not None:
            self._fraction = max(self._fraction, min(float(fraction), 1.0))
        if self.progress is not None:
            self.progress(self._fraction, message)

    def handle(self, line: str) -> None:
        if line.startswith(PROTOCOL_PREFIX):
            if self.first_event is None:
                self.first_event = time.perf_counter()
            try:
                event = json.loads(line[len(PROTOCOL_PREFIX):])
            except ValueError:
                self.lines.append(line)
                return
            if event.get("event") == "stage":
                self.stage = event.get("stage", self.stage)
                self.pid = event.get("pid", self.pid)
                self.lines.append(f"[{self.stage}] {event.get('message', '')}")
                self._report(event.get("fraction"), event.get("message", ""))
            elif event.get("event") == "error":
                self.error = event
                self.lines.append(f"[error] {event.get('code')}: {event.get('message')}")
            return
        text = _ANSI.sub("", line).rstrip()
        if not text:
            return
        self.lines.append(text)
        match = _PERCENT.search(text)
        now = time.perf_counter()
        if match and self.progress is not None and now - self._last_call >= PROGRESS_MIN_INTERVAL:
            self._last_call = now
            start = STAGE_FRACTION.get(self.stage, 0.0)
            nxt = _STAGES.index(self.stage) + 1 if self.stage in STAGE_FRACTION else len(_STAGES)
            end = STAGE_FRACTION[_STAGES[nxt]] if nxt < len(_STAGES) else 1.0
            self._report(start + (end - start) * min(int(match.group(1)), 100) / 100.0, text.split(":", 1)[-1].strip())


def _start_worker(cmd: list[str], env: dict[str, str], cwd: Path, memory_limit_bytes: int | None, held: ExitStack) -> tuple[subprocess.Popen, Any]:
    """Start the worker, on Windows inside a job object: it carries the memory cap and ends the worker with this process.

    Returns the process and the job object (None elsewhere); ``held`` closes the job object."""
    options: dict[str, Any] = {"env": env, "cwd": str(cwd), "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
    if sys.platform != "win32":
        if memory_limit_bytes:
            raise NotSupportedError("a memory limit for the Gmsh worker is built for Windows only", code="not_supported", hint="leave the memory limit out")
        return subprocess.Popen(cmd, **options), None
    from fea.engine.winjob import JobObject, spawn_in_job

    job = held.enter_context(JobObject(memory_limit_bytes=memory_limit_bytes or None))
    return spawn_in_job(cmd, job, creationflags=subprocess.CREATE_NO_WINDOW, **options), job


def _run_worker(job_path: Path, threads: int, *, timeout: float | None, cancel: Any, progress: Progress | None,
                memory_limit_bytes: int | None = None) -> tuple[_Run, int, dict[str, float]]:
    """Start the worker, follow it to the end, and return ``(run, exit code, timings)``; kill it on cancel or timeout."""
    with ExitStack() as held:
        return _follow_worker(job_path, threads, held, timeout=timeout, cancel=cancel, progress=progress, memory_limit_bytes=memory_limit_bytes)


def _follow_worker(job_path: Path, threads: int, held: ExitStack, *, timeout: float | None, cancel: Any, progress: Progress | None,
                   memory_limit_bytes: int | None) -> tuple[_Run, int, dict[str, float]]:
    run = _Run(progress)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    # -I: isolated (no PYTHONPATH, no script directory on sys.path), so nothing but the standard library,
    # NumPy, h5py and gmsh can load in the worker.
    cmd = [sys.executable, "-I", "-u", str(WORKER_PATH), str(job_path)]
    started = time.perf_counter()
    proc, job = _start_worker(cmd, env, job_path.parent, memory_limit_bytes, held)
    lines: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        try:
            for raw in proc.stdout:  # type: ignore[union-attr]
                lines.put(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        finally:
            lines.put(None)

    reader = threading.Thread(target=read, name="fea-gmsh-log", daemon=True)
    reader.start()
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    try:
        while True:
            try:
                line = lines.get(timeout=POLL_SECONDS)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                run.handle(line)
            if _is_cancelled(cancel):
                _kill(proc)
                raise JobCancelled("meshing was cancelled", details={"stage": run.stage, "pid": proc.pid})
            if deadline is not None and time.monotonic() > deadline:
                _kill(proc)
                raise MeshError(
                    f"meshing did not finish within {timeout:g} s (stopped during '{run.stage}')",
                    code="mesh_timeout", hint=_HINTS["mesh_timeout"],
                    details={"stage": run.stage, "pid": proc.pid, "log": run.tail()},
                )
        code = proc.wait(timeout=KILL_WAIT_SECONDS)
    finally:
        if proc.poll() is None:
            _kill(proc)
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass
        reader.join(timeout=KILL_WAIT_SECONDS)
    ended = time.perf_counter()
    timings = {"worker_wall": round(ended - started, 6)}
    if run.first_event is not None:
        timings["worker_startup"] = round(run.first_event - started, 6)
    run.pid = proc.pid
    if job is not None and memory_limit_bytes:
        stats = job.stats()
        run.memory = {"memory_limit_bytes": memory_limit_bytes, "memory_used_bytes": stats["peak_job_memory_bytes"]}
        run.memory_limit_hit = bool(stats["memory_limit_hit"])
    return run, code, timings


# ------------------------------------------------------ raw arrays -> Mesh
def triangle_keys(n_corner: int, *triangles: np.ndarray) -> list[np.ndarray]:
    """One 64-bit number for every triangle of each array (..., 3): equal exactly where the three corners are the same nodes.

    The corners are numbered from 0 to ``n_corner - 1``, in any order. From ``PACKED_CORNERS`` on, the first two corners are
    replaced by the rank of their pair among all pairs that occur, which takes more memory and has no limit in practice."""
    base = np.uint64(n_corner)
    ordered = [np.sort(t, axis=-1).astype(np.uint64).reshape(-1, 3) for t in triangles]
    leading = [c[:, 0] * base + c[:, 1] for c in ordered]
    if n_corner >= PACKED_CORNERS:
        _, rank = np.unique(np.concatenate(leading), return_inverse=True)
        leading = np.split(rank.reshape(-1).astype(np.uint64), np.cumsum([len(p) for p in leading])[:-1])
    return [p * base + c[:, 2] for p, c in zip(leading, ordered, strict=True)]


def check_node_numbers(n_nodes: int) -> None:
    """Refuse a mesh with more nodes than the 32-bit node numbers of ``Mesh`` can count."""
    if n_nodes > MOST_NODES:
        raise NotSupportedError(f"the mesh has {n_nodes:,} nodes; more than {MOST_NODES:,} cannot be numbered in a mesh file", code="mesh_too_large",
                                hint="give a larger element size, and refine only the faces that matter")


def to_contract(
    nodes: np.ndarray,
    gmsh_tets: np.ndarray,
    tet_body: np.ndarray,
    tri_corners: np.ndarray,
    tri_surface: np.ndarray,
    surface_faces: dict[int, list[int]],
    face_body: dict[int, int],
    face_other_body: dict[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Turn Gmsh-ordered arrays into the ``Mesh`` arrays (node order, handedness, tagged parent-consistent triangles).

    ``surface_faces`` maps a Gmsh surface tag to the CAD face id(s) it carries: one, or two for an
    interface between two touching bodies. Each such interface triangle is returned once per side, with
    the parent tetrahedron and the face id of that side's body. ``face_other_body`` names, for a CAD face
    that two glued bodies share (one id, owned by ``face_body``), the second body: its triangles are
    returned once, on the owner's side, so their normals point out of the owning body.
    """
    check_node_numbers(nodes.shape[0])
    tets = np.ascontiguousarray(gmsh_tets[:, GMSH_TO_VTK_TET10], dtype=np.int64)
    # A left-handed element (corners and curved Jacobian both negative) is renumbered. One whose corners
    # alone are inverted, while the curved element is not, is refused: renumbering it would turn the
    # curved element inside out.
    x = nodes[tets[:, :4]]
    six_vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    flip = (six_vol < 0.0) & (_centroid_jacobian(nodes, tets) < 0.0)
    if flip.any():
        tets[flip] = tets[flip][:, _FLIP_TET10]
        six_vol[flip] = -six_vol[flip]
    bad = np.flatnonzero(six_vol <= 0.0)
    if bad.size:
        raise MeshError(
            f"{bad.size} tetrahedra have corner nodes that form an inverted or flat tetrahedron",
            code="invalid_elements", hint=_HINTS["invalid_elements"], details={"elements": bad[:50].tolist()},
        )

    # Key every tetrahedron face by its sorted corner nodes, numbered among the corner nodes only.
    corner_ids = np.unique(tets[:, :4])
    n_corner = int(corner_ids.shape[0])
    compact = np.full(nodes.shape[0], -1, dtype=np.int64)
    compact[corner_ids] = np.arange(n_corner)
    if (compact[tri_corners] < 0).any():
        raise MeshError("a surface triangle uses a node that is not a tetrahedron corner", code="face_mismatch")
    tet_keys, tri_keys = triangle_keys(n_corner, compact[tets[:, TET_FACES[:, :3]]], compact[tri_corners])  # face 4 * tet + local
    order = np.argsort(tet_keys, kind="stable")
    sorted_keys = tet_keys[order]
    lo = np.searchsorted(sorted_keys, tri_keys, side="left")
    count = np.searchsorted(sorted_keys, tri_keys, side="right") - lo
    if (count == 0).any() or (count > 2).any():
        raise MeshError(
            f"{int((count == 0).sum())} surface triangles have no parent tetrahedron and {int((count > 2).sum())} have more than two",
            code="face_mismatch",
        )
    source = np.repeat(np.arange(tri_keys.shape[0]), count)
    within = np.arange(source.shape[0]) - np.repeat(np.cumsum(count) - count, count)
    flat = order[lo[source] + within]
    tri_tet, tri_local = flat // 4, flat % 4

    # The face id of a triangle is the one, among its surface's ids, that belongs to the parent's body.
    n_surf = int(max(surface_faces)) + 1
    first = np.full(n_surf, -1, dtype=np.int64)
    second = np.full(n_surf, -1, dtype=np.int64)
    for tag, fids in surface_faces.items():
        if not 1 <= len(fids) <= 2:
            raise MeshError(f"surface {tag} carries {len(fids)} face ids; expected one or two", code="face_mismatch")
        first[tag] = fids[0]
        if len(fids) == 2:
            second[tag] = fids[1]
    body_of = np.full(int(max(face_body)) + 2, -1, dtype=np.int64)
    for fid, body in face_body.items():
        body_of[fid] = body
    other_of = np.full(body_of.shape[0], -1, dtype=np.int64)
    for fid, body in (face_other_body or {}).items():
        other_of[fid] = body
    parent_body = tet_body[tri_tet]
    f0, f1 = first[tri_surface[source]], second[tri_surface[source]]
    tri_face = np.where(body_of[f0] == parent_body, f0, np.where(body_of[f1] == parent_body, f1, -1))
    # The far side of a face shared by glued bodies is not a second face: leave it out.
    far_side = (tri_face < 0) & ((other_of[f0] == parent_body) | ((f1 >= 0) & (other_of[f1] == parent_body)))
    if ((tri_face < 0) & ~far_side).any():
        raise MeshError(
            f"{int(((tri_face < 0) & ~far_side).sum())} surface triangles sit on a body that does not own their CAD face",
            code="face_mismatch",
        )
    if far_side.any():
        keep = ~far_side
        tri_tet, tri_local, tri_face = tri_tet[keep], tri_local[keep], tri_face[keep]

    # Every face on the outside of the tetrahedra must carry a tag.
    is_first = np.ones(sorted_keys.shape[0], dtype=bool)
    is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    run_length = np.diff(np.append(np.flatnonzero(is_first), sorted_keys.shape[0]))
    n_outside = int((run_length == 1).sum())
    n_tagged_outside = int((count == 1).sum())
    if n_tagged_outside != n_outside:
        raise MeshError(
            f"the tetrahedra have {n_outside} outside faces but {n_tagged_outside} of them carry a CAD face id",
            code="face_mismatch",
        )

    order2 = np.lexsort((tri_local, tri_tet, tri_face))
    tri_tet, tri_local, tri_face = tri_tet[order2], tri_local[order2], tri_face[order2]
    return {
        "tets": tets.astype(np.int32),
        "tris": tets[tri_tet[:, None], TET_FACES[tri_local]].astype(np.int32),
        "tri_face": tri_face.astype(np.int32),
        "tri_tet": tri_tet.astype(np.int32),
        "tri_local": tri_local.astype(np.int8),
        "n_flipped": np.int64(flip.sum()),
    }


# 6-point rule on the unit triangle, exact to degree 4 (Dunavant); the weights sum to 1/2.
_A1, _A2 = 0.445948490915965, 0.091576213509771
_TRI_POINTS = np.array([(_A1, _A1), (1 - 2 * _A1, _A1), (_A1, 1 - 2 * _A1), (_A2, _A2), (1 - 2 * _A2, _A2), (_A2, 1 - 2 * _A2)])
_TRI_WEIGHTS = 0.5 * np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)


def _tri6(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TRI6 shape functions and their derivatives in r and s at ``points`` (contract node order)."""
    r, s = points[:, 0], points[:, 1]
    l0 = 1.0 - r - s
    zero = np.zeros_like(r)
    shape = np.stack([l0 * (2 * l0 - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * l0 * r, 4 * r * s, 4 * s * l0], axis=1)
    d_r = np.stack([1 - 4 * l0, 4 * r - 1, zero, 4 * (l0 - r), 4 * s, -4 * s], axis=1)
    d_s = np.stack([1 - 4 * l0, zero, 4 * s - 1, -4 * r, 4 * r, 4 * (l0 - s)], axis=1)
    return shape, d_r, d_s


# 5-point rule on the unit tetrahedron, exact to degree 3 (Keast); the weights sum to 1/6. The Jacobian
# determinant of a 10-node tetrahedron is a cubic, so this rule gives its volume exactly.
_TET_POINTS = np.array([(1 / 4, 1 / 4, 1 / 4), (1 / 6, 1 / 6, 1 / 6), (1 / 2, 1 / 6, 1 / 6), (1 / 6, 1 / 2, 1 / 6), (1 / 6, 1 / 6, 1 / 2)])
_TET_WEIGHTS = np.array([-2 / 15, 3 / 40, 3 / 40, 3 / 40, 3 / 40])
_MEASURE_CHUNK = 200_000  # tetrahedra per block, to bound the memory of the volume integral


def _centroid_jacobian(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Jacobian determinant of every 10-node tetrahedron at its centroid (contract node order)."""
    grad = tet10_grad(np.array([[0.25, 0.25, 0.25]]))[0]  # (10, 3)
    out = np.empty(tets.shape[0])
    for start in range(0, tets.shape[0], _MEASURE_CHUNK):
        x = nodes[tets[start : start + _MEASURE_CHUNK]]  # (n, 10, 3)
        j = np.ascontiguousarray((x.transpose(0, 2, 1).reshape(-1, 10) @ grad).reshape(-1, 3, 3).transpose(1, 2, 0))
        out[start : start + _MEASURE_CHUNK] = (
            j[0, 0] * (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1])
            - j[1, 0] * (j[0, 1] * j[2, 2] - j[0, 2] * j[2, 1])
            + j[2, 0] * (j[0, 1] * j[1, 2] - j[0, 2] * j[1, 1])
        )
    return out


def _tet_volumes(mesh: Mesh) -> np.ndarray:
    """Volume of every (curved) tetrahedron, exact for the quadratic geometry."""
    grad = tet10_grad(_TET_POINTS)  # (5, 10, 3)
    by_direction = [np.ascontiguousarray(grad[:, :, k].T) for k in range(3)]  # (10, points) each
    columns = [np.ascontiguousarray(mesh.nodes[:, i]) for i in range(3)]
    out = np.empty(mesh.n_tets)
    for start in range(0, mesh.n_tets, _MEASURE_CHUNK):
        tets = mesh.tets[start : start + _MEASURE_CHUNK]
        # j[i][k] = d x_i / d xi_k at every point, as contiguous (n, points) blocks
        j = [[columns[i][tets] @ by_direction[k] for k in range(3)] for i in range(3)]
        det = (
            j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
            - j[1][0] * (j[0][1] * j[2][2] - j[0][2] * j[2][1])
            + j[2][0] * (j[0][1] * j[1][2] - j[0][2] * j[1][1])
        )
        out[start : start + _MEASURE_CHUNK] = det @ _TET_WEIGHTS
    return out


def surface_measures(mesh: Mesh) -> tuple[dict[int, float], dict[int, float]]:
    """Area of every CAD face (curved triangles, 6-point rule) and volume of every body (curved tetrahedra, exact)."""
    _, d_r, d_s = _tri6(_TRI_POINTS)
    x = mesh.nodes[mesh.tris]  # (nt, 6, 3)
    normal = np.cross(np.einsum("qa,tai->tqi", d_r, x), np.einsum("qa,tai->tqi", d_s, x))
    area = np.linalg.norm(normal, axis=2) @ _TRI_WEIGHTS
    face_ids, face_index = np.unique(mesh.tri_face, return_inverse=True)
    face_area = np.bincount(face_index.ravel(), weights=area, minlength=face_ids.shape[0])
    body_ids, body_index = np.unique(mesh.tet_body, return_inverse=True)
    body_volume = np.bincount(body_index.ravel(), weights=_tet_volumes(mesh), minlength=body_ids.shape[0])
    areas = {int(f): float(a) for f, a in zip(face_ids, face_area, strict=True)}
    volumes = {int(b): float(v) for b, v in zip(body_ids, body_volume, strict=True)}
    return areas, volumes


def _gmsh_quality(report: dict[str, Any], unit_scale_to_m: float) -> dict[str, Any]:
    """Gmsh's own quality numbers from the worker report, converted to SI units."""
    q = dict(report.get("quality", {}))
    for key, power in (("min_det_jac", 3), ("min_edge", 1), ("max_edge", 1)):
        if key in q:
            q[key] = q[key] * unit_scale_to_m**power
    q["n_invalid"] = int(report.get("n_invalid", 0))
    return q


def _cad_agreement(mesh: Mesh, model: GeometryModel) -> tuple[dict[str, Any], list[str]]:
    """Mesh volume and face areas against the CAD values of the geometry model, and plain-language warnings."""
    model = model.measured()  # the settled sizes of freeform faces, not the estimate that the worker recognises them by
    areas, volumes = surface_measures(mesh)
    warnings: list[str] = []
    volume_cad = sum(b.volume for b in model.bodies)
    volume = sum(volumes.values())
    out: dict[str, Any] = {
        "volume": volume,
        "volume_cad": volume_cad,
        "volume_rel_error": abs(volume - volume_cad) / volume_cad,
        "body_volume_rel_error": {str(b.id): abs(volumes.get(b.id, 0.0) - b.volume) / b.volume for b in model.bodies},
        "limits": agreement_limits(),
    }
    if out["volume_rel_error"] > VOLUME_WARN_REL:
        warnings.append(f"the mesh volume differs from the CAD volume by {100 * out['volume_rel_error']:.3g} %")
    errors = sorted(
        ((abs(areas.get(f.id, 0.0) - f.area) / f.area, f.id, areas.get(f.id, 0.0), f.area) for f in model.faces),
        reverse=True,
    )
    out["face_area_max_rel_error"] = errors[0][0] if errors else 0.0
    out["face_area_worst"] = [
        {"face": fid, "rel_error": err, "mesh_area": a, "cad_area": cad} for err, fid, a, cad in errors[:WORST_FACES_LISTED]
    ]
    over = [(err, fid) for err, fid, _, _ in errors if err > AREA_WARN_REL]
    if over:
        warnings.append(
            f"{len(over)} face(s) differ from their CAD area by more than {100 * AREA_WARN_REL:g} % "
            f"(worst: face {over[0][1]} by {100 * over[0][0]:.3g} %)"
        )
    return out, warnings


def _certified_quality(mesh: Mesh, threads: int, allow_invalid: bool) -> tuple[dict[str, Any] | None, list[str]]:
    """The quality gate's full report (``fea.mesh.quality.mesh_quality``) as plain data, and warnings from it.

    The gate bounds the Jacobian over the whole curved element, so it sees folded elements that quadrature
    points miss. When it fails, the mesh is still returned and the reason is recorded. When it finds invalid
    elements, ``MeshError`` is raised unless ``allow_invalid``.
    """
    from fea.mesh.quality import mesh_quality

    try:
        report = mesh_quality(mesh, backend="cpu", threads=threads)
    except Exception as exc:  # noqa: BLE001 - a failing report must not cost the owner the mesh
        log.warning("the certified quality report failed: %s", exc)
        return None, [f"the certified quality report failed: {type(exc).__name__}: {exc}"]
    warnings = []
    if report.n_invalid:
        text = (f"{report.n_invalid} element(s) have no certified positive Jacobian "
                f"({report.n_inverted} inverted or flat, {report.n_uncertain} undecided)")
        if not allow_invalid:
            raise MeshError(
                f"{text} although Gmsh accepted them", code="invalid_elements", hint=_HINTS["invalid_elements"],
                details={"n_invalid": report.n_invalid, "n_inverted": report.n_inverted, "n_uncertain": report.n_uncertain,
                         "worst": [w.model_dump(mode="json") for w in report.worst if w.state != "valid"]},
            )
        warnings.append(f"{text}: do not solve on this mesh")
    return report.model_dump(exclude={"timings"}, mode="json"), warnings


def _build_mesh(model: GeometryModel, recipe: MeshRecipe, resolved: ResolvedRecipe, mesh_id: str,
                raw_path: Path, report: dict[str, Any], timings: dict[str, float]) -> Mesh:
    import h5py

    t0 = time.perf_counter()
    with h5py.File(raw_path, "r") as f:
        raw = {name: f[name][...] for name in ("nodes", "tets", "tet_body", "tri_corners", "tri_surface")}
    surface_faces = {int(s["tag"]): [int(v) for v in s["faces"]] for s in report["surfaces"]}
    face_body = {f.id: f.body for f in model.faces}
    face_other_body = {
        fid: body.id for body in model.bodies for fid in body.face_ids if face_body.get(fid, body.id) != body.id
    }
    nodes = raw["nodes"] * float(model.unit_scale_to_m)
    arrays = to_contract(nodes, raw["tets"], raw["tet_body"], raw["tri_corners"], raw["tri_surface"], surface_faces,
                         face_body, face_other_body)
    n_flipped = int(arrays.pop("n_flipped"))
    mesh = Mesh(nodes=nodes, tet_body=raw["tet_body"], **arrays)
    mesh.validate()
    missing = sorted({f.id for f in model.faces} - set(mesh.face_ids().tolist()))
    if missing:
        raise MeshError(f"the mesh has no triangles on CAD face(s) {missing[:20]}", code="empty_face", hint=_HINTS["empty_face"])
    timings["convert"] = round(time.perf_counter() - t0, 6)

    t0 = time.perf_counter()
    cad_agreement, warnings = _cad_agreement(mesh, model)
    timings["measure"] = round(time.perf_counter() - t0, 6)
    if report.get("n_invalid"):
        warnings.append(
            f"{int(report['n_invalid'])} element(s) have a non-positive Jacobian (kept because allow_invalid is set): "
            "do not solve on this mesh"
        )
    quality: dict[str, Any] | None = None
    if resolved.quality_gate:
        t0 = time.perf_counter()
        quality, gate_warnings = _certified_quality(mesh, resolved.threads, resolved.allow_invalid)
        warnings += gate_warnings
        timings["quality_gate"] = round(time.perf_counter() - t0, 6)
    for text in warnings:
        log.warning("mesh %s: %s", mesh_id, text)
    mesh.meta = {
        "mesher": "gmsh",
        "mesh_id": mesh_id,
        "geometry_id": model.id,
        "geometry_name": model.name,
        "unit_scale_to_m": model.unit_scale_to_m,
        "curved": bool(resolved.curved),  # the results code picks its exact or its quadrature path from this
        "deterministic": resolved.deterministic,
        "recipe": recipe.model_dump(mode="json"),
        "resolved": resolved.model_dump(mode="json"),
        "gmsh_options": report.get("options", {}),
        "versions": {
            "gmsh": report.get("gmsh_version"),
            "occ": report.get("occ_version"),
            "build_info": report.get("build_info"),
            "numpy": report.get("numpy_version"),
            "python": report.get("python_version"),
            "worker": report.get("worker_version"),
            "mesh_format": FORMAT_VERSION,
        },
        "counts": {"nodes": mesh.n_nodes, "tets": mesh.n_tets, "tris": mesh.n_tris,
                   "bodies": len(model.bodies), "faces": len(model.faces), "flipped_tets": n_flipped,
                   "dropped_nodes": int(report.get("dropped_nodes", 0))},
        "quality": quality,  # fea.mesh.quality.mesh_quality(...) without its timings, or None when it did not run
        "gmsh_quality": _gmsh_quality(report, float(model.unit_scale_to_m)),
        "cad_agreement": cad_agreement,
        "interfaces": report.get("fragment", {}).get("interfaces", []),
        "shared_faces": report.get("shared_faces", []),
        "conformal": bool(report.get("fragment", {}).get("applied", False)),
        "repair": report.get("repair", []),
        "warnings": warnings,
        "gmsh_messages": report.get("messages", {}),
        "timings": {**report.get("timings", {}), **timings},
    }
    if resolved.point_sizes:
        mesh.meta["point_sizes"] = point_size_report(mesh, resolved)
        for entry in mesh.meta["point_sizes"]:
            if "message" in entry:
                log.warning("mesh %s: %s", mesh_id, entry["message"])
    return mesh


def _lock(file: Any, take: bool) -> bool:
    """Take or give back the exclusive lock of an open lock file without waiting; False when another holder has it."""
    try:
        if sys.platform == "win32":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK if take else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if take else fcntl.LOCK_UN)
    except OSError:
        return False
    return True


@contextmanager
def one_writer(folder: Path, *, cancel: Any = None, timeout: float | None = None, progress: Progress | None = None) -> Iterator[bool]:
    """Hold the right to write one mesh folder; a second caller waits here until the first is done, then finds its mesh stored.

    Yields whether it had to wait. The lock is an OS file lock beside the folder (``.<mesh_id>.lock``), so it holds between the
    worker processes of two jobs as well as between threads, and the operating system drops it when its process dies.
    Raises ``JobCancelled`` when ``cancel`` says so while waiting, and ``MeshError`` (mesh_timeout) after ``timeout`` seconds."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    path = folder.with_name(f".{folder.name}.lock")
    began, waited, file = time.monotonic(), False, None
    try:
        while True:
            try:
                file = open(path, "a+b")  # noqa: SIM115 - held open for as long as the lock is
            except OSError:  # Windows: the job that just finished is removing it
                file = None
            if file is not None:
                if _lock(file, True):
                    break
                file.close()
                file = None
            if not waited and progress is not None:
                progress(None, "waiting for another job that is making the same mesh")
            waited = True
            if _is_cancelled(cancel):
                raise JobCancelled("meshing was cancelled", details={"stage": "waiting for another job"})
            if timeout is not None and time.monotonic() - began > float(timeout):
                raise MeshError(f"another job was still making the same mesh after {timeout:g} s", code="mesh_timeout", hint=_HINTS["mesh_timeout"],
                                details={"stage": "waiting for another job"})
            time.sleep(WRITER_POLL_SECONDS)
        yield waited
    finally:
        if file is not None:
            _lock(file, False)
            file.close()
            if sys.platform == "win32":  # it cannot be removed while a waiting job has it open, and then it is that job's to remove
                with suppress(OSError):
                    path.unlink()


def replace_file(src: Path, dst: Path) -> None:
    """``os.replace``, tried again for a moment when Windows refuses it because a reader has the target open."""
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(REPLACE_DELAY_S)


def _save(mesh: Mesh, folder: Path, mesh_id: str, run: _Run) -> None:
    """Write ``mesh.h5``, ``gmsh.log`` and (last, as the marker of a complete entry) ``mesh.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:8]
    tmp = folder / f"mesh.{token}.tmp"
    mesh.save(tmp)
    replace_file(tmp, folder / "mesh.h5")
    (folder / "gmsh.log").write_text("\n".join(run.lines) + "\n", encoding="utf-8")
    summary = {"id": mesh_id, "content_hash": mesh.content_hash(), "meta": mesh.meta}
    tmp = folder / f"mesh.{token}.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    replace_file(tmp, folder / "mesh.json")


def _keep_log(run: _Run, keep: Path | None, details: dict[str, Any]) -> None:
    """Attach the tail of the worker log to ``details``; with a folder to keep, write the whole log there."""
    details.setdefault("log", run.tail())
    if keep is not None:
        try:
            keep.mkdir(parents=True, exist_ok=True)
            (keep / "gmsh.log").write_text("\n".join(run.lines) + "\n", encoding="utf-8")
            details["log_path"] = str(keep / "gmsh.log")
        except OSError:
            pass


def _raise_failure(run: _Run, code: int, report_path: Path, keep: Path | None, unit_scale_to_m: float) -> None:
    """Raise the ``MeshError`` for a worker that did not finish, with its log."""
    error: dict[str, Any] = {}
    if report_path.is_file():
        try:
            error = json.loads(report_path.read_text(encoding="utf-8")).get("error", {})
        except ValueError:
            error = {}
    if not error and run.error:
        error = run.error
    details: dict[str, Any] = {"exit_code": code, "stage": run.stage, "log": run.tail(), **run.memory}
    if error.get("details"):
        details["worker"] = error["details"]
        point = error["details"].get("point")
        if point:  # the worker speaks the .brep's unit; the owner gets metres
            details["point_m"] = [float(v) * unit_scale_to_m for v in point]
        if error["details"].get("worst_points"):  # the same key as when the certified check refuses elements
            details["worst"] = [{"centroid": [float(v) * unit_scale_to_m for v in p]} for p in error["details"]["worst_points"]]
    _keep_log(run, keep, details)
    if run.memory_limit_hit:  # whatever Gmsh made of the refused allocation, this is the reason
        raise MeshError(f"Gmsh ran out of memory within its limit of {run.memory['memory_limit_bytes'] / 2**30:.3g} GB (stopped during '{run.stage}')",
                        code="mesh_out_of_memory", hint=_HINTS["mesh_out_of_memory"], details=details)
    if error:
        raise MeshError(f"meshing failed: {error.get('message', 'unknown error')}", code=error.get("code", "mesh_failed"),
                        hint=_HINTS.get(error.get("code", ""), None), details=details)
    raise MeshError(
        f"the Gmsh worker stopped during '{run.stage}' with exit code {code} and no report",
        code="worker_crashed", hint="see details['log'] for Gmsh's last messages", details=details,
    )


def generate_mesh(
    model: GeometryModel,
    recipe: MeshRecipe | None = None,
    *,
    workspace: Workspace | None = None,
    timeout: float | None = None,
    cancel: Any = None,
    progress: Progress | None = None,
    use_cache: bool = True,
    memory_limit_bytes: int | None = None,
) -> Mesh:
    """Mesh ``model`` to curved or straight TET10 with Gmsh, in a worker process.

    ``cancel`` is an event (``is_set``) or a callable that returns true or raises ``JobCancelled``;
    ``progress(fraction, message)`` follows the worker. With a ``workspace`` the mesh is saved under
    ``meshes/<mesh_id>/`` and an identical request is answered from there. A stored file that cannot be read is
    replaced by a new mesh, and ``meta["replaced_unreadable"]`` of the returned mesh says what was wrong with it.
    One caller at a time writes a mesh id: an identical request made meanwhile waits and is then answered from the store.
    There is no time limit and no memory limit unless given; ``memory_limit_bytes`` caps the worker process, and a mesh that
    needs more fails with ``mesh_out_of_memory``.
    Raises ``MeshError`` (with the worker's log in ``details``) or ``JobCancelled``.
    """
    started = time.perf_counter()
    recipe = recipe or MeshRecipe()
    resolved = resolve_recipe(model, recipe)
    if not Path(model.brep_path).is_file():
        raise MeshError(f"the cached .brep does not exist: {model.brep_path}", code="brep_missing", hint=_HINTS["brep_missing"])
    mesh_id = mesh_id_for(model, resolved)
    if workspace is None:
        return _stored_or_new(model, recipe, resolved, mesh_id, None, None, timeout, cancel, progress, use_cache, started, memory_limit_bytes)
    folder = workspace.mesh_dir(mesh_id)
    with one_writer(folder, cancel=cancel, timeout=timeout, progress=progress):
        return _stored_or_new(model, recipe, resolved, mesh_id, folder, workspace, timeout, cancel, progress, use_cache, started, memory_limit_bytes)


def _stored_or_new(model: GeometryModel, recipe: MeshRecipe, resolved: ResolvedRecipe, mesh_id: str, folder: Path | None, workspace: Workspace | None,
                   timeout: float | None, cancel: Any, progress: Progress | None, use_cache: bool, started: float,
                   memory_limit_bytes: int | None = None) -> Mesh:
    """The stored mesh of this id when there is one and it may be used, else a new one; the caller is the only writer of ``folder``."""
    unreadable: str | None = None
    if folder is not None and use_cache and (folder / "mesh.json").is_file() and (folder / "mesh.h5").is_file():
        try:
            mesh = Mesh.load(folder / "mesh.h5")
        except MeshError as exc:  # damaged, or from a newer format: the same request would fail on it every time
            unreadable = exc.message
            log.warning("the stored mesh %s cannot be read (%s: %s); meshing again", mesh_id, exc.code, exc.message)
        else:
            mesh.meta["from_cache"] = True
            if progress is not None:
                progress(1.0, "mesh loaded from the cache")
            return mesh

    if workspace is not None:
        scratch = workspace.run_dir(new_id("mesh"))
        scratch.mkdir(parents=True, exist_ok=True)
    else:
        scratch = Path(tempfile.mkdtemp(prefix="fea-mesh-"))
    keep_scratch = False
    try:
        job_path, raw_path, report_path = scratch / "job.json", scratch / "raw.h5", scratch / "report.json"
        job_path.write_text(json.dumps(_job(model, resolved, raw_path, report_path), indent=1), encoding="utf-8")
        run, code, timings = _run_worker(job_path, resolved.threads, timeout=timeout, cancel=cancel, progress=progress,
                                         memory_limit_bytes=memory_limit_bytes)
        if code != 0 or not report_path.is_file() or not raw_path.is_file():
            keep_scratch = workspace is not None
            _raise_failure(run, code, report_path, scratch if keep_scratch else None, float(model.unit_scale_to_m))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        try:
            mesh = _build_mesh(model, recipe, resolved, mesh_id, raw_path, report, timings)
        except MeshError as exc:  # found after the worker finished: the log still belongs with the error
            keep_scratch = workspace is not None
            _keep_log(run, scratch if keep_scratch else None, exc.details)
            raise
        if folder is not None:
            t0 = time.perf_counter()
            mesh.meta["timings"]["total"] = round(time.perf_counter() - started, 6)
            _save(mesh, folder, mesh_id, run)
            mesh.meta["timings"]["save"] = round(time.perf_counter() - t0, 6)
        mesh.meta["timings"]["total"] = round(time.perf_counter() - started, 6)
        mesh.meta["from_cache"] = False
        if unreadable is not None:
            mesh.meta["replaced_unreadable"] = unreadable
        if progress is not None:
            progress(1.0, f"mesh ready: {mesh.n_nodes} nodes, {mesh.n_tets} tetrahedra")
        return mesh
    finally:
        if not keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
