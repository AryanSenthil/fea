"""Fallback tetrahedral mesher for dirty geometry: fTetWild (pytetwild 0.4.2) inside an envelope.

Use it only after the geometry gate and healing have failed to give the main (Gmsh) mesher clean CAD
and the owner still wants an answer. fTetWild accepts any triangle soup (gaps, overlaps, unsewn faces)
and returns a valid tetrahedral mesh whose surface stays within an envelope of the input surface.

What this path gives up compared with the main mesher:

* **Straight-sided elements.** The TET10 mid-edge nodes are straight (``tet4_to_tet10``); curved CAD
  faces are faceted, and the facets may sit anywhere inside the envelope, not on the CAD surface.
* **The geometry moves.** Every boundary node may lie up to the envelope away from the CAD surface
  (plus the tessellation's chord deviation). Under the owner's rule that is a geometry change and an
  assumption needing their OK; ``mesh.meta["assumptions"]`` states it for the confidence card.
* **Face tags are approximate near sharp edges.** Faces are re-tagged by projecting each boundary
  triangle's centroid onto the CAD tessellation; a triangle within the envelope of two faces is
  ambiguous. It goes to a face that all three corners are within the envelope of, and among those by its normal. ``meta["face_tagging"]["ambiguous_fraction"]`` reports it.
* **Not deterministic.** fTetWild seeds its random choices from ``std::random_device`` and pytetwild
  exposes no seed. Measured: the same input gives different node and element counts on every run,
  with 1 thread or 8, with or without optimization. ``meta["deterministic"]`` is ``False``.
* **Bad input can give a clean mesh of the wrong solid.** An open shell is closed with an invented cap and
  the inverted lobe of a self-crossing solid is dropped; element quality shows neither.
  ``meta["warnings"]`` (also logged) says when the surface left the envelope, a CAD face got no
  triangles or the volume is outside its bound. Read it before using the mesh.
* **It runs in a process of its own** (``tetwild_worker.py``), in a folder of its own: the fTetWild binary
  writes ``__tracked_surface.stl`` into the current folder, cannot be interrupted, and a crash of it would
  take the caller down. The CAD shape is tessellated here; everything after that happens in the worker.
* **No interface triangles between touching bodies**, ``recipe.min_size`` is ignored, and local sizes
  (``refinements``, ``elements_per_circle``, ``point_sizes``) act only through fTetWild's sizing field, which it
  applies during optimization, so they are targets rather than limits. ``meta["point_sizes"]`` says what became of
  each point. The mesher is given ``POINT_SIZE_FIELD`` times the size of a point, because its edges come out longer than
  its sizing field says; a sphere no larger than one element can still get larger elements.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fea.core import errors
from fea.core.errors import FeaError, InputError, JobCancelled, MeshError, ToolMissingError
from fea.core.geometry import GeometryModel
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import MeshRecipe
from fea.core.testing import tet4_to_tet10
from fea.core.units import to_si
from fea.mesh.recipes import POINT_SIZE_GRADING, resolve_point_sizes
from fea.mesh.surface import (
    SurfaceLocator,
    Tessellation,
    surface_checks,
    tessellate_model,
    winding_numbers,
)
from fea.mesh.tetwild_worker import (
    JOB_FILE,
    MESH_FILE,
    PROTOCOL_PREFIX,
    REPORT_FILE,
    SURFACE_FILE,
    write_surface,
)

if TYPE_CHECKING:
    from fea.engine.affinity import Lane

log = logging.getLogger(__name__)

#: Envelope as a fraction of the bounding-box diagonal when none is given (fTetWild's own default).
DEFAULT_ENVELOPE_REL = 1e-3
#: Target edge length as a fraction of the bounding-box diagonal when ``recipe.size`` is None.
DEFAULT_EDGE_LENGTH_REL = {"quick": 0.1, "accurate": 0.05, "custom": 0.05}
#: Chord deviation of the CAD tessellation fed to fTetWild, as a fraction of the envelope.
TESSELLATION_TO_ENVELOPE = 0.25
#: Triangles of a later body lying within this many envelopes of an earlier body's surface, facing the
#: opposite way, are a coincident interface of touching bodies; one copy is withheld from fTetWild.
COINCIDENT_TOL_ENVELOPES = 0.5
#: "Facing the opposite way" means the normals' dot product is below minus this.
COINCIDENT_COS = 0.9
#: A boundary triangle is ambiguous when a second CAD face lies within this many envelopes of its nearest.
AMBIGUITY_TOL_ENVELOPES = 1.0
#: A boundary triangle is "outside the envelope" when its centroid is farther than this many envelopes
#: (plus the tessellation deflection) from every CAD face.
OUTSIDE_TOL_ENVELOPES = 1.0
#: Threads for fTetWild when the recipe does not say.
DEFAULT_THREADS = 8
#: fTetWild sees coordinates shifted to the centre and scaled (by a power of two) to about this diagonal,
#: so its absolute internal thresholds behave the same for a 10 mm part and a 2 m part.
NORMALIZED_DIAGONAL = 100.0
#: fTetWild stops optimizing when the AMIPS energy reaches this (its default).
DEFAULT_STOP_ENERGY = 10.0
#: Optimization passes (fTetWild's default).
DEFAULT_MAX_ITERATIONS = 80
#: Local size grows by this much per unit distance from a refined face.
SIZING_GRADING = 0.5
#: The sizing field holds this many times the size asked for around a point. fTetWild's edges are longer than its field says and differ
#: from run to run. Mean edge in the sphere over the size asked for, at 1.0 and at 0.8: in a flat block 1.26 (1.18 to 1.36, 12 meshes)
#: and 1.05 (0.97 to 1.17, 14 meshes), on a tube 1.09 and 0.91, inside its wall 1.10 and 0.95 (5 meshes each). The spread stays the same
#: (standard deviation 0.06 in the block); what goes is the excess. It takes about 15 to 50 percent more elements in the whole mesh of those parts, and up
#: to a fifth more time in the mesher. Other settings do not help: 5 passes give what 80 give (the stop energy is
#: reached before), and with a stop energy of 5 the block's mesh was not ready after ten minutes, where 10 takes a second.
POINT_SIZE_FIELD = 0.8
#: Background grid cells along the longest side of the sizing field.
SIZING_GRID_CELLS = 40
#: The grid gets extra planes around the spheres of the point sizes, in the order given, until it would have more points than this
#: (about ten spheres that share no plane). A sphere beyond that and smaller than a grid cell may be missed; the mesh record tells.
SIZING_GRID_POINTS = 500_000
#: The sampled Hausdorff distance uses every point up to this many per direction, then every second one, ...
#: (so fewer than twice this many).
HAUSDORFF_MAX_POINTS = 100_000
#: Two envelopes are the same value when they agree to this (one may have come through text with units).
ENVELOPE_SAME_REL = 1e-9
#: Option names read from ``recipe.extra``.
EXTRA_ENVELOPE_REL = "tetwild_envelope_rel"
EXTRA_STOP_ENERGY = "tetwild_stop_energy"
EXTRA_MAX_ITERATIONS = "tetwild_max_iterations"
EXTRA_COARSEN = "tetwild_coarsen"
EXTRA_TESSELLATION_RATIO = "tetwild_tessellation_ratio"

#: The worker script (a separate process).
WORKER_PATH = Path(__file__).with_name("tetwild_worker.py")
#: How often cancel and timeout are checked while the worker is silent, s.
POLL_SECONDS = 0.05
#: How long to wait for a worker that has closed its output, or was killed, to be gone, s.
EXIT_WAIT_SECONDS = 30.0
#: Lines of the worker's own output kept for error details.
LOG_TAIL_LINES = 60
#: What Windows exit codes of a crashed worker mean.
_CRASHES = {0xC0000005: "access violation", 0xC00000FD: "stack overflow", 0xC0000409: "aborted",
            0xC0000374: "heap corruption", 0xC0000135: "a DLL was not found", 3: "aborted"}
#: Tables of ``meta["bodies"]`` keyed by body id (JSON turns the ids into text on the way back).
_PER_BODY = ("tets_per_body", "volume_per_body_m3", "cad_volume_per_body_m3")

Progress = Callable[[float | None, str], None]

# Kuhn split of a grid cube into six positive tetrahedra (corner numbering as in fea.core.testing).
_KUHN = np.array([(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)])


def agreed_envelope(envelope: float | str | None, recipe: MeshRecipe) -> float | None:
    """The envelope in m from the argument and the recipe; ``InputError`` when it is given twice with different values."""
    given = {"the envelope argument": envelope, "mesh.envelope": recipe.envelope}
    values = {name: float(to_si(value, "m")) for name, value in given.items() if value is not None}
    if len(values) == 2 and not math.isclose(*values.values(), rel_tol=ENVELOPE_SAME_REL):
        raise InputError(f"the envelope is given twice: {' and '.join(f'{name} = {v:g} m' for name, v in values.items())}",
                         code="given_twice", hint="give it once")
    if recipe.envelope is not None and EXTRA_ENVELOPE_REL in (recipe.extra or {}):
        raise InputError(f"the envelope is given twice: mesh.envelope and mesh.extra['{EXTRA_ENVELOPE_REL}']", code="given_twice", hint="give it once")
    return next(iter(values.values()), None)


def generate_mesh_tetwild(
    model_or_tess: GeometryModel | Tessellation,
    recipe: MeshRecipe | None = None,
    *,
    envelope: float | str | None = None,
    progress: Progress | None = None,
    timeout: float | None = None,
    cancel: Any = None,
    workdir: str | Path | None = None,
    keep_files: bool = False,
    memory_limit_bytes: int | None = None,
    lane: Lane | None = None,
) -> Mesh:
    """Mesh a model or a triangle surface with fTetWild and return a tagged, straight-sided TET10 ``Mesh``.

    ``envelope`` (m, or text with units) bounds how far the mesh surface may move from the input
    surface; without it the recipe's ``envelope`` is used, and by default ``DEFAULT_ENVELOPE_REL`` of the
    bounding-box diagonal. Two different values are refused.

    fTetWild runs in a worker process, in a new folder inside ``workdir`` (default: the system's temporary
    folder) that is removed afterwards unless ``keep_files``; ``meta["run_folder"]`` then names it.
    ``timeout`` (s, for the whole call) and ``cancel`` (an event, or a callable that returns true or raises
    ``JobCancelled``) kill the worker; there is no time limit by default. ``memory_limit_bytes`` caps the
    worker's memory and ``lane`` pins it to a CPU lane, whose thread count is used unless the recipe sets one.

    Raises ``MeshError`` (``tetwild_failed``, ``tetwild_empty``, ``mesh_timeout``, ``mesh_out_of_memory``,
    ``worker_crashed``), ``InputError``, ``ToolMissingError`` or ``JobCancelled``. Nothing is tried again here:
    ``mesh.generate`` runs a crashed worker once more (``fea.commands._meshmake``), see ``worker_crashed``.
    """
    recipe = recipe or MeshRecipe()
    report = progress or (lambda fraction, message: None)
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    if timeout is not None and not timeout > 0:
        raise InputError(f"the timeout must be positive, got {timeout}")
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    model = model_or_tess if isinstance(model_or_tess, GeometryModel) else None
    extra = recipe.extra or {}

    # -------------------------------------------------------------- surface and sizes
    if model is not None:
        lo, hi = np.asarray(model.bbox[:3]), np.asarray(model.bbox[3:])
        diag = float(np.linalg.norm(hi - lo))
    elif isinstance(model_or_tess, Tessellation):
        diag = model_or_tess.diagonal()
    else:
        raise InputError("generate_mesh_tetwild needs a GeometryModel or a Tessellation")
    if not diag > 0:
        raise InputError("the geometry has no extent")
    envelope = agreed_envelope(envelope, recipe)
    envelope_rel_default = float(extra.get(EXTRA_ENVELOPE_REL, DEFAULT_ENVELOPE_REL))
    envelope_m = envelope_rel_default * diag if envelope is None else to_si(envelope, "m")
    if not envelope_m > 0:
        raise InputError(f"the envelope must be positive, got {envelope}")
    ignored: list[str] = []
    if recipe.min_size is not None:
        ignored.append("min_size (fTetWild has no minimum size)")
    targets = _size_targets(model, recipe, ignored)
    report(0.0, "tessellating the CAD surface")
    if _is_cancelled(cancel):
        raise JobCancelled("meshing was cancelled")
    t0 = time.perf_counter()
    if model is not None:
        ratio = float(extra.get(EXTRA_TESSELLATION_RATIO, TESSELLATION_TO_ENVELOPE))
        tess = tessellate_model(model, linear_deflection=ratio * envelope_m, relative=False)
    else:
        tess = model_or_tess
    timings["tessellate"] = time.perf_counter() - t0
    if tess.n_triangles == 0:
        raise MeshError("the surface has no triangles", code="empty_surface")
    diag = tess.diagonal()
    size_m = to_si(recipe.size, "m") if recipe.size is not None else DEFAULT_EDGE_LENGTH_REL[recipe.fidelity] * diag
    if not size_m > 0:
        raise InputError(f"the element size must be positive, got {recipe.size}")
    box = (*model.bbox[:3], *model.bbox[3:]) if model is not None else tuple(np.concatenate(tess.bbox()).tolist())
    points = resolve_point_sizes(recipe, size_m, box, [])
    job = {
        "model_id": model.id if model is not None else None,
        "body_ids": [b.id for b in model.bodies] if model is not None and len(model.bodies) == tess.n_bodies else None,
        "recipe": recipe.model_dump(mode="json"),
        "size_m": size_m,
        "envelope_m": envelope_m,
        "size_targets": [[ids, s] for ids, s in targets if s < size_m],
        "point_targets": [[list(p.point), POINT_SIZE_FIELD * p.size, p.radius] for p in points if p.transition > 0.0],
        "threads": int(recipe.threads or (lane.threads if lane is not None else DEFAULT_THREADS)),
        "stop_energy": float(extra.get(EXTRA_STOP_ENERGY, DEFAULT_STOP_ENERGY)),
        "max_iterations": int(extra.get(EXTRA_MAX_ITERATIONS, DEFAULT_MAX_ITERATIONS)),
        "coarsen": bool(extra.get(EXTRA_COARSEN, False)),
        "ignored_options": ignored,
    }
    mesh = _run_in_worker(tess, job, report, deadline, timeout, cancel, workdir, keep_files, memory_limit_bytes, lane)
    if points:
        from fea.mesh.generate import measure_point_sizes

        mesh.meta["point_sizes"] = measure_point_sizes(mesh, points)
    mesh.meta["timings_s"] = {**timings, **mesh.meta["timings_s"], "total": time.perf_counter() - t_start}
    for text in [*mesh.meta["warnings"], *(p["message"] for p in mesh.meta.get("point_sizes", []) if "message" in p)]:
        log.warning("%s", text)
    if recipe.deterministic:
        log.warning("fTetWild output is not deterministic; the recipe asked for a deterministic mesh")
    report(1.0, "fTetWild mesh ready")
    return mesh


# ------------------------------------------------------------------- the worker process
def worker_crashed(exc: FeaError) -> bool:
    """True when the fTetWild process died without a word, which a second run seldom does.

    False for a failure the worker reported, a time or memory limit, and a process that had to be killed because it did
    not end (that error has the code ``worker_crashed`` too, but no exit code)."""
    return exc.code == "worker_crashed" and "exit_code" in exc.details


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


def _run_in_worker(tess: Tessellation, job: dict[str, Any], report: Progress, deadline: float | None,
                   timeout: float | None, cancel: Any, workdir: str | Path | None, keep: bool,
                   memory_limit_bytes: int | None, lane: Lane | None) -> Mesh:
    """Write the input files, run ``tetwild_worker.py`` on them and read the mesh back; always clean up."""
    if workdir is None:
        folder = Path(tempfile.mkdtemp(prefix="fea-tetwild-"))
    else:
        folder = Path(workdir).resolve() / f"tetwild-{uuid.uuid4().hex[:12]}"
        folder.mkdir(parents=True)
    lines: deque[str] = deque(maxlen=LOG_TAIL_LINES)
    try:
        write_surface(folder / SURFACE_FILE, tess)
        (folder / JOB_FILE).write_text(json.dumps(job), encoding="utf-8")
        code, limit_hit, timings = _follow_worker(folder, job["threads"], lines, report, deadline, timeout, cancel,
                                                  memory_limit_bytes, lane)
        _raise_failure(folder, code, limit_hit, memory_limit_bytes, list(lines))
        t0 = time.perf_counter()
        mesh = Mesh.load(folder / MESH_FILE)
        timings["read_mesh"] = time.perf_counter() - t0
    except FeaError as exc:
        if keep:
            exc.details["run_folder"] = str(folder)
        raise
    finally:
        if keep:
            (folder / "worker.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            _remove_folder(folder)
    mesh.meta["timings_s"].update(timings)
    for name in _PER_BODY:
        if name in mesh.meta["bodies"]:
            mesh.meta["bodies"][name] = {int(k): v for k, v in mesh.meta["bodies"][name].items()}
    if keep:
        mesh.meta["run_folder"] = str(folder)
    return mesh


def _follow_worker(folder: Path, threads: int, log_lines: deque[str], report: Progress, deadline: float | None,
                   timeout: float | None, cancel: Any, memory_limit_bytes: int | None,
                   lane: Lane | None) -> tuple[int, bool, dict[str, float]]:
    """Run the worker to its end: (exit code, memory limit hit, timings). Cancel, timeout and errors kill it."""
    from fea.engine.winjob import JobObject, spawn_in_job

    env = {**os.environ, **{name: str(threads) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    stage = "starting fTetWild"
    timings: dict[str, float] = {}
    output: queue.Queue[str | None] = queue.Queue()

    def read(stream) -> None:
        try:
            for raw in stream:
                output.put(raw.decode("utf-8", errors="replace").rstrip())
        except (OSError, ValueError):  # the pipe was closed under the reader
            pass
        output.put(None)

    # The job object ends the worker with this process, however this process ends.
    with JobObject(memory_limit_bytes=memory_limit_bytes) as job:
        started = time.perf_counter()
        proc = spawn_in_job([sys.executable, "-I", "-u", str(WORKER_PATH), str(folder / JOB_FILE)], job, env=env,
                            cwd=folder, lane=lane, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        reader = threading.Thread(target=read, args=(proc.stdout,), name="fea-tetwild-log", daemon=True)
        reader.start()
        try:
            while True:
                if _is_cancelled(cancel):
                    raise JobCancelled("meshing was cancelled", details={"stage": stage, "pid": proc.pid})
                if deadline is not None and time.monotonic() > deadline:
                    raise MeshError(f"meshing did not finish within {timeout:g} s (stopped during '{stage}')",
                                    code="mesh_timeout", hint="raise the timeout, or use a larger size or envelope",
                                    details={"stage": stage, "pid": proc.pid, "log": list(log_lines)})
                try:
                    line = output.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                if line is None:
                    break
                text, found, event = line.partition(PROTOCOL_PREFIX)
                if text:
                    log_lines.append(text)
                if found:
                    timings.setdefault("worker_start", time.perf_counter() - started)
                    data = json.loads(event)
                    stage = data["message"]
                    log_lines.append(f"[{data['fraction']:.2f}] {stage}")
                    report(data["fraction"], stage)
            try:
                code = proc.wait(timeout=EXIT_WAIT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                raise MeshError(f"the fTetWild process did not end within {EXIT_WAIT_SECONDS:g} s of its last output",
                                code="worker_crashed", details={"pid": proc.pid, "log": list(log_lines)}) from exc
        finally:
            if job.terminate(timeout=EXIT_WAIT_SECONDS):
                reader.join()  # nothing holds the other end of the pipe any more
                proc.stdout.close()
                proc.wait()
            else:
                log.error("the fTetWild worker (pid %s) did not stop after being killed", proc.pid)
        timings["worker_wall"] = time.perf_counter() - started
        return code & 0xFFFFFFFF, bool(job.stats()["memory_limit_hit"]), timings


def _raise_failure(folder: Path, code: int, limit_hit: bool, limit: int | None, lines: list[str]) -> None:
    """Raise the worker's failure as an engine error; return quietly when it succeeded."""
    try:
        outcome = json.loads((folder / REPORT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        outcome = {}  # it died before it could write the report
    if outcome.get("ok") and code == 0:
        return
    error = outcome.get("error", {})
    details = {**error.get("details", {}), "exit_code": code, "log": lines, **({"memory_limit_bytes": limit} if limit else {})}
    if limit_hit or error.get("code") == "mesh_out_of_memory":
        cap = f" within its limit of {limit / 2**30:.3g} GiB" if limit else ""
        raise MeshError(f"fTetWild ran out of memory{cap}", code="mesh_out_of_memory",
                        hint="use a larger size or envelope, or allow more memory", details=details)
    if error:
        kind = getattr(errors, error["type"], MeshError)
        raise kind(error["message"], code=error["code"], hint=error.get("hint"), details=details)
    what = _CRASHES.get(code)
    raise MeshError(f"the fTetWild process crashed (exit code {code:#x}{', ' + what if what else ''})",
                    code="worker_crashed", details=details,
                    hint="run it again (fTetWild differs from run to run and a crash is rare); if it crashes again, "
                         "try a larger envelope or a coarser size. details['log'] ends with the stage it was in")


def _remove_folder(folder: Path) -> None:
    """Delete a run folder; Windows can hold files for a moment after a process ends."""
    for wait in (0.0, 0.05, 0.2, 0.5, 1.0):
        time.sleep(wait)
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return
    log.warning("could not remove the fTetWild run folder %s", folder)


# ------------------------------------------------------------------ inside the worker
def _mesh_surface(tess: Tessellation, job: dict[str, Any], report: Progress) -> Mesh:
    """Mesh a surface with the resolved settings of ``generate_mesh_tetwild``; ``tetwild_worker.py`` calls this."""
    from fea.mesh.generate import check_node_numbers

    timings: dict[str, float] = {}
    size_m, envelope_m, threads = job["size_m"], job["envelope_m"], job["threads"]
    diag = tess.diagonal()
    deflection = float(tess.deflection or 0.0)
    lo, hi = tess.bbox()
    center = 0.5 * (lo + hi)
    scale = 2.0 ** round(math.log2(NORMALIZED_DIAGONAL / diag))
    sizing = _sizing_field(tess, job["size_targets"], size_m, job["point_targets"])
    withheld = _coincident_copies(tess, COINCIDENT_TOL_ENVELOPES * envelope_m)
    t0 = time.perf_counter()
    _pytetwild()
    timings["load_library"] = time.perf_counter() - t0
    report(0.05, "running fTetWild")
    t0 = time.perf_counter()
    points, tet4 = _run_tetwild(
        (tess.vertices - center) * scale, tess.triangles[~withheld], size_m * scale, envelope_m / diag, threads,
        stop_energy=job["stop_energy"], max_iterations=job["max_iterations"], coarsen=job["coarsen"],
        sizing=None if sizing is None else ((sizing[0] - center) * scale, sizing[1], sizing[2] * scale),
    )
    points = points / scale + center
    timings["tetwild"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ TET10
    report(0.7, "building quadratic elements")
    t0 = time.perf_counter()
    points, tet4 = _clean_tets(points, tet4)
    nodes, tets = tet4_to_tet10(points, tet4)
    check_node_numbers(len(nodes))
    tris, tri_tet, tri_local = boundary_tris(tets)
    timings["tet10"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ face tags
    report(0.75, "tagging boundary faces")
    t0 = time.perf_counter()
    cad = SurfaceLocator(tess.vertices, tess.triangles)
    tri_face, tagging = _tag_faces(nodes, tris, tess, cad, envelope_m, deflection)
    timings["face_tags"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ bodies
    report(0.85, "assigning bodies")
    t0 = time.perf_counter()
    tet_body, bodies = _assign_bodies(points, tet4, tess, envelope_m + deflection, job["body_ids"])
    timings["bodies"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ report
    report(0.9, "measuring the envelope")
    t0 = time.perf_counter()
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=tet_body, tris=tris, tri_face=tri_face, tri_tet=tri_tet,
                tri_local=tri_local)
    hausdorff = _hausdorff(mesh, cad, tess)
    volume = _volume_report(mesh, tess, envelope_m, deflection, hausdorff["max_m"], bodies["overlap_fraction"] > 0)
    quality = _quality(points, tet4)
    warnings = _warnings(hausdorff, tagging, volume, envelope_m + deflection, tess.n_bodies)
    timings["checks"] = time.perf_counter() - t0

    mesh.meta = {
        "mesher": "ftetwild",
        "mesher_version": f"pytetwild {_pytetwild().__version__}",
        "model_id": job["model_id"],
        "recipe": job["recipe"],
        "curved": False,
        "deterministic": False,
        "n_nodes": mesh.n_nodes,
        "n_tets": mesh.n_tets,
        "n_tris": mesh.n_tris,
        "envelope_m": envelope_m,
        "envelope_rel": envelope_m / diag,
        "target_edge_length_m": size_m,
        "threads": threads,
        "sizing_field": sizing is not None,
        "interface_triangles_withheld": int(withheld.sum()),
        "ignored_options": job["ignored_options"],
        "tessellation": {
            "n_vertices": tess.n_vertices,
            "n_triangles": tess.n_triangles,
            "deflection_m": tess.deflection,
            "welded": tess.welded,
        },
        "hausdorff": hausdorff,
        "face_tagging": tagging,
        "volume": volume,
        "bodies": bodies,
        "quality": quality,
        "timings_s": timings,
        "warnings": warnings,
        "assumptions": warnings + _assumptions(envelope_m, deflection, hausdorff, tagging),
    }
    mesh.validate()
    return mesh


# ------------------------------------------------------------------------- fTetWild
def _pytetwild():
    """The pytetwild package (it brings PyVista and VTK, about half a second)."""
    try:
        import pytetwild
    except ImportError as exc:
        raise ToolMissingError(f"the mesher fTetWild cannot be loaded: {exc}", code="tool_missing",
                               hint="run system.doctor; mesher='gmsh' does not need it") from exc
    return pytetwild


def _run_tetwild(vertices, triangles, edge_length, epsilon_rel, threads, *, stop_energy, max_iterations,
                 coarsen, sizing) -> tuple[np.ndarray, np.ndarray]:
    """Call pytetwild on normalized coordinates and return (points, tets) as float64 and int64."""
    pytetwild = _pytetwild()
    kwargs: dict[str, Any] = {}
    if sizing is not None:
        kwargs = {"bg_vertices": sizing[0], "bg_tets": sizing[1], "bg_values": sizing[2]}
    try:
        points, tets = pytetwild.tetrahedralize(
            np.ascontiguousarray(vertices, dtype=np.float64),
            np.ascontiguousarray(triangles, dtype=np.int32),
            edge_length_abs=float(edge_length),
            epsilon=float(epsilon_rel),
            stop_energy=float(stop_energy),
            num_opt_iter=int(max_iterations),
            coarsen=bool(coarsen),
            num_threads=int(threads),
            optimize=True,
            quiet=True,
            **kwargs,
        )
    except Exception as exc:  # the extension raises plain RuntimeError/ValueError
        raise MeshError(f"fTetWild failed: {exc}", code="tetwild_failed",
                        hint="try a larger envelope or a coarser size") from exc
    points = np.asarray(points, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64)
    if len(tets) == 0:
        raise MeshError("fTetWild returned no elements", code="tetwild_empty",
                        hint="the surface may enclose no volume; check that it is closed or nearly closed")
    return points, tets


def _clean_tets(points: np.ndarray, tet4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop unused points and make every tetrahedron right-handed."""
    used = np.unique(tet4)
    new = np.full(len(points), -1, dtype=np.int64)
    new[used] = np.arange(len(used))
    points, tet4 = points[used], new[tet4]
    x = points[tet4]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    if (vol == 0).any():
        raise MeshError(f"fTetWild returned {int((vol == 0).sum())} flat tetrahedra", code="inverted_elements")
    flip = vol < 0
    tet4[flip] = tet4[flip][:, [0, 2, 1, 3]]
    return points, tet4


def _size_targets(model: GeometryModel | None, recipe: MeshRecipe, ignored: list[str]) -> list[tuple[list[int], float]]:
    """Face ids and the edge length (m) asked for on them, from the refinements and ``elements_per_circle``."""
    targets: list[tuple[list[int], float]] = []
    for ref in recipe.refinements:
        if ref.faces.by != "id":
            raise InputError("mesh refinements must be resolved to face ids first (resolve_study)",
                             code="unresolved_selector")
        targets.append(([int(i) for i in ref.faces.ids], to_si(ref.size, "m")))
    if recipe.elements_per_circle:
        if model is None:
            ignored.append("elements_per_circle (needs the GeometryModel for face radii)")
        else:
            for face in model.faces:
                if face.radius and face.surface_type in ("cylinder", "sphere"):
                    targets.append(([face.id], 2.0 * math.pi * face.radius / recipe.elements_per_circle))
    for ids, size in targets:
        if not size > 0:
            raise InputError(f"the element size on faces {ids} must be positive, got {size:g} m")
    if recipe.curved:
        ignored.append("curved (this mesher gives straight-sided TET10)")
    return targets


def _planes_at_points(axes: list[np.ndarray], points: list[tuple[list[float], float, float]], h: float) -> list[np.ndarray]:
    """The grid's axes with planes at the radius and half the radius of each sphere, so that a sphere smaller than a cell is not missed."""
    for point, _, radius in points:
        new = []
        for axis, c in zip(axes, point, strict=True):
            planes = c + radius * np.array([-1.0, -0.5, 0.5, 1.0])
            planes = planes[(planes > axis[0]) & (planes < axis[-1])]
            gap = np.abs(planes[:, None] - axis).min(axis=1)
            new.append(np.sort(np.concatenate([axis, planes[gap > min(1e-3 * h, 0.1 * radius)]])))
        if math.prod(len(a) for a in new) > SIZING_GRID_POINTS:
            break
        axes = new
    return axes


def _sizing_field(tess: Tessellation, targets: list[tuple[list[int], float]], size_m: float,
                  points: list[tuple[list[float], float, float]] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Background grid of target edge lengths for local refinements, or None when there are none.

    ``targets`` are faces with a size; ``points`` are spheres (centre, size, radius), outside which the size grows as with Gmsh."""
    if not targets and not points:
        return None
    lo, hi = tess.bbox()
    pad = 0.05 * (hi - lo).max() + size_m
    lo, hi = lo - pad, hi + pad
    h = (hi - lo).max() / SIZING_GRID_CELLS
    counts = np.maximum(1, np.ceil((hi - lo) / h).astype(int))
    axes = [np.linspace(lo[k], lo[k] + counts[k] * h, counts[k] + 1) for k in range(3)]
    axes = _planes_at_points(axes, points, h)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    nx, ny, nz = (len(a) - 1 for a in axes)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
    cube = np.column_stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                            nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)])
    bg_tets = cube[:, _KUHN].reshape(-1, 4)
    x = grid[bg_tets]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0])
    bg_tets[vol < 0] = bg_tets[vol < 0][:, [0, 2, 1, 3]]
    values = np.full(len(grid), size_m)
    for ids, s in targets:
        tri_idx = tess.face_triangles(ids)
        if len(tri_idx) == 0:
            continue
        dist, _, _ = SurfaceLocator(tess.vertices, tess.triangles[tri_idx]).nearest(grid)
        values = np.minimum(values, s + SIZING_GRADING * dist)
    for point, s, radius in points:
        outside = np.maximum(np.linalg.norm(grid - np.asarray(point), axis=1) - radius, 0.0)
        values = np.minimum(values, s + POINT_SIZE_GRADING * outside)
    return grid, bg_tets.astype(np.int32), values


def _coincident_copies(tess: Tessellation, tol: float) -> np.ndarray:
    """Mask of triangles that duplicate an earlier body's surface with opposite orientation.

    Two touching bodies that do not share topology bring their common face twice, facing opposite ways.
    fTetWild's inside test then sees the two copies cancel and can drop a whole body (measured: a shaft
    inside a tube vanished). Withholding the later body's copy keeps the interface as one constraint
    surface and both bodies inside. Faces shared topologically appear once and are never withheld.
    """
    drop = np.zeros(tess.n_triangles, dtype=bool)
    if tess.n_bodies < 2:
        return drop
    _, normals = tess.areas_normals()
    centroid = tess.vertices[tess.triangles].mean(axis=1)
    for b in range(2, tess.n_bodies + 1):
        earlier_faces = np.concatenate(tess.body_faces[: b - 1])
        idx, sign = tess.body_triangles(b)
        own = ~np.isin(tess.tri_face[idx], earlier_faces)
        idx, sign = idx[own], sign[own]
        if len(idx) == 0:
            continue
        earlier = np.vstack([tess.body_surface(e) for e in range(1, b)])
        if len(earlier) == 0:
            continue
        x = tess.vertices[earlier]
        n_earlier = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        n_earlier /= np.maximum(np.linalg.norm(n_earlier, axis=1), 1e-300)[:, None]
        dist, nearest, _ = SurfaceLocator(tess.vertices, earlier).nearest(centroid[idx])
        facing = np.einsum("ij,ij->i", normals[idx] * sign[:, None], n_earlier[nearest])
        drop[idx[(dist <= tol) & (facing < -COINCIDENT_COS)]] = True
    return drop


# ------------------------------------------------------------------------ face tags
#: The corners of a triangle choose only among faces whose normal agrees with its own nearly as well as the best one does: the cosine may be this much
#: lower. A sliver tilted by 40 degrees at an edge has 0.77 and 0.64 with the two faces, one lying flat on a face has 1 and 0.
CORNER_COS_MARGIN = 0.5


def _tag_faces(nodes, tris, tess: Tessellation, cad: SurfaceLocator, envelope: float,
               deflection: float) -> tuple[np.ndarray, dict[str, Any]]:
    """CAD face id of every boundary triangle: the nearest face; where several are within the envelope, one that no corner is
    farther from than the envelope, then the one with the closest normal. A sliver at an edge can be tilted by 40 degrees, and its
    normal alone then names the face on the other side. The corners do not choose a face that the triangle points against or stands across
    (``CORNER_COS_MARGIN``): in a sheet as thin as the envelope both sides are near, and so is the wall beside a triangle at the rim."""
    x = nodes[tris[:, :3]]
    centroid = x.mean(axis=1)
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    tol = AMBIGUITY_TOL_ENVELOPES * envelope
    pairs = cad.near(centroid, slack=tol)
    face = tess.tri_face[pairs.tri].astype(np.int64)
    _, cad_normal = tess.areas_normals()
    align = np.einsum("ij,ij->i", normal[pairs.query], cad_normal[pairs.tri])
    # best pair per (query, face): smallest distance
    order = np.lexsort((pairs.dist, face, pairs.query))
    q, f, d, a = pairs.query[order], face[order], pairs.dist[order], align[order]
    first = np.r_[True, (q[1:] != q[:-1]) | (f[1:] != f[:-1])]
    q, f, d, a = q[first], f[first], d[first], a[first]
    n_faces_near = np.bincount(q, minlength=len(tris))
    nearest_face = tess.tri_face[pairs.nearest_tri].astype(np.int64)
    away = np.zeros(len(q), dtype=bool)  # a corner is farther from this face than the envelope
    several = np.flatnonzero(n_faces_near > 1)
    if len(several):
        corners = cad.near(x[several].reshape(-1, 3), slack=tol)
        close = corners.dist <= envelope * (1.0 + 1e-6)
        stride = tess.n_faces + 1
        key = np.unique(corners.query[close].astype(np.int64) * stride + tess.tri_face[corners.tri[close]])  # one per corner and face
        within, count = np.unique(key // stride // 3 * stride + key % stride, return_counts=True)
        row = np.full(len(tris), -1, dtype=np.int64)
        row[several] = np.arange(len(several))
        away = (row[q] >= 0) & ~np.isin(row[q] * stride + f, within[count == 3])
    best = np.full(len(tris), -np.inf)
    np.maximum.at(best, q, a)
    unlike = (a < best[q] - CORNER_COS_MARGIN) | ((a <= 0.0) & (best[q] > 0.0))
    # choose: a normal that agrees, all corners near, best normal alignment, then smaller distance, then lower face id
    order = np.lexsort((f, d, -a, away, unlike, q))
    q, f = q[order], f[order]
    pick = np.r_[True, q[1:] != q[:-1]]
    chosen = np.empty(len(tris), dtype=np.int64)
    chosen[q[pick]] = f[pick]
    outside = pairs.dmin > OUTSIDE_TOL_ENVELOPES * envelope + deflection
    present = np.bincount(chosen, minlength=tess.n_faces + 1)[1:]
    has_cad = np.bincount(tess.tri_face, minlength=tess.n_faces + 1)[1:] > 0
    n = max(len(tris), 1)
    stats = {
        "method": "nearest CAD face of the centroid; faces within the tolerance decided by the distance of the corners, then by normal",
        "ambiguity_tolerance_m": tol,
        "ambiguous_fraction": float((n_faces_near > 1).sum() / n),
        "not_the_nearest_face_fraction": float((chosen != nearest_face).sum() / n),
        "outside_envelope_fraction": float(outside.sum() / n),
        "max_centroid_distance_m": float(pairs.dmin.max()) if len(tris) else 0.0,
        "faces_without_triangles": (np.flatnonzero((present == 0) & has_cad) + 1).tolist(),
    }
    return chosen.astype(np.int32), stats


# --------------------------------------------------------------------------- bodies
def _assign_bodies(points, tet4, tess: Tessellation, margin: float,
                   body_ids: list[int] | None) -> tuple[np.ndarray, dict[str, Any]]:
    """Body id of every tetrahedron: the closed body surface that contains its centroid."""
    ids = np.asarray(body_ids if body_ids is not None else range(1, tess.n_bodies + 1), dtype=np.int32)
    n = len(tet4)
    if tess.n_bodies <= 1:
        return np.full(n, ids[0] if len(ids) else 1, dtype=np.int32), {
            "n_bodies": int(tess.n_bodies), "method": "single body", "uncertain_fraction": 0.0,
            "overlap_fraction": 0.0}
    centroid = points[tet4].mean(axis=1)
    surfaces = [tess.body_surface(b) for b in range(1, tess.n_bodies + 1)]
    boxes = []
    for tris in surfaces:
        if len(tris) == 0:  # nothing of this body was triangulated: no element belongs to it
            boxes.append((np.full(3, np.inf), np.full(3, -np.inf)))
            continue
        v = tess.vertices[np.unique(tris)]
        boxes.append((v.min(axis=0) - margin, v.max(axis=0) + margin))
    inside_box = np.stack([((centroid >= lo) & (centroid <= hi)).all(axis=1) for lo, hi in boxes], axis=1)
    n_box = inside_box.sum(axis=1)
    winding = np.where(inside_box, 1.0, 0.0)
    need = n_box != 1
    if need.any():
        for b, tris in enumerate(surfaces):
            rows = np.flatnonzero(need & (inside_box[:, b] | (n_box == 0)))
            if len(rows) and len(tris):
                winding[rows, b] = winding_numbers(centroid[rows], tess.vertices, tris)
    best = np.argmax(winding, axis=1)
    top = winding[np.arange(n), best]
    stats = {
        "n_bodies": int(tess.n_bodies),
        "method": "bounding box, then generalized winding number where boxes overlap",
        "winding_evaluations": int(need.sum()),
        "uncertain_fraction": float((top < 0.5).sum() / max(n, 1)),
        "overlap_fraction": float(((winding > 0.5).sum(axis=1) > 1).sum() / max(n, 1)),
        "tets_per_body": {int(i): int(c) for i, c in zip(ids, np.bincount(best, minlength=len(ids)), strict=True)},
        "volume_per_body_m3": {int(i): float(v) for i, v in zip(
            ids, np.bincount(best, weights=_tet_volumes(points, tet4), minlength=len(ids)), strict=True)},
    }
    if tess.body_volume_cad is not None and len(tess.body_volume_cad) == len(ids):
        stats["cad_volume_per_body_m3"] = {int(i): float(v) for i, v in zip(ids, tess.body_volume_cad, strict=True)}
    return ids[best].astype(np.int32), stats


def _tet_volumes(points, tet4) -> np.ndarray:
    x = points[tet4]
    return np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0


# ------------------------------------------------------------------------- reports
def _hausdorff(mesh: Mesh, cad: SurfaceLocator, tess: Tessellation) -> dict[str, float]:
    """Sampled two-sided distance between the mesh surface and the CAD tessellation, m."""
    corners = mesh.tris[:, :3]
    x = mesh.nodes[corners]
    mesh_pts = np.vstack([mesh.nodes[np.unique(corners)], x.mean(axis=1), 0.5 * (x[:, 0] + x[:, 1]),
                          0.5 * (x[:, 1] + x[:, 2]), 0.5 * (x[:, 2] + x[:, 0])])
    mesh_pts = mesh_pts[:: max(1, len(mesh_pts) // HAUSDORFF_MAX_POINTS)]
    d_mesh_to_cad, _, _ = cad.nearest(mesh_pts)
    surface = SurfaceLocator(mesh.nodes, corners)
    cad_pts = np.vstack([tess.vertices, cad.samples])
    cad_pts = cad_pts[:: max(1, len(cad_pts) // HAUSDORFF_MAX_POINTS)]
    d_cad_to_mesh, _, _ = surface.nearest(cad_pts)
    out = {
        "mesh_to_cad_m": float(d_mesh_to_cad.max()),
        "mesh_to_cad_mean_m": float(d_mesh_to_cad.mean()),
        "cad_to_mesh_m": float(d_cad_to_mesh.max()),
        "cad_to_mesh_mean_m": float(d_cad_to_mesh.mean()),
        "n_points": int(len(mesh_pts) + len(cad_pts)),
    }
    out["max_m"] = max(out["mesh_to_cad_m"], out["cad_to_mesh_m"])
    out["bound_to_true_cad_m"] = out["max_m"] + float(tess.deflection or 0.0)
    return out


def _volume_report(mesh: Mesh, tess: Tessellation, envelope: float, deflection: float,
                   measured_distance: float, overlap: bool) -> dict[str, Any]:
    """Mesh volume against the CAD volume, with the tolerance the envelope allows.

    A surface that stays within ``e`` of the CAD surface changes the volume by at most about
    ``e * area``; ``tolerance_bound`` uses the envelope plus the chord deviation, ``measured_bound``
    the measured two-sided distance plus the chord deviation. When bodies overlap, the CAD volume
    counts the overlap twice and no comparison is made.
    """
    mesh_v = float(mesh.corner_volumes().sum())
    cad_v, source = None, None
    if tess.body_volume_cad is not None:
        cad_v, source = float(np.sum(tess.body_volume_cad)), "B-rep"
    else:
        bodies = surface_checks(tess)["bodies"]
        if all(b["closed"] and b["consistently_oriented"] for b in bodies):
            cad_v, source = float(sum(b["volume_m3"] for b in bodies)), "closed tessellation"
    area = float(np.sum(tess.face_area_cad)) if tess.face_area_cad is not None else float(tess.areas_normals()[0].sum())
    bound = (envelope + deflection) * area
    out: dict[str, Any] = {"mesh_m3": mesh_v, "cad_m3": cad_v, "cad_source": source, "bodies_overlap": overlap,
                           "tolerance_bound_m3": bound, "measured_bound_m3": (measured_distance + deflection) * area}
    if cad_v:
        out["difference_m3"] = mesh_v - cad_v
        out["relative_difference"] = (mesh_v - cad_v) / abs(cad_v)
        out["tolerance_bound_rel"] = bound / abs(cad_v)
        out["within_bound"] = None if overlap else bool(abs(mesh_v - cad_v) <= bound)
    return out


def _quality(points, tet4) -> dict[str, float]:
    """Mean-ratio quality of the corner tetrahedra (1 = regular, 0 = flat)."""
    x = points[tet4]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0
    edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    l2 = sum(np.einsum("ij,ij->i", x[:, j] - x[:, i], x[:, j] - x[:, i]) for i, j in edges)
    q = 12.0 * np.cbrt(3.0 * np.abs(vol)) ** 2 / l2
    return {"mean_ratio_min": float(q.min()), "mean_ratio_p01": float(np.percentile(q, 1)),
            "mean_ratio_mean": float(q.mean()), "min_volume_m3": float(vol.min())}


def _warnings(hausdorff, tagging, volume, tolerance: float, n_bodies: int) -> list[str]:
    """Signs that the mesh is not the CAD part, in plain language; empty when the envelope was kept."""
    out: list[str] = []
    if hausdorff["mesh_to_cad_m"] > tolerance:
        out.append(
            f"The mesh surface lies up to {hausdorff['mesh_to_cad_m'] * 1e3:.3g} mm from any CAD surface, beyond the "
            f"{tolerance * 1e3:.3g} mm tolerance: the mesher invented surface there, as it does for open or "
            "self-crossing input. Compare the mesh with the intended part before using any result.")
    # the walls between touching or overlapping bodies are inside the mesh, so this holds for one body only
    if n_bodies == 1 and hausdorff["cad_to_mesh_m"] > tolerance:
        out.append(
            f"Part of the CAD surface is up to {hausdorff['cad_to_mesh_m'] * 1e3:.3g} mm from the mesh surface, beyond "
            f"the {tolerance * 1e3:.3g} mm tolerance: that part of the model is not in the mesh.")
    if missing := tagging["faces_without_triangles"]:
        out.append(
            f"CAD faces {missing} have no mesh triangles, so nothing can be applied to them: each is a lost sheet or "
            "lobe, a sliver, or a wall inside the mesh where bodies touch or overlap.")
    if volume.get("within_bound") is False:
        out.append(
            f"The mesh volume differs from the CAD volume by {100 * volume['relative_difference']:+.3g}%, more than the "
            f"{100 * volume['tolerance_bound_rel']:.3g}% the envelope allows (the CAD volume is itself meaningless for "
            "an open or self-crossing solid).")
    return out


def _assumptions(envelope, deflection, hausdorff, tagging) -> list[str]:
    """Plain-language statements for the confidence card."""
    return [
        f"The fallback mesher (fTetWild) was allowed to move the surface {envelope * 1e3:.3g} mm from the CAD "
        f"tessellation (measured {hausdorff['max_m'] * 1e3:.3g} mm, plus {deflection * 1e3:.3g} mm "
        "tessellation chord error). This changes the geometry and needs the owner's OK.",
        "Elements are straight-sided TET10; curved faces are faceted.",
        f"Face tags were recovered by projection; {100 * tagging['ambiguous_fraction']:.2g}% of boundary "
        "triangles were near two faces and were decided by the distance of their corners and by their normal.",
        "The fTetWild mesh is not reproducible run to run.",
    ]
