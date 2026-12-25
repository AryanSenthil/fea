"""Shared by the mesh commands: run a mesher, store what it made, and explain a failure so that a client can act on it.

This module registers no command. Its functions run in jobs only. Gmsh runs in its own child process
(``fea.mesh.generate``), so it never shares a process with OpenCascade, which the fallback mesher and the search for the
nearest CAD face load here.
"""

from __future__ import annotations

import importlib.metadata
import logging
import math
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from fea.commands._geometryio import StoredGeometry
from fea.commands._meshio import (
    ARRAYS_NAME,
    FTETWILD,
    GMSH,
    LOG_CHARS,
    LOG_LINES,
    RECORD_NAME,
    REPORT_NAME,
    StoredMesh,
    clip,
    digits,
    larger_than_part,
    length_text,
    make_report,
    measure_walls,
    open_mesh,
    place_text,
    write_json,
)
from fea.commands._resultio import js
from fea.core.errors import FeaError, MeshError, ToolMissingError
from fea.core.geometry import FacesById, GeometryModel
from fea.core.workspace import content_id, file_sha256, new_id
from fea.engine.registry import Context

if TYPE_CHECKING:
    from fea.core.mesh import Mesh
    from fea.core.study import MeshRecipe
    from fea.mesh.recipes import ResolvedRecipe

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Failures of Gmsh after which ``mesher='auto'`` tries fTetWild. Not among them: a broken or changed geometry
#: (bodies_overlap, geometry_mismatch, no_solid, brep_*), which the tolerant mesher would hide, and a used-up time limit.
FALLBACK_CODES = frozenset({"invalid_elements", "inverted_elements", "surface_mesh_intersects", "wrong_elements", "fragment_failed", "empty_face", "extract_failed",
                            "worker_crashed", "gmsh_error", "face_mismatch", "mesh_failed"})
#: What a failure means, where the mesher's own message is about its insides.
PLAIN = {"wrong_elements": "Gmsh could not fill the part with elements; that happens when its surface is open or crosses itself"}
#: What a next step suggests: elements this much smaller, or this much larger to save time.
FINER, COARSER = 0.5, 1.5
#: Curvature refinement suggested when the failed mesh had none.
FIRST_PER_CIRCLE = 16
#: Shortest time left for the fallback mesher to be worth starting, s.
MIN_FALLBACK_SECONDS = 5.0
#: Poor elements whose places go into an error.
PLACES_IN_ERROR = 3

Progress = Callable[[float | None, str], None]


def _scaled(ctx: Context, start: float, end: float) -> Progress:
    """The mesher's 0..1 progress as a part of the job's."""
    return lambda fraction, message: ctx.progress(None if fraction is None else start + (end - start) * fraction, message)


# ------------------------------------------------------------------------------------------------- Gmsh
def run_gmsh(ctx: Context, model: GeometryModel, recipe: MeshRecipe, *, timeout: float | None, reuse: bool, end: float,
             memory_limit_bytes: int | None = None) -> tuple[Mesh, bool]:
    """A stored Gmsh mesh of the geometry; also says whether it was there already."""
    from fea.mesh.generate import generate_mesh

    def run(use_cache: bool) -> Mesh:
        return generate_mesh(model, recipe, workspace=ctx.workspace, timeout=timeout, cancel=ctx.check_cancelled, progress=_scaled(ctx, 0.02, end), use_cache=use_cache,
                             memory_limit_bytes=memory_limit_bytes)

    mesh = run(reuse)
    if mesh.meta.get("from_cache"):
        try:
            open_mesh(ctx.workspace, mesh.meta["mesh_id"])
        except MeshError as exc:  # the arrays are good and the record beside them is not
            log.warning("%s; meshing again", exc.message)
            mesh = run(False)
            mesh.meta["replaced_unreadable"] = exc.message
    return mesh, bool(mesh.meta.get("from_cache"))


# --------------------------------------------------------------------------------------------- fTetWild
def _generate_with_one_retry(ctx: Context, model: GeometryModel, asked: MeshRecipe, *, envelope: float | None, timeout: float | None, start: float,
                             memory_limit_bytes: int | None = None) -> Mesh:
    """Run fTetWild, and once more when its process crashed: that is rare and differs from run to run.

    ``mesh.meta["crashed_attempts"]`` then tells of the crash. No other failure is tried again. The second run gets the time
    that is left; its error is raised as it is, with the first crash in its details. Only a time limit is told in other words:
    the seconds of the second run are not the ones that were asked for."""
    from fea.mesh.tetwild import generate_mesh_tetwild, worker_crashed

    runs = ctx.workspace.root / "runs"
    runs.mkdir(exist_ok=True)
    began, end, reached = time.perf_counter(), 0.85, start

    def progress(fraction: float | None, message: str) -> None:
        nonlocal reached
        if fraction is not None:
            reached = max(reached, start + (end - start) * fraction)
        ctx.progress(None if fraction is None else reached, message)

    try:
        return generate_mesh_tetwild(model, asked, envelope=envelope, progress=progress, timeout=timeout, cancel=ctx.check_cancelled, workdir=runs,
                                     memory_limit_bytes=memory_limit_bytes)
    except MeshError as exc:
        if not worker_crashed(exc):
            raise
        left = None if timeout is None else timeout - (time.perf_counter() - began)
        crash = {"message": exc.message, "exit_code": exc.details["exit_code"], "log_end": _log_end(exc)}
        if left is not None and left < MIN_FALLBACK_SECONDS:
            log.warning("%s; no time is left to run it again", exc.message)
            raise
        log.warning("%s; running it once more. Its last output: %s", exc.message, crash["log_end"])
    ctx.check_cancelled()
    ctx.progress(reached, "fTetWild crashed; running it once more")
    try:
        mesh = generate_mesh_tetwild(model, asked, envelope=envelope, progress=_scaled(ctx, reached, end), timeout=left, cancel=ctx.check_cancelled, workdir=runs,
                                     memory_limit_bytes=memory_limit_bytes)
    except MeshError as exc:
        exc.details["crashed_attempts"] = [crash]
        if exc.code != "mesh_timeout" or left is None:
            raise
        raise MeshError(f"meshing did not finish within {timeout:g} s: the first run of fTetWild crashed after {timeout - left:.1f} s, and the second had only the "
                        f"remaining {left:.1f} s (stopped during '{exc.details.get('stage')}')", code=exc.code, hint=exc.hint, details=exc.details) from exc
    mesh.meta["crashed_attempts"] = [crash]
    return mesh


def _log_end(exc: MeshError) -> str:
    """The last lines a mesher wrote before it failed."""
    return clip("\n".join(str(x) for x in exc.details.get("log", [])[-LOG_LINES:]), LOG_CHARS)


def run_tetwild(ctx: Context, model: GeometryModel, recipe: MeshRecipe, resolved: ResolvedRecipe, *, envelope: float | None, timeout: float | None, reuse: bool,
                start: float, memory_limit_bytes: int | None = None) -> tuple[Mesh, bool]:
    """A stored fTetWild mesh at the same element sizes, with the same kind of record as a Gmsh mesh."""
    from fea.core.mesh import FORMAT_VERSION
    from fea.core.study import LocalSize
    from fea.core.study import MeshRecipe as Recipe
    from fea.mesh.generate import one_writer
    from fea.mesh.tetwild import POINT_SIZE_FIELD, agreed_envelope

    envelope = agreed_envelope(envelope, recipe)  # one value, whichever way it was given: the same request, the same mesh id
    # the sizes Gmsh would use, so the fallback does not lower the fidelity in silence
    asked = Recipe(fidelity=recipe.fidelity, size=resolved.size, elements_per_circle=resolved.elements_per_circle or None, curved=False,
                   conformal_interfaces=recipe.conformal_interfaces, deterministic=False, threads=recipe.threads,
                   refinements=[LocalSize(faces=FacesById(ids=r.face_ids), size=r.size) for r in resolved.refinements],
                   point_sizes=recipe.point_sizes,
                   extra={k: v for k, v in recipe.extra.items() if k.startswith("tetwild_")})
    inputs = {"mesher": FTETWILD, "version": _version("pytetwild"), "format": FORMAT_VERSION, "geometry_id": model.id, "brep_sha256": file_sha256(model.brep_path),
              "recipe": asked.model_dump(mode="json", exclude={"threads"}), "envelope": envelope}
    if asked.point_sizes:  # meshes stored before the field was made finer around points are not what is made now
        inputs["point_size_field"] = POINT_SIZE_FIELD
    mesh_id = content_id("mesh", inputs)
    folder = ctx.workspace.mesh_dir(mesh_id)
    if not reuse and (folder / RECORD_NAME).is_file() and (folder / ARRAYS_NAME).is_file():
        mesh_id = new_id("mesh")  # fTetWild gives another mesh each time, so the stored one is kept as it is
        folder = ctx.workspace.mesh_dir(mesh_id)
    # one writer per mesh id: an identical request made meanwhile waits here and then finds the mesh stored
    with one_writer(folder, cancel=ctx.check_cancelled, timeout=timeout):
        return _tetwild_stored_or_new(ctx, model, recipe, resolved, asked, mesh_id, envelope=envelope, timeout=timeout, reuse=reuse, start=start,
                                      memory_limit_bytes=memory_limit_bytes)


def _tetwild_stored_or_new(ctx: Context, model: GeometryModel, recipe: MeshRecipe, resolved: ResolvedRecipe, asked: MeshRecipe, mesh_id: str, *,
                           envelope: float | None, timeout: float | None, reuse: bool, start: float,
                           memory_limit_bytes: int | None = None) -> tuple[Mesh, bool]:
    """The stored fTetWild mesh of this id when there is one and it may be used, else a new one; the caller is the only writer of its folder."""
    from fea.core.mesh import Mesh
    from fea.mesh.generate import replace_file

    folder = ctx.workspace.mesh_dir(mesh_id)
    unreadable: str | None = None
    if (folder / RECORD_NAME).is_file() and (folder / ARRAYS_NAME).is_file():
        if reuse:
            try:
                mesh = Mesh.load(folder / ARRAYS_NAME)
                open_mesh(ctx.workspace, mesh_id)  # the record must be readable too
            except MeshError as exc:  # damaged, or from a newer format: the new mesh takes its place
                unreadable = exc.message
                log.warning("the stored mesh %s cannot be read (%s: %s); meshing again", mesh_id, exc.code, exc.message)
            else:
                ctx.progress(1.0, "mesh loaded from the store")
                return mesh, True
        else:  # stored by the job this one waited for
            mesh_id = new_id("mesh")
            folder = ctx.workspace.mesh_dir(mesh_id)

    began = time.perf_counter()
    try:
        import fea.mesh.tetwild  # noqa: F401 - only to say what is wrong when it cannot be loaded
    except ImportError as exc:
        raise ToolMissingError(f"the mesher fTetWild cannot be loaded: {exc}", code="tool_missing", hint="run system.doctor; mesher='gmsh' does not need it") from exc
    mesh = _generate_with_one_retry(ctx, model, asked, envelope=envelope, timeout=timeout, start=start, memory_limit_bytes=memory_limit_bytes)
    ctx.check_cancelled()
    ctx.progress(0.88, "checking every element")
    mesh.meta = _as_record(mesh, model, recipe, resolved, mesh_id)
    mesh.meta["timings"]["total"] = round(time.perf_counter() - began, 6)
    folder.mkdir(parents=True, exist_ok=True)
    replace_file(mesh.save(folder / f"{ARRAYS_NAME}.tmp"), folder / ARRAYS_NAME)
    write_json(folder / RECORD_NAME, {"id": mesh_id, "content_hash": mesh.content_hash(), "meta": mesh.meta})
    if unreadable is not None:  # for this answer only, so not in the record
        mesh.meta["replaced_unreadable"] = unreadable
    return mesh, False


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _as_record(mesh: Mesh, model: GeometryModel, recipe: MeshRecipe, resolved: ResolvedRecipe, mesh_id: str) -> dict[str, Any]:
    """The fallback mesher's notes under the names that a Gmsh mesh uses, with the certified quality report."""
    from fea.mesh.quality import mesh_quality

    raw = mesh.meta
    quality = mesh_quality(mesh, backend="cpu", threads=resolved.threads)
    if quality.n_invalid and not resolved.allow_invalid:
        raise MeshError(f"{quality.n_invalid} element(s) of the fallback mesh have no certified positive Jacobian", code="invalid_elements",
                        details={"n_invalid": quality.n_invalid, "worst": [w.model_dump(mode="json") for w in quality.worst if w.state != "valid"]})
    agreement, warnings = _compare_with_cad(mesh, model, volume_told=(raw.get("volume") or {}).get("within_bound") is False)
    # what fTetWild did with the recipe, so that no answer claims curved or repeatable elements
    settings = resolved.model_dump(mode="json") | {"curved": False, "deterministic": False}
    crashed = [f"{c['message']}, so it was run once more; this mesh is of the second run" for c in raw.get("crashed_attempts") or []]
    settings["notes"] = [*crashed, *settings["notes"], *(f"fTetWild ignored {x}" for x in raw.get("ignored_options") or [])]
    seconds = {k: v for k, v in (raw.get("timings_s") or {}).items() if k != "total"}
    keep = ("envelope_m", "hausdorff", "face_tagging", "volume", "bodies", "tessellation", "ignored_options", "assumptions", "threads", "crashed_attempts", "point_sizes")
    return js({
        "mesher": FTETWILD, "mesh_id": mesh_id, "geometry_id": model.id, "geometry_name": model.name, "unit_scale_to_m": model.unit_scale_to_m,
        "curved": False, "deterministic": False, "recipe": recipe.model_dump(mode="json"), "resolved": settings,
        "versions": {"mesher": raw.get("mesher_version")},
        "counts": {"nodes": mesh.n_nodes, "tets": mesh.n_tets, "tris": mesh.n_tris, "bodies": len(model.bodies), "faces": len(mesh.face_ids())},
        "quality": quality.model_dump(exclude={"timings"}, mode="json"), "mean_ratio": raw.get("quality"), "cad_agreement": agreement,
        "interfaces": [], "shared_faces": [], "conformal": False, "repair": [], "warnings": [*(raw.get("warnings") or []), *warnings], "timings": seconds,
        **{k: raw[k] for k in keep if k in raw}})


def _compare_with_cad(mesh: Mesh, model: GeometryModel, *, volume_told: bool) -> tuple[dict[str, Any], list[str]]:
    """Volume and face areas against the CAD values, in the form ``fea.mesh.generate`` records them."""
    from fea.mesh.generate import (
        AREA_WARN_REL,
        VOLUME_WARN_REL,
        WORST_FACES_LISTED,
        agreement_limits,
        surface_measures,
    )

    model = model.measured()  # the settled sizes of freeform faces, not the first estimate
    areas, volumes = surface_measures(mesh)
    cad = sum(b.volume for b in model.bodies)
    volume = sum(volumes.values())
    out: dict[str, Any] = {"volume": volume, "volume_cad": cad, "volume_rel_error": abs(volume - cad) / cad if cad > 0 else None,
                           "body_volume_rel_error": {str(b.id): abs(volumes.get(b.id, 0.0) - b.volume) / b.volume for b in model.bodies if b.volume > 0},
                           "limits": agreement_limits()}
    errors = sorted(((abs(areas.get(f.id, 0.0) - f.area) / f.area, f.id, areas.get(f.id, 0.0), f.area) for f in model.faces if f.area > 0), reverse=True)
    out["face_area_max_rel_error"] = errors[0][0] if errors else None
    out["face_area_worst"] = [{"face": i, "rel_error": e, "mesh_area": a, "cad_area": c} for e, i, a, c in errors[:WORST_FACES_LISTED]]
    warnings = []
    if not volume_told and out["volume_rel_error"] is not None and out["volume_rel_error"] > VOLUME_WARN_REL:
        warnings.append(f"the mesh volume differs from the CAD volume by {100 * out['volume_rel_error']:.3g} %")
    over = [e for e in errors if e[0] > AREA_WARN_REL]
    if over:
        warnings.append(f"{len(over)} face(s) differ from their CAD area by more than {100 * AREA_WARN_REL:g} % (worst: face {over[0][1]} by {100 * over[0][0]:.3g} %)"
                        + ("; where bodies touch, a face has triangles on its free part only" if len(model.bodies) > 1 else ""))
    return out, warnings


# ------------------------------------------------------------------------------------------- the report
def finish(ctx: Context, mesh: Mesh, geometry: StoredGeometry, *, asked: str, fallback: dict[str, Any] | None, gate_accepted: bool) -> StoredMesh:
    """Write ``report.json`` for a new mesh, or for a stored one that has none, and return the stored record."""
    ctx.progress(0.95, "finding the joined faces, the poorest elements and the thinnest wall")
    stored = open_mesh(ctx.workspace, mesh.meta["mesh_id"])
    old = stored.report
    # a stored mesh keeps the reason it was made for; a fallback that happened now is newer than that
    if not old or (fallback and not old.get("fallback")):
        write_json(stored.folder / REPORT_NAME, js(make_report(mesh, stored.meta, str(stored.record.get("content_hash")), geometry, asked=asked, fallback=fallback,
                                                              gate_accepted=gate_accepted)))
        stored = open_mesh(ctx.workspace, stored.id)
    elif "through_wall" not in old:  # stored before the walls were measured
        write_json(stored.folder / REPORT_NAME, js(old | {"through_wall": measure_walls(mesh)}))
        stored = open_mesh(ctx.workspace, stored.id)
    return stored


# --------------------------------------------------------------------------------------------- failures
def explain(exc: MeshError, model: GeometryModel, resolved: ResolvedRecipe, *, mesher: str, timeout: float | None, recipe: Any = None) -> MeshError:
    """The same error with the place in metres in its message, a next step with numbers in its hint, and short details.

    ``recipe`` is the recipe as it was given (a ``MeshRecipe``). A length in it that is larger than the whole part is nearly
    always millimetres read as metres: the hint then leads with what mesh.plan says about it."""
    points = _places(exc)
    spots = [{"position_m": [digits(v) for v in p], **_nearest_face(model, p)} for p in points[:PLACES_IN_ERROR]]
    message = PLAIN.get(exc.code, exc.message)
    if spots:
        first = spots[0]
        message += f"; near {place_text(points[0])}" + (f" on or beside face {first['nearest_face']}" if first.get("nearest_face") else "")
    details: dict[str, Any] = {"mesher": mesher, **({"mesher_says": clip(exc.message, 300)} if exc.code in PLAIN else {})}
    if spots:
        details["places"] = spots
    details["used"] = {"size_m": digits(resolved.size), "min_size_m": digits(resolved.min_size), "elements_per_circle": resolved.elements_per_circle, "curved": resolved.curved and mesher == GMSH}
    for key in ("stage", "n_invalid", "log_path", "crashed_attempts", "memory_limit_bytes", "memory_used_bytes"):
        if exc.details.get(key) is not None:
            details[key] = js(exc.details[key])
    if exc.details.get("log"):
        details["log_end"] = _log_end(exc)
    return MeshError(message, code=exc.code, hint=_hint(exc, model, resolved, mesher, timeout, recipe), details=details)


def _hint(exc: MeshError, model: GeometryModel, resolved: ResolvedRecipe, mesher: str, timeout: float | None, recipe: Any) -> str:
    """The next step; first the lengths that are larger than the part, in the words of mesh.plan.

    When the element size itself is larger than the part, the usual step (half or twice that size) would lead nowhere and is left out."""
    step = _next_step(exc, model, resolved, mesher, timeout)
    if recipe is None:
        return step
    given = recipe.model_dump(mode="json")
    told = larger_than_part(given, resolved.model_dump(mode="json"))
    if not told:
        return step
    size = given.get("size")
    if isinstance(size, (int, float)) and size > resolved.model_diagonal:
        return " ".join(told)
    return " ".join(told) + f" Apart from that: {step}"


def _places(exc: MeshError) -> list[Sequence[float]]:
    """Where it happened, in m: the point the mesher names, or the centres of the worst elements."""
    found = [exc.details.get("point_m"), *(w.get("centroid") for w in exc.details.get("worst") or [])]
    return [p for p in found if p and len(p) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)]


def _nearest_face(model: GeometryModel, point: Sequence[float]) -> dict[str, Any]:
    """The CAD face nearest to a point. Loads the CAD shape, which a job may do; an error must not hide the first one."""
    try:
        from fea.geometry.select import face_distances

        distances, _ = face_distances(model, [float(v) for v in point])
    except Exception as exc:  # noqa: BLE001 - only an addition to an error that is about to be raised
        log.warning("no nearest face for an error message: %s", exc)
        return {}
    return {"nearest_face": distances[0][1], "distance_m": digits(distances[0][0], 3)} if distances else {}


def _next_step(exc: MeshError, model: GeometryModel, resolved: ResolvedRecipe, mesher: str, timeout: float | None) -> str:
    """What to try, with the numbers of this run."""
    used = f"this run used elements of {length_text(resolved.size)}"
    finer = f"size='{length_text(resolved.size * FINER)}'"
    circle = resolved.elements_per_circle
    round_faces = f"elements_per_circle={2 * circle if circle else FIRST_PER_CIRCLE}" + (f" (it was {circle})" if circle else " (it was off)")
    straight = ", or curved=false for straight-sided elements" if resolved.curved and mesher == GMSH else ""
    fallback = ". mesher='auto' lets fTetWild try when Gmsh fails; it moves the surface a little, so the owner must agree to its mesh" if mesher == GMSH else ""
    if exc.code in ("invalid_elements", "surface_mesh_intersects"):
        thin = "; for a thin wall give wall_thickness and elements_through_thickness" if exc.code == "surface_mesh_intersects" else ""
        return f"{used}: try {finer}, or {round_faces}{straight}{thin}{fallback}"
    if exc.code == "mesh_timeout":
        longer = f"timeout={2 * timeout:g}" if timeout else "a longer timeout"
        return f"{used}: give {longer}, or larger elements, for example size='{length_text(resolved.size * COARSER)}'; mesh.plan estimates the time"
    if exc.code == "mesh_out_of_memory":
        return f"{used}: give larger elements, for example size='{length_text(resolved.size * COARSER)}', or refine only the faces that matter" + (
            ". The limit is this run's memory_limit_gb: a larger one, or none, allows more" if exc.details.get("memory_limit_bytes") else "")
    if exc.code == "bodies_overlap":
        return "correct the overlap in CAD (geometry.gate names the bodies), or give conformal_interfaces=false to mesh the bodies separately; they are then not joined"
    if exc.code == "geometry_mismatch" and any(f.body == 0 for f in model.faces):
        return ("the part has faces that belong to no solid body, which Gmsh cannot mesh: repair it in CAD. mesher='tetwild' can close such a part, but it "
                "invents surface to do so, so the owner must agree to that mesh")
    if exc.code == "wrong_elements":
        return f"repair the part in CAD: geometry.gate names the open or crossing faces{fallback}"
    if exc.code in ("geometry_mismatch", "brep_missing", "brep_unreadable", "no_solid"):
        return "the stored CAD shape does not fit its record: import the STEP file again with geometry.import and mesh the new geometry_id"
    if exc.code == "empty_face":
        return f"{used}, smallest {length_text(resolved.min_size)}: give a smaller min_size, or remove the tiny face in CAD{fallback}"
    if exc.code in FALLBACK_CODES:
        return f"{used}: a somewhat smaller or larger size often gets past this, for example {finer}{straight}{fallback}"
    return exc.hint or f"{used}: try {finer}"


def both_failed(first: MeshError, second: FeaError) -> MeshError:
    """Gmsh and then fTetWild failed: one error with both reasons, under the code of the first."""
    told = {"code": second.code, "message": clip(second.message, 400), **{k: v for k, v in second.details.items() if k == "crashed_attempts"}}
    details = {"mesher": "gmsh, then ftetwild", **{k: v for k, v in first.details.items() if k != "mesher"}, "ftetwild_error": told}
    return MeshError(f"both meshers failed. Gmsh: {first.message}. fTetWild: {second.message}", code=first.code,
                     hint=(first.hint or "").split(". mesher='auto'")[0] + ". If that does not help, repair the part in CAD near the place named above", details=details)
