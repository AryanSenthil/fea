"""Shared by the mesh commands: read stored meshes, judge them, and put the judgement in words.

This module registers no command. A stored mesh is ``meshes/<id>/`` with ``mesh.h5`` (the arrays), ``mesh.json`` (the
mesher's record, written last) and ``report.json`` (what ``mesh.generate`` adds: why this mesher was used, the state of
the geometry check, the triangles between bodies, the CAD face nearest each poor element). Every short command works
from the two JSON files. Functions that need the arrays import NumPy-heavy modules inside their body and are called by
jobs only. Gmsh, OpenCascade and VTK are never imported here.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from fea.commands._geometryio import (
    StoredGeometry,
    check_id,
    clip,
    counted,
    failed,
    fit,
    is_id,
    looser_limits,
    metres,
    open_geometry,
    part_notes,
    ranges,
)
from fea.commands._geometryio import find_folder as geometry_folder
from fea.commands._resultio import js, listed
from fea.core.errors import FeaError, MeshError, NotFoundError
from fea.core.geometry import GeometryModel
from fea.core.workspace import Workspace
from fea.mesh.quality import QualityThresholds
from fea.mesh.walls import FEWEST_ELEMENTS, SUGGESTED_ELEMENTS

if TYPE_CHECKING:
    import numpy as np

    from fea.core.mesh import Mesh
    from fea.mesh.recipes import ResolvedRecipe
    from fea.mesh.size_check import SizeMissed

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
RECORD_NAME, ARRAYS_NAME, REPORT_NAME = "mesh.json", "mesh.h5", "report.json"
REPORT_VERSION = 1
GMSH, FTETWILD = "gmsh", "ftetwild"
TETS_PER_NODE = 0.66
#: Estimate divided by the real count: the lowest, the highest, and what nine in ten lie between. Without refined faces (584 meshes) and
#: with them (133), at sizes from 0.0025 to 1 times the part; the meshes ``fea.mesh.recipes.TRIS_PER_AREA`` was fitted to and 88 others.
ESTIMATE_RANGE, ESTIMATE_RANGE_FINE = (0.3, 2.5, 0.7, 1.4), (0.35, 2.4, 0.4, 1.7)
#: Time of ``mesh.generate`` as ``start + per_million * nodes / 1e6`` in seconds: Gmsh as a job of the engine service, worker start and storing
#: included (ten meshes, 6,800 to 879,000 nodes); fTetWild from seven runs. Measured on the first workstation, not on this machine.
GMSH_SECONDS, TETWILD_SECONDS = (2.2, 10.0), (10.0, 400.0)
#: ``mesh.generate`` refuses a mesh that is expected to have more nodes than this, unless the caller accepts it. Twenty million
#: nodes are 60 million unknowns: their stiffness matrix alone (about 80 entries in each row, 12 bytes each) takes 58 GB, more
#: than the 48 GB of the largest graphics card this was used with, before anything is solved. That is worked out, not measured.
#: Such a mesh can be stored. The largest meshes solved so far have one to two million nodes, so the limit stops slips such as
#: '1 um', not ambition.
MAX_NODES = 20_000_000
#: Elements through a wall that the thickness module suggests, from the table that it reads too.
WALL_ELEMENTS = SUGGESTED_ELEMENTS
#: Fewest elements through a wall that bend it sensibly; what a size that was given alone is held against.
FEWEST_THROUGH_WALL = FEWEST_ELEMENTS
#: A measured wall thinner than this share of the wall the recipe used is one that the average over the body did not see.
WALL_NOT_SEEN = 0.75
#: Stored meshes that mesh.plan looks through for a measured wall of the same part, newest first.
WALLS_LOOKED_AT = 60
#: Places of poor elements, interfaces and faces listed in one answer.
WORST_LISTED, INTERFACES_LISTED, FACES_LISTED = 10, 12, 5
WARNING_CHARS = 600
#: Lines and characters of the mesher's log that go into an error; the whole log stays on disk.
LOG_LINES, LOG_CHARS = 8, 700
#: Mesh files whose check mesh.info and mesh.quality remember.
FILES_REMEMBERED = 256
#: Writing a record is tried this often, this far apart (s), while Windows refuses it because a reader has the record open.
REPLACE_ATTEMPTS, REPLACE_DELAY_S = 20, 0.05
#: Differences from the CAD part below this many percent are rounding.
SMALLEST_PERCENT = 0.0001
#: Below this scaled Jacobian the quality check calls an element poor.
POOR = QualityThresholds().poor_scaled_jacobian
#: A quality measure at or above this stands for "infinite" (``fea.mesh.quality.CAP`` is 1e30).
UNBOUNDED = 1e29

Usable = Literal["yes", "ask_owner", "no"]
USABLE_DOC = ("yes: it can be used; pass on what the verdict adds. ask_owner: something about it changes the part or is not checked; tell the owner what 'ask_owner' lists and get a yes "
              "before a study uses it. no: do not use it.")


# ---------------------------------------------------------------------------------------- stored records
@dataclass
class StoredMesh:
    """One mesh of the workspace: the mesher's record and what ``mesh.generate`` added, both read from JSON."""

    folder: Path
    record: dict[str, Any]
    report: dict[str, Any]

    @property
    def id(self) -> str:
        return self.folder.name

    @property
    def meta(self) -> dict[str, Any]:
        return self.record.get("meta") or {}

    @property
    def created(self) -> str:
        """When it was made (ISO 8601, UTC): the age of ``mesh.json``, which is written once."""
        return _iso(self.folder / RECORD_NAME)

    @property
    def geometry_id(self) -> str | None:
        return self.meta.get("geometry_id")

    @property
    def mesher(self) -> str:
        return str(self.meta.get("mesher") or "unknown")


def _iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")


def record_folders(ws: Workspace) -> list[Path]:
    """Folders with a complete mesh, newest first."""
    root = ws.root / "meshes"
    if not root.is_dir():
        return []
    found = [(d.joinpath(RECORD_NAME).stat().st_mtime_ns, d.name, d) for d in root.iterdir()
             if is_id(d.name) and (d / RECORD_NAME).is_file() and (d / ARRAYS_NAME).is_file()]
    return [d for _, _, d in sorted(found, reverse=True)]


def find_folder(ws: Workspace, mesh_id: str) -> Path:
    """The folder of a stored mesh; an unknown id gives an error that lists the ids that exist."""
    check_id(mesh_id, "mesh", "mesh_3f9a1c2b7d4e", "mesh.list")  # also keeps '..' and separators out of the path
    folder = ws.mesh_dir(mesh_id)
    if not ((folder / RECORD_NAME).is_file() and (folder / ARRAYS_NAME).is_file()):
        ids = [d.name for d in record_folders(ws)]
        hint = f"stored meshes, newest first: {listed(ids, 20)}" if ids else "this workspace holds no mesh yet; run mesh.generate with a geometry_id"
        raise NotFoundError(f"no mesh '{mesh_id}' in this workspace", code="unknown_mesh", hint=hint)
    return folder


def open_mesh(ws: Workspace, mesh_id: str) -> StoredMesh:
    """Read the records of a stored mesh, without its arrays."""
    folder = find_folder(ws, mesh_id)
    try:
        record = json.loads((folder / RECORD_NAME).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or not isinstance(record.get("meta") or {}, dict):
            raise ValueError("it is not a mesh record")
    except (OSError, ValueError) as exc:
        raise MeshError(f"the record of mesh '{mesh_id}' cannot be read: {exc}", code="damaged_mesh",
                        hint="run mesh.generate again; mesh.delete removes the damaged one") from exc
    return StoredMesh(folder, record, _read_report(folder, record))


def file_problem(stored: StoredMesh) -> str | None:
    """Why the arrays of a stored mesh cannot be used (damaged, changed, a newer format), or None. It reads the whole file,
    about 0.3 s for a million nodes, and remembers the answer until the file changes."""
    file = stored.folder / ARRAYS_NAME
    state = file.stat()
    return _load_problem(str(file), state.st_mtime_ns, state.st_size)


@lru_cache(maxsize=FILES_REMEMBERED)
def _load_problem(file: str, _mtime_ns: int, _size: int) -> str | None:
    from fea.core.mesh import Mesh

    try:
        Mesh.load(file)
    except MeshError as exc:
        return exc.message
    return None


def _read_report(folder: Path, record: dict[str, Any]) -> dict[str, Any]:
    """``report.json`` when it belongs to these arrays, else an empty record (a mesh made by a script has none)."""
    path = folder / REPORT_NAME
    if not path.is_file():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("the report of mesh %s cannot be read: %s", folder.name, exc)
        return {}
    fits = isinstance(report, dict) and report.get("version") == REPORT_VERSION and report.get("content_hash") == record.get("content_hash")
    return report if fits else {}


def write_json(path: Path, data: Any) -> None:
    """Write through a temporary file, so a reader never sees half a record. Windows refuses the last step for a moment
    while another program reads the record: it is tried again ``REPLACE_ATTEMPTS`` times."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(REPLACE_DELAY_S)


def remove_folder(folder: Path) -> None:
    """Move a mesh aside under a hidden name, then delete it, so that it leaves every listing at once."""
    trash = folder.with_name(f".{folder.name}.{uuid.uuid4().hex[:8]}.deleting")
    for attempt in range(5):
        try:
            folder.rename(trash)
            break
        except PermissionError as exc:  # another program reads a file in it, often only for a moment
            if attempt == 4:
                raise FeaError(f"mesh '{folder.name}' is in use and cannot be removed", code="mesh_busy",
                               hint="wait for jobs that use it, close programs that show its files, then retry") from exc
            time.sleep(0.1)
    shutil.rmtree(trash, ignore_errors=True)
    if trash.exists():
        log.warning("could not fully remove %s", trash)


# ------------------------------------------------------------------------------------------- small texts
def digits(value: Any, n: int = 6) -> float | None:
    """A number with ``n`` digits; None when it is missing, not finite or stands for infinity."""
    if value is None or not math.isfinite(value) or abs(value) >= UNBOUNDED:
        return None
    return float(f"{float(value):.{n}g}")


def length_text(value: float) -> str:
    """A length as text that every command accepts back, e.g. ``'2.35 mm'``."""
    return f"{value:.4g} m" if abs(value) >= 1.0 else f"{1e3 * value:.3g} mm"


def place_text(point: Sequence[float]) -> str:
    return "(" + ", ".join(f"{v:.5g}" for v in point) + ") m"


def percent(value: float) -> str:
    return f"{100 * value:.3g} %" if value >= SMALLEST_PERCENT / 100 else f"less than {SMALLEST_PERCENT:g} %"


# ---------------------------------------------------------------------------------------- the estimate
class Estimate(BaseModel):
    """Rough size and time of a mesh before it is made."""

    nodes: int
    elements: int
    degrees_of_freedom: int = Field(description="Unknowns of a structural study on it, 3 per node.")
    seconds: float = Field(description="Time of mesh.generate, s.")
    basis: str = Field(description="Where the numbers come from and how far off they can be.")


def estimate(model: GeometryModel, resolved: ResolvedRecipe, mesher: str = GMSH) -> Estimate:
    """Node count from the volume and the faces, with those that get smaller elements; time from measured runs."""
    from fea.mesh.recipes import expected_nodes

    nodes = expected_nodes(model, resolved)
    start, per_million = TETWILD_SECONDS if mesher == FTETWILD else GMSH_SECONDS
    lo, hi, low, high = ESTIMATE_RANGE_FINE if resolved.refinements else ESTIMATE_RANGE
    basis = (f"Nodes from the volume and the faces, fitted to Gmsh meshes of 58 parts, where the estimate was {lo:g} to {hi:g} times the real count "
             f"({low:g} to {high:g} times in nine of ten). ")
    basis += (f"Time: {start:g} s plus {per_million / 1000:.2g} s per 1,000 nodes, from seven fTetWild runs; it varied by a factor of 5." if mesher == FTETWILD else
              f"Time: {start:g} s plus {per_million:g} s per million nodes, start and storing included, measured on the workstation this was built on.")
    if any(f.surface_type not in ("plane", "cylinder", "sphere") for f in model.faces) and resolved.elements_per_circle:
        basis += " Cones, fillets around corners and free-form faces can get smaller elements than counted here."
    return Estimate(nodes=_round(nodes), elements=_round(nodes * TETS_PER_NODE), degrees_of_freedom=_round(3 * nodes),
                    seconds=float(f"{start + per_million * nodes / 1e6:.2g}"), basis=basis)


def _round(n: float) -> int:
    return int(float(f"{n:.2g}"))


def count_text(n: float) -> str:
    """A rough count in words: ``'31 million'``; beyond a billion as a power of ten."""
    return f"{n / 1e6:.3g} million" if 1e6 <= n < 1e9 else f"{n:.2g}".replace("e+", "e") if n >= 1e9 else f"{int(n):,}"


def too_many_nodes(model: GeometryModel, resolved: ResolvedRecipe, nodes: float) -> tuple[str, str] | None:
    """Why this machine could not solve a mesh of so many nodes, and what to give instead; None when it is small enough."""
    if nodes <= MAX_NODES:
        return None
    from fea.mesh.recipes import size_for_nodes, uniform_nodes

    why = f"elements of {length_text(resolved.size)} would make about {count_text(nodes)} nodes; more than {count_text(MAX_NODES)} cannot be solved on this machine"
    if uniform_nodes(model, resolved.size) > 0.5 * MAX_NODES:
        instead = f"give larger elements, size='{length_text(1.05 * size_for_nodes(model, 0.5 * MAX_NODES))}' or more, and refine only the faces that matter"
    else:
        instead = "most of them come from the smaller elements on faces, around circles or around points: make those larger"
    return why, f"{instead}. Check the unit: a size is in metres unless it is text such as '2 mm'"


def larger_than_part(recipe: dict[str, Any], resolved: dict[str, Any]) -> list[str]:
    """Lengths of the recipe that are larger than the whole part, which is nearly always a number in mm that was read as m."""
    whole = resolved.get("model_diagonal")
    if not whole:
        return []
    given = [("size", recipe.get("size")), ("min_size", recipe.get("min_size")), ("wall_thickness", (recipe.get("extra") or {}).get("wall_thickness"))]
    given += [("size of a refinement", r.get("size")) for r in recipe.get("refinements") or []] + [("size around a point", p.get("size")) for p in recipe.get("point_sizes") or []]
    out = []
    for name, value in given:
        if not isinstance(value, (int, float)) or value <= whole:
            continue
        text = f"The {name} of {length_text(value)} is larger than the whole part ({length_text(whole)} from corner to corner), so it sets nothing."
        text += (f" A number without a unit is read as metres: {value:g} was read as {value:g} m; write '{value:g} mm' if millimetres were meant."
                 if value >= 1.0 and 1e-3 * value <= whole else " A number without a unit is read as metres; write the unit, for example '2 mm'.")
        out.append(text)
    return list(dict.fromkeys(out))


def size_note(ws: Workspace, stored: StoredMesh) -> SizeMissed | None:
    """What to say about a mesh whose elements do not have the size that was asked for; None when they have, or none was asked for."""
    from fea.mesh.size_check import size_missed

    if size_missed(stored.meta, None) is None:
        return None
    try:
        return size_missed(stored.meta, open_geometry(ws, stored.geometry_id or "").model)
    except FeaError:  # the part is gone: the record alone gives fewer reasons
        return size_missed(stored.meta, None)


# ------------------------------------------------------------------------------- elements through the walls
class ThroughWall(BaseModel):
    """Elements through the wall that has the fewest, measured on the finished mesh."""

    text: str
    asked: int | None = Field(description="Elements through the thinnest wall that the recipe asked for; null when it asked for none.")
    reached: int | None = Field(description="Whole layers of elements at the place with the fewest; null when it was not measured.")
    measured: float | None = Field(description="The same before rounding: wall thickness over the height of the elements.")
    wall: float | None = Field(description="Thickness of the wall there, m.")
    element_height: float | None = Field(description="m")
    area_share: float | None = Field(description="Share of the surface that has no more elements through it than that: 0.1 is 10 %.")
    face: int | None = Field(description="CAD face id of the place.")
    body: int | None
    position: list[float | None] | None = Field(description="x, y, z of the place, m.")


def asked_through(recipe: dict[str, Any]) -> int | None:
    """The number of elements through the wall that a recipe asks for, wherever it is written."""
    given = recipe.get("elements_through_thickness")
    return given if given is not None else (recipe.get("extra") or {}).get("elements_through_thickness")


def measure_walls(mesh: Mesh) -> dict[str, Any]:
    """Fewest elements through a wall of any body, for ``report.json``: the same measurement as on the confidence card. Up to
    a second and a half for 800,000 nodes, on the CPU. A failure must not lose the mesh, so it is only recorded."""
    try:
        from fea.mesh.thickness import AUTO_NUMPY_MAX_PAIRS
        from fea.studies.evidence import thickness_evidence

        found = thickness_evidence(mesh, device=None if mesh.n_tris**2 <= AUTO_NUMPY_MAX_PAIRS else "cpu")
        if found.elements_through is None:
            return {"reason": clip(str(found.reason or "no wall was found"), 300)}
        return {"reached": int(found.elements_through), "measured": digits(found.measured, 4), "wall": digits(found.thickness), "element_height": digits(found.element_height),
                "area_share": digits(found.area_share, 3), "face": found.face or None, "body": found.body, "position": metres(found.point) if found.point else None}
    except Exception as exc:  # noqa: BLE001 - only an addition to a mesh that is finished
        log.warning("the elements through the walls could not be measured: %s", exc)
        return {"reason": clip(f"the measurement failed: {exc}", 300)}


def _wall_words(w: dict[str, Any]) -> str:
    place = f"face {w['face']}" if w.get("face") else f"body {w['body']}" if w.get("body") else "one place"
    share = f", the fewest on {percent(w['area_share'])} of the surface" if w.get("area_share") else ""
    return f"{counted(w['reached'], 'element')} through a wall of {length_text(w['wall'])} at {place}{share}"


def through_wall(stored: StoredMesh) -> tuple[ThroughWall, list[str]]:
    """What a mesh has through its walls against what was asked for, and a note when that is too few and nobody chose it."""
    recipe, resolved = stored.meta.get("recipe") or {}, stored.meta.get("resolved") or {}
    w, asked = stored.report.get("through_wall") or {}, asked_through(recipe)
    used, given_alone = resolved.get("wall_thickness"), recipe.get("size") is not None and resolved.get("wall_thickness") is None
    if given_alone:
        basis = " The size was given, so the recipe took no wall into account."
    elif used and resolved.get("wall_thickness_source") == "estimated":
        basis = f" The recipe took a wall of {length_text(used)}: an estimate, the average over each body."
    else:
        basis = f" The recipe took the wall of {length_text(used)} that was given." if used else ""
    wish = f" {counted(asked, 'element was', 'elements were')} asked for." if asked else ""
    reached, notes = w.get("reached"), []
    if reached is None:
        text = f"The elements through the walls were not measured{': ' + w['reason'] if w.get('reason') else ''}.{wish}{basis}"
    else:
        text = f"Measured on this mesh: {_wall_words(w)}.{wish}{basis}"
        aim = max(asked or 0, FEWEST_THROUGH_WALL)
        finer = min(w["wall"] / aim, (resolved.get("size") or w["wall"]) * reached / aim)
        unseen = bool(used) and w["wall"] < WALL_NOT_SEEN * used
        if asked and reached < asked:
            notes.append(f"{counted(asked, 'element was', 'elements were')} asked for through the wall and {reached} {'was' if reached == 1 else 'were'} reached. Measured on this mesh: "
                         f"{_wall_words(w)}.{basis} size='{length_text(finer)}' comes closer, with more nodes.")
        elif reached < FEWEST_THROUGH_WALL and (given_alone or unseen):
            notes.append(f"Only {_wall_words(w)}, measured on this mesh; the stress from bending in that wall is less certain.{basis} "
                         f"size='{length_text(finer)}' puts {aim} through it, with more nodes" + (f", or wall_thickness='{length_text(w['wall'])}'." if unseen else "."))
    return ThroughWall(text=text, asked=asked, reached=reached, measured=w.get("measured"), wall=w.get("wall"), element_height=w.get("element_height"),
                       area_share=w.get("area_share"), face=w.get("face"), body=w.get("body"), position=w.get("position")), notes


def measured_wall(ws: Workspace, geometry_id: str) -> tuple[str, dict[str, Any]] | None:
    """The thinnest wall that was measured on a stored mesh of this part: the mesh id and the figures, or None."""
    best: tuple[str, dict[str, Any]] | None = None
    for folder in record_folders(ws)[:WALLS_LOOKED_AT]:
        try:
            stored = open_mesh(ws, folder.name)
        except FeaError:  # damaged, or deleted just now
            continue
        w = stored.report.get("through_wall") or {}
        if stored.geometry_id == geometry_id and w.get("wall") and (best is None or w["wall"] < best[1]["wall"]):
            best = (stored.id, w)
    return best


# ------------------------------------------------------------------------------- triangles between bodies
def inner_triangles(mesh: Mesh, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Which triangles of ``mesh.tris`` lie between two bodies, and the row of the same triangle on the other body.

    ``mesh.tris`` has the outer skin and, where bodies share nodes, the triangles between them: twice (once per side)
    where the bodies were joined by the mesher, once where one CAD face separates two bodies. The second array is -1
    where there is no partner.
    """
    import numpy as np

    inner = np.zeros(mesh.n_tris, dtype=bool)
    partner = np.full(mesh.n_tris, -1, dtype=np.int64)
    pairs = meta.get("interfaces") or []
    if pairs:
        rows = np.flatnonzero(np.isin(mesh.tri_face, np.unique(np.asarray(pairs, dtype=np.int64))))
        corners = np.sort(mesh.tris[rows, :3], axis=1)
        order = np.lexsort(corners.T[::-1])
        same = (corners[order[1:]] == corners[order[:-1]]).all(axis=1)
        a, b = rows[order[:-1][same]], rows[order[1:][same]]
        partner[a], partner[b] = b, a
        inner[a] = inner[b] = True
    shared = meta.get("shared_faces") or []
    if shared:
        inner |= np.isin(mesh.tri_face, np.asarray(shared, dtype=np.int64))
    return inner, partner


def _interfaces(mesh: Mesh, meta: dict[str, Any], model: GeometryModel, inner: np.ndarray, partner: np.ndarray) -> list[dict[str, Any]]:
    """One record per pair of CAD faces that the bodies share: faces, bodies, triangles (one side) and area."""
    import numpy as np

    area, _ = mesh.tri_areas_normals()
    out = []
    rows = np.flatnonzero(partner > np.arange(mesh.n_tris))
    ends = np.sort(np.stack([mesh.tri_face[rows], mesh.tri_face[partner[rows]]], axis=1), axis=1)
    body_of = {f.id: f.body for f in model.faces}
    for a, b in np.unique(ends, axis=0).tolist():
        mine = rows[(ends == (a, b)).all(axis=1)]
        out.append({"faces": [a, b], "bodies": [body_of.get(a, 0), body_of.get(b, 0)], "triangles": len(mine), "area": digits(area[mine].sum())})
    for fid in meta.get("shared_faces") or []:
        mine = np.flatnonzero((mesh.tri_face == fid) & inner)
        out.append({"faces": [int(fid)], "bodies": sorted(b.id for b in model.bodies if fid in b.face_ids), "triangles": len(mine), "area": digits(area[mine].sum())})
    return out


def body_groups(mesh: Mesh) -> list[list[int]]:
    """Body ids that hang together through shared nodes, one list per group; more than one group means loose parts."""
    import numpy as np

    bodies, index = np.unique(mesh.tet_body, return_inverse=True)
    root = list(range(len(bodies)))

    def find(i: int) -> int:
        while root[i] != i:
            i = root[i]
        return i

    if len(bodies) > 1:
        n = len(bodies)
        used = np.unique(mesh.tets[:, :4].astype(np.int64) * n + index.reshape(-1, 1))  # one entry per node and body
        node, body = used // n, used % n
        same = np.flatnonzero(node[1:] == node[:-1])
        for i, j in np.unique(np.stack([body[same], body[same + 1]], axis=1), axis=0).tolist():
            root[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i, b in enumerate(bodies.tolist()):
        groups.setdefault(find(i), []).append(b)
    return sorted(groups.values())


def nearest_faces(mesh: Mesh, inner: np.ndarray, points: Sequence[Sequence[float]]) -> list[tuple[int, float]]:
    """The CAD face of the mesh's surface nearest to each point, and its distance in m (from the corner triangles)."""
    import numpy as np

    from fea.mesh.surface import SurfaceLocator

    outer = np.flatnonzero(~inner)
    if not len(points) or not len(outer):
        return []
    distance, triangle, _ = SurfaceLocator(mesh.nodes, mesh.tris[outer, :3]).nearest(np.asarray(points, dtype=np.float64))
    return [(int(mesh.tri_face[outer[t]]), float(d)) for t, d in zip(triangle, distance, strict=True)]


def make_report(mesh: Mesh, meta: dict[str, Any], content_hash: str, geometry: StoredGeometry, *, asked: str, fallback: dict[str, Any] | None,
                gate_accepted: bool) -> dict[str, Any]:
    """What ``mesh.generate`` stores beside the mesher's record; needs the arrays, so it is made once."""
    model = geometry.model
    inner, partner = inner_triangles(mesh, meta)
    n_inner = int(inner.sum())
    pairs = int((partner >= 0).sum()) // 2
    interfaces = _interfaces(mesh, meta, model, inner, partner) if n_inner else []
    worst = (meta.get("quality") or {}).get("worst") or []
    near = nearest_faces(mesh, inner, [w["centroid"] for w in worst])
    return {
        "version": REPORT_VERSION, "content_hash": content_hash, "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "asked_mesher": asked, "fallback": fallback,
        "gate": gate_record(geometry, owner_accepted=gate_accepted),
        "outer_triangles": mesh.n_tris - n_inner, "interface_triangles": n_inner - pairs, "interfaces": interfaces,
        "body_groups": body_groups(mesh), "through_wall": measure_walls(mesh),
        "nearest_face": {str(w["id"]): {"face": f, "distance": digits(d)} for w, (f, d) in zip(worst, near, strict=True)}}


# ------------------------------------------------------------------------------------------ the judgement
class Counts(BaseModel):
    nodes: int
    elements: int = Field(description="10-node tetrahedra (TET10).")
    degrees_of_freedom: int = Field(description="Unknowns of a structural study, 3 per node; a thermal study has one per node.")
    bodies: int
    faces: int = Field(description="CAD faces that carry triangles.")
    outer_triangles: int | None = Field(description="Triangles on the outside of the parts.")
    interface_triangles: int | None = Field(description="Triangles between bodies that share nodes, each counted once. They are inside the part, not on its surface.")


class ElementSize(BaseModel):
    """Edge lengths of the elements, m."""

    target: float | None = Field(description="Element size the mesher aimed for, m.")
    smallest: float | None = Field(description="m")
    median: float | None = Field(description="m")
    largest: float | None = Field(description="m")


class QualitySummary(BaseModel):
    """The certified check: a proof for every element that it is not folded, over the whole curved element."""

    certified: bool = Field(description="False: the check did not run, so folded elements could be in the mesh.")
    text: str
    invalid_elements: int | None = Field(description="Folded, flat or undecided elements. Any above 0 makes the mesh unusable.")
    poor_elements: int | None = Field(description=f"Elements with a scaled Jacobian below {POOR:g}; stresses near them are less accurate.")
    worst_scaled_jacobian: float | None = Field(description="1 is a perfect element, 0 a flat one.")
    worst_aspect_ratio: float | None = Field(description="1 is a regular element.")
    smallest_angle_deg: float | None = Field(description="Smallest angle between two sides of an element, degrees.")


class FaceArea(BaseModel):
    face: int = Field(description="CAD face id.")
    relative_error: float | None = Field(description="0.01 is 1 %.")
    mesh_area: float | None = Field(description="m^2")
    cad_area: float | None = Field(description="m^2")


class CadAgreement(BaseModel):
    """How well the mesh fills the CAD part."""

    text: str
    volume: float | None = Field(description="Mesh, all bodies, m^3.")
    cad_volume: float | None = Field(description="m^3")
    volume_relative_error: float | None = Field(description="0.01 is 1 %.")
    largest_body_relative_error: float | None = Field(description="The same for the worst single body.")
    largest_face_area_relative_error: float | None
    worst_faces: list[FaceArea]


class Interface(BaseModel):
    """Where two bodies share nodes, so they move and conduct as one."""

    bodies: list[int]
    faces: list[int] = Field(description="CAD face ids, one per body; a single id when the CAD file has one face between both bodies.")
    triangles: int
    area: float | None = Field(description="Joined area, m^2.")


class Interfaces(BaseModel):
    text: str
    count: int | None = Field(description="Pairs of faces that are joined; null when it was not worked out.")
    joined: list[Interface] = Field(description=f"The first {INTERFACES_LISTED}.")
    separate_groups: list[list[int]] = Field(description="Body ids that hang together, one list per group. More than one group: the parts are not connected in this mesh.")


class MeshSummary(BaseModel):
    """What a mesh is and whether it can be used. The verdict comes first."""

    usable: Usable = Field(description=USABLE_DOC)
    verdict: str = Field(description="The judgement in words. Tell the owner this first.")
    ask_owner: list[str] = Field(description="What the owner must agree to before a study uses this mesh.")
    mesh_id: str = Field(description="Pass this to the other mesh commands and to a study.")
    geometry_id: str | None
    name: str = Field(description="Name of the part.")
    mesher: str = Field(description="gmsh, or ftetwild for the fallback mesher.")
    why_this_mesher: str
    counts: Counts
    element_size: ElementSize
    quality: QualitySummary
    through_wall: ThroughWall
    cad_agreement: CadAgreement
    interfaces: Interfaces
    warnings: list[str]
    notes: list[str] = Field(description="What else to know about the part or its record, for example a geometry check that passed only against looser limits. Pass it on to the owner.")
    seconds: float | None = Field(description="Time the mesh took when it was made, s.")


def gate_record(geometry: StoredGeometry, *, owner_accepted: bool) -> dict[str, Any]:
    """The geometry check of a part as a mesh keeps it, so that it is still known when the geometry is deleted."""
    model = geometry.model
    return {"passed": model.gate.passed, "failed": list(dict.fromkeys(c.code for c in failed(model))), "owner_accepted": owner_accepted,
            "looser_limits": looser_limits(geometry.options.get("gate") or {}), "notes": part_notes(geometry) if model.gate.passed else []}


def gate_state(ws: Workspace, stored: StoredMesh) -> dict[str, Any] | None:
    """The geometry check of the part: from the report, else from the geometry's own record, else None."""
    kept = stored.report.get("gate")
    if kept and "looser_limits" in kept:
        return kept
    try:
        geometry = open_geometry(ws, stored.geometry_id or "")
    except FeaError:
        return kept
    return gate_record(geometry, owner_accepted=False) | (kept or {})


def _notes(ws: Workspace, stored: StoredMesh, gate: dict[str, Any] | None) -> list[str]:
    """What else to know: a check that passed only against looser limits, and a geometry that is gone."""
    out = list((gate or {}).get("notes") or [])
    try:
        geometry_folder(ws, stored.geometry_id or "")
    except FeaError:
        out.append("the geometry this mesh was made from is no longer stored, so its face ids cannot be looked up or shown; the same STEP file imported "
                   "with the same options gets the same geometry_id back")
    elements, against_cad = changed_limits(stored)
    if elements:
        out.append(f"the elements of this stored mesh were judged with other quality limits than those of today ({listed(elements)}), and what is said of them here "
                   "still goes by the old ones; a study run judges them again, and so does mesh.generate with reuse=false")
    if against_cad:
        out.append(f"this stored mesh was compared with the CAD part by other limits than those of today ({listed(against_cad)}), and the warnings about its volume and "
                   "its face areas still go by the old ones; only mesh.generate with reuse=false makes that comparison again")
    return out


def changed_limits(stored: StoredMesh) -> tuple[list[str], list[str]]:
    """The limits that were changed in the code after this mesh was judged, as ``name: then, now``: those on the shape of the
    elements, and those on the difference from the CAD part. A record that does not hold its limits says nothing of them."""

    def changes(then: Any, now: dict[str, Any]) -> list[str]:
        if not isinstance(then, dict):
            return []
        return [f"{name}: {then.get(name, 'none')} then, {now.get(name, 'none')} now" for name in dict.fromkeys([*now, *then]) if then.get(name) != now.get(name)]

    against_cad = (stored.meta.get("cad_agreement") or {}).get("limits")
    if against_cad is not None:
        from fea.mesh.generate import agreement_limits

        against_cad = changes(against_cad, agreement_limits())
    return changes((stored.meta.get("quality") or {}).get("thresholds"), QualityThresholds().model_dump()), against_cad or []


def summary(ws: Workspace, stored: StoredMesh, *, unreadable: str | None = None) -> dict[str, Any]:
    """The fields of ``MeshSummary`` from the stored records alone; ``unreadable`` is what ``file_problem`` said of the arrays."""
    meta, report = stored.meta, stored.report
    counts = _counts(stored)
    quality = _quality(meta)
    warnings = _warnings(stored, counts.bodies)
    missed = size_note(ws, stored)
    if missed is not None and not missed.explained:
        warnings.append(missed.text)
    gate = gate_state(ws, stored)
    ask = _ask_owner(stored, gate, quality)
    against = " and ".join((gate or {}).get("notes") or [])  # what stands against a plain yes
    usable: Usable = "no" if quality.invalid_elements or not counts.elements else "ask_owner" if ask else "yes"
    size = (_measure(meta, "edge_length") or {})
    walls, wall_notes = through_wall(stored)
    size_notes = [missed.text] if missed is not None and missed.explained else []
    notes, verdict = _notes(ws, stored, gate) + size_notes + wall_notes, _verdict(usable, quality, ask, warnings, against)
    if unreadable:
        usable = "no"
        verdict = f"NOT USABLE: the stored mesh file cannot be read. {clip(unreadable, 500).rstrip('.')}. mesh.generate with the same arguments makes the mesh again."
        notes.append("the numbers in this answer come from the record beside the file and describe the mesh as it was made")
    return {
        "usable": usable, "verdict": verdict, "ask_owner": ask, "mesh_id": stored.id, "geometry_id": stored.geometry_id,
        "name": str(meta.get("geometry_name") or stored.id), "mesher": stored.mesher, "why_this_mesher": _why(stored), "counts": counts,
        "element_size": ElementSize(target=digits((meta.get("resolved") or {}).get("size")), smallest=digits(size.get("min")),
                                    median=digits((size.get("percentiles") or {}).get("p50")), largest=digits(size.get("max"))),
        "quality": quality, "through_wall": walls, "cad_agreement": _agreement(meta), "interfaces": _interface_summary(meta, report, counts.bodies), "warnings": warnings,
        "notes": notes, "seconds": digits((meta.get("timings") or {}).get("total"), 4)}


def _counts(stored: StoredMesh) -> Counts:
    c, report = stored.meta.get("counts") or {}, stored.report
    nodes = int(c.get("nodes") or 0)
    return Counts(nodes=nodes, elements=int(c.get("tets") or 0), degrees_of_freedom=3 * nodes, bodies=int(c.get("bodies") or 0), faces=int(c.get("faces") or 0),
                  outer_triangles=report.get("outer_triangles"), interface_triangles=report.get("interface_triangles"))


def _measure(meta: dict[str, Any], name: str) -> dict[str, Any] | None:
    return ((meta.get("quality") or {}).get("measures") or {}).get(name)


def _quality(meta: dict[str, Any]) -> QualitySummary:
    q = meta.get("quality")
    if not q or "n_invalid" not in q:
        return QualitySummary(certified=False, text="The certified quality check did not run on this mesh.", invalid_elements=None, poor_elements=None,
                              worst_scaled_jacobian=None, worst_aspect_ratio=None, smallest_angle_deg=None)
    n, bad, poor = int(q["n_tets"]), int(q["n_invalid"]), int(q["n_poor"])
    if bad:
        text = f"{bad} of {n:,} elements are folded, flat or undecided ({q['n_inverted']} folded or flat, {q['n_uncertain']} undecided)."
    else:
        text = f"All {n:,} elements are proven not to be folded; {f'{poor:,} of them' if poor else 'none'} {'is' if poor == 1 else 'are'} poor (scaled Jacobian below {q['thresholds']['poor_scaled_jacobian']:g})."
    worst = {k: (_measure(meta, k) or {}) for k in ("scaled_jacobian_curved", "aspect_ratio", "dihedral_min_deg")}
    return QualitySummary(certified=True, text=text, invalid_elements=bad, poor_elements=poor, worst_scaled_jacobian=digits(worst["scaled_jacobian_curved"].get("min"), 4),
                          worst_aspect_ratio=digits(worst["aspect_ratio"].get("max"), 4), smallest_angle_deg=digits(worst["dihedral_min_deg"].get("min"), 4))


def _agreement(meta: dict[str, Any]) -> CadAgreement:
    a = meta.get("cad_agreement") or {}
    volume, face = a.get("volume_rel_error"), a.get("face_area_max_rel_error")
    bodies = [v for v in (a.get("body_volume_rel_error") or {}).values() if v is not None]
    worst = [FaceArea(face=w["face"], relative_error=digits(w["rel_error"], 3), mesh_area=digits(w["mesh_area"]), cad_area=digits(w["cad_area"]))
             for w in (a.get("face_area_worst") or [])[:FACES_LISTED]]
    if volume is None:
        text = "The mesh was not compared with the CAD part."
    elif max(volume, face or 0.0) < SMALLEST_PERCENT / 100:
        text = f"The mesh has the volume and the face areas of the CAD part (differences below {SMALLEST_PERCENT:g} %)."
    else:
        text = f"The volume differs from the CAD part by {percent(volume)}"
        text += f"; the face areas by at most {percent(face)} (face {worst[0].face})." if face is not None and worst else "."
    return CadAgreement(text=text, volume=digits(a.get("volume")), cad_volume=digits(a.get("volume_cad")), volume_relative_error=digits(volume, 3),
                        largest_body_relative_error=digits(max(bodies), 3) if bodies else None, largest_face_area_relative_error=digits(face, 3), worst_faces=worst)


def _interface_summary(meta: dict[str, Any], report: dict[str, Any], n_bodies: int) -> Interfaces:
    known, groups = report.get("interfaces"), report.get("body_groups") or []
    if known is None:
        pairs = len(meta.get("interfaces") or []) + len(meta.get("shared_faces") or [])
        return Interfaces(text=f"The mesher's record names {counted(pairs, 'joined face pair')}; the areas were not worked out.", count=pairs, joined=[], separate_groups=[])
    if n_bodies <= 1:
        text = "One body, so there is nothing to join."
    elif not known and len(groups) == n_bodies:
        text = f"The {n_bodies} bodies share no nodes: each is a separate part in this mesh."
    elif not known:
        text = "Bodies that touch share nodes and act as one piece, as if bonded, but this mesher does not record which triangles lie between them."
        text += f" There are {len(groups)} separate groups of bodies." if len(groups) > 1 else ""
    else:
        text = f"{counted(len(known), 'pair of faces', 'pairs of faces')} joined: the bodies share nodes there and act as one piece, as if bonded."
        text += f" There are still {len(groups)} separate groups of bodies." if len(groups) > 1 else " All bodies hang together."
    joined = [Interface.model_validate(i) for i in known[:INTERFACES_LISTED]]
    return Interfaces(text=text, count=len(known), joined=joined, separate_groups=groups[:INTERFACES_LISTED])


def _warnings(stored: StoredMesh, n_bodies: int) -> list[str]:
    """Everything the mesher, the comparison with CAD and the quality limits warn about, in plain words."""
    meta, report = stored.meta, stored.report
    out = [clip(str(w), WARNING_CHARS) for w in meta.get("warnings") or []]
    out += [clip(c["message"][:1].upper() + c["message"][1:], WARNING_CHARS) for c in (meta.get("quality") or {}).get("checks") or [] if c.get("status") == "warn"]
    out += larger_than_part(meta.get("recipe") or {}, meta.get("resolved") or {})
    groups = report.get("body_groups") or []
    if n_bodies > 1 and len(groups) > 1:
        loose = "; ".join(ranges(g, 60) for g in groups[:6])
        out.append(f"The bodies are not all connected (groups: {loose}). Each group needs its own supports or a contact, or it moves freely.")
    if meta.get("repair"):
        out.append("Gmsh had to straighten or move some curved elements to repair folded ones; the check above is of the repaired mesh.")
    return out


def _ask_owner(stored: StoredMesh, gate: dict[str, Any] | None, quality: QualitySummary) -> list[str]:
    meta = stored.meta
    out = []
    if gate and not gate["passed"]:
        codes = listed(gate["failed"], 6) if gate["failed"] else "see geometry.gate"
        done = "it was meshed because that was accepted for this mesh" if gate["owner_accepted"] else "it was meshed without the check being applied"
        out.append(f"The geometry failed its check ({codes}); {done}. Results on it can be wrong; say so with each one.")
    if stored.mesher == FTETWILD:
        distance = meta.get("hausdorff") or {}
        # where bodies touch, the CAD surface is inside the mesh, so only the distance from the mesh to the CAD part counts there
        moved = distance.get("mesh_to_cad_m" if (meta.get("counts") or {}).get("bodies", 1) > 1 else "bound_to_true_cad_m")
        by = f"up to {length_text(moved)}" if moved else "a small distance"
        # 'the fallback mesher' where Gmsh was tried first, or where the record does not say; not where fTetWild was asked for
        asked_for = stored.report.get("asked_mesher") == "tetwild" and not stored.report.get("fallback")
        out.append(f"{'The mesher fTetWild, which was asked for,' if asked_for else 'The fallback mesher fTetWild'} moved the surface by {by} from the CAD part, "
                   "and curved faces are made of flat triangles.")
        if meta.get("counts", {}).get("bodies", 1) > 1:
            out.append("On this mesh it is not known which triangles lie between two bodies, so contact between them cannot be defined.")
        if meta.get("warnings"):
            out.append("There are signs that this mesh is not the CAD part; read the warnings.")
    if not quality.certified:
        out.append("The certified quality check did not run, so folded elements could be in the mesh.")
    return out


def _verdict(usable: Usable, quality: QualitySummary, ask: list[str], warnings: list[str], against: str) -> str:
    more = f" {counted(len(warnings), 'warning')} to read." if warnings else ""
    if usable == "no":
        why = f"{counted(quality.invalid_elements, 'element')} failed the certified check" if quality.invalid_elements else "it has no elements"
        return f"NOT USABLE: {why}. Do not solve on it; make another mesh with a smaller size or straight-sided elements (curved=false)."
    if usable == "ask_owner":
        return f"ASK THE OWNER FIRST: {counted(len(ask), 'point')} to agree to before a study uses this mesh. {ask[0]}{more}"
    if against:  # the owner approved those limits at the import, so this asks for no second yes, but it is never left out
        return f"USABLE, but {against}. Tell the owner. Every element passed the certified check.{more}"
    return f"USABLE: every element passed the certified check.{more}"


def _why(stored: StoredMesh) -> str:
    asked, fallback = stored.report.get("asked_mesher"), stored.report.get("fallback")
    if fallback:
        return f"Gmsh was tried first and failed ({fallback['code']}): {clip(fallback['message'], 400).rstrip('.')}. The fallback mesher fTetWild made this mesh."
    if stored.mesher == FTETWILD:
        return "fTetWild was asked for." if asked else "It is a mesh of the fallback mesher fTetWild."
    if stored.mesher == GMSH:
        return "Gmsh is the standard mesher: it keeps the CAD faces exactly and can curve the elements." + (" No fallback was needed." if asked == "auto" else "")
    return "The record does not name the mesher."


# ------------------------------------------------------------------------------------------------ quality
#: What each measure means, whether low or high values are bad, and the check that limits it.
MEASURES: dict[str, tuple[str, Literal["low", "high"] | None, str | None]] = {
    "scaled_jacobian_curved": ("Overall shape of the curved element: 1 is perfect, 0 flat, below 0 folded. A proven lower bound.", "low", "mesh.scaled_jacobian_min"),
    "scaled_jacobian": ("The same from the four corners only, without the curvature.", "low", None),
    "jacobian_ratio_min": ("How far curving squeezes the element at its worst point, relative to the straight one: 1 is not at all, 0 or less is folded.", "low", "mesh.jacobian_ratio_min"),
    "jacobian_ratio_max": ("How far curving stretches the element at its worst point: 1 is not at all.", "high", "mesh.jacobian_ratio_max"),
    "aspect_ratio": ("Slenderness: 1 is a regular element.", "high", "mesh.aspect_ratio_max"),
    "dihedral_min_deg": ("Smallest angle between two sides of an element.", "low", "mesh.dihedral_min"),
    "dihedral_max_deg": ("Largest angle between two sides of an element.", "high", "mesh.dihedral_max"),
    "curvature_deviation": ("How far a curved edge bows out, relative to its length: 0 is straight.", "high", "mesh.curvature_deviation_max"),
    "edge_length": ("Length of the element edges.", None, None),
}


class Bin(BaseModel):
    low: float | None = Field(description="Lower end of the interval.")
    high: float | None
    count: int


class MeasureRow(BaseModel):
    """Distribution of one measure over all elements."""

    name: str
    meaning: str
    unit: str = Field(description="'m', 'deg', or '1' for a pure number.")
    worse: Literal["low", "high"] | None = Field(description="Which end is bad.")
    limit: float | None = Field(description="Elements beyond this give a warning. A suggested value.")
    worst: float | None = Field(description="Null when it is unbounded or unknown.")
    median: float | None
    percent_1: float | None = Field(description="1 % of the elements (of the edges, for edge_length) are below this.")
    percent_99: float | None = Field(description="99 % are below this.")
    histogram: list[Bin] = Field(description="Number of elements per interval; values outside go into the end intervals. Empty intervals are left out.")


class WorstElement(BaseModel):
    element: int = Field(description="Element number, counted from 0.")
    body: int
    position: list[float | None] = Field(description="Centre of its corners (x, y, z), m.")
    nearest_face: int | None = Field(description="CAD face id nearest to it; null when unknown.")
    distance_to_face: float | None = Field(description="From its centre, m.")
    state: str = Field(description="valid, inverted (folded or flat), or uncertain (not proven either way).")
    beyond_limits: list[str] = Field(description="Which limits it breaks; empty when none.")
    scaled_jacobian_curved: float | None
    jacobian_ratio_min: float | None
    aspect_ratio: float | None
    dihedral_min_deg: float | None = Field(description="degrees")


class BodyQualityRow(BaseModel):
    body: int
    elements: int
    volume: float | None = Field(description="m^3")
    invalid_elements: int
    poor_elements: int
    worst_scaled_jacobian: float | None


class QualityCheckRow(BaseModel):
    name: str
    status: str = Field(description="fail: the mesh is not usable. warn: read it.")
    message: str


def measure_rows(quality: dict[str, Any]) -> list[MeasureRow]:
    limits = {c["name"]: c.get("limit") for c in quality.get("checks") or []}
    rows = []
    for name, (meaning, worse, check) in MEASURES.items():
        m = (quality.get("measures") or {}).get(name)
        if not m:
            continue
        p, edges, counts = m.get("percentiles") or {}, m.get("hist_edges") or [], m.get("hist_counts") or []
        if counts:  # the record counts values outside the intervals apart
            counts = [*counts]
            counts[0] += m.get("n_below") or 0
            counts[-1] += m.get("n_above") or 0
        rows.append(MeasureRow(
            name=name, meaning=meaning, unit=m.get("unit") or "1", worse=worse, limit=js(limits.get(check)) if check else None,
            worst=digits(m.get("min") if worse == "low" else m.get("max"), 4) if worse else None, median=digits(p.get("p50"), 4), percent_1=digits(p.get("p1"), 4),
            percent_99=digits(p.get("p99"), 4),
            histogram=[Bin(low=digits(lo, 4), high=digits(hi, 4), count=n) for lo, hi, n in zip(edges[:-1], edges[1:], counts, strict=False) if n]))
    return rows


def worst_rows(stored: StoredMesh, limit: int) -> list[WorstElement]:
    near = stored.report.get("nearest_face") or {}
    rows = []
    for w in ((stored.meta.get("quality") or {}).get("worst") or [])[:limit]:
        place = near.get(str(w["id"])) or {}
        rows.append(WorstElement(
            element=w["id"], body=w["body"], position=metres(w["centroid"]), nearest_face=place.get("face"), distance_to_face=place.get("distance"), state=w["state"],
            beyond_limits=w.get("reasons") or [], scaled_jacobian_curved=digits(w["scaled_jacobian_curved"], 4), jacobian_ratio_min=digits(w["jacobian_ratio_min"], 4),
            aspect_ratio=digits(w["aspect_ratio"], 4), dihedral_min_deg=digits(w["dihedral_min_deg"], 4)))
    return rows


def body_quality_rows(quality: dict[str, Any], room: int) -> list[BodyQualityRow]:
    rows = [BodyQualityRow(body=b["body"], elements=b["n_tets"], volume=digits(b["volume"]), invalid_elements=b["n_invalid"], poor_elements=b["n_poor"],
                           worst_scaled_jacobian=digits(b["scaled_jacobian_min"], 4)) for b in quality.get("bodies") or []]
    rows.sort(key=lambda r: (-r.invalid_elements, -r.poor_elements, r.body))
    return fit(rows, room) if rows else []
