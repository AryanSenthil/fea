"""Mesh commands: plan a mesh, make it, say whether it can be used, and show it.

Every answer about a mesh starts with ``usable`` and a verdict in words. A geometry that failed its check is refused
unless the owner accepts it, a fallback to the second mesher is always stated, and wall thickness only ever leads to a
suggestion.

Short commands (plan, list, info, quality, delete) read the stored records. The jobs (generate, thickness, render) run
in a worker process and import the heavy packages inside the handler. Gmsh runs in a child process of its own, because it
must not share a process with OpenCascade.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

from fea.commands._geometryio import (
    LIST_CHARS,
    clip,
    counted,
    failed,
    fit,
    metres,
    needs_cad_shape,
    open_geometry,
    part_notes,
    pick_faces,
    ranges,
    rule_text,
    sized,
    verdict_text,
)
from fea.commands._geometryio import find_folder as geometry_folder
from fea.commands._meshio import (
    ARRAYS_NAME,
    FEWEST_THROUGH_WALL,
    FTETWILD,
    GMSH,
    MAX_NODES,
    POOR,
    USABLE_DOC,
    WALL_ELEMENTS,
    WORST_LISTED,
    BodyQualityRow,
    Estimate,
    MeasureRow,
    MeshSummary,
    QualityCheckRow,
    StoredMesh,
    Usable,
    WorstElement,
    asked_through,
    body_quality_rows,
    digits,
    estimate,
    file_problem,
    find_folder,
    gate_state,
    inner_triangles,
    larger_than_part,
    length_text,
    measure_rows,
    measured_wall,
    open_mesh,
    place_text,
    record_folders,
    remove_folder,
    size_note,
    summary,
    too_many_nodes,
    worst_rows,
)
from fea.commands._resultio import Args, js, listed, mesh_name
from fea.commands.geometry import LIST_MAX, SELECT_DOC, VIEW_DOC, GeometryArgs, View
from fea.core.errors import FeaError, InputError, MeshError, NotSupportedError, ToolMissingError
from fea.core.geometry import FacesById, FaceSelector, GeometryModel
from fea.core.units import Length, Point, Time
from fea.core.workspace import content_id
from fea.engine.limits import check_memory_limit
from fea.engine.registry import Context, ImageOutput, command

if TYPE_CHECKING:
    import numpy as np

    from fea.core.mesh import Mesh
    from fea.core.study import MeshRecipe
    from fea.mesh.recipes import ResolvedRecipe

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Time limit of ``mesh.generate`` when none is given, s. Three million nodes took about 40 s on the first workstation, so an hour means it hangs.
DEFAULT_TIMEOUT = 3600.0
#: Above this estimate ``mesh.plan`` points out that the solve will be long.
MANY_NODES = 2_000_000
MAX_REFINEMENTS = 200
#: Steps of the sum over the shell around a point size, in which the elements grow back (for the node count in words).
SHELL_STEPS = 50
#: Wall thickness is measured at about this many points, spread over the triangles of the CAD surface.
THICKNESS_SAMPLES, SAMPLES_PER_TRIANGLE = 100_000, (1, 4, 9, 16, 25, 36, 49, 64, 100, 144, 196, 256)
#: Rows in the answer of ``mesh.thickness``, and the share of missing measurements that is worth a note.
THIN_FACES, THIN_WALLS, THIN_BODIES, MISSING_NOTE = 10, 8, 20, 0.02
#: A wall with fewer elements than this through it is listed as thin for the element size.
FEW_ELEMENTS = float(FEWEST_THROUGH_WALL)
#: This many of the listed poor elements beside one face make a hint to refine that face.
CLUSTER = 3
PICTURE_SIZE, MIN_PIXELS, MAX_PIXELS = (1280, 960), 480, 4096
MAX_VIEWS, MAX_MARKED = 4, 20
#: Last progress message of mesh.generate.
DONE_WORDS = {"yes": "usable", "ask_owner": "ask the owner first", "no": "not usable"}
#: Below this cosine between the cut and the view the cut surface cannot be read in the picture.
CUT_VISIBLE = 0.1
RENDERS_DIR = "renders"

Mesher = Literal["gmsh", "tetwild", "auto"]
MESHER_DOC = ("gmsh: the standard mesher; keeps the CAD faces exactly, curves the elements and joins touching bodies. auto: Gmsh first, and only when it "
              "fails on this shape the tolerant mesher fTetWild. tetwild: fTetWild at once. fTetWild moves the surface a little, gives straight-sided "
              "elements, is not repeatable and joins no contact faces, so the owner must agree to its mesh.")
FIDELITY_DOC = ("The owner's dial between speed and accuracy. quick: about 25 elements along the part's diagonal, 8 per full circle; for a first look. "
                "accurate: about 60, 16 per circle and 3 through an estimated wall; for results that count. custom: give 'size'.")
PlotMeasure = Literal["scaled_jacobian_curved", "scaled_jacobian", "jacobian_ratio_min", "aspect_ratio", "dihedral_min_deg", "dihedral_max_deg", "curvature_deviation"]
Clip = Literal["x", "-x", "y", "-y", "z", "-z"]


class MeshArgs(Args):
    mesh_id: str = Field(description="Mesh id, e.g. 'mesh_3f9a1c2b7d4e'. mesh.list shows the stored ones.")


# -------------------------------------------------------------------------------------------- the recipe
class Refinement(Args):
    """Smaller elements on some faces."""

    faces: FaceSelector = Field(description=SELECT_DOC)
    size: Length = Field(gt=0, description="Element size on these faces: a number in m, or text such as '0.5 mm'.")


class PointRefinement(Args):
    """Smaller elements around a point, on the surface or inside the material."""

    point: Point = Field(description="x, y, z in the coordinates of the part: numbers in m, or text such as '12 mm'.")
    size: Length = Field(gt=0, description="Element size inside the sphere: a number in m, or text such as '0.2 mm'.")
    radius: Length | None = Field(None, gt=0, description="Radius of the sphere, m or text. Default: one element (the size). Outside it the elements grow back gently.")


class RecipeArgs(GeometryArgs):
    """How to mesh, with the names and defaults of the mesh recipe in a study (``fea.core.study.MeshRecipe``)."""

    fidelity: Literal["quick", "accurate", "custom"] = Field("accurate", description=FIDELITY_DOC)
    size: Length | None = Field(None, gt=0, description=(
        "Element size: a number in m, or text such as '2 mm'. Given alone, it is used as it is and no wall is looked at. Default: chosen from the size of the part and its walls."))
    min_size: Length | None = Field(None, gt=0, description="Smallest element size around curves: m, or text. Default: a tenth of the size (a quarter for quick).")
    elements_per_circle: int | None = Field(None, ge=0, le=1000, description="Elements around a full circle on holes and fillets. 0 turns this off, otherwise at least 3. Default: 16 (8 for quick).")
    wall_thickness: Length | None = Field(None, gt=0, description="Thinnest wall, m or text, for example from mesh.thickness. Elements get no larger than this divided by elements_through_thickness.")
    elements_through_thickness: int | None = Field(None, ge=1, le=100, description=(
        "Elements wanted through the thinnest wall. A number given here makes the elements as small as that takes, up to about 3 million nodes when the wall is only "
        "estimated; the finished mesh is measured and the answer says how many were reached. Default: 3 (1 for quick), without that effort."))
    refinements: list[Refinement] = Field(default_factory=list, max_length=MAX_REFINEMENTS, description="Smaller elements on chosen faces, such as holes and fillets where the stress peaks.")
    point_sizes: list[PointRefinement] = Field(default_factory=list, max_length=MAX_REFINEMENTS, description="Smaller elements around points, where no whole face needs them. The answer says when they were not reached.")
    curved: bool = Field(True, description="Elements follow curved faces. False: straight-sided elements, less exact on round shapes but never folded.")
    conformal_interfaces: bool = Field(True, description="Bodies that touch share nodes, as if bonded. False: separate bodies, for contact or a gap.")
    deterministic: bool = Field(True, description="The same input gives exactly the same mesh. False: faster above about a million nodes, not repeatable.")
    threads: int | None = Field(None, ge=1, le=64, description="CPU threads for the mesher. Default 8.")
    extra: dict[str, Any] = Field(default_factory=dict, description=(
        "Expert options of the mesher, e.g. {'allow_invalid': true} to keep and look at a mesh with folded elements, or {'gmsh_options': {...}}. Leave it out normally."))
    envelope: Length | None = Field(None, gt=0, description="fTetWild only: how far it may move the surface, m or text. Default: a thousandth of the part's diagonal.")
    mesher: Mesher = Field("gmsh", description=MESHER_DOC)

    @model_validator(mode="after")
    def _complete(self):
        if self.fidelity == "custom" and self.size is None:
            raise ValueError("fidelity 'custom' needs 'size'")
        if self.elements_per_circle in (1, 2):
            raise ValueError("elements_per_circle must be 0 (off) or at least 3")
        if self.wall_thickness is not None and "wall_thickness" in self.extra:
            raise ValueError("give wall_thickness once: as an argument, not in 'extra'")
        return self

    def recipe(self) -> MeshRecipe:
        """The same as a study's mesh recipe."""
        from fea.core.study import LocalSize, MeshRecipe, PointSize

        extra = dict(self.extra)
        if self.wall_thickness is not None:
            extra["wall_thickness"] = self.wall_thickness
        return MeshRecipe(fidelity=self.fidelity, size=self.size, min_size=self.min_size, elements_per_circle=self.elements_per_circle,
                          refinements=[LocalSize(faces=r.faces, size=r.size) for r in self.refinements], curved=self.curved,
                          conformal_interfaces=self.conformal_interfaces, deterministic=self.deterministic, threads=self.threads,
                          elements_through_thickness=self.elements_through_thickness, extra=extra, envelope=self.envelope,
                          point_sizes=[PointSize(point=p.point, size=p.size, radius=p.radius) for p in self.point_sizes])


class RefinedFaces(BaseModel):
    faces: str = Field(description="Face ids as ranges.")
    size: float = Field(description="m")


class RefinedPoint(BaseModel):
    point: tuple[float, float, float] = Field(description="m")
    size: float = Field(description="Element size in the sphere, m.")
    radius: float = Field(description="Of the sphere, m.")


class Settings(BaseModel):
    """What the recipe means for this part, every length in m."""

    fidelity: str
    size: float = Field(description="Element size, m.")
    size_from: str = Field(description="What decided the size.")
    min_size: float = Field(description="Smallest element size around curves, m.")
    elements_per_circle: int = Field(description="0 is off.")
    wall_thickness: float | None = Field(description="Thinnest wall the size takes into account, m; null when none.")
    wall_thickness_from: str | None = Field(description="given, or estimated from volume and surface.")
    elements_through_thickness: int | None
    refinements: list[RefinedFaces]
    point_sizes: list[RefinedPoint] = Field(description="Smaller elements around points.")
    envelope: float | None = Field(description="How far fTetWild may move the surface, m; null = its own choice. Gmsh has no use for it.")
    curved: bool
    conformal_interfaces: bool
    deterministic: bool


_SIZE_FROM = {"given": "given", "bounding_box": "the size of the part", "wall_thickness": "the wall thickness that was given", "estimated_thickness": "the estimated wall thickness",
              "estimated_thickness_capped": "the estimated wall thickness, limited by the size of the part",
              "estimated_thickness_limited": "the estimated wall thickness and the elements asked for through it, limited by the number of nodes"}


def _settings(r: dict[str, Any]) -> Settings:
    """From a resolved recipe as stored in a mesh record."""
    return Settings(fidelity=r["fidelity"], size=digits(r["size"]) or 0.0, size_from=_SIZE_FROM.get(r["size_source"], r["size_source"]), min_size=digits(r["min_size"]) or 0.0,
                    elements_per_circle=r["elements_per_circle"], wall_thickness=digits(r.get("wall_thickness")), wall_thickness_from=r.get("wall_thickness_source"),
                    elements_through_thickness=r.get("elements_through_thickness"),
                    refinements=[RefinedFaces(faces=ranges(x["face_ids"], 200), size=digits(x["size"]) or 0.0) for x in (r.get("refinements") or [])[:20]],
                    point_sizes=[RefinedPoint(point=x["point"], size=digits(x["size"]) or 0.0, radius=digits(x["radius"]) or 0.0) for x in (r.get("point_sizes") or [])[:20]],
                    envelope=digits(r.get("envelope")),
                    curved=r["curved"], conformal_interfaces=r["conformal_interfaces"], deterministic=r["deterministic"])


def _choices(r: dict[str, Any]) -> list[str]:
    """Every automatic choice in words, as the recipe resolver wrote them down."""
    notes = [clip(n, 400) for n in r.get("notes") or []]
    if r.get("ignored_extra"):
        notes.append(f"Unknown options in 'extra' were ignored: {', '.join(r['ignored_extra'])}")
    return notes[:12]


def _recipe_json(recipe: MeshRecipe) -> dict[str, Any]:
    """The recipe for a study's 'mesh' entry, without the values that are at their default."""
    return {"fidelity": recipe.fidelity, **recipe.model_dump(mode="json", exclude_defaults=True)}


# ---------------------------------------------------------------------------------------------- plan
class PlanOutput(BaseModel):
    """What ``mesh.generate`` would do with the same arguments."""

    may_mesh: bool = Field(description=(
        "False: mesh.generate refuses this, because the geometry failed its check or because the mesh would be too large to solve. The verdict says which, and what would allow it."))
    verdict: str
    geometry_id: str
    name: str
    estimate: Estimate
    settings: Settings
    choices: list[str] = Field(description="Every choice that was made automatically, in words.")
    stored_mesh: str | None = Field(description="A mesh with exactly these settings is stored already under this id; mesh.generate would return it at once.")
    recipe: dict[str, Any] = Field(description="The same recipe for the 'mesh' entry of a study.")
    notes: list[str]


@command("mesh.plan", summary="Say what a mesh recipe would do for a part, without meshing: element sizes, every automatic choice, node count and time.",
         input=RecipeArgs, output=PlanOutput, tags=("mesh",))
def plan(ctx: Context, args: RecipeArgs) -> PlanOutput:
    """Quick, and changes nothing. It takes the arguments of mesh.generate. Use it to choose between fidelities, or before a
    fine mesh. When 'notes' says that the wall thickness was estimated, mesh.thickness measures it."""
    from fea.mesh.recipes import resolve_recipe

    geometry = open_geometry(ctx.workspace, args.geometry_id)
    m = geometry.model
    recipe = args.recipe()
    notes, known = part_notes(geometry) if m.gate.passed else [], []  # a failed check is in the verdict
    for r in recipe.refinements:
        if needs_cad_shape(m, r.faces):
            notes.append(f"The refinement to {length_text(r.size)} by {rule_text(r.faces, m)} is not in this plan, so the mesh will have more nodes than it says: "
                         "finding those faces needs the CAD shape, which this quick command does not load. mesh.generate does.")
        else:
            known.append(r.model_copy(update={"faces": FacesById(ids=pick_faces(m, r.faces))}))
    fallback_only = args.mesher == "tetwild"
    complete = len(known) == len(recipe.refinements)
    resolved = resolve_recipe(m, recipe.model_copy(update={"refinements": known}))
    guess = estimate(m, resolved, FTETWILD if fallback_only else GMSH)
    settings = resolved.model_dump(mode="json") | ({"curved": False, "deterministic": False} if fallback_only else {})
    notes += larger_than_part(recipe.model_dump(mode="json"), settings)
    notes += _about_the_walls(m, resolved, asked_through(recipe.model_dump(mode="json")), measured_wall(ctx.workspace, m.id))
    extra_nodes = _nodes_at_points(resolved)
    if extra_nodes:
        notes.append(f"The smaller elements around {len(resolved.point_sizes)} point(s) are not in the node count; they add up to about {extra_nodes:,} nodes.")
    large = too_many_nodes(m, resolved, guess.nodes + extra_nodes)
    if guess.nodes > MANY_NODES and not large:
        notes.append(f"About {guess.nodes:,} nodes make a long solve. A larger size with refinements on the faces that matter often gives the same answer with far fewer.")
    if args.mesher == "auto":
        notes.append("The time is for Gmsh. If it fails, fTetWild needs longer, often a minute or more.")
    if args.mesher != "gmsh":
        notes.append("fTetWild makes straight-sided elements, a different mesh each time, and moves the surface a little; the owner must agree to its mesh.")
    ok = m.gate.passed
    verdict = f"About {guess.nodes:,} nodes in roughly {guess.seconds:g} s, elements of {length_text(resolved.size)}."
    if large:
        verdict = f"TOO LARGE: {large[0]}. mesh.generate refuses it unless accept_large_mesh=true. Instead: {large[1]}."
    if not ok:
        verdict = f"The geometry {verdict_text(m)} mesh.generate refuses it unless the owner accepts that. The plan would be: {verdict[0].lower()}{verdict[1:]}"
    return PlanOutput(may_mesh=ok and not large, verdict=verdict, geometry_id=m.id, name=m.name, estimate=guess, settings=_settings(settings), choices=_choices(settings),
                      stored_mesh=_already_there(ctx, m, resolved) if complete and not fallback_only else None,
                      recipe=_recipe_json(recipe), notes=notes)


def _already_there(ctx: Context, model: GeometryModel, resolved: ResolvedRecipe) -> str | None:
    from fea.mesh.generate import mesh_id_for

    if not Path(model.brep_path).is_file():
        return None
    mesh_id = mesh_id_for(model, resolved)
    return mesh_id if ctx.workspace.mesh_dir(mesh_id).joinpath("mesh.json").is_file() else None


def _nodes_at_points(resolved: ResolvedRecipe) -> int:
    """Nodes that the point sizes add, two digits, as if every sphere lay wholly inside the material."""
    from fea.mesh.recipes import NODES_PER_VOLUME

    total = 0.0
    for p in resolved.point_sizes:
        coarse, step = resolved.size**-3, p.transition / SHELL_STEPS
        shells = ((step * (i + 0.5), p.size + (resolved.size - p.size) * (i + 0.5) / SHELL_STEPS) for i in range(SHELL_STEPS))
        total += 4 / 3 * math.pi * p.radius**3 * max(p.size**-3 - coarse, 0.0)
        total += sum(4 * math.pi * (p.radius + s) ** 2 * step * (h**-3 - coarse) for s, h in shells) if step > 0 else 0.0
    return int(float(f"{NODES_PER_VOLUME * total:.2g}"))


def _about_the_walls(model: GeometryModel, resolved: ResolvedRecipe, asked: int | None, measured: tuple[str, dict[str, Any]] | None) -> list[str]:
    """What the plan knows about the walls, how it knows it, and how many elements they get. A plan has no better number
    than the average over each body, so it says so; a number that somebody chose is still told when it is not reached."""
    from fea.mesh.recipes import estimate_wall_thickness

    out, size, wall, estimated = [], resolved.size, resolved.wall_thickness, resolved.wall_thickness_source == "estimated"
    average = "the average over each body (2 x volume / surface), so a thin rib on a thick part is not seen"
    if wall is not None:
        if estimated:
            out.append(f"The wall thickness is a rough estimate: {average}. mesh.thickness measures the walls; give the result as wall_thickness, or mesh.generate measure_walls=true.")
        suggested = WALL_ELEMENTS.get(resolved.fidelity, FEWEST_THROUGH_WALL)
    else:
        wall, estimated, suggested = estimate_wall_thickness(model), True, FEWEST_THROUGH_WALL
        if wall is None:
            return ["The size was given, so no wall is taken into account."]
        out.append(f"The size was given, so no wall is taken into account. The wall is roughly {length_text(wall)}, {average}; it gets about {_elements(wall / size)}. "
                   "mesh.thickness measures the walls.")
    told = f"{'estimated ' if estimated else ''}wall of {length_text(wall)}"
    if asked and wall / size < asked * (1 - 1e-6):
        out.append(f"{asked} elements were asked for through the wall, and this recipe puts about {_elements(wall / size)} through the {told}. "
                   f"size='{length_text(wall / asked)}' gives them, with more nodes; the finished mesh is measured, and its answer says how many there are.")
    elif resolved.wall_thickness is not None and wall / size < suggested * (1 - 1e-6):
        out.append(f"The {resolved.fidelity} recipe puts about {_elements(wall / size)} through the {told}; mesh.thickness suggests {suggested} for a {resolved.fidelity} mesh, "
                   f"which size='{length_text(wall / suggested)}' gives. A suggestion, and it takes more nodes.")
    elif resolved.wall_thickness is None and wall / size < suggested * (1 - 1e-6):
        out.append(f"That is few: size='{length_text(wall / suggested)}' puts {suggested} elements through the {told}, with more nodes.")
    if measured is not None:
        mesh_id, w = measured
        out.append(f"Measured on {mesh_id}: a wall of {length_text(w['wall'])}{' at face ' + str(w['face']) if w.get('face') else ''}. With this size it gets about {_elements(w['wall'] / size)}.")
    return out


def _elements(n: float) -> str:
    """A number of elements with two digits: ``'0.92 elements'``, ``'1 element'``."""
    return f"{digits(n, 2):g} element{'' if round(n, 1) == 1 else 's'}"


# ------------------------------------------------------------------------------------------ generate
class GenerateArgs(RecipeArgs):
    timeout: Time = Field(DEFAULT_TIMEOUT, gt=0, description="Stop after this time: s, or text such as '5 min'. It covers the fallback too. Default 1 hour.")
    memory_limit_gb: float | None = Field(None, gt=0, description=(
        "Stop the mesher when it needs more memory than this, GB. Default: no limit of its own; the limit of the job counts all the same."))
    measure_walls: bool = Field(False, description=(
        "Measure the walls first, as mesh.thickness does (a few seconds), and take the thinnest one as wall_thickness. For parts with a thin rib or wall on a thick body: "
        "without it the recipe takes the average over each body, which does not see the rib. It can take many more nodes."))
    reuse: bool = Field(True, description="Return a stored mesh made with exactly the same settings. False: make it again.")
    owner_accepts_failed_geometry: bool = Field(False, description=(
        "Mesh a part that failed its geometry check. True only when the owner has seen why it failed and said yes. Never set it on your own judgement. "
        "The mesh and every answer about it say so."))
    accept_large_mesh: bool = Field(False, description=(
        f"Mesh although more than {MAX_NODES:,} nodes are expected. The estimate can be too high (see mesh.plan); a mesh that really has more than about that many "
        "cannot be solved on this machine, and making it can take all memory. Give a larger size instead whenever that will do."))

    @model_validator(mode="after")
    def _one_wall(self):
        if self.measure_walls and (self.wall_thickness is not None or self.extra.get("wall_thickness") is not None):
            raise ValueError("give either wall_thickness or measure_walls=true, not both")
        return self


class GenerateOutput(MeshSummary):
    reused: bool = Field(description="True: this mesh was made before with the same settings and is returned as it is.")
    settings: Settings
    choices: list[str] = Field(description="Every choice that was made automatically, in words.")
    recipe: dict[str, Any] = Field(description="The recipe for the 'mesh' entry of a study.")


@command("mesh.generate", summary="Mesh a part and say first whether the mesh can be used: size, certified quality, match with the CAD part, joined bodies.",
         input=GenerateArgs, output=GenerateOutput, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("mesh",))
def generate(ctx: Context, args: GenerateArgs) -> GenerateOutput:
    """A job: a few seconds for most parts, about 12 s for a million nodes. It refuses a part that failed its geometry check,
    and a mesh that would be too large to solve (accept_large_mesh). 'through_wall' says how many elements the thinnest wall
    really got.
    Every element is checked with a proof that it is not folded; a mesh that fails is an error that names the place and what
    to try. The same arguments return the stored mesh, or make it again when its file is damaged. Next: mesh.render to look at it, mesh.quality for details."""
    from fea.mesh.recipes import resolve_recipe

    began = time.perf_counter()
    memory = check_memory_limit(args.memory_limit_gb)  # more than the machine has is refused before anything runs
    geometry = open_geometry(ctx.workspace, args.geometry_id)
    m = geometry.model
    accepted = _check_gate(m, args.owner_accepts_failed_geometry)
    recipe = args.recipe()
    for r in args.refinements:
        pick_faces(m, r.faces, load_cad=True)  # a rule that picks nothing is refused here, in the words of the commands
    thin, thin_notes = _thinnest_wall(ctx, m) if args.measure_walls else (None, [])
    if thin is not None:
        recipe = recipe.model_copy(update={"extra": {**recipe.extra, "wall_thickness": thin.thickness}})
    resolved = resolve_recipe(m, recipe)
    _check_size(ctx, m, resolved, args, thin)
    ctx.check_cancelled()
    ctx.progress(0.01, f"meshing with elements of {length_text(resolved.size)}")

    from fea.commands import _meshmake as make

    mesh, reused, fallback = None, False, None
    if args.mesher != "tetwild":
        try:
            mesh, reused = make.run_gmsh(ctx, m, recipe, timeout=args.timeout, reuse=args.reuse, end=0.93, memory_limit_bytes=memory)
        except MeshError as exc:
            told = make.explain(exc, m, resolved, mesher=GMSH, timeout=args.timeout, recipe=recipe)
            left = args.timeout - (time.perf_counter() - began)
            if args.mesher != "auto" or exc.code not in make.FALLBACK_CODES or left < make.MIN_FALLBACK_SECONDS:
                raise told from exc
            log.warning("Gmsh failed on geometry %s (%s: %s); trying fTetWild", m.id, exc.code, exc.message)
            ctx.progress(0.3, f"Gmsh failed ({exc.code}); trying the fallback mesher fTetWild")
            fallback = {"code": told.code, "message": told.message}
            failure = told
    if mesh is None:
        left = args.timeout - (time.perf_counter() - began)
        try:
            mesh, reused = make.run_tetwild(ctx, m, recipe, resolved, envelope=args.envelope, timeout=left, reuse=args.reuse, start=0.31 if fallback else 0.02,
                                            memory_limit_bytes=memory)
        except MeshError as exc:
            told = make.explain(exc, m, resolved, mesher=FTETWILD, timeout=args.timeout, recipe=recipe)
            raise (make.both_failed(failure, told) if fallback else told) from exc
        except (ToolMissingError, NotSupportedError) as exc:  # no fTetWild here, or it cannot do what the recipe asks
            if not fallback:
                raise
            raise make.both_failed(failure, exc) from exc
    stored = make.finish(ctx, mesh, geometry, asked=args.mesher, fallback=fallback, gate_accepted=accepted)
    about = summary(ctx.workspace, stored)
    if bad := mesh.meta.get("replaced_unreadable"):
        about["notes"].append(f"this mesh was stored before, but its file could not be read, so it was made again: {clip(bad, 500)}")
    about["notes"] += thin_notes
    about["notes"] += [clip(p["message"], 500) for p in mesh.meta.get("point_sizes") or [] if "message" in p]
    ctx.progress(1.0, f"{DONE_WORDS[about['usable']]}: {mesh.n_nodes:,} nodes")
    # the options that were not known are those of this call: a mesh from the store holds the ones of the call that made it
    mine = {**stored.meta["resolved"], "ignored_extra": list(resolved.ignored_extra)}
    return GenerateOutput(**about, reused=reused, settings=_settings(stored.meta["resolved"]), choices=_choices(mine), recipe=_recipe_json(recipe))


def _check_gate(model: GeometryModel, owner_accepts: bool) -> bool:
    """Refuse a geometry that failed its check. True when it failed and the owner accepts it all the same."""
    if model.gate.passed:
        return False
    if owner_accepts:
        log.warning("meshing geometry %s although it failed its check (%s): accepted by the owner", model.id, ", ".join(c.code for c in failed(model)))
        return True
    from fea.core.errors import GateFailure
    from fea.geometry.store import require_gate

    try:
        require_gate(model)
    except GateFailure as exc:
        raise GateFailure(clip(exc.message, 900), code=exc.code, details=js(exc.details), hint=(
            "repair the part in CAD and import it again, or see geometry.gate for what automatic repair would change. Only when the owner has seen why it "
            "failed and accepts it: owner_accepts_failed_geometry=true")) from exc
    raise GateFailure(f"geometry {model.name!r} did not pass the geometry check")  # not reached: require_gate raises


def _thinnest_wall(ctx: Context, model: GeometryModel) -> tuple[ThinSpot, list[str]]:
    """The thinnest wall of the part, measured now, and what to say about it with the mesh."""
    _, maps, open_bodies = _measure_bodies(ctx, model, "ray", (0.0, 0.01))
    measured = [(b, t) for b, t in maps if t.valid.any()]
    if not measured:
        raise MeshError(f"no wall of {model.name!r} could be measured: its surface is open or turned inside out", code="no_thickness",
                        hint="leave measure_walls out, or give wall_thickness; geometry.gate says what is wrong with the part")
    spot = _thinnest(measured)
    notes = [f"The walls were measured first: the thinnest is {spot.text}, behind face {spot.face} at {place_text([v or 0.0 for v in spot.position])}. The recipe took that wall."]
    if open_bodies:
        notes.append(_open_note(open_bodies))
    return spot, notes


def _check_size(ctx: Context, model: GeometryModel, resolved: ResolvedRecipe, args: GenerateArgs, thin: ThinSpot | None = None) -> None:
    """Refuse a mesh that this machine could not solve before the mesher fills the memory with it; a stored one is returned all the same."""
    expected = estimate(model, resolved, FTETWILD if args.mesher == "tetwild" else GMSH).nodes + _nodes_at_points(resolved)
    large = too_many_nodes(model, resolved, expected)
    if large is None or (args.reuse and args.mesher != "tetwild" and _already_there(ctx, model, resolved)):
        return
    if args.accept_large_mesh:
        log.warning("meshing geometry %s with about %s nodes: accepted by the caller", model.id, f"{expected:,}")
        return
    wall = "" if thin is None else (f"The size follows from the thinnest wall that was measured, {thin.text} behind face {thin.face}: where that is only a sharp edge "
                                    "or a taper, leave measure_walls out. Or ")
    raise InputError(large[0], code="mesh_too_large", details={"expected_nodes": expected, "limit": MAX_NODES, "size_m": digits(resolved.size)},
                     hint=f"{wall}{large[1]}. To mesh it all the same: accept_large_mesh=true")


# ---------------------------------------------------------------------------------------------- list
class ListArgs(Args):
    geometry_id: str | None = Field(None, description="Only meshes of this geometry.")
    limit: int = Field(40, ge=1, le=LIST_MAX, description="Most meshes to return, newest first.")
    offset: int = Field(0, ge=0, description="Skip this many; the answer's next_offset continues a list that was cut.")


class ListEntry(BaseModel):
    mesh_id: str
    geometry_id: str | None
    name: str = Field(description="Name of the part.")
    usable: Usable = Field(description=USABLE_DOC)
    mesher: str
    fidelity: str | None = Field(description="What it was made for: quick or accurate, or the element size when one was given, for example '3 mm'.")
    size: float | None = Field(description="Element size the mesher aimed for, m.")
    nodes: int
    elements: int
    curved: bool | None
    n_warnings: int
    looser_limits: list[str] = Field(description="Limits of the geometry check that were looser than the default when the part was imported, as in geometry.list. Tell the owner.")
    created: str = Field(description="When it was made, ISO 8601, UTC.")


class ListOutput(BaseModel):
    total: int = Field(description="Meshes that match.")
    next_offset: int | None = Field(description="Give this as 'offset' to get the rest; null when the list is complete.")
    meshes: list[ListEntry]
    notes: list[str]


@command("mesh.list", summary="List the stored meshes, newest first, each with its verdict, size and mesher.",
         input=ListArgs, output=ListOutput, tags=("mesh",))
def list_meshes(ctx: Context, args: ListArgs) -> ListOutput:
    """Start here to find a mesh_id. mesh.info has everything about one mesh."""
    folders, unreadable = record_folders(ctx.workspace), []
    if args.geometry_id is not None:
        mine = []
        for folder in folders:
            try:
                if open_mesh(ctx.workspace, folder.name).geometry_id == args.geometry_id:
                    mine.append(folder)
            except FeaError:
                continue
        if not mine:  # no id, an id of another kind or a part that is not here: refused with the stored ones, where an empty list reads as 'this part has no mesh'
            geometry_folder(ctx.workspace, args.geometry_id)
        folders = mine
    page = folders[args.offset: args.offset + args.limit]
    rows: list[ListEntry] = []
    for folder in page:
        try:
            stored = open_mesh(ctx.workspace, folder.name)
        except FeaError as exc:  # damaged, or deleted since it was listed
            unreadable.append(f"{folder.name} is left out: {clip(exc.message, 200)}")
            continue
        s = summary(ctx.workspace, stored)
        rows.append(ListEntry(mesh_id=stored.id, geometry_id=stored.geometry_id, name=s["name"], usable=s["usable"], mesher=s["mesher"], fidelity=mesh_name(stored.meta.get("recipe")),
                              size=s["element_size"].target, nodes=s["counts"].nodes, elements=s["counts"].elements, curved=stored.meta.get("curved"),
                              n_warnings=len(s["warnings"]), looser_limits=(gate_state(ctx.workspace, stored) or {}).get("looser_limits") or [], created=stored.created))
    shown = fit(rows, LIST_CHARS)
    end = args.offset + len(page)
    if len(shown) < len(rows):
        end = next(i for i, f in enumerate(folders) if f.name == rows[len(shown)].mesh_id)
    return ListOutput(total=len(folders), next_offset=end if end < len(folders) else None, meshes=shown, notes=unreadable[:10])


# ---------------------------------------------------------------------------------------------- info
class InfoOutput(MeshSummary):
    created: str = Field(description="When it was made, ISO 8601, UTC.")
    settings: Settings | None = Field(description="Null for a mesh that was not made by mesh.generate.")
    choices: list[str] = Field(description="Every choice that was made automatically, in words.")
    recipe: dict[str, Any] = Field(description="The recipe for the 'mesh' entry of a study.")
    geometry_stored: bool = Field(description="False: the geometry was deleted, so the CAD face ids of this mesh can no longer be looked up.")
    curved: bool | None
    mesher_version: str | None
    file: str = Field(description="The mesh file (HDF5) on the engine's machine.")
    file_bytes: int


@command("mesh.info", summary="Everything about one stored mesh: verdict, size, quality, match with the CAD part, joined bodies, settings.",
         input=MeshArgs, output=InfoOutput, tags=("mesh",))
def info(ctx: Context, args: MeshArgs) -> InfoOutput:
    """The answer of mesh.generate for a mesh made earlier, with its settings and its file. mesh.quality has the full quality report."""
    from fea.core.study import MeshRecipe

    stored = open_mesh(ctx.workspace, args.mesh_id)
    meta, versions = stored.meta, stored.meta.get("versions") or {}
    try:
        recipe = _recipe_json(MeshRecipe.model_validate(meta["recipe"])) if meta.get("recipe") else {}
    except ValueError:  # an older recipe format; the settings below still say what was done
        recipe = {}
    resolved = meta.get("resolved")
    file = stored.folder / ARRAYS_NAME
    geometry = bool(stored.geometry_id) and (ctx.workspace.geometry_dir(str(stored.geometry_id)) / "geometry.json").is_file()
    return InfoOutput(**summary(ctx.workspace, stored, unreadable=file_problem(stored)), created=stored.created, settings=_settings(resolved) if resolved else None, choices=_choices(resolved or {}), recipe=recipe,
                      geometry_stored=geometry, curved=meta.get("curved"), mesher_version=versions.get("gmsh") or versions.get("mesher"), file=str(file), file_bytes=file.stat().st_size)


# ------------------------------------------------------------------------------------------- quality
class QualityArgs(MeshArgs):
    worst: int = Field(WORST_LISTED, ge=0, le=20, description="How many of the poorest elements to list.")


class QualityOutput(BaseModel):
    """The certified quality report of a mesh."""

    usable: Usable = Field(description=USABLE_DOC)
    verdict: str
    mesh_id: str
    certified: bool = Field(description="False: the check did not run on this mesh, and the lists below are empty.")
    elements: int
    invalid_elements: int | None = Field(description="Folded, flat or undecided elements. Any above 0 makes the mesh unusable.")
    poor_elements: int | None = Field(description=f"Elements with a scaled Jacobian below {POOR:g}.")
    checks: list[QualityCheckRow] = Field(description="Every limit, problems first. The limits are suggested values.")
    measures: list[MeasureRow]
    worst_elements: list[WorstElement] = Field(description="Poorest first, with the place in m and the nearest CAD face.")
    bodies: list[BodyQualityRow] = Field(description="Per body, the poorest first.")
    advice: list[str] = Field(description="Where a smaller element size would help. Suggestions only.")
    notes: list[str] = Field(description="What else to know about the part or its record, as in mesh.info.")


@command("mesh.quality", summary="Certified quality report of a mesh: how each measure is distributed, and the poorest elements with place and nearest CAD face.",
         input=QualityArgs, output=QualityOutput, tags=("mesh",))
def quality(ctx: Context, args: QualityArgs) -> QualityOutput:
    """The report was made with the mesh; this reads it. A poor element matters where the result is read: a few poor elements far
    from the stress peak do no harm. mesh.render with colour_by shows where they are."""
    stored = open_mesh(ctx.workspace, args.mesh_id)
    s, q = summary(ctx.workspace, stored, unreadable=file_problem(stored)), stored.meta.get("quality") or {}
    certified = s["quality"].certified
    checks = sorted(q.get("checks") or [], key=lambda c: {"fail": 0, "warn": 1}.get(c["status"], 2)) if certified else []
    worst = worst_rows(stored, 20)
    return QualityOutput(
        usable=s["usable"], verdict=s["verdict"], mesh_id=stored.id, certified=certified, elements=s["counts"].elements, invalid_elements=s["quality"].invalid_elements,
        poor_elements=s["quality"].poor_elements, checks=[QualityCheckRow(name=c["name"], status=c["status"], message=clip(c["message"], 400)) for c in checks],
        measures=measure_rows(q) if certified else [], worst_elements=worst[:args.worst], bodies=body_quality_rows(q, LIST_CHARS // 8), advice=_advice(stored, worst, s["quality"].poor_elements, s["counts"].elements), notes=s["notes"])


def _advice(stored: StoredMesh, worst: list[WorstElement], poor: int | None, total: int) -> list[str]:
    """Where a finer mesh would help. ``worst`` is the head of the list of poorest elements, longer than what is shown."""
    if not poor:
        return ["No element is poor, so nothing needs to be refined for quality."] if poor == 0 else []
    if not stored.report.get("nearest_face"):
        return ["The CAD faces beside the poor elements are unknown for this mesh; mesh.generate with reuse=false works them out."]
    rows = worst[:poor]
    size = (stored.meta.get("resolved") or {}).get("size")
    finer = f", for example '{length_text(size / 2)}'" if size else ""
    out = [f"{n} of the {len(rows)} poorest elements lie nearest to face {face}. If results are read there, a refinement on it with a smaller size{finer} may help."
           for face, n in Counter(w.nearest_face for w in rows if w.nearest_face).most_common(3) if n >= CLUSTER]
    return out or [f"{poor:,} of {total:,} elements {'is' if poor == 1 else 'are'} poor and not gathered at one face. They matter only where a result is read; see worst_elements for the places."]


# -------------------------------------------------------------------------------------------- delete
class DeleteOutput(BaseModel):
    mesh_id: str
    deleted: bool
    freed_bytes: int = Field(description="Size of the removed files, pictures included.")


@command("mesh.delete", summary="Permanently delete one stored mesh with its pictures.",
         input=MeshArgs, output=DeleteOutput, read_only=False, destructive=True, tags=("mesh",))
def delete(ctx: Context, args: MeshArgs) -> DeleteOutput:
    """There is no undo, but a Gmsh mesh can be made again exactly from its recipe (mesh.info gives it). Results keep their own copy
    of the mesh, so they are not affected. A mesh that a queued or running job still needs is not deleted."""
    from fea.commands._studyio import refuse_while_in_use

    folder = find_folder(ctx.workspace, args.mesh_id)
    refuse_while_in_use(ctx.workspace, mesh_id=args.mesh_id)
    freed = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    remove_folder(folder)
    log.info("deleted mesh %s (%d bytes)", args.mesh_id, freed)
    return DeleteOutput(mesh_id=args.mesh_id, deleted=True, freed_bytes=freed)


# ----------------------------------------------------------------------------------------- thickness
class ThicknessArgs(GeometryArgs):
    size: Length | None = Field(None, gt=0, description=(
        "Element size to compare the walls with: m, or text such as '2 mm'. Default: the size an accurate mesh of this part would get. "
        "The suggestions do not depend on it: each is the thinnest wall divided by a number of elements."))
    method: Literal["ray", "sphere"] = Field("ray", description="ray: straight through the wall. sphere: the largest ball that fits, better where a wall tapers or meets another.")


class ThinSpot(BaseModel):
    thickness: float = Field(description="m")
    text: str
    position: list[float | None] = Field(description="Point on the surface (x, y, z), m.")
    opposite: list[float | None] = Field(description="The other side of the wall, m.")
    face: int = Field(description="CAD face id of the point.")
    body: int


class ThicknessSpread(BaseModel):
    """Share of the surface (by area) with a wall thinner than each value, m."""

    percent_1: float | None
    percent_5: float | None
    median: float | None
    percent_95: float | None
    largest: float | None


class BodyThickness(BaseModel):
    body: int
    name: str | None
    minimum: float | None = Field(description="m")
    median: float | None = Field(description="m")


class FaceThickness(BaseModel):
    face: int = Field(description="CAD face id.")
    minimum: float | None = Field(description="Thinnest wall behind this face, m.")
    median: float | None = Field(description="m")


class ThinWall(BaseModel):
    """A connected piece of surface whose wall gets few elements at the compared size."""

    faces: str = Field(description="Face ids as ranges.")
    thickness: float | None = Field(description="Thinnest place, m.")
    elements_through: float | None = Field(description="Elements that fit through it at the compared size.")
    area: float | None = Field(description="m^2")
    position: list[float | None] = Field(description="Thinnest place (x, y, z), m.")


class SizeSuggestion(BaseModel):
    """Arguments for mesh.plan and mesh.generate that fit the measured wall. A suggestion."""

    fidelity: Literal["quick", "accurate"]
    elements_through_thickness: int
    size: float = Field(description="m")
    estimated_nodes: int
    arguments: dict[str, Any] = Field(description="Give these to mesh.plan or mesh.generate, or leave them.")


class ThicknessOutput(BaseModel):
    verdict: str = Field(description="The thinnest wall and what it means for a mesh, in words.")
    geometry_id: str
    name: str
    thinnest: ThinSpot | None = Field(description="Null when no wall could be measured.")
    spread: ThicknessSpread
    suggestions: list[SizeSuggestion] = Field(description="Suggestions only. No command enforces a number of elements through a wall; the owner decides.")
    compared_size: float = Field(description="Element size used for thin_walls, m: 'size' when it was given, else the size an accurate mesh of this part would get.")
    n_thin_walls: int
    thin_walls: list[ThinWall] = Field(description=f"Walls with fewer than {FEW_ELEMENTS:g} elements through them at compared_size, thinnest first. For information, not an error.")
    thinnest_faces: list[FaceThickness]
    bodies: list[BodyThickness]
    n_points: int = Field(description="Places measured.")
    n_missing: int = Field(description="Places where nothing could be measured.")
    device: str
    seconds: float
    notes: list[str]


def _measure_bodies(ctx: Context, model: GeometryModel, method: str, span: tuple[float, float]) -> tuple[Any, list[tuple[int, Any]], list[int]]:
    """The part's triangles, the thickness map of every body, and the bodies whose surface is open; progress runs over ``span``."""
    from fea.mesh.surface import tessellate_model
    from fea.mesh.thickness import thickness_map

    start, end = span
    ctx.progress(start, "loading the CAD shape")
    surface = tessellate_model(model)
    if not surface.n_triangles:
        raise MeshError(f"geometry '{model.id}' has no surface to measure", code="empty_surface", hint="geometry.gate says what is wrong with it")
    per = next((k for k in SAMPLES_PER_TRIANGLE if k * surface.n_triangles >= THICKNESS_SAMPLES), SAMPLES_PER_TRIANGLE[-1])
    maps, open_bodies = [], []
    # one body at a time, so that a touching neighbour does not count as more wall
    bodies = [b.id for b in model.bodies] or [0]
    for k, body in enumerate(bodies):
        ctx.check_cancelled()
        ctx.progress(start + (end - start) * (0.1 + 0.9 * k / len(bodies)), f"measuring body {body}" if body else "measuring the surface")
        rows = surface.body_triangles(body)[0] if body else slice(None)
        triangles = surface.body_surface(body) if body else surface.triangles
        t = thickness_map(surface.vertices, triangles, face_ids=surface.tri_face[rows], samples_per_triangle=per, method=method)
        maps.append((body, t))
        if not t.info["closed"]:
            open_bodies.append(body)
    ctx.check_cancelled()
    return surface, maps, open_bodies


def _thinnest(measured: list[tuple[int, Any]]) -> ThinSpot:
    body, t = min(measured, key=lambda bt: bt[1].min_thickness)
    r = t.thinnest()
    return ThinSpot(thickness=digits(r["thickness_m"]) or 0.0, text=length_text(r["thickness_m"]), position=metres(r["point_m"]), opposite=metres(r["opposite_m"]), face=r["face_id"], body=body)


def _open_note(open_bodies: list[int]) -> str:
    return f"the surface of body {ranges(open_bodies, 200)} is not closed, so a wall there can be measured wrongly or not at all"


@command("mesh.thickness", summary="Measure the wall thickness of a part everywhere and suggest an element size from it. A suggestion, never a rule.",
         input=ThicknessArgs, output=ThicknessOutput, long_running=True, tags=("mesh",))
def thickness(ctx: Context, args: ThicknessArgs) -> ThicknessOutput:
    """A job of a few seconds. Use it before meshing a thin-walled part, where the automatic size rests on a rough estimate. Bending of
    a thin wall is usually well described with 2 to 3 of these elements through it, but the owner chooses."""
    from fea.core.study import MeshRecipe
    from fea.mesh.recipes import resolve_recipe
    from fea.mesh.thickness import ELEMENTS_THROUGH_THICKNESS, suggest_element_size, thin_region_report

    began = time.perf_counter()
    geometry = open_geometry(ctx.workspace, args.geometry_id)
    m = geometry.model
    surface, maps, open_bodies = _measure_bodies(ctx, m, args.method, (0.0, 0.9))
    ctx.progress(0.92, "summing up")
    measured = [(b, t) for b, t in maps if t.valid.any()]
    values, weights = _joined(measured)
    size = args.size or resolve_recipe(m, MeshRecipe(fidelity="accurate")).size
    walls = sorted((w for _, t in measured for w in thin_region_report(t, size, min_elements=FEW_ELEMENTS)), key=lambda w: w["min_thickness_m"])
    n_points, n_missing = sum(t.n_samples for _, t in maps), sum(int((~t.valid).sum()) for _, t in maps)

    notes = [f"measured on flat triangles that follow the CAD surface; on round walls the value is up to about {100 * _chord_error(surface):.1g} % low or high"] if any(
        f.surface_type != "plane" for f in m.faces) else []
    if open_bodies:
        notes.append(_open_note(open_bodies))
    if n_missing > MISSING_NOTE * n_points:
        notes.append(f"nothing could be measured at {100 * n_missing / n_points:.2g} % of the places")
    notes += part_notes(geometry)

    spot, suggestions = None, []
    if measured:
        spot = _thinnest(measured)
        for fidelity in ("accurate", "quick"):
            n = int(ELEMENTS_THROUGH_THICKNESS[fidelity])
            h = min(suggest_element_size(x, elements_through_thickness=n, fidelity=fidelity) for _, x in measured)
            given = {"fidelity": fidelity, "size": digits(h, 4), "wall_thickness": spot.thickness, "elements_through_thickness": n}
            resolved = resolve_recipe(m, RecipeArgs(geometry_id=m.id, **given).recipe())
            suggestions.append(SizeSuggestion(fidelity=fidelity, elements_through_thickness=n, size=digits(resolved.size) or 0.0, estimated_nodes=estimate(m, resolved).nodes, arguments=given))
    pct = {q: _percentile(values, weights, q) for q in (1, 5, 50, 95)}
    faces = [FaceThickness(face=i, minimum=digits(f["min_m"]), median=digits(f["median_m"])) for _, t in measured for i, f in t.face_summaries().items() if "min_m" in f]
    names = {b.id: b.name for b in m.bodies}
    per_body = [BodyThickness(body=b, name=names.get(b), minimum=digits(t.min_thickness), median=digits(t.percentile(50.0)) if t.valid.any() else None) for b, t in maps]
    per_body.sort(key=lambda b: (b.minimum is None, b.minimum or 0.0))
    ctx.progress(1.0, "done")
    return ThicknessOutput(
        verdict=_thickness_verdict(spot, suggestions, size, len(walls), given=args.size is not None), geometry_id=m.id, name=m.name, thinnest=spot,
        spread=ThicknessSpread(percent_1=pct[1], percent_5=pct[5], median=pct[50], percent_95=pct[95], largest=digits(values.max()) if len(values) else None),
        suggestions=suggestions, compared_size=digits(size) or 0.0, n_thin_walls=len(walls),
        thin_walls=[ThinWall(faces=ranges(w["face_ids"], 200), thickness=digits(w["min_thickness_m"]), elements_through=digits(w["elements_through"], 3), area=sized(w["area_m2"]),
                             position=metres(w["thinnest"]["point_m"])) for w in walls[:THIN_WALLS]],
        thinnest_faces=sorted(faces, key=lambda f: (f.minimum or 0.0, f.face))[:THIN_FACES], bodies=per_body[:THIN_BODIES], n_points=n_points, n_missing=n_missing,
        device=maps[0][1].device, seconds=round(time.perf_counter() - began, 3), notes=notes)


def _joined(maps: list[tuple[int, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Valid thicknesses of all bodies, sorted, and the surface area each stands for."""
    import numpy as np

    if not maps:
        return np.zeros(0), np.zeros(0)
    values = np.concatenate([t.thickness[t.valid] for _, t in maps])
    weights = np.concatenate([t.weights[t.valid] for _, t in maps])
    order = np.argsort(values, kind="stable")
    return values[order], weights[order]


def _percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float | None:
    """The value below which ``q`` percent of the surface lies."""
    import numpy as np

    if not len(values):
        return None
    share = np.cumsum(weights) - 0.5 * weights
    return digits(float(np.interp(q / 100.0 * weights.sum(), share, values)))


def _chord_error(surface: Any) -> float:
    """Relative error of a diameter read from facets: 1 - cos(half the angle between neighbours)."""
    import math

    from fea.mesh.surface import DEFAULT_ANGULAR_DEFLECTION

    return 1.0 - math.cos(0.5 * DEFAULT_ANGULAR_DEFLECTION)


def _thickness_verdict(spot: ThinSpot | None, suggestions: list[SizeSuggestion], size: float, n_walls: int, *, given: bool = False) -> str:
    """Two things that are easy to take for one: the walls compared with one element size, and a suggested size that comes from the wall alone."""
    if spot is None:
        return "No wall could be measured: the surface is open or turned inside out."
    text = f"The thinnest wall is {spot.text}, behind face {spot.face} at {place_text([v or 0.0 for v in spot.position])}. "
    which = "the size that was given" if given else "the size an accurate mesh of this part gets when none is given; 'size' compares with another"
    text += f"Compared with elements of {length_text(size)} ({which}), "
    text += (f"{counted(n_walls, 'wall region')} would get fewer than {FEW_ELEMENTS:g} elements through the wall. " if n_walls else
             f"every wall gets at least {FEW_ELEMENTS:g} elements through it. ")
    s = suggestions[0]
    return text + (f"Suggestion for an accurate mesh: {s.elements_through_thickness} elements through the thinnest wall, which gives a size of {length_text(s.size)} "
                   f"(about {s.estimated_nodes:,} nodes). It follows from the wall alone, not from the size compared with. The owner decides.")


# -------------------------------------------------------------------------------------------- render
class RenderArgs(MeshArgs):
    views: list[View] = Field(default=["iso"], min_length=1, max_length=MAX_VIEWS, description="One picture for each. " + VIEW_DOC)
    colour_by: PlotMeasure | None = Field(None, description=(
        "Colour the elements by a quality measure, dark is worse, and ring the poorest ones. scaled_jacobian_curved is the best overall one; "
        "mesh.quality explains each. Default: plain grey with the element edges."))
    mark_worst: int = Field(10, ge=0, le=MAX_MARKED, description="With colour_by: how many of the poorest elements to ring and number.")
    clip: Clip | None = Field(None, description="Take elements away to see inside: 'x' removes those on the +x half, '-x' on the -x half, and so on. Whole elements go, so the cut is jagged. "
                                    "The cut shows only from the side that was removed: in the iso view use 'x', '-y' or 'z'.")
    clip_origin: Point | None = Field(None, description="Point the cut goes through: numbers in m, or text with units. Default: the middle of the part.")
    width: int = Field(PICTURE_SIZE[0], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")
    height: int = Field(PICTURE_SIZE[1], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")

    @model_validator(mode="after")
    def _cut(self):
        if self.clip_origin is not None and self.clip is None:
            raise ValueError("clip_origin needs clip")
        if len(set(self.views)) != len(self.views):
            raise ValueError("a view is named twice")
        return self


class MarkedElement(BaseModel):
    rank: int = Field(description="Number written in the pictures, 1 is the poorest.")
    element: int = Field(description="Element number, counted from 0, as in mesh.quality.")
    value: float | None
    position: list[float | None] = Field(description="Centre (x, y, z), m.")
    seen_in: list[str] = Field(description="Views that show it on the surface; empty when it is inside or hidden, where its ring is dashed.")


class MeshPicture(BaseModel):
    """Pictures of a mesh and what they show."""

    usable: Usable = Field(description=USABLE_DOC)
    mesh_id: str
    name: str
    description: str = Field(description="What the pictures show, in words, for a reader who cannot see them.")
    images: list[ImageOutput]
    colour_by: str | None
    value_range: tuple[float | None, float | None] | None = Field(description="Smallest and largest value of the measure on the drawn elements; what the colours span.")
    marked: list[MarkedElement]
    notes: list[str]


_RENDER_LOCK = threading.Lock()


def _draw(work: Callable[[], Any]) -> Any:
    """Run ``work()``, one picture at a time; a missing or broken VTK/OpenGL becomes a platform error."""
    with _RENDER_LOCK:
        try:
            return work()
        except FeaError:
            raise
        except (ImportError, RuntimeError) as exc:
            log.exception("rendering failed")
            raise ToolMissingError(f"the picture could not be drawn: {exc}", code="render_failed",
                                   hint="rendering needs VTK and an OpenGL driver in a logged-in Windows session; run system.doctor") from exc


@command("mesh.render", summary="Pictures of a mesh on the part: element edges, on request coloured by element quality or cut open.",
         input=RenderArgs, output=MeshPicture, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("mesh", "render"))
def render(ctx: Context, args: RenderArgs) -> MeshPicture:
    """A job of some 5 to 15 s. Look at it before a study: are the elements small enough at holes, fillets and thin walls? The CAD face ids
    are in geometry.render. The heading in the picture counts the whole mesh, also when it is cut open."""
    stored = open_mesh(ctx.workspace, args.mesh_id)
    about = summary(ctx.workspace, stored)
    ctx.progress(0.0, "loading the mesh")
    from fea.core.mesh import Mesh

    mesh = Mesh.load(stored.folder / ARRAYS_NAME)
    values, worse = None, "low"
    if args.colour_by:
        ctx.progress(0.15, "working out the quality of every element")
        values, worse = _values(mesh, args.colour_by)
    drawn, kept = _drawn_surface(mesh, stored.meta, args)
    if values is not None and kept is not None:
        import numpy as np

        values = np.where(kept, values, np.nan)  # a removed element has no colour and no mark
    ctx.check_cancelled()

    from fea.viz.faces import describe_direction
    from fea.viz.setup import QUALITY_MEASURES, render_mesh

    images, sides, marks, spans, blind = [], [], {}, None, []
    folder = stored.folder / RENDERS_DIR
    folder.mkdir(exist_ok=True)
    label = QUALITY_MEASURES[args.colour_by][0] if args.colour_by else "quality"
    for k, view in enumerate(args.views):
        ctx.check_cancelled()
        ctx.progress(0.3 + 0.7 * k / len(args.views), f"drawing the {view} view")
        path = folder / f"mesh_{re.sub(r'[^A-Za-z0-9]+', '_', view)}_{content_id('v', args.model_dump(mode='json', exclude={'views'}), view)}.png"
        shot = _draw(lambda v=view, p=path: render_mesh(drawn, p, quality=values, quality_name=label, worse=worse, n_worst=args.mark_worst, view=v, size=(args.width, args.height)))
        towards = _direction(shot)
        side = describe_direction(towards)
        if args.clip and _facing(args.clip, towards) < CUT_VISIBLE:
            blind.append(view)
        sides.append(f"{view} {side}")
        images.append(ImageOutput(path=str(path), width=args.width, height=args.height, caption=f"Mesh of {about['name']}, {view} {side}" + (f", coloured by {label}" if args.colour_by else "")))
        for w in shot.data.get("worst", []):
            row = marks.setdefault(w["rank"], MarkedElement(rank=w["rank"], element=w["element"], value=digits(w["quality"], 4), position=metres(w["centroid"]), seen_in=[]))
            if w["on_surface_in_view"]:
                row.seen_in.append(view)
        if args.colour_by:
            spans = (digits(shot.data["quality_min"], 4), digits(shot.data["quality_max"], 4))
    ctx.progress(1.0, "done")
    counts, size = about["counts"], about["element_size"]
    made_for = mesh_name(stored.meta.get("recipe"))
    description = f"{about['name']}{f', {made_for} mesh' if made_for else ''}: {counts.elements:,} elements and {counts.nodes:,} nodes"
    description += f", edges {length_text(size.smallest)} to {length_text(size.largest)}, median {length_text(size.median)}" if size.smallest and size.largest and size.median else ""
    description += f". Seen {'; '.join(sides)}."
    if args.colour_by and spans:
        description += f" Coloured by {label}: {spans[0]} to {spans[1]}, {worse} is worse and dark." + (f" The {len(marks)} poorest {'of the elements left' if args.clip else 'elements'} are ringed." if marks else "")
    notes = []
    if args.clip:
        removed = int((~kept).sum()) if kept is not None else 0
        side = ("+" if args.clip[0] != "-" else "-") + args.clip[-1]
        description += f" The {side} side is cut away."
        notes.append(f"{removed:,} of {mesh.n_tets:,} elements on the {side} side are left out of the picture; its heading and element sizes are those of the whole mesh, and its count of CAD faces includes the cut")
        if blind:
            other = args.clip[1:] if args.clip.startswith("-") else "-" + args.clip
            notes.append(f"the cut faces away from the camera in the {listed(blind, MAX_VIEWS)} view{'s' if len(blind) > 1 else ''}; clip='{other}' would show it there")
    if counts.interface_triangles and not args.clip:
        notes.append(f"the {counts.interface_triangles:,} triangles between joined bodies lie inside and are not drawn; 'clip' opens the part")
    if about["usable"] != "yes":
        notes.append(about["verdict"])
    missed = size_note(ctx.workspace, stored)
    if missed is not None and not missed.explained:  # a warning in the other answers; the picture is called by that size
        notes.append(missed.text)
    notes += about["notes"]
    return MeshPicture(usable=about["usable"], mesh_id=stored.id, name=about["name"], description=description, images=images, colour_by=args.colour_by, value_range=spans,
                       marked=[marks[r] for r in sorted(marks)], notes=notes)


def _direction(shot: Any) -> np.ndarray:
    """Unit vector from the part to the camera."""
    import numpy as np

    return np.asarray(shot.views[0].direction)


def _facing(cut: str, towards: np.ndarray) -> float:
    """Cosine between the cut's outward normal (to the removed side) and the direction to the camera; above 0 the cut shows."""
    return (-1.0 if cut.startswith("-") else 1.0) * float(towards["xyz".index(cut[-1])])


def _values(mesh: Mesh, measure: str) -> tuple[np.ndarray, Literal["low", "high"]]:
    """The measure of every element, computed now from the arrays; unbounded values become NaN."""
    import numpy as np

    from fea.commands._meshio import MEASURES, UNBOUNDED
    from fea.mesh.quality import element_measures

    v = np.asarray(element_measures(mesh)[measure], dtype=np.float64)
    return np.where(np.abs(v) < UNBOUNDED, v, np.nan), MEASURES[measure][1] or "low"


def _drawn_surface(mesh: Mesh, meta: dict[str, Any], args: RenderArgs) -> tuple[Mesh, np.ndarray | None]:
    """The mesh with only the triangles to draw, and which elements are kept by the cut (None without one).

    The elements stay complete, so element numbers and the counts in the heading are those of the whole mesh. The
    record is left out, because the renderer colours a mesh that carries a quality report also when no colour was asked for.
    """
    import dataclasses

    import numpy as np

    from fea.core.mesh import boundary_tris

    if args.clip is None:
        skin = ~inner_triangles(mesh, meta)[0]
        return dataclasses.replace(mesh, tris=mesh.tris[skin], tri_face=mesh.tri_face[skin], tri_tet=mesh.tri_tet[skin], tri_local=mesh.tri_local[skin], meta={}), None
    axis, sign = "xyz".index(args.clip[-1]), -1.0 if args.clip.startswith("-") else 1.0
    lo, hi = mesh.bbox()
    origin = args.clip_origin[axis] if args.clip_origin is not None else 0.5 * (lo[axis] + hi[axis])
    kept = sign * (mesh.nodes[mesh.tets[:, :4], axis].mean(axis=1) - origin) <= 0.0
    if not kept.any() or kept.all():
        raise InputError(f"the cut at {args.clip[-1]} = {origin:.5g} m removes {'every element' if not kept.any() else 'nothing'}", code="bad_clip",
                         hint=f"the part goes from {lo[axis]:.5g} to {hi[axis]:.5g} m along {args.clip[-1]}")
    rows = np.flatnonzero(kept)
    tris, tet, local = boundary_tris(mesh.tets[rows])
    tet = rows[tet]
    face_of = np.zeros(4 * mesh.n_tets, dtype=np.int32)
    face_of[4 * mesh.tri_tet.astype(np.int64) + mesh.tri_local] = mesh.tri_face
    face = face_of[4 * tet.astype(np.int64) + local]
    face[face == 0] = int(mesh.tri_face.max()) + 1  # the cut itself: one more face, so its edge is outlined
    return dataclasses.replace(mesh, tris=tris, tri_face=face, tri_tet=tet, tri_local=local, meta={}), kept
