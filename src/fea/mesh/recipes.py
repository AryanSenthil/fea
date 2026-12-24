"""Turn the owner's fidelity dial into concrete Gmsh settings.

``quick`` and ``accurate`` are rows of one table of named defaults (suggestions the owner reviews).
``custom`` uses only what the recipe states. Nothing here lowers fidelity on its own: every value that was
chosen automatically, and why, is recorded in the :class:`ResolvedRecipe`, which ``generate_mesh`` stores
in ``mesh.meta["resolved"]``.

Wall thickness: ``MeshRecipe.elements_through_thickness`` (or the same key in ``extra``) together with
``extra["wall_thickness"]`` (metres or text with units, for example the minimum of the wall-thickness map)
gives ``size <= thickness / elements``. Without a stated thickness the crude estimate 2 x volume / area is
used: an average over each body, so a thin rib on a thick part is not seen. When the number of elements is the
table's own, that goes only as far as the table's finest automatic size; a number that was asked for is honoured
as long as the mesh is not expected to pass ``ASKED_WALL_NODES``. A recipe that gives ``size`` alone looks at no
wall. Every one of these cases is in the notes of the resolved recipe.

``MeshRecipe.point_sizes``: the stated size inside a sphere, growing back to the target size outside it by
``POINT_SIZE_GRADING`` per unit distance. A point size only refines. ``MeshRecipe.envelope`` belongs to fTetWild; Gmsh
puts its nodes on the CAD surface itself, and the resolved recipe says that it was not used.

Other options a recipe may carry in ``extra`` (all optional): ``algorithm_2d``, ``algorithm_3d``,
``optimize``, ``optimize_netgen``, ``optimize_threshold``, ``high_order_optimize`` (0 to 4),
``repair_ladder``, ``smoothing``, ``quality_gate`` (false skips the certified quality report),
``allow_invalid`` (true returns a mesh whose curved elements failed the Jacobian check, for inspection only) and
``gmsh_options`` (raw Gmsh number options, in the ``.brep``'s own length unit, applied last).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError
from fea.core.geometry import FaceInfo, GeometryModel
from fea.core.study import MeshRecipe
from fea.core.units import to_si

#: Threads one meshing process uses unless the recipe says otherwise (2D meshing flattens past 8).
DEFAULT_THREADS = 8
#: Gmsh 2D algorithm: 6 = Frontal-Delaunay (Gmsh's default; best element quality).
ALGORITHM_2D = 6
#: Gmsh 3D algorithm: 11 = parallel Delaunay (pdel3d), the Gmsh 5 default.
ALGORITHM_3D = 11
#: Gmsh's own tetrahedron optimiser stops at this quality (Gmsh default).
OPTIMIZE_THRESHOLD = 0.3
#: Smoothing passes on the surface mesh (Gmsh default).
SMOOTHING = 1
#: High-order optimisers tried in order, only while an element has a non-positive Jacobian after curving.
REPAIR_LADDER = ("HighOrderElastic", "HighOrder", "HighOrderFastCurving")
#: Rough element count for a size: tetrahedra = TETS_PER_CUBE * volume / size^3 (measured on Gmsh 5.0.0
#: with pdel3d: 4.1 to 4.3 on a plate with a hole at 138k and 660k tetrahedra).
TETS_PER_CUBE = 4.2
#: TET10 nodes per tetrahedron on the same meshes (1.43 at 660k tetrahedra, 1.50 at 138k).
NODES_PER_TET = 1.45
#: Nodes of a mesh of volume V and surface A at one element size h well below the walls: ``A3 V/h^3 + A2 A/h^2``. Fitted to 84
#: Gmsh meshes of nine catalogue parts (scratch/integ_commands_mesh/fit2.py). ``ASKED_WALL_NODES`` is counted with these.
NODES_PER_VOLUME, NODES_PER_AREA = 5.9, 4.2
#: Nodes from the faces of the part, for any size up to that of the whole part (``expected_nodes``). Fitted to 629 Gmsh meshes of
#: 58 parts with sizes from 0.0025 to 1 times the diagonal (scratch/second_fix/mesh-size/fit4.py). A face of area A has at
#: least ``TRIS_PER_AREA A/h^2`` triangles, and an edge of length L about ``L/h + EDGE_ROUNDING`` elements, never less than one.
TRIS_PER_AREA, EDGE_ROUNDING = 2.5, 0.6
#: A wall of one element has 3 nodes per surface triangle; behind many elements this share of them is left to the surface.
THICK_SURFACE_SHARE = 0.35
#: Behind a face with smaller elements the size grows back by about this much per unit of depth.
FINE_FACE_GRADING = 0.13
#: A number of elements through the wall that was asked for (with the wall itself only estimated) makes the elements smaller
#: until the mesh is expected to have this many nodes. Three million is the largest mesh that was made and timed here (40 s),
#: and what the accurate level itself makes of a thin-walled box; a 1 mm wall in a 100 mm box with two elements takes 1.3
#: million. To go further, give the size or the measured wall thickness.
ASKED_WALL_NODES = 3_000_000
#: Outside the sphere of a point size the element size grows by this much per unit distance, so that neighbouring
#: elements differ by about 30 percent.
POINT_SIZE_GRADING = 0.3
#: Gmsh's own element size at the corner points of a CAD part, as a share of the bounding-box diagonal. Until the option
#: Mesh.MeshSizeFromPoints was switched off, every larger size gave the mesh of this one.
GMSH_POINT_SIZE = 0.1
#: Extra keys this module understands; anything else is listed in ``ResolvedRecipe.ignored_extra``.
KNOWN_EXTRA = frozenset(
    {"wall_thickness", "elements_through_thickness", "algorithm_2d", "algorithm_3d", "optimize", "optimize_netgen",
     "optimize_threshold", "high_order_optimize", "repair_ladder", "smoothing", "gmsh_options", "quality_gate",
     "allow_invalid"}
)
#: Names Gmsh accepts for ``gmsh.model.mesh.optimize`` that repair curved elements.
HIGH_ORDER_METHODS = frozenset({"HighOrder", "HighOrderElastic", "HighOrderFastCurving"})


@dataclass(frozen=True)
class FidelityDefaults:
    """What one position of the dial means when the recipe leaves a value open."""

    bbox_divisions: float  # target size = bounding-box diagonal / this
    max_bbox_divisions: float  # an *estimated* wall thickness never pushes the size below diagonal / this
    elements_through_thickness: int  # target size <= wall thickness / this
    elements_per_circle: int  # curvature refinement: elements per full turn
    min_size_ratio: float  # minimum size = target size * this
    optimize_netgen: bool  # also run the (slow) Netgen optimiser
    high_order_optimize: int  # Gmsh Mesh.HighOrderOptimize applied to every mesh (0 = only the repair ladder)


#: The dial. Suggested values, for the owner to review.
FIDELITY_DEFAULTS: dict[str, FidelityDefaults] = {
    "quick": FidelityDefaults(
        bbox_divisions=25.0, max_bbox_divisions=100.0, elements_through_thickness=1, elements_per_circle=8,
        min_size_ratio=0.25, optimize_netgen=False, high_order_optimize=0,
    ),
    "accurate": FidelityDefaults(
        bbox_divisions=60.0, max_bbox_divisions=300.0, elements_through_thickness=3, elements_per_circle=16,
        min_size_ratio=0.1, optimize_netgen=False, high_order_optimize=0,
    ),
}
#: ``custom`` starts from these for everything except the size, which the recipe must give.
FIDELITY_DEFAULTS["custom"] = FIDELITY_DEFAULTS["accurate"]


class ResolvedRefinement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    face_ids: list[int]
    size: float  # m


class ResolvedPointSize(BaseModel):
    model_config = ConfigDict(extra="forbid")

    point: tuple[float, float, float]  # m
    size: float  # m, inside the sphere
    radius: float  # m
    transition: float  # m, shell around the sphere in which the size grows back; 0 = not finer than the target, no effect


class ResolvedRecipe(BaseModel):
    """Concrete mesher settings in SI units, ready to hand to the Gmsh worker."""

    model_config = ConfigDict(extra="forbid")

    fidelity: Literal["quick", "accurate", "custom"]
    size: float  # target element size, m
    #: "..._capped": stopped at the table's finest automatic size; "..._limited": at ``ASKED_WALL_NODES``.
    size_source: Literal["given", "bounding_box", "wall_thickness", "estimated_thickness", "estimated_thickness_capped", "estimated_thickness_limited"]
    min_size: float  # m
    elements_per_circle: int  # 0 = no curvature refinement
    wall_thickness: float | None = None  # m
    wall_thickness_source: Literal["given", "estimated"] | None = None
    elements_through_thickness: int | None = None
    refinements: list[ResolvedRefinement] = Field(default_factory=list)
    #: These two are left out of the dump when not given, so that other recipes keep the mesh ids they had.
    point_sizes: list[ResolvedPointSize] = Field(default_factory=list, exclude_if=lambda value: not value)
    envelope: float | None = Field(default=None, exclude_if=lambda value: value is None)  # m, for fTetWild
    curved: bool
    conformal_interfaces: bool
    deterministic: bool
    threads: int  # 1D and 2D meshing
    threads_3d: int  # 3D meshing; 1 when deterministic
    threads_high_order: int  # the order-2 pass (the same result for any count)
    algorithm_2d: int
    algorithm_3d: int
    optimize: bool
    optimize_netgen: bool
    optimize_threshold: float
    high_order_optimize: int
    repair_ladder: list[str]
    smoothing: int
    quality_gate: bool = True  # run the certified quality report (fea.mesh.quality) on the finished mesh
    allow_invalid: bool = False  # return the mesh even when curved elements fail the Jacobian check (to look at them)
    gmsh_options: dict[str, float] = Field(default_factory=dict)  # raw overrides, .brep length unit
    model_diagonal: float  # m
    estimated_tets: int  # rough, before meshing
    estimated_nodes: int
    notes: list[str] = Field(default_factory=list)  # plain-language record of automatic choices
    ignored_extra: list[str] = Field(default_factory=list)

    def gmsh_number_options(self, unit_scale_to_m: float) -> dict[str, float]:
        """Gmsh number options for this recipe, with lengths in the ``.brep``'s unit."""
        s = float(unit_scale_to_m)
        options = {
            "Mesh.MeshSizeMax": self.size / s,
            "Mesh.MeshSizeMin": self.min_size / s,
            "Mesh.MeshSizeFromCurvature": float(self.elements_per_circle),
            # At 1, Gmsh gives every CAD point that has no size of its own (here: all of them) GMSH_POINT_SIZE of the part, and
            # that size wins over any larger one that was asked for.
            "Mesh.MeshSizeFromPoints": 0.0,
            "Mesh.MeshSizeExtendFromBoundary": 1.0,
            "Mesh.Algorithm": float(self.algorithm_2d),
            "Mesh.Algorithm3D": float(self.algorithm_3d),
            "Mesh.Optimize": float(self.optimize),
            "Mesh.OptimizeNetgen": float(self.optimize_netgen),
            "Mesh.OptimizeThreshold": self.optimize_threshold,
            "Mesh.HighOrderOptimize": float(self.high_order_optimize),
            "Mesh.Smoothing": float(self.smoothing),
        }
        options.update(self.gmsh_options)
        return options


def estimate_wall_thickness(model: GeometryModel) -> float | None:
    """Smallest ``2 * volume / surface area`` over the bodies: exact for a thin plate, a third of the side for a cube."""
    area: dict[int, float] = {}
    for face in model.faces:
        area[face.body] = area.get(face.body, 0.0) + face.area
    values = [2.0 * body.volume / area[body.id] for body in model.bodies if area.get(body.id, 0.0) > 0.0 and body.volume > 0.0]
    return min(values) if values else None


def uniform_nodes(model: GeometryModel, size: float) -> float:
    """Nodes to expect at one element size everywhere, from the volume and the surface."""
    return NODES_PER_VOLUME * sum(b.volume for b in model.bodies) / size**3 + NODES_PER_AREA * sum(f.area for f in model.faces) / size**2


def size_for_nodes(model: GeometryModel, nodes: float) -> float:
    """The element size at which ``uniform_nodes`` gives this many (0 for a part without volume and surface)."""
    volume, area = NODES_PER_VOLUME * sum(b.volume for b in model.bodies), NODES_PER_AREA * sum(f.area for f in model.faces)
    lo, hi = 0.0, math.cbrt(2.0 * volume / nodes) + math.sqrt(2.0 * area / nodes)  # at hi both terms are below half of it
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mid <= 0.0 or volume / mid**3 + area / mid**2 > nodes else (lo, mid)
    return hi


def face_width(face: FaceInfo) -> float:
    """Width of the rectangle with the area and the border length of a face: that of a strip, a ring or the edge of a sheet."""
    half = 0.5 * (face.perimeter or 4.0 * math.sqrt(face.area))
    return 0.5 * half - math.sqrt(max(0.25 * half * half - face.area, 0.0))


def expected_nodes(model: GeometryModel, resolved: ResolvedRecipe) -> float:
    """Nodes to expect of this recipe, without its point sizes: from the volume, the triangles that each face needs at the least, and
    the smaller elements on and behind round and refined faces."""
    h = resolved.size
    size = {f.id: h for f in model.faces}
    if resolved.elements_per_circle:
        for f in model.faces:
            if f.surface_type in ("cylinder", "sphere") and f.radius:
                size[f.id] = min(h, max(2.0 * math.pi * f.radius / resolved.elements_per_circle, resolved.min_size))
    for r in resolved.refinements:
        for i in r.face_ids:
            size[i] = min(size[i], r.size)
    total = 0.0
    for body in model.bodies:
        faces = [f for f in model.faces if f.body == body.id and f.area > 0.0]
        area, fine = sum(f.area for f in faces), sum(f.area for f in faces if size[f.id] < h)
        triangles = 0.0
        for f in faces:
            hf, border = size[f.id], f.perimeter or 4.0 * math.sqrt(f.area)
            width = face_width(f)
            segments = max(2.0 * sum(max(1.0, x / hf + EDGE_ROUNDING) for x in (width, 0.5 * border - width)), f.n_edges)
            triangles += max(segments - 2.0, TRIS_PER_AREA * f.area / min(hf, border / segments) ** 2)
            if hf < h:
                depth = min(body.volume / fine, (h - hf) / FINE_FACE_GRADING)
                total += NODES_PER_VOLUME * f.area / (2.0 * FINE_FACE_GRADING) * (hf**-2 - (hf + FINE_FACE_GRADING * depth) ** -2)
        layers = 2.0 * body.volume / area / h if area > 0.0 else 0.0
        total += NODES_PER_VOLUME * body.volume / h**3 + 3.0 * triangles * (1.0 - (1.0 - THICK_SURFACE_SHARE) * layers / (1.0 + layers))
    return max(total, 10.0)


def _face_ids(model: GeometryModel, selector: Any) -> list[int]:
    """Face ids for a refinement selector; anything but ``by: id`` needs the geometry engine."""
    if getattr(selector, "by", None) == "id":
        ids = sorted(set(selector.ids))
    else:
        try:
            from fea.geometry.select import resolve_faces
        except ImportError as exc:
            raise InputError(
                f"cannot resolve a '{getattr(selector, 'by', '?')}' face selector here",
                hint="resolve the study first (fea.core.study.resolve_study) or give face ids",
            ) from exc
        ids = sorted(set(resolve_faces(model, selector)))
    known = {f.id for f in model.faces}
    missing = [i for i in ids if i not in known]
    if missing or not ids:
        raise InputError(f"a mesh refinement names face(s) {missing or ids} that the geometry does not have", code="unknown_face")
    return ids


def _positive(name: str, value: float) -> float:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
        raise InputError(f"mesh recipe: {name} must be a positive length, got {value!r}")
    return float(value)


def _point_sizes(recipe: MeshRecipe, size: float, box: Any, notes: list[str]) -> list[ResolvedPointSize]:
    """The recipe's point sizes in concrete numbers; one that cannot refine anything is said to change nothing."""
    out = []
    for index, item in enumerate(recipe.point_sizes):
        fine = _positive("point size", item.size)
        radius = fine if item.radius is None else _positive("point size radius", item.radius)
        nearest = [min(max(c, lo), hi) for c, lo, hi in zip(item.point, box[:3], box[3:], strict=True)]
        gap = math.dist(item.point, nearest) - radius
        if gap > 0.0:
            raise InputError(f"mesh recipe: the sphere of point size {index} lies {gap:.4g} m outside the geometry's bounding box",
                             code="point_size_outside", hint="give the point in metres, in the coordinates of the geometry")
        if fine >= size:
            notes.append(f"point size {index} ({fine:.4g} m) is not smaller than the target size {size:.4g} m, so it changes nothing")
        out.append(ResolvedPointSize(point=item.point, size=fine, radius=radius, transition=max(size - fine, 0.0) / POINT_SIZE_GRADING))
    return out


def _int_option(extra: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = extra.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise InputError(f"mesh recipe: extra['{key}'] must be an integer from {lo} to {hi}, got {value!r}")
    return value


def _bool_option(extra: dict[str, Any], key: str, default: bool) -> bool:
    value = extra.get(key, default)
    if not isinstance(value, bool):
        raise InputError(f"mesh recipe: extra['{key}'] must be true or false, got {value!r}")
    return value


def resolve_recipe(model: GeometryModel, recipe: MeshRecipe | None = None) -> ResolvedRecipe:
    """Turn a mesh recipe into concrete settings for this geometry, recording every automatic choice."""
    recipe = recipe or MeshRecipe()
    extra = dict(recipe.extra)
    defaults = FIDELITY_DEFAULTS[recipe.fidelity]
    notes: list[str] = []

    box = model.bbox
    diagonal = math.dist(box[:3], box[3:])
    if not diagonal > 0.0:
        raise InputError("the geometry has an empty bounding box, so no element size can be chosen")

    # wall thickness: stated by the owner, or (quick and accurate only) estimated from the bodies
    thickness: float | None = None
    thickness_source: str | None = None
    through: int | None = None
    asked: int | None = recipe.elements_through_thickness  # the recipe's own field wins over extra
    if asked is None and "elements_through_thickness" in extra:
        asked = _int_option(extra, "elements_through_thickness", 1, 1, 1000)
    if extra.get("wall_thickness") is not None:
        thickness = _positive("extra['wall_thickness']", to_si(extra["wall_thickness"], "m"))
        thickness_source = "given"
    elif asked is not None or (recipe.fidelity != "custom" and recipe.size is None):
        thickness = estimate_wall_thickness(model)
        thickness_source = "estimated" if thickness is not None else None
    if thickness is not None:
        through = asked if asked is not None else defaults.elements_through_thickness
    elif asked is not None:
        notes.append("elements_through_thickness was ignored: no wall thickness is known (give extra['wall_thickness'])")

    # target size
    if recipe.size is not None:
        size, source = _positive("size", recipe.size), "given"
    elif recipe.fidelity == "custom":
        raise InputError("mesh recipe: fidelity 'custom' needs 'size'", hint="give size, or use 'quick' or 'accurate'")
    else:
        size, source = diagonal / defaults.bbox_divisions, "bounding_box"
        notes.append(f"size {size:.4g} m = bounding-box diagonal {diagonal:.4g} m / {defaults.bbox_divisions:g} ({recipe.fidelity})")
    if thickness is not None and through is not None:
        wanted = thickness / through
        if thickness_source == "given":
            if wanted < size:
                size, source = wanted, "wall_thickness"
                notes.append(f"size {size:.4g} m = wall thickness {thickness:.4g} m / {through} elements through it")
        elif wanted < size:
            floor, stop = diagonal / defaults.max_bbox_divisions, "estimated_thickness_capped"
            reason = f"diagonal / {defaults.max_bbox_divisions:g}"
            if asked is not None:
                least = size_for_nodes(model, ASKED_WALL_NODES)
                if wanted >= least:  # what was asked for is made, however small the elements are for this part
                    floor = wanted
                elif recipe.size is None and least < floor:  # as close to it as the node count allows
                    floor, stop, reason = least, "estimated_thickness_limited", f"about {ASKED_WALL_NODES / 1e6:g} million nodes"
            if wanted < floor:
                if floor < size:
                    size, source = floor, stop
                if asked is not None:
                    notes.append(
                        f"{asked} elements were asked for through the estimated wall of {thickness:.4g} m (2 x volume / surface area), which takes "
                        f"{wanted:.4g} m elements, about {uniform_nodes(model, wanted) / 1e6:.2g} million nodes. "
                        + (f"The size stops at {size:.4g} m ({reason})" if source == stop else f"It stops at the size of {size:.4g} m that was given")
                        + f": about {thickness / size:.2g} through that wall. Give 'size' or wall_thickness to go finer."
                    )
                else:
                    notes.append(
                        f"the estimated wall thickness {thickness:.4g} m (2 x volume / surface area) asks for "
                        f"{wanted:.4g} m elements; the automatic size stops at {floor:.4g} m ({reason}). "
                        "Give 'size' or extra['wall_thickness'] to go finer."
                    )
            else:
                size, source = wanted, "estimated_thickness"
                notes.append(
                    f"size {size:.4g} m = estimated wall thickness {thickness:.4g} m (2 x volume / surface area) / {through}"
                )

    refinements = [
        ResolvedRefinement(face_ids=_face_ids(model, r.faces), size=_positive("refinement size", r.size))
        for r in recipe.refinements
    ]
    point_sizes = _point_sizes(recipe, size, box, notes)
    if recipe.envelope is not None:
        notes.append(f"envelope {recipe.envelope:.4g} m is for the fTetWild mesher only; Gmsh puts its nodes on the CAD surface itself")
    if recipe.min_size is not None:
        min_size = _positive("min_size", recipe.min_size)
        if min_size > size:
            raise InputError(f"mesh recipe: min_size {min_size:g} m is larger than the target size {size:g} m",
                             hint=f"give a min_size of at most the size ({size:g} m) or a larger size, or leave min_size out: "
                                  f"it is then {defaults.min_size_ratio:g} x the size, {size * defaults.min_size_ratio:.4g} m here")
    else:
        min_size = size * defaults.min_size_ratio
    finest = min((r.size for r in (*refinements, *point_sizes)), default=min_size)
    if finest < min_size:
        notes.append(f"minimum size lowered from {min_size:.4g} m to {finest:.4g} m so the finest refinement is honoured")
        min_size = finest

    per_circle = defaults.elements_per_circle if recipe.elements_per_circle is None else recipe.elements_per_circle
    if per_circle != 0 and per_circle < 3:
        raise InputError(f"mesh recipe: elements_per_circle must be 0 (off) or at least 3, got {per_circle}")

    threads = DEFAULT_THREADS if recipe.threads is None else recipe.threads
    if threads < 1:
        raise InputError(f"mesh recipe: threads must be at least 1, got {threads}")

    ladder = extra.get("repair_ladder", list(REPAIR_LADDER))
    if not isinstance(ladder, (list, tuple)) or any(m not in HIGH_ORDER_METHODS for m in ladder):
        raise InputError(f"mesh recipe: extra['repair_ladder'] must list names from {sorted(HIGH_ORDER_METHODS)}")
    raw = extra.get("gmsh_options", {})
    if not isinstance(raw, dict) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw.values()):
        raise InputError("mesh recipe: extra['gmsh_options'] must map Gmsh option names to numbers")
    if raw:
        notes.append(f"raw Gmsh options applied last, in the .brep's length unit: {sorted(raw)}")

    volume = sum(b.volume for b in model.bodies)
    tets = TETS_PER_CUBE * volume / size**3
    return ResolvedRecipe(
        fidelity=recipe.fidelity,
        size=size,
        size_source=source,
        min_size=min_size,
        elements_per_circle=per_circle,
        wall_thickness=thickness,
        wall_thickness_source=thickness_source,
        elements_through_thickness=through,
        refinements=refinements,
        point_sizes=point_sizes,
        envelope=recipe.envelope,
        curved=recipe.curved,
        conformal_interfaces=recipe.conformal_interfaces,
        deterministic=recipe.deterministic,
        threads=threads,
        threads_3d=1 if recipe.deterministic else threads,
        threads_high_order=threads,
        algorithm_2d=_int_option(extra, "algorithm_2d", ALGORITHM_2D, 1, 12),
        algorithm_3d=_int_option(extra, "algorithm_3d", ALGORITHM_3D, 1, 11),
        optimize=bool(extra.get("optimize", True)),
        optimize_netgen=bool(extra.get("optimize_netgen", defaults.optimize_netgen)),
        optimize_threshold=float(extra.get("optimize_threshold", OPTIMIZE_THRESHOLD)),
        high_order_optimize=_int_option(extra, "high_order_optimize", defaults.high_order_optimize, 0, 4),
        repair_ladder=list(ladder),
        smoothing=_int_option(extra, "smoothing", SMOOTHING, 0, 100),
        quality_gate=_bool_option(extra, "quality_gate", True),
        allow_invalid=_bool_option(extra, "allow_invalid", False),
        gmsh_options={str(k): float(v) for k, v in raw.items()},
        model_diagonal=diagonal,
        estimated_tets=int(round(tets)),
        estimated_nodes=int(round(tets * NODES_PER_TET)),
        notes=notes,
        ignored_extra=sorted(k for k in extra if k not in KNOWN_EXTRA),
    )
