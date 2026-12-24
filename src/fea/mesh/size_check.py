"""Was the element size that was asked for reached? One sentence when it was not, from the record of a finished mesh.

Elements smaller than the size are often right: round faces get a number of elements around a full circle, no element is wider
than the face it lies on, and refinements ask for it. Those reasons are named. What they do not explain is said just as plainly.
Nothing here loads a CAD shape or the arrays of a mesh.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fea.core.geometry import GeometryModel
from fea.mesh.recipes import GMSH_POINT_SIZE, ResolvedRecipe, expected_nodes, face_width

#: The median edge counts as the size asked for between these multiples of it. Where the size decides, it was 0.7 to 1.4 times the size.
SIZE_REACHED = (0.5, 2.0)
#: With more than this many times the nodes to expect, round faces, narrow faces and refinements do not explain the small elements.
#: In 629 meshes the real count was at most 3.2 times the expected one.
EXPLAINED_NODES = 4.0


@dataclass(frozen=True)
class SizeMissed:
    """The sentence, and whether the shape or the recipe explains it (then it is a note, otherwise a warning)."""

    text: str
    explained: bool


def _mm(value: float) -> str:
    return f"{value:.4g} m" if value >= 1.0 else f"{1e3 * value:.3g} mm"


def unused_size(meta: Mapping[str, Any]) -> float | None:
    """The size that a Gmsh mesh really had when Gmsh's own size at the CAD points won over the larger one of the recipe, else None."""
    resolved = meta.get("resolved") or {}
    if not (meta.get("gmsh_options") or {}).get("Mesh.MeshSizeFromPoints") or not resolved.get("model_diagonal"):
        return None
    used = max(GMSH_POINT_SIZE * resolved["model_diagonal"], resolved.get("min_size") or 0.0)
    return used if resolved["size"] > 1.001 * used else None


def size_missed(meta: Mapping[str, Any], model: GeometryModel | None) -> SizeMissed | None:
    """What to say about the element size of a mesh; None when it was reached, or when none was asked for."""
    given, resolved = meta.get("recipe") or {}, meta.get("resolved") or {}
    asked, edges = given.get("size"), ((meta.get("quality") or {}).get("measures") or {}).get("edge_length") or {}
    typical = (edges.get("percentiles") or {}).get("p50")
    if not asked or not resolved.get("size"):
        return None
    raw = (given.get("extra") or {}).get("gmsh_options") or {}
    used = unused_size(meta)
    if used is not None:
        if "Mesh.MeshSizeFromPoints" in raw:
            return SizeMissed(f"The element size of {_mm(asked)} was not used: the raw option Mesh.MeshSizeFromPoints in 'extra' keeps the elements at {_mm(used)} or less.", True)
        return SizeMissed(f"The element size of {_mm(asked)} was not used: this mesh is from an earlier version, which went no larger than {_mm(used)} on this part. "
                          "mesh.generate with the same arguments makes the mesh that was asked for.", False)
    if typical is None or SIZE_REACHED[0] * asked <= typical <= SIZE_REACHED[1] * asked:
        return None
    said = f"The typical element edge is {_mm(typical)} long, where {_mm(asked)} was asked for"
    if typical > asked:
        return SizeMissed(f"{said}; " + (f"raw options in 'extra' were applied last ({', '.join(sorted(raw))})." if raw else "the size was not reached, and nothing in the recipe explains it."), bool(raw))
    reasons = _reasons(resolved, asked, model) + ([f"raw options in 'extra' were applied last ({', '.join(sorted(raw))})"] if raw else [])
    if model is None and not reasons:
        return SizeMissed(f"{said}; the part is no longer stored, so the reason cannot be looked up.", True)
    expected = None if model is None or given.get("point_sizes") or raw else _expected(model, resolved)
    made = (meta.get("counts") or {}).get("nodes") or 0
    if reasons and (expected is None or made <= EXPLAINED_NODES * expected):
        return SizeMissed(f"{said}: {', and '.join(reasons)}.", True)
    more = f": about {expected:,.2g} nodes were to be expected, and it has {made:,}" if expected is not None and made > EXPLAINED_NODES * expected else ""
    return SizeMissed(f"{said}; the shape of the part and the recipe do not explain it{more}. Do not take this mesh for one of the size asked for.", False)


def _reasons(resolved: Mapping[str, Any], asked: float, model: GeometryModel | None) -> list[str]:
    """Why elements may rightly be smaller than ``asked``, each one a fact about the recipe or the part."""
    size, out = resolved["size"], []
    if size < 0.999 * asked:
        out.append(f"the elements wanted through the wall take {_mm(size)}")
    if any(r["size"] < size for r in (*(resolved.get("refinements") or []), *(resolved.get("point_sizes") or []))):
        out.append("smaller elements were asked for on some faces or around points")
    if model is None:
        return out
    around, least = resolved.get("elements_per_circle") or 0, resolved.get("min_size") or 0.0
    # the small radius of a fillet or a cone is not in the record, but those faces get the same number of elements
    if around and any(max(6.283 * f.radius / around, least) < size if f.surface_type in ("cylinder", "sphere") and f.radius else f.surface_type != "plane" for f in model.faces):
        out.append(f"round faces get {around} elements around a full circle")
    narrow = [w for w in (face_width(f) for f in model.faces if f.area > 0.0) if w < size]
    if narrow:
        n, of = len(narrow), len(model.faces)
        out.append(f"{f'all {of}' if n == of else f'{n} of {of}'} faces {'is' if n == 1 else 'are'} narrower than one element (down to about {_mm(min(narrow))})")
    return out


def _expected(model: GeometryModel, resolved: Mapping[str, Any]) -> float | None:
    try:
        return expected_nodes(model, ResolvedRecipe.model_validate(dict(resolved)))
    except ValueError:  # the settings of an older version
        return None
