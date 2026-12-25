"""Helpers the case scripts share: name faces by geometric rules and write STEP with those names.

Geometry is built with build123d, in millimetres. That package is in the ``dev`` dependency group, which a plain
``uv sync`` installs, so an install without that group cannot run the benchmark cases. STEP files are written by the geometry fixtures' XCAF writer, so face and body
names land on ``ADVANCED_FACE`` / ``MANIFOLD_SOLID_BREP`` exactly as in real files.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from build123d import Face, GeomType, Shape

from fea.core.errors import GeometryError

#: Positions and directions closer than this (mm, or cosine slack) count as equal when naming faces.
NAME_TOL_MM = 1e-6
NORMAL_TOL = 1e-9

FacePredicate = Callable[[Face], bool]


def _close(a: float, b: float, tol: float = NAME_TOL_MM) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def plane(normal: tuple[float, float, float], offset: float) -> FacePredicate:
    """Planar faces with this outward normal whose plane sits at ``offset`` mm along it."""
    n = _unit(normal)

    def pred(f: Face) -> bool:
        if f.geom_type != GeomType.PLANE:
            return False
        fn = f.normal_at()
        if fn.X * n[0] + fn.Y * n[1] + fn.Z * n[2] < 1.0 - NORMAL_TOL:
            return False
        c = f.center()
        return _close(c.X * n[0] + c.Y * n[1] + c.Z * n[2], offset)

    return pred


def of_type(kind: GeomType, where: FacePredicate | None = None) -> FacePredicate:
    """Faces of one surface type, optionally also passing ``where``."""

    def pred(f: Face) -> bool:
        return f.geom_type == kind and (where is None or where(f))

    return pred


def center_where(test: Callable[[float, float, float], bool]) -> FacePredicate:
    """Faces whose area centroid (mm) passes ``test(x, y, z)``."""

    def pred(f: Face) -> bool:
        c = f.center()
        return test(c.X, c.Y, c.Z)

    return pred


def _unit(v: Iterable[float]) -> tuple[float, float, float]:
    x, y, z = v
    n = math.sqrt(x * x + y * y + z * z)
    return (x / n, y / n, z / n)


def name_faces(shape: Shape, rules: Mapping[str, FacePredicate], *, require_all: bool = True) -> dict[str, list[Face]]:
    """Give every face of ``shape`` exactly one name from ``rules`` (checked; a miss is an error)."""
    names: dict[str, list[Face]] = {name: [] for name in rules}
    for face in shape.faces():
        hits = [name for name, pred in rules.items() if pred(face)]
        if len(hits) > 1:
            raise GeometryError(f"face at {face.center()} matches several names: {hits}", code="case_naming")
        if not hits:
            if require_all:
                raise GeometryError(f"face at {face.center()} ({face.geom_type}) has no name", code="case_naming")
            continue
        names[hits[0]].append(face)
    empty = [name for name, faces in names.items() if not faces]
    if empty:
        raise GeometryError(f"no face matched the names {empty}", code="case_naming")
    return names


def write_named_step(
    out_dir: Path,
    stem: str,
    bodies: Mapping[str, Any],
    faces: Mapping[str, list[Face]],
) -> Path:
    """Write the bodies (name -> build123d solid) with named faces to ``out_dir/stem.step`` in mm."""
    from build123d import Compound

    from fea.geometry.fixtures.export import write_step

    solids = list(bodies.values())
    shape = solids[0] if len(solids) == 1 else Compound(children=solids)
    face_map = {name: [f.wrapped for f in fs] for name, fs in faces.items()}
    body_map = {name: _solid_of(b).wrapped for name, b in bodies.items()}
    return write_step(shape.wrapped, Path(out_dir) / f"{stem}.step", face_names=face_map, body_names=body_map, unit="mm")


def _solid_of(part: Any) -> Any:
    """The single solid inside a build123d part (a Part is a compound)."""
    solids = part.solids()
    if len(solids) != 1:
        raise GeometryError(f"expected one solid, got {len(solids)}", code="case_geometry")
    return solids[0]


def single_solid(part: Any) -> Any:
    """The one solid of a build123d result, checked."""
    return _solid_of(part)


def ellipse_quarter_perimeter(a: float, b: float) -> float:
    """Arc length of a quarter ellipse with semi-axes ``a`` and ``b`` (complete elliptic integral)."""
    from scipy.special import ellipe

    major, minor = max(a, b), min(a, b)
    return major * float(ellipe(1.0 - (minor / major) ** 2))
