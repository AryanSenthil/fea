"""Part shapes several cases share: a named box and a quarter ring. Millimetres throughout."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

from build123d import Align, Box, Circle, GeomType, Rectangle, extrude

from ._geom import name_faces, of_type, plane, single_solid, write_named_step
from .base import FaceFact, GeometryFacts

Vec3 = tuple[float, float, float]
BOX_SIDES = ("x0", "x1", "y0", "y1", "z0", "z1")


def box_solid(size: Vec3, origin: Vec3):
    """An axis-aligned box from ``origin`` with edge lengths ``size``."""
    box = Box(*size, align=(Align.MIN, Align.MIN, Align.MIN)).translate(origin)
    return single_solid(box)


def _box_rules(size: Vec3, origin: Vec3, names: Mapping[str, str]) -> dict:
    (lx, ly, lz), (ox, oy, oz) = size, origin
    planes = {
        "x0": plane((-1, 0, 0), -ox), "x1": plane((1, 0, 0), ox + lx),
        "y0": plane((0, -1, 0), -oy), "y1": plane((0, 1, 0), oy + ly),
        "z0": plane((0, 0, -1), -oz), "z1": plane((0, 0, 1), oz + lz),
    }  # fmt: skip
    grouped: dict = {}
    for side, name in names.items():
        grouped.setdefault(name, []).append(planes[side])
    return {name: (lambda f, ps=ps: any(p(f) for p in ps)) for name, ps in grouped.items()}


def write_box(out_dir: Path, stem: str, size: Vec3, origin: Vec3, names: Mapping[str, str], body: str) -> Path:
    """Write a box whose six faces carry ``names`` (side key -> name; several sides may share a name)."""
    solid = box_solid(size, origin)
    faces = name_faces(solid, _box_rules(size, origin, names))
    return write_named_step(out_dir, stem, {body: solid}, faces)


def box_facts(size: Vec3, names: Mapping[str, str], body: str, points: Mapping[str, Vec3] | None = None) -> GeometryFacts:
    """Closed-form volume, face areas and normals of a named box."""
    lx, ly, lz = size
    side = {
        "x0": (ly * lz, (-1.0, 0.0, 0.0)), "x1": (ly * lz, (1.0, 0.0, 0.0)),
        "y0": (lx * lz, (0.0, -1.0, 0.0)), "y1": (lx * lz, (0.0, 1.0, 0.0)),
        "z0": (lx * ly, (0.0, 0.0, -1.0)), "z1": (lx * ly, (0.0, 0.0, 1.0)),
    }  # fmt: skip
    grouped: dict[str, list[str]] = {}
    for key, name in names.items():
        grouped.setdefault(name, []).append(key)
    faces = [
        FaceFact(
            name=name,
            count=len(keys),
            area=sum(side[k][0] for k in keys),
            surface="plane",
            normal=side[keys[0]][1] if len(keys) == 1 else None,
        )
        for name, keys in grouped.items()
    ]
    volume = lx * ly * lz
    return GeometryFacts(volume=volume, bodies={body: volume}, faces=faces, points=dict(points or {}),
                         formula="lx * ly * lz")


# ------------------------------------------------------------------ quarter ring
RING_SIDES = ("inner", "outer", "x0", "y0", "z0", "z1")


def write_quarter_ring(out_dir: Path, stem: str, a: float, b: float, h: float, names: Mapping[str, str],
                       body: str) -> Path:
    """Write the x >= 0, y >= 0 quarter of a ring (radii a < b, axial length h along z from z = 0)."""
    section = (Circle(b) - Circle(a)) & Rectangle(2 * b, 2 * b, align=(Align.MIN, Align.MIN))
    solid = single_solid(extrude(section, amount=h))
    rules = {
        names["inner"]: of_type(GeomType.CYLINDER, lambda f: math.hypot(f.center().X, f.center().Y) < (a + b) / 2),
        names["outer"]: of_type(GeomType.CYLINDER, lambda f: math.hypot(f.center().X, f.center().Y) > (a + b) / 2),
        names["x0"]: plane((-1, 0, 0), 0.0),
        names["y0"]: plane((0, -1, 0), 0.0),
        names["z0"]: plane((0, 0, -1), 0.0),
        names["z1"]: plane((0, 0, 1), h),
    }
    return write_named_step(out_dir, stem, {body: solid}, name_faces(solid, rules))


def quarter_ring_facts(a: float, b: float, h: float, names: Mapping[str, str], body: str,
                       points: Mapping[str, Vec3] | None = None) -> GeometryFacts:
    """Closed-form volume and face areas of the quarter ring."""
    end = math.pi / 4 * (b * b - a * a)
    faces = [
        FaceFact(name=names["inner"], count=1, area=math.pi / 2 * a * h, surface="cylinder"),
        FaceFact(name=names["outer"], count=1, area=math.pi / 2 * b * h, surface="cylinder"),
        FaceFact(name=names["x0"], count=1, area=(b - a) * h, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name=names["y0"], count=1, area=(b - a) * h, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name=names["z0"], count=1, area=end, surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name=names["z1"], count=1, area=end, surface="plane", normal=(0.0, 0.0, 1.0)),
    ]
    volume = end * h
    return GeometryFacts(volume=volume, bodies={body: volume}, faces=faces, points=dict(points or {}),
                         formula="pi/4 * (b^2 - a^2) * h")
