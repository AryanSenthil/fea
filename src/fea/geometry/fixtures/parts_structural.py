"""Good parts, part 1: bar, L-bracket, thin-wall box, ribbed plate, slender column (millimetres)."""

from __future__ import annotations

import math

from fea.core.errors import InputError

from . import _occ as o
from .model import BuiltPart


def require(ok: bool, message: str) -> None:
    """Reject parameters that would not give the intended part."""
    if not ok:
        raise InputError(message, hint="change the fixture parameters")


def cantilever_bar(length: float, width: float, height: float) -> BuiltPart:
    """Rectangular bar along x, fixed end at x = 0, loaded end at x = length, section centred on the x axis."""
    require(min(length, width, height) > 0, "bar dimensions must be positive")
    L, w, h = length, width, height
    s = o.box(0, -w / 2, -h / 2, L, w / 2, h / 2)
    names = {
        "fixed": o.planes(s, (-1, 0, 0), 0.0),
        "load": o.planes(s, (1, 0, 0), L),
        "top": o.planes(s, (0, 0, 1), h / 2),
        "bottom": o.planes(s, (0, 0, -1), h / 2),
        "front": o.planes(s, (0, -1, 0), w / 2),
        "back": o.planes(s, (0, 1, 0), w / 2),
    }
    return BuiltPart(s, names, {"bar": [s]}, L * w * h, "closed form L*w*h")


def l_bracket(
    thickness: float,
    base_length: float,
    upright_height: float,
    width: float,
    fillet_radius: float,
    hole_diameter: float,
    hole_x: float,
    hole_spacing: float,
    n_holes: int,
) -> BuiltPart:
    """L-bracket: base along x, upright along z, inside fillet, mounting holes through the base along z."""
    t, L, H, W, r, d = thickness, base_length, upright_height, width, fillet_radius, hole_diameter
    require(t > 0 and W > 0 and r >= 0 and d > 0, "thickness, width and hole diameter must be positive")
    require(L > t + r and H > t + r, "the legs must be longer than thickness plus fillet radius")
    require(n_holes in (0, 1, 2), "n_holes must be 0, 1 or 2")
    if n_holes:
        require(hole_x - d / 2 > t + r, "the holes cut into the fillet or upright; increase hole_x")
        require(hole_x + d / 2 < L, "the holes run off the end of the base; decrease hole_x")
        require(hole_spacing > d and hole_spacing / 2 + d / 2 < W / 2, "hole_spacing does not fit the width")
    y0 = -W / 2
    segs: list[tuple] = [("line", (0, y0, 0), (L, y0, 0)), ("line", (L, y0, 0), (L, y0, t))]
    if r > 0:
        c = t + r - r / math.sqrt(2)
        segs += [("line", (L, y0, t), (t + r, y0, t)), ("arc", (t + r, y0, t), (c, y0, c), (t, y0, t + r))]
        segs += [("line", (t, y0, t + r), (t, y0, H))]
    else:
        segs += [("line", (L, y0, t), (t, y0, t)), ("line", (t, y0, t), (t, y0, H))]
    segs += [("line", (t, y0, H), (0, y0, H)), ("line", (0, y0, H), (0, y0, 0))]
    s = o.prism(o.face_from_segments(segs), (0, W, 0))
    hole_y = [-hole_spacing / 2, hole_spacing / 2][:n_holes]
    if hole_y:
        s = o.cut(s, *[o.cylinder((hole_x, y, -1.0), (0, 0, 1), d / 2, t + 2.0) for y in hole_y])
    names = {
        "base_bottom": o.planes(s, (0, 0, -1), 0.0),
        "base_end": o.planes(s, (1, 0, 0), L),
        "base_top": o.planes(s, (0, 0, 1), t),
        "upright_inner": o.planes(s, (1, 0, 0), t),
        "load": o.planes(s, (0, 0, 1), H),
        "upright_outer": o.planes(s, (-1, 0, 0), 0.0),
        "side_1": o.planes(s, (0, -1, 0), W / 2),
        "side_2": o.planes(s, (0, 1, 0), W / 2),
    }
    if r > 0:
        names["fillet"] = o.cylinders(s, r, where=lambda p, a: abs(abs(a[1]) - 1) < 1e-9)
    for i, y in enumerate(hole_y, start=1):
        names[f"hole_{i}"] = o.cylinders(
            s, d / 2, where=lambda p, a, y=y: abs(p[0] - hole_x) < 1e-6 and abs(p[1] - y) < 1e-6
        )
    area = L * t + (H - t) * t + r * r * (1 - math.pi / 4)
    vol = W * area - len(hole_y) * math.pi * (d / 2) ** 2 * t
    note = "closed form W*(L*t + (H-t)*t + r^2*(1-pi/4)) - holes*pi*d^2/4*t; the fillet term is exact"
    return BuiltPart(s, names, {"bracket": [s]}, vol, note)


def thin_wall_box(length: float, width: float, height: float, wall: float, floor: float | None) -> BuiltPart:
    """Open-top enclosure with walls of thickness ``wall`` and a floor of ``floor`` (defaults to ``wall``)."""
    L, W, H, t = length, width, height, wall
    f = t if floor is None else floor
    require(t > 0 and f > 0, "wall and floor thickness must be positive")
    require(2 * t < min(L, W) and f < H, "walls or floor too thick for the box")
    s = o.cut(o.box(0, 0, 0, L, W, H), o.box(t, t, f, L - t, W - t, H + 1.0))
    names = {
        "bottom": o.planes(s, (0, 0, -1), 0.0),
        "floor": o.planes(s, (0, 0, 1), f),
        "rim": o.planes(s, (0, 0, 1), H),
        "outer_x0": o.planes(s, (-1, 0, 0), 0.0),
        "outer_x1": o.planes(s, (1, 0, 0), L),
        "outer_y0": o.planes(s, (0, -1, 0), 0.0),
        "outer_y1": o.planes(s, (0, 1, 0), W),
        "inner_x0": o.planes(s, (1, 0, 0), t),
        "inner_x1": o.planes(s, (-1, 0, 0), -(L - t)),
        "inner_y0": o.planes(s, (0, 1, 0), t),
        "inner_y1": o.planes(s, (0, -1, 0), -(W - t)),
    }
    vol = L * W * H - (L - 2 * t) * (W - 2 * t) * (H - f)
    return BuiltPart(s, names, {"enclosure": [s]}, vol, "closed form L*W*H - (L-2t)*(W-2t)*(H-floor)")


def rib_positions(width: float, rib_count: int) -> list[float]:
    """Rib centre lines, evenly spaced across the width."""
    return [(i + 1) * width / (rib_count + 1) for i in range(rib_count)]


def ribbed_plate(
    length: float, width: float, thickness: float, rib_count: int, rib_thickness: float, rib_height: float
) -> BuiltPart:
    """Plate on z = 0..thickness with ``rib_count`` full-length ribs along x on top."""
    L, W, t, n, rt, rh = length, width, thickness, rib_count, rib_thickness, rib_height
    require(min(L, W, t, rh) > 0, "plate and rib dimensions must be positive")
    require(isinstance(n, int) and n >= 1, "rib_count must be a whole number >= 1")
    require(rt > 0, "rib_thickness must be positive (the zero-thickness case is the broken part)")
    require(W / (n + 1) > rt, "ribs too thick for their spacing; they would merge")
    ys = rib_positions(W, n)
    s = o.fuse(o.box(0, 0, 0, L, W, t), *[o.box(0, y - rt / 2, t, L, y + rt / 2, t + rh) for y in ys])
    names = {
        "bottom": o.planes(s, (0, 0, -1), 0.0),
        "top": o.planes(s, (0, 0, 1), t),
        "end_1": o.planes(s, (-1, 0, 0), 0.0),
        "end_2": o.planes(s, (1, 0, 0), L),
        "side_1": o.planes(s, (0, -1, 0), 0.0),
        "side_2": o.planes(s, (0, 1, 0), W),
    }
    for i, y in enumerate(ys, start=1):
        names[f"rib_{i}"] = (
            o.planes(s, (0, 0, 1), t + rh, where=lambda c, y=y: abs(c[1] - y) < 1e-6)
            + o.planes(s, (0, -1, 0), -(y - rt / 2))
            + o.planes(s, (0, 1, 0), y + rt / 2)
        )
    vol = L * W * t + n * L * rt * rh
    return BuiltPart(s, names, {"plate": [s]}, vol, "closed form L*W*t + n*L*rib_t*rib_h")


def slender_column(length: float, width: float, depth: float | None) -> BuiltPart:
    """Column along z with a width x depth section (square when depth is None), fixed at z = 0."""
    L, w = length, width
    d = w if depth is None else depth
    require(min(L, w, d) > 0, "column dimensions must be positive")
    s = o.box(-w / 2, -d / 2, 0, w / 2, d / 2, L)
    names = {
        "fixed": o.planes(s, (0, 0, -1), 0.0),
        "load": o.planes(s, (0, 0, 1), L),
        "side_x_neg": o.planes(s, (-1, 0, 0), w / 2),
        "side_x_pos": o.planes(s, (1, 0, 0), w / 2),
        "side_y_neg": o.planes(s, (0, -1, 0), d / 2),
        "side_y_pos": o.planes(s, (0, 1, 0), d / 2),
    }
    return BuiltPart(s, names, {"column": [s]}, L * w * d, "closed form L*w*d")
